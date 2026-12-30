// Muse-Glimmer 1.5 dense EXL3 forward pass (52 layers: 39 SWA W=2048 + 13 Global NoPE).
#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kGlimmerChunkT = 64u;
constexpr uint32_t kGlimmerMaxSplits = 16u;

struct RmsPush {
  uint64_t x, w, y, gate;
  uint32_t n, offset;
  float eps;
};
struct PostNormAddPush {
  uint64_t x, branch, w;
  uint32_t n, offset;
  float eps;
};
struct GlimmerQuantPush {
  uint64_t x, suh, out_;
  uint32_t K, xStride, outStride, pad_;
};
struct Exl3GemvPush {
  uint64_t trellis, a_rec, svh, out_, sel;
  uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff;
};
struct Exl3GemmPush {
  uint64_t trellis, a_rec, svh, y, cnt, off, tiles;
  uint32_t K, N, expertStrideBytes, aStrideB, yStride, yColOff;
};
struct AttnPrepPush {
  uint64_t qIn, kIn, vIn, qOut, kcache, vcache;
  uint32_t nh, nkv, pos0, kvStride, swaWindow;
  float eps, qkScale, ropeTheta;
};
struct AttnSplitPush {
  uint64_t qIn, kcache, vcache, partOut, partML;
  uint32_t nh, nkv, pos0, kvStride, swaWindow, nSplits;
  float scale;
};
struct AttnMergePush {
  uint64_t partOut, partML, attnGate, out_;
  uint32_t nh, nSplits;
};
struct LogitCapPush {
  uint64_t x;
  uint32_t n, validVocab;
  float scale, cap;
};

static uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

} // namespace

namespace eng {

void Model::glimmer_init(const std::filesystem::path &spv) {
  auto t0 = std::chrono::steady_clock::now();
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint32_t Q = c.heads * c.headDim;
  const uint32_t KV = c.kvHeads * c.headDim;
  const uint32_t F = c.sharedFf;

  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };

  pipe_["g_rms"]        = mk("rmsnorm", sizeof(RmsPush), {0u, 0u, 0u});
  pipe_["g_post_add"]   = mk("glimmer_postnorm_add", sizeof(PostNormAddPush));
  pipe_["g_quant"]      = mk("glimmer_exl3_quant", sizeof(GlimmerQuantPush), {0u, 0u, 1u});
  pipe_["g_quant_swig"] = mk("glimmer_exl3_quant", sizeof(GlimmerQuantPush), {1u, 0u, 1u});
  pipe_["g_attn_prep"]  = mk("glimmer_attn_prep", sizeof(AttnPrepPush));
  pipe_["g_attn_split"] = mk("glimmer_attn_split", sizeof(AttnSplitPush));
  pipe_["g_attn_merge"] = mk("glimmer_attn_merge", sizeof(AttnMergePush));
  pipe_["g_logit_cap"]  = mk("glimmer_logit_cap", sizeof(LogitCapPush));

  for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
    uint32_t nWaves = (b == 5u || b == 6u) ? 2u : 1u;
    pipe_["g_gemv_" + std::to_string(b)] = mk("exl3_gemv", sizeof(Exl3GemvPush), {b, 1u, 0u, nWaves});
  }
  if (gpu_.info().cooperativeMatrix) {
    for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 6u}) {
      pipe_["g_gemm_" + std::to_string(b)] = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, kGlimmerChunkT, 0u});
    }
  }

  glimmer_upload_weights();

  // Map each layer to its SWA or Global KV slot index
  glimmerSwaLayers_ = 0;
  glimmerFullLayers_ = 0;
  glimmerKvIdx_.resize(c.layers);
  for (uint32_t L = 0; L < c.layers; ++L) {
    if (c.fullAttention[L]) {
      glimmerKvIdx_[L] = glimmerFullLayers_++;
    } else {
      glimmerKvIdx_[L] = glimmerSwaLayers_++;
    }
  }

  // Allocate KV caches:
  //   kv_         : all SWA layers [glimmerSwaLayers_, 2(K/V), nkv, swaWindow, hd] FP16
  //   kvExtra_[0] : all Global layers [glimmerFullLayers_, 2(K/V), nkv, opt_.capacity, hd] FP16
  const uint64_t swaLayerBytes = uint64_t(2u) * c.kvHeads * c.swaWindow * c.headDim * 2ull;
  const uint64_t fullLayerBytes = uint64_t(2u) * c.kvHeads * opt_.capacity * c.headDim * 2ull;
  if (glimmerSwaLayers_ > 0) {
    kv_ = gpu_.alloc(uint64_t(glimmerSwaLayers_) * swaLayerBytes, "glimmer_kv_swa");
    gpu_.fill_zero(kv_);
  }
  if (glimmerFullLayers_ > 0) {
    vk::Buffer bFull = gpu_.alloc(uint64_t(glimmerFullLayers_) * fullLayerBytes, "glimmer_kv_full");
    gpu_.fill_zero(bFull);
    kvExtra_.push_back(std::move(bFull));
  }

  // Allocate scratch buffer sized for chunked prefill (T <= kGlimmerChunkT) and decode (T = 1)
  const uint32_t maxK = std::max({H, Q, F});
  const uint32_t aStrideB = 16u + 2u * maxK;
  uint64_t cur = 0;
  auto bump = [&](const char *name, uint64_t bytes) {
    cur = align256(cur);
    off_[name] = cur;
    cur += bytes;
  };
  bump("x",        uint64_t(kGlimmerChunkT) * H * 4ull);
  bump("xn",       uint64_t(kGlimmerChunkT) * H * 4ull);
  bump("branch",   uint64_t(kGlimmerChunkT) * H * 4ull);
  bump("q",        uint64_t(kGlimmerChunkT) * Q * 4ull);
  bump("q_rot",    uint64_t(kGlimmerChunkT) * Q * 4ull);
  bump("k",        uint64_t(kGlimmerChunkT) * KV * 4ull);
  bump("v",        uint64_t(kGlimmerChunkT) * KV * 4ull);
  bump("agate",    uint64_t(kGlimmerChunkT) * Q * 4ull);
  bump("aout",     uint64_t(kGlimmerChunkT) * Q * 4ull);
  bump("mlp_gu",   uint64_t(kGlimmerChunkT) * (2ull * F) * 4ull);
  bump("a_rec",    uint64_t(kGlimmerChunkT) * aStrideB);
  bump("part_out", uint64_t(kGlimmerChunkT) * c.heads * kGlimmerMaxSplits * c.headDim * 4ull);
  bump("part_ml",  uint64_t(kGlimmerChunkT) * c.heads * kGlimmerMaxSplits * 8ull);
  bump("gemm_cnt", 16ull);
  bump("gemm_off", 16ull);
  scratch_ = gpu_.alloc(cur, "glimmer_scratch");

  // Host-visible IO buffer: [embeddings for ChunkT tokens] + [logits for glimmerHeadN_]
  const uint64_t embBytes = align256(uint64_t(kGlimmerChunkT) * H * 4ull);
  ioLogitsOff_ = embBytes;
  const uint64_t logitsBytes = align256(uint64_t(glimmerHeadN_) * 4ull);
  io_ = gpu_.alloc_host(embBytes + logitsBytes, "glimmer_io");

  pos_ = 0;
  lastLogits_.clear();

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr,
               "glimmer: ready (%u layers = %u SWA[%u] + %u Global[%u], hidden=%u, ff=%u, headN=%u, GPU=%.2f GiB) in %.2f s\n",
               c.layers, glimmerSwaLayers_, c.swaWindow, glimmerFullLayers_, opt_.capacity, H, F, glimmerHeadN_,
               double(gpu_.allocated()) / (1024.0 * 1024.0 * 1024.0), sec);
}

void Model::glimmer_upload_weights() {
  const auto &c = ck_.config();
  struct Item {
    std::string key;
    const uint8_t *src = nullptr;
    uint64_t size = 0;
    std::vector<uint8_t> owned; // only used if lm_head requires N->128 padding
  };
  std::vector<Item> items;

  auto add_raw = [&](const std::string &name) {
    sq::Bytes b = ck_.tensor(name);
    items.push_back({name, b.data, b.size, {}});
  };

  auto add_exl3 = [&](const std::string &wname, bool allowPad128) {
    const sq::Weight &w = ck_.weight(wname);
    if (!allowPad128 || (w.n % 128u == 0u)) {
      add_raw(w.core);
      add_raw(w.suh);
      add_raw(w.svh);
      if (allowPad128) glimmerHeadN_ = uint32_t(w.n);
      return;
    }
    // Pad N up to a multiple of 128 for exl3_gemv's 128-column had128_wave workgroups
    const uint64_t N = w.n;
    const uint64_t Npad = ((N + 127ull) / 128ull) * 128ull;
    const uint64_t KT = w.k / 16ull;
    const uint64_t NT = N / 16ull;
    const uint64_t NTpad = Npad / 16ull;
    const uint64_t tileWords = (w.exl3Bits == 25u) ? 20ull : ((w.exl3Bits == 35u) ? 28ull : (uint64_t(w.exl3Bits) * 8ull));
    const uint64_t tileBytes = tileWords * 4ull;
    sq::Bytes trB = ck_.tensor(w.core);
    sq::Bytes svB = ck_.tensor(w.svh);

    Item trItem;
    trItem.key = w.core;
    trItem.owned.assign(KT * NTpad * tileBytes, 0);
    for (uint64_t kt = 0; kt < KT; ++kt) {
      std::memcpy(trItem.owned.data() + kt * NTpad * tileBytes,
                  trB.data + kt * NT * tileBytes,
                  NT * tileBytes);
    }
    trItem.src = trItem.owned.data();
    trItem.size = trItem.owned.size();
    items.push_back(std::move(trItem));

    add_raw(w.suh);

    Item svItem;
    svItem.key = w.svh;
    svItem.owned.assign(Npad * 2ull, 0);
    std::memcpy(svItem.owned.data(), svB.data, N * 2ull);
    svItem.src = svItem.owned.data();
    svItem.size = svItem.owned.size();
    items.push_back(std::move(svItem));

    glimmerHeadN_ = uint32_t(Npad);
  };

  add_raw(ck_.param_tensor("text/final_norm"));
  add_exl3("text.output_head", true);
  for (uint32_t L = 0; L < c.layers; ++L) {
    const std::string pm = "text/layers/" + std::to_string(L) + "/";
    const std::string sh = "text.layers." + std::to_string(L) + ".";
    add_raw(ck_.param_tensor(pm + "input_layernorm"));
    add_raw(ck_.param_tensor(pm + "post_attention_layernorm"));
    add_raw(ck_.param_tensor(pm + "pre_feedforward_layernorm"));
    add_raw(ck_.param_tensor(pm + "post_feedforward_layernorm"));
    for (const char *proj : {"attn_q", "attn_k", "attn_v", "attn_o", "attn_gate",
                             "mlp_gate", "mlp_up", "mlp_down"}) {
      add_exl3(sh + proj, false);
    }
  }

  // Pack into <= 1 GiB device-local arenas
  constexpr uint64_t kMaxArena = 1024ull * 1024ull * 1024ull;
  struct Placement {
    size_t itemIdx;
    size_t arenaIdx;
    uint64_t offset;
  };
  std::vector<uint64_t> arenaSizes;
  std::vector<Placement> placements;
  placements.reserve(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    uint64_t sz = align256(items[i].size);
    if (arenaSizes.empty() || arenaSizes.back() + sz > kMaxArena) {
      arenaSizes.push_back(0);
    }
    placements.push_back({i, arenaSizes.size() - 1, arenaSizes.back()});
    arenaSizes.back() += sz;
  }

  for (size_t a = 0; a < arenaSizes.size(); ++a) {
    arenas_.push_back(gpu_.alloc(arenaSizes[a], "glimmer_weights"));
  }
  for (const auto &pl : placements) {
    const auto &it = items[pl.itemIdx];
    const auto &ar = arenas_[pl.arenaIdx];
    weights_[it.key] = Placed{uint32_t(pl.arenaIdx), pl.offset, it.size};
    int fd = -1;
    std::size_t fileOff = 0;
    if (it.owned.empty() && ck_.shard_locate(it.src, fd, fileOff)) {
      gpu_.upload_stage_fd(fd, fileOff, ar, pl.offset, it.size);
    } else {
      gpu_.upload_stage(ar, pl.offset, it.src, it.size);
    }
  }
  gpu_.upload_flush();
}

void Model::glimmer_reset() {
  pos_ = 0;
  lastLogits_.clear();
  if (kv_.buffer) gpu_.fill_zero(kv_);
  for (auto &b : kvExtra_) gpu_.fill_zero(b);
}

void Model::glimmer_linear(const std::string &wname, uint64_t inAddr, uint32_t T, uint64_t outAddr,
                           uint32_t outStride, uint32_t outColOff, bool swiglu, uint32_t inStride) {
  const sq::Weight &w = ck_.weight(wname);
  const uint32_t K = uint32_t(w.k);
  const uint32_t N = (wname == "text.output_head") ? glimmerHeadN_ : uint32_t(w.n);
  const uint32_t xStride = inStride ? inStride : (swiglu ? (2u * K) : K);
  const uint32_t aStrideB = 16u + 2u * K;
  const uint64_t S = scratch_.address;

  GlimmerQuantPush qp{inAddr, addr(w.suh), S + off_["a_rec"], K, xStride, aStrideB, 0u};
  gpu_.dispatch(pipe_.at(swiglu ? "g_quant_swig" : "g_quant"), qp, T, 1, 1);
  gpu_.barrier();

  const std::string gemmKey = "g_gemm_" + std::to_string(w.exl3Bits);
  if (T >= 8u && pipe_.count(gemmKey)) {
    Exl3GemmPush mp{addr(w.core), S + off_["a_rec"], addr(w.svh), outAddr,
                    S + off_["gemm_cnt"], S + off_["gemm_off"], 0ull,
                    K, N, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at(gemmKey), mp, N / 128u, 1u, 1u);
  } else {
    Exl3GemvPush vp{addr(w.core), S + off_["a_rec"], addr(w.svh), outAddr, 0ull,
                    K, N, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at("g_gemv_" + std::to_string(w.exl3Bits)), vp, N / 128u, T, 1u);
  }
}

void Model::glimmer_forward_chunk(const uint32_t *tokens, uint32_t T, bool computeLogits) {
  const auto &c = ck_.config();
  if (pos_ + T > opt_.capacity)
    throw sq::Error("Glimmer KV cache capacity exceeded (" + std::to_string(pos_ + T) + " > " +
                    std::to_string(opt_.capacity) + ")");
  const uint32_t H = c.hidden;
  const uint32_t Q = c.heads * c.headDim;
  const uint32_t KV = c.kvHeads * c.headDim;
  const uint32_t F = c.sharedFf;
  const uint32_t pos0 = pos_;
  const uint64_t S = scratch_.address;
  const uint64_t swaLayerBytes = uint64_t(2u) * c.kvHeads * c.swaWindow * c.headDim * 2ull;
  const uint64_t fullLayerBytes = uint64_t(2u) * c.kvHeads * opt_.capacity * c.headDim * 2ull;

  // Lookup BF16 embeddings on CPU into io_[0..T*H)
  float *embDst = reinterpret_cast<float *>(io_.map);
  for (uint32_t t = 0; t < T; ++t) {
    if (!ck_.embed_exl3(tokens[t], embDst + uint64_t(t) * H))
      throw sq::Error("Glimmer embed_exl3 failed for token " + std::to_string(tokens[t]));
  }

  // Update GEMM count/offset scalars when T >= 8
  if (T >= 8u) {
    uint32_t zero = 0u;
    gpu_.upload(scratch_, off_["gemm_cnt"], &T, 4);
    gpu_.upload(scratch_, off_["gemm_off"], &zero, 4);
  }

  gpu_.begin();
  gpu_.copy(io_, 0, scratch_, off_["x"], uint64_t(T) * H * 4ull);
  gpu_.barrier();

  // Embedding tok_norm (parameterless RMSNorm, eps = c.eps, offset = 0)
  {
    RmsPush rp{S + off_["x"], 0ull, S + off_["x"], 0ull, H, 0u, c.eps};
    gpu_.dispatch(pipe_.at("g_rms"), rp, T, 1, 1);
    gpu_.barrier();
  }

  for (uint32_t L = 0; L < c.layers; ++L) {
    const std::string pm = "text/layers/" + std::to_string(L) + "/";
    const std::string sh = "text.layers." + std::to_string(L) + ".";
    const bool isFull = c.fullAttention[L];
    const uint32_t kvIdx = glimmerKvIdx_[L];
    const uint32_t kvStride = isFull ? opt_.capacity : c.swaWindow;
    const uint32_t swaW = isFull ? 0u : c.swaWindow;
    const uint64_t kvLayerBase = isFull ? (kvExtra_[0].address + uint64_t(kvIdx) * fullLayerBytes)
                                        : (kv_.address + uint64_t(kvIdx) * swaLayerBytes);
    const uint64_t kCacheAddr = kvLayerBase;
    const uint64_t vCacheAddr = kvLayerBase + uint64_t(c.kvHeads) * kvStride * c.headDim * 2ull;

    // 1. Pre-attention RMSNorm (shifted 1 + w)
    {
      RmsPush rp{S + off_["x"], addr(ck_.param_tensor(pm + "input_layernorm")),
                 S + off_["xn"], 0ull, H, 1u, c.eps};
      gpu_.dispatch(pipe_.at("g_rms"), rp, T, 1, 1);
      gpu_.barrier();
    }

    // 2. Q, K, V, attn_gate EXL3 projections
    glimmer_linear(sh + "attn_q",    S + off_["xn"], T, S + off_["q"],     Q);
    gpu_.barrier();
    glimmer_linear(sh + "attn_k",    S + off_["xn"], T, S + off_["k"],     KV);
    gpu_.barrier();
    glimmer_linear(sh + "attn_v",    S + off_["xn"], T, S + off_["v"],     KV);
    gpu_.barrier();
    glimmer_linear(sh + "attn_gate", S + off_["xn"], T, S + off_["agate"], Q);
    gpu_.barrier();

    // 3. QK-norm + conditional split-half RoPE + KV cache store
    {
      AttnPrepPush pp{S + off_["q"], S + off_["k"], S + off_["v"], S + off_["q_rot"],
                      kCacheAddr, vCacheAddr, c.heads, c.kvHeads, pos0, kvStride, swaW,
                      c.eps, c.qkScaleFactor, c.layerRopeTheta[L]};
      gpu_.dispatch(pipe_.at("g_attn_prep"), pp, c.heads + 2u * c.kvHeads, T, 1);
      gpu_.barrier();
    }

    // 4. Split-K Flash Attention + fused sigmoid(attn_gate) merge
    uint32_t nSplits = 1u;
    if (T == 1u) {
      uint32_t effLen = isFull ? (pos0 + 1u) : std::min(pos0 + 1u, c.swaWindow);
      if (effLen >= 512u) nSplits = std::min(kGlimmerMaxSplits, (effLen + 255u) / 256u);
    }
    {
      AttnSplitPush sp{S + off_["q_rot"], kCacheAddr, vCacheAddr,
                       S + off_["part_out"], S + off_["part_ml"],
                       c.heads, c.kvHeads, pos0, kvStride, swaW, nSplits,
                       1.0f / std::sqrt(float(c.headDim))};
      gpu_.dispatch(pipe_.at("g_attn_split"), sp, nSplits, c.heads, T);
      gpu_.barrier();
      AttnMergePush mp{S + off_["part_out"], S + off_["part_ml"],
                       S + off_["agate"], S + off_["aout"], c.heads, nSplits};
      gpu_.dispatch(pipe_.at("g_attn_merge"), mp, c.heads, T, 1);
      gpu_.barrier();
    }

    // 5. O-proj + post_attention_layernorm (eps = postNormEps, 1 + w) + residual add
    glimmer_linear(sh + "attn_o", S + off_["aout"], T, S + off_["branch"], H);
    gpu_.barrier();
    {
      PostNormAddPush pna{S + off_["x"], S + off_["branch"],
                          addr(ck_.param_tensor(pm + "post_attention_layernorm")),
                          H, 1u, c.postNormEps};
      gpu_.dispatch(pipe_.at("g_post_add"), pna, T, 1, 1);
      gpu_.barrier();
    }

    // 6. Pre-FFN RMSNorm (1 + w) + gate/up EXL3 + fused SwiGLU down EXL3
    {
      RmsPush rp{S + off_["x"], addr(ck_.param_tensor(pm + "pre_feedforward_layernorm")),
                 S + off_["xn"], 0ull, H, 1u, c.eps};
      gpu_.dispatch(pipe_.at("g_rms"), rp, T, 1, 1);
      gpu_.barrier();
    }
    glimmer_linear(sh + "mlp_gate", S + off_["xn"], T, S + off_["mlp_gu"], 2u * F, 0u);
    gpu_.barrier();
    glimmer_linear(sh + "mlp_up",   S + off_["xn"], T, S + off_["mlp_gu"], 2u * F, F);
    gpu_.barrier();
    glimmer_linear(sh + "mlp_down", S + off_["mlp_gu"], T, S + off_["branch"], H, 0u, true, 2u * F);
    gpu_.barrier();

    // 7. Post-FFN RMSNorm (eps = postNormEps, 1 + w) + residual add
    {
      PostNormAddPush pna{S + off_["x"], S + off_["branch"],
                          addr(ck_.param_tensor(pm + "post_feedforward_layernorm")),
                          H, 1u, c.postNormEps};
      gpu_.dispatch(pipe_.at("g_post_add"), pna, T, 1, 1);
      gpu_.barrier();
    }
  }

  if (computeLogits) {
    // Final norm (unshifted w, offset = 0, eps = c.eps) on last token of chunk
    const uint64_t xLast = S + off_["x"] + uint64_t(T - 1u) * H * 4ull;
    {
      RmsPush rp{xLast, addr(ck_.param_tensor("text/final_norm")), S + off_["xn"], 0ull, H, 0u, c.eps};
      gpu_.dispatch(pipe_.at("g_rms"), rp, 1, 1, 1);
      gpu_.barrier();
    }
    glimmer_linear("text.output_head", S + off_["xn"], 1u, io_.address + ioLogitsOff_, glimmerHeadN_);
    gpu_.barrier();
    {
      LogitCapPush cp{io_.address + ioLogitsOff_, glimmerHeadN_, c.vocab, c.outputMultiplier, c.logitSoftcap};
      gpu_.dispatch(pipe_.at("g_logit_cap"), cp, (glimmerHeadN_ + 255u) / 256u, 1, 1);
      gpu_.host_barrier();
    }
  }

  gpu_.submit_wait();
  pos_ += T;

  if (computeLogits) {
    lastLogits_.resize(c.vocab);
    const float *src = reinterpret_cast<const float *>(static_cast<const uint8_t *>(io_.map) + ioLogitsOff_);
    std::memcpy(lastLogits_.data(), src, size_t(c.vocab) * sizeof(float));
  }
}

std::vector<float> Model::glimmer_step(uint32_t token, int stopAfter) {
  (void)stopAfter;
  glimmer_forward_chunk(&token, 1u, true);
  return lastLogits_;
}

void Model::glimmer_prefill(const std::vector<uint32_t> &ids) {
  if (ids.empty()) return;
  size_t i = 0;
  while (i < ids.size()) {
    uint32_t maxC = ck_.config().swaWindow ? std::min(kGlimmerChunkT, ck_.config().swaWindow) : kGlimmerChunkT;
    uint32_t n = uint32_t(std::min<size_t>(maxC, ids.size() - i));
    bool last = (i + n == ids.size());
    glimmer_forward_chunk(ids.data() + i, n, last);
    i += n;
  }
}

} // namespace eng
