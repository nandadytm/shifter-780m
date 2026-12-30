// Pure-Vulkan RDNA3 EXL3 DFlash-2 5-layer block drafter for Qwen4-35B-A3B.
#include "qwen4_dflash.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using json = nlohmann::json;

namespace {

struct RmsPush { uint64_t x, w, y, gate; uint32_t n, offset; float eps; };
struct QuantPush { uint64_t x, suh, out_; uint32_t K, xStride, outStride, pad_; };
struct GemvPush { uint64_t trellis, a_rec, svh, out_, sel; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
struct GemvBPush { uint64_t trellis, a_rec, svh, out_; uint32_t K, N, aStrideB, outStride, outColOff, T; };
struct GemmPush { uint64_t trellis, a_rec, svh, y, cnt, off, tiles; uint32_t K, N, expertStrideBytes, aStrideB, yStride, yColOff; };
struct GatherPush { uint64_t taps, out_; uint32_t rows, srcStrideRows, H, srcRowOff; };
struct F16GemmPush { uint64_t x, w, y; uint32_t M, N, K, pad_; };
struct ConvPush { uint64_t x, delta, base, y; uint32_t M, H, side, addToY; };
struct RopePush { uint64_t x, w, vIn, kcache, vcache; uint32_t heads, pos0, swaWindow, isContext; float eps, ropeTheta; };
struct SwaPush { uint64_t q, kNoise, vNoise, kcache, vcache, out_; uint32_t nh, nkv, M, pos, swaWindow; float scale; };
struct Topk16Push { uint64_t logits, outScores, outIds; uint32_t V, stride; };

static uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

static uint32_t parse_exl3_bits(uint64_t w16) {
  if (w16 == 40u) return 25u;
  if (w16 == 56u) return 35u;
  if (w16 % 16u == 0u && w16 / 16u >= 2u && w16 / 16u <= 8u) return uint32_t(w16 / 16u);
  throw sq::Error("Qwen4DFlash unsupported EXL3 trellis width " + std::to_string(w16));
}

} // namespace

namespace eng {

Qwen4DFlash::Qwen4DFlash(vk::Gpu &gpu,
                         uint32_t targetVocab,
                         const std::filesystem::path &draftDir,
                         const std::filesystem::path &spv,
                         uint64_t targetHeadCore, uint64_t targetHeadSuh, uint64_t targetHeadSvh,
                         uint32_t targetHeadBits, uint32_t targetHeadN,
                         std::function<void(uint32_t, float *)> embedFn)
    : gpu_(gpu), targetVocab_(targetVocab),
      targetHeadCore_(targetHeadCore), targetHeadSuh_(targetHeadSuh), targetHeadSvh_(targetHeadSvh),
      targetHeadBits_(targetHeadBits), targetHeadN_(targetHeadN),
      embedFn_(std::move(embedFn)) {
  auto t0 = std::chrono::steady_clock::now();

  // Read config.json dynamically
  auto cfgPath = draftDir / "config.json";
  std::ifstream cf(cfgPath);
  if (!cf) throw sq::Error("Qwen4DFlash: missing " + cfgPath.string());
  json cfg = json::parse(cf);
  layers_    = cfg.value("num_hidden_layers", 5u);
  H_         = cfg.value("hidden_size", 2048u);
  F_         = cfg.value("intermediate_size", 6144u);
  heads_     = cfg.value("num_attention_heads", 16u);
  kvHeads_   = cfg.value("num_key_value_heads", 2u);
  hd_        = cfg.value("head_dim", 128u);
  Q_         = heads_ * hd_;
  KV_        = kvHeads_ * hd_;
  swaW_      = cfg.value("sliding_window", 2048u);
  blockSize_ = cfg.value("block_size", 8u);
  eps_       = cfg.value("rms_norm_eps", 1e-6f);
  ropeTheta_ = cfg.value("rope_theta", 10000000.0f);
  if (cfg.contains("dflash_config") && cfg["dflash_config"].is_object()) {
    const auto &dc = cfg["dflash_config"];
    blockSize_ = dc.value("block_size", blockSize_);
    maskTok_   = dc.value("mask_token_id", maskTok_);
    selRank_   = dc.value("selector_rank", 0u);
    if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
      for (const auto &v : dc["target_layer_ids"]) tapLayers_.push_back(v.get<uint32_t>());
    }
  }
  if (tapLayers_.empty()) tapLayers_ = {19u, 23u, 27u, 31u, 35u};
  if (tapLayers_.size() != 5u)
    throw sq::Error("Qwen4DFlash: expected 5 target_layer_ids, got " + std::to_string(tapLayers_.size()));
  if (blockSize_ < 2u || blockSize_ > 16u)
    throw sq::Error("Qwen4DFlash: unsupported block_size=" + std::to_string(blockSize_));

  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };
  pipe_["rms"]          = mk("rmsnorm", sizeof(RmsPush), {0u, 0u, 0u});
  pipe_["quant_r0"]     = mk("glimmer_exl3_quant", sizeof(QuantPush), {0u, 0u, 0u});
  pipe_["quant_swig_h"] = mk("glimmer_exl3_quant", sizeof(QuantPush), {1u, 1u, 0u});
  pipe_["gather"]       = mk("glimmer_dflash_gather_taps", sizeof(GatherPush));
  pipe_["f16gemm"]      = mk("glimmer_dflash_f16gemm", sizeof(F16GemmPush));
  pipe_["conv"]         = mk("glimmer_dflash_conv", sizeof(ConvPush));
  pipe_["rope"]         = mk("glimmer_dflash_rope", sizeof(RopePush));
  pipe_["swa"]          = mk("glimmer_dflash_swa", sizeof(SwaPush));
  pipe_["topk16"]       = mk("glimmer_topk16", sizeof(Topk16Push));
  for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
    uint32_t nWaves = (b == 5u || b == 6u) ? 2u : 1u;
    pipe_["gemv_" + std::to_string(b)]     = mk("exl3_gemv", sizeof(GemvPush), {b, 0u, 0u, nWaves});
    pipe_["gemvb8_" + std::to_string(b)]   = mk("glimmer_exl3_gemv_b", sizeof(GemvBPush), {b, 8u, 0u});
    pipe_["gemvb8_h_" + std::to_string(b)] = mk("glimmer_exl3_gemv_b", sizeof(GemvBPush), {b, 8u, 1u});
    if (gpu_.info().cooperativeMatrix) {
      pipe_["gemm16_" + std::to_string(b)]   = mk("exl3_gemm", sizeof(GemmPush), {b, 16u, 0u});
      pipe_["gemm16_h_" + std::to_string(b)] = mk("exl3_gemm", sizeof(GemmPush), {b, 16u, 1u});
      pipe_["gemm64_" + std::to_string(b)]   = mk("exl3_gemm", sizeof(GemmPush), {b, 64u, 0u});
      pipe_["gemm64_h_" + std::to_string(b)] = mk("exl3_gemm", sizeof(GemmPush), {b, 64u, 1u});
    }
  }

  // mmap model.safetensors
  auto stPath = draftDir / "model.safetensors";
  int fd = ::open(stPath.c_str(), O_RDONLY);
  if (fd < 0) throw sq::Error("Qwen4DFlash: cannot open " + stPath.string());
  struct stat st{};
  if (::fstat(fd, &st) != 0) { ::close(fd); throw sq::Error("Qwen4DFlash: fstat failed"); }
  std::size_t fsz = std::size_t(st.st_size);
  void *mp = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
  if (mp == MAP_FAILED) { ::close(fd); throw sq::Error("Qwen4DFlash: mmap failed"); }
  mmapFd_ = fd; mmapBase_ = mp; mmapSize_ = fsz;

  const uint8_t *base = static_cast<const uint8_t *>(mp);
  uint64_t hdrLen = 0;
  std::memcpy(&hdrLen, base, 8);
  json hdr = json::parse(std::string(reinterpret_cast<const char *>(base + 8), hdrLen));
  const uint64_t dataStart = 8ull + hdrLen;

  struct RawItem { std::string name; uint64_t fileOff, size; std::vector<uint64_t> shape; std::string dtype; };
  std::map<std::string, RawItem> items;
  std::vector<RawItem> gpuItems;
  for (auto &[k, v] : hdr.items()) {
    if (k == "__metadata__") continue;
    auto offs = v["data_offsets"].get<std::vector<uint64_t>>();
    RawItem it{k, dataStart + offs[0], offs[1] - offs[0],
               v["shape"].get<std::vector<uint64_t>>(), v["dtype"].get<std::string>()};
    items[k] = it;
    // Keep huge CandidateSelector codebooks mmap'd on host (zero GTT!)
    if (k == "candidate_selector.predecessor_codebook") {
      selPred_ = reinterpret_cast<const uint16_t *>(base + it.fileOff);
      continue;
    }
    if (k == "candidate_selector.successor_codebook") {
      selSucc_ = reinterpret_cast<const uint16_t *>(base + it.fileOff);
      continue;
    }
    if (k.size() > 5 && k.compare(k.size() - 5, 5, ".mul1") == 0) continue;
    gpuItems.push_back(it);
  }

  uint64_t totalSz = 0;
  std::vector<uint64_t> itemOff(gpuItems.size(), 0);
  for (size_t i = 0; i < gpuItems.size(); ++i) {
    totalSz = align256(totalSz);
    itemOff[i] = totalSz;
    totalSz += align256(gpuItems[i].size);
  }
  vk::Buffer arena = gpu_.alloc(totalSz, "qwen4_dflash_weights");
  for (size_t i = 0; i < gpuItems.size(); ++i) {
    addr_[gpuItems[i].name] = arena.address + itemOff[i];
    gpu_.upload_stage_fd(fd, gpuItems[i].fileOff, arena, itemOff[i], gpuItems[i].size);
  }
  gpu_.upload_flush();
  arenas_.push_back(std::move(arena));

  auto reg_exl3 = [&](const std::string &pfx) {
    const auto &tr = items.at(pfx + ".trellis");
    uint32_t k = uint32_t(tr.shape[0]) * 16u;
    uint32_t n = uint32_t(tr.shape[1]) * 16u;
    uint32_t bits = parse_exl3_bits(tr.shape[2]);
    exl3_[pfx] = {addr_.at(pfx + ".trellis"), addr_.at(pfx + ".suh"), addr_.at(pfx + ".svh"), n, k, bits};
  };
  reg_exl3("fc");
  for (uint32_t L = 0; L < layers_; ++L) {
    std::string p = "layers." + std::to_string(L) + ".";
    reg_exl3(p + "attention_conv.kernel_projection");
    reg_exl3(p + "mlp_conv.kernel_projection");
    reg_exl3(p + "self_attn.q_proj");
    reg_exl3(p + "self_attn.k_proj");
    reg_exl3(p + "self_attn.v_proj");
    reg_exl3(p + "self_attn.o_proj");
    reg_exl3(p + "mlp.gate_proj");
    reg_exl3(p + "mlp.up_proj");
    reg_exl3(p + "mlp.down_proj");
  }

  const uint64_t layerKvBytes = 2ull * swaW_ * KV_ * 2ull;
  kv_ = gpu_.alloc(uint64_t(layers_) * layerKvBytes, "qwen4_dflash_kv");
  gpu_.fill_zero(kv_);

  constexpr uint32_t kAppChunk = 64u;
  const uint32_t maxK = std::max({5u * H_, F_, Q_});
  const uint64_t aStrideMax = align256(16ull + maxK);
  const uint64_t convDeltaDim = 4u * (H_ >> 4u); // 512 for H=2048
  uint64_t cur = 0;
  auto bump = [&](const char *nm, uint64_t bytes) {
    cur = align256(cur);
    off_[nm] = cur;
    cur += align256(bytes);
  };
  bump("x",            uint64_t(blockSize_) * H_ * 4ull);
  bump("norm",         uint64_t(blockSize_) * H_ * 4ull);
  bump("delta",        uint64_t(blockSize_) * convDeltaDim * 4ull);
  bump("prep",         uint64_t(blockSize_) * H_ * 4ull);
  bump("q",            uint64_t(blockSize_) * Q_ * 4ull);
  bump("k",            uint64_t(kAppChunk) * KV_ * 4ull);
  bump("v",            uint64_t(kAppChunk) * KV_ * 4ull);
  bump("aout",         uint64_t(blockSize_) * Q_ * 4ull);
  bump("branch",       uint64_t(kAppChunk) * H_ * 4ull);
  bump("mlp_gu",       uint64_t(blockSize_) * (2ull * F_) * 2ull);
  bump("taps_cat",     uint64_t(kAppChunk) * 5ull * H_ * 4ull);
  bump("ctx",          uint64_t(kAppChunk) * H_ * 4ull);
  bump("a_rec0",       uint64_t(kAppChunk) * aStrideMax);
  bump("a_rec1",       uint64_t(kAppChunk) * align256(16ull + H_));
  bump("a_rec2",       uint64_t(kAppChunk) * align256(16ull + H_));
  bump("draft_logits", uint64_t(blockSize_) * std::max(targetHeadN_, targetVocab_) * 4ull);
  bump("gemm_cnt",     4ull);
  bump("gemm_off",     4ull);
  scratch_ = gpu_.alloc(cur, "qwen4_dflash_scratch");

  const uint64_t ioNeed = align256(uint64_t(blockSize_) * H_ * 4ull) +
                          align256(uint64_t(blockSize_) * std::max(selRank_, 256u) * 4ull) +
                          align256(uint64_t(blockSize_) * 16ull * 4ull) +
                          align256(uint64_t(blockSize_) * 16ull * 4ull) + 4096ull;
  io_ = gpu_.alloc_host(ioNeed, "qwen4_dflash_io");

  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "qwen4-dflash2: loaded %.1f MiB weights + %.1f MiB KV (block=%u, layers=%u, H=%u, F=%u, sel=%s, %.1f ms)\n",
               double(totalSz) / (1024.0 * 1024.0), double(kv_.size) / (1024.0 * 1024.0),
               blockSize_, layers_, H_, F_, (selPred_ && selSucc_) ? "mmap" : "off", ms);
}

Qwen4DFlash::~Qwen4DFlash() {
  for (auto &a : arenas_) gpu_.free(a);
  gpu_.free(kv_);
  gpu_.free(scratch_);
  gpu_.free(io_);
  if (mmapBase_ && mmapBase_ != MAP_FAILED) ::munmap(mmapBase_, mmapSize_);
  if (mmapFd_ >= 0) ::close(mmapFd_);
}

void Qwen4DFlash::reset() {
  if (kv_.buffer) gpu_.fill_zero(kv_);
}

void Qwen4DFlash::quant_only(const Exl3Mat &m, uint64_t inAddr, uint32_t T, uint64_t recAddr,
                             bool swiglu, uint32_t inStride, bool inFp16) {
  const uint32_t K = m.k;
  const uint32_t xStride = inStride ? inStride : (swiglu ? (2u * K) : K);
  const uint32_t aStrideB = 16u + K;
  QuantPush qp{inAddr, m.suh, recAddr, K, xStride, aStrideB, 0u};
  gpu_.dispatch(pipe_.at((swiglu && inFp16) ? "quant_swig_h" : "quant_r0"), qp, T, 1, 1);
}

void Qwen4DFlash::gem_only(const Exl3Mat &m, uint64_t recAddr, uint32_t T, uint64_t outAddr,
                           uint32_t outStride, uint32_t outColOff, bool outFp16) {
  const uint32_t aStrideB = 16u + m.k;
  const std::string bs = std::to_string(m.bits);
  const std::string pfx16 = outFp16 ? "gemm16_h_" : "gemm16_";
  const std::string pfx64 = outFp16 ? "gemm64_h_" : "gemm64_";
  const std::string pfxb  = outFp16 ? "gemvb8_h_" : "gemvb8_";
  if (T >= 2u && T <= 3u && pipe_.count(pfxb + bs)) {
    GemvBPush bp{m.core, recAddr, m.svh, outAddr, m.k, m.n, aStrideB, outStride, outColOff, T};
    gpu_.dispatch(pipe_.at(pfxb + bs), bp, m.n / 128u, 1u, 1u);
  } else if (T >= 4u && T <= 16u && pipe_.count(pfx16 + bs)) {
    GemmPush mp{m.core, recAddr, m.svh, outAddr,
                scratch_.address + off_["gemm_cnt"], scratch_.address + off_["gemm_off"], 0ull,
                m.k, m.n, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at(pfx16 + bs), mp, m.n / 128u, 1u, 1u);
  } else if (T >= 17u && pipe_.count(pfx64 + bs)) {
    GemmPush mp{m.core, recAddr, m.svh, outAddr,
                scratch_.address + off_["gemm_cnt"], scratch_.address + off_["gemm_off"], 0ull,
                m.k, m.n, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at(pfx64 + bs), mp, m.n / 128u, 1u, 1u);
  } else {
    GemvPush vp{m.core, recAddr, m.svh, outAddr, 0ull, m.k, m.n, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at("gemv_" + bs), vp, m.n / 128u, T, 1u);
  }
}

void Qwen4DFlash::prepare_append_taps(uint32_t nRows) {
  if (nRows >= 4u) {
    uint32_t ch = std::min<uint32_t>(64u, nRows), zero = 0u;
    gpu_.upload(scratch_, off_["gemm_cnt"], &ch, 4);
    gpu_.upload(scratch_, off_["gemm_off"], &zero, 4);
  }
}

void Qwen4DFlash::record_append_taps(uint64_t tapsAddr, uint32_t srcStrideRows, uint32_t srcRowOff,
                                     uint32_t ch, uint32_t pos0) {
  if (ch == 0u) return;
  const uint64_t S = scratch_.address;
  const uint64_t layerKvBytes = 2ull * swaW_ * KV_ * 2ull;
  const uint64_t vOffBytes = uint64_t(swaW_) * KV_ * 2ull;
  {
    GatherPush gp{tapsAddr, S + off_["taps_cat"], ch, srcStrideRows, H_, srcRowOff};
    gpu_.dispatch(pipe_.at("gather"), gp, (ch * 5u * H_ + 255u) / 256u, 1, 1);
    gpu_.barrier();
  }
  const auto &mfc = exl3_.at("fc");
  quant_only(mfc, S + off_["taps_cat"], ch, S + off_["a_rec0"]);
  gpu_.barrier();
  gem_only(mfc, S + off_["a_rec0"], ch, S + off_["branch"], H_);
  gpu_.barrier();
  {
    RmsPush rp{S + off_["branch"], addr_.at("hidden_norm.weight"), S + off_["ctx"], 0ull, H_, 0u, eps_};
    gpu_.dispatch(pipe_.at("rms"), rp, ch, 1, 1);
    gpu_.barrier();
  }
  for (uint32_t L = 0; L < layers_; ++L) {
    std::string p = "layers." + std::to_string(L) + ".";
    const auto &mk = exl3_.at(p + "self_attn.k_proj");
    const auto &mv = exl3_.at(p + "self_attn.v_proj");
    quant_only(mk, S + off_["ctx"], ch, S + off_["a_rec0"]);
    quant_only(mv, S + off_["ctx"], ch, S + off_["a_rec1"]);
    gpu_.barrier();
    gem_only(mk, S + off_["a_rec0"], ch, S + off_["k"], KV_);
    gem_only(mv, S + off_["a_rec1"], ch, S + off_["v"], KV_);
    gpu_.barrier();
    uint64_t lBase = kv_.address + uint64_t(L) * layerKvBytes;
    RopePush rp{S + off_["k"], addr_.at(p + "self_attn.k_norm.weight"), S + off_["v"],
                lBase, lBase + vOffBytes, kvHeads_, pos0, swaW_, 1u, eps_, ropeTheta_};
    gpu_.dispatch(pipe_.at("rope"), rp, kvHeads_, ch, 1);
    gpu_.barrier();
  }
}

void Qwen4DFlash::append_taps(uint64_t tapsAddr, uint32_t srcStrideRows, uint32_t srcRowOff,
                              uint32_t nRows, uint32_t pos0) {
  if (nRows == 0u) return;
  uint32_t done = 0u;
  if (nRows >= 64u) {
    prepare_append_taps(64u);
    gpu_.begin();
    while (nRows - done >= 64u) {
      if (done > 0u) gpu_.barrier();
      record_append_taps(tapsAddr, srcStrideRows, srcRowOff + done, 64u, pos0 + done);
      done += 64u;
    }
    gpu_.submit_wait();
  }
  if (done < nRows) {
    uint32_t rem = nRows - done;
    prepare_append_taps(rem);
    gpu_.begin();
    record_append_taps(tapsAddr, srcStrideRows, srcRowOff + done, rem, pos0 + done);
    gpu_.submit_wait();
  }
}

std::vector<uint32_t> Qwen4DFlash::draft_block(uint32_t anchorTok, uint32_t pos, uint32_t K) {
  if (K == 0u) return {};
  K = std::min<uint32_t>(K, blockSize_ - 1u);
  const uint32_t M = blockSize_;
  const uint64_t S = scratch_.address;
  const uint64_t layerKvBytes = 2ull * swaW_ * KV_ * 2ull;
  const uint64_t vOffBytes = uint64_t(swaW_) * KV_ * 2ull;
  const uint32_t convDeltaDim = 4u * (H_ >> 4u);

  float *embDst = reinterpret_cast<float *>(io_.map);
  embedFn_(anchorTok, embDst);
  if (!maskRowsReady_) {
    embedFn_(maskTok_, embDst + H_);
    for (uint32_t r = 2u; r < M; ++r) {
      std::memcpy(embDst + uint64_t(r) * H_, embDst + H_, H_ * sizeof(float));
    }
    maskRowsReady_ = true;
  }

  uint32_t mVal = M, zero = 0u;
  gpu_.upload(scratch_, off_["gemm_cnt"], &mVal, 4);
  gpu_.upload(scratch_, off_["gemm_off"], &zero, 4);

  gpu_.begin();
  gpu_.copy(io_, 0, scratch_, off_["x"], uint64_t(M) * H_ * 4ull);
  gpu_.barrier();

  for (uint32_t L = 0; L < layers_; ++L) {
    std::string p = "layers." + std::to_string(L) + ".";
    // Attention dynamic 2-tap conv (kernel_projection via EXL3)
    {
      RmsPush rp{S + off_["x"], addr_.at(p + "input_layernorm.weight"), S + off_["norm"], 0ull, H_, 0u, eps_};
      gpu_.dispatch(pipe_.at("rms"), rp, M, 1, 1);
      gpu_.barrier();
      const auto &mkp = exl3_.at(p + "attention_conv.kernel_projection");
      quant_only(mkp, S + off_["norm"], M, S + off_["a_rec0"]);
      gpu_.barrier();
      gem_only(mkp, S + off_["a_rec0"], M, S + off_["delta"], convDeltaDim);
      gpu_.barrier();
      ConvPush cp{S + off_["norm"], S + off_["delta"], addr_.at(p + "attention_conv.base_kernel"),
                  S + off_["prep"], M, H_, 0u, 0u};
      gpu_.dispatch(pipe_.at("conv"), cp, (M * H_ + 255u) / 256u, 1, 1);
      gpu_.barrier();
    }
    const auto &mq = exl3_.at(p + "self_attn.q_proj");
    const auto &mk = exl3_.at(p + "self_attn.k_proj");
    const auto &mv = exl3_.at(p + "self_attn.v_proj");
    const auto &mo = exl3_.at(p + "self_attn.o_proj");
    quant_only(mq, S + off_["prep"], M, S + off_["a_rec0"]);
    quant_only(mk, S + off_["prep"], M, S + off_["a_rec1"]);
    quant_only(mv, S + off_["prep"], M, S + off_["a_rec2"]);
    gpu_.barrier();
    gem_only(mq, S + off_["a_rec0"], M, S + off_["q"], Q_);
    gem_only(mk, S + off_["a_rec1"], M, S + off_["k"], KV_);
    gem_only(mv, S + off_["a_rec2"], M, S + off_["v"], KV_);
    gpu_.barrier();
    {
      RopePush rq{S + off_["q"], addr_.at(p + "self_attn.q_norm.weight"), 0ull, 0ull, 0ull,
                  heads_, pos, swaW_, 0u, eps_, ropeTheta_};
      RopePush rk{S + off_["k"], addr_.at(p + "self_attn.k_norm.weight"), 0ull, 0ull, 0ull,
                  kvHeads_, pos, swaW_, 0u, eps_, ropeTheta_};
      gpu_.dispatch(pipe_.at("rope"), rq, heads_, M, 1);
      gpu_.dispatch(pipe_.at("rope"), rk, kvHeads_, M, 1);
      gpu_.barrier();
      uint64_t lBase = kv_.address + uint64_t(L) * layerKvBytes;
      SwaPush sp{S + off_["q"], S + off_["k"], S + off_["v"], lBase, lBase + vOffBytes,
                 S + off_["aout"], heads_, kvHeads_, M, pos, swaW_, 1.0f / std::sqrt(float(hd_))};
      gpu_.dispatch(pipe_.at("swa"), sp, heads_, M, 1);
      gpu_.barrier();
    }
    quant_only(mo, S + off_["aout"], M, S + off_["a_rec0"]);
    gpu_.barrier();
    gem_only(mo, S + off_["a_rec0"], M, S + off_["branch"], H_);
    gpu_.barrier();
    {
      ConvPush cp{S + off_["branch"], S + off_["delta"], addr_.at(p + "attention_conv.base_kernel"),
                  S + off_["x"], M, H_, 1u, 1u};
      gpu_.dispatch(pipe_.at("conv"), cp, (M * H_ + 255u) / 256u, 1, 1);
      gpu_.barrier();
    }
    // MLP dynamic 2-tap conv
    {
      RmsPush rp{S + off_["x"], addr_.at(p + "post_attention_layernorm.weight"), S + off_["norm"], 0ull, H_, 0u, eps_};
      gpu_.dispatch(pipe_.at("rms"), rp, M, 1, 1);
      gpu_.barrier();
      const auto &mkp = exl3_.at(p + "mlp_conv.kernel_projection");
      quant_only(mkp, S + off_["norm"], M, S + off_["a_rec0"]);
      gpu_.barrier();
      gem_only(mkp, S + off_["a_rec0"], M, S + off_["delta"], convDeltaDim);
      gpu_.barrier();
      ConvPush cp{S + off_["norm"], S + off_["delta"], addr_.at(p + "mlp_conv.base_kernel"),
                  S + off_["prep"], M, H_, 0u, 0u};
      gpu_.dispatch(pipe_.at("conv"), cp, (M * H_ + 255u) / 256u, 1, 1);
      gpu_.barrier();
    }
    const auto &mg = exl3_.at(p + "mlp.gate_proj");
    const auto &mu = exl3_.at(p + "mlp.up_proj");
    const auto &md = exl3_.at(p + "mlp.down_proj");
    quant_only(mg, S + off_["prep"], M, S + off_["a_rec0"]);
    quant_only(mu, S + off_["prep"], M, S + off_["a_rec1"]);
    gpu_.barrier();
    gem_only(mg, S + off_["a_rec0"], M, S + off_["mlp_gu"], 2u * F_, 0u, true);
    gem_only(mu, S + off_["a_rec1"], M, S + off_["mlp_gu"], 2u * F_, F_, true);
    gpu_.barrier();
    quant_only(md, S + off_["mlp_gu"], M, S + off_["a_rec0"], true, 2u * F_, true);
    gpu_.barrier();
    gem_only(md, S + off_["a_rec0"], M, S + off_["branch"], H_);
    gpu_.barrier();
    {
      ConvPush cp{S + off_["branch"], S + off_["delta"], addr_.at(p + "mlp_conv.base_kernel"),
                  S + off_["x"], M, H_, 1u, 1u};
      gpu_.dispatch(pipe_.at("conv"), cp, (M * H_ + 255u) / 256u, 1, 1);
      gpu_.barrier();
    }
  }

  // Final RMSNorm on rows 1..K + target EXL3 output head + topk16 + CandidateSelector gate
  {
    RmsPush rp{S + off_["x"] + uint64_t(H_) * 4ull, addr_.at("norm.weight"), S + off_["norm"], 0ull, H_, 0u, eps_};
    gpu_.dispatch(pipe_.at("rms"), rp, K, 1, 1);
    gpu_.barrier();
  }
  const uint64_t gateOff   = align256(uint64_t(M) * H_ * 4ull);
  const uint64_t scoresOff = gateOff + align256(uint64_t(M) * std::max(selRank_, 256u) * 4ull);
  const uint64_t idsOff    = scoresOff + align256(uint64_t(M) * 16ull * 4ull);

  Exl3Mat head{targetHeadCore_, targetHeadSuh_, targetHeadSvh_, targetHeadN_, H_, targetHeadBits_};
  quant_only(head, S + off_["norm"], K, S + off_["a_rec0"]);
  if (selPred_ && selSucc_ && selRank_ > 0u && addr_.count("candidate_selector.hidden_projection.weight")) {
    F16GemmPush gp{S + off_["norm"], addr_.at("candidate_selector.hidden_projection.weight"),
                   io_.address + gateOff, K, selRank_, H_, 0u};
    gpu_.dispatch(pipe_.at("f16gemm"), gp, selRank_ / 64u, 1u, 1u);
  }
  gpu_.barrier();
  gem_only(head, S + off_["a_rec0"], K, S + off_["draft_logits"], targetHeadN_, 0u, false);
  gpu_.barrier();
  Topk16Push tp{S + off_["draft_logits"], io_.address + scoresOff, io_.address + idsOff, targetVocab_, targetHeadN_};
  gpu_.dispatch(pipe_.at("topk16"), tp, K, 1, 1);
  gpu_.host_barrier();
  gpu_.submit_wait();

  const uint8_t *ioBase = static_cast<const uint8_t *>(io_.map);
  const float *gateHost   = reinterpret_cast<const float *>(ioBase + gateOff);
  const float *scoresHost = reinterpret_cast<const float *>(ioBase + scoresOff);
  const uint32_t *idsHost = reinterpret_cast<const uint32_t *>(ioBase + idsOff);

  std::vector<uint32_t> out(K);
  if (selPred_ && selSucc_ && selRank_ > 0u) {
    auto bf16f = [](uint16_t h) -> float {
      uint32_t u = uint32_t(h) << 16u;
      float f;
      std::memcpy(&f, &u, 4);
      return f;
    };
    uint32_t pred = anchorTok;
    std::vector<float> pg(selRank_);
    for (uint32_t r = 0; r < K; ++r) {
      const float *gRow = gateHost + uint64_t(r) * selRank_;
      const uint16_t *pRow = selPred_ + uint64_t(pred) * selRank_;
      for (uint32_t k = 0; k < selRank_; ++k) pg[k] = bf16f(pRow[k]) * gRow[k];
      uint32_t bestTok = idsHost[r * 16u];
      float bestSc = -1e30f;
      for (uint32_t c = 0; c < 16u; ++c) {
        uint32_t cid = idsHost[r * 16u + c];
        if (cid >= targetVocab_) continue;
        const uint16_t *sRow = selSucc_ + uint64_t(cid) * selRank_;
        float dot = 0.0f;
        for (uint32_t k = 0; k < selRank_; ++k) dot += pg[k] * bf16f(sRow[k]);
        float sc = scoresHost[r * 16u + c] + dot;
        if (sc > bestSc) { bestSc = sc; bestTok = cid; }
      }
      out[r] = bestTok;
      pred = bestTok;
    }
  } else {
    for (uint32_t r = 0; r < K; ++r) out[r] = idsHost[r * 16u];
  }
  static int dbgCnt = 0;
  if (const char *ed = std::getenv("ENGINE_QWEN4_DFLASH_DEBUG"); ed && ed[0] == '1' && dbgCnt < 6) {
    ++dbgCnt;
    std::fprintf(stderr, "q4df[%d] pos=%u K=%u anchor=%u out=[", dbgCnt, pos, K, anchorTok);
    for (uint32_t r = 0; r < K; ++r) std::fprintf(stderr, "%s%u(s=%.2f)", r ? "," : "", out[r], scoresHost[r * 16u]);
    std::fprintf(stderr, "] top0=[");
    for (uint32_t r = 0; r < K; ++r) std::fprintf(stderr, "%s%u", r ? "," : "", idsHost[r * 16u]);
    std::fprintf(stderr, "]\n");
  }
  return out;
}

} // namespace eng
