// Muse-Glimmer 1.5 dense EXL3 forward pass (52 layers: 39 SWA W=2048 + 13 Global NoPE).
// Optimized for Radeon 780M (gfx1103):
//   - Parallel multi-slot QKV+Gate and MLP Gate+Up quantization & GEMV/GEMM (eliminates 260 barriers/tok)
//   - Single-pass LDS EXL3 quantizer for K <= 8192 (H=6656, Q=4096)
//   - RESIDUAL=0 body GEMV (ENGINE_EXL3_RES=1 to override) + RESIDUAL=1 lm_head
//   - TM=128 / TM=64 RDNA3 WMMA EXL3 GEMM for all bitrates (2, 2.5, 3, 3.5, 4, 5, 6)
//   - 8-wave RDNA3 WMMA FlashAttention (glimmer_attn_fa.comp) for prefill T >= 16
#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstring>

namespace {

constexpr uint32_t kGlimmerChunkT = 1024u;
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
struct NormQuantPush {
  uint64_t x, wnorm;
  uint64_t suh0, suh1, suh2, suh3;
  uint64_t out0, out1, out2, out3;
  uint32_t K, outStride, offset;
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
struct Exl3GemvW16GuPush {
  uint64_t trellisG, a_recG, svhG;
  uint64_t trellisU, a_recU, svhU;
  uint64_t out_;
  uint32_t K, N, aStrideB, outStride;
};
struct Exl3Gemm16PpGuPush {
  uint64_t trellisG, a_recG, svhG;
  uint64_t trellisU, a_recU, svhU;
  uint64_t y;
  uint32_t K, N, T, aStrideB, yStride, pad0;
};
struct Exl3GemvBPush {
  uint64_t trellis, a_rec, svh, out_;
  uint32_t K, N, aStrideB, outStride, outColOff, T;
};
struct Exl3DeqPush {
  uint64_t trellis, outW;
  uint32_t K, N;
};
struct PrefillI8GemmPush {
  uint64_t w_i8, a_rec, svh, y;
  uint32_t K, N, T, aStrideB, yStride, yColOff;
};
struct Exl3Gemm256Push {
  uint64_t trellis, a_rec, svh, y;
  uint32_t K, N, T, aStrideB, yStride, yColOff;
};
struct Exl3GemmPush {
  uint64_t trellis, a_rec, svh, y, cnt, off, tiles;
  uint32_t K, N, expertStrideBytes, aStrideB, yStride, yColOff;
};
struct PostAddNqPush {
  uint64_t x, branch, wpost, wnext;
  uint64_t suh0, suh1, suh2, suh3;
  uint64_t out0, out1, out2, out3;
  uint32_t K, outStride;
  float postEps, nextEps;
};
struct AttnPrepPush {
  uint64_t qIn, kIn, vIn, qOut, kcache, vcache, treeDepths;
  uint32_t nh, nkv, pos0, kvStride, swaWindow;
  float eps, qkScale, ropeTheta;
};
struct AttnSplitPush {
  uint64_t qIn, kcache, vcache, partOut, partML, treeMaskAddr;
  uint32_t nh, nkv, pos0, kvStride, swaWindow, nSplits;
  float scale;
};
struct AttnMergePush {
  uint64_t partOut, partML, attnGate, out_;
  uint32_t nh, nSplits;
};
struct AttnFaPush {
  uint64_t qh, kcache, vcache, gate, out_, treeMaskAddr;
  uint32_t nh, nkv, pos0, kvStride, T, swaWindow;
  float scale;
};
static_assert(sizeof(AttnFaPush) == 80, "AttnFaPush size mismatch");
static_assert(offsetof(AttnFaPush, treeMaskAddr) == 40, "AttnFaPush treeMaskAddr offset");
static_assert(offsetof(AttnFaPush, nh) == 48, "AttnFaPush nh offset");
static_assert(offsetof(AttnFaPush, scale) == 72, "AttnFaPush scale offset");
struct KvCompactPush {
  uint64_t base, layerStrideBytes, pathPacked;
  uint32_t pos0, keep, nkv, kvStride, swaWindow, treeSize, hidden;
};
struct ArgmaxPush {
  uint64_t logits, outIds;
  uint32_t vocab, stride;
};
struct LazyScorePush {
  uint64_t qTail, kcache, outImp;
  uint32_t N, nTail, nh, nkv, kvStride, qFp16;
};
struct GatherRowsPush {
  uint64_t src, dst, idxAddr;
  uint32_t nKeep, H;
};
struct LogitCapPush {
  uint64_t x;
  uint32_t n, validVocab;
  float scale, cap;
};

static uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

static bool glimmer_body_res() {
  const char *e = std::getenv("ENGINE_EXL3_RES");
  return e && std::atoi(e) != 0;
}

static bool glimmer_env_flag(const char *name, bool defVal) {
  const char *e = std::getenv(name);
  if (!e || !*e) return defVal;
  return e[0] != '0';
}

static bool glimmer_use_w16() {
  static const bool v = glimmer_env_flag("ENGINE_GLIMMER_W16", true);
  return v;
}

static bool glimmer_use_b16() {
  static const bool v = glimmer_env_flag("ENGINE_GLIMMER_B16", true);
  return v;
}

static bool glimmer_tree_fa() {
  static const bool v = glimmer_env_flag("ENGINE_GLIMMER_TREE_FA", true);
  return v;
}

static bool glimmer_split16() {
  static const bool v = glimmer_env_flag("ENGINE_GLIMMER_SPLIT16", true);
  return v;
}
static bool glimmer_pp16() {
  static const bool v = glimmer_env_flag("ENGINE_GLIMMER_PP16", false);
  return v;
}
static bool glimmer_fused_gu() {
  static const bool v = glimmer_env_flag("ENGINE_GLIMMER_FUSED_GU", true);
  return v;
}

// Global KV format (13 global layers only; 39 SWA rings stay FP16):
//   0 = FP16 (256 B/row, default), 1 = Q8_0 (136 B/row), 2 = Q4_0 (72 B/row).
static uint32_t glimmer_global_kv_fmt() {
  static const uint32_t fmt = []() -> uint32_t {
    const char *q4 = std::getenv("ENGINE_GLIMMER_KV_Q4");
    if (q4 && std::atoi(q4) != 0) return 2u;
    const char *q8 = std::getenv("ENGINE_GLIMMER_KV_Q8");
    if (q8 && std::atoi(q8) != 0) return 1u;
    return 0u;
  }();
  return fmt;
}

static uint64_t glimmer_kv_row_bytes(uint32_t fmt) {
  return (fmt == 2u) ? 72ull : ((fmt == 1u) ? 136ull : 256ull);
}

static const char *glimmer_kv_sfx(uint32_t fmt) {
  return (fmt == 2u) ? "_q4" : ((fmt == 1u) ? "_q8" : "");
}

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

  pipe_["g_rms"]            = mk("rmsnorm", sizeof(RmsPush), {0u, 0u, 0u});
  pipe_["g_post_add"]       = mk("glimmer_postnorm_add", sizeof(PostNormAddPush));
  pipe_["g_quant_r0"]       = mk("glimmer_exl3_quant", sizeof(GlimmerQuantPush), {0u, 0u, 0u});
  pipe_["g_quant_r1"]       = mk("glimmer_exl3_quant", sizeof(GlimmerQuantPush), {0u, 0u, 1u});
  pipe_["g_quant_swig_r0"]  = mk("glimmer_exl3_quant", sizeof(GlimmerQuantPush), {1u, 0u, 0u});
  pipe_["g_quant_swig_r1"]  = mk("glimmer_exl3_quant", sizeof(GlimmerQuantPush), {1u, 0u, 1u});
  pipe_["g_quant_swig_h_r0"] = mk("glimmer_exl3_quant", sizeof(GlimmerQuantPush), {1u, 1u, 0u});
  pipe_["g_quant_h_r0"]      = mk("glimmer_exl3_quant", sizeof(GlimmerQuantPush), {0u, 1u, 0u});
  pipe_["g_nq1_r0"] = mk("glimmer_norm_quant", sizeof(NormQuantPush), {1u, 0u});
  pipe_["g_nq1_r1"] = mk("glimmer_norm_quant", sizeof(NormQuantPush), {1u, 1u});
  pipe_["g_nq2_r0"] = mk("glimmer_norm_quant", sizeof(NormQuantPush), {2u, 0u});
  pipe_["g_nq2_r1"] = mk("glimmer_norm_quant", sizeof(NormQuantPush), {2u, 1u});
  pipe_["g_nq4_r0"] = mk("glimmer_norm_quant", sizeof(NormQuantPush), {4u, 0u});
  pipe_["g_nq4_r1"] = mk("glimmer_norm_quant", sizeof(NormQuantPush), {4u, 1u});
  pipe_["g_panq2_r0"] = mk("glimmer_post_add_nq", sizeof(PostAddNqPush), {2u, 0u});
  pipe_["g_panq2_r1"] = mk("glimmer_post_add_nq", sizeof(PostAddNqPush), {2u, 1u});
  pipe_["g_panq4_r0"] = mk("glimmer_post_add_nq", sizeof(PostAddNqPush), {4u, 0u});
  pipe_["g_panq4_r1"] = mk("glimmer_post_add_nq", sizeof(PostAddNqPush), {4u, 1u});
  const uint32_t gKvFmt = glimmer_global_kv_fmt();
  if (gKvFmt != 0u && c.headDim != 128u)
    throw sq::Error("Glimmer quantized global KV requires headDim=128");
  auto add_kv_pipes = [&](uint32_t fmt) {
    const std::string sfx = glimmer_kv_sfx(fmt);
    pipe_["g_attn_prep" + sfx]         = mk("glimmer_attn_prep", sizeof(AttnPrepPush), {0u, 0u, fmt});
    pipe_["g_attn_prep_f16" + sfx]     = mk("glimmer_attn_prep", sizeof(AttnPrepPush), {1u, 0u, fmt});
    pipe_["g_attn_prep_abs" + sfx]     = mk("glimmer_attn_prep", sizeof(AttnPrepPush), {0u, 1u, fmt});
    pipe_["g_attn_prep_abs_f16" + sfx] = mk("glimmer_attn_prep", sizeof(AttnPrepPush), {1u, 1u, fmt});
    pipe_["g_lazy_score" + sfx]        = mk("glimmer_lazy_score", sizeof(LazyScorePush), {fmt});
    pipe_["g_attn_split" + sfx]        = mk("glimmer_attn_split", sizeof(AttnSplitPush), {fmt, 8u, 256u});
    pipe_["g_attn_split16" + sfx]      = mk("glimmer_attn_split", sizeof(AttnSplitPush), {fmt, 16u, 512u});
    pipe_["g_kv_compact_kv" + sfx]     = mk("glimmer_kv_compact", sizeof(KvCompactPush), {0u, fmt});
  };
  add_kv_pipes(0u);
  if (gKvFmt != 0u) add_kv_pipes(gKvFmt);
  pipe_["g_gather_rows"]        = mk("glimmer_gather_rows", sizeof(GatherRowsPush));
  pipe_["g_attn_merge"]         = mk("glimmer_attn_merge", sizeof(AttnMergePush));
  pipe_["g_logit_cap"]          = mk("glimmer_logit_cap", sizeof(LogitCapPush));
  pipe_["g_argmax"]             = mk("glimmer_argmax", sizeof(ArgmaxPush));
  pipe_["g_kv_compact_taps"]    = mk("glimmer_kv_compact", sizeof(KvCompactPush), {1u, 0u});

  for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
    const std::string bs = std::to_string(b);
    pipe_["g_gemv_r0_" + bs]        = mk("exl3_gemv", sizeof(Exl3GemvPush), {b, 0u, 0u, 1u});
    pipe_["g_gemv_r1_" + bs]        = mk("exl3_gemv", sizeof(Exl3GemvPush), {b, 1u, 0u, 1u});
    pipe_["g_gemvw_r0_" + bs]       = mk("exl3_gemv_w16", sizeof(Exl3GemvPush), {b, 0u, 0u, 1u, 1u});
    pipe_["g_gemvw_r1_" + bs]       = mk("exl3_gemv_w16", sizeof(Exl3GemvPush), {b, 1u, 0u, 1u, 1u});
    if (b == 2u || b == 3u) {
      pipe_["g_gemvw_gu_r0_" + bs]    = mk("exl3_gemv_w16_gu", sizeof(Exl3GemvW16GuPush), {b, 0u});
      pipe_["g_gemvw_gu_r1_" + bs]    = mk("exl3_gemv_w16_gu", sizeof(Exl3GemvW16GuPush), {b, 1u});
    }
    pipe_["g_gemvb8_" + bs]         = mk("glimmer_exl3_gemv_b", sizeof(Exl3GemvBPush), {b, 8u, 0u});
    pipe_["g_gemvb8_h_" + bs]       = mk("glimmer_exl3_gemv_b", sizeof(Exl3GemvBPush), {b, 8u, 1u});
    pipe_["g_gemvb16_t2_r0_" + bs]  = mk("glimmer_exl3_gemv_b16", sizeof(Exl3GemvBPush), {b, 2u, 0u, 0u, 1u, 2u});
    pipe_["g_gemvb16_t2_r1_" + bs]  = mk("glimmer_exl3_gemv_b16", sizeof(Exl3GemvBPush), {b, 2u, 0u, 1u, 1u, 2u});
    pipe_["g_gemvb16_t3_r0_" + bs]  = mk("glimmer_exl3_gemv_b16", sizeof(Exl3GemvBPush), {b, 3u, 0u, 0u, 1u, 2u});
    pipe_["g_gemvb16_t3_r1_" + bs]  = mk("glimmer_exl3_gemv_b16", sizeof(Exl3GemvBPush), {b, 3u, 0u, 1u, 1u, 2u});
    pipe_["g_gemvb16_t4_r0_" + bs]  = mk("glimmer_exl3_gemv_b16", sizeof(Exl3GemvBPush), {b, 4u, 0u, 0u, 1u, 2u});
    pipe_["g_gemvb16_t4_r1_" + bs]  = mk("glimmer_exl3_gemv_b16", sizeof(Exl3GemvBPush), {b, 4u, 0u, 1u, 1u, 2u});
  }
  if (gpu_.info().cooperativeMatrix) {
    pipe_["g_attn_fa"] = mk("glimmer_attn_fa", sizeof(AttnFaPush), {0u});
    if (gKvFmt != 0u)
      pipe_[std::string("g_attn_fa") + glimmer_kv_sfx(gKvFmt)] = mk("glimmer_attn_fa", sizeof(AttnFaPush), {gKvFmt});
    pipe_["g_prefill_i8"]   = mk("glimmer_prefill_i8gemm", sizeof(PrefillI8GemmPush), {0u});
    pipe_["g_prefill_i8_h"] = mk("glimmer_prefill_i8gemm", sizeof(PrefillI8GemmPush), {1u});
    for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
      pipe_["g_gemm16_" + std::to_string(b)]    = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, 16u, 0u});
      pipe_["g_gemm16_h_" + std::to_string(b)]  = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, 16u, 1u});
      pipe_["g_gemm16pp_" + std::to_string(b)]  = mk("glimmer_exl3_gemm16_pp", sizeof(Exl3Gemm256Push), {b, 0u});
      pipe_["g_gemm16pp_h_" + std::to_string(b)] = mk("glimmer_exl3_gemm16_pp", sizeof(Exl3Gemm256Push), {b, 1u});
      if (b == 2u || b == 3u)
        pipe_["g_gemm16pp_gu_" + std::to_string(b)] = mk("glimmer_exl3_gemm16_pp_gu", sizeof(Exl3Gemm16PpGuPush), {b});
      pipe_["g_gemm32pp_" + std::to_string(b)]  = mk("glimmer_exl3_gemm32_pp", sizeof(Exl3Gemm256Push), {b, 0u});
      pipe_["g_gemm32pp_h_" + std::to_string(b)] = mk("glimmer_exl3_gemm32_pp", sizeof(Exl3Gemm256Push), {b, 1u});
      pipe_["g_gemm32_" + std::to_string(b)]    = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, 32u, 0u});
      pipe_["g_gemm32_h_" + std::to_string(b)]  = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, 32u, 1u});
      pipe_["g_gemm64_" + std::to_string(b)]    = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, 64u, 0u});
      pipe_["g_gemm128_" + std::to_string(b)]   = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, 128u, 0u});
      pipe_["g_gemm64_h_" + std::to_string(b)]  = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, 64u, 1u});
      pipe_["g_gemm128_h_" + std::to_string(b)] = mk("exl3_gemm", sizeof(Exl3GemmPush), {b, 128u, 1u});
      pipe_["g_gemm256_" + std::to_string(b)]   = mk("glimmer_exl3_gemm256", sizeof(Exl3Gemm256Push), {b, 0u});
      pipe_["g_gemm256_h_" + std::to_string(b)] = mk("glimmer_exl3_gemm256", sizeof(Exl3Gemm256Push), {b, 1u});
      pipe_["g_deq_i8_" + std::to_string(b)]    = mk("glimmer_exl3_dequant_i8", sizeof(Exl3DeqPush), {b});
    }
  }

  glimmer_upload_weights();

  glimmerSwaLayers_ = 0;
  glimmerFullLayers_ = 0;
  glimmerKvIdx_.resize(c.layers);
  glimmerLayerKvLen_.assign(c.layers, 0u);
  for (uint32_t L = 0; L < c.layers; ++L) {
    if (c.fullAttention[L]) glimmerKvIdx_[L] = glimmerFullLayers_++;
    else glimmerKvIdx_[L] = glimmerSwaLayers_++;
  }

  const uint64_t swaLayerBytes = uint64_t(2u) * c.kvHeads * c.swaWindow * c.headDim * 2ull;
  const uint64_t fullLayerBytes = uint64_t(2u) * c.kvHeads * opt_.capacity * glimmer_kv_row_bytes(gKvFmt);
  if (glimmerSwaLayers_ > 0) {
    kv_ = gpu_.alloc(uint64_t(glimmerSwaLayers_) * swaLayerBytes, "glimmer_kv_swa");
    gpu_.fill_zero(kv_);
  }
  if (glimmerFullLayers_ > 0) {
    vk::Buffer bFull = gpu_.alloc(uint64_t(glimmerFullLayers_) * fullLayerBytes, "glimmer_kv_full");
    gpu_.fill_zero(bFull);
    kvExtra_.push_back(std::move(bFull));
  }

  const uint32_t maxK = std::max({H, Q, F});
  const uint32_t aStrideMax = 16u + maxK; // T>=8 uses RESIDUAL=0; T<8 RESIDUAL=1 fits easily in ChunkT*aStrideMax
  const uint32_t aStrideH = 16u + H;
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
  bump("mlp_gu",   uint64_t(kGlimmerChunkT) * (2ull * F) * 2ull);
  // 4 parallel activation record slots for Q, K, V, AttnGate (and MLP Gate, Up) + large slot 0 for mlp_down
  bump("a_rec0",   uint64_t(kGlimmerChunkT) * aStrideMax);
  bump("a_rec1",   uint64_t(kGlimmerChunkT) * aStrideH);
  bump("a_rec2",   uint64_t(kGlimmerChunkT) * aStrideH);
  bump("a_rec3",   uint64_t(kGlimmerChunkT) * aStrideH);
  bump("part_out", uint64_t(32u) * c.heads * kGlimmerMaxSplits * c.headDim * 4ull);
  bump("part_ml",  uint64_t(32u) * c.heads * kGlimmerMaxSplits * 8ull);
  bump("gemm_cnt", 16ull);
  bump("gemm_off", 16ull);
  bump("tree_mask", 256ull);
  bump("tree_depth", 64ull);
  bump("tree_path", 64ull);
  bump("lazy_pos", uint64_t(kGlimmerChunkT) * 4ull);
  bump("deq_w", uint64_t(F) * uint64_t(H));
  scratch_ = gpu_.alloc(cur, "glimmer_scratch");

  const uint64_t embBytes = align256(uint64_t(kGlimmerChunkT) * H * 4ull);
  ioLogitsOff_ = embBytes;
  const uint64_t logitsBytes = align256(uint64_t(glimmerHeadN_) * 4ull);
  io_ = gpu_.alloc_host(embBytes + logitsBytes, "glimmer_io");
  glimmerArgmaxOff_ = align256(32ull * uint64_t(glimmerHeadN_) * 4ull);
  glimmerVerifyLogits_ = gpu_.alloc_host(glimmerArgmaxOff_ + 256ull, "glimmer_verify_logits");
  glimmerTaps_ = gpu_.alloc(align256(5ull * uint64_t(kGlimmerChunkT) * H * 4ull), "glimmer_taps");

  if (!opt_.draft.empty()) {
    const sq::Weight &hw = ck_.weight("text.output_head");
    glimmerDflash_ = std::make_unique<GlimmerDFlash>(
        gpu_, ck_, opt_.draft, spv,
        addr(hw.core), addr(hw.suh), addr(hw.svh), hw.exl3Bits, glimmerHeadN_,
        glimmerVerifyLogits_);
  }
  if (glimmer_env_flag("ENGINE_GLIMMER_HEAD_PROXY", true)) {
    const auto &hw = ck_.weight("text.output_head");
    if (hw.exl3Bits >= 4u) {
      float delta = 6.0f;
      if (const char *dv = std::getenv("ENGINE_HEAD_PROXY_DELTA"); dv && *dv)
        delta = std::max(0.5f, std::strtof(dv, nullptr));
      uint32_t maxBlk = 128u;
      if (const char *mv = std::getenv("ENGINE_HEAD_PROXY_MAX_BLOCKS"); mv && *mv)
        maxBlk = std::max(1u, uint32_t(std::strtoul(mv, nullptr, 10)));
      glimmerHeadProxy_.init(gpu_, spv, addr(hw.core), addr(hw.svh),
                             H, glimmerHeadN_, hw.exl3Bits, delta, maxBlk);
    }
  }
  pos_ = 0;
  lastLogits_.clear();

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const char *fullKvName = (gKvFmt == 2u) ? "q4" : ((gKvFmt == 1u) ? "q8" : "fp16");
  std::fprintf(stderr,
               "glimmer: ready (%u layers = %u SWA[%u] + %u Global[%u,%s], hidden=%u, ff=%u, headN=%u, res=%d, w16=%d, b16=%d, treeFa=%d, split16=%d, GPU=%.2f GiB) in %.2f s\n",
               c.layers, glimmerSwaLayers_, c.swaWindow, glimmerFullLayers_, opt_.capacity, fullKvName, H, F, glimmerHeadN_,
               glimmer_body_res() ? 1 : 0, glimmer_use_w16() ? 1 : 0, glimmer_use_b16() ? 1 : 0,
               glimmer_tree_fa() ? 1 : 0, glimmer_split16() ? 1 : 0,
               double(gpu_.allocated()) / (1024.0 * 1024.0 * 1024.0), sec);
}

void Model::glimmer_upload_weights() {
  const auto &c = ck_.config();
  struct Item {
    std::string key;
    const uint8_t *src = nullptr;
    uint64_t size = 0;
    std::vector<uint8_t> owned;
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

  constexpr uint64_t kMaxArena = 1024ull * 1024ull * 1024ull;
  struct Placement { size_t itemIdx, arenaIdx; uint64_t offset; };
  std::vector<uint64_t> arenaSizes;
  std::vector<Placement> placements;
  placements.reserve(items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    uint64_t sz = align256(items[i].size);
    if (arenaSizes.empty() || arenaSizes.back() + sz > kMaxArena) arenaSizes.push_back(0);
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
  std::fill(glimmerLayerKvLen_.begin(), glimmerLayerKvLen_.end(), 0u);
  pos_ = 0;
  lastLogits_.clear();
  if (kv_.buffer) gpu_.fill_zero(kv_);
  if (glimmerDflash_) glimmerDflash_->reset();
  for (auto &b : kvExtra_) gpu_.fill_zero(b);
}

void Model::glimmer_quant_only(const std::string &wname, uint64_t inAddr, uint32_t T, uint64_t recAddr,
                               bool useRes, bool swiglu, uint32_t inStride, bool inFp16) {
  const sq::Weight &w = ck_.weight(wname);
  const uint32_t K = uint32_t(w.k);
  const uint32_t xStride = inStride ? inStride : (swiglu ? (2u * K) : K);
  const uint32_t aStrideB = 16u + (useRes ? (2u * K) : K);
  const char *qPipe = inFp16 ? (swiglu ? "g_quant_swig_h_r0" : "g_quant_h_r0")
                             : (swiglu ? (useRes ? "g_quant_swig_r1" : "g_quant_swig_r0")
                                       : (useRes ? "g_quant_r1" : "g_quant_r0"));
  GlimmerQuantPush qp{inAddr, addr(w.suh), recAddr, K, xStride, aStrideB, 0u};
  gpu_.dispatch(pipe_.at(qPipe), qp, T, 1, 1);
}

void Model::glimmer_gem_only(const std::string &wname, uint64_t recAddr, uint32_t T, uint64_t outAddr,
                             uint32_t outStride, uint32_t outColOff, bool useRes, bool outFp16) {
  const sq::Weight &w = ck_.weight(wname);
  const uint32_t K = uint32_t(w.k);
  const uint32_t N = (wname == "text.output_head") ? glimmerHeadN_ : uint32_t(w.n);
  const uint32_t aStrideB = 16u + (useRes ? (2u * K) : K);
  const std::string bs = std::to_string(w.exl3Bits);
  if (wname == "text.output_head" && glimmerHeadProxy_.ready &&
      T >= 1u && T <= sq::Exl3HeadProxy::MAX_BATCH_T && useRes && !outFp16 && outColOff == 0u) {
    glimmerHeadProxy_.record(gpu_, addr(w.core), addr(w.svh), recAddr, outAddr, aStrideB, outStride, T);
    return;
  }
  const std::string pfx128 = outFp16 ? "g_gemm128_h_" : "g_gemm128_";
  const std::string pfx64  = outFp16 ? "g_gemm64_h_"  : "g_gemm64_";
  const std::string pfx16  = outFp16 ? "g_gemm16_h_"  : "g_gemm16_";
  const std::string pfx32  = outFp16 ? "g_gemm32_h_"  : "g_gemm32_";
  const std::string pfxb = outFp16 ? "g_gemvb8_h_" : "g_gemvb8_";
  if (T >= 2u && T <= 3u && glimmer_use_b16() && !outFp16) {
    const std::string kB16 = (T == 2u ? "g_gemvb16_t2_" : "g_gemvb16_t3_") + std::string(useRes ? "r1_" : "r0_") + bs;
    Exl3GemvBPush bp{addr(w.core), recAddr, addr(w.svh), outAddr,
                     K, N, aStrideB, outStride, outColOff, T};
    gpu_.dispatch(pipe_.at(kB16), bp, N / 128u, 1u, 1u);
  } else if (!useRes && T >= 2u && T <= 3u && pipe_.count(pfxb + bs)) {
    Exl3GemvBPush bp{addr(w.core), recAddr, addr(w.svh), outAddr,
                     K, N, aStrideB, outStride, outColOff, T};
    gpu_.dispatch(pipe_.at(pfxb + bs), bp, N / 128u, 1u, 1u);
  } else if (!useRes && T >= 4u && T <= 16u && pipe_.count((outFp16 ? "g_gemm16pp_h_" : "g_gemm16pp_") + bs) &&
             glimmer_pp16()) {
    Exl3Gemm256Push gp{addr(w.core), recAddr, addr(w.svh), outAddr,
                       K, N, T, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at((outFp16 ? "g_gemm16pp_h_" : "g_gemm16pp_") + bs), gp, N / 128u, 1u, 1u);
  } else if (T >= 4u && T <= 16u && pipe_.count(pfx16 + bs)) {
    Exl3GemmPush mp{addr(w.core), recAddr, addr(w.svh), outAddr,
                    scratch_.address + off_["gemm_cnt"], scratch_.address + off_["gemm_off"], 0ull,
                    K, N, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at(pfx16 + bs), mp, N / 128u, 1u, 1u);
  } else if (!useRes && T >= 17u && T <= 32u && pipe_.count((outFp16 ? "g_gemm32pp_h_" : "g_gemm32pp_") + bs)) {
    Exl3Gemm256Push g2{addr(w.core), recAddr, addr(w.svh), outAddr,
                       K, N, T, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at((outFp16 ? "g_gemm32pp_h_" : "g_gemm32pp_") + bs), g2, N / 128u, 1u, 1u);
  } else if (T >= 17u && T <= 32u && pipe_.count(pfx32 + bs)) {
    Exl3GemmPush mp{addr(w.core), recAddr, addr(w.svh), outAddr,
                    scratch_.address + off_["gemm_cnt"], scratch_.address + off_["gemm_off"], 0ull,
                    K, N, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at(pfx32 + bs), mp, N / 128u, 1u, 1u);
  } else if (!useRes && T >= 512u && uint64_t(K) * uint64_t(N) <= uint64_t(ck_.config().sharedFf) * uint64_t(ck_.config().hidden) &&
             pipe_.count("g_deq_i8_" + bs) && pipe_.count(outFp16 ? "g_prefill_i8_h" : "g_prefill_i8") &&
             (std::getenv("ENGINE_GLIMMER_DEQ_PREFILL") && std::getenv("ENGINE_GLIMMER_DEQ_PREFILL")[0] == '1')) {
    Exl3DeqPush dp{addr(w.core), scratch_.address + off_["deq_w"], K, N};
    gpu_.dispatch(pipe_.at("g_deq_i8_" + bs), dp, N / 128u, K / 64u, 1u);
    gpu_.barrier();
    PrefillI8GemmPush pp{scratch_.address + off_["deq_w"], recAddr, addr(w.svh), outAddr,
                         K, N, T, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at(outFp16 ? "g_prefill_i8_h" : "g_prefill_i8"), pp, N / 128u, (T + 127u) / 128u, 1u);
    gpu_.barrier();
  } else if (!useRes && T >= 192u && pipe_.count((outFp16 ? "g_gemm256_h_" : "g_gemm256_") + bs) &&
             (!std::getenv("ENGINE_GLIMMER_GEMM256") || std::getenv("ENGINE_GLIMMER_GEMM256")[0] != '0')) {
    Exl3Gemm256Push g2{addr(w.core), recAddr, addr(w.svh), outAddr,
                       K, N, T, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at((outFp16 ? "g_gemm256_h_" : "g_gemm256_") + bs), g2, N / 128u, (T + 255u) / 256u, 1u);
  } else if (T > 64u && pipe_.count(pfx128 + bs)) {
    Exl3GemmPush mp{addr(w.core), recAddr, addr(w.svh), outAddr,
                    scratch_.address + off_["gemm_cnt"], scratch_.address + off_["gemm_off"], 0ull,
                    K, N, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at(pfx128 + bs), mp, N / 128u, (T + 127u) / 128u, 1u);
  } else if (T >= 8u && pipe_.count(pfx64 + bs)) {
    Exl3GemmPush mp{addr(w.core), recAddr, addr(w.svh), outAddr,
                    scratch_.address + off_["gemm_cnt"], scratch_.address + off_["gemm_off"], 0ull,
                    K, N, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at(pfx64 + bs), mp, N / 128u, (T + 63u) / 64u, 1u);
  } else if (T == 4u && glimmer_use_b16() && !outFp16) {
    const std::string kB16 = std::string("g_gemvb16_t4_") + (useRes ? "r1_" : "r0_") + bs;
    Exl3GemvBPush bp{addr(w.core), recAddr, addr(w.svh), outAddr,
                     K, N, aStrideB, outStride, outColOff, T};
    gpu_.dispatch(pipe_.at(kB16), bp, N / 128u, 1u, 1u);
  } else {
    const bool useW16 = (T == 1u) && glimmer_use_w16() && ((w.exl3Bits != 5u && w.exl3Bits != 6u) || N <= 1536u);
    const char *pfx = useW16 ? (useRes ? "g_gemvw_r1_" : "g_gemvw_r0_")
                             : (useRes ? "g_gemv_r1_"  : "g_gemv_r0_");
    Exl3GemvPush vp{addr(w.core), recAddr, addr(w.svh), outAddr, 0ull,
                    K, N, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at(std::string(pfx) + bs), vp, N / 128u, T, 1u);
  }
}

void Model::glimmer_linear(const std::string &wname, uint64_t inAddr, uint32_t T, uint64_t outAddr,
                           uint32_t outStride, uint32_t outColOff, bool swiglu, uint32_t inStride,
                           bool forceRes) {
  const bool useRes = forceRes || (T < 8u && glimmer_body_res());
  const uint64_t recAddr = scratch_.address + off_["a_rec0"];
  glimmer_quant_only(wname, inAddr, T, recAddr, useRes, swiglu, inStride);
  gpu_.barrier();
  glimmer_gem_only(wname, recAddr, T, outAddr, outStride, outColOff, useRes);
}

void Model::glimmer_forward_chunk(const uint32_t *tokens, uint32_t T, bool computeLogits,
                                  bool allLogits, bool advancePos, bool captureTaps,
                                  const uint8_t *treeDepths, const uint32_t *treeMasks,
                                  uint32_t layerStart, uint32_t layerEnd,
                                  const vk::Buffer *extInBuf, uint64_t extInOff,
                                  const vk::Buffer *extOutBuf, uint64_t extOutOff,
                                  const uint32_t *absPos,
                                  uint64_t lazyScoreOut, uint32_t lazyScoreN, uint32_t lazyScoreTail,
                                  uint32_t tapTailN, bool skipLogitCap) {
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
  const uint32_t gKvFmt = glimmer_global_kv_fmt();
  const uint64_t fullRowBytes = glimmer_kv_row_bytes(gKvFmt);
  const uint64_t swaLayerBytes = uint64_t(2u) * c.kvHeads * c.swaWindow * c.headDim * 2ull;
  const uint64_t fullLayerBytes = uint64_t(2u) * c.kvHeads * opt_.capacity * fullRowBytes;
  const bool bodyRes = (T < 8u) && glimmer_body_res();
  const bool useFa = ((treeMasks == nullptr) || glimmer_tree_fa()) && (T >= 8u) && pipe_.count("g_attn_fa") && ((c.heads / c.kvHeads) % 4u == 0u);

  const uint32_t LEnd = (layerEnd == 0u || layerEnd > c.layers) ? c.layers : layerEnd;
  if (extInBuf == nullptr) {
    float *embDst = reinterpret_cast<float *>(io_.map);
    for (uint32_t t = 0; t < T; ++t) {
      if (!ck_.embed_exl3(tokens[t], embDst + uint64_t(t) * H))
        throw sq::Error("Glimmer embed_exl3 failed for token " + std::to_string(tokens[t]));
    }
  }

  if (T >= 4u) {
    uint32_t zero = 0u;
    gpu_.upload(scratch_, off_["gemm_cnt"], &T, 4);
    gpu_.upload(scratch_, off_["gemm_off"], &zero, 4);
  }
  if (treeMasks != nullptr) {
    gpu_.upload(scratch_, off_["tree_mask"], treeMasks, size_t(T) * sizeof(uint32_t));
  }
  if (treeDepths != nullptr) {
    gpu_.upload(scratch_, off_["tree_depth"], treeDepths, size_t(T) * sizeof(uint8_t));
  }
  bool anyKvMismatch = false;
  if (absPos != nullptr) {
    gpu_.upload(scratch_, off_["lazy_pos"], absPos, size_t(T) * sizeof(uint32_t));
  } else {
    for (uint32_t L = layerStart; L < LEnd; ++L) {
      if (glimmerLayerKvLen_[L] != pos0) { anyKvMismatch = true; break; }
    }
    if (anyKvMismatch) {
      std::vector<uint32_t> decPos(T);
      for (uint32_t t = 0; t < T; ++t) decPos[t] = pos0 + (treeDepths ? uint32_t(treeDepths[t]) : t);
      gpu_.upload(scratch_, off_["lazy_pos"], decPos.data(), size_t(T) * sizeof(uint32_t));
    }
  }

  gpu_.begin();
  if (extInBuf != nullptr) {
    gpu_.copy(*extInBuf, extInOff, scratch_, off_["x"], uint64_t(T) * H * 4ull);
    gpu_.barrier();
  } else {
    gpu_.copy(io_, 0, scratch_, off_["x"], uint64_t(T) * H * 4ull);
    gpu_.barrier();
    RmsPush rp{S + off_["x"], 0ull, S + off_["x"], 0ull, H, 0u, c.eps};
    gpu_.dispatch(pipe_.at("g_rms"), rp, T, 1, 1);
    gpu_.barrier();
  }

  bool pa2FusedIntoNext = false;
  for (uint32_t L = layerStart; L < LEnd; ++L) {
    const std::string pm = "text/layers/" + std::to_string(L) + "/";
    const std::string sh = "text.layers." + std::to_string(L) + ".";
    if (T >= 256u && L > 0u && (L % 13u) == 0u) {
      gpu_.submit_wait();
      gpu_.begin();
    }
    const bool isFull = c.fullAttention[L];
    const uint32_t kvIdx = glimmerKvIdx_[L];
    const uint32_t kvStride = isFull ? opt_.capacity : c.swaWindow;
    const uint32_t swaW = isFull ? 0u : c.swaWindow;
    const uint32_t kvFmt = isFull ? gKvFmt : 0u;
    const char *kvSfx = glimmer_kv_sfx(kvFmt);
    const uint64_t rowBytes = isFull ? fullRowBytes : (uint64_t(c.headDim) * 2ull);
    const uint64_t kvLayerBase = isFull ? (kvExtra_[0].address + uint64_t(kvIdx) * fullLayerBytes)
                                        : (kv_.address + uint64_t(kvIdx) * swaLayerBytes);
    const uint64_t kCacheAddr = kvLayerBase;
    const uint64_t vCacheAddr = kvLayerBase + uint64_t(c.kvHeads) * kvStride * rowBytes;

    // 1+2. Fused Pre-attention RMSNorm (1 + w) + 4-way EXL3 Quant (skipped if fused into prev layer's post_add!)
    if (!pa2FusedIntoNext) {
      const uint32_t aStrideB = 16u + (bodyRes ? (2u * H) : H);
      NormQuantPush nq{
        S + off_["x"], addr(ck_.param_tensor(pm + "input_layernorm")),
        addr(ck_.weight(sh + "attn_q").suh), addr(ck_.weight(sh + "attn_k").suh),
        addr(ck_.weight(sh + "attn_v").suh), addr(ck_.weight(sh + "attn_gate").suh),
        S + off_["a_rec0"], S + off_["a_rec1"], S + off_["a_rec2"], S + off_["a_rec3"],
        H, aStrideB, 1u, c.eps
      };
      gpu_.dispatch(pipe_.at(bodyRes ? "g_nq4_r1" : "g_nq4_r0"), nq, T, 1, 1);
      gpu_.barrier();
    }
    pa2FusedIntoNext = false;
    glimmer_gem_only(sh + "attn_q",    S + off_["a_rec0"], T, S + off_["q"],     Q,  0u, bodyRes);
    glimmer_gem_only(sh + "attn_k",    S + off_["a_rec1"], T, S + off_["k"],     KV, 0u, bodyRes);
    glimmer_gem_only(sh + "attn_v",    S + off_["a_rec2"], T, S + off_["v"],     KV, 0u, bodyRes);
    glimmer_gem_only(sh + "attn_gate", S + off_["a_rec3"], T, S + off_["agate"], Q,  0u, bodyRes);
    gpu_.barrier();

    const uint32_t lPos0 = glimmerLayerKvLen_[L];
    const bool useAbsPos = (absPos != nullptr) || (lPos0 != pos0);
    // 3. QK-norm + conditional split-half RoPE + KV cache store
    {
      uint64_t depthArg = useAbsPos ? (S + off_["lazy_pos"]) : (treeDepths ? (S + off_["tree_depth"]) : 0ull);
      AttnPrepPush pp{S + off_["q"], S + off_["k"], S + off_["v"], S + off_["q_rot"],
                      kCacheAddr, vCacheAddr, depthArg, c.heads, c.kvHeads, lPos0, kvStride, swaW,
                      c.eps, c.qkScaleFactor, c.layerRopeTheta[L]};
      const std::string prepPipe = std::string(useAbsPos ? (useFa ? "g_attn_prep_abs_f16" : "g_attn_prep_abs")
                                                         : (useFa ? "g_attn_prep_f16" : "g_attn_prep")) + kvSfx;
      gpu_.dispatch(pipe_.at(prepPipe), pp, c.heads + 2u * c.kvHeads, T, 1);
      gpu_.barrier();
      if (lazyScoreOut != 0ull && L == LEnd - 1u && lazyScoreN > 0u && lazyScoreTail > 0u) {
        uint32_t nTail = std::min(lazyScoreTail, T);
        uint64_t qTailAddr = S + off_["q_rot"] + uint64_t(T - nTail) * uint64_t(Q) * (useFa ? 2ull : 4ull);
        LazyScorePush lp{qTailAddr, kCacheAddr, lazyScoreOut,
                         lazyScoreN, nTail, c.heads, c.kvHeads, kvStride, useFa ? 1u : 0u};
        gpu_.dispatch(pipe_.at(std::string("g_lazy_score") + kvSfx), lp, (lazyScoreN + 3u) / 4u, 1u, 1u);
        gpu_.barrier();
      }
    }

    // 4. Attention + fused sigmoid(attn_gate)
    if (useFa) {
      AttnFaPush fp{S + off_["q_rot"], kCacheAddr, vCacheAddr, S + off_["agate"], S + off_["aout"],
                    treeMasks ? (S + off_["tree_mask"]) : 0ull,
                    c.heads, c.kvHeads, lPos0, kvStride, T, swaW, 1.0f / std::sqrt(float(c.headDim))};
      uint32_t gGroups = (c.heads / c.kvHeads) / 4u;
      gpu_.dispatch(pipe_.at(std::string("g_attn_fa") + kvSfx), fp, (T + 31u) / 32u, c.kvHeads * gGroups, 1u);
      gpu_.barrier();
    } else {
      uint32_t nSplits = 1u;
      {
        uint32_t effLen = isFull ? (lPos0 + T) : std::min(lPos0 + T, c.swaWindow);
        if (T == 1u) {
          if (effLen >= 512u) nSplits = std::min(kGlimmerMaxSplits, (effLen + 255u) / 256u);
        } else if (effLen >= 1024u) {
          // Parallelize long-context KV scan across CUs for PASTree verify (T=2..32).
          uint32_t maxTrSplits = (effLen >= 4096u) ? 8u : 4u;
          nSplits = std::min(std::min(kGlimmerMaxSplits, maxTrSplits), (effLen + 511u) / 512u);
        }
      }
      AttnSplitPush sp{S + off_["q_rot"], kCacheAddr, vCacheAddr,
                       S + off_["part_out"], S + off_["part_ml"],
                       treeMasks ? (S + off_["tree_mask"]) : 0ull,
                       c.heads, c.kvHeads, lPos0, kvStride, swaW, nSplits,
                       1.0f / std::sqrt(float(c.headDim))};
      const uint32_t G = c.heads / c.kvHeads;
      const bool useSplit16 = (T == 1u) && glimmer_split16() && (G >= 16u) && ((G % 16u) == 0u);
      const uint32_t gBlocks = useSplit16 ? std::max(1u, G / 16u) : std::max(1u, G / 8u);
      const std::string splitPipe = std::string(useSplit16 ? "g_attn_split16" : "g_attn_split") + kvSfx;
      gpu_.dispatch(pipe_.at(splitPipe), sp, nSplits, c.kvHeads * gBlocks, T);
      gpu_.barrier();
      AttnMergePush mp{S + off_["part_out"], S + off_["part_ml"],
                       S + off_["agate"], S + off_["aout"], c.heads, nSplits};
      gpu_.dispatch(pipe_.at("g_attn_merge"), mp, c.heads, T, 1);
      gpu_.barrier();
    }

    // 5. O-proj + post_attention_layernorm (eps = postNormEps, 1 + w) + residual add
    glimmer_linear(sh + "attn_o", S + off_["aout"], T, S + off_["branch"], H);
    gpu_.barrier();
    // 5b+6. Fused post_attention_layernorm + residual add + pre_feedforward_layernorm + 2-way Gate/Up Quant
    {
      const uint32_t aStrideB = 16u + (bodyRes ? (2u * H) : H);
      PostAddNqPush panq{
        S + off_["x"], S + off_["branch"],
        addr(ck_.param_tensor(pm + "post_attention_layernorm")),
        addr(ck_.param_tensor(pm + "pre_feedforward_layernorm")),
        addr(ck_.weight(sh + "mlp_gate").suh), addr(ck_.weight(sh + "mlp_up").suh), 0ull, 0ull,
        S + off_["a_rec0"], S + off_["a_rec1"], 0ull, 0ull,
        H, aStrideB, c.postNormEps, c.eps
      };
      gpu_.dispatch(pipe_.at(bodyRes ? "g_panq2_r1" : "g_panq2_r0"), panq, T, 1, 1);
      gpu_.barrier();
    }
    const bool mlpFp16 = (T >= 4u) && gpu_.info().cooperativeMatrix;
    const sq::Weight &wg = ck_.weight(sh + "mlp_gate");
    const sq::Weight &wu = ck_.weight(sh + "mlp_up");
    const uint32_t gBits = wg.exl3Bits;
    const bool canFusedGuT1 = glimmer_fused_gu() && (T == 1u) && (gBits == wu.exl3Bits) && (gBits == 2u || gBits == 3u);
    const bool canFusedGu16 = glimmer_env_flag("ENGINE_GLIMMER_FUSED_GU16", false) && !bodyRes && mlpFp16 && (T >= 4u && T <= 16u) &&
                              glimmer_pp16() && (gBits == wu.exl3Bits) && (gBits == 2u || gBits == 3u) &&
                              pipe_.count("g_gemm16pp_gu_" + std::to_string(gBits));
    if (canFusedGuT1) {
      const uint32_t aStrideB = 16u + (bodyRes ? (2u * H) : H);
      Exl3GemvW16GuPush gp{addr(wg.core), S + off_["a_rec0"], addr(wg.svh),
                           addr(wu.core), S + off_["a_rec1"], addr(wu.svh),
                           S + off_["mlp_gu"], H, F, aStrideB, F};
      gpu_.dispatch(pipe_.at(std::string(bodyRes ? "g_gemvw_gu_r1_" : "g_gemvw_gu_r0_") + std::to_string(gBits)),
                    gp, F / 128u, 1u, 1u);
      gpu_.barrier();
      glimmer_quant_only(sh + "mlp_down", S + off_["mlp_gu"], T, S + off_["a_rec0"], bodyRes, false, F, false);
    } else if (canFusedGu16) {
      const uint32_t aStrideB = 16u + H;
      Exl3Gemm16PpGuPush gp{addr(wg.core), S + off_["a_rec0"], addr(wg.svh),
                            addr(wu.core), S + off_["a_rec1"], addr(wu.svh),
                            S + off_["mlp_gu"], H, F, T, aStrideB, F, 0u};
      gpu_.dispatch(pipe_.at("g_gemm16pp_gu_" + std::to_string(gBits)), gp, F / 128u, 1u, 1u);
      gpu_.barrier();
      glimmer_quant_only(sh + "mlp_down", S + off_["mlp_gu"], T, S + off_["a_rec0"], bodyRes, false, F, true);
    } else {
      glimmer_gem_only(sh + "mlp_gate", S + off_["a_rec0"], T, S + off_["mlp_gu"], 2u * F, 0u, bodyRes, mlpFp16);
      glimmer_gem_only(sh + "mlp_up",   S + off_["a_rec1"], T, S + off_["mlp_gu"], 2u * F, F,  bodyRes, mlpFp16);
      gpu_.barrier();
      glimmer_quant_only(sh + "mlp_down", S + off_["mlp_gu"], T, S + off_["a_rec0"], bodyRes, true, 2u * F, mlpFp16);
    }
    gpu_.barrier();
    glimmer_gem_only(sh + "mlp_down", S + off_["a_rec0"], T, S + off_["branch"], H, 0u, bodyRes, false);
    gpu_.barrier();

    // 7. Post-FFN RMSNorm (1 + w) + residual add (fused w/ next layer's input_layernorm + 4-way quant!)
    {
      const bool nextSplit = (T >= 256u && ((L + 1u) % 13u) == 0u);
      const bool isTapL = (captureTaps || tapTailN > 0u) && glimmerTaps_.buffer &&
                          (L == 1u || L == 13u || L == 25u || L == 37u || L == 49u);
      if (L + 1u < LEnd && !nextSplit && !isTapL) {
        const std::string pmN = "text/layers/" + std::to_string(L + 1u) + "/";
        const std::string shN = "text.layers." + std::to_string(L + 1u) + ".";
        const uint32_t aStrideB = 16u + (bodyRes ? (2u * H) : H);
        PostAddNqPush panq{
          S + off_["x"], S + off_["branch"],
          addr(ck_.param_tensor(pm + "post_feedforward_layernorm")),
          addr(ck_.param_tensor(pmN + "input_layernorm")),
          addr(ck_.weight(shN + "attn_q").suh), addr(ck_.weight(shN + "attn_k").suh),
          addr(ck_.weight(shN + "attn_v").suh), addr(ck_.weight(shN + "attn_gate").suh),
          S + off_["a_rec0"], S + off_["a_rec1"], S + off_["a_rec2"], S + off_["a_rec3"],
          H, aStrideB, c.postNormEps, c.eps
        };
        gpu_.dispatch(pipe_.at(bodyRes ? "g_panq4_r1" : "g_panq4_r0"), panq, T, 1, 1);
        gpu_.barrier();
        pa2FusedIntoNext = true;
      } else {
        PostNormAddPush pna{S + off_["x"], S + off_["branch"],
                            addr(ck_.param_tensor(pm + "post_feedforward_layernorm")),
                            H, 1u, c.postNormEps};
        gpu_.dispatch(pipe_.at("g_post_add"), pna, T, 1, 1);
        gpu_.barrier();
      }
    }
    if ((captureTaps || tapTailN > 0u) && glimmerTaps_.buffer) {
      static constexpr uint32_t kTapLayers[5] = {1u, 13u, 25u, 37u, 49u};
      for (uint32_t ti = 0; ti < 5u; ++ti) {
        if (L == kTapLayers[ti]) {
          if (tapTailN > 0u) {
            uint32_t nCopy = std::min(T, tapTailN);
            uint64_t srcOff = off_["x"] + uint64_t(T - nCopy) * H * 4ull;
            uint64_t dstOff = (uint64_t(ti) * tapTailN + uint64_t(tapTailN - nCopy)) * H * 4ull;
            gpu_.copy(scratch_, srcOff, glimmerTaps_, dstOff, uint64_t(nCopy) * H * 4ull);
          } else {
            gpu_.copy(scratch_, off_["x"], glimmerTaps_, uint64_t(ti) * T * H * 4ull, uint64_t(T) * H * 4ull);
          }
          gpu_.barrier();
          break;
        }
      }
    }
  }

  if (allLogits) {
    const bool headRes = (T < 8u);
    {
      const uint32_t aStrideB = 16u + (headRes ? (2u * H) : H);
      NormQuantPush nq{
        S + off_["x"], addr(ck_.param_tensor("text/final_norm")),
        addr(ck_.weight("text.output_head").suh), 0ull, 0ull, 0ull,
        S + off_["a_rec0"], 0ull, 0ull, 0ull,
        H, aStrideB, 0u, c.eps
      };
      gpu_.dispatch(pipe_.at(headRes ? "g_nq1_r1" : "g_nq1_r0"), nq, T, 1, 1);
      gpu_.barrier();
    }
    glimmer_gem_only("text.output_head", S + off_["a_rec0"], T, glimmerVerifyLogits_.address, glimmerHeadN_, 0u, headRes, false);
    gpu_.barrier();
    {
      if (!skipLogitCap) {
        LogitCapPush cp{glimmerVerifyLogits_.address, glimmerHeadN_, c.vocab, c.outputMultiplier, c.logitSoftcap};
        gpu_.dispatch(pipe_.at("g_logit_cap"), cp, (glimmerHeadN_ + 255u) / 256u, T, 1);
        gpu_.barrier();
      }
      ArgmaxPush ap{glimmerVerifyLogits_.address, glimmerVerifyLogits_.address + glimmerArgmaxOff_,
                    c.vocab, glimmerHeadN_};
      gpu_.dispatch(pipe_.at("g_argmax"), ap, T, 1, 1);
      gpu_.host_barrier();
    }
  } else if (computeLogits) {
    const uint64_t xLast = S + off_["x"] + uint64_t(T - 1u) * H * 4ull;
    {
      RmsPush rp{xLast, addr(ck_.param_tensor("text/final_norm")), S + off_["xn"], 0ull, H, 0u, c.eps};
      gpu_.dispatch(pipe_.at("g_rms"), rp, 1, 1, 1);
      gpu_.barrier();
    }
    glimmer_linear("text.output_head", S + off_["xn"], 1u, io_.address + ioLogitsOff_, glimmerHeadN_, 0u, false, 0u, true);
    gpu_.barrier();
    {
      LogitCapPush cp{io_.address + ioLogitsOff_, glimmerHeadN_, c.vocab, c.outputMultiplier, c.logitSoftcap};
      gpu_.dispatch(pipe_.at("g_logit_cap"), cp, (glimmerHeadN_ + 255u) / 256u, 1, 1);
      gpu_.host_barrier();
    }
  }

  if (extOutBuf != nullptr) {
    gpu_.copy(scratch_, off_["x"], *extOutBuf, extOutOff, uint64_t(T) * H * 4ull);
  }
  gpu_.submit_wait();
  if (advancePos) {
    for (uint32_t L = layerStart; L < LEnd; ++L) glimmerLayerKvLen_[L] += T;
    if (layerStart == 0u && LEnd == c.layers) pos_ += T;
  }

  if (computeLogits && !allLogits) {
    lastLogits_.resize(c.vocab);
    const float *src = reinterpret_cast<const float *>(static_cast<const uint8_t *>(io_.map) + ioLogitsOff_);
    std::memcpy(lastLogits_.data(), src, size_t(c.vocab) * sizeof(float));
  }
}

void Model::glimmer_verify_forward(const std::vector<uint32_t> &tokens,
                                   std::vector<std::vector<float>> &outLogits) {
  const uint32_t T = uint32_t(tokens.size());
  if (T < 2u || T > 32u)
    throw sq::Error("glimmer_verify_forward: T=" + std::to_string(T) + " must be in [2, 32]");
  glimmer_forward_chunk(tokens.data(), T, false, /*allLogits=*/true, /*advancePos=*/false, /*captureTaps=*/true);
  const uint32_t V = ck_.config().vocab;
  outLogits.resize(T);
  const float *base = reinterpret_cast<const float *>(glimmerVerifyLogits_.map);
  for (uint32_t t = 0; t < T; ++t) {
    outLogits[t].resize(V);
    std::memcpy(outLogits[t].data(), base + uint64_t(t) * glimmerHeadN_, size_t(V) * sizeof(float));
  }
}

void Model::glimmer_verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                                  const std::vector<float> &finalLogits) {
  if (keep == 0u || keep > tokens.size())
    throw sq::Error("glimmer_verify_commit: bad keep=" + std::to_string(keep));
  if (glimmerDflash_)
    glimmerDflash_->append_taps(glimmerTaps_.address, uint32_t(tokens.size()), 0u, keep, pos_);
  pos_ += keep;
  for (auto &kl : glimmerLayerKvLen_) kl += keep;
  lastLogits_ = finalLogits;
}

std::vector<uint32_t> Model::glimmer_draft_block(uint32_t anchorTok, uint32_t K) {
  if (!glimmerDflash_) return {};
  return glimmerDflash_->draft_block(anchorTok, pos_, K);
}

DraftTree Model::glimmer_draft_tree(uint32_t anchorTok, uint32_t maxDraft, float temperature, uint32_t treeBudget, std::mt19937_64 *rng) {
  if (!glimmerDflash_) {
    DraftTree t{}; t.nNodes = 1; t.toks[0] = anchorTok; t.parent[0] = -1; t.mask[0] = 1;
    return t;
  }
  return glimmerDflash_->draft_tree(anchorTok, pos_, maxDraft, temperature, treeBudget, rng);
}

void Model::glimmer_verify_forward_tree_zc(const DraftTree &tree, const float *&logitsMap,
                                           uint32_t &stride, const uint32_t *&argmaxMap, bool skipLogitCap) {
  const uint32_t T = tree.nNodes;
  if (T < 2u || T > 32u)
    throw sq::Error("glimmer_verify_forward_tree_zc: T=" + std::to_string(T) + " must be in [2, 32]");
  glimmer_forward_chunk(tree.toks, T, false, /*allLogits=*/true, /*advancePos=*/false,
                        /*captureTaps=*/true, tree.depth, tree.mask, 0u, 0u, nullptr, 0ull, nullptr, 0ull, nullptr, 0ull, 0u, 0u, 0u, skipLogitCap);
  const uint8_t *baseB = static_cast<const uint8_t *>(glimmerVerifyLogits_.map);
  logitsMap = reinterpret_cast<const float *>(baseB);
  stride = glimmerHeadN_;
  argmaxMap = reinterpret_cast<const uint32_t *>(baseB + glimmerArgmaxOff_);
}

void Model::glimmer_verify_forward_tree(const DraftTree &tree, std::vector<std::vector<float>> &outLogits) {
  const float *logitsMap = nullptr;
  const uint32_t *argmaxMap = nullptr;
  uint32_t stride = 0;
  glimmer_verify_forward_tree_zc(tree, logitsMap, stride, argmaxMap);
  const uint32_t T = tree.nNodes, V = ck_.config().vocab;
  outLogits.resize(T);
  for (uint32_t t = 0; t < T; ++t) {
    outLogits[t].resize(V);
    std::memcpy(outLogits[t].data(), logitsMap + uint64_t(t) * stride, size_t(V) * sizeof(float));
  }
}

void Model::glimmer_verify_commit_tree(const std::vector<uint32_t> &path, uint32_t treeSize,
                                       const float *finalLogitsPtr) {
  const uint32_t keep = uint32_t(path.size());
  if (keep == 0u || keep > treeSize)
    throw sq::Error("glimmer_verify_commit_tree: bad keep=" + std::to_string(keep));
  bool needCompact = false;
  uint8_t pathU8[32] = {};
  for (uint32_t i = 0; i < keep; ++i) {
    if (path[i] != i) needCompact = true;
    pathU8[i] = uint8_t(path[i]);
  }
  if (needCompact) {
    const auto &c = ck_.config();
    const uint32_t gKvFmt = glimmer_global_kv_fmt();
    const char *fullKvSfx = glimmer_kv_sfx(gKvFmt);
    const uint64_t swaLayerBytes  = 2ull * c.kvHeads * c.swaWindow * c.headDim * 2ull;
    const uint64_t fullLayerBytes = 2ull * c.kvHeads * opt_.capacity * glimmer_kv_row_bytes(gKvFmt);
    gpu_.upload(scratch_, off_["tree_path"], pathU8, keep);
    if (glimmerDflash_) glimmerDflash_->prepare_append_taps(keep);
    const uint64_t pathAddr = scratch_.address + off_["tree_path"];
    gpu_.begin();
    uint32_t swaLen = 0u, fullLen = 0u;
    bool swaSet = false, fullSet = false, swaSame = true, fullSame = true;
    for (uint32_t L = 0; L < c.layers; ++L) {
      if (c.fullAttention[L]) {
        if (!fullSet) { fullLen = glimmerLayerKvLen_[L]; fullSet = true; }
        else if (glimmerLayerKvLen_[L] != fullLen) fullSame = false;
      } else {
        if (!swaSet) { swaLen = glimmerLayerKvLen_[L]; swaSet = true; }
        else if (glimmerLayerKvLen_[L] != swaLen) swaSame = false;
      }
    }
    if (swaSame && fullSame) {
      if (glimmerSwaLayers_ > 0u) {
        KvCompactPush kp{kv_.address, swaLayerBytes, pathAddr,
                         swaLen, keep, c.kvHeads, c.swaWindow, c.swaWindow, treeSize, c.hidden};
        gpu_.dispatch(pipe_.at("g_kv_compact_kv"), kp, glimmerSwaLayers_, 1u, 1u);
      }
      if (glimmerFullLayers_ > 0u) {
        KvCompactPush kp{kvExtra_[0].address, fullLayerBytes, pathAddr,
                         fullLen, keep, c.kvHeads, opt_.capacity, 0u, treeSize, c.hidden};
        gpu_.dispatch(pipe_.at(std::string("g_kv_compact_kv") + fullKvSfx), kp, glimmerFullLayers_, 1u, 1u);
      }
    } else {
      for (uint32_t L = 0; L < c.layers; ++L) {
        const bool isFull = c.fullAttention[L];
        const uint32_t kvIdx = glimmerKvIdx_[L];
        const uint64_t lBase = isFull ? (kvExtra_[0].address + uint64_t(kvIdx) * fullLayerBytes)
                                      : (kv_.address + uint64_t(kvIdx) * swaLayerBytes);
        KvCompactPush kp{lBase, 0ull, pathAddr,
                         glimmerLayerKvLen_[L], keep, c.kvHeads,
                         isFull ? opt_.capacity : c.swaWindow, isFull ? 0u : c.swaWindow,
                         treeSize, c.hidden};
        gpu_.dispatch(pipe_.at(isFull ? (std::string("g_kv_compact_kv") + fullKvSfx) : std::string("g_kv_compact_kv")), kp, 1u, 1u, 1u);
      }
    }
    if (glimmerDflash_ && glimmerTaps_.buffer) {
      KvCompactPush kp{glimmerTaps_.address, 0ull, pathAddr,
                       pos_, keep, c.kvHeads, 0u, 0u, treeSize, c.hidden};
      gpu_.dispatch(pipe_.at("g_kv_compact_taps"), kp, 5u, 1u, 1u);
    }
    if (glimmerDflash_) {
      gpu_.barrier();
      glimmerDflash_->record_append_taps(glimmerTaps_.address, treeSize, 0u, keep, pos_);
    }
    gpu_.submit_wait();
  } else if (glimmerDflash_) {
    glimmerDflash_->append_taps(glimmerTaps_.address, treeSize, 0u, keep, pos_);
  }
  pos_ += keep;
  for (auto &kl : glimmerLayerKvLen_) kl += keep;
  if (finalLogitsPtr) {
    const uint32_t V = ck_.config().vocab;
    lastLogits_.resize(V);
    std::memcpy(lastLogits_.data(), finalLogitsPtr, size_t(V) * sizeof(float));
  }
}

std::vector<float> Model::glimmer_step(uint32_t token, int stopAfter) {
  (void)stopAfter;
  const uint32_t p0 = pos_;
  const bool needTaps = (glimmerDflash_ != nullptr);
  glimmer_forward_chunk(&token, 1u, true, false, true, needTaps);
  if (needTaps) glimmerDflash_->append_taps(glimmerTaps_.address, 1u, 0u, 1u, p0);
  return lastLogits_;
}

static uint32_t glimmer_lazy_pin_end(const std::vector<uint32_t> &ids, uint32_t defaultSinks = 16u) {
  const uint32_t N = uint32_t(ids.size());
  // Muse-Glimmer chat template: <|start|>(200022) system <|message|>(200023) ... <|eot|>(200008).
  // Pin the entire first system/tool block so LazyLLM never drops tool schemas.
  if (N > defaultSinks + 1u && ids[0] == 200022u && ids[1] == 15651u) {
    for (uint32_t i = 1u; i < N; ++i) {
      if (ids[i] == 200008u) {
        return i + 1u;
      }
    }
  }
  return std::min<uint32_t>(defaultSinks, N);
}

static constexpr uint32_t kGlimmerLazyMinMid = 512u;
static constexpr uint32_t kGlimmerLazyTailKeep = 128u;

void Model::glimmer_prefill_lazy(const std::vector<uint32_t> &ids) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint32_t N = uint32_t(ids.size());
  const uint32_t nSinks = glimmer_lazy_pin_end(ids, 16u);
  const uint32_t nTailKeep = kGlimmerLazyTailKeep;
  const uint32_t tailOrigStart = (N > nTailKeep) ? (N - nTailKeep) : nSinks;
  const uint32_t midOrigCount = (tailOrigStart > nSinks) ? (tailOrigStart - nSinks) : 0u;
  const uint32_t nScoreTail = 32u;
  const uint32_t tapN = (glimmerDflash_ != nullptr) ? std::min<uint32_t>(64u, N) : 0u;

  struct Stage { uint32_t pruneL; float targetFrac; };
  std::vector<Stage> stages;
  if (const char *el = std::getenv("ENGINE_GLIMMER_LAZY_LAYER"); el && std::atoi(el) > 0) {
    uint32_t pL = std::min<uint32_t>(uint32_t(std::atoi(el)), c.layers - 2u);
    while (pL < c.layers - 1u && !c.fullAttention[pL]) ++pL;
    float kr = 0.22f;
    if (const char *ek = std::getenv("ENGINE_GLIMMER_LAZY_KEEP"); ek && std::atof(ek) > 0.0)
      kr = std::clamp<float>(float(std::atof(ek)), 0.05f, 0.90f);
    stages.push_back({pL, kr});
  } else {
    stages = {{7u, 0.45f}, {19u, 0.22f}, {31u, 0.12f}};
  }

  auto run_chunked = [&](uint32_t L0, uint32_t L1, const uint32_t *toks,
                         const vk::Buffer *inBuf, uint32_t curT,
                         const uint32_t *curPos, const vk::Buffer *outBuf,
                         uint64_t scoreOut, bool computeFinal) {
    uint32_t i = 0u;
    while (i < curT) {
      uint32_t rem = curT - i;
      uint32_t n = std::min<uint32_t>(kGlimmerChunkT, rem);
      if (tapN > 0u && rem > kGlimmerChunkT && (rem - n) < tapN) {
        n = rem - tapN;
      }
      bool isLast = (i + n == curT);
      glimmer_forward_chunk(toks ? (toks + i) : nullptr, n,
                            computeFinal && isLast, false, true, false,
                            nullptr, nullptr, L0, L1,
                            inBuf, uint64_t(i) * H * 4ull,
                            outBuf, uint64_t(i) * H * 4ull,
                            curPos ? (curPos + i) : nullptr,
                            isLast ? scoreOut : 0ull, isLast ? curT : 0u, isLast ? nScoreTail : 0u,
                            isLast ? tapN : 0u);
      i += n;
    }
  };

  vk::Buffer curX = gpu_.alloc(align256(uint64_t(N) * H * 4ull), "glimmer_lazy_x");
  std::vector<uint32_t> curOrigPos(N);
  for (uint32_t i = 0; i < N; ++i) curOrigPos[i] = i;
  uint32_t curT = N;
  uint32_t prevL = 0u;

  for (size_t si = 0; si < stages.size(); ++si) {
    uint32_t pL = stages[si].pruneL;
    while (pL < c.layers - 1u && !c.fullAttention[pL]) ++pL;
    if (pL < prevL || pL >= c.layers - 1u) continue;

    vk::Buffer impBuf = gpu_.alloc_host(align256(uint64_t(curT) * 4ull), "glimmer_lazy_imp");
    if (si == 0u) {
      run_chunked(prevL, pL + 1u, ids.data(), nullptr, curT, nullptr, &curX, impBuf.address, false);
    } else {
      vk::Buffer nextOut = gpu_.alloc(align256(uint64_t(curT) * H * 4ull), "glimmer_lazy_mid");
      run_chunked(prevL, pL + 1u, nullptr, &curX, curT, curOrigPos.data(), &nextOut, impBuf.address, false);
      gpu_.free(curX);
      curX = nextOut;
    }

    const float *imp = reinterpret_cast<const float *>(impBuf.map);
    std::vector<uint32_t> subKeep;
    subKeep.reserve(curT);
    uint32_t sinkEnd = 0u;
    while (sinkEnd < curT && curOrigPos[sinkEnd] < nSinks) {
      subKeep.push_back(sinkEnd);
      ++sinkEnd;
    }
    uint32_t tailStart = curT;
    while (tailStart > sinkEnd && curOrigPos[tailStart - 1u] >= tailOrigStart) {
      --tailStart;
    }
    if (tailStart > sinkEnd) {
      uint32_t midCount = tailStart - sinkEnd;
      uint32_t targetMid = std::max<uint32_t>(1u, uint32_t(std::ceil(double(midOrigCount) * stages[si].targetFrac)));
      uint32_t midKeep = std::min(midCount, targetMid);
      std::vector<std::pair<float, uint32_t>> scored(midCount);
      for (uint32_t m = 0; m < midCount; ++m) {
        uint32_t idx = sinkEnd + m;
        float sm = imp[idx];
        uint32_t lo = (idx > sinkEnd + 8u) ? (idx - 8u) : sinkEnd;
        uint32_t hi = std::min(tailStart - 1u, idx + 8u);
        for (uint32_t j = lo; j <= hi; ++j) sm = std::max(sm, imp[j]);
        scored[m] = {sm, idx};
      }
      if (midKeep < midCount) {
        std::nth_element(scored.begin(), scored.begin() + midKeep, scored.end(),
                         [](const auto &a, const auto &b) { return a.first > b.first; });
      }
      for (uint32_t m = 0; m < midKeep; ++m) subKeep.push_back(scored[m].second);
    }
    for (uint32_t i = tailStart; i < curT; ++i) subKeep.push_back(i);
    std::sort(subKeep.begin(), subKeep.end());
    subKeep.erase(std::unique(subKeep.begin(), subKeep.end()), subKeep.end());
    const uint32_t nextT = uint32_t(subKeep.size());

    vk::Buffer keptX = gpu_.alloc(align256(uint64_t(nextT) * H * 4ull), "glimmer_lazy_kept");
    vk::Buffer idxBuf = gpu_.alloc(align256(uint64_t(nextT) * 4ull), "glimmer_lazy_idx");
    gpu_.upload(idxBuf, 0, subKeep.data(), size_t(nextT) * 4);
    gpu_.begin();
    GatherRowsPush gp{curX.address, keptX.address, idxBuf.address, nextT, H};
    gpu_.dispatch(pipe_.at("g_gather_rows"), gp, nextT, 1u, 1u);
    gpu_.submit_wait();
    gpu_.free(curX);
    gpu_.free(impBuf);
    gpu_.free(idxBuf);

    std::vector<uint32_t> nextOrigPos(nextT);
    for (uint32_t i = 0; i < nextT; ++i) nextOrigPos[i] = curOrigPos[subKeep[i]];
    curX = keptX;
    curOrigPos = std::move(nextOrigPos);
    curT = nextT;
    prevL = pL + 1u;
  }

  run_chunked(prevL, c.layers, nullptr, &curX, curT, curOrigPos.data(), nullptr, 0ull, true);
  gpu_.free(curX);
  if (glimmerDflash_ && tapN > 0u) {
    glimmerDflash_->append_taps(glimmerTaps_.address, tapN, 0u, tapN, N - tapN);
  }
  pos_ = N;
  std::fprintf(stderr, "glimmer-lazy: prefilled %u -> final %u (%.1f%%, pin=%u, %zu stages, dflash_tail=%u)\n",
               N, curT, 100.0 * double(curT) / double(N), nSinks, stages.size(), tapN);
}

void Model::glimmer_prefill(const std::vector<uint32_t> &ids) {
  if (ids.empty()) return;
  const char *eLazy = std::getenv("ENGINE_GLIMMER_LAZY_PREFILL");
  if (pos_ == 0u && ids.size() >= 1024u && eLazy && eLazy[0] == '1') {
    const uint32_t pinEnd = glimmer_lazy_pin_end(ids, 16u);
    if (ids.size() >= size_t(pinEnd) + kGlimmerLazyTailKeep + kGlimmerLazyMinMid) {
      glimmer_prefill_lazy(ids);
      return;
    }
    std::fprintf(stderr, "glimmer-lazy: skip (total=%zu, pin=%u, tail=%u, need >=%u prunable mid)\n",
                 ids.size(), pinEnd, kGlimmerLazyTailKeep, kGlimmerLazyMinMid);
  }
  const size_t total = ids.size();
  const size_t tapStart = (total > 2048u) ? (total - 2048u) : 0u;
  size_t i = 0;
  while (i < total) {
    uint32_t maxC = ck_.config().swaWindow ? std::min(kGlimmerChunkT, ck_.config().swaWindow) : kGlimmerChunkT;
    uint32_t n = uint32_t(std::min<size_t>(maxC, total - i));
    bool last = (i + n == total);
    bool needTaps = (glimmerDflash_ != nullptr) && (i + n > tapStart);
    uint32_t p0 = pos_;
    glimmer_forward_chunk(ids.data() + i, n, last, false, true, needTaps);
    if (needTaps) {
      uint32_t rowOff = (i < tapStart) ? uint32_t(tapStart - i) : 0u;
      glimmerDflash_->append_taps(glimmerTaps_.address, n, rowOff, n - rowOff, p0 + rowOff);
    }
    i += n;
  }
}

} // namespace eng
