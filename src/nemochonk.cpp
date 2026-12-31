// NemoChonk-Nano-95B-A7B (Mistral 5) EXL3 Vulkan forward pass for Radeon 780M (gfx1103).
// Phase 4: zero-sync single-command-buffer decode, indirect mixed-bpw MoE, Q4_0 DSA KV,
//          fused ClampedReLU2+EXL3 quantizer, GDP snapshot/rollback verify_forward/commit,
//          and optional s125 MTP speculative draft head (mtp-s125-bf16-overlay.safetensors).
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace eng {
namespace {

struct alignas(16) NcExpertDesc {
  uint64_t trellis, suh, svh;
  uint32_t bits, pad_;
};

struct WrReadPush {
  uint64_t streams, readLogit, normW, out_;
  uint32_t D, S, hasNorm;
  float eps;
};
struct WrWritePush {
  uint64_t streams, upd, writeLogit, retLogit, out_;
  uint32_t T, S, D;
  float maxForget;
};
struct GdpConvPush {
  uint64_t qkvIn, convW, convState, qkvOut;
  uint32_t T, dTot, K, pad_;
};
struct GdpRecPush {
  uint64_t qkv, aIn, bIn, aLog, dtBias, state, out_;
  uint32_t T, H, Dk, Dv, Ph, dTot;
  float decayMin;
  uint32_t hasDecayMin;
};
struct GdpGnPush {
  uint64_t oIn, zIn, oNorm, out_;
  uint32_t H, Dv;
  float eps;
  uint32_t pad_;
};
struct DsaLnPush {
  uint64_t x, w, b, out_;
  uint32_t D;
  float eps;
};
struct DsaKvWrQ4Push {
  uint64_t kIn, vIn, idxKIn, kCache, vCache, idxKCache;
  uint32_t pos, headDim, idxDim, pad_;
};
struct DsaScorePush {
  uint64_t qIdx, kIdx, wRaw, scores;
  uint32_t pos0, kvLen, idxH, idxD, scoreStride;
  float weightScale;
};
struct DsaTopkPush {
  uint64_t scores, outIdx;
  uint32_t pos0, topK, scoreStride, pad_;
};
struct DsaAttnPush {
  uint64_t qIn, kCache, vCache, selIdx, out_;
  uint32_t nh, headDim, pos0, topK, useSparse;
  float scale;
  uint32_t pad_;
};
struct MoeRouterPush {
  uint64_t xIn, gateW, routerBias, outIdx, outW;
  uint32_t H, E, topK, biasInScore;
  float routedScale;
  uint32_t pad_;
};
struct RouterLogitsPush {
  uint64_t xIn, gateW, outLogits;
  uint32_t H, E;
};
struct RouterTopkPush {
  uint64_t logits, routerBias, outIdx, outW;
  uint32_t E, topK, biasInScore;
  float routedScale;
};
struct MoeAccumPush {
  uint64_t expertOut, topW, normW, out_;
  uint32_t D, topK, hasNorm;
  float eps;
};
struct MoeIndQuantPush {
  uint64_t x, desc, sel, out_;
  uint32_t K, xStride, outStride, xShared;
  float clampScale;
  uint32_t pad_;
};
struct MoeIndGemvPush {
  uint64_t desc, a_rec, out_, sel;
  uint32_t K, N, aStrideB, outStride, outColOff, pad_;
};
struct QuantRelu2Push {
  uint64_t x, suh, out_;
  uint32_t K, xStride, outStride;
  float clampScale;
};
struct MatvecPush {
  uint64_t x, w, y;
  uint32_t K, N;
};
struct VecAddPush {
  uint64_t a, b, out_;
  uint32_t n, pad_;
};
struct NcQuantPush {
  uint64_t x, suh, out_;
  uint32_t K, xStride, outStride, pad_;
};
struct SqQuantPush {
  uint64_t x, signs, scaleIn, sel, scaleMap, tok, out_;
  uint32_t K, xStride, rowBase, rowStride, outStride;
  float beta, lb;
};
struct SqGemvPush {
  uint64_t w, a8, scaleOut, out_, sel;
  uint32_t K, rowsPerExpert, a8Stride, outStride;
};
struct NcExl3GemvPush {
  uint64_t trellis, a_rec, svh, out_, sel;
  uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff;
};
struct Relu2Push {
  uint64_t x, y;
  uint32_t n;
  float clampScale;
};

struct NcExl3Buf {
  vk::Buffer trellis, suh, svh;
  uint32_t K = 0, N = 0, bits = 0;
  bool isSq4 = false;
};

struct NcExpertBuf {
  NcExl3Buf w1, w2;
};

struct NcLayerBuf {
  vk::Buffer attnWrRead, attnWrWrite, attnWrRet, attnNorm;
  vk::Buffer ffnWrRead, ffnWrWrite, ffnWrRet, ffnNorm;
  NcExl3Buf gdpQExl, gdpKExl, gdpVExl, gdpOGateExl, gdpOExl;
  vk::Buffer gdpDecay, gdpBeta, gdpConvW, gdpALog, gdpDtBias, gdpONorm;
  vk::Buffer gdpConvState, gdpRecState;
  vk::Buffer snapConv, snapRec; // rollback snapshot (~24.5 MiB total)
  NcExl3Buf dsaQExl, dsaKExl, dsaVExl, dsaOExl;
  vk::Buffer dsaIdxQNormW, dsaIdxQNormB, dsaIdxWq, dsaIdxWk;
  vk::Buffer dsaIdxKNormW, dsaIdxKNormB, dsaIdxWp;
  vk::Buffer dsaKCache, dsaVCache, dsaIdxKCache;
  NcExl3Buf denseW1, denseW2;
  vk::Buffer scWrRead, scPreNorm, moeGate, moeBias, moeLatNorm;
  NcExl3Buf moeDown, moeUp, sharedW1, sharedW2;
  vk::Buffer expertArena;
  std::vector<NcExpertBuf> experts;
  vk::Buffer moeDescW1, moeDescW2;
};

struct NcMtpBuf {
  bool loaded = false;
  vk::Buffer preEmbNorm, preHidNorm, fc, norm;
  vk::Buffer attnNorm, q, k, v, o;
  vk::Buffer idxQNormW, idxQNormB, idxWq, idxWk, idxKNormW, idxKNormB, idxWp;
  vk::Buffer ffnNorm, scPreNorm, moeGate, moeBias, moeDown, moeLatNorm, moeUp;
  vk::Buffer sharedW1, sharedW2;
  vk::Buffer expertArena;
  std::vector<NcExpertBuf> experts;
  vk::Buffer descW1, descW2;
  vk::Buffer kCache, vCache, idxKCache;
  vk::Buffer catBuf, x, xPre, xNorm, lastHid;
};

struct NcState {
  bool kvQ4 = true;
  bool bodyRes = true;
  bool hasSnap = false;
  uint32_t snapPos = 0;
  vk::Buffer wrReadout, finalNorm;
  NcExl3Buf lmHead;
  std::vector<NcLayerBuf> layers;
  NcMtpBuf mtp;
  // Scratch
  vk::Buffer emb, streams, streamsPre, streamsMid;
  vk::Buffer x, xSc, u, uShared, uRouted;
  vk::Buffer qkv, qkvConv, aIn, bIn, zIn, gdpO;
  vk::Buffer dsaQ, dsaK, dsaV, dsaIdxX, dsaIdxQ, dsaIdxK, dsaIdxW, dsaScores, dsaSel, dsaO;
  vk::Buffer denseH, moeLatIn, moeLogits, moeIdx, moeW, moeExpH, moeExpOut, moeLatOut;
  vk::Buffer aRec, moeARec, logits;
  uint32_t aRecSlotStride = 0;
  // Pipelines
  vk::Pipeline pWrRead, pWrWrite, pRmsSingle, pRelu2;
  vk::Pipeline pGdpConv, pGdpRec, pGdpGn;
  vk::Pipeline pDsaLn, pDsaKvWrQ4, pDsaScore, pDsaTopk, pDsaAttn;
  vk::Pipeline pMoeRouter, pMoeRouterMtp, pRouterLg, pRouterLgMtp, pRouterTk, pMoeAccum, pMoeIndQ0, pMoeIndQ1;
  std::map<uint32_t, vk::Pipeline> pMoeIndG;
  vk::Pipeline pQuantBody, pQuantHead, pQuantRelu2;
  vk::Pipeline pF16Mv, pBf16Mv, pVecAdd;
  std::map<uint32_t, vk::Pipeline> pGemvBody, pGemvHead;
  std::map<uint32_t, vk::Pipeline> pSqQuant;
  vk::Pipeline pSqGemv;
  bool ready = false;

  void free_exl(vk::Gpu &g, NcExl3Buf &e) { g.free(e.trellis); g.free(e.suh); g.free(e.svh); }
  void free_all(vk::Gpu &g) {
    if (!ready) return;
    g.free(wrReadout); g.free(finalNorm); free_exl(g, lmHead);
    for (auto &L : layers) {
      g.free(L.attnWrRead); g.free(L.attnWrWrite); g.free(L.attnWrRet); g.free(L.attnNorm);
      g.free(L.ffnWrRead); g.free(L.ffnWrWrite); g.free(L.ffnWrRet); g.free(L.ffnNorm);
      free_exl(g, L.gdpQExl); free_exl(g, L.gdpKExl); free_exl(g, L.gdpVExl);
      free_exl(g, L.gdpOGateExl); free_exl(g, L.gdpOExl);
      g.free(L.gdpDecay); g.free(L.gdpBeta); g.free(L.gdpConvW);
      g.free(L.gdpALog); g.free(L.gdpDtBias); g.free(L.gdpONorm);
      g.free(L.gdpConvState); g.free(L.gdpRecState); g.free(L.snapConv); g.free(L.snapRec);
      free_exl(g, L.dsaQExl); free_exl(g, L.dsaKExl); free_exl(g, L.dsaVExl); free_exl(g, L.dsaOExl);
      g.free(L.dsaIdxQNormW); g.free(L.dsaIdxQNormB); g.free(L.dsaIdxWq); g.free(L.dsaIdxWk);
      g.free(L.dsaIdxKNormW); g.free(L.dsaIdxKNormB); g.free(L.dsaIdxWp);
      g.free(L.dsaKCache); g.free(L.dsaVCache); g.free(L.dsaIdxKCache);
      free_exl(g, L.denseW1); free_exl(g, L.denseW2);
      g.free(L.scWrRead); g.free(L.scPreNorm); g.free(L.moeGate); g.free(L.moeBias); g.free(L.moeLatNorm);
      free_exl(g, L.moeDown); free_exl(g, L.moeUp); free_exl(g, L.sharedW1); free_exl(g, L.sharedW2);
      g.free(L.expertArena); L.experts.clear();
      g.free(L.moeDescW1); g.free(L.moeDescW2);
    }
    layers.clear();
    if (mtp.loaded) {
      g.free(mtp.preEmbNorm); g.free(mtp.preHidNorm); g.free(mtp.fc); g.free(mtp.norm);
      g.free(mtp.attnNorm); g.free(mtp.q); g.free(mtp.k); g.free(mtp.v); g.free(mtp.o);
      g.free(mtp.idxQNormW); g.free(mtp.idxQNormB); g.free(mtp.idxWq); g.free(mtp.idxWk);
      g.free(mtp.idxKNormW); g.free(mtp.idxKNormB); g.free(mtp.idxWp);
      g.free(mtp.ffnNorm); g.free(mtp.scPreNorm); g.free(mtp.moeGate); g.free(mtp.moeBias);
      g.free(mtp.moeDown); g.free(mtp.moeLatNorm); g.free(mtp.moeUp);
      g.free(mtp.sharedW1); g.free(mtp.sharedW2);
      g.free(mtp.expertArena); mtp.experts.clear();
      g.free(mtp.descW1); g.free(mtp.descW2);
      g.free(mtp.kCache); g.free(mtp.vCache); g.free(mtp.idxKCache);
      g.free(mtp.catBuf); g.free(mtp.x); g.free(mtp.xPre); g.free(mtp.xNorm); g.free(mtp.lastHid);
      mtp.loaded = false;
    }
    for (auto *b : {&emb, &streams, &streamsPre, &streamsMid, &x, &xSc, &u, &uShared, &uRouted,
                    &qkv, &qkvConv, &aIn, &bIn, &zIn, &gdpO,
                    &dsaQ, &dsaK, &dsaV, &dsaIdxX, &dsaIdxQ, &dsaIdxK, &dsaIdxW, &dsaScores, &dsaSel, &dsaO,
                    &denseH, &moeLatIn, &moeLogits, &moeIdx, &moeW, &moeExpH, &moeExpOut, &moeLatOut,
                    &aRec, &moeARec, &logits}) {
      g.free(*b);
    }
    ready = false;
  }
};

std::map<const Model *, std::unique_ptr<NcState>> g_ncStates;

NcState &nc_state(const Model *m) {
  auto it = g_ncStates.find(m);
  if (it == g_ncStates.end()) throw sq::Error("nemochonk state not initialized");
  return *it->second;
}

// Pack thousands of tiny expert/layer tensors into 1 VkBuffer slab per layer:
// drops ~90,000 VkDeviceMemory BOs -> ~110 BOs (eliminates amdgpu BO_VA -12) and speeds load 4-5x.
struct NcArena {
  struct Item { uint64_t off; const uint8_t *src; uint64_t size; };
  std::vector<Item> items;
  uint64_t total = 0;
  uint64_t add(const sq::Checkpoint &ck, const std::string &name, uint64_t align = 64ull) {
    auto b = ck.tensor(name);
    uint64_t off = (total + align - 1ull) & ~(align - 1ull);
    items.push_back({off, b.data, uint64_t(b.size)});
    total = off + uint64_t(b.size);
    return off;
  }
  vk::Buffer commit(vk::Gpu &g, const char *what) const {
    if (total == 0) return {};
    vk::Buffer buf = g.alloc(size_t(total), what);
    for (const auto &it : items) {
      g.upload_stage(buf, size_t(it.off), it.src, size_t(it.size));
    }
    g.upload_flush();
    return buf;
  }
};

vk::Buffer upload_raw(vk::Gpu &g, const sq::Checkpoint &ck, const std::string &name) {
  auto bytes = ck.tensor(name);
  auto buf = g.alloc(bytes.size, name.c_str());
  g.upload(buf, 0, bytes.data, bytes.size);
  return buf;
}

NcExl3Buf upload_exl3(vk::Gpu &g, const sq::Checkpoint &ck, const std::string &wname) {
  const auto &w = ck.weight(wname);
  NcExl3Buf out;
  out.K = uint32_t(w.k);
  out.N = uint32_t(w.n);
  if (w.codec == sq::Codec::SQ4) {
    out.isSq4 = true;
    out.bits = 4u;
    out.trellis = upload_raw(g, ck, w.core);        // sq4_c
    out.suh = upload_raw(g, ck, w.signs);           // fixed per-K signs (BF16)
    out.svh = upload_raw(g, ck, w.outputScale);     // row BF16 scales
  } else {
    out.bits = w.exl3Bits;
    out.trellis = upload_raw(g, ck, w.core);
    out.suh = upload_raw(g, ck, w.suh);
    out.svh = upload_raw(g, ck, w.svh);
  }
  return out;
}

uint32_t rec_stride_b(uint32_t K, bool res) {
  return (16u + (res ? 2u : 1u) * K + 15u) & ~15u;
}
uint32_t sq_stride_b(uint32_t K) {
  return (136u + K + 15u) & ~15u;
}

void rec_exl3_quant_slot(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t inAddr,
                         uint32_t slot, bool isHead = false) {
  const uint64_t dst = st.aRec.address + uint64_t(slot) * st.aRecSlotStride;
  if (w.isSq4) {
    const uint32_t aStride = sq_stride_b(w.K);
    auto pit = st.pSqQuant.find(w.K);
    if (pit == st.pSqQuant.end())
      throw sq::Error("nemochonk unsupported SQ4 K: " + std::to_string(w.K));
    SqQuantPush qp{inAddr, w.suh.address, 0ull, 0ull, 0ull, 0ull, dst, w.K, w.K, 0u, 0u, aStride, 0.0f, 0.0f};
    g.dispatch(pit->second, qp, 1u, 1u, 1u);
    return;
  }
  bool res = isHead ? true : st.bodyRes;
  const uint32_t aStride = rec_stride_b(w.K, res);
  NcQuantPush qp{inAddr, w.suh.address, dst, w.K, w.K, aStride, 0u};
  g.dispatch(isHead ? st.pQuantHead : st.pQuantBody, qp, 1u, 1u, 1u);
}

void rec_exl3_gemv_slot(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t outAddr,
                        uint32_t slot, uint32_t outColOff = 0u, bool isHead = false) {
  const uint64_t src = st.aRec.address + uint64_t(slot) * st.aRecSlotStride;
  if (w.isSq4) {
    const uint32_t aStride = sq_stride_b(w.K);
    SqGemvPush gp{w.trellis.address, src, w.svh.address, outAddr + uint64_t(outColOff) * 4ull,
                  0ull, w.K, w.N, aStride, w.N};
    g.dispatch(st.pSqGemv, gp, (w.N + 3u) / 4u, 1u, 1u);
    return;
  }
  bool res = isHead ? true : st.bodyRes;
  const uint32_t aStride = rec_stride_b(w.K, res);
  auto &pmap = isHead ? st.pGemvHead : st.pGemvBody;
  auto pit = pmap.find(w.bits);
  if (pit == pmap.end())
    throw sq::Error("nemochonk unsupported EXL3 bits: " + std::to_string(w.bits));
  NcExl3GemvPush gp{w.trellis.address, src, w.svh.address, outAddr, 0ull,
                    w.K, w.N, 0u, aStride, w.N, outColOff};
  g.dispatch(pit->second, gp, w.N / 128u, 1u, 1u);
}

void rec_exl3_gemv(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t inAddr, uint64_t outAddr,
                   uint32_t outColOff = 0u, bool isHead = false) {
  rec_exl3_quant_slot(g, st, w, inAddr, 0u, isHead);
  g.barrier();
  rec_exl3_gemv_slot(g, st, w, outAddr, 0u, outColOff, isHead);
  g.barrier();
}

void rec_exl3_relu2_gemv(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t inAddr, uint64_t outAddr,
                         float clampScale) {
  if (w.isSq4) {
    Relu2Push r2{inAddr, inAddr, w.K, clampScale};
    g.dispatch(st.pRelu2, r2, (w.K + 255u) / 256u, 1u, 1u);
    g.barrier();
    rec_exl3_quant_slot(g, st, w, inAddr, 0u);
    g.barrier();
    rec_exl3_gemv_slot(g, st, w, outAddr, 0u);
    g.barrier();
    return;
  }
  const uint32_t aStride = rec_stride_b(w.K, st.bodyRes);
  QuantRelu2Push qp{inAddr, w.suh.address, st.aRec.address, w.K, w.K, aStride, clampScale};
  g.dispatch(st.pQuantRelu2, qp, 1u, 1u, 1u);
  g.barrier();
  auto pit = st.pGemvBody.find(w.bits);
  if (pit == st.pGemvBody.end())
    throw sq::Error("nemochonk unsupported EXL3 bits: " + std::to_string(w.bits));
  NcExl3GemvPush gp{w.trellis.address, st.aRec.address, w.svh.address, outAddr, 0ull,
                    w.K, w.N, 0u, aStride, w.N, 0u};
  g.dispatch(pit->second, gp, w.N / 128u, 1u, 1u);
  g.barrier();
}

void rec_f16_mv(vk::Gpu &g, NcState &st, const vk::Buffer &w, uint64_t inAddr, uint64_t outAddr,
                uint32_t K, uint32_t N) {
  MatvecPush mp{inAddr, w.address, outAddr, K, N};
  g.dispatch(st.pF16Mv, mp, N, 1u, 1u);
}

void rec_bf16_mv(vk::Gpu &g, NcState &st, const vk::Buffer &w, uint64_t inAddr, uint64_t outAddr,
                 uint32_t K, uint32_t N) {
  MatvecPush mp{inAddr, w.address, outAddr, K, N};
  g.dispatch(st.pBf16Mv, mp, N, 1u, 1u);
}

void rec_rms_single(vk::Gpu &g, NcState &st, uint64_t inAddr, const vk::Buffer &normW,
                    uint64_t outAddr, uint32_t D, float eps) {
  WrReadPush rp{inAddr, 0ull, normW.address, outAddr, D, 1u, 1u, eps};
  g.dispatch(st.pRmsSingle, rp, 1u, 1u, 1u);
}

bool env_flag(const char *name, bool defVal) {
  const char *v = std::getenv(name);
  if (!v || !*v) return defVal;
  return v[0] != '0';
}

} // namespace

void Model::nemochonk_destroy() {
  auto it = g_ncStates.find(this);
  if (it != g_ncStates.end()) {
    it->second->free_all(gpu_);
    g_ncStates.erase(it);
  }
}

void Model::nemochonk_init(const std::filesystem::path &spv) {
  const auto &c = ck_.config();
  auto stPtr = std::make_unique<NcState>();
  NcState &st = *stPtr;
  st.kvQ4 = env_flag("ENGINE_KV_Q4", true);
  st.bodyRes = env_flag("ENGINE_EXL3_RES", true);
  const uint32_t resBody = st.bodyRes ? 1u : 0u;
  const uint32_t idxFp16 = st.kvQ4 ? 1u : 0u;

  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };

  st.pWrRead = mk("nc_wr_read_norm", sizeof(WrReadPush), {0u});
  st.pRmsSingle = mk("nc_wr_read_norm", sizeof(WrReadPush), {1u});
  st.pWrWrite = mk("nc_wr_write", sizeof(WrWritePush));
  st.pRelu2 = mk("nc_clamped_relu2", sizeof(Relu2Push));
  st.pGdpConv = mk("nc_gdp_conv", sizeof(GdpConvPush));
  st.pGdpRec = mk("nc_gdp_rec", sizeof(GdpRecPush));
  st.pGdpGn = mk("nc_gdp_gate_norm", sizeof(GdpGnPush));
  st.pDsaLn = mk("nc_dsa_layernorm", sizeof(DsaLnPush));
  st.pDsaKvWrQ4 = mk("nc_dsa_kv_write_q4", sizeof(DsaKvWrQ4Push));
  st.pDsaScore = mk("nc_dsa_score", sizeof(DsaScorePush), {idxFp16});
  st.pDsaTopk = mk("nc_dsa_topk", sizeof(DsaTopkPush));
  st.pDsaAttn = mk(st.kvQ4 ? "nc_dsa_attn_q4" : "nc_dsa_attn", sizeof(DsaAttnPush));
  st.pMoeRouter = mk("nc_moe_router", sizeof(MoeRouterPush), {0u, 1u});
  st.pMoeRouterMtp = mk("nc_moe_router", sizeof(MoeRouterPush), {1u, 1u});
  st.pRouterLg = mk("nc_moe_router_logits", sizeof(RouterLogitsPush), {0u});
  st.pRouterLgMtp = mk("nc_moe_router_logits", sizeof(RouterLogitsPush), {1u});
  st.pRouterTk = mk("nc_moe_router_topk", sizeof(RouterTopkPush), {1u});
  st.pMoeAccum = mk("nc_moe_accum", sizeof(MoeAccumPush));
  st.pMoeIndQ0 = mk("nc_moe_ind_quant", sizeof(MoeIndQuantPush), {0u, resBody});
  st.pMoeIndQ1 = mk("nc_moe_ind_quant", sizeof(MoeIndQuantPush), {1u, resBody});
  for (uint32_t b : {2u, 25u, 3u})
    st.pMoeIndG[b] = mk("nc_moe_ind_gemv", sizeof(MoeIndGemvPush), {b, resBody, 0u, 1u});
  st.pF16Mv = mk("nc_f16_matvec", sizeof(MatvecPush));
  st.pBf16Mv = mk("nc_bf16_matvec", sizeof(MatvecPush));
  st.pVecAdd = mk("nc_vec_add", sizeof(VecAddPush));
  st.pQuantBody = mk("glimmer_exl3_quant", sizeof(NcQuantPush), {0u, 0u, resBody});
  st.pQuantHead = mk("glimmer_exl3_quant", sizeof(NcQuantPush), {0u, 0u, 1u});
  st.pQuantRelu2 = mk("nc_exl3_quant_relu2", sizeof(QuantRelu2Push), {resBody});
  for (uint32_t k : {1536u, 3072u, 4096u, 12288u})
    st.pSqQuant[k] = mk("quant", sizeof(SqQuantPush), {k / 16u, 0u, 0u});
  st.pSqGemv = mk("gemv_sq", sizeof(SqGemvPush), {4u, 32u, 0u});
  for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
    uint32_t nWaves = (b == 5u || b == 6u) ? 2u : 1u;
    st.pGemvBody[b] = mk("exl3_gemv", sizeof(NcExl3GemvPush), {b, resBody, 0u, nWaves});
    st.pGemvHead[b] = mk("exl3_gemv", sizeof(NcExl3GemvPush), {b, 1u, 0u, nWaves});
  }

  st.wrReadout = upload_raw(gpu_, ck_, "text.wr_readout");
  st.finalNorm = upload_raw(gpu_, ck_, "text.final_norm");
  st.lmHead = upload_exl3(gpu_, ck_, "text.output_head");

  const uint32_t H = c.hidden, S = c.wideStreams;
  const uint32_t dQ = c.gdpHeads * c.gdpQkDim;
  const uint32_t dK = c.gdpHeads * c.gdpHouseholder * c.gdpQkDim;
  const uint32_t dV = c.gdpHeads * c.gdpHouseholder * c.gdpVDim;
  const uint32_t dO = c.gdpHeads * c.gdpVDim;
  const uint32_t dTot = dQ + dK + dV;
  const uint32_t dsaQ = c.heads * c.headDim;
  const uint32_t dsaKv = c.kvHeads * c.headDim;
  const uint32_t cap = opt_.capacity;
  const uint64_t kvRowBytes = st.kvQ4 ? uint64_t((c.headDim >> 1u) + (c.headDim >> 5u) * 2u) : uint64_t(dsaKv) * 4ull;
  const uint64_t idxRowBytes = st.kvQ4 ? uint64_t(c.dsaDim) * 2ull : uint64_t(c.dsaDim) * 4ull;

  st.layers.resize(c.layers);
  for (uint32_t L = 0; L < c.layers; ++L) {
    const std::string sp = "text.layers." + std::to_string(L) + ".";
    auto &lb = st.layers[L];
    lb.attnWrRead = upload_raw(gpu_, ck_, sp + "attn_wr_read");
    lb.attnWrWrite = upload_raw(gpu_, ck_, sp + "attn_wr_write");
    lb.attnWrRet = upload_raw(gpu_, ck_, sp + "attn_wr_ret");
    lb.attnNorm = upload_raw(gpu_, ck_, sp + "attention_norm");

    if (c.isDsa[L]) {
      lb.dsaQExl = upload_exl3(gpu_, ck_, sp + "dsa_q");
      lb.dsaKExl = upload_exl3(gpu_, ck_, sp + "dsa_k");
      lb.dsaVExl = upload_exl3(gpu_, ck_, sp + "dsa_v");
      lb.dsaOExl = upload_exl3(gpu_, ck_, sp + "dsa_o");
      lb.dsaIdxQNormW = upload_raw(gpu_, ck_, sp + "dsa_idx_qnorm_w");
      lb.dsaIdxQNormB = upload_raw(gpu_, ck_, sp + "dsa_idx_qnorm_b");
      lb.dsaIdxWq = upload_raw(gpu_, ck_, sp + "dsa_idx_wq");
      lb.dsaIdxWk = upload_raw(gpu_, ck_, sp + "dsa_idx_wk");
      lb.dsaIdxKNormW = upload_raw(gpu_, ck_, sp + "dsa_idx_knorm_w");
      lb.dsaIdxKNormB = upload_raw(gpu_, ck_, sp + "dsa_idx_knorm_b");
      lb.dsaIdxWp = upload_raw(gpu_, ck_, sp + "dsa_idx_wp");
      lb.dsaKCache = gpu_.alloc(uint64_t(cap) * kvRowBytes, "nc_dsa_kc");
      lb.dsaVCache = gpu_.alloc(uint64_t(cap) * kvRowBytes, "nc_dsa_vc");
      lb.dsaIdxKCache = gpu_.alloc(uint64_t(cap) * idxRowBytes, "nc_dsa_ikc");
      gpu_.fill_zero(lb.dsaKCache);
      gpu_.fill_zero(lb.dsaVCache);
      gpu_.fill_zero(lb.dsaIdxKCache);
    } else {
      lb.gdpQExl = upload_exl3(gpu_, ck_, sp + "gdp_q");
      lb.gdpKExl = upload_exl3(gpu_, ck_, sp + "gdp_k");
      lb.gdpVExl = upload_exl3(gpu_, ck_, sp + "gdp_v");
      lb.gdpOGateExl = upload_exl3(gpu_, ck_, sp + "gdp_ogate");
      lb.gdpOExl = upload_exl3(gpu_, ck_, sp + "gdp_o");
      lb.gdpDecay = upload_raw(gpu_, ck_, sp + "gdp_decay");
      lb.gdpBeta = upload_raw(gpu_, ck_, sp + "gdp_beta");
      lb.gdpConvW = upload_raw(gpu_, ck_, sp + "mixer_conv1d");
      lb.gdpALog = upload_raw(gpu_, ck_, sp + "gdp_a_log");
      lb.gdpDtBias = upload_raw(gpu_, ck_, sp + "gdp_dt_bias");
      lb.gdpONorm = upload_raw(gpu_, ck_, sp + "gdp_o_norm");
      uint64_t csBytes = uint64_t(dTot) * (c.gdpConvKernel - 1u) * 4ull;
      uint64_t rsBytes = uint64_t(c.gdpHeads) * c.gdpVDim * c.gdpQkDim * 4ull;
      lb.gdpConvState = gpu_.alloc(csBytes, "nc_gdp_cst");
      lb.gdpRecState = gpu_.alloc(rsBytes, "nc_gdp_rst");
      lb.snapConv = gpu_.alloc(csBytes, "nc_gdp_scst");
      lb.snapRec = gpu_.alloc(rsBytes, "nc_gdp_srst");
      gpu_.fill_zero(lb.gdpConvState);
      gpu_.fill_zero(lb.gdpRecState);
    }

    if (c.isDenseFfn[L] || c.isMoe[L]) {
      lb.ffnWrRead = upload_raw(gpu_, ck_, sp + "ffn_wr_read");
      lb.ffnWrWrite = upload_raw(gpu_, ck_, sp + "ffn_wr_write");
      lb.ffnWrRet = upload_raw(gpu_, ck_, sp + "ffn_wr_ret");
      lb.ffnNorm = upload_raw(gpu_, ck_, sp + "ffn_norm");
    }
    if (c.isDenseFfn[L]) {
      lb.denseW1 = upload_exl3(gpu_, ck_, sp + "dense_w1");
      lb.denseW2 = upload_exl3(gpu_, ck_, sp + "dense_w2");
    } else if (c.isMoe[L]) {
      lb.scWrRead = upload_raw(gpu_, ck_, sp + "sc_wr_read");
      lb.scPreNorm = upload_raw(gpu_, ck_, sp + "sc_pre_norm");
      lb.moeGate = upload_raw(gpu_, ck_, sp + "moe_gate");
      lb.moeBias = upload_raw(gpu_, ck_, sp + "moe_bias");
      lb.moeLatNorm = upload_raw(gpu_, ck_, sp + "moe_lat_norm");
      lb.moeDown = upload_exl3(gpu_, ck_, sp + "moe_down");
      lb.moeUp = upload_exl3(gpu_, ck_, sp + "moe_up");
      lb.sharedW1 = upload_exl3(gpu_, ck_, sp + "shared_w1");
      lb.sharedW2 = upload_exl3(gpu_, ck_, sp + "shared_w2");
      const auto &erefs = ck_.nemochonk_experts(L);
      std::vector<NcExpertDesc> d1(erefs.size()), d2(erefs.size());
      NcArena arena;
      for (size_t e = 0; e < erefs.size(); ++e) {
        const auto &w1 = ck_.weight(erefs[e].w1);
        const auto &w2 = ck_.weight(erefs[e].w2);
        uint64_t t1 = arena.add(ck_, w1.core), u1 = arena.add(ck_, w1.suh), v1 = arena.add(ck_, w1.svh);
        uint64_t t2 = arena.add(ck_, w2.core), u2 = arena.add(ck_, w2.suh), v2 = arena.add(ck_, w2.svh);
        d1[e] = {t1, u1, v1, w1.exl3Bits, 0u};
        d2[e] = {t2, u2, v2, w2.exl3Bits, 0u};
      }
      lb.expertArena = arena.commit(gpu_, "nc_exp_arena");
      const uint64_t baseA = lb.expertArena.address;
      for (size_t e = 0; e < erefs.size(); ++e) {
        d1[e].trellis += baseA; d1[e].suh += baseA; d1[e].svh += baseA;
        d2[e].trellis += baseA; d2[e].suh += baseA; d2[e].svh += baseA;
      }
      lb.moeDescW1 = gpu_.alloc(d1.size() * sizeof(NcExpertDesc), "nc_desc_w1");
      lb.moeDescW2 = gpu_.alloc(d2.size() * sizeof(NcExpertDesc), "nc_desc_w2");
      gpu_.upload(lb.moeDescW1, 0, d1.data(), d1.size() * sizeof(NcExpertDesc));
      gpu_.upload(lb.moeDescW2, 0, d2.data(), d2.size() * sizeof(NcExpertDesc));
    }
  }

  // Optional s125 MTP head upload (only when opt_.mtp && ck_.has_mtp())
  if (opt_.mtp && ck_.has_mtp()) {
    auto &m = st.mtp;
    m.preEmbNorm = upload_raw(gpu_, ck_, "nc.mtp.pre_emb_norm");
    m.preHidNorm = upload_raw(gpu_, ck_, "nc.mtp.pre_hid_norm");
    m.fc = upload_raw(gpu_, ck_, "nc.mtp.fc");
    m.norm = upload_raw(gpu_, ck_, "nc.mtp.norm");
    m.attnNorm = upload_raw(gpu_, ck_, "nc.mtp.attn_norm");
    m.q = upload_raw(gpu_, ck_, "nc.mtp.q");
    m.k = upload_raw(gpu_, ck_, "nc.mtp.k");
    m.v = upload_raw(gpu_, ck_, "nc.mtp.v");
    m.o = upload_raw(gpu_, ck_, "nc.mtp.o");
    m.idxQNormW = upload_raw(gpu_, ck_, "nc.mtp.idx_qnorm_w");
    m.idxQNormB = upload_raw(gpu_, ck_, "nc.mtp.idx_qnorm_b");
    m.idxWq = upload_raw(gpu_, ck_, "nc.mtp.idx_wq");
    m.idxWk = upload_raw(gpu_, ck_, "nc.mtp.idx_wk");
    m.idxKNormW = upload_raw(gpu_, ck_, "nc.mtp.idx_knorm_w");
    m.idxKNormB = upload_raw(gpu_, ck_, "nc.mtp.idx_knorm_b");
    m.idxWp = upload_raw(gpu_, ck_, "nc.mtp.idx_wp");
    m.ffnNorm = upload_raw(gpu_, ck_, "nc.mtp.ffn_norm");
    m.scPreNorm = upload_raw(gpu_, ck_, "nc.mtp.sc_pre_norm");
    m.moeGate = upload_raw(gpu_, ck_, "nc.mtp.moe_gate");
    m.moeBias = upload_raw(gpu_, ck_, "nc.mtp.moe_bias");
    m.moeDown = upload_raw(gpu_, ck_, "nc.mtp.moe_down");
    m.moeLatNorm = upload_raw(gpu_, ck_, "nc.mtp.moe_lat_norm");
    m.moeUp = upload_raw(gpu_, ck_, "nc.mtp.moe_up");
    m.sharedW1 = upload_raw(gpu_, ck_, "nc.mtp.shared_w1");
    m.sharedW2 = upload_raw(gpu_, ck_, "nc.mtp.shared_w2");
    const auto &mrefs = ck_.nemochonk_mtp_experts();
    std::vector<NcExpertDesc> d1(mrefs.size()), d2(mrefs.size());
    NcArena arena;
    for (size_t e = 0; e < mrefs.size(); ++e) {
      const auto &w1 = ck_.weight(mrefs[e].w1);
      const auto &w2 = ck_.weight(mrefs[e].w2);
      uint64_t t1 = arena.add(ck_, w1.core), u1 = arena.add(ck_, w1.suh), v1 = arena.add(ck_, w1.svh);
      uint64_t t2 = arena.add(ck_, w2.core), u2 = arena.add(ck_, w2.suh), v2 = arena.add(ck_, w2.svh);
      d1[e] = {t1, u1, v1, w1.exl3Bits, 0u};
      d2[e] = {t2, u2, v2, w2.exl3Bits, 0u};
    }
    m.expertArena = arena.commit(gpu_, "nc_mtp_arena");
    const uint64_t baseA = m.expertArena.address;
    for (size_t e = 0; e < mrefs.size(); ++e) {
      d1[e].trellis += baseA; d1[e].suh += baseA; d1[e].svh += baseA;
      d2[e].trellis += baseA; d2[e].suh += baseA; d2[e].svh += baseA;
    }
    m.descW1 = gpu_.alloc(d1.size() * sizeof(NcExpertDesc), "nc_mtp_d1");
    m.descW2 = gpu_.alloc(d2.size() * sizeof(NcExpertDesc), "nc_mtp_d2");
    gpu_.upload(m.descW1, 0, d1.data(), d1.size() * sizeof(NcExpertDesc));
    gpu_.upload(m.descW2, 0, d2.data(), d2.size() * sizeof(NcExpertDesc));
    m.kCache = gpu_.alloc(uint64_t(cap) * kvRowBytes, "nc_mtp_kc");
    m.vCache = gpu_.alloc(uint64_t(cap) * kvRowBytes, "nc_mtp_vc");
    m.idxKCache = gpu_.alloc(uint64_t(cap) * idxRowBytes, "nc_mtp_ikc");
    gpu_.fill_zero(m.kCache); gpu_.fill_zero(m.vCache); gpu_.fill_zero(m.idxKCache);
    m.catBuf = gpu_.alloc(uint64_t(2u * H) * 4ull, "nc_mtp_cat");
    m.x = gpu_.alloc(uint64_t(H) * 4ull, "nc_mtp_x");
    m.xPre = gpu_.alloc(uint64_t(H) * 4ull, "nc_mtp_xpre");
    m.xNorm = gpu_.alloc(uint64_t(H) * 4ull, "nc_mtp_xnorm");
    m.lastHid = gpu_.alloc(uint64_t(H) * 4ull, "nc_mtp_lhid");
    gpu_.fill_zero(m.lastHid);
    m.loaded = true;
    mtpEnabled_ = true;
  }

  st.emb = gpu_.alloc(uint64_t(H) * 4ull, "nc_emb");
  st.streams = gpu_.alloc(uint64_t(S) * H * 4ull, "nc_streams");
  st.streamsPre = gpu_.alloc(uint64_t(S) * H * 4ull, "nc_streams_pre");
  st.streamsMid = gpu_.alloc(uint64_t(S) * H * 4ull, "nc_streams_mid");
  st.x = gpu_.alloc(uint64_t(H) * 4ull, "nc_x");
  st.xSc = gpu_.alloc(uint64_t(H) * 4ull, "nc_x_sc");
  st.u = gpu_.alloc(uint64_t(H) * 4ull, "nc_u");
  st.uShared = gpu_.alloc(uint64_t(H) * 4ull, "nc_u_shared");
  st.uRouted = gpu_.alloc(uint64_t(H) * 4ull, "nc_u_routed");
  st.qkv = gpu_.alloc(uint64_t(std::max(dTot, 1u)) * 4ull, "nc_qkv");
  st.qkvConv = gpu_.alloc(uint64_t(std::max(dTot, 1u)) * 4ull, "nc_qkv_conv");
  st.aIn = gpu_.alloc(uint64_t(std::max(c.gdpHeads, 1u)) * 4ull, "nc_ain");
  st.bIn = gpu_.alloc(uint64_t(std::max(c.gdpHeads * c.gdpHouseholder, 1u)) * 4ull, "nc_bin");
  st.zIn = gpu_.alloc(uint64_t(std::max(dO, 1u)) * 4ull, "nc_zin");
  st.gdpO = gpu_.alloc(uint64_t(std::max(dO, 1u)) * 4ull, "nc_gdpo");
  st.dsaQ = gpu_.alloc(uint64_t(std::max(dsaQ, 1u)) * 4ull, "nc_dsaq");
  st.dsaK = gpu_.alloc(uint64_t(std::max(dsaKv, 1u)) * 4ull, "nc_dsak");
  st.dsaV = gpu_.alloc(uint64_t(std::max(dsaKv, 1u)) * 4ull, "nc_dsav");
  st.dsaIdxX = gpu_.alloc(uint64_t(H) * 4ull, "nc_dsaix");
  st.dsaIdxQ = gpu_.alloc(uint64_t(std::max(c.dsaHeads * c.dsaDim, 1u)) * 4ull, "nc_dsaiq");
  st.dsaIdxK = gpu_.alloc(uint64_t(std::max(c.dsaDim, 1u)) * 4ull, "nc_dsaik");
  st.dsaIdxW = gpu_.alloc(uint64_t(std::max(c.dsaHeads, 1u)) * 4ull, "nc_dsaiw");
  st.dsaScores = gpu_.alloc(uint64_t(cap) * 4ull, "nc_dsasc");
  st.dsaSel = gpu_.alloc(uint64_t(std::max(c.dsaTopK, 1u)) * 4ull, "nc_dsasel");
  st.dsaO = gpu_.alloc(uint64_t(std::max(dsaQ, 1u)) * 4ull, "nc_dsao");
  const uint32_t maxFf = std::max({c.sharedFf, c.expertFf, 1u});
  const uint32_t maxLat = std::max(c.expertLatent, 1u);
  const uint32_t maxTopK = std::max(c.topK, 1u);
  st.denseH = gpu_.alloc(uint64_t(maxFf) * 4ull, "nc_denseh");
  st.moeLatIn = gpu_.alloc(uint64_t(maxLat) * 4ull, "nc_moeli");
  st.moeLogits = gpu_.alloc(uint64_t(std::max(c.experts, 1u)) * 4ull, "nc_moelg");
  st.moeIdx = gpu_.alloc(uint64_t(maxTopK) * 4ull, "nc_moei");
  st.moeW = gpu_.alloc(uint64_t(maxTopK) * 4ull, "nc_moew");
  st.moeExpH = gpu_.alloc(uint64_t(maxTopK) * maxFf * 4ull, "nc_moeeh");
  st.moeExpOut = gpu_.alloc(uint64_t(maxTopK) * maxLat * 4ull, "nc_moeeo");
  st.moeLatOut = gpu_.alloc(uint64_t(maxLat) * 4ull, "nc_moelo");
  const uint32_t maxK = std::max({H, dO, dsaQ, maxFf, maxLat});
  st.aRecSlotStride = (std::max(rec_stride_b(maxK, true), sq_stride_b(maxK)) + 63u) & ~63u;
  st.aRec = gpu_.alloc(uint64_t(st.aRecSlotStride) * 4ull, "nc_arec");
  st.moeARec = gpu_.alloc(uint64_t(maxTopK) * rec_stride_b(std::max(maxFf, maxLat), st.bodyRes) + 64ull, "nc_moe_arec");
  st.logits = gpu_.alloc(uint64_t(c.vocab) * 4ull, "nc_logits");

  st.ready = true;
  g_ncStates[this] = std::move(stPtr);
  pos_ = 0;
  std::fprintf(stderr, "nemochonk: initialized %u layers (cap=%u, kv=%s, body_res=%d, mtp=%d, gtt=%.2f GiB, embed=file-backed, zero-sync MoE)\n",
               c.layers, cap, st.kvQ4 ? "q4_0" : "fp32", int(st.bodyRes), int(st.mtp.loaded),
               double(gpu_.allocated()) / (1024.0 * 1024.0 * 1024.0));
}

void Model::nemochonk_reset() {
  NcState &st = nc_state(this);
  for (auto &lb : st.layers) {
    if (lb.gdpConvState.buffer) gpu_.fill_zero(lb.gdpConvState);
    if (lb.gdpRecState.buffer) gpu_.fill_zero(lb.gdpRecState);
  }
  if (st.mtp.loaded) gpu_.fill_zero(st.mtp.lastHid);
  st.hasSnap = false;
  pos_ = 0;
}

std::vector<float> Model::nemochonk_step(uint32_t token, int stopAfter) {
  (void)stopAfter;
  const auto &c = ck_.config();
  if (pos_ >= opt_.capacity) throw sq::Error("nemochonk context capacity exhausted");
  NcState &st = nc_state(this);
  const uint32_t H = c.hidden, S = c.wideStreams;
  const uint32_t dQ = c.gdpHeads * c.gdpQkDim;
  const uint32_t dK = c.gdpHeads * c.gdpHouseholder * c.gdpQkDim;
  const uint32_t dV = c.gdpHeads * c.gdpHouseholder * c.gdpVDim;
  const uint32_t dTot = dQ + dK + dV;
  const uint32_t dsaKv = c.kvHeads * c.headDim;
  const bool biasInScore = (c.routerBiasSpace == "score");

  std::vector<float> embRow(H);
  if (!ck_.embed_exl3(token, embRow.data())) throw sq::Error("nemochonk embed_exl3 failed");
  gpu_.upload(st.emb, 0, embRow.data(), uint64_t(H) * 4ull);

  gpu_.begin();
  for (uint32_t s = 0; s < S; ++s)
    gpu_.copy(st.emb, 0, st.streams, uint64_t(s) * H * 4ull, uint64_t(H) * 4ull);
  gpu_.barrier();

  for (uint32_t L = 0; L < c.layers; ++L) {
    auto &lb = st.layers[L];
    if (c.isMoe[L]) gpu_.copy(st.streams, 0, st.streamsPre, 0, uint64_t(S) * H * 4ull);
    WrReadPush rp{st.streams.address, lb.attnWrRead.address, lb.attnNorm.address, st.x.address, H, S, 1u, c.eps};
    gpu_.dispatch(st.pWrRead, rp, 1u, 1u, 1u);
    gpu_.barrier();

    if (c.isGdp[L]) {
      const bool shareGdp = lb.gdpQExl.isSq4 && lb.gdpKExl.isSq4 && lb.gdpVExl.isSq4 && lb.gdpOGateExl.isSq4;
      rec_exl3_quant_slot(gpu_, st, lb.gdpQExl, st.x.address, 0u);
      if (!shareGdp) {
        rec_exl3_quant_slot(gpu_, st, lb.gdpKExl, st.x.address, 1u);
        rec_exl3_quant_slot(gpu_, st, lb.gdpVExl, st.x.address, 2u);
        rec_exl3_quant_slot(gpu_, st, lb.gdpOGateExl, st.x.address, 3u);
      }
      rec_f16_mv(gpu_, st, lb.gdpDecay, st.x.address, st.aIn.address, H, c.gdpHeads);
      rec_f16_mv(gpu_, st, lb.gdpBeta, st.x.address, st.bIn.address, H, c.gdpHeads * c.gdpHouseholder);
      gpu_.barrier();
      rec_exl3_gemv_slot(gpu_, st, lb.gdpQExl, st.qkv.address, 0u, 0u);
      rec_exl3_gemv_slot(gpu_, st, lb.gdpKExl, st.qkv.address, shareGdp ? 0u : 1u, dQ);
      rec_exl3_gemv_slot(gpu_, st, lb.gdpVExl, st.qkv.address, shareGdp ? 0u : 2u, dQ + dK);
      rec_exl3_gemv_slot(gpu_, st, lb.gdpOGateExl, st.zIn.address, shareGdp ? 0u : 3u, 0u);
      gpu_.barrier();
      GdpConvPush cp{st.qkv.address, lb.gdpConvW.address, lb.gdpConvState.address, st.qkvConv.address,
                     1u, dTot, c.gdpConvKernel, 0u};
      gpu_.dispatch(st.pGdpConv, cp, (dTot + 255u) / 256u, 1u, 1u);
      gpu_.barrier();
      GdpRecPush recp{st.qkvConv.address, st.aIn.address, st.bIn.address, lb.gdpALog.address,
                      lb.gdpDtBias.address, lb.gdpRecState.address, st.gdpO.address,
                      1u, c.gdpHeads, c.gdpQkDim, c.gdpVDim, c.gdpHouseholder, dTot, 0.0f, 0u};
      gpu_.dispatch(st.pGdpRec, recp, c.gdpHeads, c.gdpVDim, 1u);
      gpu_.barrier();
      GdpGnPush gp{st.gdpO.address, st.zIn.address, lb.gdpONorm.address, st.gdpO.address,
                   c.gdpHeads, c.gdpVDim, c.eps, 0u};
      gpu_.dispatch(st.pGdpGn, gp, 1u, c.gdpHeads, 1u);
      gpu_.barrier();
      rec_exl3_gemv(gpu_, st, lb.gdpOExl, st.gdpO.address, st.u.address, 0u);
    } else {
      const bool shareDsa = lb.dsaQExl.isSq4 && lb.dsaKExl.isSq4 && lb.dsaVExl.isSq4;
      rec_exl3_quant_slot(gpu_, st, lb.dsaQExl, st.x.address, 0u);
      if (!shareDsa) {
        rec_exl3_quant_slot(gpu_, st, lb.dsaKExl, st.x.address, 1u);
        rec_exl3_quant_slot(gpu_, st, lb.dsaVExl, st.x.address, 2u);
      }
      rec_f16_mv(gpu_, st, lb.dsaIdxWk, st.x.address, st.dsaIdxK.address, H, c.dsaDim);
      gpu_.barrier();
      rec_exl3_gemv_slot(gpu_, st, lb.dsaQExl, st.dsaQ.address, 0u, 0u);
      rec_exl3_gemv_slot(gpu_, st, lb.dsaKExl, st.dsaK.address, shareDsa ? 0u : 1u, 0u);
      rec_exl3_gemv_slot(gpu_, st, lb.dsaVExl, st.dsaV.address, shareDsa ? 0u : 2u, 0u);
      gpu_.barrier();
      if (st.kvQ4) {
        DsaLnPush knp{st.dsaIdxK.address, lb.dsaIdxKNormW.address, lb.dsaIdxKNormB.address, st.dsaIdxK.address, c.dsaDim, c.dsaEps};
        gpu_.dispatch(st.pDsaLn, knp, 1u, 1u, 1u);
        gpu_.barrier();
        DsaKvWrQ4Push kwp{st.dsaK.address, st.dsaV.address, st.dsaIdxK.address,
                          lb.dsaKCache.address, lb.dsaVCache.address, lb.dsaIdxKCache.address,
                          pos_, c.headDim, c.dsaDim, 0u};
        gpu_.dispatch(st.pDsaKvWrQ4, kwp, 1u, 1u, 1u);
        gpu_.barrier();
      } else {
        gpu_.copy(st.dsaK, 0, lb.dsaKCache, uint64_t(pos_) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
        gpu_.copy(st.dsaV, 0, lb.dsaVCache, uint64_t(pos_) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
        DsaLnPush knp{st.dsaIdxK.address, lb.dsaIdxKNormW.address, lb.dsaIdxKNormB.address,
                      lb.dsaIdxKCache.address + uint64_t(pos_) * c.dsaDim * 4ull, c.dsaDim, c.dsaEps};
        gpu_.dispatch(st.pDsaLn, knp, 1u, 1u, 1u);
        gpu_.barrier();
      }
      const uint32_t kvLen = pos_ + 1u;
      const uint32_t useSparse = (kvLen > c.dsaTopK) ? 1u : 0u;
      if (useSparse) {
        DsaLnPush qnp{st.x.address, lb.dsaIdxQNormW.address, lb.dsaIdxQNormB.address, st.dsaIdxX.address, H, c.dsaEps};
        gpu_.dispatch(st.pDsaLn, qnp, 1u, 1u, 1u);
        gpu_.barrier();
        rec_f16_mv(gpu_, st, lb.dsaIdxWq, st.dsaIdxX.address, st.dsaIdxQ.address, H, c.dsaHeads * c.dsaDim);
        rec_f16_mv(gpu_, st, lb.dsaIdxWp, st.x.address, st.dsaIdxW.address, H, c.dsaHeads);
        gpu_.barrier();
        const float wScale = 1.0f / std::sqrt(float(c.dsaHeads * c.dsaDim));
        DsaScorePush sp{st.dsaIdxQ.address, lb.dsaIdxKCache.address, st.dsaIdxW.address, st.dsaScores.address,
                        pos_, kvLen, c.dsaHeads, c.dsaDim, kvLen, wScale};
        gpu_.dispatch(st.pDsaScore, sp, (kvLen + 3u) / 4u, 1u, 1u);
        gpu_.barrier();
        DsaTopkPush tp{st.dsaScores.address, st.dsaSel.address, pos_, c.dsaTopK, kvLen, 0u};
        gpu_.dispatch(st.pDsaTopk, tp, 1u, 1u, 1u);
        gpu_.barrier();
      }
      const float aScale = 1.0f / std::sqrt(float(c.headDim));
      DsaAttnPush ap{st.dsaQ.address, lb.dsaKCache.address, lb.dsaVCache.address, st.dsaSel.address,
                     st.dsaO.address, c.heads, c.headDim, pos_, c.dsaTopK, useSparse, aScale, 0u};
      gpu_.dispatch(st.pDsaAttn, ap, 1u, c.heads, 1u);
      gpu_.barrier();
      rec_exl3_gemv(gpu_, st, lb.dsaOExl, st.dsaO.address, st.u.address, 0u);
    }

    WrWritePush wp{st.streams.address, st.u.address, lb.attnWrWrite.address, lb.attnWrRet.address,
                   st.streamsMid.address, 1u, S, H, c.wideMaxForget};
    gpu_.dispatch(st.pWrWrite, wp, (S * H + 255u) / 256u, 1u, 1u);
    gpu_.barrier();
    if (!c.isDenseFfn[L] && !c.isMoe[L]) {
      gpu_.copy(st.streamsMid, 0, st.streams, 0, uint64_t(S) * H * 4ull);
      gpu_.barrier();
      continue;
    }

    WrReadPush frp{st.streamsMid.address, lb.ffnWrRead.address, lb.ffnNorm.address, st.x.address, H, S, 1u, c.eps};
    gpu_.dispatch(st.pWrRead, frp, 1u, 1u, 1u);
    gpu_.barrier();
    if (c.isDenseFfn[L]) {
      rec_exl3_gemv(gpu_, st, lb.denseW1, st.x.address, st.denseH.address, 0u);
      rec_exl3_relu2_gemv(gpu_, st, lb.denseW2, st.denseH.address, st.u.address, c.relu2Clamp);
    } else {
      rec_exl3_quant_slot(gpu_, st, lb.sharedW1, st.x.address, 0u);
      WrReadPush srp{st.streamsPre.address, lb.scWrRead.address, lb.scPreNorm.address, st.xSc.address, H, S, 1u, c.eps};
      gpu_.dispatch(st.pWrRead, srp, 1u, 1u, 1u);
      gpu_.barrier();
      rec_exl3_gemv_slot(gpu_, st, lb.sharedW1, st.denseH.address, 0u, 0u);
      RouterLogitsPush rlp{st.xSc.address, lb.moeGate.address, st.moeLogits.address, H, c.experts};
      gpu_.dispatch(st.pRouterLg, rlp, c.experts, 1u, 1u);
      rec_exl3_quant_slot(gpu_, st, lb.moeDown, st.xSc.address, 1u);
      gpu_.barrier();
      // sharedW2 relu2+quant (aRec[0]) in parallel with router top-K + moeDown gemv (aRec[1])
      if (lb.sharedW2.isSq4) {
        Relu2Push r2{st.denseH.address, st.denseH.address, lb.sharedW2.K, c.relu2Clamp};
        gpu_.dispatch(st.pRelu2, r2, (lb.sharedW2.K + 255u) / 256u, 1u, 1u);
      } else {
        const uint32_t aStrS = rec_stride_b(lb.sharedW2.K, st.bodyRes);
        QuantRelu2Push qsp{st.denseH.address, lb.sharedW2.suh.address, st.aRec.address, lb.sharedW2.K, lb.sharedW2.K, aStrS, c.relu2Clamp};
        gpu_.dispatch(st.pQuantRelu2, qsp, 1u, 1u, 1u);
      }
      RouterTopkPush rtp{st.moeLogits.address, lb.moeBias.address, st.moeIdx.address, st.moeW.address,
                         c.experts, c.topK, biasInScore ? 1u : 0u, c.routeScale};
      gpu_.dispatch(st.pRouterTk, rtp, 1u, 1u, 1u);
      rec_exl3_gemv_slot(gpu_, st, lb.moeDown, st.moeLatIn.address, 1u, 0u);
      gpu_.barrier();
      if (lb.sharedW2.isSq4) {
        rec_exl3_quant_slot(gpu_, st, lb.sharedW2, st.denseH.address, 0u);
        gpu_.barrier();
      }
      rec_exl3_gemv_slot(gpu_, st, lb.sharedW2, st.uShared.address, 0u, 0u);
      const uint32_t aStrW1 = rec_stride_b(c.expertLatent, st.bodyRes);
      MoeIndQuantPush q1p{st.moeLatIn.address, lb.moeDescW1.address, st.moeIdx.address, st.moeARec.address,
                          c.expertLatent, c.expertLatent, aStrW1, 1u, c.relu2Clamp, 0u};
      gpu_.dispatch(st.pMoeIndQ0, q1p, c.topK, 1u, 1u);
      gpu_.barrier();
      MoeIndGemvPush g1p{lb.moeDescW1.address, st.moeARec.address, st.moeExpH.address, st.moeIdx.address,
                         c.expertLatent, c.expertFf, aStrW1, c.expertFf, 0u, 0u};
      for (uint32_t b : {2u, 25u, 3u}) gpu_.dispatch(st.pMoeIndG[b], g1p, c.expertFf / 128u, c.topK, 1u);
      gpu_.barrier();
      const uint32_t aStrW2 = rec_stride_b(c.expertFf, st.bodyRes);
      MoeIndQuantPush q2p{st.moeExpH.address, lb.moeDescW2.address, st.moeIdx.address, st.moeARec.address,
                          c.expertFf, c.expertFf, aStrW2, 0u, c.relu2Clamp, 0u};
      gpu_.dispatch(st.pMoeIndQ1, q2p, c.topK, 1u, 1u);
      gpu_.barrier();
      MoeIndGemvPush g2p{lb.moeDescW2.address, st.moeARec.address, st.moeExpOut.address, st.moeIdx.address,
                         c.expertFf, c.expertLatent, aStrW2, c.expertLatent, 0u, 0u};
      for (uint32_t b : {2u, 25u, 3u}) gpu_.dispatch(st.pMoeIndG[b], g2p, c.expertLatent / 128u, c.topK, 1u);
      gpu_.barrier();
      MoeAccumPush acp{st.moeExpOut.address, st.moeW.address, lb.moeLatNorm.address,
                       st.moeLatOut.address, c.expertLatent, c.topK, 1u, c.eps};
      gpu_.dispatch(st.pMoeAccum, acp, 1u, 1u, 1u);
      gpu_.barrier();
      rec_exl3_gemv(gpu_, st, lb.moeUp, st.moeLatOut.address, st.uRouted.address, 0u);
      VecAddPush va{st.uRouted.address, st.uShared.address, st.u.address, H, 0u};
      gpu_.dispatch(st.pVecAdd, va, (H + 255u) / 256u, 1u, 1u);
      gpu_.barrier();
    }

    WrWritePush fwp{st.streamsMid.address, st.u.address, lb.ffnWrWrite.address, lb.ffnWrRet.address,
                    st.streams.address, 1u, S, H, c.wideMaxForget};
    gpu_.dispatch(st.pWrWrite, fwp, (S * H + 255u) / 256u, 1u, 1u);
    gpu_.barrier();
  }

  WrReadPush outRp{st.streams.address, st.wrReadout.address, st.finalNorm.address, st.x.address, H, S, 1u, c.eps};
  gpu_.dispatch(st.pWrRead, outRp, 1u, 1u, 1u);
  gpu_.barrier();
  if (st.mtp.loaded) gpu_.copy(st.x, 0, st.mtp.lastHid, 0, uint64_t(H) * 4ull);
  if (stopAfter != -2) {
    rec_exl3_gemv(gpu_, st, st.lmHead, st.x.address, st.logits.address, 0u, true);
  }
  gpu_.submit_wait();

  std::vector<float> logits;
  if (stopAfter != -2) {
    logits.resize(c.vocab);
    gpu_.download(st.logits, 0, logits.data(), uint64_t(c.vocab) * 4ull);
  }
  pos_++;
  return logits;
}

void Model::nemochonk_prefill(const std::vector<uint32_t> &ids) {
  for (size_t i = 0; i < ids.size(); ++i)
    (void)nemochonk_step(ids[i], (i + 1 < ids.size()) ? -2 : -1);
}

void Model::nemochonk_verify_forward(const std::vector<uint32_t> &tokens,
                                     std::vector<std::vector<float>> &outLogits) {
  NcState &st = nc_state(this);
  // Snapshot GDP recurrent + conv state (~24.5 MiB total) before advancing.
  gpu_.begin();
  for (auto &lb : st.layers) {
    if (lb.gdpConvState.buffer) gpu_.copy(lb.gdpConvState, 0, lb.snapConv, 0, lb.gdpConvState.size);
    if (lb.gdpRecState.buffer) gpu_.copy(lb.gdpRecState, 0, lb.snapRec, 0, lb.gdpRecState.size);
  }
  gpu_.submit_wait();
  st.snapPos = pos_;
  st.hasSnap = true;

  outLogits.clear();
  outLogits.reserve(tokens.size());
  for (uint32_t tok : tokens) outLogits.push_back(nemochonk_step(tok, -1));
}

void Model::nemochonk_verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                                    const std::vector<float> &finalLogits) {
  (void)finalLogits;
  NcState &st = nc_state(this);
  if (!st.hasSnap) return;
  if (keep < tokens.size()) {
    // Restore exact GDP state & pos_, replay ONLY the accepted prefix!
    gpu_.begin();
    for (auto &lb : st.layers) {
      if (lb.gdpConvState.buffer) gpu_.copy(lb.snapConv, 0, lb.gdpConvState, 0, lb.gdpConvState.size);
      if (lb.gdpRecState.buffer) gpu_.copy(lb.snapRec, 0, lb.gdpRecState, 0, lb.gdpRecState.size);
    }
    gpu_.submit_wait();
    pos_ = st.snapPos;
    for (uint32_t i = 0; i < keep; ++i) (void)nemochonk_step(tokens[i], -1);
  }
  st.hasSnap = false;
}

std::vector<float> Model::nemochonk_mtp_draft(uint32_t token, uint32_t mtpPos) {
  NcState &st = nc_state(this);
  if (!st.mtp.loaded) throw sq::Error("nemochonk_mtp_draft requires MTP enabled");
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, dsaKv = c.kvHeads * c.headDim;
  auto &m = st.mtp;
  if (mtpPos >= opt_.capacity) throw sq::Error("nemochonk MTP capacity exhausted");

  std::vector<float> embRow(H);
  if (!ck_.embed_exl3(token, embRow.data())) throw sq::Error("nemochonk embed_exl3 failed");
  gpu_.upload(st.emb, 0, embRow.data(), uint64_t(H) * 4ull);

  gpu_.begin();
  // fc(cat(pre_fc_norm_embedding(emb), pre_fc_norm_hidden(lastHid)))
  rec_rms_single(gpu_, st, st.emb.address, m.preEmbNorm, m.catBuf.address, H, c.eps);
  rec_rms_single(gpu_, st, m.lastHid.address, m.preHidNorm, m.catBuf.address + uint64_t(H) * 4ull, H, c.eps);
  gpu_.barrier();
  rec_bf16_mv(gpu_, st, m.fc, m.catBuf.address, m.x.address, 2u * H, H);
  gpu_.barrier();

  // Single-stream DSA mixer
  rec_rms_single(gpu_, st, m.x.address, m.attnNorm, m.xNorm.address, H, c.eps);
  gpu_.barrier();
  rec_bf16_mv(gpu_, st, m.q, m.xNorm.address, st.dsaQ.address, H, c.heads * c.headDim);
  rec_bf16_mv(gpu_, st, m.k, m.xNorm.address, st.dsaK.address, H, dsaKv);
  rec_bf16_mv(gpu_, st, m.v, m.xNorm.address, st.dsaV.address, H, dsaKv);
  rec_f16_mv(gpu_, st, m.idxWk, m.xNorm.address, st.dsaIdxK.address, H, c.dsaDim);
  gpu_.barrier();
  if (st.kvQ4) {
    DsaLnPush knp{st.dsaIdxK.address, m.idxKNormW.address, m.idxKNormB.address, st.dsaIdxK.address, c.dsaDim, c.dsaEps};
    gpu_.dispatch(st.pDsaLn, knp, 1u, 1u, 1u);
    gpu_.barrier();
    DsaKvWrQ4Push kwp{st.dsaK.address, st.dsaV.address, st.dsaIdxK.address,
                      m.kCache.address, m.vCache.address, m.idxKCache.address, mtpPos, c.headDim, c.dsaDim, 0u};
    gpu_.dispatch(st.pDsaKvWrQ4, kwp, 1u, 1u, 1u);
    gpu_.barrier();
  } else {
    gpu_.copy(st.dsaK, 0, m.kCache, uint64_t(mtpPos) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
    gpu_.copy(st.dsaV, 0, m.vCache, uint64_t(mtpPos) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
    DsaLnPush knp{st.dsaIdxK.address, m.idxKNormW.address, m.idxKNormB.address,
                  m.idxKCache.address + uint64_t(mtpPos) * c.dsaDim * 4ull, c.dsaDim, c.dsaEps};
    gpu_.dispatch(st.pDsaLn, knp, 1u, 1u, 1u);
    gpu_.barrier();
  }
  const uint32_t kvLen = mtpPos + 1u;
  const uint32_t useSparse = (kvLen > c.dsaTopK) ? 1u : 0u;
  if (useSparse) {
    DsaLnPush qnp{m.xNorm.address, m.idxQNormW.address, m.idxQNormB.address, st.dsaIdxX.address, H, c.dsaEps};
    gpu_.dispatch(st.pDsaLn, qnp, 1u, 1u, 1u);
    gpu_.barrier();
    rec_f16_mv(gpu_, st, m.idxWq, st.dsaIdxX.address, st.dsaIdxQ.address, H, c.dsaHeads * c.dsaDim);
    rec_f16_mv(gpu_, st, m.idxWp, m.xNorm.address, st.dsaIdxW.address, H, c.dsaHeads);
    gpu_.barrier();
    const float wScale = 1.0f / std::sqrt(float(c.dsaHeads * c.dsaDim));
    DsaScorePush sp{st.dsaIdxQ.address, m.idxKCache.address, st.dsaIdxW.address, st.dsaScores.address,
                    mtpPos, kvLen, c.dsaHeads, c.dsaDim, kvLen, wScale};
    gpu_.dispatch(st.pDsaScore, sp, (kvLen + 3u) / 4u, 1u, 1u);
    gpu_.barrier();
    DsaTopkPush tp{st.dsaScores.address, st.dsaSel.address, mtpPos, c.dsaTopK, kvLen, 0u};
    gpu_.dispatch(st.pDsaTopk, tp, 1u, 1u, 1u);
    gpu_.barrier();
  }
  DsaAttnPush ap{st.dsaQ.address, m.kCache.address, m.vCache.address, st.dsaSel.address, st.dsaO.address,
                 c.heads, c.headDim, mtpPos, c.dsaTopK, useSparse, 1.0f / std::sqrt(float(c.headDim)), 0u};
  gpu_.dispatch(st.pDsaAttn, ap, 1u, c.heads, 1u);
  gpu_.barrier();
  rec_bf16_mv(gpu_, st, m.o, st.dsaO.address, st.u.address, c.heads * c.headDim, H);
  gpu_.barrier();
  gpu_.copy(m.x, 0, m.xPre, 0, uint64_t(H) * 4ull);
  VecAddPush va0{m.x.address, st.u.address, m.x.address, H, 0u};
  gpu_.dispatch(st.pVecAdd, va0, (H + 255u) / 256u, 1u, 1u);
  gpu_.barrier();

  // Single-stream Shortcut MoE (BF16 dense + 2-bit EXL3 experts!)
  rec_rms_single(gpu_, st, m.x.address, m.ffnNorm, m.xNorm.address, H, c.eps);
  rec_rms_single(gpu_, st, m.xPre.address, m.scPreNorm, st.xSc.address, H, c.eps);
  gpu_.barrier();
  rec_bf16_mv(gpu_, st, m.sharedW1, m.xNorm.address, st.denseH.address, H, c.expertFf);
  gpu_.barrier();
  Relu2Push r2{st.denseH.address, st.denseH.address, c.expertFf, c.relu2Clamp};
  gpu_.dispatch(st.pRelu2, r2, (c.expertFf + 255u) / 256u, 1u, 1u);
  gpu_.barrier();
  rec_bf16_mv(gpu_, st, m.sharedW2, st.denseH.address, st.uShared.address, c.expertFf, H);

  RouterLogitsPush rlp{st.xSc.address, m.moeGate.address, st.moeLogits.address, H, c.experts};
  gpu_.dispatch(st.pRouterLgMtp, rlp, c.experts, 1u, 1u);
  gpu_.barrier();
  RouterTopkPush rtp{st.moeLogits.address, m.moeBias.address, st.moeIdx.address, st.moeW.address,
                     c.experts, c.topK, (c.routerBiasSpace == "score") ? 1u : 0u, c.routeScale};
  gpu_.dispatch(st.pRouterTk, rtp, 1u, 1u, 1u);
  rec_bf16_mv(gpu_, st, m.moeDown, st.xSc.address, st.moeLatIn.address, H, c.expertLatent);
  gpu_.barrier();

  const uint32_t aStrW1 = rec_stride_b(c.expertLatent, st.bodyRes);
  MoeIndQuantPush q1p{st.moeLatIn.address, m.descW1.address, st.moeIdx.address, st.moeARec.address,
                      c.expertLatent, c.expertLatent, aStrW1, 1u, c.relu2Clamp, 0u};
  gpu_.dispatch(st.pMoeIndQ0, q1p, c.topK, 1u, 1u);
  gpu_.barrier();
  MoeIndGemvPush g1p{m.descW1.address, st.moeARec.address, st.moeExpH.address, st.moeIdx.address,
                     c.expertLatent, c.expertFf, aStrW1, c.expertFf, 0u, 0u};
  for (uint32_t b : {2u, 25u, 3u}) gpu_.dispatch(st.pMoeIndG[b], g1p, c.expertFf / 128u, c.topK, 1u);
  gpu_.barrier();
  const uint32_t aStrW2 = rec_stride_b(c.expertFf, st.bodyRes);
  MoeIndQuantPush q2p{st.moeExpH.address, m.descW2.address, st.moeIdx.address, st.moeARec.address,
                      c.expertFf, c.expertFf, aStrW2, 0u, c.relu2Clamp, 0u};
  gpu_.dispatch(st.pMoeIndQ1, q2p, c.topK, 1u, 1u);
  gpu_.barrier();
  MoeIndGemvPush g2p{m.descW2.address, st.moeARec.address, st.moeExpOut.address, st.moeIdx.address,
                     c.expertFf, c.expertLatent, aStrW2, c.expertLatent, 0u, 0u};
  for (uint32_t b : {2u, 25u, 3u}) gpu_.dispatch(st.pMoeIndG[b], g2p, c.expertLatent / 128u, c.topK, 1u);
  gpu_.barrier();
  MoeAccumPush acp{st.moeExpOut.address, st.moeW.address, m.moeLatNorm.address,
                   st.moeLatOut.address, c.expertLatent, c.topK, 1u, c.eps};
  gpu_.dispatch(st.pMoeAccum, acp, 1u, 1u, 1u);
  gpu_.barrier();
  rec_bf16_mv(gpu_, st, m.moeUp, st.moeLatOut.address, st.uRouted.address, c.expertLatent, H);
  gpu_.barrier();
  VecAddPush va1{st.uRouted.address, st.uShared.address, st.u.address, H, 0u};
  gpu_.dispatch(st.pVecAdd, va1, (H + 255u) / 256u, 1u, 1u);
  gpu_.barrier();
  VecAddPush va2{m.x.address, st.u.address, m.x.address, H, 0u};
  gpu_.dispatch(st.pVecAdd, va2, (H + 255u) / 256u, 1u, 1u);
  gpu_.barrier();

  rec_rms_single(gpu_, st, m.x.address, m.norm, m.xNorm.address, H, c.eps);
  gpu_.barrier();
  rec_exl3_gemv(gpu_, st, st.lmHead, m.xNorm.address, st.logits.address, 0u, true);
  gpu_.submit_wait();

  std::vector<float> logits(c.vocab);
  gpu_.download(st.logits, 0, logits.data(), uint64_t(c.vocab) * 4ull);
  return logits;
}

} // namespace eng
