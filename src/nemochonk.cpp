// NemoChonk-Nano-95B-A7B (Mistral 5) EXL3 Vulkan forward pass for Radeon 780M (gfx1103).
// Phase 2: correctness-first E2E autoregressive decode + prefill.
//   - Reuses shifter-780m's battle-tested glimmer_exl3_quant + exl3_gemv ({2, 2.5, 3, 4, 5, 6} bpw).
//   - File-backed BF16 embed_tokens via Checkpoint::embed_exl3() (0 GTT!).
//   - Mixed-bpw routed experts ({2, 2.5, 3} bpw) dispatched directly via per-expert NcExpertGpu table.
//   - Exact 3-stream Wide Residual + Latent Shortcut MoE (routed branch reads streams_pre).
//   - 32x GDP (P=3 Householder) + 8x NoPE Sparse MQA with DSA Lightning Indexer (dense/sparse).
#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace eng {
namespace {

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
struct Relu2Push {
  uint64_t x, y;
  uint32_t n;
  float clampScale;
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
struct MoeAccumPush {
  uint64_t expertOut, topW, normW, out_;
  uint32_t D, topK, hasNorm;
  float eps;
};
struct F16MatvecPush {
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
struct NcExl3GemvPush {
  uint64_t trellis, a_rec, svh, out_, sel;
  uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff;
};

struct NcExl3Buf {
  vk::Buffer trellis, suh, svh;
  uint32_t K = 0, N = 0, bits = 0;
};

struct NcExpertBuf {
  NcExl3Buf w1, w2;
};

struct NcLayerBuf {
  // Wide residual + norms
  vk::Buffer attnWrRead, attnWrWrite, attnWrRet, attnNorm;
  vk::Buffer ffnWrRead, ffnWrWrite, ffnWrRet, ffnNorm;
  // GDP
  vk::Buffer gdpQ, gdpK, gdpV, gdpOGate, gdpO;
  NcExl3Buf gdpQExl, gdpKExl, gdpVExl, gdpOGateExl, gdpOExl;
  vk::Buffer gdpDecay, gdpBeta, gdpConvW, gdpALog, gdpDtBias, gdpONorm;
  vk::Buffer gdpConvState, gdpRecState;
  // DSA
  NcExl3Buf dsaQExl, dsaKExl, dsaVExl, dsaOExl;
  vk::Buffer dsaIdxQNormW, dsaIdxQNormB, dsaIdxWq, dsaIdxWk;
  vk::Buffer dsaIdxKNormW, dsaIdxKNormB, dsaIdxWp;
  vk::Buffer dsaKCache, dsaVCache, dsaIdxKCache;
  // Dense FFN
  NcExl3Buf denseW1, denseW2;
  // Latent Shortcut MoE
  vk::Buffer scWrRead, scPreNorm, moeGate, moeBias, moeLatNorm;
  NcExl3Buf moeDown, moeUp, sharedW1, sharedW2;
  std::vector<NcExpertBuf> experts;
};

struct NcState {
  vk::Buffer wrReadout, finalNorm;
  NcExl3Buf lmHead;
  std::vector<NcLayerBuf> layers;
  // Scratch
  vk::Buffer emb, streams, streamsPre, streamsMid;
  vk::Buffer x, xSc, u, uShared, uRouted;
  vk::Buffer qkv, qkvConv, aIn, bIn, zIn, gdpO;
  vk::Buffer dsaQ, dsaK, dsaV, dsaIdxX, dsaIdxQ, dsaIdxK, dsaIdxW, dsaScores, dsaSel, dsaO;
  vk::Buffer denseH, moeLatIn, moeIdx, moeW, moeExpOut, moeExpH, moeLatOut;
  vk::Buffer aRec, logits;
  // Pipelines
  vk::Pipeline pWrRead, pWrWrite, pRelu2;
  vk::Pipeline pGdpConv, pGdpRec, pGdpGn;
  vk::Pipeline pDsaLn, pDsaScore, pDsaTopk, pDsaAttn;
  vk::Pipeline pMoeRouter, pMoeAccum;
  vk::Pipeline pF16Mv, pVecAdd, pQuant;
  std::map<uint32_t, vk::Pipeline> pGemv;
  bool ready = false;

  void free_exl(vk::Gpu &g, NcExl3Buf &e) {
    g.free(e.trellis);
    g.free(e.suh);
    g.free(e.svh);
  }
  void free_all(vk::Gpu &g) {
    if (!ready) return;
    g.free(wrReadout);
    g.free(finalNorm);
    free_exl(g, lmHead);
    for (auto &L : layers) {
      g.free(L.attnWrRead); g.free(L.attnWrWrite); g.free(L.attnWrRet); g.free(L.attnNorm);
      g.free(L.ffnWrRead); g.free(L.ffnWrWrite); g.free(L.ffnWrRet); g.free(L.ffnNorm);
      free_exl(g, L.gdpQExl); free_exl(g, L.gdpKExl); free_exl(g, L.gdpVExl);
      free_exl(g, L.gdpOGateExl); free_exl(g, L.gdpOExl);
      g.free(L.gdpDecay); g.free(L.gdpBeta); g.free(L.gdpConvW);
      g.free(L.gdpALog); g.free(L.gdpDtBias); g.free(L.gdpONorm);
      g.free(L.gdpConvState); g.free(L.gdpRecState);
      free_exl(g, L.dsaQExl); free_exl(g, L.dsaKExl); free_exl(g, L.dsaVExl); free_exl(g, L.dsaOExl);
      g.free(L.dsaIdxQNormW); g.free(L.dsaIdxQNormB); g.free(L.dsaIdxWq); g.free(L.dsaIdxWk);
      g.free(L.dsaIdxKNormW); g.free(L.dsaIdxKNormB); g.free(L.dsaIdxWp);
      g.free(L.dsaKCache); g.free(L.dsaVCache); g.free(L.dsaIdxKCache);
      free_exl(g, L.denseW1); free_exl(g, L.denseW2);
      g.free(L.scWrRead); g.free(L.scPreNorm); g.free(L.moeGate); g.free(L.moeBias); g.free(L.moeLatNorm);
      free_exl(g, L.moeDown); free_exl(g, L.moeUp); free_exl(g, L.sharedW1); free_exl(g, L.sharedW2);
      for (auto &ex : L.experts) { free_exl(g, ex.w1); free_exl(g, ex.w2); }
    }
    layers.clear();
    for (auto *b : {&emb, &streams, &streamsPre, &streamsMid, &x, &xSc, &u, &uShared, &uRouted,
                    &qkv, &qkvConv, &aIn, &bIn, &zIn, &gdpO,
                    &dsaQ, &dsaK, &dsaV, &dsaIdxX, &dsaIdxQ, &dsaIdxK, &dsaIdxW, &dsaScores, &dsaSel, &dsaO,
                    &denseH, &moeLatIn, &moeIdx, &moeW, &moeExpOut, &moeExpH, &moeLatOut, &aRec, &logits}) {
      g.free(*b);
    }
    ready = false;
  }
};

// Keep one NcState per Model instance (supports multiple Model objects in tests).
std::map<const Model *, std::unique_ptr<NcState>> g_ncStates;

NcState &nc_state(const Model *m) {
  auto it = g_ncStates.find(m);
  if (it == g_ncStates.end()) throw sq::Error("nemochonk state not initialized");
  return *it->second;
}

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
  out.bits = w.exl3Bits;
  out.trellis = upload_raw(g, ck, w.core);
  out.suh = upload_raw(g, ck, w.suh);
  out.svh = upload_raw(g, ck, w.svh);
  return out;
}

void rec_exl3_gemv(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t inAddr, uint64_t outAddr,
                   uint32_t outColOff = 0u) {
  const uint32_t aStride = (16u + 2u * w.K + 15u) & ~15u;
  NcQuantPush qp{inAddr, w.suh.address, st.aRec.address, w.K, w.K, aStride, 0u};
  g.dispatch(st.pQuant, qp, 1u, 1u, 1u);
  g.barrier();
  auto pit = st.pGemv.find(w.bits);
  if (pit == st.pGemv.end())
    throw sq::Error("nemochonk unsupported EXL3 bits: " + std::to_string(w.bits));
  NcExl3GemvPush gp{w.trellis.address, st.aRec.address, w.svh.address, outAddr, 0ull,
                    w.K, w.N, 0u, aStride, w.N, outColOff};
  g.dispatch(pit->second, gp, w.N / 128u, 1u, 1u);
}

void rec_f16_mv(vk::Gpu &g, NcState &st, const vk::Buffer &w, uint64_t inAddr, uint64_t outAddr,
                uint32_t K, uint32_t N) {
  F16MatvecPush mp{inAddr, w.address, outAddr, K, N};
  g.dispatch(st.pF16Mv, mp, N, 1u, 1u);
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
  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };

  st.pWrRead = mk("nc_wr_read_norm", sizeof(WrReadPush));
  st.pWrWrite = mk("nc_wr_write", sizeof(WrWritePush));
  st.pRelu2 = mk("nc_clamped_relu2", sizeof(Relu2Push));
  st.pGdpConv = mk("nc_gdp_conv", sizeof(GdpConvPush));
  st.pGdpRec = mk("nc_gdp_rec", sizeof(GdpRecPush));
  st.pGdpGn = mk("nc_gdp_gate_norm", sizeof(GdpGnPush));
  st.pDsaLn = mk("nc_dsa_layernorm", sizeof(DsaLnPush));
  st.pDsaScore = mk("nc_dsa_score", sizeof(DsaScorePush));
  st.pDsaTopk = mk("nc_dsa_topk", sizeof(DsaTopkPush));
  st.pDsaAttn = mk("nc_dsa_attn", sizeof(DsaAttnPush));
  st.pMoeRouter = mk("nc_moe_router", sizeof(MoeRouterPush));
  st.pMoeAccum = mk("nc_moe_accum", sizeof(MoeAccumPush));
  st.pF16Mv = mk("nc_f16_matvec", sizeof(F16MatvecPush));
  st.pVecAdd = mk("nc_vec_add", sizeof(VecAddPush));
  st.pQuant = mk("glimmer_exl3_quant", sizeof(NcQuantPush), {0u, 0u, 1u});
  for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
    uint32_t nWaves = (b == 5u || b == 6u) ? 2u : 1u;
    st.pGemv[b] = mk("exl3_gemv", sizeof(NcExl3GemvPush), {b, 1u, 0u, nWaves});
  }

  // Upload weights (embed_tokens stays file-backed via pread -> 0 GTT!)
  st.wrReadout = upload_raw(gpu_, ck_, "text.wr_readout");
  st.finalNorm = upload_raw(gpu_, ck_, "text.final_norm");
  st.lmHead = upload_exl3(gpu_, ck_, "text.output_head");

  const uint32_t H = c.hidden;
  const uint32_t S = c.wideStreams;
  const uint32_t dQ = c.gdpHeads * c.gdpQkDim;
  const uint32_t dK = c.gdpHeads * c.gdpHouseholder * c.gdpQkDim;
  const uint32_t dV = c.gdpHeads * c.gdpHouseholder * c.gdpVDim;
  const uint32_t dO = c.gdpHeads * c.gdpVDim;
  const uint32_t dTot = dQ + dK + dV;
  const uint32_t dsaQ = c.heads * c.headDim;
  const uint32_t dsaKv = c.kvHeads * c.headDim;
  const uint32_t cap = opt_.capacity;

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
      lb.dsaKCache = gpu_.alloc(uint64_t(cap) * dsaKv * 4ull, "nc_dsa_kc");
      lb.dsaVCache = gpu_.alloc(uint64_t(cap) * dsaKv * 4ull, "nc_dsa_vc");
      lb.dsaIdxKCache = gpu_.alloc(uint64_t(cap) * c.dsaDim * 4ull, "nc_dsa_ikc");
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
      lb.gdpConvState = gpu_.alloc(uint64_t(dTot) * (c.gdpConvKernel - 1u) * 4ull, "nc_gdp_cst");
      lb.gdpRecState = gpu_.alloc(uint64_t(c.gdpHeads) * c.gdpVDim * c.gdpQkDim * 4ull, "nc_gdp_rst");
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
      lb.experts.resize(erefs.size());
      for (size_t e = 0; e < erefs.size(); ++e) {
        lb.experts[e].w1 = upload_exl3(gpu_, ck_, erefs[e].w1);
        lb.experts[e].w2 = upload_exl3(gpu_, ck_, erefs[e].w2);
      }
    }
  }

  // Scratch buffers (T=1 decode + prefill loop)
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
  st.moeIdx = gpu_.alloc(uint64_t(maxTopK) * 4ull, "nc_moei");
  st.moeW = gpu_.alloc(uint64_t(maxTopK) * 4ull, "nc_moew");
  st.moeExpOut = gpu_.alloc(uint64_t(maxTopK) * maxLat * 4ull, "nc_moeeo");
  st.moeExpH = gpu_.alloc(uint64_t(maxFf) * 4ull, "nc_moeeh");
  st.moeLatOut = gpu_.alloc(uint64_t(maxLat) * 4ull, "nc_moelo");

  const uint32_t maxK = std::max({H, dO, dsaQ, maxFf, maxLat});
  st.aRec = gpu_.alloc((16ull + 2ull * maxK + 64ull), "nc_arec");
  st.logits = gpu_.alloc(uint64_t(c.vocab) * 4ull, "nc_logits");

  st.ready = true;
  g_ncStates[this] = std::move(stPtr);
  pos_ = 0;
  std::fprintf(stderr, "nemochonk: initialized %u layers (cap=%u, gtt=%.2f GiB, embed=file-backed)\n",
               c.layers, cap, double(gpu_.allocated()) / (1024.0 * 1024.0 * 1024.0));
}

void Model::nemochonk_reset() {
  NcState &st = nc_state(this);
  for (auto &lb : st.layers) {
    if (lb.gdpConvState.buffer) gpu_.fill_zero(lb.gdpConvState);
    if (lb.gdpRecState.buffer) gpu_.fill_zero(lb.gdpRecState);
  }
  pos_ = 0;
}

std::vector<float> Model::nemochonk_step(uint32_t token, int stopAfter) {
  (void)stopAfter;
  const auto &c = ck_.config();
  if (pos_ >= opt_.capacity) throw sq::Error("nemochonk context capacity exhausted");
  NcState &st = nc_state(this);
  const uint32_t H = c.hidden;
  const uint32_t S = c.wideStreams;
  const uint32_t dQ = c.gdpHeads * c.gdpQkDim;
  const uint32_t dK = c.gdpHeads * c.gdpHouseholder * c.gdpQkDim;
  const uint32_t dV = c.gdpHeads * c.gdpHouseholder * c.gdpVDim;
  const uint32_t dTot = dQ + dK + dV;
  const uint32_t dsaKv = c.kvHeads * c.headDim;
  const bool biasInScore = (c.routerBiasSpace == "score");

  // 1. File-backed embedding lookup (pread 1 row) -> expand into S=3 streams
  std::vector<float> embRow(H);
  if (!ck_.embed_exl3(token, embRow.data()))
    throw sq::Error("nemochonk embed_exl3 failed");
  gpu_.upload(st.emb, 0, embRow.data(), uint64_t(H) * 4ull);
  gpu_.begin();
  for (uint32_t s = 0; s < S; ++s)
    gpu_.copy(st.emb, 0, st.streams, uint64_t(s) * H * 4ull, uint64_t(H) * 4ull);
  gpu_.barrier();

  for (uint32_t L = 0; L < c.layers; ++L) {
    auto &lb = st.layers[L];
    if (c.isMoe[L]) {
      gpu_.copy(st.streams, 0, st.streamsPre, 0, uint64_t(S) * H * 4ull);
    }
    WrReadPush rp{st.streams.address, lb.attnWrRead.address, lb.attnNorm.address, st.x.address,
                  H, S, 1u, c.eps};
    gpu_.dispatch(st.pWrRead, rp, 1u, 1u, 1u);
    gpu_.barrier();

    if (c.isGdp[L]) {
      // Q, K, V directly into ncQkv_ slices (zero copy!)
      rec_exl3_gemv(gpu_, st, lb.gdpQExl, st.x.address, st.qkv.address, 0u);
      rec_exl3_gemv(gpu_, st, lb.gdpKExl, st.x.address, st.qkv.address, dQ);
      rec_exl3_gemv(gpu_, st, lb.gdpVExl, st.x.address, st.qkv.address, dQ + dK);
      rec_exl3_gemv(gpu_, st, lb.gdpOGateExl, st.x.address, st.zIn.address, 0u);
      rec_f16_mv(gpu_, st, lb.gdpDecay, st.x.address, st.aIn.address, H, c.gdpHeads);
      rec_f16_mv(gpu_, st, lb.gdpBeta, st.x.address, st.bIn.address, H, c.gdpHeads * c.gdpHouseholder);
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
      gpu_.barrier();
    } else {
      // DSA Sparse MQA (NoPE)
      rec_exl3_gemv(gpu_, st, lb.dsaQExl, st.x.address, st.dsaQ.address, 0u);
      rec_exl3_gemv(gpu_, st, lb.dsaKExl, st.x.address, st.dsaK.address, 0u);
      rec_exl3_gemv(gpu_, st, lb.dsaVExl, st.x.address, st.dsaV.address, 0u);
      rec_f16_mv(gpu_, st, lb.dsaIdxWk, st.x.address, st.dsaIdxK.address, H, c.dsaDim);
      gpu_.barrier();

      gpu_.copy(st.dsaK, 0, lb.dsaKCache, uint64_t(pos_) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
      gpu_.copy(st.dsaV, 0, lb.dsaVCache, uint64_t(pos_) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
      DsaLnPush knp{st.dsaIdxK.address, lb.dsaIdxKNormW.address, lb.dsaIdxKNormB.address,
                    lb.dsaIdxKCache.address + uint64_t(pos_) * c.dsaDim * 4ull, c.dsaDim, c.dsaEps};
      gpu_.dispatch(st.pDsaLn, knp, 1u, 1u, 1u);
      gpu_.barrier();

      const uint32_t kvLen = pos_ + 1u;
      const uint32_t useSparse = (kvLen > c.dsaTopK) ? 1u : 0u;
      if (useSparse) {
        DsaLnPush qnp{st.x.address, lb.dsaIdxQNormW.address, lb.dsaIdxQNormB.address,
                      st.dsaIdxX.address, H, c.dsaEps};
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
      gpu_.barrier();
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

    WrReadPush frp{st.streamsMid.address, lb.ffnWrRead.address, lb.ffnNorm.address, st.x.address,
                   H, S, 1u, c.eps};
    gpu_.dispatch(st.pWrRead, frp, 1u, 1u, 1u);
    gpu_.barrier();

    if (c.isDenseFfn[L]) {
      rec_exl3_gemv(gpu_, st, lb.denseW1, st.x.address, st.denseH.address, 0u);
      gpu_.barrier();
      Relu2Push r2{st.denseH.address, st.denseH.address, c.sharedFf, c.relu2Clamp};
      gpu_.dispatch(st.pRelu2, r2, (c.sharedFf + 255u) / 256u, 1u, 1u);
      gpu_.barrier();
      rec_exl3_gemv(gpu_, st, lb.denseW2, st.denseH.address, st.u.address, 0u);
      gpu_.barrier();
    } else {
      // Shared expert (reads streams_mid post-norm st.x)
      rec_exl3_gemv(gpu_, st, lb.sharedW1, st.x.address, st.denseH.address, 0u);
      gpu_.barrier();
      Relu2Push r2s{st.denseH.address, st.denseH.address, c.expertFf, c.relu2Clamp};
      gpu_.dispatch(st.pRelu2, r2s, (c.expertFf + 255u) / 256u, 1u, 1u);
      gpu_.barrier();
      rec_exl3_gemv(gpu_, st, lb.sharedW2, st.denseH.address, st.uShared.address, 0u);

      // Shortcut MoE branch reads streams_pre!
      WrReadPush srp{st.streamsPre.address, lb.scWrRead.address, lb.scPreNorm.address, st.xSc.address,
                     H, S, 1u, c.eps};
      gpu_.dispatch(st.pWrRead, srp, 1u, 1u, 1u);
      gpu_.barrier();

      MoeRouterPush rtp{st.xSc.address, lb.moeGate.address, lb.moeBias.address,
                        st.moeIdx.address, st.moeW.address, H, c.experts, c.topK,
                        biasInScore ? 1u : 0u, c.routeScale, 0u};
      gpu_.dispatch(st.pMoeRouter, rtp, 1u, 1u, 1u);
      rec_exl3_gemv(gpu_, st, lb.moeDown, st.xSc.address, st.moeLatIn.address, 0u);
      gpu_.submit_wait();

      std::vector<uint32_t> sel(c.topK);
      gpu_.download(st.moeIdx, 0, sel.data(), uint64_t(c.topK) * 4ull);

      gpu_.begin();
      for (uint32_t k = 0; k < c.topK; ++k) {
        const auto &ex = lb.experts[sel[k]];
        rec_exl3_gemv(gpu_, st, ex.w1, st.moeLatIn.address, st.moeExpH.address, 0u);
        gpu_.barrier();
        Relu2Push r2e{st.moeExpH.address, st.moeExpH.address, c.expertFf, c.relu2Clamp};
        gpu_.dispatch(st.pRelu2, r2e, (c.expertFf + 255u) / 256u, 1u, 1u);
        gpu_.barrier();
        rec_exl3_gemv(gpu_, st, ex.w2, st.moeExpH.address,
                      st.moeExpOut.address + uint64_t(k) * c.expertLatent * 4ull, 0u);
        gpu_.barrier();
      }
      MoeAccumPush acp{st.moeExpOut.address, st.moeW.address, lb.moeLatNorm.address,
                       st.moeLatOut.address, c.expertLatent, c.topK, 1u, c.eps};
      gpu_.dispatch(st.pMoeAccum, acp, 1u, 1u, 1u);
      gpu_.barrier();

      rec_exl3_gemv(gpu_, st, lb.moeUp, st.moeLatOut.address, st.uRouted.address, 0u);
      gpu_.barrier();
      VecAddPush va{st.uRouted.address, st.uShared.address, st.u.address, H, 0u};
      gpu_.dispatch(st.pVecAdd, va, (H + 255u) / 256u, 1u, 1u);
      gpu_.barrier();
    }

    WrWritePush fwp{st.streamsMid.address, st.u.address, lb.ffnWrWrite.address, lb.ffnWrRet.address,
                    st.streams.address, 1u, S, H, c.wideMaxForget};
    gpu_.dispatch(st.pWrWrite, fwp, (S * H + 255u) / 256u, 1u, 1u);
    gpu_.barrier();
  }

  // Final Wide Residual readout + RMSNorm + 6-bit EXL3 lm_head
  WrReadPush outRp{st.streams.address, st.wrReadout.address, st.finalNorm.address, st.x.address,
                   H, S, 1u, c.eps};
  gpu_.dispatch(st.pWrRead, outRp, 1u, 1u, 1u);
  gpu_.barrier();
  rec_exl3_gemv(gpu_, st, st.lmHead, st.x.address, st.logits.address, 0u);
  gpu_.submit_wait();

  std::vector<float> logits(c.vocab);
  gpu_.download(st.logits, 0, logits.data(), uint64_t(c.vocab) * 4ull);
  pos_++;
  return logits;
}

void Model::nemochonk_prefill(const std::vector<uint32_t> &ids) {
  for (uint32_t tok : ids) (void)nemochonk_step(tok, -1);
}

} // namespace eng
