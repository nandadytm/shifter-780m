// NemoChonk-Nano-95B-A7B (Mistral 5) EXL3 Vulkan forward pass for Radeon 780M (gfx1103).
// Phase 4: zero-sync single-command-buffer decode, indirect mixed-bpw MoE, Q4_0 DSA KV,
//          fused ClampedReLU2+EXL3 quantizer, GDP snapshot/rollback verify_forward/commit,
//          and optional s125 MTP speculative draft head (mtp-s125-bf16-overlay.safetensors).
#include "model.hpp"
#include "head_proxy.hpp"

#include <algorithm>
#include <chrono>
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
  uint64_t snapOut; // optional mid-state snapshot (0 = disabled)
  uint32_t snapT, pad2;
};
struct GdpRecPush {
  uint64_t qkv, aIn, bIn, aLog, dtBias, state, out_;
  uint32_t T, H, Dk, Dv, Ph, dTot;
  float decayMin;
  uint32_t hasDecayMin;
  uint64_t snapOut; // optional mid-state snapshot (0 = disabled)
  uint32_t snapT, pad2;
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
struct DsaSortIdxPush {
  uint64_t idx;
  uint topK;
  uint pad_;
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
  uint32_t topK; // >0: batched mode, xSlot = slot / topK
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
struct GdpQuant4Push {
  uint64_t x, suh0, suh1, suh2, suh3, outBase;
  uint32_t K0, K1, K2, K3;
  uint32_t xStride, outSlotStride, outTStride;
};
struct GemvReducePush {
  uint64_t partials, a_rec, svh, out_;
  uint32_t N, aStrideB, outStride, outColOff;
  uint32_t svhStride, pad_;
};
struct MoeIndReducePush {
  uint64_t partials, a_rec, desc, out_, sel;
  uint32_t N, aStrideB, outStride, outColOff;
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
struct SqGemvBPush {
  uint64_t w, a8, scaleOut, out_, actExp, cntBuf, offBuf;
  uint32_t K, rowsPerExpert, a8Stride, outStride, T;
};
struct Exl3GemvBPush {
  uint64_t trellis, a_rec, svh, out_;
  uint32_t K, N, aStrideB, outStride, outColOff, T;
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
struct DsaScoreBPush {
  uint64_t qIdx, kIdx, wRaw, scores;
  uint32_t pos0, T, kvLen, idxH, idxD, scoreStride;
  float weightScale;
  uint32_t pad_;
};
struct WrReadDualPush {
  uint64_t streams, readLogitA, normWA, outA, readLogitB, normWB, outB;
  uint32_t D, S, hasNorm, pad_;
  float eps, pad2;
};
struct EmbRepPush {
  uint64_t in_, out_;
  uint32_t T, H, S, pad_;
};
struct F16GemmPush {
  uint64_t x, w, y;
  uint32_t T, K, N, yStride;
};
struct Gemm256Push {
  uint64_t trellis, a_rec, svh, y;
  uint32_t K, N, T, aStrideB, yStride, yColOff;
};
struct MoeBucketPush {
  uint64_t moeIdx, expOrder, expBits, pairExp, pairTok, pairDst, tilesW1, tilesW2, ctrl;
  uint32_t T, topK, E, tileM;
  uint32_t maxPairs, nbMax, tileCap, pad_;
};
struct alignas(16) NcMoeTile {
  uint32_t expert, pairStart, count, pad_;
};
struct MoeWmmaPush {
  uint64_t desc, tiles, a_rec, y, pairDst;
  uint32_t K, N, aStrideB, yStride, tileOff, pad_;
};
struct MoeIndQuantGPush {
  uint64_t x, desc, sel, tokMap, out_;
  uint32_t K, xStride, outStride;
  float clampScale;
};
struct MoeScatterPush {
  uint64_t src, dstSlot, out_;
  uint32_t D, pad_;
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
  vk::Buffer snapConvMid, snapRecMid; // post-token-0 mid snapshot for replay-free keep=1
  NcExl3Buf dsaQExl, dsaKExl, dsaVExl, dsaOExl;
  vk::Buffer dsaIdxQNormW, dsaIdxQNormB, dsaIdxWq, dsaIdxWk;
  vk::Buffer dsaIdxKNormW, dsaIdxKNormB, dsaIdxWp;
  vk::Buffer dsaKCache, dsaVCache, dsaIdxKCache;
  NcExl3Buf denseW1, denseW2;
  vk::Buffer scWrRead, scPreNorm, moeGate, moeBias, moeLatNorm;
  NcExl3Buf moeDown, moeUp, sharedW1, sharedW2;
  vk::Buffer expertArena;
  std::vector<NcExpertBuf> experts;
  vk::Buffer moeDescW1, moeDescW2, moeExpOrder, moeExpBits;
  std::vector<uint32_t> expertBitsW1, expertBitsW2, expOrderSorted;
  std::vector<uint64_t> expertTrellisW1;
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
  vk::Buffer mtpHeadCore, mtpHeadScale;
  std::vector<uint32_t> mtpVocabIds;
};

struct NcSnapshot {
  bool valid = false;
  bool hasKv = false;
  uint32_t pos = 0;
  std::vector<float> logits;
  vk::Buffer gdpState;                  // packed conv+rec states of all GDP layers
  vk::Buffer mtpLastHid;                // MTP last hidden state (H floats)
  std::vector<vk::Buffer> kvLayer;      // per DSA layer: K rows, V rows, indexer-K rows
  vk::Buffer mtpKv;                     // MTP layer K, V, indexer-K rows
  void clear(vk::Gpu &g) {
    g.free(gdpState); g.free(mtpLastHid); g.free(mtpKv);
    for (auto &b : kvLayer) g.free(b);
    kvLayer.clear();
    logits.clear();
    valid = false; hasKv = false; pos = 0;
  }
};

// Mutable per-slot state for NemoChonk multi-slot mode (slots 1..numSlots-1).
// Slot 0 keeps using the buffers directly embedded in NcState / NcLayerBuf / NcMtpBuf.
struct NcSlotBufs {
  struct DsaCaches { vk::Buffer k, v, idxK; };
  struct GdpState { vk::Buffer conv, rec, snapConv, snapRec, snapConvMid, snapRecMid; };
  std::vector<DsaCaches> dsa; // indexed by layer
  std::vector<GdpState> gdp;  // indexed by layer
  vk::Buffer mtpK, mtpV, mtpIdxK, mtpLastHid;
  uint32_t pos = 0;
  std::vector<float> lastLogits;
  bool hasSnap = false, hasMidSnap = false;
  uint32_t snapPos = 0;
};

struct NcState {
  bool kvQ4 = true;
  bool idxQ8 = false;
  bool mqaDecode = false;
  bool headProxy = false;
  bool bodyRes = true;
  sq::Exl3HeadProxy lmHeadProxy;
  bool hasSnap = false;
  bool hasMidSnap = false;
  uint32_t snapPos = 0;
  uint32_t slotCap = 0; // positions per slot (== opt_.capacity for single-slot)
  std::vector<NcSlotBufs> extraSlots; // slots 1..numSlots-1
  vk::Buffer wrReadout, finalNorm;
  NcExl3Buf lmHead;
  std::vector<NcLayerBuf> layers;
  NcMtpBuf mtp;
  std::vector<NcSnapshot> snaps; // serve.py prefix-cache snapshots
  // Scratch
  vk::Buffer emb, streams, streamsPre, streamsMid;
  vk::Buffer x, xSc, u, uShared, uRouted;
  vk::Buffer qkv, qkvConv, aIn, bIn, zIn, gdpO;
  vk::Buffer dsaQ, dsaK, dsaV, dsaIdxX, dsaIdxQ, dsaIdxK, dsaIdxW, dsaScores, dsaSel, dsaO;
  vk::Buffer bDsaIdxX, bDsaIdxQ, bDsaIdxW, bDsaScores, bDsaSel;
  vk::Buffer denseH, moeLatIn, moeLogits, moeIdx, moeW, moeExpH, moeExpOut, moeLatOut;
  vk::Buffer aRec, moeARec, logits;
  vk::Buffer gemvPart, moeGemvPart; // split-K raw int32 partials
  uint32_t gemvPartMaxN = 0;
  uint32_t aRecSlotStride = 0;
  // Pipelines
  vk::Pipeline pWrRead, pWrWrite, pRmsSingle, pRelu2;
  vk::Pipeline pGdpConv, pGdpConvSt, pGdpRec, pGdpGn;
  vk::Pipeline pDsaLn, pDsaKvWrQ4, pDsaScore, pDsaTopk, pDsaSortIdx, pDsaAttn;
  vk::Pipeline pMoeRouter, pMoeRouterMtp, pRouterLg, pRouterLgMtp, pRouterTk, pMoeAccum, pMoeIndQ0, pMoeIndQ1;
  std::map<uint32_t, vk::Pipeline> pMoeIndG;
  std::map<uint32_t, vk::Pipeline> pMoeIndGW;
  std::map<uint32_t, vk::Pipeline> pMoeIndGSplit;
  vk::Pipeline pMoeIndReduce, pGdpQuant4;
  std::map<uint32_t, vk::Pipeline> pGemvReduce, pGemvReduceB;
  std::map<uint64_t, vk::Pipeline> pGemvSplit, pGemvBSplit, pGemvBSplit2;
  vk::Pipeline pQuantBody, pQuantHead, pQuantRelu2;
  vk::Pipeline pF16Mv, pBf16Mv, pVecAdd;
  std::map<uint32_t, vk::Pipeline> pGemvBody, pGemvHead, pGemvBodyW;
  std::map<uint32_t, vk::Pipeline> pSqQuant;
  vk::Pipeline pSqGemv, pSqGemvB;
  std::map<uint32_t, vk::Pipeline> pGemvB;
  std::map<uint32_t, vk::Pipeline> pGemvB2, pGemvB3, pGemvB4;
  std::map<uint32_t, vk::Pipeline> pGemvBHead, pGemvB2Head, pGemvB4Head;
  // WMMA Prefill pipelines
  vk::Pipeline pQuantPf0, pQuantPfRelu2, pWrReadDual, pEmbRep, pF16Gemm, pDsaKvWrQ4B, pDsaScoreB, pDsaScoreWmma, pGdpRecWy, pDsaAttnMqa;
  vk::Pipeline pMoeIndQ0G, pMoeIndQ1G, pMoeScatter, pMoeScatterF16, pMoeAccumF16;
  vk::Pipeline pMoeBucket;
  std::map<uint32_t, vk::Pipeline> pGemm256, pMoeWmma, pMoeWmmaF16, pMoeWmma64, pMoeWmma64F16, pMoeWmma128, pMoeWmma128F16;
  // Lazy prefill scratch (allocated only when ids.size() >= 16)
  struct PrefillBuf {
    bool ready = false;
    uint32_t maxT = 0, maxCap = 0;
    static constexpr uint32_t DSA_SUB = 128u;
    static constexpr uint32_t MAX_PAIRS = 8192u;
    // Stage-aliased scratch: attention (GDP or DSA) and FFN buffers share `arena`
    // (they are never live simultaneously; guaranteed by a barrier per stage).
    vk::Buffer arena;
    vk::Buffer str, strPre, strMid, x, xSc, u, uSh;
    vk::Buffer qkv, qkvC, aIn, bIn, zIn, gdpO;
    vk::Buffer dsaQ, dsaK, dsaV, dsaO, dsaIdxX, dsaIdxQ, dsaIdxK, dsaIdxW, dsaScores, dsaSel;
    vk::Buffer denseH, aRec;
    vk::Buffer moeLogits, moeIdx, moeW, moeLatIn, moeLatOut;
    vk::Buffer moeExpH, moeARec, moeExpOut, moeSlotOut;
    vk::Buffer pairExp, pairTok, pairDst, tilesW1, tilesW2, ctrl;
    static constexpr uint32_t NB_MAX = 16u; // matches nc_moe_bucket.comp NB_CAP
    uint32_t nbMax = 0, tileCap = 0;
    void free_all(vk::Gpu &g) {
      if (!ready) return;
      g.free(arena);
      g.free(str); g.free(strMid);
      g.free(x); g.free(xSc); g.free(u);
      g.free(aRec);
      g.free(moeIdx); g.free(moeW);
      g.free(pairExp); g.free(pairTok); g.free(pairDst); g.free(tilesW1); g.free(tilesW2); g.free(ctrl);
      ready = false;
    }
  } pf;
  vk::Buffer bEmb, bStr, bStrPre, bStrMid, bX, bXSc, bU, bUSh, bURt;
  vk::Buffer bQkv, bQkvC, bAIn, bBIn, bZIn, bGdpO;
  vk::Buffer bDsaQ, bDsaK, bDsaV, bDsaO, bDenseH, bMoeLatIn, bMoeLatOut;
  vk::Buffer bARec, bLogits, bLastHidAll;
  vk::Buffer bMoeIdx, bMoeW, bMoeARec, bMoeExpH, bMoeExpOut, bDsaIdxK;
  static constexpr uint32_t BMAX = 8u;
  bool ready = false;

  void free_exl(vk::Gpu &g, NcExl3Buf &e) { g.free(e.trellis); g.free(e.suh); g.free(e.svh); }
  void free_all(vk::Gpu &g) {
    if (!ready) return;
    g.free(wrReadout); g.free(finalNorm); free_exl(g, lmHead); lmHeadProxy.free_all(g);
    for (auto &L : layers) {
      g.free(L.attnWrRead); g.free(L.attnWrWrite); g.free(L.attnWrRet); g.free(L.attnNorm);
      g.free(L.ffnWrRead); g.free(L.ffnWrWrite); g.free(L.ffnWrRet); g.free(L.ffnNorm);
      free_exl(g, L.gdpQExl); free_exl(g, L.gdpKExl); free_exl(g, L.gdpVExl);
      free_exl(g, L.gdpOGateExl); free_exl(g, L.gdpOExl);
      g.free(L.gdpDecay); g.free(L.gdpBeta); g.free(L.gdpConvW);
      g.free(L.gdpALog); g.free(L.gdpDtBias); g.free(L.gdpONorm);
      g.free(L.gdpConvState); g.free(L.gdpRecState); g.free(L.snapConv); g.free(L.snapRec);
      g.free(L.snapConvMid); g.free(L.snapRecMid);
      free_exl(g, L.dsaQExl); free_exl(g, L.dsaKExl); free_exl(g, L.dsaVExl); free_exl(g, L.dsaOExl);
      g.free(L.dsaIdxQNormW); g.free(L.dsaIdxQNormB); g.free(L.dsaIdxWq); g.free(L.dsaIdxWk);
      g.free(L.dsaIdxKNormW); g.free(L.dsaIdxKNormB); g.free(L.dsaIdxWp);
      g.free(L.dsaKCache); g.free(L.dsaVCache); g.free(L.dsaIdxKCache);
      free_exl(g, L.denseW1); free_exl(g, L.denseW2);
      g.free(L.scWrRead); g.free(L.scPreNorm); g.free(L.moeGate); g.free(L.moeBias); g.free(L.moeLatNorm);
      free_exl(g, L.moeDown); free_exl(g, L.moeUp); free_exl(g, L.sharedW1); free_exl(g, L.sharedW2);
      g.free(L.expertArena); L.experts.clear();
      g.free(L.moeDescW1); g.free(L.moeDescW2); g.free(L.moeExpOrder); g.free(L.moeExpBits);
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
      g.free(mtp.mtpHeadCore); g.free(mtp.mtpHeadScale); mtp.mtpVocabIds.clear();
      mtp.loaded = false;
    }
    for (auto *b : {&emb, &streams, &streamsPre, &streamsMid, &x, &xSc, &u, &uShared, &uRouted,
                    &qkv, &qkvConv, &aIn, &bIn, &zIn, &gdpO,
                    &dsaQ, &dsaK, &dsaV, &dsaIdxX, &dsaIdxQ, &dsaIdxK, &dsaIdxW, &dsaScores, &dsaSel, &dsaO,
                    &denseH, &moeLatIn, &moeLogits, &moeIdx, &moeW, &moeExpH, &moeExpOut, &moeLatOut,
                    &aRec, &moeARec, &logits, &gemvPart, &moeGemvPart, &bEmb, &bStr, &bStrPre, &bStrMid, &bX, &bXSc, &bU, &bUSh, &bURt, &bQkv, &bQkvC, &bAIn, &bBIn, &bZIn, &bGdpO, &bDsaQ, &bDsaK, &bDsaV, &bDsaO, &bDenseH, &bMoeLatIn, &bMoeLatOut, &bARec, &bLogits, &bLastHidAll, &bMoeIdx, &bMoeW, &bMoeARec, &bMoeExpH, &bMoeExpOut, &bDsaIdxK,
                    &bDsaIdxX, &bDsaIdxQ, &bDsaIdxW, &bDsaScores, &bDsaSel}) {
      g.free(*b);
    }
    pf.free_all(g);
    for (auto &sn : snaps) sn.clear(g);
    snaps.clear();
    for (auto &sb : extraSlots) {
      for (auto &d : sb.dsa) { g.free(d.k); g.free(d.v); g.free(d.idxK); }
      for (auto &q : sb.gdp) {
        g.free(q.conv); g.free(q.rec); g.free(q.snapConv); g.free(q.snapRec);
        g.free(q.snapConvMid); g.free(q.snapRecMid);
      }
      g.free(sb.mtpK); g.free(sb.mtpV); g.free(sb.mtpIdxK); g.free(sb.mtpLastHid);
    }
    extraSlots.clear();
    ready = false;
  }
};

std::map<const Model *, std::unique_ptr<NcState>> g_ncStates;

NcState &nc_state(const Model *m) {
  auto it = g_ncStates.find(m);
  if (it == g_ncStates.end()) throw sq::Error("nemochonk state not initialized");
  return *it->second;
}

// RAII swap of the single "live" mutable state (slot 0 buffers + Model pos/logits)
// with an extra slot's buffers. Shared weights and scratch buffers are untouched.
struct NcSlotSwap {
  uint32_t &pos;
  std::vector<float> &logits;
  NcState &st;
  NcSlotBufs *sb = nullptr;

  NcSlotSwap(uint32_t &pos_, std::vector<float> &logits_, NcState &st_, uint32_t slot)
      : pos(pos_), logits(logits_), st(st_) {
    if (slot == 0) return;
    if (slot > st.extraSlots.size()) throw sq::Error("invalid slot index");
    sb = &st.extraSlots[slot - 1];
    swap_all();
  }
  ~NcSlotSwap() {
    if (sb) swap_all();
  }
  NcSlotSwap(const NcSlotSwap &) = delete;
  NcSlotSwap &operator=(const NcSlotSwap &) = delete;

  void swap_all() {
    for (size_t L = 0; L < st.layers.size(); ++L) {
      auto &lb = st.layers[L];
      std::swap(lb.dsaKCache, sb->dsa[L].k);
      std::swap(lb.dsaVCache, sb->dsa[L].v);
      std::swap(lb.dsaIdxKCache, sb->dsa[L].idxK);
      std::swap(lb.gdpConvState, sb->gdp[L].conv);
      std::swap(lb.gdpRecState, sb->gdp[L].rec);
      std::swap(lb.snapConv, sb->gdp[L].snapConv);
      std::swap(lb.snapRec, sb->gdp[L].snapRec);
      std::swap(lb.snapConvMid, sb->gdp[L].snapConvMid);
      std::swap(lb.snapRecMid, sb->gdp[L].snapRecMid);
    }
    if (st.mtp.loaded) {
      std::swap(st.mtp.kCache, sb->mtpK);
      std::swap(st.mtp.vCache, sb->mtpV);
      std::swap(st.mtp.idxKCache, sb->mtpIdxK);
      std::swap(st.mtp.lastHid, sb->mtpLastHid);
    }
    std::swap(pos, sb->pos);
    std::swap(logits, sb->lastLogits);
    std::swap(st.hasSnap, sb->hasSnap);
    std::swap(st.hasMidSnap, sb->hasMidSnap);
    std::swap(st.snapPos, sb->snapPos);
  }
};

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

uint32_t gdp_split_k_for(const NcExl3Buf &w) {
  static const int envSk = []() {
    const char *e = std::getenv("ENGINE_NC_GDP_SK");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  if (envSk <= 1 || w.isSq4) return 1u;
  if (w.N <= 1536u) return std::min<uint32_t>(uint32_t(envSk), 4u);
  if (w.N <= 3072u) return std::min<uint32_t>(uint32_t(envSk), 2u);
  return 1u;
}

uint32_t moe_split_k_for(uint32_t K) {
  static const int envSk = []() {
    const char *e = std::getenv("ENGINE_NC_MOE_SK");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  if (envSk <= 1) return 1u;
  if (K >= 4096u) return std::min<uint32_t>(uint32_t(envSk), 4u);
  return 1u;
}

uint64_t gemv_part_addr(const NcState &st, uint32_t callIdx, uint32_t nSlots, uint32_t N) {
  (void)nSlots;
  const uint64_t slice = uint64_t(4u) * uint64_t(NcState::BMAX) * 2ull * uint64_t(st.gemvPartMaxN) * 4ull;
  return st.gemvPart.address + uint64_t(callIdx) * slice;
}

bool use_wide_gemv(uint32_t bits, uint32_t N);

void rec_exl3_gemv_slot(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t outAddr,
                        uint32_t slot, uint32_t outColOff = 0u, bool isHead = false,
                        uint32_t partCall = 0u) {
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
  const uint32_t splitK = isHead ? 1u : gdp_split_k_for(w);
  if (splitK > 1u) {
    const uint64_t pAddr = gemv_part_addr(st, partCall, 1u, w.N);
    NcExl3GemvPush gp{w.trellis.address, src, w.svh.address, pAddr, 0ull,
                      w.K, w.N, 0u, aStride, 2u * w.N, 0u};
    auto pit = st.pGemvSplit.find((uint64_t(w.bits) << 8) | splitK);
    if (pit == st.pGemvSplit.end())
      throw sq::Error("nemochonk unsupported EXL3 bits: " + std::to_string(w.bits));
    g.dispatch(pit->second, gp, w.N / 128u, 1u, splitK);
    g.barrier();
    GemvReducePush rp{pAddr, src, w.svh.address, outAddr,
                      w.N, aStride, w.N, outColOff, 0u, 0u};
    g.dispatch(st.pGemvReduce.at(splitK), rp, w.N / 128u, 1u, 1u);
    return;
  }
  const vk::Pipeline *pipe = nullptr;
  auto &pmap = isHead ? st.pGemvHead : st.pGemvBody;
  auto pit = pmap.find(w.bits);
  if (pit != pmap.end()) pipe = &pit->second;
  if (!isHead && use_wide_gemv(w.bits, w.N)) {
    auto wit = st.pGemvBodyW.find(w.bits);
    if (wit != st.pGemvBodyW.end()) pipe = &wit->second;
  }
  if (!pipe)
    throw sq::Error("nemochonk unsupported EXL3 bits: " + std::to_string(w.bits));
  NcExl3GemvPush gp{w.trellis.address, src, w.svh.address, outAddr, 0ull,
                    w.K, w.N, 0u, aStride, w.N, outColOff};
  g.dispatch(*pipe, gp, w.N / 128u, 1u, 1u);
}

inline void dispatch_dsa_attn(vk::Gpu &g, const NcState &st, const sq::Config &c,
                              const DsaAttnPush &ap, uint32_t T) {
  if (st.mqaDecode && st.kvQ4 && c.headDim == 256u && c.heads <= 16u)
    g.dispatch(st.pDsaAttnMqa, ap, T, 1u, 1u);
  else
    g.dispatch(st.pDsaAttn, ap, T, c.heads, 1u);
}

void rec_exl3_gemv(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t inAddr, uint64_t outAddr,
                   uint32_t outColOff = 0u, bool isHead = false) {
  rec_exl3_quant_slot(g, st, w, inAddr, 0u, isHead);
  g.barrier();
  if (isHead && st.lmHeadProxy.ready && !w.isSq4 && outColOff == 0u) {
    st.lmHeadProxy.record(g, w.trellis.address, w.svh.address, st.aRec.address, outAddr,
                          rec_stride_b(w.K, true), w.N, 1u);
    return;
  }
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
  if (use_wide_gemv(w.bits, w.N)) {
    auto wit = st.pGemvBodyW.find(w.bits);
    if (wit != st.pGemvBodyW.end()) {
      NcExl3GemvPush gp{w.trellis.address, st.aRec.address, w.svh.address, outAddr, 0ull,
                        w.K, w.N, 0u, aStride, w.N, 0u};
      g.dispatch(wit->second, gp, w.N / 128u, 1u, 1u);
      g.barrier();
      return;
    }
  }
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

// Wide 16-wave GEMV wins broadly for <=4-bit models and for narrow 5/6-bit projections
// (low WG count: GDP OGate N=1536, MoE down N=768); 5/6-bit wide regresses slightly on wide N.
bool use_wide_gemv(uint32_t bits, uint32_t N) {
  if (bits == 5u || bits == 6u) return N <= 1536u;
  return true;
}


const std::map<uint32_t, vk::Pipeline> &nc_batch_gemv_map(NcState &st, uint32_t T, bool head) {
  if (head) return (T == 2u) ? st.pGemvB2Head : ((T == 3u || T == 4u) ? st.pGemvB4Head : st.pGemvBHead);
  return (T == 2u) ? st.pGemvB2 : ((T == 3u || T == 4u) ? st.pGemvB4 : st.pGemvB);
}

void rec_batch_quant(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t inAddr,
                     uint32_t T, bool isHead = false) {
  if (w.isSq4) {
    const uint32_t aStr = sq_stride_b(w.K);
    SqQuantPush qp{inAddr, w.suh.address, 0ull, 0ull, 0ull, 0ull, st.bARec.address,
                   w.K, w.K, 0u, 0u, aStr, 0.0f, 0.0f};
    g.dispatch(st.pSqQuant.at(w.K), qp, T, 1u, 1u);
    return;
  }
  const bool res = isHead ? true : st.bodyRes;
  const uint32_t aStr = rec_stride_b(w.K, res);
  NcQuantPush qp{inAddr, w.suh.address, st.bARec.address, w.K, w.K, aStr, 0u};
  g.dispatch(isHead ? st.pQuantHead : st.pQuantBody, qp, T, 1u, 1u);
}

void rec_batch_gemv(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t outAddr,
                    uint32_t outStride, uint32_t outColOff, uint32_t T, bool isHead = false) {
  if (w.isSq4) {
    const uint32_t aStr = sq_stride_b(w.K);
    SqGemvBPush gp{w.trellis.address, st.bARec.address, w.svh.address,
                   outAddr + uint64_t(outColOff) * 4ull, 0ull, 0ull, 0ull,
                   w.K, w.N, aStr, outStride, T};
    g.dispatch(st.pSqGemvB, gp, (w.N + 3u) / 4u, 1u, 1u);
    return;
  }
  const bool res = isHead ? true : st.bodyRes;
  const uint32_t aStr = rec_stride_b(w.K, res);
  const uint32_t splitK = isHead ? 1u : gdp_split_k_for(w);
  if (splitK > 1u) {
    Exl3GemvBPush gp{w.trellis.address, st.bARec.address, w.svh.address, st.gemvPart.address,
                     w.K, w.N, aStr, 2u * w.N, 0u, T};
    auto &pm = (T == 2u) ? st.pGemvBSplit2 : st.pGemvBSplit;
    auto pit = pm.find((uint64_t(w.bits) << 8) | splitK);
    if (pit == pm.end())
      throw sq::Error("nemochonk unsupported EXL3 bits: " + std::to_string(w.bits));
    g.dispatch(pit->second, gp, w.N / 128u, 1u, splitK);
    g.barrier();
    GemvReducePush rp{st.gemvPart.address, st.bARec.address, w.svh.address, outAddr,
                      w.N, aStr, outStride, outColOff, 0u, 0u};
    g.dispatch(st.pGemvReduceB.at(splitK), rp, w.N / 128u, T, 1u);
    return;
  }
  Exl3GemvBPush gp{w.trellis.address, st.bARec.address, w.svh.address, outAddr,
                   w.K, w.N, aStr, outStride, outColOff, T};
  auto &pm = nc_batch_gemv_map(st, T, isHead);
  auto pit = pm.find(w.bits);
  if (pit == pm.end())
    throw sq::Error("nemochonk unsupported EXL3 bits: " + std::to_string(w.bits));
  g.dispatch(pit->second, gp, w.N / 128u, 1u, 1u);
}

void rec_batch_lin(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t inAddr,
                   uint64_t outAddr, uint32_t outStride, uint32_t outColOff, uint32_t T, bool isHead = false) {
  rec_batch_quant(g, st, w, inAddr, T, isHead);
  g.barrier();
  if (isHead && st.lmHeadProxy.ready && !w.isSq4 && outColOff == 0u &&
      T >= 1u && T <= sq::Exl3HeadProxy::MAX_BATCH_T) {
    st.lmHeadProxy.record(g, w.trellis.address, w.svh.address, st.bARec.address, outAddr,
                          rec_stride_b(w.K, true), outStride, T);
    return;
  }
  rec_batch_gemv(g, st, w, outAddr, outStride, outColOff, T, isHead);
  g.barrier();
}

void rec_batch_relu2_lin(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t inAddr,
                         uint64_t outAddr, uint32_t outStride, uint32_t T, float clampScale) {
  Relu2Push r2{inAddr, inAddr, T * w.K, clampScale};
  g.dispatch(st.pRelu2, r2, (T * w.K + 255u) / 256u, 1u, 1u);
  g.barrier();
  rec_batch_lin(g, st, w, inAddr, outAddr, outStride, 0u, T, false);
}

// Quantize T tokens into a caller-chosen EXL3 activation-record region (row stride outStrideB bytes).
// Caller is responsible for issuing the barrier after grouping independent quant kernels.
void rec_batch_quant_to(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t inAddr,
                        uint32_t T, uint64_t outAddr, uint32_t outStrideB) {
  NcQuantPush qp{inAddr, w.suh.address, outAddr, w.K, w.K, outStrideB, 0u};
  g.dispatch(st.pQuantBody, qp, T, 1u, 1u);
}

// Batched EXL3 gemv reading from an explicit activation-record region (row stride aStrideB bytes).
void rec_batch_gemv_at(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t aRecAddr,
                       uint32_t aStrideB, uint64_t outAddr, uint32_t outStride, uint32_t outColOff,
                       uint32_t T, bool allowSplit = true, uint32_t partCall = 0u) {
  const uint32_t splitK = allowSplit ? gdp_split_k_for(w) : 1u;
  if (splitK > 1u) {
    const uint64_t pAddr = gemv_part_addr(st, partCall, T, w.N);
    // split-K dispatch: grid=(N/128, 1, S); partials layout [S][T][2][N]
    Exl3GemvBPush gp{w.trellis.address, aRecAddr, w.svh.address, pAddr,
                     w.K, w.N, aStrideB, 2u * w.N, 0u, T};
    auto &pm = (T == 2u) ? st.pGemvBSplit2 : st.pGemvBSplit;
    auto pit = pm.find((uint64_t(w.bits) << 8) | splitK);
    if (pit == pm.end())
      throw sq::Error("nemochonk unsupported EXL3 bits: " + std::to_string(w.bits));
    g.dispatch(pit->second, gp, w.N / 128u, 1u, splitK);
    g.barrier();
    GemvReducePush rp{pAddr, aRecAddr, w.svh.address, outAddr,
                      w.N, aStrideB, outStride, outColOff, 0u, 0u};
    g.dispatch(st.pGemvReduceB.at(splitK), rp, w.N / 128u, T, 1u);
    return;
  }
  Exl3GemvBPush gp{w.trellis.address, aRecAddr, w.svh.address, outAddr,
                   w.K, w.N, aStrideB, outStride, outColOff, T};
  auto &pm = nc_batch_gemv_map(st, T, false);
  auto pit = pm.find(w.bits);
  if (pit == pm.end())
    throw sq::Error("nemochonk unsupported EXL3 bits: " + std::to_string(w.bits));
  g.dispatch(pit->second, gp, w.N / 128u, 1u, 1u);
}

// Grouped 4-projection EXL3 GEMV (Q/K/V/OGate): in split-K mode all splits dispatch
// before one barrier, then all reducers run back-to-back.
void rec_exl3_gemv_group(vk::Gpu &g, NcState &st, const NcExl3Buf *ws[4],
                         uint64_t outAddrs[4], uint32_t outStrides[4], uint32_t outColOffs[4],
                         uint64_t aRecBases[4], uint32_t T, bool slotMode, uint32_t aRowStrideB) {
  bool anySplit = false;
  uint32_t sk[4];
  for (int i = 0; i < 4; ++i) {
    sk[i] = gdp_split_k_for(*ws[i]);
    if (sk[i] > 1u) anySplit = true;
  }
  if (!anySplit) {
    for (int i = 0; i < 4; ++i) {
      const auto &w = *ws[i];
      if (w.isSq4) {
        const uint32_t aStride = sq_stride_b(w.K);
        if (slotMode) {
          SqGemvPush gp{w.trellis.address, aRecBases[i], w.svh.address,
                        outAddrs[i] + uint64_t(outColOffs[i]) * 4ull, 0ull,
                        w.K, w.N, aStride, w.N};
          g.dispatch(st.pSqGemv, gp, (w.N + 3u) / 4u, 1u, 1u);
        } else {
          SqGemvBPush gp{w.trellis.address, aRecBases[i], w.svh.address,
                         outAddrs[i] + uint64_t(outColOffs[i]) * 4ull, 0ull, 0ull, 0ull,
                         w.K, w.N, aStride, outStrides[i], T};
          g.dispatch(st.pSqGemvB, gp, (w.N + 3u) / 4u, 1u, 1u);
        }
        continue;
      }
      const uint32_t aStr = slotMode ? rec_stride_b(w.K, st.bodyRes) : aRowStrideB;
      if (slotMode) {
        const vk::Pipeline *pipe = nullptr;
        auto pit = st.pGemvBody.find(w.bits);
        if (pit != st.pGemvBody.end()) pipe = &pit->second;
        if (use_wide_gemv(w.bits, w.N)) {
          auto wit = st.pGemvBodyW.find(w.bits);
          if (wit != st.pGemvBodyW.end()) pipe = &wit->second;
        }
        if (!pipe) throw sq::Error("nemochonk unsupported EXL3 bits");
        NcExl3GemvPush gp{w.trellis.address, aRecBases[i], w.svh.address, outAddrs[i], 0ull,
                          w.K, w.N, 0u, aStr, w.N, outColOffs[i]};
        g.dispatch(*pipe, gp, w.N / 128u, 1u, 1u);
      } else {
        Exl3GemvBPush gp{w.trellis.address, aRecBases[i], w.svh.address, outAddrs[i],
                         w.K, w.N, aStr, outStrides[i], outColOffs[i], T};
        auto &pm = nc_batch_gemv_map(st, T, false);
        auto pit = pm.find(w.bits);
        if (pit == pm.end()) throw sq::Error("nemochonk unsupported EXL3 bits");
        g.dispatch(pit->second, gp, w.N / 128u, 1u, 1u);
      }
    }
    return;
  }
  // Split-K: dispatch all split kernels first, single barrier, then all reducers.
  for (int i = 0; i < 4; ++i) {
    const auto &w = *ws[i];
    const uint32_t aStr = slotMode ? rec_stride_b(w.K, st.bodyRes) : aRowStrideB;
    const uint64_t pAddr = gemv_part_addr(st, uint32_t(i), T, w.N);
    if (sk[i] > 1u) {
      if (slotMode) {
        auto pit = st.pGemvSplit.find((uint64_t(w.bits) << 8) | sk[i]);
        if (pit == st.pGemvSplit.end()) throw sq::Error("nemochonk unsupported EXL3 bits");
        NcExl3GemvPush gp{w.trellis.address, aRecBases[i], w.svh.address, pAddr, 0ull,
                          w.K, w.N, 0u, aStr, 2u * w.N, 0u};
        g.dispatch(pit->second, gp, w.N / 128u, 1u, sk[i]);
      } else {
        Exl3GemvBPush gp{w.trellis.address, aRecBases[i], w.svh.address, pAddr,
                         w.K, w.N, aStr, 2u * w.N, 0u, T};
        auto &pm = (T == 2u) ? st.pGemvBSplit2 : st.pGemvBSplit;
        auto pit = pm.find((uint64_t(w.bits) << 8) | sk[i]);
        if (pit == pm.end()) throw sq::Error("nemochonk unsupported EXL3 bits");
        g.dispatch(pit->second, gp, w.N / 128u, 1u, sk[i]);
      }
    } else if (slotMode) {
      const vk::Pipeline *pipe = nullptr;
      auto pit = st.pGemvBody.find(w.bits);
      if (pit != st.pGemvBody.end()) pipe = &pit->second;
      if (use_wide_gemv(w.bits, w.N)) {
        auto wit = st.pGemvBodyW.find(w.bits);
        if (wit != st.pGemvBodyW.end()) pipe = &wit->second;
      }
      if (!pipe) throw sq::Error("nemochonk unsupported EXL3 bits");
      NcExl3GemvPush gp{w.trellis.address, aRecBases[i], w.svh.address, outAddrs[i], 0ull,
                        w.K, w.N, 0u, aStr, w.N, outColOffs[i]};
      g.dispatch(*pipe, gp, w.N / 128u, 1u, 1u);
    } else {
      Exl3GemvBPush gp{w.trellis.address, aRecBases[i], w.svh.address, outAddrs[i],
                       w.K, w.N, aStr, outStrides[i], outColOffs[i], T};
      auto &pm = nc_batch_gemv_map(st, T, false);
      auto pit = pm.find(w.bits);
      if (pit == pm.end()) throw sq::Error("nemochonk unsupported EXL3 bits");
      g.dispatch(pit->second, gp, w.N / 128u, 1u, 1u);
    }
  }
  g.barrier();
  for (int i = 0; i < 4; ++i) {
    if (sk[i] <= 1u) continue;
    const auto &w = *ws[i];
    const uint32_t aStr = slotMode ? rec_stride_b(w.K, st.bodyRes) : aRowStrideB;
    const uint64_t pAddr = gemv_part_addr(st, uint32_t(i), T, w.N);
    GemvReducePush rp{pAddr, aRecBases[i], w.svh.address, outAddrs[i],
                      w.N, aStr, outStrides[i], outColOffs[i], 0u, 0u};
    if (slotMode) g.dispatch(st.pGemvReduce.at(sk[i]), rp, w.N / 128u, 1u, 1u);
    else g.dispatch(st.pGemvReduceB.at(sk[i]), rp, w.N / 128u, T, 1u);
  }
}

// Merged 4-weight GDP quantizer (T=1 or T=2+ batched): WG .x = weight 0..3, .y = token.
// Record for (weight w, token t) is written at outBase0 + w * slotStepB + t * tStepB.
void rec_gdp_quant4(vk::Gpu &g, NcState &st, const NcExl3Buf &w0, const NcExl3Buf &w1,
                    const NcExl3Buf &w2, const NcExl3Buf &w3, uint64_t xAddr,
                    uint64_t outBase0, uint32_t slotStepB, uint32_t tStepB, uint32_t T) {
  GdpQuant4Push qp{xAddr,
                   w0.suh.address, w1.suh.address, w2.suh.address, w3.suh.address,
                   outBase0,
                   w0.K, w1.K, w2.K, w3.K,
                   w0.K, slotStepB, tStepB};
  g.dispatch(st.pGdpQuant4, qp, 4u, T, 1u);
}

// Indirect MoE GEMV dispatch with optional split-K (K >= 4096).
void rec_moe_ind_gemv(vk::Gpu &g, NcState &st, uint64_t descAddr, uint64_t aRecAddr,
                      uint64_t outAddr, uint64_t selAddr, uint32_t K, uint32_t N,
                      uint32_t aStrideB, uint32_t outStride, uint32_t outColOff,
                      uint32_t nSlots, uint64_t partBase) {
  const uint32_t splitK = moe_split_k_for(K);
  MoeIndGemvPush gp{descAddr, aRecAddr, outAddr, selAddr,
                    K, N, aStrideB, outStride, outColOff, 0u};
  if (splitK > 1u) {
    gp.out_ = partBase;
    gp.outStride = 2u * N;
    gp.outColOff = 0u;
    for (uint32_t b : {2u, 25u, 3u}) {
      auto pit = st.pMoeIndGSplit.find(b);
      if (pit == st.pMoeIndGSplit.end()) continue;
      g.dispatch(pit->second, gp, N / 128u, nSlots, splitK);
    }
    g.barrier();
    MoeIndReducePush rp{partBase, aRecAddr, descAddr, outAddr, selAddr,
                        N, aStrideB, outStride, outColOff};
    g.dispatch(st.pMoeIndReduce, rp, N / 128u, nSlots, 1u);
    return;
  }
  const auto &gmap = (N <= 1024u) ? st.pMoeIndGW : st.pMoeIndG;
  for (uint32_t b : {2u, 25u, 3u}) {
    auto pit = gmap.find(b);
    if (pit == gmap.end()) continue;
    g.dispatch(pit->second, gp, N / 128u, nSlots, 1u);
  }
}

void run_nc_batch(vk::Gpu &g, const sq::Checkpoint &ck, NcState &st, uint32_t &pos,
                  const std::vector<uint32_t> &tokens, std::vector<std::vector<float>> *outLogits,
                  bool captureMidSnap = false) {
  const auto &c = ck.config();
  const uint32_t T = uint32_t(tokens.size());
  const uint32_t H = c.hidden, S = c.wideStreams;
  const uint32_t dQ = c.gdpHeads * c.gdpQkDim;
  const uint32_t dK = c.gdpHeads * c.gdpHouseholder * c.gdpQkDim;
  const uint32_t dV = c.gdpHeads * c.gdpHouseholder * c.gdpVDim;
  const uint32_t dO = c.gdpHeads * c.gdpVDim;
  const uint32_t dTot = dQ + dK + dV;
  const uint32_t dsaQ = c.heads * c.headDim;
  const uint32_t dsaKv = c.kvHeads * c.headDim;
  const bool biasInScore = (c.routerBiasSpace == "score");

  std::vector<float> embBuf(size_t(T) * H);
  for (uint32_t t = 0; t < T; ++t) {
    if (!ck.embed_exl3(tokens[t], embBuf.data() + size_t(t) * H))
      throw sq::Error("nemochonk batch embed_exl3 failed");
  }
  g.upload(st.bEmb, 0, embBuf.data(), size_t(T) * H * 4ull);

  g.begin();
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t s = 0; s < S; ++s)
      g.copy(st.bEmb, uint64_t(t) * H * 4ull, st.bStr, (uint64_t(t) * S + s) * H * 4ull, uint64_t(H) * 4ull);
  g.barrier();

  for (uint32_t L = 0; L < c.layers; ++L) {
    auto &lb = st.layers[L];
    const bool dualSc = c.isMoe[L] && (H & 3u) == 0u && H <= 4096u && S <= 3u;
    if (c.isMoe[L] && !dualSc) g.copy(st.bStr, 0, st.bStrPre, 0, uint64_t(T) * S * H * 4ull);
    if (dualSc) {
      WrReadDualPush rdp{st.bStr.address, lb.attnWrRead.address, lb.attnNorm.address, st.bX.address,
                         lb.scWrRead.address, lb.scPreNorm.address, st.bXSc.address,
                         H, S, 1u, 0u, c.eps, 0.0f};
      g.dispatch(st.pWrReadDual, rdp, T, 1u, 1u);
    } else {
      WrReadPush rp{st.bStr.address, lb.attnWrRead.address, lb.attnNorm.address, st.bX.address, H, S, 1u, c.eps};
      g.dispatch(st.pWrRead, rp, T, 1u, 1u);
    }
    g.barrier();

    if (c.isGdp[L]) {
      const bool shareG = lb.gdpQExl.isSq4 && lb.gdpKExl.isSq4 && lb.gdpVExl.isSq4 && lb.gdpOGateExl.isSq4;
      if (shareG) {
        rec_batch_quant(g, st, lb.gdpQExl, st.bX.address, T);
        for (uint32_t t = 0; t < T; ++t) {
          rec_f16_mv(g, st, lb.gdpDecay, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bAIn.address + uint64_t(t) * c.gdpHeads * 4ull, H, c.gdpHeads);
          rec_f16_mv(g, st, lb.gdpBeta, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bBIn.address + uint64_t(t) * c.gdpHeads * c.gdpHouseholder * 4ull, H, c.gdpHeads * c.gdpHouseholder);
        }
        g.barrier();
        rec_batch_gemv(g, st, lb.gdpQExl, st.bQkv.address, dTot, 0u, T);
        rec_batch_gemv(g, st, lb.gdpKExl, st.bQkv.address, dTot, dQ, T);
        rec_batch_gemv(g, st, lb.gdpVExl, st.bQkv.address, dTot, dQ + dK, T);
        rec_batch_gemv(g, st, lb.gdpOGateExl, st.bZIn.address, dO, 0u, T);
        g.barrier();
      } else if (!lb.gdpQExl.isSq4 && !lb.gdpKExl.isSq4 && !lb.gdpVExl.isSq4 && !lb.gdpOGateExl.isSq4) {
        // Batched schedule: 4 quant kernels + decay/beta f16 mvs -> 1 barrier ->
        // 4 independent gemvs back-to-back (overlap small-N gemvs) -> 1 barrier.
        const uint32_t sStride = st.aRecSlotStride;
        const uint64_t baseSl = st.bARec.address;
        const uint64_t slStep = uint64_t(NcState::BMAX) * uint64_t(sStride);
        uint64_t ob[4] = {baseSl + 0ull * slStep, baseSl + 1ull * slStep,
                          baseSl + 2ull * slStep, baseSl + 3ull * slStep};
        rec_gdp_quant4(g, st, lb.gdpQExl, lb.gdpKExl, lb.gdpVExl, lb.gdpOGateExl,
                       st.bX.address, baseSl, uint32_t(slStep), sStride, T);
        for (uint32_t t = 0; t < T; ++t) {
          rec_f16_mv(g, st, lb.gdpDecay, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bAIn.address + uint64_t(t) * c.gdpHeads * 4ull, H, c.gdpHeads);
          rec_f16_mv(g, st, lb.gdpBeta, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bBIn.address + uint64_t(t) * c.gdpHeads * c.gdpHouseholder * 4ull, H, c.gdpHeads * c.gdpHouseholder);
        }
        g.barrier();
        const NcExl3Buf *gws[4] = {&lb.gdpQExl, &lb.gdpKExl, &lb.gdpVExl, &lb.gdpOGateExl};
        uint64_t outA[4] = {st.bQkv.address, st.bQkv.address, st.bQkv.address, st.bZIn.address};
        uint32_t outS[4] = {dTot, dTot, dTot, dO};
        uint32_t outC[4] = {0u, dQ, dQ + dK, 0u};
        rec_exl3_gemv_group(g, st, gws, outA, outS, outC, ob, T, false, sStride);
        g.barrier();
      } else {
        rec_batch_lin(g, st, lb.gdpQExl, st.bX.address, st.bQkv.address, dTot, 0u, T);
        rec_batch_lin(g, st, lb.gdpKExl, st.bX.address, st.bQkv.address, dTot, dQ, T);
        rec_batch_lin(g, st, lb.gdpVExl, st.bX.address, st.bQkv.address, dTot, dQ + dK, T);
        rec_batch_lin(g, st, lb.gdpOGateExl, st.bX.address, st.bZIn.address, dO, 0u, T);
        for (uint32_t t = 0; t < T; ++t) {
          rec_f16_mv(g, st, lb.gdpDecay, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bAIn.address + uint64_t(t) * c.gdpHeads * 4ull, H, c.gdpHeads);
          rec_f16_mv(g, st, lb.gdpBeta, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bBIn.address + uint64_t(t) * c.gdpHeads * c.gdpHouseholder * 4ull, H, c.gdpHeads * c.gdpHouseholder);
        }
        g.barrier();
      }
      const bool capMid = captureMidSnap && T >= 2u;
      GdpConvPush cp{st.bQkv.address, lb.gdpConvW.address, lb.gdpConvState.address, st.bQkvC.address,
                     T, dTot, c.gdpConvKernel, 0u,
                     capMid ? lb.snapConvMid.address : 0ull, 0u, 0u};
      g.dispatch(st.pGdpConv, cp, (dTot + 255u) / 256u, 1u, 1u);
      g.barrier();
      GdpRecPush recp{st.bQkvC.address, st.bAIn.address, st.bBIn.address, lb.gdpALog.address,
                      lb.gdpDtBias.address, lb.gdpRecState.address, st.bGdpO.address,
                      T, c.gdpHeads, c.gdpQkDim, c.gdpVDim, c.gdpHouseholder, dTot, 0.0f, 0u,
                      capMid ? lb.snapRecMid.address : 0ull, 0u, 0u};
      g.dispatch(st.pGdpRec, recp, c.gdpHeads, c.gdpVDim, 1u);
      g.barrier();
      GdpGnPush gp{st.bGdpO.address, st.bZIn.address, lb.gdpONorm.address, st.bGdpO.address,
                   c.gdpHeads, c.gdpVDim, c.eps, 0u};
      g.dispatch(st.pGdpGn, gp, T, c.gdpHeads, 1u);
      g.barrier();
      rec_batch_lin(g, st, lb.gdpOExl, st.bGdpO.address, st.bU.address, H, 0u, T);
    } else {
      const bool shareD = lb.dsaQExl.isSq4 && lb.dsaKExl.isSq4 && lb.dsaVExl.isSq4;
      const bool denseBatchDsa = !shareD && !lb.dsaQExl.isSq4 && !lb.dsaKExl.isSq4 && !lb.dsaVExl.isSq4 &&
                                 (pos + T <= c.dsaTopK);
      if (denseBatchDsa) {
        const uint32_t sStride = st.aRecSlotStride;
        const uint64_t baseSl = st.bARec.address;
        const uint64_t slStep = uint64_t(NcState::BMAX) * uint64_t(sStride);
        rec_batch_quant_to(g, st, lb.dsaQExl, st.bX.address, T, baseSl + 0ull * slStep, sStride);
        rec_batch_quant_to(g, st, lb.dsaKExl, st.bX.address, T, baseSl + 1ull * slStep, sStride);
        rec_batch_quant_to(g, st, lb.dsaVExl, st.bX.address, T, baseSl + 2ull * slStep, sStride);
        for (uint32_t t = 0; t < T; ++t) {
          rec_f16_mv(g, st, lb.dsaIdxWk, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bDsaIdxK.address + uint64_t(t) * c.dsaDim * 4ull, H, c.dsaDim);
        }
        if (!st.kvQ4) {
          for (uint32_t t = 0; t < T; ++t) {
            const uint32_t tp = pos + t;
            g.copy(st.bDsaK, uint64_t(t) * dsaKv * 4ull, lb.dsaKCache, uint64_t(tp) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
            g.copy(st.bDsaV, uint64_t(t) * dsaKv * 4ull, lb.dsaVCache, uint64_t(tp) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
          }
        }
        g.barrier();
        rec_batch_gemv_at(g, st, lb.dsaQExl, baseSl + 0ull * slStep, sStride, st.bDsaQ.address, dsaQ, 0u, T);
        rec_batch_gemv_at(g, st, lb.dsaKExl, baseSl + 1ull * slStep, sStride, st.bDsaK.address, dsaKv, 0u, T);
        rec_batch_gemv_at(g, st, lb.dsaVExl, baseSl + 2ull * slStep, sStride, st.bDsaV.address, dsaKv, 0u, T);
        if (st.kvQ4) {
          DsaLnPush knp{st.bDsaIdxK.address, lb.dsaIdxKNormW.address, lb.dsaIdxKNormB.address,
                        st.bDsaIdxK.address, c.dsaDim, c.dsaEps};
          g.dispatch(st.pDsaLn, knp, T, 1u, 1u);
        } else {
          DsaLnPush knp{st.bDsaIdxK.address, lb.dsaIdxKNormW.address, lb.dsaIdxKNormB.address,
                        lb.dsaIdxKCache.address + uint64_t(pos) * c.dsaDim * 4ull, c.dsaDim, c.dsaEps};
          g.dispatch(st.pDsaLn, knp, T, 1u, 1u);
        }
        g.barrier();
        if (st.kvQ4) {
          DsaKvWrQ4Push kwp{st.bDsaK.address, st.bDsaV.address, st.bDsaIdxK.address,
                            lb.dsaKCache.address, lb.dsaVCache.address, lb.dsaIdxKCache.address,
                            pos, c.headDim, c.dsaDim, 0u};
          g.dispatch(st.pDsaKvWrQ4B, kwp, T, 1u, 1u);
          g.barrier();
        }
        DsaAttnPush ap{st.bDsaQ.address, lb.dsaKCache.address, lb.dsaVCache.address, st.dsaSel.address,
                       st.bDsaO.address, c.heads, c.headDim, pos, c.dsaTopK, 0u,
                       1.0f / std::sqrt(float(c.headDim)), 0u};
        dispatch_dsa_attn(g, st, c, ap, T);
        g.barrier();
        rec_batch_lin(g, st, lb.dsaOExl, st.bDsaO.address, st.bU.address, H, 0u, T);
      } else if (shareD) {
        rec_batch_quant(g, st, lb.dsaQExl, st.bX.address, T);
        g.barrier();
        rec_batch_gemv(g, st, lb.dsaQExl, st.bDsaQ.address, dsaQ, 0u, T);
        rec_batch_gemv(g, st, lb.dsaKExl, st.bDsaK.address, dsaKv, 0u, T);
        rec_batch_gemv(g, st, lb.dsaVExl, st.bDsaV.address, dsaKv, 0u, T);
        g.barrier();
      } else {
        rec_batch_lin(g, st, lb.dsaQExl, st.bX.address, st.bDsaQ.address, dsaQ, 0u, T);
        rec_batch_lin(g, st, lb.dsaKExl, st.bX.address, st.bDsaK.address, dsaKv, 0u, T);
        rec_batch_lin(g, st, lb.dsaVExl, st.bX.address, st.bDsaV.address, dsaKv, 0u, T);
      }
      if (!denseBatchDsa) {
      // Batched MTP DSA across T tokens: eliminates T-1 serial barrier chains and reads dsaIdxKCache ONCE!
      for (uint32_t t = 0; t < T; ++t) {
        const uint64_t xT = st.bX.address + uint64_t(t) * H * 4ull;
        rec_f16_mv(g, st, lb.dsaIdxWk, xT, st.bDsaIdxK.address + uint64_t(t) * c.dsaDim * 4ull, H, c.dsaDim);
        rec_f16_mv(g, st, lb.dsaIdxWp, xT, st.bDsaIdxW.address + uint64_t(t) * c.dsaHeads * 4ull, H, c.dsaHeads);
      }
      {
        DsaLnPush qnp{st.bX.address, lb.dsaIdxQNormW.address, lb.dsaIdxQNormB.address, st.bDsaIdxX.address, H, c.dsaEps};
        g.dispatch(st.pDsaLn, qnp, T, 1u, 1u);
      }
      g.barrier();
      for (uint32_t t = 0; t < T; ++t) {
        rec_f16_mv(g, st, lb.dsaIdxWq, st.bDsaIdxX.address + uint64_t(t) * H * 4ull,
                   st.bDsaIdxQ.address + uint64_t(t) * c.dsaHeads * c.dsaDim * 4ull, H, c.dsaHeads * c.dsaDim);
      }
      if (st.kvQ4) {
        DsaLnPush knp{st.bDsaIdxK.address, lb.dsaIdxKNormW.address, lb.dsaIdxKNormB.address,
                      st.bDsaIdxK.address, c.dsaDim, c.dsaEps};
        g.dispatch(st.pDsaLn, knp, T, 1u, 1u);
        g.barrier();
        DsaKvWrQ4Push kwp{st.bDsaK.address, st.bDsaV.address, st.bDsaIdxK.address,
                          lb.dsaKCache.address, lb.dsaVCache.address, lb.dsaIdxKCache.address,
                          pos, c.headDim, c.dsaDim, 0u};
        g.dispatch(st.pDsaKvWrQ4B, kwp, T, 1u, 1u);
        g.barrier();
      } else {
        for (uint32_t t = 0; t < T; ++t) {
          const uint32_t tp = pos + t;
          g.copy(st.bDsaK, uint64_t(t) * dsaKv * 4ull, lb.dsaKCache, uint64_t(tp) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
          g.copy(st.bDsaV, uint64_t(t) * dsaKv * 4ull, lb.dsaVCache, uint64_t(tp) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
        }
        DsaLnPush knp{st.bDsaIdxK.address, lb.dsaIdxKNormW.address, lb.dsaIdxKNormB.address,
                      lb.dsaIdxKCache.address + uint64_t(pos) * c.dsaDim * 4ull, c.dsaDim, c.dsaEps};
        g.dispatch(st.pDsaLn, knp, T, 1u, 1u);
        g.barrier();
      }
      const uint32_t kvLen = pos + T;
      const float wScale = 1.0f / std::sqrt(float(c.dsaHeads * c.dsaDim));
      const float aScale = 1.0f / std::sqrt(float(c.headDim));
      if (T >= 2u) {
        DsaScoreBPush sp{st.bDsaIdxQ.address, lb.dsaIdxKCache.address, st.bDsaIdxW.address, st.bDsaScores.address,
                         pos, T, kvLen, c.dsaHeads, c.dsaDim, kvLen, wScale, 0u};
        g.dispatch(st.pDsaScoreB, sp, (kvLen + 3u) / 4u, (T + 7u) / 8u, 1u);
      } else {
        DsaScorePush sp{st.bDsaIdxQ.address, lb.dsaIdxKCache.address, st.bDsaIdxW.address, st.bDsaScores.address,
                        pos, kvLen, c.dsaHeads, c.dsaDim, kvLen, wScale};
        g.dispatch(st.pDsaScore, sp, (kvLen + 31u) / 32u, 1u, 1u);
      }
      g.barrier();
      if (pos + 1u > c.dsaTopK) {
        // All T tokens are in sparse regime
        DsaTopkPush tkp{st.bDsaScores.address, st.bDsaSel.address, pos, c.dsaTopK, kvLen, 0u};
        g.dispatch(st.pDsaTopk, tkp, T, 1u, 1u);
        g.barrier();
        DsaAttnPush ap{st.bDsaQ.address, lb.dsaKCache.address, lb.dsaVCache.address, st.bDsaSel.address,
                       st.bDsaO.address, c.heads, c.headDim, pos, c.dsaTopK, 1u, aScale, 0u};
        dispatch_dsa_attn(g, st, c, ap, T);
        g.barrier();
      } else {
        // Rare boundary step crossing pos == c.dsaTopK
        for (uint32_t t = 0; t < T; ++t) {
          if (pos + t + 1u <= c.dsaTopK) continue;
          DsaTopkPush tkp{st.bDsaScores.address + uint64_t(t) * kvLen * 4ull,
                          st.bDsaSel.address + uint64_t(t) * c.dsaTopK * 4ull,
                          pos + t, c.dsaTopK, kvLen, 0u};
          g.dispatch(st.pDsaTopk, tkp, 1u, 1u, 1u);
        }
        g.barrier();
        for (uint32_t t = 0; t < T; ++t) {
          const uint32_t useSp = (pos + t + 1u > c.dsaTopK) ? 1u : 0u;
          DsaAttnPush ap{st.bDsaQ.address + uint64_t(t) * dsaQ * 4ull,
                         lb.dsaKCache.address, lb.dsaVCache.address,
                         st.bDsaSel.address + uint64_t(t) * c.dsaTopK * 4ull,
                         st.bDsaO.address + uint64_t(t) * dsaQ * 4ull,
                         c.heads, c.headDim, pos + t, c.dsaTopK, useSp, aScale, 0u};
          dispatch_dsa_attn(g, st, c, ap, 1u);
        }
        g.barrier();
      }
      rec_batch_lin(g, st, lb.dsaOExl, st.bDsaO.address, st.bU.address, H, 0u, T);
      }
    }

    WrWritePush wp{st.bStr.address, st.bU.address, lb.attnWrWrite.address, lb.attnWrRet.address,
                   st.bStrMid.address, T, S, H, c.wideMaxForget};
    g.dispatch(st.pWrWrite, wp, (T * S * H + 255u) / 256u, 1u, 1u);
    g.barrier();
    if (!c.isDenseFfn[L] && !c.isMoe[L]) {
      g.copy(st.bStrMid, 0, st.bStr, 0, uint64_t(T) * S * H * 4ull);
      g.barrier();
      continue;
    }

    WrReadPush frp{st.bStrMid.address, lb.ffnWrRead.address, lb.ffnNorm.address, st.bX.address, H, S, 1u, c.eps};
    g.dispatch(st.pWrRead, frp, T, 1u, 1u);
    g.barrier();
    if (c.isDenseFfn[L]) {
      rec_batch_lin(g, st, lb.denseW1, st.bX.address, st.bDenseH.address, c.sharedFf, 0u, T);
      rec_batch_relu2_lin(g, st, lb.denseW2, st.bDenseH.address, st.bU.address, H, T, c.relu2Clamp);
    } else if (!lb.sharedW1.isSq4 && !lb.sharedW2.isSq4 && !lb.moeDown.isSq4 && !lb.moeUp.isSq4) {
      // Batched + overlapped MoE schedule:
      //   sharedW1/moeDown quants overlap; gemvs overlap; router topk/q1/accum batched over T tokens
      //   with T*topK slots for indirect experts.
      const uint32_t sStride = st.aRecSlotStride;
      const uint64_t baseSl = st.bARec.address;
      const uint64_t slStep = uint64_t(NcState::BMAX) * uint64_t(sStride);
      const uint32_t aStrW1 = rec_stride_b(c.expertLatent, st.bodyRes);
      const uint32_t aStrW2 = rec_stride_b(c.expertFf, st.bodyRes);
      const uint32_t nSlots = T * c.topK;
      if (!dualSc) {
        WrReadPush srp{st.bStrPre.address, lb.scWrRead.address, lb.scPreNorm.address, st.bXSc.address, H, S, 1u, c.eps};
        g.dispatch(st.pWrRead, srp, T, 1u, 1u);
        g.barrier();
      }
      // Phase 1: sharedW1 + moeDown quants
      rec_batch_quant_to(g, st, lb.sharedW1, st.bX.address, T, baseSl + 0ull * slStep, sStride);
      rec_batch_quant_to(g, st, lb.moeDown, st.bXSc.address, T, baseSl + 1ull * slStep, sStride);
      g.barrier();
      // Phase 2: sharedW1 + moeDown gemvs + router logits
      rec_batch_gemv_at(g, st, lb.sharedW1, baseSl + 0ull * slStep, sStride, st.bDenseH.address, c.expertFf, 0u, T);
      rec_batch_gemv_at(g, st, lb.moeDown, baseSl + 1ull * slStep, sStride, st.bMoeLatIn.address, c.expertLatent, 0u, T);
      RouterLogitsPush rlpAll{st.bXSc.address, lb.moeGate.address, st.moeLogits.address, H, c.experts};
      g.dispatch(st.pRouterLg, rlpAll, c.experts, T, 1u);
      g.barrier();
      // Phase 3: relu2(denseH) + batched router top-K (grid T)
      Relu2Push r2{st.bDenseH.address, st.bDenseH.address, T * c.expertFf, c.relu2Clamp};
      g.dispatch(st.pRelu2, r2, (T * c.expertFf + 255u) / 256u, 1u, 1u);
      RouterTopkPush rtpB{st.moeLogits.address, lb.moeBias.address, st.bMoeIdx.address, st.bMoeW.address,
                          c.experts, c.topK, biasInScore ? 1u : 0u, c.routeScale};
      g.dispatch(st.pRouterTk, rtpB, T, 1u, 1u);
      g.barrier();
      // Phase 4: sharedW2 quant + batched MoE q1 (grid T*topK, xSlot = slot/topK)
      rec_batch_quant_to(g, st, lb.sharedW2, st.bDenseH.address, T, baseSl + 2ull * slStep, sStride);
      MoeIndQuantPush q1p{st.bMoeLatIn.address, lb.moeDescW1.address, st.bMoeIdx.address, st.bMoeARec.address,
                          c.expertLatent, c.expertLatent, aStrW1, 0u, c.relu2Clamp, c.topK};
      g.dispatch(st.pMoeIndQ0, q1p, nSlots, 1u, 1u);
      g.barrier();
      // Phase 5: sharedW2 gemv + batched W1 expert gemv
      rec_batch_gemv_at(g, st, lb.sharedW2, baseSl + 2ull * slStep, sStride, st.bUSh.address, H, 0u, T);
      MoeIndGemvPush g1p{lb.moeDescW1.address, st.bMoeARec.address, st.bMoeExpH.address, st.bMoeIdx.address,
                         c.expertLatent, c.expertFf, aStrW1, c.expertFf, 0u, 0u};
      rec_moe_ind_gemv(g, st, lb.moeDescW1.address, st.bMoeARec.address, st.bMoeExpH.address,
                       st.bMoeIdx.address, c.expertLatent, c.expertFf, aStrW1, c.expertFf, 0u,
                       nSlots, st.moeGemvPart.address);
      g.barrier();
      // Phase 6: batched q2
      MoeIndQuantPush q2p{st.bMoeExpH.address, lb.moeDescW2.address, st.bMoeIdx.address, st.bMoeARec.address,
                          c.expertFf, c.expertFf, aStrW2, 0u, c.relu2Clamp, 0u};
      g.dispatch(st.pMoeIndQ1, q2p, nSlots, 1u, 1u);
      g.barrier();
      // Phase 7: batched W2 expert gemv
      MoeIndGemvPush g2p{lb.moeDescW2.address, st.bMoeARec.address, st.bMoeExpOut.address, st.bMoeIdx.address,
                         c.expertFf, c.expertLatent, aStrW2, c.expertLatent, 0u, 0u};
      rec_moe_ind_gemv(g, st, lb.moeDescW2.address, st.bMoeARec.address, st.bMoeExpOut.address,
                       st.bMoeIdx.address, c.expertFf, c.expertLatent, aStrW2, c.expertLatent, 0u,
                       nSlots, st.moeGemvPart.address);
      g.barrier();
      // Phase 8: batched weighted accum + routed norm (grid T)
      MoeAccumPush acp{st.bMoeExpOut.address, st.bMoeW.address, lb.moeLatNorm.address,
                       st.bMoeLatOut.address, c.expertLatent, c.topK, 1u, c.eps};
      g.dispatch(st.pMoeAccum, acp, T, 1u, 1u);
      g.barrier();
      // Phase 9: moeUp quant
      rec_batch_quant_to(g, st, lb.moeUp, st.bMoeLatOut.address, T, baseSl + 3ull * slStep, sStride);
      g.barrier();
      // Phase 10: moeUp gemv
      rec_batch_gemv_at(g, st, lb.moeUp, baseSl + 3ull * slStep, sStride, st.bURt.address, H, 0u, T);
      g.barrier();
      // Phase 11: residual add
      VecAddPush va{st.bURt.address, st.bUSh.address, st.bU.address, T * H, 0u};
      g.dispatch(st.pVecAdd, va, (T * H + 255u) / 256u, 1u, 1u);
      g.barrier();
    } else {
      rec_batch_lin(g, st, lb.sharedW1, st.bX.address, st.bDenseH.address, c.expertFf, 0u, T);
      rec_batch_relu2_lin(g, st, lb.sharedW2, st.bDenseH.address, st.bUSh.address, H, T, c.relu2Clamp);
      WrReadPush srp{st.bStrPre.address, lb.scWrRead.address, lb.scPreNorm.address, st.bXSc.address, H, S, 1u, c.eps};
      g.dispatch(st.pWrRead, srp, T, 1u, 1u);
      g.barrier();
      rec_batch_lin(g, st, lb.moeDown, st.bXSc.address, st.bMoeLatIn.address, c.expertLatent, 0u, T);
      const uint32_t aStrW1 = rec_stride_b(c.expertLatent, st.bodyRes);
      const uint32_t aStrW2 = rec_stride_b(c.expertFf, st.bodyRes);
      RouterLogitsPush rlpAll{st.bXSc.address, lb.moeGate.address, st.moeLogits.address, H, c.experts};
      g.dispatch(st.pRouterLg, rlpAll, c.experts, T, 1u);
      g.barrier();
      for (uint32_t t = 0; t < T; ++t) {
        const uint64_t mlInT = st.bMoeLatIn.address + uint64_t(t) * c.expertLatent * 4ull;
        const uint64_t mlOutT = st.bMoeLatOut.address + uint64_t(t) * c.expertLatent * 4ull;
        RouterTopkPush rtp{st.moeLogits.address + uint64_t(t) * c.experts * 4ull,
                           lb.moeBias.address, st.moeIdx.address, st.moeW.address,
                           c.experts, c.topK, biasInScore ? 1u : 0u, c.routeScale};
        g.dispatch(st.pRouterTk, rtp, 1u, 1u, 1u);
        g.barrier();
        MoeIndQuantPush q1p{mlInT, lb.moeDescW1.address, st.moeIdx.address, st.moeARec.address,
                            c.expertLatent, c.expertLatent, aStrW1, 1u, c.relu2Clamp, 0u};
        g.dispatch(st.pMoeIndQ0, q1p, c.topK, 1u, 1u);
        g.barrier();
        rec_moe_ind_gemv(g, st, lb.moeDescW1.address, st.moeARec.address, st.moeExpH.address,
                         st.moeIdx.address, c.expertLatent, c.expertFf, aStrW1, c.expertFf, 0u,
                         c.topK, st.moeGemvPart.address);
        g.barrier();
        MoeIndQuantPush q2p{st.moeExpH.address, lb.moeDescW2.address, st.moeIdx.address, st.moeARec.address,
                            c.expertFf, c.expertFf, aStrW2, 0u, c.relu2Clamp, 0u};
        g.dispatch(st.pMoeIndQ1, q2p, c.topK, 1u, 1u);
        g.barrier();
        rec_moe_ind_gemv(g, st, lb.moeDescW2.address, st.moeARec.address, st.moeExpOut.address,
                         st.moeIdx.address, c.expertFf, c.expertLatent, aStrW2, c.expertLatent, 0u,
                         c.topK, st.moeGemvPart.address);
        g.barrier();
        MoeAccumPush acp{st.moeExpOut.address, st.moeW.address, lb.moeLatNorm.address,
                         mlOutT, c.expertLatent, c.topK, 1u, c.eps};
        g.dispatch(st.pMoeAccum, acp, 1u, 1u, 1u);
        g.barrier();
      }
      rec_batch_lin(g, st, lb.moeUp, st.bMoeLatOut.address, st.bURt.address, H, 0u, T);
      VecAddPush va{st.bURt.address, st.bUSh.address, st.bU.address, T * H, 0u};
      g.dispatch(st.pVecAdd, va, (T * H + 255u) / 256u, 1u, 1u);
      g.barrier();
    }

    WrWritePush fwp{st.bStrMid.address, st.bU.address, lb.ffnWrWrite.address, lb.ffnWrRet.address,
                    st.bStr.address, T, S, H, c.wideMaxForget};
    g.dispatch(st.pWrWrite, fwp, (T * S * H + 255u) / 256u, 1u, 1u);
    g.barrier();
  }

  WrReadPush outRp{st.bStr.address, st.wrReadout.address, st.finalNorm.address, st.bX.address, H, S, 1u, c.eps};
  g.dispatch(st.pWrRead, outRp, T, 1u, 1u);
  g.barrier();
  if (st.mtp.loaded) {
    g.copy(st.bX, 0, st.bLastHidAll, 0, uint64_t(T) * H * 4ull);
    g.copy(st.bX, uint64_t(T - 1u) * H * 4ull, st.mtp.lastHid, 0, uint64_t(H) * 4ull);
  }
  if (outLogits) {
    rec_batch_lin(g, st, st.lmHead, st.bX.address, st.bLogits.address, c.vocab, 0u, T, true);
  }
  g.submit_wait();

  if (outLogits) {
    outLogits->resize(T);
    for (uint32_t t = 0; t < T; ++t) {
      (*outLogits)[t].resize(c.vocab);
      g.download(st.bLogits, uint64_t(t) * c.vocab * 4ull, (*outLogits)[t].data(), uint64_t(c.vocab) * 4ull);
    }
  }
  pos += T;
}

// Per-token slot context for run_nc_batch_slots (batched decode across slots).
struct NcSlotTok {
  uint32_t slot = 0;
  NcSlotBufs *extra = nullptr; // nullptr = slot 0 (live buffers in NcState/NcLayerBuf/NcMtpBuf)
  uint32_t pos = 0;            // absolute position of this token in its slot
  bool lastInSlot = false;     // last token processed for this slot in the batch (MTP lastHid)
};

// Batched shared-weight forward pass across tokens belonging to different slots
// (mirrors run_nc_batch; only stateful per-slot ops are dispatched per token).
void run_nc_batch_slots(vk::Gpu &g, const sq::Checkpoint &ck, NcState &st,
                        const std::vector<uint32_t> &tokens,
                        const std::vector<NcSlotTok> &tokInfo,
                        const std::vector<uint32_t> &logitRow,
                        std::vector<std::vector<float>> *outLogits,
                        const std::vector<uint8_t> *argmaxOnly = nullptr,
                        std::vector<uint32_t> *outArgmax = nullptr) {
  const auto &c = ck.config();
  const uint32_t T = uint32_t(tokens.size());
  const uint32_t H = c.hidden, S = c.wideStreams;
  const uint32_t dQ = c.gdpHeads * c.gdpQkDim;
  const uint32_t dK = c.gdpHeads * c.gdpHouseholder * c.gdpQkDim;
  const uint32_t dV = c.gdpHeads * c.gdpHouseholder * c.gdpVDim;
  const uint32_t dO = c.gdpHeads * c.gdpVDim;
  const uint32_t dTot = dQ + dK + dV;
  const uint32_t dsaQ = c.heads * c.headDim;
  const uint32_t dsaKv = c.kvHeads * c.headDim;
  const bool biasInScore = (c.routerBiasSpace == "score");

  std::vector<float> embBuf(size_t(T) * H);
  for (uint32_t t = 0; t < T; ++t) {
    if (!ck.embed_exl3(tokens[t], embBuf.data() + size_t(t) * H))
      throw sq::Error("nemochonk batch embed_exl3 failed");
  }
  g.upload(st.bEmb, 0, embBuf.data(), size_t(T) * H * 4ull);

  g.begin();
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t s = 0; s < S; ++s)
      g.copy(st.bEmb, uint64_t(t) * H * 4ull, st.bStr, (uint64_t(t) * S + s) * H * 4ull, uint64_t(H) * 4ull);
  g.barrier();

  for (uint32_t L = 0; L < c.layers; ++L) {
    auto &lb = st.layers[L];
    const bool dualSc = c.isMoe[L] && (H & 3u) == 0u && H <= 4096u && S <= 3u;
    if (c.isMoe[L] && !dualSc) g.copy(st.bStr, 0, st.bStrPre, 0, uint64_t(T) * S * H * 4ull);
    if (dualSc) {
      WrReadDualPush rdp{st.bStr.address, lb.attnWrRead.address, lb.attnNorm.address, st.bX.address,
                         lb.scWrRead.address, lb.scPreNorm.address, st.bXSc.address,
                         H, S, 1u, 0u, c.eps, 0.0f};
      g.dispatch(st.pWrReadDual, rdp, T, 1u, 1u);
    } else {
      WrReadPush rp{st.bStr.address, lb.attnWrRead.address, lb.attnNorm.address, st.bX.address, H, S, 1u, c.eps};
      g.dispatch(st.pWrRead, rp, T, 1u, 1u);
    }
    g.barrier();

    if (c.isGdp[L]) {
      const bool shareG = lb.gdpQExl.isSq4 && lb.gdpKExl.isSq4 && lb.gdpVExl.isSq4 && lb.gdpOGateExl.isSq4;
      if (shareG) {
        rec_batch_quant(g, st, lb.gdpQExl, st.bX.address, T);
        for (uint32_t t = 0; t < T; ++t) {
          rec_f16_mv(g, st, lb.gdpDecay, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bAIn.address + uint64_t(t) * c.gdpHeads * 4ull, H, c.gdpHeads);
          rec_f16_mv(g, st, lb.gdpBeta, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bBIn.address + uint64_t(t) * c.gdpHeads * c.gdpHouseholder * 4ull, H, c.gdpHeads * c.gdpHouseholder);
        }
        g.barrier();
        rec_batch_gemv(g, st, lb.gdpQExl, st.bQkv.address, dTot, 0u, T);
        rec_batch_gemv(g, st, lb.gdpKExl, st.bQkv.address, dTot, dQ, T);
        rec_batch_gemv(g, st, lb.gdpVExl, st.bQkv.address, dTot, dQ + dK, T);
        rec_batch_gemv(g, st, lb.gdpOGateExl, st.bZIn.address, dO, 0u, T);
        g.barrier();
      } else if (!lb.gdpQExl.isSq4 && !lb.gdpKExl.isSq4 && !lb.gdpVExl.isSq4 && !lb.gdpOGateExl.isSq4) {
        const uint32_t sStride = st.aRecSlotStride;
        const uint64_t baseSl = st.bARec.address;
        const uint64_t slStep = uint64_t(NcState::BMAX) * uint64_t(sStride);
        uint64_t ob[4] = {baseSl + 0ull * slStep, baseSl + 1ull * slStep,
                          baseSl + 2ull * slStep, baseSl + 3ull * slStep};
        rec_gdp_quant4(g, st, lb.gdpQExl, lb.gdpKExl, lb.gdpVExl, lb.gdpOGateExl,
                       st.bX.address, baseSl, uint32_t(slStep), sStride, T);
        for (uint32_t t = 0; t < T; ++t) {
          rec_f16_mv(g, st, lb.gdpDecay, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bAIn.address + uint64_t(t) * c.gdpHeads * 4ull, H, c.gdpHeads);
          rec_f16_mv(g, st, lb.gdpBeta, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bBIn.address + uint64_t(t) * c.gdpHeads * c.gdpHouseholder * 4ull, H, c.gdpHeads * c.gdpHouseholder);
        }
        g.barrier();
        const NcExl3Buf *gws[4] = {&lb.gdpQExl, &lb.gdpKExl, &lb.gdpVExl, &lb.gdpOGateExl};
        uint64_t outA[4] = {st.bQkv.address, st.bQkv.address, st.bQkv.address, st.bZIn.address};
        uint32_t outS[4] = {dTot, dTot, dTot, dO};
        uint32_t outC[4] = {0u, dQ, dQ + dK, 0u};
        rec_exl3_gemv_group(g, st, gws, outA, outS, outC, ob, T, false, sStride);
        g.barrier();
      } else {
        rec_batch_lin(g, st, lb.gdpQExl, st.bX.address, st.bQkv.address, dTot, 0u, T);
        rec_batch_lin(g, st, lb.gdpKExl, st.bX.address, st.bQkv.address, dTot, dQ, T);
        rec_batch_lin(g, st, lb.gdpVExl, st.bX.address, st.bQkv.address, dTot, dQ + dK, T);
        rec_batch_lin(g, st, lb.gdpOGateExl, st.bX.address, st.bZIn.address, dO, 0u, T);
        for (uint32_t t = 0; t < T; ++t) {
          rec_f16_mv(g, st, lb.gdpDecay, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bAIn.address + uint64_t(t) * c.gdpHeads * 4ull, H, c.gdpHeads);
          rec_f16_mv(g, st, lb.gdpBeta, st.bX.address + uint64_t(t) * H * 4ull,
                     st.bBIn.address + uint64_t(t) * c.gdpHeads * c.gdpHouseholder * 4ull, H, c.gdpHeads * c.gdpHouseholder);
        }
        g.barrier();
      }
      // Stateful GDP conv + recurrence: per-token dispatch with that slot's state buffers.
      for (uint32_t t = 0; t < T; ++t) {
        const auto &tk = tokInfo[t];
        const uint64_t convSt = tk.extra ? tk.extra->gdp[L].conv.address : lb.gdpConvState.address;
        GdpConvPush cp{st.bQkv.address + uint64_t(t) * dTot * 4ull, lb.gdpConvW.address, convSt,
                       st.bQkvC.address + uint64_t(t) * dTot * 4ull,
                       1u, dTot, c.gdpConvKernel, 0u, 0ull, 0u, 0u};
        g.dispatch(st.pGdpConv, cp, (dTot + 255u) / 256u, 1u, 1u);
        if (t + 1u < T && tokInfo[t + 1u].slot == tk.slot) g.barrier();
      }
      g.barrier();
      for (uint32_t t = 0; t < T; ++t) {
        const auto &tk = tokInfo[t];
        const uint64_t recSt = tk.extra ? tk.extra->gdp[L].rec.address : lb.gdpRecState.address;
        GdpRecPush recp{st.bQkvC.address + uint64_t(t) * dTot * 4ull,
                        st.bAIn.address + uint64_t(t) * c.gdpHeads * 4ull,
                        st.bBIn.address + uint64_t(t) * c.gdpHeads * c.gdpHouseholder * 4ull,
                        lb.gdpALog.address, lb.gdpDtBias.address, recSt,
                        st.bGdpO.address + uint64_t(t) * dO * 4ull,
                        1u, c.gdpHeads, c.gdpQkDim, c.gdpVDim, c.gdpHouseholder, dTot, 0.0f, 0u,
                        0ull, 0u, 0u};
        g.dispatch(st.pGdpRec, recp, c.gdpHeads, c.gdpVDim, 1u);
        if (t + 1u < T && tokInfo[t + 1u].slot == tk.slot) g.barrier();
      }
      g.barrier();
      GdpGnPush gp{st.bGdpO.address, st.bZIn.address, lb.gdpONorm.address, st.bGdpO.address,
                   c.gdpHeads, c.gdpVDim, c.eps, 0u};
      g.dispatch(st.pGdpGn, gp, T, c.gdpHeads, 1u);
      g.barrier();
      rec_batch_lin(g, st, lb.gdpOExl, st.bGdpO.address, st.bU.address, H, 0u, T);
    } else {
      const bool shareD = lb.dsaQExl.isSq4 && lb.dsaKExl.isSq4 && lb.dsaVExl.isSq4;
      if (shareD) {
        rec_batch_quant(g, st, lb.dsaQExl, st.bX.address, T);
        g.barrier();
        rec_batch_gemv(g, st, lb.dsaQExl, st.bDsaQ.address, dsaQ, 0u, T);
        rec_batch_gemv(g, st, lb.dsaKExl, st.bDsaK.address, dsaKv, 0u, T);
        rec_batch_gemv(g, st, lb.dsaVExl, st.bDsaV.address, dsaKv, 0u, T);
        g.barrier();
      } else {
        rec_batch_lin(g, st, lb.dsaQExl, st.bX.address, st.bDsaQ.address, dsaQ, 0u, T);
        rec_batch_lin(g, st, lb.dsaKExl, st.bX.address, st.bDsaK.address, dsaKv, 0u, T);
        rec_batch_lin(g, st, lb.dsaVExl, st.bX.address, st.bDsaV.address, dsaKv, 0u, T);
      }
      // Stage-batched DSA across T tokens: per-token scratch slices let
      // independent token kernels queue between barriers (half the barriers,
      // better GPU overlap) while keeping identical per-token math.
      for (uint32_t t = 0; t < T; ++t) {
        const uint64_t xT = st.bX.address + uint64_t(t) * H * 4ull;
        const uint64_t ikT = st.bDsaIdxK.address + uint64_t(t) * c.dsaDim * 4ull;
        rec_f16_mv(g, st, lb.dsaIdxWk, xT, ikT, H, c.dsaDim);
      }
      g.barrier();
      if (st.kvQ4) {
        for (uint32_t t = 0; t < T; ++t) {
          const uint64_t ikT = st.bDsaIdxK.address + uint64_t(t) * c.dsaDim * 4ull;
          DsaLnPush knp{ikT, lb.dsaIdxKNormW.address, lb.dsaIdxKNormB.address,
                        ikT, c.dsaDim, c.dsaEps};
          g.dispatch(st.pDsaLn, knp, 1u, 1u, 1u);
        }
        g.barrier();
        for (uint32_t t = 0; t < T; ++t) {
          const auto &tk = tokInfo[t];
          const uint32_t tp = tk.pos;
          const uint64_t kT = st.bDsaK.address + uint64_t(t) * dsaKv * 4ull;
          const uint64_t vT = st.bDsaV.address + uint64_t(t) * dsaKv * 4ull;
          const uint64_t ikT = st.bDsaIdxK.address + uint64_t(t) * c.dsaDim * 4ull;
          vk::Buffer &kC = tk.extra ? tk.extra->dsa[L].k : lb.dsaKCache;
          vk::Buffer &vC = tk.extra ? tk.extra->dsa[L].v : lb.dsaVCache;
          vk::Buffer &idxC = tk.extra ? tk.extra->dsa[L].idxK : lb.dsaIdxKCache;
          DsaKvWrQ4Push kwp{kT, vT, ikT, kC.address, vC.address, idxC.address,
                            tp, c.headDim, c.dsaDim, 0u};
          g.dispatch(st.pDsaKvWrQ4, kwp, 1u, 1u, 1u);
        }
        g.barrier();
      } else {
        for (uint32_t t = 0; t < T; ++t) {
          const auto &tk = tokInfo[t];
          const uint32_t tp = tk.pos;
          const uint64_t ikT = st.bDsaIdxK.address + uint64_t(t) * c.dsaDim * 4ull;
          vk::Buffer &kC = tk.extra ? tk.extra->dsa[L].k : lb.dsaKCache;
          vk::Buffer &vC = tk.extra ? tk.extra->dsa[L].v : lb.dsaVCache;
          vk::Buffer &idxC = tk.extra ? tk.extra->dsa[L].idxK : lb.dsaIdxKCache;
          g.copy(st.bDsaK, uint64_t(t) * dsaKv * 4ull, kC, uint64_t(tp) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
          g.copy(st.bDsaV, uint64_t(t) * dsaKv * 4ull, vC, uint64_t(tp) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
          DsaLnPush knp{ikT, lb.dsaIdxKNormW.address, lb.dsaIdxKNormB.address,
                        idxC.address + uint64_t(tp) * c.dsaDim * 4ull, c.dsaDim, c.dsaEps};
          g.dispatch(st.pDsaLn, knp, 1u, 1u, 1u);
        }
        g.barrier();
      }
      bool sparse[16] = {};
      bool anySparse = false;
      for (uint32_t t = 0; t < T; ++t) {
        const uint32_t kvLen = tokInfo[t].pos + 1u;
        sparse[t] = (kvLen > c.dsaTopK);
        anySparse = anySparse || sparse[t];
      }
      if (anySparse) {
        for (uint32_t t = 0; t < T; ++t) {
          if (!sparse[t]) continue;
          const uint64_t xT = st.bX.address + uint64_t(t) * H * 4ull;
          const uint64_t ixT = st.bDsaIdxX.address + uint64_t(t) * H * 4ull;
          DsaLnPush qnp{xT, lb.dsaIdxQNormW.address, lb.dsaIdxQNormB.address,
                        ixT, H, c.dsaEps};
          g.dispatch(st.pDsaLn, qnp, 1u, 1u, 1u);
        }
        g.barrier();
        for (uint32_t t = 0; t < T; ++t) {
          if (!sparse[t]) continue;
          const uint64_t xT = st.bX.address + uint64_t(t) * H * 4ull;
          const uint64_t ixT = st.bDsaIdxX.address + uint64_t(t) * H * 4ull;
          const uint64_t iqT = st.bDsaIdxQ.address + uint64_t(t) * c.dsaHeads * c.dsaDim * 4ull;
          const uint64_t iwT = st.bDsaIdxW.address + uint64_t(t) * c.dsaHeads * 4ull;
          rec_f16_mv(g, st, lb.dsaIdxWq, ixT, iqT, H, c.dsaHeads * c.dsaDim);
          rec_f16_mv(g, st, lb.dsaIdxWp, xT, iwT, H, c.dsaHeads);
        }
        g.barrier();
        for (uint32_t t = 0; t < T; ++t) {
          if (!sparse[t]) continue;
          const auto &tk = tokInfo[t];
          const uint32_t tp = tk.pos;
          const uint32_t kvLen = tp + 1u;
          vk::Buffer &idxC = tk.extra ? tk.extra->dsa[L].idxK : lb.dsaIdxKCache;
          const uint64_t iqT = st.bDsaIdxQ.address + uint64_t(t) * c.dsaHeads * c.dsaDim * 4ull;
          const uint64_t iwT = st.bDsaIdxW.address + uint64_t(t) * c.dsaHeads * 4ull;
          const uint64_t scT = st.bDsaScores.address + uint64_t(t) * st.slotCap * 4ull;
          DsaScorePush sp{iqT, idxC.address, iwT, scT,
                          tp, kvLen, c.dsaHeads, c.dsaDim, kvLen, 1.0f / std::sqrt(float(c.dsaHeads * c.dsaDim))};
          g.dispatch(st.pDsaScore, sp, (kvLen + 31u) / 32u, 1u, 1u);
        }
        g.barrier();
        for (uint32_t t = 0; t < T; ++t) {
          if (!sparse[t]) continue;
          const uint32_t tp = tokInfo[t].pos;
          const uint32_t kvLen = tp + 1u;
          const uint64_t scT = st.bDsaScores.address + uint64_t(t) * st.slotCap * 4ull;
          const uint64_t selT = st.bDsaSel.address + uint64_t(t) * c.dsaTopK * 4ull;
          DsaTopkPush tp2{scT, selT, tp, c.dsaTopK, kvLen, 0u};
          g.dispatch(st.pDsaTopk, tp2, 1u, 1u, 1u);
        }
        g.barrier();
      }
      for (uint32_t t = 0; t < T; ++t) {
        const auto &tk = tokInfo[t];
        const uint32_t tp = tk.pos;
        const uint64_t qT = st.bDsaQ.address + uint64_t(t) * dsaQ * 4ull;
        const uint64_t oT = st.bDsaO.address + uint64_t(t) * dsaQ * 4ull;
        vk::Buffer &kC = tk.extra ? tk.extra->dsa[L].k : lb.dsaKCache;
        vk::Buffer &vC = tk.extra ? tk.extra->dsa[L].v : lb.dsaVCache;
        const uint64_t selT = st.bDsaSel.address + uint64_t(t) * c.dsaTopK * 4ull;
        DsaAttnPush ap{qT, kC.address, vC.address, selT,
                       oT, c.heads, c.headDim, tp, c.dsaTopK, sparse[t] ? 1u : 0u,
                       1.0f / std::sqrt(float(c.headDim)), 0u};
        dispatch_dsa_attn(g, st, c, ap, 1u);
      }
      g.barrier();
      rec_batch_lin(g, st, lb.dsaOExl, st.bDsaO.address, st.bU.address, H, 0u, T);
    }

    WrWritePush wp{st.bStr.address, st.bU.address, lb.attnWrWrite.address, lb.attnWrRet.address,
                   st.bStrMid.address, T, S, H, c.wideMaxForget};
    g.dispatch(st.pWrWrite, wp, (T * S * H + 255u) / 256u, 1u, 1u);
    g.barrier();
    if (!c.isDenseFfn[L] && !c.isMoe[L]) {
      g.copy(st.bStrMid, 0, st.bStr, 0, uint64_t(T) * S * H * 4ull);
      g.barrier();
      continue;
    }

    WrReadPush frp{st.bStrMid.address, lb.ffnWrRead.address, lb.ffnNorm.address, st.bX.address, H, S, 1u, c.eps};
    g.dispatch(st.pWrRead, frp, T, 1u, 1u);
    g.barrier();
    if (c.isDenseFfn[L]) {
      rec_batch_lin(g, st, lb.denseW1, st.bX.address, st.bDenseH.address, c.sharedFf, 0u, T);
      rec_batch_relu2_lin(g, st, lb.denseW2, st.bDenseH.address, st.bU.address, H, T, c.relu2Clamp);
    } else if (!lb.sharedW1.isSq4 && !lb.sharedW2.isSq4 && !lb.moeDown.isSq4 && !lb.moeUp.isSq4) {
      const uint32_t sStride = st.aRecSlotStride;
      const uint64_t baseSl = st.bARec.address;
      const uint64_t slStep = uint64_t(NcState::BMAX) * uint64_t(sStride);
      const uint32_t aStrW1 = rec_stride_b(c.expertLatent, st.bodyRes);
      const uint32_t aStrW2 = rec_stride_b(c.expertFf, st.bodyRes);
      const uint32_t nSlots = T * c.topK;
      if (!dualSc) {
        WrReadPush srp{st.bStrPre.address, lb.scWrRead.address, lb.scPreNorm.address, st.bXSc.address, H, S, 1u, c.eps};
        g.dispatch(st.pWrRead, srp, T, 1u, 1u);
        g.barrier();
      }
      rec_batch_quant_to(g, st, lb.sharedW1, st.bX.address, T, baseSl + 0ull * slStep, sStride);
      rec_batch_quant_to(g, st, lb.moeDown, st.bXSc.address, T, baseSl + 1ull * slStep, sStride);
      g.barrier();
      rec_batch_gemv_at(g, st, lb.sharedW1, baseSl + 0ull * slStep, sStride, st.bDenseH.address, c.expertFf, 0u, T);
      rec_batch_gemv_at(g, st, lb.moeDown, baseSl + 1ull * slStep, sStride, st.bMoeLatIn.address, c.expertLatent, 0u, T);
      RouterLogitsPush rlpAll{st.bXSc.address, lb.moeGate.address, st.moeLogits.address, H, c.experts};
      g.dispatch(st.pRouterLg, rlpAll, c.experts, T, 1u);
      g.barrier();
      Relu2Push r2{st.bDenseH.address, st.bDenseH.address, T * c.expertFf, c.relu2Clamp};
      g.dispatch(st.pRelu2, r2, (T * c.expertFf + 255u) / 256u, 1u, 1u);
      RouterTopkPush rtpB{st.moeLogits.address, lb.moeBias.address, st.bMoeIdx.address, st.bMoeW.address,
                          c.experts, c.topK, biasInScore ? 1u : 0u, c.routeScale};
      g.dispatch(st.pRouterTk, rtpB, T, 1u, 1u);
      g.barrier();
      rec_batch_quant_to(g, st, lb.sharedW2, st.bDenseH.address, T, baseSl + 2ull * slStep, sStride);
      MoeIndQuantPush q1p{st.bMoeLatIn.address, lb.moeDescW1.address, st.bMoeIdx.address, st.bMoeARec.address,
                          c.expertLatent, c.expertLatent, aStrW1, 0u, c.relu2Clamp, c.topK};
      g.dispatch(st.pMoeIndQ0, q1p, nSlots, 1u, 1u);
      g.barrier();
      rec_batch_gemv_at(g, st, lb.sharedW2, baseSl + 2ull * slStep, sStride, st.bUSh.address, H, 0u, T);
      MoeIndGemvPush g1p{lb.moeDescW1.address, st.bMoeARec.address, st.bMoeExpH.address, st.bMoeIdx.address,
                         c.expertLatent, c.expertFf, aStrW1, c.expertFf, 0u, 0u};
      rec_moe_ind_gemv(g, st, lb.moeDescW1.address, st.bMoeARec.address, st.bMoeExpH.address,
                       st.bMoeIdx.address, c.expertLatent, c.expertFf, aStrW1, c.expertFf, 0u,
                       nSlots, st.moeGemvPart.address);
      g.barrier();
      MoeIndQuantPush q2p{st.bMoeExpH.address, lb.moeDescW2.address, st.bMoeIdx.address, st.bMoeARec.address,
                          c.expertFf, c.expertFf, aStrW2, 0u, c.relu2Clamp, 0u};
      g.dispatch(st.pMoeIndQ1, q2p, nSlots, 1u, 1u);
      g.barrier();
      MoeIndGemvPush g2p{lb.moeDescW2.address, st.bMoeARec.address, st.bMoeExpOut.address, st.bMoeIdx.address,
                         c.expertFf, c.expertLatent, aStrW2, c.expertLatent, 0u, 0u};
      rec_moe_ind_gemv(g, st, lb.moeDescW2.address, st.bMoeARec.address, st.bMoeExpOut.address,
                       st.bMoeIdx.address, c.expertFf, c.expertLatent, aStrW2, c.expertLatent, 0u,
                       nSlots, st.moeGemvPart.address);
      g.barrier();
      MoeAccumPush acp{st.bMoeExpOut.address, st.bMoeW.address, lb.moeLatNorm.address,
                       st.bMoeLatOut.address, c.expertLatent, c.topK, 1u, c.eps};
      g.dispatch(st.pMoeAccum, acp, T, 1u, 1u);
      g.barrier();
      rec_batch_quant_to(g, st, lb.moeUp, st.bMoeLatOut.address, T, baseSl + 3ull * slStep, sStride);
      g.barrier();
      rec_batch_gemv_at(g, st, lb.moeUp, baseSl + 3ull * slStep, sStride, st.bURt.address, H, 0u, T);
      g.barrier();
      VecAddPush va{st.bURt.address, st.bUSh.address, st.bU.address, T * H, 0u};
      g.dispatch(st.pVecAdd, va, (T * H + 255u) / 256u, 1u, 1u);
      g.barrier();
    } else {
      rec_batch_lin(g, st, lb.sharedW1, st.bX.address, st.bDenseH.address, c.expertFf, 0u, T);
      rec_batch_relu2_lin(g, st, lb.sharedW2, st.bDenseH.address, st.bUSh.address, H, T, c.relu2Clamp);
      WrReadPush srp{st.bStrPre.address, lb.scWrRead.address, lb.scPreNorm.address, st.bXSc.address, H, S, 1u, c.eps};
      g.dispatch(st.pWrRead, srp, T, 1u, 1u);
      g.barrier();
      rec_batch_lin(g, st, lb.moeDown, st.bXSc.address, st.bMoeLatIn.address, c.expertLatent, 0u, T);
      const uint32_t aStrW1 = rec_stride_b(c.expertLatent, st.bodyRes);
      const uint32_t aStrW2 = rec_stride_b(c.expertFf, st.bodyRes);
      RouterLogitsPush rlpAll{st.bXSc.address, lb.moeGate.address, st.moeLogits.address, H, c.experts};
      g.dispatch(st.pRouterLg, rlpAll, c.experts, T, 1u);
      g.barrier();
      for (uint32_t t = 0; t < T; ++t) {
        const uint64_t mlInT = st.bMoeLatIn.address + uint64_t(t) * c.expertLatent * 4ull;
        const uint64_t mlOutT = st.bMoeLatOut.address + uint64_t(t) * c.expertLatent * 4ull;
        RouterTopkPush rtp{st.moeLogits.address + uint64_t(t) * c.experts * 4ull,
                           lb.moeBias.address, st.moeIdx.address, st.moeW.address,
                           c.experts, c.topK, biasInScore ? 1u : 0u, c.routeScale};
        g.dispatch(st.pRouterTk, rtp, 1u, 1u, 1u);
        g.barrier();
        MoeIndQuantPush q1p{mlInT, lb.moeDescW1.address, st.moeIdx.address, st.moeARec.address,
                            c.expertLatent, c.expertLatent, aStrW1, 1u, c.relu2Clamp, 0u};
        g.dispatch(st.pMoeIndQ0, q1p, c.topK, 1u, 1u);
        g.barrier();
        rec_moe_ind_gemv(g, st, lb.moeDescW1.address, st.moeARec.address, st.moeExpH.address,
                         st.moeIdx.address, c.expertLatent, c.expertFf, aStrW1, c.expertFf, 0u,
                         c.topK, st.moeGemvPart.address);
        g.barrier();
        MoeIndQuantPush q2p{st.moeExpH.address, lb.moeDescW2.address, st.moeIdx.address, st.moeARec.address,
                            c.expertFf, c.expertFf, aStrW2, 0u, c.relu2Clamp, 0u};
        g.dispatch(st.pMoeIndQ1, q2p, c.topK, 1u, 1u);
        g.barrier();
        rec_moe_ind_gemv(g, st, lb.moeDescW2.address, st.moeARec.address, st.moeExpOut.address,
                         st.moeIdx.address, c.expertFf, c.expertLatent, aStrW2, c.expertLatent, 0u,
                         c.topK, st.moeGemvPart.address);
        g.barrier();
        MoeAccumPush acp{st.bMoeExpOut.address, st.moeW.address, lb.moeLatNorm.address,
                         mlOutT, c.expertLatent, c.topK, 1u, c.eps};
        g.dispatch(st.pMoeAccum, acp, 1u, 1u, 1u);
        g.barrier();
      }
      rec_batch_lin(g, st, lb.moeUp, st.bMoeLatOut.address, st.bURt.address, H, 0u, T);
      VecAddPush va{st.bURt.address, st.bUSh.address, st.bU.address, T * H, 0u};
      g.dispatch(st.pVecAdd, va, (T * H + 255u) / 256u, 1u, 1u);
      g.barrier();
    }

    WrWritePush fwp{st.bStrMid.address, st.bU.address, lb.ffnWrWrite.address, lb.ffnWrRet.address,
                    st.bStr.address, T, S, H, c.wideMaxForget};
    g.dispatch(st.pWrWrite, fwp, (T * S * H + 255u) / 256u, 1u, 1u);
    g.barrier();
  }

  WrReadPush outRp{st.bStr.address, st.wrReadout.address, st.finalNorm.address, st.bX.address, H, S, 1u, c.eps};
  g.dispatch(st.pWrRead, outRp, T, 1u, 1u);
  g.barrier();
  if (st.mtp.loaded) {
    for (uint32_t t = 0; t < T; ++t) {
      if (!tokInfo[t].lastInSlot) continue;
      vk::Buffer &lh = tokInfo[t].extra ? tokInfo[t].extra->mtpLastHid : st.mtp.lastHid;
      g.copy(st.bX, uint64_t(t) * H * 4ull, lh, 0, uint64_t(H) * 4ull);
    }
  }
  const bool anyLg = outLogits && !logitRow.empty();
  if (anyLg) {
    rec_batch_lin(g, st, st.lmHead, st.bX.address, st.bLogits.address, c.vocab, 0u, T, true);
  }
  g.submit_wait();

  if (outArgmax) outArgmax->assign(logitRow.size(), UINT32_MAX);
  if (anyLg) {
    outLogits->resize(logitRow.size());
    const bool canFast = st.lmHeadProxy.ready && !st.lmHead.isSq4 &&
                         T >= 1u && T <= sq::Exl3HeadProxy::MAX_BATCH_T;
    for (size_t i = 0; i < logitRow.size(); ++i) {
      uint32_t row = logitRow[i];
      if (row == UINT32_MAX) { (*outLogits)[i].clear(); continue; }
      if (canFast && outArgmax && argmaxOnly && i < argmaxOnly->size() && (*argmaxOnly)[i]) {
        (*outArgmax)[i] = st.lmHeadProxy.read_argmax(row, c.vocab);
        (*outLogits)[i].clear();
        continue;
      }
      (*outLogits)[i].resize(c.vocab);
      g.download(st.bLogits, uint64_t(row) * c.vocab * 4ull, (*outLogits)[i].data(), uint64_t(c.vocab) * 4ull);
    }
  }
}

void ensure_pf_buf(vk::Gpu &g, const sq::Config &c, NcState &st, uint32_t maxT, uint32_t cap) {
  auto &pf = st.pf;
  if (pf.ready && pf.maxT >= maxT && pf.maxCap >= cap) return;
  pf.free_all(g);
  const uint64_t T = maxT;
  const uint32_t H = c.hidden, S = c.wideStreams;
  const uint32_t dQ = c.gdpHeads * c.gdpQkDim;
  const uint32_t dK = c.gdpHeads * c.gdpHouseholder * c.gdpQkDim;
  const uint32_t dV = c.gdpHeads * c.gdpHouseholder * c.gdpVDim;
  const uint32_t dO = c.gdpHeads * c.gdpVDim;
  const uint32_t dTot = dQ + dK + dV;
  const uint32_t dsaQ = c.heads * c.headDim;
  const uint32_t dsaKv = c.kvHeads * c.headDim;
  const uint32_t maxFf = std::max({c.sharedFf, c.expertFf, 1u});
  const uint32_t maxLat = std::max(c.expertLatent, 1u);
  const uint32_t maxK = std::max({H, dO, dsaQ, maxFf, maxLat});
  const uint32_t maxTopK = std::max(c.topK, 1u);
  const uint32_t P = NcState::PrefillBuf::MAX_PAIRS;

  pf.str = g.alloc(T * S * H * 4ull, "pf_str");
  pf.strMid = g.alloc(T * S * H * 4ull, "pf_strm");
  pf.x = g.alloc(T * H * 4ull, "pf_x");
  pf.xSc = g.alloc(T * H * 4ull, "pf_xsc");
  pf.u = g.alloc(T * H * 4ull, "pf_u");
  pf.aRec = g.alloc(T * rec_stride_b(maxK, false) + 64ull, "pf_arec");
  pf.moeIdx = g.alloc_host(T * maxTopK * 4ull, "pf_midx");
  pf.moeW = g.alloc_host(T * maxTopK * 4ull, "pf_mw");
  {
    // Stage-aliased arena shared by the mutually-exclusive attention (GDP / DSA) and FFN scratch sets.
    auto sz = [](uint64_t n) { return (n + 255ull) & ~255ull; };
    uint64_t gdpBytes = sz(T * std::max(dTot, 1u) * 4ull) * 2ull
                      + sz(T * std::max(dO, 1u) * 4ull) * 2ull
                      + sz(T * std::max(c.gdpHeads, 1u) * 4ull)
                      + sz(T * std::max(c.gdpHeads * c.gdpHouseholder, 1u) * 4ull);
    uint64_t dsaBytes = sz(T * std::max(dsaQ, 1u) * 4ull) * 2ull
                      + sz(T * H * 4ull)
                      + sz(T * std::max(dsaKv, 1u) * 4ull) * 2ull
                      + sz(T * std::max(c.dsaHeads * c.dsaDim, 1u) * 4ull)
                      + sz(T * std::max(c.dsaDim, 1u) * 4ull)
                      + sz(T * std::max(c.dsaHeads, 1u) * 4ull)
                      + sz(uint64_t(NcState::PrefillBuf::DSA_SUB) * std::max(cap, 1u) * 4ull)
                      + sz(uint64_t(NcState::PrefillBuf::DSA_SUB) * std::max(c.dsaTopK, 1u) * 4ull);
    uint64_t ffnBytes = sz(T * maxFf * 4ull)
                      + sz(T * H * 4ull) // uSh
                      + sz(T * std::max(c.experts, 1u) * 4ull)
                      + sz(T * maxLat * 4ull) * 2ull
                      + sz(uint64_t(P) * std::max(c.expertFf, 1u) * 2ull)
                      + sz(uint64_t(P) * rec_stride_b(std::max(c.expertFf, maxLat), false) + 64ull)
                      + sz(uint64_t(P) * maxLat * 4ull)
                      + sz(T * maxTopK * maxLat * 2ull);
    const uint64_t arenaBytes = std::max({gdpBytes, dsaBytes, ffnBytes});
    pf.arena = g.alloc(arenaBytes, "pf_arena");
    auto place = [&](vk::Buffer &dst, uint64_t bytes, uint64_t &off) {
      off = (off + 255ull) & ~255ull;
      dst.buffer = pf.arena.buffer;
      dst.memory = VK_NULL_HANDLE;
      dst.address = pf.arena.address + off;
      dst.size = bytes;
      off += bytes;
    };
    uint64_t off = 0;
    place(pf.qkv, T * std::max(dTot, 1u) * 4ull, off);
    place(pf.qkvC, T * std::max(dTot, 1u) * 4ull, off);
    place(pf.zIn, T * std::max(dO, 1u) * 4ull, off);
    place(pf.gdpO, T * std::max(dO, 1u) * 4ull, off);
    place(pf.aIn, T * std::max(c.gdpHeads, 1u) * 4ull, off);
    place(pf.bIn, T * std::max(c.gdpHeads * c.gdpHouseholder, 1u) * 4ull, off);

    off = 0;
    place(pf.dsaQ, T * std::max(dsaQ, 1u) * 4ull, off);
    place(pf.dsaO, T * std::max(dsaQ, 1u) * 4ull, off);
    place(pf.dsaIdxX, T * H * 4ull, off);
    place(pf.dsaK, T * std::max(dsaKv, 1u) * 4ull, off);
    place(pf.dsaV, T * std::max(dsaKv, 1u) * 4ull, off);
    place(pf.dsaIdxQ, T * std::max(c.dsaHeads * c.dsaDim, 1u) * 4ull, off);
    place(pf.dsaIdxK, T * std::max(c.dsaDim, 1u) * 4ull, off);
    place(pf.dsaIdxW, T * std::max(c.dsaHeads, 1u) * 4ull, off);
    place(pf.dsaScores, uint64_t(NcState::PrefillBuf::DSA_SUB) * std::max(cap, 1u) * 4ull, off);
    place(pf.dsaSel, uint64_t(NcState::PrefillBuf::DSA_SUB) * std::max(c.dsaTopK, 1u) * 4ull, off);

    off = 0;
    place(pf.denseH, T * maxFf * 4ull, off);
    place(pf.uSh, T * H * 4ull, off);
    place(pf.moeLogits, T * std::max(c.experts, 1u) * 4ull, off);
    place(pf.moeLatIn, T * maxLat * 4ull, off);
    place(pf.moeLatOut, T * maxLat * 4ull, off);
    place(pf.moeExpH, uint64_t(P) * std::max(c.expertFf, 1u) * 2ull, off);
    place(pf.moeARec, uint64_t(P) * rec_stride_b(std::max(c.expertFf, maxLat), false) + 64ull, off);
    place(pf.moeExpOut, uint64_t(P) * maxLat * 4ull, off);
    place(pf.moeSlotOut, T * maxTopK * maxLat * 2ull, off);
  }
  const uint32_t nbMax = NcState::PrefillBuf::NB_MAX;
  const uint32_t tileCap = c.experts + P / 32u + 16u;
  pf.nbMax = nbMax;
  pf.tileCap = tileCap;
  pf.pairExp = g.alloc_host(uint64_t(nbMax) * P * 4ull, "pf_pexp");
  pf.pairTok = g.alloc_host(uint64_t(nbMax) * P * 4ull, "pf_ptok");
  pf.pairDst = g.alloc_host(uint64_t(nbMax) * P * 4ull, "pf_pdst");
  pf.tilesW1 = g.alloc_host(uint64_t(nbMax) * tileCap * sizeof(NcMoeTile), "pf_tw1");
  pf.tilesW2 = g.alloc_host(uint64_t(nbMax) * tileCap * sizeof(NcMoeTile), "pf_tw2");
  pf.ctrl = g.alloc_host(96 * 4ull, "pf_mctrl");
  pf.maxT = maxT;
  pf.maxCap = cap;
  pf.ready = true;
}

void pf_exl3_gemm(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t inAddr,
                  uint64_t outAddr, uint32_t yStride, uint32_t yColOff, uint32_t T) {
  const uint32_t aStr = rec_stride_b(w.K, false);
  NcQuantPush qp{inAddr, w.suh.address, st.pf.aRec.address, w.K, w.K, aStr, 0u};
  g.dispatch(st.pQuantPf0, qp, T, 1u, 1u);
  g.barrier();
  Gemm256Push gp{w.trellis.address, st.pf.aRec.address, w.svh.address, outAddr,
                 w.K, w.N, T, aStr, yStride, yColOff};
  g.dispatch(st.pGemm256.at(w.bits), gp, w.N / 128u, (T + 255u) / 256u, 1u);
  g.barrier();
}

void pf_exl3_relu2_gemm(vk::Gpu &g, NcState &st, const NcExl3Buf &w, uint64_t inAddr,
                        uint64_t outAddr, uint32_t yStride, uint32_t yColOff, uint32_t T, float clampScale) {
  const uint32_t aStr = rec_stride_b(w.K, false);
  QuantRelu2Push qp{inAddr, w.suh.address, st.pf.aRec.address, w.K, w.K, aStr, clampScale};
  g.dispatch(st.pQuantPfRelu2, qp, T, 1u, 1u);
  g.barrier();
  Gemm256Push gp{w.trellis.address, st.pf.aRec.address, w.svh.address, outAddr,
                 w.K, w.N, T, aStr, yStride, yColOff};
  g.dispatch(st.pGemm256.at(w.bits), gp, w.N / 128u, (T + 255u) / 256u, 1u);
  g.barrier();
}

void run_nc_prefill_chunk(vk::Gpu &g, const sq::Checkpoint &ck, NcState &st, uint32_t &pos,
                          uint32_t cap, const uint32_t *tokens, uint32_t T,
                          std::vector<float> *lastLogitsOut) {
  (void)cap;
  const auto &c = ck.config();
  const uint32_t H = c.hidden, S = c.wideStreams;
  const uint32_t dQ = c.gdpHeads * c.gdpQkDim;
  const uint32_t dK = c.gdpHeads * c.gdpHouseholder * c.gdpQkDim;
  const uint32_t dV = c.gdpHeads * c.gdpHouseholder * c.gdpVDim;
  const uint32_t dO = c.gdpHeads * c.gdpVDim;
  const uint32_t dTot = dQ + dK + dV;
  const uint32_t dsaQ = c.heads * c.headDim;
  const uint32_t dsaKv = c.kvHeads * c.headDim;
  const bool biasInScore = (c.routerBiasSpace == "score");
  const bool prof = env_flag("ENGINE_NC_PROFILE", false);
  const bool sortSelIdx = env_flag("ENGINE_NC_DSA_SORT", false);
  double tWr = 0, tGdp = 0, tGdpRec = 0, tDsa = 0, tDense = 0, tRouter = 0, tMoeGrp = 0, tMoeUp = 0;
  double tDsaLin = 0, tDsaSc = 0, tDsaTk = 0, tDsaAt = 0;
  double tMoeQ1 = 0, tMoeW1 = 0, tMoeQ2 = 0, tMoeW2 = 0, tMoeSc = 0, tMoeHost = 0;
  auto now = []() { return std::chrono::steady_clock::now(); };
  auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

  auto &pf = st.pf;
  std::vector<float> embBuf(size_t(T) * H);
  for (uint32_t t = 0; t < T; ++t) {
    if (!ck.embed_exl3(tokens[t], embBuf.data() + size_t(t) * H))
      throw sq::Error("nemochonk prefill embed_exl3 failed");
  }
  g.upload(pf.x, 0, embBuf.data(), embBuf.size() * 4ull);

  std::vector<uint32_t> moeIdxHost(size_t(T) * c.topK);
  std::vector<std::vector<uint32_t>> buckets(c.experts);
  std::vector<uint32_t> pExp, pTok, pDst;
  struct ExpSpan { uint32_t exp, start, count, b1, b2; };
  std::vector<ExpSpan> spans;
  spans.reserve(512);
  std::vector<NcMoeTile> tW1, tW2, tw1B[3], tw2B[3];
  for (int i = 0; i < 3; ++i) { tw1B[i].reserve(512); tw2B[i].reserve(512); }
  pExp.reserve(NcState::PrefillBuf::MAX_PAIRS);
  pTok.reserve(NcState::PrefillBuf::MAX_PAIRS);
  pDst.reserve(NcState::PrefillBuf::MAX_PAIRS);

  for (uint32_t L = 0; L < c.layers; ++L) {
    auto &lb = st.layers[L];
    auto t0 = now();
    g.begin();
    if (L == 0) {
      // Single-copy embedding upload was staged into pf.x; replicate to S streams on GPU.
      EmbRepPush erp{pf.x.address, pf.str.address, T, H, S, 0u};
      g.dispatch(st.pEmbRep, erp, (T * S * H + 255u) / 256u, 1u, 1u);
      g.barrier();
    }
    if (c.isMoe[L] && (H & 3u) == 0u && H <= 4096u && S <= 3u) {
      WrReadDualPush rdp{pf.str.address, lb.attnWrRead.address, lb.attnNorm.address, pf.x.address,
                         lb.scWrRead.address, lb.scPreNorm.address, pf.xSc.address,
                         H, S, 1u, 0u, c.eps, 0.0f};
      g.dispatch(st.pWrReadDual, rdp, T, 1u, 1u);
    } else {
      WrReadPush rp{pf.str.address, lb.attnWrRead.address, lb.attnNorm.address, pf.x.address, H, S, 1u, c.eps};
      g.dispatch(st.pWrRead, rp, T, 1u, 1u);
    }
    g.barrier();
    if (prof) { g.submit_wait(); tWr += ms(t0, now()); t0 = now(); g.begin(); }

    if (c.isGdp[L]) {
      pf_exl3_gemm(g, st, lb.gdpQExl, pf.x.address, pf.qkv.address, dTot, 0u, T);
      pf_exl3_gemm(g, st, lb.gdpKExl, pf.x.address, pf.qkv.address, dTot, dQ, T);
      pf_exl3_gemm(g, st, lb.gdpVExl, pf.x.address, pf.qkv.address, dTot, dQ + dK, T);
      pf_exl3_gemm(g, st, lb.gdpOGateExl, pf.x.address, pf.zIn.address, dO, 0u, T);
      F16GemmPush dcp{pf.x.address, lb.gdpDecay.address, pf.aIn.address, T, H, c.gdpHeads, c.gdpHeads};
      g.dispatch(st.pF16Gemm, dcp, (c.gdpHeads + 31u) / 32u, (T + 63u) / 64u, 1u);
      F16GemmPush btp{pf.x.address, lb.gdpBeta.address, pf.bIn.address, T, H, c.gdpHeads * c.gdpHouseholder, c.gdpHeads * c.gdpHouseholder};
      g.dispatch(st.pF16Gemm, btp, (c.gdpHeads * c.gdpHouseholder + 31u) / 32u, (T + 63u) / 64u, 1u);
      g.barrier();
      if (prof) { g.submit_wait(); tGdp += ms(t0, now()); t0 = now(); g.begin(); }
      GdpConvPush cp{pf.qkv.address, lb.gdpConvW.address, lb.gdpConvState.address, pf.qkvC.address,
                     T, dTot, c.gdpConvKernel, 0u, 0ull, 0u, 0u};
      if (c.gdpConvKernel == 4u && (dTot % 4u) == 0u && T >= 128u) {
        g.dispatch(st.pGdpConv, cp, (dTot / 4u + 255u) / 256u, (T + 63u) / 64u, 1u);
        g.barrier();
        g.dispatch(st.pGdpConvSt, cp, (dTot + 255u) / 256u, 1u, 1u);
      } else {
        g.dispatch(st.pGdpConv, cp, (dTot + 255u) / 256u, 1u, 1u);
      }
      g.barrier();
      GdpRecPush recp{pf.qkvC.address, pf.aIn.address, pf.bIn.address, lb.gdpALog.address,
                      lb.gdpDtBias.address, lb.gdpRecState.address, pf.gdpO.address,
                      T, c.gdpHeads, c.gdpQkDim, c.gdpVDim, c.gdpHouseholder, dTot, 0.0f, 0u,
                      0ull, 0u, 0u};
      if (c.gdpQkDim == 128u && c.gdpVDim == 64u && c.gdpHouseholder == 3u)
        g.dispatch(st.pGdpRecWy, recp, c.gdpHeads, 1u, 1u);
      else
        g.dispatch(st.pGdpRec, recp, c.gdpHeads, c.gdpVDim, 1u);
      g.barrier();
      GdpGnPush gp{pf.gdpO.address, pf.zIn.address, lb.gdpONorm.address, pf.gdpO.address,
                   c.gdpHeads, c.gdpVDim, c.eps, 0u};
      g.dispatch(st.pGdpGn, gp, T, c.gdpHeads, 1u);
      g.barrier();
      if (prof) { g.submit_wait(); tGdpRec += ms(t0, now()); t0 = now(); g.begin(); }
      pf_exl3_gemm(g, st, lb.gdpOExl, pf.gdpO.address, pf.u.address, H, 0u, T);
      if (prof) { g.submit_wait(); tGdp += ms(t0, now()); t0 = now(); g.begin(); }
    } else {
      pf_exl3_gemm(g, st, lb.dsaQExl, pf.x.address, pf.dsaQ.address, dsaQ, 0u, T);
      pf_exl3_gemm(g, st, lb.dsaKExl, pf.x.address, pf.dsaK.address, dsaKv, 0u, T);
      pf_exl3_gemm(g, st, lb.dsaVExl, pf.x.address, pf.dsaV.address, dsaKv, 0u, T);
      // Indexer K, Q, W in parallel via FP16 WMMA
      F16GemmPush ikp{pf.x.address, lb.dsaIdxWk.address, pf.dsaIdxK.address, T, H, c.dsaDim, c.dsaDim};
      g.dispatch(st.pF16Gemm, ikp, (c.dsaDim + 31u) / 32u, (T + 63u) / 64u, 1u);
      DsaLnPush qnp{pf.x.address, lb.dsaIdxQNormW.address, lb.dsaIdxQNormB.address, pf.dsaIdxX.address, H, c.dsaEps};
      g.dispatch(st.pDsaLn, qnp, T, 1u, 1u);
      F16GemmPush iwp{pf.x.address, lb.dsaIdxWp.address, pf.dsaIdxW.address, T, H, c.dsaHeads, c.dsaHeads};
      g.dispatch(st.pF16Gemm, iwp, (c.dsaHeads + 31u) / 32u, (T + 63u) / 64u, 1u);
      g.barrier();
      DsaLnPush knp{pf.dsaIdxK.address, lb.dsaIdxKNormW.address, lb.dsaIdxKNormB.address, pf.dsaIdxK.address, c.dsaDim, c.dsaEps};
      g.dispatch(st.pDsaLn, knp, T, 1u, 1u);
      F16GemmPush iqp{pf.dsaIdxX.address, lb.dsaIdxWq.address, pf.dsaIdxQ.address, T, H, c.dsaHeads * c.dsaDim, c.dsaHeads * c.dsaDim};
      g.dispatch(st.pF16Gemm, iqp, (c.dsaHeads * c.dsaDim + 31u) / 32u, (T + 63u) / 64u, 1u);
      g.barrier();
      DsaKvWrQ4Push kwp{pf.dsaK.address, pf.dsaV.address, pf.dsaIdxK.address,
                        lb.dsaKCache.address, lb.dsaVCache.address, lb.dsaIdxKCache.address,
                        pos, c.headDim, c.dsaDim, 0u};
      g.dispatch(st.pDsaKvWrQ4B, kwp, T, 1u, 1u);
      g.barrier();
      const uint32_t sub = NcState::PrefillBuf::DSA_SUB;
      const float wScale = 1.0f / std::sqrt(float(c.dsaHeads * c.dsaDim));
      const float aScale = 1.0f / std::sqrt(float(c.headDim));
      for (uint32_t ts = 0; ts < T; ts += sub) {
        const uint32_t nt = std::min(sub, T - ts);
        const uint32_t tp0 = pos + ts;
        const uint32_t kvLen = tp0 + nt;
        const uint32_t useSparse = (kvLen > c.dsaTopK) ? 1u : 0u;
        if (useSparse) {
          if (prof) { g.submit_wait(); tDsaLin += ms(t0, now()); t0 = now(); g.begin(); }
          DsaScoreBPush sp{pf.dsaIdxQ.address + uint64_t(ts) * c.dsaHeads * c.dsaDim * 4ull,
                           lb.dsaIdxKCache.address,
                           pf.dsaIdxW.address + uint64_t(ts) * c.dsaHeads * 4ull,
                           pf.dsaScores.address, tp0, nt, kvLen, c.dsaHeads, c.dsaDim, kvLen, wScale, 0u};
          if (st.kvQ4 && c.dsaHeads == 4u && c.dsaDim == 128u)
            g.dispatch(st.pDsaScoreWmma, sp, (kvLen + 63u) / 64u, (nt + 15u) / 16u, 1u);
          else
            g.dispatch(st.pDsaScoreB, sp, (kvLen + 3u) / 4u, (nt + 7u) / 8u, 1u);
          g.barrier();
          if (prof) { g.submit_wait(); tDsaSc += ms(t0, now()); t0 = now(); g.begin(); }
          DsaTopkPush tkp{pf.dsaScores.address, pf.dsaSel.address, tp0, c.dsaTopK, kvLen, 0u};
          g.dispatch(st.pDsaTopk, tkp, nt, 1u, 1u);
          g.barrier();
          if (sortSelIdx) {
            DsaSortIdxPush sip{pf.dsaSel.address, c.dsaTopK, 0u};
            g.dispatch(st.pDsaSortIdx, sip, nt, 1u, 1u);
            g.barrier();
          }
          if (prof) { g.submit_wait(); tDsaTk += ms(t0, now()); t0 = now(); g.begin(); }
        }
        DsaAttnPush ap{pf.dsaQ.address + uint64_t(ts) * dsaQ * 4ull,
                       lb.dsaKCache.address, lb.dsaVCache.address, pf.dsaSel.address,
                       pf.dsaO.address + uint64_t(ts) * dsaQ * 4ull,
                       c.heads, c.headDim, tp0, c.dsaTopK, useSparse, aScale, 0u};
        if (st.kvQ4 && c.headDim == 256u && c.heads <= 16u)
          g.dispatch(st.pDsaAttnMqa, ap, nt, 1u, 1u);
        else
          g.dispatch(st.pDsaAttn, ap, nt, c.heads, 1u);
        g.barrier();
        if (prof) { g.submit_wait(); tDsaAt += ms(t0, now()); t0 = now(); g.begin(); }
      }
      pf_exl3_gemm(g, st, lb.dsaOExl, pf.dsaO.address, pf.u.address, H, 0u, T);
      if (prof) { g.submit_wait(); tDsa += ms(t0, now()); t0 = now(); g.begin(); }
    }

    WrWritePush wp{pf.str.address, pf.u.address, lb.attnWrWrite.address, lb.attnWrRet.address,
                   pf.strMid.address, T, S, H, c.wideMaxForget};
    g.dispatch(st.pWrWrite, wp, (T * S * H + 255u) / 256u, 1u, 1u);
    g.barrier();
    if (!c.isDenseFfn[L] && !c.isMoe[L]) {
      g.copy(pf.strMid, 0, pf.str, 0, uint64_t(T) * S * H * 4ull);
      g.submit_wait();
      continue;
    }

    WrReadPush frp{pf.strMid.address, lb.ffnWrRead.address, lb.ffnNorm.address, pf.x.address, H, S, 1u, c.eps};
    g.dispatch(st.pWrRead, frp, T, 1u, 1u);
    g.barrier();
    if (prof) { g.submit_wait(); tWr += ms(t0, now()); t0 = now(); g.begin(); }

    if (c.isDenseFfn[L]) {
      pf_exl3_gemm(g, st, lb.denseW1, pf.x.address, pf.denseH.address, lb.denseW1.N, 0u, T);
      pf_exl3_relu2_gemm(g, st, lb.denseW2, pf.denseH.address, pf.u.address, H, 0u, T, c.relu2Clamp);
      if (prof) { g.submit_wait(); tDense += ms(t0, now()); t0 = now(); g.begin(); }
    } else {
      // Shared FFN + Shortcut pre-read + Router + MoE down
      pf_exl3_gemm(g, st, lb.sharedW1, pf.x.address, pf.denseH.address, lb.sharedW1.N, 0u, T);
      pf_exl3_relu2_gemm(g, st, lb.sharedW2, pf.denseH.address, pf.uSh.address, H, 0u, T, c.relu2Clamp);
      pf_exl3_gemm(g, st, lb.moeDown, pf.xSc.address, pf.moeLatIn.address, c.expertLatent, 0u, T);
      F16GemmPush rlg{pf.xSc.address, lb.moeGate.address, pf.moeLogits.address, T, H, c.experts, c.experts};
      g.dispatch(st.pF16Gemm, rlg, (c.experts + 31u) / 32u, (T + 63u) / 64u, 1u);
      g.barrier();
      RouterTopkPush rtp{pf.moeLogits.address, lb.moeBias.address, pf.moeIdx.address, pf.moeW.address,
                         c.experts, c.topK, biasInScore ? 1u : 0u, c.routeScale};
      g.dispatch(st.pRouterTk, rtp, T, 1u, 1u);
      const bool gpuBucket = env_flag("ENGINE_NC_GPU_BUCKET", true) &&
                             st.pMoeBucket.push != 0u &&
                             lb.moeExpOrder.buffer != VK_NULL_HANDLE &&
                             lb.moeExpBits.buffer != VK_NULL_HANDLE &&
                             pf.ctrl.buffer != VK_NULL_HANDLE && c.experts <= 512u;
      if (gpuBucket) {
        static const uint32_t w128T = [](){ const char *e = std::getenv("ENGINE_NC_W128_T"); return (e && *e) ? uint32_t(std::strtoul(e, nullptr, 10)) : 2048u; }();
        const bool useW128 = (T >= w128T);
        const bool useW64 = !useW128 && (T >= 1024u);
        const uint32_t tileM = useW128 ? 128u : (useW64 ? 64u : 32u);
        const uint32_t bitsList[3] = {2u, 25u, 3u};
        const uint32_t aStrW1 = rec_stride_b(c.expertLatent, false);
        const uint32_t aStrW2 = rec_stride_b(c.expertFf, false);
        g.barrier();
        MoeBucketPush bp{pf.moeIdx.address, lb.moeExpOrder.address, lb.moeExpBits.address,
                         pf.pairExp.address, pf.pairTok.address, pf.pairDst.address,
                         pf.tilesW1.address, pf.tilesW2.address, pf.ctrl.address,
                         T, c.topK, c.experts, tileM,
                         NcState::PrefillBuf::MAX_PAIRS, pf.nbMax, pf.tileCap, 0u};
        g.dispatch(st.pMoeBucket, bp, 1u, 1u, 1u);
        g.submit_wait();
        if (prof) { tRouter += ms(t0, now()); t0 = now(); }
        const uint32_t *ctrlHost = static_cast<const uint32_t *>(pf.ctrl.map);
        const uint32_t nBatches = std::min<uint32_t>(ctrlHost[0], pf.nbMax);
        const uint32_t ctrlHdr = 1u + pf.nbMax;
        if (prof) { tMoeHost += ms(t0, now()); t0 = now(); }
        g.begin();
        for (uint32_t b = 0; b < nBatches; ++b) {
          const uint32_t nPairs = ctrlHost[1u + b];
          if (nPairs == 0u) continue;
          const uint32_t segCnt[3] = {ctrlHost[ctrlHdr + b * 3u + 0u],
                                      ctrlHost[ctrlHdr + b * 3u + 1u],
                                      ctrlHost[ctrlHdr + b * 3u + 2u]};
          const uint32_t segStart[3] = {0u, segCnt[0], segCnt[0] + segCnt[1]};
          const uint64_t pairOff = uint64_t(b) * NcState::PrefillBuf::MAX_PAIRS;
          const uint64_t tileOff = uint64_t(b) * pf.tileCap;
          MoeIndQuantGPush q1p{pf.moeLatIn.address, lb.moeDescW1.address,
                               pf.pairExp.address + pairOff * 4ull,
                               pf.pairTok.address + pairOff * 4ull,
                               pf.moeARec.address, c.expertLatent, c.expertLatent, aStrW1,
                               c.relu2Clamp};
          g.dispatch(st.pMoeIndQ0G, q1p, nPairs, 1u, 1u);
          g.barrier();
          if (prof) { g.submit_wait(); tMoeQ1 += ms(t0, now()); t0 = now(); g.begin(); }
          for (uint32_t k = 0; k < 3; ++k) {
            if (!segCnt[k]) continue;
            MoeWmmaPush m1p{lb.moeDescW1.address,
                            pf.tilesW1.address + (tileOff + segStart[k]) * uint64_t(sizeof(NcMoeTile)),
                            pf.moeARec.address, pf.moeExpH.address, 0ull,
                            c.expertLatent, c.expertFf, aStrW1, c.expertFf, 0u, 0u};
            g.dispatch((useW128 ? st.pMoeWmma128F16 : (useW64 ? st.pMoeWmma64F16 : st.pMoeWmmaF16))
                           .at(bitsList[k]),
                       m1p, c.expertFf / 128u, segCnt[k], 1u);
          }
          g.barrier();
          if (prof) { g.submit_wait(); tMoeW1 += ms(t0, now()); t0 = now(); g.begin(); }
          MoeIndQuantGPush q2p{pf.moeExpH.address, lb.moeDescW2.address,
                               pf.pairExp.address + pairOff * 4ull, 0ull,
                               pf.moeARec.address, c.expertFf, c.expertFf, aStrW2, c.relu2Clamp};
          g.dispatch(st.pMoeIndQ1G, q2p, nPairs, 1u, 1u);
          g.barrier();
          if (prof) { g.submit_wait(); tMoeQ2 += ms(t0, now()); t0 = now(); g.begin(); }
          for (uint32_t k = 0; k < 3; ++k) {
            if (!segCnt[k]) continue;
            MoeWmmaPush m2p{lb.moeDescW2.address,
                            pf.tilesW2.address + (tileOff + segStart[k]) * uint64_t(sizeof(NcMoeTile)),
                            pf.moeARec.address, pf.moeSlotOut.address,
                            pf.pairDst.address + pairOff * 4ull,
                            c.expertFf, c.expertLatent, aStrW2, c.expertLatent, 0u, 0u};
            g.dispatch((useW128 ? st.pMoeWmma128F16 : (useW64 ? st.pMoeWmma64F16 : st.pMoeWmmaF16))
                           .at(bitsList[k]),
                       m2p, c.expertLatent / 128u, segCnt[k], 1u);
          }
          if (prof) {
            g.submit_wait();
            tMoeW2 += ms(t0, now()); t0 = now();
            g.begin();
          } else if (b + 1u < nBatches) {
            g.barrier();
          }
        }
        g.submit_wait();
        if (prof) { tMoeGrp += ms(t0, now()); t0 = now(); }
      } else {
        g.submit_wait();
        if (prof) { tRouter += ms(t0, now()); t0 = now(); }

        g.download(pf.moeIdx, 0, moeIdxHost.data(), moeIdxHost.size() * 4ull);
        if (lb.expertTrellisW1.size() == c.experts && lb.expOrderSorted.empty()) {
          lb.expOrderSorted.resize(c.experts);
          for (uint32_t e = 0; e < c.experts; ++e) lb.expOrderSorted[e] = e;
          std::stable_sort(lb.expOrderSorted.begin(), lb.expOrderSorted.end(),
                           [&](uint32_t a, uint32_t b) {
                             return lb.expertTrellisW1[a] < lb.expertTrellisW1[b];
                           });
        } else if (lb.expOrderSorted.size() != c.experts) {
          lb.expOrderSorted.resize(c.experts);
          for (uint32_t e = 0; e < c.experts; ++e) lb.expOrderSorted[e] = e;
        }
        for (auto &bk : buckets) bk.clear();
        for (uint32_t t = 0; t < T; ++t)
          for (uint32_t k = 0; k < c.topK; ++k)
            buckets[moeIdxHost[size_t(t) * c.topK + k]].push_back(t * c.topK + k);

        const uint32_t aStrW1 = rec_stride_b(c.expertLatent, false);
        const uint32_t aStrW2 = rec_stride_b(c.expertFf, false);
        uint32_t ei = 0;
        while (ei < c.experts) {
          pExp.clear(); pTok.clear(); pDst.clear(); tW1.clear(); tW2.clear();
          spans.clear();
          while (ei < c.experts && pExp.size() + buckets[lb.expOrderSorted[ei]].size() <= NcState::PrefillBuf::MAX_PAIRS) {
            uint32_t e = lb.expOrderSorted[ei];
            if (!buckets[e].empty()) {
              uint32_t start = uint32_t(pExp.size());
              for (uint32_t tk : buckets[e]) {
                pExp.push_back(e);
                pTok.push_back(tk / c.topK);
                pDst.push_back(tk);
              }
              spans.push_back({e, start, uint32_t(buckets[e].size()), lb.expertBitsW1[e], lb.expertBitsW2[e]});
            }
            ++ei;
          }
          if (spans.empty()) continue;
          const uint32_t nPairs = uint32_t(pExp.size());
          g.upload(pf.pairExp, 0, pExp.data(), size_t(nPairs) * 4ull);
          g.upload(pf.pairTok, 0, pTok.data(), size_t(nPairs) * 4ull);
          g.upload(pf.pairDst, 0, pDst.data(), size_t(nPairs) * 4ull);

          uint32_t off1[3] = {0, 0, 0}, cnt1[3] = {0, 0, 0};
          uint32_t off2[3] = {0, 0, 0}, cnt2[3] = {0, 0, 0};
          auto bSlot = [](uint32_t b) { return (b == 2u) ? 0u : ((b == 25u) ? 1u : 2u); };
          const uint32_t bitsList[3] = {2u, 25u, 3u};

          for (int i = 0; i < 3; ++i) { tw1B[i].clear(); tw2B[i].clear(); }
          const bool useW128 = (T >= 4096u);
          const bool useW64 = !useW128 && (T >= 1024u);
          const uint32_t tileM = useW128 ? 128u : (useW64 ? 64u : 32u);
          for (const auto &sp : spans) {
            uint32_t s1 = bSlot(sp.b1), s2 = bSlot(sp.b2);
            for (uint32_t m = 0; m < sp.count; m += tileM) {
              uint32_t cnt = std::min(tileM, sp.count - m);
              tw1B[s1].push_back({sp.exp, sp.start + m, cnt, 0u});
              tw2B[s2].push_back({sp.exp, sp.start + m, cnt, 0u});
            }
          }
          for (uint32_t i = 0; i < 3; ++i) {
            off1[i] = uint32_t(tW1.size()); cnt1[i] = uint32_t(tw1B[i].size());
            tW1.insert(tW1.end(), tw1B[i].begin(), tw1B[i].end());
            off2[i] = uint32_t(tW2.size()); cnt2[i] = uint32_t(tw2B[i].size());
            tW2.insert(tW2.end(), tw2B[i].begin(), tw2B[i].end());
          }
          g.upload(pf.tilesW1, 0, tW1.data(), tW1.size() * sizeof(NcMoeTile));
          g.upload(pf.tilesW2, 0, tW2.data(), tW2.size() * sizeof(NcMoeTile));

          auto tm0 = now();
          if (prof) { tMoeHost += ms(t0, tm0); t0 = tm0; }
          g.begin();
          MoeIndQuantGPush q1p{pf.moeLatIn.address, lb.moeDescW1.address, pf.pairExp.address, pf.pairTok.address,
                               pf.moeARec.address, c.expertLatent, c.expertLatent, aStrW1, c.relu2Clamp};
          g.dispatch(st.pMoeIndQ0G, q1p, nPairs, 1u, 1u);
          g.barrier();
          if (prof) { g.submit_wait(); tMoeQ1 += ms(t0, now()); t0 = now(); g.begin(); }
          for (uint32_t i = 0; i < 3; ++i) {
            if (!cnt1[i]) continue;
            MoeWmmaPush m1p{lb.moeDescW1.address, pf.tilesW1.address, pf.moeARec.address, pf.moeExpH.address, 0ull,
                            c.expertLatent, c.expertFf, aStrW1, c.expertFf, off1[i], 0u};
            g.dispatch((useW128 ? st.pMoeWmma128F16 : (useW64 ? st.pMoeWmma64F16 : st.pMoeWmmaF16)).at(bitsList[i]), m1p, c.expertFf / 128u, cnt1[i], 1u);
          }
          g.barrier();
          if (prof) { g.submit_wait(); tMoeW1 += ms(t0, now()); t0 = now(); g.begin(); }
          MoeIndQuantGPush q2p{pf.moeExpH.address, lb.moeDescW2.address, pf.pairExp.address, 0ull,
                               pf.moeARec.address, c.expertFf, c.expertFf, aStrW2, c.relu2Clamp};
          g.dispatch(st.pMoeIndQ1G, q2p, nPairs, 1u, 1u);
          g.barrier();
          if (prof) { g.submit_wait(); tMoeQ2 += ms(t0, now()); t0 = now(); g.begin(); }
          for (uint32_t i = 0; i < 3; ++i) {
            if (!cnt2[i]) continue;
            MoeWmmaPush m2p{lb.moeDescW2.address, pf.tilesW2.address, pf.moeARec.address, pf.moeSlotOut.address,
                            pf.pairDst.address, c.expertFf, c.expertLatent, aStrW2, c.expertLatent, off2[i], 0u};
            g.dispatch((useW128 ? st.pMoeWmma128F16 : (useW64 ? st.pMoeWmma64F16 : st.pMoeWmmaF16)).at(bitsList[i]), m2p, c.expertLatent / 128u, cnt2[i], 1u);
          }
          g.submit_wait();
          if (prof) { tMoeSc += ms(t0, now()); t0 = now(); }
        }
        if (prof) { tMoeGrp += ms(t0, now()); t0 = now(); }
      }

      g.begin();
      MoeAccumPush acp{pf.moeSlotOut.address, pf.moeW.address, lb.moeLatNorm.address,
                       pf.moeLatOut.address, c.expertLatent, c.topK, 1u, c.eps};
      g.dispatch(st.pMoeAccumF16, acp, T, 1u, 1u);
      g.barrier();
      pf_exl3_gemm(g, st, lb.moeUp, pf.moeLatOut.address, pf.x.address, H, 0u, T);
      VecAddPush va{pf.x.address, pf.uSh.address, pf.u.address, T * H, 0u};
      g.dispatch(st.pVecAdd, va, (T * H + 255u) / 256u, 1u, 1u);
      g.barrier();
      if (prof) { g.submit_wait(); tMoeUp += ms(t0, now()); t0 = now(); g.begin(); }
    }

    WrWritePush fwp{pf.strMid.address, pf.u.address, lb.ffnWrWrite.address, lb.ffnWrRet.address,
                    pf.str.address, T, S, H, c.wideMaxForget};
    g.dispatch(st.pWrWrite, fwp, (T * S * H + 255u) / 256u, 1u, 1u);
    g.submit_wait();
    if (prof) { tWr += ms(t0, now()); }
  }

  g.begin();
  WrReadPush outRp{pf.str.address, st.wrReadout.address, st.finalNorm.address, pf.x.address, H, S, 1u, c.eps};
  g.dispatch(st.pWrRead, outRp, T, 1u, 1u);
  g.barrier();
  if (st.mtp.loaded) {
    g.copy(pf.x, uint64_t(T - 1u) * H * 4ull, st.mtp.lastHid, 0, uint64_t(H) * 4ull);
  }
  if (lastLogitsOut) {
    rec_exl3_gemv(g, st, st.lmHead, pf.x.address + uint64_t(T - 1u) * H * 4ull, st.logits.address, 0u, true);
  }
  g.submit_wait();
  if (lastLogitsOut) {
    lastLogitsOut->resize(c.vocab);
    g.download(st.logits, 0, lastLogitsOut->data(), uint64_t(c.vocab) * 4ull);
  }
  if (prof) {
    double tot = tWr + tGdp + tGdpRec + tDsa + tDense + tRouter + tMoeGrp + tMoeUp;
    std::fprintf(stderr,
      "nc-pf-prof T=%u pos=%u total=%.1fms (%.1f tok/s) | wr=%.1f gdp_lin=%.1f gdp_rec=%.1f dsa=%.1f dense=%.1f router=%.1f moe_grp=%.1f moe_up=%.1f\n",
      T, pos, tot, tot > 0 ? double(T) * 1000.0 / tot : 0.0,
      tWr, tGdp, tGdpRec, tDsa, tDense, tRouter, tMoeGrp, tMoeUp);
    std::fprintf(stderr,
      "  sub: dsa=[lin=%.1f sc=%.1f tk=%.1f at=%.1f] moe=[host=%.1f q1=%.1f w1=%.1f q2=%.1f w2=%.1f sc=%.1f]\n",
      tDsaLin, tDsaSc, tDsaTk, tDsaAt, tMoeHost, tMoeQ1, tMoeW1, tMoeQ2, tMoeW2, tMoeSc);
  }
  pos += T;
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
  st.idxQ8 = st.kvQ4 && env_flag("ENGINE_NC_IDX_Q8", true);
  st.mqaDecode = st.kvQ4 && env_flag("ENGINE_NC_MQA_DECODE", false);
  st.headProxy = env_flag("ENGINE_HEAD_PROXY", false);
  st.bodyRes = env_flag("ENGINE_EXL3_RES", true);
  const uint32_t resBody = st.bodyRes ? 1u : 0u;
  const uint32_t idxQ8Spec = st.idxQ8 ? 1u : 0u;
  const uint32_t idxFmt = st.idxQ8 ? 2u : (st.kvQ4 ? 1u : 0u);

  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };

  st.pWrRead = mk("nc_wr_read_norm", sizeof(WrReadPush), {0u});
  st.pRmsSingle = mk("nc_wr_read_norm", sizeof(WrReadPush), {1u});
  st.pWrWrite = mk("nc_wr_write", sizeof(WrWritePush));
  st.pRelu2 = mk("nc_clamped_relu2", sizeof(Relu2Push));
  st.pGdpConv = mk("nc_gdp_conv", sizeof(GdpConvPush));
  st.pGdpConvSt = mk("nc_gdp_conv_st", sizeof(GdpConvPush));
  st.pGdpRec = mk("nc_gdp_rec", sizeof(GdpRecPush));
  st.pGdpGn = mk("nc_gdp_gate_norm", sizeof(GdpGnPush));
  st.pDsaLn = mk("nc_dsa_layernorm", sizeof(DsaLnPush));
  st.pDsaKvWrQ4 = mk("nc_dsa_kv_write_q4", sizeof(DsaKvWrQ4Push), {idxQ8Spec});
  st.pDsaScore = mk("nc_dsa_score", sizeof(DsaScorePush), {idxFmt});
  st.pDsaTopk = mk("nc_dsa_topk", sizeof(DsaTopkPush));
  st.pDsaSortIdx = mk("nc_dsa_sort_idx", sizeof(DsaSortIdxPush));
  st.pDsaAttn = mk(st.kvQ4 ? "nc_dsa_attn_q4" : "nc_dsa_attn", sizeof(DsaAttnPush));
  st.pMoeRouter = mk("nc_moe_router", sizeof(MoeRouterPush), {0u, 1u});
  st.pMoeRouterMtp = mk("nc_moe_router", sizeof(MoeRouterPush), {1u, 1u});
  st.pRouterLg = mk("nc_moe_router_logits_w", sizeof(RouterLogitsPush), {0u});
  st.pRouterLgMtp = mk("nc_moe_router_logits_w", sizeof(RouterLogitsPush), {1u});
  st.pRouterTk = mk("nc_moe_router_topk", sizeof(RouterTopkPush), {1u});
  st.pMoeAccum = mk("nc_moe_accum", sizeof(MoeAccumPush));
  st.pMoeIndQ0 = mk("nc_moe_ind_quant", sizeof(MoeIndQuantPush), {0u, resBody});
  st.pMoeIndQ1 = mk("nc_moe_ind_quant", sizeof(MoeIndQuantPush), {1u, resBody});
  for (uint32_t b : {2u, 25u, 3u}) {
    st.pMoeIndG[b] = mk("nc_moe_ind_gemv", sizeof(MoeIndGemvPush), {b, resBody, 0u, 1u, 1u});
    st.pMoeIndGW[b] = mk("nc_moe_ind_gemv_w16", sizeof(MoeIndGemvPush), {b, resBody, 0u, 1u, 1u});
    st.pMoeIndGSplit[b] = mk("nc_moe_ind_gemv", sizeof(MoeIndGemvPush), {b, resBody, 0u, 1u, 4u});
  }
  st.pMoeIndReduce = mk("nc_moe_ind_reduce_h128", sizeof(MoeIndReducePush), {4u, resBody, 0u});
  st.pGdpQuant4 = mk("nc_gdp_quant4", sizeof(GdpQuant4Push), {resBody});
  for (uint32_t sk : {2u, 4u}) {
    st.pGemvReduce[sk] = mk("nc_gemv_reduce_h128", sizeof(GemvReducePush), {sk, resBody, 0u, 0u});
    st.pGemvReduceB[sk] = mk("nc_gemv_reduce_h128", sizeof(GemvReducePush), {sk, resBody, 0u, 1u});
  }
  const bool splitkNw2 = env_flag("ENGINE_NC_SPLITK_NW2", false);
  for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
    uint32_t nW = (splitkNw2 && (b == 5u || b == 6u)) ? 2u : 1u;
    for (uint32_t sk : {2u, 4u}) {
      st.pGemvSplit[(uint64_t(b) << 8) | sk] = mk("exl3_gemv", sizeof(NcExl3GemvPush), {b, resBody, 0u, nW, sk});
      st.pGemvBSplit[(uint64_t(b) << 8) | sk] = mk("glimmer_exl3_gemv_b", sizeof(Exl3GemvBPush), {b, NcState::BMAX, 0u, resBody, sk});
      st.pGemvBSplit2[(uint64_t(b) << 8) | sk] = mk("glimmer_exl3_gemv_b", sizeof(Exl3GemvBPush), {b, 2u, 0u, resBody, sk});
    }
  }
  st.pF16Mv = mk("nc_f16_matvec", sizeof(MatvecPush));
  st.pBf16Mv = mk("nc_bf16_matvec", sizeof(MatvecPush));
  st.pVecAdd = mk("nc_vec_add", sizeof(VecAddPush));
  st.pQuantBody = mk("glimmer_exl3_quant", sizeof(NcQuantPush), {0u, 0u, resBody});
  st.pQuantHead = mk("glimmer_exl3_quant", sizeof(NcQuantPush), {0u, 0u, 1u});
  st.pQuantRelu2 = mk("nc_exl3_quant_relu2", sizeof(QuantRelu2Push), {resBody});
  for (uint32_t k : {1536u, 3072u, 4096u, 12288u})
    st.pSqQuant[k] = mk("quant", sizeof(SqQuantPush), {k / 16u, 0u, 0u});
  st.pSqGemv = mk("gemv_sq", sizeof(SqGemvPush), {4u, 32u, 0u});
  st.pSqGemvB = mk("gemv_sq_b", sizeof(SqGemvBPush), {4u, 32u, NcState::BMAX});
  for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
    st.pGemvB[b] = mk("glimmer_exl3_gemv_b", sizeof(Exl3GemvBPush), {b, NcState::BMAX, 0u, resBody});
    st.pGemvBHead[b] = mk("glimmer_exl3_gemv_b", sizeof(Exl3GemvBPush), {b, NcState::BMAX, 0u, 1u});
  }
  for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
    st.pGemvB4[b] = mk("glimmer_exl3_gemv_b16", sizeof(Exl3GemvBPush), {b, 4u, 0u, resBody, 1u, 2u});
    st.pGemvB4Head[b] = mk("glimmer_exl3_gemv_b16", sizeof(Exl3GemvBPush), {b, 4u, 0u, 1u, 1u, 2u});
  }
  for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
    st.pGemvB2[b] = mk("glimmer_exl3_gemv_b16", sizeof(Exl3GemvBPush), {b, 2u, 0u, resBody, 1u, 2u});
    st.pGemvB2Head[b] = mk("glimmer_exl3_gemv_b16", sizeof(Exl3GemvBPush), {b, 2u, 0u, 1u, 1u, 2u});
  }
  st.pQuantPf0 = mk("glimmer_exl3_quant", sizeof(NcQuantPush), {0u, 0u, 0u});
  st.pQuantPfRelu2 = mk("nc_exl3_quant_relu2", sizeof(QuantRelu2Push), {0u});
  st.pWrReadDual = mk("nc_wr_read_dual", sizeof(WrReadDualPush));
  st.pEmbRep = mk("nc_emb_replicate", sizeof(EmbRepPush));
  st.pF16Gemm = mk("nc_f16_gemm", sizeof(F16GemmPush));
  st.pDsaKvWrQ4B = mk("nc_dsa_kv_write_q4_b", sizeof(DsaKvWrQ4Push), {idxQ8Spec});
  st.pDsaScoreB = mk("nc_dsa_score_b", sizeof(DsaScoreBPush), {idxFmt});
  st.pDsaScoreWmma = mk("nc_dsa_score_wmma", sizeof(DsaScoreBPush), {idxQ8Spec});
  st.pGdpRecWy = mk("nc_gdp_rec_wy", sizeof(GdpRecPush));
  st.pDsaAttnMqa = mk("nc_dsa_attn_q4_mqa_wmma", sizeof(DsaAttnPush));
  st.pMoeIndQ0G = mk("nc_moe_ind_quant_g", sizeof(MoeIndQuantGPush), {0u, 0u});
  st.pMoeIndQ1G = mk("nc_moe_ind_quant_g", sizeof(MoeIndQuantGPush), {1u, 1u});
  st.pMoeScatter = mk("nc_moe_scatter_slot", sizeof(MoeScatterPush));
  st.pMoeScatterF16 = mk("nc_moe_scatter_f16", sizeof(MoeScatterPush));
  st.pMoeBucket = mk("nc_moe_bucket", sizeof(MoeBucketPush));
  st.pMoeAccumF16 = mk("nc_moe_accum_f16", sizeof(MoeAccumPush));
  for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u})
    st.pGemm256[b] = mk("glimmer_exl3_gemm256", sizeof(Gemm256Push), {b, 0u});
  for (uint32_t b : {2u, 25u, 3u}) {
    st.pMoeWmma[b] = mk("nc_moe_wmma32", sizeof(MoeWmmaPush), {b, 0u});
    st.pMoeWmmaF16[b] = mk("nc_moe_wmma32", sizeof(MoeWmmaPush), {b, 1u});
    st.pMoeWmma64[b] = mk("nc_moe_wmma64", sizeof(MoeWmmaPush), {b, 0u});
    st.pMoeWmma64F16[b] = mk("nc_moe_wmma64", sizeof(MoeWmmaPush), {b, 1u});
    st.pMoeWmma128[b] = mk("nc_moe_wmma128", sizeof(MoeWmmaPush), {b, 0u});
    st.pMoeWmma128F16[b] = mk("nc_moe_wmma128", sizeof(MoeWmmaPush), {b, 1u});
  }
  for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
    st.pGemvBody[b] = mk("exl3_gemv", sizeof(NcExl3GemvPush), {b, resBody, 0u, 1u});
    st.pGemvHead[b] = mk("exl3_gemv", sizeof(NcExl3GemvPush), {b, 1u, 0u, 1u});
    st.pGemvBodyW[b] = mk("exl3_gemv_w16", sizeof(NcExl3GemvPush), {b, resBody, 0u, 1u, 1u});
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
  if (opt_.numSlots < 1 || opt_.numSlots > Model::MaxMultiSlots)
    throw sq::Error("nemochonk unsupported numSlots " + std::to_string(opt_.numSlots));
  if (opt_.numSlots > 1) {
    if (opt_.capacity == 0 || (opt_.capacity % Model::KvPageSize) != 0 || (opt_.capacity % opt_.numSlots) != 0)
      throw sq::Error("nemochonk multi-slot capacity must be a non-zero multiple of numSlots and kv page size");
    st.slotCap = opt_.capacity / opt_.numSlots;
  } else {
    st.slotCap = opt_.capacity;
  }
  const uint32_t cap = st.slotCap;
  const uint64_t kvRowBytes = st.kvQ4 ? uint64_t((c.headDim >> 1u) + (c.headDim >> 5u) * 2u) : uint64_t(dsaKv) * 4ull;
  const uint64_t idxRowBytes = st.idxQ8 ? uint64_t(c.dsaDim + (c.dsaDim >> 5u) * 2u)
                                        : (st.kvQ4 ? uint64_t(c.dsaDim) * 2ull : uint64_t(c.dsaDim) * 4ull);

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
      lb.snapConvMid = gpu_.alloc(csBytes, "nc_gdp_scstm");
      lb.snapRecMid = gpu_.alloc(rsBytes, "nc_gdp_srstm");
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
      lb.expertTrellisW1.resize(erefs.size());
      for (size_t e = 0; e < erefs.size(); ++e) lb.expertTrellisW1[e] = d1[e].trellis;
      lb.expertBitsW1.resize(erefs.size());
      lb.expertBitsW2.resize(erefs.size());
      for (size_t e = 0; e < erefs.size(); ++e) {
        lb.expertBitsW1[e] = d1[e].bits;
        lb.expertBitsW2[e] = d2[e].bits;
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
      // GPU MoE bucketing sidecars (only when every expert uses supported {2,25,3}b
      // with identical W1/W2 widths; otherwise the host bucketing fallback runs).
      bool bucketOk = (erefs.size() == c.experts);
      for (size_t e = 0; e < erefs.size() && bucketOk; ++e) {
        const uint32_t b1 = lb.expertBitsW1[e], b2 = lb.expertBitsW2[e];
        if (b1 != b2 || !(b1 == 2u || b1 == 25u || b1 == 3u)) bucketOk = false;
      }
      if (bucketOk) {
        lb.expOrderSorted.resize(c.experts);
        for (uint32_t e = 0; e < c.experts; ++e) lb.expOrderSorted[e] = e;
        std::stable_sort(lb.expOrderSorted.begin(), lb.expOrderSorted.end(),
                         [&](uint32_t a, uint32_t b) {
                           return lb.expertTrellisW1[a] < lb.expertTrellisW1[b];
                         });
        std::vector<uint32_t> expBits(c.experts);
        for (uint32_t e = 0; e < c.experts; ++e) {
          const uint32_t bits = lb.expertBitsW1[e];
          expBits[e] = (bits == 2u) ? 0u : ((bits == 25u) ? 1u : 2u);
        }
        lb.moeExpOrder = gpu_.alloc(uint64_t(c.experts) * 4ull, "nc_expord");
        lb.moeExpBits = gpu_.alloc(uint64_t(c.experts) * 4ull, "nc_expbits");
        gpu_.upload(lb.moeExpOrder, 0, lb.expOrderSorted.data(), size_t(c.experts) * 4ull);
        gpu_.upload(lb.moeExpBits, 0, expBits.data(), size_t(c.experts) * 4ull);
      }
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
    if (opt_.mtpVocab > 0 && opt_.mtpVocab < c.vocab) {
      auto prop = mtp_proposal_order(ck_.mtp_proposal(), c.vocab);
      uint32_t target = std::min<uint32_t>(opt_.mtpVocab, uint32_t(c.vocab));
      if (prop.size() < target) {
        std::vector<uint8_t> seen(c.vocab, 0);
        for (uint32_t id : prop) if (id < c.vocab) seen[id] = 1;
        for (uint32_t id = 0; id < c.vocab && prop.size() < target; ++id)
          if (!seen[id]) prop.push_back(id);
      }
      target = std::min<uint32_t>(target, uint32_t(prop.size()));
      target = (target / 4u) * 4u;
      if (target > 0) {
        m.mtpVocabIds.assign(prop.begin(), prop.begin() + target);
        std::vector<uint8_t> sq4Core;
        std::vector<uint16_t> sq4Scale;
        auto t0 = std::chrono::steady_clock::now();
        ck_.decode_exl3_head_shortlist(m.mtpVocabIds, sq4Core, sq4Scale);
        m.mtpHeadCore = gpu_.alloc(sq4Core.size(), "nc_mtp_hc");
        m.mtpHeadScale = gpu_.alloc(sq4Scale.size() * 2, "nc_mtp_hs");
        gpu_.upload(m.mtpHeadCore, 0, sq4Core.data(), sq4Core.size());
        gpu_.upload(m.mtpHeadScale, 0, sq4Scale.data(), sq4Scale.size() * 2);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "nemochonk: MTP draft shortlist %zu rows SQ4 (%.1f MiB vs %.1f MB full, decoded in %.2f s)\n",
                     m.mtpVocabIds.size(), double(sq4Core.size()) / (1024.0 * 1024.0),
                     double(c.vocab) * H * 6.0 / 8.0 / 1e6, sec);
      }
    }
    m.loaded = true;
    mtpEnabled_ = true;
  }

  // Per-slot mutable buffers for slots 1..numSlots-1 (slot 0 uses the live buffers above).
  st.extraSlots.clear();
  if (opt_.numSlots > 1) st.extraSlots.resize(opt_.numSlots - 1u);
  for (uint32_t s = 1; s < opt_.numSlots; ++s) {
    auto &sb = st.extraSlots[s - 1u];
    sb.dsa.resize(c.layers);
    sb.gdp.resize(c.layers);
    for (uint32_t L = 0; L < c.layers; ++L) {
      auto &lb = st.layers[L];
      if (c.isDsa[L]) {
        sb.dsa[L].k = gpu_.alloc(lb.dsaKCache.size, "nc_slot_dsa_k");
        sb.dsa[L].v = gpu_.alloc(lb.dsaVCache.size, "nc_slot_dsa_v");
        sb.dsa[L].idxK = gpu_.alloc(lb.dsaIdxKCache.size, "nc_slot_dsa_ik");
      } else {
        auto &q = sb.gdp[L];
        q.conv = gpu_.alloc(lb.gdpConvState.size, "nc_slot_gdp_c");
        q.rec = gpu_.alloc(lb.gdpRecState.size, "nc_slot_gdp_r");
        q.snapConv = gpu_.alloc(lb.snapConv.size, "nc_slot_gdp_sc");
        q.snapRec = gpu_.alloc(lb.snapRec.size, "nc_slot_gdp_sr");
        q.snapConvMid = gpu_.alloc(lb.snapConvMid.size, "nc_slot_gdp_scm");
        q.snapRecMid = gpu_.alloc(lb.snapRecMid.size, "nc_slot_gdp_srm");
        gpu_.fill_zero(q.conv);
        gpu_.fill_zero(q.rec);
      }
    }
    if (st.mtp.loaded) {
      sb.mtpK = gpu_.alloc(st.mtp.kCache.size, "nc_slot_mtp_k");
      sb.mtpV = gpu_.alloc(st.mtp.vCache.size, "nc_slot_mtp_v");
      sb.mtpIdxK = gpu_.alloc(st.mtp.idxKCache.size, "nc_slot_mtp_ik");
      sb.mtpLastHid = gpu_.alloc(st.mtp.lastHid.size, "nc_slot_mtp_lh");
      gpu_.fill_zero(sb.mtpLastHid);
    }
  }
  if (opt_.numSlots > 1) {
    kvTotalPages_ = opt_.capacity / KvPageSize;
    kvFreePages_.resize(kvTotalPages_);
  }

  st.emb = gpu_.alloc_host(uint64_t(H) * 4ull, "nc_emb");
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
  st.moeLogits = gpu_.alloc(uint64_t(NcState::BMAX) * std::max(c.experts, 1u) * 4ull, "nc_moelg");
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
  st.gemvPartMaxN = uint32_t(std::max({H, maxFf, dTot, 1u}));
  st.gemvPart = gpu_.alloc(uint64_t(4u) * uint64_t(NcState::BMAX) * 4ull * 2ull * uint64_t(st.gemvPartMaxN) * 4ull, "nc_gvpart");
  st.moeGemvPart = gpu_.alloc(uint64_t(NcState::BMAX) * 4ull * 2ull * uint64_t(std::max(maxTopK, 1u) * maxLat) * 4ull, "nc_mgvpart");
  {
    const uint64_t B = NcState::BMAX;
    st.bEmb = gpu_.alloc(B * H * 4ull, "nc_b_emb");
    st.bStr = gpu_.alloc(B * S * H * 4ull, "nc_b_str");
    st.bStrPre = gpu_.alloc(B * S * H * 4ull, "nc_b_strp");
    st.bStrMid = gpu_.alloc(B * S * H * 4ull, "nc_b_strm");
    st.bX = gpu_.alloc(B * H * 4ull, "nc_b_x");
    st.bXSc = gpu_.alloc(B * H * 4ull, "nc_b_xsc");
    st.bU = gpu_.alloc(B * H * 4ull, "nc_b_u");
    st.bUSh = gpu_.alloc(B * H * 4ull, "nc_b_ush");
    st.bURt = gpu_.alloc(B * H * 4ull, "nc_b_urt");
    st.bQkv = gpu_.alloc(B * std::max(dTot, 1u) * 4ull, "nc_b_qkv");
    st.bQkvC = gpu_.alloc(B * std::max(dTot, 1u) * 4ull, "nc_b_qkvc");
    st.bAIn = gpu_.alloc(B * std::max(c.gdpHeads, 1u) * 4ull, "nc_b_ain");
    st.bBIn = gpu_.alloc(B * std::max(c.gdpHeads * c.gdpHouseholder, 1u) * 4ull, "nc_b_bin");
    st.bZIn = gpu_.alloc(B * std::max(dO, 1u) * 4ull, "nc_b_zin");
    st.bGdpO = gpu_.alloc(B * std::max(dO, 1u) * 4ull, "nc_b_gdpo");
    st.bDsaQ = gpu_.alloc(B * std::max(dsaQ, 1u) * 4ull, "nc_b_dsaq");
    st.bDsaK = gpu_.alloc(B * std::max(dsaKv, 1u) * 4ull, "nc_b_dsak");
    st.bDsaV = gpu_.alloc(B * std::max(dsaKv, 1u) * 4ull, "nc_b_dsav");
    st.bDsaO = gpu_.alloc(B * std::max(dsaQ, 1u) * 4ull, "nc_b_dsao");
    st.bDenseH = gpu_.alloc(B * maxFf * 4ull, "nc_b_dh");
    st.bMoeLatIn = gpu_.alloc(B * maxLat * 4ull, "nc_b_mli");
    st.bMoeLatOut = gpu_.alloc(B * maxLat * 4ull, "nc_b_mlo");
    st.bARec = gpu_.alloc(B * 4ull * st.aRecSlotStride, "nc_b_arec");
    st.bLogits = gpu_.alloc(B * c.vocab * 4ull, "nc_b_logits");
    st.bLastHidAll = gpu_.alloc(B * H * 4ull, "nc_b_lhid");
    st.bMoeIdx = gpu_.alloc(B * maxTopK * 4ull, "nc_b_moei");
    st.bMoeW = gpu_.alloc(B * maxTopK * 4ull, "nc_b_moew");
    st.bMoeARec = gpu_.alloc(B * maxTopK * rec_stride_b(std::max(maxFf, maxLat), st.bodyRes) + 64ull, "nc_b_moearec");
    st.bMoeExpH = gpu_.alloc(B * maxTopK * std::max(c.expertFf, 1u) * 4ull, "nc_b_moeeh");
    st.bMoeExpOut = gpu_.alloc(B * maxTopK * maxLat * 4ull, "nc_b_moeeo");
    st.bDsaIdxK = gpu_.alloc(B * std::max(c.dsaDim, 1u) * 4ull, "nc_b_dsaik");
    st.bDsaIdxX = gpu_.alloc(B * H * 4ull, "nc_b_dsaix");
    st.bDsaIdxQ = gpu_.alloc(B * std::max(c.dsaHeads * c.dsaDim, 1u) * 4ull, "nc_b_dsaiq");
    st.bDsaIdxW = gpu_.alloc(B * std::max(c.dsaHeads, 1u) * 4ull, "nc_b_dsaiw");
    st.bDsaScores = gpu_.alloc(B * cap * 4ull, "nc_b_dsasc");
    st.bDsaSel = gpu_.alloc(B * std::max(c.dsaTopK, 1u) * 4ull, "nc_b_dsasel");
  }

  if (st.headProxy && !st.lmHead.isSq4) {
    float delta = 6.0f;
    if (const char *dv = std::getenv("ENGINE_HEAD_PROXY_DELTA"); dv && *dv)
      delta = std::max(0.5f, std::strtof(dv, nullptr));
    uint32_t maxBlk = 128u;
    if (const char *mv = std::getenv("ENGINE_HEAD_PROXY_MAX_BLOCKS"); mv && *mv)
      maxBlk = std::max(1u, uint32_t(std::strtoul(mv, nullptr, 10)));
    st.lmHeadProxy.init(gpu_, spv, st.lmHead.trellis.address, st.lmHead.svh.address,
                        st.lmHead.K, st.lmHead.N, st.lmHead.bits, delta, maxBlk);
  }

  st.ready = true;
  g_ncStates[this] = std::move(stPtr);
  pos_ = 0;
  std::fprintf(stderr, "nemochonk: initialized %u layers (cap=%u/slot, slots=%u, total=%u, kv=%s, idx=%s, mqa_dec=%d, head_proxy=%d, body_res=%d, mtp=%d, gtt=%.2f GiB, embed=file-backed, zero-sync MoE)\n",
               c.layers, cap, opt_.numSlots, opt_.capacity, st.kvQ4 ? "q4_0" : "fp32",
               st.idxQ8 ? "q8_0" : (st.kvQ4 ? "fp16" : "fp32"), int(st.mqaDecode), int(st.lmHeadProxy.ready),
               int(st.bodyRes), int(st.mtp.loaded),
               double(gpu_.allocated()) / (1024.0 * 1024.0 * 1024.0));
}

namespace {
struct NcSnapDims {
  uint64_t convBytes = 0, recBytes = 0;
  uint64_t kvRowBytes = 0, idxRowBytes = 0;
  uint32_t gdpLayers = 0, dsaLayers = 0;
};
NcSnapDims nc_snap_dims(const sq::Checkpoint &ck, const NcState &st) {
  const auto &c = ck.config();
  NcSnapDims d;
  const uint32_t dQ = c.gdpHeads * c.gdpQkDim;
  const uint32_t dK = c.gdpHeads * c.gdpHouseholder * c.gdpQkDim;
  const uint32_t dV = c.gdpHeads * c.gdpHouseholder * c.gdpVDim;
  const uint64_t dTot = uint64_t(dQ + dK + dV);
  d.convBytes = dTot * (c.gdpConvKernel - 1u) * 4ull;
  d.recBytes = uint64_t(c.gdpHeads) * c.gdpVDim * c.gdpQkDim * 4ull;
  const uint64_t dsaKv = uint64_t(c.kvHeads) * c.headDim;
  d.kvRowBytes = st.kvQ4 ? uint64_t((c.headDim >> 1u) + (c.headDim >> 5u) * 2u) : dsaKv * 4ull;
  d.idxRowBytes = st.idxQ8 ? uint64_t(c.dsaDim + (c.dsaDim >> 5u) * 2u)
                           : (st.kvQ4 ? uint64_t(c.dsaDim) * 2ull : uint64_t(c.dsaDim) * 4ull);
  for (const auto &lb : st.layers) {
    if (lb.gdpRecState.buffer) ++d.gdpLayers;
    if (lb.dsaKCache.buffer) ++d.dsaLayers;
  }
  return d;
}
} // namespace

void Model::nemochonk_snapshot(uint32_t slot, bool saveKv) {
  NcState &st = nc_state(this);
  const auto &c = ck_.config();
  if (slot >= st.snaps.size()) st.snaps.resize(slot + 1);
  auto &sn = st.snaps[slot];
  sn.valid = false;
  const NcSnapDims d = nc_snap_dims(ck_, st);
  const uint64_t perGdp = d.convBytes + d.recBytes;
  const uint64_t gdpBytes = uint64_t(d.gdpLayers) * perGdp;
  if (!sn.gdpState.buffer || sn.gdpState.size < gdpBytes) {
    gpu_.free(sn.gdpState);
    sn.gdpState = gpu_.alloc(gdpBytes, "nc_snap_gdp");
  }
  const uint64_t hidBytes = uint64_t(c.hidden) * 4ull;
  if (st.mtp.loaded && (!sn.mtpLastHid.buffer || sn.mtpLastHid.size < hidBytes)) {
    gpu_.free(sn.mtpLastHid);
    sn.mtpLastHid = gpu_.alloc(hidBytes, "nc_snap_lhid");
  }
  const bool doKv = saveKv && pos_ > 0;
  const uint64_t kvBytes = uint64_t(pos_) * d.kvRowBytes;
  const uint64_t idxBytes = uint64_t(pos_) * d.idxRowBytes;
  const uint64_t perKv = 2ull * kvBytes + idxBytes;
  if (doKv) {
    if (sn.kvLayer.size() != d.dsaLayers) {
      for (auto &b : sn.kvLayer) gpu_.free(b);
      sn.kvLayer.resize(d.dsaLayers);
    }
    for (auto &b : sn.kvLayer)
      if (!b.buffer || b.size < perKv) { gpu_.free(b); b = gpu_.alloc(perKv, "nc_snap_kv"); }
    if (st.mtp.loaded && (!sn.mtpKv.buffer || sn.mtpKv.size < perKv)) {
      gpu_.free(sn.mtpKv);
      sn.mtpKv = gpu_.alloc(perKv, "nc_snap_mtpkv");
    }
  }

  gpu_.begin();
  uint64_t off = 0;
  for (uint32_t L = 0; L < c.layers; ++L) {
    auto &lb = st.layers[L];
    if (!lb.gdpRecState.buffer) continue;
    gpu_.copy(lb.gdpConvState, 0, sn.gdpState, off, d.convBytes); off += d.convBytes;
    gpu_.copy(lb.gdpRecState, 0, sn.gdpState, off, d.recBytes); off += d.recBytes;
  }
  if (st.mtp.loaded) gpu_.copy(st.mtp.lastHid, 0, sn.mtpLastHid, 0, hidBytes);
  if (doKv) {
    uint32_t di = 0;
    for (uint32_t L = 0; L < c.layers; ++L) {
      auto &lb = st.layers[L];
      if (!lb.dsaKCache.buffer) continue;
      gpu_.copy(lb.dsaKCache, 0, sn.kvLayer[di], 0, kvBytes);
      gpu_.copy(lb.dsaVCache, 0, sn.kvLayer[di], kvBytes, kvBytes);
      gpu_.copy(lb.dsaIdxKCache, 0, sn.kvLayer[di], 2ull * kvBytes, idxBytes);
      ++di;
    }
    if (st.mtp.loaded) {
      gpu_.copy(st.mtp.kCache, 0, sn.mtpKv, 0, kvBytes);
      gpu_.copy(st.mtp.vCache, 0, sn.mtpKv, kvBytes, kvBytes);
      gpu_.copy(st.mtp.idxKCache, 0, sn.mtpKv, 2ull * kvBytes, idxBytes);
    }
  }
  gpu_.submit_wait();
  sn.pos = pos_;
  sn.hasKv = doKv;
  sn.logits = lastLogits_;
  sn.valid = true;
}

bool Model::nemochonk_restore(uint32_t slot) {
  NcState &st = nc_state(this);
  if (slot >= st.snaps.size() || !st.snaps[slot].valid) return false;
  auto &sn = st.snaps[slot];
  const auto &c = ck_.config();
  const NcSnapDims d = nc_snap_dims(ck_, st);
  const uint64_t hidBytes = uint64_t(c.hidden) * 4ull;
  const bool doKv = sn.hasKv && sn.pos > 0;
  const uint64_t kvBytes = uint64_t(sn.pos) * d.kvRowBytes;
  const uint64_t idxBytes = uint64_t(sn.pos) * d.idxRowBytes;

  gpu_.begin();
  uint64_t off = 0;
  for (uint32_t L = 0; L < c.layers; ++L) {
    auto &lb = st.layers[L];
    if (!lb.gdpRecState.buffer) continue;
    gpu_.copy(sn.gdpState, off, lb.gdpConvState, 0, d.convBytes); off += d.convBytes;
    gpu_.copy(sn.gdpState, off, lb.gdpRecState, 0, d.recBytes); off += d.recBytes;
  }
  if (st.mtp.loaded && sn.mtpLastHid.buffer)
    gpu_.copy(sn.mtpLastHid, 0, st.mtp.lastHid, 0, hidBytes);
  if (doKv) {
    uint32_t di = 0;
    for (uint32_t L = 0; L < c.layers; ++L) {
      auto &lb = st.layers[L];
      if (!lb.dsaKCache.buffer) continue;
      auto &b = sn.kvLayer[di];
      gpu_.copy(b, 0, lb.dsaKCache, 0, kvBytes);
      gpu_.copy(b, kvBytes, lb.dsaVCache, 0, kvBytes);
      gpu_.copy(b, 2ull * kvBytes, lb.dsaIdxKCache, 0, idxBytes);
      ++di;
    }
    if (st.mtp.loaded && sn.mtpKv.buffer) {
      gpu_.copy(sn.mtpKv, 0, st.mtp.kCache, 0, kvBytes);
      gpu_.copy(sn.mtpKv, kvBytes, st.mtp.vCache, 0, kvBytes);
      gpu_.copy(sn.mtpKv, 2ull * kvBytes, st.mtp.idxKCache, 0, idxBytes);
    }
  }
  gpu_.submit_wait();
  pos_ = sn.pos;
  lastLogits_ = sn.logits;
  return true;
}

void Model::nemochonk_free_snapshot(uint32_t slot) {
  NcState &st = nc_state(this);
  if (slot >= st.snaps.size()) return;
  st.snaps[slot].clear(gpu_);
}

void Model::nemochonk_reset() {
  NcState &st = nc_state(this);
  for (auto &lb : st.layers) {
    if (lb.gdpConvState.buffer) gpu_.fill_zero(lb.gdpConvState);
    if (lb.gdpRecState.buffer) gpu_.fill_zero(lb.gdpRecState);
  }
  if (st.mtp.loaded) gpu_.fill_zero(st.mtp.lastHid);
  st.hasSnap = false;
  st.hasMidSnap = false;
  pos_ = 0;
  lastLogits_.clear();
}

std::vector<float> Model::nemochonk_step(uint32_t token, int stopAfter) {
  (void)stopAfter;
  const auto &c = ck_.config();
  NcState &st = nc_state(this);
  if (pos_ >= st.slotCap) throw sq::Error("nemochonk context capacity exhausted");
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

  static const bool dprof = env_flag("ENGINE_NC_DECODE_PROF", false);
  static const int dprofStep = std::atoi(std::getenv("ENGINE_NC_DECODE_PROF_STEP") ? std::getenv("ENGINE_NC_DECODE_PROF_STEP") : "0");
  const bool dprofNow = dprof && (pos_ + 1u == uint32_t(dprofStep));
  std::vector<int> pCats;
  auto pMark = [&](int cat) { if (dprofNow) { pCats.push_back(cat); gpu_.write_ts(uint32_t(pCats.size() - 1u)); } };
  auto pBar = [&](int cat) { gpu_.barrier(); pMark(cat); };
  gpu_.begin();
  if (dprofNow) {
    pCats.push_back(0); // start
    gpu_.write_ts(0u);
  }
  for (uint32_t s = 0; s < S; ++s)
    gpu_.copy(st.emb, 0, st.streams, uint64_t(s) * H * 4ull, uint64_t(H) * 4ull);
  pBar(1);

  for (uint32_t L = 0; L < c.layers; ++L) {
    auto &lb = st.layers[L];
    const bool dualSc = c.isMoe[L] && (H & 3u) == 0u && H <= 4096u && S <= 3u;
    if (c.isMoe[L] && !dualSc) gpu_.copy(st.streams, 0, st.streamsPre, 0, uint64_t(S) * H * 4ull);
    if (dualSc) {
      WrReadDualPush rdp{st.streams.address, lb.attnWrRead.address, lb.attnNorm.address, st.x.address,
                         lb.scWrRead.address, lb.scPreNorm.address, st.xSc.address,
                         H, S, 1u, 0u, c.eps, 0.0f};
      gpu_.dispatch(st.pWrReadDual, rdp, 1u, 1u, 1u);
    } else {
      WrReadPush rp{st.streams.address, lb.attnWrRead.address, lb.attnNorm.address, st.x.address, H, S, 1u, c.eps};
      gpu_.dispatch(st.pWrRead, rp, 1u, 1u, 1u);
    }
    pBar(1);

    if (c.isGdp[L]) {
      const bool shareGdp = lb.gdpQExl.isSq4 && lb.gdpKExl.isSq4 && lb.gdpVExl.isSq4 && lb.gdpOGateExl.isSq4;
      if (!shareGdp && !lb.gdpQExl.isSq4 && !lb.gdpKExl.isSq4 && !lb.gdpVExl.isSq4 && !lb.gdpOGateExl.isSq4) {
        rec_gdp_quant4(gpu_, st, lb.gdpQExl, lb.gdpKExl, lb.gdpVExl, lb.gdpOGateExl,
                       st.x.address, st.aRec.address, st.aRecSlotStride, 0u, 1u);
      } else {
        rec_exl3_quant_slot(gpu_, st, lb.gdpQExl, st.x.address, 0u);
        if (!shareGdp) {
          rec_exl3_quant_slot(gpu_, st, lb.gdpKExl, st.x.address, 1u);
          rec_exl3_quant_slot(gpu_, st, lb.gdpVExl, st.x.address, 2u);
          rec_exl3_quant_slot(gpu_, st, lb.gdpOGateExl, st.x.address, 3u);
        }
      }
      rec_f16_mv(gpu_, st, lb.gdpDecay, st.x.address, st.aIn.address, H, c.gdpHeads);
      rec_f16_mv(gpu_, st, lb.gdpBeta, st.x.address, st.bIn.address, H, c.gdpHeads * c.gdpHouseholder);
      pBar(2);
      {
        const NcExl3Buf *gws[4] = {&lb.gdpQExl, &lb.gdpKExl, &lb.gdpVExl, &lb.gdpOGateExl};
        uint64_t outA[4] = {st.qkv.address, st.qkv.address, st.qkv.address, st.zIn.address};
        uint32_t outS[4] = {dTot, dTot, dTot, c.gdpHeads * c.gdpVDim};
        uint32_t outC[4] = {0u, dQ, dQ + dK, 0u};
        uint64_t aB[4] = {st.aRec.address + 0ull * st.aRecSlotStride,
                          st.aRec.address + (shareGdp ? 0ull : 1ull) * st.aRecSlotStride,
                          st.aRec.address + (shareGdp ? 0ull : 2ull) * st.aRecSlotStride,
                          st.aRec.address + (shareGdp ? 0ull : 3ull) * st.aRecSlotStride};
        rec_exl3_gemv_group(gpu_, st, gws, outA, outS, outC, aB, 1u, true, st.aRecSlotStride);
      }
      pBar(2);
      GdpConvPush cp{st.qkv.address, lb.gdpConvW.address, lb.gdpConvState.address, st.qkvConv.address,
                     1u, dTot, c.gdpConvKernel, 0u, 0ull, 0u, 0u};
      gpu_.dispatch(st.pGdpConv, cp, (dTot + 255u) / 256u, 1u, 1u);
      pBar(2);
      GdpRecPush recp{st.qkvConv.address, st.aIn.address, st.bIn.address, lb.gdpALog.address,
                      lb.gdpDtBias.address, lb.gdpRecState.address, st.gdpO.address,
                      1u, c.gdpHeads, c.gdpQkDim, c.gdpVDim, c.gdpHouseholder, dTot, 0.0f, 0u,
                      0ull, 0u, 0u};
      gpu_.dispatch(st.pGdpRec, recp, c.gdpHeads, c.gdpVDim, 1u);
      pBar(2);
      GdpGnPush gp{st.gdpO.address, st.zIn.address, lb.gdpONorm.address, st.gdpO.address,
                   c.gdpHeads, c.gdpVDim, c.eps, 0u};
      gpu_.dispatch(st.pGdpGn, gp, 1u, c.gdpHeads, 1u);
      pBar(2);
      rec_exl3_gemv(gpu_, st, lb.gdpOExl, st.gdpO.address, st.u.address, 0u);
    } else {
      const bool shareDsa = lb.dsaQExl.isSq4 && lb.dsaKExl.isSq4 && lb.dsaVExl.isSq4;
      rec_exl3_quant_slot(gpu_, st, lb.dsaQExl, st.x.address, 0u);
      if (!shareDsa) {
        rec_exl3_quant_slot(gpu_, st, lb.dsaKExl, st.x.address, 1u);
        rec_exl3_quant_slot(gpu_, st, lb.dsaVExl, st.x.address, 2u);
      }
      rec_f16_mv(gpu_, st, lb.dsaIdxWk, st.x.address, st.dsaIdxK.address, H, c.dsaDim);
      pBar(4);
      rec_exl3_gemv_slot(gpu_, st, lb.dsaQExl, st.dsaQ.address, 0u, 0u);
      rec_exl3_gemv_slot(gpu_, st, lb.dsaKExl, st.dsaK.address, shareDsa ? 0u : 1u, 0u);
      rec_exl3_gemv_slot(gpu_, st, lb.dsaVExl, st.dsaV.address, shareDsa ? 0u : 2u, 0u);
      if (st.kvQ4) {
        DsaLnPush knp{st.dsaIdxK.address, lb.dsaIdxKNormW.address, lb.dsaIdxKNormB.address, st.dsaIdxK.address, c.dsaDim, c.dsaEps};
        gpu_.dispatch(st.pDsaLn, knp, 1u, 1u, 1u);
      }
      pBar(4);
      if (st.kvQ4) {
        DsaKvWrQ4Push kwp{st.dsaK.address, st.dsaV.address, st.dsaIdxK.address,
                          lb.dsaKCache.address, lb.dsaVCache.address, lb.dsaIdxKCache.address,
                          pos_, c.headDim, c.dsaDim, 0u};
        gpu_.dispatch(st.pDsaKvWrQ4, kwp, 1u, 1u, 1u);
        pBar(4);
      } else {
        gpu_.copy(st.dsaK, 0, lb.dsaKCache, uint64_t(pos_) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
        gpu_.copy(st.dsaV, 0, lb.dsaVCache, uint64_t(pos_) * dsaKv * 4ull, uint64_t(dsaKv) * 4ull);
        DsaLnPush knp{st.dsaIdxK.address, lb.dsaIdxKNormW.address, lb.dsaIdxKNormB.address,
                      lb.dsaIdxKCache.address + uint64_t(pos_) * c.dsaDim * 4ull, c.dsaDim, c.dsaEps};
        gpu_.dispatch(st.pDsaLn, knp, 1u, 1u, 1u);
        pBar(4);
      }
      const uint32_t kvLen = pos_ + 1u;
      const uint32_t useSparse = (kvLen > c.dsaTopK) ? 1u : 0u;
      if (useSparse) {
        DsaLnPush qnp{st.x.address, lb.dsaIdxQNormW.address, lb.dsaIdxQNormB.address, st.dsaIdxX.address, H, c.dsaEps};
        gpu_.dispatch(st.pDsaLn, qnp, 1u, 1u, 1u);
        pBar(4);
        rec_f16_mv(gpu_, st, lb.dsaIdxWq, st.dsaIdxX.address, st.dsaIdxQ.address, H, c.dsaHeads * c.dsaDim);
        rec_f16_mv(gpu_, st, lb.dsaIdxWp, st.x.address, st.dsaIdxW.address, H, c.dsaHeads);
        pBar(4);
        const float wScale = 1.0f / std::sqrt(float(c.dsaHeads * c.dsaDim));
        DsaScorePush sp{st.dsaIdxQ.address, lb.dsaIdxKCache.address, st.dsaIdxW.address, st.dsaScores.address,
                        pos_, kvLen, c.dsaHeads, c.dsaDim, kvLen, wScale};
        gpu_.dispatch(st.pDsaScore, sp, (kvLen + 31u) / 32u, 1u, 1u);
        pBar(4);
        DsaTopkPush tp{st.dsaScores.address, st.dsaSel.address, pos_, c.dsaTopK, kvLen, 0u};
        gpu_.dispatch(st.pDsaTopk, tp, 1u, 1u, 1u);
        pBar(4);
      }
      const float aScale = 1.0f / std::sqrt(float(c.headDim));
      DsaAttnPush ap{st.dsaQ.address, lb.dsaKCache.address, lb.dsaVCache.address, st.dsaSel.address,
                     st.dsaO.address, c.heads, c.headDim, pos_, c.dsaTopK, useSparse, aScale, 0u};
      dispatch_dsa_attn(gpu_, st, c, ap, 1u);
      pBar(4);
      rec_exl3_gemv(gpu_, st, lb.dsaOExl, st.dsaO.address, st.u.address, 0u);
    }

    WrWritePush wp{st.streams.address, st.u.address, lb.attnWrWrite.address, lb.attnWrRet.address,
                   st.streamsMid.address, 1u, S, H, c.wideMaxForget};
    gpu_.dispatch(st.pWrWrite, wp, (S * H + 255u) / 256u, 1u, 1u);
    pBar(1);
    if (!c.isDenseFfn[L] && !c.isMoe[L]) {
      gpu_.copy(st.streamsMid, 0, st.streams, 0, uint64_t(S) * H * 4ull);
      pBar(1);
      continue;
    }

    WrReadPush frp{st.streamsMid.address, lb.ffnWrRead.address, lb.ffnNorm.address, st.x.address, H, S, 1u, c.eps};
    gpu_.dispatch(st.pWrRead, frp, 1u, 1u, 1u);
    pBar(1);
    if (c.isDenseFfn[L]) {
      rec_exl3_gemv(gpu_, st, lb.denseW1, st.x.address, st.denseH.address, 0u);
      rec_exl3_relu2_gemv(gpu_, st, lb.denseW2, st.denseH.address, st.u.address, c.relu2Clamp);
    } else {
      rec_exl3_quant_slot(gpu_, st, lb.sharedW1, st.x.address, 0u);
      if (!dualSc) {
        WrReadPush srp{st.streamsPre.address, lb.scWrRead.address, lb.scPreNorm.address, st.xSc.address, H, S, 1u, c.eps};
        gpu_.dispatch(st.pWrRead, srp, 1u, 1u, 1u);
      }
      pBar(6);
      rec_exl3_gemv_slot(gpu_, st, lb.sharedW1, st.denseH.address, 0u, 0u);
      RouterLogitsPush rlp{st.xSc.address, lb.moeGate.address, st.moeLogits.address, H, c.experts};
      gpu_.dispatch(st.pRouterLg, rlp, c.experts, 1u, 1u);
      rec_exl3_quant_slot(gpu_, st, lb.moeDown, st.xSc.address, 1u);
      pBar(6);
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
      pBar(6);
      if (lb.sharedW2.isSq4) {
        rec_exl3_quant_slot(gpu_, st, lb.sharedW2, st.denseH.address, 0u);
        pBar(6);
      }
      rec_exl3_gemv_slot(gpu_, st, lb.sharedW2, st.uShared.address, 0u, 0u);
      const uint32_t aStrW1 = rec_stride_b(c.expertLatent, st.bodyRes);
      MoeIndQuantPush q1p{st.moeLatIn.address, lb.moeDescW1.address, st.moeIdx.address, st.moeARec.address,
                          c.expertLatent, c.expertLatent, aStrW1, 1u, c.relu2Clamp, 0u};
      gpu_.dispatch(st.pMoeIndQ0, q1p, c.topK, 1u, 1u);
      pBar(8);
      MoeIndGemvPush g1p{lb.moeDescW1.address, st.moeARec.address, st.moeExpH.address, st.moeIdx.address,
                         c.expertLatent, c.expertFf, aStrW1, c.expertFf, 0u, 0u};
      rec_moe_ind_gemv(gpu_, st, lb.moeDescW1.address, st.moeARec.address, st.moeExpH.address,
                       st.moeIdx.address, c.expertLatent, c.expertFf, aStrW1, c.expertFf, 0u,
                       c.topK, st.moeGemvPart.address);
      pBar(8);
      const uint32_t aStrW2 = rec_stride_b(c.expertFf, st.bodyRes);
      MoeIndQuantPush q2p{st.moeExpH.address, lb.moeDescW2.address, st.moeIdx.address, st.moeARec.address,
                          c.expertFf, c.expertFf, aStrW2, 0u, c.relu2Clamp, 0u};
      gpu_.dispatch(st.pMoeIndQ1, q2p, c.topK, 1u, 1u);
      pBar(8);
      MoeIndGemvPush g2p{lb.moeDescW2.address, st.moeARec.address, st.moeExpOut.address, st.moeIdx.address,
                         c.expertFf, c.expertLatent, aStrW2, c.expertLatent, 0u, 0u};
      rec_moe_ind_gemv(gpu_, st, lb.moeDescW2.address, st.moeARec.address, st.moeExpOut.address,
                       st.moeIdx.address, c.expertFf, c.expertLatent, aStrW2, c.expertLatent, 0u,
                       c.topK, st.moeGemvPart.address);
      pBar(8);
      MoeAccumPush acp{st.moeExpOut.address, st.moeW.address, lb.moeLatNorm.address,
                       st.moeLatOut.address, c.expertLatent, c.topK, 1u, c.eps};
      gpu_.dispatch(st.pMoeAccum, acp, 1u, 1u, 1u);
      pBar(8);
      rec_exl3_gemv(gpu_, st, lb.moeUp, st.moeLatOut.address, st.uRouted.address, 0u);
      VecAddPush va{st.uRouted.address, st.uShared.address, st.u.address, H, 0u};
      gpu_.dispatch(st.pVecAdd, va, (H + 255u) / 256u, 1u, 1u);
      pBar(9);
    }

    WrWritePush fwp{st.streamsMid.address, st.u.address, lb.ffnWrWrite.address, lb.ffnWrRet.address,
                    st.streams.address, 1u, S, H, c.wideMaxForget};
    gpu_.dispatch(st.pWrWrite, fwp, (S * H + 255u) / 256u, 1u, 1u);
    pBar(1);
  }

  WrReadPush outRp{st.streams.address, st.wrReadout.address, st.finalNorm.address, st.x.address, H, S, 1u, c.eps};
  gpu_.dispatch(st.pWrRead, outRp, 1u, 1u, 1u);
  pBar(10);
  if (st.mtp.loaded) gpu_.copy(st.x, 0, st.mtp.lastHid, 0, uint64_t(H) * 4ull);
  if (stopAfter != -2) {
    rec_exl3_gemv(gpu_, st, st.lmHead, st.x.address, st.logits.address, 0u, true);
  }
  pMark(11);
    gpu_.submit_wait();
  if (dprofNow && pCats.size() > 1u) {
    auto ts = gpu_.read_ts(uint32_t(pCats.size()));
    double sumCat[12] = {0};
    for (size_t i = 1; i < ts.size(); ++i) {
      int cat = pCats[i];
      if (cat >= 0 && cat < 12) sumCat[cat] += ts[i] - ts[i-1];
    }
    double tot = ts.back() - ts.front();
    const char *names[12] = {"start","wr","gdp_lin","gdp_rec","dsa","dense","moe_lin","moe_rt","moe_ind","moe_up","lm_head","end"};
    std::fprintf(stderr, "NC-STEP-PROF total=%.2f ms:\n", tot / 1e6);
    for (int ci = 1; ci < 11; ++ci)
      if (sumCat[ci] > 0) std::fprintf(stderr, "  %-10s %6.2f ms (%4.1f%%)\n", names[ci], sumCat[ci]/1e6, 100.0*sumCat[ci]/tot);
  }


  std::vector<float> logits;
  if (stopAfter != -2 && stopAfter != -3) {
    logits.resize(c.vocab);
    gpu_.download(st.logits, 0, logits.data(), uint64_t(c.vocab) * 4ull);
    lastLogits_ = logits;
  }
  pos_++;
  return logits;
}

void Model::nemochonk_prefill(const std::vector<uint32_t> &ids) {
  NcState &st = nc_state(this);
  const bool useWmma = !st.layers.empty() && !st.layers[0].gdpQExl.isSq4 && ids.size() >= 16;
  if (useWmma) {
    uint32_t maxChunk = 4096u;
    if (const char *env = std::getenv("ENGINE_NC_PF_CHUNK")) {
      int v = std::atoi(env);
      if (v >= 16 && v <= 8192) maxChunk = uint32_t(v);
    }
    maxChunk = std::min<uint32_t>(maxChunk, uint32_t(ids.size()));
    ensure_pf_buf(gpu_, ck_.config(), st, maxChunk, st.slotCap);
    size_t i = 0;
    while (i < ids.size()) {
      uint32_t n = uint32_t(std::min<size_t>(maxChunk, ids.size() - i));
      bool last = (i + n == ids.size());
      if (last) {
        std::vector<float> lg;
        run_nc_prefill_chunk(gpu_, ck_, st, pos_, st.slotCap, ids.data() + i, n, &lg);
        lastLogits_ = std::move(lg);
      } else {
        run_nc_prefill_chunk(gpu_, ck_, st, pos_, st.slotCap, ids.data() + i, n, nullptr);
      }
      i += n;
    }
    return;
  }
  size_t i = 0;
  while (i < ids.size()) {
    size_t n = std::min<size_t>(NcState::BMAX, ids.size() - i);
    bool last = (i + n == ids.size());
    if (n == 1) {
      auto lg = nemochonk_step(ids[i], last ? -1 : -2);
      if (last) lastLogits_ = std::move(lg);
    } else {
      std::vector<uint32_t> chunk(ids.begin() + i, ids.begin() + i + n);
      if (last) {
        std::vector<std::vector<float>> vl;
        run_nc_batch(gpu_, ck_, st, pos_, chunk, &vl);
        lastLogits_ = std::move(vl.back());
      } else {
        run_nc_batch(gpu_, ck_, st, pos_, chunk, nullptr);
      }
    }
    i += n;
  }
}

void Model::nemochonk_verify_forward(const std::vector<uint32_t> &tokens,
                                     std::vector<std::vector<float>> &outLogits) {
  NcState &st = nc_state(this);
  const bool batchPath = (tokens.size() >= 2 && tokens.size() <= NcState::BMAX);
  const bool midSnap = env_flag("ENGINE_NC_MID_SNAP", true);
  // Snapshot GDP conv+rec state before advancing, except T==2 batch where keep=1
  // restores the mid-state captured during the batch (replay-free).
  if (!batchPath || tokens.size() != 2 || !midSnap) {
    gpu_.begin();
    for (auto &lb : st.layers) {
      if (lb.gdpConvState.buffer) gpu_.copy(lb.gdpConvState, 0, lb.snapConv, 0, lb.gdpConvState.size);
      if (lb.gdpRecState.buffer) gpu_.copy(lb.gdpRecState, 0, lb.snapRec, 0, lb.gdpRecState.size);
    }
    gpu_.submit_wait();
  }
  st.snapPos = pos_;
  st.hasSnap = true;
  st.hasMidSnap = false;

  if (batchPath) {
    st.hasMidSnap = midSnap;
    run_nc_batch(gpu_, ck_, st, pos_, tokens, &outLogits, /*captureMidSnap=*/midSnap);
  } else {
    outLogits.clear();
    outLogits.reserve(tokens.size());
    for (uint32_t tok : tokens) outLogits.push_back(nemochonk_step(tok, -1));
  }
}

void Model::nemochonk_verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                                    const std::vector<float> &finalLogits) {
  NcState &st = nc_state(this);
  if (!finalLogits.empty()) lastLogits_ = finalLogits;
  if (!st.hasSnap) return;
  if (keep < tokens.size()) {
    if (keep == 1 && st.hasMidSnap) {
      // Replay-free rollback: restore post-token-0 GDP state captured during batch verify.
      gpu_.begin();
      for (auto &lb : st.layers) {
        if (lb.gdpConvState.buffer) gpu_.copy(lb.snapConvMid, 0, lb.gdpConvState, 0, lb.gdpConvState.size);
        if (lb.gdpRecState.buffer) gpu_.copy(lb.snapRecMid, 0, lb.gdpRecState, 0, lb.gdpRecState.size);
      }
      if (st.mtp.loaded) {
        gpu_.copy(st.bLastHidAll, 0, st.mtp.lastHid, 0, uint64_t(ck_.config().hidden) * 4ull);
      }
      gpu_.submit_wait();
      pos_ = st.snapPos + 1u;
    } else {
      // Restore exact GDP state & pos_, replay ONLY the accepted prefix (batched, no lm_head)!
      gpu_.begin();
      for (auto &lb : st.layers) {
        if (lb.gdpConvState.buffer) gpu_.copy(lb.snapConv, 0, lb.gdpConvState, 0, lb.gdpConvState.size);
        if (lb.gdpRecState.buffer) gpu_.copy(lb.snapRec, 0, lb.gdpRecState, 0, lb.gdpRecState.size);
      }
      gpu_.submit_wait();
      pos_ = st.snapPos;
      if (keep == 1) {
        (void)nemochonk_step(tokens[0], -2);
      } else if (keep >= 2 && keep <= NcState::BMAX) {
        std::vector<uint32_t> pfx(tokens.begin(), tokens.begin() + keep);
        run_nc_batch(gpu_, ck_, st, pos_, pfx, nullptr);
      } else {
        for (uint32_t i = 0; i < keep; ++i) (void)nemochonk_step(tokens[i], -2);
      }
    }
  }
  st.hasSnap = false;
  st.hasMidSnap = false;
}

std::vector<float> Model::nemochonk_mtp_draft(uint32_t token, uint32_t mtpPos, bool forceFull) {
  NcState &st = nc_state(this);
  if (!st.mtp.loaded) throw sq::Error("nemochonk_mtp_draft requires MTP enabled");
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, dsaKv = c.kvHeads * c.headDim;
  auto &m = st.mtp;
  if (mtpPos >= st.slotCap) throw sq::Error("nemochonk MTP capacity exhausted");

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
    gpu_.dispatch(st.pDsaScore, sp, (kvLen + 31u) / 32u, 1u, 1u);
    gpu_.barrier();
    DsaTopkPush tp{st.dsaScores.address, st.dsaSel.address, mtpPos, c.dsaTopK, kvLen, 0u};
    gpu_.dispatch(st.pDsaTopk, tp, 1u, 1u, 1u);
    gpu_.barrier();
  }
  DsaAttnPush ap{st.dsaQ.address, m.kCache.address, m.vCache.address, st.dsaSel.address, st.dsaO.address,
                 c.heads, c.headDim, mtpPos, c.dsaTopK, useSparse, 1.0f / std::sqrt(float(c.headDim)), 0u};
  dispatch_dsa_attn(gpu_, st, c, ap, 1u);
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
  rec_moe_ind_gemv(gpu_, st, m.descW1.address, st.moeARec.address, st.moeExpH.address,
                   st.moeIdx.address, c.expertLatent, c.expertFf, aStrW1, c.expertFf, 0u,
                   c.topK, st.moeGemvPart.address);
  gpu_.barrier();
  const uint32_t aStrW2 = rec_stride_b(c.expertFf, st.bodyRes);
  MoeIndQuantPush q2p{st.moeExpH.address, m.descW2.address, st.moeIdx.address, st.moeARec.address,
                      c.expertFf, c.expertFf, aStrW2, 0u, c.relu2Clamp, 0u};
  gpu_.dispatch(st.pMoeIndQ1, q2p, c.topK, 1u, 1u);
  gpu_.barrier();
  rec_moe_ind_gemv(gpu_, st, m.descW2.address, st.moeARec.address, st.moeExpOut.address,
                   st.moeIdx.address, c.expertFf, c.expertLatent, aStrW2, c.expertLatent, 0u,
                   c.topK, st.moeGemvPart.address);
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
  if (!forceFull && m.mtpHeadCore.buffer != VK_NULL_HANDLE && !m.mtpVocabIds.empty()) {
    const uint32_t outRows = uint32_t(m.mtpVocabIds.size());
    const uint32_t aStr = sq_stride_b(H);
    SqQuantPush qp{m.xNorm.address, 0ull, 0ull, 0ull, 0ull, 0ull, st.aRec.address,
                   H, H, 0u, 0u, aStr, 0.0f, 0.0f};
    gpu_.dispatch(st.pSqQuant.at(H), qp, 1u, 1u, 1u);
    gpu_.barrier();
    NcExl3Buf fakeHead;
    fakeHead.isSq4 = true; fakeHead.bits = 4u; fakeHead.K = H; fakeHead.N = outRows;
    fakeHead.trellis = m.mtpHeadCore; fakeHead.svh = m.mtpHeadScale;
    rec_exl3_gemv_slot(gpu_, st, fakeHead, st.logits.address, 0u, 0u);
    gpu_.submit_wait();
    std::vector<float> shortLogits(outRows);
    gpu_.download(st.logits, 0, shortLogits.data(), uint64_t(outRows) * 4ull);
    std::vector<float> logits(c.vocab, -1e30f);
    for (uint32_t r = 0; r < outRows; ++r) logits[m.mtpVocabIds[r]] = shortLogits[r];
    return logits;
  }
  rec_exl3_gemv(gpu_, st, st.lmHead, m.xNorm.address, st.logits.address, 0u, true);
  gpu_.submit_wait();

  std::vector<float> logits(c.vocab);
  gpu_.download(st.logits, 0, logits.data(), uint64_t(c.vocab) * 4ull);
  return logits;
}

// ---- Multi-slot (2 concurrent conversations) support ----

const std::vector<uint32_t> &Model::nemochonk_mtp_shortlist() const {
  return nc_state(this).mtp.mtpVocabIds;
}

uint32_t Model::nemochonk_slot_pos(uint32_t slot) const {
  if (opt_.numSlots <= 1) {
    if (slot != 0) throw sq::Error("invalid slot index");
    return pos_;
  }
  if (slot >= opt_.numSlots) throw sq::Error("invalid slot index");
  if (slot == 0) return pos_;
  NcState &st = nc_state(this);
  return st.extraSlots[slot - 1u].pos;
}

uint32_t Model::nemochonk_slot_pages_used(uint32_t slot) const {
  const uint32_t p = nemochonk_slot_pos(slot);
  return (p + KvPageSize - 1u) / KvPageSize;
}

void Model::nemochonk_update_pages() {
  if (opt_.numSlots <= 1) return;
  NcState &st = nc_state(this);
  auto pg = [](uint32_t p) { return (p + KvPageSize - 1u) / KvPageSize; };
  uint64_t used = pg(pos_);
  for (const auto &sb : st.extraSlots) used += pg(sb.pos);
  if (used > kvTotalPages_) used = kvTotalPages_;
  kvFreePages_.resize(size_t(kvTotalPages_ - used));
}

void Model::nemochonk_multi_slot_reset(uint32_t slot) {
  if (opt_.numSlots <= 1) throw sq::Error("multi_slot_reset requires --num-slots >= 2");
  if (slot >= opt_.numSlots) throw sq::Error("invalid slot index");
  NcState &st = nc_state(this);
  {
    NcSlotSwap sw(pos_, lastLogits_, st, slot);
    nemochonk_reset();
  }
  nemochonk_update_pages();
}

void Model::nemochonk_multi_slot_trim(uint32_t slot, uint32_t newPos) {
  if (opt_.numSlots <= 1) throw sq::Error("multi_slot_trim requires --num-slots >= 2");
  if (slot >= opt_.numSlots) throw sq::Error("invalid slot index");
  NcState &st = nc_state(this);
  {
    NcSlotSwap sw(pos_, lastLogits_, st, slot);
    if (newPos > pos_) throw sq::Error("multi_slot_trim past current pos");
    pos_ = newPos;
    st.hasSnap = false;
    st.hasMidSnap = false;
  }
  nemochonk_update_pages();
}

void Model::nemochonk_multi_slot_prefill(uint32_t slot, const std::vector<uint32_t> &ids) {
  if (opt_.numSlots <= 1) throw sq::Error("multi_slot_prefill requires --num-slots >= 2");
  if (slot >= opt_.numSlots) throw sq::Error("invalid slot index");
  if (ids.empty()) return;
  NcState &st = nc_state(this);
  {
    NcSlotSwap sw(pos_, lastLogits_, st, slot);
    if (uint64_t(pos_) + ids.size() > st.slotCap)
      throw sq::Error("nemochonk multi_slot_prefill: slot context capacity exceeded");
    nemochonk_prefill(ids);
  }
  nemochonk_update_pages();
}

void Model::nemochonk_multi_slot_step(const std::vector<MultiSlotReq> &reqs,
                                      std::vector<std::vector<float>> &outLogits,
                                      std::vector<uint32_t> *outArgmax) {
  if (opt_.numSlots <= 1) throw sq::Error("multi_slot_step requires --num-slots >= 2");
  if (reqs.empty() || reqs.size() > MaxMultiSlots)
    throw sq::Error("multi_slot_step: bad req count");
  NcState &st = nc_state(this);
  uint32_t Tn = 0;
  for (size_t i = 0; i < reqs.size(); ++i) {
    const auto &r = reqs[i];
    if (r.slot >= opt_.numSlots) throw sq::Error("multi_slot_step: invalid slot");
    for (size_t j = 0; j < i; ++j)
      if (reqs[j].slot == r.slot) throw sq::Error("multi_slot_step: duplicate slot in batch");
    if (r.tokens.empty()) throw sq::Error("multi_slot_step: empty tokens");
    if (r.pos0 != nemochonk_slot_pos(r.slot))
      throw sq::Error("multi_slot_step: pos0 mismatch for slot " + std::to_string(r.slot));
    if (uint64_t(r.pos0) + r.tokens.size() > st.slotCap)
      throw sq::Error("nemochonk multi_slot_step: slot context capacity exceeded");
    Tn += uint32_t(r.tokens.size());
  }
  if (Tn < 1 || Tn > NcState::BMAX)
    throw sq::Error("multi_slot_step: total tokens " + std::to_string(Tn) + " out of range");
  outLogits.assign(reqs.size(), {});

  // Single request, single token: keep the untouched single-slot fast path.
  if (reqs.size() == 1 && reqs[0].tokens.size() == 1) {
    const auto &r = reqs[0];
    const bool fastArg = (outArgmax != nullptr) && r.wantLogits && r.argmaxOnly &&
                         st.lmHeadProxy.ready && !st.lmHead.isSq4;
    if (outArgmax) outArgmax->assign(1, UINT32_MAX);
    std::vector<float> lg;
    {
      NcSlotSwap sw(pos_, lastLogits_, st, r.slot);
      lg = nemochonk_step(r.tokens[0], fastArg ? -3 : (r.wantLogits ? -1 : -2));
      if (fastArg) (*outArgmax)[0] = st.lmHeadProxy.read_argmax(0u, ck_.config().vocab);
    }
    nemochonk_update_pages();
    if (r.wantLogits) outLogits[0] = std::move(lg);
    return;
  }

  if (!env_flag("ENGINE_NC_SLOT_BATCH", true)) {
    for (size_t i = 0; i < reqs.size(); ++i) {
      const auto &r = reqs[i];
      std::vector<float> lg;
      {
        NcSlotSwap sw(pos_, lastLogits_, st, r.slot);
        for (size_t k = 0; k < r.tokens.size(); ++k) {
          const bool last = (k + 1u == r.tokens.size());
          lg = nemochonk_step(r.tokens[k], (last && r.wantLogits) ? -1 : -2);
        }
      }
      if (r.wantLogits) outLogits[i] = std::move(lg);
    }
    nemochonk_update_pages();
    return;
  }

  std::vector<uint32_t> tokens;
  std::vector<NcSlotTok> tokInfo;
  std::vector<uint32_t> logitRow(reqs.size(), UINT32_MAX);
  tokens.reserve(Tn);
  tokInfo.reserve(Tn);
  bool anyWant = false;
  for (size_t i = 0; i < reqs.size(); ++i) {
    const auto &r = reqs[i];
    NcSlotBufs *extra = r.slot ? &st.extraSlots[r.slot - 1u] : nullptr;
    for (size_t k = 0; k < r.tokens.size(); ++k) {
      tokens.push_back(r.tokens[k]);
      NcSlotTok tk;
      tk.slot = r.slot;
      tk.extra = extra;
      tk.pos = r.pos0 + uint32_t(k);
      tk.lastInSlot = (k + 1u == r.tokens.size());
      tokInfo.push_back(tk);
    }
    if (r.wantLogits) { logitRow[i] = uint32_t(tokens.size()) - 1u; anyWant = true; }
  }
  std::vector<uint8_t> argOnly(reqs.size(), 0u);
  for (size_t i = 0; i < reqs.size(); ++i) argOnly[i] = reqs[i].argmaxOnly ? 1u : 0u;
  std::vector<std::vector<float>> outs;
  run_nc_batch_slots(gpu_, ck_, st, tokens, tokInfo, logitRow, anyWant ? &outs : nullptr, &argOnly, outArgmax);
  for (size_t i = 0; i < reqs.size(); ++i) {
    const auto &r = reqs[i];
    const uint32_t newPos = r.pos0 + uint32_t(r.tokens.size());
    if (r.slot == 0) {
      pos_ = newPos;
      if (r.wantLogits) lastLogits_ = outs[i];
    } else {
      auto &sb = st.extraSlots[r.slot - 1u];
      sb.pos = newPos;
      if (r.wantLogits) sb.lastLogits = outs[i];
    }
    if (r.wantLogits) outLogits[i] = std::move(outs[i]);
  }
  nemochonk_update_pages();
}

std::vector<uint32_t> Model::nemochonk_multi_slot_draft(uint32_t slot, uint32_t anchorTok,
                                                        uint32_t K, bool *outMtpHasFirst) {
  std::vector<uint32_t> drafts;
  if (outMtpHasFirst) *outMtpHasFirst = false;
  if (opt_.numSlots <= 1) throw sq::Error("multi_slot_draft requires --num-slots >= 2");
  if (slot >= opt_.numSlots) throw sq::Error("multi_slot_draft: invalid slot");
  NcState &st = nc_state(this);
  if (!st.mtp.loaded || K == 0) return drafts;
  const uint32_t pos0 = nemochonk_slot_pos(slot);
  if (pos0 == 0 || pos0 >= st.slotCap) return drafts;
  uint32_t maxK = std::min<uint32_t>(K, st.slotCap - pos0 - 1u);
  maxK = std::min<uint32_t>(maxK, NcState::BMAX - 1u);
  if (maxK == 0) return drafts;
  {
    NcSlotSwap sw(pos_, lastLogits_, st, slot);
    uint32_t cur = anchorTok;
    for (uint32_t k = 0; k < maxK; ++k) {
      std::vector<float> lg = nemochonk_mtp_draft(cur, pos0 - 1u + k, false);
      uint32_t best = 0;
      float bestV = lg.empty() ? -1e30f : lg[0];
      for (uint32_t i = 1; i < lg.size(); ++i)
        if (lg[i] > bestV) { bestV = lg[i]; best = i; }
      drafts.push_back(best);
      cur = best;
    }
  }
  if (outMtpHasFirst && !drafts.empty()) *outMtpHasFirst = true;
  return drafts;
}

void Model::nemochonk_multi_slot_verify_forward(const std::vector<MultiSlotReq> &reqs,
                                                std::vector<std::vector<std::vector<float>>> &outLogits) {
  if (opt_.numSlots <= 1) throw sq::Error("multi_slot_verify_forward requires --num-slots >= 2");
  if (reqs.empty() || reqs.size() > MaxMultiSlots)
    throw sq::Error("multi_slot_verify_forward: bad req count");
  NcState &st = nc_state(this);
  for (size_t i = 0; i < reqs.size(); ++i) {
    const auto &r = reqs[i];
    if (r.slot >= opt_.numSlots) throw sq::Error("multi_slot_verify_forward: invalid slot");
    for (size_t j = 0; j < i; ++j)
      if (reqs[j].slot == r.slot) throw sq::Error("multi_slot_verify_forward: duplicate slot");
    if (r.tokens.empty() || r.tokens.size() > NcState::BMAX)
      throw sq::Error("multi_slot_verify_forward: bad token count");
    if (r.pos0 != nemochonk_slot_pos(r.slot))
      throw sq::Error("multi_slot_verify_forward: pos0 mismatch");
    if (uint64_t(r.pos0) + r.tokens.size() > st.slotCap)
      throw sq::Error("multi_slot_verify_forward: slot context capacity exceeded");
  }
  outLogits.assign(reqs.size(), {});
  for (size_t i = 0; i < reqs.size(); ++i) {
    const auto &r = reqs[i];
    NcSlotSwap sw(pos_, lastLogits_, st, r.slot);
    nemochonk_verify_forward(r.tokens, outLogits[i]);
  }
  nemochonk_update_pages();
}

void Model::nemochonk_multi_slot_verify_commit(uint32_t slot, uint32_t tokOff,
                                               const std::vector<uint32_t> &tokens,
                                               uint32_t keep, bool mtpHasFirst) {
  (void)tokOff;
  (void)mtpHasFirst;
  if (opt_.numSlots <= 1) throw sq::Error("multi_slot_verify_commit requires --num-slots >= 2");
  if (slot >= opt_.numSlots) throw sq::Error("multi_slot_verify_commit: invalid slot");
  NcState &st = nc_state(this);
  {
    NcSlotSwap sw(pos_, lastLogits_, st, slot);
    nemochonk_verify_commit(tokens, keep, {});
  }
  nemochonk_update_pages();
}

} // namespace eng
