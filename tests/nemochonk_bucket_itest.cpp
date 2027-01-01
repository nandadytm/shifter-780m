#include "vk.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

// Seam B (L1): integration harness comparing host-bucketed vs GPU-bucketed
// routed-MoE layer execution end-to-end:
//   q1 (nc_moe_ind_quant_g) -> w1 (nc_moe_wmma*) -> q2 -> w2 -> scatter -> accum
// Compares per-dst intermediate outputs (expH after w1, expOut after w2) and final
// moeSlotOut / moeLatOut bit-exactly between the two bucketing strategies.

struct Desc {
  uint64_t trellis, suh, svh;
  uint32_t bits, pad;
};
struct Tile {
  uint32_t e, ps, cnt, pad;
};
struct IndQPush {
  uint64_t x, desc, sel, tokMap, out_;
  uint32_t K, xStride, outStride;
  float clampScale;
};
struct WmmaPush {
  uint64_t desc, tiles, a_rec, y;
  uint32_t K, N, aStrideB, yStride, tileOff, pad_;
};
struct ScatPush {
  uint64_t src, dstSlot, out_;
  uint32_t D, pad_;
};
struct AccumPush {
  uint64_t expertOut, topW, normW, out_;
  uint32_t D, topK, hasNorm;
  float eps;
};
struct BucketBP {
  uint64_t moeIdx, expOrder, expBits, pairExp, pairTok, pairDst, tilesW1, tilesW2, ctrl;
  uint32_t T, topK, E, tileM;
  uint32_t maxPairs, nbMax, tileCap, pad_;
};

static uint16_t f32_to_f16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int exp = int((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) return uint16_t(sign);
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}
static uint16_t f32_to_bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline uint32_t xs32(uint32_t &s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

static uint32_t tile_u32(uint32_t bits) { return (bits == 25u) ? 20u : (8u * bits); }
static uint32_t bits_slot(uint32_t bits) { return (bits == 2u) ? 0u : ((bits == 25u) ? 1u : 2u); }
static uint32_t slot_bits(uint32_t slot) { return (slot == 0u) ? 2u : ((slot == 1u) ? 25u : 3u); }
static uint32_t rec_stride_b(uint32_t K) { return (16u + K + 15u) & ~15u; }

struct ExpWeights {
  std::vector<uint8_t> arena;
  uint32_t trB[3] = {0, 0, 0};
  uint32_t suhB = 0, svhB = 0;
  // for wIdx 0/1, slot 0/1/2: base offset per expert inside arena (indexed by expert)
  // layout per expert: for each bits slot: trellis trB[slot], suh K*2, svh N*2 (only its own slot used)
  std::vector<std::array<uint64_t, 3>> trOff, suhOff, svhOff;
};

static ExpWeights makeWeights(uint32_t E, uint32_t K, uint32_t N) {
  ExpWeights w;
  w.suhB = K * 2u;
  w.svhB = N * 2u;
  uint64_t perSlot[3], stride = 0;
  for (uint32_t s = 0; s < 3; ++s) {
    uint32_t bits = slot_bits(s);
    w.trB[s] = (K / 16u) * (N / 16u) * tile_u32(bits) * 4u;
    perSlot[s] = uint64_t(w.trB[s]) + w.suhB + w.svhB;
    perSlot[s] = (perSlot[s] + 63u) & ~63ull;
    stride += perSlot[s];
  }
  w.arena.resize(uint64_t(E) * stride);
  w.trOff.resize(E); w.suhOff.resize(E); w.svhOff.resize(E);
  uint32_t rng = 0x12345678u ^ (K * 31u) ^ (N * 17u);
  for (uint32_t e = 0; e < E; ++e) {
    uint64_t base = uint64_t(e) * stride;
    for (uint32_t s = 0; s < 3; ++s) {
      w.trOff[e][s] = base;
      w.suhOff[e][s] = base + w.trB[s];
      w.svhOff[e][s] = base + w.trB[s] + w.suhB;
      uint32_t *tp = reinterpret_cast<uint32_t *>(w.arena.data() + base);
      for (uint32_t i = 0; i < w.trB[s] / 4u; ++i) tp[i] = xs32(rng);
      uint16_t *up = reinterpret_cast<uint16_t *>(w.arena.data() + w.suhOff[e][s]);
      for (uint32_t i = 0; i < K; ++i) {
        float v = (float(int(xs32(rng) % 2001) - 1000) / 1000.0f) * 0.5f;
        up[i] = f32_to_f16(v);
      }
      uint16_t *vp = reinterpret_cast<uint16_t *>(w.arena.data() + w.svhOff[e][s]);
      for (uint32_t i = 0; i < N; ++i) {
        float v = (float(int(xs32(rng) % 2001) - 1000) / 1000.0f) * 0.1f;
        vp[i] = f32_to_f16(v);
      }
      base += perSlot[s];
    }
  }
  return w;
}

struct HostBatch {
  uint32_t nPairs = 0;
  std::vector<uint32_t> exp, tok, dst;
  std::array<std::vector<Tile>, 3> t1, t2;
};

static std::vector<HostBatch> cpuBuckets(const std::vector<uint32_t> &moeIdx,
                                         const std::vector<uint32_t> &expOrder,
                                         const std::vector<uint32_t> &expBits, uint32_t T,
                                         uint32_t topK, uint32_t E, uint32_t tileM,
                                         uint32_t maxPairs) {
  std::vector<std::vector<uint32_t>> buckets(E);
  for (uint32_t i = 0; i < moeIdx.size(); ++i) buckets[moeIdx[i]].push_back(i);
  for (uint32_t e = 0; e < E; ++e)
    if (buckets[e].size() > maxPairs) {
      std::printf("  FATAL expert %u has %zu pairs > maxPairs %u\n", e, buckets[e].size(), maxPairs);
      std::exit(2);
    }
  std::vector<HostBatch> out;
  uint32_t ei = 0;
  while (ei < E) {
    HostBatch b;
    while (ei < E && uint32_t(b.exp.size()) + uint32_t(buckets[expOrder[ei]].size()) <= maxPairs) {
      uint32_t e = expOrder[ei];
      if (!buckets[e].empty()) {
        uint32_t start = uint32_t(b.exp.size());
        for (uint32_t i : buckets[e]) {
          b.exp.push_back(e);
          b.tok.push_back(i / topK);
          b.dst.push_back(i);
        }
        uint32_t s = expBits[e];
        for (uint32_t m = 0; m < buckets[e].size(); m += tileM) {
          uint32_t c = std::min(tileM, uint32_t(buckets[e].size()) - m);
          b.t1[s].push_back({e, start + m, c, 0});
          b.t2[s].push_back({e, start + m, c, 0});
        }
      }
      ++ei;
    }
    if (b.exp.empty()) continue;
    b.nPairs = uint32_t(b.exp.size());
    out.push_back(std::move(b));
  }
  return out;
}

struct CaseRes {
  std::vector<uint16_t> expHByDst;
  std::vector<float> expOutByDst;
  std::vector<uint16_t> slotOut;
  std::vector<float> latOut;
};

static void runCase(vk::Gpu &gpu, uint32_t T, uint32_t E, uint32_t topK, uint32_t L, uint32_t F,
                    uint32_t tileM, uint32_t maxPairs, uint32_t nbMax, uint32_t tileCap,
                    int distMode, int seed) {
  const uint32_t K1 = L, N1 = F, K2 = F, N2 = L;
  const uint32_t P = maxPairs;
  const uint32_t nPairsAll = T * topK;
  const uint32_t aStr1 = rec_stride_b(K1), aStr2 = rec_stride_b(K2);
  const uint32_t aStrMax = std::max(aStr1, aStr2);
  const float relu2Clamp = 16.0f;

  // Routing inputs
  std::mt19937 rng(seed);
  std::vector<uint32_t> moeIdx(nPairsAll);
  for (uint32_t i = 0; i < nPairsAll; ++i) {
    if (distMode == 0) {
      uint32_t a = rng() % 1024, b = rng() % 1024;
      moeIdx[i] = std::min(E - 1, ((a * b) / 1024) * E / 1024);
    } else {
      moeIdx[i] = rng() % E;
    }
  }
  std::vector<uint32_t> expOrder(E);
  for (uint32_t e = 0; e < E; ++e) expOrder[e] = e;
  std::shuffle(expOrder.begin(), expOrder.end(), rng);
  std::vector<uint32_t> expBits(E);
  for (uint32_t e = 0; e < E; ++e) expBits[e] = uint32_t(rng() % 3);

  // Weights: separate arenas for W1 (K1,N1) and W2 (K2,N2)
  auto w1 = makeWeights(E, K1, N1);
  auto w2 = makeWeights(E, K2, N2);
  auto bW1 = gpu.alloc(w1.arena.size(), "w1arena");
  auto bW2 = gpu.alloc(w2.arena.size(), "w2arena");
  gpu.upload(bW1, 0, w1.arena.data(), w1.arena.size());
  gpu.upload(bW2, 0, w2.arena.data(), w2.arena.size());
  std::vector<Desc> d1(E), d2(E);
  for (uint32_t e = 0; e < E; ++e) {
    uint32_t s = expBits[e];
    uint32_t bits = slot_bits(s);
    d1[e] = {bW1.address + w1.trOff[e][s], bW1.address + w1.suhOff[e][s],
             bW1.address + w1.svhOff[e][s], bits, 0};
    d2[e] = {bW2.address + w2.trOff[e][s], bW2.address + w2.suhOff[e][s],
             bW2.address + w2.svhOff[e][s], bits, 0};
  }
  auto bD1 = gpu.alloc(E * sizeof(Desc), "d1");
  auto bD2 = gpu.alloc(E * sizeof(Desc), "d2");
  gpu.upload(bD1, 0, d1.data(), E * sizeof(Desc));
  gpu.upload(bD2, 0, d2.data(), E * sizeof(Desc));

  // Activations & MoE inputs
  std::vector<float> latIn(size_t(T) * K1);
  std::uniform_real_distribution<float> ad(-2.0f, 2.0f);
  for (auto &v : latIn) v = ad(rng);
  std::vector<float> topW(size_t(T) * topK);
  for (auto &v : topW) v = 0.05f + 0.25f * float(rng() % 1000) / 1000.0f;
  std::vector<uint16_t> normW(N2);
  for (auto &v : normW) v = f32_to_bf16(0.8f + 0.4f * float(rng() % 1000) / 1000.0f);

  auto bLatIn = gpu.alloc(latIn.size() * 4, "li");
  auto bTopW = gpu.alloc(topW.size() * 4, "tw");
  auto bNormW = gpu.alloc(normW.size() * 2, "nw");
  gpu.upload(bLatIn, 0, latIn.data(), latIn.size() * 4);
  gpu.upload(bTopW, 0, topW.data(), topW.size() * 4);
  gpu.upload(bNormW, 0, normW.data(), normW.size() * 2);

  // Index buffers for bucket kernel
  auto bMI = gpu.alloc(nPairsAll * 4, "mi");
  auto bEO = gpu.alloc(E * 4, "eo");
  auto bEB = gpu.alloc(E * 4, "eb");
  gpu.upload(bMI, 0, moeIdx.data(), nPairsAll * 4);
  gpu.upload(bEO, 0, expOrder.data(), E * 4);
  gpu.upload(bEB, 0, expBits.data(), E * 4);

  // Bucket outputs
  auto bPairExp = gpu.alloc(uint64_t(nbMax) * P * 4, "pe");
  auto bPairTok = gpu.alloc(uint64_t(nbMax) * P * 4, "pt");
  auto bPairDst = gpu.alloc(uint64_t(nbMax) * P * 4, "pd");
  auto bTilesW1 = gpu.alloc(uint64_t(nbMax) * tileCap * 16, "tw1");
  auto bTilesW2 = gpu.alloc(uint64_t(nbMax) * tileCap * 16, "tw2");
  auto bCtrl = gpu.alloc_host(96 * 4, "ctrl");
  gpu.fill_zero(bCtrl);

  // Host-path upload buffers
  auto hPairExp = gpu.alloc(uint64_t(P) * 4, "hpe");
  auto hPairTok = gpu.alloc(uint64_t(P) * 4, "hpt");
  auto hPairDst = gpu.alloc(uint64_t(P) * 4, "hpd");
  auto hTilesW1 = gpu.alloc(uint64_t(tileCap) * 16, "htw1");
  auto hTilesW2 = gpu.alloc(uint64_t(tileCap) * 16, "htw2");

  // Scratch + outputs
  auto bARec = gpu.alloc(uint64_t(P) * aStrMax, "arec");
  auto bExpH = gpu.alloc(uint64_t(P) * N1 * 2, "eh");
  auto bExpOut = gpu.alloc(uint64_t(P) * N2 * 4, "eo");
  auto bSlotOutH = gpu.alloc(uint64_t(nPairsAll) * N2 * 2, "soh");
  auto bSlotOutG = gpu.alloc(uint64_t(nPairsAll) * N2 * 2, "sog");
  auto bLatOutH = gpu.alloc(uint64_t(T) * N2 * 4, "loh");
  auto bLatOutG = gpu.alloc(uint64_t(T) * N2 * 4, "log");
  gpu.fill_zero(bSlotOutH);
  gpu.fill_zero(bSlotOutG);

  // Pipelines
  auto pQ1 = gpu.pipeline("build-nc/spv/nc_moe_ind_quant_g.spv", sizeof(IndQPush), {0u, 0u});
  auto pQ2 = gpu.pipeline("build-nc/spv/nc_moe_ind_quant_g.spv", sizeof(IndQPush), {1u, 1u});
  auto pScat = gpu.pipeline("build-nc/spv/nc_moe_scatter_f16.spv", sizeof(ScatPush));
  auto pAccum = gpu.pipeline("build-nc/spv/nc_moe_accum_f16.spv", sizeof(AccumPush));
  vk::Pipeline pWmmaO1, pWmmaO0; // indexed by bits slot below
  std::map<int, vk::Pipeline> w1O1, w2O0;
  for (uint32_t s = 0; s < 3; ++s) {
    uint32_t bits = slot_bits(s);
    const char *wname = (tileM == 128u) ? "nc_moe_wmma128" : ((tileM == 64u) ? "nc_moe_wmma64" : "nc_moe_wmma32");
    w1O1[s] = gpu.pipeline(std::string("build-nc/spv/") + wname + ".spv", sizeof(WmmaPush), {bits, 1u});
    w2O0[s] = gpu.pipeline(std::string("build-nc/spv/") + wname + ".spv", sizeof(WmmaPush), {bits, 0u});
  }
  (void)pWmmaO1; (void)pWmmaO0;

  const auto batches = cpuBuckets(moeIdx, expOrder, expBits, T, topK, E, tileM, P);
  assert(batches.size() <= nbMax);

  auto ms_since = [](auto t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  // ---------------- HOST-PATH RUN ----------------
  CaseRes host;
  host.expHByDst.resize(uint64_t(nPairsAll) * N1);
  host.expOutByDst.resize(uint64_t(nPairsAll) * N2);
  std::vector<uint8_t> covered(nPairsAll, 0);
  {
    auto tStart = std::chrono::steady_clock::now();
    std::vector<uint16_t> tmpeh(P * N1);
    std::vector<float> tmpeo(P * N2);
    for (const auto &b : batches) {
      gpu.upload(hPairExp, 0, b.exp.data(), size_t(b.nPairs) * 4);
      gpu.upload(hPairTok, 0, b.tok.data(), size_t(b.nPairs) * 4);
      gpu.upload(hPairDst, 0, b.dst.data(), size_t(b.nPairs) * 4);
      std::vector<Tile> t1, t2;
      uint32_t off1[3] = {0, 0, 0}, cnt1[3], off2[3] = {0, 0, 0}, cnt2[3];
      for (uint32_t s = 0; s < 3; ++s) {
        off1[s] = uint32_t(t1.size()); cnt1[s] = uint32_t(b.t1[s].size());
        t1.insert(t1.end(), b.t1[s].begin(), b.t1[s].end());
        off2[s] = uint32_t(t2.size()); cnt2[s] = uint32_t(b.t2[s].size());
        t2.insert(t2.end(), b.t2[s].begin(), b.t2[s].end());
      }
      gpu.upload(hTilesW1, 0, t1.data(), t1.size() * sizeof(Tile));
      gpu.upload(hTilesW2, 0, t2.data(), t2.size() * sizeof(Tile));
      gpu.begin();
      IndQPush q1{bLatIn.address, bD1.address, hPairExp.address, hPairTok.address, bARec.address,
                  K1, K1, aStr1, relu2Clamp};
      gpu.dispatch(pQ1, q1, b.nPairs, 1, 1);
      gpu.barrier();
      for (uint32_t s = 0; s < 3; ++s) {
        if (!cnt1[s]) continue;
        WmmaPush mp{bD1.address, hTilesW1.address + uint64_t(off1[s]) * 16ul, bARec.address,
                    bExpH.address, K1, N1, aStr1, N1, 0, 0};
        gpu.dispatch(w1O1.at(s), mp, N1 / 128u, cnt1[s], 1);
      }
      gpu.barrier();
      IndQPush q2{bExpH.address, bD2.address, hPairExp.address, 0ull, bARec.address,
                  K2, K2, aStr2, relu2Clamp};
      gpu.dispatch(pQ2, q2, b.nPairs, 1, 1);
      gpu.barrier();
      for (uint32_t s = 0; s < 3; ++s) {
        if (!cnt2[s]) continue;
        WmmaPush mp{bD2.address, hTilesW2.address + uint64_t(off2[s]) * 16ul, bARec.address,
                    bExpOut.address, K2, N2, aStr2, N2, 0, 0};
        gpu.dispatch(w2O0.at(s), mp, N2 / 128u, cnt2[s], 1);
      }
      gpu.barrier();
      ScatPush sp{bExpOut.address, hPairDst.address, bSlotOutH.address, N2, 0};
      gpu.dispatch(pScat, sp, b.nPairs, 1, 1);
      gpu.submit_wait();
      // snapshot per-dst intermediates
      gpu.download(bExpH, 0, tmpeh.data(), uint64_t(b.nPairs) * N1 * 2);
      gpu.download(bExpOut, 0, tmpeo.data(), uint64_t(b.nPairs) * N2 * 4);
      for (uint32_t j = 0; j < b.nPairs; ++j) {
        uint32_t d = b.dst[j];
        covered[d]++;
        std::memcpy(&host.expHByDst[uint64_t(d) * N1], &tmpeh[uint64_t(j) * N1], N1 * 2);
        std::memcpy(&host.expOutByDst[uint64_t(d) * N2], &tmpeo[uint64_t(j) * N2], N2 * 4);
      }
    }
    gpu.begin();
    AccumPush ap{bSlotOutH.address, bTopW.address, bNormW.address, bLatOutH.address, N2, topK, 1u, 1e-5f};
    gpu.dispatch(pAccum, ap, T, 1, 1);
    gpu.submit_wait();
    host.slotOut.resize(size_t(nPairsAll) * N2);
    host.latOut.resize(size_t(T) * N2);
    gpu.download(bSlotOutH, 0, host.slotOut.data(), host.slotOut.size() * 2);
    gpu.download(bLatOutH, 0, host.latOut.data(), host.latOut.size() * 4);
    std::printf("  host path: %zu batches, %.1f ms\n", batches.size(), ms_since(tStart));
  }
  bool covOk = true;
  for (uint32_t d = 0; d < nPairsAll; ++d) if (covered[d] != 1) { covOk = false; break; }
  assert(covOk);

  // ---------------- GPU-BUCKET RUN ----------------
  CaseRes gpuRes;
  gpuRes.expHByDst.resize(uint64_t(nPairsAll) * N1);
  gpuRes.expOutByDst.resize(uint64_t(nPairsAll) * N2);
  {
    auto tStart = std::chrono::steady_clock::now();
    auto pBucket = gpu.pipeline("build-nc/spv/nc_moe_bucket.spv", sizeof(BucketBP));
    gpu.begin();
    BucketBP bp{bMI.address, bEO.address, bEB.address, bPairExp.address, bPairTok.address,
                bPairDst.address, bTilesW1.address, bTilesW2.address, bCtrl.address,
                T, topK, E, tileM, P, nbMax, tileCap, 0};
    gpu.dispatch(pBucket, bp, 1, 1, 1);
    gpu.submit_wait();
    std::vector<uint32_t> ctrl(96);
    std::memcpy(ctrl.data(), bCtrl.map, 96 * 4);
    const uint32_t nB = ctrl[0];
    if (nB > nbMax) { std::printf("  FAIL nBatches %u > nbMax\n", nB); std::exit(1); }
    std::vector<uint16_t> tmpeh(P * N1);
    std::vector<float> tmpeo(P * N2);
    std::vector<uint32_t> dstv(P), pev(P), ptv(P);
    uint32_t totalPairs = 0;
    for (uint32_t b = 0; b < nB; ++b) {
      const uint32_t nPairs = ctrl[1 + b];
      totalPairs += nPairs;
      const uint64_t pairOff = uint64_t(b) * P;
      const uint64_t tileOff = uint64_t(b) * tileCap;
      uint32_t segCnt[3] = {ctrl[1 + nbMax + b * 3 + 0], ctrl[1 + nbMax + b * 3 + 1],
                            ctrl[1 + nbMax + b * 3 + 2]};
      uint32_t segStart[3] = {0, segCnt[0], segCnt[0] + segCnt[1]};
      gpu.begin();
      IndQPush q1{bLatIn.address, bD1.address, bPairExp.address + pairOff * 4ull,
                  bPairTok.address + pairOff * 4ull, bARec.address, K1, K1, aStr1, relu2Clamp};
      gpu.dispatch(pQ1, q1, nPairs, 1, 1);
      gpu.barrier();
      for (uint32_t s = 0; s < 3; ++s) {
        if (!segCnt[s]) continue;
        WmmaPush mp{bD1.address, bTilesW1.address + (tileOff + segStart[s]) * 16ull, bARec.address,
                    bExpH.address, K1, N1, aStr1, N1, 0, 0};
        gpu.dispatch(w1O1.at(s), mp, N1 / 128u, segCnt[s], 1);
      }
      gpu.barrier();
      IndQPush q2{bExpH.address, bD2.address, bPairExp.address + pairOff * 4ull, 0ull,
                  bARec.address, K2, K2, aStr2, relu2Clamp};
      gpu.dispatch(pQ2, q2, nPairs, 1, 1);
      gpu.barrier();
      for (uint32_t s = 0; s < 3; ++s) {
        if (!segCnt[s]) continue;
        WmmaPush mp{bD2.address, bTilesW2.address + (tileOff + segStart[s]) * 16ull, bARec.address,
                    bExpOut.address, K2, N2, aStr2, N2, 0, 0};
        gpu.dispatch(w2O0.at(s), mp, N2 / 128u, segCnt[s], 1);
      }
      gpu.barrier();
      ScatPush sp{bExpOut.address, bPairDst.address + pairOff * 4ull, bSlotOutG.address, N2, 0};
      gpu.dispatch(pScat, sp, nPairs, 1, 1);
      gpu.submit_wait();
      gpu.download(bExpH, 0, tmpeh.data(), uint64_t(nPairs) * N1 * 2);
      gpu.download(bExpOut, 0, tmpeo.data(), uint64_t(nPairs) * N2 * 4);
      gpu.download(bPairDst, pairOff * 4, dstv.data(), uint64_t(nPairs) * 4);
      for (uint32_t j = 0; j < nPairs; ++j) {
        uint32_t d = dstv[j];
        if (d >= nPairsAll) { std::printf("  FAIL dst %u out of range\n", d); std::exit(1); }
        std::memcpy(&gpuRes.expHByDst[uint64_t(d) * N1], &tmpeh[uint64_t(j) * N1], N1 * 2);
        std::memcpy(&gpuRes.expOutByDst[uint64_t(d) * N2], &tmpeo[uint64_t(j) * N2], N2 * 4);
      }
    }
    if (totalPairs != nPairsAll) {
      std::printf("  FAIL totalPairs %u != %u\n", totalPairs, nPairsAll);
      std::exit(1);
    }
    gpu.begin();
    AccumPush ap{bSlotOutG.address, bTopW.address, bNormW.address, bLatOutG.address, N2, topK, 1u, 1e-5f};
    gpu.dispatch(pAccum, ap, T, 1, 1);
    gpu.submit_wait();
    gpuRes.slotOut.resize(size_t(nPairsAll) * N2);
    gpuRes.latOut.resize(size_t(T) * N2);
    gpu.download(bSlotOutG, 0, gpuRes.slotOut.data(), gpuRes.slotOut.size() * 2);
    gpu.download(bLatOutG, 0, gpuRes.latOut.data(), gpuRes.latOut.size() * 4);
    std::printf("  gpu  path: %u batches, %.1f ms\n", nB, ms_since(tStart));
  }

  // ---------------- COMPARE ----------------
  bool ok = true;
  uint64_t badH = 0, badO = 0, badS = 0, badL = 0;
  for (size_t i = 0; i < host.expHByDst.size(); ++i)
    if (host.expHByDst[i] != gpuRes.expHByDst[i]) ++badH;
  for (size_t i = 0; i < host.expOutByDst.size(); ++i)
    if (std::memcmp(&host.expOutByDst[i], &gpuRes.expOutByDst[i], 4) != 0) ++badO;
  for (size_t i = 0; i < host.slotOut.size(); ++i)
    if (host.slotOut[i] != gpuRes.slotOut[i]) ++badS;
  for (size_t i = 0; i < host.latOut.size(); ++i)
    if (std::memcmp(&host.latOut[i], &gpuRes.latOut[i], 4) != 0) ++badL;
  if (badH || badO || badS || badL) {
    ok = false;
    std::printf("  FAIL mismatches: expH=%llu expOut=%llu slotOut=%llu latOut=%llu\n",
                (unsigned long long)badH, (unsigned long long)badO, (unsigned long long)badS,
                (unsigned long long)badL);
  }
  std::printf("case T=%u E=%u topK=%u L=%u F=%u tileM=%u dist=%d: %s\n", T, E, topK, L, F, tileM,
              distMode, ok ? "BIT-EXACT" : "MISMATCH");

  gpu.free(bW1); gpu.free(bW2); gpu.free(bD1); gpu.free(bD2);
  gpu.free(bLatIn); gpu.free(bTopW); gpu.free(bNormW);
  gpu.free(bMI); gpu.free(bEO); gpu.free(bEB);
  gpu.free(bPairExp); gpu.free(bPairTok); gpu.free(bPairDst); gpu.free(bTilesW1); gpu.free(bTilesW2); gpu.free(bCtrl);
  gpu.free(hPairExp); gpu.free(hPairTok); gpu.free(hPairDst); gpu.free(hTilesW1); gpu.free(hTilesW2);
  gpu.free(bARec); gpu.free(bExpH); gpu.free(bExpOut);
  gpu.free(bSlotOutH); gpu.free(bSlotOutG); gpu.free(bLatOutH); gpu.free(bLatOutG);
  if (!ok) std::exit(1);
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  vk::Gpu gpu;
  const uint32_t E = 512, topK = 10, maxPairs = 8192, nbMax = 16;
  const uint32_t L = 256, F = 512;
  const uint32_t tileCap = E + maxPairs / 32u + 16u;
  runCase(gpu, 64, E, topK, L, F, 32, maxPairs, nbMax, tileCap, 0, 11);
  runCase(gpu, 1024, E, topK, L, F, 64, maxPairs, nbMax, tileCap, 0, 12);
  runCase(gpu, 4096, E, topK, L, F, 128, maxPairs, nbMax, tileCap, 0, 13);
  runCase(gpu, 4096, E, topK, L, F, 128, maxPairs, nbMax, tileCap, 1, 14);
  // production latent/ff dims on smaller E (distinct weights, moderate memory)
  runCase(gpu, 4096, 64, topK, 768, 4096, 128, maxPairs, nbMax, tileCap, 0, 15);
  std::puts("nemochonk_bucket_itest: ALL PASS");
  return 0;
}
