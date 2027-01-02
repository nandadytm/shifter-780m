#pragma once
// Reusable Two-Stage 2-Bit LM Head Screening for EXL3 mul1 output heads (NemoChonk & Glimmer).
//   - Load-time chunked GPU build directly from EXL3 trellis + svh (0 extra temporary GTT!).
//   - Footprint: 2.5 bpw effective (240.0 MiB for NemoChonk 262144x3072; 392 MiB for Glimmer).
//   - Stage 1: 2-bit proxy GEMV (T=1..4) writing approx logits + per-32-row tile max.
//   - Stage 1.5: Surviving 128-row EXL3 block selection (blkMax >= globalMax - delta).
//   - Stage 2: Exact 6-bit (or 4/5-bit) EXL3 rescore over surviving blocks (bit-identical to exl3_gemv).

#include "vk.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

namespace sq {

struct HeadProxyBuildPush {
  uint64_t trellis, svh, wq, sc;
  uint32_t K, N, blk0, nBlks;
};

struct HeadScreenStage1Push {
  uint64_t wq, sc, a_rec, outLogits, tileMax;
  uint32_t K, N, aStrideB, outStride, T, nTiles;
};

struct HeadScreenSelectPush {
  uint64_t tileMax, survBlocks, survCount;
  uint32_t nTiles, nBlocks, maxBlocks;
  float delta;
};

struct HeadScreenStage2Push {
  uint64_t trellis, a_rec, svh, out_, survBlocks, survCount, blkBest;
  uint32_t K, N, aStrideB, outStride, maxBlocks, pad_;
};

struct Exl3HeadProxy {
  static constexpr uint32_t MAX_BATCH_T = 4u;

  bool ready = false;
  uint32_t K = 0, N = 0, bits = 0;
  uint32_t nTiles = 0, nBlocks = 0, maxBlocks = 128u;
  float delta = 6.0f;

  vk::Buffer wq, sc;
  vk::Buffer tileMax, survBlocks, survCount, blkBest;
  vk::Pipeline pBuild, pStage1T1, pStage1T4, pSelect, pStage2;

  void free_all(vk::Gpu &g) {
    g.free(wq);
    g.free(sc);
    g.free(tileMax);
    g.free(survBlocks);
    g.free(survCount);
    g.free(blkBest);
    ready = false;
  }

  bool can_support(uint32_t k, uint32_t n, uint32_t b) const {
    return (k > 0u && k <= 8192u && (k % 64u) == 0u &&
            n > 0u && (n % 128u) == 0u && (n / 128u) <= 4096u &&
            (b == 4u || b == 5u || b == 6u));
  }

  bool init(vk::Gpu &g, const std::filesystem::path &spv,
            uint64_t trellisAddr, uint64_t svhAddr,
            uint32_t k, uint32_t n, uint32_t b,
            float deltaMargin = 6.0f, uint32_t maxSurvBlocks = 128u) {
    free_all(g);
    if (!can_support(k, n, b)) return false;
    K = k;
    N = n;
    bits = b;
    nTiles = N / 32u;
    nBlocks = N / 128u;
    maxBlocks = std::min(maxSurvBlocks, nBlocks);
    delta = deltaMargin;

    const uint32_t maxKSpec = (K <= 4096u) ? 4096u : 8192u;
    auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
      return g.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
    };
    pBuild = mk("exl3_head_proxy_build", sizeof(HeadProxyBuildPush), {bits});
    pStage1T1 = mk("exl3_head_screen_stage1", sizeof(HeadScreenStage1Push), {1u, maxKSpec});
    pStage1T4 = mk("exl3_head_screen_stage1", sizeof(HeadScreenStage1Push), {MAX_BATCH_T, maxKSpec});
    pSelect = mk("exl3_head_screen_select", sizeof(HeadScreenSelectPush));
    pStage2 = mk("exl3_head_screen_stage2", sizeof(HeadScreenStage2Push), {bits, 1u});

    const uint64_t kPairs = uint64_t(K) / 64ull;
    const uint64_t wqBytes = uint64_t(nTiles) * kPairs * 32ull * 16ull;
    const uint64_t scBytes = uint64_t(nTiles) * kPairs * 32ull * 4ull;
    wq = g.alloc(wqBytes, "head_proxy_wq");
    sc = g.alloc(scBytes, "head_proxy_sc");
    tileMax = g.alloc(uint64_t(MAX_BATCH_T) * nTiles * 4ull, "head_proxy_tmax");
    survBlocks = g.alloc(uint64_t(MAX_BATCH_T) * maxBlocks * 4ull, "head_proxy_sblk");
    survCount = g.alloc_host(uint64_t(MAX_BATCH_T) * 4ull, "head_proxy_scnt");
    blkBest = g.alloc_host(uint64_t(MAX_BATCH_T) * maxBlocks * 8ull, "head_proxy_bbest");

    // Chunked streaming GPU build: 256 blocks (32,768 rows) per submit_wait (< 5 ms/chunk, 0 temp GTT)
    auto t0 = std::chrono::steady_clock::now();
    constexpr uint32_t CHUNK_BLKS = 256u;
    const uint32_t nGroups = K / 32u;
    for (uint32_t blk0 = 0; blk0 < nBlocks; blk0 += CHUNK_BLKS) {
      const uint32_t nb = std::min(CHUNK_BLKS, nBlocks - blk0);
      g.begin();
      HeadProxyBuildPush bp{trellisAddr, svhAddr, wq.address, sc.address, K, N, blk0, nb};
      g.dispatch(pBuild, bp, nb, nGroups, 1u);
      g.submit_wait();
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "head_proxy: built 2-bit symmetric proxy for %ux%u (%u-bit EXL3, %.1f MiB, delta=%.1f, maxBlk=%u) in %.1f ms\n",
                 N, K, bits, double(wqBytes + scBytes) / (1024.0 * 1024.0), delta, maxBlocks, ms);
    ready = true;
    return true;
  }

  // Record Stage 1 (2-bit proxy) + Stage 1.5 (block select) + Stage 2 (exact EXL3 rescore)
  // for T tokens (1 <= T <= MAX_BATCH_T). Caller must have already quantized activations into aRecAddr.
  void record(vk::Gpu &g, uint64_t trellisAddr, uint64_t svhAddr,
              uint64_t aRecAddr, uint64_t outLogitsAddr,
              uint32_t aStrideB, uint32_t outStride, uint32_t T) const {
    HeadScreenStage1Push s1{wq.address, sc.address, aRecAddr, outLogitsAddr, tileMax.address,
                            K, N, aStrideB, outStride, T, nTiles};
    g.dispatch(T == 1u ? pStage1T1 : pStage1T4, s1, nTiles, 1u, 1u);
    g.barrier();

    HeadScreenSelectPush sp{tileMax.address, survBlocks.address, survCount.address,
                            nTiles, nBlocks, maxBlocks, delta};
    g.dispatch(pSelect, sp, T, 1u, 1u);
    g.barrier();

    HeadScreenStage2Push s2{trellisAddr, aRecAddr, svhAddr, outLogitsAddr,
                            survBlocks.address, survCount.address, blkBest.address,
                            K, N, aStrideB, outStride, maxBlocks, 0u};
    g.dispatch(pStage2, s2, maxBlocks, T, 1u);
    g.barrier();
  }

  // Host-side O(nSurv <= 128) exact argmax from mapped blkBest (< 0.5 us, zero 1 MiB D2H copy!)
  uint32_t read_argmax(uint32_t slot, uint32_t vocab) const {
    const uint32_t nSurv = std::min(static_cast<const uint32_t *>(survCount.map)[slot], maxBlocks);
    const uint32_t *bb = static_cast<const uint32_t *>(blkBest.map) + size_t(slot) * maxBlocks * 2u;
    float bestV = -1e30f;
    uint32_t bestT = 0u;
    for (uint32_t i = 0u; i < nSurv; ++i) {
      float v;
      uint32_t fbits = bb[i * 2u + 0u];
      uint32_t tok  = bb[i * 2u + 1u];
      std::memcpy(&v, &fbits, 4);
      if (tok < vocab && (v > bestV || (v == bestV && tok < bestT))) {
        bestV = v;
        bestT = tok;
      }
    }
    return bestT;
  }
};

} // namespace sq
