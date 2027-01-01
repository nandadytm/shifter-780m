#include "vk.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <random>
#include <tuple>
#include <vector>

// Seam A: nc_moe_bucket GPU kernel vs independent CPU oracle.
// Contract (L1):
//   ctrl[0] = nBatches
//   ctrl[1 + b] = pairsInBatch[b]
//   ctrl[CTRL_HDR + b*3 + k] = tile count of (batch b, bitsSlot k)  [k: 0=2b,1=25b,2=3b]
//   pairExp/pairTok/pairDst: batch-slot space [b*maxPairs .. b*maxPairs+pairsInBatch)
//   tilesW1/tilesW2: batch-local storage [b*tileCap + localIdx), segments contiguous per
//     batch in order k=0,1,2; tile.pairStart is BATCH-LOCAL slot offset (0..pairsInBatch)
constexpr uint32_t NB_CAP = 16;
constexpr uint32_t CTRL_HDR = 1 + NB_CAP;

struct BP {
  uint64_t moeIdx, expOrder, expBits, pairExp, pairTok, pairDst, tilesW1, tilesW2, ctrl;
  uint32_t T, topK, E, tileM;
  uint32_t maxPairs, nbMax, tileCap, pad_;
};

struct Tile {
  uint32_t e, ps, cnt, pad;
  bool operator==(const Tile &o) const { return e == o.e && ps == o.ps && cnt == o.cnt; }
  bool operator<(const Tile &o) const { return std::tie(e, ps, cnt) < std::tie(o.e, o.ps, o.cnt); }
};

struct CpuBatch {
  uint32_t nPairs = 0;
  std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> pairs; // (exp, tok, dst)
  std::array<std::vector<Tile>, 3> tiles;
};

static std::vector<CpuBatch> cpuBucket(const std::vector<uint32_t> &moeIdx,
                                       const std::vector<uint32_t> &expOrder,
                                       const std::vector<uint32_t> &expBits,
                                       uint32_t T, uint32_t topK, uint32_t E, uint32_t tileM,
                                       uint32_t maxPairs) {
  std::vector<std::vector<uint32_t>> buckets(E);
  for (uint32_t i = 0; i < moeIdx.size(); ++i) buckets[moeIdx[i]].push_back(i);
  std::vector<CpuBatch> out;
  uint32_t ei = 0;
  while (ei < E) {
    CpuBatch b;
    while (ei < E && uint32_t(b.pairs.size()) + uint32_t(buckets[expOrder[ei]].size()) <= maxPairs) {
      uint32_t e = expOrder[ei];
      if (!buckets[e].empty()) {
        uint32_t start = uint32_t(b.pairs.size());
        for (uint32_t i : buckets[e]) b.pairs.emplace_back(e, i / topK, i);
        uint32_t k = expBits[e]; // 0/1/2
        for (uint32_t m = 0; m < buckets[e].size(); m += tileM) {
          uint32_t c = std::min(tileM, uint32_t(buckets[e].size()) - m);
          b.tiles[k].push_back({e, start + m, c, 0});
        }
      }
      ++ei;
    }
    if (b.pairs.empty()) continue;
    b.nPairs = uint32_t(b.pairs.size());
    for (auto &v : b.tiles) std::sort(v.begin(), v.end());
    out.push_back(std::move(b));
  }
  return out;
}

static void runCase(vk::Gpu &gpu, uint32_t T, uint32_t topK, uint32_t E, uint32_t tileM,
                    uint32_t maxPairs, uint32_t nbMax, uint32_t tileCap, int distMode,
                    bool singleBits, int seed) {
  std::mt19937 rng(seed);
  std::vector<uint32_t> moeIdx(size_t(T) * topK);
  for (size_t i = 0; i < moeIdx.size(); ++i) {
    if (distMode == 0) {
      // heavily skewed (hot experts, guarantees multi-tile experts & batch splits)
      uint32_t a = rng() % 1024, b = rng() % 1024;
      moeIdx[i] = std::min(E - 1, (a * b) / 1024);
    } else if (distMode == 1) {
      moeIdx[i] = rng() % E;
    } else {
      // few hot experts + tail
      uint32_t r = rng() % 100;
      moeIdx[i] = (r < 40) ? (rng() % 8) : (rng() % E);
    }
  }
  std::vector<uint32_t> expOrder(E);
  for (uint32_t e = 0; e < E; ++e) expOrder[e] = e;
  std::shuffle(expOrder.begin(), expOrder.end(), rng);
  std::vector<uint32_t> expBits(E);
  for (uint32_t e = 0; e < E; ++e) expBits[e] = singleBits ? 0u : uint32_t(rng() % 3);

  auto ref = cpuBucket(moeIdx, expOrder, expBits, T, topK, E, tileM, maxPairs);
  assert(ref.size() <= nbMax);

  const uint32_t nPairsArr = T * topK;
  auto bMI = gpu.alloc(moeIdx.size() * 4, "mi");
  auto bEO = gpu.alloc(E * 4, "eo");
  auto bEB = gpu.alloc(E * 4, "eb");
  auto bPE = gpu.alloc(uint64_t(nbMax) * maxPairs * 4, "pe");
  auto bPT = gpu.alloc(uint64_t(nbMax) * maxPairs * 4, "pt");
  auto bPD = gpu.alloc(uint64_t(nbMax) * maxPairs * 4, "pd");
  auto bT1 = gpu.alloc(uint64_t(nbMax) * tileCap * 16, "t1");
  auto bT2 = gpu.alloc(uint64_t(nbMax) * tileCap * 16, "t2");
  auto bC = gpu.alloc_host(96 * 4, "c");
  gpu.upload(bMI, 0, moeIdx.data(), moeIdx.size() * 4);
  gpu.upload(bEO, 0, expOrder.data(), E * 4);
  gpu.upload(bEB, 0, expBits.data(), E * 4);
  gpu.fill_zero(bC);

  auto pipe = gpu.pipeline("build-nc/spv/nc_moe_bucket.spv", sizeof(BP));
  gpu.begin();
  BP bp{bMI.address, bEO.address, bEB.address, bPE.address, bPT.address, bPD.address,
        bT1.address, bT2.address, bC.address, T, topK, E, tileM, maxPairs, nbMax, tileCap, 0};
  gpu.dispatch(pipe, bp, 1, 1, 1);
  gpu.submit_wait();

  std::vector<uint32_t> ctrl(96);
  gpu.download(bC, 0, ctrl.data(), 96 * 4);

  bool ok = true;
  if (ctrl[0] != ref.size()) {
    std::printf("  FAIL nBatches GPU=%u CPU=%zu\n", ctrl[0], ref.size());
    ok = false;
  }
  const uint32_t nB = std::min<uint32_t>(ctrl[0], uint32_t(ref.size()));
  for (uint32_t b = 0; ok && b < nB; ++b) {
    if (ctrl[1 + b] != ref[b].nPairs) {
      std::printf("  FAIL batch %u pairs GPU=%u CPU=%u\n", b, ctrl[1 + b], ref[b].nPairs);
      ok = false;
      break;
    }
    std::vector<uint32_t> pe(maxPairs), pt(maxPairs), pd(maxPairs);
    gpu.download(bPE, uint64_t(b) * maxPairs * 4, pe.data(), maxPairs * 4);
    gpu.download(bPT, uint64_t(b) * maxPairs * 4, pt.data(), maxPairs * 4);
    gpu.download(bPD, uint64_t(b) * maxPairs * 4, pd.data(), maxPairs * 4);
    const uint32_t np = ref[b].nPairs;
    std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> gp;
    gp.reserve(np);
    for (uint32_t j = 0; j < np; ++j) gp.emplace_back(pe[j], pt[j], pd[j]);
    auto cp = ref[b].pairs;
    std::sort(gp.begin(), gp.end());
    std::sort(cp.begin(), cp.end());
    if (gp != cp) {
      std::printf("  FAIL batch %u pair set mismatch (GPU %zu CPU %zu)\n", b, gp.size(), cp.size());
      ok = false;
      break;
    }
    // tokens and dst consistency
    for (uint32_t j = 0; j < np; ++j) {
      if (pt[j] != pd[j] / topK || pt[j] >= T) {
        std::printf("  FAIL batch %u slot %u bad tok/dst %u/%u\n", b, j, pt[j], pd[j]);
        ok = false;
        break;
      }
    }
    if (!ok) break;
    // tiles: batch-local segments
    std::vector<uint32_t> t1raw(tileCap * 4), t2raw(tileCap * 4);
    gpu.download(bT1, uint64_t(b) * tileCap * 16, t1raw.data(), tileCap * 16);
    gpu.download(bT2, uint64_t(b) * tileCap * 16, t2raw.data(), tileCap * 16);
    uint32_t off = 0;
    for (uint32_t k = 0; k < 3; ++k) {
      uint32_t segCnt = ctrl[CTRL_HDR + b * 3 + k];
      if (segCnt != ref[b].tiles[k].size()) {
        std::printf("  FAIL batch %u seg %u tileCount GPU=%u CPU=%zu\n", b, k, segCnt,
                    ref[b].tiles[k].size());
        ok = false;
        break;
      }
      std::vector<Tile> gt, gt2;
      gt.reserve(segCnt);
      gt2.reserve(segCnt);
      for (uint32_t t = 0; t < segCnt; ++t) {
        uint32_t idx = off + t;
        gt.push_back({t1raw[idx * 4 + 0], t1raw[idx * 4 + 1], t1raw[idx * 4 + 2], 0});
        gt2.push_back({t2raw[idx * 4 + 0], t2raw[idx * 4 + 1], t2raw[idx * 4 + 2], 0});
      }
      std::sort(gt.begin(), gt.end());
      std::sort(gt2.begin(), gt2.end());
      if (gt != ref[b].tiles[k]) {
        std::printf("  FAIL batch %u seg %u tilesW1 mismatch\n", b, k);
        if (!gt.empty()) std::printf("    first GPU tile: e=%u ps=%u cnt=%u\n", gt[0].e, gt[0].ps, gt[0].cnt);
        if (!ref[b].tiles[k].empty())
          std::printf("    first CPU tile: e=%u ps=%u cnt=%u\n", ref[b].tiles[k][0].e,
                      ref[b].tiles[k][0].ps, ref[b].tiles[k][0].cnt);
        ok = false;
        break;
      }
      if (gt2 != ref[b].tiles[k]) {
        std::printf("  FAIL batch %u seg %u tilesW2 mismatch\n", b, k);
        ok = false;
        break;
      }
      off += segCnt;
    }
  }
  (void)nPairsArr;
  std::printf("case T=%u topK=%u E=%u tileM=%u dist=%d singleBits=%d: nB=%u -> %s\n",
              T, topK, E, tileM, distMode, singleBits ? 1 : 0, ctrl[0],
              ok ? "EXACT" : "MISMATCH");
  gpu.free(bMI); gpu.free(bEO); gpu.free(bEB);
  gpu.free(bPE); gpu.free(bPT); gpu.free(bPD); gpu.free(bT1); gpu.free(bT2); gpu.free(bC);
  if (!ok) std::exit(1);
}

int main() {
  vk::Gpu gpu;
  const uint32_t E = 512, topK = 10, maxPairs = 8192, nbMax = NB_CAP, tileCap = E + maxPairs / 32 + 16;
  runCase(gpu, 64, topK, E, 32, maxPairs, nbMax, tileCap, 0, false, 1);
  runCase(gpu, 512, topK, E, 32, maxPairs, nbMax, tileCap, 0, false, 2);
  runCase(gpu, 1024, topK, E, 64, maxPairs, nbMax, tileCap, 0, false, 3);
  runCase(gpu, 4096, topK, E, 128, maxPairs, nbMax, tileCap, 0, false, 4);
  runCase(gpu, 4096, topK, E, 128, maxPairs, nbMax, tileCap, 1, false, 5);
  runCase(gpu, 4096, topK, E, 128, maxPairs, nbMax, tileCap, 2, true, 6);
  runCase(gpu, 1024, topK, 128, 64, maxPairs, nbMax, tileCap, 2, false, 7);
  std::puts("nemochonk_bucket_test: ALL PASS");
  return 0;
}
