// Phase 5 Slice 1 TDD test: multi-WG coalesced MoE router (logits + topk) vs FP64 CPU reference.
#include "../src/vk.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static uint16_t f32_to_bf16(float x) {
  uint32_t u; std::memcpy(&u, &x, 4);
  uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}
static float bf16_to_f32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f;
}
static uint16_t f32_to_f16(float x) {
  uint32_t u; std::memcpy(&u, &x, 4);
  uint32_t s = (u >> 16) & 0x8000u;
  int32_t e = int32_t((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t m = u & 0x7FFFFFu;
  if (e <= 0) return uint16_t(s);
  if (e >= 31) return uint16_t(s | 0x7C00u);
  return uint16_t(s | (uint32_t(e) << 10) | ((m + 0x1000u) >> 13));
}
static float f16_to_f32(uint16_t h) {
  uint32_t s = (uint32_t(h & 0x8000u) << 16);
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x3FFu;
  uint32_t u = 0;
  if (e == 0) { if (m == 0) u = s; else { int sh = 0; while ((m & 0x400u) == 0) { m <<= 1; sh++; } u = s | ((127 - 14 - sh) << 23) | ((m & 0x3FFu) << 13); } }
  else if (e == 31) u = s | 0x7F800000u | (m << 13);
  else u = s | ((e + 112) << 23) | (m << 13);
  float f; std::memcpy(&f, &u, 4); return f;
}

struct LogitsPush { uint64_t xIn, gateW, outLogits; uint32_t H, E; };
struct TopkPush { uint64_t logits, routerBias, outIdx, outW; uint32_t E, topK, biasInScore; float routedScale; };

int main() {
  vk::Gpu gpu(false, "");
  const uint32_t H = 3072, E = 512, topK = 10;
  const float scale = 3.16f;
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.25f);

  std::vector<float> x(H), biasF32(E);
  std::vector<uint16_t> gateF16(E * H), gateBF16(E * H);
  for (auto &v : x) v = dist(rng);
  for (auto &v : biasF32) v = dist(rng) * 0.2f;
  for (size_t i = 0; i < gateF16.size(); ++i) {
    float g = dist(rng) * 0.1f;
    gateF16[i] = f32_to_f16(g);
    gateBF16[i] = f32_to_bf16(g);
  }

  auto bX = gpu.alloc(H * 4, "x");
  auto bGF16 = gpu.alloc(gateF16.size() * 2, "gf16");
  auto bGBF16 = gpu.alloc(gateBF16.size() * 2, "gbf16");
  auto bBias = gpu.alloc(E * 4, "bias");
  auto bLogits = gpu.alloc(E * 4, "logits");
  auto bIdx = gpu.alloc(topK * 4, "idx");
  auto bW = gpu.alloc(topK * 4, "w");
  gpu.upload(bX, 0, x.data(), H * 4);
  gpu.upload(bGF16, 0, gateF16.data(), gateF16.size() * 2);
  gpu.upload(bGBF16, 0, gateBF16.data(), gateBF16.size() * 2);
  gpu.upload(bBias, 0, biasF32.data(), E * 4);

  auto pLgF16 = gpu.pipeline("build-nc/spv/nc_moe_router_logits.spv", sizeof(LogitsPush), {0u});
  auto pLgBF16 = gpu.pipeline("build-nc/spv/nc_moe_router_logits.spv", sizeof(LogitsPush), {1u});
  auto pTkF32 = gpu.pipeline("build-nc/spv/nc_moe_router_topk.spv", sizeof(TopkPush), {1u});

  auto check = [&](const char *label, const vk::Pipeline &pLg, const vk::Buffer &bG,
                   const std::vector<uint16_t> &gCpu, bool isBf16, uint32_t biasInScore) {
    gpu.begin();
    LogitsPush lp{bX.address, bG.address, bLogits.address, H, E};
    gpu.dispatch(pLg, lp, E, 1u, 1u);
    gpu.barrier();
    TopkPush tp{bLogits.address, bBias.address, bIdx.address, bW.address, E, topK, biasInScore, scale};
    gpu.dispatch(pTkF32, tp, 1u, 1u, 1u);
    gpu.submit_wait();

    std::vector<float> gotL(E), gotW(topK);
    std::vector<uint32_t> gotI(topK);
    gpu.download(bLogits, 0, gotL.data(), E * 4);
    gpu.download(bIdx, 0, gotI.data(), topK * 4);
    gpu.download(bW, 0, gotW.data(), topK * 4);

    // Independent FP64 CPU reference
    std::vector<double> refL(E), refS(E);
    std::vector<std::pair<double, uint32_t>> cand(E);
    double maxLgErr = 0.0;
    for (uint32_t e = 0; e < E; ++e) {
      double acc = 0.0;
      for (uint32_t d = 0; d < H; ++d) {
        double gv = isBf16 ? double(bf16_to_f32(gCpu[e * H + d])) : double(f16_to_f32(gCpu[e * H + d]));
        acc += double(x[d]) * gv;
      }
      refL[e] = acc;
      maxLgErr = std::max(maxLgErr, std::fabs(double(gotL[e]) - acc));
      double sc = 1.0 / (1.0 + std::exp(-acc));
      refS[e] = sc;
      cand[e] = {(biasInScore ? sc : acc) + double(biasF32[e]), e};
    }
    std::sort(cand.begin(), cand.end(), [](auto &a, auto &b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    double wsum = 0.0;
    for (uint32_t k = 0; k < topK; ++k) wsum += refS[cand[k].second];
    double maxWErr = 0.0;
    for (uint32_t k = 0; k < topK; ++k) {
      assert(gotI[k] == cand[k].second);
      double rw = refS[cand[k].second] / std::max(wsum, 1e-20) * double(scale);
      maxWErr = std::max(maxWErr, std::fabs(double(gotW[k]) - rw));
    }
    std::printf("%s: max_logit_err=%.3e idx=EXACT max_w_err=%.3e\n", label, maxLgErr, maxWErr);
    assert(maxLgErr < 5e-5 && maxWErr < 5e-5);
  };

  check("F16 gate, F32 bias=score", pLgF16, bGF16, gateF16, false, 1u);
  check("F16 gate, F32 bias=logit", pLgF16, bGF16, gateF16, false, 0u);
  check("BF16 gate, F32 bias=score", pLgBF16, bGBF16, gateBF16, true, 1u);
  std::puts("nemochonk_p5_test (Slice 1 router): ALL PASS");
  return 0;
}