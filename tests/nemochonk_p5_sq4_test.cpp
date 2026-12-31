// Phase 5 Slice 2 TDD test: verify quant.comp (HAD_BLOCK=512, K=3072/4096/1536/12288)
// + gemv_sq.comp (BITS=4, LANES=32) against independent FP64 CPU reference.
#include "../src/vk.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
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
static void fwht(float *x, uint32_t n) {
  for (uint32_t len = 1; len < n; len <<= 1)
    for (uint32_t i = 0; i < n; i += 2 * len)
      for (uint32_t j = 0; j < len; ++j) {
        float a = x[i + j], b = x[i + j + len];
        x[i + j] = a + b; x[i + j + len] = a - b;
      }
  float s = 1.0f / std::sqrt(float(n));
  for (uint32_t i = 0; i < n; ++i) x[i] *= s;
}

struct QuantPush {
  uint64_t x, signs, scaleIn, sel, scaleMap, tok, out_;
  uint32_t K, xStride, rowBase, rowStride, outStride;
  float beta, lb;
};
struct GemvSqPush {
  uint64_t w, a8, scaleOut, out_, sel;
  uint32_t K, rowsPerExpert, a8Stride, outStride;
};

int main() {
  vk::Gpu gpu(false, "");
  std::mt19937 rng(123);
  std::normal_distribution<float> dist(0.0f, 0.25f);

  auto test_shape = [&](uint32_t K, uint32_t N) {
    const uint32_t bits = 4u, BB = 4u * bits + 1u, blocks = K / 32u;
    std::vector<float> x(K), W(size_t(N) * K), signs(K);
    std::vector<uint16_t> signsBf(K), scBf(N);
    for (uint32_t k = 0; k < K; ++k) {
      x[k] = dist(rng);
      signs[k] = (rng() & 1u) ? 1.0f : -1.0f;
      signsBf[k] = f32_to_bf16(signs[k]);
    }
    for (auto &v : W) v = dist(rng) * 0.2f;

    // Quantize W -> rotated SQ4-G8A1S1 (matches exl3_loader.cpp quantize_sq_rot)
    std::vector<uint8_t> codes(size_t(N) * blocks * BB, 0);
    const float pmax = float((2 * 7 + 1) * 2);
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t r = 0; r < N; ++r) {
      std::vector<float> row(K);
      for (uint32_t k = 0; k < K; ++k) row[k] = W[size_t(r) * K + k] * signs[k];
      for (uint32_t k0 = 0; k0 < K; k0 += 512u) fwht(&row[k0], 512u);
      float amax = 0.0f;
      for (uint32_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(row[k]));
      uint16_t sb = f32_to_bf16(amax > 0.0f ? amax / pmax : 1.0f);
      scBf[r] = sb;
      float inv = 1.0f / bf16_to_f32(sb);
      uint8_t *d = codes.data() + size_t(r) * blocks * BB;
      for (uint32_t b = 0; b < blocks; ++b) {
        uint8_t *bp = d + size_t(b) * BB;
        uint8_t states = 0;
        for (uint32_t g = 0; g < 4u; ++g) {
          float best = 1e30f; uint32_t bst = 0; int bq[8]{};
          for (uint32_t st = 0; st < 4u; ++st) {
            float step = float(1u << (st >> 1)), off = float(st & 1u) * step, err = 0.0f;
            int qt[8];
            for (uint32_t j = 0; j < 8u; ++j) {
              float y = row[b * 32 + g * 8 + j] * inv;
              int v = std::clamp(int(std::lrintf((y - off) / (2.0f * step))), -8, 7);
              qt[j] = v;
              float df = y - (float(2 * v) * step + off);
              err += df * df;
            }
            if (err < best) { best = err; bst = st; std::memcpy(bq, qt, sizeof(bq)); }
          }
          states |= uint8_t(bst << (2u * g));
          for (uint32_t j = 0; j < 8u; ++j) {
            uint32_t e = g * 8u + j, bit = e * bits;
            uint32_t v = uint32_t(bq[j]) & 0xFu;
            uint32_t wv = v << (bit & 7u);
            bp[bit >> 3] |= uint8_t(wv & 0xFFu);
            if ((bit & 7u) + bits > 8u) bp[(bit >> 3) + 1] |= uint8_t(wv >> 8);
          }
        }
        bp[4u * bits] = states;
      }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // Exact FP64 ref W @ x
    std::vector<double> ref(N, 0.0);
    for (uint32_t r = 0; r < N; ++r) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) acc += double(W[size_t(r) * K + k]) * double(x[k]);
      ref[r] = acc;
    }

    auto bX = gpu.alloc(K * 4, "x");
    auto bSg = gpu.alloc(K * 2, "sg");
    auto bW = gpu.alloc(codes.size(), "w");
    auto bSc = gpu.alloc(N * 2, "sc");
    uint32_t a8Str = (136u + K + 15u) & ~15u;
    auto bA8 = gpu.alloc(a8Str + 64, "a8");
    auto bOut = gpu.alloc(N * 4, "out");
    gpu.upload(bX, 0, x.data(), K * 4);
    gpu.upload(bSg, 0, signsBf.data(), K * 2);
    gpu.upload(bW, 0, codes.data(), codes.size());
    gpu.upload(bSc, 0, scBf.data(), N * 2);

    auto pQ = gpu.pipeline("build-nc/spv/quant.spv", sizeof(QuantPush), {K / 16u, 0u, 0u});
    auto pG = gpu.pipeline("build-nc/spv/gemv_sq.spv", sizeof(GemvSqPush), {4u, 32u, 0u});
    gpu.begin();
    QuantPush qp{bX.address, bSg.address, 0ull, 0ull, 0ull, 0ull, bA8.address, K, K, 0u, 0u, a8Str, 0.0f, 0.0f};
    gpu.dispatch(pQ, qp, 1u, 1u, 1u);
    gpu.barrier();
    GemvSqPush gp{bW.address, bA8.address, bSc.address, bOut.address, 0ull, K, N, a8Str, N};
    gpu.dispatch(pG, gp, (N + 3u) / 4u, 1u, 1u);
    gpu.submit_wait();

    std::vector<float> got(N);
    gpu.download(bOut, 0, got.data(), N * 4);
    double dot = 0, ng = 0, nr = 0;
    for (uint32_t r = 0; r < N; ++r) { dot += got[r] * ref[r]; ng += double(got[r]) * got[r]; nr += ref[r] * ref[r]; }
    double cos = dot / std::sqrt(ng * nr);
    std::printf("SQ4 K=%5u N=%4u: cos=%.6f (1-th CPU quant %.1f ms)\n", K, N, cos, ms);
    assert(cos > 0.995);
  };

  test_shape(1536u, 256u);
  test_shape(3072u, 256u);
  test_shape(4096u, 256u);
  test_shape(12288u, 128u);
  std::puts("nemochonk_p5_sq4_test: ALL PASS");
  return 0;
}