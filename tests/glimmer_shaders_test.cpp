#include "../src/vk.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>

static uint16_t f32_to_bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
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
static float f16_to_f32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) u = sign;
    else {
      float f = std::ldexp(float(mant), -24);
      return (sign ? -f : f);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static void fwht_inplace(double *a, uint32_t n) {
  for (uint32_t len = 1; len < n; len <<= 1) {
    for (uint32_t i = 0; i < n; i += len * 2) {
      for (uint32_t j = 0; j < len; ++j) {
        double u = a[i + j], v = a[i + j + len];
        a[i + j] = u + v;
        a[i + j + len] = u - v;
      }
    }
  }
  double inv = 1.0 / std::sqrt(double(n));
  for (uint32_t i = 0; i < n; ++i) a[i] *= inv;
}

// Independent CPU reference for EXL3 mul1 matrix decode
static std::vector<double> cpu_decode_exl3(const std::vector<uint32_t> &trellis,
                                           const std::vector<uint16_t> &suh,
                                           const std::vector<uint16_t> &svh,
                                           uint32_t N, uint32_t K, uint32_t bits) {
  const bool isHalf = (bits == 25u || bits == 35u);
  const uint32_t KA = (bits == 25u) ? 2u : 3u;
  const uint32_t words = isHalf ? (4u * (2u * KA + 1u)) : (bits * 8u);
  const uint32_t KT = K / 16u, NT = N / 16u;
  uint32_t i0Tab[256], i1Tab[256], s0Tab[256], kTab[256], nTab[256];
  for (uint32_t t = 0; t < 256u; ++t) {
    uint32_t b1 = isHalf ? (((t / 2u) * (2u * KA + 1u) + ((t & 1u) ? (2u * KA + 1u) : KA) + 128u * (2u * KA + 1u)))
                         : ((t + 257u) * bits);
    uint32_t b0 = b1 - 16u;
    i0Tab[t] = (b0 >> 5) % words;
    i1Tab[t] = ((b1 - 1u) >> 5) % words;
    s0Tab[t] = (0u - b1) & 31u;
    uint32_t lane = t >> 3, j = t & 7;
    uint32_t m = lane & 3, col0 = lane >> 2;
    nTab[t] = col0 + ((j >> 2) * 8u);
    kTab[t] = (m * 2u) + (j & 1u) + (((j >> 1) & 1u) * 8u);
  }
  const double k_inv = 0.00676727294921875;
  const double k_bias = -10.3828125;
  std::vector<double> Wkn(size_t(K) * N);
  for (uint32_t kt = 0; kt < KT; ++kt) {
    for (uint32_t nt = 0; nt < NT; ++nt) {
      const uint32_t *ptr = trellis.data() + (size_t(kt) * NT + nt) * words;
      for (uint32_t t = 0; t < 256u; ++t) {
        uint64_t merged = (uint64_t(ptr[i0Tab[t]]) << 32) | uint64_t(ptr[i1Tab[t]]);
        uint32_t s = uint32_t((merged >> s0Tab[t]) & 0xFFFFu);
        uint32_t h = (s & 0xFFFFu) * 0x83DCD12Du;
        uint32_t bsum = (h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + ((h >> 24) & 0xFFu);
        double w = k_inv * double(1024u + bsum) + k_bias;
        Wkn[size_t(kt * 16u + kTab[t]) * N + (nt * 16u + nTab[t])] = w;
      }
    }
  }
  for (uint32_t k = 0; k < K; ++k) {
    double *row = &Wkn[size_t(k) * N];
    for (uint32_t n0 = 0; n0 < N; n0 += 128u) fwht_inplace(row + n0, 128u);
    for (uint32_t n = 0; n < N; ++n) row[n] *= f16_to_f32(svh[n]);
  }
  std::vector<double> Wnk(size_t(N) * K);
  for (uint32_t k = 0; k < K; ++k)
    for (uint32_t n = 0; n < N; ++n) Wnk[size_t(n) * K + k] = Wkn[size_t(k) * N + n];
  for (uint32_t n = 0; n < N; ++n) {
    double *row = &Wnk[size_t(n) * K];
    for (uint32_t k0 = 0; k0 < K; k0 += 128u) fwht_inplace(row + k0, 128u);
    for (uint32_t k = 0; k < K; ++k) row[k] *= f16_to_f32(suh[k]);
  }
  return Wnk;
}

static void test_exl3_gemv_and_gemm(vk::Gpu &gpu, const std::filesystem::path &spv) {
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  struct QPush { uint64_t x, suh, out_; uint32_t K, xStride, outStride, pad_; };
  struct VPush { uint64_t trellis, a_rec, svh, out_, sel; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
  struct MPush { uint64_t trellis, a_rec, svh, out_, cnt, off, tiles; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };

  auto pQuant = gpu.pipeline(spv / "glimmer_exl3_quant.spv", sizeof(QPush), {0u, 0u, 1u});

  for (uint32_t bits : {2u, 25u, 3u, 35u, 4u, 6u}) {
    const uint32_t K = (bits == 2u) ? 6656u : 512u; // also tests large K=6656!
    const uint32_t N = 256u;
    const uint32_t T = 16u;
    const uint32_t words = (bits == 25u) ? 20u : ((bits == 35u) ? 28u : (bits * 8u));
    std::vector<uint32_t> tr((K / 16u) * (N / 16u) * words);
    for (auto &w : tr) w = rng();
    std::vector<uint16_t> suh(K), svh(N);
    for (uint32_t i = 0; i < K; ++i) suh[i] = f32_to_f16((rng() & 1) ? 0.5f : -0.5f);
    for (uint32_t i = 0; i < N; ++i) svh[i] = f32_to_f16((rng() & 1) ? 0.75f : -0.75f);
    std::vector<float> X(T * K);
    for (auto &v : X) v = dist(rng);

    auto W = cpu_decode_exl3(tr, suh, svh, N, K, bits);
    std::vector<double> ref(T * N, 0.0);
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t n = 0; n < N; ++n) {
        double s = 0.0;
        for (uint32_t k = 0; k < K; ++k) s += W[size_t(n) * K + k] * double(X[t * K + k]);
        ref[t * N + n] = s;
      }

    const uint32_t aStrideB = 16u + 2u * K;
    auto bTr = gpu.alloc(tr.size() * 4, "tr");
    auto bSuh = gpu.alloc(suh.size() * 2, "suh");
    auto bSvh = gpu.alloc(svh.size() * 2, "svh");
    auto bX = gpu.alloc(X.size() * 4, "x");
    auto bRec = gpu.alloc(size_t(T) * aStrideB, "rec");
    auto bOutV = gpu.alloc(N * 4, "outV");
    auto bOutM = gpu.alloc(T * N * 4, "outM");
    auto bCnt = gpu.alloc(4, "cnt");
    auto bOff = gpu.alloc(4, "off");
    gpu.upload(bTr, 0, tr.data(), tr.size() * 4);
    gpu.upload(bSuh, 0, suh.data(), suh.size() * 2);
    gpu.upload(bSvh, 0, svh.data(), svh.size() * 2);
    gpu.upload(bX, 0, X.data(), X.size() * 4);
    uint32_t cntVal = T, offVal = 0;
    gpu.upload(bCnt, 0, &cntVal, 4);
    gpu.upload(bOff, 0, &offVal, 4);

    uint32_t nWaves = (bits == 5u || bits == 6u) ? 2u : 1u;
    auto pGemv = gpu.pipeline(spv / "exl3_gemv.spv", sizeof(VPush), {bits, 1u, 0u, nWaves});
    auto pGemm = gpu.pipeline(spv / "exl3_gemm.spv", sizeof(MPush), {bits, 64u, 0u});

    gpu.begin();
    QPush qp{bX.address, bSuh.address, bRec.address, K, K, aStrideB, 0u};
    gpu.dispatch(pQuant, qp, T, 1, 1);
    gpu.barrier();
    VPush vp{bTr.address, bRec.address, bSvh.address, bOutV.address, 0, K, N, 0, aStrideB, N, 0};
    gpu.dispatch(pGemv, vp, N / 128u, 1, 1);
    MPush mp{bTr.address, bRec.address, bSvh.address, bOutM.address, bCnt.address, bOff.address, 0, K, N, 0, aStrideB, N, 0};
    gpu.dispatch(pGemm, mp, N / 128u, 1, 1);
    gpu.submit_wait();

    std::vector<float> outV(N), outM(T * N);
    gpu.download(bOutV, 0, outV.data(), N * 4);
    gpu.download(bOutM, 0, outM.data(), T * N * 4);

    double maxErrV = 0.0, refNormV = 0.0;
    for (uint32_t n = 0; n < N; ++n) {
      maxErrV = std::max(maxErrV, std::fabs(double(outV[n]) - ref[n]));
      refNormV = std::max(refNormV, std::fabs(ref[n]));
    }
    double maxErrM = 0.0, refNormM = 0.0;
    for (uint32_t i = 0; i < T * N; ++i) {
      maxErrM = std::max(maxErrM, std::fabs(double(outM[i]) - ref[i]));
      refNormM = std::max(refNormM, std::fabs(ref[i]));
    }
    double relV = maxErrV / std::max(1.0, refNormV);
    double relM = maxErrM / std::max(1.0, refNormM);
    float recHdr[4] = {};
    gpu.download(bRec, 0, recHdr, 16);
    std::printf("EXL3 bits=%u K=%u: q1=%.6f q2=%.6f sum=%.4f | GEMV rel=%.6f (v0=%.4f ref0=%.4f) | GEMM rel=%.6f (m0=%.4f)\n",
                bits, K, recHdr[0], recHdr[1], recHdr[2], relV, outV[0], ref[0], relM, outM[0]);
    std::fflush(stdout);
    assert(relV < 0.005);
    assert(relM < 0.03); // GEMM uses 8-bit mul1 codebook + 1-pass INT8 activation

    gpu.free(bTr); gpu.free(bSuh); gpu.free(bSvh); gpu.free(bX);
    gpu.free(bRec); gpu.free(bOutV); gpu.free(bOutM); gpu.free(bCnt); gpu.free(bOff);
  }
}

static void test_attention_and_norms(vk::Gpu &gpu, const std::filesystem::path &spv) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  const uint32_t nh = 32, nkv = 2, hd = 128, T = 6, nSplits = 2;
  std::vector<float> qIn(T * nh * hd), kIn(T * nkv * hd), vIn(T * nkv * hd), gate(T * nh * hd);
  for (auto &v : qIn) v = dist(rng);
  for (auto &v : kIn) v = dist(rng);
  for (auto &v : vIn) v = dist(rng);
  for (auto &v : gate) v = dist(rng);

  struct PrepPush { uint64_t qIn, kIn, vIn, qOut, kc, vc; uint32_t nh, nkv, pos0, kvStride, swaWindow; float eps, qkScale, ropeTheta; };
  struct SplitPush { uint64_t qIn, kc, vc, pOut, pML; uint32_t nh, nkv, pos0, kvStride, swaWindow, nSplits; float scale; };
  struct MergePush { uint64_t pOut, pML, gate, out_; uint32_t nh, nSplits; };

  auto pPrep  = gpu.pipeline(spv / "glimmer_attn_prep.spv", sizeof(PrepPush));
  auto pSplit = gpu.pipeline(spv / "glimmer_attn_split.spv", sizeof(SplitPush));
  auto pMerge = gpu.pipeline(spv / "glimmer_attn_merge.spv", sizeof(MergePush));

  for (int mode = 0; mode < 2; ++mode) {
    const uint32_t swaW = (mode == 0) ? 4u : 0u;
    const float theta = (mode == 0) ? 500000.0f : 0.0f;
    const uint32_t kvStride = (mode == 0) ? swaW : 16u;
    const float eps = 1e-5f, qkScale = 3.87f, smScale = 1.0f / std::sqrt(128.0f);

    // CPU reference
    std::vector<double> qRef(T * nh * hd), kRef(T * nkv * hd);
    auto rms_rope = [&](const float *src, double *dst, uint32_t pos, float sc) {
      double s = 0.0;
      for (uint32_t d = 0; d < hd; ++d) s += double(src[d]) * double(src[d]);
      double inv = 1.0 / std::sqrt(s / 128.0 + eps);
      double tmp[128];
      for (uint32_t d = 0; d < hd; ++d) tmp[d] = double(src[d]) * inv * sc;
      if (theta > 0.0f) {
        for (uint32_t d = 0; d < 64; ++d) {
          double ang = double(pos) * std::pow(double(theta), -double(d) / 64.0);
          double cs = std::cos(ang), sn = std::sin(ang);
          dst[d] = tmp[d] * cs - tmp[d + 64] * sn;
          dst[d + 64] = tmp[d + 64] * cs + tmp[d] * sn;
        }
      } else {
        for (uint32_t d = 0; d < hd; ++d) dst[d] = tmp[d];
      }
    };
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < nh; ++h) rms_rope(&qIn[(t * nh + h) * hd], &qRef[(t * nh + h) * hd], t, qkScale);
      for (uint32_t h = 0; h < nkv; ++h) rms_rope(&kIn[(t * nkv + h) * hd], &kRef[(t * nkv + h) * hd], t, 1.0f);
    }

    // Run GPU token-by-token (tests SWA ring overwrite accurately!)
    auto bQ = gpu.alloc(qIn.size() * 4, "q"), bK = gpu.alloc(kIn.size() * 4, "k"), bV = gpu.alloc(vIn.size() * 4, "v");
    auto bG = gpu.alloc(gate.size() * 4, "g"), bQOut = gpu.alloc(nh * hd * 4, "qOut");
    auto bKC = gpu.alloc(size_t(nkv) * kvStride * hd * 2, "kc"), bVC = gpu.alloc(size_t(nkv) * kvStride * hd * 2, "vc");
    auto bPOut = gpu.alloc(size_t(nh) * nSplits * hd * 4, "pOut"), bPML = gpu.alloc(size_t(nh) * nSplits * 8, "pML");
    auto bOut = gpu.alloc(nh * hd * 4, "out");
    gpu.upload(bQ, 0, qIn.data(), qIn.size() * 4);
    gpu.upload(bK, 0, kIn.data(), kIn.size() * 4);
    gpu.upload(bV, 0, vIn.data(), vIn.size() * 4);
    gpu.upload(bG, 0, gate.data(), gate.size() * 4);

    double maxErr = 0.0;
    for (uint32_t t = 0; t < T; ++t) {
      gpu.begin();
      PrepPush pp{bQ.address + uint64_t(t) * nh * hd * 4, bK.address + uint64_t(t) * nkv * hd * 4,
                  bV.address + uint64_t(t) * nkv * hd * 4, bQOut.address, bKC.address, bVC.address,
                  nh, nkv, t, kvStride, swaW, eps, qkScale, theta};
      gpu.dispatch(pPrep, pp, nh + 2 * nkv, 1, 1);
      gpu.barrier();
      SplitPush sp{bQOut.address, bKC.address, bVC.address, bPOut.address, bPML.address,
                   nh, nkv, t, kvStride, swaW, nSplits, smScale};
      gpu.dispatch(pSplit, sp, nSplits, nh, 1);
      gpu.barrier();
      MergePush mp{bPOut.address, bPML.address, bG.address + uint64_t(t) * nh * hd * 4, bOut.address, nh, nSplits};
      gpu.dispatch(pMerge, mp, nh, 1, 1);
      gpu.submit_wait();

      std::vector<float> got(nh * hd);
      gpu.download(bOut, 0, got.data(), nh * hd * 4);

      uint32_t k0 = (swaW > 0 && t + 1 > swaW) ? (t + 1 - swaW) : 0u;
      for (uint32_t h = 0; h < nh; ++h) {
        uint32_t kvh = h / (nh / nkv);
        std::vector<double> scores;
        double m = -1e30;
        for (uint32_t kp = k0; kp <= t; ++kp) {
          double dsum = 0.0;
          for (uint32_t d = 0; d < hd; ++d) dsum += qRef[(t * nh + h) * hd + d] * kRef[(kp * nkv + kvh) * hd + d];
          double sc = dsum * smScale;
          scores.push_back(sc);
          m = std::max(m, sc);
        }
        double denom = 0.0;
        for (auto &sc : scores) { sc = std::exp(sc - m); denom += sc; }
        for (uint32_t d = 0; d < hd; ++d) {
          double acc = 0.0;
          for (uint32_t i = 0; i < scores.size(); ++i)
            acc += (scores[i] / denom) * double(vIn[((k0 + i) * nkv + kvh) * hd + d]);
          double g = gate[(t * nh + h) * hd + d];
          double expect = acc / (1.0 + std::exp(-g));
          maxErr = std::max(maxErr, std::fabs(double(got[h * hd + d]) - expect));
        }
      }
    }
    std::printf("Glimmer Attn mode=%s: maxAbsErr=%.6f\n", mode == 0 ? "SWA+RoPE" : "Global+NoPE", maxErr);
    assert(maxErr < 0.003);
    gpu.free(bQ); gpu.free(bK); gpu.free(bV); gpu.free(bG); gpu.free(bQOut);
    gpu.free(bKC); gpu.free(bVC); gpu.free(bPOut); gpu.free(bPML); gpu.free(bOut);
  }

  // Test glimmer_postnorm_add + glimmer_logit_cap
  {
    const uint32_t N = 512;
    std::vector<float> x(N), br(N);
    std::vector<uint16_t> w(N);
    for (uint32_t i = 0; i < N; ++i) { x[i] = dist(rng); br[i] = dist(rng); w[i] = f32_to_bf16(dist(rng)); }
    auto bX = gpu.alloc(N * 4, "x"), bB = gpu.alloc(N * 4, "b"), bW = gpu.alloc(N * 2, "w");
    gpu.upload(bX, 0, x.data(), N * 4); gpu.upload(bB, 0, br.data(), N * 4); gpu.upload(bW, 0, w.data(), N * 2);
    struct PnPush { uint64_t x, br, w; uint32_t n, offset; float eps; };
    auto pPn = gpu.pipeline(spv / "glimmer_postnorm_add.spv", sizeof(PnPush));
    gpu.begin();
    PnPush pp{bX.address, bB.address, bW.address, N, 1u, 1e-8f};
    gpu.dispatch(pPn, pp, 1, 1, 1);
    gpu.submit_wait();
    std::vector<float> got(N);
    gpu.download(bX, 0, got.data(), N * 4);
    double s = 0.0;
    for (uint32_t i = 0; i < N; ++i) s += double(br[i]) * double(br[i]);
    double inv = 1.0 / std::sqrt(s / N + 1e-8);
    double maxE = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
      double expv = double(x[i]) + double(br[i]) * inv * (double(bf16_to_f32(w[i])) + 1.0);
      maxE = std::max(maxE, std::fabs(double(got[i]) - expv));
    }
    std::printf("Glimmer PostNorm+Add: maxAbsErr=%.7f\n", maxE);
    assert(maxE < 1e-5);
    gpu.free(bX); gpu.free(bB); gpu.free(bW);
  }
  {
    const uint32_t N = 256, valid = 200;
    std::vector<float> x(N);
    for (uint32_t i = 0; i < N; ++i) x[i] = dist(rng) * 100.0f;
    auto bX = gpu.alloc(N * 4, "x");
    gpu.upload(bX, 0, x.data(), N * 4);
    struct CapPush { uint64_t x; uint32_t n, valid; float scale, cap; };
    auto pCap = gpu.pipeline(spv / "glimmer_logit_cap.spv", sizeof(CapPush));
    float sc = float(1.0 / std::sqrt(26.0)), cap = 20.0f;
    gpu.begin();
    CapPush cp{bX.address, N, valid, sc, cap};
    gpu.dispatch(pCap, cp, (N + 255) / 256, 1, 1);
    gpu.submit_wait();
    std::vector<float> got(N);
    gpu.download(bX, 0, got.data(), N * 4);
    double maxE = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
      if (i < valid) {
        double expv = cap * std::tanh((double(x[i]) * sc) / cap);
        maxE = std::max(maxE, std::fabs(double(got[i]) - expv));
      } else {
        assert(got[i] < -1e20f);
      }
    }
    std::printf("Glimmer LogitCap: maxAbsErr=%.7f\n", maxE);
    assert(maxE < 1e-4);
    gpu.free(bX);
  }
}

int main() {
  vk::Gpu gpu(false);
  std::filesystem::path spv = "build/spv";
  test_exl3_gemv_and_gemm(gpu, spv);
  test_attention_and_norms(gpu, spv);
  std::printf("PASS glimmer_shaders_test\n");
  return 0;
}