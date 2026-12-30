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

  for (uint32_t bits : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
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
    struct BPush { uint64_t trellis, a_rec, svh, out_; uint32_t K, N, aStrideB, outStride, outColOff, T; };
    auto pGemvB = gpu.pipeline(spv / "glimmer_exl3_gemv_b.spv", sizeof(BPush), {bits, 16u, 0u});
    auto bOutB = gpu.alloc(T * N * 4, "outB");

    gpu.begin();
    QPush qp{bX.address, bSuh.address, bRec.address, K, K, aStrideB, 0u};
    gpu.dispatch(pQuant, qp, T, 1, 1);
    gpu.barrier();
    VPush vp{bTr.address, bRec.address, bSvh.address, bOutV.address, 0, K, N, 0, aStrideB, N, 0};
    gpu.dispatch(pGemv, vp, N / 128u, 1, 1);
    MPush mp{bTr.address, bRec.address, bSvh.address, bOutM.address, bCnt.address, bOff.address, 0, K, N, 0, aStrideB, N, 0};
    gpu.dispatch(pGemm, mp, N / 128u, 1, 1);
    BPush bp{bTr.address, bRec.address, bSvh.address, bOutB.address, K, N, aStrideB, N, 0, T};
    gpu.dispatch(pGemvB, bp, N / 128u, 1, 1);
    gpu.submit_wait();

    std::vector<float> outV(N), outM(T * N), outB(T * N);
    gpu.download(bOutB, 0, outB.data(), T * N * 4);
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
    double maxErrB = 0.0;
    for (uint32_t i = 0; i < T * N; ++i) maxErrB = std::max(maxErrB, std::fabs(double(outB[i]) - ref[i]));
    double relB = maxErrB / std::max(1.0, refNormM);
    float recHdr[4] = {};
    gpu.download(bRec, 0, recHdr, 16);
    std::printf("EXL3 bits=%u K=%u: q1=%.6f q2=%.6f sum=%.4f | GEMV rel=%.6f | GEMM rel=%.6f | GEMV_B rel=%.6f (b0=%.4f ref0=%.4f)\n",
                bits, K, recHdr[0], recHdr[1], recHdr[2], relV, relM, relB, outB[0], ref[0]);
    std::fflush(stdout);
    assert(relV < 0.005);
    assert(relM < 0.03); // GEMM uses 8-bit mul1 codebook + 1-pass INT8 activation
    assert(relB < 0.03);

    gpu.free(bTr); gpu.free(bSuh); gpu.free(bSvh); gpu.free(bX);
    gpu.free(bRec); gpu.free(bOutV); gpu.free(bOutM); gpu.free(bOutB); gpu.free(bCnt); gpu.free(bOff);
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

  struct PrepPush { uint64_t qIn, kIn, vIn, qOut, kc, vc, treeDepths; uint32_t nh, nkv, pos0, kvStride, swaWindow; float eps, qkScale, ropeTheta; };
  struct SplitPush { uint64_t qIn, kc, vc, pOut, pML, treeMaskAddr; uint32_t nh, nkv, pos0, kvStride, swaWindow, nSplits; float scale; };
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
                  bV.address + uint64_t(t) * nkv * hd * 4, bQOut.address, bKC.address, bVC.address, 0ull,
                  nh, nkv, t, kvStride, swaW, eps, qkScale, theta};
      gpu.dispatch(pPrep, pp, nh + 2 * nkv, 1, 1);
      gpu.barrier();
      SplitPush sp{bQOut.address, bKC.address, bVC.address, bPOut.address, bPML.address, 0ull,
                   nh, nkv, t, kvStride, swaW, nSplits, smScale};
      gpu.dispatch(pSplit, sp, nSplits, nkv * ((nh / nkv + 7u) / 8u), 1);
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
  // Test glimmer_norm_quant (N_OUT=2, RESIDUAL=0) vs rmsnorm + glimmer_exl3_quant
  {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const uint32_t K = 6656u, T = 4u, aStrideB = 16u + K;
    std::vector<float> X(T * K);
    std::vector<uint16_t> wn(K), s0(K), s1(K);
    for (auto &v : X) v = dist(rng);
    for (uint32_t i = 0; i < K; ++i) {
      wn[i] = f32_to_bf16(dist(rng) * 0.2f);
      s0[i] = f32_to_f16((rng() & 1) ? 0.5f : -0.5f);
      s1[i] = f32_to_f16((rng() & 1) ? 0.75f : -0.75f);
    }
    auto bX = gpu.alloc(X.size() * 4, "x"), bWn = gpu.alloc(K * 2, "wn");
    auto bXn = gpu.alloc(X.size() * 4, "xn");
    auto bS0 = gpu.alloc(K * 2, "s0"), bS1 = gpu.alloc(K * 2, "s1");
    auto bRef0 = gpu.alloc(size_t(T) * aStrideB, "r0"), bRef1 = gpu.alloc(size_t(T) * aStrideB, "r1");
    auto bGot0 = gpu.alloc(size_t(T) * aStrideB, "g0"), bGot1 = gpu.alloc(size_t(T) * aStrideB, "g1");
    gpu.upload(bX, 0, X.data(), X.size() * 4);
    gpu.upload(bWn, 0, wn.data(), K * 2);
    gpu.upload(bS0, 0, s0.data(), K * 2);
    gpu.upload(bS1, 0, s1.data(), K * 2);

    struct RmsP { uint64_t x, w, y, r; uint32_t n, off; float eps; };
    struct QP { uint64_t x, suh, out_; uint32_t K, xStride, outStride, pad_; };
    struct NQP { uint64_t x, wn, s0, s1, s2, s3, o0, o1, o2, o3; uint32_t K, outStride, off; float eps; };
    auto pRms = gpu.pipeline(spv / "rmsnorm.spv", sizeof(RmsP), {0u, 0u, 0u});
    auto pQ   = gpu.pipeline(spv / "glimmer_exl3_quant.spv", sizeof(QP), {0u, 0u, 0u});
    auto pNQ  = gpu.pipeline(spv / "glimmer_norm_quant.spv", sizeof(NQP), {2u, 0u});

    gpu.begin();
    RmsP rp{bX.address, bWn.address, bXn.address, 0ull, K, 1u, 1e-5f};
    gpu.dispatch(pRms, rp, T, 1, 1);
    gpu.barrier();
    QP qp0{bXn.address, bS0.address, bRef0.address, K, K, aStrideB, 0u};
    QP qp1{bXn.address, bS1.address, bRef1.address, K, K, aStrideB, 0u};
    gpu.dispatch(pQ, qp0, T, 1, 1);
    gpu.dispatch(pQ, qp1, T, 1, 1);
    NQP nqp{bX.address, bWn.address, bS0.address, bS1.address, 0ull, 0ull,
            bGot0.address, bGot1.address, 0ull, 0ull, K, aStrideB, 1u, 1e-5f};
    gpu.dispatch(pNQ, nqp, T, 1, 1);
    gpu.submit_wait();

    std::vector<uint8_t> r0(T * aStrideB), g0(T * aStrideB), r1(T * aStrideB), g1(T * aStrideB);
    gpu.download(bRef0, 0, r0.data(), r0.size()); gpu.download(bGot0, 0, g0.data(), g0.size());
    gpu.download(bRef1, 0, r1.data(), r1.size()); gpu.download(bGot1, 0, g1.data(), g1.size());
    int maxDiff = 0;
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t k = 0; k < K; ++k) {
        maxDiff = std::max(maxDiff, std::abs(int(int8_t(r0[t*aStrideB+16+k])) - int(int8_t(g0[t*aStrideB+16+k]))));
        maxDiff = std::max(maxDiff, std::abs(int(int8_t(r1[t*aStrideB+16+k])) - int(int8_t(g1[t*aStrideB+16+k]))));
      }
    }
    std::printf("Glimmer Norm+Quant2 (K=6656, T=4): maxInt8Diff=%d\n", maxDiff);
    assert(maxDiff <= 1);
    gpu.free(bX); gpu.free(bWn); gpu.free(bXn); gpu.free(bS0); gpu.free(bS1);
    gpu.free(bRef0); gpu.free(bRef1); gpu.free(bGot0); gpu.free(bGot1);
  }
  // Test glimmer_dflash_x_i8 + glimmer_dflash_i8gemm (M=16, N=256, K=512)
  {
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const uint32_t M = 16u, N = 256u, K = 512u;
    std::vector<float> X(M * K), Wf(N * K), wSc(N);
    std::vector<int8_t> Wq(N * K);
    for (auto &v : X) v = dist(rng);
    for (uint32_t n = 0; n < N; ++n) {
      float mx = 0.0f;
      for (uint32_t k = 0; k < K; ++k) { Wf[n*K+k] = dist(rng); mx = std::max(mx, std::fabs(Wf[n*K+k])); }
      wSc[n] = std::max(mx, 1e-12f) / 127.0f;
      for (uint32_t k = 0; k < K; ++k) Wq[n*K+k] = int8_t(std::clamp<int>(int(std::lrint(Wf[n*K+k] / wSc[n])), -127, 127));
    }
    auto bX = gpu.alloc(X.size()*4, "x"), bXq = gpu.alloc(M*K, "xq"), bXs = gpu.alloc(M*4, "xs");
    auto bWq = gpu.alloc(N*K, "wq"), bWs = gpu.alloc(N*4, "ws"), bY = gpu.alloc(M*N*4, "y");
    gpu.upload(bX, 0, X.data(), X.size()*4);
    gpu.upload(bWq, 0, Wq.data(), Wq.size());
    gpu.upload(bWs, 0, wSc.data(), wSc.size()*4);
    struct XQPush { uint64_t x, xq, xs; uint32_t K, pad; };
    struct I8Push { uint64_t xq, xs, wq, ws, y; uint32_t M, N, K, yStride; };
    auto pXQ = gpu.pipeline(spv / "glimmer_dflash_x_i8.spv", sizeof(XQPush));
    auto pI8 = gpu.pipeline(spv / "glimmer_dflash_i8gemm.spv", sizeof(I8Push));
    gpu.begin();
    XQPush xp{bX.address, bXq.address, bXs.address, K, 0u};
    gpu.dispatch(pXQ, xp, M, 1, 1);
    gpu.barrier();
    I8Push ip{bXq.address, bXs.address, bWq.address, bWs.address, bY.address, M, N, K, N};
    gpu.dispatch(pI8, ip, N / 64u, 1, 1);
    gpu.submit_wait();
    std::vector<float> got(M * N);
    gpu.download(bY, 0, got.data(), got.size()*4);
    double maxE = 0.0, refN = 0.0;
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t n = 0; n < N; ++n) {
        double r = 0.0;
        for (uint32_t k = 0; k < K; ++k) r += double(X[m*K+k]) * double(Wf[n*K+k]);
        maxE = std::max(maxE, std::fabs(double(got[m*N+n]) - r));
        refN = std::max(refN, std::fabs(r));
      }
    double rel = maxE / std::max(1.0, refN);
    std::printf("DFlash INT8 WMMA (16x256x512): relErr=%.6f\n", rel);
    assert(rel < 0.015);
    gpu.free(bX); gpu.free(bXq); gpu.free(bXs); gpu.free(bWq); gpu.free(bWs); gpu.free(bY);
  }
  // Test PASTree attention (branching 5-node tree: 0->{1,2}, 1->3, 2->4) vs exact linear path [0,2,4]!
  {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const uint32_t nh = 32, nkv = 2, hd = 128, T = 5, kvStride = 32, swaW = 32;
    const float eps = 1e-5f, qkScale = 3.87f, theta = 500000.0f, smScale = 1.0f / std::sqrt(128.0f);
    std::vector<float> qIn(T*nh*hd), kIn(T*nkv*hd), vIn(T*nkv*hd), gate(T*nh*hd);
    for (auto &v : qIn) v = dist(rng);
    for (auto &v : kIn) v = dist(rng);
    for (auto &v : vIn) v = dist(rng);
    for (auto &v : gate) v = dist(rng);

    struct PP { uint64_t qIn, kIn, vIn, qOut, kc, vc, treeDepths; uint32_t nh, nkv, pos0, kvStride, swaWindow; float eps, qkScale, ropeTheta; };
    struct SP { uint64_t qIn, kc, vc, pOut, pML, treeMaskAddr; uint32_t nh, nkv, pos0, kvStride, swaWindow, nSplits; float scale; };
    struct MP { uint64_t pOut, pML, gate, out_; uint32_t nh, nSplits; };
    auto pPrep = gpu.pipeline(spv / "glimmer_attn_prep.spv", sizeof(PP));
    auto pSplit = gpu.pipeline(spv / "glimmer_attn_split.spv", sizeof(SP));
    auto pMerge = gpu.pipeline(spv / "glimmer_attn_merge.spv", sizeof(MP));

    // Tree: 0(d=0), 1(p=0,d=1), 2(p=0,d=1), 3(p=1,d=2), 4(p=2,d=2)
    uint8_t depthsArr[5] = { 0, 1, 1, 2, 2 };
    uint32_t masks[5] = { 0x0001u, 0x0003u, 0x0005u, 0x000Bu, 0x0015u };
    auto bDepth = gpu.alloc(32, "tdepth");
    gpu.upload(bDepth, 0, depthsArr, sizeof(depthsArr));
    uint64_t depths = bDepth.address;

    auto bQ = gpu.alloc(qIn.size()*4, "tq"), bK = gpu.alloc(kIn.size()*4, "tk"), bV = gpu.alloc(vIn.size()*4, "tv");
    auto bG = gpu.alloc(gate.size()*4, "tg"), bQO = gpu.alloc(T*nh*hd*4, "tqo");
    auto bKC = gpu.alloc(nkv*kvStride*hd*2, "tkc"), bVC = gpu.alloc(nkv*kvStride*hd*2, "tvc");
    auto bPO = gpu.alloc(T*nh*hd*4, "tpo"), bPML = gpu.alloc(T*nh*8, "tpml"), bOut = gpu.alloc(T*nh*hd*4, "tout");
    auto bMask = gpu.alloc(128, "tmask");
    gpu.upload(bQ, 0, qIn.data(), qIn.size()*4); gpu.upload(bK, 0, kIn.data(), kIn.size()*4);
    gpu.upload(bV, 0, vIn.data(), vIn.size()*4); gpu.upload(bG, 0, gate.data(), gate.size()*4);
    gpu.upload(bMask, 0, masks, sizeof(masks));

    gpu.begin();
    PP pp{bQ.address, bK.address, bV.address, bQO.address, bKC.address, bVC.address, depths,
          nh, nkv, 0u, kvStride, swaW, eps, qkScale, theta};
    gpu.dispatch(pPrep, pp, nh + 2*nkv, T, 1);
    gpu.barrier();
    SP sp{bQO.address, bKC.address, bVC.address, bPO.address, bPML.address, bMask.address,
          nh, nkv, 0u, kvStride, swaW, 1u, smScale};
    gpu.dispatch(pSplit, sp, 1u, nkv * ((nh/nkv + 7u)/8u), T);
    gpu.barrier();
    MP mp{bPO.address, bPML.address, bG.address, bOut.address, nh, 1u};
    gpu.dispatch(pMerge, mp, nh, T, 1);
    gpu.submit_wait();
    std::vector<float> treeOut(T * nh * hd);
    gpu.download(bOut, 0, treeOut.data(), treeOut.size()*4);

    // Run linear path [0, 2, 4] separately as ground truth
    std::vector<float> qL(3*nh*hd), kL(3*nkv*hd), vL(3*nkv*hd), gL(3*nh*hd);
    uint32_t path[3] = {0, 2, 4};
    for (uint32_t i = 0; i < 3; ++i) {
      std::memcpy(&qL[i*nh*hd], &qIn[path[i]*nh*hd], nh*hd*4);
      std::memcpy(&kL[i*nkv*hd], &kIn[path[i]*nkv*hd], nkv*hd*4);
      std::memcpy(&vL[i*nkv*hd], &vIn[path[i]*nkv*hd], nkv*hd*4);
      std::memcpy(&gL[i*nh*hd], &gate[path[i]*nh*hd], nh*hd*4);
    }
    gpu.upload(bQ, 0, qL.data(), qL.size()*4); gpu.upload(bK, 0, kL.data(), kL.size()*4);
    gpu.upload(bV, 0, vL.data(), vL.size()*4); gpu.upload(bG, 0, gL.data(), gL.size()*4);
    gpu.begin();
    PP ppL{bQ.address, bK.address, bV.address, bQO.address, bKC.address, bVC.address, 0ull,
           nh, nkv, 0u, kvStride, swaW, eps, qkScale, theta};
    gpu.dispatch(pPrep, ppL, nh + 2*nkv, 3, 1);
    gpu.barrier();
    SP spL{bQO.address, bKC.address, bVC.address, bPO.address, bPML.address, 0ull,
           nh, nkv, 0u, kvStride, swaW, 1u, smScale};
    gpu.dispatch(pSplit, spL, 1u, nkv * ((nh/nkv + 7u)/8u), 3);
    gpu.barrier();
    MP mpL{bPO.address, bPML.address, bG.address, bOut.address, nh, 1u};
    gpu.dispatch(pMerge, mpL, nh, 3, 1);
    gpu.submit_wait();
    std::vector<float> linOut(3 * nh * hd);
    gpu.download(bOut, 0, linOut.data(), linOut.size()*4);

    double maxE = 0.0;
    for (uint32_t i = 0; i < 3; ++i)
      for (uint32_t j = 0; j < nh * hd; ++j)
        maxE = std::max(maxE, std::fabs(double(treeOut[path[i]*nh*hd + j]) - double(linOut[i*nh*hd + j])));
    std::printf("PASTree Attn (branch [0,2,4] vs linear): maxAbsErr=%.7f\n", maxE);
    assert(maxE < 1e-5);
    gpu.free(bQ); gpu.free(bK); gpu.free(bV); gpu.free(bG); gpu.free(bQO);
    gpu.free(bKC); gpu.free(bVC); gpu.free(bPO); gpu.free(bPML); gpu.free(bOut); gpu.free(bMask); gpu.free(bDepth);
  }
  // Test glimmer_argmax (T=32, vocab=202048, stride=202112)
  {
    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
    const uint32_t T = 32u, V = 202048u, S = 202112u;
    std::vector<float> logits(size_t(T) * S, -1e9f);
    std::vector<uint32_t> refIdx(T);
    for (uint32_t t = 0; t < T; ++t) {
      float best = -1e30f; uint32_t bi = 0;
      for (uint32_t v = 0; v < V; ++v) {
        float val = dist(rng);
        logits[size_t(t) * S + v] = val;
        if (val > best) { best = val; bi = v; }
      }
      refIdx[t] = bi;
    }
    auto bL = gpu.alloc(logits.size() * 4, "argL"), bO = gpu.alloc(T * 4, "argO");
    gpu.upload(bL, 0, logits.data(), logits.size() * 4);
    struct AP { uint64_t logits, outIds; uint32_t vocab, stride; };
    auto pArg = gpu.pipeline(spv / "glimmer_argmax.spv", sizeof(AP));
    gpu.begin();
    AP ap{bL.address, bO.address, V, S};
    gpu.dispatch(pArg, ap, T, 1, 1);
    gpu.submit_wait();
    std::vector<uint32_t> got(T);
    gpu.download(bO, 0, got.data(), T * 4);
    for (uint32_t t = 0; t < T; ++t) assert(got[t] == refIdx[t]);
    std::printf("Glimmer Argmax (T=32, V=202048): EXACT MATCH\n");
    gpu.free(bL); gpu.free(bO);
  }
  // Test exl3_gemm TM=32 (T=27 across both 16-row blocks)
  {
    std::mt19937 rng(27182);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const uint32_t bits = 25u, K = 512u, N = 256u, T = 27u, words = 20u;
    std::vector<uint32_t> tr((K/16u)*(N/16u)*words); for (auto &w : tr) w = rng();
    std::vector<uint16_t> suh(K), svh(N);
    for (uint32_t i = 0; i < K; ++i) suh[i] = f32_to_f16((rng() & 1) ? 0.5f : -0.5f);
    for (uint32_t i = 0; i < N; ++i) svh[i] = f32_to_f16((rng() & 1) ? 0.75f : -0.75f);
    std::vector<float> X(T * K); for (auto &v : X) v = dist(rng);
    auto W = cpu_decode_exl3(tr, suh, svh, N, K, bits);
    std::vector<double> ref(T * N, 0.0);
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k) acc += W[size_t(n)*K+k] * double(X[t*K+k]);
        ref[t*N+n] = acc;
      }
    const uint32_t aStrideB = 16u + K;
    auto bTr = gpu.alloc(tr.size()*4, "tr"), bSuh = gpu.alloc(K*2, "suh"), bSvh = gpu.alloc(N*2, "svh");
    auto bX = gpu.alloc(X.size()*4, "x"), bRec = gpu.alloc(size_t(T)*aStrideB, "rec");
    auto bOut = gpu.alloc(T*N*4, "out32"), bCnt = gpu.alloc(4, "c"), bOff = gpu.alloc(4, "o");
    gpu.upload(bTr, 0, tr.data(), tr.size()*4); gpu.upload(bSuh, 0, suh.data(), K*2);
    gpu.upload(bSvh, 0, svh.data(), N*2); gpu.upload(bX, 0, X.data(), X.size()*4);
    uint32_t cv = T, ov = 0; gpu.upload(bCnt, 0, &cv, 4); gpu.upload(bOff, 0, &ov, 4);
    struct QP { uint64_t x, suh, out_; uint32_t K, xStride, outStride, pad_; };
    struct MP { uint64_t trellis, a_rec, svh, out_, cnt, off, tiles; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
    auto pQ = gpu.pipeline(spv / "glimmer_exl3_quant.spv", sizeof(QP), {0u, 0u, 0u});
    auto pM32 = gpu.pipeline(spv / "exl3_gemm.spv", sizeof(MP), {bits, 32u, 0u});
    gpu.begin();
    QP qp{bX.address, bSuh.address, bRec.address, K, K, aStrideB, 0u};
    gpu.dispatch(pQ, qp, T, 1, 1);
    gpu.barrier();
    MP mp{bTr.address, bRec.address, bSvh.address, bOut.address, bCnt.address, bOff.address, 0, K, N, 0, aStrideB, N, 0};
    gpu.dispatch(pM32, mp, N / 128u, 1, 1);
    gpu.submit_wait();
    std::vector<float> got(T * N);
    gpu.download(bOut, 0, got.data(), got.size()*4);
    double maxE = 0.0, refN = 0.0;
    for (uint32_t i = 0; i < T * N; ++i) { maxE = std::max(maxE, std::fabs(double(got[i]) - ref[i])); refN = std::max(refN, std::fabs(ref[i])); }
    double rel = maxE / std::max(1.0, refN);
    std::printf("EXL3 GEMM TM=32 (bits=25, T=27): relErr=%.6f\n", rel);
    assert(rel < 0.03);
    gpu.free(bTr); gpu.free(bSuh); gpu.free(bSvh); gpu.free(bX); gpu.free(bRec); gpu.free(bOut); gpu.free(bCnt); gpu.free(bOff);
  }
  // Test glimmer_exl3_dequant_i8 + glimmer_prefill_i8gemm bit-exact vs exl3_gemm(TM=128) across all 7 bitrates
  {
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    struct QP { uint64_t x, suh, out_; uint32_t K, xStride, outStride, pad_; };
    struct MP { uint64_t trellis, a_rec, svh, out_, cnt, off, tiles; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
    struct DP { uint64_t trellis, outW; uint32_t K, N; };
    struct PP { uint64_t w_i8, a_rec, svh, y; uint32_t K, N, T, aStrideB, yStride, yColOff; };
    auto pQ = gpu.pipeline(spv / "glimmer_exl3_quant.spv", sizeof(QP), {0u, 0u, 0u});
    auto pPi8 = gpu.pipeline(spv / "glimmer_prefill_i8gemm.spv", sizeof(PP), {0u});
    for (uint32_t bits : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
      const uint32_t K = 512u, N = 256u, T = 192u;
      const uint32_t words = (bits == 25u) ? 20u : ((bits == 35u) ? 28u : (bits * 8u));
      std::vector<uint32_t> tr((K/16u)*(N/16u)*words); for (auto &w : tr) w = rng();
      std::vector<uint16_t> suh(K), svh(N);
      for (uint32_t i = 0; i < K; ++i) suh[i] = f32_to_f16((rng() & 1) ? 0.5f : -0.5f);
      for (uint32_t i = 0; i < N; ++i) svh[i] = f32_to_f16((rng() & 1) ? 0.75f : -0.75f);
      std::vector<float> X(T * K); for (auto &v : X) v = dist(rng);
      const uint32_t aStrideB = 16u + K;
      auto bTr = gpu.alloc(tr.size()*4, "tr"), bSuh = gpu.alloc(K*2, "suh"), bSvh = gpu.alloc(N*2, "svh");
      auto bX = gpu.alloc(X.size()*4, "x"), bRec = gpu.alloc(size_t(T)*aStrideB, "rec");
      auto bW = gpu.alloc(size_t(N)*K, "w"), bOutRef = gpu.alloc(size_t(T)*N*4, "o1"), bOutGot = gpu.alloc(size_t(T)*N*4, "o2");
      auto bCnt = gpu.alloc(4, "c"), bOff = gpu.alloc(4, "o");
      gpu.upload(bTr, 0, tr.data(), tr.size()*4); gpu.upload(bSuh, 0, suh.data(), K*2);
      gpu.upload(bSvh, 0, svh.data(), N*2); gpu.upload(bX, 0, X.data(), X.size()*4);
      uint32_t cv = T, ov = 0; gpu.upload(bCnt, 0, &cv, 4); gpu.upload(bOff, 0, &ov, 4);
      auto pRef = gpu.pipeline(spv / "exl3_gemm.spv", sizeof(MP), {bits, 128u, 0u});
      auto pDeq = gpu.pipeline(spv / "glimmer_exl3_dequant_i8.spv", sizeof(DP), {bits});
      gpu.begin();
      QP qp{bX.address, bSuh.address, bRec.address, K, K, aStrideB, 0u};
      gpu.dispatch(pQ, qp, T, 1, 1);
      gpu.barrier();
      MP mp{bTr.address, bRec.address, bSvh.address, bOutRef.address, bCnt.address, bOff.address, 0, K, N, 0, aStrideB, N, 0};
      gpu.dispatch(pRef, mp, N / 128u, (T + 127u) / 128u, 1);
      DP dp{bTr.address, bW.address, K, N};
      gpu.dispatch(pDeq, dp, N / 128u, K / 64u, 1);
      gpu.barrier();
      PP pp{bW.address, bRec.address, bSvh.address, bOutGot.address, K, N, T, aStrideB, N, 0};
      gpu.dispatch(pPi8, pp, N / 128u, (T + 127u) / 128u, 1);
      gpu.submit_wait();
      std::vector<float> o1(T * N), o2(T * N);
      gpu.download(bOutRef, 0, o1.data(), o1.size()*4);
      gpu.download(bOutGot, 0, o2.data(), o2.size()*4);
      double maxDiff = 0.0;
      for (size_t i = 0; i < o1.size(); ++i) maxDiff = std::max(maxDiff, std::fabs(double(o1[i]) - double(o2[i])));
      assert(maxDiff < 1e-5);
      gpu.free(bTr); gpu.free(bSuh); gpu.free(bSvh); gpu.free(bX); gpu.free(bRec);
      gpu.free(bW); gpu.free(bOutRef); gpu.free(bOutGot); gpu.free(bCnt); gpu.free(bOff);
    }
    std::printf("Glimmer Dequant+PrefillI8GEMM (all 7 bitrates, T=192): BIT-EXACT MATCH\n");
  }
  // Test glimmer_exl3_gemm256 (16-wave TM=256 ping-pong LDS, T=300) bit-exact vs exl3_gemm(TM=128)
  {
    std::mt19937 rng(256256);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    struct QP { uint64_t x, suh, out_; uint32_t K, xStride, outStride, pad_; };
    struct MP { uint64_t trellis, a_rec, svh, out_, cnt, off, tiles; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
    struct G256P { uint64_t trellis, a_rec, svh, y; uint32_t K, N, T, aStrideB, yStride, yColOff; };
    auto pQ = gpu.pipeline(spv / "glimmer_exl3_quant.spv", sizeof(QP), {0u, 0u, 0u});
    for (uint32_t bits : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
      const uint32_t K = 512u, N = 256u, T = 300u;
      const uint32_t words = (bits == 25u) ? 20u : ((bits == 35u) ? 28u : (bits * 8u));
      std::vector<uint32_t> tr((K/16u)*(N/16u)*words); for (auto &w : tr) w = rng();
      std::vector<uint16_t> suh(K), svh(N);
      for (uint32_t i = 0; i < K; ++i) suh[i] = f32_to_f16((rng() & 1) ? 0.5f : -0.5f);
      for (uint32_t i = 0; i < N; ++i) svh[i] = f32_to_f16((rng() & 1) ? 0.75f : -0.75f);
      std::vector<float> X(T * K); for (auto &v : X) v = dist(rng);
      const uint32_t aStrideB = 16u + K;
      auto bTr = gpu.alloc(tr.size()*4, "tr"), bSuh = gpu.alloc(K*2, "suh"), bSvh = gpu.alloc(N*2, "svh");
      auto bX = gpu.alloc(X.size()*4, "x"), bRec = gpu.alloc(size_t(T)*aStrideB, "rec");
      auto bO1 = gpu.alloc(size_t(T)*N*4, "o1"), bO2 = gpu.alloc(size_t(T)*N*4, "o2");
      auto bCnt = gpu.alloc(4, "c"), bOff = gpu.alloc(4, "o");
      gpu.upload(bTr, 0, tr.data(), tr.size()*4); gpu.upload(bSuh, 0, suh.data(), K*2);
      gpu.upload(bSvh, 0, svh.data(), N*2); gpu.upload(bX, 0, X.data(), X.size()*4);
      uint32_t cv = T, ov = 0; gpu.upload(bCnt, 0, &cv, 4); gpu.upload(bOff, 0, &ov, 4);
      auto pRef = gpu.pipeline(spv / "exl3_gemm.spv", sizeof(MP), {bits, 128u, 0u});
      auto p256 = gpu.pipeline(spv / "glimmer_exl3_gemm256.spv", sizeof(G256P), {bits, 0u});
      gpu.begin();
      QP qp{bX.address, bSuh.address, bRec.address, K, K, aStrideB, 0u};
      gpu.dispatch(pQ, qp, T, 1, 1);
      gpu.barrier();
      MP mp{bTr.address, bRec.address, bSvh.address, bO1.address, bCnt.address, bOff.address, 0, K, N, 0, aStrideB, N, 0};
      gpu.dispatch(pRef, mp, N / 128u, (T + 127u) / 128u, 1);
      G256P g2{bTr.address, bRec.address, bSvh.address, bO2.address, K, N, T, aStrideB, N, 0};
      gpu.dispatch(p256, g2, N / 128u, (T + 255u) / 256u, 1);
      gpu.submit_wait();
      std::vector<float> o1(T * N), o2(T * N);
      gpu.download(bO1, 0, o1.data(), o1.size()*4); gpu.download(bO2, 0, o2.data(), o2.size()*4);
      double maxDiff = 0.0;
      for (size_t i = 0; i < o1.size(); ++i) maxDiff = std::max(maxDiff, std::fabs(double(o1[i]) - double(o2[i])));
      assert(maxDiff < 1e-5);
      gpu.free(bTr); gpu.free(bSuh); gpu.free(bSvh); gpu.free(bX); gpu.free(bRec);
      gpu.free(bO1); gpu.free(bO2); gpu.free(bCnt); gpu.free(bOff);
    }
    std::printf("Glimmer EXL3 GEMM256 (all 7 bitrates, T=300, 16-wave ping-pong): BIT-EXACT MATCH\n");
  }
  // Test glimmer_exl3_gemm16_pp (ping-pong LDS, 1 barrier/K-step, reg-only BITS=5/6) bit-exact vs exl3_gemm(TM=16)
  {
    std::mt19937 rng(161616);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    struct QP { uint64_t x, suh, out_; uint32_t K, xStride, outStride, pad_; };
    struct MP { uint64_t trellis, a_rec, svh, out_, cnt, off, tiles; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
    struct G16P { uint64_t trellis, a_rec, svh, y; uint32_t K, N, T, aStrideB, yStride, yColOff; };
    auto pQ = gpu.pipeline(spv / "glimmer_exl3_quant.spv", sizeof(QP), {0u, 0u, 0u});
    for (uint32_t T : {11u, 16u}) {
      for (uint32_t bits : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
        const uint32_t K = 512u, N = 256u;
        const uint32_t words = (bits == 25u) ? 20u : ((bits == 35u) ? 28u : (bits * 8u));
        std::vector<uint32_t> tr((K/16u)*(N/16u)*words); for (auto &w : tr) w = rng();
        std::vector<uint16_t> suh(K), svh(N);
        for (uint32_t i = 0; i < K; ++i) suh[i] = f32_to_f16((rng() & 1) ? 0.5f : -0.5f);
        for (uint32_t i = 0; i < N; ++i) svh[i] = f32_to_f16((rng() & 1) ? 0.75f : -0.75f);
        std::vector<float> X(T * K); for (auto &v : X) v = dist(rng);
        const uint32_t aStrideB = 16u + K;
        auto bTr = gpu.alloc(tr.size()*4, "tr"), bSuh = gpu.alloc(K*2, "suh"), bSvh = gpu.alloc(N*2, "svh");
        auto bX = gpu.alloc(X.size()*4, "x"), bRec = gpu.alloc(size_t(T)*aStrideB, "rec");
        auto bO1 = gpu.alloc(size_t(T)*N*4, "o1"), bO2 = gpu.alloc(size_t(T)*N*4, "o2");
        auto bCnt = gpu.alloc(4, "c"), bOff = gpu.alloc(4, "o");
        gpu.upload(bTr, 0, tr.data(), tr.size()*4); gpu.upload(bSuh, 0, suh.data(), K*2);
        gpu.upload(bSvh, 0, svh.data(), N*2); gpu.upload(bX, 0, X.data(), X.size()*4);
        uint32_t cv = T, ov = 0; gpu.upload(bCnt, 0, &cv, 4); gpu.upload(bOff, 0, &ov, 4);
        auto pRef = gpu.pipeline(spv / "exl3_gemm.spv", sizeof(MP), {bits, 16u, 0u});
        auto pPP  = gpu.pipeline(spv / "glimmer_exl3_gemm16_pp.spv", sizeof(G16P), {bits, 0u});
        gpu.begin();
        QP qp{bX.address, bSuh.address, bRec.address, K, K, aStrideB, 0u};
        gpu.dispatch(pQ, qp, T, 1, 1);
        gpu.barrier();
        MP mp{bTr.address, bRec.address, bSvh.address, bO1.address, bCnt.address, bOff.address, 0, K, N, 0, aStrideB, N, 0};
        gpu.dispatch(pRef, mp, N / 128u, 1, 1);
        G16P gp{bTr.address, bRec.address, bSvh.address, bO2.address, K, N, T, aStrideB, N, 0};
        gpu.dispatch(pPP, gp, N / 128u, 1, 1);
        gpu.submit_wait();
        std::vector<float> o1(T * N), o2(T * N);
        gpu.download(bO1, 0, o1.data(), o1.size()*4); gpu.download(bO2, 0, o2.data(), o2.size()*4);
        double maxDiff = 0.0;
        for (size_t i = 0; i < o1.size(); ++i) maxDiff = std::max(maxDiff, std::fabs(double(o1[i]) - double(o2[i])));
        assert(maxDiff < 1e-5);
        gpu.free(bTr); gpu.free(bSuh); gpu.free(bSvh); gpu.free(bX); gpu.free(bRec);
        gpu.free(bO1); gpu.free(bO2); gpu.free(bCnt); gpu.free(bOff);
      }
    }
    std::printf("Glimmer EXL3 GEMM16_PP (all 7 bitrates, T=11 & T=16, ping-pong LDS + reg-only 5/6b): BIT-EXACT MATCH\n");
  }
  // Test glimmer_dflash_q4gemm (M=16, N=256, K=512) vs CPU reference
  {
    std::mt19937 rng(4444);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const uint32_t M = 16u, N = 256u, K = 512u, K8 = K / 8u, aStrideB = 16u + K;
    std::vector<uint8_t> rec(size_t(M) * aStrideB, 0);
    std::vector<float> xSc(M);
    std::vector<int8_t> Xq(size_t(M) * K);
    for (uint32_t m = 0; m < M; ++m) {
      xSc[m] = 0.02f + 0.01f * float(m & 3u);
      std::memcpy(&rec[m * aStrideB], &xSc[m], 4);
      for (uint32_t k = 0; k < K; ++k) {
        int q = int(rng() % 201u) - 100;
        Xq[m * K + k] = int8_t(q);
        rec[m * aStrideB + 16 + k] = uint8_t(q);
      }
    }
    std::vector<uint32_t> Wq4(size_t(N) * K8, 0u);
    std::vector<int8_t> Wref(size_t(N) * K);
    std::vector<float> wSc(N);
    for (uint32_t n = 0; n < N; ++n) {
      wSc[n] = 0.05f + 0.01f * float(n & 7u);
      for (uint32_t g = 0; g < K8; ++g) {
        uint32_t word = 0u;
        for (uint32_t j = 0; j < 4u; ++j) {
          int q0 = int(rng() % 15u) - 7;
          int q1 = int(rng() % 15u) - 7;
          Wref[n * K + g * 8u + j] = int8_t(q0);
          Wref[n * K + g * 8u + 4u + j] = int8_t(q1);
          word |= uint32_t(q0 + 8) << (j * 8u);
          word |= uint32_t(q1 + 8) << (j * 8u + 4u);
        }
        Wq4[n * K8 + g] = word;
      }
    }
    auto bRec = gpu.alloc(rec.size(), "rec"), bW = gpu.alloc(Wq4.size()*4, "wq4"), bWs = gpu.alloc(N*4, "ws"), bY = gpu.alloc(M*N*4, "y");
    gpu.upload(bRec, 0, rec.data(), rec.size()); gpu.upload(bW, 0, Wq4.data(), Wq4.size()*4); gpu.upload(bWs, 0, wSc.data(), N*4);
    struct Q4P { uint64_t a_rec, wq4, ws, y; uint32_t M, N, K, yStride; };
    auto pQ4 = gpu.pipeline(spv / "glimmer_dflash_q4gemm.spv", sizeof(Q4P));
    gpu.begin();
    Q4P qp{bRec.address, bW.address, bWs.address, bY.address, M, N, K, N};
    gpu.dispatch(pQ4, qp, N / 64u, 1, 1);
    gpu.submit_wait();
    std::vector<float> got(M * N);
    gpu.download(bY, 0, got.data(), got.size()*4);
    double maxE = 0.0;
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t n = 0; n < N; ++n) {
        int acc = 0;
        for (uint32_t k = 0; k < K; ++k) acc += int(Xq[m*K+k]) * int(Wref[n*K+k]);
        double ref = double(acc) * double(xSc[m]) * double(wSc[n]);
        maxE = std::max(maxE, std::fabs(double(got[m*N+n]) - ref));
      }
    std::printf("DFlash Q4 WMMA (16x256x512): maxAbsErr=%.7f\n", maxE);
    assert(maxE < 1e-4);
    gpu.free(bRec); gpu.free(bW); gpu.free(bWs); gpu.free(bY);
  }
  std::printf("PASS glimmer_shaders_test\n");
  return 0;
}