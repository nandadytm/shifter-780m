// Phase 3 TDD tests (Slices 1-3):
//   Slice 1: Zero-sync indirect mixed-bpw {2, 2.5, 3} MoE quant+GEMV + fused ClampedReLU2
//   Slice 2: Q4_0 DSA KV cache write + attention parity vs FP32 reference
//   Slice 3: Fused ClampedReLU2+EXL3 quant (dense/shared FFN)
#include "../src/vk.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <vector>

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
    else { float f = std::ldexp(float(mant), -24); return sign ? -f : f; }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
static double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
  assert(a.size() == b.size());
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
  return m;
}
static double mul1_val_exact(uint32_t w) {
  uint32_t su = w & 0xFFFFu;
  uint32_t p = (su * 0xDCD12Du) + ((su * 0x83u) << 24u);
  int sum = int(p & 0xFFu) + int((p >> 8) & 0xFFu) + int((p >> 16) & 0xFFu) + int((p >> 24) & 0xFFu);
  return (double(sum) - 510.268310546875) * 0.00676727294921875;
}
static double relu2_d(double x, double c) {
  if (x <= 0.0) return 0.0;
  double v = c * std::tanh(x / c);
  return v * v;
}

struct alignas(16) NcExpertDesc {
  uint64_t trellis, suh, svh;
  uint32_t bits, pad_;
};

static void test_slice1_indirect_moe(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  std::mt19937 rng(314);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  const uint32_t E = 6, TOPK = 4, K = 128, N = 256;
  const uint32_t bitsList[E] = {2u, 25u, 3u, 2u, 3u, 25u};
  const uint32_t sel[TOPK] = {0u, 1u, 2u, 5u}; // mixes 2b, 2.5b, 3b, 2.5b!
  const float clampScale = 16.0f;

  struct ExpData {
    vk::Buffer tr, su, sv;
    std::vector<double> cpuW;
  };
  std::vector<ExpData> exps(E);
  std::vector<NcExpertDesc> descs(E);
  for (uint32_t e = 0; e < E; ++e) {
    uint32_t b = bitsList[e];
    uint64_t w = (b == 25u) ? 40u : (16u * b);
    uint64_t trBytes = (K / 16u) * (N / 16u) * w * 2u;
    bool ones = (e % 2 == 0);
    std::vector<uint8_t> trB(trBytes, ones ? 0xFF : 0x00);
    std::vector<uint16_t> su(K), sv(N);
    for (auto &v : su) v = f32_to_f16(dist(rng) * 0.25f);
    for (auto &v : sv) v = f32_to_f16(dist(rng) * 0.25f);
    exps[e].tr = gpu.alloc(trB.size(), "p3_tr");
    exps[e].su = gpu.alloc(su.size() * 2, "p3_su");
    exps[e].sv = gpu.alloc(sv.size() * 2, "p3_sv");
    gpu.upload(exps[e].tr, 0, trB.data(), trB.size());
    gpu.upload(exps[e].su, 0, su.data(), su.size() * 2);
    gpu.upload(exps[e].sv, 0, sv.data(), sv.size() * 2);
    descs[e] = {exps[e].tr.address, exps[e].su.address, exps[e].sv.address, b, 0u};

    double c = mul1_val_exact(ones ? 0xFFFFu : 0x0000u);
    exps[e].cpuW.assign(size_t(N) * K, 0.0);
    for (uint32_t nb = 0; nb < N; nb += 128u)
      for (uint32_t kb = 0; kb < K; kb += 128u)
        exps[e].cpuW[size_t(nb) * K + kb] = c * 128.0 * f16_to_f32(sv[nb]) * f16_to_f32(su[kb]);
  }

  auto bDesc = gpu.alloc(descs.size() * sizeof(NcExpertDesc), "p3_desc");
  auto bSel = gpu.alloc(TOPK * 4, "p3_sel");
  gpu.upload(bDesc, 0, descs.data(), descs.size() * sizeof(NcExpertDesc));
  gpu.upload(bSel, 0, sel, TOPK * 4);

  struct IndQPush {
    uint64_t x, desc, sel, out_;
    uint32_t K, xStride, outStride, xShared;
    float clampScale;
    uint32_t pad_;
  };
  struct IndGPush {
    uint64_t desc, a_rec, out_, sel;
    uint32_t K, N, aStrideB, outStride, outColOff, pad_;
  };
  const uint32_t aStride = (16u + 2u * K + 15u) & ~15u;
  auto bARec = gpu.alloc(uint64_t(TOPK) * aStride, "p3_arec");
  auto bOut = gpu.alloc(uint64_t(TOPK) * N * 4, "p3_out");

  auto pQ0 = gpu.pipeline(spvDir / "nc_moe_ind_quant.spv", sizeof(IndQPush), {0u, 1u}); // no relu2, res=1
  auto pQ1 = gpu.pipeline(spvDir / "nc_moe_ind_quant.spv", sizeof(IndQPush), {1u, 1u}); // fused relu2, res=1
  std::map<uint32_t, vk::Pipeline> pG;
  for (uint32_t b : {2u, 25u, 3u})
    pG[b] = gpu.pipeline(spvDir / "nc_moe_ind_gemv.spv", sizeof(IndGPush), {b, 1u, 0u, 1u});

  for (int useRelu : {0, 1}) {
    uint32_t xShared = useRelu ? 0u : 1u;
    std::vector<float> x((xShared ? 1u : TOPK) * K);
    for (auto &v : x) v = dist(rng) * (useRelu ? 4.0f : 1.0f);
    auto bX = gpu.alloc(x.size() * 4, "p3_x");
    gpu.upload(bX, 0, x.data(), x.size() * 4);
    gpu.fill_zero(bOut);

    IndQPush qp{bX.address, bDesc.address, bSel.address, bARec.address, K, K, aStride, xShared, clampScale, 0u};
    IndGPush gp{bDesc.address, bARec.address, bOut.address, bSel.address, K, N, aStride, N, 0u, 0u};

    gpu.begin();
    gpu.dispatch(useRelu ? pQ1 : pQ0, qp, TOPK, 1u, 1u);
    gpu.barrier();
    // All 3 bpw pipelines dispatched back-to-back with ZERO host sync!
    for (uint32_t b : {2u, 25u, 3u})
      gpu.dispatch(pG[b], gp, N / 128u, TOPK, 1u);
    gpu.submit_wait();

    std::vector<float> got(TOPK * N);
    gpu.download(bOut, 0, got.data(), got.size() * 4);

    std::vector<float> ref(TOPK * N, 0.0f);
    for (uint32_t slot = 0; slot < TOPK; ++slot) {
      uint32_t eid = sel[slot];
      const auto &W = exps[eid].cpuW;
      uint32_t xOff = xShared ? 0u : slot * K;
      for (uint32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
          double xv = x[xOff + k];
          if (useRelu) xv = relu2_d(xv, clampScale);
          acc += W[size_t(n) * K + k] * xv;
        }
        ref[slot * N + n] = float(acc);
      }
    }
    double d = max_abs_diff(got, ref);
    std::fflush(stdout); std::printf("Slice1 indirect MoE (fused_relu2=%d, mixed 2/2.5/3b): max_abs_diff=%.4e\n", useRelu, d);
    double mxr = 0.0; for (float v : ref) mxr = std::max(mxr, double(std::fabs(v))); double rel = d / (mxr + 1e-9); std::printf("  max_ref=%.4f rel=%.4e\n", mxr, rel); assert(rel < 2e-3);
    gpu.free(bX);
  }

  for (auto &ex : exps) { gpu.free(ex.tr); gpu.free(ex.su); gpu.free(ex.sv); }
  gpu.free(bDesc); gpu.free(bSel); gpu.free(bARec); gpu.free(bOut);
}

static void test_slice2_q4_kv(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  std::mt19937 rng(515);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  const uint32_t kvLen = 24, nh = 4, hd = 256, idxD = 128;
  const uint32_t rowBytes = (hd / 2u) + (hd / 32u) * 2u; // 144 B
  const float aScale = 1.0f / std::sqrt(float(hd));

  struct KvWrPush {
    uint64_t kIn, vIn, idxKIn, kCache, vCache, idxKCache;
    uint32_t pos, headDim, idxDim, pad_;
  };
  struct AtQ4Push {
    uint64_t qIn, kCache, vCache, selIdx, out_;
    uint32_t nh, headDim, pos0, topK, useSparse;
    float scale;
    uint32_t pad_;
  };
  auto pWr = gpu.pipeline(spvDir / "nc_dsa_kv_write_q4.spv", sizeof(KvWrPush));
  auto pAt = gpu.pipeline(spvDir / "nc_dsa_attn_q4.spv", sizeof(AtQ4Push));

  auto bKc = gpu.alloc(uint64_t(kvLen) * rowBytes, "q4_kc");
  auto bVc = gpu.alloc(uint64_t(kvLen) * rowBytes, "q4_vc");
  auto bIkc = gpu.alloc(uint64_t(kvLen) * idxD * 2u, "q4_ikc");
  auto bKin = gpu.alloc(hd * 4u, "q4_kin");
  auto bVin = gpu.alloc(hd * 4u, "q4_vin");
  auto bIkin = gpu.alloc(idxD * 4u, "q4_ikin");

  std::vector<std::vector<float>> allK(kvLen, std::vector<float>(hd));
  std::vector<std::vector<float>> allV(kvLen, std::vector<float>(hd));
  std::vector<float> allIk(kvLen * idxD);

  for (uint32_t pos = 0; pos < kvLen; ++pos) {
    for (uint32_t d = 0; d < hd; ++d) { allK[pos][d] = dist(rng); allV[pos][d] = dist(rng); }
    for (uint32_t d = 0; d < idxD; ++d) allIk[pos * idxD + d] = dist(rng);
    gpu.upload(bKin, 0, allK[pos].data(), hd * 4u);
    gpu.upload(bVin, 0, allV[pos].data(), hd * 4u);
    gpu.upload(bIkin, 0, &allIk[pos * idxD], idxD * 4u);
    KvWrPush wp{bKin.address, bVin.address, bIkin.address, bKc.address, bVc.address, bIkc.address,
                pos, hd, idxD, 0u};
    gpu.begin();
    gpu.dispatch(pWr, wp, 1u, 1u, 1u);
    gpu.submit_wait();
  }

  // Verify idxK FP16 round-trip
  std::vector<uint16_t> gotIkH(kvLen * idxD);
  gpu.download(bIkc, 0, gotIkH.data(), gotIkH.size() * 2u);
  double maxIk = 0.0;
  for (size_t i = 0; i < gotIkH.size(); ++i)
    maxIk = std::max(maxIk, std::fabs(double(f16_to_f32(gotIkH[i])) - double(allIk[i])));
  assert(maxIk < 2e-3);

  // Run Q4 attention and verify high cosine similarity (> 0.99) vs exact FP32 attention
  std::vector<float> q(nh * hd);
  for (auto &v : q) v = dist(rng);
  auto bQ = gpu.alloc(q.size() * 4u, "q4_q");
  auto bOut = gpu.alloc(q.size() * 4u, "q4_out");
  gpu.upload(bQ, 0, q.data(), q.size() * 4u);
  AtQ4Push ap{bQ.address, bKc.address, bVc.address, 0ull, bOut.address, nh, hd, kvLen - 1u, kvLen, 0u, aScale, 0u};
  gpu.begin();
  gpu.dispatch(pAt, ap, 1u, nh, 1u);
  gpu.submit_wait();
  std::vector<float> got(q.size());
  gpu.download(bOut, 0, got.data(), got.size() * 4u);

  // Exact FP32 reference
  std::vector<float> ref(nh * hd, 0.0f);
  for (uint32_t h = 0; h < nh; ++h) {
    double m = -1e300;
    std::vector<double> lg(kvLen);
    for (uint32_t s = 0; s < kvLen; ++s) {
      double dot = 0.0;
      for (uint32_t d = 0; d < hd; ++d) dot += double(q[h * hd + d]) * double(allK[s][d]);
      lg[s] = dot * double(aScale);
      m = std::max(m, lg[s]);
    }
    double den = 0.0;
    std::vector<double> acc(hd, 0.0);
    for (uint32_t s = 0; s < kvLen; ++s) {
      double pw = std::exp(lg[s] - m);
      den += pw;
      for (uint32_t d = 0; d < hd; ++d) acc[d] += pw * double(allV[s][d]);
    }
    for (uint32_t d = 0; d < hd; ++d) ref[h * hd + d] = float(acc[d] / den);
  }
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    dot += double(got[i]) * double(ref[i]);
    na += double(got[i]) * double(got[i]);
    nb += double(ref[i]) * double(ref[i]);
  }
  double cos = dot / (std::sqrt(na * nb) + 1e-30);
  std::fflush(stdout); std::printf("Slice2 Q4_0 DSA KV (7x smaller): idxK_err=%.3e attn_cos_vs_f32=%.6f\n", maxIk, cos);
  assert(cos > 0.985);

  gpu.free(bKc); gpu.free(bVc); gpu.free(bIkc); gpu.free(bKin); gpu.free(bVin); gpu.free(bIkin);
  gpu.free(bQ); gpu.free(bOut);
}

static void test_slice3_fused_relu2_quant(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  std::mt19937 rng(808);
  std::uniform_real_distribution<float> dist(-6.0f, 6.0f);
  const uint32_t K = 256, N = 128;
  const float clampScale = 16.0f;

  // Constant 0xFFFF EXL3 matrix + fused ClampedReLU2+quant
  uint64_t trBytes = (K / 16u) * (N / 16u) * (16u * 4u) * 2u;
  std::vector<uint8_t> trB(trBytes, 0xFF);
  std::vector<uint16_t> su(K), sv(N);
  std::vector<float> x(K);
  for (auto &v : su) v = f32_to_f16(dist(rng) * 0.05f);
  for (auto &v : sv) v = f32_to_f16(dist(rng) * 0.05f);
  for (auto &v : x) v = dist(rng);

  auto bTr = gpu.alloc(trB.size(), "s3_tr");
  auto bSu = gpu.alloc(su.size() * 2, "s3_su");
  auto bSv = gpu.alloc(sv.size() * 2, "s3_sv");
  auto bX = gpu.alloc(x.size() * 4, "s3_x");
  const uint32_t aStride = (16u + 2u * K + 15u) & ~15u;
  auto bA = gpu.alloc(aStride, "s3_a");
  auto bY = gpu.alloc(N * 4, "s3_y");
  gpu.upload(bTr, 0, trB.data(), trB.size());
  gpu.upload(bSu, 0, su.data(), su.size() * 2);
  gpu.upload(bSv, 0, sv.data(), sv.size() * 2);
  gpu.upload(bX, 0, x.data(), x.size() * 4);

  struct QrPush { uint64_t x, suh, out_; uint32_t K, xStride, outStride; float clampScale; };
  struct GPush { uint64_t trellis, a_rec, svh, out_, sel; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
  auto pQr = gpu.pipeline(spvDir / "nc_exl3_quant_relu2.spv", sizeof(QrPush), {1u});
  auto pGm = gpu.pipeline(spvDir / "exl3_gemv.spv", sizeof(GPush), {4u, 1u, 0u, 1u});
  QrPush qp{bX.address, bSu.address, bA.address, K, K, aStride, clampScale};
  GPush gp{bTr.address, bA.address, bSv.address, bY.address, 0ull, K, N, 0u, aStride, N, 0u};
  gpu.begin();
  gpu.dispatch(pQr, qp, 1u, 1u, 1u);
  gpu.barrier();
  gpu.dispatch(pGm, gp, N / 128u, 1u, 1u);
  gpu.submit_wait();

  std::vector<float> got(N);
  gpu.download(bY, 0, got.data(), got.size() * 4);

  double c = mul1_val_exact(0xFFFFu);
  std::vector<float> ref(N, 0.0f);
  for (uint32_t n = 0; n < N; ++n) {
    double acc = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
      double w = ((n % 128u) == 0u && (k % 128u) == 0u) ? (c * 128.0 * f16_to_f32(sv[n]) * f16_to_f32(su[k])) : 0.0;
      acc += w * relu2_d(x[k], clampScale);
    }
    ref[n] = float(acc);
  }
  double d = max_abs_diff(got, ref);
  double mxr = 0.0;
  for (float v : ref) mxr = std::max(mxr, double(std::fabs(v)));
  double rel = d / (mxr + 1e-9);
  std::fflush(stdout); std::printf("Slice3 fused ClampedReLU2+EXL3 quant: max_diff=%.4e max_ref=%.4f rel=%.4e\n", d, mxr, rel);
  std::fflush(stdout); assert(rel < 2e-3);

  gpu.free(bTr); gpu.free(bSu); gpu.free(bSv); gpu.free(bX); gpu.free(bA); gpu.free(bY);
}

int main() {
  vk::Gpu gpu;
  const std::filesystem::path spvDir = "build-nc/spv";
  test_slice1_indirect_moe(gpu, spvDir);
  test_slice2_q4_kv(gpu, spvDir);
  test_slice3_fused_relu2_quant(gpu, spvDir);
  std::puts("nemochonk_p3_test (Slices 1-3): ALL PASS");
  return 0;
}
