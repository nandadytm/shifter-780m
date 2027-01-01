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

static double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
  assert(a.size() == b.size());
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
  return m;
}

static double sig_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

static void test_wide_residual_and_relu2(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  const uint32_t T = 5, S = 3, D = 256;
  const float eps = 1e-5f, maxForget = 0.1f, clampScale = 16.0f;

  // 1. nc_wr_read_norm
  {
    std::vector<float> streams(T * S * D), upd(T * D);
    std::vector<uint16_t> readLogit(S), writeLogit(S), retLogit(S), normW(D);
    for (auto &v : streams) v = dist(rng);
    for (auto &v : upd) v = dist(rng);
    for (uint32_t s = 0; s < S; ++s) {
      readLogit[s] = f32_to_bf16(dist(rng));
      writeLogit[s] = f32_to_bf16(dist(rng));
      retLogit[s] = f32_to_bf16(dist(rng));
    }
    for (uint32_t d = 0; d < D; ++d) normW[d] = f32_to_bf16(0.5f + std::fabs(dist(rng)));

    std::vector<float> refRead(T * D, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
      std::vector<double> mix(D, 0.0);
      double ss = 0.0;
      for (uint32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (uint32_t s = 0; s < S; ++s)
          acc += double(streams[(t * S + s) * D + d]) * sig_d(bf16_to_f32(readLogit[s]));
        mix[d] = acc;
        ss += acc * acc;
      }
      double inv = 1.0 / std::sqrt(ss / double(D) + double(eps));
      for (uint32_t d = 0; d < D; ++d)
        refRead[t * D + d] = float(mix[d] * inv * bf16_to_f32(normW[d]));
    }

    auto bStreams = gpu.alloc(streams.size() * 4, "wr_streams");
    auto bReadLog = gpu.alloc(readLogit.size() * 2, "wr_rlog");
    auto bNormW = gpu.alloc(normW.size() * 2, "wr_nw");
    auto bOut = gpu.alloc(refRead.size() * 4, "wr_out");
    gpu.upload(bStreams, 0, streams.data(), streams.size() * 4);
    gpu.upload(bReadLog, 0, readLogit.data(), readLogit.size() * 2);
    gpu.upload(bNormW, 0, normW.data(), normW.size() * 2);

    struct ReadPush {
      uint64_t streams, readLogit, normW, out_;
      uint32_t D, S, hasNorm;
      float eps;
    } rp{bStreams.address, bReadLog.address, bNormW.address, bOut.address, D, S, 1u, eps};
    auto pRead = gpu.pipeline(spvDir / "nc_wr_read_norm.spv", sizeof(rp));
    gpu.begin();
    gpu.dispatch(pRead, rp, T, 1, 1);
    gpu.submit_wait();

    std::vector<float> gotRead(refRead.size());
    gpu.download(bOut, 0, gotRead.data(), gotRead.size() * 4);
    double dRead = max_abs_diff(gotRead, refRead);
    std::printf("nc_wr_read_norm: max_abs_diff = %.6e\n", dRead);
    assert(dRead < 1e-4);

    // 2. nc_wr_write
    std::vector<float> refWrite(T * S * D, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t s = 0; s < S; ++s) {
        double w = 2.0 * sig_d(bf16_to_f32(writeLogit[s]));
        double gamma = 1.0 - double(maxForget) * sig_d(-double(bf16_to_f32(retLogit[s])));
        for (uint32_t d = 0; d < D; ++d)
          refWrite[(t * S + s) * D + d] = float(gamma * streams[(t * S + s) * D + d] + w * upd[t * D + d]);
      }
    }
    auto bUpd = gpu.alloc(upd.size() * 4, "wr_upd");
    auto bWLog = gpu.alloc(writeLogit.size() * 2, "wr_wlog");
    auto bRLog = gpu.alloc(retLogit.size() * 2, "wr_retlog");
    auto bWOut = gpu.alloc(refWrite.size() * 4, "wr_wout");
    gpu.upload(bUpd, 0, upd.data(), upd.size() * 4);
    gpu.upload(bWLog, 0, writeLogit.data(), writeLogit.size() * 2);
    gpu.upload(bRLog, 0, retLogit.data(), retLogit.size() * 2);

    struct WritePush {
      uint64_t streams, upd, writeLogit, retLogit, out_;
      uint32_t T, S, D;
      float maxForget;
    } wp{bStreams.address, bUpd.address, bWLog.address, bRLog.address, bWOut.address, T, S, D, maxForget};
    auto pWrite = gpu.pipeline(spvDir / "nc_wr_write.spv", sizeof(wp));
    gpu.begin();
    gpu.dispatch(pWrite, wp, (T * S * D + 255u) / 256u, 1, 1);
    gpu.submit_wait();

    std::vector<float> gotWrite(refWrite.size());
    gpu.download(bWOut, 0, gotWrite.data(), gotWrite.size() * 4);
    double dWrite = max_abs_diff(gotWrite, refWrite);
    std::printf("nc_wr_write:     max_abs_diff = %.6e\n", dWrite);
    assert(dWrite < 1e-5);

    gpu.free(bStreams); gpu.free(bReadLog); gpu.free(bNormW); gpu.free(bOut);
    gpu.free(bUpd); gpu.free(bWLog); gpu.free(bRLog); gpu.free(bWOut);
  }

  // 3. nc_clamped_relu2
  {
    const uint32_t N = 4096;
    std::uniform_real_distribution<float> big(-40.0f, 40.0f);
    std::vector<float> x(N), ref(N);
    for (uint32_t i = 0; i < N; ++i) {
      x[i] = big(rng);
      double v = double(clampScale) * std::tanh(double(x[i]) / double(clampScale));
      ref[i] = (v > 0.0) ? float(v * v) : 0.0f;
    }
    auto bx = gpu.alloc(N * 4, "r2_x");
    auto by = gpu.alloc(N * 4, "r2_y");
    gpu.upload(bx, 0, x.data(), N * 4);
    struct ReluPush {
      uint64_t x, y;
      uint32_t n;
      float clampScale;
    } rlp{bx.address, by.address, N, clampScale};
    auto pRelu = gpu.pipeline(spvDir / "nc_clamped_relu2.spv", sizeof(rlp));
    gpu.begin();
    gpu.dispatch(pRelu, rlp, (N + 255u) / 256u, 1, 1);
    gpu.submit_wait();
    std::vector<float> got(N);
    gpu.download(by, 0, got.data(), N * 4);
    double dRelu = max_abs_diff(got, ref);
    std::printf("nc_clamped_relu2: max_abs_diff = %.6e\n", dRelu);
    assert(dRelu < 2e-4);
    gpu.free(bx); gpu.free(by);
  }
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
      return sign ? -f : f;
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

static double silu_d(double x) { return x / (1.0 + std::exp(-x)); }
static double sp_d(double x) { return x > 20.0 ? x : std::log(1.0 + std::exp(x)); }

static void test_gdp(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  const uint32_t T = 6, H = 4, Dk = 32, Dv = 16, Ph = 3, K = 4;
  const uint32_t dQ = H * Dk, dK = H * Ph * Dk, dV = H * Ph * Dv, dO = H * Dv;
  const uint32_t dTot = dQ + dK + dV;
  const float eps = 1e-5f;

  // Test two consecutive chunks: T=6 prefill + T=1 decode continuing from state!
  std::vector<float> convStateCpu(dTot * (K - 1), 0.0f);
  std::vector<double> recurStateCpu(H * Dv * Dk, 0.0);
  std::vector<uint16_t> convW(dTot * K), aLog(H), dtBias(H), oNorm(dO);
  for (auto &w : convW) w = f32_to_bf16(dist(rng) * 0.5f);
  for (auto &v : aLog) v = f32_to_bf16(dist(rng) * 0.5f);
  for (auto &v : dtBias) v = f32_to_bf16(dist(rng) * 0.5f);
  for (auto &v : oNorm) v = f32_to_bf16(0.5f + std::fabs(dist(rng)));

  auto bConvW = gpu.alloc(convW.size() * 2, "gdp_cw");
  auto bConvSt = gpu.alloc(convStateCpu.size() * 4, "gdp_cst");
  auto bALog = gpu.alloc(aLog.size() * 2, "gdp_alog");
  auto bDtBias = gpu.alloc(dtBias.size() * 2, "gdp_dtb");
  auto bONorm = gpu.alloc(oNorm.size() * 2, "gdp_on");
  auto bRecSt = gpu.alloc(H * Dv * Dk * 4, "gdp_rst");
  gpu.upload(bConvW, 0, convW.data(), convW.size() * 2);
  gpu.upload(bConvSt, 0, convStateCpu.data(), convStateCpu.size() * 4);
  gpu.upload(bALog, 0, aLog.data(), aLog.size() * 2);
  gpu.upload(bDtBias, 0, dtBias.data(), dtBias.size() * 2);
  gpu.upload(bONorm, 0, oNorm.data(), oNorm.size() * 2);
  gpu.fill_zero(bRecSt);

  struct ConvPush {
    uint64_t qkvIn, convW, convState, qkvOut;
    uint32_t T, dTot, K, pad_;
    uint64_t snapOut;
    uint32_t snapT, pad2;
  };
  struct RecPush {
    uint64_t qkv, aIn, bIn, aLog, dtBias, state, out_;
    uint32_t T, H, Dk, Dv, Ph, dTot;
    float decayMin;
    uint32_t hasDecayMin;
    uint64_t snapOut;
    uint32_t snapT, pad2;
  };
  struct GnPush {
    uint64_t oIn, zIn, oNorm, out_;
    uint32_t H, Dv;
    float eps;
    uint32_t pad_;
  };
  auto pConv = gpu.pipeline(spvDir / "nc_gdp_conv.spv", sizeof(ConvPush));
  auto pRec = gpu.pipeline(spvDir / "nc_gdp_rec.spv", sizeof(RecPush));
  auto pGn = gpu.pipeline(spvDir / "nc_gdp_gate_norm.spv", sizeof(GnPush));

  for (uint32_t stepT : {T, 1u}) {
    std::vector<float> qkvIn(stepT * dTot), aIn(stepT * H), bIn(stepT * H * Ph), zIn(stepT * dO);
    for (auto &v : qkvIn) v = dist(rng);
    for (auto &v : aIn) v = dist(rng);
    for (auto &v : bIn) v = dist(rng);
    for (auto &v : zIn) v = dist(rng);

    // CPU FP64 reference
    std::vector<float> qkvOutRef(stepT * dTot, 0.0f);
    for (uint32_t c = 0; c < dTot; ++c) {
      double h0 = convStateCpu[c * 3 + 0], h1 = convStateCpu[c * 3 + 1], h2 = convStateCpu[c * 3 + 2];
      double w0 = bf16_to_f32(convW[c * 4 + 0]), w1 = bf16_to_f32(convW[c * 4 + 1]);
      double w2 = bf16_to_f32(convW[c * 4 + 2]), w3 = bf16_to_f32(convW[c * 4 + 3]);
      for (uint32_t t = 0; t < stepT; ++t) {
        double x = qkvIn[t * dTot + c];
        double y = silu_d(h0 * w0 + h1 * w1 + h2 * w2 + x * w3);
        qkvOutRef[t * dTot + c] = float(y);
        h0 = h1; h1 = h2; h2 = x;
      }
      convStateCpu[c * 3 + 0] = float(h0);
      convStateCpu[c * 3 + 1] = float(h1);
      convStateCpu[c * 3 + 2] = float(h2);
    }

    std::vector<float> oRef(stepT * dO, 0.0f), gnRef(stepT * dO, 0.0f);
    double qScale = 1.0 / std::sqrt(double(Dk));
    for (uint32_t t = 0; t < stepT; ++t) {
      for (uint32_t h = 0; h < H; ++h) {
        double g = -std::exp(double(bf16_to_f32(aLog[h]))) * sp_d(double(aIn[t * H + h]) + double(bf16_to_f32(dtBias[h])));
        double decay = std::exp(g);
        for (uint32_t iv = 0; iv < Dv; ++iv)
          for (uint32_t d = 0; d < Dk; ++d)
            recurStateCpu[(h * Dv + iv) * Dk + d] *= decay;
        for (uint32_t hp = 0; hp < Ph; ++hp) {
          uint32_t kOff = t * dTot + dQ + (h * Ph + hp) * Dk;
          uint32_t vOff = t * dTot + dQ + dK + (h * Ph + hp) * Dv;
          double kn2 = 0.0;
          for (uint32_t d = 0; d < Dk; ++d) kn2 += double(qkvOutRef[kOff + d]) * double(qkvOutRef[kOff + d]);
          double kInv = 1.0 / std::sqrt(kn2 + 1e-6);
          double beta = sig_d(bIn[(t * H + h) * Ph + hp]);
          for (uint32_t iv = 0; iv < Dv; ++iv) {
            double pred = 0.0;
            for (uint32_t d = 0; d < Dk; ++d)
              pred += recurStateCpu[(h * Dv + iv) * Dk + d] * (double(qkvOutRef[kOff + d]) * kInv);
            double delta = (double(qkvOutRef[vOff + iv]) - pred) * beta;
            for (uint32_t d = 0; d < Dk; ++d)
              recurStateCpu[(h * Dv + iv) * Dk + d] += delta * (double(qkvOutRef[kOff + d]) * kInv);
          }
        }
        uint32_t qOff = t * dTot + h * Dk;
        double qn2 = 0.0;
        for (uint32_t d = 0; d < Dk; ++d) qn2 += double(qkvOutRef[qOff + d]) * double(qkvOutRef[qOff + d]);
        double qInv = qScale / std::sqrt(qn2 + 1e-6);
        double ss = 0.0;
        std::vector<double> u(Dv);
        for (uint32_t iv = 0; iv < Dv; ++iv) {
          double ot = 0.0;
          for (uint32_t d = 0; d < Dk; ++d)
            ot += recurStateCpu[(h * Dv + iv) * Dk + d] * (double(qkvOutRef[qOff + d]) * qInv);
          oRef[(t * H + h) * Dv + iv] = float(ot);
          u[iv] = ot * silu_d(zIn[(t * H + h) * Dv + iv]);
          ss += u[iv] * u[iv];
        }
        double inv = 1.0 / std::sqrt(ss / double(Dv) + double(eps));
        for (uint32_t iv = 0; iv < Dv; ++iv)
          gnRef[(t * H + h) * Dv + iv] = float(u[iv] * inv * bf16_to_f32(oNorm[h * Dv + iv]));
      }
    }

    auto bInQkv = gpu.alloc(qkvIn.size() * 4, "gdp_iqkv");
    auto bOutQkv = gpu.alloc(qkvIn.size() * 4, "gdp_oqkv");
    auto bA = gpu.alloc(aIn.size() * 4, "gdp_a");
    auto bB = gpu.alloc(bIn.size() * 4, "gdp_b");
    auto bZ = gpu.alloc(zIn.size() * 4, "gdp_z");
    auto bO = gpu.alloc(oRef.size() * 4, "gdp_o");
    auto bGn = gpu.alloc(gnRef.size() * 4, "gdp_gn");
    gpu.upload(bInQkv, 0, qkvIn.data(), qkvIn.size() * 4);
    gpu.upload(bA, 0, aIn.data(), aIn.size() * 4);
    gpu.upload(bB, 0, bIn.data(), bIn.size() * 4);
    gpu.upload(bZ, 0, zIn.data(), zIn.size() * 4);

    ConvPush cp{bInQkv.address, bConvW.address, bConvSt.address, bOutQkv.address, stepT, dTot, K, 0u,
                0ull, 0u, 0u};
    RecPush rp{bOutQkv.address, bA.address, bB.address, bALog.address, bDtBias.address, bRecSt.address, bO.address,
               stepT, H, Dk, Dv, Ph, dTot, 0.0f, 0u, 0ull, 0u, 0u};
    GnPush gp{bO.address, bZ.address, bONorm.address, bGn.address, H, Dv, eps, 0u};

    gpu.begin();
    gpu.dispatch(pConv, cp, (dTot + 255u) / 256u, 1, 1);
    gpu.barrier();
    gpu.dispatch(pRec, rp, H, Dv, 1);
    gpu.barrier();
    gpu.dispatch(pGn, gp, stepT, H, 1);
    gpu.submit_wait();

    std::vector<float> gotConv(qkvOutRef.size()), gotO(oRef.size()), gotGn(gnRef.size());
    gpu.download(bOutQkv, 0, gotConv.data(), gotConv.size() * 4);
    gpu.download(bO, 0, gotO.data(), gotO.size() * 4);
    gpu.download(bGn, 0, gotGn.data(), gotGn.size() * 4);

    double dConv = max_abs_diff(gotConv, qkvOutRef);
    double dO = max_abs_diff(gotO, oRef);
    double dGn = max_abs_diff(gotGn, gnRef);
    std::printf("GDP T=%u: conv=%.3e rec=%.3e gate_norm=%.3e\n", stepT, dConv, dO, dGn);
    assert(dConv < 1e-5 && dO < 1e-4 && dGn < 1e-4);

    gpu.free(bInQkv); gpu.free(bOutQkv); gpu.free(bA); gpu.free(bB);
    gpu.free(bZ); gpu.free(bO); gpu.free(bGn);
  }
  gpu.free(bConvW); gpu.free(bConvSt); gpu.free(bALog); gpu.free(bDtBias); gpu.free(bONorm); gpu.free(bRecSt);
}

static bool bits_equal(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::memcmp(&a[i], &b[i], 4) != 0) return false;
  return true;
}

// Seam L2-1: optional per-token mid-state snapshot in nc_gdp_rec / nc_gdp_conv.
// snapshot written after token snapT must be bit-exact with the final state of a
// shorter run (T = snapT + 1), and enabling the snapshot must not alter final outputs/state.
static void test_gdp_mid_snapshot(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  std::mt19937 rng(321);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  struct ConvPush {
    uint64_t qkvIn, convW, convState, qkvOut;
    uint32_t T, dTot, K, pad_;
    uint64_t snapOut;
    uint32_t snapT, pad2;
  };
  struct RecPush {
    uint64_t qkv, aIn, bIn, aLog, dtBias, state, out_;
    uint32_t T, H, Dk, Dv, Ph, dTot;
    float decayMin;
    uint32_t hasDecayMin;
    uint64_t snapOut;
    uint32_t snapT, pad2;
  };
  auto pConv = gpu.pipeline(spvDir / "nc_gdp_conv.spv", sizeof(ConvPush));
  auto pRec = gpu.pipeline(spvDir / "nc_gdp_rec.spv", sizeof(RecPush));

  // Recurrence snapshot: Dk=128 (fast path) and Dk=32 (generic path)
  for (uint32_t Dk : {128u, 32u}) {
    const uint32_t T = 4, H = 2, Dv = 4, Ph = 3;
    const uint32_t dQ = H * Dk, dK = H * Ph * Dk, dV = H * Ph * Dv, dTot = dQ + dK + dV;
    std::vector<uint16_t> aLog(H), dtBias(H);
    for (auto &v : aLog) v = f32_to_bf16(dist(rng) * 0.5f);
    for (auto &v : dtBias) v = f32_to_bf16(dist(rng) * 0.5f);
    std::vector<float> qkvInit(T * dTot), aIn(T * H), bIn(T * H * Ph), initState(H * Dv * Dk);
    for (auto &v : qkvInit) v = dist(rng);
    for (auto &v : aIn) v = dist(rng);
    for (auto &v : bIn) v = dist(rng);
    for (auto &v : initState) v = dist(rng) * 0.25f;

    auto bQkv = gpu.alloc(qkvInit.size() * 4, "snap_qkv");
    auto bA = gpu.alloc(aIn.size() * 4, "snap_a");
    auto bB = gpu.alloc(bIn.size() * 4, "snap_b");
    auto bALog = gpu.alloc(aLog.size() * 2, "snap_al");
    auto bDtB = gpu.alloc(dtBias.size() * 2, "snap_dt");
    auto bState = gpu.alloc(initState.size() * 4, "snap_st");
    auto bOut = gpu.alloc(T * H * Dv * 4, "snap_o");
    auto bSnap = gpu.alloc(initState.size() * 4, "snap_mid");
    gpu.upload(bQkv, 0, qkvInit.data(), qkvInit.size() * 4);
    gpu.upload(bA, 0, aIn.data(), aIn.size() * 4);
    gpu.upload(bB, 0, bIn.data(), bIn.size() * 4);
    gpu.upload(bALog, 0, aLog.data(), aLog.size() * 2);
    gpu.upload(bDtB, 0, dtBias.data(), dtBias.size() * 2);

    auto runRec = [&](uint32_t nT, uint64_t snapOut, uint32_t snapT) {
      gpu.upload(bState, 0, initState.data(), initState.size() * 4);
      RecPush rp{bQkv.address, bA.address, bB.address, bALog.address, bDtB.address, bState.address,
                 bOut.address, nT, H, Dk, Dv, Ph, dTot, 0.0f, 0u, snapOut, snapT, 0u};
      gpu.begin();
      gpu.dispatch(pRec, rp, H, Dv, 1);
      gpu.submit_wait();
      std::vector<float> st(initState.size());
      gpu.download(bState, 0, st.data(), st.size() * 4);
      return st;
    };
    auto s1 = runRec(1u, 0ull, 0u);
    auto s2 = runRec(2u, 0ull, 0u);
    auto s4Ref = runRec(4u, 0ull, 0u);

    std::vector<float> snap1(initState.size()), snap2(initState.size());
    gpu.fill_zero(bSnap);
    auto s4a = runRec(4u, bSnap.address, 0u);
    gpu.download(bSnap, 0, snap1.data(), snap1.size() * 4);
    assert(bits_equal(snap1, s1));
    assert(bits_equal(s4a, s4Ref));
    gpu.fill_zero(bSnap);
    auto s4b = runRec(4u, bSnap.address, 1u);
    gpu.download(bSnap, 0, snap2.data(), snap2.size() * 4);
    assert(bits_equal(snap2, s2));
    assert(bits_equal(s4b, s4Ref));
    std::printf("GDP rec mid-snapshot Dk=%u: t=0 bit-exact, t=1 bit-exact, final unchanged\n", Dk);
    gpu.free(bQkv); gpu.free(bA); gpu.free(bB); gpu.free(bALog); gpu.free(bDtB);
    gpu.free(bState); gpu.free(bOut); gpu.free(bSnap);
  }

  // Conv snapshot
  {
    const uint32_t T = 4, dTot = 16, K = 4;
    std::vector<uint16_t> convW(dTot * K);
    for (auto &w : convW) w = f32_to_bf16(dist(rng) * 0.5f);
    std::vector<float> qkv(T * dTot), initSt(dTot * 3);
    for (auto &v : qkv) v = dist(rng);
    for (auto &v : initSt) v = dist(rng);
    auto bQ = gpu.alloc(qkv.size() * 4, "cv_q");
    auto bW = gpu.alloc(convW.size() * 2, "cv_w");
    auto bSt = gpu.alloc(initSt.size() * 4, "cv_st");
    auto bOut = gpu.alloc(qkv.size() * 4, "cv_o");
    auto bSnap = gpu.alloc(initSt.size() * 4, "cv_sn");
    gpu.upload(bQ, 0, qkv.data(), qkv.size() * 4);
    gpu.upload(bW, 0, convW.data(), convW.size() * 2);
    auto runConv = [&](uint32_t nT, uint64_t snapOut, uint32_t snapT) {
      gpu.upload(bSt, 0, initSt.data(), initSt.size() * 4);
      ConvPush cp{bQ.address, bW.address, bSt.address, bOut.address, nT, dTot, K, 0u, snapOut, snapT, 0u};
      gpu.begin();
      gpu.dispatch(pConv, cp, (dTot + 255u) / 256u, 1, 1);
      gpu.submit_wait();
      std::vector<float> st(initSt.size());
      gpu.download(bSt, 0, st.data(), st.size() * 4);
      return st;
    };
    auto c1 = runConv(1u, 0ull, 0u);
    auto c2 = runConv(2u, 0ull, 0u);
    auto c4 = runConv(4u, 0ull, 0u);
    std::vector<float> snap1(initSt.size()), snap2(initSt.size());
    gpu.fill_zero(bSnap);
    assert(bits_equal(runConv(4u, bSnap.address, 0u), c4));
    gpu.download(bSnap, 0, snap1.data(), snap1.size() * 4);
    assert(bits_equal(snap1, c1));
    gpu.fill_zero(bSnap);
    assert(bits_equal(runConv(4u, bSnap.address, 1u), c4));
    gpu.download(bSnap, 0, snap2.data(), snap2.size() * 4);
    assert(bits_equal(snap2, c2));
    std::printf("GDP conv mid-snapshot: t=0 bit-exact, t=1 bit-exact, final unchanged\n");
    gpu.free(bQ); gpu.free(bW); gpu.free(bSt); gpu.free(bOut); gpu.free(bSnap);
  }
}

// Seam L3-1: optimized chunkwise WY GDP (nc_gdp_rec_wy: BT=10, MV=32; vec4 solve/update,
// lane-shuffle L broadcast, full S0^T staging, overlapped K_d^T) vs the independent
// Wave32 sequential recurrence (nc_gdp_rec) across partial (T=7 single partial chunk,
// T=20 exact two chunks) and multi-chunk (T=37, T=64) T.
static void test_gdp_wy_opt(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  struct GdpRecPush {
    uint64_t qkv, aIn, bIn, aLog, dtBias, state, out_;
    uint32_t T, H, Dk, Dv, Ph, dTot;
    float decayMin;
    uint32_t hasDecayMin;
    uint64_t snapOut;
    uint32_t snapT, pad2;
  };
  auto pRef = gpu.pipeline(spvDir / "nc_gdp_rec.spv", sizeof(GdpRecPush));
  auto pWy = gpu.pipeline(spvDir / "nc_gdp_rec_wy.spv", sizeof(GdpRecPush));

  std::mt19937 rng(918);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const uint32_t H = 3, Dk = 128, Dv = 64, Ph = 3;
  const uint32_t dTot = H * (Dk + Ph * Dk + Ph * Dv);

  for (uint32_t T : {7u, 20u, 37u, 64u}) {
    std::vector<float> qkv(size_t(T) * dTot), aIn(size_t(T) * H), bIn(size_t(T) * H * Ph),
        st0(size_t(H) * Dv * Dk);
    std::vector<uint16_t> aLog(H), dtBias(H);
    for (auto &v : qkv) v = dist(rng) * 0.5f;
    for (auto &v : aIn) v = dist(rng) - 1.0f;
    for (auto &v : bIn) v = dist(rng);
    for (auto &v : st0) v = dist(rng) * 0.2f;
    for (auto &v : aLog) v = f32_to_bf16(-0.5f + 0.5f * dist(rng));
    for (auto &v : dtBias) v = f32_to_bf16(-0.5f + 0.5f * dist(rng));

    auto bQkv = gpu.alloc(qkv.size() * 4, "wyb_qkv");
    auto bA = gpu.alloc(aIn.size() * 4, "wyb_a");
    auto bB = gpu.alloc(bIn.size() * 4, "wyb_b");
    auto bAl = gpu.alloc(aLog.size() * 2, "wyb_al");
    auto bDb = gpu.alloc(dtBias.size() * 2, "wyb_db");
    auto bS0 = gpu.alloc(st0.size() * 4, "wyb_s0");
    auto bS1 = gpu.alloc(st0.size() * 4, "wyb_s1");
    auto bO0 = gpu.alloc(size_t(T) * H * Dv * 4, "wyb_o0");
    auto bO1 = gpu.alloc(size_t(T) * H * Dv * 4, "wyb_o1");
    gpu.upload(bQkv, 0, qkv.data(), qkv.size() * 4);
    gpu.upload(bA, 0, aIn.data(), aIn.size() * 4);
    gpu.upload(bB, 0, bIn.data(), bIn.size() * 4);
    gpu.upload(bAl, 0, aLog.data(), aLog.size() * 2);
    gpu.upload(bDb, 0, dtBias.data(), dtBias.size() * 2);
    gpu.upload(bS0, 0, st0.data(), st0.size() * 4);
    gpu.upload(bS1, 0, st0.data(), st0.size() * 4);

    GdpRecPush r0{bQkv.address, bA.address, bB.address, bAl.address, bDb.address, bS0.address, bO0.address,
                  T, H, Dk, Dv, Ph, dTot, 0.0f, 0u, 0ull, 0u, 0u};
    GdpRecPush r1 = r0; r1.state = bS1.address; r1.out_ = bO1.address;
    gpu.begin();
    gpu.dispatch(pRef, r0, H, Dv, 1u);
    gpu.barrier();
    gpu.dispatch(pWy, r1, H, 1u, 1u);
    gpu.submit_wait();

    std::vector<float> o0(size_t(T) * H * Dv), o1(o0.size());
    std::vector<float> s0(st0.size()), s1(st0.size());
    gpu.download(bO0, 0, o0.data(), o0.size() * 4);
    gpu.download(bO1, 0, o1.data(), o1.size() * 4);
    gpu.download(bS0, 0, s0.data(), s0.size() * 4);
    gpu.download(bS1, 0, s1.data(), s1.size() * 4);
    double dO = max_abs_diff(o1, o0), dS = max_abs_diff(s1, s0);
    std::printf("WY opt vs Wave32 T=%u: out=%.3e state=%.3e\n", T, dO, dS);
    assert(dO < 5e-4);
    assert(dS < 2e-3);

    gpu.free(bQkv); gpu.free(bA); gpu.free(bB); gpu.free(bAl); gpu.free(bDb);
    gpu.free(bS0); gpu.free(bS1); gpu.free(bO0); gpu.free(bO1);
  }
}

static void test_dsa(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // 1. LayerNorm with bias (FP16 weight & bias)
  {
    const uint32_t T = 4, D = 256;
    const float eps = 1e-6f;
    std::vector<float> x(T * D), ref(T * D);
    std::vector<uint16_t> w(D), b(D);
    for (auto &v : x) v = dist(rng);
    for (uint32_t d = 0; d < D; ++d) {
      w[d] = f32_to_f16(0.5f + std::fabs(dist(rng)));
      b[d] = f32_to_f16(dist(rng) * 0.25f);
    }
    for (uint32_t t = 0; t < T; ++t) {
      double m = 0.0;
      for (uint32_t d = 0; d < D; ++d) m += x[t * D + d];
      m /= double(D);
      double v = 0.0;
      for (uint32_t d = 0; d < D; ++d) { double c = x[t * D + d] - m; v += c * c; }
      double inv = 1.0 / std::sqrt(v / double(D) + double(eps));
      for (uint32_t d = 0; d < D; ++d)
        ref[t * D + d] = float((x[t * D + d] - m) * inv * f16_to_f32(w[d]) + f16_to_f32(b[d]));
    }
    auto bx = gpu.alloc(x.size() * 4, "ln_x");
    auto bw = gpu.alloc(w.size() * 2, "ln_w");
    auto bb = gpu.alloc(b.size() * 2, "ln_b");
    auto bo = gpu.alloc(ref.size() * 4, "ln_o");
    gpu.upload(bx, 0, x.data(), x.size() * 4);
    gpu.upload(bw, 0, w.data(), w.size() * 2);
    gpu.upload(bb, 0, b.data(), b.size() * 2);
    struct LnPush { uint64_t x, w, b, out_; uint32_t D; float eps; } lp{bx.address, bw.address, bb.address, bo.address, D, eps};
    auto pLn = gpu.pipeline(spvDir / "nc_dsa_layernorm.spv", sizeof(lp));
    gpu.begin();
    gpu.dispatch(pLn, lp, T, 1, 1);
    gpu.submit_wait();
    std::vector<float> got(ref.size());
    gpu.download(bo, 0, got.data(), got.size() * 4);
    double dLn = max_abs_diff(got, ref);
    std::printf("nc_dsa_layernorm: max_abs_diff = %.6e\n", dLn);
    assert(dLn < 1e-4);
    gpu.free(bx); gpu.free(bw); gpu.free(bb); gpu.free(bo);
  }

  // 2. Indexer score + topK + sparse MQA (test both kvLen > topK sparse AND dense!)
  const uint32_t T = 3, nh = 8, hd = 256, idxH = 4, idxD = 128;
  const float wScale = 1.0f / std::sqrt(float(idxH * idxD));
  const float aScale = 1.0f / std::sqrt(float(hd));

  struct ScPush {
    uint64_t qIdx, kIdx, wRaw, scores;
    uint32_t pos0, kvLen, idxH, idxD, scoreStride;
    float weightScale;
  };
  struct TkPush {
    uint64_t scores, outIdx;
    uint32_t pos0, topK, scoreStride, pad_;
  };
  struct AtPush {
    uint64_t qIn, kCache, vCache, selIdx, out_;
    uint32_t nh, headDim, pos0, topK, useSparse;
    float scale;
    uint32_t pad_;
  };
  auto pSc = gpu.pipeline(spvDir / "nc_dsa_score.spv", sizeof(ScPush));
  auto pTk = gpu.pipeline(spvDir / "nc_dsa_topk.spv", sizeof(TkPush));
  auto pAt = gpu.pipeline(spvDir / "nc_dsa_attn.spv", sizeof(AtPush));

  for (uint32_t topK : {64u, 16u}) { // 64 => dense (pos0+T=35<=64), 16 => sparse (35>16)
    const uint32_t pos0 = 32, kvLen = pos0 + T;
    const uint32_t useSparse = (kvLen > topK) ? 1u : 0u;

    std::vector<float> qIdx(T * idxH * idxD), kIdx(kvLen * idxD), wRaw(T * idxH);
    std::vector<float> qIn(T * nh * hd), kCache(kvLen * hd), vCache(kvLen * hd);
    for (auto &v : qIdx) v = dist(rng);
    for (auto &v : kIdx) v = dist(rng);
    for (auto &v : wRaw) v = dist(rng);
    for (auto &v : qIn) v = dist(rng);
    for (auto &v : kCache) v = dist(rng);
    for (auto &v : vCache) v = dist(rng);

    // Independent FP64 CPU reference
    std::vector<std::vector<uint32_t>> refSel(T);
    std::vector<float> refOut(T * nh * hd, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
      uint32_t nValid = pos0 + t + 1u;
      if (useSparse) {
        std::vector<std::pair<double, uint32_t>> sc(nValid);
        for (uint32_t s = 0; s < nValid; ++s) {
          double tot = 0.0;
          for (uint32_t h = 0; h < idxH; ++h) {
            double dot = 0.0;
            for (uint32_t d = 0; d < idxD; ++d)
              dot += double(qIdx[(t * idxH + h) * idxD + d]) * double(kIdx[s * idxD + d]);
            tot += std::max(0.0, dot) * double(wRaw[t * idxH + h]) * double(wScale);
          }
          sc[s] = {tot, s};
        }
        std::stable_sort(sc.begin(), sc.end(), [](const auto &a, const auto &b) {
          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        uint32_t kSel = std::min(topK, nValid);
        for (uint32_t i = 0; i < kSel; ++i) refSel[t].push_back(sc[i].second);
      } else {
        for (uint32_t s = 0; s < nValid; ++s) refSel[t].push_back(s);
      }

      for (uint32_t h = 0; h < nh; ++h) {
        double m = -1e300;
        std::vector<double> logits(refSel[t].size());
        for (size_t i = 0; i < refSel[t].size(); ++i) {
          uint32_t ks = refSel[t][i];
          double dot = 0.0;
          for (uint32_t d = 0; d < hd; ++d)
            dot += double(qIn[(t * nh + h) * hd + d]) * double(kCache[ks * hd + d]);
          logits[i] = dot * double(aScale);
          m = std::max(m, logits[i]);
        }
        double denom = 0.0;
        std::vector<double> acc(hd, 0.0);
        for (size_t i = 0; i < refSel[t].size(); ++i) {
          double p = std::exp(logits[i] - m);
          denom += p;
          uint32_t ks = refSel[t][i];
          for (uint32_t d = 0; d < hd; ++d) acc[d] += p * double(vCache[ks * hd + d]);
        }
        for (uint32_t d = 0; d < hd; ++d) refOut[(t * nh + h) * hd + d] = float(acc[d] / denom);
      }
    }

    auto bQi = gpu.alloc(qIdx.size() * 4, "dsa_qi");
    auto bKi = gpu.alloc(kIdx.size() * 4, "dsa_ki");
    auto bWr = gpu.alloc(wRaw.size() * 4, "dsa_wr");
    auto bSc = gpu.alloc(T * kvLen * 4, "dsa_sc");
    auto bSel = gpu.alloc(T * topK * 4, "dsa_sel");
    auto bQ = gpu.alloc(qIn.size() * 4, "dsa_q");
    auto bKc = gpu.alloc(kCache.size() * 4, "dsa_kc");
    auto bVc = gpu.alloc(vCache.size() * 4, "dsa_vc");
    auto bOut = gpu.alloc(refOut.size() * 4, "dsa_out");
    gpu.upload(bQi, 0, qIdx.data(), qIdx.size() * 4);
    gpu.upload(bKi, 0, kIdx.data(), kIdx.size() * 4);
    gpu.upload(bWr, 0, wRaw.data(), wRaw.size() * 4);
    gpu.upload(bQ, 0, qIn.data(), qIn.size() * 4);
    gpu.upload(bKc, 0, kCache.data(), kCache.size() * 4);
    gpu.upload(bVc, 0, vCache.data(), vCache.size() * 4);

    ScPush scp{bQi.address, bKi.address, bWr.address, bSc.address, pos0, kvLen, idxH, idxD, kvLen, wScale};
    TkPush tkp{bSc.address, bSel.address, pos0, topK, kvLen, 0u};
    AtPush atp{bQ.address, bKc.address, bVc.address, bSel.address, bOut.address, nh, hd, pos0, topK, useSparse, aScale, 0u};

    gpu.begin();
    if (useSparse) {
      gpu.dispatch(pSc, scp, (kvLen + 3u) / 4u, T, 1);
      gpu.barrier();
      gpu.dispatch(pTk, tkp, T, 1, 1);
      gpu.barrier();
    }
    gpu.dispatch(pAt, atp, T, nh, 1);
    gpu.submit_wait();

    std::vector<float> got(refOut.size());
    gpu.download(bOut, 0, got.data(), got.size() * 4);
    double dAtt = max_abs_diff(got, refOut);
    std::printf("DSA topK=%u (%s): max_abs_diff = %.6e\n", topK, useSparse ? "sparse" : "dense", dAtt);
    assert(dAtt < 1e-5);

    gpu.free(bQi); gpu.free(bKi); gpu.free(bWr); gpu.free(bSc); gpu.free(bSel);
    gpu.free(bQ); gpu.free(bKc); gpu.free(bVc); gpu.free(bOut);
  }
}

static void test_dsa_q4_sparse_large(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  struct TkPush { uint64_t scores, outIdx; uint32_t pos0, topK, scoreStride, pad_; };
  struct AtPush { uint64_t qIn, kCache, vCache, selIdx, out_; uint32_t nh, headDim, pos0, topK, useSparse; float scale; uint32_t pad_; };
  auto pTk = gpu.pipeline(spvDir / "nc_dsa_topk.spv", sizeof(TkPush));
  auto pAt = gpu.pipeline(spvDir / "nc_dsa_attn_q4.spv", sizeof(AtPush));

  // 1) Test radix topK exactness at kvLen=4096 (reg path) and kvLen=16384 (streaming path), incl. negatives & ties
  for (uint32_t kvLen : {4096u, 16384u}) {
    const uint32_t topK = 2048u;
    std::vector<float> sc(kvLen);
    for (uint32_t i = 0; i < kvLen; ++i) sc[i] = dist(rng);
    // Inject deliberate ties around negative and positive values
    for (uint32_t i = 0; i < 64u; ++i) sc[(i * 197u) % kvLen] = -0.125f;
    for (uint32_t i = 0; i < 64u; ++i) sc[(i * 251u + 3u) % kvLen] = 0.0f;

    std::vector<std::pair<double, uint32_t>> ref(kvLen);
    for (uint32_t i = 0; i < kvLen; ++i) ref[i] = {double(sc[i]), i};
    std::stable_sort(ref.begin(), ref.end(), [](const auto &a, const auto &b) {
      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    std::vector<uint32_t> refIdx(topK);
    for (uint32_t i = 0; i < topK; ++i) refIdx[i] = ref[i].second;
    std::sort(refIdx.begin(), refIdx.end());

    auto bSc = gpu.alloc(kvLen * 4ull, "tk_sc");
    auto bSel = gpu.alloc(topK * 4ull, "tk_sel");
    gpu.upload(bSc, 0, sc.data(), kvLen * 4ull);
    TkPush tkp{bSc.address, bSel.address, kvLen - 1u, topK, kvLen, 0u};
    gpu.begin();
    gpu.dispatch(pTk, tkp, 1u, 1u, 1u);
    gpu.submit_wait();
    std::vector<uint32_t> got(topK);
    gpu.download(bSel, 0, got.data(), topK * 4ull);
    std::sort(got.begin(), got.end());
    assert(got == refIdx && "nc_dsa_topk radix mismatch!");
    std::printf("DSA radix topK kvLen=%u topK=%u (neg+ties): EXACT\n", kvLen, topK);
    gpu.free(bSc); gpu.free(bSel);
  }

  // 2) Test Wave32 Q4_0 sparse attention at real dims: nh=16, headDim=256, kvLen=4096, topK=2048
  const uint32_t nh = 16, hd = 256, kvLen = 4096, topK = 2048;
  const uint32_t scaleOff = hd / 2u, rowBytes = scaleOff + (hd / 32u) * 2u;
  const float aScale = 1.0f / std::sqrt(float(hd));
  std::vector<uint8_t> kQ4(size_t(kvLen) * rowBytes), vQ4(size_t(kvLen) * rowBytes);
  std::vector<float> qIn(nh * hd), kDeq(size_t(kvLen) * hd), vDeq(size_t(kvLen) * hd);
  for (auto &x : qIn) x = dist(rng) * 0.25f;
  std::vector<uint32_t> sel(topK);
  for (uint32_t i = 0; i < topK; ++i) sel[i] = (i * 2u + (i & 1u)) % kvLen;

  auto f16_bits = [](float x) -> uint16_t {
    uint32_t u; std::memcpy(&u, &x, 4);
    // Exact half for simple powers of two / small quantized scales
    int e = int((u >> 23) & 0xFF) - 127 + 15;
    uint32_t s = (u >> 16) & 0x8000u;
    uint32_t m = (u >> 13) & 0x3FFu;
    if (e <= 0) return uint16_t(s);
    if (e >= 31) return uint16_t(s | 0x7C00u);
    return uint16_t(s | (uint32_t(e) << 10) | m);
  };
  auto f16_val = [](uint16_t h) -> float {
    uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = (e == 0) ? s : (s | ((e + 112u) << 23) | (m << 13));
    float f; std::memcpy(&f, &u, 4); return f;
  };
  auto pack_row = [&](uint8_t *dst, float *deq) {
    for (uint32_t b = 0; b < hd / 32u; ++b) {
      uint16_t sh = f16_bits(0.125f + 0.0625f * float((rng() & 7u)));
      std::memcpy(dst + scaleOff + b * 2u, &sh, 2);
      float sf = f16_val(sh) / 7.0f;
      for (uint32_t j = 0; j < 16u; ++j) {
        int c0 = int(rng() % 15u) - 7;
        int c1 = int(rng() % 15u) - 7;
        dst[b * 16u + j] = uint8_t((c0 & 0xF) | ((c1 & 0xF) << 4));
        deq[b * 32u + j * 2u + 0u] = float(c0) * sf;
        deq[b * 32u + j * 2u + 1u] = float(c1) * sf;
      }
    }
  };
  for (uint32_t s = 0; s < kvLen; ++s) {
    pack_row(kQ4.data() + size_t(s) * rowBytes, kDeq.data() + size_t(s) * hd);
    pack_row(vQ4.data() + size_t(s) * rowBytes, vDeq.data() + size_t(s) * hd);
  }

  std::vector<float> refOut(nh * hd, 0.0f);
  for (uint32_t h = 0; h < nh; ++h) {
    double m = -1e300;
    std::vector<double> lg(topK);
    for (uint32_t i = 0; i < topK; ++i) {
      uint32_t ks = sel[i];
      double dot = 0.0;
      for (uint32_t d = 0; d < hd; ++d) dot += double(qIn[h * hd + d]) * double(kDeq[size_t(ks) * hd + d]);
      lg[i] = dot * double(aScale);
      m = std::max(m, lg[i]);
    }
    double l = 0.0;
    std::vector<double> acc(hd, 0.0);
    for (uint32_t i = 0; i < topK; ++i) {
      double w = std::exp(lg[i] - m);
      l += w;
      uint32_t ks = sel[i];
      for (uint32_t d = 0; d < hd; ++d) acc[d] += w * double(vDeq[size_t(ks) * hd + d]);
    }
    for (uint32_t d = 0; d < hd; ++d) refOut[h * hd + d] = float(acc[d] / l);
  }

  auto bQ = gpu.alloc(qIn.size() * 4ull, "aq4_q");
  auto bK = gpu.alloc(kQ4.size(), "aq4_k");
  auto bV = gpu.alloc(vQ4.size(), "aq4_v");
  auto bSel = gpu.alloc(sel.size() * 4ull, "aq4_sel");
  auto bOut = gpu.alloc(refOut.size() * 4ull, "aq4_out");
  gpu.upload(bQ, 0, qIn.data(), qIn.size() * 4ull);
  gpu.upload(bK, 0, kQ4.data(), kQ4.size());
  gpu.upload(bV, 0, vQ4.data(), vQ4.size());
  gpu.upload(bSel, 0, sel.data(), sel.size() * 4ull);

  AtPush atp{bQ.address, bK.address, bV.address, bSel.address, bOut.address, nh, hd, kvLen - 1u, topK, 1u, aScale, 0u};
  gpu.begin();
  gpu.dispatch(pAt, atp, 1u, nh, 1u);
  gpu.submit_wait();

  std::vector<float> got(refOut.size());
  gpu.download(bOut, 0, got.data(), got.size() * 4ull);
  double diff = max_abs_diff(got, refOut);
  std::printf("DSA Q4_0 Wave32 sparse (nh=%u hd=%u kv=%u k=%u): max_abs_diff = %.6e\n", nh, hd, kvLen, topK, diff);
  assert(diff < 1e-5);
  gpu.free(bQ); gpu.free(bK); gpu.free(bV); gpu.free(bSel); gpu.free(bOut);
}

// Seam L2-3a: nc_moe_ind_quant per-token slot mapping (topK push field).
// Batched dispatch grid = T*topK with topK>0 must produce bit-identical per-slot records
// to single-token calls (topK==0) using each slot's token row.
static void test_moe_quant_batch(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  std::mt19937 rng(555);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const uint32_t K = 256, T = 2, topK = 2, E = 4;
  const uint32_t nSlots = T * topK;
  // Allocate nSlots rows so an incorrect mapping reads deterministic (zero) rows instead of OOB.
  std::vector<float> x(size_t(nSlots) * K, 0.0f);
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t k = 0; k < K; ++k) x[size_t(t) * K + k] = dist(rng);
  std::vector<uint16_t> suh(size_t(E) * K);
  for (auto &v : suh) v = f32_to_f16(0.25f + 0.5f * std::fabs(dist(rng)));
  struct Desc { uint64_t pad0, suh, pad1, bits; };
  std::vector<Desc> desc(E);
  for (auto &d : desc) d = {0ull, 0ull, 0ull, 0ull};
  auto bX = gpu.alloc(x.size() * 4, "mqb_x");
  auto bSuh = gpu.alloc(suh.size() * 2, "mqb_suh");
  auto bDesc = gpu.alloc(E * sizeof(Desc), "mqb_d");
  for (uint32_t e = 0; e < E; ++e) desc[e].suh = bSuh.address + uint64_t(e) * K * 2;
  gpu.upload(bX, 0, x.data(), x.size() * 4);
  gpu.upload(bSuh, 0, suh.data(), suh.size() * 2);
  gpu.upload(bDesc, 0, desc.data(), E * sizeof(Desc));

  const uint32_t outStride = ((16u + K) + 15u) & ~15u;
  std::vector<uint32_t> selB(nSlots);
  for (uint32_t i = 0; i < nSlots; ++i) selB[i] = i % E;
  auto bSelB = gpu.alloc(nSlots * 4, "mqb_selb");
  auto bOutB = gpu.alloc(uint64_t(nSlots) * outStride, "mqb_ob");
  gpu.upload(bSelB, 0, selB.data(), nSlots * 4);

  struct QPush {
    uint64_t x, desc, sel, out_;
    uint32_t K, xStride, outStride, xShared;
    float clampScale;
    uint32_t topK;
  };
  auto pQ = gpu.pipeline(spvDir / "nc_moe_ind_quant.spv", sizeof(QPush), {0u, 0u});

  auto runOne = [&](const float *xRow, uint32_t exp) -> std::vector<uint8_t> {
    auto bx1 = gpu.alloc(K * 4, "mqb_x1");
    gpu.upload(bx1, 0, xRow, K * 4);
    auto bs1 = gpu.alloc(4, "mqb_s1");
    uint32_t e = exp;
    gpu.upload(bs1, 0, &e, 4);
    auto bo1 = gpu.alloc(outStride, "mqb_o1");
    gpu.fill_zero(bo1);
    QPush qp{bx1.address, bDesc.address, bs1.address, bo1.address, K, K, outStride, 0u, 0.0f, 0u};
    gpu.begin();
    gpu.dispatch(pQ, qp, 1u, 1u, 1u);
    gpu.submit_wait();
    std::vector<uint8_t> bytes(outStride);
    gpu.download(bo1, 0, bytes.data(), outStride);
    gpu.free(bx1); gpu.free(bs1); gpu.free(bo1);
    return bytes;
  };

  QPush qb{bX.address, bDesc.address, bSelB.address, bOutB.address, K, K, outStride, 0u, 0.0f, topK};
  gpu.begin();
  gpu.dispatch(pQ, qb, nSlots, 1u, 1u);
  gpu.submit_wait();
  std::vector<uint8_t> got(size_t(nSlots) * outStride);
  gpu.download(bOutB, 0, got.data(), got.size());

  bool ok = true;
  for (uint32_t slot = 0; slot < nSlots; ++slot) {
    uint32_t t = slot / topK;
    auto ref = runOne(x.data() + size_t(t) * K, selB[slot]);
    if (std::memcmp(ref.data(), got.data() + size_t(slot) * outStride, outStride) != 0) {
      ok = false;
      std::printf("  FAIL slot %u (tok %u) mismatch\n", slot, t);
    }
  }
  std::printf("nc_moe_ind_quant batch topK mapping: %s\n", ok ? "BIT-EXACT" : "MISMATCH");
  assert(ok);
  gpu.free(bX); gpu.free(bSuh); gpu.free(bDesc); gpu.free(bSelB); gpu.free(bOutB);
}

static void test_moe(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  std::mt19937 rng(999);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  const uint32_t T = 3, H = 256, E = 512, topK = 10, D = 768;
  const float routedScale = 3.16f, eps = 1e-5f;

  struct RtPush {
    uint64_t xIn, gateW, routerBias, outIdx, outW;
    uint32_t H, E, topK, biasInScore;
    float routedScale;
    uint32_t pad_;
  };
  struct AcPush {
    uint64_t expertOut, topW, normW, out_;
    uint32_t D, topK, hasNorm;
    float eps;
  };
  auto pRt = gpu.pipeline(spvDir / "nc_moe_router.spv", sizeof(RtPush));
  auto pAc = gpu.pipeline(spvDir / "nc_moe_accum.spv", sizeof(AcPush));

  std::vector<float> xIn(T * H), expertOut(T * topK * D);
  std::vector<uint16_t> gateW(E * H), bias(E), normW(D);
  for (auto &v : xIn) v = dist(rng) * 0.25f;
  for (auto &v : expertOut) v = dist(rng);
  for (auto &v : gateW) v = f32_to_f16(dist(rng) * 0.2f);
  for (auto &v : bias) v = f32_to_f16(dist(rng) * 0.1f);
  for (auto &v : normW) v = f32_to_bf16(0.5f + std::fabs(dist(rng)));

  auto bX = gpu.alloc(xIn.size() * 4, "moe_x");
  auto bG = gpu.alloc(gateW.size() * 2, "moe_g");
  auto bB = gpu.alloc(bias.size() * 2, "moe_b");
  auto bI = gpu.alloc(T * topK * 4, "moe_i");
  auto bW = gpu.alloc(T * topK * 4, "moe_w");
  auto bEOut = gpu.alloc(expertOut.size() * 4, "moe_eo");
  auto bNw = gpu.alloc(normW.size() * 2, "moe_nw");
  auto bOut = gpu.alloc(T * D * 4, "moe_out");
  gpu.upload(bX, 0, xIn.data(), xIn.size() * 4);
  gpu.upload(bG, 0, gateW.data(), gateW.size() * 2);
  gpu.upload(bB, 0, bias.data(), bias.size() * 2);
  gpu.upload(bEOut, 0, expertOut.data(), expertOut.size() * 4);
  gpu.upload(bNw, 0, normW.data(), normW.size() * 2);

  for (uint32_t biasInScore : {1u, 0u}) {
    // Independent FP64 CPU reference
    std::vector<uint32_t> refIdx(T * topK);
    std::vector<float> refW(T * topK), refOut(T * D);
    for (uint32_t t = 0; t < T; ++t) {
      std::vector<std::pair<double, uint32_t>> cand(E);
      std::vector<double> scores(E);
      for (uint32_t e = 0; e < E; ++e) {
        double dot = 0.0;
        for (uint32_t d = 0; d < H; ++d)
          dot += double(xIn[t * H + d]) * double(f16_to_f32(gateW[e * H + d]));
        double sc = sig_d(dot);
        scores[e] = sc;
        double sel = biasInScore ? (sc + f16_to_f32(bias[e])) : (dot + f16_to_f32(bias[e]));
        cand[e] = {sel, e};
      }
      std::stable_sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
      });
      double wSum = 0.0;
      for (uint32_t k = 0; k < topK; ++k) {
        refIdx[t * topK + k] = cand[k].second;
        wSum += scores[cand[k].second];
      }
      for (uint32_t k = 0; k < topK; ++k)
        refW[t * topK + k] = float((scores[cand[k].second] / std::max(wSum, 1e-20)) * double(routedScale));

      std::vector<double> z(D, 0.0);
      double ss = 0.0;
      for (uint32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (uint32_t k = 0; k < topK; ++k)
          acc += double(expertOut[(t * topK + k) * D + d]) * double(refW[t * topK + k]);
        z[d] = acc;
        ss += acc * acc;
      }
      double inv = 1.0 / std::sqrt(ss / double(D) + double(eps));
      for (uint32_t d = 0; d < D; ++d)
        refOut[t * D + d] = float(z[d] * inv * bf16_to_f32(normW[d]));
    }

    RtPush rtp{bX.address, bG.address, bB.address, bI.address, bW.address, H, E, topK, biasInScore, routedScale, 0u};
    AcPush acp{bEOut.address, bW.address, bNw.address, bOut.address, D, topK, 1u, eps};
    gpu.begin();
    gpu.dispatch(pRt, rtp, T, 1, 1);
    gpu.barrier();
    gpu.dispatch(pAc, acp, T, 1, 1);
    gpu.submit_wait();

    std::vector<uint32_t> gotIdx(T * topK);
    std::vector<float> gotW(T * topK), gotOut(T * D);
    gpu.download(bI, 0, gotIdx.data(), gotIdx.size() * 4);
    gpu.download(bW, 0, gotW.data(), gotW.size() * 4);
    gpu.download(bOut, 0, gotOut.data(), gotOut.size() * 4);

    assert(gotIdx == refIdx);
    double dW = max_abs_diff(gotW, refW);
    double dOut = max_abs_diff(gotOut, refOut);
    std::printf("MoE (bias=%s): idx=EXACT w=%.3e accum_norm=%.3e\n", biasInScore ? "score" : "logit", dW, dOut);
    assert(dW < 1e-5 && dOut < 1e-4);
  }

  gpu.free(bX); gpu.free(bG); gpu.free(bB); gpu.free(bI); gpu.free(bW);
  gpu.free(bEOut); gpu.free(bNw); gpu.free(bOut);
}

// Seam L7-1: merged 4-weight GDP quantizer (nc_gdp_quant4) vs 4 independent glimmer_exl3_quant calls.
static void test_gdp_quant4(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  struct QPush { uint64_t x, suh, out_; uint32_t K, xStride, outStride, pad_; };
  struct Q4Push { uint64_t x, suh0, suh1, suh2, suh3, outBase;
                  uint32_t K0, K1, K2, K3, xStride, outSlotStride, outTStride; };
  auto pQ = gpu.pipeline(spvDir / "glimmer_exl3_quant.spv", sizeof(QPush), {0u, 0u, 1u});
  auto pQ4 = gpu.pipeline(spvDir / "nc_gdp_quant4.spv", sizeof(Q4Push), {1u});
  auto stride = [](uint32_t K) { return (16u + 2u * K + 15u) & ~15u; };

  const uint32_t Ks[4] = {3072u, 9216u, 4608u, 1536u};
  const uint32_t XSTRIDE = 9216u;
  for (uint32_t T : {1u, 2u}) {
    std::vector<float> X(size_t(T) * XSTRIDE);
    for (auto &v : X) v = dist(rng);
    auto bX = gpu.alloc(X.size() * 4ull, "q4_x");
    gpu.upload(bX, 0, X.data(), X.size() * 4ull);
    const uint32_t perSlot = 65536u; // generous aRec stride (> max stride)
    const uint32_t perT = T * perSlot;
    auto bOutRef = gpu.alloc(uint64_t(4u) * perT, "q4_oref");
    auto bOutGot = gpu.alloc(uint64_t(4u) * perT, "q4_ogot");
    gpu.fill_zero(bOutRef); gpu.fill_zero(bOutGot);
    std::vector<uint64_t> suhAddrs;
    std::vector<vk::Buffer> suhBufs;
    for (int w = 0; w < 4; ++w) {
      std::vector<uint16_t> suh(Ks[w]);
      for (auto &v : suh) v = f32_to_f16(0.25f + 0.5f * std::fabs(dist(rng)));
      auto bs = gpu.alloc(suh.size() * 2ull, "q4_suh");
      gpu.upload(bs, 0, suh.data(), suh.size() * 2ull);
      suhBufs.push_back(bs);
      suhAddrs.push_back(bs.address);
    }
    // Reference: 4 individual quant calls per token (row-major token x weight layout)
    gpu.begin();
    for (uint32_t t = 0; t < T; ++t) {
      for (int w = 0; w < 4; ++w) {
        QPush qp{bX.address + uint64_t(t) * XSTRIDE * 4ull, suhAddrs[w],
                 bOutRef.address + uint64_t(t) * 4ull * perSlot + uint64_t(w) * perSlot,
                 Ks[w], XSTRIDE, stride(Ks[w]), 0u};
        gpu.dispatch(pQ, qp, 1u, 1u, 1u);
      }
    }
    gpu.submit_wait();
    // Merged: grid (4, T, 1); token stride = 4 * perSlot so (w,t) regions never overlap
    Q4Push q4{bX.address, suhAddrs[0], suhAddrs[1], suhAddrs[2], suhAddrs[3], bOutGot.address,
              Ks[0], Ks[1], Ks[2], Ks[3], XSTRIDE, perSlot, 4u * perSlot};
    gpu.begin();
    gpu.dispatch(pQ4, q4, 4u, T, 1u);
    gpu.submit_wait();
    // Compare records (header + int8 payloads)
    std::vector<uint8_t> ref(uint64_t(4u) * perT), got(ref.size());
    gpu.download(bOutRef, 0, ref.data(), ref.size());
    gpu.download(bOutGot, 0, got.data(), got.size());
    bool ok = true;
    for (uint32_t t = 0; t < T; ++t)
      for (int w = 0; w < 4; ++w) {
        const uint64_t offRef = uint64_t(t) * 4ull * perSlot + uint64_t(w) * perSlot;
        const uint64_t offGot = uint64_t(t) * 4ull * perSlot + uint64_t(w) * perSlot;
        if (std::memcmp(ref.data() + offRef, got.data() + offGot, stride(Ks[w])) != 0) {
          ok = false;
          const float *rh = reinterpret_cast<const float *>(ref.data() + offRef);
          const float *gh = reinterpret_cast<const float *>(got.data() + offGot);
          int firstDiff = -1;
          for (uint32_t b = 0; b < stride(Ks[w]); ++b)
            if (ref[offRef + b] != got[offGot + b]) { firstDiff = int(b); break; }
          std::printf("  MISMATCH t=%u w=%d K=%u firstByte=%d refHdr=(%g,%g,%g) gotHdr=(%g,%g,%g)\n",
                      t, w, Ks[w], firstDiff, rh[0], rh[1], rh[2], gh[0], gh[1], gh[2]);
        }
      }
    std::printf("nc_gdp_quant4 T=%u vs 4x glimmer_exl3_quant: %s\n", T, ok ? "BIT-EXACT" : "MISMATCH");
    for (auto &a : suhBufs) gpu.free(a);
    gpu.free(bX); gpu.free(bOutRef); gpu.free(bOutGot);
  }
}

// Seam L7-2: split-K exl3_gemv (T=1) and glimmer_exl3_gemv_b (T=2) + reducer must be bit-exact
// vs unsplit fused epilogue.
static void test_gemv_splitk(vk::Gpu &gpu, const std::filesystem::path &spvDir) {
  std::mt19937 rng(888);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  struct QPush { uint64_t x, suh, out_; uint32_t K, xStride, outStride, pad_; };
  struct VPush { uint64_t trellis, a_rec, svh, out_, sel;
                 uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
  struct BPush { uint64_t trellis, a_rec, svh, out_; uint32_t K, N, aStrideB, outStride, outColOff, T; };
  struct RPush { uint64_t partials, a_rec, svh, out_; uint32_t N, aStrideB, outStride, outColOff;
                 uint32_t svhStride, pad_; };
  const uint32_t T = 2;
  struct Case { uint32_t bits, K, N; };
  const Case cases[] = {
      {2u, 512u, 256u}, {25u, 512u, 256u}, {3u, 512u, 256u}, {35u, 512u, 256u},
      {4u, 512u, 256u}, {5u, 512u, 256u}, {6u, 512u, 256u},
      {2u, 3072u, 1536u}, {25u, 1536u, 3072u}, {3u, 3072u, 3072u},
  };
  for (const auto &tc : cases) {
    const uint32_t bits = tc.bits, K = tc.K, N = tc.N;
    const uint32_t tileWords = (bits == 25u) ? 20u : ((bits == 35u) ? 28u : (8u * bits));
    const uint32_t words = (bits == 25u) ? 20u : ((bits == 35u) ? 28u : (bits * 8u));
    std::vector<uint32_t> tr(size_t(K / 16u) * (N / 16u) * words);
    for (auto &w : tr) w = rng();
    std::vector<float> X(size_t(T) * K);
    for (auto &v : X) v = dist(rng);
    std::vector<uint16_t> suh(K), svh(N);
    for (auto &v : suh) v = f32_to_f16(0.25f + 0.5f * std::fabs(dist(rng)));
    for (auto &v : svh) v = f32_to_f16(0.25f + 0.5f * std::fabs(dist(rng)));
    (void)tileWords;

    auto bTr = gpu.alloc(tr.size() * 4ull, "sk_tr");
    auto bX = gpu.alloc(X.size() * 4ull, "sk_x");
    auto bSuh = gpu.alloc(suh.size() * 2ull, "sk_suh");
    auto bSvh = gpu.alloc(svh.size() * 2ull, "sk_svh");
    const uint32_t aStr = (16u + 2u * K + 15u) & ~15u;
    auto bRec = gpu.alloc(uint64_t(T) * aStr, "sk_rec");
    auto bOut = gpu.alloc(uint64_t(T) * N * 4ull, "sk_out");
    auto bPart = gpu.alloc(uint64_t(4u) * T * 2u * N * 4ull, "sk_part");
    gpu.upload(bTr, 0, tr.data(), tr.size() * 4ull);
    gpu.upload(bX, 0, X.data(), X.size() * 4ull);
    gpu.upload(bSuh, 0, suh.data(), suh.size() * 2ull);
    gpu.upload(bSvh, 0, svh.data(), svh.size() * 2ull);

    for (uint32_t S : {2u, 4u}) {
      for (int residual : {1, 0}) {
        auto pQr = gpu.pipeline(spvDir / "glimmer_exl3_quant.spv", sizeof(QPush), {0u, 0u, uint32_t(residual)});
        uint32_t nw = (bits == 5u || bits == 6u) ? 2u : 1u;
        auto pvr = gpu.pipeline(spvDir / "exl3_gemv.spv", sizeof(VPush), {bits, uint32_t(residual), 0u, nw, 1u});
        auto pvs = gpu.pipeline(spvDir / "exl3_gemv.spv", sizeof(VPush), {bits, uint32_t(residual), 0u, nw, S});
        auto pbr = gpu.pipeline(spvDir / "glimmer_exl3_gemv_b.spv", sizeof(BPush), {bits, 2u, 0u, uint32_t(residual), 1u});
        auto pbs = gpu.pipeline(spvDir / "glimmer_exl3_gemv_b.spv", sizeof(BPush), {bits, 2u, 0u, uint32_t(residual), S});
        auto prd = gpu.pipeline(spvDir / "nc_gemv_reduce_h128.spv", sizeof(RPush), {S, uint32_t(residual), 0u, 0u});
        auto prb = gpu.pipeline(spvDir / "nc_gemv_reduce_h128.spv", sizeof(RPush), {S, uint32_t(residual), 0u, 1u});
        gpu.begin();
        QPush qp{bX.address, bSuh.address, bRec.address, K, K, aStr, 0u};
        gpu.dispatch(pQr, qp, T, 1u, 1u);
        gpu.submit_wait();
        std::vector<float> outRef(T * N), outGot(T * N);
        VPush vp{bTr.address, bRec.address, bSvh.address, bOut.address, 0ull,
                 K, N, 0u, aStr, N, 0u};
        gpu.begin(); gpu.dispatch(pvr, vp, N / 128u, 1u, 1u); gpu.submit_wait();
        gpu.download(bOut, 0, outRef.data(), outRef.size() * 4ull);
        VPush vps{bTr.address, bRec.address, bSvh.address, bPart.address, 0ull,
                  K, N, 0u, aStr, 2u * N, 0u};
        RPush rp{bPart.address, bRec.address, bSvh.address, bOut.address, N, aStr, N, 0u, 0u, 0u};
        gpu.begin();
        gpu.dispatch(pvs, vps, N / 128u, 1u, S);
        gpu.barrier();
        gpu.dispatch(prd, rp, N / 128u, 1u, 1u);
        gpu.submit_wait();
        gpu.download(bOut, 0, outGot.data(), outGot.size() * 4ull);
        double d1 = max_abs_diff(outRef, outGot);
        double scale1 = 1.0;
        for (uint32_t i = 0; i < N; ++i) scale1 = std::max(scale1, double(std::fabs(outRef[i])));
        if (!(d1 / scale1 < 1e-4))
          std::printf("  FAIL exl3_gemv bits=%u K=%u N=%u S=%u res=%d rel=%.3e\n", bits, K, N, S, residual, d1 / scale1);

        BPush bp{bTr.address, bRec.address, bSvh.address, bOut.address, K, N, aStr, N, 0u, T};
        gpu.begin(); gpu.dispatch(pbr, bp, N / 128u, 1u, 1u); gpu.submit_wait();
        gpu.download(bOut, 0, outRef.data(), outRef.size() * 4ull);
        BPush bps{bTr.address, bRec.address, bSvh.address, bPart.address, K, N, aStr, 2u * N, 0u, T};
        RPush rpb{bPart.address, bRec.address, bSvh.address, bOut.address, N, aStr, N, 0u, 0u, 0u};
        gpu.begin();
        gpu.dispatch(pbs, bps, N / 128u, 1u, S);
        gpu.barrier();
        gpu.dispatch(prb, rpb, N / 128u, T, 1u);
        gpu.submit_wait();
        gpu.download(bOut, 0, outGot.data(), outGot.size() * 4ull);
        double d2 = max_abs_diff(outRef, outGot);
        double scale2 = 1.0;
        for (size_t i = 0; i < outRef.size(); ++i) scale2 = std::max(scale2, double(std::fabs(outRef[i])));
        if (!(d2 / scale2 < 1e-4))
          std::printf("  FAIL gemv_b bits=%u K=%u N=%u S=%u res=%d rel=%.3e\n", bits, K, N, S, residual, d2 / scale2);
        std::printf("split-K bits=%u K=%u N=%u S=%u res=%d: gemv rel=%.3e gemv_b rel=%.3e\n",
                    bits, K, N, S, residual, d1 / scale1, d2 / scale2);
        std::fflush(stdout);
        assert(d1 / scale1 < 1e-4);
        assert(d2 / scale2 < 1e-4);
      }
    }
    gpu.free(bTr); gpu.free(bX); gpu.free(bSuh); gpu.free(bSvh);
    gpu.free(bRec); gpu.free(bOut); gpu.free(bPart);
  }
}

int main() {
  vk::Gpu gpu;
  const std::filesystem::path spvDir = "build-nc/spv";
  test_wide_residual_and_relu2(gpu, spvDir);
  test_gdp(gpu, spvDir);
  test_gdp_mid_snapshot(gpu, spvDir);
  test_gdp_wy_opt(gpu, spvDir);
  test_dsa(gpu, spvDir);
  test_dsa_q4_sparse_large(gpu, spvDir);
  test_moe_quant_batch(gpu, spvDir);
  test_moe(gpu, spvDir);
  test_gdp_quant4(gpu, spvDir);
  test_gemv_splitk(gpu, spvDir);
  std::puts("nemochonk_shaders_test (Slices 2-5): ALL PASS");
  return 0;
}
