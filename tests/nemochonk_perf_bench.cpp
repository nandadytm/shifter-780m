// Round 7 Phase 0: microbenchmarks for NemoChonk decode/prefill kernels.
// Batches `batch` dispatches per command buffer (with a barrier between runs to avoid overlap)
// to remove per-submit sync overhead, takes min-of-reps.
// Usage: nemochonk_perf_bench [spvDir] [--only substr]
#include "../src/vk.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace {

struct QPush { uint64_t x, suh, out_; uint32_t K, xStride, outStride, pad_; };
struct VPush { uint64_t trellis, a_rec, svh, out_, sel;
               uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
struct BPush { uint64_t trellis, a_rec, svh, out_; uint32_t K, N, aStrideB, outStride, outColOff, T; };
struct Desc { uint64_t trellis, suh, svh; uint32_t bits, pad_; };
struct MQPush { uint64_t x, desc, sel, out_; uint32_t K, xStride, outStride, xShared; float clampScale; uint32_t topK; };
struct MGPush { uint64_t desc, a_rec, out_, sel; uint32_t K, N, aStrideB, outStride, outColOff, pad_; };
struct WrReadPush2 { uint64_t streams, readLogit, normW, out_; uint32_t D, S, hasNorm; float eps; };
struct WrDualPush2 { uint64_t streams, readLogitA, normWA, outA, readLogitB, normWB, outB;
                     uint32_t D, S, hasNorm, pad_; float eps, pad2; };
struct WrWritePush2 { uint64_t streams, upd, writeLogit, retLogit, out_; uint32_t T, S, D; float maxForget; };
struct AttnPush2 { uint64_t qIn, kCache, vCache, selIdx, out_;
                   uint32_t nh, headDim, pos0, topK, useSparse; float scale; uint32_t pad_; };

uint32_t nextRand(uint32_t &s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

uint32_t trellisWords(uint32_t bits, uint32_t K, uint32_t N) {
  const uint32_t words = (bits == 25u) ? 20u : ((bits == 35u) ? 28u : 8u * bits);
  return (K / 16u) * (N / 16u) * words;
}

double gb(uint64_t bytes, double us) { return us > 0.0 ? double(bytes) / (us * 1e3) : 0.0; }

struct Bench {
  vk::Gpu &gpu;
  std::string only;
  bool skip(const char *name) const {
    return !only.empty() && std::string(name).find(only) == std::string::npos;
  }
  // Runs `body` batched `batch` times per submit, min-of-`reps`. Returns per-iteration us.
  double run(const char *label, const std::function<void()> &body, uint32_t batch, uint32_t reps,
             uint64_t bytes = 0, double flops = 0.0) {
    // warmup
    gpu.begin();
    for (uint32_t i = 0; i < batch; ++i) body();
    gpu.submit_wait();
    double best = 1e30;
    for (uint32_t r = 0; r < reps; ++r) {
      auto t0 = std::chrono::steady_clock::now();
      gpu.begin();
      for (uint32_t i = 0; i < batch; ++i) {
        body();
        gpu.barrier();
      }
      gpu.submit_wait();
      double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / batch;
      best = std::min(best, us);
    }
    if (bytes) std::printf("  %-44s %9.2f us  %7.1f GB/s", label, best, gb(bytes, best));
    else std::printf("  %-44s %9.2f us", label, best);
    if (flops > 0.0) std::printf("  %7.2f TOPS", flops / (best * 1e6));
    std::printf("\n");
    std::fflush(stdout);
    return best;
  }
};

} // namespace

int main(int argc, char **argv) {
  std::filesystem::path spv = "build-nc/spv";
  std::string only;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--only" && i + 1 < argc) only = argv[++i];
    else spv = a;
  }
  vk::Gpu gpu;
  std::printf("perf_bench spv=%s\n", spv.string().c_str());
  Bench B{gpu, only};
  uint32_t rng = 0x1234567u;

  const uint32_t H = 3072, dQ = 24u * 128u, dK = 24u * 3u * 128u, dV = 24u * 3u * 64u;
  const uint32_t dO = 24u * 64u, dTot = dQ + dK + dV;
  const uint32_t expertFf = 4096, expertLatent = 768, topK = 10;

  auto bX = gpu.alloc(uint64_t(8) * H * 4ull, "pb_x");
  std::vector<float> hostX(size_t(8) * H);
  for (auto &v : hostX) v = float(int(nextRand(rng) % 2000) - 1000) / 500.0f;
  gpu.upload(bX, 0, hostX.data(), hostX.size() * 4ull);
  const uint32_t MAXK = std::max({H, dK, dV, dO, expertFf, 9216u});
  auto bSuh = gpu.alloc(uint64_t(MAXK) * 2ull, "pb_suh");
  std::vector<uint16_t> hostSuh(MAXK);
  for (auto &v : hostSuh) v = uint16_t(0x3800u + (nextRand(rng) & 0x3FFu));
  gpu.upload(bSuh, 0, hostSuh.data(), hostSuh.size() * 2ull);

  auto recStride = [](uint32_t K, bool res) { return (16u + (res ? 2u : 1u) * K + 15u) & ~15u; };
  auto bARec = gpu.alloc(uint64_t(16) * recStride(dTot, true), "pb_arec");
  gpu.fill_zero(bARec);
  auto bARecE = gpu.alloc(uint64_t(32) * recStride(expertFf, true), "pb_arec_e");
  gpu.fill_zero(bARecE);
  auto bOut2 = gpu.alloc(uint64_t(2) * 262144ull * 4ull, "pb_out2");
  gpu.fill_zero(bOut2);

  // 1. Quantizers
  if (!only.empty() && std::string("quant").find(only) != std::string::npos) {
    auto pQ = gpu.pipeline(spv / "glimmer_exl3_quant.spv", sizeof(QPush), {0u, 0u, 1u});
    std::printf("[glimmer_exl3_quant RES=1 T=1]\n");
    for (uint32_t K : {768u, 1536u, 3072u, 4608u, 9216u}) {
      QPush qp{bX.address, bSuh.address, bARec.address, K, K, recStride(K, true), 0u};
      char lbl[64];
      std::snprintf(lbl, sizeof lbl, "K=%u", K);
      B.run(lbl, [&] { gpu.dispatch(pQ, qp, 1u, 1u, 1u); }, 64, 5);
    }
    QPush q0{bX.address, bSuh.address, bARec.address, H, H, recStride(H, true), 0u};
    auto qk = q0; qk.K = dK; qk.xStride = H; qk.outStride = recStride(dK, true);
    auto qv = q0; qv.K = dV; qv.xStride = H; qv.outStride = recStride(dV, true);
    auto qg = q0; qg.K = 1536u; qg.xStride = H; qg.outStride = recStride(1536u, true);
    B.run("4x quants (Q,K,V,OGate) serialized", [&] {
      gpu.dispatch(pQ, q0, 1u, 1u, 1u); gpu.barrier();
      gpu.dispatch(pQ, qk, 1u, 1u, 1u);
      gpu.dispatch(pQ, qv, 1u, 1u, 1u);
      gpu.dispatch(pQ, qg, 1u, 1u, 1u);
    }, 32, 4);
  }

  struct Proj { const char *name; uint32_t K, N; };
  const Proj gdp[5] = {{"gdp Q", H, dQ}, {"gdp K", H, dK}, {"gdp V", H, dV},
                       {"gdp OGate", H, 1536u}, {"gdp O", dO, H}};
  const Proj other[4] = {{"sharedW1", H, expertFf}, {"sharedW2", expertFf, H},
                         {"moeUp", expertLatent, H}, {"lmHead", H, 262144u}};

  // 2. exl3_gemv T=1
  if (only.empty() || only.find("gemv") != std::string::npos) {
    for (uint32_t bits : {2u, 25u, 3u}) {
      std::printf("[exl3_gemv T=1 bits=%u]\n", bits);
      for (int pi = 0; pi < 9; ++pi) {
        const Proj &pr = (pi < 5) ? gdp[pi] : other[pi - 5];
        if (B.skip(pr.name)) continue;
        if (pr.N > 32768u && bits != 2u && bits != 25u) continue;
        auto bTr = gpu.alloc(uint64_t(trellisWords(bits, pr.K, pr.N)) * 4ull, "pb_tr");
        gpu.fill_zero(bTr);
        auto bSvh = gpu.alloc(uint64_t(pr.N) * 2ull, "pb_svh");
        gpu.fill_zero(bSvh);
        auto bOut = gpu.alloc(uint64_t(pr.N) * 4ull, "pb_out");
        auto p = gpu.pipeline(spv / "exl3_gemv.spv", sizeof(VPush), {bits, 1u, 0u, 1u});
        VPush vp{bTr.address, bARec.address, bSvh.address, bOut.address, 0ull,
                 pr.K, pr.N, 0u, recStride(pr.K, true), pr.N, 0u};
        const uint64_t wBytes = uint64_t(trellisWords(bits, pr.K, pr.N)) * 4ull + uint64_t(pr.N) * 2ull;
        const uint32_t batch = pr.N > 32768u ? 4u : 32u;
        B.run(pr.name, [&] { gpu.dispatch(p, vp, pr.N / 128u, 1u, 1u); }, batch, 4, wBytes);
        gpu.free(bTr); gpu.free(bSvh); gpu.free(bOut);
      }
    }
  }

  // 3. glimmer_exl3_gemv_b T=2
  if (only.empty() || only.find("gemv") != std::string::npos) {
    std::printf("[glimmer_exl3_gemv_b T=2]\n");
    for (uint32_t bits : {2u, 25u, 3u}) {
      for (int pi = 0; pi < 5; ++pi) {
        const Proj &pr = gdp[pi];
        if (B.skip(pr.name)) continue;
        auto bTr = gpu.alloc(uint64_t(trellisWords(bits, pr.K, pr.N)) * 4ull, "pb_tr2");
        gpu.fill_zero(bTr);
        auto bSvh = gpu.alloc(uint64_t(pr.N) * 2ull, "pb_svh2");
        gpu.fill_zero(bSvh);
        auto p = gpu.pipeline(spv / "glimmer_exl3_gemv_b.spv", sizeof(BPush), {bits, 2u, 0u, 1u});
        BPush bp{bTr.address, bARec.address, bSvh.address, bOut2.address,
                 pr.K, pr.N, recStride(pr.K, true), pr.N, 0u, 2u};
        char lbl[64];
        std::snprintf(lbl, sizeof lbl, "bits=%u %s", bits, pr.name);
        const uint64_t wBytes = uint64_t(trellisWords(bits, pr.K, pr.N)) * 4ull + uint64_t(pr.N) * 2ull;
        B.run(lbl, [&] { gpu.dispatch(p, bp, pr.N / 128u, 1u, 1u); }, 32, 4, wBytes);
        gpu.free(bTr); gpu.free(bSvh);
      }
    }
  }

  // 3b. Split-K exl3_gemv T=1 (Q sk=2, OGate sk=4, O sk=2) + reducer
  if (only.empty() || only.find("split") != std::string::npos) {
    {
      std::printf("[split-K exl3_gemv T=1 vs unsplit]\n");
      struct RPush { uint64_t partials, a_rec, svh, out_; uint32_t N, aStrideB, outStride, outColOff;
                     uint32_t svhStride, pad_; };
      for (uint32_t bits : {2u, 25u, 3u}) {
        for (int pi : {0, 3, 4}) {
          const Proj &pr = gdp[pi];
          const uint32_t S = (pi == 3) ? 4u : 2u;
          auto bTr = gpu.alloc(uint64_t(trellisWords(bits, pr.K, pr.N)) * 4ull, "pbs_tr");
          gpu.fill_zero(bTr);
          auto bSvh = gpu.alloc(uint64_t(pr.N) * 2ull, "pbs_svh");
          gpu.fill_zero(bSvh);
          auto bOut = gpu.alloc(uint64_t(pr.N) * 4ull, "pbs_out");
          auto bPart = gpu.alloc(uint64_t(S) * 2u * pr.N * 4ull, "pbs_part");
          auto pUn = gpu.pipeline(spv / "exl3_gemv.spv", sizeof(VPush), {bits, 1u, 0u, 1u, 1u});
          auto pSp = gpu.pipeline(spv / "exl3_gemv.spv", sizeof(VPush), {bits, 1u, 0u, 1u, S});
          auto pRed = gpu.pipeline(spv / "nc_gemv_reduce_h128.spv", sizeof(RPush), {S, 1u, 0u, 0u});
          VPush vp{bTr.address, bARec.address, bSvh.address, bOut.address, 0ull,
                   pr.K, pr.N, 0u, recStride(pr.K, true), pr.N, 0u};
          char lbl[64];
          std::snprintf(lbl, sizeof lbl, "bits=%u %s unsplit", bits, pr.name);
          const uint64_t wBytes = uint64_t(trellisWords(bits, pr.K, pr.N)) * 4ull + uint64_t(pr.N) * 2ull;
          B.run(lbl, [&] { gpu.dispatch(pUn, vp, pr.N / 128u, 1u, 1u); }, 32, 4, wBytes);
          VPush vps{bTr.address, bARec.address, bSvh.address, bPart.address, 0ull,
                    pr.K, pr.N, 0u, recStride(pr.K, true), 2u * pr.N, 0u};
          RPush rp{bPart.address, bARec.address, bSvh.address, bOut.address,
                   pr.N, recStride(pr.K, true), pr.N, 0u, 0u, 0u};
          std::snprintf(lbl, sizeof lbl, "bits=%u %s splitK=%u+red", bits, pr.name, S);
          B.run(lbl, [&] {
            gpu.dispatch(pSp, vps, pr.N / 128u, 1u, S);
            gpu.barrier();
            gpu.dispatch(pRed, rp, pr.N / 128u, 1u, 1u);
          }, 32, 4, wBytes);
          gpu.free(bTr); gpu.free(bSvh); gpu.free(bOut); gpu.free(bPart);
        }
      }
    }
  }

  // 3c. Wide-wave exl3_gemv (512 threads, 16 waves per WG)
  if (only.empty() || only.find("wide") != std::string::npos) {
    std::printf("[wide-wave exl3_gemv T=1]\n");
    const Proj wideP[6] = {gdp[0], gdp[1], gdp[2], gdp[3], gdp[4], {"moeDown", H, expertLatent}};
    for (uint32_t bits : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
      const uint32_t nw = 1u;
      for (int pi : {0, 1, 2, 3, 4, 5}) {
        const Proj &pr = wideP[pi];
        auto bTr = gpu.alloc(uint64_t(trellisWords(bits, pr.K, pr.N)) * 4ull, "pbw_tr");
        gpu.fill_zero(bTr);
        auto bSvh = gpu.alloc(uint64_t(pr.N) * 2ull, "pbw_svh");
        gpu.fill_zero(bSvh);
        auto bOut = gpu.alloc(uint64_t(pr.N) * 4ull, "pbw_out");
        VPush vp{bTr.address, bARec.address, bSvh.address, bOut.address, 0ull,
                 pr.K, pr.N, 0u, recStride(pr.K, true), pr.N, 0u};
        auto p0 = gpu.pipeline(spv / "exl3_gemv.spv", sizeof(VPush), {bits, 1u, 0u, nw, 1u});
        auto p16 = gpu.pipeline(spv / "exl3_gemv_w16.spv", sizeof(VPush), {bits, 1u, 0u, nw, 1u});
        const uint64_t wBytes = uint64_t(trellisWords(bits, pr.K, pr.N)) * 4ull + uint64_t(pr.N) * 2ull;
        char lbl[64];
        std::snprintf(lbl, sizeof lbl, "bits=%u %s w4", bits, pr.name);
        B.run(lbl, [&] { gpu.dispatch(p0, vp, pr.N / 128u, 1u, 1u); }, 32, 4, wBytes);
        std::snprintf(lbl, sizeof lbl, "bits=%u %s w16", bits, pr.name);
        B.run(lbl, [&] { gpu.dispatch(p16, vp, pr.N / 128u, 1u, 1u); }, 32, 4, wBytes);
        gpu.free(bTr); gpu.free(bSvh); gpu.free(bOut);
      }
    }
  }

  // 4. MoE indirect decode
  if (only.empty() || only.find("moe") != std::string::npos) {
    std::printf("[nc_moe_ind_quant / nc_moe_ind_gemv]\n");
    auto bDesc = gpu.alloc(uint64_t(512) * 32ull, "pb_desc");
    std::vector<Desc> desc(512);
    for (uint32_t e = 0; e < 512; ++e)
      desc[e] = {0ull, bSuh.address, 0ull, 0u, 0u};
    gpu.upload(bDesc, 0, desc.data(), desc.size() * sizeof(Desc));
    auto bSel = gpu.alloc(uint64_t(32) * 4ull, "pb_sel");
    std::vector<uint32_t> sel(32);
    for (uint32_t i = 0; i < 32; ++i) sel[i] = (i * 37u) % 512u;
    gpu.upload(bSel, 0, sel.data(), sel.size() * 4ull);
    auto bOutE = gpu.alloc(uint64_t(32) * expertFf * 4ull, "pb_oute");
    gpu.fill_zero(bOutE);

    auto pQ0 = gpu.pipeline(spv / "nc_moe_ind_quant.spv", sizeof(MQPush), {0u, 1u});
    auto pQ1 = gpu.pipeline(spv / "nc_moe_ind_quant.spv", sizeof(MQPush), {1u, 1u});
    for (uint32_t nSlots : {10u, 20u}) {
      MQPush q1{bX.address, bDesc.address, bSel.address, bARecE.address,
                expertLatent, expertLatent, recStride(expertLatent, true), 0u, 0.0f, 0u};
      char lbl[64];
      std::snprintf(lbl, sizeof lbl, "ind_quant K=%u slots=%u", expertLatent, nSlots);
      B.run(lbl, [&] { gpu.dispatch(pQ0, q1, nSlots, 1u, 1u); }, 32, 4);
      MQPush q2 = q1; q2.K = expertFf; q2.xStride = expertFf; q2.outStride = recStride(expertFf, true);
      q2.x = bOutE.address;
      std::snprintf(lbl, sizeof lbl, "ind_quant K=%u slots=%u", expertFf, nSlots);
      B.run(lbl, [&] { gpu.dispatch(pQ1, q2, nSlots, 1u, 1u); }, 32, 4);

      auto bSvhW1 = gpu.alloc(uint64_t(512) * expertFf * 2ull, "pb_svhw1");
      auto bSvhW2 = gpu.alloc(uint64_t(512) * expertLatent * 2ull, "pb_svhw2");
      gpu.fill_zero(bSvhW1); gpu.fill_zero(bSvhW2);
      for (uint32_t bits : {2u, 25u, 3u}) {
        auto bTr1 = gpu.alloc(uint64_t(512) * uint64_t(trellisWords(bits, expertLatent, expertFf)) * 4ull + 512, "pb_tr1");
        auto bTr2 = gpu.alloc(uint64_t(512) * uint64_t(trellisWords(bits, expertFf, expertLatent)) * 4ull + 512, "pb_tr2");
        gpu.fill_zero(bTr1); gpu.fill_zero(bTr2);
        for (uint32_t e = 0; e < 512; ++e) desc[e].bits = bits;
        gpu.upload(bDesc, 0, desc.data(), desc.size() * sizeof(Desc));
        auto pG = gpu.pipeline(spv / "nc_moe_ind_gemv.spv", sizeof(MGPush), {bits, 1u, 0u, 1u, 1u});
        auto pGW = gpu.pipeline(spv / "nc_moe_ind_gemv_w16.spv", sizeof(MGPush), {bits, 1u, 0u, 1u, 1u});
        const uint64_t w1Step = uint64_t(trellisWords(bits, expertLatent, expertFf)) * 4ull + 64ull;
        const uint64_t w2Step = uint64_t(trellisWords(bits, expertFf, expertLatent)) * 4ull + 64ull;
        for (uint32_t e = 0; e < 512; ++e) {
          desc[e].trellis = bTr1.address + uint64_t(e) * w1Step;
          desc[e].svh = bSvhW1.address + uint64_t(e) * expertFf * 2ull;
        }
        gpu.upload(bDesc, 0, desc.data(), desc.size() * sizeof(Desc));
        MGPush g1{bDesc.address, bARecE.address, bOutE.address, bSel.address,
                  expertLatent, expertFf, recStride(expertLatent, true), expertFf, 0u, 0u};
        std::snprintf(lbl, sizeof lbl, "ind_gemv W1 bits=%u slots=%u", bits, nSlots);
        B.run(lbl, [&] { gpu.dispatch(pG, g1, expertFf / 128u, nSlots, 1u); }, 32, 4,
              uint64_t(nSlots) * uint64_t(trellisWords(bits, expertLatent, expertFf)) * 4ull);
        std::snprintf(lbl, sizeof lbl, "ind_gemv W1 w16 bits=%u slots=%u", bits, nSlots);
        B.run(lbl, [&] { gpu.dispatch(pGW, g1, expertFf / 128u, nSlots, 1u); }, 32, 4,
              uint64_t(nSlots) * uint64_t(trellisWords(bits, expertLatent, expertFf)) * 4ull);
        for (uint32_t e = 0; e < 512; ++e) {
          desc[e].trellis = bTr2.address + uint64_t(e) * w2Step;
          desc[e].svh = bSvhW2.address + uint64_t(e) * expertLatent * 2ull;
        }
        gpu.upload(bDesc, 0, desc.data(), desc.size() * sizeof(Desc));
        MGPush g2{bDesc.address, bARecE.address, bOutE.address, bSel.address,
                  expertFf, expertLatent, recStride(expertFf, true), expertLatent, 0u, 0u};
        std::snprintf(lbl, sizeof lbl, "ind_gemv W2 bits=%u slots=%u", bits, nSlots);
        B.run(lbl, [&] { gpu.dispatch(pG, g2, expertLatent / 128u, nSlots, 1u); }, 32, 4,
              uint64_t(nSlots) * uint64_t(trellisWords(bits, expertFf, expertLatent)) * 4ull);
        std::snprintf(lbl, sizeof lbl, "ind_gemv W2 w16 bits=%u slots=%u", bits, nSlots);
        B.run(lbl, [&] { gpu.dispatch(pGW, g2, expertLatent / 128u, nSlots, 1u); }, 32, 4,
              uint64_t(nSlots) * uint64_t(trellisWords(bits, expertFf, expertLatent)) * 4ull);
        gpu.free(bTr1); gpu.free(bTr2);
      }
      gpu.free(bSvhW1); gpu.free(bSvhW2);
    }
    gpu.free(bDesc); gpu.free(bSel); gpu.free(bOutE);
  }

  // 5. Wide residual stream ops
  if (only.empty() || only.find("wr_") != std::string::npos) {
    std::printf("[wr kernels] D=%u S=3\n", H);
    const uint32_t S = 3;
    auto bStreams = gpu.alloc(uint64_t(S) * H * 4ull, "pb_str");
    auto bLogA = gpu.alloc(uint64_t(S) * 2ull, "pb_loga");
    auto bLogB = gpu.alloc(uint64_t(S) * 2ull, "pb_logb");
    auto bLogW = gpu.alloc(uint64_t(S) * 2ull, "pb_logw");
    auto bLogR = gpu.alloc(uint64_t(S) * 2ull, "pb_logr");
    auto bNorm = gpu.alloc(uint64_t(H) * 2ull, "pb_norm");
    gpu.fill_zero(bStreams); gpu.fill_zero(bLogA); gpu.fill_zero(bLogB);
    gpu.fill_zero(bLogW); gpu.fill_zero(bLogR); gpu.fill_zero(bNorm);
    auto bOutA = gpu.alloc(uint64_t(H) * 4ull, "pb_oa");
    auto bOutB = gpu.alloc(uint64_t(S) * H * 4ull, "pb_ob");
    auto pRead = gpu.pipeline(spv / "nc_wr_read_norm.spv", sizeof(WrReadPush2), {0u});
    auto pDual = gpu.pipeline(spv / "nc_wr_read_dual.spv", sizeof(WrDualPush2));
    auto pWrite = gpu.pipeline(spv / "nc_wr_write.spv", sizeof(WrWritePush2));
    WrReadPush2 rp{bStreams.address, bLogA.address, bNorm.address, bOutA.address, H, S, 1u, 1e-5f};
    WrDualPush2 dp{bStreams.address, bLogA.address, bNorm.address, bOutA.address,
                   bLogB.address, bNorm.address, bOutB.address, H, S, 1u, 0u, 1e-5f, 0.0f};
    WrWritePush2 wp{bStreams.address, bOutA.address, bLogW.address, bLogR.address, bOutB.address, 1u, S, H, 0.1f};
    const uint64_t rdBytes = uint64_t(S) * H * 4ull + uint64_t(S) * 2ull + uint64_t(H) * 2ull;
    B.run("read_norm", [&] { gpu.dispatch(pRead, rp, 1u, 1u, 1u); }, 64, 4, rdBytes);
    B.run("read_dual", [&] { gpu.dispatch(pDual, dp, 1u, 1u, 1u); }, 64, 4, rdBytes);
    B.run("write", [&] { gpu.dispatch(pWrite, wp, (S * H + 255u) / 256u, 1u, 1u); }, 64, 4,
          uint64_t(S) * H * 4ull * 2ull + uint64_t(H) * 4ull);
    gpu.free(bStreams); gpu.free(bLogA); gpu.free(bLogB); gpu.free(bLogW); gpu.free(bLogR);
    gpu.free(bNorm); gpu.free(bOutA); gpu.free(bOutB);
  }

  // 6. DSA decode attention
  if (only.empty() || only.find("attn") != std::string::npos) {
    const uint32_t headDim = 256, nh = 16, topK = 2048;
    const uint32_t rowBytes = (headDim >> 1) + (headDim >> 5) * 2u;
    const uint32_t kvLen = 32768;
    std::printf("[nc_dsa_attn_q4 kvQ4 headDim=%u nh=%u]\n", headDim, nh);
    auto bK = gpu.alloc(uint64_t(kvLen) * rowBytes, "pb_kc");
    auto bV = gpu.alloc(uint64_t(kvLen) * rowBytes, "pb_vc");
    auto bQ = gpu.alloc(uint64_t(nh) * headDim * 4ull, "pb_q");
    auto bSel = gpu.alloc(uint64_t(topK) * 4ull, "pb_sel2");
    auto bO = gpu.alloc(uint64_t(nh) * headDim * 4ull, "pb_o");
    gpu.fill_zero(bK); gpu.fill_zero(bV); gpu.fill_zero(bQ);
    std::vector<uint32_t> sel(topK);
    for (uint32_t i = 0; i < topK; ++i) sel[i] = i;
    gpu.upload(bSel, 0, sel.data(), sel.size() * 4ull);
    auto pAttn = gpu.pipeline(spv / "nc_dsa_attn_q4.spv", sizeof(AttnPush2));
    for (uint32_t nkv : {2048u, 8192u, 32768u}) {
      AttnPush2 ap{bQ.address, bK.address, bV.address, bSel.address, bO.address,
                   nh, headDim, nkv - 1u, topK, (nkv > topK) ? 1u : 0u,
                   1.0f / std::sqrt(float(headDim)), 0u};
      char lbl[64];
      std::snprintf(lbl, sizeof lbl, "attn kvLen=%u sparse=%u", nkv, (nkv > topK) ? 1u : 0u);
      const uint64_t b = uint64_t(std::min(nkv, topK)) * rowBytes * 2ull;
      const double fl = 2.0 * double(nh) * double(headDim) * double(std::min(nkv, topK));
      B.run(lbl, [&] { gpu.dispatch(pAttn, ap, 1u, nh, 1u); }, 8, 4, b, fl);
    }
    gpu.free(bK); gpu.free(bV); gpu.free(bQ); gpu.free(bSel); gpu.free(bO);
  }

  std::puts("perf_bench done");
  return 0;
}
