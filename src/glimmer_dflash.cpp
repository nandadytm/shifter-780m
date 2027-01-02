#include <queue>
// DFlash-2 EXL3 5-layer non-causal block drafter for Muse-Glimmer 1.5 30B (pure Vulkan RDNA3).
#include "glimmer_dflash.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using json = nlohmann::json;

namespace {

struct RmsPush { uint64_t x, w, y, gate; uint32_t n, offset; float eps; };
struct QuantPush { uint64_t x, suh, out_; uint32_t K, xStride, outStride, pad_; };
struct GemvPush { uint64_t trellis, a_rec, svh, out_, sel; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
struct GemvBPush {
  uint64_t trellis, a_rec, svh, out_;
  uint32_t K, N, aStrideB, outStride, outColOff, T;
};
struct Gemm16PPPush {
  uint64_t trellis, a_rec, svh, y;
  uint32_t K, N, T, aStrideB, yStride, yColOff;
};
struct GemmPush { uint64_t trellis, a_rec, svh, y, cnt, off, tiles; uint32_t K, N, expertStrideBytes, aStrideB, yStride, yColOff; };
struct GatherPush { uint64_t taps, out_; uint32_t rows, srcStrideRows, H, srcRowOff; };
struct XQuantI8Push {
  uint64_t x, xq, xScale;
  uint32_t K, pad_;
};
struct Q4ToQ2Push { uint64_t wq4, ws4, wq2, ws2; uint32_t N, K, pad0, pad1; };
struct Q2GemmPush { uint64_t a_rec, wq2, wScale, y, blkMax; uint32_t M, N, K, yStride, nBlocks, pad0; };
struct Q2SelectPush { uint64_t blkMax, survBlocks, survCount; uint32_t M, nBlocks, maxBlks; float delta; };
struct Q4RescorePush { uint64_t a_rec, wq4, wScale, y, survBlocks, survCount; uint32_t M, N, K, yStride; };
struct Q4GemmPush {
  uint64_t a_rec, wq4, wScale, y;
  uint32_t M, N, K, yStride;
};
struct I8GemmPush {
  uint64_t xq, xScale, wq, wScale, y;
  uint32_t M, N, K, yStride;
};
struct F16GemmPush { uint64_t x, w, y; uint32_t M, N, K, pad_; };
struct ConvPush { uint64_t x, delta, base, y; uint32_t M, H, side, addToY; };
struct RopePush { uint64_t x, w, vIn, kcache, vcache; uint32_t heads, pos0, swaWindow, isContext; float eps, ropeTheta; };
struct SwaPush { uint64_t q, kNoise, vNoise, kcache, vcache, out_; uint32_t nh, nkv, M, pos, swaWindow; float scale; };
struct Topk16Push { uint64_t logits, outScores, outIds; uint32_t V, stride; };

static uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

static uint32_t parse_exl3_bits(uint64_t w16) {
  if (w16 == 40u) return 25u;
  if (w16 == 56u) return 35u;
  if (w16 % 16u == 0u && w16 / 16u >= 2u && w16 / 16u <= 8u) return uint32_t(w16 / 16u);
  throw sq::Error("DFlash-2 unsupported EXL3 trellis width " + std::to_string(w16));
}

} // namespace

namespace eng {

GlimmerDFlash::GlimmerDFlash(vk::Gpu &gpu, const sq::Checkpoint &targetCk,
                             const std::filesystem::path &draftDir,
                             const std::filesystem::path &spv,
                             uint64_t targetHeadCore, uint64_t targetHeadSuh, uint64_t targetHeadSvh,
                             uint32_t targetHeadBits, uint32_t targetHeadN,
                             const vk::Buffer &verifyLogitsHost)
    : gpu_(gpu), targetCk_(targetCk),
      targetHeadCore_(targetHeadCore), targetHeadSuh_(targetHeadSuh), targetHeadSvh_(targetHeadSvh),
      targetHeadBits_(targetHeadBits), targetHeadN_(targetHeadN),
      verifyLogitsHost_(verifyLogitsHost) {
  auto t0 = std::chrono::steady_clock::now();

  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };

  pipe_["rms"]          = mk("rmsnorm", sizeof(RmsPush), {0u, 0u, 0u});
  pipe_["quant_r0"]     = mk("glimmer_exl3_quant", sizeof(QuantPush), {0u, 0u, 0u});
  pipe_["quant_swig_h"] = mk("glimmer_exl3_quant", sizeof(QuantPush), {1u, 1u, 0u});
  pipe_["gather"]       = mk("glimmer_dflash_gather_taps", sizeof(GatherPush));
  pipe_["f16gemm"]      = mk("glimmer_dflash_f16gemm", sizeof(F16GemmPush));
  pipe_["x_i8"]         = mk("glimmer_dflash_x_i8", sizeof(XQuantI8Push));
  pipe_["i8gemm"]       = mk("glimmer_dflash_i8gemm", sizeof(I8GemmPush), {0u});
  pipe_["i8gemm_rec"]   = mk("glimmer_dflash_i8gemm", sizeof(I8GemmPush), {1u});
  pipe_["q4gemm"]       = mk("glimmer_dflash_q4gemm", sizeof(Q4GemmPush));
  pipe_["q4_to_q2"]     = mk("glimmer_dflash_q4_to_q2", sizeof(Q4ToQ2Push));
  pipe_["q2gemm"]       = mk("glimmer_dflash_q2gemm", sizeof(Q2GemmPush));
  pipe_["q2_select"]    = mk("glimmer_dflash_q2_select", sizeof(Q2SelectPush));
  pipe_["q4_rescore"]   = mk("glimmer_dflash_q4_rescore", sizeof(Q4RescorePush));
  pipe_["conv"]         = mk("glimmer_dflash_conv", sizeof(ConvPush));
  pipe_["rope"]         = mk("glimmer_dflash_rope", sizeof(RopePush));
  pipe_["swa"]          = mk("glimmer_dflash_swa", sizeof(SwaPush));
  pipe_["topk16"]       = mk("glimmer_topk16", sizeof(Topk16Push));

  for (uint32_t b : {2u, 25u, 3u, 35u, 4u, 5u, 6u}) {
    pipe_["gemv_" + std::to_string(b)] = mk("exl3_gemv", sizeof(GemvPush), {b, 0u, 0u, 1u});
    pipe_["gemvb8_" + std::to_string(b)]    = mk("glimmer_exl3_gemv_b", sizeof(GemvBPush), {b, 8u, 0u});
    pipe_["gemvb8_h_" + std::to_string(b)]  = mk("glimmer_exl3_gemv_b", sizeof(GemvBPush), {b, 8u, 1u});
    if (gpu_.info().cooperativeMatrix) {
      pipe_["gemm16_" + std::to_string(b)]   = mk("exl3_gemm", sizeof(GemmPush), {b, 16u, 0u});
      pipe_["gemm16_h_" + std::to_string(b)] = mk("exl3_gemm", sizeof(GemmPush), {b, 16u, 1u});
      pipe_["gemm16pp_" + std::to_string(b)]   = mk("glimmer_exl3_gemm16_pp", sizeof(Gemm16PPPush), {b, 0u});
      pipe_["gemm16pp_h_" + std::to_string(b)] = mk("glimmer_exl3_gemm16_pp", sizeof(Gemm16PPPush), {b, 1u});
      pipe_["gemm64_" + std::to_string(b)]   = mk("exl3_gemm", sizeof(GemmPush), {b, 64u, 0u});
      pipe_["gemm64_h_" + std::to_string(b)] = mk("exl3_gemm", sizeof(GemmPush), {b, 64u, 1u});
    }
  }

  auto sfPath = std::filesystem::is_directory(draftDir) ? (draftDir / "model.safetensors") : draftDir;
  int fd = ::open(sfPath.c_str(), O_RDONLY);
  if (fd < 0) throw sq::Error("DFlash-2 cannot open " + sfPath.string());
  struct stat sb {};
  fstat(fd, &sb);
  const std::size_t fsz = std::size_t(sb.st_size);
  void *mp = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0);
  if (mp == MAP_FAILED) { ::close(fd); throw sq::Error("DFlash-2 mmap failed"); }
  const uint8_t *base = static_cast<const uint8_t *>(mp);

  uint64_t hdrLen = 0;
  std::memcpy(&hdrLen, base, 8);
  json hdr = json::parse(base + 8, base + 8 + hdrLen);
  const uint64_t dataOff = 8ull + hdrLen;

  struct Item { std::string name; uint64_t fileOff; uint64_t size; };
  std::vector<Item> items;
  struct RawInfo { uint64_t off, size; std::vector<uint64_t> shape; };
  std::map<std::string, RawInfo> info;
  for (auto &[name, v] : hdr.items()) {
    if (name == "__metadata__") continue;
    if (name == "candidate_selector.predecessor_codebook" || name == "candidate_selector.successor_codebook") {
      uint64_t o0 = v["data_offsets"][0];
      if (name == "candidate_selector.predecessor_codebook") {
        selPred_ = reinterpret_cast<const uint16_t *>(base + dataOff + o0);
        selRank_ = uint32_t(v["shape"][1].get<uint64_t>());
      } else {
        selSucc_ = reinterpret_cast<const uint16_t *>(base + dataOff + o0);
      }
      continue;
    }
    if (name.size() > 5 && name.compare(name.size() - 5, 5, ".mul1") == 0) continue;
    if (name.find("kernel_projection.weight") != std::string::npos) {
      uint64_t o0 = v["data_offsets"][0], o1 = v["data_offsets"][1];
      std::vector<uint64_t> sh;
      for (auto &d : v["shape"]) sh.push_back(d.get<uint64_t>());
      info[name] = {dataOff + o0, o1 - o0, std::move(sh)};
      continue;
    }
    uint64_t o0 = v["data_offsets"][0], o1 = v["data_offsets"][1];
    std::vector<uint64_t> sh;
    for (auto &d : v["shape"]) sh.push_back(d.get<uint64_t>());
    info[name] = {dataOff + o0, o1 - o0, std::move(sh)};
    items.push_back({name, dataOff + o0, o1 - o0});
  }

  constexpr uint64_t kMaxArena = 1024ull * 1024ull * 1024ull;
  struct Pl { size_t itemIdx, arenaIdx; uint64_t off; };
  std::vector<uint64_t> aSizes;
  std::vector<Pl> pls;
  for (size_t i = 0; i < items.size(); ++i) {
    uint64_t sz = align256(items[i].size);
    if (aSizes.empty() || aSizes.back() + sz > kMaxArena) aSizes.push_back(0);
    pls.push_back({i, aSizes.size() - 1, aSizes.back()});
    aSizes.back() += sz;
  }
  uint64_t weightBytes = 0;
  for (uint64_t sz : aSizes) {
    arenas_.push_back(gpu_.alloc(sz, "dflash_weights"));
    weightBytes += sz;
  }
  for (const auto &pl : pls) {
    const auto &it = items[pl.itemIdx];
    const auto &ar = arenas_[pl.arenaIdx];
    addr_[it.name] = ar.address + pl.off;
    gpu_.upload_stage_fd(fd, it.fileOff, ar, pl.off, it.size);
  }
  gpu_.upload_flush();
  mmapFd_ = fd; mmapBase_ = mp; mmapSize_ = fsz;

  // Quantize 10x F16 kernel_projection [1664, 6656] (221.5 MiB) -> per-row INT8 (110.7 MiB)
  {
    auto f16_to_f32 = [](uint16_t h) -> float {
      uint32_t s = (uint32_t(h & 0x8000u)) << 16u;
      uint32_t e = (h >> 10u) & 0x1Fu;
      uint32_t m = h & 0x3FFu;
      uint32_t u;
      if (e == 0u) {
        if (m == 0u) u = s;
        else { while ((m & 0x400u) == 0u) { m <<= 1u; --e; } u = s | ((e + 113u) << 23u) | ((m & 0x3FFu) << 13u); }
      } else if (e == 31u) {
        u = s | 0x7F800000u | (m << 13u);
      } else {
        u = s | ((e + 112u) << 23u) | (m << 13u);
      }
      float f;
      std::memcpy(&f, &u, 4);
      return f;
    };
    std::vector<std::string> kpNames;
    uint64_t totalI8 = 0;
    for (const auto &[nm, ri] : info) {
      if (nm.find("kernel_projection.weight") != std::string::npos) {
        kpNames.push_back(nm);
        uint32_t N = uint32_t(ri.shape[0]), K = uint32_t(ri.shape[1]);
        totalI8 = align256(totalI8) + align256(uint64_t(N) * K) + align256(uint64_t(N) * 4ull);
      }
    }
    if (totalI8 > 0) {
      kpI8_ = gpu_.alloc(totalI8, "dflash_kp_i8");
      weightBytes += totalI8;
      uint64_t curI8 = 0;
      std::vector<int8_t> qbuf;
      std::vector<float> sbuf;
      for (const auto &nm : kpNames) {
        const auto &ri = info.at(nm);
        uint32_t N = uint32_t(ri.shape[0]), K = uint32_t(ri.shape[1]);
        const uint16_t *src = reinterpret_cast<const uint16_t *>(base + ri.off);
        qbuf.resize(size_t(N) * K);
        sbuf.resize(N);
        for (uint32_t n = 0; n < N; ++n) {
          const uint16_t *row = src + size_t(n) * K;
          float mx = 0.0f;
          for (uint32_t k = 0; k < K; ++k) mx = std::max(mx, std::fabs(f16_to_f32(row[k])));
          float sc = std::max(mx, 1e-12f) / 127.0f;
          float inv = 1.0f / sc;
          sbuf[n] = sc;
          int8_t *dst = qbuf.data() + size_t(n) * K;
          for (uint32_t k = 0; k < K; ++k) {
            int q = int(std::lrint(f16_to_f32(row[k]) * inv));
            dst[k] = int8_t(q < -127 ? -127 : (q > 127 ? 127 : q));
          }
        }
        curI8 = align256(curI8);
        uint64_t wqOff = curI8;
        gpu_.upload(kpI8_, wqOff, qbuf.data(), qbuf.size());
        curI8 += align256(qbuf.size());
        uint64_t wsOff = curI8;
        gpu_.upload(kpI8_, wsOff, sbuf.data(), sbuf.size() * 4ull);
        curI8 += align256(sbuf.size() * 4ull);
        i8_[nm] = {kpI8_.address + wqOff, kpI8_.address + wsOff, N, K};
      }
    }
  }

  // Load optional FR-Spec frequency-ranked INT8 drafter lm_head shortlist
  {
    const char *envFr = std::getenv("ENGINE_DFLASH_FRSPEC");
    bool wantFr = (envFr && envFr[0] == '1');
    auto frPath = (std::filesystem::is_directory(draftDir) ? draftDir : draftDir.parent_path()) / "frspec_32k_i8.bin";
    if (wantFr && std::filesystem::exists(frPath)) {
      int ffd = ::open(frPath.c_str(), O_RDONLY);
      if (ffd >= 0) {
        char magic[4] = {};
        uint32_t hdr2[2] = {};
        if (::pread(ffd, magic, 4, 0) == 4 && std::memcmp(magic, "FRSP", 4) == 0 &&
            ::pread(ffd, hdr2, 8, 4) == 8 && hdr2[1] == kH && (hdr2[0] % 64u) == 0u) {
          frN_ = hdr2[0];
          frIds_.resize(frN_);
          ::pread(ffd, frIds_.data(), size_t(frN_) * 4, 12);
          std::vector<float> ws(frN_);
          ::pread(ffd, ws.data(), size_t(frN_) * 4, 12 + size_t(frN_) * 4);
          uint64_t wsOff = 0;
          uint64_t wqOff = align256(uint64_t(frN_) * 4ull);
          uint64_t wqBytes = uint64_t(frN_) * kH;
          uint64_t frTotal = align256(wqOff + wqBytes);
          frHead_ = gpu_.alloc(frTotal, "dflash_frspec_head");
          weightBytes += frTotal;
          gpu_.upload(frHead_, wsOff, ws.data(), size_t(frN_) * 4);
          gpu_.upload_stage_fd(ffd, 12ull + uint64_t(frN_) * 8ull, frHead_, wqOff, wqBytes);
          gpu_.upload_flush();
          frWsAddr_ = frHead_.address + wsOff;
          frWqAddr_ = frHead_.address + wqOff;
        }
        ::close(ffd);
      }
    }
  }

  // Load optional full-vocab Hadamard-rotated Q4 drafter lm_head (0% OOV, ~10.5 ms!)
  {
    const char *envQ4 = std::getenv("ENGINE_DFLASH_Q4HEAD");
    bool wantQ4 = (frN_ == 0u) && (!envQ4 || envQ4[0] != '0');
    auto q4Path = (std::filesystem::is_directory(draftDir) ? draftDir : draftDir.parent_path()) / "full_head_q4.bin";
    if (wantQ4 && std::filesystem::exists(q4Path)) {
      int qfd = ::open(q4Path.c_str(), O_RDONLY);
      if (qfd >= 0) {
        char magic[4] = {};
        uint32_t hdr2[2] = {};
        if (::pread(qfd, magic, 4, 0) == 4 && std::memcmp(magic, "Q4HD", 4) == 0 &&
            ::pread(qfd, hdr2, 8, 4) == 8 && hdr2[1] == kH && (hdr2[0] % 64u) == 0u) {
          q4N_ = hdr2[0];
          uint64_t wsBytes = uint64_t(q4N_) * 4ull;
          uint64_t wOff = align256(wsBytes);
          uint64_t wBytes = uint64_t(q4N_) * uint64_t(kH / 8u) * 4ull;
          uint64_t tot = align256(wOff + wBytes);
          q4Head_ = gpu_.alloc(tot, "dflash_q4_head");
          weightBytes += tot;
          gpu_.upload_stage_fd(qfd, 12ull, q4Head_, 0ull, wsBytes);
          gpu_.upload_stage_fd(qfd, 12ull + wsBytes, q4Head_, wOff, wBytes);
          gpu_.upload_flush();
          q4SAddr_ = q4Head_.address;
          q4WAddr_ = q4Head_.address + wOff;
          const char *envQ2 = std::getenv("ENGINE_DFLASH_Q2HEAD");
          bool wantQ2 = (!envQ2 || envQ2[0] != '0') && (q4N_ % 64u == 0u) && (q4N_ / 64u <= 4096u);
          if (wantQ2) {
            const char *envRes = std::getenv("ENGINE_DFLASH_Q2_RESCORE");
            q2Rescore_ = (!envRes || envRes[0] != '0');
            if (const char *ed = std::getenv("ENGINE_DFLASH_Q2_DELTA"); ed && *ed)
              q2Delta_ = std::max(0.5f, std::strtof(ed, nullptr));
            if (const char *em = std::getenv("ENGINE_DFLASH_Q2_MAXBLKS"); em && *em)
              q2MaxBlks_ = std::max(16u, std::min(1024u, uint32_t(std::strtoul(em, nullptr, 10))));
            uint64_t ws2Bytes = uint64_t(q4N_) * 4ull;
            uint64_t w2Off = align256(ws2Bytes);
            uint64_t w2Bytes = uint64_t(q4N_) * uint64_t(kH / 16u) * 4ull;
            uint64_t tot2 = align256(w2Off + w2Bytes);
            q2Head_ = gpu_.alloc(tot2, "dflash_q2_head");
            weightBytes += tot2;
            q2SAddr_ = q2Head_.address;
            q2WAddr_ = q2Head_.address + w2Off;
            uint32_t nBlks = q4N_ / 64u;
            q2BlkMax_ = gpu_.alloc(uint64_t(kM) * nBlks * 4ull, "dflash_q2_blkmax");
            q2SurvBlk_ = gpu_.alloc(uint64_t(q2MaxBlks_) * 4ull, "dflash_q2_survblk");
            q2SurvCnt_ = gpu_.alloc(16ull, "dflash_q2_survcnt");
            auto tq0 = std::chrono::steady_clock::now();
            constexpr uint32_t kRowChunk = 65536u;
            for (uint32_t r0 = 0u; r0 < q4N_; r0 += kRowChunk) {
              uint32_t nr = std::min(kRowChunk, q4N_ - r0);
              gpu_.begin();
              Q4ToQ2Push cp{q4WAddr_ + uint64_t(r0) * uint64_t(kH / 8u) * 4ull,
                            q4SAddr_ + uint64_t(r0) * 4ull,
                            q2WAddr_ + uint64_t(r0) * uint64_t(kH / 16u) * 4ull,
                            q2SAddr_ + uint64_t(r0) * 4ull,
                            nr, kH, 0u, 0u};
              gpu_.dispatch(pipe_.at("q4_to_q2"), cp, nr, 1u, 1u);
              gpu_.submit_wait();
            }
            double q2Ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();
            q2Ready_ = true;
            std::fprintf(stderr, "dflash2: built 2-bit head proxy (%ux%u, %.1f MiB, rescore=%d, delta=%.1f, maxBlks=%u) in %.1f ms\n",
                         q4N_, kH, double(tot2) / (1024.0 * 1024.0), int(q2Rescore_), q2Delta_, q2MaxBlks_, q2Ms);
          }
        }
        ::close(qfd);
      }
    }
  }

  auto reg_exl3 = [&](const std::string &pfx) {
    const auto &ti = info.at(pfx + ".trellis");
    Exl3Mat m;
    m.core = addr_.at(pfx + ".trellis");
    m.suh = addr_.at(pfx + ".suh");
    m.svh = addr_.at(pfx + ".svh");
    m.k = uint32_t(ti.shape[0] * 16u);
    m.n = uint32_t(ti.shape[1] * 16u);
    m.bits = parse_exl3_bits(ti.shape[2]);
    exl3_[pfx] = m;
  };
  reg_exl3("fc");
  for (uint32_t L = 0; L < kLayers; ++L) {
    std::string p = "layers." + std::to_string(L) + ".";
    for (const char *proj : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
      reg_exl3(p + proj);
    }
  }

  const uint64_t layerKvBytes = 2ull * kW * kKV * 2ull;
  kv_ = gpu_.alloc(uint64_t(kLayers) * layerKvBytes, "dflash_kv");
  gpu_.fill_zero(kv_);
  if (const char *ep = std::getenv("ENGINE_GLIMMER_PP16"); !ep || ep[0] != '0') pp16_ = true;

  constexpr uint32_t kAppChunk = 64u;
  uint64_t cur = 0;
  auto bump = [&](const char *name, uint64_t bytes) {
    cur = align256(cur);
    off_[name] = cur;
    cur += bytes;
  };
  bump("taps_cat", uint64_t(kAppChunk) * (5ull * kH) * 4ull);
  bump("ctx",      uint64_t(kAppChunk) * kH * 4ull);
  bump("x",        uint64_t(kAppChunk) * kH * 4ull);
  bump("norm",     uint64_t(kAppChunk) * kH * 4ull);
  bump("prep",     uint64_t(kM) * kH * 4ull);
  bump("branch",   uint64_t(kAppChunk) * kH * 4ull);
  bump("delta",    uint64_t(kM) * 1664ull * 4ull);
  bump("xq_i8",    uint64_t(kM) * kH);
  bump("xs_i8",    uint64_t(kM) * 4ull);
  bump("q",        uint64_t(kM) * kQ * 4ull);
  bump("k",        uint64_t(kAppChunk) * kKV * 4ull);
  bump("v",        uint64_t(kAppChunk) * kKV * 4ull);
  bump("aout",     uint64_t(kM) * kQ * 4ull);
  bump("mlp_gu",   uint64_t(kM) * (2ull * kF) * 2ull);
  bump("a_rec0",   uint64_t(kAppChunk) * (16ull + 5ull * kH));
  bump("a_rec1",   uint64_t(kAppChunk) * (16ull + kH));
  bump("a_rec2",   uint64_t(kAppChunk) * (16ull + kH));
  bump("gemm_cnt", 16ull);
  bump("gemm_off", 16ull);
  bump("draft_logits", uint64_t(kM) * uint64_t(targetHeadN_) * 4ull);
  scratch_ = gpu_.alloc(cur, "dflash_scratch");
  io_ = gpu_.alloc_host(align256(uint64_t(kM) * kH * 4ull) + 32768ull, "dflash_io");

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "dflash2: ready (5 layers, %.2f GiB weights, 40 MiB KV) in %.2f s\n",
               double(weightBytes) / (1024.0 * 1024.0 * 1024.0), sec);
}

GlimmerDFlash::~GlimmerDFlash() {
  for (auto &b : arenas_) gpu_.free(b);
  if (q4Head_.buffer) gpu_.free(q4Head_);
  if (q2Head_.buffer) gpu_.free(q2Head_);
  if (q2BlkMax_.buffer) gpu_.free(q2BlkMax_);
  if (q2SurvBlk_.buffer) gpu_.free(q2SurvBlk_);
  if (q2SurvCnt_.buffer) gpu_.free(q2SurvCnt_);
  if (frHead_.buffer) gpu_.free(frHead_);
  if (kpI8_.buffer) gpu_.free(kpI8_);
  gpu_.free(kv_);
  gpu_.free(scratch_);
  gpu_.free(io_);
  if (mmapBase_) munmap(mmapBase_, mmapSize_);
  if (mmapFd_ >= 0) ::close(mmapFd_);
}

void GlimmerDFlash::reset() {
  if (kv_.buffer) gpu_.fill_zero(kv_);
}

void GlimmerDFlash::quant_only(const Exl3Mat &m, uint64_t inAddr, uint32_t T, uint64_t recAddr,
                               bool swiglu, uint32_t inStride, bool inFp16) {
  const uint32_t K = m.k;
  const uint32_t xStride = inStride ? inStride : (swiglu ? (2u * K) : K);
  const uint32_t aStrideB = 16u + K;
  QuantPush qp{inAddr, m.suh, recAddr, K, xStride, aStrideB, 0u};
  gpu_.dispatch(pipe_.at((swiglu && inFp16) ? "quant_swig_h" : "quant_r0"), qp, T, 1, 1);
}

void GlimmerDFlash::gem_only(const Exl3Mat &m, uint64_t recAddr, uint32_t T, uint64_t outAddr,
                             uint32_t outStride, uint32_t outColOff, bool outFp16) {
  const uint32_t aStrideB = 16u + m.k;
  const std::string bs = std::to_string(m.bits);
  const std::string pfx16 = outFp16 ? "gemm16_h_" : "gemm16_";
  const std::string pfx = outFp16 ? "gemm64_h_" : "gemm64_";
  const std::string pfxb = outFp16 ? "gemvb8_h_" : "gemvb8_";
  if (T >= 2u && T <= 3u && pipe_.count(pfxb + bs)) {
    GemvBPush bp{m.core, recAddr, m.svh, outAddr,
                 m.k, m.n, aStrideB, outStride, outColOff, T};
    gpu_.dispatch(pipe_.at(pfxb + bs), bp, m.n / 128u, 1u, 1u);
  } else if (T >= 4u && T <= 16u && pipe_.count((outFp16 ? "gemm16pp_h_" : "gemm16pp_") + bs) &&
             pp16_) {
    Gemm16PPPush gp{m.core, recAddr, m.svh, outAddr,
                    m.k, m.n, T, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at((outFp16 ? "gemm16pp_h_" : "gemm16pp_") + bs), gp, m.n / 128u, 1u, 1u);
  } else if (T >= 4u && T <= 16u && pipe_.count(pfx16 + bs)) {
    GemmPush mp{m.core, recAddr, m.svh, outAddr,
                scratch_.address + off_["gemm_cnt"], scratch_.address + off_["gemm_off"], 0ull,
                m.k, m.n, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at(pfx16 + bs), mp, m.n / 128u, 1u, 1u);
  } else if (T >= 8u && pipe_.count(pfx + bs)) {
    GemmPush mp{m.core, recAddr, m.svh, outAddr,
                scratch_.address + off_["gemm_cnt"], scratch_.address + off_["gemm_off"], 0ull,
                m.k, m.n, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at(pfx + bs), mp, m.n / 128u, 1u, 1u);
  } else {
    GemvPush vp{m.core, recAddr, m.svh, outAddr, 0ull, m.k, m.n, 0u, aStrideB, outStride, outColOff};
    gpu_.dispatch(pipe_.at("gemv_" + bs), vp, m.n / 128u, T, 1u);
  }
}

void GlimmerDFlash::prepare_append_taps(uint32_t nRows) {
  if (nRows >= 4u) {
    uint32_t ch = std::min<uint32_t>(64u, nRows), zero = 0u;
    gpu_.upload(scratch_, off_["gemm_cnt"], &ch, 4);
    gpu_.upload(scratch_, off_["gemm_off"], &zero, 4);
  }
}

void GlimmerDFlash::record_append_taps(uint64_t tapsAddr, uint32_t srcStrideRows, uint32_t srcRowOff,
                                       uint32_t ch, uint32_t pos0) {
  if (ch == 0u) return;
  const uint64_t S = scratch_.address;
  const uint64_t layerKvBytes = 2ull * kW * kKV * 2ull;
  const uint64_t vOffBytes = uint64_t(kW) * kKV * 2ull;
  const uint32_t done = 0u;
    {
      GatherPush gp{tapsAddr, S + off_["taps_cat"], ch, srcStrideRows, kH, srcRowOff + done};
      gpu_.dispatch(pipe_.at("gather"), gp, (ch * 5u * kH + 255u) / 256u, 1, 1);
      gpu_.barrier();
    }
    quant_only(exl3_.at("fc"), S + off_["taps_cat"], ch, S + off_["a_rec0"]);
    gpu_.barrier();
    gem_only(exl3_.at("fc"), S + off_["a_rec0"], ch, S + off_["branch"], kH);
    gpu_.barrier();
    {
      RmsPush rp{S + off_["branch"], addr_.at("hidden_norm.weight"), S + off_["ctx"], 0ull, kH, 0u, 1e-5f};
      gpu_.dispatch(pipe_.at("rms"), rp, ch, 1, 1);
      gpu_.barrier();
    }
    for (uint32_t L = 0; L < kLayers; ++L) {
      std::string p = "layers." + std::to_string(L) + ".";
      const auto &mk = exl3_.at(p + "self_attn.k_proj");
      const auto &mv = exl3_.at(p + "self_attn.v_proj");
      quant_only(mk, S + off_["ctx"], ch, S + off_["a_rec0"]);
      quant_only(mv, S + off_["ctx"], ch, S + off_["a_rec1"]);
      gpu_.barrier();
      gem_only(mk, S + off_["a_rec0"], ch, S + off_["k"], kKV);
      gem_only(mv, S + off_["a_rec1"], ch, S + off_["v"], kKV);
      gpu_.barrier();
      uint64_t lBase = kv_.address + uint64_t(L) * layerKvBytes;
      RopePush rp{S + off_["k"], addr_.at(p + "self_attn.k_norm.weight"), S + off_["v"],
                  lBase, lBase + vOffBytes, kKvHeads, pos0 + done, kW, 1u, 1e-5f, 500000.0f};
      gpu_.dispatch(pipe_.at("rope"), rp, kKvHeads, ch, 1);
      gpu_.barrier();
    }
}

void GlimmerDFlash::append_taps(uint64_t tapsAddr, uint32_t srcStrideRows, uint32_t srcRowOff,
                                uint32_t nRows, uint32_t pos0) {
  if (nRows == 0u) return;
  uint32_t done = 0u;
  // Batch all full 64-row chunks into ONE submit_wait (cuts 32 stalls -> 1 on 2048-tok prefill tail!)
  if (nRows >= 64u) {
    prepare_append_taps(64u);
    gpu_.begin();
    while (nRows - done >= 64u) {
      if (done > 0u) gpu_.barrier();
      record_append_taps(tapsAddr, srcStrideRows, srcRowOff + done, 64u, pos0 + done);
      done += 64u;
    }
    gpu_.submit_wait();
  }
  if (done < nRows) {
    uint32_t rem = nRows - done;
    prepare_append_taps(rem);
    gpu_.begin();
    record_append_taps(tapsAddr, srcStrideRows, srcRowOff + done, rem, pos0 + done);
    gpu_.submit_wait();
  }
}

void GlimmerDFlash::run_draft_gpu(uint32_t anchorTok, uint32_t pos, uint32_t K,
                                  const float *&gateHost, const float *&scoresHost, const uint32_t *&idsHost) {
  if (K == 0u) { gateHost = nullptr; scoresHost = nullptr; idsHost = nullptr; return; }
  K = std::min<uint32_t>(K, 15u);
  const uint64_t S = scratch_.address;
  const uint64_t layerKvBytes = 2ull * kW * kKV * 2ull;
  const uint64_t vOffBytes = uint64_t(kW) * kKV * 2ull;

  float *embDst = reinterpret_cast<float *>(io_.map);
  targetCk_.embed_exl3(anchorTok, embDst);
  if (!maskRowsReady_) {
    targetCk_.embed_exl3(kMaskTok, embDst + kH);
    for (uint32_t r = 2u; r < kM; ++r) {
      std::memcpy(embDst + uint64_t(r) * kH, embDst + kH, kH * sizeof(float));
    }
    maskRowsReady_ = true;
  }

  uint32_t mVal = kM, zero = 0u;
  gpu_.upload(scratch_, off_["gemm_cnt"], &mVal, 4);
  gpu_.upload(scratch_, off_["gemm_off"], &zero, 4);

  gpu_.begin();
  gpu_.copy(io_, 0, scratch_, off_["x"], uint64_t(kM) * kH * 4ull);
  gpu_.barrier();

  for (uint32_t L = 0; L < kLayers; ++L) {
    std::string p = "layers." + std::to_string(L) + ".";
    {
      RmsPush rp{S + off_["x"], addr_.at(p + "input_layernorm.weight"), S + off_["norm"], 0ull, kH, 0u, 1e-5f};
      gpu_.dispatch(pipe_.at("rms"), rp, kM, 1, 1);
      gpu_.barrier();
      const auto &km = i8_.at(p + "attention_conv.kernel_projection.weight");
      XQuantI8Push xp{S + off_["norm"], S + off_["xq_i8"], S + off_["xs_i8"], kH, 0u};
      gpu_.dispatch(pipe_.at("x_i8"), xp, kM, 1u, 1u);
      gpu_.barrier();
      I8GemmPush ip{S + off_["xq_i8"], S + off_["xs_i8"], km.wq, km.ws, S + off_["delta"], kM, km.n, km.k, km.n};
      gpu_.dispatch(pipe_.at("i8gemm"), ip, km.n / 64u, 1u, 1u);
      gpu_.barrier();
      ConvPush cp{S + off_["norm"], S + off_["delta"], addr_.at(p + "attention_conv.base_kernel"),
                  S + off_["prep"], kM, kH, 0u, 0u};
      gpu_.dispatch(pipe_.at("conv"), cp, (kM * kH + 255u) / 256u, 1, 1);
      gpu_.barrier();
    }
    const auto &mq = exl3_.at(p + "self_attn.q_proj");
    const auto &mk = exl3_.at(p + "self_attn.k_proj");
    const auto &mv = exl3_.at(p + "self_attn.v_proj");
    const auto &mo = exl3_.at(p + "self_attn.o_proj");
    quant_only(mq, S + off_["prep"], kM, S + off_["a_rec0"]);
    quant_only(mk, S + off_["prep"], kM, S + off_["a_rec1"]);
    quant_only(mv, S + off_["prep"], kM, S + off_["a_rec2"]);
    gpu_.barrier();
    gem_only(mq, S + off_["a_rec0"], kM, S + off_["q"], kQ);
    gem_only(mk, S + off_["a_rec1"], kM, S + off_["k"], kKV);
    gem_only(mv, S + off_["a_rec2"], kM, S + off_["v"], kKV);
    gpu_.barrier();
    {
      RopePush rq{S + off_["q"], addr_.at(p + "self_attn.q_norm.weight"), 0ull, 0ull, 0ull,
                  kHeads, pos, kW, 0u, 1e-5f, 500000.0f};
      RopePush rk{S + off_["k"], addr_.at(p + "self_attn.k_norm.weight"), 0ull, 0ull, 0ull,
                  kKvHeads, pos, kW, 0u, 1e-5f, 500000.0f};
      gpu_.dispatch(pipe_.at("rope"), rq, kHeads, kM, 1);
      gpu_.dispatch(pipe_.at("rope"), rk, kKvHeads, kM, 1);
      gpu_.barrier();
      uint64_t lBase = kv_.address + uint64_t(L) * layerKvBytes;
      SwaPush sp{S + off_["q"], S + off_["k"], S + off_["v"], lBase, lBase + vOffBytes,
                 S + off_["aout"], kHeads, kKvHeads, kM, pos, kW, 1.0f / std::sqrt(float(kHd))};
      gpu_.dispatch(pipe_.at("swa"), sp, kHeads, kM, 1);
      gpu_.barrier();
    }
    quant_only(mo, S + off_["aout"], kM, S + off_["a_rec0"]);
    gpu_.barrier();
    gem_only(mo, S + off_["a_rec0"], kM, S + off_["branch"], kH);
    gpu_.barrier();
    {
      ConvPush cp{S + off_["branch"], S + off_["delta"], addr_.at(p + "attention_conv.base_kernel"),
                  S + off_["x"], kM, kH, 1u, 1u};
      gpu_.dispatch(pipe_.at("conv"), cp, (kM * kH + 255u) / 256u, 1, 1);
      gpu_.barrier();
    }

    {
      RmsPush rp{S + off_["x"], addr_.at(p + "post_attention_layernorm.weight"), S + off_["norm"], 0ull, kH, 0u, 1e-5f};
      gpu_.dispatch(pipe_.at("rms"), rp, kM, 1, 1);
      gpu_.barrier();
      const auto &km = i8_.at(p + "mlp_conv.kernel_projection.weight");
      XQuantI8Push xp{S + off_["norm"], S + off_["xq_i8"], S + off_["xs_i8"], kH, 0u};
      gpu_.dispatch(pipe_.at("x_i8"), xp, kM, 1u, 1u);
      gpu_.barrier();
      I8GemmPush ip{S + off_["xq_i8"], S + off_["xs_i8"], km.wq, km.ws, S + off_["delta"], kM, km.n, km.k, km.n};
      gpu_.dispatch(pipe_.at("i8gemm"), ip, km.n / 64u, 1u, 1u);
      gpu_.barrier();
      ConvPush cp{S + off_["norm"], S + off_["delta"], addr_.at(p + "mlp_conv.base_kernel"),
                  S + off_["prep"], kM, kH, 0u, 0u};
      gpu_.dispatch(pipe_.at("conv"), cp, (kM * kH + 255u) / 256u, 1, 1);
      gpu_.barrier();
    }
    const auto &mg = exl3_.at(p + "mlp.gate_proj");
    const auto &mu = exl3_.at(p + "mlp.up_proj");
    const auto &md = exl3_.at(p + "mlp.down_proj");
    quant_only(mg, S + off_["prep"], kM, S + off_["a_rec0"]);
    quant_only(mu, S + off_["prep"], kM, S + off_["a_rec1"]);
    gpu_.barrier();
    gem_only(mg, S + off_["a_rec0"], kM, S + off_["mlp_gu"], 2u * kF, 0u, true);
    gem_only(mu, S + off_["a_rec1"], kM, S + off_["mlp_gu"], 2u * kF, kF, true);
    gpu_.barrier();
    quant_only(md, S + off_["mlp_gu"], kM, S + off_["a_rec0"], true, 2u * kF, true);
    gpu_.barrier();
    gem_only(md, S + off_["a_rec0"], kM, S + off_["branch"], kH);
    gpu_.barrier();
    {
      ConvPush cp{S + off_["branch"], S + off_["delta"], addr_.at(p + "mlp_conv.base_kernel"),
                  S + off_["x"], kM, kH, 1u, 1u};
      gpu_.dispatch(pipe_.at("conv"), cp, (kM * kH + 255u) / 256u, 1, 1);
      gpu_.barrier();
    }
  }

  {
    RmsPush rp{S + off_["x"] + uint64_t(kH) * 4ull, addr_.at("norm.weight"), S + off_["norm"], 0ull, kH, 0u, 1e-5f};
    gpu_.dispatch(pipe_.at("rms"), rp, K, 1, 1);
    gpu_.barrier();
  }
  const uint32_t draftVocab = targetCk_.config().vocab;
  const uint64_t gateOff   = align256(uint64_t(kM) * kH * 4ull);
  const uint64_t scoresOff = gateOff + align256(uint64_t(kM) * 256ull * 4ull);
  const uint64_t idsOff    = scoresOff + align256(uint64_t(kM) * 16ull * 4ull);

  if (frN_ > 0u) {
    Exl3Mat head{targetHeadCore_, targetHeadSuh_, targetHeadSvh_, targetHeadN_, kH, targetHeadBits_};
    quant_only(head, S + off_["norm"], K, S + off_["a_rec0"]);
    if (selPred_ && selSucc_ && addr_.count("candidate_selector.hidden_projection.weight")) {
      F16GemmPush gp{S + off_["norm"], addr_.at("candidate_selector.hidden_projection.weight"),
                     io_.address + gateOff, K, selRank_, kH, 0u};
      gpu_.dispatch(pipe_.at("f16gemm"), gp, selRank_ / 64u, 1u, 1u);
    }
    gpu_.barrier();
    I8GemmPush ip{S + off_["a_rec0"], 0ull, frWqAddr_, frWsAddr_,
                  S + off_["draft_logits"], K, frN_, kH, frN_};
    gpu_.dispatch(pipe_.at("i8gemm_rec"), ip, frN_ / 64u, 1u, 1u);
    gpu_.barrier();
    Topk16Push tp{S + off_["draft_logits"], io_.address + scoresOff, io_.address + idsOff, frN_, frN_};
    gpu_.dispatch(pipe_.at("topk16"), tp, K, 1, 1);
  } else if (q4N_ > 0u) {
    Exl3Mat head{targetHeadCore_, targetHeadSuh_, targetHeadSvh_, targetHeadN_, kH, targetHeadBits_};
    quant_only(head, S + off_["norm"], K, S + off_["a_rec0"]);
    if (selPred_ && selSucc_ && addr_.count("candidate_selector.hidden_projection.weight")) {
      F16GemmPush gp{S + off_["norm"], addr_.at("candidate_selector.hidden_projection.weight"),
                     io_.address + gateOff, K, selRank_, kH, 0u};
      gpu_.dispatch(pipe_.at("f16gemm"), gp, selRank_ / 64u, 1u, 1u);
    }
    gpu_.barrier();
    if (q2Ready_) {
      uint32_t nBlks = q4N_ / 64u;
      Q2GemmPush q2p{S + off_["a_rec0"], q2WAddr_, q2SAddr_, S + off_["draft_logits"],
                     q2Rescore_ ? q2BlkMax_.address : 0ull,
                     K, q4N_, kH, q4N_, nBlks, 0u};
      gpu_.dispatch(pipe_.at("q2gemm"), q2p, q4N_ / 64u, 1u, 1u);
      if (q2Rescore_) {
        gpu_.barrier();
        Q2SelectPush sp{q2BlkMax_.address, q2SurvBlk_.address, q2SurvCnt_.address,
                        K, nBlks, q2MaxBlks_, q2Delta_};
        gpu_.dispatch(pipe_.at("q2_select"), sp, 1u, 1u, 1u);
        gpu_.barrier();
        Q4RescorePush rp{S + off_["a_rec0"], q4WAddr_, q4SAddr_, S + off_["draft_logits"],
                         q2SurvBlk_.address, q2SurvCnt_.address, K, q4N_, kH, q4N_};
        gpu_.dispatch(pipe_.at("q4_rescore"), rp, q2MaxBlks_, 1u, 1u);
      }
    } else {
      Q4GemmPush qp{S + off_["a_rec0"], q4WAddr_, q4SAddr_, S + off_["draft_logits"], K, q4N_, kH, q4N_};
      gpu_.dispatch(pipe_.at("q4gemm"), qp, q4N_ / 64u, 1u, 1u);
    }
    gpu_.barrier();
    Topk16Push tp{S + off_["draft_logits"], io_.address + scoresOff, io_.address + idsOff, draftVocab, q4N_};
    gpu_.dispatch(pipe_.at("topk16"), tp, K, 1, 1);
  } else {
    Exl3Mat head{targetHeadCore_, targetHeadSuh_, targetHeadSvh_, targetHeadN_, kH, targetHeadBits_};
    quant_only(head, S + off_["norm"], K, S + off_["a_rec0"]);
    if (selPred_ && selSucc_ && addr_.count("candidate_selector.hidden_projection.weight")) {
      F16GemmPush gp{S + off_["norm"], addr_.at("candidate_selector.hidden_projection.weight"),
                     io_.address + gateOff, K, selRank_, kH, 0u};
      gpu_.dispatch(pipe_.at("f16gemm"), gp, selRank_ / 64u, 1u, 1u);
    }
    gpu_.barrier();
    gem_only(head, S + off_["a_rec0"], K, S + off_["draft_logits"], targetHeadN_, 0u, false);
    gpu_.barrier();
    Topk16Push tp{S + off_["draft_logits"], io_.address + scoresOff, io_.address + idsOff, draftVocab, targetHeadN_};
    gpu_.dispatch(pipe_.at("topk16"), tp, K, 1, 1);
  }
  gpu_.host_barrier();
  gpu_.submit_wait();

  const uint8_t *ioBase = static_cast<const uint8_t *>(io_.map);
  gateHost   = reinterpret_cast<const float *>(ioBase + gateOff);
  scoresHost = reinterpret_cast<const float *>(ioBase + scoresOff);
  idsHost    = reinterpret_cast<const uint32_t *>(ioBase + idsOff);
}

std::vector<uint32_t> GlimmerDFlash::draft_block(uint32_t anchorTok, uint32_t pos, uint32_t K) {
  if (K == 0u) return {};
  K = std::min<uint32_t>(K, kM - 1u);
  const float *gateHost = nullptr, *scoresHost = nullptr;
  const uint32_t *idsHost = nullptr;
  run_draft_gpu(anchorTok, pos, K, gateHost, scoresHost, idsHost);

  std::vector<uint32_t> out(K);
  if (selPred_ && selSucc_ && selRank_ > 0u) {
    auto bf16f = [](uint16_t h) -> float {
      uint32_t u = uint32_t(h) << 16;
      float f;
      std::memcpy(&f, &u, 4);
      return f;
    };
    uint32_t pred = anchorTok;
    for (uint32_t r = 0; r < K; ++r) {
      const float *gRow = gateHost + uint64_t(r) * selRank_;
      const uint16_t *pRow = selPred_ + uint64_t(pred) * selRank_;
      float pg[256];
      for (uint32_t k = 0; k < selRank_; ++k) pg[k] = bf16f(pRow[k]) * gRow[k];
      uint32_t best = 0;
      float bestSc = -1e30f;
      for (uint32_t c = 0; c < 16u; ++c) {
        uint32_t cid = frN_ ? frIds_[idsHost[r * 16u + c]] : idsHost[r * 16u + c];
        const uint16_t *sRow = selSucc_ + uint64_t(cid) * selRank_;
        float dot = 0.0f;
        for (uint32_t k = 0; k < selRank_; ++k) dot += pg[k] * bf16f(sRow[k]);
        float sc = scoresHost[r * 16u + c] + dot;
        if (sc > bestSc) { bestSc = sc; best = c; }
      }
      out[r] = frN_ ? frIds_[idsHost[r * 16u + best]] : idsHost[r * 16u + best];
      pred = out[r];
    }
  } else {
    for (uint32_t r = 0; r < K; ++r) out[r] = frN_ ? frIds_[idsHost[r * 16u]] : idsHost[r * 16u];
  }
  return out;
}


DraftTree GlimmerDFlash::draft_tree(uint32_t anchorTok, uint32_t pos, uint32_t maxDraft,
                                    float temperature, uint32_t treeBudget, std::mt19937_64 *rng) {
  DraftTree tree{};
  tree.nNodes = 1u;
  tree.toks[0] = anchorTok;
  tree.parent[0] = -1;
  tree.depth[0] = 0u;
  tree.mask[0] = 1u;
  if (maxDraft == 0u) return tree;
  const uint32_t K = std::min<uint32_t>(maxDraft, kM - 1u);
  const uint32_t maxNodes = std::clamp<uint32_t>(treeBudget, 2u, 32u);

  const float *gateHost = nullptr, *scoresHost = nullptr;
  const uint32_t *idsHost = nullptr;
  run_draft_gpu(anchorTok, pos, K, gateHost, scoresHost, idsHost);

  auto bf16f = [](uint16_t h) -> float {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  const bool hasSel = (selPred_ && selSucc_ && selRank_ > 0u);
  const float alpha = (targetCk_.config().outputMultiplier > 0.0f) ? targetCk_.config().outputMultiplier : 1.0f;
  const float cap   = targetCk_.config().logitSoftcap;
  // Override calibration scale via ENGINE_DFLASH_CAL_SCALE if desired (default = alpha = 1/sqrt(26))
  float calScale = 1.0f; (void)alpha;
  if (const char *ecs = std::getenv("ENGINE_DFLASH_CAL_SCALE"); ecs && std::atof(ecs) > 0.0)
    calScale = float(std::atof(ecs));
  // Override dot weight via ENGINE_DFLASH_DOT_SCALE (default = 1.0, i.e., calibrated together with raw)
  float dotScale = 1.0f;
  if (const char *eds = std::getenv("ENGINE_DFLASH_DOT_SCALE"); eds && std::atof(eds) >= 0.0)
    dotScale = float(std::atof(eds));

  const bool dbg = (std::getenv("ENGINE_DFLASH_DEBUG") && std::getenv("ENGINE_DFLASH_DEBUG")[0] == '1');
  const float treeTemp = (temperature > 0.05f) ? temperature : 0.7f;
  const float invTemp = 1.0f / treeTemp;

  auto score_node = [&](uint32_t u, uint32_t cids[16], float probs[16], float rawOut[16]) -> bool {
    uint32_t r = tree.depth[u];
    if (r >= K) return false;
    float pg[256];
    if (hasSel) {
      const float *gRow = gateHost + uint64_t(r) * selRank_;
      const uint16_t *pRow = selPred_ + uint64_t(tree.toks[u]) * selRank_;
      for (uint32_t k = 0; k < selRank_; ++k) pg[k] = bf16f(pRow[k]) * gRow[k];
    }
    float mx = -1e30f;
    double rawSq = 0.0, dotSq = 0.0;
    for (uint32_t c = 0; c < 16u; ++c) {
      uint32_t cid = frN_ ? frIds_[idsHost[r * 16u + c]] : idsHost[r * 16u + c];
      cids[c] = cid;
      float raw = scoresHost[r * 16u + c];
      float dot = 0.0f;
      if (hasSel) {
        const uint16_t *sRow = selSucc_ + uint64_t(cid) * selRank_;
        for (uint32_t k = 0; k < selRank_; ++k) dot += pg[k] * bf16f(sRow[k]);
      }
      rawSq += double(raw) * double(raw);
      dotSq += double(dot) * double(dot);
      float z = (raw + dotScale * dot) * calScale;
      const char *ecap = std::getenv("ENGINE_DFLASH_CAP");
      const bool useCap = ecap ? (ecap[0] == '1') : (calScale <= 0.25f);
      if (useCap && cap > 0.0f) z = cap * std::tanh(z / cap);
      float sc = z * invTemp;
      rawOut[c] = sc;
      mx = std::max(mx, sc);
    }
    double sumExp = 0.0;
    for (uint32_t c = 0; c < 16u; ++c) sumExp += std::exp(double(rawOut[c] - mx));
    double invSum = 1.0 / std::max(sumExp, 1e-30);
    for (uint32_t c = 0; c < 16u; ++c) probs[c] = float(std::exp(double(rawOut[c] - mx)) * invSum);
    if (dbg && u == 0u) {
      std::fprintf(stderr, "dflash-cal: rms(raw)=%.3f rms(dot)=%.3f calScale=%.4f temp=%.2f p0=%.3f p1=%.3f p2=%.3f\n",
                   std::sqrt(rawSq / 16.0), std::sqrt(dotSq / 16.0), calScale, treeTemp,
                   probs[0], probs[1], probs[2]);
    }
    return true;
  };

  // Stochastic Without-Replacement Tree (Sequoia RRSw) for T > 0
  const char *envRrsw = std::getenv("ENGINE_DFLASH_RRSW");
  const bool wantRrsw = (temperature > 0.05f) && (rng != nullptr) && (envRrsw && envRrsw[0] == '1');
  if (wantRrsw) {
    tree.isStochastic = true;
    // Fixed Sequoia-style topology (16 nodes: root=3, d1=2/1/1, d2=2/1/1, deep chain to d6)
    // OR chain-heavy shape via ENGINE_DFLASH_RR_SHAPE=chain!
    const char *envShape = std::getenv("ENGINE_DFLASH_RR_SHAPE");
    const bool chainMode = (envShape && std::strcmp(envShape, "chain") == 0);
    const bool wideMode  = (envShape && std::strcmp(envShape, "wide") == 0);
    // Desired children count for each node index (independent of sampled tokens -> strictly lossless!)
    static const uint8_t kShapeTree[16]  = {3, 2, 1, 1, 2, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0};
    static const uint8_t kShapeWide[16]  = {4, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0};
    static const uint8_t kShapeChain[16] = {2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0};
    const uint8_t *bShape = chainMode ? kShapeChain : (wideMode ? kShapeWide : kShapeTree);

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (uint32_t u = 0u; u < tree.nNodes && tree.nNodes < maxNodes; ++u) {
      uint32_t wantB = (u < 16u) ? uint32_t(bShape[u]) : 1u;
      if (wantB == 0u) continue;
      float sc[16];
      if (!score_node(u, tree.candTok[u], tree.candQ[u], sc)) continue;
      tree.nCand[u] = 16u;

      uint32_t usedMask = 0u;
      double remQ = 1.0;
      for (uint32_t bi = 0u; bi < wantB && tree.nNodes < maxNodes && remQ > 1e-9; ++bi) {
        double draw = u01(*rng) * remQ;
        double acc = 0.0;
        int picked = -1;
        for (uint32_t c = 0u; c < 16u; ++c) {
          if (usedMask & (1u << c)) continue;
          acc += double(tree.candQ[u][c]);
          picked = int(c);
          if (draw <= acc) break;
        }
        if (picked < 0) break;
        uint32_t slot = uint32_t(picked);
        usedMask |= (1u << slot);
        remQ -= double(tree.candQ[u][slot]);
        uint32_t v = tree.nNodes++;
        tree.toks[v] = tree.candTok[u][slot];
        tree.parent[v] = int8_t(u);
        tree.depth[v] = uint8_t(tree.depth[u] + 1u);
        tree.mask[v] = tree.mask[u] | (1u << v);
        tree.childSlot[v] = uint8_t(slot);
      }
    }
    return tree;
  }

  // Deterministic calibrated PASTree (for T=0.0 greedy + GPU argmax)
  struct Edge {
    float logP;
    uint32_t parent;
    uint32_t tok;
    bool operator<(const Edge &o) const { return logP < o.logP; }
  };
  std::priority_queue<Edge> pq;
  float nodeLogP[32] = {};
  auto expand = [&](uint32_t u) {
    uint32_t cids[16];
    float probs[16], sc[16];
    if (!score_node(u, cids, probs, sc)) return;
    for (uint32_t c = 0u; c < 16u; ++c) {
      pq.push({nodeLogP[u] + std::log(std::max(probs[c], 1e-30f)), u, cids[c]});
    }
  };
  expand(0u);
  while (tree.nNodes < maxNodes && !pq.empty()) {
    Edge e = pq.top();
    pq.pop();
    bool dup = false;
    for (uint32_t i = 1u; i < tree.nNodes; ++i) {
      if (uint32_t(tree.parent[i]) == e.parent && tree.toks[i] == e.tok) { dup = true; break; }
    }
    if (dup) continue;
    uint32_t v = tree.nNodes++;
    tree.toks[v] = e.tok;
    tree.parent[v] = int8_t(e.parent);
    tree.depth[v] = uint8_t(tree.depth[e.parent] + 1u);
    tree.mask[v] = tree.mask[e.parent] | (1u << v);
    nodeLogP[v] = e.logP;
    expand(v);
  }
  return tree;
}
} // namespace eng
