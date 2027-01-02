#pragma once

#include "checkpoint.hpp"
#include "vk.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <random>
#include <vector>

namespace eng {

struct DraftTree {
  uint32_t nNodes = 0;       // 1..32 (node 0 = anchorTok)
  uint32_t toks[32] = {};
  int8_t   parent[32] = {};  // parent[0] = -1, 0 <= parent[i] < i
  uint8_t  depth[32] = {};   // depth[0] = 0
  uint32_t mask[32] = {};    // bit j set iff node j is ancestor of i or j == i
  // Sequoia RRSw metadata (populated when isStochastic == true for T > 0)
  bool     isStochastic = false;
  uint8_t  childSlot[32] = {};     // slot in parent's top-16 candidates
  uint32_t candTok[32][16] = {};   // top-16 candidate token IDs per node
  float    candQ[32][16] = {};     // calibrated draft probs summing to 1.0 over top-16
  uint8_t  nCand[32] = {};         // number of valid candidates (<= 16)
};

class GlimmerDFlash {
public:
  GlimmerDFlash(vk::Gpu &gpu, const sq::Checkpoint &targetCk,
                const std::filesystem::path &draftDir,
                const std::filesystem::path &spv,
                uint64_t targetHeadCore, uint64_t targetHeadSuh, uint64_t targetHeadSvh,
                uint32_t targetHeadBits, uint32_t targetHeadN,
                const vk::Buffer &verifyLogitsHost);
  ~GlimmerDFlash();

  void reset();
  const vk::Buffer &kv_buf() const { return kv_; }
  vk::Buffer &kv_buf_mut() { return kv_; }
  void append_taps(uint64_t tapsAddr, uint32_t srcStrideRows, uint32_t srcRowOff,
                   uint32_t nRows, uint32_t pos0);
  void prepare_append_taps(uint32_t nRows);
  void record_append_taps(uint64_t tapsAddr, uint32_t srcStrideRows, uint32_t srcRowOff,
                          uint32_t nRows, uint32_t pos0);
  std::vector<uint32_t> draft_block(uint32_t anchorTok, uint32_t pos, uint32_t K);
  DraftTree draft_tree(uint32_t anchorTok, uint32_t pos, uint32_t maxDraft, float temperature, uint32_t treeBudget = 32u, std::mt19937_64 *rng = nullptr);

private:
  struct Exl3Mat {
    uint64_t core = 0, suh = 0, svh = 0;
    uint32_t n = 0, k = 0, bits = 0;
  };
  void quant_only(const Exl3Mat &m, uint64_t inAddr, uint32_t T, uint64_t recAddr,
                  bool swiglu = false, uint32_t inStride = 0, bool inFp16 = false);
  void run_draft_gpu(uint32_t anchorTok, uint32_t pos, uint32_t K,
                     const float *&gateHost, const float *&scoresHost, const uint32_t *&idsHost);
  void gem_only(const Exl3Mat &m, uint64_t recAddr, uint32_t T, uint64_t outAddr,
                uint32_t outStride, uint32_t outColOff = 0, bool outFp16 = false);

  vk::Gpu &gpu_;
  const sq::Checkpoint &targetCk_;
  uint64_t targetHeadCore_ = 0, targetHeadSuh_ = 0, targetHeadSvh_ = 0;
  uint32_t targetHeadBits_ = 6, targetHeadN_ = 0;
  const vk::Buffer &verifyLogitsHost_;

  static constexpr uint32_t kLayers = 5u;
  static constexpr uint32_t kH = 6656u;
  static constexpr uint32_t kF = 19968u;
  static constexpr uint32_t kHeads = 32u;
  static constexpr uint32_t kKvHeads = 8u;
  static constexpr uint32_t kHd = 128u;
  static constexpr uint32_t kQ = kHeads * kHd;
  static constexpr uint32_t kKV = kKvHeads * kHd;
  static constexpr uint32_t kW = 2048u;
  static constexpr uint32_t kM = 16u;
  static constexpr uint32_t kMaskTok = 201818u;

  std::map<std::string, vk::Pipeline> pipe_;
  std::vector<vk::Buffer> arenas_;
  struct I8Mat { uint64_t wq = 0, ws = 0; uint32_t n = 0, k = 0; };
  std::map<std::string, uint64_t> addr_;
  std::map<std::string, I8Mat> i8_;
  vk::Buffer kpI8_;
  // Optional FR-Spec frequency-ranked INT8 drafter lm_head shortlist
  vk::Buffer frHead_;
  vk::Buffer q4Head_;
  uint64_t q4WAddr_ = 0, q4SAddr_ = 0;
  uint32_t q4N_ = 0;
  vk::Buffer q2Head_, q2BlkMax_, q2SurvBlk_, q2SurvCnt_;
  uint64_t q2WAddr_ = 0, q2SAddr_ = 0;
  bool q2Ready_ = false;
  bool q2Rescore_ = true;
  uint32_t q2MaxBlks_ = 384u;
  float q2Delta_ = 10.0f;
  uint64_t frWqAddr_ = 0, frWsAddr_ = 0;
  uint32_t frN_ = 0;
  std::vector<uint32_t> frIds_;
  std::map<std::string, Exl3Mat> exl3_;
  vk::Buffer kv_;
  vk::Buffer scratch_;
  vk::Buffer io_;
  std::map<std::string, uint64_t> off_;
  // CandidateSelector (zero-GTT host-mmap'd BF16 codebooks + GPU F16 hidden_projection)
  int mmapFd_ = -1;
  void *mmapBase_ = nullptr;
  std::size_t mmapSize_ = 0;
  const uint16_t *selPred_ = nullptr;
  const uint16_t *selSucc_ = nullptr;
  uint32_t selRank_ = 0;
  bool pp16_ = false;
  bool maskRowsReady_ = false;
};

} // namespace eng
