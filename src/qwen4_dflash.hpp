#pragma once

#include "checkpoint.hpp"
#include "vk.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace eng {

// Pure-Vulkan RDNA3 EXL3 DFlash-2 5-layer block drafter for Qwen4-35B-A3B.
// Matches colonelwatch/Qwen4-35B-A3B-DFlash2-exl3-4.0bpw (block_size=8, H=2048, F=6144,
// nh=16, nkv=2, hd=128, sliding_window=2048, rope_theta=1e7, eps=1e-6, mask=248077).
class Qwen4DFlash {
public:
  Qwen4DFlash(vk::Gpu &gpu,
              uint32_t targetVocab,
              const std::filesystem::path &draftDir,
              const std::filesystem::path &spv,
              uint64_t targetHeadCore, uint64_t targetHeadSuh, uint64_t targetHeadSvh,
              uint32_t targetHeadBits, uint32_t targetHeadN,
              std::function<void(uint32_t, float *)> embedFn);
  ~Qwen4DFlash();

  void reset();
  const vk::Buffer &kv_buf() const { return kv_; }
  vk::Buffer &kv_buf_mut() { return kv_; }
  const std::vector<uint32_t> &tap_layers() const { return tapLayers_; }
  uint32_t max_draft() const { return blockSize_ > 1u ? (blockSize_ - 1u) : 0u; }

  void append_taps(uint64_t tapsAddr, uint32_t srcStrideRows, uint32_t srcRowOff,
                   uint32_t nRows, uint32_t pos0);
  std::vector<uint32_t> draft_block(uint32_t anchorTok, uint32_t pos, uint32_t K);

private:
  struct Exl3Mat {
    uint64_t core = 0, suh = 0, svh = 0;
    uint32_t n = 0, k = 0, bits = 0;
  };
  void quant_only(const Exl3Mat &m, uint64_t inAddr, uint32_t T, uint64_t recAddr,
                  bool swiglu = false, uint32_t inStride = 0, bool inFp16 = false);
  void gem_only(const Exl3Mat &m, uint64_t recAddr, uint32_t T, uint64_t outAddr,
                uint32_t outStride, uint32_t outColOff = 0, bool outFp16 = false);
  void prepare_append_taps(uint32_t nRows);
  void record_append_taps(uint64_t tapsAddr, uint32_t srcStrideRows, uint32_t srcRowOff,
                          uint32_t ch, uint32_t pos0);

  vk::Gpu &gpu_;
  uint32_t targetVocab_ = 0;
  uint64_t targetHeadCore_ = 0, targetHeadSuh_ = 0, targetHeadSvh_ = 0;
  uint32_t targetHeadBits_ = 6, targetHeadN_ = 0;
  std::function<void(uint32_t, float *)> embedFn_;

  uint32_t layers_ = 5u;
  uint32_t H_ = 2048u;
  uint32_t F_ = 6144u;
  uint32_t heads_ = 16u;
  uint32_t kvHeads_ = 2u;
  uint32_t hd_ = 128u;
  uint32_t Q_ = 2048u;
  uint32_t KV_ = 256u;
  uint32_t swaW_ = 2048u;
  uint32_t blockSize_ = 8u;
  uint32_t maskTok_ = 248077u;
  float eps_ = 1e-6f;
  float ropeTheta_ = 10000000.0f;
  std::vector<uint32_t> tapLayers_;

  std::map<std::string, vk::Pipeline> pipe_;
  std::vector<vk::Buffer> arenas_;
  std::map<std::string, uint64_t> addr_;
  std::map<std::string, Exl3Mat> exl3_;
  vk::Buffer kv_;
  vk::Buffer scratch_;
  vk::Buffer io_;
  std::map<std::string, uint64_t> off_;

  // Zero-GTT mmap'd CandidateSelector BF16 codebooks
  int mmapFd_ = -1;
  void *mmapBase_ = nullptr;
  std::size_t mmapSize_ = 0;
  const uint16_t *selPred_ = nullptr;
  const uint16_t *selSucc_ = nullptr;
  uint32_t selRank_ = 0;
  bool maskRowsReady_ = false;
};

} // namespace eng
