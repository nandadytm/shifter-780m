// Prompt-lookup (n-gram) drafting: a token history mirroring the engine's KV positions, with a
// hash index from each n-gram to the position where it last ended.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace eng {

class PromptLookup {
public:
  PromptLookup() = default;
  PromptLookup(uint32_t maxN, uint32_t minN) : maxN_(maxN), minN_(minN < 1 ? 1 : minN) {
    if (maxN_ < minN_)
      maxN_ = minN_;
    if (maxN_ > kMaxN)
      maxN_ = kMaxN;
    if (minN_ > maxN_)
      minN_ = maxN_;
    if (const char *e = std::getenv("ENGINE_PROMPT_LOOKUP_COOLDOWN"); e && *e)
      cooldownLen_ = uint32_t(std::max(0, std::atoi(e)));
    if (const char *v = std::getenv("ENGINE_PROMPT_LOOKUP_VOTE"); v && *v)
      vote_ = std::atoi(v) != 0;
  }
  bool enabled() const { return maxN_ > 0; }
  size_t size() const { return h_.size(); }
  uint32_t cooldown() const { return cooldown_; }
  bool voting() const { return vote_; }

  void append(uint32_t t) {
    h_.push_back(t);
    trim();
  }
  void append(const std::vector<uint32_t> &ids) {
    h_.insert(h_.end(), ids.begin(), ids.end());
    trim();
  }
  void clear() {
    h_.clear();
    idx_.clear();
    indexed_ = 0;
    cooldown_ = 0;
  }
  void assign(const std::vector<uint32_t> &h) {
    clear();
    h_ = h;
    trim();
  }
  void resize(size_t n) {
    if (n < h_.size()) {
      h_.resize(n);
      indexed_ = std::min(indexed_, h_.size());
      idx_.clear();
    }
  }
  const std::vector<uint32_t> &history() const { return h_; }

  // Feedback after a speculative round: an all-reject round starts a short cooldown so prose
  // does not keep paying for wider verify passes.
  void feedback(uint32_t accepted) {
    if (accepted == 0 && cooldownLen_ > 0)
      cooldown_ = cooldownLen_;
  }

  // Tokens that followed an earlier occurrence of the history's last n-1 tokens plus `next`
  // (longest n first), at most `maxOut`, read through `next` as the virtual token after the
  // history. Empty when nothing matches. Only occurrences ending in the existing history are
  // considered (the query's own virtual continuation is not proposed). With voting enabled, the
  // majority continuation among matches of the winning n-gram is used, ties going to the most
  // recent match.
  std::vector<uint32_t> propose(uint32_t next, uint32_t maxOut) {
    std::vector<uint32_t> out;
    if (!enabled() || maxOut == 0 || h_.empty())
      return out;
    if (cooldown_ > 0) {
      --cooldown_;
      return out;
    }
    sync();
    const size_t L = h_.size();
    for (uint32_t n = maxN_; n >= minN_; --n) {
      if (n > L + 1)
        continue;
      uint32_t q[kMaxN];
      for (uint32_t k = 0; k + 1 < n; ++k)
        q[k] = h_[L - (n - 1) + k];
      q[n - 1] = next;
      if (!vote_) {
        auto it = idx_.find(hash(q, n, n));
        if (it == idx_.end())
          continue;
        const size_t j = it->second;   // index of the n-gram's last token, j < L
        if (!matches(j, q, n))
          continue;
        for (size_t p = j + 1; p <= L && out.size() < maxOut; ++p)
          out.push_back(p < L ? h_[p] : next);
        return out;
      }
      // Majority continuation over matches ending in existing history (j <= L-2).
      if (L < size_t(n) + 1)
        continue;
      struct Vote { uint32_t tok; uint32_t count; size_t lastNext; };
      std::vector<Vote> tally;
      tally.reserve(16);
      const size_t lo = L > kWindow ? L - kWindow : 0;
      size_t best = SIZE_MAX;
      for (size_t j = L - 1; j-- > lo + n - 1;) {
        // j in [lo+n-1, L-2]: q's n-gram ends at j, continuation is h[j+1] < L.
        if (!matches(j, q, n))
          continue;
        const uint32_t candTok = h_[j + 1];
        size_t slot = tally.size();
        for (size_t t = 0; t < tally.size(); ++t)
          if (tally[t].tok == candTok) { slot = t; break; }
        if (slot == tally.size()) {
          if (tally.size() == 64) continue;
          tally.push_back({candTok, 0, j + 1});
        }
        ++tally[slot].count;
        tally[slot].lastNext = j + 1;
        if (best == SIZE_MAX || tally[slot].count > tally[best].count ||
            (tally[slot].count == tally[best].count &&
             tally[slot].lastNext > tally[best].lastNext))
          best = slot;
      }
      if (best != SIZE_MAX) {
        const size_t nextPos = tally[best].lastNext;
        for (size_t p = nextPos; p <= L && out.size() < maxOut; ++p)
          out.push_back(p < L ? h_[p] : next);
        return out;
      }
    }
    return out;
  }

private:
  static constexpr uint32_t kMaxN = 16;
  static constexpr size_t kWindow = 32768;
  bool matches(size_t j, const uint32_t *q, uint32_t n) const {
    if (j + 1 < n)
      return false;
    for (uint32_t k = n; k-- > 0;)
      if (h_[j + 1 - n + k] != q[k])
        return false;
    return true;
  }
  void trim() {
    if (h_.size() > 2 * kWindow) {
      const size_t drop = h_.size() - kWindow;
      h_.erase(h_.begin(), h_.begin() + std::ptrdiff_t(drop));
      indexed_ = indexed_ > drop ? indexed_ - drop : 0;
      idx_.clear();
    }
  }
  static uint64_t hash(const uint32_t *t, uint32_t n, uint32_t salt) {
    uint64_t x = 0xcbf29ce484222325ull ^ salt;
    for (uint32_t k = 0; k < n; ++k)
      x = (x ^ t[k]) * 0x100000001b3ull;
    return x ^ (x >> 29);
  }
  // Index the n-grams ending at each history position not yet indexed.
  void sync() {
    for (; indexed_ < h_.size(); ++indexed_) {
      for (uint32_t n = minN_; n <= maxN_; ++n)
        if (indexed_ + 1 >= n)
          idx_[hash(&h_[indexed_ + 1 - n], n, n)] = uint32_t(indexed_);
    }
  }

  uint32_t maxN_ = 0, minN_ = 2;
  uint32_t cooldownLen_ = 3;
  uint32_t cooldown_ = 0;
  bool vote_ = false;
  std::vector<uint32_t> h_;
  std::unordered_map<uint64_t, uint32_t> idx_;
  size_t indexed_ = 0;
};

} // namespace eng
