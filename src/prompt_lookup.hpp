// Prompt-lookup drafting with CompactSam (O(1)-amortized suffix automaton, inspired by Strata)
// + optional miss cooldown (ENGINE_PROMPT_LOOKUP_COOLDOWN, default 3)
// + optional majority voting (ENGINE_PROMPT_LOOKUP_VOTE=1).
// Supports wide suffix proposals (W=24..31) for Glimmer's gemm32_pp verify path!
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <vector>

namespace eng {

class PromptLookup {
public:
  PromptLookup() = default;
  explicit PromptLookup(uint32_t maxN, uint32_t minN = 2)
      : maxN_(std::min(maxN, kMaxN)), minN_(std::max(1u, std::min(minN, maxN_))) {
    if (const char *cd = std::getenv("ENGINE_PROMPT_LOOKUP_COOLDOWN"); cd && *cd) {
      int v = std::atoi(cd);
      cooldownLen_ = v > 0 ? uint32_t(v) : 0u;
    }
    if (const char *vt = std::getenv("ENGINE_PROMPT_LOOKUP_VOTE"); vt && *vt) {
      vote_ = std::atoi(vt) > 0;
    }
    samReset();
  }

  bool enabled() const { return maxN_ > 0; }
  size_t size() const { return h_.size(); }
  uint32_t cooldown_len() const { return cooldownLen_; }
  uint32_t cooldown() const { return cooldown_; }
  bool voting() const { return vote_; }

  void append(uint32_t t) {
    h_.push_back(t);
    samExtend(t, uint32_t(h_.size() - 1));
    trim();
  }
  void append(const std::vector<uint32_t> &ids) {
    for (uint32_t t : ids) {
      h_.push_back(t);
      samExtend(t, uint32_t(h_.size() - 1));
    }
    trim();
  }
  void clear() {
    h_.clear();
    idx_.clear();
    indexed_ = 0;
    cooldown_ = 0;
    samReset();
  }
  void assign(const std::vector<uint32_t> &h) {
    clear();
    h_ = h;
    trim();
    for (size_t i = 0; i < h_.size(); ++i) samExtend(h_[i], uint32_t(i));
  }
  void resize(size_t n) {
    if (n < h_.size()) {
      h_.resize(n);
      indexed_ = std::min(indexed_, h_.size());
      idx_.clear();
      samReset();
      for (size_t i = 0; i < h_.size(); ++i) samExtend(h_[i], uint32_t(i));
    }
  }
  const std::vector<uint32_t> &history() const { return h_; }

  void feedback(uint32_t accepted) {
    if (accepted == 0 && cooldownLen_ > 0)
      cooldown_ = cooldownLen_;
  }

  std::vector<uint32_t> propose(uint32_t next, uint32_t maxOut) {
    std::vector<uint32_t> out;
    if (!enabled() || maxOut == 0 || h_.empty())
      return out;
    if (cooldown_ > 0) {
      --cooldown_;
      return out;
    }
    const size_t L = h_.size();
    if (!vote_) {
      // O(1)-amortized CompactSam query: walk suffix links from last_ to find state with edge `next`
      // that has an earlier occurrence ending strictly before L-1 (so continuation h_[j+1] exists).
      int32_t cur = last_;
      int32_t bestMatchLen = 0;
      uint32_t bestEnd = kNoPos;
      while (cur >= 0) {
        int32_t stLen = states_[size_t(cur)].len;
        if (stLen + 1 < int32_t(minN_)) break;
        int32_t nxt = findEdge(cur, next);
        if (nxt >= 0) {
          const SamState &ns = states_[size_t(nxt)];
          // Prefer most recent occurrence ending strictly before L-1 (i.e. j + 1 < L).
          uint32_t j = kNoPos;
          if (ns.last_end != kNoPos && ns.last_end + 1u < L) j = ns.last_end;
          else if (ns.prev_end != kNoPos && ns.prev_end + 1u < L) j = ns.prev_end;
          else if (ns.first_end != kNoPos && ns.first_end + 1u < L) j = ns.first_end;
          if (j != kNoPos) {
            bestMatchLen = std::min<int32_t>(stLen + 1, int32_t(maxN_));
            bestEnd = j;
            break;
          }
        }
        cur = states_[size_t(cur)].link;
      }
      if (bestEnd != kNoPos && bestMatchLen >= int32_t(minN_)) {
        for (size_t p = size_t(bestEnd) + 1u; p < L && out.size() < maxOut; ++p)
          out.push_back(h_[p]);
        return out;
      }
      return out;
    }

    // Majority voting path (unchanged semantics)
    sync();
    for (uint32_t n = maxN_; n >= minN_; --n) {
      if (n > L + 1 || L < size_t(n) + 1) continue;
      uint32_t q[kMaxN];
      for (uint32_t k = 0; k + 1 < n; ++k) q[k] = h_[L - (n - 1) + k];
      q[n - 1] = next;
      struct Vote { uint32_t tok; uint32_t count; size_t lastNext; };
      std::vector<Vote> tally;
      tally.reserve(16);
      const size_t lo = L > kWindow ? L - kWindow : 0;
      size_t best = SIZE_MAX;
      for (size_t j = L - 1; j-- > lo + n - 1;) {
        if (!matches(j, q, n)) continue;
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
            (tally[slot].count == tally[best].count && tally[slot].lastNext > tally[best].lastNext))
          best = slot;
      }
      if (best != SIZE_MAX) {
        for (size_t p = tally[best].lastNext; p < L && out.size() < maxOut; ++p)
          out.push_back(h_[p]);
        return out;
      }
    }
    return out;
  }

private:
  static constexpr uint32_t kMaxN = 16;
  static constexpr size_t kWindow = 32768;
  static constexpr uint32_t kNoPos = std::numeric_limits<uint32_t>::max();

  struct SamState {
    int32_t link = -1;
    int32_t len = 0;
    uint32_t edge0_tok = kNoPos;
    int32_t edge0_next = -1;
    int32_t head_edge = -1;
    uint32_t last_end = kNoPos;
    uint32_t prev_end = kNoPos;
    uint32_t first_end = kNoPos;
  };
  struct SamEdge {
    uint32_t tok = 0;
    int32_t next = -1;
    int32_t prev_from_state = -1;
  };

  void samReset() {
    states_.clear();
    states_.push_back(SamState{});
    edges_.clear();
    last_ = 0;
  }
  int32_t findEdge(int32_t s, uint32_t tok) const {
    const SamState &st = states_[size_t(s)];
    if (st.edge0_next >= 0 && st.edge0_tok == tok) return st.edge0_next;
    int32_t e = st.head_edge;
    while (e >= 0) {
      if (edges_[size_t(e)].tok == tok) return edges_[size_t(e)].next;
      e = edges_[size_t(e)].prev_from_state;
    }
    return -1;
  }
  void setEdge(int32_t s, uint32_t tok, int32_t next) {
    SamState &st = states_[size_t(s)];
    if (st.edge0_next < 0) { st.edge0_tok = tok; st.edge0_next = next; return; }
    if (st.edge0_tok == tok) { st.edge0_next = next; return; }
    int32_t e = st.head_edge;
    while (e >= 0) {
      if (edges_[size_t(e)].tok == tok) { edges_[size_t(e)].next = next; return; }
      e = edges_[size_t(e)].prev_from_state;
    }
    edges_.push_back({tok, next, st.head_edge});
    st.head_edge = int32_t(edges_.size() - 1);
  }
  static void mergePos(SamState &st, uint32_t pos) {
    if (st.first_end == kNoPos || pos < st.first_end) st.first_end = pos;
    if (st.last_end == kNoPos || pos > st.last_end) {
      st.prev_end = st.last_end;
      st.last_end = pos;
    } else if (pos != st.last_end && (st.prev_end == kNoPos || pos > st.prev_end)) {
      st.prev_end = pos;
    }
  }
  void samExtend(uint32_t tok, uint32_t pos) {
    int32_t cur = int32_t(states_.size());
    states_.push_back(SamState{});
    states_[size_t(cur)].len = states_[size_t(last_)].len + 1;
    mergePos(states_[size_t(cur)], pos);

    int32_t p = last_;
    while (p >= 0 && findEdge(p, tok) < 0) {
      setEdge(p, tok, cur);
      p = states_[size_t(p)].link;
    }
    if (p < 0) {
      states_[size_t(cur)].link = 0;
    } else {
      int32_t q = findEdge(p, tok);
      if (states_[size_t(p)].len + 1 == states_[size_t(q)].len) {
        states_[size_t(cur)].link = q;
      } else {
        int32_t clone = int32_t(states_.size());
        SamState cl;
        cl.link = states_[size_t(q)].link;
        cl.len = states_[size_t(p)].len + 1;
        cl.edge0_tok = states_[size_t(q)].edge0_tok;
        cl.edge0_next = states_[size_t(q)].edge0_next;
        cl.last_end = states_[size_t(q)].last_end;
        cl.prev_end = states_[size_t(q)].prev_end;
        cl.first_end = states_[size_t(q)].first_end;
        // Copy outgoing edge list so later setEdge mutations on q or clone never alias.
        int32_t qe = states_[size_t(q)].head_edge;
        while (qe >= 0) {
          uint32_t etok = edges_[size_t(qe)].tok;
          int32_t enext = edges_[size_t(qe)].next;
          qe = edges_[size_t(qe)].prev_from_state;
          edges_.push_back({etok, enext, cl.head_edge});
          cl.head_edge = int32_t(edges_.size() - 1);
        }
        states_.push_back(cl);
        while (p >= 0 && findEdge(p, tok) == q) {
          setEdge(p, tok, clone);
          p = states_[size_t(p)].link;
        }
        states_[size_t(q)].link = clone;
        states_[size_t(cur)].link = clone;
      }
    }
    // Propagate occurrence position along suffix links (bounded hops for O(1) amortized)
    int32_t u = states_[size_t(cur)].link;
    for (int hop = 0; u > 0 && hop < 48; ++hop) {
      uint32_t prevLast = states_[size_t(u)].last_end;
      mergePos(states_[size_t(u)], pos);
      if (prevLast == pos) break;
      u = states_[size_t(u)].link;
    }
    last_ = cur;
  }

  bool matches(size_t j, const uint32_t *q, uint32_t n) const {
    if (j + 1 < n) return false;
    for (uint32_t k = n; k-- > 0;)
      if (h_[j + 1 - n + k] != q[k]) return false;
    return true;
  }
  void trim() {
    if (h_.size() > 2 * kWindow) {
      const size_t drop = h_.size() - kWindow;
      h_.erase(h_.begin(), h_.begin() + std::ptrdiff_t(drop));
      indexed_ = indexed_ > drop ? indexed_ - drop : 0;
      idx_.clear();
      samReset();
      for (size_t i = 0; i < h_.size(); ++i) samExtend(h_[i], uint32_t(i));
    }
  }
  static uint64_t hash(const uint32_t *t, uint32_t n, uint32_t salt) {
    uint64_t x = 0xcbf29ce484222325ull ^ salt;
    for (uint32_t k = 0; k < n; ++k) x = (x ^ t[k]) * 0x100000001b3ull;
    return x ^ (x >> 29);
  }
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
  std::vector<SamState> states_;
  std::vector<SamEdge> edges_;
  int32_t last_ = 0;
};

} // namespace eng
