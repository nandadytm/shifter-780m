// Stdio worker for serve.py: one JSON request per input line, JSON replies.
//   {"op":"info"}                         -> {"vocab":..,"capacity":..,"pos":..,"spec_k":..}
//   {"op":"reset"}
//   {"op":"snapshot","slot":0,"kv":false} / {"op":"restore","slot":0} -> {"ok":bool,"pos":..}
//   {"op":"save_snapshot","slot":0,"path":"..."} / {"op":"load_snapshot","slot":0,"path":"..."} -> {"ok":bool}
//   {"op":"feed","ids":[...]}             -> {"pos":..}  (consumes the tokens)
//   {"op":"begin","stop":[ids],"temperature":..,"top_k":..,"top_p":..,
//    "min_p":..,"presence_penalty":..,"repetition_penalty":..,"seed":..}  -> sampling for a request
//   {"op":"next"[,"force_token":id]}  -> {"tok":id,"consumed":bool,"pos":..}
//   {"op":"next_spec","max":N} -> {"toks":[...],"consumed":[...],"pos":..,"drafted":..,"accepted":..}
//   {"op":"token_table","bytes_b64":[...],"special":[ids]} -> {"ok":true,"size":N}  (caps.tool_grammar)
//   begin may carry "grammar":{"trigger":id,"think_open":id|null,"think_close":id|null,"in_think":bool,
//    "tools":[{"name":..,"params":[..]|null,"required":[..]}]}: tool calls are then constrained to the
//    chat template's Qwen XML form (tool_grammar.hpp) in every sampled, drafted and verified token.
#include "serve.hpp"

#include "prompt_lookup.hpp"
#include "sampler.hpp"
#include "tool_grammar.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace eng {

using json = nlohmann::json;

static std::vector<uint8_t> decode_b64(const std::string &in) {
  static const int8_t T[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  std::vector<uint8_t> out;
  out.reserve((in.size() / 4) * 3);
  uint32_t val = 0;
  int bits = -8;
  for (unsigned char c : in) {
    int d = T[c];
    if (d < 0) continue;
    val = (val << 6) | uint32_t(d);
    bits += 6;
    if (bits >= 0) {
      out.push_back(uint8_t((val >> bits) & 0xFFu));
      bits -= 8;
    }
  }
  return out;
}

// The `grammar` of a begin request (see the protocol above).
static GrammarSpec parse_grammar(const json &gj) {
  auto token = [&](const char *key) -> std::optional<uint32_t> {
    if (!gj.contains(key) || gj[key].is_null())
      return std::nullopt;
    return gj[key].get<uint32_t>();
  };
  GrammarSpec spec;
  spec.trigger = gj.at("trigger").get<uint32_t>();
  spec.thinkOpen = token("think_open");
  spec.thinkClose = token("think_close");
  spec.inThink = gj.value("in_think", false);
  for (const auto &tj : gj.at("tools")) {
    ToolSpec t;
    t.name = tj.at("name").get<std::string>();
    if (!tj.contains("params") || tj["params"].is_null()) {
      t.anyParams = true;
    } else {
      t.params = tj["params"].get<std::vector<std::string>>();
      const auto req = tj.value("required", std::vector<std::string>{});
      for (const auto &name : t.params)
        t.required.push_back(std::find(req.begin(), req.end(), name) != req.end());
    }
    spec.tools.push_back(std::move(t));
  }
  return spec;
}

static void reply(const json &j) {
  std::string s = j.dump();
  std::fwrite(s.data(), 1, s.size(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

int serve_stdio(Model &m) {
  std::string line;
  std::mt19937_64 rng(0x5eed);
  SampleParams sp;
  std::unordered_set<uint32_t> stop, seen;
  std::optional<uint32_t> pendingTok;
  TokenBytes tokenBytes;
  // Prompt-lookup drafting (ENGINE_PROMPT_LOOKUP = max n-gram length). `hist` mirrors the KV
  // positions; it is only trusted while its size equals m.position(). A wrong history costs
  // acceptance, never correctness: drafts are verified.
  PromptLookup hist;
  std::unordered_map<uint32_t, std::vector<uint32_t>> histSlots;
  if (const char *e = std::getenv("ENGINE_PROMPT_LOOKUP"); e && std::atoi(e) > 0) {
    const char *mn = std::getenv("ENGINE_PROMPT_LOOKUP_MIN");
    hist = PromptLookup(uint32_t(std::atoi(e)), mn && std::atoi(mn) > 0 ? uint32_t(std::atoi(mn)) : 2u);
  }
  const bool lookupOn = hist.enabled();
  std::optional<ToolGrammar> grammar;   // the request's tool-call grammar (begin), if any
  ToolGrammar::State gst;               // its state after the committed tokens
  // The grammar's mask for the next token after state `st`; null when it allows everything.
  auto allowAt = [&](const ToolGrammar::State &st) -> std::optional<Allow> {
    if (!grammar || !ToolGrammar::active(st))
      return std::nullopt;
    auto mask = grammar->mask(st);
    const bool narrow = mask.narrow();
    return Allow{std::move(mask), narrow};
  };
  auto ptr = [](const std::optional<Allow> &a) -> const Allow * { return a ? &*a : nullptr; };
  // The state after `tok` (a committed token: sampled under the mask, or forced).
  auto after = [&](ToolGrammar::State st, uint32_t tok) {
    if (grammar)
      grammar->force(st, tok);
    return st;
  };
  struct SlotSamp {
    std::mt19937_64 rng{0x5eed};
    SampleParams sp;
    std::unordered_set<uint32_t> seen;
  };
  std::vector<SlotSamp> slotSamps(std::max<uint32_t>(1u, m.num_slots()));
  for (uint32_t si = 0; si < slotSamps.size(); ++si) slotSamps[si].rng.seed(0x5eed + si * 1009u);
  // Per-slot prompt-lookup histories mirror each slot's KV positions (slot_feed/step/spec).
  std::vector<PromptLookup> slotHists(std::max<uint32_t>(1u, m.num_slots()), hist);
  reply({{"ready", true}, {"vocab", m.config().vocab}, {"capacity", m.capacity()},
         {"num_slots", m.num_slots()}, {"kv_pages_total", m.kv_pages_total()},
         {"kv_pages_free", m.kv_pages_free()},
         {"mtp", m.mtp_enabled()}, {"spec_k", m.spec_k()}, {"vision", m.vision_enabled()},
         {"kv_row_bytes", m.kv_row_bytes()}, {"kv_pos_bytes", m.kv_bytes_per_position()},
         {"prompt_lookup", lookupOn},
         {"caps", {{"force_token", true}, {"tool_grammar", true}, {"multi_slot", m.num_slots() > 1}, {"prompt_lookup", lookupOn}}}});
  while (std::getline(std::cin, line)) {
    if (line.empty())
      continue;
    try {
      json r = json::parse(line);
      std::string op = r.value("op", "");
      if (op == "info") {
        reply({{"vocab", m.config().vocab}, {"capacity", m.capacity()},
               {"num_slots", m.num_slots()}, {"kv_pages_total", m.kv_pages_total()},
               {"kv_pages_free", m.kv_pages_free()},
               {"pos", m.position()}, {"mtp", m.mtp_enabled()}, {"spec_k", m.spec_k()},
               {"vision", m.vision_enabled()}, {"prompt_lookup", lookupOn},
               {"caps", {{"force_token", true}, {"tool_grammar", true}, {"multi_slot", m.num_slots() > 1}, {"prompt_lookup", lookupOn}}}});
      } else if (op == "slot_status") {
        json arr = json::array();
        for (uint32_t si = 0; si < m.num_slots(); ++si)
          arr.push_back({{"slot", si}, {"pos", m.slot_pos(si)}, {"pages", m.slot_pages_used(si)}});
        reply({{"ok", true}, {"slots", arr}, {"pages_total", m.kv_pages_total()},
               {"pages_free", m.kv_pages_free()}});
      } else if (op == "slot_reset") {
        uint32_t sl = r.value("slot", 0u);
        m.multi_slot_reset(sl);
        if (sl < slotSamps.size()) slotSamps[sl].seen.clear();
        if (sl < slotHists.size()) slotHists[sl].clear();
        reply({{"ok", true}, {"slot", sl}, {"pos", m.slot_pos(sl)},
               {"pages_total", m.kv_pages_total()}, {"pages_free", m.kv_pages_free()}});
      } else if (op == "slot_trim") {
        uint32_t sl = r.value("slot", 0u);
        uint32_t np = r.value("pos", 0u);
        m.multi_slot_trim(sl, np);
        if (lookupOn && sl < slotHists.size()) slotHists[sl].resize(np);
        reply({{"ok", true}, {"slot", sl}, {"pos", m.slot_pos(sl)},
               {"pages_total", m.kv_pages_total()}, {"pages_free", m.kv_pages_free()}});
      } else if (op == "slot_begin") {
        uint32_t sl = r.value("slot", 0u);
        if (sl >= slotSamps.size()) throw std::runtime_error("invalid slot");
        auto &ss = slotSamps[sl];
        ss.sp = SampleParams{};
        ss.sp.temperature = r.value("temperature", 0.0f);
        ss.sp.topK = r.value("top_k", 0u);
        ss.sp.topP = r.value("top_p", 1.0f);
        ss.sp.minP = r.value("min_p", 0.0f);
        ss.sp.presence = r.value("presence_penalty", 0.0f);
        ss.sp.repetition = r.value("repetition_penalty", 1.0f);
        if (!(ss.sp.repetition > 0.0f)) throw std::runtime_error("repetition_penalty must be > 0");
        if (r.contains("seed") && !r["seed"].is_null()) ss.rng.seed(r["seed"].get<uint64_t>());
        ss.seen.clear();
        reply({{"ok", true}, {"slot", sl}});
      } else if (op == "slot_feed") {
        uint32_t sl = r.value("slot", 0u);
        auto ids = r["ids"].get<std::vector<uint32_t>>();
        auto t0 = std::chrono::steady_clock::now();
        m.multi_slot_prefill(sl, ids);
        if (lookupOn && sl < slotHists.size()) slotHists[sl].append(ids);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        reply({{"ok", true}, {"slot", sl}, {"pos", m.slot_pos(sl)},
               {"pages", m.slot_pages_used(sl)}, {"pages_free", m.kv_pages_free()},
               {"prefill_ms", ms}});
      } else if (op == "slot_step") {
        const auto &jreqs = r.at("reqs");
        std::vector<Model::MultiSlotReq> reqs;
        reqs.reserve(jreqs.size());
        for (const auto &jr : jreqs) {
          Model::MultiSlotReq rq;
          rq.slot = jr.value("slot", 0u);
          rq.pos0 = jr.contains("pos") ? jr["pos"].get<uint32_t>() : m.slot_pos(rq.slot);
          rq.tokens = jr.at("tokens").get<std::vector<uint32_t>>();
          rq.wantLogits = jr.value("want_logits", true);
          reqs.push_back(std::move(rq));
        }
        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::vector<float>> outLg;
        m.multi_slot_step(reqs, outLg);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        json res = json::array();
        for (size_t i = 0; i < reqs.size(); ++i) {
          uint32_t sl = reqs[i].slot;
          json item = {{"slot", sl}, {"pos", m.slot_pos(sl)}, {"pages", m.slot_pages_used(sl)}};
          if (reqs[i].wantLogits && !outLg[i].empty()) {
            auto &ss = slotSamps[sl];
            uint32_t tok = sample(outLg[i], ss.sp, ss.rng, ss.seen, nullptr);
            ss.seen.insert(tok);
            item["tok"] = tok;
          }
          if (lookupOn && sl < slotHists.size())
            for (uint32_t t : reqs[i].tokens) slotHists[sl].append(t);
          res.push_back(std::move(item));
        }
        reply({{"ok", true}, {"results", res}, {"ms", ms},
               {"pages_free", m.kv_pages_free()}});
      } else if (op == "slot_step_spec") {
        // Multi-slot speculative step: draft per slot, verify ALL in one T<=8 pass, commit per slot.
        const auto &jreqs = r.at("reqs");
        auto t0 = std::chrono::steady_clock::now();
        struct SpecSlot {
          uint32_t slot = 0;
          uint32_t anchor = 0;
          uint32_t maxDraft = 0;
          bool mtpHasFirst = false;
          bool lookedUp = false;
          std::vector<uint32_t> batch;
          uint32_t tokOff = 0;
        };
        std::vector<SpecSlot> specs;
        specs.reserve(jreqs.size());
        uint32_t totalTok = 0;
        const uint32_t budgetPerSlot = std::max<uint32_t>(1u, Model::MaxVerify / std::max<size_t>(1u, jreqs.size()));
        const uint32_t kCap = (budgetPerSlot > 1u) ? (budgetPerSlot - 1u) : 0u;
        for (const auto &jr : jreqs) {
          SpecSlot sc;
          sc.slot = jr.value("slot", 0u);
          sc.anchor = jr.at("tok").get<uint32_t>();
          uint32_t reqK = jr.value("max", m.spec_k());
          sc.maxDraft = std::min(reqK, std::min(m.spec_k(), kCap));
          sc.batch.push_back(sc.anchor);
          const uint32_t pos = m.slot_pos(sc.slot);
          if (lookupOn && sc.slot < slotHists.size() && pos > 0 && kCap > 0 &&
              slotHists[sc.slot].size() == pos) {
            uint32_t lookK = std::min<uint32_t>(kCap, std::max<uint32_t>(1u, reqK));
            auto props = slotHists[sc.slot].propose(sc.anchor, lookK);
            for (uint32_t dt : props) sc.batch.push_back(dt);
            sc.lookedUp = sc.batch.size() > 1u;
          }
          if (!sc.lookedUp && m.mtp_enabled() && sc.maxDraft > 0 && pos > 0) {
            auto d = m.multi_slot_draft(sc.slot, sc.anchor, sc.maxDraft, &sc.mtpHasFirst);
            for (uint32_t dt : d) sc.batch.push_back(dt);
          }
          sc.tokOff = totalTok;
          totalTok += uint32_t(sc.batch.size());
          specs.push_back(std::move(sc));
        }
        std::vector<Model::MultiSlotReq> vreqs;
        vreqs.reserve(specs.size());
        for (const auto &sc : specs) {
          vreqs.push_back({sc.slot, m.slot_pos(sc.slot), sc.batch, true});
        }
        json res = json::array();
        if (totalTok == specs.size()) {
          // No drafts on any slot: keep the batched single-token decode fast path.
          for (size_t si = 0; si < specs.size(); ++si) {
            const auto &ss = slotSamps[specs[si].slot];
            if (ss.sp.temperature <= 0.0f && ss.sp.presence == 0.0f && ss.sp.repetition == 1.0f)
              vreqs[si].argmaxOnly = true;
          }
          std::vector<std::vector<float>> outLg;
          std::vector<uint32_t> outArg;
          m.multi_slot_step(vreqs, outLg, &outArg);
          for (size_t si = 0; si < specs.size(); ++si) {
            const auto &sc = specs[si];
            auto &ss = slotSamps[sc.slot];
            uint32_t tok = (si < outArg.size() && outArg[si] != UINT32_MAX)
                               ? outArg[si]
                               : sample(outLg[si], ss.sp, ss.rng, ss.seen, nullptr);
            ss.seen.insert(tok);
            if (lookupOn && sc.slot < slotHists.size()) slotHists[sc.slot].append(sc.batch[0]);
            res.push_back({{"slot", sc.slot}, {"toks", json::array({tok})},
                           {"pos", m.slot_pos(sc.slot)}, {"drafted", 0}, {"accepted", 0},
                           {"lookup", 0}});
          }
        } else if (totalTok == 1) {
          // Single slot with no drafts (e.g. pos == 0)
          std::vector<std::vector<float>> outLg;
          m.multi_slot_step(vreqs, outLg);
          const auto &sc = specs[0];
          auto &ss = slotSamps[sc.slot];
          uint32_t tok = sample(outLg[0], ss.sp, ss.rng, ss.seen, nullptr);
          ss.seen.insert(tok);
          if (lookupOn && sc.slot < slotHists.size()) slotHists[sc.slot].append(sc.batch[0]);
          res.push_back({{"slot", sc.slot}, {"toks", json::array({tok})},
                         {"pos", m.slot_pos(sc.slot)}, {"drafted", 0}, {"accepted", 0}});
        } else {
          std::vector<std::vector<std::vector<float>>> allLg;
          m.multi_slot_verify_forward(vreqs, allLg);
          for (size_t si = 0; si < specs.size(); ++si) {
            const auto &sc = specs[si];
            auto &ss = slotSamps[sc.slot];
            const auto &lgs = allLg[si];
            uint32_t drafted = uint32_t(sc.batch.size() - 1u);
            uint32_t accepted = 0;
            uint32_t keep = 1;
            std::vector<uint32_t> emitted;
            if (ss.sp.temperature <= 0.0f) {
              // Fast exact greedy verification
              for (uint32_t d = 0; d < drafted; ++d) {
                uint32_t target = sample(lgs[d], ss.sp, ss.rng, ss.seen, nullptr);
                ss.seen.insert(target);
                emitted.push_back(target);
                if (target == sc.batch[d + 1]) {
                  ++accepted;
                  ++keep;
                } else {
                  break;
                }
              }
              if (keep == sc.batch.size()) {
                uint32_t bonus = sample(lgs[drafted], ss.sp, ss.rng, ss.seen, nullptr);
                ss.seen.insert(bonus);
                emitted.push_back(bonus);
              }
            } else {
              // Exact greedy-draft lossless rejection sampling vs target dist (q is point-mass at draft tok!)
              std::vector<uint32_t> emptyMap;
              for (uint32_t d = 0; d < drafted; ++d) {
                SparseDist pDist = sample_dist(lgs[d], emptyMap, ss.sp, ss.seen, nullptr);
                SparseDist qDist;
                qDist.items.push_back({sc.batch[d + 1], 1.0});
                uint32_t corr = 0;
                bool ok = verify_sample(sc.batch[d + 1], qDist, pDist, ss.rng, corr);
                uint32_t tok = ok ? sc.batch[d + 1] : corr;
                ss.seen.insert(tok);
                emitted.push_back(tok);
                if (ok) {
                  ++accepted;
                  ++keep;
                } else {
                  break;
                }
              }
              if (keep == sc.batch.size()) {
                uint32_t bonus = sample(lgs[drafted], ss.sp, ss.rng, ss.seen, nullptr);
                ss.seen.insert(bonus);
                emitted.push_back(bonus);
              }
            }
            m.multi_slot_verify_commit(sc.slot, sc.tokOff, sc.batch, keep, sc.mtpHasFirst);
            if (lookupOn && sc.slot < slotHists.size()) {
              for (uint32_t k = 0; k < keep; ++k) slotHists[sc.slot].append(sc.batch[k]);
              if (sc.lookedUp) slotHists[sc.slot].feedback(accepted);
            }
            res.push_back({{"slot", sc.slot}, {"toks", emitted},
                           {"pos", m.slot_pos(sc.slot)},
                           {"drafted", drafted}, {"accepted", accepted},
                           {"lookup", sc.lookedUp ? 1 : 0}});
          }
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        reply({{"ok", true}, {"results", res}, {"ms", ms},
               {"pages_free", m.kv_pages_free()}});
      } else if (op == "reset") {
        m.reset();
        pendingTok.reset();
        hist.clear();
        reply({{"pos", m.position()}});
      } else if (op == "snapshot") {
        bool kv = r.value("kv", false);
        m.snapshot(r.value("slot", 0u), kv);
        if (lookupOn) {
          if (hist.size() == m.position())
            histSlots[r.value("slot", 0u)] = hist.history();
          else
            histSlots.erase(r.value("slot", 0u));
        }
        reply({{"ok", true}, {"pos", m.position()}, {"kv", kv}});
      } else if (op == "restore") {
        bool ok = m.restore(r.value("slot", 0u));
        pendingTok.reset();
        if (lookupOn && ok) {
          auto it = histSlots.find(r.value("slot", 0u));
          if (it != histSlots.end() && it->second.size() == m.position())
            hist.assign(it->second);
          else
            hist.clear();
        }
        reply({{"ok", ok}, {"pos", m.position()}});
      } else if (op == "save_snapshot") {
        bool ok = m.save_snapshot(r.value("slot", 0u), r.at("path").get<std::string>());
        reply({{"ok", ok}});
      } else if (op == "load_snapshot") {
        bool ok = m.load_snapshot(r.value("slot", 0u), r.at("path").get<std::string>());
        histSlots.erase(r.value("slot", 0u));
        reply({{"ok", ok}});
      } else if (op == "free_snapshot") {
        m.free_snapshot(r.value("slot", 0u));
        histSlots.erase(r.value("slot", 0u));
        reply({{"ok", true}});
      } else if (op == "trim_kv") {
        uint32_t left = m.trim_kv(r.value("keep", 0u));
        reply({{"ok", true}, {"committed", left}, {"allocated_bytes", m.gpu_allocated()}});
      } else if (op == "mem_info") {
        const auto &gi = m.gpu_info();
        reply({{"allocated_bytes", m.gpu_allocated()},
               {"device_local_bytes", gi.deviceLocalBytes},
               {"device_local_budget", gi.deviceLocalBudget},
               {"host_bytes", gi.hostBytes},
               {"host_budget", gi.hostBudget},
               {"pos", m.position()}});
      } else if (op == "feed") {
        auto ids = r["ids"].get<std::vector<uint32_t>>();
        if (m.position() + ids.size() > m.capacity())
          throw std::runtime_error("context capacity exceeded");
        pendingTok.reset();
        auto t0 = std::chrono::steady_clock::now();
        auto lastEmit = t0;
        struct ProgressGuard {
          Model &m;
          ~ProgressGuard() { m.set_progress_cb({}); }
        } pg{m};
        m.set_progress_cb([&](uint32_t done, uint32_t total) {
          auto now = std::chrono::steady_clock::now();
          if (std::chrono::duration<double>(now - lastEmit).count() >= 0.5) {
            double elapsed = std::chrono::duration<double>(now - t0).count();
            reply({{"progress", true}, {"done", done}, {"total", total}, {"seconds", elapsed}});
            lastEmit = now;
          }
        });
        if (r.contains("images") && r["images"].is_array() && !r["images"].empty()) {
          if (!m.vision_enabled() || !m.vision())
            throw std::runtime_error("feed with images requires --mmproj");
          std::vector<ImageSpan> spans;
          const uint32_t factor = m.vision()->patch_size() * m.vision()->spatial_merge();
          for (const auto &im : r["images"]) {
            ImageSpan spn;
            spn.tokenOffset = im.at("offset").get<uint32_t>();
            uint32_t w = im.at("width").get<uint32_t>();
            uint32_t h = im.at("height").get<uint32_t>();
            std::vector<uint8_t> rgb = decode_b64(im.at("rgb_b64").get<std::string>());
            if (rgb.size() != size_t(w) * h * 3u)
              throw std::runtime_error("image rgb_b64 byte length mismatch");
            spn.nx = w / factor;
            spn.ny = h / factor;
            m.vision()->encode_rgb_u8(rgb.data(), w, h, spn.emb);
            spans.push_back(std::move(spn));
          }
          m.prefill_multimodal(ids, spans);
        } else {
          m.prefill(ids);
        }
        if (lookupOn)
          for (uint32_t t : ids)
            hist.append(t);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (auto tm = m.last_timing(); !tm.empty()) {
          std::fprintf(stderr, "feed %zu tokens @%u: %.1f ms wall\n", ids.size(),
                       m.position() - uint32_t(ids.size()), s * 1e3);
          for (auto &[k, v] : tm)
            std::fprintf(stderr, "   %-12s %8.2f ms\n", k.c_str(), v);
        }
        reply({{"pos", m.position()}, {"seconds", s}});
      } else if (op == "begin") {
        sp = SampleParams{};
        sp.temperature = r.value("temperature", 0.0f);
        sp.topK = r.value("top_k", 0u);
        sp.topP = r.value("top_p", 1.0f);
        sp.minP = r.value("min_p", 0.0f);
        sp.presence = r.value("presence_penalty", 0.0f);
        sp.repetition = r.value("repetition_penalty", 1.0f);
        if (!(sp.repetition > 0.0f))
          throw std::runtime_error("repetition_penalty must be > 0");
        if (r.contains("seed") && !r["seed"].is_null())
          rng.seed(r["seed"].get<uint64_t>());
        stop.clear();
        if (r.contains("stop"))
          for (auto &t : r["stop"])
            stop.insert(t.get<uint32_t>());
        seen.clear();
        pendingTok.reset();
        grammar.reset();
        if (r.contains("grammar") && !r["grammar"].is_null()) {
          grammar.emplace(tokenBytes, parse_grammar(r["grammar"]));
          gst = grammar->start();
        }
        reply({{"ok", true}});
      } else if (op == "token_table") {
        // A table this worker cannot take leaves the previous one in place; the server then goes on
        // without the tool-call grammar (the reply's "token table:" marks it as a request error).
        std::vector<std::string> bytes;
        std::vector<bool> special;
        try {
          auto b64 = r.at("bytes_b64").get<std::vector<std::string>>();
          if (b64.size() != m.config().vocab)
            throw std::runtime_error("size " + std::to_string(b64.size()) + " is not the vocabulary size " +
                                     std::to_string(m.config().vocab));
          bytes.reserve(b64.size());
          for (const auto &e : b64) {
            auto raw = decode_b64(e);
            bytes.emplace_back(raw.begin(), raw.end());
          }
          special.assign(bytes.size(), false);
          for (const auto &t : r.at("special")) {
            const auto id = t.get<uint32_t>();
            if (id >= special.size())
              throw std::runtime_error("special id " + std::to_string(id) + " out of range");
            special[id] = true;
          }
        } catch (const std::exception &e) {
          throw std::runtime_error(std::string("token table: ") + e.what());
        }
        grammar.reset();
        tokenBytes.set(std::move(bytes), std::move(special));
        reply({{"ok", true}, {"size", tokenBytes.size()}});
      } else if (op == "next") {
        const auto &logits = m.current_logits();
        if (logits.empty())
          throw std::runtime_error("next before any feed");
        // Optional forced token, fully validated before any state changes.
        std::optional<uint32_t> forced;
        if (r.contains("force_token")) {
          const auto &ft = r["force_token"];
          if (!ft.is_number_integer())
            throw std::runtime_error("force_token must be an integer");
          if (pendingTok)
            throw std::runtime_error("force_token not allowed with pending token");
          const uint64_t vocab = m.config().vocab;
          if (ft.is_number_unsigned()) {
            const uint64_t id = ft.get<uint64_t>();
            if (id >= vocab)
              throw std::runtime_error("force_token out of range");
            forced = uint32_t(id);
          } else {
            const int64_t id = ft.get<int64_t>();
            if (id < 0 || uint64_t(id) >= vocab)
              throw std::runtime_error("force_token out of range");
            forced = uint32_t(id);
          }
        }
        uint32_t tok;
        if (forced) {
          tok = *forced;
        } else if (pendingTok) {
          tok = *pendingTok;
          pendingTok.reset();
        } else {
          auto allow = allowAt(gst);
          tok = sample(logits, sp, rng, seen, ptr(allow));
        }
        seen.insert(tok);
        bool consumed = false;
        if (!stop.count(tok) && m.position() < m.capacity()) {
          m.step(tok);
          consumed = true;
          if (lookupOn)
            hist.append(tok);
          gst = after(gst, tok);
        }
        reply({{"tok", tok}, {"consumed", consumed}, {"pos", m.position()}});
      } else if (op == "next_spec") {
        const auto &logits = m.current_logits();
        if (logits.empty())
          throw std::runtime_error("next_spec before any feed");
        uint32_t maxNew = r.value("max", 16u);
        if (maxNew == 0) {
          reply({{"toks", json::array()}, {"consumed", json::array()},
                 {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}});
          continue;
        }
        uint32_t tok0;
        if (pendingTok) {
          tok0 = *pendingTok;
          pendingTok.reset();
        } else {
          auto allow = allowAt(gst);
          tok0 = sample(logits, sp, rng, seen, ptr(allow));
        }
        seen.insert(tok0);
        // Grammar state along the round: stAfter[i] follows batch[0..i].
        std::vector<ToolGrammar::State> stAfter{after(gst, tok0)};
        if (stop.count(tok0) || m.position() >= m.capacity()) {
          reply({{"toks", {tok0}}, {"consumed", {false}},
                 {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}});
          continue;
        }
        uint32_t remCap = m.capacity() - m.position();
        uint32_t K = 0;
        if (m.spec_k() > 0 && m.position() > 0 && maxNew > 1 && remCap > 1)
          K = std::min({m.spec_k(), m.max_verify() - 1, maxNew - 1, remCap - 1});
        // Lookup drafting needs no MTP head; it only needs a history that mirrors the KV.
        uint32_t lookK = 0;
        if (lookupOn && m.position() > 0 && hist.size() == m.position() && maxNew > 1 && remCap > 1)
          lookK = std::min({m.max_verify() - 1, maxNew - 1, remCap - 1});
        if (K == 0 && lookK == 0) {
          m.step(tok0);
          if (lookupOn)
            hist.append(tok0);
          gst = stAfter[0];
          reply({{"toks", {tok0}}, {"consumed", {true}},
                 {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}});
          continue;
        }

        // Draft up to K tokens with MTP (lossless cumulative-confidence early-exit).
        std::vector<uint32_t> batch{tok0};
        batch.reserve(1 + K);
        std::vector<SparseDist> draftDists;
        draftDists.reserve(K);
        auto draftSeen = seen;
        uint32_t cur = tok0;
        const auto &sl = m.mtp_shortlist();
        const bool useShort = !sl.empty();
        std::span<const uint32_t> idMap = useShort ? std::span<const uint32_t>(sl)
                                                   : std::span<const uint32_t>{};
        const auto specConf = spec_conf_thresholds();
        const bool useConf = specConf[0] > 0.f || specConf[1] > 0.f || specConf[2] > 0.f;
        float cumConf = 1.0f;
        bool lookedUp = false;   // no MTP pass ran, so the commit must write the MTP KV row of tok0 too
        if (lookK > 0) {
          for (uint32_t dtok : hist.propose(tok0, lookK)) {
            ToolGrammar::State next = stAfter.back();
            if (grammar && !grammar->advance(next, dtok))
              break;
            stAfter.push_back(std::move(next));
            SparseDist q;
            q.items.emplace_back(dtok, 1.0);
            draftDists.push_back(std::move(q));
            batch.push_back(dtok);
            draftSeen.insert(dtok);
            if (stop.count(dtok)) break;
          }
          lookedUp = batch.size() > 1;
        }
        const char *envTree = std::getenv("ENGINE_DFLASH_TREE");
        const bool dflashTreeOn = m.dflash_enabled() && (!envTree || envTree[0] != '0');
        if (!lookedUp && K > 0 && dflashTreeOn) {
          uint32_t treeBudget = (sp.temperature > 0.0f) ? 12u : 16u;
          if (const char *etn = std::getenv("ENGINE_DFLASH_TREE_N"); etn && std::atoi(etn) >= 2)
            treeBudget = std::clamp<uint32_t>(uint32_t(std::atoi(etn)), 2u, 32u);
          auto tree = m.glimmer_draft_tree(tok0, K, sp.temperature, treeBudget, &rng);
          if (tree.nNodes < 2u) {
            m.step(tok0);
            if (lookupOn) hist.append(tok0);
            gst = stAfter[0];
            reply({{"toks", {tok0}}, {"consumed", {true}},
                   {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}});
            continue;
          }
          const uint32_t V = m.config().vocab;
          const bool fastGreedy = (sp.temperature <= 0.f && sp.repetition == 1.0f && sp.presence == 0.f && !grammar);
          const float *logitsMap = nullptr;
          const uint32_t *argmaxMap = nullptr;
          uint32_t logitStride = 0;
          m.glimmer_verify_forward_tree_zc(tree, logitsMap, logitStride, argmaxMap, fastGreedy);
          std::vector<float> rowBuf;
          if (!fastGreedy) rowBuf.resize(V);

          std::vector<uint32_t> path{0u};
          std::vector<uint32_t> outToks{tok0};
          std::vector<bool> outConsumed{true};
          ToolGrammar::State gstCur = stAfter[0];
          uint32_t curNode = 0u, accepted = 0u;

          std::uniform_real_distribution<double> u01(0.0, 1.0);
          while (true) {
            uint32_t emit = 0u;
            int acceptedChild = -1;
            ToolGrammar::State acceptedGst = gstCur;

            if (tree.isStochastic && tree.nCand[curNode] > 0u) {
              // Exact lossless Sequoia RRSw (Algorithm 1, NeurIPS 2024)
              std::memcpy(rowBuf.data(), logitsMap + uint64_t(curNode) * logitStride, size_t(V) * sizeof(float));
              auto allowV = allowAt(gstCur);
              SparseDist pDist = sample_dist(rowBuf, {}, sp, seen, ptr(allowV));
              if (pDist.items.empty()) pDist = sample_dist(rowBuf, {}, sp, seen);

              // Collect ordered children of curNode (in the exact order sampled without replacement!)
              int children[16];
              uint32_t nCh = 0u;
              if (outToks.size() < maxNew) {
                for (uint32_t c = curNode + 1u; c < tree.nNodes && nCh < 16u; ++c) {
                  if (tree.parent[c] == int8_t(curNode)) children[nCh++] = int(c);
                }
              }

              uint32_t usedMask = 0u;
              double remQ = 1.0;
              bool rejectedAny = false;
              bool emitted = false;
              for (uint32_t ci = 0u; ci < nCh; ++ci) {
                uint32_t cNode = uint32_t(children[ci]);
                uint32_t cTok = tree.toks[cNode];
                uint32_t slot = tree.childSlot[cNode];
                double q_i = (remQ > 1e-12) ? (double(tree.candQ[curNode][slot]) / remQ) : 0.0;
                double p_i = 0.0;
                for (const auto &kv : pDist.items) {
                  if (kv.first == cTok) { p_i = kv.second; break; }
                }
                double r = u01(rng);
                if (q_i > 0.0 && r * q_i < p_i) {
                  if (stop.count(cTok)) {
                    emit = cTok;
                    emitted = true;
                    acceptedChild = -1;
                    break;
                  }
                  ToolGrammar::State nextGst = gstCur;
                  if (!grammar || grammar->advance(nextGst, cTok)) {
                    emit = cTok;
                    emitted = true;
                    acceptedChild = int(cNode);
                    acceptedGst = std::move(nextGst);
                    break;
                  }
                }
                // Rejected: update exact residual target distribution p_next(x) = max(0, p(x) - q_curr(x)) / R
                rejectedAny = true;
                double invRemQ = (remQ > 1e-12) ? (1.0 / remQ) : 0.0;
                double sumR = 0.0;
                for (auto &kv : pDist.items) {
                  double qk = 0.0;
                  uint32_t tok = kv.first;
                  for (uint32_t k = 0u; k < tree.nCand[curNode]; ++k) {
                    if (!(usedMask & (1u << k)) && tree.candTok[curNode][k] == tok) {
                      qk = double(tree.candQ[curNode][k]) * invRemQ;
                      break;
                    }
                  }
                  kv.second = std::max(0.0, kv.second - qk);
                  sumR += kv.second;
                }
                if (sumR > 1e-12) {
                  double invS = 1.0 / sumR;
                  for (auto &kv : pDist.items) kv.second *= invS;
                } else {
                  // Residual mass is numerically zero; re-draw from unmodified pDist on fallback
                  pDist = sample_dist(rowBuf, {}, sp, seen, ptr(allowV));
                  if (pDist.items.empty()) pDist = sample_dist(rowBuf, {}, sp, seen);
                }
                usedMask |= (1u << slot);
                remQ -= double(tree.candQ[curNode][slot]);
              }
              if (!emitted) {
                emit = draw_dist(pDist, rng);
              }
              (void)rejectedAny;
            } else {
              if (fastGreedy) {
                emit = argmaxMap[curNode];
              } else {
                std::memcpy(rowBuf.data(), logitsMap + uint64_t(curNode) * logitStride, size_t(V) * sizeof(float));
                auto allowV = allowAt(gstCur);
                emit = sample(rowBuf, sp, rng, seen, ptr(allowV));
              }
              if (!stop.count(emit) && outToks.size() < maxNew) {
                for (uint32_t c = curNode + 1u; c < tree.nNodes; ++c) {
                  if (tree.parent[c] == int8_t(curNode) && tree.toks[c] == emit) {
                    ToolGrammar::State nextGst = gstCur;
                    if (!grammar || grammar->advance(nextGst, emit)) {
                      acceptedChild = int(c);
                      acceptedGst = std::move(nextGst);
                    }
                    break;
                  }
                }
              }
            }

            seen.insert(emit);
            if (stop.count(emit)) {
              m.glimmer_verify_commit_tree(path, tree.nNodes, fastGreedy ? nullptr : (logitsMap + uint64_t(curNode) * logitStride));
              outToks.push_back(emit);
              outConsumed.push_back(false);
              break;
            }
            if (acceptedChild >= 0) {
              ++accepted;
              path.push_back(uint32_t(acceptedChild));
              outToks.push_back(emit);
              outConsumed.push_back(true);
              gstCur = std::move(acceptedGst);
              curNode = uint32_t(acceptedChild);
              continue;
            }
            m.glimmer_verify_commit_tree(path, tree.nNodes, fastGreedy ? nullptr : (logitsMap + uint64_t(curNode) * logitStride));
            pendingTok = emit;
            break;
          }
          gst = std::move(gstCur);
          if (lookupOn)
            for (uint32_t i = 0; i < path.size(); ++i)
              hist.append(outToks[i]);
          reply({{"toks", outToks}, {"consumed", outConsumed},
                 {"pos", m.position()}, {"drafted", tree.nNodes - 1u}, {"accepted", accepted},
                 {"lookup", 0}});
          continue;
        }
        if (lookedUp) {
        } else if (K == 0) {
        } else if (m.dspark_enabled() || m.dflash_enabled() || m.qwen4_dflash_enabled()) {
          auto props = m.qwen4_dflash_enabled() ? m.qwen4_draft_block(tok0, K)
                       : (m.dflash_enabled() ? m.glimmer_draft_block(tok0, K)
                                             : m.dspark_draft_block(tok0, K));
          for (uint32_t dtok : props) {
            ToolGrammar::State next = stAfter.back();
            if (grammar && !grammar->advance(next, dtok))
              break;   // a draft the grammar refuses would be rejected anyway: stop drafting here
            stAfter.push_back(std::move(next));
            SparseDist q;
            q.items.emplace_back(dtok, 1.0);
            draftDists.push_back(std::move(q));
            batch.push_back(dtok);
            draftSeen.insert(dtok);
            if (stop.count(dtok)) break;
          }
        } else if (sp.temperature <= 0.f && sp.presence == 0.f && sp.repetition == 1.0f) {
          for (uint32_t d = 0; d < K; ++d) {
            float peak = 1.0f;
            uint32_t dtok = m.mtp_draft_greedy(cur, m.position() - 1 + d, d > 0, useShort,
                                               useConf ? &peak : nullptr);
            if (useConf) {
              cumConf *= peak;
              float dropThr = (d == 0) ? specConf[2] : specConf[1];
              if (dropThr > 0.f && cumConf < dropThr) break;
            }
            ToolGrammar::State next = stAfter.back();
            if (grammar && !grammar->advance(next, dtok))
              break;
            stAfter.push_back(std::move(next));
            SparseDist q;
            q.items.emplace_back(dtok, 1.0);
            draftDists.push_back(std::move(q));
            batch.push_back(dtok);
            draftSeen.insert(dtok);
            cur = dtok;
            if (stop.count(dtok)) break;
            if (useConf && specConf[0] > 0.f && cumConf < specConf[0]) break;
          }
        } else {
          for (uint32_t d = 0; d < K; ++d) {
            auto dl = m.mtp_draft(cur, m.position() - 1 + d, d > 0, useShort);
            if (useConf) {
              cumConf *= draft_confidence(dl);
              float dropThr = (d == 0) ? specConf[2] : specConf[1];
              if (dropThr > 0.f && cumConf < dropThr)
                break;
            }
            auto allowD = allowAt(stAfter.back());
            auto q = sample_dist(dl, idMap, sp, draftSeen, ptr(allowD));
            if (q.items.empty())
              break;   // nothing in the draft shortlist fits the grammar
            uint32_t dtok = draw_dist(q, rng);
            stAfter.push_back(after(stAfter.back(), dtok));
            draftDists.push_back(std::move(q));
            batch.push_back(dtok);
            draftSeen.insert(dtok);
            cur = dtok;
            if (stop.count(dtok))
              break;
            if (useConf && specConf[0] > 0.f && cumConf < specConf[0])
              break;
          }
        }
        const uint32_t drafted = uint32_t(batch.size() - 1);
        if (drafted == 0) {
          m.step(tok0);
          if (lookupOn)
            hist.append(tok0);
          gst = stAfter[0];
          reply({{"toks", {tok0}}, {"consumed", {true}},
                 {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}});
          continue;
        }

        // Verify all tokens in one GPU submission.
        std::vector<std::vector<float>> tlogits;
        m.verify_forward(batch, tlogits);

        std::vector<uint32_t> outToks{tok0};
        std::vector<bool> outConsumed{true};
        uint32_t keep = 1, accepted = 0;
        bool done = false;

        for (uint32_t d = 0; d < drafted; ++d) {
          // The target distribution under the grammar at this point: a refused draft is rejected and the
          // correction is drawn from allowed tokens only, so the round stays lossless w.r.t. the masked model.
          auto allowV = allowAt(stAfter[d]);
          auto p = sample_dist(tlogits[d], {}, sp, seen, ptr(allowV));
          if (p.items.empty())
            p = sample_dist(tlogits[d], {}, sp, seen);
          uint32_t corr = 0;
          bool ok = verify_sample(batch[d + 1], draftDists[d], p, rng, corr);
          uint32_t emit = ok ? batch[d + 1] : corr;
          seen.insert(emit);
          if (stop.count(emit)) {
            m.verify_commit(batch, keep, tlogits[keep - 1], !lookedUp);
            outToks.push_back(emit);
            outConsumed.push_back(false);
            done = true;
            break;
          }
          if (ok) {
            ++accepted;
            ++keep;
            outToks.push_back(emit);
            outConsumed.push_back(true);
          } else {
            m.ple_prefetch_after_commit(batch, keep, emit);
            m.verify_commit(batch, keep, tlogits[keep - 1], !lookedUp);
            pendingTok = emit;
            done = true;
            break;
          }
        }
        if (!done) {
          auto allowB = allowAt(stAfter[keep - 1]);
          uint32_t bonus = sample(tlogits[keep - 1], sp, rng, seen, ptr(allowB)); // before the commit (no rng use there)
          m.ple_prefetch_after_commit(batch, keep, bonus);
          m.verify_commit(batch, keep, tlogits[keep - 1], !lookedUp);
          seen.insert(bonus);
          if (stop.count(bonus) && outToks.size() < maxNew) {
            outToks.push_back(bonus);
            outConsumed.push_back(false);
          } else {
            pendingTok = bonus;
          }
        }
        gst = stAfter[keep - 1];   // the committed tokens: tok0 and the accepted drafts
        if (lookupOn) {
          for (uint32_t i = 0; i < keep; ++i)
            hist.append(batch[i]);
          if (lookedUp) hist.feedback(accepted);
        }
        reply({{"toks", outToks}, {"consumed", outConsumed},
               {"pos", m.position()}, {"drafted", drafted}, {"accepted", accepted},
               {"lookup", lookedUp ? 1 : 0}});
      } else {
        reply({{"error", "unknown op " + op}});
      }
    } catch (const std::exception &e) {
      hist.clear();   // a failed op may have moved the KV position
      reply({{"error", e.what()}});
    }
  }
  return 0;
}

} // namespace eng
