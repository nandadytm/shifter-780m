#include "../src/model.hpp"
#include <nlohmann/json.hpp>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

static uint16_t f32_to_bf16(float x) {
  uint32_t u; std::memcpy(&u, &x, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static uint16_t f32_to_f16(float x) {
  uint32_t u; std::memcpy(&u, &x, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int exp = int((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) return uint16_t(sign);
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

static void write_synth(const fs::path &dir) {
  fs::remove_all(dir);
  fs::create_directories(dir);
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

  const uint32_t H = 256, F = 512, nh = 4, nkv = 2, hd = 128, Q = nh * hd, KV = nkv * hd, V = 320, L = 4;
  json cfg = {
      {"model_type", "muse_glimmer"},
      {"quantization_config", {{"quant_method", "exl3"}, {"codebook", "mul1"}, {"bits", 2.5}, {"head_bits", 6}}},
      {"text_config", {
          {"model_type", "muse_glimmer_text"},
          {"hidden_size", H}, {"intermediate_size", F}, {"num_hidden_layers", L},
          {"num_attention_heads", nh}, {"num_key_value_heads", nkv}, {"head_dim", hd},
          {"vocab_size", V}, {"sliding_window", 16},
          {"rms_norm_eps", 1e-5}, {"post_norm_eps", 1e-8},
          {"output_multiplier", 1.0 / std::sqrt(26.0)}, {"final_logit_softcapping", 20.0},
          {"qk_scale_factor", 3.87}, {"tie_word_embeddings", false},
          {"layer_types", {"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"}},
          {"layer_rope_theta", {500000.0, 500000.0, 500000.0, 0}}
      }}
  };
  std::ofstream(dir / "config.json") << cfg.dump(2);

  std::vector<uint8_t> blob;
  json header = json::object(), weightMap = json::object();
  auto add = [&](const std::string &name, const std::string &dtype,
                 const std::vector<uint64_t> &shape, const std::vector<uint8_t> &bytes) {
    uint64_t o0 = blob.size();
    blob.insert(blob.end(), bytes.begin(), bytes.end());
    header[name] = {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {o0, blob.size()}}};
    weightMap[name] = "model.safetensors";
  };
  auto add_bf16 = [&](const std::string &name, uint64_t n, float val) {
    std::vector<uint8_t> b(n * 2);
    for (uint64_t i = 0; i < n; ++i) {
      uint16_t bv = f32_to_bf16(val + 0.01f * dist(rng));
      std::memcpy(b.data() + i * 2, &bv, 2);
    }
    add(name, "BF16", {n}, b);
  };
  auto add_exl3 = [&](const std::string &prefix, uint64_t N, uint64_t K, uint32_t bits) {
    uint64_t nU32 = (K / 16) * (N / 16) * (bits * 8);
    std::vector<uint8_t> tr(nU32 * 4);
    for (uint64_t i = 0; i < nU32; ++i) { uint32_t r = rng(); std::memcpy(tr.data() + i * 4, &r, 4); }
    std::vector<uint8_t> su(K * 2), sv(N * 2);
    for (uint64_t i = 0; i < K; ++i) { uint16_t h = f32_to_f16((rng() & 1) ? 0.08f : -0.08f); std::memcpy(su.data() + i * 2, &h, 2); }
    for (uint64_t i = 0; i < N; ++i) { uint16_t h = f32_to_f16((rng() & 1) ? 0.08f : -0.08f); std::memcpy(sv.data() + i * 2, &h, 2); }
    add(prefix + ".trellis", "U16", {K / 16, N / 16, 16 * bits}, tr);
    add(prefix + ".suh", "F16", {K}, su);
    add(prefix + ".svh", "F16", {N}, sv);
    add(prefix + ".mul1", "U8", {1}, std::vector<uint8_t>(1, 1));
  };

  std::vector<uint8_t> emb(size_t(V) * H * 2);
  for (size_t i = 0; i < size_t(V) * H; ++i) {
    uint16_t bv = f32_to_bf16(dist(rng));
    std::memcpy(emb.data() + i * 2, &bv, 2);
  }
  add("model.language_model.embed_tokens.weight", "BF16", {V, H}, emb);
  add_bf16("model.language_model.norm.weight", H, 1.0f);
  add_exl3("lm_head", V, H, 6);
  for (uint32_t i = 0; i < L; ++i) {
    std::string p = "model.language_model.layers." + std::to_string(i) + ".";
    add_bf16(p + "input_layernorm.weight", H, 0.0f);
    add_bf16(p + "post_attention_layernorm.weight", H, 0.0f);
    add_bf16(p + "pre_feedforward_layernorm.weight", H, 0.0f);
    add_bf16(p + "post_feedforward_layernorm.weight", H, 0.0f);
    add_exl3(p + "self_attn.q_proj", Q, H, 3);
    add_exl3(p + "self_attn.k_proj", KV, H, 3);
    add_exl3(p + "self_attn.v_proj", KV, H, 3);
    add_exl3(p + "self_attn.o_proj", H, Q, 2);
    add_exl3(p + "self_attn.gate_proj", Q, H, 2);
    add_exl3(p + "mlp.gate_proj", F, H, 2);
    add_exl3(p + "mlp.up_proj", F, H, 2);
    add_exl3(p + "mlp.down_proj", H, F, 3);
  }
  std::string hdrStr = header.dump();
  uint64_t hdrLen = hdrStr.size();
  std::ofstream sf(dir / "model.safetensors", std::ios::binary);
  sf.write(reinterpret_cast<const char *>(&hdrLen), 8);
  sf.write(hdrStr.data(), hdrStr.size());
  sf.write(reinterpret_cast<const char *>(blob.data()), blob.size());
  sf.close();
  json idx = {{"metadata", {{"total_size", blob.size()}}}, {"weight_map", weightMap}};
  std::ofstream(dir / "model.safetensors.index.json") << idx.dump(2);
}

int main() {
  fs::path dir = "/tmp/glimmer_e2e_synth";
  write_synth(dir);

  eng::Options opt;
  opt.capacity = 64;
  eng::Model m(dir, "build/spv", opt);

  std::vector<uint32_t> prompt = {1, 5, 9, 12, 17, 23, 31, 42, 55, 63};

  // Run 1: step-by-step decode
  std::vector<float> logitsStep;
  for (uint32_t tok : prompt) logitsStep = m.step(tok);
  assert(logitsStep.size() == 320);
  for (float v : logitsStep) assert(std::isfinite(v) && std::fabs(v) <= 20.001f);

  // Run 2: reset + chunked prefill (exercises exl3_gemm T=10 >= 8!)
  m.reset();
  m.prefill(prompt);
  const auto &logitsPrefill = m.current_logits();
  assert(logitsPrefill.size() == 320);

  double maxDiff = 0.0;
  for (size_t i = 0; i < 320; ++i) maxDiff = std::max(maxDiff, std::fabs(double(logitsStep[i]) - double(logitsPrefill[i])));
  std::printf("Glimmer E2E step vs prefill (T=10, vocab=320): maxAbsDiff=%.6f (s0=%.4f p0=%.4f)\n",
              maxDiff, logitsStep[0], logitsPrefill[0]);
  std::fflush(stdout); assert(maxDiff < 0.05);

  // Run 3: next token decode after prefill matches next token decode after step
  auto nextAfterPrefill = m.step(77);
  m.reset();
  for (uint32_t tok : prompt) (void)m.step(tok);
  auto nextAfterStep = m.step(77);
  double maxNextDiff = 0.0;
  for (size_t i = 0; i < 320; ++i) maxNextDiff = std::max(maxNextDiff, std::fabs(double(nextAfterStep[i]) - double(nextAfterPrefill[i])));
  std::printf("Glimmer E2E next-token after prefill vs step: maxAbsDiff=%.6f\n", maxNextDiff);
  assert(maxNextDiff < 0.05);

  fs::remove_all(dir);
  std::printf("PASS glimmer_e2e_test\n");
  return 0;
}
