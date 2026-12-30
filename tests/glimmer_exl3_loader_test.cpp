#include "../src/checkpoint.hpp"
#include <nlohmann/json.hpp>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

static uint16_t f32_to_bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static void write_synthetic_glimmer_dir(const fs::path &dir) {
  fs::remove_all(dir);
  fs::create_directories(dir);

  const uint32_t H = 256, F = 512, Q = 256, KV = 128, V = 256, L = 4;

  // 1. config.json mirroring Honkware/Muse-Glimmer-1.5-30B-exl3-2.5bpw
  json cfg = {
      {"model_type", "muse_glimmer"},
      {"dtype", "bfloat16"},
      {"quantization_config",
       {{"quant_method", "exl3"}, {"version", "1.7.5"}, {"bits", 2.5}, {"head_bits", 6}, {"codebook", "mul1"}}},
      {"text_config",
       {{"model_type", "muse_glimmer_text"},
        {"hidden_size", H},
        {"intermediate_size", F},
        {"num_hidden_layers", L},
        {"num_attention_heads", 4},
        {"num_key_value_heads", 2},
        {"head_dim", 64},
        {"vocab_size", V},
        {"sliding_window", 2048},
        {"rms_norm_eps", 1e-5},
        {"post_norm_eps", 1e-8},
        {"output_multiplier", 1.0 / std::sqrt(26.0)},
        {"final_logit_softcapping", 20.0},
        {"qk_scale_factor", 3.87},
        {"tie_word_embeddings", false},
        {"layer_types", {"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"}},
        {"layer_rope_theta", {500000.0, 500000.0, 500000.0, 0}}}},
  };
  std::ofstream(dir / "config.json") << cfg.dump(2);

  // 2. Build a single valid safetensors shard
  std::vector<uint8_t> blob;
  json header = json::object();
  json weightMap = json::object();

  auto add_tensor = [&](const std::string &name, const std::string &dtype,
                        const std::vector<uint64_t> &shape, const std::vector<uint8_t> &bytes) {
    uint64_t off0 = blob.size();
    blob.insert(blob.end(), bytes.begin(), bytes.end());
    uint64_t off1 = blob.size();
    header[name] = {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {off0, off1}}};
    weightMap[name] = "model.safetensors";
  };

  auto add_bf16_vec = [&](const std::string &name, uint64_t n, float val) {
    std::vector<uint8_t> b(n * 2);
    uint16_t bv = f32_to_bf16(val);
    for (uint64_t i = 0; i < n; ++i) std::memcpy(b.data() + i * 2, &bv, 2);
    add_tensor(name, "BF16", {n}, b);
  };

  auto add_exl3 = [&](const std::string &prefix, uint64_t N, uint64_t K, uint32_t bits) {
    // EXL3 trellis shape [K/16, N/16, 16*bits] stored as U16
    uint64_t trElems = (K / 16) * (N / 16) * (16 * bits);
    add_tensor(prefix + ".trellis", "U16", {K / 16, N / 16, 16 * bits}, std::vector<uint8_t>(trElems * 2, 0));
    add_tensor(prefix + ".suh", "F16", {K}, std::vector<uint8_t>(K * 2, 0));
    add_tensor(prefix + ".svh", "F16", {N}, std::vector<uint8_t>(N * 2, 0));
    add_tensor(prefix + ".mul1", "U8", {1}, std::vector<uint8_t>(1, 1));
  };

  // Embeddings: token 7 filled with 1.5f in BF16
  std::vector<uint8_t> emb(size_t(V) * H * 2, 0);
  uint16_t v15 = f32_to_bf16(1.5f);
  for (uint32_t c = 0; c < H; ++c) std::memcpy(emb.data() + (size_t(7) * H + c) * 2, &v15, 2);
  add_tensor("model.language_model.embed_tokens.weight", "BF16", {V, H}, emb);
  add_bf16_vec("model.language_model.norm.weight", H, 1.0f);
  add_exl3("lm_head", V, H, 6);

  // Dummy vision tensor that must be skipped cleanly
  add_exl3("model.vision_tower.layers.0.attn.q_proj", 128, 128, 6);

  for (uint32_t i = 0; i < L; ++i) {
    std::string p = "model.language_model.layers." + std::to_string(i) + ".";
    add_bf16_vec(p + "input_layernorm.weight", H, 0.25f);
    add_bf16_vec(p + "post_attention_layernorm.weight", H, 0.25f);
    add_bf16_vec(p + "pre_feedforward_layernorm.weight", H, 0.25f);
    add_bf16_vec(p + "post_feedforward_layernorm.weight", H, 0.25f);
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
  fs::path dir = "/tmp/glimmer_exl3_tdd_synth";
  write_synthetic_glimmer_dir(dir);

  sq::Checkpoint ck(dir);
  const sq::Config &k = ck.config();
  assert(k.modelType == "muse_glimmer_text");
  assert(k.hidden == 256);
  assert(k.layers == 4);
  assert(k.heads == 4);
  assert(k.kvHeads == 2);
  assert(k.headDim == 64);
  assert(k.sharedFf == 512);
  assert(k.vocab == 256);
  assert(k.swaWindow == 2048);
  assert(std::fabs(k.eps - 1e-5f) < 1e-9f);
  assert(std::fabs(k.postNormEps - 1e-8f) < 1e-12f);
  assert(std::fabs(k.logitSoftcap - 20.0f) < 1e-5f);
  assert(std::fabs(k.qkScaleFactor - 3.87f) < 1e-4f);
  assert(std::fabs(k.outputMultiplier - float(1.0 / std::sqrt(26.0))) < 1e-5f);
  assert(k.fullAttention.size() == 4 && !k.fullAttention[0] && k.fullAttention[3]);
  assert(k.isSwa.size() == 4 && k.isSwa[0] && !k.isSwa[3]);
  assert(k.layerRopeTheta.size() == 4 && k.layerRopeTheta[0] == 500000.0f && k.layerRopeTheta[3] == 0.0f);

  // Check EXL3 weights (including 2-bit and 6-bit!)
  const sq::Weight &lm = ck.weight("text.output_head");
  assert(lm.codec == sq::Codec::EXL3 && lm.exl3Bits == 6 && lm.n == 256 && lm.k == 256);
  const sq::Weight &o0 = ck.weight("text.layers.0.attn_o");
  assert(o0.codec == sq::Codec::EXL3 && o0.exl3Bits == 2);
  const sq::Weight &g0 = ck.weight("text.layers.0.attn_gate");
  assert(g0.codec == sq::Codec::EXL3 && g0.exl3Bits == 2);
  const sq::Weight &down3 = ck.weight("text.layers.3.mlp_down");
  assert(down3.codec == sq::Codec::EXL3 && down3.exl3Bits == 3 && down3.n == 256 && down3.k == 512);

  // Check embedding lookup
  std::vector<float> emb(256, 0.0f);
  assert(ck.embed_exl3(7, emb.data()));
  assert(std::fabs(emb[0] - 1.5f) < 1e-3f && std::fabs(emb[255] - 1.5f) < 1e-3f);

  // Check norms present
  auto ln0 = ck.bf16_vector(ck.param_tensor("text/layers/0/input_layernorm"));
  assert(ln0.size() == 256 && std::fabs(ln0[0] - 0.25f) < 1e-3f);

  // Verify vision tensors were skipped cleanly (not registered in weights_)
  bool visionMissing = false;
  try {
    (void)ck.weight("model.vision_tower.layers.0.attn.q_proj");
  } catch (const sq::Error &) {
    visionMissing = true;
  }
  assert(visionMissing);

  // Verify final_norm present
  auto fn = ck.bf16_vector(ck.param_tensor("text/final_norm"));
  assert(fn.size() == 256 && std::fabs(fn[0] - 1.0f) < 1e-3f);

  // Verify non-mul1 codebook is rejected
  {
    fs::path badDir = "/tmp/glimmer_exl3_tdd_badcb";
    write_synthetic_glimmer_dir(badDir);
    json badCfg = json::parse(std::ifstream(badDir / "config.json"));
    badCfg["quantization_config"]["codebook"] = "mcg";
    std::ofstream(badDir / "config.json") << badCfg.dump(2);
    bool rejected = false;
    try {
      sq::Checkpoint badCk(badDir);
    } catch (const sq::Error &) {
      rejected = true;
    }
    fs::remove_all(badDir);
    assert(rejected);
  }

  fs::remove_all(dir);
  std::printf("PASS glimmer_exl3_loader_test\n");
  return 0;
}