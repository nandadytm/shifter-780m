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

// Synthetic 4-layer NemoChonk EXL3 directory matching abliter8-ai tensor names & dtypes:
//   layer 0: GDP + Dense FFN
//   layer 1: GDP + None FFN (mixer only)
//   layer 2: DSA + MoE (mixed bpw experts: e0=2b, e1=2.5b, e2=3b, e3=2b)
//   layer 3: GDP + MoE (mixed bpw experts: e0=3b, e1=2b, e2=2.5b, e3=2b)
static void write_synthetic_nemochonk_dir(const fs::path &dir) {
  fs::remove_all(dir);
  fs::create_directories(dir);

  const uint32_t H = 256, D_INT = 256, V = 128, L = 4;
  const uint32_t GDP_H = 4, GDP_P = 3, GDP_DK = 32, GDP_DV = 16, CONV_K = 4;
  const uint32_t DQ = GDP_H * GDP_DK;          // 128
  const uint32_t DK = GDP_H * GDP_P * GDP_DK;  // 384
  const uint32_t DV = GDP_H * GDP_P * GDP_DV;  // 192
  const uint32_t DO = GDP_H * GDP_DV;          // 64
  const uint32_t DTOT = DQ + DK + DV;          // 704

  const uint32_t DSA_QH = 4, DSA_KVH = 1, DSA_HD = 64, DSA_IDX_H = 2, DSA_IDX_D = 32;
  const uint32_t E_NUM = 4, E_TOPK = 2, E_LAT = 128, E_FF = 256;

  json cfg = {
      {"model_type", "nemochonk"},
      {"architectures", {"NemoChonkForConditionalGeneration"}},
      {"dtype", "bfloat16"},
      {"tie_word_embeddings", false},
      {"text_config",
       {{"model_type", "nemochonk_text"},
        {"hidden_size", H},
        {"intermediate_size", D_INT},
        {"num_hidden_layers", L},
        {"num_attention_heads", DSA_QH},
        {"num_key_value_heads", DSA_KVH},
        {"head_dim", DSA_HD},
        {"vocab_size", V},
        {"rms_norm_eps", 1e-5},
        {"wide_residual_num_streams", 3},
        {"wide_residual_max_forget", 0.1},
        {"squared_relu_tanh_clamp_scale", 16.0},
        {"gdp_n_qk_heads", GDP_H},
        {"gdp_n_v_heads", GDP_H},
        {"gdp_qk_head_dim", GDP_DK},
        {"gdp_v_head_dim", GDP_DV},
        {"gdp_num_householder", GDP_P},
        {"gdp_conv_kernel_size", CONV_K},
        {"dsa_n_heads", DSA_IDX_H},
        {"dsa_head_dim", DSA_IDX_D},
        {"dsa_topk", 2048},
        {"dsa_norm_eps", 1e-6},
        {"moe_num_experts", E_NUM},
        {"moe_num_experts_per_tok", E_TOPK},
        {"moe_expert_hidden_dim", E_FF},
        {"moe_expert_latent_dim", E_LAT},
        {"moe_routed_scale", 3.16},
        {"moe_router_bias_space", "score"},
        {"hybrid_layer_pattern", "M-M*EM"}}},
  };
  std::ofstream(dir / "config.json") << cfg.dump(2);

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

  auto add_bf16_vec = [&](const std::string &name, const std::vector<uint64_t> &shape, float val) {
    uint64_t n = 1;
    for (auto d : shape) n *= d;
    std::vector<uint8_t> b(n * 2);
    uint16_t bv = f32_to_bf16(val);
    for (uint64_t i = 0; i < n; ++i) std::memcpy(b.data() + i * 2, &bv, 2);
    add_tensor(name, "BF16", shape, b);
  };

  auto add_f16_mat = [&](const std::string &name, const std::vector<uint64_t> &shape, float val) {
    uint64_t n = 1;
    for (auto d : shape) n *= d;
    std::vector<uint8_t> b(n * 2);
    uint16_t hv = f32_to_f16(val);
    for (uint64_t i = 0; i < n; ++i) std::memcpy(b.data() + i * 2, &hv, 2);
    add_tensor(name, "F16", shape, b);
  };

  auto add_exl3 = [&](const std::string &prefix, uint64_t N, uint64_t K, uint32_t bitsCode) {
    // bitsCode: 2->32, 25->40, 3->48, 4->64, 5->80, 6->96
    uint64_t w = (bitsCode == 25u) ? 40u : ((bitsCode == 35u) ? 56u : (16u * bitsCode));
    uint64_t trElems = (K / 16u) * (N / 16u) * w;
    // Use I16 (exact dtype used in abliter8-ai EXL3 shards!)
    add_tensor(prefix + ".trellis", "I16", {K / 16u, N / 16u, w}, std::vector<uint8_t>(trElems * 2, 0));
    add_tensor(prefix + ".suh", "F16", {K}, std::vector<uint8_t>(K * 2, 0));
    add_tensor(prefix + ".svh", "F16", {N}, std::vector<uint8_t>(N * 2, 0));
    uint8_t m1[4] = {0x2D, 0xD1, 0xDC, 0x83};
    add_tensor(prefix + ".mul1", "I32", {}, std::vector<uint8_t>(m1, m1 + 4));
  };

  // Embeddings: token 5 filled with 2.25f in BF16 (file-backed pread test!)
  {
    std::vector<uint8_t> emb(size_t(V) * H * 2, 0);
    uint16_t val = f32_to_bf16(2.25f);
    for (uint32_t c = 0; c < H; ++c) std::memcpy(emb.data() + (size_t(5) * H + c) * 2, &val, 2);
    add_tensor("model.language_model.embed_tokens.weight", "BF16", {V, H}, emb);
  }

  // Vision & projector tensors that MUST be skipped cleanly
  add_bf16_vec("model.vision_tower.ln_pre.weight", {64}, 1.0f);
  add_bf16_vec("model.multi_modal_projector.pre_mm_projector_norm.weight", {64}, 1.0f);

  // Top-level readout & lm_head (6-bit EXL3)
  add_bf16_vec("model.language_model.wide_residual_readout.read_logit", {3}, 0.5f);
  add_bf16_vec("model.language_model.norm.weight", {H}, 1.0f);
  add_exl3("lm_head", V, H, 6u);

  const uint32_t mixBits[2][4] = {{2u, 25u, 3u, 2u}, {3u, 2u, 25u, 2u}};

  for (uint32_t li = 0; li < L; ++li) {
    const std::string p = "model.language_model.layers." + std::to_string(li) + ".";
    add_bf16_vec(p + "attention_connection.reader.read_logit", {3}, 0.1f);
    add_bf16_vec(p + "attention_connection.writer.write_logit", {3}, 0.2f);
    add_bf16_vec(p + "attention_connection.writer.retention_logit", {3}, 0.3f);
    add_bf16_vec(p + "attention_norm.weight", {H}, 1.0f);

    if (li == 2u) {
      // DSA sparse MQA
      add_exl3(p + "mixer.q_proj", DSA_QH * DSA_HD, H, 6u);
      add_exl3(p + "mixer.k_proj", DSA_KVH * DSA_HD, H, 6u);
      add_exl3(p + "mixer.v_proj", DSA_KVH * DSA_HD, H, 6u);
      add_exl3(p + "mixer.o_proj", H, DSA_QH * DSA_HD, 6u);
      add_f16_mat(p + "mixer.indexer_q_input_norm.weight", {H}, 1.0f);
      add_f16_mat(p + "mixer.indexer_q_input_norm.bias", {H}, 0.0f);
      add_f16_mat(p + "mixer.indexer_wq_b.weight", {DSA_IDX_H * DSA_IDX_D, H}, 0.01f);
      add_f16_mat(p + "mixer.indexer_wk.weight", {DSA_IDX_D, H}, 0.01f);
      add_f16_mat(p + "mixer.indexer_k_norm.weight", {DSA_IDX_D}, 1.0f);
      add_f16_mat(p + "mixer.indexer_k_norm.bias", {DSA_IDX_D}, 0.0f);
      add_f16_mat(p + "mixer.indexer_weights_proj.weight", {DSA_IDX_H, H}, 0.01f);
    } else {
      // GDP linear attention (fused conv1d.weight!)
      add_exl3(p + "mixer.q_proj", DQ, H, 5u);
      add_exl3(p + "mixer.k_proj", DK, H, 4u);
      add_exl3(p + "mixer.v_proj", DV, H, 4u);
      add_exl3(p + "mixer.o_gate_proj", DO, H, 5u);
      add_exl3(p + "mixer.o_proj", H, DO, 5u);
      add_f16_mat(p + "mixer.decay_proj.weight", {GDP_H, H}, 0.0f);
      add_f16_mat(p + "mixer.beta_proj.weight", {GDP_H * GDP_P, H}, 0.0f);
      add_f16_mat(p + "mixer.conv1d.weight", {DTOT, 1, CONV_K}, 0.25f);
      add_f16_mat(p + "mixer.A_log", {GDP_H}, 0.0f);
      add_f16_mat(p + "mixer.dt_bias", {GDP_H}, 0.0f);
      add_bf16_vec(p + "mixer.o_norm.weight", {DO}, 1.0f);
    }

    if (li == 1u) continue; // mixer-only layer

    add_bf16_vec(p + "ffn_connection.reader.read_logit", {3}, 0.1f);
    add_bf16_vec(p + "ffn_connection.writer.write_logit", {3}, 0.2f);
    add_bf16_vec(p + "ffn_connection.writer.retention_logit", {3}, 0.3f);
    add_bf16_vec(p + "ffn_norm.weight", {H}, 1.0f);

    if (li == 0u) {
      add_exl3(p + "ffn.w1", D_INT, H, 4u);
      add_exl3(p + "ffn.w2", H, D_INT, 5u);
    } else {
      // Latent Shortcut MoE
      add_bf16_vec(p + "ffn.shortcut_moe_reader.read_logit", {3}, 0.4f);
      add_bf16_vec(p + "ffn.shortcut_moe_pre_norm.weight", {H}, 1.0f);
      add_f16_mat(p + "ffn.gate.weight", {E_NUM, H}, 0.01f);
      add_f16_mat(p + "ffn.router_biases", {E_NUM}, 0.0f);
      add_exl3(p + "ffn.routed_expert_down_proj", E_LAT, H, 6u);
      add_bf16_vec(p + "ffn.routed_expert_norm.weight", {E_LAT}, 1.0f);
      add_exl3(p + "ffn.routed_expert_up_proj", H, E_LAT, 6u);
      add_exl3(p + "ffn.shared_w1", E_FF, H, 4u);
      add_exl3(p + "ffn.shared_w2", H, E_FF, 5u);
      uint32_t mRow = (li == 2u) ? 0u : 1u;
      for (uint32_t e = 0; e < E_NUM; ++e) {
        const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
        add_exl3(ep + "w1", E_FF, E_LAT, mixBits[mRow][e]);
        add_exl3(ep + "w2", E_LAT, E_FF, mixBits[mRow][e]);
      }
    }
  }

  std::string hdrStr = header.dump();
  uint64_t hdrLen = hdrStr.size();
  std::ofstream sf(dir / "model.safetensors", std::ios::binary);
  sf.write(reinterpret_cast<const char *>(&hdrLen), 8);
  sf.write(hdrStr.data(), hdrStr.size());
  sf.write(reinterpret_cast<const char *>(blob.data()), blob.size());
  sf.close();

  json indexJson = {{"metadata", {{"total_size", blob.size()}}}, {"weight_map", weightMap}};
  std::ofstream(dir / "model.safetensors.index.json") << indexJson.dump(2);
}

int main() {
  const fs::path tmp = "/tmp/test_nemochonk_exl3_dir";
  write_synthetic_nemochonk_dir(tmp);

  sq::Checkpoint ck(tmp);
  const auto &c = ck.config();

  // Config & topology invariants
  assert(c.modelType == "nemochonk_text");
  assert(c.hidden == 256u && c.layers == 4u && c.vocab == 128u);
  assert(c.wideStreams == 3u && std::fabs(c.wideMaxForget - 0.1f) < 1e-6f);
  assert(std::fabs(c.relu2Clamp - 16.0f) < 1e-6f);
  assert(c.gdpHeads == 4u && c.gdpQkDim == 32u && c.gdpVDim == 16u && c.gdpHouseholder == 3u && c.gdpConvKernel == 4u);
  assert(c.dsaHeads == 2u && c.dsaDim == 32u && c.dsaTopK == 2048u);
  assert(c.experts == 4u && c.topK == 2u && c.expertLatent == 128u && c.expertFf == 256u);
  assert(std::fabs(c.routeScale - 3.16f) < 1e-5f);
  assert(c.routerBiasSpace == "score");

  assert(c.isGdp.size() == 4u && c.isDsa.size() == 4u && c.isMoe.size() == 4u && c.isDenseFfn.size() == 4u);
  assert(c.isGdp[0] && !c.isDsa[0] && c.isDenseFfn[0] && !c.isMoe[0]);
  assert(c.isGdp[1] && !c.isDsa[1] && !c.isDenseFfn[1] && !c.isMoe[1]);
  assert(!c.isGdp[2] && c.isDsa[2] && !c.isDenseFfn[2] && c.isMoe[2]);
  assert(c.isGdp[3] && !c.isDsa[3] && !c.isDenseFfn[3] && c.isMoe[3]);

  // Vision & projector skipped
  assert(!ck.has_tensor("model.vision_tower.ln_pre.weight"));
  assert(!ck.has_tensor("model.multi_modal_projector.pre_mm_projector_norm.weight"));

  // File-backed embed_tokens pread row lookup
  std::vector<float> embRow(256u, 0.0f);
  assert(ck.embed_exl3(5u, embRow.data()));
  for (float v : embRow) assert(std::fabs(v - 2.25f) < 1e-4f);
  assert(ck.embed_exl3(0u, embRow.data()));
  for (float v : embRow) assert(v == 0.0f);

  // Fused conv1d tensor registered with exact byte size (704 * 4 * 2 B)
  assert(ck.has_tensor("text.layers.0.mixer_conv1d"));
  assert(ck.tensor_size("text.layers.0.mixer_conv1d") == 704u * 4u * 2u);

  // lm_head EXL3 6-bit
  assert(ck.weight("text.output_head").codec == sq::Codec::EXL3);
  assert(ck.weight("text.output_head").exl3Bits == 6u);

  // Mixed-bpw routed expert descriptor table
  const auto &e2 = ck.nemochonk_experts(2u);
  assert(e2.size() == 4u);
  assert(e2[0].w1Bits == 2u && e2[0].w2Bits == 2u);
  assert(e2[1].w1Bits == 25u && e2[1].w2Bits == 25u);
  assert(e2[2].w1Bits == 3u && e2[2].w2Bits == 3u);
  assert(e2[3].w1Bits == 2u && e2[3].w2Bits == 2u);

  const auto &e3 = ck.nemochonk_experts(3u);
  assert(e3.size() == 4u);
  assert(e3[0].w1Bits == 3u && e3[1].w1Bits == 2u && e3[2].w1Bits == 25u && e3[3].w1Bits == 2u);

  fs::remove_all(tmp);
  std::puts("nemochonk_exl3_loader_test: ALL PASS");
  return 0;
}
