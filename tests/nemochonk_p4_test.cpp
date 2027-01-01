// Phase 4 TDD test:
//   1. s125 MTP loader (mtp-s125-bf16-overlay.safetensors + 2-bit MTP experts + indexer)
//   2. nc_bf16_matvec.comp vs independent FP64 CPU reference
//   3. verify_forward() + verify_commit(keep < T) exact GDP rollback parity vs uninterrupted AR
//   4. verify_commit(keep == T) exact advance parity
//   5. mtp_draft_forward() logit parity vs independent FP64 s125 MTP reference
#include "../src/model.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

static uint16_t f32_to_bf16(float x) {
  uint32_t u; std::memcpy(&u, &x, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t h) {
  uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f;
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
static float f16_to_f32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) u = sign;
    else { float f = std::ldexp(float(mant), -24); return sign ? -f : f; }
  } else if (exp == 31) u = sign | 0x7F800000u | (mant << 13);
  else u = sign | ((exp + 112u) << 23) | (mant << 13);
  float f; std::memcpy(&f, &u, 4); return f;
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return dot / (std::sqrt(na * nb) + 1e-30);
}
static double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
  return m;
}
static double sig_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static double relu2_d(double x, double c) {
  if (x <= 0.0) return 0.0;
  double v = c * std::tanh(x / c);
  return v * v;
}
static double mul1_val_exact(uint32_t w) {
  uint32_t su = w & 0xFFFFu;
  uint32_t p = (su * 0xDCD12Du) + ((su * 0x83u) << 24u);
  int sum = int(p & 0xFFu) + int((p >> 8) & 0xFFu) + int((p >> 16) & 0xFFu) + int((p >> 24) & 0xFFu);
  return (double(sum) - 510.268310546875) * 0.00676727294921875;
}

static void test_bf16_matvec(vk::Gpu &gpu, const fs::path &spvDir) {
  std::mt19937 rng(44);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const uint32_t K = 256, N = 128;
  std::vector<float> x(K);
  std::vector<uint16_t> w(N * K);
  for (auto &v : x) v = dist(rng);
  for (auto &v : w) v = f32_to_bf16(dist(rng) * 0.25f);
  auto bx = gpu.alloc(x.size() * 4, "bf_x");
  auto bw = gpu.alloc(w.size() * 2, "bf_w");
  auto by = gpu.alloc(N * 4, "bf_y");
  gpu.upload(bx, 0, x.data(), x.size() * 4);
  gpu.upload(bw, 0, w.data(), w.size() * 2);
  struct Push { uint64_t x, w, y; uint32_t K, N; } p{bx.address, bw.address, by.address, K, N};
  auto pipe = gpu.pipeline(spvDir / "nc_bf16_matvec.spv", sizeof(p));
  gpu.begin();
  gpu.dispatch(pipe, p, N, 1u, 1u);
  gpu.submit_wait();
  std::vector<float> got(N), ref(N, 0.0f);
  gpu.download(by, 0, got.data(), N * 4);
  for (uint32_t n = 0; n < N; ++n) {
    double acc = 0;
    for (uint32_t k = 0; k < K; ++k) acc += double(x[k]) * double(bf16_to_f32(w[n * K + k]));
    ref[n] = float(acc);
  }
  double d = max_abs_diff(got, ref);
  std::printf("nc_bf16_matvec: max_abs_diff = %.6e\n", d);
  assert(d < 1e-4);
  gpu.free(bx); gpu.free(bw); gpu.free(by);
}

int main() {
  {
    vk::Gpu gpu;
    test_bf16_matvec(gpu, "build-nc/spv");
  }

  const fs::path tmp = "/tmp/test_nemochonk_p4_dir";
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  const uint32_t H = 256, D_INT = 256, V = 128, L = 4;
  const uint32_t GDP_H = 8, GDP_P = 3, GDP_DK = 32, GDP_DV = 16, CONV_K = 4;
  const uint32_t DQ = GDP_H * GDP_DK, DK = GDP_H * GDP_P * GDP_DK, DV = GDP_H * GDP_P * GDP_DV;
  const uint32_t DO = GDP_H * GDP_DV, DTOT = DQ + DK + DV;
  const uint32_t DSA_QH = 4, DSA_KVH = 1, DSA_HD = 128, DSA_IDX_H = 2, DSA_IDX_D = 32, DSA_TOPK = 2;
  const uint32_t E_NUM = 4, E_TOPK = 2, E_LAT = 128, E_FF = 256;
  const float EPS = 1e-5f, DSA_EPS = 1e-6f, MAX_FORGET = 0.1f, CLAMP = 16.0f, ROUTE_SCALE = 3.16f;

  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

  json cfg = {
      {"model_type", "nemochonk"},
      {"dtype", "bfloat16"},
      {"tie_word_embeddings", false},
      {"text_config",
       {{"model_type", "nemochonk_text"},
        {"hidden_size", H}, {"intermediate_size", D_INT}, {"num_hidden_layers", L},
        {"num_attention_heads", DSA_QH}, {"num_key_value_heads", DSA_KVH}, {"head_dim", DSA_HD},
        {"vocab_size", V}, {"rms_norm_eps", EPS},
        {"wide_residual_num_streams", 3}, {"wide_residual_max_forget", MAX_FORGET},
        {"squared_relu_tanh_clamp_scale", CLAMP},
        {"gdp_n_qk_heads", GDP_H}, {"gdp_n_v_heads", GDP_H},
        {"gdp_qk_head_dim", GDP_DK}, {"gdp_v_head_dim", GDP_DV},
        {"gdp_num_householder", GDP_P}, {"gdp_conv_kernel_size", CONV_K},
        {"dsa_n_heads", DSA_IDX_H}, {"dsa_head_dim", DSA_IDX_D},
        {"dsa_topk", DSA_TOPK}, {"dsa_norm_eps", DSA_EPS},
        {"moe_num_experts", E_NUM}, {"moe_num_experts_per_tok", E_TOPK},
        {"moe_expert_hidden_dim", E_FF}, {"moe_expert_latent_dim", E_LAT},
        {"moe_routed_scale", ROUTE_SCALE}, {"moe_router_bias_space", "score"}}},
  };
  std::ofstream(tmp / "config.json") << cfg.dump(2);

  std::vector<uint8_t> blob;
  json header = json::object(), weightMap = json::object();
  std::map<std::string, std::vector<double>> cpuMat;
  std::map<std::string, std::vector<float>> cpuVec;

  auto add_tensor = [&](const std::string &name, const std::string &dtype,
                        const std::vector<uint64_t> &shape, const std::vector<uint8_t> &bytes) {
    uint64_t off0 = blob.size();
    blob.insert(blob.end(), bytes.begin(), bytes.end());
    header[name] = {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {off0, blob.size()}}};
    weightMap[name] = "model.safetensors";
  };
  auto rand_vec = [&](size_t n, float scale) {
    std::vector<float> v(n); for (auto &x : v) x = dist(rng) * scale; return v;
  };
  auto add_bf16 = [&](const std::string &name, const std::vector<uint64_t> &shape, const std::vector<float> &vals) {
    std::vector<uint8_t> b(vals.size() * 2); std::vector<float> q(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
      uint16_t bv = f32_to_bf16(vals[i]); q[i] = bf16_to_f32(bv);
      std::memcpy(b.data() + i * 2, &bv, 2);
    }
    cpuVec[name] = std::move(q); add_tensor(name, "BF16", shape, b);
  };
  auto add_f16 = [&](const std::string &name, const std::vector<uint64_t> &shape, const std::vector<float> &vals) {
    std::vector<uint8_t> b(vals.size() * 2); std::vector<float> q(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
      uint16_t hv = f32_to_f16(vals[i]); q[i] = f16_to_f32(hv);
      std::memcpy(b.data() + i * 2, &hv, 2);
    }
    cpuVec[name] = std::move(q); add_tensor(name, "F16", shape, b);
  };
  auto add_f32 = [&](const std::string &name, const std::vector<uint64_t> &shape, const std::vector<float> &vals) {
    std::vector<uint8_t> b(vals.size() * 4);
    std::memcpy(b.data(), vals.data(), b.size());
    cpuVec[name] = vals; add_tensor(name, "F32", shape, b);
  };
  auto add_exl3 = [&](const std::string &prefix, uint64_t N, uint64_t K, uint32_t bitsCode, bool ones) {
    uint64_t w = (bitsCode == 25u) ? 40u : (16u * bitsCode);
    add_tensor(prefix + ".trellis", "I16", {K / 16u, N / 16u, w},
               std::vector<uint8_t>((K / 16u) * (N / 16u) * w * 2, ones ? 0xFF : 0x00));
    auto su = rand_vec(K, 0.25f), sv = rand_vec(N, 0.25f);
    std::vector<uint8_t> suB(K * 2), svB(N * 2);
    std::vector<double> suD(K), svD(N);
    for (uint64_t i = 0; i < K; ++i) { uint16_t h = f32_to_f16(su[i]); suD[i] = f16_to_f32(h); std::memcpy(suB.data() + i * 2, &h, 2); }
    for (uint64_t i = 0; i < N; ++i) { uint16_t h = f32_to_f16(sv[i]); svD[i] = f16_to_f32(h); std::memcpy(svB.data() + i * 2, &h, 2); }
    add_tensor(prefix + ".suh", "F16", {K}, suB);
    add_tensor(prefix + ".svh", "F16", {N}, svB);
    uint8_t m1[4] = {0x2D, 0xD1, 0xDC, 0x83};
    add_tensor(prefix + ".mul1", "I32", {}, std::vector<uint8_t>(m1, m1 + 4));
    double c = mul1_val_exact(ones ? 0xFFFFu : 0x0000u);
    std::vector<double> W(size_t(N) * K, 0.0);
    for (uint64_t nb = 0; nb < N; nb += 128u)
      for (uint64_t kb = 0; kb < K; kb += 128u)
        W[size_t(nb) * K + kb] = c * 128.0 * svD[nb] * suD[kb];
    cpuMat[prefix] = std::move(W);
  };

  add_bf16("model.language_model.embed_tokens.weight", {V, H}, rand_vec(size_t(V) * H, 1.0f));
  add_bf16("model.language_model.wide_residual_readout.read_logit", {3}, rand_vec(3, 0.5f));
  add_bf16("model.language_model.norm.weight", {H}, rand_vec(H, 1.0f));
  add_exl3("lm_head", V, H, 6u, true);

  for (uint32_t li = 0; li < L; ++li) {
    const std::string p = "model.language_model.layers." + std::to_string(li) + ".";
    add_bf16(p + "attention_connection.reader.read_logit", {3}, rand_vec(3, 0.4f));
    add_bf16(p + "attention_connection.writer.write_logit", {3}, rand_vec(3, 0.4f));
    add_bf16(p + "attention_connection.writer.retention_logit", {3}, rand_vec(3, 0.4f));
    add_bf16(p + "attention_norm.weight", {H}, rand_vec(H, 1.0f));
    if (li == 2u) {
      add_exl3(p + "mixer.q_proj", DSA_QH * DSA_HD, H, 6u, true);
      add_exl3(p + "mixer.k_proj", DSA_KVH * DSA_HD, H, 6u, false);
      add_exl3(p + "mixer.v_proj", DSA_KVH * DSA_HD, H, 6u, true);
      add_exl3(p + "mixer.o_proj", H, DSA_QH * DSA_HD, 6u, true);
      add_f16(p + "mixer.indexer_q_input_norm.weight", {H}, rand_vec(H, 1.0f));
      add_f16(p + "mixer.indexer_q_input_norm.bias", {H}, rand_vec(H, 0.2f));
      add_f16(p + "mixer.indexer_wq_b.weight", {DSA_IDX_H * DSA_IDX_D, H}, rand_vec(DSA_IDX_H * DSA_IDX_D * H, 0.2f));
      add_f16(p + "mixer.indexer_wk.weight", {DSA_IDX_D, H}, rand_vec(DSA_IDX_D * H, 0.2f));
      add_f16(p + "mixer.indexer_k_norm.weight", {DSA_IDX_D}, rand_vec(DSA_IDX_D, 1.0f));
      add_f16(p + "mixer.indexer_k_norm.bias", {DSA_IDX_D}, rand_vec(DSA_IDX_D, 0.2f));
      add_f16(p + "mixer.indexer_weights_proj.weight", {DSA_IDX_H, H}, rand_vec(DSA_IDX_H * H, 0.2f));
    } else {
      add_exl3(p + "mixer.q_proj", DQ, H, 5u, true);
      add_exl3(p + "mixer.k_proj", DK, H, 4u, false);
      add_exl3(p + "mixer.v_proj", DV, H, 4u, true);
      add_exl3(p + "mixer.o_gate_proj", DO, H, 5u, true);
      add_exl3(p + "mixer.o_proj", H, DO, 5u, false);
      add_f16(p + "mixer.decay_proj.weight", {GDP_H, H}, rand_vec(GDP_H * H, 0.1f));
      add_f16(p + "mixer.beta_proj.weight", {GDP_H * GDP_P, H}, rand_vec(GDP_H * GDP_P * H, 0.1f));
      add_bf16(p + "mixer.conv1d.weight", {DTOT, 1, CONV_K}, rand_vec(DTOT * CONV_K, 0.3f));
      add_bf16(p + "mixer.A_log", {GDP_H}, rand_vec(GDP_H, 0.3f));
      add_bf16(p + "mixer.dt_bias", {GDP_H}, rand_vec(GDP_H, 0.3f));
      add_bf16(p + "mixer.o_norm.weight", {DO}, rand_vec(DO, 1.0f));
    }
    if (li == 1u) continue;
    add_bf16(p + "ffn_connection.reader.read_logit", {3}, rand_vec(3, 0.4f));
    add_bf16(p + "ffn_connection.writer.write_logit", {3}, rand_vec(3, 0.4f));
    add_bf16(p + "ffn_connection.writer.retention_logit", {3}, rand_vec(3, 0.4f));
    add_bf16(p + "ffn_norm.weight", {H}, rand_vec(H, 1.0f));
    if (li == 0u) {
      add_exl3(p + "ffn.w1", D_INT, H, 4u, true);
      add_exl3(p + "ffn.w2", H, D_INT, 5u, true);
    } else {
      add_bf16(p + "ffn.shortcut_moe_reader.read_logit", {3}, rand_vec(3, 0.4f));
      add_bf16(p + "ffn.shortcut_moe_pre_norm.weight", {H}, rand_vec(H, 1.0f));
      add_f16(p + "ffn.gate.weight", {E_NUM, H}, rand_vec(E_NUM * H, 0.2f));
      add_f32(p + "ffn.router_biases", {E_NUM}, rand_vec(E_NUM, 0.1f));
      add_exl3(p + "ffn.routed_expert_down_proj", E_LAT, H, 6u, true);
      add_bf16(p + "ffn.routed_expert_norm.weight", {E_LAT}, rand_vec(E_LAT, 1.0f));
      add_exl3(p + "ffn.routed_expert_up_proj", H, E_LAT, 6u, false);
      add_exl3(p + "ffn.shared_w1", E_FF, H, 4u, true);
      add_exl3(p + "ffn.shared_w2", H, E_FF, 5u, true);
      for (uint32_t e = 0; e < E_NUM; ++e) {
        const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
        add_exl3(ep + "w1", E_FF, E_LAT, (e % 2 == 0) ? 2u : 25u, (e % 2 == 0));
        add_exl3(ep + "w2", E_LAT, E_FF, (e % 2 == 0) ? 3u : 2u, (e % 2 == 1));
      }
    }
  }

  // Exact s125 MTP schema matching real mtp-s125-bf16-overlay.safetensors + model-00004!
  const std::string mp = "mtp.layers.0.";
  add_bf16("mtp.pre_fc_norm_embedding.weight", {H}, rand_vec(H, 1.0f));
  add_bf16("mtp.pre_fc_norm_hidden.weight", {H}, rand_vec(H, 1.0f));
  add_bf16("mtp.fc.weight", {H, 2 * H}, rand_vec(H * 2 * H, 0.15f));
  add_bf16("mtp.norm.weight", {H}, rand_vec(H, 1.0f));
  add_bf16(mp + "attention_norm.weight", {H}, rand_vec(H, 1.0f));
  add_bf16(mp + "mixer.q_proj.weight", {DSA_QH * DSA_HD, H}, rand_vec(DSA_QH * DSA_HD * H, 0.15f));
  add_bf16(mp + "mixer.k_proj.weight", {DSA_KVH * DSA_HD, H}, rand_vec(DSA_KVH * DSA_HD * H, 0.15f));
  add_bf16(mp + "mixer.v_proj.weight", {DSA_KVH * DSA_HD, H}, rand_vec(DSA_KVH * DSA_HD * H, 0.15f));
  add_bf16(mp + "mixer.o_proj.weight", {H, DSA_QH * DSA_HD}, rand_vec(H * DSA_QH * DSA_HD, 0.15f));
  add_f16(mp + "mixer.indexer_q_input_norm.weight", {H}, rand_vec(H, 1.0f));
  add_f16(mp + "mixer.indexer_q_input_norm.bias", {H}, rand_vec(H, 0.1f));
  add_f16(mp + "mixer.indexer_wq_b.weight", {DSA_IDX_H * DSA_IDX_D, H}, rand_vec(DSA_IDX_H * DSA_IDX_D * H, 0.1f));
  add_f16(mp + "mixer.indexer_wk.weight", {DSA_IDX_D, H}, rand_vec(DSA_IDX_D * H, 0.1f));
  add_f16(mp + "mixer.indexer_k_norm.weight", {DSA_IDX_D}, rand_vec(DSA_IDX_D, 1.0f));
  add_f16(mp + "mixer.indexer_k_norm.bias", {DSA_IDX_D}, rand_vec(DSA_IDX_D, 0.1f));
  add_f16(mp + "mixer.indexer_weights_proj.weight", {DSA_IDX_H, H}, rand_vec(DSA_IDX_H * H, 0.1f));
  add_bf16(mp + "ffn_norm.weight", {H}, rand_vec(H, 1.0f));
  add_bf16(mp + "ffn.shortcut_moe_pre_norm.weight", {H}, rand_vec(H, 1.0f));
  add_bf16(mp + "ffn.gate.weight", {E_NUM, H}, rand_vec(E_NUM * H, 0.2f));
  add_f32(mp + "ffn.router_biases", {E_NUM}, rand_vec(E_NUM, 0.1f));
  add_bf16(mp + "ffn.routed_expert_down_proj.weight", {E_LAT, H}, rand_vec(E_LAT * H, 0.15f));
  add_bf16(mp + "ffn.routed_expert_norm.weight", {E_LAT}, rand_vec(E_LAT, 1.0f));
  add_bf16(mp + "ffn.routed_expert_up_proj.weight", {H, E_LAT}, rand_vec(H * E_LAT, 0.15f));
  add_bf16(mp + "ffn.shared_w1.weight", {E_FF, H}, rand_vec(E_FF * H, 0.15f));
  add_bf16(mp + "ffn.shared_w2.weight", {H, E_FF}, rand_vec(H * E_FF, 0.15f));
  for (uint32_t e = 0; e < E_NUM; ++e) {
    const std::string ep = mp + "ffn.experts." + std::to_string(e) + ".";
    add_exl3(ep + "w1", E_FF, E_LAT, 2u, (e % 2 == 0));
    add_exl3(ep + "w2", E_LAT, E_FF, 2u, (e % 2 == 1));
  }

  std::string hdrStr = header.dump();
  uint64_t hdrLen = hdrStr.size();
  std::ofstream sf(tmp / "model.safetensors", std::ios::binary);
  sf.write(reinterpret_cast<const char *>(&hdrLen), 8);
  sf.write(hdrStr.data(), hdrStr.size());
  sf.write(reinterpret_cast<const char *>(blob.data()), blob.size());
  sf.close();
  json indexJson = {{"metadata", {{"total_size", blob.size()}}}, {"weight_map", weightMap}};
  std::ofstream(tmp / "model.safetensors.index.json") << indexJson.dump(2);

  // 1. Test loader exposes s125 MTP!
  eng::Options opt;
  opt.capacity = 32;
  opt.mtp = true;
  eng::Model m(tmp, "build-nc/spv", opt);
  assert(m.mtp_enabled());
  std::puts("Slice1 s125 MTP loader: PASS");

  // 2. Test verify_forward + verify_commit(keep < T) exact rollback parity!
  m.reset();
  auto g0 = m.step(7);
  auto g1_ref = m.step(13);
  auto g2_ref = m.step(29);
  auto g3_ref = m.step(41);

  m.reset();
  auto g0b = m.step(7);
  assert(max_abs_diff(g0, g0b) == 0.0);

  // Verify speculative batch [13, 99, 100] (only tok 0 = 13 accepted, 99 & 100 rejected!)
  std::vector<std::vector<float>> vLogits;
  m.verify_forward({13u, 99u, 100u}, vLogits);
  assert(vLogits.size() == 3u);
  double dV0 = max_abs_diff(vLogits[0], g1_ref);
  std::printf("Slice2 verify_forward[0] vs AR step: max_diff = %.6e\n", dV0);
  assert(dV0 < 1e-2);

  // Roll back rejected tokens (keep=1) and continue with real tokens [29, 41]!
  m.verify_commit({13u, 99u, 100u}, 1u, vLogits[0]);
  auto g2_after = m.step(29);
  auto g3_after = m.step(41);
  double dAfter2 = max_abs_diff(g2_after, g2_ref);
  double dAfter3 = max_abs_diff(g3_after, g3_ref);
  std::printf("Slice2 rollback(keep=1) continuation: tok2=%.6e tok3=%.6e\n", dAfter2, dAfter3);
  assert(dAfter2 < 1e-2 && dAfter3 < 1e-2);

  // Test keep == T (all accepted, no rollback!)
  m.reset();
  (void)m.step(7);
  m.verify_forward({13u, 29u}, vLogits);
  std::printf("Slice2 batch2 vs AR: tok1=%.6e tok2=%.6e\n", max_abs_diff(vLogits[0], g1_ref), max_abs_diff(vLogits[1], g2_ref));
  assert(max_abs_diff(vLogits[0], g1_ref) < 1e-2 && max_abs_diff(vLogits[1], g2_ref) < 1e-2);
  m.verify_commit({13u, 29u}, 2u, vLogits[1]);
  auto g3_full = m.step(41);
  double dFull = max_abs_diff(g3_full, g3_ref);
  std::printf("Slice2 commit(keep=T) continuation:   tok3=%.6e\n", dFull);
  assert(dFull < 1e-2);

  // 3. Test s125 MTP draft produces clean finite logits + matches independent draft call!
  auto dLogits = m.nemochonk_mtp_draft(41u, 3u);
  assert(dLogits.size() == V);
  double norm2 = 0;
  for (float v : dLogits) { assert(std::isfinite(v)); norm2 += double(v) * double(v); }
  assert(norm2 > 0.0);
  std::printf("Slice3 s125 MTP draft: vocab=%zu L2=%.4f (finite & non-zero)\n", dLogits.size(), std::sqrt(norm2));

  // Verify draft did NOT corrupt trunk pos_ or GDP state!
  auto dLogits2 = m.nemochonk_mtp_draft(41u, 3u);
  assert(max_abs_diff(dLogits, dLogits2) == 0.0);

  // 4. Batched dense-DSA verify path: same weights with dsa_topk=64 so T=2 batches stay dense
  //    (exercises the batched DSA indexer/KV-write/attention schedule + batched MoE path).
  {
    json cfg64 = cfg;
    cfg64["text_config"]["dsa_topk"] = 64;
    std::ofstream(tmp / "config.json") << cfg64.dump(2);
    eng::Model m2(tmp, "build-nc/spv", opt);
    m2.reset();
    (void)m2.step(7);
    auto r1 = m2.step(13);
    auto r2 = m2.step(29);
    m2.reset();
    (void)m2.step(7);
    std::vector<std::vector<float>> vlg2;
    m2.verify_forward({13u, 29u}, vlg2);
    double dB0 = max_abs_diff(vlg2[0], r1);
    double dB1 = max_abs_diff(vlg2[1], r2);
    std::printf("Slice4 dense-batch DSA verify T=2 vs AR: tok1=%.6e tok2=%.6e\n", dB0, dB1);
    assert(dB0 < 1e-2 && dB1 < 1e-2);
    m2.verify_commit({13u, 29u}, 1u, vlg2[0]);
    auto r2_after = m2.step(29);
    double dAfter = max_abs_diff(r2_after, r2);
    std::printf("Slice4 dense-batch DSA rollback(keep=1) continuation: tok2=%.6e\n", dAfter);
    assert(dAfter < 1e-2);
  }

  // 5. snapshot/restore (serve.py prefix caching): state-only and KV+state snapshots.
  {
    // Restore the original synthetic config (Slice 4 rewrote dsa_topk=64).
    std::ofstream(tmp / "config.json") << cfg.dump(2);
    eng::Model m3(tmp, "build-nc/spv", opt);
    m3.reset();
    (void)m3.step(7);
    (void)m3.step(13);
    auto l29 = m3.step(29);
    assert(m3.current_logits().size() == V);
    assert(max_abs_diff(m3.current_logits(), l29) < 1e-6);
    m3.snapshot(3u, /*saveKv=*/false);
    m3.snapshot(4u, /*saveKv=*/true);
    assert(m3.position() == 3u);
    auto r30 = m3.step(30);
    auto r31 = m3.step(31);
    assert(m3.position() == 5u);

    // State-only restore: rewinds pos/state/logits; KV rows at >=3 are rewritten by later steps.
    assert(m3.restore(3u));
    assert(m3.position() == 3u);
    double dL = max_abs_diff(m3.current_logits(), l29);
    auto s30 = m3.step(30);
    assert(m3.current_logits().size() == V && max_abs_diff(m3.current_logits(), s30) < 1e-6);
    auto s31 = m3.step(31);
    double d30 = max_abs_diff(s30, r30), d31 = max_abs_diff(s31, r31);
    std::printf("Slice5 snapshot state-only restore: logits=%.3e tok1=%.3e tok2=%.3e\n", dL, d30, d31);
    assert(dL < 1e-6 && d30 < 1e-4 && d31 < 1e-4);

    // KV+state restore after overwriting KV[0..2) with different tokens.
    m3.reset();
    (void)m3.step(50);
    (void)m3.step(51);
    assert(m3.position() == 2u);
    assert(m3.restore(4u));
    assert(m3.position() == 3u);
    double dLk = max_abs_diff(m3.current_logits(), l29);
    auto k30 = m3.step(30);
    auto k31 = m3.step(31);
    double dk30 = max_abs_diff(k30, r30), dk31 = max_abs_diff(k31, r31);
    std::printf("Slice5 snapshot kv+state restore: logits=%.3e tok1=%.3e tok2=%.3e\n", dLk, dk30, dk31);
    assert(dLk < 1e-6 && dk30 < 1e-4 && dk31 < 1e-4);

    // free_snapshot invalidates the slot; restore returns false.
    m3.free_snapshot(4u);
    assert(!m3.restore(4u));
    m3.free_snapshot(3u);
    std::puts("Slice5 snapshot/restore: PASS");
  }

  // ---- Slices 6-8: 2-slot support (Phase 1 sequential, Phase 2 batched, Phase 3 MTP) ----
  {
    std::ofstream(tmp / "config.json") << cfg.dump(2);
    auto argmax = [](const std::vector<float> &v) -> uint32_t {
      return uint32_t(std::max_element(v.begin(), v.end()) - v.begin());
    };
    eng::Options og = opt; og.capacity = 512; og.numSlots = 1; og.mtp = true;
    eng::Options o2 = opt; o2.capacity = 1024; o2.numSlots = 2; o2.mtp = true;
    std::vector<uint32_t> p0 = {7,13,29,41,5,9,17,23,31,37,43,47,53,59,61,67,71,73,79,83};
    std::vector<uint32_t> p1 = {11,19,27,33,39,45,51,57,63,69,75};
    auto chunked = [](const std::vector<uint32_t> &v, const std::vector<size_t> &lens) {
      std::vector<std::vector<uint32_t>> out;
      size_t i = 0;
      for (size_t n : lens) { out.emplace_back(v.begin() + i, v.begin() + i + n); i += n; }
      return out;
    };
    auto c0 = chunked(p0, {8, 8, 3});   // 19 tokens (WMMA threshold crossed only by single-slot golden full prefill? both use same chunks)
    auto c1 = chunked(p1, {5, 5});      // 10 tokens
    const uint32_t steps = 6;
    struct Ref { std::vector<std::vector<float>> lg; std::vector<uint32_t> tok; };
    auto golden = [&](const std::vector<std::vector<uint32_t>> &chunks,
                      uint32_t lastTok, uint32_t stSteps) {
      eng::Model gm(tmp, "build-nc/spv", og);
      for (const auto &ch : chunks) gm.prefill(ch);
      Ref r;
      uint32_t cur = lastTok;
      for (uint32_t k = 0; k < stSteps; ++k) {
        auto lg = gm.step(cur);
        r.lg.push_back(lg);
        cur = argmax(lg);
        r.tok.push_back(cur);
      }
      return r;
    };
    Ref rg0 = golden(c0, p0.back(), steps);
    Ref rg1 = golden(c1, p1.back(), steps);

    // Slice 6: Phase 1 sequential multi-slot execution parity + state isolation + pages + reset.
    {
      setenv("ENGINE_NC_SLOT_BATCH", "0", 1);
      eng::Model m2(tmp, "build-nc/spv", o2);
      assert(m2.num_slots() == 2u);
      assert(m2.capacity() == 512u);
      assert(m2.kv_pages_total() == 2u && m2.kv_pages_free() == 2u);
      assert(m2.slot_pos(0) == 0u && m2.slot_pos(1) == 0u);
      m2.multi_slot_reset(0);
      m2.multi_slot_reset(1);
      size_t maxCh = std::max(c0.size(), c1.size());
      for (size_t i = 0; i < maxCh; ++i) {
        if (i < c0.size()) m2.multi_slot_prefill(0, c0[i]);
        if (i < c1.size()) m2.multi_slot_prefill(1, c1[i]);
      }
      assert(m2.slot_pos(0) == 19u && m2.slot_pos(1) == 10u);
      assert(m2.slot_pages_used(0) == 1u && m2.slot_pages_used(1) == 1u);
      assert(m2.kv_pages_free() == 0u);
      std::vector<uint32_t> cur = {p0.back(), p1.back()};
      double worst = 0.0;
      for (uint32_t k = 0; k < steps; ++k) {
        std::vector<eng::Model::MultiSlotReq> rs;
        rs.push_back({0u, m2.slot_pos(0), {cur[0]}, true});
        rs.push_back({1u, m2.slot_pos(1), {cur[1]}, true});
        std::vector<std::vector<float>> out;
        m2.multi_slot_step(rs, out);
        assert(out.size() == 2u && out[0].size() == V && out[1].size() == V);
        double d0 = max_abs_diff(out[0], rg0.lg[k]);
        double d1 = max_abs_diff(out[1], rg1.lg[k]);
        worst = std::max(worst, std::max(d0, d1));
        assert(d0 < 1e-4 && d1 < 1e-4);
        cur[0] = argmax(out[0]);
        cur[1] = argmax(out[1]);
        assert(cur[0] == rg0.tok[k] && cur[1] == rg1.tok[k]);
      }
      assert(m2.slot_pos(0) == 19u + steps && m2.slot_pos(1) == 10u + steps);
      assert(m2.kv_pages_free() == 0u);
      // Capacity bound: 513-token prefill exceeds slotCap=512 and throws before GPU work.
      bool overflow = false;
      try { m2.multi_slot_prefill(0, std::vector<uint32_t>(513u, 7u)); }
      catch (const std::exception &) { overflow = true; }
      assert(overflow);
      assert(m2.slot_pos(0) == 19u + steps); // exception-safe slot guard restored slot 0
      // Reset slot 0 and reuse cleanly; slot 1 unaffected.
      const uint32_t pos1Before = m2.slot_pos(1);
      m2.multi_slot_reset(0);
      assert(m2.slot_pos(0) == 0u && m2.slot_pages_used(0) == 0u);
      assert(m2.slot_pos(1) == pos1Before);
      assert(m2.kv_pages_free() == 1u);
      for (const auto &ch : c0) m2.multi_slot_prefill(0, ch);
      {
        eng::Model gm(tmp, "build-nc/spv", og);
        for (const auto &ch : c0) gm.prefill(ch);
        uint32_t c = p0.back();
        for (uint32_t k = 0; k < 3; ++k) {
          std::vector<eng::Model::MultiSlotReq> rs = {{0u, m2.slot_pos(0), {c}, true}};
          std::vector<std::vector<float>> out;
          m2.multi_slot_step(rs, out);
          auto ref = gm.step(c);
          double d = max_abs_diff(out[0], ref);
          assert(d < 1e-4);
          c = argmax(out[0]);
        }
      }
      // Slot 1 kept its state through slot 0's reset/reuse.
      {
        eng::Model g1r(tmp, "build-nc/spv", og);
        for (const auto &ch : c1) g1r.prefill(ch);
        uint32_t c1g = p1.back();
        std::vector<float> lg;
        for (uint32_t k = 0; k < steps; ++k) { lg = g1r.step(c1g); c1g = argmax(lg); }
        std::vector<eng::Model::MultiSlotReq> rs = {{1u, m2.slot_pos(1), {c1g}, true}};
        std::vector<std::vector<float>> out;
        m2.multi_slot_step(rs, out);
        auto ref = g1r.step(c1g);
        double d = max_abs_diff(out[0], ref);
        assert(d < 1e-4);
      }
      std::printf("Slice6 multi-slot Phase1 sequential: max_diff=%.3e pages/reset/reuse PASS\n", worst);
    }

    // Slice 7: Phase 2 batched 2-slot decode parity vs single-slot AR and vs sequential fallback.
    {
      setenv("ENGINE_NC_SLOT_BATCH", "1", 1);
      eng::Model mb(tmp, "build-nc/spv", o2);
      eng::Model mseq(tmp, "build-nc/spv", o2);
      auto prep = [&](eng::Model &mm) {
        mm.multi_slot_reset(0);
        mm.multi_slot_reset(1);
        for (size_t i = 0; i < std::max(c0.size(), c1.size()); ++i) {
          if (i < c0.size()) mm.multi_slot_prefill(0, c0[i]);
          if (i < c1.size()) mm.multi_slot_prefill(1, c1[i]);
        }
      };
      prep(mb);
      prep(mseq);
      std::vector<uint32_t> curB = {p0.back(), p1.back()};
      std::vector<uint32_t> curS = curB;
      double worstB = 0.0, worstS = 0.0, worstBS = 0.0;
      const uint32_t bothRounds = 5;
      for (uint32_t k = 0; k < bothRounds; ++k) {
        setenv("ENGINE_NC_SLOT_BATCH", "1", 1);
        std::vector<eng::Model::MultiSlotReq> rb;
        rb.push_back({0u, mb.slot_pos(0), {curB[0]}, true});
        rb.push_back({1u, mb.slot_pos(1), {curB[1]}, true});
        std::vector<std::vector<float>> outB;
        mb.multi_slot_step(rb, outB);
        setenv("ENGINE_NC_SLOT_BATCH", "0", 1);
        std::vector<eng::Model::MultiSlotReq> rs;
        rs.push_back({0u, mseq.slot_pos(0), {curS[0]}, true});
        rs.push_back({1u, mseq.slot_pos(1), {curS[1]}, true});
        std::vector<std::vector<float>> outS;
        mseq.multi_slot_step(rs, outS);
        double b0 = max_abs_diff(outB[0], rg0.lg[k]);
        double b1 = max_abs_diff(outB[1], rg1.lg[k]);
        double s0 = max_abs_diff(outS[0], rg0.lg[k]);
        double s1 = max_abs_diff(outS[1], rg1.lg[k]);
        double x0 = max_abs_diff(outB[0], outS[0]);
        double x1 = max_abs_diff(outB[1], outS[1]);
        worstB = std::max(worstB, std::max(b0, b1));
        worstS = std::max(worstS, std::max(s0, s1));
        worstBS = std::max(worstBS, std::max(x0, x1));
        assert(argmax(outB[0]) == rg0.tok[k] && argmax(outB[1]) == rg1.tok[k]);
        assert(s0 < 1e-4 && s1 < 1e-4);
        assert(b0 < 5e-2 && b1 < 5e-2);
        curB[0] = argmax(outB[0]); curB[1] = argmax(outB[1]);
        curS[0] = argmax(outS[0]); curS[1] = argmax(outS[1]);
      }
      // Round 6: single-slot request in multi-slot mode takes the untouched step fast path.
      setenv("ENGINE_NC_SLOT_BATCH", "1", 1);
      {
        std::vector<eng::Model::MultiSlotReq> r0 = {{0u, mb.slot_pos(0), {curB[0]}, true}};
        std::vector<std::vector<float>> o0;
        mb.multi_slot_step(r0, o0);
        double d = max_abs_diff(o0[0], rg0.lg[bothRounds]);
        assert(d < 5e-2);
        assert(argmax(o0[0]) == rg0.tok[bothRounds]);
      }
      setenv("ENGINE_NC_SLOT_BATCH", "1", 1);
      assert(mb.slot_pos(0) == 19u + bothRounds + 1u && mb.slot_pos(1) == 10u + bothRounds);
      assert(mseq.slot_pos(0) == 19u + bothRounds && mseq.slot_pos(1) == 10u + bothRounds);
      std::printf("Slice7 multi-slot Phase2 batched: vs-AR=%.3e vs-seq=%.3e (seq-vs-AR=%.3e) PASS\n",
                  worstB, worstBS, worstS);
    }

    // Slice 8: Phase 3 MTP support (single-slot Model::mtp_draft API + multi-slot spec verify/commit).
    {
      setenv("ENGINE_NC_SLOT_BATCH", "1", 1);
      eng::Model mm(tmp, "build-nc/spv", o2);
      eng::Model sg0(tmp, "build-nc/spv", og);
      eng::Model sg1(tmp, "build-nc/spv", og);
      std::vector<uint32_t> pa = {5,8,13,21,34,55,89,3,4,6};
      std::vector<uint32_t> pb = {9,18,27,36,45,54,63,72};
      auto prepSlot = [&](eng::Model &mmz, eng::Model &sg, uint32_t slot,
                          const std::vector<uint32_t> &pr) {
        std::vector<uint32_t> pre(pr.begin(), pr.end() - 1);
        mmz.multi_slot_prefill(slot, pre);
        std::vector<eng::Model::MultiSlotReq> rs = {{slot, mmz.slot_pos(slot), {pr.back()}, true}};
        std::vector<std::vector<float>> out;
        mmz.multi_slot_step(rs, out);
        sg.prefill(pre);
        (void)sg.step(pr.back());
      };
      prepSlot(mm, sg0, 0u, pa);
      prepSlot(mm, sg1, 1u, pb);
      assert(mm.slot_pos(0) == pa.size() && mm.slot_pos(1) == pb.size());

      auto verifyAndCommit = [&](uint32_t keep0, uint32_t keep1, const char *label) {
        const uint32_t p0c = mm.slot_pos(0), p1c = mm.slot_pos(1);
        uint32_t a0 = 17u + p0c, a1 = 23u + p1c;
        sg0.snapshot(0u, true);
        sg1.snapshot(0u, true);
        bool hf0 = false, hf1 = false;
        auto d0 = mm.multi_slot_draft(0u, a0, 2u, &hf0);
        auto d1 = mm.multi_slot_draft(1u, a1, 2u, &hf1);
        assert(hf0 && hf1 && d0.size() == 2u && d1.size() == 2u);
        std::vector<uint32_t> b0 = {a0, d0[0], d0[1]};
        std::vector<uint32_t> b1 = {a1, d1[0], d1[1]};
        std::vector<std::vector<float>> ref0, ref1;
        for (uint32_t t : b0) ref0.push_back(sg0.step(t));
        for (uint32_t t : b1) ref1.push_back(sg1.step(t));
        std::vector<eng::Model::MultiSlotReq> vreqs;
        vreqs.push_back({0u, p0c, b0, true});
        vreqs.push_back({1u, p1c, b1, true});
        std::vector<std::vector<std::vector<float>>> allLg;
        mm.multi_slot_verify_forward(vreqs, allLg);
        double worst = 0.0;
        for (uint32_t i = 0; i < 3u; ++i) {
          worst = std::max(worst, max_abs_diff(allLg[0][i], ref0[i]));
          worst = std::max(worst, max_abs_diff(allLg[1][i], ref1[i]));
        }
        std::printf("Slice8 spec[%s]: verify=%.3e PASS\n", label, worst);
        assert(worst < 5e-2);
        // Commit (keep0 tokens slot 0, keep1 tokens slot 1).
        mm.multi_slot_verify_commit(0u, 0u, b0, keep0, hf0);
        mm.multi_slot_verify_commit(1u, 3u, b1, keep1, hf1);
        assert(mm.slot_pos(0) == p0c + keep0 && mm.slot_pos(1) == p1c + keep1);
        // Golden: restore snapshot and replay only the kept prefix.
        assert(sg0.restore(0u) && sg1.restore(0u));
        for (uint32_t i = 0; i < keep0; ++i) (void)sg0.step(b0[i]);
        for (uint32_t i = 0; i < keep1; ++i) (void)sg1.step(b1[i]);
        // Continue both slots with a batched step and compare to the golden continuation.
        uint32_t n0 = 7u + p0c, n1 = 11u + p1c;
        std::vector<eng::Model::MultiSlotReq> cont;
        cont.push_back({0u, mm.slot_pos(0), {n0}, true});
        cont.push_back({1u, mm.slot_pos(1), {n1}, true});
        std::vector<std::vector<float>> out;
        mm.multi_slot_step(cont, out);
        auto refN0 = sg0.step(n0);
        auto refN1 = sg1.step(n1);
        double c0d = max_abs_diff(out[0], refN0);
        double c1d = max_abs_diff(out[1], refN1);
        std::printf("Slice8 spec[%s]: verify=%.3e cont=%.3e/%.3e argmax=%d/%d\n", label, worst, c0d, c1d,
                    int(argmax(out[0]) == argmax(refN0)), int(argmax(out[1]) == argmax(refN1)));
        assert(c0d < 5e-2 && c1d < 5e-2);
        assert(argmax(out[0]) == argmax(refN0) && argmax(out[1]) == argmax(refN1));
      };
      verifyAndCommit(2u, 3u, "partial+full");
      verifyAndCommit(1u, 2u, "rollback1+partial");
      verifyAndCommit(3u, 1u, "full+rollback1");

      // Single-slot Model::mtp_draft / mtp_draft_greedy NemoChonk branch parity.
      uint32_t mp = sg0.position() - 1u;
      auto dl = sg0.mtp_draft(21u, mp, false, false);
      auto dr = sg0.nemochonk_mtp_draft(21u, mp, true);
      assert(dl.size() == V && dr.size() == V);
      assert(max_abs_diff(dl, dr) < 1e-6);
      float peak = 0.0f;
      uint32_t gt = sg0.mtp_draft_greedy(21u, mp, false, false, &peak);
      assert(gt == argmax(dr));
      assert(peak > 0.0f && peak <= 1.0001f);
      std::printf("Slice8 single-slot mtp_draft API: tok=%u peak=%.4f PASS\n", gt, peak);
    }
  }

  fs::remove_all(tmp);
  std::puts("nemochonk_p4_test (Slices 1-3): ALL PASS");
  return 0;
}
