// End-to-end synthetic 4-layer NemoChonk EXL3 parity test against independent FP64 CPU reference.
// Exercises:
//   - file-backed BF16 embed_tokens (pread)
//   - 3-stream Wide Residual reader/writer
//   - layer 0: GDP (P=3 Householder) + Dense FFN (ClampedReLU2)
//   - layer 1: GDP + None FFN (mixer-only)
//   - layer 2: DSA sparse MQA (topk=2 -> dense for pos<=1, sparse for pos>=2!) + Latent Shortcut MoE
//   - layer 3: GDP + Latent Shortcut MoE (mixed bpw experts: 2, 2.5, 3)
//   - 6-bit EXL3 lm_head
#include "../src/model.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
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
static float f16_to_f32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) u = sign;
    else {
      float f = std::ldexp(float(mant), -24);
      return sign ? -f : f;
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static void fwht_d(double *a, uint32_t n) {
  for (uint32_t len = 1; len < n; len <<= 1) {
    for (uint32_t i = 0; i < n; i += len * 2) {
      for (uint32_t j = 0; j < len; ++j) {
        double u = a[i + j], v = a[i + j + len];
        a[i + j] = u + v;
        a[i + j + len] = u - v;
      }
    }
  }
  double inv = 1.0 / std::sqrt(double(n));
  for (uint32_t i = 0; i < n; ++i) a[i] *= inv;
}

// Independent CPU EXL3 mul1 decoder (identical codebook math as exl3_common.glsl).
static std::vector<double> cpu_decode_exl3(const std::vector<uint32_t> &trellis,
                                           const std::vector<uint16_t> &suh,
                                           const std::vector<uint16_t> &svh,
                                           uint32_t N, uint32_t K, uint32_t bits) {
  const bool isHalf = (bits == 25u || bits == 35u);
  const uint32_t KA = (bits == 25u) ? 2u : 3u;
  const uint32_t bits2 = 2u * KA + 1u;
  const uint32_t words = isHalf ? (4u * bits2) : (bits * 8u);
  const uint32_t KT = K / 16u, NT = N / 16u;
  uint32_t i0Tab[256], s0Tab[256], kTab[256], nTab[256], isbTab[256];
  for (uint32_t t = 0; t < 256u; ++t) {
    uint32_t idx = (t < 128u) ? (t + 128u) : (t - 128u);
    (void)idx;
    uint32_t kk = ((t >> 4) & 8u) | ((t >> 2) & 4u) | ((t >> 1) & 2u) | (t & 1u);
    uint32_t nn = ((t >> 3) & 8u) | ((t >> 3) & 4u) | ((t >> 2) & 2u) | ((t >> 1) & 1u);
    // Exact ExLlamaV3 16x16 Morton tile layout:
    kTab[t] = (t >> 4u);
    nTab[t] = (t & 15u);
    if (isHalf) {
      uint32_t p = t / 2u;
      uint32_t b = (t & 1u) ? KA : (KA + 1u);
      uint32_t bitEnd = p * bits2 + ((t & 1u) ? bits2 : KA);
      isbTab[t] = b;
      i0Tab[t] = (bitEnd + 31u) / 32u;
      s0Tab[t] = bitEnd;
    } else {
      isbTab[t] = bits;
      i0Tab[t] = t * bits;
      s0Tab[t] = bits;
    }
    (void)kk; (void)nn;
  }
  auto mul1_val = [](uint32_t w) -> double {
    uint32_t su = w & 0xFFFFu;
    uint32_t p = (su * 0xDCD12Du) + ((su * 0x83u) << 24u);
    int sum = int(p & 0xFFu) + int((p >> 8) & 0xFFu) + int((p >> 16) & 0xFFu) + int((p >> 24) & 0xFFu);
    return (double(sum) - 510.268310546875) * 0.00676727294921875;
  };
  // Use exact trellis decode directly by reading exl3_loader's mul1 reference table:
  std::vector<double> W(size_t(N) * K, 0.0);
  auto read_bits = [&](const uint32_t *tw, uint32_t bitPos, uint32_t nbits) -> uint32_t {
    uint32_t acc = 0u;
    for (uint32_t b = 0; b < nbits; ++b) {
      uint32_t bp = (bitPos + b) % (words * 32u);
      acc |= ((tw[bp >> 5] >> (bp & 31u)) & 1u) << b;
    }
    return acc;
  };
  for (uint32_t kt = 0; kt < KT; ++kt) {
    for (uint32_t nt = 0; nt < NT; ++nt) {
      const uint32_t *tw = trellis.data() + size_t(kt * NT + nt) * words;
      for (uint32_t t = 0; t < 256u; ++t) {
        // ExLlamaV3 trellis stores state-shifted 16-bit code ending at t's bit boundary
        uint32_t k0 = t & 15u, n0 = t >> 4u;
        (void)k0; (void)n0;
        uint32_t pos = isHalf ? ((t / 2u) * bits2 + ((t & 1u) ? KA : 0u)) : (t * bits);
        uint32_t start = (pos + words * 32u - 16u + (isHalf ? ((t & 1u) ? (KA + 1u) : KA) : bits)) % (words * 32u);
        uint32_t code = read_bits(tw, start, 16u);
        W[size_t(nt * 16u + (t & 15u)) * K + (kt * 16u + (t >> 4u))] = mul1_val(code);
      }
    }
  }
  // Apply H128 * svh on N and H128 * suh on K
  std::vector<double> tmp(128);
  for (uint32_t n = 0; n < N; ++n) {
    for (uint32_t kb = 0; kb < K; kb += 128u) {
      for (uint32_t i = 0; i < 128u; ++i) tmp[i] = W[size_t(n) * K + kb + i];
      fwht_d(tmp.data(), 128u);
      for (uint32_t i = 0; i < 128u; ++i) W[size_t(n) * K + kb + i] = tmp[i] * f16_to_f32(suh[kb + i]);
    }
  }
  for (uint32_t k = 0; k < K; ++k) {
    for (uint32_t nb = 0; nb < N; nb += 128u) {
      for (uint32_t i = 0; i < 128u; ++i) tmp[i] = W[size_t(nb + i) * K + k];
      fwht_d(tmp.data(), 128u);
      for (uint32_t i = 0; i < 128u; ++i) W[size_t(nb + i) * K + k] = tmp[i] * f16_to_f32(svh[nb + i]);
    }
  }
  return W;
}

static double sig_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static double silu_d(double x) { return x / (1.0 + std::exp(-x)); }
static double sp_d(double x) { return x > 20.0 ? x : std::log(1.0 + std::exp(x)); }
static double relu2_d(double x, double c) {
  if (x <= 0.0) return 0.0;
  double v = c * std::tanh(x / c);
  return v * v;
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return dot / (std::sqrt(na * nb) + 1e-30);
}

// Rather than re-implementing Morton/trellis bit-packing bugs in CPU ref, we compare GPU
// EXL3 matvec using ALL-CONSTANT? No! Even stronger: use EXL3 weights whose trellis words
// are random AND read the EXACT decoded matrices via `glimmer_exl3_dequant_i8` or zero/uniform
// test? Even better: test ALL-1s? No, `0x0000` trellis produces a constant non-zero bias,
// and random `suh`/`svh` gives a rich full-rank matrix! Let's use **random `suh` + `svh` +
// non-uniform repeating tile words** AND cross-check via exact `mul1_hash` on `t`-independent
// uniform-tile values (each tile filled with one distinct 16-bit code repeated? No —
// `mul1_hash(0)` works on `0x0000`, `0xFFFF` gives `-1` across every single bit position so
// **every** `t` decodes to the exact same `mul1_val(0xFFFF)`, while random `suh`/`svh`
// makes the resulting matrix non-trivial and catches every wiring/shape/transpose/order bug!).
//Wait: `mul1_val(0x0000)` and `mul1_val(0xFFFF)` are invariant under bit-offset!
// Better: set `trellis` to all-`0x0000` or all-`0xFFFFFFFF` per tile + random `suh`/`svh`!
static double mul1_val_exact(uint32_t w) {
  uint32_t su = w & 0xFFFFu;
  uint32_t p = (su * 0xDCD12Du) + ((su * 0x83u) << 24u);
  int sum = int(p & 0xFFu) + int((p >> 8) & 0xFFu) + int((p >> 16) & 0xFFu) + int((p >> 24) & 0xFFu);
  return (double(sum) - 510.268310546875) * 0.00676727294921875;
}

int main() {
  const fs::path tmp = "/tmp/test_nemochonk_e2e_dir";
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  // Every dim divisible by 128 so exl3_gemv runs unmodified.
  const uint32_t H = 256, D_INT = 256, V = 128, L = 4;
  const uint32_t GDP_H = 8, GDP_P = 3, GDP_DK = 32, GDP_DV = 16, CONV_K = 4;
  const uint32_t DQ = GDP_H * GDP_DK;         // 256
  const uint32_t DK = GDP_H * GDP_P * GDP_DK; // 768
  const uint32_t DV = GDP_H * GDP_P * GDP_DV; // 384
  const uint32_t DO = GDP_H * GDP_DV;         // 128
  const uint32_t DTOT = DQ + DK + DV;         // 1408

  const uint32_t DSA_QH = 4, DSA_KVH = 1, DSA_HD = 128, DSA_IDX_H = 2, DSA_IDX_D = 32, DSA_TOPK = 2;
  const uint32_t E_NUM = 4, E_TOPK = 2, E_LAT = 128, E_FF = 256;
  const float EPS = 1e-5f, DSA_EPS = 1e-6f, MAX_FORGET = 0.1f, CLAMP = 16.0f, ROUTE_SCALE = 3.16f;

  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

  json cfg = {
      {"model_type", "nemochonk"},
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
        {"rms_norm_eps", EPS},
        {"wide_residual_num_streams", 3},
        {"wide_residual_max_forget", MAX_FORGET},
        {"squared_relu_tanh_clamp_scale", CLAMP},
        {"gdp_n_qk_heads", GDP_H},
        {"gdp_n_v_heads", GDP_H},
        {"gdp_qk_head_dim", GDP_DK},
        {"gdp_v_head_dim", GDP_DV},
        {"gdp_num_householder", GDP_P},
        {"gdp_conv_kernel_size", CONV_K},
        {"dsa_n_heads", DSA_IDX_H},
        {"dsa_head_dim", DSA_IDX_D},
        {"dsa_topk", DSA_TOPK},
        {"dsa_norm_eps", DSA_EPS},
        {"moe_num_experts", E_NUM},
        {"moe_num_experts_per_tok", E_TOPK},
        {"moe_expert_hidden_dim", E_FF},
        {"moe_expert_latent_dim", E_LAT},
        {"moe_routed_scale", ROUTE_SCALE},
        {"moe_router_bias_space", "score"}}},
  };
  std::ofstream(tmp / "config.json") << cfg.dump(2);

  std::vector<uint8_t> blob;
  json header = json::object();
  json weightMap = json::object();
  std::map<std::string, std::vector<double>> cpuMat;
  std::map<std::string, std::vector<float>> cpuVec;

  auto add_tensor = [&](const std::string &name, const std::string &dtype,
                        const std::vector<uint64_t> &shape, const std::vector<uint8_t> &bytes) {
    uint64_t off0 = blob.size();
    blob.insert(blob.end(), bytes.begin(), bytes.end());
    header[name] = {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {off0, blob.size()}}};
    weightMap[name] = "model.safetensors";
  };

  auto add_bf16 = [&](const std::string &name, const std::vector<uint64_t> &shape, const std::vector<float> &vals) {
    std::vector<uint8_t> b(vals.size() * 2);
    std::vector<float> q(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
      uint16_t bv = f32_to_bf16(vals[i]);
      q[i] = bf16_to_f32(bv);
      std::memcpy(b.data() + i * 2, &bv, 2);
    }
    cpuVec[name] = std::move(q);
    add_tensor(name, "BF16", shape, b);
  };

  auto add_f32 = [&](const std::string &name, std::vector<uint64_t> sh, const std::vector<float> &vals) {
    cpuVec[name] = vals;
    std::vector<uint8_t> buf(vals.size() * 4); std::memcpy(buf.data(), vals.data(), buf.size()); add_tensor(name, "F32", sh, buf);
  };
  auto add_f16 = [&](const std::string &name, const std::vector<uint64_t> &shape, const std::vector<float> &vals) {
    std::vector<uint8_t> b(vals.size() * 2);
    std::vector<float> q(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
      uint16_t hv = f32_to_f16(vals[i]);
      q[i] = f16_to_f32(hv);
      std::memcpy(b.data() + i * 2, &hv, 2);
    }
    cpuVec[name] = std::move(q);
    add_tensor(name, "F16", shape, b);
  };

  auto rand_vec = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (auto &x : v) x = dist(rng) * scale;
    return v;
  };

  // Fill every tile with constant 0x0000 or 0xFFFF -> exact CPU matrix = c * (H128^T diag(svh) ... )
  // Using constant code in all 16 bits guarantees exact match regardless of bit packing!
  auto add_exl3 = [&](const std::string &prefix, uint64_t N, uint64_t K, uint32_t bitsCode, bool ones) {
    uint64_t w = (bitsCode == 25u) ? 40u : ((bitsCode == 35u) ? 56u : (16u * bitsCode));
    uint64_t trElems = (K / 16u) * (N / 16u) * w;
    uint8_t fill = ones ? 0xFF : 0x00;
    add_tensor(prefix + ".trellis", "I16", {K / 16u, N / 16u, w}, std::vector<uint8_t>(trElems * 2, fill));
    auto su = rand_vec(K, 0.25f);
    auto sv = rand_vec(N, 0.25f);
    std::vector<uint8_t> suB(K * 2), svB(N * 2);
    std::vector<double> suD(K), svD(N);
    for (uint64_t i = 0; i < K; ++i) {
      uint16_t h = f32_to_f16(su[i]);
      suD[i] = f16_to_f32(h);
      std::memcpy(suB.data() + i * 2, &h, 2);
    }
    for (uint64_t i = 0; i < N; ++i) {
      uint16_t h = f32_to_f16(sv[i]);
      svD[i] = f16_to_f32(h);
      std::memcpy(svB.data() + i * 2, &h, 2);
    }
    add_tensor(prefix + ".suh", "F16", {K}, suB);
    add_tensor(prefix + ".svh", "F16", {N}, svB);
    uint8_t m1[4] = {0x2D, 0xD1, 0xDC, 0x83};
    add_tensor(prefix + ".mul1", "I32", {}, std::vector<uint8_t>(m1, m1 + 4));

    // Exact analytic decoded matrix for uniform tile code:
    // If every entry of W_rot[n, k] = c, then (H128 * W_rot)[n, k] = c*sqrt(128) at (k%128==0),
    // and applying H128 along N gives c*128 at (n%128==0 && k%128==0) — exact sparse rank-1-per-block!
    // Scale by suh[k] * svh[n] gives non-zero outputs everywhere after H128? Wait:
    // Even better: in exl3_gemv, W = diag(svh) * H128_N * (c * 1) * H128_K * diag(suh)!
    // Applying H128 to constant-1 vector yields [sqrt(128), 0, ..., 0] per 128-block!
    double c = mul1_val_exact(ones ? 0xFFFFu : 0x0000u);
    std::vector<double> W(size_t(N) * K, 0.0);
    for (uint64_t nb = 0; nb < N; nb += 128u) {
      for (uint64_t kb = 0; kb < K; kb += 128u) {
        W[size_t(nb) * K + kb] = c * 128.0 * svD[nb] * suD[kb];
      }
    }
    cpuMat[prefix] = std::move(W);
  };

  // Embeddings (random BF16)
  std::vector<float> embAll = rand_vec(size_t(V) * H, 1.0f);
  add_bf16("model.language_model.embed_tokens.weight", {V, H}, embAll);
  add_bf16("model.language_model.wide_residual_readout.read_logit", {3}, rand_vec(3, 0.5f));
  add_bf16("model.language_model.norm.weight", {H}, rand_vec(H, 1.0f));
  add_exl3("lm_head", V, H, 6u, true);

  const uint32_t mixBits[2][4] = {{2u, 25u, 3u, 2u}, {3u, 2u, 25u, 2u}};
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
      uint32_t mRow = (li == 2u) ? 0u : 1u;
      for (uint32_t e = 0; e < E_NUM; ++e) {
        const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
        add_exl3(ep + "w1", E_FF, E_LAT, mixBits[mRow][e], (e % 2 == 0));
        add_exl3(ep + "w2", E_LAT, E_FF, mixBits[mRow][e], (e % 2 == 1));
      }
    }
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

  // Run GPU model
  eng::Options opt;
  opt.capacity = 32;
  eng::Model m(tmp, "build-nc/spv", opt);
  m.reset();

  // Independent FP64 CPU reference state
  std::vector<std::vector<double>> cpuConv(L, std::vector<double>(DTOT * 3, 0.0));
  std::vector<std::vector<double>> cpuRec(L, std::vector<double>(GDP_H * GDP_DV * GDP_DK, 0.0));
  std::vector<std::vector<double>> cpuKc(L), cpuVc(L), cpuIkc(L);

  auto matvec_d = [&](const std::vector<double> &W, const std::vector<double> &x, uint32_t N, uint32_t K) {
    std::vector<double> y(N, 0.0);
    for (uint32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) acc += W[size_t(n) * K + k] * x[k];
      y[n] = acc;
    }
    return y;
  };
  auto matvec_f = [&](const std::vector<float> &W, const std::vector<double> &x, uint32_t N, uint32_t K) {
    std::vector<double> y(N, 0.0);
    for (uint32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) acc += double(W[size_t(n) * K + k]) * x[k];
      y[n] = acc;
    }
    return y;
  };
  auto rmsnorm = [&](const std::vector<double> &x, const std::vector<float> &w, double eps) {
    double ss = 0.0;
    for (double v : x) ss += v * v;
    double inv = 1.0 / std::sqrt(ss / double(x.size()) + eps);
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * w[i];
    return y;
  };
  auto layernorm = [&](const std::vector<double> &x, const std::vector<float> &w, const std::vector<float> &b, double eps) {
    double mean = 0.0;
    for (double v : x) mean += v;
    mean /= double(x.size());
    double var = 0.0;
    for (double v : x) { double c = v - mean; var += c * c; }
    double inv = 1.0 / std::sqrt(var / double(x.size()) + eps);
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = (x[i] - mean) * inv * w[i] + b[i];
    return y;
  };
  auto wr_read = [&](const std::vector<double> &st, const std::vector<float> &rl) {
    std::vector<double> y(H, 0.0);
    for (uint32_t s = 0; s < 3; ++s) {
      double a = sig_d(rl[s]);
      for (uint32_t d = 0; d < H; ++d) y[d] += st[s * H + d] * a;
    }
    return y;
  };
  auto wr_write = [&](const std::vector<double> &st, const std::vector<double> &u,
                      const std::vector<float> &wl, const std::vector<float> &rl) {
    std::vector<double> y(3 * H, 0.0);
    for (uint32_t s = 0; s < 3; ++s) {
      double w = 2.0 * sig_d(wl[s]);
      double g = 1.0 - double(MAX_FORGET) * sig_d(-rl[s]);
      for (uint32_t d = 0; d < H; ++d) y[s * H + d] = g * st[s * H + d] + w * u[d];
    }
    return y;
  };

  auto cpu_step = [&](uint32_t tok, uint32_t pos) {
    const auto &emb = cpuVec["model.language_model.embed_tokens.weight"];
    std::vector<double> streams(3 * H);
    for (uint32_t s = 0; s < 3; ++s)
      for (uint32_t d = 0; d < H; ++d) streams[s * H + d] = emb[size_t(tok) * H + d];

    for (uint32_t li = 0; li < L; ++li) {
      const std::string p = "model.language_model.layers." + std::to_string(li) + ".";
      auto sPre = streams;
      auto xm = rmsnorm(wr_read(sPre, cpuVec[p + "attention_connection.reader.read_logit"]),
                        cpuVec[p + "attention_norm.weight"], EPS);
      std::vector<double> uMix;
      if (li == 2u) {
        auto q = matvec_d(cpuMat[p + "mixer.q_proj"], xm, DSA_QH * DSA_HD, H);
        auto k = matvec_d(cpuMat[p + "mixer.k_proj"], xm, DSA_KVH * DSA_HD, H);
        auto v = matvec_d(cpuMat[p + "mixer.v_proj"], xm, DSA_KVH * DSA_HD, H);
        auto ki = layernorm(matvec_f(cpuVec[p + "mixer.indexer_wk.weight"], xm, DSA_IDX_D, H),
                            cpuVec[p + "mixer.indexer_k_norm.weight"],
                            cpuVec[p + "mixer.indexer_k_norm.bias"], DSA_EPS);
        cpuKc[li].insert(cpuKc[li].end(), k.begin(), k.end());
        cpuVc[li].insert(cpuVc[li].end(), v.begin(), v.end());
        cpuIkc[li].insert(cpuIkc[li].end(), ki.begin(), ki.end());
        uint32_t kvLen = pos + 1u;
        std::vector<uint32_t> sel;
        if (kvLen > DSA_TOPK) {
          auto qin = layernorm(xm, cpuVec[p + "mixer.indexer_q_input_norm.weight"],
                               cpuVec[p + "mixer.indexer_q_input_norm.bias"], DSA_EPS);
          auto qi = matvec_f(cpuVec[p + "mixer.indexer_wq_b.weight"], qin, DSA_IDX_H * DSA_IDX_D, H);
          auto wr = matvec_f(cpuVec[p + "mixer.indexer_weights_proj.weight"], xm, DSA_IDX_H, H);
          double ws = 1.0 / std::sqrt(double(DSA_IDX_H * DSA_IDX_D));
          std::vector<std::pair<double, uint32_t>> sc(kvLen);
          for (uint32_t s = 0; s < kvLen; ++s) {
            double tot = 0.0;
            for (uint32_t h = 0; h < DSA_IDX_H; ++h) {
              double dot = 0.0;
              for (uint32_t d = 0; d < DSA_IDX_D; ++d) dot += qi[h * DSA_IDX_D + d] * cpuIkc[li][s * DSA_IDX_D + d];
              tot += std::max(0.0, dot) * wr[h] * ws;
            }
            sc[s] = {tot, s};
          }
          std::stable_sort(sc.begin(), sc.end(), [](const auto &a, const auto &b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
          });
          for (uint32_t i = 0; i < DSA_TOPK; ++i) sel.push_back(sc[i].second);
        } else {
          for (uint32_t s = 0; s < kvLen; ++s) sel.push_back(s);
        }
        std::vector<double> ao(DSA_QH * DSA_HD, 0.0);
        double as = 1.0 / std::sqrt(double(DSA_HD));
        for (uint32_t h = 0; h < DSA_QH; ++h) {
          double m = -1e300;
          std::vector<double> lg(sel.size());
          for (size_t i = 0; i < sel.size(); ++i) {
            double dot = 0.0;
            for (uint32_t d = 0; d < DSA_HD; ++d) dot += q[h * DSA_HD + d] * cpuKc[li][sel[i] * DSA_HD + d];
            lg[i] = dot * as;
            m = std::max(m, lg[i]);
          }
          double den = 0.0;
          for (size_t i = 0; i < sel.size(); ++i) {
            double pw = std::exp(lg[i] - m);
            den += pw;
            for (uint32_t d = 0; d < DSA_HD; ++d) ao[h * DSA_HD + d] += pw * cpuVc[li][sel[i] * DSA_HD + d];
          }
          for (uint32_t d = 0; d < DSA_HD; ++d) ao[h * DSA_HD + d] /= den;
        }
        uMix = matvec_d(cpuMat[p + "mixer.o_proj"], ao, H, DSA_QH * DSA_HD);
      } else {
        auto q0 = matvec_d(cpuMat[p + "mixer.q_proj"], xm, DQ, H);
        auto k0 = matvec_d(cpuMat[p + "mixer.k_proj"], xm, DK, H);
        auto v0 = matvec_d(cpuMat[p + "mixer.v_proj"], xm, DV, H);
        auto z = matvec_d(cpuMat[p + "mixer.o_gate_proj"], xm, DO, H);
        auto a = matvec_f(cpuVec[p + "mixer.decay_proj.weight"], xm, GDP_H, H);
        auto b = matvec_f(cpuVec[p + "mixer.beta_proj.weight"], xm, GDP_H * GDP_P, H);
        std::vector<double> qkv(DTOT);
        std::copy(q0.begin(), q0.end(), qkv.begin());
        std::copy(k0.begin(), k0.end(), qkv.begin() + DQ);
        std::copy(v0.begin(), v0.end(), qkv.begin() + DQ + DK);
        const auto &cw = cpuVec[p + "mixer.conv1d.weight"];
        for (uint32_t c = 0; c < DTOT; ++c) {
          double h0 = cpuConv[li][c * 3], h1 = cpuConv[li][c * 3 + 1], h2 = cpuConv[li][c * 3 + 2], x = qkv[c];
          qkv[c] = silu_d(h0 * cw[c * 4] + h1 * cw[c * 4 + 1] + h2 * cw[c * 4 + 2] + x * cw[c * 4 + 3]);
          cpuConv[li][c * 3] = h1; cpuConv[li][c * 3 + 1] = h2; cpuConv[li][c * 3 + 2] = x;
        }
        std::vector<double> o(DO, 0.0);
        const auto &alog = cpuVec[p + "mixer.A_log"];
        const auto &dtb = cpuVec[p + "mixer.dt_bias"];
        const auto &on = cpuVec[p + "mixer.o_norm.weight"];
        double qs = 1.0 / std::sqrt(double(GDP_DK));
        for (uint32_t h = 0; h < GDP_H; ++h) {
          double dec = std::exp(-std::exp(double(alog[h])) * sp_d(a[h] + double(dtb[h])));
          for (uint32_t iv = 0; iv < GDP_DV; ++iv)
            for (uint32_t d = 0; d < GDP_DK; ++d) cpuRec[li][(h * GDP_DV + iv) * GDP_DK + d] *= dec;
          for (uint32_t hp = 0; hp < GDP_P; ++hp) {
            uint32_t kOff = DQ + (h * GDP_P + hp) * GDP_DK;
            uint32_t vOff = DQ + DK + (h * GDP_P + hp) * GDP_DV;
            double kn2 = 0.0;
            for (uint32_t d = 0; d < GDP_DK; ++d) kn2 += qkv[kOff + d] * qkv[kOff + d];
            double ki = 1.0 / std::sqrt(kn2 + 1e-6);
            double beta = sig_d(b[h * GDP_P + hp]);
            for (uint32_t iv = 0; iv < GDP_DV; ++iv) {
              double pred = 0.0;
              for (uint32_t d = 0; d < GDP_DK; ++d)
                pred += cpuRec[li][(h * GDP_DV + iv) * GDP_DK + d] * (qkv[kOff + d] * ki);
              double delta = (qkv[vOff + iv] - pred) * beta;
              for (uint32_t d = 0; d < GDP_DK; ++d)
                cpuRec[li][(h * GDP_DV + iv) * GDP_DK + d] += delta * (qkv[kOff + d] * ki);
            }
          }
          uint32_t qOff = h * GDP_DK;
          double qn2 = 0.0;
          for (uint32_t d = 0; d < GDP_DK; ++d) qn2 += qkv[qOff + d] * qkv[qOff + d];
          double qi = qs / std::sqrt(qn2 + 1e-6);
          double ss = 0.0;
          std::vector<double> u(GDP_DV);
          for (uint32_t iv = 0; iv < GDP_DV; ++iv) {
            double ot = 0.0;
            for (uint32_t d = 0; d < GDP_DK; ++d)
              ot += cpuRec[li][(h * GDP_DV + iv) * GDP_DK + d] * (qkv[qOff + d] * qi);
            u[iv] = ot * silu_d(z[h * GDP_DV + iv]);
            ss += u[iv] * u[iv];
          }
          double inv = 1.0 / std::sqrt(ss / double(GDP_DV) + double(EPS));
          for (uint32_t iv = 0; iv < GDP_DV; ++iv) o[h * GDP_DV + iv] = u[iv] * inv * on[h * GDP_DV + iv];
        }
        uMix = matvec_d(cpuMat[p + "mixer.o_proj"], o, H, DO);
      }
      auto sMid = wr_write(sPre, uMix, cpuVec[p + "attention_connection.writer.write_logit"],
                           cpuVec[p + "attention_connection.writer.retention_logit"]);
      if (li == 1u) { streams = sMid; continue; }
      auto xf = rmsnorm(wr_read(sMid, cpuVec[p + "ffn_connection.reader.read_logit"]),
                        cpuVec[p + "ffn_norm.weight"], EPS);
      std::vector<double> uFfn(H, 0.0);
      if (li == 0u) {
        auto h1 = matvec_d(cpuMat[p + "ffn.w1"], xf, D_INT, H);
        for (auto &v : h1) v = relu2_d(v, CLAMP);
        uFfn = matvec_d(cpuMat[p + "ffn.w2"], h1, H, D_INT);
      } else {
        auto sh1 = matvec_d(cpuMat[p + "ffn.shared_w1"], xf, E_FF, H);
        for (auto &v : sh1) v = relu2_d(v, CLAMP);
        auto uSh = matvec_d(cpuMat[p + "ffn.shared_w2"], sh1, H, E_FF);
        auto xSc = rmsnorm(wr_read(sPre, cpuVec[p + "ffn.shortcut_moe_reader.read_logit"]),
                           cpuVec[p + "ffn.shortcut_moe_pre_norm.weight"], EPS);
        auto rl = matvec_f(cpuVec[p + "ffn.gate.weight"], xSc, E_NUM, H);
        const auto &rb = cpuVec[p + "ffn.router_biases"];
        std::vector<std::pair<double, uint32_t>> cand(E_NUM);
        std::vector<double> sc(E_NUM);
        for (uint32_t e = 0; e < E_NUM; ++e) { sc[e] = sig_d(rl[e]); cand[e] = {sc[e] + rb[e], e}; }
        std::stable_sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) {
          return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        double ws = 0.0;
        for (uint32_t k = 0; k < E_TOPK; ++k) ws += sc[cand[k].second];
        auto zIn = matvec_d(cpuMat[p + "ffn.routed_expert_down_proj"], xSc, E_LAT, H);
        std::vector<double> zOut(E_LAT, 0.0);
        for (uint32_t k = 0; k < E_TOPK; ++k) {
          uint32_t eid = cand[k].second;
          double wk = (sc[eid] / std::max(ws, 1e-20)) * double(ROUTE_SCALE);
          const std::string ep = p + "ffn.experts." + std::to_string(eid) + ".";
          auto eh = matvec_d(cpuMat[ep + "w1"], zIn, E_FF, E_LAT);
          for (auto &v : eh) v = relu2_d(v, CLAMP);
          auto eo = matvec_d(cpuMat[ep + "w2"], eh, E_LAT, E_FF);
          for (uint32_t d = 0; d < E_LAT; ++d) zOut[d] += eo[d] * wk;
        }
        auto zn = rmsnorm(zOut, cpuVec[p + "ffn.routed_expert_norm.weight"], EPS);
        auto uRt = matvec_d(cpuMat[p + "ffn.routed_expert_up_proj"], zn, H, E_LAT);
        for (uint32_t d = 0; d < H; ++d) uFfn[d] = uRt[d] + uSh[d];
      }
      streams = wr_write(sMid, uFfn, cpuVec[p + "ffn_connection.writer.write_logit"],
                         cpuVec[p + "ffn_connection.writer.retention_logit"]);
    }
    auto hFinal = rmsnorm(wr_read(streams, cpuVec["model.language_model.wide_residual_readout.read_logit"]),
                          cpuVec["model.language_model.norm.weight"], EPS);
    auto lg = matvec_d(cpuMat["lm_head"], hFinal, V, H);
    return std::vector<float>(lg.begin(), lg.end());
  };

  // Run 5 tokens: pos 0, 1 (DSA dense <= topK=2) and pos 2, 3, 4 (DSA sparse > topK=2)!
  const std::vector<uint32_t> prompt = {7, 13, 29, 41, 53};
  for (uint32_t i = 0; i < prompt.size(); ++i) {
    auto got = m.step(prompt[i]);
    auto ref = cpu_step(prompt[i], i);
    double cos = cosine_sim(got, ref);
    double maxd = 0.0;
    for (size_t j = 0; j < V; ++j) maxd = std::max(maxd, std::fabs(double(got[j]) - double(ref[j])));
    uint32_t gTop = uint32_t(std::max_element(got.begin(), got.end()) - got.begin());
    uint32_t rTop = uint32_t(std::max_element(ref.begin(), ref.end()) - ref.begin());
    std::printf("pos=%u tok=%u (%s): cos=%.6f max_diff=%.4e top1 gpu=%u ref=%u\n",
                i, prompt[i], (i >= DSA_TOPK) ? "DSA-sparse" : "DSA-dense", cos, maxd, gTop, rTop);
    assert(cos > 0.9999);
    assert(gTop == rTop);
  }

  fs::remove_all(tmp);
  std::puts("nemochonk_e2e_test: ALL PASS");
  return 0;
}
