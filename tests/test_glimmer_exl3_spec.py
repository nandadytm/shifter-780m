import json
import math
import pathlib
import unittest

MODEL_DIR = pathlib.Path("/media-pool/models/muse-glimmer-1.5-exl3-2.5bpw")
REPO_DIR = pathlib.Path("/media-pool/shifter-780m/src")


class TestGlimmerExl3Phase0Gate(unittest.TestCase):
    def test_baseline_build_and_rollback_artifacts_present(self):
        for rel in (
            "build/engine",
            "build/engine.orig",
            "build/spv/.stamp",
            "build/spv/exl3_gemv.spv",
            "build/spv/exl3_gemm.spv",
            "build/spv/inkling_softcap.spv",
            "build/spv/attn_dec.spv",
            "build/spv/attn_fa.spv",
        ):
            p = REPO_DIR / rel
            self.assertTrue(p.exists(), f"missing {p}")
            if not rel.endswith(".stamp"):
                self.assertGreater(p.stat().st_size, 0, f"empty {p}")

    def test_glimmer_config_matches_reference_math_spec(self):
        cfg = json.loads((MODEL_DIR / "config.json").read_text())
        self.assertEqual(cfg["model_type"], "muse_glimmer")
        self.assertEqual(cfg["quantization_config"]["quant_method"], "exl3")
        self.assertEqual(cfg["quantization_config"]["codebook"], "mul1")
        self.assertEqual(cfg["quantization_config"]["head_bits"], 6)

        tc = cfg["text_config"]
        self.assertEqual(tc["hidden_size"], 6656)
        self.assertEqual(tc["intermediate_size"], 19968)
        self.assertEqual(tc["num_hidden_layers"], 52)
        self.assertEqual(tc["num_attention_heads"], 32)
        self.assertEqual(tc["num_key_value_heads"], 2)
        self.assertEqual(tc["head_dim"], 128)
        self.assertEqual(tc["vocab_size"], 202048)
        self.assertEqual(tc["sliding_window"], 2048)
        self.assertEqual(tc["final_logit_softcapping"], 20.0)
        self.assertAlmostEqual(tc["output_multiplier"], 1.0 / math.sqrt(26.0), places=12)
        self.assertAlmostEqual(tc["qk_scale_factor"], 3.87, places=6)
        self.assertAlmostEqual(tc["rms_norm_eps"], 1e-5, places=12)
        self.assertFalse(tc["tie_word_embeddings"])

        # 3:1 SWA (RoPE 500k) vs full_attention (NoPE theta=0)
        for i in range(52):
            if i % 4 == 3:
                self.assertEqual(tc["layer_types"][i], "full_attention")
                self.assertEqual(tc["layer_rope_theta"][i], 0)
            else:
                self.assertEqual(tc["layer_types"][i], "sliding_attention")
                self.assertEqual(tc["layer_rope_theta"][i], 500000.0)

    def test_index_contains_all_52_dense_exl3_layers_when_present(self):
        idx_path = MODEL_DIR / "model.safetensors.index.json"
        if not idx_path.exists():
            self.skipTest("model.safetensors.index.json still downloading")
        wm = json.loads(idx_path.read_text())["weight_map"]
        self.assertIn("model.language_model.embed_tokens.weight", wm)
        self.assertIn("model.language_model.norm.weight", wm)
        for suf in ("mul1", "suh", "svh", "trellis"):
            self.assertIn(f"lm_head.{suf}", wm)
        projs = (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "self_attn.gate_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
        norms = (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        )
        for i in range(52):
            base = f"model.language_model.layers.{i}"
            for n in norms:
                self.assertIn(f"{base}.{n}", wm)
            for pr in projs:
                for suf in ("mul1", "suh", "svh", "trellis"):
                    self.assertIn(f"{base}.{pr}.{suf}", wm)


if __name__ == "__main__":
    unittest.main()