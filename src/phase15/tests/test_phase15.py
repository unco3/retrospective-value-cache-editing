"""Unit tests for Phase 1.5: positions, signs, masks, controls, symmetry, and FP32-vs-eager attention."""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from phase15.data_utils import (
    build_position_metadata,
    decompose_binding,
    load_archived_cases,
    load_archived_components,
    load_token_map,
    make_random_matched,
)
from phase15.model_io import Qwen7BEngine, build_attention_mask, compute_layer_attention_fp32


class TestArchivedDataAndDecomposition(unittest.TestCase):
    def test_binding_decomposition_and_symmetry(self):
        comps, norms = load_archived_components(layers=28)
        self.assertEqual(comps.shape[0], 28)
        self.assertEqual(comps.shape[1], 16)
        self.assertEqual(comps.shape[2], 4)
        self.assertTrue(np.isfinite(comps).all())
        self.assertTrue(np.array_equal(norms[:, 0::2], norms[:, 1::2]))

        B, F_case, S_case = decompose_binding(comps)
        np.testing.assert_allclose(S_case + F_case, B, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(F_case[:, 0::2], -F_case[:, 1::2], atol=1e-6)
        np.testing.assert_allclose(S_case[:, 0::2], S_case[:, 1::2], atol=1e-6)

    def test_token_map_and_symmetric_highlights(self):
        cases = load_archived_cases()
        tmap = load_token_map()
        meta = build_position_metadata(cases, tmap)
        for w in range(8):
            c0, c1 = 2 * w, 2 * w + 1
            for mode in ("none", "item", "name", "control_item", "control_name"):
                self.assertEqual(
                    meta["highlight_prefix_indices"][mode][c0],
                    meta["highlight_prefix_indices"][mode][c1],
                )
            self.assertGreater(len(meta["highlight_prefix_indices"]["item"][c0]), 0)
            self.assertGreater(len(meta["highlight_prefix_indices"]["name"][c0]), 0)
            # Item and control_item must be disjoint
            self.assertTrue(
                set(meta["highlight_prefix_indices"]["item"][c0]).isdisjoint(
                    set(meta["highlight_prefix_indices"]["control_item"][c0])
                )
            )


class TestTinyQwen2Pipeline(unittest.TestCase):
    def _make_tiny(self, attn_impl: str = "sdpa"):
        torch.manual_seed(42)
        cfg = Qwen2Config(
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=4,
            vocab_size=128,
            intermediate_size=64,
            attn_implementation=attn_impl,
            tie_word_embeddings=False,
        )
        model = Qwen2ForCausalLM(cfg).bfloat16().eval()
        # Paired world (2 cases): identical prefix[:p_end] and question, different evidence token
        cases = [
            dict(
                prefix=[1, 2, 3, 4, 5, 6, 7],
                p_end=5,
                memos=[[10, 11, 9]],
                positions=[1, 2, 4],
                question=[19, 20, 21],
            ),
            dict(
                prefix=[1, 2, 3, 4, 5, 8, 7],
                p_end=5,
                memos=[[10, 11, 9]],
                positions=[1, 2, 4],
                question=[19, 20, 21],
            ),
        ]
        cats = [
            {
                "in_E_item": [1],
                "in_E_name": [2],
                "in_E_rest": [4],
                "other_item": [],
                "other_name": [],
                "other_rest": [],
                "header_nl": [0, 3],
                "evidence_inst": [5, 6],
            }
            for _ in range(2)
        ]
        return cfg, model, cases, cats

    @torch.inference_mode()
    def test_zero_edit_restoration_order_and_eim_symmetry(self):
        _, model, cases, cats = self._make_tiny("sdpa")
        eng = Qwen7BEngine.from_model(model, labels=[22, 23, 24, 25], device="cpu")
        eng.compute_prefix_cache(cases)
        q_ids = [c["question"] for c in cases]

        # 1. BASE vs alpha=0 exact equality
        base_m = eng.score_questions(cases, q_ids, "M_off")
        zero_d = {2: torch.zeros((2, 3, 2, 8), dtype=torch.float32)}
        zero_m = eng.score_questions(cases, q_ids, "M_off", layer_deltas=zero_d)
        np.testing.assert_array_equal(base_m["scores"], zero_m["scores"])

        # 2. EIM_off BASE exact pair equality
        base_e = eng.score_questions(cases, q_ids, "EIM_off", collect_attn=True, category_prefix_indices=cats)
        np.testing.assert_array_equal(base_e["scores"][0], base_e["scores"][1])
        # Blocked attention must be strictly 0
        for rec in base_e["attn_layers"]:
            self.assertEqual(rec["blocked_max"], 0.0)

        # 3. Cache restoration & unrelated position invariance
        v_before = eng.prefix_cache[2][1].clone()
        d_raw = torch.randn((1, 3, 2, 8), dtype=torch.float32) * 0.5
        # Only edit position index 0 (prefix index 1), keep others 0
        d_raw[:, 1:, :, :] = 0.0
        f_plus = torch.cat([d_raw, -d_raw], dim=0)
        f_minus = -f_plus
        r_plus = eng.score_questions(cases, q_ids, "EIM_off", layer_deltas={2: f_plus})
        r_minus = eng.score_questions(cases, q_ids, "EIM_off", layer_deltas={2: f_minus})
        # Prefix cache must be untouched (restoration)
        torch.testing.assert_close(eng.prefix_cache[2][1], v_before)

        # 4. EIM_off algebraic symmetry check for F:
        # variant 0 with +F equals variant 1 with -F (since prefix[:p_end], Q, mask are identical)
        np.testing.assert_allclose(r_plus["scores"][0], r_minus["scores"][1], atol=1e-5)
        np.testing.assert_allclose(r_plus["scores"][1], r_minus["scores"][0], atol=1e-5)

        # 5. EIM_off algebraic symmetry check for S:
        # both variants receive +S, so scores[0] == scores[1] -> d(world) cancels to 0
        s_plus = torch.cat([d_raw, d_raw], dim=0)
        s_minus = -s_plus
        rs_p = eng.score_questions(cases, q_ids, "EIM_off", layer_deltas={2: s_plus})
        rs_m = eng.score_questions(cases, q_ids, "EIM_off", layer_deltas={2: s_minus})
        np.testing.assert_array_equal(rs_p["scores"][0], rs_p["scores"][1])
        np.testing.assert_array_equal(rs_m["scores"][0], rs_m["scores"][1])
        # If gold=(0,1), foil=(1,0), world-averaged d must be 0
        m_p = np.array([rs_p["scores"][0, 0] - rs_p["scores"][0, 1], rs_p["scores"][1, 1] - rs_p["scores"][1, 0]])
        m_m = np.array([rs_m["scores"][0, 0] - rs_m["scores"][0, 1], rs_m["scores"][1, 1] - rs_m["scores"][1, 0]])
        self.assertAlmostEqual(float((m_p - m_m).mean()), 0.0, places=6)

        # 6. Condition order invariance (running after edits reproduces BASE identically)
        base_e_again = eng.score_questions(cases, q_ids, "EIM_off")
        np.testing.assert_array_equal(base_e["scores"], base_e_again["scores"])

    @torch.inference_mode()
    def test_fp32_attention_matches_eager_and_bias_increases_mass(self):
        _, model, cases, cats = self._make_tiny("eager")
        eng = Qwen7BEngine.from_model(model, labels=[22, 23, 24, 25], device="cpu")
        eng.compute_prefix_cache(cases)
        q_ids = [c["question"] for c in cases]

        # Compare compute_layer_attention_fp32 against eager layer output_attentions=True
        qi = torch.tensor(q_ids, dtype=torch.long)
        xq = eng.embed_weight[qi]
        offsets = eng.prefix_lens + eng.memo_lens
        visible = eng.p_ends
        k0, v0 = eng.prefix_cache[0]
        mask_4d, _ = build_attention_mask(
            batch=2,
            q_len=3,
            device=torch.device("cpu"),
            dtype=xq.dtype,
            past_len=k0.size(2),
            visible=visible,
            q_lens=[3, 3],
            attn_bias_indices=[[1], [1]],
            attn_bias_value=math.log(4.0),
            attn_bias_query_mode="last",
        )
        w_fp32 = compute_layer_attention_fp32(eng.layers[0], xq, eng.rope, offsets, k0, mask_4d)

        # Run eager self_attn directly
        pos = offsets[:, None] + torch.arange(3)
        from phase15.model_io import LayerKV
        cache = LayerKV((k0, v0))
        _, w_eager = eng.layers[0].self_attn(
            hidden_states=eng.layers[0].input_layernorm(xq),
            position_embeddings=eng.rope(xq, pos),
            attention_mask=mask_4d,
            past_key_values=cache,
            output_attentions=True,
        )
        torch.testing.assert_close(w_fp32, w_eager.float(), atol=5e-3, rtol=5e-3)

        # Verify additive bias increases attention mass on target key [1] and keeps blocked mass 0
        no_bias = eng.score_questions(cases, q_ids, "EIM_off", collect_attn=True, category_prefix_indices=cats)
        with_bias = eng.score_questions(
            cases,
            q_ids,
            "EIM_off",
            attn_bias_indices=[[1], [1]],
            attn_bias_value=math.log(4.0),
            attn_bias_query_mode="last",
            collect_attn=True,
            category_prefix_indices=cats,
        )
        self.assertGreater(
            with_bias["attn_layers"][0]["cats_total"]["in_E_item"],
            no_bias["attn_layers"][0]["cats_total"]["in_E_item"],
        )
        for rec in with_bias["attn_layers"]:
            self.assertEqual(rec["blocked_max"], 0.0)

    def test_random_matched_norm_and_pair_sharing(self):
        t = torch.randn(4, 5, 2, 8)
        r = make_random_matched(t, seed=1223, layer=15)
        torch.testing.assert_close(
            r.flatten(-2).norm(dim=-1),
            t.flatten(-2).norm(dim=-1),
            atol=1e-5,
            rtol=1e-5,
        )
        # Same unit direction within paired world
        u0 = r[0] / r[0].flatten(-2).norm(dim=-1)[..., None, None].clamp_min(1e-12)
        u1 = r[1] / r[1].flatten(-2).norm(dim=-1)[..., None, None].clamp_min(1e-12)
        torch.testing.assert_close(u0, u1, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
