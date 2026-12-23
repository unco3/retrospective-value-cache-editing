"""Unit tests for Phase 1.6 extensions: tail masks, head-selective attention bias, and Q1/Q2 decomposition."""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from phase15.data_utils import load_archived_cases, load_token_map
from phase15.model_io import Qwen7BEngine, build_attention_mask
from phase15.run_phase16 import build_extended_position_metadata


class TestPhase16Extensions(unittest.TestCase):
    def test_tail_and_item_tail_metadata(self):
        cases = load_archived_cases()
        tmap = load_token_map()
        meta = build_extended_position_metadata(cases, tmap)
        for c in range(16):
            item_m = meta["scope_masks"]["item"][c]
            tail_m = meta["scope_masks"]["tail"][c]
            it_m = meta["scope_masks"]["item_tail"][c]
            name_m = meta["scope_masks"]["name"][c]
            self.assertFalse((item_m & tail_m).any())
            self.assertFalse((name_m & tail_m).any())
            np.testing.assert_array_equal(it_m, item_m | tail_m)
            self.assertGreater(int(tail_m.sum()), 0)

    @torch.inference_mode()
    def test_head_selective_attention_mask(self):
        cfg = Qwen2Config(
            hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=2, vocab_size=128, intermediate_size=64,
            attn_implementation="sdpa", tie_word_embeddings=False,
        )
        model = Qwen2ForCausalLM(cfg).bfloat16().eval()
        eng = Qwen7BEngine.from_model(model, labels=[22, 23, 24, 25], device="cpu")
        cases = [
            dict(prefix=[1, 2, 3, 4, 5, 6, 7], p_end=5, memos=[[10, 11, 9]], positions=[1, 2, 4], question=[19, 20, 21]),
            dict(prefix=[1, 2, 3, 4, 5, 8, 7], p_end=5, memos=[[10, 11, 9]], positions=[1, 2, 4], question=[19, 20, 21]),
        ]
        eng.compute_prefix_cache(cases)
        mask_4d, _ = build_attention_mask(
            batch=2, q_len=3, device=torch.device("cpu"), dtype=torch.bfloat16,
            past_len=7, visible=eng.p_ends, q_lens=[3, 3],
            attn_bias_indices=[[1], [1]], attn_bias_value=math.log(4.0),
            attn_bias_query_mode="last", num_heads=4, attn_bias_head_indices=[0, 2],
        )
        self.assertEqual(tuple(mask_4d.shape), (2, 4, 3, 10))
        # Selected heads 0, 2 have bias at q=2, key=1; unselected heads 1, 3 have 0
        self.assertAlmostEqual(float(mask_4d[0, 0, 2, 1]), math.log(4.0), places=2)
        self.assertAlmostEqual(float(mask_4d[0, 2, 2, 1]), math.log(4.0), places=2)
        self.assertEqual(float(mask_4d[0, 1, 2, 1]), 0.0)
        self.assertEqual(float(mask_4d[0, 3, 2, 1]), 0.0)
        # Blocked keys [5, 6] remain -inf across all heads
        self.assertTrue(torch.isinf(mask_4d[:, :, :, 5:7]).all())

        # End-to-end forward pass with head-selective bias
        res = eng.score_questions(
            cases, [[19, 20, 21], [19, 20, 21]], "EIM_off",
            attn_bias_indices=[[1], [1]], attn_bias_value=math.log(4.0),
            attn_bias_layers=[1], attn_bias_heads_by_layer={1: [0, 2]},
        )
        self.assertEqual(res["scores"].shape, (2, 4))
        np.testing.assert_array_equal(res["scores"][0], res["scores"][1])


if __name__ == "__main__":
    unittest.main()
