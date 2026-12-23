"""Unit tests for Phase 2: zero-overlap paraphrases, word-order roles, SVD projection, and tiny-Qwen2 replay."""
from __future__ import annotations

import unittest

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from phase15.model_io import DEFAULT_MODEL_DIR, Qwen7BEngine
from phase2.replay_gpu import (
    extract_hadamard_on_gpu,
    extract_single_memo_deltas_on_gpu,
    fit_dev_lowrank_basis,
    project_out_basis,
)
from phase2.worlds import generate_phase2_worlds


class TestPhase2WorldsAndProjection(unittest.TestCase):
    def test_32_worlds_balance_and_paraphrase_disjoint(self):
        tok = AutoTokenizer.from_pretrained(str(DEFAULT_MODEL_DIR))
        cases, scopes, qs = generate_phase2_worlds(tok, n_worlds=8, seed=202602, word_order="A")
        self.assertEqual(len(cases), 16)
        adj = [cases[2 * w]["adjacent"] for w in range(8)]
        self.assertEqual(sum(adj), 4)
        for c in range(16):
            self.assertGreater(int(scopes["item"][c].sum()), 0)
            self.assertGreater(int(scopes["tail"][c].sum()), 0)
            self.assertGreater(int(scopes["name"][c].sum()), 0)
            np.testing.assert_array_equal(scopes["item_tail"][c], scopes["item"][c] | scopes["tail"][c])

    def test_word_order_b_roles(self):
        tok = AutoTokenizer.from_pretrained(str(DEFAULT_MODEL_DIR))
        cases, scopes, _ = generate_phase2_worlds(tok, n_worlds=4, seed=202603, word_order="B")
        self.assertEqual(len(cases), 8)
        for c in range(8):
            self.assertGreater(int(scopes["item"][c].sum()), 0)
            self.assertGreater(int(scopes["pred_mid"][c].sum()), 0)
            self.assertGreater(int(scopes["name"][c].sum()), 0)
            self.assertGreater(int(scopes["tail_end"][c].sum()), 0)
            # In Order B, item appears BEFORE name
            item_pos = np.where(scopes["item"][c])[0]
            name_pos = np.where(scopes["name"][c])[0]
            self.assertLess(int(item_pos[0]), int(name_pos[0]))

    def test_dev_lowrank_basis_orthogonality(self):
        basis = fit_dev_lowrank_basis([11, 15], rank=8)
        for l in (11, 15):
            U = basis[l]  # [4, 128, 8]
            self.assertEqual(U.shape, (4, 128, 8))
            for h in range(4):
                gram = U[h].T @ U[h]
                np.testing.assert_allclose(gram, np.eye(8), atol=1e-5)
        # Projection removes components in span(U)
        fake = {l: np.random.randn(2, 5, 4, 128).astype(np.float32) for l in (11, 15)}
        proj = project_out_basis(fake, basis)
        for l in (11, 15):
            overlap = np.einsum("cnhd,hdr->cnhr", proj[l], basis[l])
            np.testing.assert_allclose(overlap, 0.0, atol=1e-5)

    @torch.inference_mode()
    def test_tiny_gpu_replay_extraction(self):
        torch.manual_seed(7)
        cfg = Qwen2Config(
            hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=4, vocab_size=128, intermediate_size=64,
            attn_implementation="sdpa", tie_word_embeddings=False,
        )
        model = Qwen2ForCausalLM(cfg).bfloat16().eval()
        eng = Qwen7BEngine.from_model(model, labels=[22, 23, 24, 25], device="cpu")
        cases = [
            dict(
                prefix=[1, 2, 3, 4, 5, j, 7], p_end=5, r_start=1,
                positions=[1, 2, 4], replay=[2, 3, 4, 5],
                memos=[[a, b, 9] for a, b in [(10, 11), (12, 13), (14, 15), (16, 17)]],
                memos_orig=[[a, b, 9] for a, b in [(10, 11), (12, 13), (14, 15), (16, 17)]],
            )
            for j in (6, 8)
        ]
        eng.compute_prefix_cache(cases)
        ext = extract_hadamard_on_gpu(eng, cases, "memos_orig", active_layers=[0, 2], chunk_cases=2)
        self.assertFalse(np.any(ext["B"][0]))
        self.assertTrue(np.any(ext["B"][2]))
        np.testing.assert_allclose(ext["S"][2] + ext["F"][2], ext["B"][2], atol=1e-5)

        single = extract_single_memo_deltas_on_gpu(eng, cases, [[10, 11, 9], [10, 11, 9]], active_layers=[2], chunk_cases=2)
        np.testing.assert_allclose(single[2], ext["C1_raw"][2], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
