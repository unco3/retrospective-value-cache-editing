"""Phase 4-E: Qwen2.5-7B L16 H0 Necessity/Sufficiency, Intra-Head Double Dissociation, Position Integration (200 fresh worlds) + Llama-3.1-8B L12..15 32-Head Scan."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from phase15.data_utils import HANDOFF_ROOT
from phase15.model_io import DEFAULT_MODEL_DIR, Qwen7BEngine
from phase15.run_all import get_vram_peak_mb, reset_vram_peak, write_csv, write_json
from phase2.llama_engine import DEFAULT_LLAMA_DIR, Llama8BEngine
from phase2.replay_gpu import (
    extract_single_memo_deltas_on_gpu,
    fit_dev_lowrank_basis,
    generate_self_memos_greedy,
    project_out_basis,
)
from phase2.run_phase2 import _score_batched, load_full_lm_head
from phase2.run_phase25 import build_last_k_masks
from phase2.run_phase3b_confirm import compute_world_metrics, paired_test
from phase2.run_phase4b_llama_en import generate_en_llama_worlds
from phase2.run_phase4d_qwen_hub import make_single_kv_head_delta
from phase2.stats import bootstrap_ci_mean, sign_flip_p_value_fast
from phase2.worlds import generate_phase2_worlds


def make_head_masked_reweighted(
    d_raw: Dict[int, np.ndarray],
    d_perp: Dict[int, np.ndarray],
    scope_masks: List[np.ndarray],
    head_map: Dict[int, Sequence[int]],
    alpha: float,
    beta: float,
    random_seed: Optional[int] = None,
) -> Tuple[Dict[int, torch.Tensor], float]:
    """
    Build {layer: delta [n_cases, N, H, D]} editing ONLY the specified (layer -> list of kv_heads)
    and scoped token positions, with alpha*D_par + beta*D_perp (or matched-norm random if random_seed is set).
    """
    n_cases = len(scope_masks)
    out = {}
    sq = 0.0
    for l, heads in head_map.items():
        if not heads:
            continue
        raw_l = d_raw[l]
        perp_l = d_perp[l]
        par_l = raw_l - perp_l
        comb = np.zeros_like(raw_l, dtype=np.float32)
        if random_seed is None:
            for h in heads:
                comb[:, :, h, :] = (alpha * par_l[:, :, h, :] + beta * perp_l[:, :, h, :]).astype(np.float32)
        else:
            rng = np.random.default_rng(random_seed + l * 31)
            for h in heads:
                ref = raw_l[:, :, h, :] * alpha
                noise = rng.standard_normal(ref.shape).astype(np.float32)
                nn = np.linalg.norm(noise, axis=-1, keepdims=True)
                rn = np.linalg.norm(ref, axis=-1, keepdims=True)
                comb[:, :, h, :] = (noise / np.maximum(nn, 1e-12)) * rn
        t = torch.from_numpy(comb)
        for c in range(n_cases):
            m = scope_masks[c]
            n_pos = len(m)
            if not m.all():
                t[c, :n_pos] *= torch.from_numpy(m).view(n_pos, 1, 1)
            if n_pos < t.shape[1]:
                t[c, n_pos:] = 0.0
            sq += float(t[c, :n_pos].float().square().sum().item())
        out[l] = t
    return out, math.sqrt(sq)


def run_qwen_head_dissection(out_dir: Path, n_worlds: int, block_worlds: int, seed: int, device: str):
    t0 = time.monotonic()
    reset_vram_peak()
    print(f"=== Part 1: Qwen2.5-7B L16 H0 Dissection ({n_worlds} Fresh Worlds, seed={seed}) ===", flush=True)

    engine, tok = Qwen7BEngine.from_pretrained_dir(DEFAULT_MODEL_DIR, device=device, attn_implementation="sdpa")
    lm_head_full = load_full_lm_head(DEFAULT_MODEL_DIR, device)
    l_win = [16, 17, 18, 19]
    basis_r16 = fit_dev_lowrank_basis(l_win, rank=16)

    all_cases, all_scopes, all_qs = generate_phase2_worlds(tok, n_worlds=n_worlds, seed=seed, word_order="A")
    all_scopes["last2"] = build_last_k_masks(all_cases, 2)
    all_scopes["last1"] = build_last_k_masks(all_cases, 1)

    h_full = {16: [0, 1, 2, 3], 17: [0, 1, 2, 3], 18: [0, 1, 2, 3], 19: [0, 1, 2, 3]}
    h_minus_h0 = {16: [1, 2, 3], 17: [0, 1, 2, 3], 18: [0, 1, 2, 3], 19: [0, 1, 2, 3]}
    h_minus_2 = {16: [1, 2, 3], 17: [0, 1, 2], 18: [0, 1, 2, 3], 19: [0, 1, 2, 3]}
    h_l16h0 = {16: [0]}
    h_l17h3 = {17: [3]}
    h_2heads = {16: [0], 17: [3]}

    # (arm_name, head_map, scope_key, alpha, beta, rand_seed)
    moff_arms = [
        ("L16_19_full_1.36", h_full, "item_tail", 1.3622, 1.3622, None),
        ("L16_19_minus_L16H0", h_minus_h0, "item_tail", 1.3622, 1.3622, None),
        ("L16_19_minus_2heads", h_minus_2, "item_tail", 1.3622, 1.3622, None),
        ("L16_H0_raw_1.36", h_l16h0, "item_tail", 1.3622, 1.3622, None),
        ("L16_H0_raw_2.00", h_l16h0, "item_tail", 2.0, 2.0, None),
        ("L17_H3_raw_1.36", h_l17h3, "item_tail", 1.3622, 1.3622, None),
        ("two_heads_raw_1.36", h_2heads, "item_tail", 1.3622, 1.3622, None),
        ("two_heads_raw_2.00", h_2heads, "item_tail", 2.0, 2.0, None),
        ("L16_H0_random_1.36", h_l16h0, "item_tail", 1.3622, 1.3622, 202615),
        # Intra-head subspace decomposition INSIDE L16 H0!
        ("L16_H0_par_1.36", h_l16h0, "item_tail", 1.3622, 0.0, None),
        ("L16_H0_svd16_b2", h_l16h0, "item_tail", 0.0, 2.0, None),
        ("L16_H0_rw_1.36_2.0", h_l16h0, "item_tail", 1.3622, 2.0, None),
        # Position x Single-head integration on L16 H0
        ("L16_H0_pos_body", h_l16h0, "body", 1.3622, 1.3622, None),
        ("L16_H0_pos_item", h_l16h0, "item", 1.3622, 1.3622, None),
        ("L16_H0_pos_name", h_l16h0, "name", 1.3622, 1.3622, None),
        ("L16_H0_pos_last2", h_l16h0, "last2", 1.3622, 1.3622, None),
        ("L16_H0_pos_last1", h_l16h0, "last1", 1.3622, 1.3622, None),
    ]
    eim_arms = [
        ("L16_H0_raw_1.36", h_l16h0, "item_tail", 1.3622, 1.3622, None),
        ("L16_H0_par_1.36", h_l16h0, "item_tail", 1.3622, 0.0, None),
        ("L16_H0_svd16_b2", h_l16h0, "item_tail", 0.0, 2.0, None),
        ("L16_H0_rw_1.36_2.0", h_l16h0, "item_tail", 1.3622, 2.0, None),
    ]

    acc_store: Dict[str, Dict[str, List[np.ndarray]]] = {}
    l2_sq_store: Dict[str, float] = {}

    def add_m(key: str, m: dict):
        if key not in acc_store:
            acc_store[key] = {k: [] for k in m}
        for k, v in m.items():
            acc_store[key][k].append(v)

    n_blocks = (n_worlds + block_worlds - 1) // block_worlds
    for b_idx in range(n_blocks):
        w_lo = b_idx * block_worlds
        w_hi = min(w_lo + block_worlds, n_worlds)
        c_lo, c_hi = 2 * w_lo, 2 * w_hi
        cases = all_cases[c_lo:c_hi]
        sc_sub = {sk: sv[c_lo:c_hi] for sk, sv in all_scopes.items()}
        qs = {qk: {"q_ids": qv["q_ids"][c_lo:c_hi], "gold": qv["gold"][c_lo:c_hi], "foil": qv["foil"][c_lo:c_hi] if qv["foil"] is not None else None} for qk, qv in all_qs.items()}

        t_blk = time.monotonic()
        engine.compute_prefix_cache(cases)
        self_ids, _ = generate_self_memos_greedy(engine, tok, cases, lm_head_full, max_new_tokens=48)
        d_raw = extract_single_memo_deltas_on_gpu(engine, cases, self_ids, l_win, chunk_cases=16)
        d_perp16 = project_out_basis(d_raw, basis_r16)

        base = {}
        for mm in ("M_off", "EIM_off"):
            base[mm] = {
                "q1": [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], mm, batch_cases=32) for r in range(4)],
                "q2": [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], mm, batch_cases=32) for r in range(4)],
                "p1": _score_batched(engine, cases, qs["probe1"]["q_ids"], mm, batch_cases=32),
                "p2": _score_batched(engine, cases, qs["probe2"]["q_ids"], mm, batch_cases=32),
            }
            add_m(f"{mm}|BASE", compute_world_metrics(base[mm]["q1"], base[mm]["q2"], base[mm]["p1"], base[mm]["p2"], base[mm]["q1"], base[mm]["q2"], base[mm]["p1"], base[mm]["p2"], qs))

        for arm_name, hm, sk, a, b, rsd in moff_arms:
            d_ed, l2 = make_head_masked_reweighted(d_raw, d_perp16, sc_sub[sk], hm, a, b, rsd)
            l2_sq_store[arm_name] = l2_sq_store.get(arm_name, 0.0) + l2 * l2
            sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", d_ed, batch_cases=32)
            sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", d_ed, batch_cases=32)
            add_m(f"M_off|{arm_name}", compute_world_metrics(sq1, sq2, sp1, sp2, base["M_off"]["q1"], base["M_off"]["q2"], base["M_off"]["p1"], base["M_off"]["p2"], qs))

        for arm_name, hm, sk, a, b, rsd in eim_arms:
            d_ed, _ = make_head_masked_reweighted(d_raw, d_perp16, sc_sub[sk], hm, a, b, rsd)
            sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "EIM_off", d_ed, batch_cases=32) for r in range(4)]
            sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "EIM_off", d_ed, batch_cases=32) for r in range(4)]
            sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "EIM_off", d_ed, batch_cases=32)
            sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "EIM_off", d_ed, batch_cases=32)
            add_m(f"EIM_off|{arm_name}", compute_world_metrics(sq1, sq2, sp1, sp2, base["EIM_off"]["q1"], base["EIM_off"]["q2"], base["EIM_off"]["p1"], base["EIM_off"]["p2"], qs))

        print(f"  Qwen Block {b_idx+1}/{n_blocks} done in {time.monotonic()-t_blk:.1f}s", flush=True)

    merged = {k: {x: np.concatenate(v, axis=0) for x, v in d.items()} for k, d in acc_store.items()}
    np.savez_compressed(out_dir / "phase4e_qwen_world_arrays.npz", **{f"{k1}__{k2}": v for k1, d in merged.items() for k2, v in d.items()})

    s_rows = []
    for key, m in merged.items():
        mm, arm = key.split("|", 1)
        acc_d = m["w_acc"] - m["w_acc_b"]
        lo_a, hi_a = bootstrap_ci_mean(acc_d, n_boot=20000, seed=seed)
        d2g, g2d = int(m["w_d2g"].sum()), int(m["w_g2d"].sum())
        f2g, g2f = int(m["w_f2g"].sum()), int(m["w_g2f"].sum())
        s_rows.append({
            "mask": mm, "arm": arm,
            "l2_norm": round(math.sqrt(l2_sq_store.get(arm, 0.0)), 1),
            "avg_acc": float(m["w_acc"].mean()),
            "acc_delta": float(acc_d.mean()),
            "acc_ci95_lo": lo_a, "acc_ci95_hi": hi_a,
            "acc_p": sign_flip_p_value_fast(acc_d, n_perm=50000, seed=seed) if arm != "BASE" else 1.0,
            "rel_mean": float(m["w_rel"].mean()),
            "rel_p": sign_flip_p_value_fast(m["w_rel"], n_perm=50000, seed=seed) if arm != "BASE" else 1.0,
            "sal_shift": float(m["w_sal"].mean()),
            "net_dist": d2g - g2d, "dist_win_pct": round(d2g / max(d2g + g2d, 1) * 100.0, 1),
            "net_foil": f2g - g2f, "foil_win_pct": round(f2g / max(f2g + g2f, 1) * 100.0, 1),
            "p1_acc": float(m["w_p1_ok"].sum()) / (2 * n_worlds),
            "p2_acc": float(m["w_p2_ok"].sum()) / (2 * n_worlds),
        })
    write_csv(out_dir / "phase4e_qwen_200w_summary.csv", s_rows)

    M = lambda a: merged[f"M_off|{a}"]
    E = lambda a: merged[f"EIM_off|{a}"]
    tests = [
        # Sufficiency
        paired_test("E1a_Sufficiency: L16_H0_raw_1.36 - BASE", M("L16_H0_raw_1.36")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("E1b_Sufficiency: two_heads_raw_1.36 - BASE", M("two_heads_raw_1.36")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("E1c_Sufficiency: two_heads_raw_2.00 - L16_19_full_1.36", M("two_heads_raw_2.00")["w_acc"] - M("L16_19_full_1.36")["w_acc"]),
        paired_test("E1d_Sufficiency: L16_H0_raw_1.36 - L16_19_full_1.36", M("L16_H0_raw_1.36")["w_acc"] - M("L16_19_full_1.36")["w_acc"]),
        # Necessity (Knockout!)
        paired_test("E2a_Necessity: L16_19_full - L16_19_minus_L16H0", M("L16_19_full_1.36")["w_acc"] - M("L16_19_minus_L16H0")["w_acc"]),
        paired_test("E2b_Necessity: L16_19_minus_L16H0 - BASE", M("L16_19_minus_L16H0")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("E2c_Necessity: L16_19_minus_2heads - BASE", M("L16_19_minus_2heads")["w_acc"] - M("BASE")["w_acc"]),
        # Direction Specificity
        paired_test("E3_Direction: L16_H0_raw_1.36 - L16_H0_random_1.36", M("L16_H0_raw_1.36")["w_acc"] - M("L16_H0_random_1.36")["w_acc"]),
        # Intra-Head Double Dissociation INSIDE L16 H0!
        paired_test("E4a_IntraHead_2x2_DD: (dist-foil)[par] - (dist-foil)[svd2]",
                    (M("L16_H0_par_1.36")["w_net_dist"] - M("L16_H0_par_1.36")["w_net_foil"])
                    - (M("L16_H0_svd16_b2")["w_net_dist"] - M("L16_H0_svd16_b2")["w_net_foil"])),
        paired_test("E4b_IntraHead_SAL: L16_H0_par - L16_H0_svd2", M("L16_H0_par_1.36")["w_sal"] - M("L16_H0_svd16_b2")["w_sal"]),
        paired_test("E4c_IntraHead_EIM_REL: L16_H0_svd2 - L16_H0_par", E("L16_H0_svd16_b2")["w_rel"] - E("L16_H0_par_1.36")["w_rel"]),
        paired_test("E4d_IntraHead_EIM_REL: L16_H0_svd2 - L16_H0_raw", E("L16_H0_svd16_b2")["w_rel"] - E("L16_H0_raw_1.36")["w_rel"]),
    ]
    write_csv(out_dir / "phase4e_qwen_200w_tests.csv", tests)
    del engine, lm_head_full
    torch.cuda.empty_cache()
    print(f"Qwen Part 1 done in {time.monotonic()-t0:.1f}s", flush=True)


def run_llama_32head_scan(out_dir: Path, device: str):
    t0 = time.monotonic()
    print("=== Part 2: Llama-3.1-8B L12..15 32 Individual KV-Head Scan (EN 32 worlds) ===", flush=True)
    l_eng, l_tok = Llama8BEngine.from_pretrained_dir(DEFAULT_LLAMA_DIR, device=device, attn_implementation="sdpa")
    l_lm = load_full_lm_head(DEFAULT_LLAMA_DIR, device)
    cases32, scopes32, qs32 = generate_en_llama_worlds(l_tok, n_worlds=32, seed=202609, word_order="A")
    sc32 = scopes32["after_name"]
    l_eng.compute_prefix_cache(cases32)
    ora_ids = [c["memos_orig"][0] for c in cases32]  # Use forced oracle memo C1 to give Llama maximum clean signal!
    d_raw = extract_single_memo_deltas_on_gpu(l_eng, cases32, ora_ids, [12, 13, 14, 15], chunk_cases=16)

    bq1 = [_score_batched(l_eng, cases32, qs32[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
    bq2 = [_score_batched(l_eng, cases32, qs32[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
    bp1 = _score_batched(l_eng, cases32, qs32["probe1"]["q_ids"], "M_off", batch_cases=32)
    bp2 = _score_batched(l_eng, cases32, qs32["probe2"]["q_ids"], "M_off", batch_cases=32)

    rows = []
    for l in (12, 13, 14, 15):
        for h in range(8):
            d_ed, l2 = make_single_kv_head_delta(d_raw, sc32, l, h, 2.0)
            sq1 = [_score_batched(l_eng, cases32, qs32[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sq2 = [_score_batched(l_eng, cases32, qs32[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sp1 = _score_batched(l_eng, cases32, qs32["probe1"]["q_ids"], "M_off", d_ed, batch_cases=32)
            sp2 = _score_batched(l_eng, cases32, qs32["probe2"]["q_ids"], "M_off", d_ed, batch_cases=32)
            m = compute_world_metrics(sq1, sq2, sp1, sp2, bq1, bq2, bp1, bp2, qs32)
            acc_d = m["w_acc"] - m["w_acc_b"]
            rows.append({
                "layer": l, "kv_head": h, "l2_norm": round(l2, 1),
                "acc_delta": float(acc_d.mean()),
                "acc_p": sign_flip_p_value_fast(acc_d, n_perm=20000, seed=202609),
                "sal_shift": float(m["w_sal"].mean()),
                "rel_mean": float(m["w_rel"].mean()),
                "rel_p": sign_flip_p_value_fast(m["w_rel"], n_perm=20000, seed=202609),
                "net_dist": int(m["w_net_dist"].sum()),
                "net_foil": int(m["w_net_foil"].sum()),
            })
    write_csv(out_dir / "llama_L12_15_32heads.csv", rows)
    print(f"Llama 32-head scan done in {time.monotonic()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HANDOFF_ROOT / "runs" / "phase4e_head_dissection")
    ap.add_argument("--n-worlds", type=int, default=200)
    ap.add_argument("--block-worlds", type=int, default=40)
    ap.add_argument("--seed", type=int, default=202615)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()
    run_qwen_head_dissection(args.out, args.n_worlds, args.block_worlds, args.seed, args.device)
    run_llama_32head_scan(args.out, args.device)
    write_json(args.out / "run_summary.json", {"total_elapsed_sec": round(time.monotonic() - t_all, 2), "seed": args.seed})
    print(f"=== PHASE 4-E COMPLETE in {time.monotonic()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
