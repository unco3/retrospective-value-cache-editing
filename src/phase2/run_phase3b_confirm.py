"""Phase 3-B: Pre-Registered 200-World Independent Confirmatory Experiment (N=200 worlds, 3,200 evals/arm)."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from phase15.data_utils import HANDOFF_ROOT
from phase15.metrics import accuracy_and_flips, paired_margin, salience_score
from phase15.model_io import DEFAULT_MODEL_DIR, Qwen7BEngine
from phase15.run_all import get_vram_peak_mb, reset_vram_peak, write_csv, write_json
from phase2.replay_gpu import (
    extract_single_memo_deltas_on_gpu,
    fit_dev_lowrank_basis,
    generate_self_memos_greedy,
    project_out_basis,
)
from phase2.run_phase2 import _score_batched, load_full_lm_head
from phase2.run_phase3a import make_reweighted_deltas, score_extended_prefix_baseline
from phase2.stats import bootstrap_ci_mean, sign_flip_p_value_fast
from phase2.worlds import generate_phase2_worlds


def compute_world_metrics(
    scores_q1: List[np.ndarray],
    scores_q2: List[np.ndarray],
    scores_p1: np.ndarray,
    scores_p2: np.ndarray,
    base_q1: List[np.ndarray],
    base_q2: List[np.ndarray],
    base_p1: np.ndarray,
    base_p2: np.ndarray,
    questions: dict,
) -> dict:
    """Return per-world arrays (length n_worlds_block) for every pre-registered metric."""
    n_cases = scores_q1[0].shape[0]
    n_w = n_cases // 2

    def one_q(prefix_k: str, s_list: List[np.ndarray], b_list: List[np.ndarray]):
        w_dm = np.zeros(n_w, dtype=np.float64)
        w_sal = np.zeros(n_w, dtype=np.float64)
        w_acc = np.zeros(n_w, dtype=np.float64)
        w_acc_b = np.zeros(n_w, dtype=np.float64)
        w_d2g = np.zeros(n_w, dtype=np.int64)
        w_f2g = np.zeros(n_w, dtype=np.int64)
        w_g2d = np.zeros(n_w, dtype=np.int64)
        w_g2f = np.zeros(n_w, dtype=np.int64)
        for r in range(4):
            qk = f"{prefix_k}_r{r}"
            se, sb = s_list[r], b_list[r]
            g = np.asarray(questions[qk]["gold"])
            f = np.asarray(questions[qk]["foil"])
            w_dm += (paired_margin(se, g, f) - paired_margin(sb, g, f)).reshape(n_w, 2).mean(axis=1) / 4.0
            w_sal += (salience_score(se, g, f) - salience_score(sb, g, f)).reshape(n_w, 2).mean(axis=1) / 4.0
            pe, pb = se.argmax(axis=1), sb.argmax(axis=1)
            w_acc += (pe == g).reshape(n_w, 2).mean(axis=1) / 4.0
            w_acc_b += (pb == g).reshape(n_w, 2).mean(axis=1) / 4.0
            for i in range(n_cases):
                w = i // 2
                if pb[i] != g[i] and pe[i] == g[i]:
                    if pb[i] == f[i]:
                        w_f2g[w] += 1
                    else:
                        w_d2g[w] += 1
                elif pb[i] == g[i] and pe[i] != g[i]:
                    if pe[i] == f[i]:
                        w_g2f[w] += 1
                    else:
                        w_g2d[w] += 1
        return w_dm, w_sal, w_acc, w_acc_b, w_d2g, w_f2g, w_g2d, w_g2f

    dm1, sal1, a1, ab1, d2g1, f2g1, g2d1, g2f1 = one_q("q1", scores_q1, base_q1)
    dm2, sal2, a2, ab2, d2g2, f2g2, g2d2, g2f2 = one_q("q2", scores_q2, base_q2)

    p1_g = np.asarray(questions["probe1"]["gold"])
    p2_g = np.asarray(questions["probe2"]["gold"])
    p1_ok = (scores_p1.argmax(axis=1) == p1_g).reshape(n_w, 2).sum(axis=1)
    p2_ok = (scores_p2.argmax(axis=1) == p2_g).reshape(n_w, 2).sum(axis=1)

    return {
        "w_rel": 0.5 * (dm1 + dm2),
        "w_sal": 0.5 * (sal1 + sal2),
        "w_acc": 0.5 * (a1 + a2),
        "w_acc_b": 0.5 * (ab1 + ab2),
        "w_q1_acc": a1,
        "w_q2_acc": a2,
        "w_d2g": d2g1 + d2g2,
        "w_f2g": f2g1 + f2g2,
        "w_g2d": g2d1 + g2d2,
        "w_g2f": g2f1 + g2f2,
        "w_net_dist": (d2g1 + d2g2) - (g2d1 + g2d2),
        "w_net_foil": (f2g1 + f2g2) - (g2f1 + g2f2),
        "w_p1_ok": p1_ok,
        "w_p2_ok": p2_ok,
    }


def paired_test(name: str, diff: np.ndarray) -> dict:
    diff = np.asarray(diff, dtype=np.float64)
    lo, hi = bootstrap_ci_mean(diff, n_boot=20000, seed=202609)
    p = sign_flip_p_value_fast(diff, n_perm=50000, seed=202609)
    sd = float(diff.std(ddof=1))
    t_stat = float(diff.mean() / (sd / math.sqrt(len(diff)))) if sd > 0 else 0.0
    return {
        "test": name,
        "n_worlds": len(diff),
        "mean": float(diff.mean()),
        "ci95_lo": lo,
        "ci95_hi": hi,
        "t_stat": t_stat,
        "pos_worlds": int(np.sum(diff > 0)),
        "neg_worlds": int(np.sum(diff < 0)),
        "zero_worlds": int(np.sum(diff == 0)),
        "p_perm_50k": p,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=HANDOFF_ROOT / "runs" / "phase3b_confirm200")
    ap.add_argument("--n-worlds", type=int, default=200)
    ap.add_argument("--block-worlds", type=int, default=40)
    ap.add_argument("--seed", type=int, default=202609)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()
    reset_vram_peak()

    engine, tok = Qwen7BEngine.from_pretrained_dir(args.model_dir, device=args.device, attn_implementation="sdpa")
    lm_head_full = load_full_lm_head(args.model_dir, args.device)
    l11_18 = list(range(11, 19))
    basis_r16 = fit_dev_lowrank_basis(l11_18, rank=16)

    # Generate all 200 independent unseen worlds up front (balanced 100 adj / 100 nonadj)
    all_cases, all_scopes, all_qs = generate_phase2_worlds(tok, n_worlds=args.n_worlds, seed=args.seed, word_order="A")
    print(f"Generated {args.n_worlds} independent worlds ({len(all_cases)} cases, seed={args.seed})", flush=True)

    # Fixed pre-registered arms
    moff_v_arms = [
        ("par_only_1.36", 1.3622, 0.0),
        ("svd16_b1.36", 0.0, 1.3622),
        ("svd16_b2", 0.0, 2.0),
        ("raw_1.36", 1.3622, 1.3622),
        ("reweight_1.0_2.0", 1.0, 2.0),
        ("reweight_1.36_2.0", 1.3622, 2.0),
    ]
    eim_v_arms = [
        ("par_only_1.36", 1.3622, 0.0),
        ("svd16_b2", 0.0, 2.0),
        ("raw_1.36", 1.3622, 1.3622),
        ("reweight_1.0_2.0", 1.0, 2.0),
    ]

    # Accumulators per (mask, arm_name)
    acc_store: Dict[str, Dict[str, List[np.ndarray]]] = {}
    l2_sq_store: Dict[str, float] = {}
    timing_store: Dict[str, float] = {"memo_gen": 0.0, "replay_extract": 0.0, "M_on": 0.0, "Plain_Replay": 0.0, "V_write_score": 0.0, "BASE_score": 0.0}
    extra_kv_tokens = {"M_on": [], "Plain_Replay": []}
    memo_exact_count = 0
    memo_semantic_count = 0
    memo_code_only_count = 0

    def append_metrics(key: str, m: dict):
        if key not in acc_store:
            acc_store[key] = {k: [] for k in m}
        for k, v in m.items():
            acc_store[key][k].append(v)

    n_blocks = (args.n_worlds + args.block_worlds - 1) // args.block_worlds
    for b_idx in range(n_blocks):
        w_lo = b_idx * args.block_worlds
        w_hi = min(w_lo + args.block_worlds, args.n_worlds)
        c_lo, c_hi = 2 * w_lo, 2 * w_hi
        cases = all_cases[c_lo:c_hi]
        sc_it = all_scopes["item_tail"][c_lo:c_hi]
        qs = {
            qk: {
                "q_ids": qv["q_ids"][c_lo:c_hi],
                "gold": qv["gold"][c_lo:c_hi],
                "foil": qv["foil"][c_lo:c_hi] if qv["foil"] is not None else None,
            }
            for qk, qv in all_qs.items()
        }

        t_blk = time.monotonic()
        engine.compute_prefix_cache(cases)

        # 1. Greedy self-generated memos
        t1 = time.monotonic()
        self_memo_ids, self_memo_texts = generate_self_memos_greedy(engine, tok, cases, lm_head_full, max_new_tokens=48)
        timing_store["memo_gen"] += time.monotonic() - t1

        for c, txt, mid in zip(cases, self_memo_texts, self_memo_ids):
            extra_kv_tokens["M_on"].append(len(mid))
            extra_kv_tokens["Plain_Replay"].append(len(c["replay"]))
            ok0 = f"{c['expected'][0][0]}＝{c['expected'][0][1]}" in txt
            ok1 = f"{c['expected'][1][0]}＝{c['expected'][1][1]}" in txt
            if ok0 and ok1:
                memo_exact_count += 1
                memo_semantic_count += 1
            else:
                # Check semantic match (e.g., 調査部 without 所属)
                it0, lb0 = c["expected"][0]
                it1, lb1 = c["expected"][1]
                s0 = (it0 in txt) and (lb0[:2] in txt)
                s1 = (it1 in txt) and (lb1[:2] in txt)
                if s0 and s1:
                    memo_semantic_count += 1
                elif (lb0[:2] in txt) and (lb1[:2] in txt):
                    memo_code_only_count += 1

        # 2. Single-memo replay extraction + SVD16 projection
        t1 = time.monotonic()
        d_raw = extract_single_memo_deltas_on_gpu(engine, cases, self_memo_ids, l11_18, chunk_cases=16)
        d_perp16 = project_out_basis(d_raw, basis_r16)
        timing_store["replay_extract"] += time.monotonic() - t1

        # 3. BASE for M_off and EIM_off
        base = {}
        t1 = time.monotonic()
        for m_mode in ("M_off", "EIM_off"):
            base[m_mode] = {
                "q1": [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], m_mode, batch_cases=32) for r in range(4)],
                "q2": [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], m_mode, batch_cases=32) for r in range(4)],
                "p1": _score_batched(engine, cases, qs["probe1"]["q_ids"], m_mode, batch_cases=32),
                "p2": _score_batched(engine, cases, qs["probe2"]["q_ids"], m_mode, batch_cases=32),
            }
            append_metrics(
                f"{m_mode}|BASE",
                compute_world_metrics(
                    base[m_mode]["q1"], base[m_mode]["q2"], base[m_mode]["p1"], base[m_mode]["p2"],
                    base[m_mode]["q1"], base[m_mode]["q2"], base[m_mode]["p1"], base[m_mode]["p2"], qs,
                ),
            )
        timing_store["BASE_score"] += time.monotonic() - t1

        # 4. M_on and Plain_Replay_noM baselines
        t1 = time.monotonic()
        m_on = score_extended_prefix_baseline(engine, cases, self_memo_ids, qs, batch_cases=32)
        timing_store["M_on"] += time.monotonic() - t1
        append_metrics(
            "M_off|M_on",
            compute_world_metrics(
                m_on["q1"], m_on["q2"], m_on["p1"], m_on["p2"],
                base["M_off"]["q1"], base["M_off"]["q2"], base["M_off"]["p1"], base["M_off"]["p2"], qs,
            ),
        )

        t1 = time.monotonic()
        plain = score_extended_prefix_baseline(engine, cases, [c["replay"] for c in cases], qs, batch_cases=32)
        timing_store["Plain_Replay"] += time.monotonic() - t1
        append_metrics(
            "M_off|Plain_Replay_noM",
            compute_world_metrics(
                plain["q1"], plain["q2"], plain["p1"], plain["p2"],
                base["M_off"]["q1"], base["M_off"]["q2"], base["M_off"]["p1"], base["M_off"]["p2"], qs,
            ),
        )

        # 5. M_off V-writeback arms
        t1 = time.monotonic()
        for arm_name, a, b in moff_v_arms:
            d_ed, l2 = make_reweighted_deltas(d_raw, d_perp16, sc_it, (11, 19), a, b)
            l2_sq_store[arm_name] = l2_sq_store.get(arm_name, 0.0) + l2 * l2
            sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", d_ed, batch_cases=32)
            sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", d_ed, batch_cases=32)
            append_metrics(
                f"M_off|{arm_name}",
                compute_world_metrics(sq1, sq2, sp1, sp2, base["M_off"]["q1"], base["M_off"]["q2"], base["M_off"]["p1"], base["M_off"]["p2"], qs),
            )
        timing_store["V_write_score"] += time.monotonic() - t1

        # 6. EIM_off V-writeback arms (for H2 & H4)
        for arm_name, a, b in eim_v_arms:
            d_ed, _ = make_reweighted_deltas(d_raw, d_perp16, sc_it, (11, 19), a, b)
            sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "EIM_off", d_ed, batch_cases=32) for r in range(4)]
            sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "EIM_off", d_ed, batch_cases=32) for r in range(4)]
            sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "EIM_off", d_ed, batch_cases=32)
            sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "EIM_off", d_ed, batch_cases=32)
            append_metrics(
                f"EIM_off|{arm_name}",
                compute_world_metrics(sq1, sq2, sp1, sp2, base["EIM_off"]["q1"], base["EIM_off"]["q2"], base["EIM_off"]["p1"], base["EIM_off"]["p2"], qs),
            )

        print(f"  Block {b_idx+1}/{n_blocks} (worlds {w_lo}..{w_hi-1}) done in {time.monotonic()-t_blk:.1f}s", flush=True)

    # Concatenate per-world arrays across all 200 worlds
    merged: Dict[str, Dict[str, np.ndarray]] = {
        key: {k: np.concatenate(v_list, axis=0) for k, v_list in d.items()}
        for key, d in acc_store.items()
    }

    # Build summary table
    summary_rows = []
    for key, m in merged.items():
        mask_mode, arm_name = key.split("|", 1)
        acc_d = m["w_acc"] - m["w_acc_b"]
        lo_a, hi_a = bootstrap_ci_mean(acc_d, n_boot=20000, seed=202609)
        lo_r, hi_r = bootstrap_ci_mean(m["w_rel"], n_boot=20000, seed=202609)
        d2g = int(m["w_d2g"].sum()); g2d = int(m["w_g2d"].sum())
        f2g = int(m["w_f2g"].sum()); g2f = int(m["w_g2f"].sum())
        summary_rows.append({
            "mask": mask_mode,
            "arm": arm_name,
            "l2_norm": round(math.sqrt(l2_sq_store.get(arm_name, 0.0)), 1),
            "avg_acc": float(m["w_acc"].mean()),
            "q1_acc": float(m["w_q1_acc"].mean()),
            "q2_acc": float(m["w_q2_acc"].mean()),
            "acc_delta": float(acc_d.mean()),
            "acc_delta_ci95_lo": lo_a,
            "acc_delta_ci95_hi": hi_a,
            "acc_delta_p": sign_flip_p_value_fast(acc_d, n_perm=50000, seed=202609) if arm_name != "BASE" else 1.0,
            "rel_mean": float(m["w_rel"].mean()),
            "rel_ci95_lo": lo_r,
            "rel_ci95_hi": hi_r,
            "rel_pos": int(np.sum(m["w_rel"] > 0)),
            "rel_p": sign_flip_p_value_fast(m["w_rel"], n_perm=50000, seed=202609) if arm_name != "BASE" else 1.0,
            "sal_shift": float(m["w_sal"].mean()),
            "d2g": d2g, "g2d": g2d, "net_dist": d2g - g2d,
            "dist_win_pct": round(d2g / max(d2g + g2d, 1) * 100.0, 1),
            "f2g": f2g, "g2f": g2f, "net_foil": f2g - g2f,
            "foil_win_pct": round(f2g / max(f2g + g2f, 1) * 100.0, 1),
            "p1_acc": float(m["w_p1_ok"].sum()) / (2 * args.n_worlds),
            "p2_acc": float(m["w_p2_ok"].sum()) / (2 * args.n_worlds),
        })
    write_csv(out_dir / "phase3b_summary.csv", summary_rows)

    # Pre-registered H1-H4 paired tests across N=200 worlds
    M = lambda a: merged[f"M_off|{a}"]
    E = lambda a: merged[f"EIM_off|{a}"]
    h_tests = [
        # H1: Accuracy gains over BASE
        paired_test("H1a_Moff_ACC: raw_1.36 - BASE", M("raw_1.36")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("H1b_Moff_ACC: reweight_1.0_2.0 - BASE", M("reweight_1.0_2.0")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("H1c_Moff_ACC: reweight_1.36_2.0 - BASE", M("reweight_1.36_2.0")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("H1d_Moff_ACC: par_only_1.36 - BASE", M("par_only_1.36")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("H1e_Moff_ACC: svd16_b2 - BASE", M("svd16_b2")["w_acc"] - M("BASE")["w_acc"]),
        # H2: Functional Double Dissociation (D_par vs D_perp)
        paired_test("H2a_Moff_net_dist: par_only_1.36 - svd16_b2", M("par_only_1.36")["w_net_dist"] - M("svd16_b2")["w_net_dist"]),
        paired_test("H2b_Moff_net_foil: svd16_b2 - par_only_1.36", M("svd16_b2")["w_net_foil"] - M("par_only_1.36")["w_net_foil"]),
        paired_test("H2c_Moff_2x2_DD: (dist-foil)[par] - (dist-foil)[svd16_b2]",
                    (M("par_only_1.36")["w_net_dist"] - M("par_only_1.36")["w_net_foil"])
                    - (M("svd16_b2")["w_net_dist"] - M("svd16_b2")["w_net_foil"])),
        paired_test("H2d_Moff_SAL: par_only_1.36 - svd16_b2", M("par_only_1.36")["w_sal"] - M("svd16_b2")["w_sal"]),
        paired_test("H2e_EIM_REL: svd16_b2 - par_only_1.36", E("svd16_b2")["w_rel"] - E("par_only_1.36")["w_rel"]),
        # H3: 2x2 Synergistic Interaction on M_off Accuracy
        paired_test("H3a_2x2_Interaction_1.36x1.36: [ACC(1.36,1.36)-ACC(1.36,0)]-[ACC(0,1.36)-BASE]",
                    (M("raw_1.36")["w_acc"] - M("par_only_1.36")["w_acc"]) - (M("svd16_b1.36")["w_acc"] - M("BASE")["w_acc"])),
        paired_test("H3b_2x2_Interaction_1.36x2.0: [ACC(1.36,2.0)-ACC(1.36,0)]-[ACC(0,2.0)-BASE]",
                    (M("reweight_1.36_2.0")["w_acc"] - M("par_only_1.36")["w_acc"]) - (M("svd16_b2")["w_acc"] - M("BASE")["w_acc"])),
        # H4: Matched-L2 SVD vs Raw & Baseline comparisons
        paired_test("H4a_EIM_REL: svd16_b2 - raw_1.36 (matched L2)", E("svd16_b2")["w_rel"] - E("raw_1.36")["w_rel"]),
        paired_test("H4b_Moff_ACC: raw_1.36 - Plain_Replay_noM", M("raw_1.36")["w_acc"] - M("Plain_Replay_noM")["w_acc"]),
        paired_test("H4c_Moff_ACC: reweight_1.36_2.0 - raw_1.36", M("reweight_1.36_2.0")["w_acc"] - M("raw_1.36")["w_acc"]),
    ]
    write_csv(out_dir / "phase3b_hypotheses.csv", h_tests)

    elapsed = time.monotonic() - t_total
    vram_mb = get_vram_peak_mb()
    write_json(out_dir / "run_summary.json", {
        "n_worlds": args.n_worlds,
        "n_cases": 2 * args.n_worlds,
        "evals_per_arm": 2 * args.n_worlds * 4 * 2,
        "seed": args.seed,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": round(vram_mb, 1),
        "memo_exact_rate": memo_exact_count / (2 * args.n_worlds),
        "memo_semantic_rate": memo_semantic_count / (2 * args.n_worlds),
        "memo_code_only_rate": memo_code_only_count / (2 * args.n_worlds),
        "mean_extra_kv_tokens_M_on": float(np.mean(extra_kv_tokens["M_on"])),
        "mean_extra_kv_tokens_Plain_Replay": float(np.mean(extra_kv_tokens["Plain_Replay"])),
        "timing_sec": {k: round(v, 2) for k, v in timing_store.items()},
    })
    print(f"=== PHASE 3-B (200 WORLDS) COMPLETE in {elapsed:.1f}s, peak VRAM {vram_mb:.0f} MiB ===", flush=True)


if __name__ == "__main__":
    main()
