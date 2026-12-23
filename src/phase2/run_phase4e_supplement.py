"""Phase 4-E Supplement on the exact same 200 worlds (seed=202615):
Adds:
  - M_on
  - Plain_Replay_noM
  - two_heads x last2 x beta=1.3622
  - two_heads x last2 x beta=2.00
  - two_heads x last1 x beta=2.00
and computes paired world-level tests against existing Phase 4-E arms
(including exploratory 14-head drag tests), plus exact edited bytes,
extra retained KV tokens/bytes, and per-example compute time breakdown.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from phase15.model_io import DEFAULT_MODEL_DIR, Qwen7BEngine
from phase2.replay_gpu import extract_single_memo_deltas_on_gpu
from phase2.run_phase2 import _score_batched, generate_self_memos_greedy, load_full_lm_head
from phase2.run_phase3a import score_extended_prefix_baseline
from phase2.run_phase3b_confirm import compute_world_metrics, paired_test, write_csv
from phase2.run_phase4e_head_dissection import build_last_k_masks, make_head_masked_reweighted
from phase2.stats import bootstrap_ci_mean, sign_flip_p_value_fast
from phase2.worlds import generate_phase2_worlds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase4e-dir", type=str, default="runs/phase4e_head_dissection")
    ap.add_argument("--out", type=str, default="runs/phase4e_head_dissection")
    ap.add_argument("--n-worlds", type=int, default=200)
    ap.add_argument("--block-worlds", type=int, default=40)
    ap.add_argument("--seed", type=int, default=202615)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    p4e_npz = np.load(Path(args.phase4e_dir) / "phase4e_qwen_world_arrays.npz")

    t0 = time.monotonic()
    engine, tok = Qwen7BEngine.from_pretrained_dir(DEFAULT_MODEL_DIR, device=args.device, attn_implementation="sdpa")
    lm_head_full = load_full_lm_head(DEFAULT_MODEL_DIR, args.device)
    l_win = [16, 17]

    all_cases, all_scopes, all_qs = generate_phase2_worlds(tok, n_worlds=args.n_worlds, seed=args.seed, word_order="A")
    all_scopes["last2"] = build_last_k_masks(all_cases, 2)
    all_scopes["last1"] = build_last_k_masks(all_cases, 1)

    h_2heads = {16: [0], 17: [3]}
    # (arm_name, scope_key, beta)
    new_v_arms = [
        ("two_heads_last2_1.36", "last2", 1.3622),
        ("two_heads_last2_2.00", "last2", 2.0000),
        ("two_heads_last1_2.00", "last1", 2.0000),
    ]

    acc_store: Dict[str, Dict[str, List[np.ndarray]]] = {}
    l2_sq_store: Dict[str, float] = {}
    timing = {"prefix_s": 0.0, "memo_gen_s": 0.0, "extract_s": 0.0, "writeback_s": 0.0}
    stats_toks = {
        "prefix_tokens": [],
        "memo_tokens": [],
        "replay_tokens": [],
        "last2_tokens": [],
        "last1_tokens": [],
        "item_tail_tokens": [],
    }

    def add_m(key: str, m: dict):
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
        sc_sub = {sk: sv[c_lo:c_hi] for sk, sv in all_scopes.items()}
        qs = {
            qk: {
                "q_ids": qv["q_ids"][c_lo:c_hi],
                "gold": qv["gold"][c_lo:c_hi],
                "foil": qv["foil"][c_lo:c_hi] if qv["foil"] is not None else None,
            }
            for qk, qv in all_qs.items()
        }

        t_blk = time.monotonic()
        torch.cuda.synchronize()
        ts = time.monotonic()
        engine.compute_prefix_cache(cases)
        torch.cuda.synchronize()
        timing["prefix_s"] += time.monotonic() - ts

        ts = time.monotonic()
        self_ids, _ = generate_self_memos_greedy(engine, tok, cases, lm_head_full, max_new_tokens=48)
        torch.cuda.synchronize()
        timing["memo_gen_s"] += time.monotonic() - ts

        ts = time.monotonic()
        d_raw = extract_single_memo_deltas_on_gpu(engine, cases, self_ids, l_win, chunk_cases=16)
        torch.cuda.synchronize()
        timing["extract_s"] += time.monotonic() - ts

        # Record token counts
        for c_i, c in enumerate(cases):
            stats_toks["prefix_tokens"].append(len(c["prefix"]))
            stats_toks["memo_tokens"].append(len(self_ids[c_i]))
            stats_toks["replay_tokens"].append(len(c["replay"]))
            stats_toks["last2_tokens"].append(int(sc_sub["last2"][c_i].sum()))
            stats_toks["last1_tokens"].append(int(sc_sub["last1"][c_i].sum()))
            stats_toks["item_tail_tokens"].append(int(sc_sub["item_tail"][c_i].sum()))

        # Base scores
        bq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", batch_cases=32)
        bp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", batch_cases=32)
        add_m("BASE", compute_world_metrics(bq1, bq2, bp1, bp2, bq1, bq2, bp1, bp2, qs))

        # M_on & Plain_Replay_noM
        m_on = score_extended_prefix_baseline(engine, cases, self_ids, qs, batch_cases=32)
        add_m("M_on", compute_world_metrics(m_on["q1"], m_on["q2"], m_on["p1"], m_on["p2"], bq1, bq2, bp1, bp2, qs))
        plain = score_extended_prefix_baseline(engine, cases, [c["replay"] for c in cases], qs, batch_cases=32)
        add_m("Plain_Replay_noM", compute_world_metrics(plain["q1"], plain["q2"], plain["p1"], plain["p2"], bq1, bq2, bp1, bp2, qs))

        # New V-edit arms (dummy d_perp = d_raw since alpha == beta)
        for arm_name, sk, beta in new_v_arms:
            torch.cuda.synchronize()
            ts = time.monotonic()
            d_ed, l2 = make_head_masked_reweighted(d_raw, d_raw, sc_sub[sk], h_2heads, beta, beta, None)
            torch.cuda.synchronize()
            timing["writeback_s"] += time.monotonic() - ts
            l2_sq_store[arm_name] = l2_sq_store.get(arm_name, 0.0) + l2 * l2

            sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", d_ed, batch_cases=32)
            sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", d_ed, batch_cases=32)
            add_m(arm_name, compute_world_metrics(sq1, sq2, sp1, sp2, bq1, bq2, bp1, bp2, qs))

        print(f"  Block {b_idx+1}/{n_blocks} done in {time.monotonic()-t_blk:.1f}s", flush=True)

    merged = {k: {x: np.concatenate(v, axis=0) for x, v in d.items()} for k, d in acc_store.items()}

    # Sanity check: BASE matches phase4e_qwen_world_arrays.npz identically
    base_diff = float(np.max(np.abs(merged["BASE"]["w_acc"] - p4e_npz["M_off|BASE__w_acc"])))
    print(f"BASE max diff vs Phase 4-E original npz: {base_diff:.8f}", flush=True)

    np.savez_compressed(
        out_dir / "phase4e_supplement_world_arrays.npz",
        **{f"{k1}__{k2}": v for k1, d in merged.items() for k2, v in d.items()},
    )

    n_cases = 2 * args.n_worlds
    # Per-token KV bytes for Qwen2.5-7B: 28 layers * 4 KV heads * 128 dims * 2 (K+V) * 2 bytes (BF16) = 57,344 bytes/token
    kv_bytes_per_token = 28 * 4 * 128 * 2 * 2
    mean_prefix_tok = float(np.mean(stats_toks["prefix_tokens"]))
    mean_memo_tok = float(np.mean(stats_toks["memo_tokens"]))
    mean_replay_tok = float(np.mean(stats_toks["replay_tokens"]))
    mean_last2_tok = float(np.mean(stats_toks["last2_tokens"]))
    mean_last1_tok = float(np.mean(stats_toks["last1_tokens"]))
    mean_it_tok = float(np.mean(stats_toks["item_tail_tokens"]))

    edit_bytes_map = {
        "BASE": 0,
        "M_on": 0,
        "Plain_Replay_noM": 0,
        "two_heads_last2_1.36": int(round(mean_last2_tok * 2 * 128 * 2)),
        "two_heads_last2_2.00": int(round(mean_last2_tok * 2 * 128 * 2)),
        "two_heads_last1_2.00": int(round(mean_last1_tok * 2 * 128 * 2)),
    }
    extra_kv_tok_map = {
        "BASE": 0.0,
        "M_on": round(mean_memo_tok, 2),
        "Plain_Replay_noM": round(mean_replay_tok, 2),
        "two_heads_last2_1.36": 0.0,
        "two_heads_last2_2.00": 0.0,
        "two_heads_last1_2.00": 0.0,
    }

    s_rows = []
    for arm_name, m in merged.items():
        acc_d = m["w_acc"] - m["w_acc_b"]
        lo_a, hi_a = bootstrap_ci_mean(acc_d, n_boot=20000, seed=args.seed)
        d2g, g2d = int(m["w_d2g"].sum()), int(m["w_g2d"].sum())
        f2g, g2f = int(m["w_f2g"].sum()), int(m["w_g2f"].sum())
        ext_tok = extra_kv_tok_map[arm_name]
        s_rows.append({
            "arm": arm_name,
            "l2_norm": round(math.sqrt(l2_sq_store.get(arm_name, 0.0)), 1),
            "edited_bytes": edit_bytes_map[arm_name],
            "extra_kv_tokens": ext_tok,
            "extra_kv_kb": round(ext_tok * kv_bytes_per_token / 1024.0, 1),
            "avg_acc": float(m["w_acc"].mean()),
            "acc_delta": float(acc_d.mean()),
            "acc_ci95_lo": lo_a,
            "acc_ci95_hi": hi_a,
            "acc_p": sign_flip_p_value_fast(acc_d, n_perm=50000, seed=args.seed) if arm_name != "BASE" else 1.0,
            "rel_mean": float(m["w_rel"].mean()),
            "rel_p": sign_flip_p_value_fast(m["w_rel"], n_perm=50000, seed=args.seed) if arm_name != "BASE" else 1.0,
            "sal_shift": float(m["w_sal"].mean()),
            "net_dist": d2g - g2d,
            "dist_win_pct": round(d2g / max(d2g + g2d, 1) * 100.0, 1),
            "net_foil": f2g - g2f,
            "foil_win_pct": round(f2g / max(f2g + g2f, 1) * 100.0, 1),
            "p1_acc": float(m["w_p1_ok"].sum()) / n_cases,
            "p2_acc": float(m["w_p2_ok"].sum()) / n_cases,
        })
    write_csv(out_dir / "phase4e_supplement_summary.csv", s_rows)

    def orig(arm: str, key: str) -> np.ndarray:
        return p4e_npz[f"M_off|{arm}__{key}"]

    tests = [
        # Pre-planned supplement comparisons on seed=202615
        paired_test("S1a: two_heads_raw_2.00 - Plain_Replay_noM", orig("two_heads_raw_2.00", "w_acc") - merged["Plain_Replay_noM"]["w_acc"]),
        paired_test("S1b: two_heads_raw_1.36 - Plain_Replay_noM", orig("two_heads_raw_1.36", "w_acc") - merged["Plain_Replay_noM"]["w_acc"]),
        paired_test("S1c: two_heads_last2_1.36 - BASE", merged["two_heads_last2_1.36"]["w_acc"] - merged["BASE"]["w_acc"]),
        paired_test("S1d: two_heads_last2_2.00 - BASE", merged["two_heads_last2_2.00"]["w_acc"] - merged["BASE"]["w_acc"]),
        paired_test("S1e: two_heads_last1_2.00 - BASE", merged["two_heads_last1_2.00"]["w_acc"] - merged["BASE"]["w_acc"]),
        paired_test("S1f: two_heads_last2_2.00 - Plain_Replay_noM", merged["two_heads_last2_2.00"]["w_acc"] - merged["Plain_Replay_noM"]["w_acc"]),
        paired_test("S1g: two_heads_last2_2.00 - L16_19_full_1.36", merged["two_heads_last2_2.00"]["w_acc"] - orig("L16_19_full_1.36", "w_acc")),
        paired_test("S1h: two_heads_last2_2.00 - two_heads_raw_2.00", merged["two_heads_last2_2.00"]["w_acc"] - orig("two_heads_raw_2.00", "w_acc")),
        paired_test("S1i: two_heads_raw_2.00 - M_on", orig("two_heads_raw_2.00", "w_acc") - merged["M_on"]["w_acc"]),
        # Exploratory 14-head drag tests
        paired_test("S2_EXPLORATORY_ACC_drag: full - two_heads (1.36)", orig("L16_19_full_1.36", "w_acc") - orig("two_heads_raw_1.36", "w_acc")),
        paired_test("S2_EXPLORATORY_SAL_drag: full - two_heads (1.36)", orig("L16_19_full_1.36", "w_sal") - orig("two_heads_raw_1.36", "w_sal")),
        paired_test("S2_EXPLORATORY_REL_drag: full - two_heads (1.36)", orig("L16_19_full_1.36", "w_rel") - orig("two_heads_raw_1.36", "w_rel")),
        paired_test("S2_EXPLORATORY_dist_int: full - (two_heads + minus_2h)", orig("L16_19_full_1.36", "w_net_dist") - (orig("two_heads_raw_1.36", "w_net_dist") + orig("L16_19_minus_2heads", "w_net_dist"))),
        paired_test("S2_EXPLORATORY_foil_int: full - (two_heads + minus_2h)", orig("L16_19_full_1.36", "w_net_foil") - (orig("two_heads_raw_1.36", "w_net_foil") + orig("L16_19_minus_2heads", "w_net_foil"))),
    ]
    write_csv(out_dir / "phase4e_supplement_tests.csv", tests)

    meta = {
        "seed": args.seed,
        "n_worlds": args.n_worlds,
        "n_cases": n_cases,
        "base_max_diff_vs_phase4e": base_diff,
        "total_elapsed_sec": round(time.monotonic() - t0, 2),
        "timing_ms_per_case": {
            "prefix_encode_ms": round(timing["prefix_s"] / n_cases * 1000.0, 2),
            "self_memo_gen_ms": round(timing["memo_gen_s"] / n_cases * 1000.0, 2),
            "replay_extract_L16_17_ms": round(timing["extract_s"] / n_cases * 1000.0, 2),
            "writeback_mask_ms": round(timing["writeback_s"] / (n_cases * len(new_v_arms)) * 1000.0, 3),
        },
        "token_and_kv_stats": {
            "mean_prefix_tokens": round(mean_prefix_tok, 2),
            "mean_memo_tokens": round(mean_memo_tok, 2),
            "mean_replay_tokens": round(mean_replay_tok, 2),
            "mean_item_tail_tokens": round(mean_it_tok, 2),
            "mean_last2_tokens": round(mean_last2_tok, 2),
            "mean_last1_tokens": round(mean_last1_tok, 2),
            "kv_bytes_per_token_all_layers": kv_bytes_per_token,
            "base_prefix_kv_kb": round(mean_prefix_tok * kv_bytes_per_token / 1024.0, 1),
            "two_heads_item_tail_edited_bytes": int(round(mean_it_tok * 2 * 128 * 2)),
            "two_heads_last2_edited_bytes": int(round(mean_last2_tok * 2 * 128 * 2)),
            "two_heads_last1_edited_bytes": int(round(mean_last1_tok * 2 * 128 * 2)),
            "L16_H0_last2_edited_bytes": int(round(mean_last2_tok * 1 * 128 * 2)),
        },
    }
    (out_dir / "phase4e_supplement_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"=== PHASE 4-E SUPPLEMENT COMPLETE in {meta['total_elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
