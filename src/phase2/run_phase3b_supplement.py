"""Phase 3-B Supplement: Save 200-world per-world arrays and test dist (-38) & foil (+38) 2x2 interactions."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from phase15.data_utils import HANDOFF_ROOT
from phase15.model_io import DEFAULT_MODEL_DIR, Qwen7BEngine
from phase15.run_all import write_csv
from phase2.replay_gpu import (
    extract_single_memo_deltas_on_gpu,
    fit_dev_lowrank_basis,
    generate_self_memos_greedy,
    project_out_basis,
)
from phase2.run_phase2 import _score_batched, load_full_lm_head
from phase2.run_phase3a import make_reweighted_deltas
from phase2.run_phase3b_confirm import compute_world_metrics, paired_test
from phase2.worlds import generate_phase2_worlds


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
    t0 = time.monotonic()

    engine, tok = Qwen7BEngine.from_pretrained_dir(args.model_dir, device=args.device, attn_implementation="sdpa")
    lm_head_full = load_full_lm_head(args.model_dir, args.device)
    l11_18 = list(range(11, 19))
    basis_r16 = fit_dev_lowrank_basis(l11_18, rank=16)
    all_cases, all_scopes, all_qs = generate_phase2_worlds(tok, n_worlds=args.n_worlds, seed=args.seed, word_order="A")

    arms = [
        ("par_only_1.36", 1.3622, 0.0),
        ("svd16_b1.36", 0.0, 1.3622),
        ("svd16_b2", 0.0, 2.0),
        ("raw_1.36", 1.3622, 1.3622),
        ("reweight_1.36_2.0", 1.3622, 2.0),
    ]
    store: Dict[str, Dict[str, List[np.ndarray]]] = {}

    def add(arm: str, m: dict):
        if arm not in store:
            store[arm] = {k: [] for k in m}
        for k, v in m.items():
            store[arm][k].append(v)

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
        engine.compute_prefix_cache(cases)
        self_memo_ids, _ = generate_self_memos_greedy(engine, tok, cases, lm_head_full, max_new_tokens=48)
        d_raw = extract_single_memo_deltas_on_gpu(engine, cases, self_memo_ids, l11_18, chunk_cases=16)
        d_perp16 = project_out_basis(d_raw, basis_r16)

        bq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", batch_cases=32)
        bp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", batch_cases=32)
        add("BASE", compute_world_metrics(bq1, bq2, bp1, bp2, bq1, bq2, bp1, bp2, qs))

        for arm_name, a, b in arms:
            d_ed, _ = make_reweighted_deltas(d_raw, d_perp16, sc_it, (11, 19), a, b)
            sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", d_ed, batch_cases=32)
            sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", d_ed, batch_cases=32)
            add(arm_name, compute_world_metrics(sq1, sq2, sp1, sp2, bq1, bq2, bp1, bp2, qs))

    merged = {arm: {k: np.concatenate(v, axis=0) for k, v in d.items()} for arm, d in store.items()}
    # Save per-world arrays to .npz for full independent auditability
    npz_dict = {f"{arm}__{k}": v for arm, d in merged.items() for k, v in d.items()}
    np.savez_compressed(out_dir / "phase3b_world_arrays.npz", **npz_dict)

    M = lambda a: merged[a]
    tests = [
        paired_test("H3a_dist_interaction (1.36x1.36): raw - par - svd1.36",
                    M("raw_1.36")["w_net_dist"] - M("par_only_1.36")["w_net_dist"] - M("svd16_b1.36")["w_net_dist"]),
        paired_test("H3a_foil_interaction (1.36x1.36): raw - par - svd1.36",
                    M("raw_1.36")["w_net_foil"] - M("par_only_1.36")["w_net_foil"] - M("svd16_b1.36")["w_net_foil"]),
        paired_test("H3b_dist_interaction (1.36x2.0): reweight - par - svd2",
                    M("reweight_1.36_2.0")["w_net_dist"] - M("par_only_1.36")["w_net_dist"] - M("svd16_b2")["w_net_dist"]),
        paired_test("H3b_foil_interaction (1.36x2.0): reweight - par - svd2",
                    M("reweight_1.36_2.0")["w_net_foil"] - M("par_only_1.36")["w_net_foil"] - M("svd16_b2")["w_net_foil"]),
        paired_test("H3b_foil_minus_dist_interaction (1.36x2.0): foil_int - dist_int",
                    (M("reweight_1.36_2.0")["w_net_foil"] - M("par_only_1.36")["w_net_foil"] - M("svd16_b2")["w_net_foil"])
                    - (M("reweight_1.36_2.0")["w_net_dist"] - M("par_only_1.36")["w_net_dist"] - M("svd16_b2")["w_net_dist"])),
    ]
    write_csv(out_dir / "phase3b_dist_foil_interactions.csv", tests)
    for t in tests:
        print(f"{t['test']:64s} | sum={t['mean']*200:+6.1f} mean={t['mean']:+.4f} [{t['ci95_lo']:+.4f},{t['ci95_hi']:+.4f}] t={t['t_stat']:+5.2f} p={t['p_perm_50k']:.5f}", flush=True)
    print(f"Supplement done in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
