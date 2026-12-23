"""Phase 4-D: Qwen2.5-7B L16..19 4-Layer Hub Independent 200-World Confirmatory + Single-Layer & 16-KV-Head Dissection."""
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
from phase2.run_phase3b_confirm import compute_world_metrics, paired_test
from phase2.stats import bootstrap_ci_mean, sign_flip_p_value_fast
from phase2.worlds import generate_phase2_worlds


def make_single_kv_head_delta(
    d_raw: Dict[int, np.ndarray],
    scope_masks: List[np.ndarray],
    layer: int,
    kv_head: int,
    beta: float,
) -> Tuple[Dict[int, torch.Tensor], float]:
    n_cases = len(scope_masks)
    arr = np.zeros_like(d_raw[layer], dtype=np.float32)
    arr[:, :, kv_head, :] = d_raw[layer][:, :, kv_head, :] * beta
    t = torch.from_numpy(arr)
    sq = 0.0
    for c in range(n_cases):
        m = scope_masks[c]
        n_pos = len(m)
        if not m.all():
            t[c, :n_pos] *= torch.from_numpy(m).view(n_pos, 1, 1)
        if n_pos < t.shape[1]:
            t[c, n_pos:] = 0.0
        sq += float(t[c, :n_pos].float().square().sum().item())
    return {layer: t}, math.sqrt(sq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=HANDOFF_ROOT / "runs" / "phase4d_qwen_hub200")
    ap.add_argument("--n-worlds", type=int, default=200)
    ap.add_argument("--block-worlds", type=int, default=40)
    ap.add_argument("--seed", type=int, default=202612)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()
    reset_vram_peak()

    engine, tok = Qwen7BEngine.from_pretrained_dir(args.model_dir, device=args.device, attn_implementation="sdpa")
    lm_head_full = load_full_lm_head(args.model_dir, args.device)

    l_all = list(range(11, 20))  # covers L11..18, L11..19, L16..18, L16..19, L16..19 single layers
    basis_r16 = fit_dev_lowrank_basis(l_all, rank=16)

    # ================= PART 1: 200 Fresh Independent Worlds (seed=202612) =================
    print(f"=== Part 1: Qwen2.5-7B L16..19 Confirmatory ({args.n_worlds} Fresh Worlds, seed={args.seed}) ===", flush=True)
    all_cases, all_scopes, all_qs = generate_phase2_worlds(tok, n_worlds=args.n_worlds, seed=args.seed, word_order="A")

    # (arm_name, window_tuple, alpha, beta)
    v_arms = [
        ("L11_18_raw_1.36", (11, 19), 1.3622, 1.3622),
        ("L11_19_raw_1.36", (11, 20), 1.3622, 1.3622),
        ("L16_18_raw_1.36", (16, 19), 1.3622, 1.3622),
        ("L16_19_raw_1.00", (16, 20), 1.0000, 1.0000),
        ("L16_19_raw_1.36", (16, 20), 1.3622, 1.3622),
        ("L16_19_par_1.36", (16, 20), 1.3622, 0.0),
        ("L16_19_svd16_b2", (16, 20), 0.0, 2.0),
        ("L16_19_rw_1.36_2.0", (16, 20), 1.3622, 2.0),
        ("L16_only_raw_1.36", (16, 17), 1.3622, 1.3622),
        ("L17_only_raw_1.36", (17, 18), 1.3622, 1.3622),
        ("L18_only_raw_1.36", (18, 19), 1.3622, 1.3622),
        ("L19_only_raw_1.36", (19, 20), 1.3622, 1.3622),
    ]

    acc_store: Dict[str, Dict[str, List[np.ndarray]]] = {}
    l2_sq_store: Dict[str, float] = {}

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
        sc_it = all_scopes["item_tail"][c_lo:c_hi]
        qs = {qk: {"q_ids": qv["q_ids"][c_lo:c_hi], "gold": qv["gold"][c_lo:c_hi], "foil": qv["foil"][c_lo:c_hi] if qv["foil"] is not None else None} for qk, qv in all_qs.items()}

        t_blk = time.monotonic()
        engine.compute_prefix_cache(cases)
        self_ids, _ = generate_self_memos_greedy(engine, tok, cases, lm_head_full, max_new_tokens=48)
        d_raw = extract_single_memo_deltas_on_gpu(engine, cases, self_ids, l_all, chunk_cases=16)
        d_perp16 = project_out_basis(d_raw, basis_r16)

        bq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", batch_cases=32)
        bp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", batch_cases=32)
        add_m("BASE", compute_world_metrics(bq1, bq2, bp1, bp2, bq1, bq2, bp1, bp2, qs))

        m_on = score_extended_prefix_baseline(engine, cases, self_ids, qs, batch_cases=32)
        add_m("M_on", compute_world_metrics(m_on["q1"], m_on["q2"], m_on["p1"], m_on["p2"], bq1, bq2, bp1, bp2, qs))
        plain = score_extended_prefix_baseline(engine, cases, [c["replay"] for c in cases], qs, batch_cases=32)
        add_m("Plain_Replay_noM", compute_world_metrics(plain["q1"], plain["q2"], plain["p1"], plain["p2"], bq1, bq2, bp1, bp2, qs))

        for arm_name, win_t, a, b in v_arms:
            d_ed, l2 = make_reweighted_deltas(d_raw, d_perp16, sc_it, win_t, a, b)
            l2_sq_store[arm_name] = l2_sq_store.get(arm_name, 0.0) + l2 * l2
            sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", d_ed, batch_cases=32)
            sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", d_ed, batch_cases=32)
            add_m(arm_name, compute_world_metrics(sq1, sq2, sp1, sp2, bq1, bq2, bp1, bp2, qs))

        print(f"  Block {b_idx+1}/{n_blocks} done in {time.monotonic()-t_blk:.1f}s", flush=True)

    merged = {k: {x: np.concatenate(v, axis=0) for x, v in d.items()} for k, d in acc_store.items()}
    np.savez_compressed(out_dir / "phase4d_world_arrays.npz", **{f"{k1}__{k2}": v for k1, d in merged.items() for k2, v in d.items()})

    s_rows = []
    for arm_name, m in merged.items():
        acc_d = m["w_acc"] - m["w_acc_b"]
        lo_a, hi_a = bootstrap_ci_mean(acc_d, n_boot=20000, seed=202612)
        d2g, g2d = int(m["w_d2g"].sum()), int(m["w_g2d"].sum())
        f2g, g2f = int(m["w_f2g"].sum()), int(m["w_g2f"].sum())
        s_rows.append({
            "arm": arm_name,
            "l2_norm": round(math.sqrt(l2_sq_store.get(arm_name, 0.0)), 1),
            "avg_acc": float(m["w_acc"].mean()),
            "q1_acc": float(m["w_q1_acc"].mean()),
            "q2_acc": float(m["w_q2_acc"].mean()),
            "acc_delta": float(acc_d.mean()),
            "acc_ci95_lo": lo_a, "acc_ci95_hi": hi_a,
            "acc_p": sign_flip_p_value_fast(acc_d, n_perm=50000, seed=202612) if arm_name != "BASE" else 1.0,
            "rel_mean": float(m["w_rel"].mean()),
            "rel_p": sign_flip_p_value_fast(m["w_rel"], n_perm=50000, seed=202612) if arm_name != "BASE" else 1.0,
            "sal_shift": float(m["w_sal"].mean()),
            "net_dist": d2g - g2d, "dist_win_pct": round(d2g / max(d2g + g2d, 1) * 100.0, 1),
            "net_foil": f2g - g2f, "foil_win_pct": round(f2g / max(f2g + g2f, 1) * 100.0, 1),
            "p1_acc": float(m["w_p1_ok"].sum()) / (2 * args.n_worlds),
            "p2_acc": float(m["w_p2_ok"].sum()) / (2 * args.n_worlds),
        })
    write_csv(out_dir / "phase4d_200w_summary.csv", s_rows)

    M = lambda a: merged[a]
    tests = [
        paired_test("T1_ACC: L16_19_raw_1.36 - BASE", M("L16_19_raw_1.36")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("T2_ACC: L16_19_raw_1.36 - L11_18_raw_1.36", M("L16_19_raw_1.36")["w_acc"] - M("L11_18_raw_1.36")["w_acc"]),
        paired_test("T3_ACC: L16_19_raw_1.36 - Plain_Replay_noM", M("L16_19_raw_1.36")["w_acc"] - M("Plain_Replay_noM")["w_acc"]),
        paired_test("T4_ACC: L16_19_raw_1.36 - L16_18_raw_1.36 (L19 marginal)", M("L16_19_raw_1.36")["w_acc"] - M("L16_18_raw_1.36")["w_acc"]),
        paired_test("T5_ACC: L11_19_raw_1.36 - L11_18_raw_1.36 (adding L19)", M("L11_19_raw_1.36")["w_acc"] - M("L11_18_raw_1.36")["w_acc"]),
        paired_test("T6_ACC: L16_19_rw_1.36_2.0 - L16_19_raw_1.36", M("L16_19_rw_1.36_2.0")["w_acc"] - M("L16_19_raw_1.36")["w_acc"]),
        paired_test("T7_REL: L16_19_raw_1.36 - L11_18_raw_1.36", M("L16_19_raw_1.36")["w_rel"] - M("L11_18_raw_1.36")["w_rel"]),
        paired_test("T8_2x2_DD_L16_19: (dist-foil)[par] - (dist-foil)[svd2]",
                    (M("L16_19_par_1.36")["w_net_dist"] - M("L16_19_par_1.36")["w_net_foil"])
                    - (M("L16_19_svd16_b2")["w_net_dist"] - M("L16_19_svd16_b2")["w_net_foil"])),
    ]
    write_csv(out_dir / "phase4d_200w_tests.csv", tests)

    # ================= PART 2: 16 Individual KV-Head Dissection (32 worlds) =================
    print("=== Part 2: 16 Individual KV-Head Dissection (L16..19 x 4 KV heads, 32 worlds) ===", flush=True)
    cases32 = all_cases[:64]
    sc32 = all_scopes["item_tail"][:64]
    qs32 = {qk: {"q_ids": qv["q_ids"][:64], "gold": qv["gold"][:64], "foil": qv["foil"][:64] if qv["foil"] is not None else None} for qk, qv in all_qs.items()}
    engine.compute_prefix_cache(cases32)
    self32, _ = generate_self_memos_greedy(engine, tok, cases32, lm_head_full, max_new_tokens=48)
    d_raw32 = extract_single_memo_deltas_on_gpu(engine, cases32, self32, [16, 17, 18, 19], chunk_cases=16)

    bq1 = [_score_batched(engine, cases32, qs32[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
    bq2 = [_score_batched(engine, cases32, qs32[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
    bp1 = _score_batched(engine, cases32, qs32["probe1"]["q_ids"], "M_off", batch_cases=32)
    bp2 = _score_batched(engine, cases32, qs32["probe2"]["q_ids"], "M_off", batch_cases=32)

    head_rows = []
    for l in (16, 17, 18, 19):
        for h in range(4):
            d_ed, l2 = make_single_kv_head_delta(d_raw32, sc32, l, h, 1.3622)
            sq1 = [_score_batched(engine, cases32, qs32[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sq2 = [_score_batched(engine, cases32, qs32[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sp1 = _score_batched(engine, cases32, qs32["probe1"]["q_ids"], "M_off", d_ed, batch_cases=32)
            sp2 = _score_batched(engine, cases32, qs32["probe2"]["q_ids"], "M_off", d_ed, batch_cases=32)
            m = compute_world_metrics(sq1, sq2, sp1, sp2, bq1, bq2, bp1, bp2, qs32)
            acc_d = m["w_acc"] - m["w_acc_b"]
            head_rows.append({
                "layer": l, "kv_head": h, "l2_norm": round(l2, 1),
                "acc_delta": float(acc_d.mean()),
                "acc_p": sign_flip_p_value_fast(acc_d, n_perm=20000, seed=202612),
                "sal_shift": float(m["w_sal"].mean()),
                "rel_mean": float(m["w_rel"].mean()),
                "rel_p": sign_flip_p_value_fast(m["w_rel"], n_perm=20000, seed=202612),
                "net_dist": int(m["w_net_dist"].sum()),
                "net_foil": int(m["w_net_foil"].sum()),
            })
    write_csv(out_dir / "phase4d_16heads.csv", head_rows)

    elapsed = time.monotonic() - t_total
    write_json(out_dir / "run_summary.json", {
        "n_worlds": args.n_worlds, "seed": args.seed,
        "elapsed_sec": round(elapsed, 2), "peak_vram_mb": round(get_vram_peak_mb(), 1),
    })
    print(f"=== PHASE 4-D COMPLETE in {elapsed:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
