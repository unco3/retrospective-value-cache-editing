"""Phase 3-A: Subspace reweighting (alpha*D_par + beta*D_perp), error-transition breakdown, paired SVD-vs-Raw tests, and M_on/Plain_Replay baselines."""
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
from phase15.metrics import accuracy_and_flips, paired_margin, salience_score
from phase15.model_io import DEFAULT_MODEL_DIR, Qwen7BEngine, run_block
from phase15.run_all import get_vram_peak_mb, reset_vram_peak, write_csv, write_json
from phase2.replay_gpu import (
    extract_single_memo_deltas_on_gpu,
    fit_dev_lowrank_basis,
    project_out_basis,
)
from phase2.run_phase2 import _score_batched
from phase2.run_phase25 import build_last_k_masks, compute_scope_l2_norm
from phase2.stats import bootstrap_ci_mean, sign_flip_p_value_fast
from phase2.worlds import generate_phase2_worlds


def make_reweighted_deltas(
    d_raw: Dict[int, np.ndarray],
    d_perp: Dict[int, np.ndarray],
    scope_masks: List[np.ndarray],
    window: Tuple[int, int],
    alpha: float,
    beta: float,
) -> Tuple[Dict[int, torch.Tensor], float]:
    """V' = V + alpha * D_par + beta * D_perp, where D_par = D_raw - D_perp."""
    lo, hi = window
    n_cases = len(scope_masks)
    out = {}
    sq = 0.0
    for l in range(lo, hi):
        raw_l = d_raw[l]
        perp_l = d_perp[l]
        par_l = raw_l - perp_l
        comb = (alpha * par_l + beta * perp_l).astype(np.float32)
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


@torch.inference_mode()
def score_extended_prefix_baseline(
    engine: Qwen7BEngine,
    cases: List[dict],
    extra_tokens_per_case: List[List[int]],
    questions: dict,
    batch_cases: int = 32,
) -> Dict[str, List[np.ndarray]]:
    """
    Score Q1 (4 orders), Q2 (4 orders), probe1, probe2 with an extended visible prefix
    (prefix + extra_tokens, e.g., M_on = prefix + self_memo, or Plain_Replay_noM = prefix + replay).
    """
    dev = engine.device
    n = len(cases)
    ext_prefixes = [c["prefix"] + ext for c, ext in zip(cases, extra_tokens_per_case)]
    ext_lens = torch.tensor([len(p) for p in ext_prefixes], device=dev, dtype=torch.long)

    # Save & restore engine prefix cache cleanly
    orig_cache = engine.prefix_cache
    orig_pl = engine.prefix_lens
    orig_pe = engine.p_ends
    orig_ml = engine.memo_lens

    try:
        # Compute extended prefix KV cache in chunks
        all_k = [[] for _ in range(len(engine.layers))]
        all_v = [[] for _ in range(len(engine.layers))]
        max_len = max(len(p) for p in ext_prefixes)
        for s in range(0, n, batch_cases):
            e = min(s + batch_cases, n)
            sub_p = ext_prefixes[s:e]
            pi = torch.zeros((e - s, max_len), device=dev, dtype=torch.long)
            for j, row in enumerate(sub_p):
                pi[j, : len(row)] = torch.tensor(row, device=dev, dtype=torch.long)
            xp = engine.embed_weight[pi]
            zeros = torch.zeros(e - s, device=dev, dtype=torch.long)
            for l, layer in enumerate(engine.layers):
                xp, (k, v), _ = run_block(layer, xp, engine.rope, zeros)
                all_k[l].append(k)
                all_v[l].append(v)

        engine.prefix_cache = [(torch.cat(all_k[l], dim=0), torch.cat(all_v[l], dim=0)) for l in range(len(engine.layers))]
        engine.prefix_lens = ext_lens
        engine.p_ends = ext_lens
        engine.memo_lens = torch.zeros_like(ext_lens)

        out = {
            "q1": [_score_batched(engine, cases, questions[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=batch_cases) for r in range(4)],
            "q2": [_score_batched(engine, cases, questions[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=batch_cases) for r in range(4)],
            "p1": _score_batched(engine, cases, questions["probe1"]["q_ids"], "M_off", batch_cases=batch_cases),
            "p2": _score_batched(engine, cases, questions["probe2"]["q_ids"], "M_off", batch_cases=batch_cases),
        }
    finally:
        engine.prefix_cache = orig_cache
        engine.prefix_lens = orig_pl
        engine.p_ends = orig_pe
        engine.memo_lens = orig_ml
    return out


def eval_full_diagnostics(
    scores_q1: List[np.ndarray],
    scores_q2: List[np.ndarray],
    scores_p1: np.ndarray,
    scores_p2: np.ndarray,
    base_q1: List[np.ndarray],
    base_q2: List[np.ndarray],
    base_p1: np.ndarray,
    base_p2: np.ndarray,
    questions: dict,
) -> Tuple[dict, np.ndarray, np.ndarray]:
    """
    Return (summary_dict, w_rel [32], w_acc_delta [32]).
    Tracks exact error transitions: distractor->gold, foil->gold, gold->distractor, gold->foil,
    plus salience shift and per-question accuracy.
    """
    n_cases = scores_q1[0].shape[0]
    n_worlds = n_cases // 2

    def analyze_q(prefix_k: str, s_list: List[np.ndarray], b_list: List[np.ndarray]):
        dm_orders = []
        sal_orders = []
        acc_b_w = np.zeros(n_worlds, dtype=np.float64)
        acc_e_w = np.zeros(n_worlds, dtype=np.float64)
        dist2gold = foil2gold = gold2dist = gold2foil = 0
        for r in range(4):
            qk = f"{prefix_k}_r{r}"
            se, sb = s_list[r], b_list[r]
            g = np.asarray(questions[qk]["gold"])
            f = np.asarray(questions[qk]["foil"])
            dm_orders.append(paired_margin(se, g, f) - paired_margin(sb, g, f))
            sal_orders.append(salience_score(se, g, f) - salience_score(sb, g, f))
            pe = se.argmax(axis=1)
            pb = sb.argmax(axis=1)
            acc_b_w += (pb == g).reshape(n_worlds, 2).mean(axis=1) / 4.0
            acc_e_w += (pe == g).reshape(n_worlds, 2).mean(axis=1) / 4.0
            for i in range(n_cases):
                if pb[i] != g[i] and pe[i] == g[i]:
                    if pb[i] == f[i]:
                        foil2gold += 1
                    else:
                        dist2gold += 1
                elif pb[i] == g[i] and pe[i] != g[i]:
                    if pe[i] == f[i]:
                        gold2foil += 1
                    else:
                        gold2dist += 1
        w_dm = np.mean(dm_orders, axis=0).reshape(n_worlds, 2).mean(axis=1)
        w_sal = np.mean(sal_orders, axis=0).reshape(n_worlds, 2).mean(axis=1)
        return w_dm, w_sal, acc_b_w, acc_e_w, dist2gold, foil2gold, gold2dist, gold2foil

    w1, sal1, ab1_w, ae1_w, d2g1, f2g1, g2d1, g2f1 = analyze_q("q1", scores_q1, base_q1)
    w2, sal2, ab2_w, ae2_w, d2g2, f2g2, g2d2, g2f2 = analyze_q("q2", scores_q2, base_q2)
    w_rel = 0.5 * (w1 + w2)
    w_sal = 0.5 * (sal1 + sal2)
    w_acc_b = 0.5 * (ab1_w + ab2_w)
    w_acc_e = 0.5 * (ae1_w + ae2_w)
    w_acc_d = w_acc_e - w_acc_b

    ci_lo, ci_hi = bootstrap_ci_mean(w_rel)
    acc_ci_lo, acc_ci_hi = bootstrap_ci_mean(w_acc_d)

    p1_b = accuracy_and_flips(base_p1, base_p1, questions["probe1"]["gold"])["correct"]
    p1_e = accuracy_and_flips(scores_p1, base_p1, questions["probe1"]["gold"])["correct"]
    p2_b = accuracy_and_flips(base_p2, base_p2, questions["probe2"]["gold"])["correct"]
    p2_e = accuracy_and_flips(scores_p2, base_p2, questions["probe2"]["gold"])["correct"]

    summary = {
        "rel_mean": float(w_rel.mean()),
        "rel_ci95_lo": ci_lo,
        "rel_ci95_hi": ci_hi,
        "rel_pos": int(np.sum(w_rel > 0)),
        "rel_p": sign_flip_p_value_fast(w_rel),
        "salience_shift": float(w_sal.mean()),
        "q1_acc": float(ae1_w.mean()),
        "q2_acc": float(ae2_w.mean()),
        "avg_acc": float(w_acc_e.mean()),
        "avg_acc_delta": float(w_acc_d.mean()),
        "acc_delta_ci95_lo": acc_ci_lo,
        "acc_delta_ci95_hi": acc_ci_hi,
        "acc_delta_p": sign_flip_p_value_fast(w_acc_d),
        "dist_to_gold": d2g1 + d2g2,
        "foil_to_gold": f2g1 + f2g2,
        "gold_to_dist": g2d1 + g2d2,
        "gold_to_foil": g2f1 + g2f2,
        "net_dist_gain": (d2g1 + d2g2) - (g2d1 + g2d2),
        "net_foil_gain": (f2g1 + f2g2) - (g2f1 + g2f2),
        "p1_acc": f"{p1_b}->{p1_e}",
        "p2_acc": f"{p2_b}->{p2_e}",
    }
    return summary, w_rel, w_acc_d


def paired_test_row(name: str, a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    lo, hi = bootstrap_ci_mean(diff)
    return {
        "comparison": name,
        "mean_diff": float(diff.mean()),
        "ci95_lo": lo,
        "ci95_hi": hi,
        "pos_worlds": int(np.sum(diff > 0)),
        "neg_worlds": int(np.sum(diff < 0)),
        "p_paired_perm": sign_flip_p_value_fast(diff),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=HANDOFF_ROOT / "runs" / "phase3a_reweight")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    reset_vram_peak()

    engine, tok = Qwen7BEngine.from_pretrained_dir(args.model_dir, device=args.device, attn_implementation="sdpa")
    cases, scopes, qs = generate_phase2_worlds(tok, n_worlds=32, seed=202602, word_order="A")
    last1 = build_last_k_masks(cases, 1)
    scopes["item_last1"] = [it | l1 for it, l1 in zip(scopes["item"], last1)]

    # Load exact saved self-generated memos
    saved_memos = json.loads((HANDOFF_ROOT / "runs" / "phase2" / "track_2c_self_memos.json").read_text())
    eos_id = tok.eos_token_id
    nl_ids = tok.encode("\n", add_special_tokens=False)
    self_memo_ids = [tok.encode(r["generated"], add_special_tokens=False) + [eos_id] + nl_ids for r in saved_memos["records"]]

    engine.compute_prefix_cache(cases)
    l11_18 = list(range(11, 19))
    d_self_raw = extract_single_memo_deltas_on_gpu(engine, cases, self_memo_ids, l11_18, chunk_cases=16)

    basis_r16 = fit_dev_lowrank_basis(l11_18, rank=16)
    basis_r32 = fit_dev_lowrank_basis(l11_18, rank=32)
    d_perp16 = project_out_basis(d_self_raw, basis_r16)
    d_perp32 = project_out_basis(d_self_raw, basis_r32)

    # 1. Precompute M_off and EIM_off BASE
    base = {}
    for m_mode in ("M_off", "EIM_off"):
        base[m_mode] = {
            "q1": [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], m_mode) for r in range(4)],
            "q2": [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], m_mode) for r in range(4)],
            "p1": _score_batched(engine, cases, qs["probe1"]["q_ids"], m_mode),
            "p2": _score_batched(engine, cases, qs["probe2"]["q_ids"], m_mode),
        }

    # 2. Compute M_on (self-memo visible upper bound) and Plain_Replay_noM (replay P without memo)
    print("Evaluating M_on (memo-visible) and Plain_Replay_noM baselines...", flush=True)
    m_on = score_extended_prefix_baseline(engine, cases, self_memo_ids, qs)
    plain_rep = score_extended_prefix_baseline(engine, cases, [c["replay"] for c in cases], qs)

    rows = []
    w_rel_store: Dict[str, np.ndarray] = {}
    w_acc_store: Dict[str, np.ndarray] = {}

    for b_name, b_res in (("M_on_memo_visible", m_on), ("Plain_Replay_noM", plain_rep)):
        st, wr, wa = eval_full_diagnostics(
            b_res["q1"], b_res["q2"], b_res["p1"], b_res["p2"],
            base["M_off"]["q1"], base["M_off"]["q2"], base["M_off"]["p1"], base["M_off"]["p2"], qs,
        )
        rows.append({"mask": "M_off", "scope": "baseline", "basis": "none", "alpha": 0.0, "beta": 0.0, "l2_norm": 0.0, "label": b_name, **st})
        w_rel_store[f"M_off|{b_name}"] = wr
        w_acc_store[f"M_off|{b_name}"] = wa

    # 3. Subspace Reweighting Grid
    grid_svd16 = [
        (0.6811, 0.6811, "raw_eq_svd16_b1"),
        (1.3622, 1.3622, "raw_eq_svd16_b2"),
        (0.0, 1.0, "svd16_b1"),
        (0.0, 2.0, "svd16_b2"),
        (0.0, 3.0, "svd16_b3"),
        (0.75, 0.0, "par_only_0.75"),
        (1.3622, 0.0, "par_only_1.36"),
        (0.5, 2.0, "reweight_0.5_2.0"),
        (0.75, 2.0, "reweight_0.75_2.0"),
        (1.0, 2.0, "reweight_1.0_2.0"),
        (1.3622, 2.0, "reweight_1.36_2.0"),
        (0.75, 3.0, "reweight_0.75_3.0"),
        (1.0, 3.0, "reweight_1.0_3.0"),
        (1.3622, 3.0, "reweight_1.36_3.0"),
    ]
    grid_svd32 = [
        (0.0, 2.0, "svd32_b2"),
        (0.75, 2.0, "reweight32_0.75_2.0"),
        (1.0, 2.0, "reweight32_1.0_2.0"),
        (1.0, 3.0, "reweight32_1.0_3.0"),
        (1.3622, 2.0, "reweight32_1.36_2.0"),
    ]
    grid_sparse = [
        (1.3622, 1.3622, "sparse_raw_1.36"),
        (0.0, 2.0, "sparse_svd16_b2"),
        (1.0, 2.0, "sparse_rw_1.0_2.0"),
        (1.3622, 2.0, "sparse_rw_1.36_2.0"),
        (1.3622, 3.0, "sparse_rw_1.36_3.0"),
    ]

    all_jobs = []
    for m_mode in ("M_off", "EIM_off"):
        for a, b, lbl in grid_svd16:
            all_jobs.append((m_mode, "item_tail", "svd16", d_perp16, a, b, lbl))
    for a, b, lbl in grid_svd32:
        all_jobs.append(("M_off", "item_tail", "svd32", d_perp32, a, b, lbl))
    for a, b, lbl in grid_sparse:
        all_jobs.append(("M_off", "item_last1", "svd16", d_perp16, a, b, lbl))

    print(f"Running {len(all_jobs)} subspace reweighting conditions...", flush=True)
    for m_mode, sc_name, b_name, d_perp, alpha, beta, lbl in all_jobs:
        d_ed, l2 = make_reweighted_deltas(d_self_raw, d_perp, scopes[sc_name], (11, 19), alpha, beta)
        sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], m_mode, d_ed) for r in range(4)]
        sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], m_mode, d_ed) for r in range(4)]
        sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], m_mode, d_ed)
        sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], m_mode, d_ed)
        st, wr, wa = eval_full_diagnostics(
            sq1, sq2, sp1, sp2,
            base[m_mode]["q1"], base[m_mode]["q2"], base[m_mode]["p1"], base[m_mode]["p2"], qs,
        )
        rows.append({
            "mask": m_mode, "scope": sc_name, "basis": b_name,
            "alpha": round(alpha, 4), "beta": round(beta, 4), "l2_norm": round(l2, 1),
            "label": lbl, **st,
        })
        w_rel_store[f"{m_mode}|{lbl}"] = wr
        w_acc_store[f"{m_mode}|{lbl}"] = wa

    write_csv(out_dir / "phase3a_grid.csv", rows)

    # 4. Paired world-level hypothesis tests (SVD vs Raw at matched L2 norm, Reweight vs Raw)
    paired_tests = [
        paired_test_row("EIM_off_REL: svd16_b1 - raw_eq_svd16_b1 (L2=1064.6)", w_rel_store["EIM_off|svd16_b1"], w_rel_store["EIM_off|raw_eq_svd16_b1"]),
        paired_test_row("EIM_off_REL: svd16_b2 - raw_eq_svd16_b2 (L2=2129.2)", w_rel_store["EIM_off|svd16_b2"], w_rel_store["EIM_off|raw_eq_svd16_b2"]),
        paired_test_row("EIM_off_REL: reweight_1.0_2.0 - raw_eq_svd16_b2", w_rel_store["EIM_off|reweight_1.0_2.0"], w_rel_store["EIM_off|raw_eq_svd16_b2"]),
        paired_test_row("M_off_ACC: raw_eq_svd16_b2 - BASE", w_acc_store["M_off|raw_eq_svd16_b2"], np.zeros(32)),
        paired_test_row("M_off_ACC: reweight_1.36_2.0 - raw_eq_svd16_b2", w_acc_store["M_off|reweight_1.36_2.0"], w_acc_store["M_off|raw_eq_svd16_b2"]),
        paired_test_row("M_off_ACC: reweight_1.36_3.0 - raw_eq_svd16_b2", w_acc_store["M_off|reweight_1.36_3.0"], w_acc_store["M_off|raw_eq_svd16_b2"]),
        paired_test_row("M_off_ACC: par_only_1.36 - BASE", w_acc_store["M_off|par_only_1.36"], np.zeros(32)),
        paired_test_row("M_off_ACC: reweight_1.36_2.0 - par_only_1.36", w_acc_store["M_off|reweight_1.36_2.0"], w_acc_store["M_off|par_only_1.36"]),
        paired_test_row("M_off_REL: reweight_1.36_2.0 - par_only_1.36", w_rel_store["M_off|reweight_1.36_2.0"], w_rel_store["M_off|par_only_1.36"]),
    ]
    write_csv(out_dir / "phase3a_paired_tests.csv", paired_tests)

    elapsed = time.monotonic() - t0
    vram_mb = get_vram_peak_mb()
    write_json(out_dir / "run_summary.json", {
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": round(vram_mb, 1),
        "n_rows": len(rows),
    })
    print(f"=== PHASE 3-A COMPLETE ({len(rows)} rows) in {elapsed:.1f}s, peak VRAM {vram_mb:.0f} MiB ===", flush=True)


if __name__ == "__main__":
    main()
