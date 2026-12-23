"""Metrics, world-level statistics, sign-flip p-values, and relative update diagnostics."""
from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence

import numpy as np


def sign_flip_p_value(world_vals: np.ndarray) -> float:
    """Exact two-sided paired sign-flip p-value across worlds (exploratory)."""
    x = np.asarray(world_vals, dtype=np.float64)
    n = len(x)
    if n == 0:
        return 1.0
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
    obs = abs(float(x.sum()))
    return float(np.mean(np.abs(signs @ x) >= obs - 1e-12))


def summarize_world_vector(world_vals: np.ndarray) -> dict:
    """Return mean, median, LOO min/max, positive/negative counts, p-value, and per-world values."""
    x = np.asarray(world_vals, dtype=np.float64)
    n = len(x)
    loo = [float(np.delete(x, i).mean()) for i in range(n)] if n > 1 else [float(x[0])]
    res = {
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "loo_min": float(min(loo)),
        "loo_max": float(max(loo)),
        "pos_worlds": int(np.sum(x > 0)),
        "neg_worlds": int(np.sum(x < 0)),
        "p_signflip_2sided": sign_flip_p_value(x),
    }
    for w, v in enumerate(x):
        res[f"w{w}"] = float(v)
    return res


def paired_margin(scores: np.ndarray, gold: Sequence[int], foil: Sequence[int]) -> np.ndarray:
    """scores: [..., n_cases, 4] -> m = logit(g) - logit(f), shape [..., n_cases]."""
    g = np.asarray(gold, dtype=np.int64)
    f = np.asarray(foil, dtype=np.int64)
    idx = np.arange(len(g))
    return scores[..., idx, g] - scores[..., idx, f]


def salience_score(scores: np.ndarray, gold: Sequence[int], foil: Sequence[int]) -> np.ndarray:
    """(logit(g) + logit(f))/2 - (sum_other)/2 = logit(g) + logit(f) - sum_all/2."""
    g = np.asarray(gold, dtype=np.int64)
    f = np.asarray(foil, dtype=np.int64)
    idx = np.arange(len(g))
    return (scores[..., idx, g] + scores[..., idx, f]) - 0.5 * scores.sum(axis=-1)


def accuracy_and_flips(
    scores: np.ndarray,
    base_scores: np.ndarray,
    gold: Sequence[int],
) -> dict:
    """scores, base_scores: [n_cases, 4]."""
    g = np.asarray(gold, dtype=np.int64)
    pred = scores.argmax(axis=-1)
    base_pred = base_scores.argmax(axis=-1)
    correct = int(np.sum(pred == g))
    base_correct = int(np.sum(base_pred == g))
    w2r = int(np.sum((base_pred != g) & (pred == g)))
    r2w = int(np.sum((base_pred == g) & (pred != g)))
    changed = int(np.sum(pred != base_pred))
    return {
        "correct": correct,
        "total": len(g),
        "base_correct": base_correct,
        "wrong_to_right": w2r,
        "right_to_wrong": r2w,
        "changed": changed,
    }


def evaluate_plus_minus_orders(
    scores_plus_by_order: List[np.ndarray],
    scores_minus_by_order: List[np.ndarray],
    scores_base_by_order: List[np.ndarray],
    golds_by_order: List[Sequence[int]],
    foils_by_order: List[Sequence[int]],
) -> dict:
    """
    Evaluate across R cyclic orders (R=1 or R=4).
    Each scores_*_by_order[r] has shape [n_cases, 4].
    Computes:
      - d_order[r, c] = m(plus) - m(minus)
      - d_case[c] = mean over r of d_order[r, c]
      - d_world[w] = mean over 2 variants of d_case
      - plus_vs_base_world[w], minus_vs_base_world[w]
      - accuracy, w2r, r2w, salience shift (averaged over orders)
    """
    n_orders = len(scores_plus_by_order)
    n_cases = scores_plus_by_order[0].shape[0]
    n_worlds = n_cases // 2

    d_orders = []
    pvb_orders = []
    mvb_orders = []
    sal_p_orders = []
    sal_m_orders = []
    sal_b_orders = []
    acc_p = acc_m = acc_b = w2r_p = r2w_p = w2r_m = r2w_m = 0

    for r in range(n_orders):
        sp = scores_plus_by_order[r]
        sm = scores_minus_by_order[r]
        sb = scores_base_by_order[r]
        g = golds_by_order[r]
        f = foils_by_order[r]

        mp = paired_margin(sp, g, f)
        mm = paired_margin(sm, g, f)
        mb = paired_margin(sb, g, f)
        d_orders.append(mp - mm)
        pvb_orders.append(mp - mb)
        mvb_orders.append(mm - mb)

        sal_p_orders.append(salience_score(sp, g, f))
        sal_m_orders.append(salience_score(sm, g, f))
        sal_b_orders.append(salience_score(sb, g, f))

        fp = accuracy_and_flips(sp, sb, g)
        fm = accuracy_and_flips(sm, sb, g)
        acc_p += fp["correct"]
        acc_m += fm["correct"]
        acc_b += fp["base_correct"]
        w2r_p += fp["wrong_to_right"]
        r2w_p += fp["right_to_wrong"]
        w2r_m += fm["wrong_to_right"]
        r2w_m += fm["right_to_wrong"]

    d_case = np.mean(d_orders, axis=0)  # [n_cases]
    d_world = d_case.reshape(n_worlds, 2).mean(axis=1)
    pvb_world = np.mean(pvb_orders, axis=0).reshape(n_worlds, 2).mean(axis=1)
    mvb_world = np.mean(mvb_orders, axis=0).reshape(n_worlds, 2).mean(axis=1)
    sal_p_shift = (np.mean(sal_p_orders, axis=0) - np.mean(sal_b_orders, axis=0)).reshape(n_worlds, 2).mean(axis=1)
    sal_m_shift = (np.mean(sal_m_orders, axis=0) - np.mean(sal_b_orders, axis=0)).reshape(n_worlds, 2).mean(axis=1)

    total_q = n_orders * n_cases
    return {
        "n_orders": n_orders,
        "d_case": d_case.tolist(),
        "d_world": d_world.tolist(),
        "d_summary": summarize_world_vector(d_world),
        "plus_vs_base_mean": float(pvb_world.mean()),
        "minus_vs_base_mean": float(mvb_world.mean()),
        "salience_plus_shift": float(sal_p_shift.mean()),
        "salience_minus_shift": float(sal_m_shift.mean()),
        "correct_base": acc_b,
        "correct_plus": acc_p,
        "correct_minus": acc_m,
        "total_evals": total_q,
        "acc_base": acc_b / total_q,
        "acc_plus": acc_p / total_q,
        "acc_minus": acc_m / total_q,
        "w2r_plus": w2r_p,
        "r2w_plus": r2w_p,
        "w2r_minus": w2r_m,
        "r2w_minus": r2w_m,
    }


def relative_update_stats(
    delta_layers: np.ndarray,
    old_norm_layers: np.ndarray,
    cases: List[dict],
    scope_masks: List[np.ndarray],
    beta: float,
) -> dict:
    """
    Pre-run estimate of relative update ||beta * D|| / old_norm across active layers,
    cases, and scoped positions.
    delta_layers: [n_active_layers, n_cases, N, H, D]
    old_norm_layers: [n_active_layers, n_cases, N]
    """
    rels = []
    total_energy = 0.0
    total_positions = 0
    for c, case in enumerate(cases):
        m = scope_masks[c]
        n_pos = len(case["positions"])
        idx = np.where(m)[0]
        total_positions += len(idx)
        d_sub = beta * delta_layers[:, c, idx]  # [L_act, n_sel, H, D]
        n_sub = np.maximum(old_norm_layers[:, c, idx], 1e-12)  # [L_act, n_sel]
        d_norm = np.linalg.norm(d_sub.reshape(d_sub.shape[0], len(idx), -1), axis=-1)
        total_energy += float(np.sum(d_sub.astype(np.float64) ** 2))
        rels.append((d_norm / n_sub).ravel())
    all_rel = np.concatenate(rels) if rels else np.array([0.0])
    return {
        "beta": beta,
        "positions_per_layer_all_cases": total_positions,
        "total_energy": total_energy,
        "rel_p50": float(np.percentile(all_rel, 50)),
        "rel_p95": float(np.percentile(all_rel, 95)),
        "rel_max": float(np.max(all_rel)),
        "gt_10pct_rate": float(np.mean(all_rel > 0.10)),
    }
