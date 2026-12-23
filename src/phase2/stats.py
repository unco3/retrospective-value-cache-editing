"""Statistics for N=16/32 confirmatory worlds: bootstrap CI, permutation p-value, simultaneous Q1&Q2."""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Sequence

import numpy as np


def sign_flip_p_value_fast(world_vals: np.ndarray, n_perm: int = 20000, seed: int = 2026) -> float:
    """Exact two-sided sign-flip p-value for N<=14, Monte-Carlo (n_perm) for larger N."""
    x = np.asarray(world_vals, dtype=np.float64)
    n = len(x)
    if n == 0:
        return 1.0
    obs = abs(float(x.sum()))
    if n <= 14:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        return float(np.mean(np.abs(signs @ x) >= obs - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    ge = int(np.sum(np.abs(signs @ x) >= obs - 1e-12))
    return float((ge + 1) / (n_perm + 1))


def bootstrap_ci_mean(world_vals: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> Tuple[float, float]:
    x = np.asarray(world_vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_confirmatory(
    w_q1: np.ndarray,
    w_q2: np.ndarray,
    adjacent_flags: Sequence[bool],
) -> dict:
    w1 = np.asarray(w_q1, dtype=np.float64)
    w2 = np.asarray(w_q2, dtype=np.float64)
    w_rel = 0.5 * (w1 + w2)
    w_bias = 0.5 * (w1 - w2)
    n = len(w_rel)
    ci_lo, ci_hi = bootstrap_ci_mean(w_rel)
    adj = np.asarray(adjacent_flags, dtype=bool)

    return {
        "n_worlds": n,
        "q1_mean": float(w1.mean()),
        "q1_pos": int(np.sum(w1 > 0)),
        "q2_mean": float(w2.mean()),
        "q2_pos": int(np.sum(w2 > 0)),
        "both_q1_q2_pos": int(np.sum((w1 > 0) & (w2 > 0))),
        "rel_mean": float(w_rel.mean()),
        "rel_med": float(np.median(w_rel)),
        "rel_ci95_lo": ci_lo,
        "rel_ci95_hi": ci_hi,
        "rel_pos": int(np.sum(w_rel > 0)),
        "rel_p": sign_flip_p_value_fast(w_rel),
        "bias_mean": float(w_bias.mean()),
        "bias_abs_mean": float(np.abs(w_bias).mean()),
        "rel_adj_mean": float(w_rel[adj].mean()) if adj.any() else 0.0,
        "rel_nonadj_mean": float(w_rel[~adj].mean()) if (~adj).any() else 0.0,
        "rel_adj_pos": int(np.sum(w_rel[adj] > 0)) if adj.any() else 0,
        "rel_nonadj_pos": int(np.sum(w_rel[~adj] > 0)) if (~adj).any() else 0,
    }
