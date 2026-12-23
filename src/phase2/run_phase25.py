"""Phase 2.5: Matched-beta & matched-norm raw vs SVD (r=8/16/32), self-memo stratification, and clause-final writeback."""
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
from phase15.metrics import accuracy_and_flips, paired_margin
from phase15.model_io import DEFAULT_MODEL_DIR, Qwen7BEngine
from phase15.run_all import get_vram_peak_mb, reset_vram_peak, write_csv, write_json
from phase2.replay_gpu import (
    extract_single_memo_deltas_on_gpu,
    fit_dev_lowrank_basis,
    project_out_basis,
)
from phase2.run_phase2 import _mask_deltas_dict, _score_batched
from phase2.stats import bootstrap_ci_mean, sign_flip_p_value_fast
from phase2.worlds import generate_phase2_worlds


def compute_scope_l2_norm(
    deltas_by_layer: Dict[int, np.ndarray],
    scope_masks: List[np.ndarray],
    window: Tuple[int, int],
) -> float:
    lo, hi = window
    sq = 0.0
    for l in range(lo, hi):
        arr = deltas_by_layer[l]
        for c, m in enumerate(scope_masks):
            idx = np.where(m)[0]
            sq += float(np.sum(arr[c, idx].astype(np.float64) ** 2))
    return math.sqrt(sq)


def build_last_k_masks(cases: List[dict], k: int) -> List[np.ndarray]:
    masks = []
    for c in cases:
        pos_len = len(c["positions"])
        m = np.zeros(pos_len, dtype=bool)
        offset = 0
        for rec in c["records"]:
            L = len(rec)
            m[offset + max(0, L - k) : offset + L] = True
            offset += L
        assert offset == pos_len
        masks.append(m)
    return masks


def eval_stratified(
    engine: Qwen7BEngine,
    cases: List[dict],
    questions: dict,
    mask_mode: str,
    d_edit: Dict[int, torch.Tensor],
    base_q1: List[np.ndarray],
    base_q2: List[np.ndarray],
    base_p1: np.ndarray,
    base_p2: np.ndarray,
    correct_mask_cases: np.ndarray,
) -> dict:
    """Evaluate full 32-world stats + case-level stratified stats (correct 39 vs wrong 25)."""
    n_cases = len(cases)
    n_worlds = n_cases // 2

    def eval_q(prefix_k: str, base_list: List[np.ndarray]):
        dm_orders = []
        acc_b_all = acc_e_all = 0
        acc_b_ok = acc_e_ok = 0
        acc_b_ng = acc_e_ng = 0
        ok_idx = np.where(correct_mask_cases)[0]
        ng_idx = np.where(~correct_mask_cases)[0]
        for r in range(4):
            qk = f"{prefix_k}_r{r}"
            se = _score_batched(engine, cases, questions[qk]["q_ids"], mask_mode, d_edit)
            sb = base_list[r]
            g, f = np.asarray(questions[qk]["gold"]), np.asarray(questions[qk]["foil"])
            dm_orders.append(paired_margin(se, g, f) - paired_margin(sb, g, f))
            pred_b = sb.argmax(axis=1)
            pred_e = se.argmax(axis=1)
            acc_b_all += int(np.sum(pred_b == g))
            acc_e_all += int(np.sum(pred_e == g))
            acc_b_ok += int(np.sum(pred_b[ok_idx] == g[ok_idx]))
            acc_e_ok += int(np.sum(pred_e[ok_idx] == g[ok_idx]))
            acc_b_ng += int(np.sum(pred_b[ng_idx] == g[ng_idx]))
            acc_e_ng += int(np.sum(pred_e[ng_idx] == g[ng_idx]))
        c_dm = np.mean(dm_orders, axis=0)  # [n_cases]
        n_ok = len(ok_idx) * 4
        n_ng = len(ng_idx) * 4
        return (
            c_dm,
            acc_b_all / (n_cases * 4),
            acc_e_all / (n_cases * 4),
            acc_b_ok / n_ok,
            acc_e_ok / n_ok,
            acc_b_ng / n_ng,
            acc_e_ng / n_ng,
        )

    c1, ab1, ae1, ab1_ok, ae1_ok, ab1_ng, ae1_ng = eval_q("q1", base_q1)
    c2, ab2, ae2, ab2_ok, ae2_ok, ab2_ng, ae2_ng = eval_q("q2", base_q2)
    c_rel = 0.5 * (c1 + c2)  # [n_cases]
    w_rel = c_rel.reshape(n_worlds, 2).mean(axis=1)
    ci_lo, ci_hi = bootstrap_ci_mean(w_rel)

    ok_rel = c_rel[correct_mask_cases]
    ng_rel = c_rel[~correct_mask_cases]

    # Probes[1:3]
    s1 = _score_batched(engine, cases, questions["probe1"]["q_ids"], mask_mode, d_edit)
    s2 = _score_batched(engine, cases, questions["probe2"]["q_ids"], mask_mode, d_edit)
    p1_b = accuracy_and_flips(base_p1, base_p1, questions["probe1"]["gold"])["correct"]
    p1_e = accuracy_and_flips(s1, base_p1, questions["probe1"]["gold"])["correct"]
    p2_b = accuracy_and_flips(base_p2, base_p2, questions["probe2"]["gold"])["correct"]
    p2_e = accuracy_and_flips(s2, base_p2, questions["probe2"]["gold"])["correct"]

    return {
        "rel_mean": float(w_rel.mean()),
        "rel_ci95_lo": ci_lo,
        "rel_ci95_hi": ci_hi,
        "rel_pos": int(np.sum(w_rel > 0)),
        "rel_p": sign_flip_p_value_fast(w_rel),
        "ok39_rel_mean": float(ok_rel.mean()),
        "ok39_rel_pos": int(np.sum(ok_rel > 0)),
        "ok39_rel_p": sign_flip_p_value_fast(ok_rel),
        "ng25_rel_mean": float(ng_rel.mean()),
        "ng25_rel_pos": int(np.sum(ng_rel > 0)),
        "q1_acc_base": ab1,
        "q1_acc_edit": ae1,
        "q2_acc_base": ab2,
        "q2_acc_edit": ae2,
        "ok39_q1_acc_edit": ae1_ok,
        "ok39_q2_acc_edit": ae2_ok,
        "ok39_q1_acc_base": ab1_ok,
        "ok39_q2_acc_base": ab2_ok,
        "ng25_q1_acc_edit": ae1_ng,
        "ng25_q2_acc_edit": ae2_ng,
        "p1_acc": f"{p1_b}->{p1_e}",
        "p2_acc": f"{p2_b}->{p2_e}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=HANDOFF_ROOT / "runs" / "phase25_svd_audit")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    reset_vram_peak()

    engine, tok = Qwen7BEngine.from_pretrained_dir(args.model_dir, device=args.device, attn_implementation="sdpa")
    cases, scopes, qs = generate_phase2_worlds(tok, n_worlds=32, seed=202602, word_order="A")
    scopes["last2"] = build_last_k_masks(cases, 2)
    scopes["last1"] = build_last_k_masks(cases, 1)

    # Load exact saved self-generated memos from Track 2-C
    saved_memos = json.loads((HANDOFF_ROOT / "runs" / "phase2" / "track_2c_self_memos.json").read_text())
    recs = saved_memos["records"]
    assert len(recs) == len(cases)
    eos_id = tok.eos_token_id
    nl_ids = tok.encode("\n", add_special_tokens=False)
    self_memo_ids = [tok.encode(r["generated"], add_special_tokens=False) + [eos_id] + nl_ids for r in recs]
    correct_mask = np.array([bool(r["both_correct"]) for r in recs], dtype=bool)
    print(f"Loaded {len(recs)} saved self-memos: {int(correct_mask.sum())} correct, {int((~correct_mask).sum())} wrong", flush=True)

    engine.compute_prefix_cache(cases)
    l11_18 = list(range(11, 19))
    d_self_raw = extract_single_memo_deltas_on_gpu(engine, cases, self_memo_ids, l11_18, chunk_cases=16)

    basis_r8 = fit_dev_lowrank_basis(l11_18, rank=8)
    basis_r16 = fit_dev_lowrank_basis(l11_18, rank=16)
    basis_r32 = fit_dev_lowrank_basis(l11_18, rank=32)

    d_svd8 = project_out_basis(d_self_raw, basis_r8)
    d_svd16 = project_out_basis(d_self_raw, basis_r16)
    d_svd32 = project_out_basis(d_self_raw, basis_r32)

    # Compute exact L2 norms for matched-norm comparison
    norm_report = {}
    for sc_name in ("item_tail", "last2", "last1"):
        n_raw = compute_scope_l2_norm(d_self_raw, scopes[sc_name], (11, 19))
        n_s8 = compute_scope_l2_norm(d_svd8, scopes[sc_name], (11, 19))
        n_s16 = compute_scope_l2_norm(d_svd16, scopes[sc_name], (11, 19))
        n_s32 = compute_scope_l2_norm(d_svd32, scopes[sc_name], (11, 19))
        norm_report[sc_name] = {
            "raw": n_raw, "svd8": n_s8, "svd16": n_s16, "svd32": n_s32,
            "svd8_over_raw": n_s8 / n_raw, "svd16_over_raw": n_s16 / n_raw, "svd32_over_raw": n_s32 / n_raw,
        }
    write_json(out_dir / "norm_ratios.json", norm_report)
    print(f"Norm ratios (item_tail): svd8/raw={norm_report['item_tail']['svd8_over_raw']:.3f}, "
          f"svd16/raw={norm_report['item_tail']['svd16_over_raw']:.3f}, "
          f"svd32/raw={norm_report['item_tail']['svd32_over_raw']:.3f}", flush=True)

    # Precompute BASE
    base = {}
    for m_mode in ("EIM_off", "M_off"):
        base[m_mode] = {
            "q1": [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], m_mode) for r in range(4)],
            "q2": [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], m_mode) for r in range(4)],
            "p1": _score_batched(engine, cases, qs["probe1"]["q_ids"], m_mode),
            "p2": _score_batched(engine, cases, qs["probe2"]["q_ids"], m_mode),
        }

    # Build evaluation list:
    # 1. item_tail: matched-beta (0.25, 0.5, 1.0, 2.0) for raw, svd8, svd16, svd32
    #    PLUS matched-L2-norm raw matching svd16 at beta=1.0 and beta=2.0
    # 2. last2: matched-beta (0.25, 0.5, 1.0, 2.0) for raw and svd16 (plus matched-norm raw)
    # 3. last1: beta=1.0, 2.0 for raw and svd16
    method_maps = {"raw": d_self_raw, "svd8": d_svd8, "svd16": d_svd16, "svd32": d_svd32}
    specs = []
    for m_mode in ("EIM_off", "M_off"):
        # item_tail matched-beta
        for m_name in ("raw", "svd8", "svd16", "svd32"):
            for beta in (0.25, 0.5, 1.0, 2.0):
                specs.append((m_mode, "item_tail", m_name, beta, "matched_beta"))
        # item_tail matched-norm (raw scaled to exact L2 norm of svd16 at beta=1.0, 2.0)
        ratio16 = norm_report["item_tail"]["svd16_over_raw"]
        for ref_b in (1.0, 2.0):
            specs.append((m_mode, "item_tail", "raw", ref_b * ratio16, f"raw_norm_eq_svd16_b{ref_b:g}"))
        # last2 (clause-final 2 tokens)
        for m_name in ("raw", "svd16"):
            for beta in (0.5, 1.0, 2.0):
                specs.append((m_mode, "last2", m_name, beta, "matched_beta"))
        ratio16_l2 = norm_report["last2"]["svd16_over_raw"]
        specs.append((m_mode, "last2", "raw", 2.0 * ratio16_l2, "raw_norm_eq_svd16_b2"))
        # last1 (period only)
        for m_name in ("raw", "svd16"):
            specs.append((m_mode, "last1", m_name, 2.0, "matched_beta"))

    rows = []
    for m_mode, sc_name, m_name, beta, tag in specs:
        d_ed = _mask_deltas_dict(method_maps[m_name], scopes[sc_name], (11, 19), beta, +1.0)
        eff_norm = norm_report[sc_name][m_name] * beta
        st = eval_stratified(
            engine, cases, qs, m_mode, d_ed,
            base[m_mode]["q1"], base[m_mode]["q2"],
            base[m_mode]["p1"], base[m_mode]["p2"],
            correct_mask,
        )
        rows.append({
            "mask": m_mode, "scope": sc_name, "method": m_name,
            "beta": round(beta, 4), "tag": tag, "update_l2_norm": round(eff_norm, 2),
            **st,
        })

    write_csv(out_dir / "phase25_results.csv", rows)
    elapsed = time.monotonic() - t0
    vram_mb = get_vram_peak_mb()
    write_json(out_dir / "run_summary.json", {
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": round(vram_mb, 1),
        "n_rows": len(rows),
    })
    print(f"=== PHASE 2.5 COMPLETE ({len(rows)} rows) in {elapsed:.1f}s, peak VRAM {vram_mb:.0f} MiB ===", flush=True)


if __name__ == "__main__":
    main()
