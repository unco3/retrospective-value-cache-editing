"""Run Phase 2: Track 2-A (32-world confirmatory + semantic purity), Track 2-B (word-order reversal), Track 2-C (non-oracle + self-memo)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open

from phase15.data_utils import HANDOFF_ROOT
from phase15.metrics import accuracy_and_flips, paired_margin
from phase15.model_io import DEFAULT_MODEL_DIR, Qwen7BEngine
from phase15.run_all import get_vram_peak_mb, reset_vram_peak, write_csv, write_json
from phase2.replay_gpu import (
    extract_hadamard_on_gpu,
    extract_single_memo_deltas_on_gpu,
    fit_dev_lowrank_basis,
    generate_self_memos_greedy,
    project_out_basis,
)
from phase2.stats import summarize_confirmatory
from phase2.worlds import generate_phase2_worlds


def _mask_deltas_dict(
    deltas_by_layer: Dict[int, np.ndarray],
    scope_masks: List[np.ndarray],
    window: Tuple[int, int],
    beta: float,
    sign: float = 1.0,
) -> Dict[int, torch.Tensor]:
    lo, hi = window
    n_cases = len(scope_masks)
    out = {}
    for l in range(lo, hi):
        d = torch.from_numpy(deltas_by_layer[l].copy()).float() * (sign * beta)
        for c in range(n_cases):
            m = scope_masks[c]
            n_pos = len(m)
            if not m.all():
                d[c, :n_pos] *= torch.from_numpy(m).view(n_pos, 1, 1)
            if n_pos < d.shape[1]:
                d[c, n_pos:] = 0.0
        out[l] = d
    return out


def _random_deltas_dict(
    ref_by_layer: Dict[int, np.ndarray],
    scope_masks: List[np.ndarray],
    window: Tuple[int, int],
    beta: float,
    sign: float,
    seed: int,
) -> Dict[int, torch.Tensor]:
    lo, hi = window
    n_cases = len(scope_masks)
    n_worlds = n_cases // 2
    out = {}
    for l in range(lo, hi):
        ref = torch.from_numpy(ref_by_layer[l].copy()).float() * beta
        g = torch.Generator().manual_seed(seed + l)
        noise = torch.randn((n_worlds, *ref.shape[1:]), generator=g).repeat_interleave(2, dim=0)
        nn = noise.flatten(-2).norm(dim=-1)[..., None, None].clamp_min(1e-12)
        rn = ref.flatten(-2).norm(dim=-1)[..., None, None]
        d = (noise / nn) * rn * sign
        for c in range(n_cases):
            m = scope_masks[c]
            n_pos = len(m)
            if not m.all():
                d[c, :n_pos] *= torch.from_numpy(m).view(n_pos, 1, 1)
            if n_pos < d.shape[1]:
                d[c, n_pos:] = 0.0
        out[l] = d
    return out


def _score_batched(
    engine: Qwen7BEngine,
    cases: List[dict],
    q_ids: List[List[int]],
    mask_mode: str,
    layer_deltas: Optional[Dict[int, torch.Tensor]] = None,
    batch_cases: int = 32,
) -> np.ndarray:
    """Score cases in chunks if n_cases > batch_cases to keep VRAM low."""
    n = len(cases)
    if n <= batch_cases:
        return engine.score_questions(cases, q_ids, mask_mode, layer_deltas=layer_deltas)["scores"]
    # Temporarily slice engine prefix cache per chunk
    full_cache = engine.prefix_cache
    full_pl = engine.prefix_lens
    full_pe = engine.p_ends
    full_ml = engine.memo_lens
    outs = []
    try:
        for s in range(0, n, batch_cases):
            e = min(s + batch_cases, n)
            engine.prefix_cache = [(k[s:e], v[s:e]) for k, v in full_cache]
            engine.prefix_lens = full_pl[s:e]
            engine.p_ends = full_pe[s:e]
            engine.memo_lens = full_ml[s:e]
            sub_d = {l: t[s:e] for l, t in layer_deltas.items()} if layer_deltas is not None else None
            outs.append(engine.score_questions(cases[s:e], q_ids[s:e], mask_mode, layer_deltas=sub_d)["scores"])
    finally:
        engine.prefix_cache = full_cache
        engine.prefix_lens = full_pl
        engine.p_ends = full_pe
        engine.memo_lens = full_ml
    return np.concatenate(outs, axis=0)


def eval_plus_minus_q1_q2(
    engine: Qwen7BEngine,
    cases: List[dict],
    questions: dict,
    mask_mode: str,
    d_plus: Dict[int, torch.Tensor],
    d_minus: Dict[int, torch.Tensor],
    base_q1: List[np.ndarray],
    base_q2: List[np.ndarray],
    adj_flags: List[bool],
) -> dict:
    n_worlds = len(cases) // 2

    def eval_one(prefix_k: str, base_list: List[np.ndarray]):
        d_orders = []
        acc_b = acc_p = acc_m = w2r_p = r2w_p = 0
        for r in range(4):
            qk = f"{prefix_k}_r{r}"
            sp = _score_batched(engine, cases, questions[qk]["q_ids"], mask_mode, d_plus)
            sm = _score_batched(engine, cases, questions[qk]["q_ids"], mask_mode, d_minus)
            sb = base_list[r]
            g, f = questions[qk]["gold"], questions[qk]["foil"]
            d_orders.append(paired_margin(sp, g, f) - paired_margin(sm, g, f))
            fp = accuracy_and_flips(sp, sb, g)
            fm = accuracy_and_flips(sm, sb, g)
            acc_b += fp["base_correct"]; acc_p += fp["correct"]; acc_m += fm["correct"]
            w2r_p += fp["wrong_to_right"]; r2w_p += fp["right_to_wrong"]
        w_d = np.mean(d_orders, axis=0).reshape(n_worlds, 2).mean(axis=1)
        tot = 4 * len(cases)
        return w_d, acc_b / tot, acc_p / tot, acc_m / tot, w2r_p, r2w_p

    w1, ab1, ap1, am1, w2r1, r2w1 = eval_one("q1", base_q1)
    w2, ab2, ap2, am2, w2r2, r2w2 = eval_one("q2", base_q2)
    stats = summarize_confirmatory(w1, w2, adj_flags)
    stats.update({
        "q1_acc_base": ab1, "q1_acc_plus": ap1, "q1_acc_minus": am1, "q1_w2r": w2r1, "q1_r2w": r2w1,
        "q2_acc_base": ab2, "q2_acc_plus": ap2, "q2_acc_minus": am2, "q2_w2r": w2r2, "q2_r2w": r2w2,
    })
    return stats


def eval_single_vs_base_q1_q2(
    engine: Qwen7BEngine,
    cases: List[dict],
    questions: dict,
    mask_mode: str,
    d_edit: Dict[int, torch.Tensor],
    base_q1: List[np.ndarray],
    base_q2: List[np.ndarray],
    adj_flags: List[bool],
) -> dict:
    """For non-oracle single-memo extraction: compare edit vs BASE directly (no B-)."""
    n_worlds = len(cases) // 2

    def eval_one(prefix_k: str, base_list: List[np.ndarray]):
        dm_orders = []
        acc_b = acc_e = w2r = r2w = 0
        for r in range(4):
            qk = f"{prefix_k}_r{r}"
            se = _score_batched(engine, cases, questions[qk]["q_ids"], mask_mode, d_edit)
            sb = base_list[r]
            g, f = questions[qk]["gold"], questions[qk]["foil"]
            dm_orders.append(paired_margin(se, g, f) - paired_margin(sb, g, f))
            fl = accuracy_and_flips(se, sb, g)
            acc_b += fl["base_correct"]; acc_e += fl["correct"]
            w2r += fl["wrong_to_right"]; r2w += fl["right_to_wrong"]
        w_dm = np.mean(dm_orders, axis=0).reshape(n_worlds, 2).mean(axis=1)
        tot = 4 * len(cases)
        return w_dm, acc_b / tot, acc_e / tot, w2r, r2w

    w1, ab1, ae1, w2r1, r2w1 = eval_one("q1", base_q1)
    w2, ab2, ae2, w2r2, r2w2 = eval_one("q2", base_q2)
    stats = summarize_confirmatory(w1, w2, adj_flags)
    stats.update({
        "q1_acc_base": ab1, "q1_acc_edit": ae1, "q1_w2r": w2r1, "q1_r2w": r2w1,
        "q2_acc_base": ab2, "q2_acc_edit": ae2, "q2_w2r": w2r2, "q2_r2w": r2w2,
    })
    return stats


def cosine_by_scope(
    a_by_layer: Dict[int, np.ndarray],
    b_by_layer: Dict[int, np.ndarray],
    scope_masks: List[np.ndarray],
    window: Tuple[int, int],
) -> float:
    lo, hi = window
    dot = na = nb = 0.0
    for l in range(lo, hi):
        A, B = a_by_layer[l], b_by_layer[l]
        for c, m in enumerate(scope_masks):
            idx = np.where(m)[0]
            va = A[c, idx].astype(np.float64)
            vb = B[c, idx].astype(np.float64)
            dot += float(np.sum(va * vb))
            na += float(np.sum(va * va))
            nb += float(np.sum(vb * vb))
    return dot / (np.sqrt(na * nb) + 1e-12)


def load_full_lm_head(model_dir: Path, device: str) -> torch.Tensor:
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    shard = index["lm_head.weight"]
    with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
        return f.get_tensor("lm_head.weight").to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=HANDOFF_ROOT / "runs" / "phase2")
    ap.add_argument("--n-worlds-a", type=int, default=32)
    ap.add_argument("--n-worlds-b", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()

    engine, tok = Qwen7BEngine.from_pretrained_dir(args.model_dir, device=args.device, attn_implementation="sdpa")

    # =========================================================================
    # TRACK 2-A: 32 New Confirmatory Worlds + Semantic Purity (Orig / Para / Neut)
    # =========================================================================
    t_a = time.monotonic()
    reset_vram_peak()
    print(f"=== Track 2-A: {args.n_worlds_a} Independent Worlds (Confirmatory + Semantic Purity) ===", flush=True)
    cases_a, scopes_a, qs_a = generate_phase2_worlds(tok, n_worlds=args.n_worlds_a, seed=202602, word_order="A")
    adj_a = [cases_a[2 * w]["adjacent"] for w in range(args.n_worlds_a)]
    engine.compute_prefix_cache(cases_a)

    active_layers_a = list(range(11, 23))  # covers L11_18 and L15_22
    ext_orig = extract_hadamard_on_gpu(engine, cases_a, "memos_orig", active_layers_a, chunk_cases=8)
    ext_para = extract_hadamard_on_gpu(engine, cases_a, "memos_para", active_layers_a, chunk_cases=8)
    ext_neut = extract_hadamard_on_gpu(engine, cases_a, "memos_neut", active_layers_a, chunk_cases=8)

    cos_report = {}
    for w_name, win in (("L11_18", (11, 19)), ("L15_22", (15, 23))):
        for sc in ("body", "item_tail", "item", "tail"):
            cos_report[f"{w_name}|{sc}|B_orig_vs_B_para"] = cosine_by_scope(ext_orig["B"], ext_para["B"], scopes_a[sc], win)
            cos_report[f"{w_name}|{sc}|F_orig_vs_F_para"] = cosine_by_scope(ext_orig["F"], ext_para["F"], scopes_a[sc], win)
            cos_report[f"{w_name}|{sc}|B_orig_vs_B_neut"] = cosine_by_scope(ext_orig["B"], ext_neut["B"], scopes_a[sc], win)
    write_json(out_dir / "track_2a_cosines.json", cos_report)
    print(f"  Cosine L11_18 item_tail: orig-para B={cos_report['L11_18|item_tail|B_orig_vs_B_para']:+.4f}, "
          f"F={cos_report['L11_18|item_tail|F_orig_vs_F_para']:+.4f}, "
          f"orig-neut B={cos_report['L11_18|item_tail|B_orig_vs_B_neut']:+.4f}", flush=True)

    base_a = {}
    for m_mode in ("EIM_off", "M_off"):
        base_a[m_mode] = {
            "q1": [_score_batched(engine, cases_a, qs_a[f"q1_r{r}"]["q_ids"], m_mode) for r in range(4)],
            "q2": [_score_batched(engine, cases_a, qs_a[f"q2_r{r}"]["q_ids"], m_mode) for r in range(4)],
            "p1": _score_batched(engine, cases_a, qs_a["probe1"]["q_ids"], m_mode),
            "p2": _score_batched(engine, cases_a, qs_a["probe2"]["q_ids"], m_mode),
        }

    rows_2a = []
    for m_mode in ("EIM_off", "M_off"):
        for w_name, win in (("L11_18", (11, 19)), ("L15_22", (15, 23))):
            for sc in ("body", "item_tail"):
                for memo_type, ext in (("orig", ext_orig), ("paraphrase", ext_para), ("neutral_swap", ext_neut)):
                    for comp_k in ("B", "F"):
                        betas = (1.0, 2.0) if sc == "item_tail" else (2.0,)
                        for beta in betas:
                            dp = _mask_deltas_dict(ext[comp_k], scopes_a[sc], win, beta, +1.0)
                            dm = _mask_deltas_dict(ext[comp_k], scopes_a[sc], win, beta, -1.0)
                            st = eval_plus_minus_q1_q2(
                                engine, cases_a, qs_a, m_mode, dp, dm,
                                base_a[m_mode]["q1"], base_a[m_mode]["q2"], adj_a,
                            )
                            # Side effects on probes[1:3] for item_tail beta=2
                            p1_c = p2_c = ""
                            if sc == "item_tail" and beta == 2.0 and comp_k == "B":
                                s1 = _score_batched(engine, cases_a, qs_a["probe1"]["q_ids"], m_mode, dp)
                                s2 = _score_batched(engine, cases_a, qs_a["probe2"]["q_ids"], m_mode, dp)
                                p1_c = f"{accuracy_and_flips(base_a[m_mode]['p1'], base_a[m_mode]['p1'], qs_a['probe1']['gold'])['correct']}->{accuracy_and_flips(s1, base_a[m_mode]['p1'], qs_a['probe1']['gold'])['correct']}"
                                p2_c = f"{accuracy_and_flips(base_a[m_mode]['p2'], base_a[m_mode]['p2'], qs_a['probe2']['gold'])['correct']}->{accuracy_and_flips(s2, base_a[m_mode]['p2'], qs_a['probe2']['gold'])['correct']}"
                            rows_2a.append({
                                "mask": m_mode, "window": w_name, "scope": sc,
                                "memo_type": memo_type, "component": comp_k, "beta": beta,
                                **st, "p1_acc": p1_c, "p2_acc": p2_c,
                            })
                # RANDOM control at beta=2.0
                dp = _random_deltas_dict(ext_orig["B"], scopes_a[sc], win, 2.0, +1.0, 2026)
                dm = _random_deltas_dict(ext_orig["B"], scopes_a[sc], win, 2.0, -1.0, 2026)
                st = eval_plus_minus_q1_q2(
                    engine, cases_a, qs_a, m_mode, dp, dm,
                    base_a[m_mode]["q1"], base_a[m_mode]["q2"], adj_a,
                )
                rows_2a.append({
                    "mask": m_mode, "window": w_name, "scope": sc,
                    "memo_type": "random", "component": "RANDOM_B", "beta": 2.0,
                    **st, "p1_acc": "", "p2_acc": "",
                })

    write_csv(out_dir / "track_2a_confirmatory.csv", rows_2a)
    t_a_sec = time.monotonic() - t_a
    vram_a = get_vram_peak_mb()
    print(f"Track 2-A done ({len(rows_2a)} rows) in {t_a_sec:.1f}s, peak VRAM {vram_a:.0f} MiB", flush=True)

    # =========================================================================
    # TRACK 2-C: Non-Oracle Extraction (Methods A/B/C) + Self-Generated Memos
    # (Reuses Track 2-A's 32 unseen worlds & prefix cache!)
    # =========================================================================
    t_c = time.monotonic()
    reset_vram_peak()
    print("=== Track 2-C: Non-Oracle Extraction (Methods A/B/C) & Self-Generated Memos ===", flush=True)
    l11_18 = list(range(11, 19))

    # 1. Neutral-flat single-memo delta (online baseline using ONLY item names)
    neut_flat_ids = [c["memo_neutral_flat"] for c in cases_a]
    d_neut_flat = extract_single_memo_deltas_on_gpu(engine, cases_a, neut_flat_ids, l11_18, chunk_cases=16)

    # 2. Greedy self-generated memos on the 32 unseen worlds (= 64 cases)
    lm_head_full = load_full_lm_head(args.model_dir, args.device)
    self_memo_ids, self_memo_texts = generate_self_memos_greedy(engine, tok, cases_a, lm_head_full, max_new_tokens=48)
    del lm_head_full
    torch.cuda.empty_cache()

    # Grade self-generated memos
    n_both_exact = 0
    self_memo_records = []
    for c, txt in zip(cases_a, self_memo_texts):
        ok0 = f"{c['expected'][0][0]}＝{c['expected'][0][1]}" in txt or f"{c['expected'][0][0]}={c['expected'][0][1]}" in txt
        ok1 = f"{c['expected'][1][0]}＝{c['expected'][1][1]}" in txt or f"{c['expected'][1][0]}={c['expected'][1][1]}" in txt
        both = ok0 and ok1
        if both:
            n_both_exact += 1
        self_memo_records.append({
            "world": c["world_id"], "variant": c["variant"], "family": c["family"],
            "expected": c["expected"], "generated": txt, "both_correct": both,
        })
    write_json(out_dir / "track_2c_self_memos.json", {
        "n_cases": len(cases_a), "n_both_exact": n_both_exact,
        "exact_rate": n_both_exact / len(cases_a), "records": self_memo_records,
    })
    print(f"  Self-generated memo exact rate: {n_both_exact}/{len(cases_a)} ({n_both_exact/len(cases_a)*100:.1f}%)", flush=True)

    d_self_raw = extract_single_memo_deltas_on_gpu(engine, cases_a, self_memo_ids, l11_18, chunk_cases=16)

    # 3. Fit offline low-rank SVD bases from the 8 frozen dev worlds (rank 8 & 16)
    basis_r8 = fit_dev_lowrank_basis(l11_18, rank=8)
    basis_r16 = fit_dev_lowrank_basis(l11_18, rank=16)

    # Build candidate delta sets for BOTH single oracle memo (C1_raw) and self-generated memo (self_raw)
    c1_raw = {l: ext_orig["C1_raw"][l] for l in l11_18}
    oracle_b = {l: ext_orig["B"][l] for l in l11_18}

    def make_methods(raw_d: Dict[int, np.ndarray]):
        m_a = {l: raw_d[l] - d_neut_flat[l] for l in l11_18}
        m_b8 = project_out_basis(raw_d, basis_r8)
        m_b16 = project_out_basis(raw_d, basis_r16)
        m_c8 = project_out_basis(m_a, basis_r8)
        m_c16 = project_out_basis(m_a, basis_r16)
        return {
            "raw": raw_d,
            "methodA_neut_diff": m_a,
            "methodB_svd8": m_b8,
            "methodB_svd16": m_b16,
            "methodC_hybrid8": m_c8,
            "methodC_hybrid16": m_c16,
        }

    rows_2c = []
    sc_it = scopes_a["item_tail"]
    for source_name, raw_d in (("single_oracle_C1", c1_raw), ("self_generated_M", d_self_raw)):
        methods = make_methods(raw_d)
        # Include oracle_B reference (single +B vs BASE) for exact recovery-ratio comparison
        if source_name == "single_oracle_C1":
            methods["oracle_B_ref"] = oracle_b
        for m_name, d_map in methods.items():
            cos_b = cosine_by_scope(d_map, oracle_b, sc_it, (11, 19))
            betas = (0.1, 0.25, 0.5) if m_name == "raw" else (0.5, 1.0, 2.0)
            for m_mode in ("M_off", "EIM_off"):
                for beta in betas:
                    d_ed = _mask_deltas_dict(d_map, sc_it, (11, 19), beta, +1.0)
                    st = eval_single_vs_base_q1_q2(
                        engine, cases_a, qs_a, m_mode, d_ed,
                        base_a[m_mode]["q1"], base_a[m_mode]["q2"], adj_a,
                    )
                    p1_c = p2_c = ""
                    if m_mode == "M_off" and beta in (0.25, 1.0, 2.0):
                        s1 = _score_batched(engine, cases_a, qs_a["probe1"]["q_ids"], m_mode, d_ed)
                        s2 = _score_batched(engine, cases_a, qs_a["probe2"]["q_ids"], m_mode, d_ed)
                        p1_c = f"{accuracy_and_flips(base_a[m_mode]['p1'], base_a[m_mode]['p1'], qs_a['probe1']['gold'])['correct']}->{accuracy_and_flips(s1, base_a[m_mode]['p1'], qs_a['probe1']['gold'])['correct']}"
                        p2_c = f"{accuracy_and_flips(base_a[m_mode]['p2'], base_a[m_mode]['p2'], qs_a['probe2']['gold'])['correct']}->{accuracy_and_flips(s2, base_a[m_mode]['p2'], qs_a['probe2']['gold'])['correct']}"
                    rows_2c.append({
                        "source": source_name, "method": m_name, "mask": m_mode,
                        "beta": beta, "cos_to_oracle_B": cos_b,
                        **st, "p1_acc": p1_c, "p2_acc": p2_c,
                    })

    write_csv(out_dir / "track_2c_non_oracle.csv", rows_2c)
    t_c_sec = time.monotonic() - t_c
    vram_c = get_vram_peak_mb()
    print(f"Track 2-C done ({len(rows_2c)} rows) in {t_c_sec:.1f}s, peak VRAM {vram_c:.0f} MiB", flush=True)

    # =========================================================================
    # TRACK 2-B: Word-Order Reversal Mechanism Test (16 Worlds x Order A vs B)
    # =========================================================================
    t_b = time.monotonic()
    reset_vram_peak()
    print(f"=== Track 2-B: Word-Order Reversal Mechanism Test ({args.n_worlds_b} Worlds x Order A/B) ===", flush=True)
    rows_2b = []
    for wo in ("A", "B"):
        cases_b, scopes_b, qs_b = generate_phase2_worlds(tok, n_worlds=args.n_worlds_b, seed=202603, word_order=wo)
        adj_b = [cases_b[2 * w]["adjacent"] for w in range(args.n_worlds_b)]
        engine.compute_prefix_cache(cases_b)
        ext_b = extract_hadamard_on_gpu(engine, cases_b, "memos_orig", l11_18, chunk_cases=8)

        base_b_q1 = [_score_batched(engine, cases_b, qs_b[f"q1_r{r}"]["q_ids"], "EIM_off") for r in range(4)]
        base_b_q2 = [_score_batched(engine, cases_b, qs_b[f"q2_r{r}"]["q_ids"], "EIM_off") for r in range(4)]

        for sc_name, sc_masks in scopes_b.items():
            n_pos_tot = int(sum(int(m.sum()) for m in sc_masks))
            for comp_k in ("B", "F"):
                dp = _mask_deltas_dict(ext_b[comp_k], sc_masks, (11, 19), 2.0, +1.0)
                dm = _mask_deltas_dict(ext_b[comp_k], sc_masks, (11, 19), 2.0, -1.0)
                st = eval_plus_minus_q1_q2(
                    engine, cases_b, qs_b, "EIM_off", dp, dm, base_b_q1, base_b_q2, adj_b
                )
                rows_2b.append({
                    "word_order": wo, "scope": sc_name, "positions": n_pos_tot,
                    "component": comp_k, "beta": 2.0,
                    "rel_per_1000pos": st["rel_mean"] / max(n_pos_tot, 1) * 1000.0,
                    **st,
                })

    write_csv(out_dir / "track_2b_word_order.csv", rows_2b)
    t_b_sec = time.monotonic() - t_b
    vram_b = get_vram_peak_mb()
    print(f"Track 2-B done ({len(rows_2b)} rows) in {t_b_sec:.1f}s, peak VRAM {vram_b:.0f} MiB", flush=True)

    total_sec = time.monotonic() - t_total
    write_json(out_dir / "run_summary.json", {
        "total_elapsed_sec": round(total_sec, 2),
        "track_2a": {"elapsed_sec": round(t_a_sec, 2), "peak_vram_mb": round(vram_a, 1), "rows": len(rows_2a), "n_worlds": args.n_worlds_a},
        "track_2b": {"elapsed_sec": round(t_b_sec, 2), "peak_vram_mb": round(vram_b, 1), "rows": len(rows_2b), "n_worlds": args.n_worlds_b},
        "track_2c": {"elapsed_sec": round(t_c_sec, 2), "peak_vram_mb": round(vram_c, 1), "rows": len(rows_2c), "self_memo_exact_rate": n_both_exact / len(cases_a)},
    })
    print(f"=== PHASE 2 COMPLETE in {total_sec:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
