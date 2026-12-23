"""Phase 4-A: Cross-Family Replication on Meta-Llama-3.1-8B-Instruct (100 worlds + 16-world Word-Order B)."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from phase15.data_utils import HANDOFF_ROOT
from phase15.run_all import get_vram_peak_mb, reset_vram_peak, write_csv, write_json
from phase2.llama_engine import DEFAULT_LLAMA_DIR, Llama8BEngine, generate_llama_worlds
from phase2.replay_gpu import (
    _run_replay_block,
    extract_hadamard_on_gpu,
    extract_single_memo_deltas_on_gpu,
    generate_self_memos_greedy,
    project_out_basis,
)
from phase2.run_phase2 import _mask_deltas_dict, _score_batched, eval_plus_minus_q1_q2, load_full_lm_head
from phase2.run_phase3a import make_reweighted_deltas, score_extended_prefix_baseline
from phase2.run_phase3b_confirm import compute_world_metrics, paired_test
from phase2.stats import bootstrap_ci_mean, sign_flip_p_value_fast


@torch.inference_mode()
def fit_llama_dev_svd_basis(
    engine: Llama8BEngine,
    tok,
    active_layers: Sequence[int],
    rank: int = 16,
) -> Dict[int, np.ndarray]:
    """Fit per-layer, per-KV-head SVD basis strictly on 8 dev worlds (seed=1223) COMMON + ORDER."""
    dev_cases, _, _ = generate_llama_worlds(tok, n_worlds=8, seed=1223, word_order="A")
    engine.compute_prefix_cache(dev_cases)

    dev = engine.device
    n_cases = len(dev_cases)
    n_kv_heads = engine.cfg.num_key_value_heads
    head_dim = engine.cfg.hidden_size // engine.cfg.num_attention_heads
    max_layer = max(active_layers)
    active_set = set(active_layers)

    co_mats = {l: [[] for _ in range(n_kv_heads)] for l in active_layers}

    p_lens = engine.prefix_lens
    m_lens = torch.tensor([len(c["memos_orig"][0]) for c in dev_cases], device=dev, dtype=torch.long)
    ri_list = [
        torch.tensor(t + c["replay"], device=dev, dtype=torch.long)
        for c in dev_cases
        for t in (c["memos_orig"] + [c["memos_orig"][0]])
    ]
    ri = torch.nn.utils.rnn.pad_sequence(ri_list, batch_first=True)
    xr = engine.embed_weight[ri]
    cut = torch.zeros((n_cases, 5), dtype=torch.long, device=dev)
    cut[:, 4] = m_lens
    cut_flat = cut.flatten()
    offsets = p_lens.repeat_interleave(5)
    vis = p_lens.repeat_interleave(5)

    for l in range(max_layer + 1):
        layer = engine.layers[l]
        k_sub = engine.prefix_cache[l][0].repeat_interleave(5, dim=0)
        v_sub = engine.prefix_cache[l][1].repeat_interleave(5, dim=0)
        xr, (_, rv) = _run_replay_block(layer, xr, engine.rope, offsets, vis, (k_sub, v_sub), cut_flat)
        if l in active_set:
            rv_5 = rv.transpose(1, 2).reshape(n_cases, 5, rv.size(2), n_kv_heads, head_dim)
            for j, c in enumerate(dev_cases):
                idx = torch.tensor(c["positions"], device=dev, dtype=torch.long)
                body = idx - c["r_start"] + len(c["memos_orig"][0])
                r = rv_5[j].index_select(1, body).float()
                d = r[:4] - r[4:]
                c1, c2, s1, s2 = d.unbind(0)
                common = ((c1 + c2 + s1 + s2) * 0.25).cpu().numpy()  # [n_pos, H, D]
                order = ((c1 - c2 + s1 - s2) * 0.25).cpu().numpy()
                for h in range(n_kv_heads):
                    co_mats[l][h].append(common[:, h, :])
                    co_mats[l][h].append(order[:, h, :])

    basis = {}
    for l in active_layers:
        U_l = np.zeros((n_kv_heads, head_dim, rank), dtype=np.float32)
        for h in range(n_kv_heads):
            mat = np.concatenate(co_mats[l][h], axis=0).astype(np.float64)
            _, _, vt = np.linalg.svd(mat, full_matrices=False)
            U_l[h] = vt[:rank].T.astype(np.float32)
        basis[l] = U_l
    return basis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_LLAMA_DIR)
    ap.add_argument("--out", type=Path, default=HANDOFF_ROOT / "runs" / "phase4a_llama31_8b")
    ap.add_argument("--n-worlds", type=int, default=100)
    ap.add_argument("--block-worlds", type=int, default=25)
    ap.add_argument("--seed", type=int, default=202609)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()
    reset_vram_peak()

    engine, tok = Llama8BEngine.from_pretrained_dir(args.model_dir, device=args.device, attn_implementation="sdpa")
    lm_head_full = load_full_lm_head(args.model_dir, args.device)

    # 32 layers -> middle 8 layers [13, 21) (40.6%..65.6%, matching Qwen's L11..18 = 39.3%..67.9%)
    l_win = list(range(13, 21))
    win_tuple = (13, 21)

    print("Fitting Llama-3.1-8B dev SVD-16 basis on 8 dev worlds (L13..20)...", flush=True)
    basis_r16 = fit_llama_dev_svd_basis(engine, tok, l_win, rank=16)

    # ================= PART 1: 100 Independent Worlds Confirmatory =================
    print(f"=== Part 1: Llama-3.1-8B {args.n_worlds} Independent Worlds (seed={args.seed}) ===", flush=True)
    all_cases, all_scopes, all_qs = generate_llama_worlds(tok, n_worlds=args.n_worlds, seed=args.seed, word_order="A")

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

    acc_store: Dict[str, Dict[str, List[np.ndarray]]] = {}
    l2_sq_store: Dict[str, float] = {}
    memo_exact = memo_sem = 0

    def append_m(key: str, m: dict):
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
        self_memo_ids, self_memo_texts = generate_self_memos_greedy(engine, tok, cases, lm_head_full, max_new_tokens=48)
        for c, txt in zip(cases, self_memo_texts):
            it0, lb0 = c["expected"][0]
            it1, lb1 = c["expected"][1]
            if f"{it0}＝{lb0}" in txt and f"{it1}＝{lb1}" in txt:
                memo_exact += 1
                memo_sem += 1
            elif (it0 in txt) and (lb0[:2] in txt) and (it1 in txt) and (lb1[:2] in txt):
                memo_sem += 1

        d_raw = extract_single_memo_deltas_on_gpu(engine, cases, self_memo_ids, l_win, chunk_cases=16)
        d_perp16 = project_out_basis(d_raw, basis_r16)

        base = {}
        for m_mode in ("M_off", "EIM_off"):
            base[m_mode] = {
                "q1": [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], m_mode, batch_cases=25) for r in range(4)],
                "q2": [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], m_mode, batch_cases=25) for r in range(4)],
                "p1": _score_batched(engine, cases, qs["probe1"]["q_ids"], m_mode, batch_cases=25),
                "p2": _score_batched(engine, cases, qs["probe2"]["q_ids"], m_mode, batch_cases=25),
            }
            append_m(f"{m_mode}|BASE", compute_world_metrics(base[m_mode]["q1"], base[m_mode]["q2"], base[m_mode]["p1"], base[m_mode]["p2"], base[m_mode]["q1"], base[m_mode]["q2"], base[m_mode]["p1"], base[m_mode]["p2"], qs))

        m_on = score_extended_prefix_baseline(engine, cases, self_memo_ids, qs, batch_cases=25)
        append_m("M_off|M_on", compute_world_metrics(m_on["q1"], m_on["q2"], m_on["p1"], m_on["p2"], base["M_off"]["q1"], base["M_off"]["q2"], base["M_off"]["p1"], base["M_off"]["p2"], qs))
        plain = score_extended_prefix_baseline(engine, cases, [c["replay"] for c in cases], qs, batch_cases=25)
        append_m("M_off|Plain_Replay_noM", compute_world_metrics(plain["q1"], plain["q2"], plain["p1"], plain["p2"], base["M_off"]["q1"], base["M_off"]["q2"], base["M_off"]["p1"], base["M_off"]["p2"], qs))

        for arm_name, a, b in moff_v_arms:
            d_ed, l2 = make_reweighted_deltas(d_raw, d_perp16, sc_it, win_tuple, a, b)
            l2_sq_store[arm_name] = l2_sq_store.get(arm_name, 0.0) + l2 * l2
            sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=25) for r in range(4)]
            sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=25) for r in range(4)]
            sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", d_ed, batch_cases=25)
            sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", d_ed, batch_cases=25)
            append_m(f"M_off|{arm_name}", compute_world_metrics(sq1, sq2, sp1, sp2, base["M_off"]["q1"], base["M_off"]["q2"], base["M_off"]["p1"], base["M_off"]["p2"], qs))

        for arm_name, a, b in eim_v_arms:
            d_ed, _ = make_reweighted_deltas(d_raw, d_perp16, sc_it, win_tuple, a, b)
            sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "EIM_off", d_ed, batch_cases=25) for r in range(4)]
            sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "EIM_off", d_ed, batch_cases=25) for r in range(4)]
            sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "EIM_off", d_ed, batch_cases=25)
            sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "EIM_off", d_ed, batch_cases=25)
            append_m(f"EIM_off|{arm_name}", compute_world_metrics(sq1, sq2, sp1, sp2, base["EIM_off"]["q1"], base["EIM_off"]["q2"], base["EIM_off"]["p1"], base["EIM_off"]["p2"], qs))

        print(f"  Llama Block {b_idx+1}/{n_blocks} done in {time.monotonic()-t_blk:.1f}s", flush=True)

    merged = {key: {k: np.concatenate(v, axis=0) for k, v in d.items()} for key, d in acc_store.items()}
    np.savez_compressed(out_dir / "llama_world_arrays.npz", **{f"{k1}__{k2}": v for k1, d in merged.items() for k2, v in d.items()})

    summary_rows = []
    for key, m in merged.items():
        mask_mode, arm_name = key.split("|", 1)
        acc_d = m["w_acc"] - m["w_acc_b"]
        lo_a, hi_a = bootstrap_ci_mean(acc_d, n_boot=20000, seed=202609)
        d2g = int(m["w_d2g"].sum()); g2d = int(m["w_g2d"].sum())
        f2g = int(m["w_f2g"].sum()); g2f = int(m["w_g2f"].sum())
        summary_rows.append({
            "mask": mask_mode, "arm": arm_name,
            "l2_norm": round(math.sqrt(l2_sq_store.get(arm_name, 0.0)), 1),
            "avg_acc": float(m["w_acc"].mean()),
            "acc_delta": float(acc_d.mean()),
            "acc_delta_ci95_lo": lo_a, "acc_delta_ci95_hi": hi_a,
            "acc_delta_p": sign_flip_p_value_fast(acc_d, n_perm=50000, seed=202609) if arm_name != "BASE" else 1.0,
            "rel_mean": float(m["w_rel"].mean()),
            "rel_p": sign_flip_p_value_fast(m["w_rel"], n_perm=50000, seed=202609) if arm_name != "BASE" else 1.0,
            "sal_shift": float(m["w_sal"].mean()),
            "net_dist": d2g - g2d, "dist_win_pct": round(d2g / max(d2g + g2d, 1) * 100.0, 1),
            "net_foil": f2g - g2f, "foil_win_pct": round(f2g / max(f2g + g2f, 1) * 100.0, 1),
            "p1_acc": float(m["w_p1_ok"].sum()) / (2 * args.n_worlds),
            "p2_acc": float(m["w_p2_ok"].sum()) / (2 * args.n_worlds),
        })
    write_csv(out_dir / "llama_100w_summary.csv", summary_rows)

    M = lambda a: merged[f"M_off|{a}"]
    E = lambda a: merged[f"EIM_off|{a}"]
    h_tests = [
        paired_test("H1a_Moff_ACC: raw_1.36 - BASE", M("raw_1.36")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("H1c_Moff_ACC: reweight_1.36_2.0 - BASE", M("reweight_1.36_2.0")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("H1d_Moff_ACC: par_only_1.36 - BASE", M("par_only_1.36")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("H1e_Moff_ACC: svd16_b2 - BASE", M("svd16_b2")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("H2a_Moff_net_dist: par_only_1.36 - svd16_b2", M("par_only_1.36")["w_net_dist"] - M("svd16_b2")["w_net_dist"]),
        paired_test("H2b_Moff_net_foil: svd16_b2 - par_only_1.36", M("svd16_b2")["w_net_foil"] - M("par_only_1.36")["w_net_foil"]),
        paired_test("H2c_Moff_2x2_DD: (dist-foil)[par] - (dist-foil)[svd16_b2]",
                    (M("par_only_1.36")["w_net_dist"] - M("par_only_1.36")["w_net_foil"])
                    - (M("svd16_b2")["w_net_dist"] - M("svd16_b2")["w_net_foil"])),
        paired_test("H2d_Moff_SAL: par_only_1.36 - svd16_b2", M("par_only_1.36")["w_sal"] - M("svd16_b2")["w_sal"]),
        paired_test("H2e_EIM_REL: svd16_b2 - par_only_1.36", E("svd16_b2")["w_rel"] - E("par_only_1.36")["w_rel"]),
        paired_test("H3b_ACC_interaction (1.36x2.0)", (M("reweight_1.36_2.0")["w_acc"] - M("par_only_1.36")["w_acc"]) - (M("svd16_b2")["w_acc"] - M("BASE")["w_acc"])),
        paired_test("H3b_dist_interaction (1.36x2.0)", M("reweight_1.36_2.0")["w_net_dist"] - M("par_only_1.36")["w_net_dist"] - M("svd16_b2")["w_net_dist"]),
        paired_test("H3b_foil_interaction (1.36x2.0)", M("reweight_1.36_2.0")["w_net_foil"] - M("par_only_1.36")["w_net_foil"] - M("svd16_b2")["w_net_foil"]),
        paired_test("H4a_EIM_REL: svd16_b2 - raw_1.36", E("svd16_b2")["w_rel"] - E("raw_1.36")["w_rel"]),
        paired_test("H4b_Moff_ACC: raw_1.36 - Plain_Replay_noM", M("raw_1.36")["w_acc"] - M("Plain_Replay_noM")["w_acc"]),
    ]
    write_csv(out_dir / "llama_100w_hypotheses.csv", h_tests)

    # ================= PART 2: 16-World Word-Order B Mechanism Check =================
    print("=== Part 2: Llama-3.1-8B Word-Order B (16 worlds, L13..20) ===", flush=True)
    cases_b, scopes_b, qs_b = generate_llama_worlds(tok, n_worlds=16, seed=202603, word_order="B")
    adj_b = [cases_b[2 * w]["adjacent"] for w in range(16)]
    engine.compute_prefix_cache(cases_b)
    ext_b = extract_hadamard_on_gpu(engine, cases_b, "memos_orig", l_win, chunk_cases=8)
    bq1 = [_score_batched(engine, cases_b, qs_b[f"q1_r{r}"]["q_ids"], "EIM_off", batch_cases=32) for r in range(4)]
    bq2 = [_score_batched(engine, cases_b, qs_b[f"q2_r{r}"]["q_ids"], "EIM_off", batch_cases=32) for r in range(4)]

    rows_wo = []
    for sc_name, sc_masks in scopes_b.items():
        n_pos = int(sum(int(m.sum()) for m in sc_masks))
        for ck in ("B", "F"):
            dp = _mask_deltas_dict(ext_b[ck], sc_masks, win_tuple, 2.0, +1.0)
            dm = _mask_deltas_dict(ext_b[ck], sc_masks, win_tuple, 2.0, -1.0)
            st = eval_plus_minus_q1_q2(engine, cases_b, qs_b, "EIM_off", dp, dm, bq1, bq2, adj_b)
            rows_wo.append({
                "scope": sc_name, "positions": n_pos, "component": ck,
                "rel_per_1000pos": st["rel_mean"] / max(n_pos, 1) * 1000.0, **st,
            })
    write_csv(out_dir / "llama_word_order_b.csv", rows_wo)

    elapsed = time.monotonic() - t_total
    write_json(out_dir / "run_summary.json", {
        "model": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "layers_edited": "13..20",
        "n_worlds": args.n_worlds,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": round(get_vram_peak_mb(), 1),
        "memo_exact_rate": memo_exact / (2 * args.n_worlds),
        "memo_semantic_rate": memo_sem / (2 * args.n_worlds),
    })
    print(f"=== PHASE 4-A (LLAMA-3.1-8B) COMPLETE in {elapsed:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
