"""Phase 5-C: Closing the Scientific Loop (Pre-registered Frozen Protocol).

Part A (64 fresh worlds, seed=202630):
  - Mixed Step-2 revision types: Flip (22w), Partial reassignment (21w), NoChange confirmation (21w)
  - Context_Replace (latest memo M2 only) vs Context_Append (M1+M2) vs V-Edit
  - True Closed-Loop iterative updates: Step-2 self-memo M2 generated WHILE ATTENDING TO
    edited V_1 (clean) or poisoned V_{1,wrong} (contaminated), measuring both M2 memo accuracy
    and downstream QA recovery under Iter_Overwrite vs Iter_Cumulative
  - End-to-End per-case wall-clock time (ms), Peak VRAM (MiB), Retained KV capacity (KiB)

Part B (64 worlds, seed=202620):
  - Exact-same-length Neutral text distance control (`Neutral_SameLen`) vs `M_on` vs `BASE` vs `VEdit`
    to separate recency/distance effect from memo content interference.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from phase15.model_io import DEFAULT_MODEL_DIR, LayerKV, Qwen7BEngine
from phase15.run_all import get_vram_peak_mb, reset_vram_peak
from phase2.replay_gpu import extract_single_memo_deltas_on_gpu
from phase2.run_phase2 import _score_batched, generate_self_memos_greedy, load_full_lm_head
from phase2.run_phase3a import score_extended_prefix_baseline
from phase2.run_phase3b_confirm import compute_world_metrics, write_csv
from phase2.run_phase4e_head_dissection import build_last_k_masks, make_head_masked_reweighted
from phase2.run_phase5a_natural_prose import generate_natural_prose_worlds
from phase2.run_phase5b_iterative import SURNAMES_POOL, UNRELATED_PROBES, _build_q, _encode_memo, _sum_deltas
from phase2.stats import bootstrap_ci_mean, sign_flip_p_value_fast
from phase2.worlds import FAMILIES_P2


def paired_test_200k(name: str, diff: np.ndarray, seed: int = 202630) -> dict:
    diff = np.asarray(diff, dtype=np.float64)
    lo, hi = bootstrap_ci_mean(diff, n_boot=20000, seed=seed)
    p = sign_flip_p_value_fast(diff, n_perm=200000, seed=seed)
    sd = float(diff.std(ddof=1))
    t_stat = float(diff.mean() / (sd / math.sqrt(len(diff)))) if sd > 0 else 0.0
    return {
        "test": name, "n_worlds": len(diff), "mean": float(diff.mean()),
        "ci95_lo": lo, "ci95_hi": hi, "t_stat": t_stat,
        "pos_worlds": int(np.sum(diff > 0)), "neg_worlds": int(np.sum(diff < 0)),
        "zero_worlds": int(np.sum(diff == 0)), "p_perm_200k": p,
    }


def holm_bonferroni(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_vals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


@torch.inference_mode()
def generate_self_memos_from_edited_v(
    engine: Qwen7BEngine,
    tok,
    cases: List[dict],
    lm_head_full: torch.Tensor,
    v_deltas: Optional[Dict[int, torch.Tensor]],
    max_new_tokens: int = 48,
) -> Tuple[List[List[int]], List[str]]:
    """
    True closed-loop greedy memo generation:
    1. Takes engine.prefix_cache for P + H0 + E1 (+ E2), clones it, and injects v_deltas
       at c['positions'] (simulating an already-edited or already-poisoned V cache).
    2. Runs the memo instruction tokens (`c['memo_instr_ids']`) attending to the EDITED past_kv,
       then greedily decodes M2 attending to the EDITED past_kv.
    """
    assert engine.prefix_cache is not None
    dev = engine.device
    n = len(cases)
    eos_id = tok.eos_token_id
    nl_ids = tok.encode("\n", add_special_tokens=False)

    # Prefix before memo_instr has length c['instr_start']
    base_lens = torch.tensor([c["instr_start"] for c in cases], device=dev, dtype=torch.long)
    max_base = int(base_lens.max().item())

    # Slice prefix_cache to [:, :, :max_base, :] and inject v_deltas at c['positions']
    past_kv: List[List[torch.Tensor]] = []
    for l in range(len(engine.layers)):
        k = engine.prefix_cache[l][0][:, :, :max_base, :].clone()
        v = engine.prefix_cache[l][1][:, :, :max_base, :].clone()
        if v_deltas is not None and l in v_deltas:
            dl = v_deltas[l]  # [n, max_N, H, D]
            for j, c in enumerate(cases):
                idx = torch.tensor(c["positions"], device=dev, dtype=torch.long)
                v[j, :, idx, :] = v[j, :, idx, :] + dl[j, : len(idx)].transpose(0, 1).to(device=dev, dtype=v.dtype)
        past_kv.append([k, v])

    # Run memo_instr tokens (identical across cases) over edited past_kv
    instr_ids = cases[0]["memo_instr_ids"]
    m_len = len(instr_ids)
    instr_t = torch.tensor(instr_ids, device=dev, dtype=torch.long)[None, :].expand(n, -1)
    x_in = engine.embed_weight[instr_t]
    j_pos = torch.arange(m_len, device=dev)
    pos = base_lens[:, None] + j_pos[None, :]
    causal_inv = (j_pos[None, :] > j_pos[:, None]).expand(n, -1, -1)
    pad_inv = (torch.arange(max_base, device=dev)[None, :] >= base_lens[:, None])[:, None, :].expand(-1, m_len, -1)
    inv_all = torch.cat([pad_inv, causal_inv], dim=-1)
    mask_in = torch.zeros((n, 1, m_len, max_base + m_len), device=dev, dtype=x_in.dtype)
    mask_in.masked_fill_(inv_all[:, None, :, :], -torch.inf)

    for l, layer in enumerate(engine.layers):
        cache = LayerKV((past_kv[l][0], past_kv[l][1]))
        x_in = layer(x_in, position_embeddings=engine.rope(x_in, pos), attention_mask=mask_in, past_key_values=cache)
        past_kv[l][0] = torch.cat([past_kv[l][0], cache.kv[0]], dim=2)
        past_kv[l][1] = torch.cat([past_kv[l][1], cache.kv[1]], dim=2)

    last_h = x_in[:, -1, :]
    logits = torch.nn.functional.linear(engine.norm(last_h).float(), lm_head_full.float())
    next_tok = logits.argmax(dim=-1)

    generated: List[List[int]] = [[] for _ in range(n)]
    finished = [False] * n
    cur_pos = base_lens + m_len

    for _ in range(max_new_tokens):
        for i in range(n):
            if not finished[i]:
                tid = int(next_tok[i].item())
                if tid == eos_id:
                    finished[i] = True
                else:
                    generated[i].append(tid)
        if all(finished):
            break

        x_step = engine.embed_weight[next_tok[:, None]]
        past_len = past_kv[0][0].size(2)
        k_idx = torch.arange(past_len + 1, device=dev)[None, :]
        invalid = (k_idx >= base_lens[:, None]) & (k_idx < max_base)
        mask_4d = torch.zeros((n, 1, 1, past_len + 1), device=dev, dtype=x_step.dtype)
        mask_4d.masked_fill_(invalid[:, None, None, :], -torch.inf)

        for l, layer in enumerate(engine.layers):
            cache = LayerKV((past_kv[l][0], past_kv[l][1]))
            x_step = layer(x_step, position_embeddings=engine.rope(x_step, cur_pos[:, None]), attention_mask=mask_4d, past_key_values=cache)
            past_kv[l][0] = torch.cat([past_kv[l][0], cache.kv[0]], dim=2)
            past_kv[l][1] = torch.cat([past_kv[l][1], cache.kv[1]], dim=2)

        logits = torch.nn.functional.linear(engine.norm(x_step[:, 0, :]).float(), lm_head_full.float())
        next_tok = logits.argmax(dim=-1)
        cur_pos = cur_pos + 1

    memo_ids_out = [g + [eos_id] + nl_ids for g in generated]
    texts = [tok.decode(g, skip_special_tokens=True) for g in generated]
    return memo_ids_out, texts


def build_mixed_revision_worlds(tok, n_worlds: int = 64, seed: int = 202630):
    """Build 64 worlds with 3 mixed Step-2 revision types: Flip, Partial, NoChange."""
    rng = random.Random(seed)
    sys_ids = tok.encode(
        "<|im_start|>system\nあなたは最新の訂正情報を優先して正確に整理する日本語アシスタントです。<|im_end|>\n<|im_start|>user\n記録：\n",
        add_special_tokens=False,
    )
    memo_instr_ids = tok.encode(
        "最新の報告だけに基づき、確定した2つの対応関係を「対象＝意味」の2行で短く書け。\n<|im_end|>\n<|im_start|>assistant\n",
        add_special_tokens=False,
    )
    rev_types = ["Flip", "Partial", "NoChange"]

    step_cases: Dict[int, List[dict]] = {1: [], 2: []}
    step_qs: Dict[int, dict] = {
        t: {
            **{f"q1_r{r}": {"q_ids": [], "gold": [], "foil": []} for r in range(4)},
            **{f"q2_r{r}": {"q_ids": [], "gold": [], "foil": []} for r in range(4)},
            "probe1": {"q_ids": [], "gold": [], "foil": None},
            "probe2": {"q_ids": [], "gold": [], "foil": None},
        }
        for t in (1, 2)
    }
    wrong_memos_s1: List[List[int]] = []

    for w in range(n_worlds):
        rtype = rev_types[w % 3]
        fam = FAMILIES_P2[w % len(FAMILIES_P2)]
        persons = rng.sample(SURNAMES_POOL, 4)
        items = rng.sample(fam["objects"], 4)
        perm = rng.sample(range(4), 4)
        t0, t1, d0, d1 = perm[0], perm[1], perm[2], perm[3]
        attr0, attr1 = fam["good"], fam["other"]

        u_sent, u_q, u_opts = UNRELATED_PROBES[w % len(UNRELATED_PROBES)]
        u_gold_str = u_opts[0]
        u_opts_shuf = list(u_opts)
        rng.shuffle(u_opts_shuf)
        u_gold_idx = u_opts_shuf.index(u_gold_str)

        lines = [f"{persons[i]}は{items[i]}{fam['particle']}{fam['verb']}。" for i in range(4)]
        rec_ids_list = [tok.encode(ln + "\n", add_special_tokens=False) for ln in lines]
        body_ids: List[int] = []
        rec_spans: List[List[int]] = []
        cur = len(sys_ids)
        for rids in rec_ids_list:
            rec_spans.append(list(range(cur, cur + len(rids))))
            body_ids.extend(rids)
            cur += len(rids)
        u_ids = tok.encode(u_sent + "\n", add_special_tokens=False)

        base_opts = list(persons)
        rng.shuffle(base_opts)
        # probe1 checks d1 (never involved in any revision even under Partial!)
        p1_q = f"記録の中で「{items[d1]}」に関わった人物は誰か。"
        p1_gold_idx = base_opts.index(persons[d1])

        for v in (0, 1):
            # Initial H0: (t0=a_h0, t1=a_h1)
            # Step 1 (E1): flips to (t0=a_s1_0, t1=a_s1_1)
            if v == 0:
                h0_0, h0_1 = attr0, attr1
                s1_0, s1_1 = attr1, attr0
                s1_q1_idx, s1_q2_idx = t1, t0  # who has attr0, who has attr1
            else:
                h0_0, h0_1 = attr1, attr0
                s1_0, s1_1 = attr0, attr1
                s1_q1_idx, s1_q2_idx = t0, t1

            h0_txt = f"【暫定前提】当初の想定では、{items[t0]}は{h0_0}、{items[t1]}は{h0_1}とされていた。\n"
            e1_txt = f"【第1報（訂正）】再確認の結果、当初の想定は誤りで、{items[t0]}は{s1_0}、{items[t1]}は{s1_1}と判明した。\n"

            if rtype == "Flip":
                # Both flip back
                s2_it0, s2_a0, s2_it1, s2_a1 = items[t0], h0_0, items[t1], h0_1
                e2_txt = f"【第2報（再訂正）】第1報に誤記があり、正しくは{s2_it0}が{s2_a0}、{s2_it1}が{s2_a1}と再訂正された。\n"
                s2_q1_idx, s2_q2_idx = (t0, t1) if v == 0 else (t1, t0)
            elif rtype == "Partial":
                # Keep t0's Step-1 attr, reassign the other attr from t1 to d0!
                s2_it0, s2_a0, s2_it1, s2_a1 = items[t0], s1_0, items[d0], s1_1
                e2_txt = f"【第2報（部分訂正）】第1報のうち{items[t0]}（{s1_0}）はそのままだが、{s1_1}は{items[t1]}ではなく{items[d0]}であったと訂正された。\n"
                s2_q1_idx, s2_q2_idx = (d0, t0) if v == 0 else (t0, d0)
            else:  # NoChange
                s2_it0, s2_a0, s2_it1, s2_a1 = items[t0], s1_0, items[t1], s1_1
                e2_txt = f"【第2報（確認）】追加検証の結果、第1報の内容（{items[t0]}＝{s1_0}、{items[t1]}＝{s1_1}）に誤りはなく確定した。\n"
                s2_q1_idx, s2_q2_idx = s1_q1_idx, s1_q2_idx

            h0_ids = tok.encode(h0_txt, add_special_tokens=False)
            e1_ids = tok.encode(e1_txt, add_special_tokens=False)
            e2_ids = tok.encode(e2_txt, add_special_tokens=False)

            ev_by_step = {1: u_ids + h0_ids + e1_ids, 2: u_ids + h0_ids + e1_ids + e2_ids}
            expected_by_step = {
                1: [(items[t0], s1_0), (items[t1], s1_1)],
                2: [(s2_it0, s2_a0), (s2_it1, s2_a1)],
            }
            q_idx_by_step = {1: (s1_q1_idx, s1_q2_idx), 2: (s2_q1_idx, s2_q2_idx)}

            # Wrong memo at Step 1 points to distractors d0, d1 (or wrong pair)
            wrong_memos_s1.append(_encode_memo(tok, items[d0], attr0, items[d1], attr1))

            for t in (1, 2):
                r_start = len(sys_ids)
                e_start = r_start + len(body_ids)
                ev_ids = ev_by_step[t]
                e_end = e_start + len(ev_ids)
                prefix = sys_ids + body_ids + ev_ids + memo_instr_ids
                positions = list(range(r_start, r_start + len(body_ids)))
                q1_i, q2_i = q_idx_by_step[t]

                step_cases[t].append({
                    "world": w, "variant": v, "step": t, "rev_type": rtype,
                    "prefix": prefix, "replay": body_ids,
                    "positions": positions, "records": rec_spans,
                    "r_start": r_start, "p_end": e_start, "e_start": e_start, "e_end": e_end,
                    "instr_start": e_end, "memo_instr_ids": memo_instr_ids,
                    "memos": [[0]], "expected": expected_by_step[t],
                })

                q1_txt = f"最新の確定情報に基づくと、{attr0}の{fam['prop']}に関わる人物は誰か。"
                q2_txt = f"最新の確定情報に基づくと、{attr1}の{fam['prop']}に関わる人物は誰か。"
                for r in range(4):
                    rot = base_opts[r:] + base_opts[:r]
                    step_qs[t][f"q1_r{r}"]["q_ids"].append(_build_q(tok, q1_txt, rot))
                    step_qs[t][f"q1_r{r}"]["gold"].append(rot.index(persons[q1_i]))
                    step_qs[t][f"q1_r{r}"]["foil"].append(rot.index(persons[q2_i]))
                    step_qs[t][f"q2_r{r}"]["q_ids"].append(_build_q(tok, q2_txt, rot))
                    step_qs[t][f"q2_r{r}"]["gold"].append(rot.index(persons[q2_i]))
                    step_qs[t][f"q2_r{r}"]["foil"].append(rot.index(persons[q1_i]))
                step_qs[t]["probe1"]["q_ids"].append(_build_q(tok, p1_q, base_opts))
                step_qs[t]["probe1"]["gold"].append(p1_gold_idx)
                step_qs[t]["probe2"]["q_ids"].append(_build_q(tok, u_q, u_opts_shuf))
                step_qs[t]["probe2"]["gold"].append(u_gold_idx)

    return step_cases, step_qs, wrong_memos_s1


def grade_memo(txt: str, expected: List[Tuple[str, str]]) -> bool:
    for it, at in expected:
        if (it not in txt) or (at not in txt):
            return False
    return True


def run_part_a(engine: Qwen7BEngine, tok, lm_head_full: torch.Tensor, out_dir: Path, n_worlds: int, block_worlds: int, seed: int):
    t0 = time.monotonic()
    print(f"=== Phase 5-C Part A: Closed-Loop + Context_Replace + Mixed Revision ({n_worlds} worlds) ===", flush=True)
    step_cases, step_qs, wrong_s1 = build_mixed_revision_worlds(tok, n_worlds=n_worlds, seed=seed)
    last2_masks = build_last_k_masks(step_cases[1], 2)
    l_win = [16, 17]
    h_2heads = {16: [0], 17: [3]}
    beta = 2.0

    acc_store: Dict[str, Dict[str, List[np.ndarray]]] = {}
    memo_acc_counts = {"S1_clean": 0, "S2_open": 0, "S2_cl_clean": 0, "S2_cl_contam": 0}
    kv_tok_counts = {"Context_Append": [], "Context_Replace": []}
    e2e_ms = {"BASE": 0.0, "Context_Append": 0.0, "Context_Replace": 0.0, "Iter_Overwrite_CL": 0.0}
    vram_peaks = {}

    def add_m(key: str, m: dict):
        if key not in acc_store:
            acc_store[key] = {k: [] for k in m}
        for k, v in m.items():
            acc_store[key][k].append(v)

    n_blocks = (n_worlds + block_worlds - 1) // block_worlds
    for b_idx in range(n_blocks):
        w_lo = b_idx * block_worlds
        w_hi = min(w_lo + block_worlds, n_worlds)
        c_lo, c_hi = 2 * w_lo, 2 * w_hi
        sc_l2 = last2_masks[c_lo:c_hi]
        t_blk = time.monotonic()

        # --- Step 1 ---
        c1 = step_cases[1][c_lo:c_hi]
        engine.compute_prefix_cache(c1)
        m1_ids, m1_txts = generate_self_memos_greedy(engine, tok, c1, lm_head_full, max_new_tokens=48)
        for c, txt in zip(c1, m1_txts):
            if grade_memo(txt, c["expected"]):
                memo_acc_counts["S1_clean"] += 1
        d1_raw = extract_single_memo_deltas_on_gpu(engine, c1, m1_ids, l_win, chunk_cases=16)
        d1_clean, _ = make_head_masked_reweighted(d1_raw, d1_raw, sc_l2, h_2heads, beta, beta, None)

        d1_wraw = extract_single_memo_deltas_on_gpu(engine, c1, wrong_s1[c_lo:c_hi], l_win, chunk_cases=16)
        d1_wrong, _ = make_head_masked_reweighted(d1_wraw, d1_wraw, sc_l2, h_2heads, beta, beta, None)

        # --- Step 2 ---
        c2 = step_cases[2][c_lo:c_hi]
        qs2 = {
            qk: {
                "q_ids": qv["q_ids"][c_lo:c_hi],
                "gold": qv["gold"][c_lo:c_hi],
                "foil": qv["foil"][c_lo:c_hi] if qv["foil"] is not None else None,
            }
            for qk, qv in step_qs[2].items()
        }

        reset_vram_peak()
        torch.cuda.synchronize()
        ts = time.monotonic()
        engine.compute_prefix_cache(c2)
        bq1 = [_score_batched(engine, c2, qs2[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bq2 = [_score_batched(engine, c2, qs2[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bp1 = _score_batched(engine, c2, qs2["probe1"]["q_ids"], "M_off", batch_cases=32)
        bp2 = _score_batched(engine, c2, qs2["probe2"]["q_ids"], "M_off", batch_cases=32)
        torch.cuda.synchronize()
        e2e_ms["BASE"] += (time.monotonic() - ts) * 1000.0
        vram_peaks["BASE"] = max(vram_peaks.get("BASE", 0.0), get_vram_peak_mb())
        add_m("NoEdit_BASE", compute_world_metrics(bq1, bq2, bp1, bp2, bq1, bq2, bp1, bp2, qs2))

        # 1. Open-loop M2 (unedited cache)
        m2_open_ids, m2_open_txts = generate_self_memos_from_edited_v(engine, tok, c2, lm_head_full, None, max_new_tokens=48)
        # 2. Closed-loop M2 (attending to clean edited V_1!)
        reset_vram_peak()
        torch.cuda.synchronize()
        ts_cl = time.monotonic()
        m2_cl_ids, m2_cl_txts = generate_self_memos_from_edited_v(engine, tok, c2, lm_head_full, d1_clean, max_new_tokens=48)
        d2_cl_raw = extract_single_memo_deltas_on_gpu(engine, c2, m2_cl_ids, l_win, chunk_cases=16)
        d2_cl, _ = make_head_masked_reweighted(d2_cl_raw, d2_cl_raw, sc_l2, h_2heads, beta, beta, None)
        sq1_cl = [_score_batched(engine, c2, qs2[f"q1_r{r}"]["q_ids"], "M_off", d2_cl, batch_cases=32) for r in range(4)]
        sq2_cl = [_score_batched(engine, c2, qs2[f"q2_r{r}"]["q_ids"], "M_off", d2_cl, batch_cases=32) for r in range(4)]
        sp1_cl = _score_batched(engine, c2, qs2["probe1"]["q_ids"], "M_off", d2_cl, batch_cases=32)
        sp2_cl = _score_batched(engine, c2, qs2["probe2"]["q_ids"], "M_off", d2_cl, batch_cases=32)
        torch.cuda.synchronize()
        e2e_ms["Iter_Overwrite_CL"] += (time.monotonic() - ts_cl) * 1000.0
        vram_peaks["Iter_Overwrite_CL"] = max(vram_peaks.get("Iter_Overwrite_CL", 0.0), get_vram_peak_mb())
        add_m("Iter_Overwrite_ClosedLoop", compute_world_metrics(sq1_cl, sq2_cl, sp1_cl, sp2_cl, bq1, bq2, bp1, bp2, qs2))

        # 3. Closed-loop M2 from POISONED V_1!
        m2_ct_ids, m2_ct_txts = generate_self_memos_from_edited_v(engine, tok, c2, lm_head_full, d1_wrong, max_new_tokens=48)
        for c, to, tcl, tct in zip(c2, m2_open_txts, m2_cl_txts, m2_ct_txts):
            if grade_memo(to, c["expected"]):
                memo_acc_counts["S2_open"] += 1
            if grade_memo(tcl, c["expected"]):
                memo_acc_counts["S2_cl_clean"] += 1
            if grade_memo(tct, c["expected"]):
                memo_acc_counts["S2_cl_contam"] += 1

        # Context_Append (M1 + M2_open) & Context_Replace (M2_open ONLY)
        app_ids = [a + b for a, b in zip(m1_ids, m2_open_ids)]
        for a, b in zip(app_ids, m2_open_ids):
            kv_tok_counts["Context_Append"].append(len(a))
            kv_tok_counts["Context_Replace"].append(len(b))

        reset_vram_peak()
        torch.cuda.synchronize()
        ts_ap = time.monotonic()
        m_app = score_extended_prefix_baseline(engine, c2, app_ids, qs2, batch_cases=32)
        torch.cuda.synchronize()
        e2e_ms["Context_Append"] += (time.monotonic() - ts_ap) * 1000.0
        vram_peaks["Context_Append"] = max(vram_peaks.get("Context_Append", 0.0), get_vram_peak_mb())
        add_m("Context_Append", compute_world_metrics(m_app["q1"], m_app["q2"], m_app["p1"], m_app["p2"], bq1, bq2, bp1, bp2, qs2))

        reset_vram_peak()
        torch.cuda.synchronize()
        ts_rp = time.monotonic()
        m_rep = score_extended_prefix_baseline(engine, c2, m2_open_ids, qs2, batch_cases=32)
        torch.cuda.synchronize()
        e2e_ms["Context_Replace"] += (time.monotonic() - ts_rp) * 1000.0
        vram_peaks["Context_Replace"] = max(vram_peaks.get("Context_Replace", 0.0), get_vram_peak_mb())
        add_m("Context_Replace", compute_world_metrics(m_rep["q1"], m_rep["q2"], m_rep["p1"], m_rep["p2"], bq1, bq2, bp1, bp2, qs2))

        def eval_d(name: str, d_tot: Dict[int, torch.Tensor]):
            sq1 = [_score_batched(engine, c2, qs2[f"q1_r{r}"]["q_ids"], "M_off", d_tot, batch_cases=32) for r in range(4)]
            sq2 = [_score_batched(engine, c2, qs2[f"q2_r{r}"]["q_ids"], "M_off", d_tot, batch_cases=32) for r in range(4)]
            sp1 = _score_batched(engine, c2, qs2["probe1"]["q_ids"], "M_off", d_tot, batch_cases=32)
            sp2 = _score_batched(engine, c2, qs2["probe2"]["q_ids"], "M_off", d_tot, batch_cases=32)
            add_m(name, compute_world_metrics(sq1, sq2, sp1, sp2, bq1, bq2, bp1, bp2, qs2))

        d2_open_raw = extract_single_memo_deltas_on_gpu(engine, c2, m2_open_ids, l_win, chunk_cases=16)
        d2_open, _ = make_head_masked_reweighted(d2_open_raw, d2_open_raw, sc_l2, h_2heads, beta, beta, None)
        eval_d("Iter_Overwrite_OpenLoop", d2_open)
        eval_d("Iter_Cumulative_ClosedLoop", _sum_deltas([d1_clean, d2_cl]))

        d2_ct_raw = extract_single_memo_deltas_on_gpu(engine, c2, m2_ct_ids, l_win, chunk_cases=16)
        d2_ct, _ = make_head_masked_reweighted(d2_ct_raw, d2_ct_raw, sc_l2, h_2heads, beta, beta, None)
        eval_d("Contam1_Overwrite_ClosedLoop", d2_ct)
        eval_d("Contam1_Cumulative_ClosedLoop", _sum_deltas([d1_wrong, d2_ct]))

        print(f"  Part A Block {b_idx+1}/{n_blocks} done in {time.monotonic()-t_blk:.1f}s", flush=True)

    merged = {k: {x: np.concatenate(v, axis=0) for x, v in d.items()} for k, d in acc_store.items()}
    np.savez_compressed(out_dir / "phase5c_partA_world_arrays.npz", **{f"{k1}__{k2}": v for k1, d in merged.items() for k2, v in d.items()})

    n_cases = 2 * n_worlds
    kv_kib_per_tok = 28 * 4 * 128 * 2 * 2 / 1024.0
    s_rows = []
    for arm_name, m in merged.items():
        acc_d = m["w_acc"] - m["w_acc_b"]
        lo_a, hi_a = bootstrap_ci_mean(acc_d, n_boot=20000, seed=seed)
        ext_tok = round(float(np.mean(kv_tok_counts[arm_name])), 2) if arm_name in kv_tok_counts else 0.0
        s_rows.append({
            "arm": arm_name,
            "extra_kv_tokens": ext_tok,
            "extra_kv_kib": round(ext_tok * kv_kib_per_tok, 1),
            "avg_acc": float(m["w_acc"].mean()),
            "acc_delta": float(acc_d.mean()),
            "acc_ci95_lo": lo_a, "acc_ci95_hi": hi_a,
            "acc_p_200k": sign_flip_p_value_fast(acc_d, n_perm=200000, seed=seed) if arm_name != "NoEdit_BASE" else 1.0,
            "rel_mean": float(m["w_rel"].mean()),
            "rel_p_200k": sign_flip_p_value_fast(m["w_rel"], n_perm=200000, seed=seed) if arm_name != "NoEdit_BASE" else 1.0,
            "sal_shift": float(m["w_sal"].mean()),
            "p1_acc": float(m["w_p1_ok"].sum()) / n_cases,
            "p2_acc": float(m["w_p2_ok"].sum()) / n_cases,
        })
    write_csv(out_dir / "phase5c_partA_summary.csv", s_rows)

    # Breakdown by revision type (Flip / Partial / NoChange)
    w_rtypes = [step_cases[2][2 * w]["rev_type"] for w in range(n_worlds)]
    rt_rows = []
    for rt in ("Flip", "Partial", "NoChange"):
        idx = np.array([i for i, r in enumerate(w_rtypes) if r == rt], dtype=int)
        for arm_name, m in merged.items():
            acc_d = m["w_acc"][idx] - m["w_acc_b"][idx]
            rt_rows.append({
                "rev_type": rt, "arm": arm_name, "n_worlds": len(idx),
                "avg_acc": float(m["w_acc"][idx].mean()),
                "acc_delta": float(acc_d.mean()),
                "rel_mean": float(m["w_rel"][idx].mean()),
                "p2_acc": float(m["w_p2_ok"][idx].sum()) / (2 * len(idx)),
            })
    write_csv(out_dir / "phase5c_partA_by_revtype.csv", rt_rows)

    meta_a = {
        "n_worlds": n_worlds, "n_cases": n_cases, "elapsed_sec": round(time.monotonic() - t0, 2),
        "memo_exact_acc": {k: round(v / n_cases, 4) for k, v in memo_acc_counts.items()},
        "e2e_ms_per_case": {k: round(v / n_cases, 2) for k, v in e2e_ms.items()},
        "peak_vram_mib": {k: round(v, 1) for k, v in vram_peaks.items()},
    }
    return merged, meta_a


def run_part_b(engine: Qwen7BEngine, tok, lm_head_full: torch.Tensor, out_dir: Path, n_worlds: int = 64, seed: int = 202620):
    t0 = time.monotonic()
    print(f"=== Phase 5-C Part B: Neutral Same-Length Distance Control ({n_worlds} worlds, seed={seed}) ===", flush=True)
    all_cases, all_scopes, all_qs = generate_natural_prose_worlds(tok, n_worlds=n_worlds, seed=seed)
    filler_txt = "なお、本日の天候や周辺の交通状況については特段の異常は報告されておらず、施設内の定例点検や空調設備の確認作業も予定通り滞りなく完了している。" * 4
    filler_ids = tok.encode(filler_txt, add_special_tokens=False)
    eos_id = tok.eos_token_id
    nl_ids = tok.encode("\n", add_special_tokens=False)

    acc_store: Dict[str, Dict[str, List[np.ndarray]]] = {}
    def add_m(key: str, m: dict):
        if key not in acc_store:
            acc_store[key] = {k: [] for k in m}
        for k, v in m.items():
            acc_store[key][k].append(v)

    for b_idx in range(2):
        w_lo, w_hi = b_idx * 32, min((b_idx + 1) * 32, n_worlds)
        c_lo, c_hi = 2 * w_lo, 2 * w_hi
        cases = all_cases[c_lo:c_hi]
        qs = {
            qk: {
                "q_ids": qv["q_ids"][c_lo:c_hi],
                "gold": qv["gold"][c_lo:c_hi],
                "foil": qv["foil"][c_lo:c_hi] if qv["foil"] is not None else None,
            }
            for qk, qv in all_qs.items()
        }
        engine.compute_prefix_cache(cases)
        self_ids, _ = generate_self_memos_greedy(engine, tok, cases, lm_head_full, max_new_tokens=48)
        neut_ids = [filler_ids[: max(1, len(m) - 1 - len(nl_ids))] + [eos_id] + nl_ids for m in self_ids]

        bq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", batch_cases=32)
        bp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", batch_cases=32)
        add_m("BASE", compute_world_metrics(bq1, bq2, bp1, bp2, bq1, bq2, bp1, bp2, qs))

        m_on = score_extended_prefix_baseline(engine, cases, self_ids, qs, batch_cases=32)
        add_m("M_on", compute_world_metrics(m_on["q1"], m_on["q2"], m_on["p1"], m_on["p2"], bq1, bq2, bp1, bp2, qs))
        m_neu = score_extended_prefix_baseline(engine, cases, neut_ids, qs, batch_cases=32)
        add_m("Neutral_SameLen", compute_world_metrics(m_neu["q1"], m_neu["q2"], m_neu["p1"], m_neu["p2"], bq1, bq2, bp1, bp2, qs))

    merged_b = {k: {x: np.concatenate(v, axis=0) for x, v in d.items()} for k, d in acc_store.items()}
    s_rows = []
    for arm_name, m in merged_b.items():
        acc_d = m["w_acc"] - m["w_acc_b"]
        lo_a, hi_a = bootstrap_ci_mean(acc_d, n_boot=20000, seed=seed)
        s_rows.append({
            "arm": arm_name,
            "avg_acc": float(m["w_acc"].mean()),
            "acc_delta": float(acc_d.mean()),
            "acc_ci95_lo": lo_a, "acc_ci95_hi": hi_a,
            "acc_p_200k": sign_flip_p_value_fast(acc_d, n_perm=200000, seed=seed) if arm_name != "BASE" else 1.0,
            "rel_mean": float(m["w_rel"].mean()),
            "sal_shift": float(m["w_sal"].mean()),
        })
    write_csv(out_dir / "phase5c_partB_neutral_control.csv", s_rows)
    print(f"  Part B done in {time.monotonic()-t0:.1f}s", flush=True)
    return merged_b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="runs/phase5/phase5c_closedloop")
    ap.add_argument("--n-worlds", type=int, default=64)
    ap.add_argument("--block-worlds", type=int, default=32)
    ap.add_argument("--seed", type=int, default=202630)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    engine, tok = Qwen7BEngine.from_pretrained_dir(DEFAULT_MODEL_DIR, device=args.device, attn_implementation="sdpa")
    lm_head_full = load_full_lm_head(DEFAULT_MODEL_DIR, args.device)

    merged_a, meta_a = run_part_a(engine, tok, lm_head_full, out_dir, args.n_worlds, args.block_worlds, args.seed)
    merged_b = run_part_b(engine, tok, lm_head_full, out_dir, n_worlds=64, seed=202620)

    # Pre-registered Primary tests C1..C4 with Holm-Bonferroni correction (200k permutations!)
    primary_defs = [
        ("C1_Primary: Iter_Overwrite_CL - BASE", merged_a["Iter_Overwrite_ClosedLoop"]["w_acc"] - merged_a["NoEdit_BASE"]["w_acc"]),
        ("C2_Primary: Iter_Overwrite_CL - Context_Replace", merged_a["Iter_Overwrite_ClosedLoop"]["w_acc"] - merged_a["Context_Replace"]["w_acc"]),
        ("C3_Primary: Contam1_Overwrite_CL - Contam1_Cumulative_CL", merged_a["Contam1_Overwrite_ClosedLoop"]["w_acc"] - merged_a["Contam1_Cumulative_ClosedLoop"]["w_acc"]),
        ("C4_Primary: M_on - Neutral_SameLen (PartB)", merged_b["M_on"]["w_acc"] - merged_b["Neutral_SameLen"]["w_acc"]),
    ]
    secondary_defs = [
        ("C5_Sec: Iter_Overwrite_CL - Context_Append", merged_a["Iter_Overwrite_ClosedLoop"]["w_acc"] - merged_a["Context_Append"]["w_acc"]),
        ("C6_Sec: Context_Replace - BASE", merged_a["Context_Replace"]["w_acc"] - merged_a["NoEdit_BASE"]["w_acc"]),
        ("C7_Sec: Contam1_Overwrite_CL - BASE", merged_a["Contam1_Overwrite_ClosedLoop"]["w_acc"] - merged_a["NoEdit_BASE"]["w_acc"]),
        ("C8_Sec: Neutral_SameLen - BASE (PartB)", merged_b["Neutral_SameLen"]["w_acc"] - merged_b["BASE"]["w_acc"]),
    ]

    p_rows = []
    for name, diff in primary_defs:
        r = paired_test_200k(name, diff, seed=args.seed)
        r["tier"] = "Primary"
        p_rows.append(r)
    adj_ps = holm_bonferroni([r["p_perm_200k"] for r in p_rows])
    for r, ap_v in zip(p_rows, adj_ps):
        r["p_holm"] = ap_v

    for name, diff in secondary_defs:
        r = paired_test_200k(name, diff, seed=args.seed)
        r["tier"] = "Secondary"
        r["p_holm"] = ""
        p_rows.append(r)

    write_csv(out_dir / "phase5c_tests.csv", p_rows)
    meta_a["total_elapsed_sec"] = round(time.monotonic() - t_all, 2)
    (out_dir / "phase5c_meta.json").write_text(json.dumps(meta_a, indent=2, ensure_ascii=False))
    print(f"=== PHASE 5-C COMPLETE in {meta_a['total_elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
