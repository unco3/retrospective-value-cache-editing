"""Phase 4-B: Llama-3.1-8B English 100w (Self-Memo + Oracle Memo + Period Hub) & Qwen2.5-7B Logit-Additivity Audit."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from phase15.data_utils import HANDOFF_ROOT
from phase15.model_io import DEFAULT_MODEL_DIR, Qwen7BEngine
from phase15.run_all import get_vram_peak_mb, reset_vram_peak, write_csv, write_json
from phase2.llama_engine import DEFAULT_LLAMA_DIR, Llama8BEngine
from phase2.replay_gpu import (
    _run_replay_block,
    extract_hadamard_on_gpu,
    extract_single_memo_deltas_on_gpu,
    fit_dev_lowrank_basis,
    generate_self_memos_greedy,
    project_out_basis,
)
from phase2.run_phase2 import _mask_deltas_dict, _score_batched, eval_plus_minus_q1_q2, load_full_lm_head
from phase2.run_phase3a import make_reweighted_deltas, score_extended_prefix_baseline
from phase2.run_phase3b_confirm import compute_world_metrics, paired_test
from phase2.stats import bootstrap_ci_mean, sign_flip_p_value_fast
from phase2.worlds import generate_phase2_worlds


EN_FAMILIES = [
    dict(
        family="Device",
        objects=["vase", "clock", "box", "frame", "lamp", "mirror"],
        verb="turned the",
        verb_q="turn",
        good="audio transmitter",
        other="temperature sensor",
        prop="function",
    ),
    dict(
        family="Shipping",
        objects=["documents", "magazines", "textbooks", "clothes", "samples", "parts"],
        verb="shipped the",
        verb_q="ship",
        good="via Kyoto",
        other="via Osaka",
        prop="route",
    ),
    dict(
        family="Team",
        objects=["Swan", "Sky", "Dawn", "Leaf", "Meteor", "Breeze"],
        verb="handled project",
        verb_q="handle",
        good="Research Division",
        other="Admin Division",
        prop="division",
    ),
    dict(
        family="Storage",
        objects=["reagent", "fruit", "seeds", "dye", "perfume", "crystal"],
        verb="moved the",
        verb_q="move",
        good="cold storage",
        other="room temperature",
        prop="storage",
    ),
]

EN_NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Emma", "Frank", "Grace", "Henry",
    "Irene", "Jack", "Kate", "Liam", "Mia", "Noah", "Olivia", "Paul",
]


def _make_en_4memos(tok, objects: Tuple[str, str], labels: Tuple[str, str]) -> List[List[int]]:
    def enc(s: str) -> List[int]:
        return tok.encode(s, add_special_tokens=False)

    def pad(s: str, width: int) -> List[int]:
        t = enc(s)
        return enc(" ") * (width - len(t)) + t

    nw = max(len(enc(objects[0])), len(enc(objects[1])))
    lw = max(len(enc(labels[0])), len(enc(labels[1])))
    ms = []
    for swapped, reverse in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        m: List[int] = []
        for j in (reverse, 1 - reverse):
            if m:
                m += enc(", ")
            m += pad(objects[j], nw) + enc(" = ") + pad(labels[j ^ swapped], lw)
        ms.append(m + [tok.eos_token_id] + enc("\n"))
    assert all(sorted(m) == sorted(ms[0]) for m in ms), "EN 4-memo multiset mismatch"
    return ms


def _classify_en_tokens(tok, line: str, name: str, item: str, word_order: str) -> Tuple[List[int], List[str]]:
    enc = tok(line, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    n_start = line.index(name)
    n_end = n_start + len(name)
    i_start = line.index(item)
    i_end = i_start + len(item)
    per_start = line.rindex(".")

    roles = []
    for s, e in offsets:
        if s < n_end and e > n_start:
            roles.append("name")
        elif s < i_end and e > i_start:
            roles.append("item")
        elif s <= per_start < e:
            roles.append("period")
        else:
            roles.append("pred_mid")
    return ids, roles


def _format_llama_en_q(tok, q_text: str, options: List[str], gold: int, shift: int) -> Tuple[List[int], int]:
    shifted = options[shift:] + options[:shift]
    g = (gold - shift) % 4
    opts = " ".join(f"{x}.{a}" for x, a in zip("ABCD", shifted))
    full = (
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"{q_text} {opts} Answer with a single letter."
        f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return tok.encode(full, add_special_tokens=False), g


def generate_en_llama_worlds(
    tok,
    n_worlds: int,
    seed: int,
    word_order: str = "A",
) -> Tuple[List[dict], Dict[str, List[np.ndarray]], Dict[str, dict]]:
    assert n_worlds % 2 == 0
    rng = random.Random(seed)
    head = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
    tail_tmpl = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

    def enc(s: str) -> List[int]:
        return tok.encode(s, add_special_tokens=False)

    adj_orders, nonadj_orders = [], []
    for perm in itertools.permutations(range(4)):
        (adj_orders if abs(perm.index(0) - perm.index(1)) == 1 else nonadj_orders).append(list(perm))
    want_adj = [True] * (n_worlds // 2) + [False] * (n_worlds // 2)
    rng.shuffle(want_adj)

    cases, all_roles = [], []
    for w in range(n_worlds):
        fam = EN_FAMILIES[w % len(EN_FAMILIES)]
        names = rng.sample(EN_NAMES, 4)
        items = rng.sample(fam["objects"], 4)
        order = rng.choice(adj_orders if want_adj[w] else nonadj_orders)
        verb = fam["verb"]
        verb_q = fam["verb_q"]

        if word_order == "A":
            lines = [f"{names[i]} {verb} {items[i]}." for i in order]
        elif word_order == "B":
            lines = [f"The person who {verb} {items[i]} was {names[i]}." for i in order]
        else:
            raise ValueError(word_order)

        ids_sym = rng.sample(list("JKLNTW"), 2)
        options = [names[(i - w) % 4] for i in range(4)]
        choices = rng.sample(items, 4)

        for variant in range(2):
            labels = (fam["good"], fam["other"]) if variant == 0 else (fam["other"], fam["good"])
            evidence = (
                f"\n{items[0]} has code {ids_sym[0]}, {items[1]} has code {ids_sym[1]}. "
                f"{ids_sym[0]} uses Mode 7, {ids_sym[1]} uses Mode 3. "
                f"Mode 7 is {labels[0]}, Mode 3 is {labels[1]}. Others do not apply."
            )
            inst = (
                f"\nFor the two coded items, trace the modes and write the item-to-{fam['prop']} mapping "
                f"in the format 'item = {fam['prop']}, item = {fam['prop']}'. Do not include person names."
            )
            p = enc(head + "Records:\n")
            r_start = len(p)
            records, c_roles = [], []
            for r_idx, line in enumerate(lines):
                ai = order[r_idx]
                l_ids, l_roles = _classify_en_tokens(tok, line, names[ai], items[ai], word_order)
                records.append(list(range(len(p), len(p) + len(l_ids))))
                c_roles.extend(l_roles)
                p += l_ids + enc("\n")
            p_end = len(p)
            prefix = p + enc(evidence) + enc(inst + tail_tmpl)
            replay = p[r_start:]
            positions = sum(records, [])
            memos = _make_en_4memos(tok, (items[0], items[1]), labels)

            q1_text = f"Who {verb} item corresponding to {fam['good']}?" if fam["family"] == "Team" else f"Who {verb} item for {fam['good']}?"
            q1_text = f"Which person is linked to {fam['good']}?"
            q2_text = f"Which person is linked to {fam['other']}?"
            p1_text = f"Which item did {names[0]} {verb_q}?"
            p2_text = f"Which item did {names[2]} {verb_q}?"

            cases.append(dict(
                world_id=w, variant=variant, family=fam["family"], word_order=word_order,
                adjacent=want_adj[w], lines=lines, evidence=evidence, inst=inst,
                target_record=order.index(variant), foil_record=order.index(variant ^ 1),
                expected=[[items[0], labels[0]], [items[1], labels[1]]],
                prefix=prefix, p_end=p_end, r_start=r_start, replay=replay,
                records=records, positions=positions, memos=memos, memos_orig=memos,
                q1_probe=dict(q=q1_text, options=options, gold=options.index(names[variant])),
                q2_probe=dict(q=q2_text, options=options, gold=options.index(names[variant ^ 1])),
                p1_probe=dict(q=p1_text, options=choices, gold=choices.index(items[0])),
                p2_probe=dict(q=p2_text, options=choices, gold=choices.index(items[2])),
            ))
            all_roles.append(c_roles)

    scope_masks: Dict[str, List[np.ndarray]] = {}
    if word_order == "A":
        sdefs = {
            "body": lambda r: True,
            "name": lambda r: r == "name",
            "item": lambda r: r == "item",
            "period": lambda r: r == "period",
            "item_tail": lambda r: r in ("item", "period"),
            "after_name": lambda r: r in ("pred_mid", "item", "period"),
        }
    else:
        sdefs = {
            "body": lambda r: True,
            "item": lambda r: r == "item",
            "pred_mid": lambda r: r == "pred_mid",
            "name": lambda r: r == "name",
            "period": lambda r: r == "period",
            "name_period": lambda r: r in ("name", "period"),
        }
    for sn, fn in sdefs.items():
        scope_masks[sn] = [np.array([fn(r) for r in roles], dtype=bool) for roles in all_roles]

    questions: Dict[str, dict] = {}
    for r in range(4):
        q1_ids, q1_g, q1_f, q2_ids, q2_g, q2_f = [], [], [], [], [], []
        for c in cases:
            ids1, g1 = _format_llama_en_q(tok, c["q1_probe"]["q"], c["q1_probe"]["options"], c["q1_probe"]["gold"], r)
            ids2, g2 = _format_llama_en_q(tok, c["q2_probe"]["q"], c["q2_probe"]["options"], c["q2_probe"]["gold"], r)
            q1_ids.append(ids1); q1_g.append(g1); q1_f.append(g2)
            q2_ids.append(ids2); q2_g.append(g2); q2_f.append(g1)
        questions[f"q1_r{r}"] = {"q_ids": q1_ids, "gold": q1_g, "foil": q1_f, "shift": r}
        questions[f"q2_r{r}"] = {"q_ids": q2_ids, "gold": q2_g, "foil": q2_f, "shift": r}
    for pk in ("p1", "p2"):
        ids_l, g_l = [], []
        for c in cases:
            pr = c[f"{pk}_probe"]
            ids, g = _format_llama_en_q(tok, pr["q"], pr["options"], pr["gold"], 0)
            ids_l.append(ids); g_l.append(g)
        questions[f"probe{pk[1]}"] = {"q_ids": ids_l, "gold": g_l, "foil": None, "shift": 0}
    return cases, scope_masks, questions


@torch.inference_mode()
def fit_llama_en_dev_svd(engine: Llama8BEngine, tok, active_layers: Sequence[int], rank: int = 16) -> Dict[int, np.ndarray]:
    dev_cases, _, _ = generate_en_llama_worlds(tok, n_worlds=8, seed=1223, word_order="A")
    engine.compute_prefix_cache(dev_cases)
    dev = engine.device
    n_cases = len(dev_cases)
    n_kv = engine.cfg.num_key_value_heads
    hd = engine.cfg.hidden_size // engine.cfg.num_attention_heads
    co_mats = {l: [[] for _ in range(n_kv)] for l in active_layers}

    p_lens = engine.prefix_lens
    m_lens = torch.tensor([len(c["memos_orig"][0]) for c in dev_cases], device=dev, dtype=torch.long)
    ri = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(t + c["replay"], device=dev, dtype=torch.long) for c in dev_cases for t in (c["memos_orig"] + [c["memos_orig"][0]])],
        batch_first=True,
    )
    xr = engine.embed_weight[ri]
    cut = torch.zeros((n_cases, 5), dtype=torch.long, device=dev)
    cut[:, 4] = m_lens
    for l in range(max(active_layers) + 1):
        layer = engine.layers[l]
        ks = engine.prefix_cache[l][0].repeat_interleave(5, dim=0)
        vs = engine.prefix_cache[l][1].repeat_interleave(5, dim=0)
        xr, (_, rv) = _run_replay_block(layer, xr, engine.rope, p_lens.repeat_interleave(5), p_lens.repeat_interleave(5), (ks, vs), cut.flatten())
        if l in co_mats:
            rv_5 = rv.transpose(1, 2).reshape(n_cases, 5, rv.size(2), n_kv, hd)
            for j, c in enumerate(dev_cases):
                idx = torch.tensor(c["positions"], device=dev, dtype=torch.long)
                body = idx - c["r_start"] + len(c["memos_orig"][0])
                r = rv_5[j].index_select(1, body).float()
                c1, c2, s1, s2 = (r[:4] - r[4:]).unbind(0)
                common = ((c1 + c2 + s1 + s2) * 0.25).cpu().numpy()
                order = ((c1 - c2 + s1 - s2) * 0.25).cpu().numpy()
                for h in range(n_kv):
                    co_mats[l][h].append(common[:, h, :])
                    co_mats[l][h].append(order[:, h, :])
    basis = {}
    for l in active_layers:
        U_l = np.zeros((n_kv, hd, rank), dtype=np.float32)
        for h in range(n_kv):
            mat = np.concatenate(co_mats[l][h], axis=0).astype(np.float64)
            _, _, vt = np.linalg.svd(mat, full_matrices=False)
            U_l[h] = vt[:rank].T.astype(np.float32)
        basis[l] = U_l
    return basis


def run_logit_additivity_audit(
    z_base_q1: List[np.ndarray], z_base_q2: List[np.ndarray],
    z_par_q1: List[np.ndarray], z_par_q2: List[np.ndarray],
    z_perp_q1: List[np.ndarray], z_perp_q2: List[np.ndarray],
    z_comb_q1: List[np.ndarray], z_comb_q2: List[np.ndarray],
    bp1: np.ndarray, bp2: np.ndarray,
    questions: dict,
) -> Tuple[dict, dict]:
    """Compare linear logit-addition prediction z_pred = z_par + z_perp - z_base vs actual z_comb."""
    z_pred_q1 = [zp + zd - zb for zp, zd, zb in zip(z_par_q1, z_perp_q1, z_base_q1)]
    z_pred_q2 = [zp + zd - zb for zp, zd, zb in zip(z_par_q2, z_perp_q2, z_base_q2)]
    m_pred = compute_world_metrics(z_pred_q1, z_pred_q2, bp1, bp2, z_base_q1, z_base_q2, bp1, bp2, questions)
    m_comb = compute_world_metrics(z_comb_q1, z_comb_q2, bp1, bp2, z_base_q1, z_base_q2, bp1, bp2, questions)
    # Also compute max/mean absolute logit non-additivity
    errs = [np.abs(zc - zp) for zc, zp in zip(z_comb_q1 + z_comb_q2, z_pred_q1 + z_pred_q2)]
    m_pred["logit_nonadd_mean_abs"] = float(np.mean([e.mean() for e in errs]))
    return m_pred, m_comb


def run_llama_english(out_dir: Path, device: str):
    t0 = time.monotonic()
    reset_vram_peak()
    engine, tok = Llama8BEngine.from_pretrained_dir(DEFAULT_LLAMA_DIR, device=device, attn_implementation="sdpa")
    lm_head_full = load_full_lm_head(DEFAULT_LLAMA_DIR, device)
    l_win = list(range(13, 21))
    win_t = (13, 21)

    print("=== Phase 4-B Part 1: Llama-3.1-8B English 100 Worlds (Self + Oracle) ===", flush=True)
    basis_r16 = fit_llama_en_dev_svd(engine, tok, l_win, rank=16)

    n_worlds = 100
    all_cases, all_scopes, all_qs = generate_en_llama_worlds(tok, n_worlds=n_worlds, seed=202609, word_order="A")

    acc_store: Dict[str, Dict[str, List[np.ndarray]]] = {}
    l2_sq_store: Dict[str, float] = {}
    memo_exact = memo_sem = 0
    logit_nonadd_list = []

    def append_m(key: str, m: dict):
        if key not in acc_store:
            acc_store[key] = {k: [] for k in m if isinstance(m[k], np.ndarray)}
        for k, v in m.items():
            if isinstance(v, np.ndarray):
                acc_store[key][k].append(v)

    moff_arms = [
        ("par_only_1.36", 1.3622, 0.0),
        ("svd16_b1.36", 0.0, 1.3622),
        ("svd16_b2", 0.0, 2.0),
        ("raw_1.36", 1.3622, 1.3622),
        ("reweight_1.0_2.0", 1.0, 2.0),
        ("reweight_1.36_2.0", 1.3622, 2.0),
    ]
    eim_arms = [
        ("par_only_1.36", 1.3622, 0.0),
        ("svd16_b2", 0.0, 2.0),
        ("raw_1.36", 1.3622, 1.3622),
        ("reweight_1.0_2.0", 1.0, 2.0),
    ]

    for b_idx in range(4):
        w_lo, w_hi = b_idx * 25, (b_idx + 1) * 25
        c_lo, c_hi = 2 * w_lo, 2 * w_hi
        cases = all_cases[c_lo:c_hi]
        sc_it = all_scopes["after_name"][c_lo:c_hi]
        qs = {qk: {"q_ids": qv["q_ids"][c_lo:c_hi], "gold": qv["gold"][c_lo:c_hi], "foil": qv["foil"][c_lo:c_hi] if qv["foil"] is not None else None} for qk, qv in all_qs.items()}

        t_blk = time.monotonic()
        engine.compute_prefix_cache(cases)
        self_ids, self_txts = generate_self_memos_greedy(engine, tok, cases, lm_head_full, max_new_tokens=48)
        for c, txt in zip(cases, self_txts):
            it0, lb0 = c["expected"][0]; it1, lb1 = c["expected"][1]
            tl = txt.lower()
            if (f"{it0.lower()} = {lb0.lower()}" in tl) and (f"{it1.lower()} = {lb1.lower()}" in tl):
                memo_exact += 1; memo_sem += 1
            elif (it0.lower() in tl) and (lb0.split()[0].lower() in tl) and (it1.lower() in tl) and (lb1.split()[0].lower() in tl):
                memo_sem += 1

        d_self_raw = extract_single_memo_deltas_on_gpu(engine, cases, self_ids, l_win, chunk_cases=16)
        d_self_perp = project_out_basis(d_self_raw, basis_r16)
        # Forced single oracle memo C1
        oracle_ids = [c["memos_orig"][0] for c in cases]
        d_ora_raw = extract_single_memo_deltas_on_gpu(engine, cases, oracle_ids, l_win, chunk_cases=16)
        d_ora_perp = project_out_basis(d_ora_raw, basis_r16)

        base = {}
        for mm in ("M_off", "EIM_off"):
            base[mm] = {
                "q1": [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], mm, batch_cases=25) for r in range(4)],
                "q2": [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], mm, batch_cases=25) for r in range(4)],
                "p1": _score_batched(engine, cases, qs["probe1"]["q_ids"], mm, batch_cases=25),
                "p2": _score_batched(engine, cases, qs["probe2"]["q_ids"], mm, batch_cases=25),
            }
            append_m(f"{mm}|BASE", compute_world_metrics(base[mm]["q1"], base[mm]["q2"], base[mm]["p1"], base[mm]["p2"], base[mm]["q1"], base[mm]["q2"], base[mm]["p1"], base[mm]["p2"], qs))

        m_on = score_extended_prefix_baseline(engine, cases, self_ids, qs, batch_cases=25)
        append_m("M_off|M_on_self", compute_world_metrics(m_on["q1"], m_on["q2"], m_on["p1"], m_on["p2"], base["M_off"]["q1"], base["M_off"]["q2"], base["M_off"]["p1"], base["M_off"]["p2"], qs))
        m_on_ora = score_extended_prefix_baseline(engine, cases, oracle_ids, qs, batch_cases=25)
        append_m("M_off|M_on_oracle", compute_world_metrics(m_on_ora["q1"], m_on_ora["q2"], m_on_ora["p1"], m_on_ora["p2"], base["M_off"]["q1"], base["M_off"]["q2"], base["M_off"]["p1"], base["M_off"]["p2"], qs))
        plain = score_extended_prefix_baseline(engine, cases, [c["replay"] for c in cases], qs, batch_cases=25)
        append_m("M_off|Plain_Replay_noM", compute_world_metrics(plain["q1"], plain["q2"], plain["p1"], plain["p2"], base["M_off"]["q1"], base["M_off"]["q2"], base["M_off"]["p1"], base["M_off"]["p2"], qs))

        # Score Self-Memo M_off + capture logits for linear additivity check
        logits_buf = {}
        for arm_name, a, b in moff_arms:
            d_ed, l2 = make_reweighted_deltas(d_self_raw, d_self_perp, sc_it, win_t, a, b)
            l2_sq_store[f"self|{arm_name}"] = l2_sq_store.get(f"self|{arm_name}", 0.0) + l2 * l2
            sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=25) for r in range(4)]
            sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=25) for r in range(4)]
            sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", d_ed, batch_cases=25)
            sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", d_ed, batch_cases=25)
            append_m(f"M_off|self_{arm_name}", compute_world_metrics(sq1, sq2, sp1, sp2, base["M_off"]["q1"], base["M_off"]["q2"], base["M_off"]["p1"], base["M_off"]["p2"], qs))
            logits_buf[arm_name] = (sq1, sq2)

        # Logit-space linear additivity audit for self reweight_1.36_2.0
        mp, _ = run_logit_additivity_audit(
            base["M_off"]["q1"], base["M_off"]["q2"],
            logits_buf["par_only_1.36"][0], logits_buf["par_only_1.36"][1],
            logits_buf["svd16_b2"][0], logits_buf["svd16_b2"][1],
            logits_buf["reweight_1.36_2.0"][0], logits_buf["reweight_1.36_2.0"][1],
            base["M_off"]["p1"], base["M_off"]["p2"], qs,
        )
        logit_nonadd_list.append(mp["logit_nonadd_mean_abs"])
        append_m("M_off|self_linear_pred_1.36_2.0", mp)

        # Score Self-Memo EIM_off
        for arm_name, a, b in eim_arms:
            d_ed, _ = make_reweighted_deltas(d_self_raw, d_self_perp, sc_it, win_t, a, b)
            sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "EIM_off", d_ed, batch_cases=25) for r in range(4)]
            sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "EIM_off", d_ed, batch_cases=25) for r in range(4)]
            sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "EIM_off", d_ed, batch_cases=25)
            sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "EIM_off", d_ed, batch_cases=25)
            append_m(f"EIM_off|self_{arm_name}", compute_world_metrics(sq1, sq2, sp1, sp2, base["EIM_off"]["q1"], base["EIM_off"]["q2"], base["EIM_off"]["p1"], base["EIM_off"]["p2"], qs))

        # Score Forced Oracle Memo C1 (M_off + EIM_off)
        for arm_name, a, b in [("par_only_1.36", 1.3622, 0.0), ("svd16_b2", 0.0, 2.0), ("raw_1.36", 1.3622, 1.3622), ("reweight_1.36_2.0", 1.3622, 2.0)]:
            d_ed, l2 = make_reweighted_deltas(d_ora_raw, d_ora_perp, sc_it, win_t, a, b)
            l2_sq_store[f"ora|{arm_name}"] = l2_sq_store.get(f"ora|{arm_name}", 0.0) + l2 * l2
            for mm in ("M_off", "EIM_off"):
                sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], mm, d_ed, batch_cases=25) for r in range(4)]
                sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], mm, d_ed, batch_cases=25) for r in range(4)]
                sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], mm, d_ed, batch_cases=25)
                sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], mm, d_ed, batch_cases=25)
                append_m(f"{mm}|ora_{arm_name}", compute_world_metrics(sq1, sq2, sp1, sp2, base[mm]["q1"], base[mm]["q2"], base[mm]["p1"], base[mm]["p2"], qs))

        print(f"  Llama EN Block {b_idx+1}/4 done in {time.monotonic()-t_blk:.1f}s", flush=True)

    merged = {key: {k: np.concatenate(v, axis=0) for k, v in d.items()} for key, d in acc_store.items()}
    np.savez_compressed(out_dir / "llama_en_world_arrays.npz", **{f"{k1}__{k2}": v for k1, d in merged.items() for k2, v in d.items()})

    s_rows = []
    for key, m in merged.items():
        mm, arm = key.split("|", 1)
        acc_d = m["w_acc"] - m["w_acc_b"]
        lo_a, hi_a = bootstrap_ci_mean(acc_d, n_boot=20000, seed=202609)
        d2g, g2d = int(m["w_d2g"].sum()), int(m["w_g2d"].sum())
        f2g, g2f = int(m["w_f2g"].sum()), int(m["w_g2f"].sum())
        s_rows.append({
            "mask": mm, "arm": arm,
            "avg_acc": float(m["w_acc"].mean()),
            "acc_delta": float(acc_d.mean()),
            "acc_ci95_lo": lo_a, "acc_ci95_hi": hi_a,
            "acc_p": sign_flip_p_value_fast(acc_d, n_perm=50000, seed=202609) if arm != "BASE" else 1.0,
            "rel_mean": float(m["w_rel"].mean()),
            "rel_p": sign_flip_p_value_fast(m["w_rel"], n_perm=50000, seed=202609) if arm != "BASE" else 1.0,
            "sal_shift": float(m["w_sal"].mean()),
            "net_dist": d2g - g2d, "dist_win_pct": round(d2g / max(d2g + g2d, 1) * 100.0, 1),
            "net_foil": f2g - g2f, "foil_win_pct": round(f2g / max(f2g + g2f, 1) * 100.0, 1),
            "p1_acc": float(m["w_p1_ok"].sum()) / (2 * n_worlds),
            "p2_acc": float(m["w_p2_ok"].sum()) / (2 * n_worlds),
        })
    write_csv(out_dir / "llama_en_100w_summary.csv", s_rows)

    M = lambda a: merged[f"M_off|{a}"]
    E = lambda a: merged[f"EIM_off|{a}"]
    h_tests = [
        paired_test("EN_Self_H1a_Moff_ACC: self_raw_1.36 - BASE", M("self_raw_1.36")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("EN_Self_H1c_Moff_ACC: self_reweight_1.36_2.0 - BASE", M("self_reweight_1.36_2.0")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("EN_Self_H2c_2x2_DD: (dist-foil)[par] - (dist-foil)[svd2]",
                    (M("self_par_only_1.36")["w_net_dist"] - M("self_par_only_1.36")["w_net_foil"])
                    - (M("self_svd16_b2")["w_net_dist"] - M("self_svd16_b2")["w_net_foil"])),
        paired_test("EN_Self_H2d_SAL: par - svd2", M("self_par_only_1.36")["w_sal"] - M("self_svd16_b2")["w_sal"]),
        paired_test("EN_Self_H2e_EIM_REL: svd2 - par", E("self_svd16_b2")["w_rel"] - E("self_par_only_1.36")["w_rel"]),
        paired_test("EN_Self_H4a_EIM_REL: svd2 - raw_1.36", E("self_svd16_b2")["w_rel"] - E("self_raw_1.36")["w_rel"]),
        paired_test("EN_Ora_H1a_Moff_ACC: ora_raw_1.36 - BASE", M("ora_raw_1.36")["w_acc"] - M("BASE")["w_acc"]),
        paired_test("EN_Ora_H2c_2x2_DD: (dist-foil)[par] - (dist-foil)[svd2]",
                    (M("ora_par_only_1.36")["w_net_dist"] - M("ora_par_only_1.36")["w_net_foil"])
                    - (M("ora_svd16_b2")["w_net_dist"] - M("ora_svd16_b2")["w_net_foil"])),
        paired_test("EN_Ora_H2e_EIM_REL: svd2 - par", E("ora_svd16_b2")["w_rel"] - E("ora_par_only_1.36")["w_rel"]),
        paired_test("EN_Ora_H4a_EIM_REL: svd2 - raw_1.36", E("ora_svd16_b2")["w_rel"] - E("ora_raw_1.36")["w_rel"]),
    ]
    write_csv(out_dir / "llama_en_100w_hypotheses.csv", h_tests)

    # ================= PART 2: Llama English Word-Order B (Period '.' Hub) =================
    print("=== Phase 4-B Part 2: Llama-3.1-8B English Word-Order B (Period '.' Hub, 16w) ===", flush=True)
    cases_b, scopes_b, qs_b = generate_en_llama_worlds(tok, n_worlds=16, seed=202603, word_order="B")
    adj_b = [cases_b[2 * w]["adjacent"] for w in range(16)]
    engine.compute_prefix_cache(cases_b)
    ext_b = extract_hadamard_on_gpu(engine, cases_b, "memos_orig", l_win, chunk_cases=8)
    bq1 = [_score_batched(engine, cases_b, qs_b[f"q1_r{r}"]["q_ids"], "EIM_off", batch_cases=32) for r in range(4)]
    bq2 = [_score_batched(engine, cases_b, qs_b[f"q2_r{r}"]["q_ids"], "EIM_off", batch_cases=32) for r in range(4)]

    rows_wo = []
    for sn, sm in scopes_b.items():
        n_pos = int(sum(int(m.sum()) for m in sm))
        for ck in ("B", "F"):
            dp = _mask_deltas_dict(ext_b[ck], sm, win_t, 2.0, +1.0)
            dm = _mask_deltas_dict(ext_b[ck], sm, win_t, 2.0, -1.0)
            st = eval_plus_minus_q1_q2(engine, cases_b, qs_b, "EIM_off", dp, dm, bq1, bq2, adj_b)
            rows_wo.append({"scope": sn, "positions": n_pos, "component": ck, "rel_per_1000pos": st["rel_mean"] / max(n_pos, 1) * 1000.0, **st})
    write_csv(out_dir / "llama_en_word_order_b.csv", rows_wo)

    write_json(out_dir / "llama_en_run_summary.json", {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "peak_vram_mb": round(get_vram_peak_mb(), 1),
        "memo_exact_rate": memo_exact / (2 * n_worlds),
        "memo_semantic_rate": memo_sem / (2 * n_worlds),
        "logit_nonadd_mean_abs": float(np.mean(logit_nonadd_list)),
    })
    del engine, lm_head_full
    torch.cuda.empty_cache()
    print(f"Llama EN done in {time.monotonic()-t0:.1f}s (memo exact={memo_exact}/200, sem={memo_sem}/200)", flush=True)


def run_qwen_logit_additivity(out_dir: Path, device: str):
    """Part 3: Qwen2.5-7B 200-world logit-space linear additivity audit (z_pred = z_par + z_perp - z_base)."""
    print("=== Phase 4-B Part 3: Qwen2.5-7B 200-World Logit-Space Linear Additivity Audit ===", flush=True)
    t0 = time.monotonic()
    engine, tok = Qwen7BEngine.from_pretrained_dir(DEFAULT_MODEL_DIR, device=device, attn_implementation="sdpa")
    lm_head_full = load_full_lm_head(DEFAULT_MODEL_DIR, device)
    l11_18 = list(range(11, 19))
    basis_r16 = fit_dev_lowrank_basis(l11_18, rank=16)
    all_cases, all_scopes, all_qs = generate_phase2_worlds(tok, n_worlds=200, seed=202609, word_order="A")

    pred_store: Dict[str, List[np.ndarray]] = {}
    comb_store: Dict[str, List[np.ndarray]] = {}
    par_store: Dict[str, List[np.ndarray]] = {}
    perp_store: Dict[str, List[np.ndarray]] = {}
    nonadd_vals = []

    def add_to(st, m):
        for k, v in m.items():
            if isinstance(v, np.ndarray):
                st.setdefault(k, []).append(v)

    for b_idx in range(5):
        c_lo, c_hi = b_idx * 80, (b_idx + 1) * 80
        cases = all_cases[c_lo:c_hi]
        sc_it = all_scopes["item_tail"][c_lo:c_hi]
        qs = {qk: {"q_ids": qv["q_ids"][c_lo:c_hi], "gold": qv["gold"][c_lo:c_hi], "foil": qv["foil"][c_lo:c_hi] if qv["foil"] is not None else None} for qk, qv in all_qs.items()}
        engine.compute_prefix_cache(cases)
        self_ids, _ = generate_self_memos_greedy(engine, tok, cases, lm_head_full, max_new_tokens=48)
        d_raw = extract_single_memo_deltas_on_gpu(engine, cases, self_ids, l11_18, chunk_cases=16)
        d_perp = project_out_basis(d_raw, basis_r16)

        zb1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        zb2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", batch_cases=32)
        bp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", batch_cases=32)

        def score_ab(a, b):
            d_ed, _ = make_reweighted_deltas(d_raw, d_perp, sc_it, (11, 19), a, b)
            return (
                [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)],
                [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)],
            )

        zp1, zp2 = score_ab(1.3622, 0.0)
        zd1, zd2 = score_ab(0.0, 2.0)
        zc1, zc2 = score_ab(1.3622, 2.0)

        mp, mc = run_logit_additivity_audit(zb1, zb2, zp1, zp2, zd1, zd2, zc1, zc2, bp1, bp2, qs)
        nonadd_vals.append(mp["logit_nonadd_mean_abs"])
        add_to(pred_store, mp)
        add_to(comb_store, mc)
        add_to(par_store, compute_world_metrics(zp1, zp2, bp1, bp2, zb1, zb2, bp1, bp2, qs))
        add_to(perp_store, compute_world_metrics(zd1, zd2, bp1, bp2, zb1, zb2, bp1, bp2, qs))

    P = {k: np.concatenate(v, axis=0) for k, v in pred_store.items()}
    C = {k: np.concatenate(v, axis=0) for k, v in comb_store.items()}
    PAR = {k: np.concatenate(v, axis=0) for k, v in par_store.items()}
    PERP = {k: np.concatenate(v, axis=0) for k, v in perp_store.items()}

    # Compare linear logit prediction z_pred vs actual z_comb!
    dist_int_actual = C["w_net_dist"] - PAR["w_net_dist"] - PERP["w_net_dist"]
    foil_int_actual = C["w_net_foil"] - PAR["w_net_foil"] - PERP["w_net_foil"]
    dist_int_pred = P["w_net_dist"] - PAR["w_net_dist"] - PERP["w_net_dist"]
    foil_int_pred = P["w_net_foil"] - PAR["w_net_foil"] - PERP["w_net_foil"]

    audit = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "logit_nonadd_mean_abs": float(np.mean(nonadd_vals)),
        "actual_acc": float(C["w_acc"].mean()),
        "linear_pred_acc": float(P["w_acc"].mean()),
        "actual_net_dist": int(C["w_net_dist"].sum()),
        "linear_pred_net_dist": int(P["w_net_dist"].sum()),
        "actual_net_foil": int(C["w_net_foil"].sum()),
        "linear_pred_net_foil": int(P["w_net_foil"].sum()),
        "actual_dist_int": int(dist_int_actual.sum()),
        "linear_pred_dist_int": int(dist_int_pred.sum()),
        "actual_foil_int": int(foil_int_actual.sum()),
        "linear_pred_foil_int": int(foil_int_pred.sum()),
        "tests": [
            paired_test("LinearPred_dist_interaction (z_pred - par - svd2)", dist_int_pred),
            paired_test("LinearPred_foil_interaction (z_pred - par - svd2)", foil_int_pred),
            paired_test("Residual_dist: actual_comb - linear_pred", C["w_net_dist"] - P["w_net_dist"]),
            paired_test("Residual_foil: actual_comb - linear_pred", C["w_net_foil"] - P["w_net_foil"]),
            paired_test("Residual_ACC: actual_comb - linear_pred", C["w_acc"] - P["w_acc"]),
        ],
    }
    write_json(out_dir / "qwen_200w_logit_additivity.json", audit)
    print(f"Qwen logit additivity done in {time.monotonic()-t0:.1f}s: "
          f"actual (dist_int={audit['actual_dist_int']:+d}, foil_int={audit['actual_foil_int']:+d}) vs "
          f"linear_pred (dist_int={audit['linear_pred_dist_int']:+d}, foil_int={audit['linear_pred_foil_int']:+d})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HANDOFF_ROOT / "runs" / "phase4b_en_and_additivity")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run_llama_english(args.out, args.device)
    run_qwen_logit_additivity(args.out, args.device)


if __name__ == "__main__":
    main()
