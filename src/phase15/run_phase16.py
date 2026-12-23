"""Phase 1.6: Q1/Q2 Question-Flip test, item/tail x shallow-layer matrix, and tail/top-head attention."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers

from phase15.data_utils import (
    HANDOFF_ROOT,
    build_position_metadata,
    decompose_binding,
    format_probe_question,
    load_archived_cases,
    load_archived_components,
    load_token_map,
)
from phase15.metrics import (
    evaluate_plus_minus_orders,
    summarize_world_vector,
)
from phase15.model_io import (
    DEFAULT_MODEL_DIR,
    Qwen7BEngine,
    build_attention_mask,
    compute_layer_attention_fp32,
)
from phase15.run_all import (
    build_layer_deltas_random,
    build_layer_deltas_uniform,
    get_vram_peak_mb,
    reset_vram_peak,
    write_csv,
    write_json,
)


FAMILY_ATTR_SWAP = {
    "機器": ("音声送信", "温度測定"),
    "配送": ("京都経由", "大阪経由"),
    "所属": ("調査部所属", "総務部所属"),
}


def build_q1_q2_questions(tok, cases: List[dict]) -> Dict[str, dict]:
    """
    Build 4 cyclic option orders for both:
      - Q1: original probe0 asking about `good` (gold = v, foil = v^1)
      - Q2: flipped attribute asking about `other` (gold = v^1, foil = v)
    """
    out = {}
    for r in range(4):
        q1_ids, q1_golds, q1_foils = [], [], []
        q2_ids, q2_golds, q2_foils = [], [], []
        for i, c in enumerate(cases):
            good, other = FAMILY_ATTR_SWAP[c["family"]]
            p0 = c["probes"][0]
            assert good in p0["q"], f"Expected {good} in Q1: {p0['q']}"
            ids1, g1 = format_probe_question(tok, p0, cyclic_shift=r)
            _, f1 = format_probe_question(tok, cases[i ^ 1]["probes"][0], cyclic_shift=r)
            q1_ids.append(ids1)
            q1_golds.append(g1)
            q1_foils.append(f1)

            # Construct Q2 by swapping good -> other; gold & foil strictly swap!
            p0_q2 = dict(p0, q=p0["q"].replace(good, other), gold=cases[i ^ 1]["probes"][0]["gold"])
            assert other in p0_q2["q"] and good not in p0_q2["q"]
            ids2, g2 = format_probe_question(tok, p0_q2, cyclic_shift=r)
            assert g2 == f1, f"Q2 gold mismatch at case {i} shift {r}"
            q2_ids.append(ids2)
            q2_golds.append(g2)
            q2_foils.append(g1)

        out[f"q1_r{r}"] = {"q_ids": q1_ids, "gold": q1_golds, "foil": q1_foils, "shift": r}
        out[f"q2_r{r}"] = {"q_ids": q2_ids, "gold": q2_golds, "foil": q2_foils, "shift": r}

    # Verify pair identity of Q2 questions within each world (EIM_off symmetry prerequisite)
    for r in range(4):
        for w in range(len(cases) // 2):
            assert out[f"q1_r{r}"]["q_ids"][2 * w] == out[f"q1_r{r}"]["q_ids"][2 * w + 1]
            assert out[f"q2_r{r}"]["q_ids"][2 * w] == out[f"q2_r{r}"]["q_ids"][2 * w + 1]
    return out


def build_extended_position_metadata(cases: List[dict], token_map: List[dict]) -> dict:
    """Extend Phase 1.5 metadata with `tail` (post-item predicate + period) and `item_tail`."""
    base = build_position_metadata(cases, token_map)
    n_cases = len(cases)
    by_case: List[List[dict]] = [[] for _ in range(n_cases)]
    for row in token_map:
        by_case[row["case"]].append(row)

    tail_masks: List[np.ndarray] = []
    item_tail_masks: List[np.ndarray] = []
    hl_tail: List[List[int]] = []
    hl_item_tail: List[List[int]] = []
    hl_ctrl_tail: List[List[int]] = []
    hl_ctrl_item_tail: List[List[int]] = []

    for c, case in enumerate(cases):
        rows = sorted(by_case[c], key=lambda r: r["position"])
        n_pos = len(rows)
        e_items = {pair[0] for pair in case["expected"]}
        ev_records = {r_idx for r_idx, line in enumerate(case["lines"]) if any(it in line for it in e_items)}

        # Determine item end char offset per record
        item_end_by_rec: Dict[int, int] = {}
        for r_idx in range(len(case["lines"])):
            ends = [row["end"] for row in rows if row["record"] == r_idx and row["part"] == "item"]
            assert len(ends) > 0
            item_end_by_rec[r_idx] = max(ends)

        is_tail = np.array(
            [row["part"] == "rest" and row["start"] >= item_end_by_rec[row["record"]] for row in rows],
            dtype=bool,
        )
        is_item = base["scope_masks"]["item"][c]
        is_item_tail = is_item | is_tail
        assert is_tail.sum() >= 4, f"Expected tail tokens in all 4 records, case {c}"
        tail_masks.append(is_tail)
        item_tail_masks.append(is_item_tail)

        hl_tail.append(sorted(row["prefix_index"] for row, m in zip(rows, is_tail) if m and row["record"] in ev_records))
        hl_item_tail.append(sorted(row["prefix_index"] for row, m in zip(rows, is_item_tail) if m and row["record"] in ev_records))
        hl_ctrl_tail.append(sorted(row["prefix_index"] for row, m in zip(rows, is_tail) if m and row["record"] not in ev_records))
        hl_ctrl_item_tail.append(sorted(row["prefix_index"] for row, m in zip(rows, is_item_tail) if m and row["record"] not in ev_records))

    # Strict pair symmetry verification
    for w in range(n_cases // 2):
        c0, c1 = 2 * w, 2 * w + 1
        assert np.array_equal(tail_masks[c0], tail_masks[c1])
        assert np.array_equal(item_tail_masks[c0], item_tail_masks[c1])
        assert hl_tail[c0] == hl_tail[c1]
        assert hl_item_tail[c0] == hl_item_tail[c1]
        assert hl_ctrl_tail[c0] == hl_ctrl_tail[c1]
        assert hl_ctrl_item_tail[c0] == hl_ctrl_item_tail[c1]

    base["scope_masks"]["tail"] = tail_masks
    base["scope_masks"]["item_tail"] = item_tail_masks
    base["highlight_prefix_indices"]["tail"] = hl_tail
    base["highlight_prefix_indices"]["item_tail"] = hl_item_tail
    base["highlight_prefix_indices"]["control_tail"] = hl_ctrl_tail
    base["highlight_prefix_indices"]["control_item_tail"] = hl_ctrl_item_tail
    return base


def eval_q1_q2_pair(
    engine: Qwen7BEngine,
    cases: List[dict],
    questions: dict,
    mask_mode: str,
    d_plus: Dict[int, torch.Tensor],
    d_minus: Dict[int, torch.Tensor],
    base_q1: List[np.ndarray],
    base_q2: List[np.ndarray],
    attn_bias_indices: Optional[List[List[int]]] = None,
    attn_bias_value: float = 0.0,
    attn_bias_layers: Optional[Sequence[int]] = None,
    attn_bias_heads_by_layer: Optional[Dict[int, Sequence[int]]] = None,
) -> dict:
    """Evaluate + and - on both Q1 and Q2 across all 4 cyclic orders and decompose relational vs person-bias."""
    q1_keys = [f"q1_r{r}" for r in range(4)]
    q2_keys = [f"q2_r{r}" for r in range(4)]

    def run_set(keys, base_list):
        sp, sm = [], []
        for qk in keys:
            rp = engine.score_questions(
                cases, questions[qk]["q_ids"], mask_mode,
                layer_deltas=d_plus,
                attn_bias_indices=attn_bias_indices,
                attn_bias_value=attn_bias_value,
                attn_bias_layers=attn_bias_layers,
                attn_bias_heads_by_layer=attn_bias_heads_by_layer,
            )
            rm = engine.score_questions(
                cases, questions[qk]["q_ids"], mask_mode,
                layer_deltas=d_minus,
                attn_bias_indices=attn_bias_indices,
                attn_bias_value=attn_bias_value,
                attn_bias_layers=attn_bias_layers,
                attn_bias_heads_by_layer=attn_bias_heads_by_layer,
            )
            sp.append(rp["scores"])
            sm.append(rm["scores"])
        return evaluate_plus_minus_orders(
            sp, sm, base_list,
            [questions[k]["gold"] for k in keys],
            [questions[k]["foil"] for k in keys],
        )

    ev1 = run_set(q1_keys, base_q1)
    ev2 = run_set(q2_keys, base_q2)
    w1 = np.array(ev1["d_world"], dtype=np.float64)
    w2 = np.array(ev2["d_world"], dtype=np.float64)
    w_rel = 0.5 * (w1 + w2)   # Queryable relational knowledge: Q1->A and Q2->B
    w_bias = 0.5 * (w1 - w2)  # Query-independent person bias: Q1->A and Q2->A
    return {
        "q1": ev1,
        "q2": ev2,
        "relational": summarize_world_vector(w_rel),
        "person_bias": summarize_world_vector(w_bias),
        "w_q1": w1.tolist(),
        "w_q2": w2.tolist(),
        "w_rel": w_rel.tolist(),
        "w_bias": w_bias.tolist(),
    }


def flatten_row(meta_cols: dict, res: dict) -> dict:
    s1 = res["q1"]["d_summary"]
    s2 = res["q2"]["d_summary"]
    sr = res["relational"]
    sb = res["person_bias"]
    row = dict(meta_cols)
    row.update({
        "q1_mean": s1["mean"],
        "q1_med": s1["median"],
        "q1_pos": s1["pos_worlds"],
        "q1_p": s1["p_signflip_2sided"],
        "q2_mean": s2["mean"],
        "q2_med": s2["median"],
        "q2_pos": s2["pos_worlds"],
        "q2_p": s2["p_signflip_2sided"],
        "rel_mean": sr["mean"],
        "rel_med": sr["median"],
        "rel_loo_min": sr["loo_min"],
        "rel_loo_max": sr["loo_max"],
        "rel_pos": sr["pos_worlds"],
        "rel_p": sr["p_signflip_2sided"],
        "bias_mean": sb["mean"],
        "bias_med": sb["median"],
        "bias_pos": sb["pos_worlds"],
        "bias_p": sb["p_signflip_2sided"],
        "q1_acc_base": res["q1"]["acc_base"],
        "q1_acc_plus": res["q1"]["acc_plus"],
        "q2_acc_base": res["q2"]["acc_base"],
        "q2_acc_plus": res["q2"]["acc_plus"],
    })
    for w in range(8):
        row[f"q1_w{w}"] = s1[f"w{w}"]
        row[f"q2_w{w}"] = s2[f"w{w}"]
        row[f"rel_w{w}"] = sr[f"w{w}"]
    return row


@torch.inference_mode()
def find_top_retrieval_heads(
    engine: Qwen7BEngine,
    cases: List[dict],
    q1_ids: List[List[int]],
    q2_ids: List[List[int]],
    target_indices_by_case: List[List[int]],
    mask_mode: str = "EIM_off",
    top_k: int = 4,
    layer_range: Sequence[int] = range(11, 28),
) -> Tuple[Dict[int, List[int]], Dict[int, List[float]]]:
    """
    Identify top-k query heads per layer that naturally attend most strongly
    from q_last to `target_indices_by_case` under V-unedited BASE (averaged over Q1 & Q2).
    Uses NO gold labels and is strictly symmetric across paired variants.
    """
    dev = engine.device
    n = len(cases)
    offsets = engine.prefix_lens + engine.memo_lens
    visible = engine.p_ends if mask_mode == "EIM_off" else engine.prefix_lens
    num_heads = engine.cfg.num_attention_heads
    head_mass = np.zeros((len(engine.layers), num_heads), dtype=np.float64)

    for q_ids_list in (q1_ids, q2_ids):
        q_lens = [len(q) for q in q_ids_list]
        qi = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(q, device=dev, dtype=torch.long) for q in q_ids_list], batch_first=True
        )
        xq = engine.embed_weight[qi]
        for l, layer in enumerate(engine.layers):
            k_orig, v_orig = engine.prefix_cache[l]
            mask_4d, _ = build_attention_mask(
                batch=n, q_len=qi.size(1), device=dev, dtype=xq.dtype,
                past_len=k_orig.size(2), visible=visible, q_lens=q_lens,
            )
            if l in layer_range:
                attn_w = compute_layer_attention_fp32(layer, xq, engine.rope, offsets, k_orig, mask_4d)
                for j in range(n):
                    ql = q_lens[j]
                    t_idx = target_indices_by_case[j]
                    m = attn_w[j, :, ql - 1, t_idx].sum(dim=-1).cpu().numpy()
                    head_mass[l] += m / (2.0 * n)
            from phase15.model_io import LayerKV
            cache = LayerKV((k_orig, v_orig))
            pos = offsets[:, None] + torch.arange(qi.size(1), device=dev)
            xq = layer(xq, position_embeddings=engine.rope(xq, pos), attention_mask=mask_4d, past_key_values=cache)

    top_heads: Dict[int, List[int]] = {}
    scores_out: Dict[int, List[float]] = {}
    for l in layer_range:
        order = np.argsort(-head_mass[l])[:top_k].tolist()
        top_heads[l] = sorted(order)
        scores_out[l] = [float(x) for x in head_mass[l]]
    return top_heads, scores_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=HANDOFF_ROOT / "runs" / "phase16_diag")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()

    cases = load_archived_cases()
    token_map = load_token_map()
    meta = build_extended_position_metadata(cases, token_map)
    components, old_norm = load_archived_components(layers=28)
    B, F_case, S_case = decompose_binding(components)

    engine, tok = Qwen7BEngine.from_pretrained_dir(args.model_dir, device=args.device, attn_implementation="sdpa")
    engine.compute_prefix_cache(cases)
    questions = build_q1_q2_questions(tok, cases)

    # Precompute BASE for Q1 and Q2 under EIM_off and M_off
    base_cache = {}
    for mask_mode in ("EIM_off", "M_off"):
        base_cache[mask_mode] = {
            "q1": [engine.score_questions(cases, questions[f"q1_r{r}"]["q_ids"], mask_mode)["scores"] for r in range(4)],
            "q2": [engine.score_questions(cases, questions[f"q2_r{r}"]["q_ids"], mask_mode)["scores"] for r in range(4)],
        }
    # Check EIM_off BASE pair equality on Q2
    for r in range(4):
        diff = float(np.max(np.abs(base_cache["EIM_off"]["q2"][r][0::2] - base_cache["EIM_off"]["q2"][r][1::2])))
        assert diff < 1e-5, f"EIM_off Q2 BASE pair mismatch r={r}: {diff}"

    # ================= STAGE 1.6-A: Q1 vs Q2 Question-Flip Test =================
    t_a = time.monotonic()
    reset_vram_peak()
    print("=== Stage 1.6-A: Q1 vs Q2 Question-Flip Test ===", flush=True)
    windows_a = {"L11_18": (11, 19), "L15_22": (15, 23), "L11_24": (11, 25)}
    comp_map = {"B": B, "F": F_case, "S": S_case}
    body_masks = meta["scope_masks"]["body"]
    rows_a = []
    sym_checks_q2 = []

    for mask_mode in ("EIM_off", "M_off"):
        for w_name, win in windows_a.items():
            for c_name in ("B", "F", "S"):
                betas = (1.0, 2.0, 4.0) if (c_name in ("B", "F") and w_name in ("L11_18", "L15_22")) else (1.0, 2.0)
                if c_name == "S":
                    betas = (1.0, 2.0)
                for beta in betas:
                    arr = comp_map[c_name]
                    dp = build_layer_deltas_uniform(arr, cases, body_masks, win, beta, +1.0)
                    dm = build_layer_deltas_uniform(arr, cases, body_masks, win, beta, -1.0)
                    res = eval_q1_q2_pair(
                        engine, cases, questions, mask_mode, dp, dm,
                        base_cache[mask_mode]["q1"], base_cache[mask_mode]["q2"],
                    )
                    if mask_mode == "EIM_off" and c_name == "F" and beta == 1.0:
                        dc2 = np.array(res["q2"]["d_case"])
                        sym_checks_q2.append({"check": f"Q2_EIM_F_{w_name}_v0_eq_v1", "max_diff": float(np.max(np.abs(dc2[0::2] - dc2[1::2])))})
                    if mask_mode == "EIM_off" and c_name == "S" and beta == 1.0:
                        sym_checks_q2.append({"check": f"Q2_EIM_S_{w_name}_world_zero", "max_abs": float(np.max(np.abs(res["w_q2"])))})
                    rows_a.append(flatten_row({"mask": mask_mode, "window": w_name, "component": c_name, "beta": beta, "seed": ""}, res))
            for seed in (1223, 2026, 3141):
                for beta in (1.0, 2.0):
                    dp = build_layer_deltas_random(B, cases, body_masks, win, beta, +1.0, seed)
                    dm = build_layer_deltas_random(B, cases, body_masks, win, beta, -1.0, seed)
                    res = eval_q1_q2_pair(
                        engine, cases, questions, mask_mode, dp, dm,
                        base_cache[mask_mode]["q1"], base_cache[mask_mode]["q2"],
                    )
                    rows_a.append(flatten_row({"mask": mask_mode, "window": w_name, "component": "RANDOM_B", "beta": beta, "seed": seed}, res))

    write_csv(out_dir / "stage_16a_qflip.csv", rows_a)
    t_a_sec = time.monotonic() - t_a
    vram_a = get_vram_peak_mb()
    print(f"Stage 1.6-A done ({len(rows_a)} rows) in {t_a_sec:.1f}s, peak VRAM {vram_a:.0f} MiB", flush=True)
    print(f"  Q2 symmetry checks: {sym_checks_q2}", flush=True)

    # ================= STAGE 1.6-B: Position x Shallow-Layer Matrix =================
    t_b = time.monotonic()
    reset_vram_peak()
    print("=== Stage 1.6-B: Position (item/tail/item_tail/name/body) x Shallow Layers ===", flush=True)
    windows_b = {"L7_14": (7, 15), "L9_16": (9, 17), "L11_18": (11, 19), "L15_22": (15, 23)}
    scopes_b = ("body", "item", "tail", "item_tail", "name")
    rows_b = []

    for w_name, win in windows_b.items():
        for scope in scopes_b:
            s_masks = meta["scope_masks"][scope]
            n_pos_tot = int(sum(int(m.sum()) for m in s_masks))
            for c_name in ("F", "B"):
                for beta in (1.0, 2.0):
                    arr = comp_map[c_name]
                    dp = build_layer_deltas_uniform(arr, cases, s_masks, win, beta, +1.0)
                    dm = build_layer_deltas_uniform(arr, cases, s_masks, win, beta, -1.0)
                    res = eval_q1_q2_pair(
                        engine, cases, questions, "EIM_off", dp, dm,
                        base_cache["EIM_off"]["q1"], base_cache["EIM_off"]["q2"],
                    )
                    rows_b.append(flatten_row({
                        "mask": "EIM_off", "window": w_name, "scope": scope,
                        "positions": n_pos_tot, "component": c_name, "beta": beta,
                    }, res))
            # RANDOM_B control (seed 1223) at beta=1.0
            dp = build_layer_deltas_random(B, cases, s_masks, win, 1.0, +1.0, 1223)
            dm = build_layer_deltas_random(B, cases, s_masks, win, 1.0, -1.0, 1223)
            res = eval_q1_q2_pair(
                engine, cases, questions, "EIM_off", dp, dm,
                base_cache["EIM_off"]["q1"], base_cache["EIM_off"]["q2"],
            )
            rows_b.append(flatten_row({
                "mask": "EIM_off", "window": w_name, "scope": scope,
                "positions": n_pos_tot, "component": "RANDOM_B", "beta": 1.0,
            }, res))

    write_csv(out_dir / "stage_16b_scope_layer.csv", rows_b)
    t_b_sec = time.monotonic() - t_b
    vram_b = get_vram_peak_mb()
    print(f"Stage 1.6-B done ({len(rows_b)} rows) in {t_b_sec:.1f}s, peak VRAM {vram_b:.0f} MiB", flush=True)

    # ================= STAGE 1.6-C: Tail & Top-Head Selective Attention (L11_18) =================
    t_c = time.monotonic()
    reset_vram_peak()
    print("=== Stage 1.6-C: Tail & Top-Head Selective Attention Bias (L11_18) ===", flush=True)
    top_heads_info = {}
    for target_key in ("item", "tail", "item_tail"):
        th, mass = find_top_retrieval_heads(
            engine, cases,
            questions["q1_r0"]["q_ids"], questions["q2_r0"]["q_ids"],
            meta["highlight_prefix_indices"][target_key],
            mask_mode="EIM_off", top_k=4, layer_range=range(11, 28),
        )
        top_heads_info[target_key] = {"top4_heads_by_layer": th}
    write_json(out_dir / "stage_16c_top_heads.json", top_heads_info)

    bias_val = math.log(4.0)
    hl_configs = [
        ("none", "none", None, None),
        ("item_all28", "item", None, None),
        ("item_top4", "item", range(11, 28), top_heads_info["item"]["top4_heads_by_layer"]),
        ("tail_all28", "tail", None, None),
        ("tail_top4", "tail", range(11, 28), top_heads_info["tail"]["top4_heads_by_layer"]),
        ("item_tail_all28", "item_tail", None, None),
        ("item_tail_top4", "item_tail", range(11, 28), top_heads_info["item_tail"]["top4_heads_by_layer"]),
        ("ctrl_tail_all28", "control_tail", None, None),
        ("ctrl_tail_top4", "control_tail", range(11, 28), top_heads_info["tail"]["top4_heads_by_layer"]),
        ("ctrl_item_tail_all28", "control_item_tail", None, None),
        ("ctrl_item_tail_top4", "control_item_tail", range(11, 28), top_heads_info["item_tail"]["top4_heads_by_layer"]),
    ]

    # Matched BASE per highlight config
    base_c = {}
    for cfg_name, hl_key, b_layers, b_heads in hl_configs:
        hl_idx = meta["highlight_prefix_indices"][hl_key]
        bv = 0.0 if hl_key == "none" else bias_val
        base_c[cfg_name] = {
            "q1": [
                engine.score_questions(
                    cases, questions[f"q1_r{r}"]["q_ids"], "EIM_off",
                    attn_bias_indices=hl_idx, attn_bias_value=bv,
                    attn_bias_layers=b_layers, attn_bias_heads_by_layer=b_heads,
                )["scores"]
                for r in range(4)
            ],
            "q2": [
                engine.score_questions(
                    cases, questions[f"q2_r{r}"]["q_ids"], "EIM_off",
                    attn_bias_indices=hl_idx, attn_bias_value=bv,
                    attn_bias_layers=b_layers, attn_bias_heads_by_layer=b_heads,
                )["scores"]
                for r in range(4)
            ],
        }

    rows_c = []
    contrasts_c = []
    win_c = (11, 19)
    for c_name in ("F", "B", "RANDOM_B"):
        if c_name == "RANDOM_B":
            dp = build_layer_deltas_random(B, cases, body_masks, win_c, 1.0, +1.0, 1223)
            dm = build_layer_deltas_random(B, cases, body_masks, win_c, 1.0, -1.0, 1223)
        else:
            arr = comp_map[c_name]
            dp = build_layer_deltas_uniform(arr, cases, body_masks, win_c, 1.0, +1.0)
            dm = build_layer_deltas_uniform(arr, cases, body_masks, win_c, 1.0, -1.0)

        rel_by_cfg = {}
        q1_by_cfg = {}
        for cfg_name, hl_key, b_layers, b_heads in hl_configs:
            hl_idx = meta["highlight_prefix_indices"][hl_key]
            bv = 0.0 if hl_key == "none" else bias_val
            res = eval_q1_q2_pair(
                engine, cases, questions, "EIM_off", dp, dm,
                base_c[cfg_name]["q1"], base_c[cfg_name]["q2"],
                attn_bias_indices=hl_idx, attn_bias_value=bv,
                attn_bias_layers=b_layers, attn_bias_heads_by_layer=b_heads,
            )
            rel_by_cfg[cfg_name] = np.array(res["w_rel"], dtype=np.float64)
            q1_by_cfg[cfg_name] = np.array(res["w_q1"], dtype=np.float64)
            rows_c.append(flatten_row({"window": "L11_18", "component": c_name, "config": cfg_name}, res))

        for cfg_name, _, _, _ in hl_configs[1:]:
            c_rel = summarize_world_vector(rel_by_cfg[cfg_name] - rel_by_cfg["none"])
            c_q1 = summarize_world_vector(q1_by_cfg[cfg_name] - q1_by_cfg["none"])
            contrasts_c.append({
                "component": c_name,
                "contrast": f"{cfg_name}_minus_none",
                "rel_delta_mean": c_rel["mean"],
                "rel_delta_med": c_rel["median"],
                "rel_delta_pos": c_rel["pos_worlds"],
                "rel_delta_p": c_rel["p_signflip_2sided"],
                "q1_delta_mean": c_q1["mean"],
                "q1_delta_pos": c_q1["pos_worlds"],
            })

    write_csv(out_dir / "stage_16c_attn_results.csv", rows_c)
    write_csv(out_dir / "stage_16c_attn_contrasts.csv", contrasts_c)
    t_c_sec = time.monotonic() - t_c
    vram_c = get_vram_peak_mb()
    print(f"Stage 1.6-C done ({len(rows_c)} rows) in {t_c_sec:.1f}s, peak VRAM {vram_c:.0f} MiB", flush=True)

    total_sec = time.monotonic() - t_total
    write_json(out_dir / "run_summary.json", {
        "total_elapsed_sec": round(total_sec, 2),
        "stage_16a": {"elapsed_sec": round(t_a_sec, 2), "peak_vram_mb": round(vram_a, 1), "rows": len(rows_a), "q2_symmetry_checks": sym_checks_q2},
        "stage_16b": {"elapsed_sec": round(t_b_sec, 2), "peak_vram_mb": round(vram_b, 1), "rows": len(rows_b)},
        "stage_16c": {"elapsed_sec": round(t_c_sec, 2), "peak_vram_mb": round(vram_c, 1), "rows": len(rows_c)},
    })
    print(f"=== PHASE 1.6 COMPLETE in {total_sec:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
