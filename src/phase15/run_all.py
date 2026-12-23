"""Run Phase 1.5 Stages A, B, and C on GPU and save all logs, raw logits, CSVs, and summary."""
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
    build_cyclic_questions,
    build_position_metadata,
    decompose_binding,
    load_archived_cases,
    load_archived_components,
    load_archived_logits,
    load_token_map,
    make_random_matched,
)
from phase15.metrics import (
    accuracy_and_flips,
    evaluate_plus_minus_orders,
    paired_margin,
    relative_update_stats,
    summarize_world_vector,
)
from phase15.model_io import (
    DEFAULT_MODEL_DIR,
    Qwen7BEngine,
    build_attention_mask,
    compute_layer_attention_fp32,
    verify_model_hashes,
)


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))


def build_layer_deltas_uniform(
    comp_array: np.ndarray,
    cases: List[dict],
    scope_masks: List[np.ndarray],
    window: Tuple[int, int],
    beta: float,
    sign: float,
    cap_ratio: Optional[float] = None,
    old_norm: Optional[np.ndarray] = None,
) -> Dict[int, torch.Tensor]:
    """Build {layer: delta [n_cases, N, H, D] float32} for layers in [lo, hi)."""
    lo, hi = window
    n_cases = len(cases)
    out = {}
    for l in range(lo, hi):
        d = torch.from_numpy(comp_array[l, :n_cases].copy()).float() * (sign * beta)
        # Apply scope mask (zero out non-scoped positions)
        for c in range(n_cases):
            m = scope_masks[c]
            n_pos = len(m)
            if not m.all():
                mask_t = torch.from_numpy(m).view(n_pos, 1, 1)
                d[c, :n_pos] = d[c, :n_pos] * mask_t
            if n_pos < d.shape[1]:
                d[c, n_pos:] = 0.0
        if cap_ratio is not None:
            assert old_norm is not None
            lim = torch.from_numpy(old_norm[l, :n_cases].copy()).float()[..., None, None] * cap_ratio
            dn = d.flatten(-2).norm(dim=-1)[..., None, None].clamp_min(1e-12)
            d = d * torch.minimum(torch.ones_like(lim), lim / dn)
        out[l] = d
    return out


def build_layer_deltas_equal_norm(
    comp_array: np.ndarray,
    old_norm: np.ndarray,
    cases: List[dict],
    scope_masks: List[np.ndarray],
    window: Tuple[int, int],
    target_ratio: float,
    sign: float,
) -> Dict[int, torch.Tensor]:
    """Legacy n005 per-token equal-norm scaling."""
    lo, hi = window
    n_cases = len(cases)
    out = {}
    for l in range(lo, hi):
        raw = torch.from_numpy(comp_array[l, :n_cases].copy()).float() * sign
        dn = raw.flatten(-2).norm(dim=-1)[..., None, None].clamp_min(1e-12)
        lim = torch.from_numpy(old_norm[l, :n_cases].copy()).float()[..., None, None] * target_ratio
        d = (raw / dn) * lim
        for c in range(n_cases):
            m = scope_masks[c]
            n_pos = len(m)
            if not m.all():
                mask_t = torch.from_numpy(m).view(n_pos, 1, 1)
                d[c, :n_pos] = d[c, :n_pos] * mask_t
            if n_pos < d.shape[1]:
                d[c, n_pos:] = 0.0
        out[l] = d
    return out


def build_layer_deltas_random(
    ref_array: np.ndarray,
    cases: List[dict],
    scope_masks: List[np.ndarray],
    window: Tuple[int, int],
    beta: float,
    sign: float,
    seed: int,
) -> Dict[int, torch.Tensor]:
    """Build matched-norm paired-world random deltas for layers in [lo, hi)."""
    lo, hi = window
    n_cases = len(cases)
    out = {}
    for l in range(lo, hi):
        ref = torch.from_numpy(ref_array[l, :n_cases].copy()).float() * beta
        r = make_random_matched(ref, seed=seed, layer=l) * sign
        for c in range(n_cases):
            m = scope_masks[c]
            n_pos = len(m)
            if not m.all():
                mask_t = torch.from_numpy(m).view(n_pos, 1, 1)
                r[c, :n_pos] = r[c, :n_pos] * mask_t
            if n_pos < r.shape[1]:
                r[c, n_pos:] = 0.0
        out[l] = r
    return out


def reset_vram_peak():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def get_vram_peak_mb() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def run_stage_a(
    engine: Qwen7BEngine,
    cases: List[dict],
    questions: dict,
    meta: dict,
    components: np.ndarray,
    old_norm: np.ndarray,
    archived_logits: dict,
    out_dir: Path,
) -> dict:
    """Stage A: World 0 unit checks + full 16-case reproduction vs archived CPU Phase 1."""
    t0 = time.monotonic()
    reset_vram_peak()
    print("=== Stage A: Baseline Reproduction & Unit Checks ===", flush=True)

    B = components[:, :, 1]
    C = components[:, :, 0]
    arch_scores = np.array(archived_logits["scores"], dtype=np.float64)  # [16, 2, 15, 4]
    arch_arms = archived_logits["arms"]
    body_masks = meta["scope_masks"]["body"]

    # 1. Verify live prefix old_norm vs archived old_norm
    live_norm = engine.compute_prefix_cache(cases)
    norm_diffs = []
    for c, case in enumerate(cases):
        n_pos = len(case["positions"])
        diff = np.abs(live_norm[:, c, :n_pos] - old_norm[:, c, :n_pos])
        rel = diff / np.maximum(old_norm[:, c, :n_pos], 1e-8)
        norm_diffs.append((float(diff.max()), float(rel.mean())))
    max_norm_abs = max(x[0] for x in norm_diffs)
    mean_norm_rel = float(np.mean([x[1] for x in norm_diffs]))
    print(f"  Prefix old_norm check: max_abs={max_norm_abs:.6f}, mean_rel={mean_norm_rel:.6f}", flush=True)

    # 2. World 0 (2 cases) automated checks: alpha=0, restoration, order invariance, EIM_off pair eq, blocked=0, eager vs FP32 attn
    w0_cases = cases[:2]
    w0_q = questions["probe0_r0"]["q_ids"][:2]
    w0_cats = meta["category_prefix_indices"][:2]

    # Save prefix cache reference on full 16 cases, run checks on all 16 directly (fast on RTX 5090!)
    q_r0 = questions["probe0_r0"]["q_ids"]
    g_r0 = questions["probe0_r0"]["gold"]
    f_r0 = questions["probe0_r0"]["foil"]

    # Check alpha=0 == BASE and EIM_off pair equality and blocked_max == 0
    base_M = engine.score_questions(
        cases, q_r0, "M_off", collect_attn=True, category_prefix_indices=meta["category_prefix_indices"]
    )
    base_E = engine.score_questions(
        cases, q_r0, "EIM_off", collect_attn=True, category_prefix_indices=meta["category_prefix_indices"]
    )
    zero_delta = {l: torch.zeros((16, old_norm.shape[2], 4, 128), dtype=torch.float32) for l in range(11, 19)}
    zero_M = engine.score_questions(cases, q_r0, "M_off", layer_deltas=zero_delta)
    assert np.array_equal(base_M["scores"], zero_M["scores"]), "alpha=0 != BASE"
    eim_pair_max_diff = float(np.max(np.abs(base_E["scores"][0::2] - base_E["scores"][1::2])))
    assert eim_pair_max_diff < 1e-5, f"EIM_off BASE pair mismatch: {eim_pair_max_diff}"
    max_blocked_M = max(r["blocked_max"] for r in base_M["attn_layers"])
    max_blocked_E = max(r["blocked_max"] for r in base_E["attn_layers"])
    assert max_blocked_M == 0.0 and max_blocked_E == 0.0, f"Blocked attention nonzero: {max_blocked_M}, {max_blocked_E}"

    # Check eager attention vs FP32 recomputed attention on World 0 at layers 0, 15, 22
    eager_checks = {}
    with torch.inference_mode():
        qi_w0 = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(q, device=engine.device, dtype=torch.long) for q in w0_q], batch_first=True
        )
        xq_w0 = engine.embed_weight[qi_w0]
        offsets_w0 = engine.prefix_lens[:2] + engine.memo_lens[:2]
        vis_w0 = engine.p_ends[:2]
        q_lens_w0 = [len(q) for q in w0_q]
        from phase15.model_io import LayerKV, run_block
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

        for l_idx in range(23):
            layer = engine.layers[l_idx]
            k_w0 = engine.prefix_cache[l_idx][0][:2]
            v_w0 = engine.prefix_cache[l_idx][1][:2]
            if l_idx in (0, 15, 22):
                mask_4d, _ = build_attention_mask(
                    batch=2,
                    q_len=qi_w0.size(1),
                    device=engine.device,
                    dtype=xq_w0.dtype,
                    past_len=k_w0.size(2),
                    visible=vis_w0,
                    q_lens=q_lens_w0,
                    attn_bias_indices=meta["highlight_prefix_indices"]["item"][:2],
                    attn_bias_value=math.log(4.0),
                    attn_bias_query_mode="last",
                )
                w_fp32 = compute_layer_attention_fp32(layer, xq_w0, engine.rope, offsets_w0, k_w0, mask_4d)
                pos = offsets_w0[:, None] + torch.arange(qi_w0.size(1), device=engine.device)
                cache = LayerKV((k_w0, v_w0))
                old_impl = layer.self_attn.config._attn_implementation
                layer.self_attn.config._attn_implementation = "eager"
                try:
                    _, w_eager = layer.self_attn(
                        hidden_states=layer.input_layernorm(xq_w0),
                        position_embeddings=engine.rope(xq_w0, pos),
                        attention_mask=mask_4d,
                        past_key_values=cache,
                        output_attentions=True,
                    )
                finally:
                    layer.self_attn.config._attn_implementation = old_impl
                # Also verify exact BF16-matmul wiring match against eager
                cos, sin = engine.rope(xq_w0, pos)
                normed = layer.input_layernorm(xq_w0)
                attn = layer.self_attn
                qs = attn.q_proj(normed).view(2, qi_w0.size(1), attn.config.num_attention_heads, attn.head_dim).transpose(1, 2)
                ks = attn.k_proj(normed).view(2, qi_w0.size(1), attn.config.num_key_value_heads, attn.head_dim).transpose(1, 2)
                qs, ks = apply_rotary_pos_emb(qs, ks, cos, sin)
                fk = repeat_kv(torch.cat([k_w0, ks], dim=2), attn.num_key_value_groups)
                w_bf16 = torch.softmax(torch.matmul(qs, fk.transpose(-2, -1)) * attn.scaling + mask_4d, dim=-1, dtype=torch.float32).to(qs.dtype)
                bf16_exact_diff = float((w_bf16.float() - w_eager.float()).abs().max().item())
                fp32_mean_diff = float((w_fp32 - w_eager.float()).abs().mean().item())
                fp32_max_diff = float((w_fp32 - w_eager.float()).abs().max().item())
                eager_checks[f"layer_{l_idx}"] = {
                    "bf16_wiring_max_diff": bf16_exact_diff,
                    "fp32_vs_eager_mean_diff": fp32_mean_diff,
                    "fp32_vs_eager_max_diff": fp32_max_diff,
                }
                assert bf16_exact_diff < 1e-4, f"BF16 wiring mismatch at layer {l_idx}: {bf16_exact_diff}"
                assert fp32_mean_diff < 2e-3, f"FP32 vs eager mean diff too high at layer {l_idx}: {fp32_mean_diff}"
            xq_w0, _, _ = run_block(
                layer, xq_w0, engine.rope, offsets_w0, visible=vis_w0, past=(k_w0, v_w0), q_lens=q_lens_w0
            )
    print(f"  FP32 vs eager attention checks: {eager_checks}", flush=True)

    # 3. Reproduce original Phase 1 key arms on GPU (L11-18): BASE, a010/B+, a010/B-, n005/B+, n005/B-, a010/COMMON
    repro_rows = []
    gpu_scores_dump = {}
    arm_specs = [
        ("BASE", None),
        ("a010/B+", build_layer_deltas_uniform(B, cases, body_masks, (11, 19), 0.1, +1.0, cap_ratio=0.1, old_norm=old_norm)),
        ("a010/B-", build_layer_deltas_uniform(B, cases, body_masks, (11, 19), 0.1, -1.0, cap_ratio=0.1, old_norm=old_norm)),
        ("n005/B+", build_layer_deltas_equal_norm(B, old_norm, cases, body_masks, (11, 19), 0.05, +1.0)),
        ("n005/B-", build_layer_deltas_equal_norm(B, old_norm, cases, body_masks, (11, 19), 0.05, -1.0)),
        ("a010/COMMON", build_layer_deltas_uniform(C, cases, body_masks, (11, 19), 0.1, +1.0, cap_ratio=0.1, old_norm=old_norm)),
    ]

    for m_idx, mask_mode in enumerate(("M_off", "EIM_off")):
        gpu_scores_dump[mask_mode] = {}
        for arm_name, deltas in arm_specs:
            res = engine.score_questions(cases, q_r0, mask_mode, layer_deltas=deltas, collect_bf16_stats=(deltas is not None))
            sc = res["scores"]
            gpu_scores_dump[mask_mode][arm_name] = sc.tolist()

            arch_ix = arch_arms.index(arm_name)
            ref_sc = arch_scores[:, m_idx, arch_ix, :]
            diff = np.abs(sc - ref_sc)
            argmax_match = float(np.mean(sc.argmax(1) == ref_sc.argmax(1)))
            gpu_correct = int(np.sum(sc.argmax(1) == np.array(g_r0)))
            cpu_correct = int(np.sum(ref_sc.argmax(1) == np.array(g_r0)))
            repro_rows.append({
                "mask": mask_mode,
                "arm": arm_name,
                "gpu_correct": gpu_correct,
                "cpu_correct": cpu_correct,
                "argmax_match_rate": argmax_match,
                "max_logit_diff": float(diff.max()),
                "mean_logit_diff": float(diff.mean()),
                "w0_max_logit_diff": float(diff[:2].max()),
                "bf16_zero_rate": res["bf16_stats"]["zero_rounding_rate"] if res["bf16_stats"] else 0.0,
            })

        # Compare B+ - B- paired margin diff (GPU vs CPU)
        for reg in ("a010", "n005"):
            sp_g = np.array(gpu_scores_dump[mask_mode][f"{reg}/B+"])
            sm_g = np.array(gpu_scores_dump[mask_mode][f"{reg}/B-"])
            d_gpu = (paired_margin(sp_g, g_r0, f_r0) - paired_margin(sm_g, g_r0, f_r0)).reshape(8, 2).mean(1)
            sp_c = arch_scores[:, m_idx, arch_arms.index(f"{reg}/B+")]
            sm_c = arch_scores[:, m_idx, arch_arms.index(f"{reg}/B-")]
            d_cpu = (paired_margin(sp_c, g_r0, f_r0) - paired_margin(sm_c, g_r0, f_r0)).reshape(8, 2).mean(1)
            print(
                f"  Repro {mask_mode} {reg} B± diff: GPU={d_gpu.mean():+.4f} vs CPU={d_cpu.mean():+.4f} "
                f"(max world diff={np.max(np.abs(d_gpu - d_cpu)):.4f})",
                flush=True,
            )

    # Check condition-order invariance (re-run BASE after edits)
    base_M_after = engine.score_questions(cases, q_r0, "M_off")
    assert np.array_equal(base_M["scores"], base_M_after["scores"]), "Order invariance failed"

    # 4. Baseline BASE across all 4 cyclic orders + probes[1:3]
    base_all_orders = {}
    for mask_mode in ("M_off", "EIM_off"):
        base_all_orders[mask_mode] = {}
        for q_key in ("probe0_r0", "probe0_r1", "probe0_r2", "probe0_r3", "probe1", "probe2"):
            res = engine.score_questions(cases, questions[q_key]["q_ids"], mask_mode)
            base_all_orders[mask_mode][q_key] = res["scores"].tolist()

    # Save Stage A outputs
    write_csv(out_dir / "stage_a_reproduction.csv", repro_rows)
    write_json(out_dir / "stage_a_gpu_scores.json", gpu_scores_dump)
    write_json(out_dir / "stage_a_base_all_orders.json", base_all_orders)
    write_json(
        out_dir / "stage_a_baseline_attn.json",
        {"M_off": base_M["attn_layers"], "EIM_off": base_E["attn_layers"]},
    )

    elapsed = time.monotonic() - t0
    vram_mb = get_vram_peak_mb()
    summary = {
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": round(vram_mb, 1),
        "prefix_old_norm_max_abs": max_norm_abs,
        "prefix_old_norm_mean_rel": mean_norm_rel,
        "eim_off_base_pair_max_diff": eim_pair_max_diff,
        "max_blocked_attn_M_off": max_blocked_M,
        "max_blocked_attn_EIM_off": max_blocked_E,
        "fp32_vs_eager_max_diff": eager_checks,
        "checks_passed": True,
    }
    write_json(out_dir / "stage_a_summary.json", summary)
    print(f"Stage A done in {elapsed:.1f}s, peak VRAM {vram_mb:.0f} MiB", flush=True)
    return {"summary": summary, "base_all_orders": base_all_orders}


def run_stage_b(
    engine: Qwen7BEngine,
    cases: List[dict],
    questions: dict,
    meta: dict,
    B: np.ndarray,
    F_case: np.ndarray,
    S_case: np.ndarray,
    old_norm: np.ndarray,
    base_all_orders: dict,
    out_dir: Path,
) -> dict:
    """Stage B: Write-side diagnostics (layer windows, B/F/S/RANDOM, uniform beta sweep, write scopes)."""
    t0 = time.monotonic()
    reset_vram_peak()
    print("=== Stage B: Write-Side Diagnostics ===", flush=True)

    comp_map = {"B": B, "F": F_case, "S": S_case}
    windows = {"L11_18": (11, 19), "L15_22": (15, 23), "L11_24": (11, 25)}
    random_seeds = [1223, 2026, 3141]

    # 1. Pre-run relative update stats (archived tensors)
    prerun_rows = []
    for w_name, (lo, hi) in windows.items():
        for c_name, arr in comp_map.items():
            for scope in ("body", "item", "name"):
                for beta in (0.1, 0.5, 1.0, 2.0, 4.0):
                    st = relative_update_stats(
                        arr[lo:hi], old_norm[lo:hi], cases, meta["scope_masks"][scope], beta
                    )
                    prerun_rows.append({"window": w_name, "component": c_name, "scope": scope, **st})
    write_csv(out_dir / "stage_b_prerun_rel_stats.csv", prerun_rows)

    # 2. Build evaluation list
    # Primary sweep: L11_18 & L15_22 (plus L11_24 for beta=1,2), body scope, B/F/S, beta in [0.5, 1.0, 2.0, 4.0] + a010
    # Plus RANDOM (3 seeds) at L11_18 and L15_22 for beta in [1.0, 2.0, 4.0]
    # Plus scope sweep (item, name) at L15_22 for B, F, RANDOM at beta in [1.0, 2.0]
    specs = []
    for mask_mode in ("EIM_off", "M_off"):
        # Legacy a010 baseline for B and F on L11_18 and L15_22
        for w_name in ("L11_18", "L15_22"):
            for c_name in ("B", "F"):
                specs.append((mask_mode, w_name, c_name, "body", "a010", 0.1, 0.1, None))
        # Uniform beta sweep on L11_18 and L15_22
        for w_name in ("L11_18", "L15_22"):
            for c_name in ("B", "F", "S"):
                for beta in (0.5, 1.0, 2.0, 4.0):
                    specs.append((mask_mode, w_name, c_name, "body", f"b{beta:g}", beta, None, None))
            for seed in random_seeds:
                for beta in (1.0, 2.0, 4.0):
                    specs.append((mask_mode, w_name, "RANDOM_B", "body", f"b{beta:g}", beta, None, seed))
        # Wide window L11_24 for B, F at beta=1.0, 2.0
        for c_name in ("B", "F"):
            for beta in (1.0, 2.0):
                specs.append((mask_mode, "L11_24", c_name, "body", f"b{beta:g}", beta, None, None))
        # Write scope comparison (item, name) on L15_22 at beta=1.0, 2.0
        for scope in ("item", "name"):
            for c_name in ("B", "F"):
                for beta in (1.0, 2.0):
                    specs.append((mask_mode, "L15_22", c_name, scope, f"b{beta:g}", beta, None, None))
            for beta in (1.0, 2.0):
                specs.append((mask_mode, "L15_22", "RANDOM_B", scope, f"b{beta:g}", beta, None, 1223))

    q_order_keys = ["probe0_r0", "probe0_r1", "probe0_r2", "probe0_r3"]
    golds_4 = [questions[k]["gold"] for k in q_order_keys]
    foils_4 = [questions[k]["foil"] for k in q_order_keys]

    rows = []
    raw_records = {}
    symmetry_checks = []

    for idx_s, (mask_mode, w_name, c_name, scope, scale_tag, beta, cap, seed) in enumerate(specs):
        win = windows[w_name]
        s_masks = meta["scope_masks"][scope]
        if c_name == "RANDOM_B":
            d_plus = build_layer_deltas_random(B, cases, s_masks, win, beta, +1.0, seed)
            d_minus = build_layer_deltas_random(B, cases, s_masks, win, beta, -1.0, seed)
        else:
            arr = comp_map[c_name]
            d_plus = build_layer_deltas_uniform(arr, cases, s_masks, win, beta, +1.0, cap_ratio=cap, old_norm=old_norm)
            d_minus = build_layer_deltas_uniform(arr, cases, s_masks, win, beta, -1.0, cap_ratio=cap, old_norm=old_norm)

        scores_p, scores_m, scores_b = [], [], []
        bf16_st = None
        for r_idx, qk in enumerate(q_order_keys):
            rp = engine.score_questions(cases, questions[qk]["q_ids"], mask_mode, layer_deltas=d_plus, collect_bf16_stats=(r_idx == 0))
            rm = engine.score_questions(cases, questions[qk]["q_ids"], mask_mode, layer_deltas=d_minus)
            scores_p.append(rp["scores"])
            scores_m.append(rm["scores"])
            scores_b.append(np.array(base_all_orders[mask_mode][qk], dtype=np.float64))
            if r_idx == 0:
                bf16_st = rp["bf16_stats"]

        ev = evaluate_plus_minus_orders(scores_p, scores_m, scores_b, golds_4, foils_4)

        # Symmetry verification under EIM_off for F and S
        if mask_mode == "EIM_off" and c_name == "F" and scope == "body" and scale_tag == "b1":
            d_case = np.array(ev["d_case"])
            max_v_diff = float(np.max(np.abs(d_case[0::2] - d_case[1::2])))
            symmetry_checks.append({"check": f"EIM_off_F_{w_name}_v0_eq_v1", "max_diff": max_v_diff})
        if mask_mode == "EIM_off" and c_name == "S" and scope == "body" and scale_tag == "b1":
            max_world_abs = float(np.max(np.abs(ev["d_world"])))
            symmetry_checks.append({"check": f"EIM_off_S_{w_name}_world_zero", "max_abs": max_world_abs})

        # Side-effect probes[1:3] for key beta=1.0, 2.0 body conditions
        p1_acc_p = p2_acc_p = p1_acc_b = p2_acc_b = None
        if scope == "body" and scale_tag in ("b1", "b2") and c_name in ("B", "F"):
            p1_b = np.array(base_all_orders[mask_mode]["probe1"])
            p2_b = np.array(base_all_orders[mask_mode]["probe2"])
            p1_p = engine.score_questions(cases, questions["probe1"]["q_ids"], mask_mode, layer_deltas=d_plus)["scores"]
            p2_p = engine.score_questions(cases, questions["probe2"]["q_ids"], mask_mode, layer_deltas=d_plus)["scores"]
            p1_acc_b = accuracy_and_flips(p1_b, p1_b, questions["probe1"]["gold"])["correct"]
            p1_acc_p = accuracy_and_flips(p1_p, p1_b, questions["probe1"]["gold"])["correct"]
            p2_acc_b = accuracy_and_flips(p2_b, p2_b, questions["probe2"]["gold"])["correct"]
            p2_acc_p = accuracy_and_flips(p2_p, p2_b, questions["probe2"]["gold"])["correct"]

        ds = ev["d_summary"]
        key_id = f"{mask_mode}|{w_name}|{c_name}|{scope}|{scale_tag}" + (f"|s{seed}" if seed else "")
        row = {
            "id": key_id,
            "mask": mask_mode,
            "window": w_name,
            "component": c_name,
            "scope": scope,
            "scale": scale_tag,
            "beta": beta,
            "seed": seed if seed is not None else "",
            "d_mean": ds["mean"],
            "d_median": ds["median"],
            "d_loo_min": ds["loo_min"],
            "d_loo_max": ds["loo_max"],
            "pos_worlds": ds["pos_worlds"],
            "p_signflip": ds["p_signflip_2sided"],
            "plus_vs_base": ev["plus_vs_base_mean"],
            "minus_vs_base": ev["minus_vs_base_mean"],
            "salience_plus": ev["salience_plus_shift"],
            "salience_minus": ev["salience_minus_shift"],
            "acc_base": ev["acc_base"],
            "acc_plus": ev["acc_plus"],
            "acc_minus": ev["acc_minus"],
            "w2r_plus": ev["w2r_plus"],
            "r2w_plus": ev["r2w_plus"],
            "w2r_minus": ev["w2r_minus"],
            "r2w_minus": ev["r2w_minus"],
            "bf16_zero_rate": bf16_st["zero_rounding_rate"],
            "bf16_eff_ratio": bf16_st["eff_to_req_norm_ratio"],
            "p1_base": p1_acc_b if p1_acc_b is not None else "",
            "p1_plus": p1_acc_p if p1_acc_p is not None else "",
            "p2_base": p2_acc_b if p2_acc_b is not None else "",
            "p2_plus": p2_acc_p if p2_acc_p is not None else "",
        }
        for w in range(8):
            row[f"w{w}"] = ds[f"w{w}"]
        rows.append(row)
        raw_records[key_id] = {
            "d_world": ev["d_world"],
            "d_case": ev["d_case"],
            "scores_plus_r0": scores_p[0].tolist(),
            "scores_minus_r0": scores_m[0].tolist(),
        }

    write_csv(out_dir / "stage_b_results.csv", rows)
    write_json(out_dir / "stage_b_raw.json", raw_records)
    elapsed = time.monotonic() - t0
    vram_mb = get_vram_peak_mb()
    summary = {
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": round(vram_mb, 1),
        "n_conditions": len(rows),
        "symmetry_checks": symmetry_checks,
    }
    write_json(out_dir / "stage_b_summary.json", summary)
    print(f"Stage B done ({len(rows)} conditions) in {elapsed:.1f}s, peak VRAM {vram_mb:.0f} MiB", flush=True)
    print(f"  Symmetry checks: {symmetry_checks}", flush=True)
    return {"summary": summary, "rows": rows}


def run_stage_c(
    engine: Qwen7BEngine,
    cases: List[dict],
    questions: dict,
    meta: dict,
    B: np.ndarray,
    F_case: np.ndarray,
    old_norm: np.ndarray,
    out_dir: Path,
) -> dict:
    """
    Stage C: Retrieval-path symmetric attention bias (none / item / name / control_item / control_name).
    Tests query_mode='last' (primary, bias=log(4)) across all layers, plus query_mode='all' and window-only layers.
    """
    t0 = time.monotonic()
    reset_vram_peak()
    print("=== Stage C: Retrieval-Path Symmetric Attention Intervention ===", flush=True)

    q_order_keys = ["probe0_r0", "probe0_r1", "probe0_r2", "probe0_r3"]
    golds_4 = [questions[k]["gold"] for k in q_order_keys]
    foils_4 = [questions[k]["foil"] for k in q_order_keys]
    body_masks = meta["scope_masks"]["body"]
    bias_val = math.log(4.0)

    highlight_modes = ["none", "item", "name", "control_item", "control_name"]
    random_seeds = [1223, 2026, 3141]

    # Regime configurations:
    # Primary: EIM_off, L15_22, beta=1.0, query_mode='last', all layers
    # Secondary: EIM_off beta=2.0 (last, all layers); M_off beta=1.0 (last, all layers);
    #            EIM_off beta=1.0 query_mode='all' (all layers); EIM_off beta=1.0 query_mode='last' bias_layers=[15..22]
    regimes = [
        ("EIM_off", "L15_22", (15, 23), 1.0, "last", None, "primary_EIM_b1_last_allL"),
        ("EIM_off", "L15_22", (15, 23), 2.0, "last", None, "EIM_b2_last_allL"),
        ("M_off", "L15_22", (15, 23), 1.0, "last", None, "M_off_b1_last_allL"),
        ("EIM_off", "L15_22", (15, 23), 1.0, "all", None, "EIM_b1_allQ_allL"),
        ("EIM_off", "L15_22", (15, 23), 1.0, "last", list(range(15, 23)), "EIM_b1_last_winL"),
    ]

    result_rows = []
    contrast_rows = []
    attn_dump = {}
    side_effect_rows = []

    for mask_mode, w_name, win, beta, q_mode, bias_layers, reg_name in regimes:
        # 1. Matched BASE (V-unedited) for every highlight mode across 4 orders + probes[1:3]
        base_by_hl: Dict[str, List[np.ndarray]] = {}
        base_p1_by_hl: Dict[str, np.ndarray] = {}
        base_p2_by_hl: Dict[str, np.ndarray] = {}
        for hl in highlight_modes:
            hl_idx = meta["highlight_prefix_indices"][hl]
            b_val = 0.0 if hl == "none" else bias_val
            base_orders = []
            for r_idx, qk in enumerate(q_order_keys):
                collect_a = (r_idx == 0) and (reg_name in ("primary_EIM_b1_last_allL", "M_off_b1_last_allL", "EIM_b1_allQ_allL", "EIM_b1_last_winL"))
                res = engine.score_questions(
                    cases,
                    questions[qk]["q_ids"],
                    mask_mode,
                    attn_bias_indices=hl_idx,
                    attn_bias_value=b_val,
                    attn_bias_query_mode=q_mode,
                    attn_bias_layers=bias_layers,
                    collect_attn=collect_a,
                    category_prefix_indices=meta["category_prefix_indices"],
                )
                base_orders.append(res["scores"])
                if collect_a:
                    max_blk = max(x["blocked_max"] for x in res["attn_layers"])
                    assert max_blk == 0.0, f"Blocked attention nonzero in Stage C {reg_name} {hl}: {max_blk}"
                    attn_dump[f"{reg_name}|{hl}|BASE"] = res["attn_layers"]
            base_by_hl[hl] = base_orders

            # Probes[1:3] for primary & M_off regimes
            if reg_name in ("primary_EIM_b1_last_allL", "M_off_b1_last_allL"):
                base_p1_by_hl[hl] = engine.score_questions(
                    cases, questions["probe1"]["q_ids"], mask_mode,
                    attn_bias_indices=hl_idx, attn_bias_value=b_val,
                    attn_bias_query_mode=q_mode, attn_bias_layers=bias_layers,
                )["scores"]
                base_p2_by_hl[hl] = engine.score_questions(
                    cases, questions["probe2"]["q_ids"], mask_mode,
                    attn_bias_indices=hl_idx, attn_bias_value=b_val,
                    attn_bias_query_mode=q_mode, attn_bias_layers=bias_layers,
                )["scores"]

        # 2. Evaluate components B, F, and RANDOM (3 seeds for primary, 1 seed for secondary)
        comp_specs = [("B", None), ("F", None)]
        seeds_to_run = random_seeds if reg_name == "primary_EIM_b1_last_allL" else [1223]
        for sd in seeds_to_run:
            comp_specs.append((f"RANDOM_s{sd}", sd))

        for c_label, sd in comp_specs:
            if sd is None:
                arr = B if c_label == "B" else F_case
                d_plus = build_layer_deltas_uniform(arr, cases, body_masks, win, beta, +1.0)
                d_minus = build_layer_deltas_uniform(arr, cases, body_masks, win, beta, -1.0)
            else:
                d_plus = build_layer_deltas_random(B, cases, body_masks, win, beta, +1.0, sd)
                d_minus = build_layer_deltas_random(B, cases, body_masks, win, beta, -1.0, sd)

            d_world_by_hl: Dict[str, np.ndarray] = {}
            for hl in highlight_modes:
                hl_idx = meta["highlight_prefix_indices"][hl]
                b_val = 0.0 if hl == "none" else bias_val
                sp_list, sm_list = [], []
                for qk in q_order_keys:
                    rp = engine.score_questions(
                        cases, questions[qk]["q_ids"], mask_mode,
                        layer_deltas=d_plus,
                        attn_bias_indices=hl_idx, attn_bias_value=b_val,
                        attn_bias_query_mode=q_mode, attn_bias_layers=bias_layers,
                    )
                    rm = engine.score_questions(
                        cases, questions[qk]["q_ids"], mask_mode,
                        layer_deltas=d_minus,
                        attn_bias_indices=hl_idx, attn_bias_value=b_val,
                        attn_bias_query_mode=q_mode, attn_bias_layers=bias_layers,
                    )
                    sp_list.append(rp["scores"])
                    sm_list.append(rm["scores"])

                ev = evaluate_plus_minus_orders(sp_list, sm_list, base_by_hl[hl], golds_4, foils_4)
                ds = ev["d_summary"]
                d_world_by_hl[hl] = np.array(ev["d_world"], dtype=np.float64)

                # Side effects on probes[1:3]
                if reg_name in ("primary_EIM_b1_last_allL", "M_off_b1_last_allL") and c_label in ("B", "F"):
                    p1_p = engine.score_questions(
                        cases, questions["probe1"]["q_ids"], mask_mode,
                        layer_deltas=d_plus, attn_bias_indices=hl_idx, attn_bias_value=b_val,
                        attn_bias_query_mode=q_mode, attn_bias_layers=bias_layers,
                    )["scores"]
                    p2_p = engine.score_questions(
                        cases, questions["probe2"]["q_ids"], mask_mode,
                        layer_deltas=d_plus, attn_bias_indices=hl_idx, attn_bias_value=b_val,
                        attn_bias_query_mode=q_mode, attn_bias_layers=bias_layers,
                    )["scores"]
                    f1 = accuracy_and_flips(p1_p, base_p1_by_hl[hl], questions["probe1"]["gold"])
                    f2 = accuracy_and_flips(p2_p, base_p2_by_hl[hl], questions["probe2"]["gold"])
                    side_effect_rows.append({
                        "regime": reg_name,
                        "component": c_label,
                        "highlight": hl,
                        "p1_base": f1["base_correct"],
                        "p1_plus": f1["correct"],
                        "p1_changed": f1["changed"],
                        "p2_base": f2["base_correct"],
                        "p2_plus": f2["correct"],
                        "p2_changed": f2["changed"],
                    })

                row = {
                    "regime": reg_name,
                    "mask": mask_mode,
                    "window": w_name,
                    "beta": beta,
                    "query_mode": q_mode,
                    "bias_layers": "all" if bias_layers is None else "15-22",
                    "component": c_label,
                    "highlight": hl,
                    "d_mean": ds["mean"],
                    "d_median": ds["median"],
                    "d_loo_min": ds["loo_min"],
                    "d_loo_max": ds["loo_max"],
                    "pos_worlds": ds["pos_worlds"],
                    "p_signflip": ds["p_signflip_2sided"],
                    "plus_vs_base": ev["plus_vs_base_mean"],
                    "minus_vs_base": ev["minus_vs_base_mean"],
                    "salience_plus": ev["salience_plus_shift"],
                    "salience_minus": ev["salience_minus_shift"],
                    "acc_base": ev["acc_base"],
                    "acc_plus": ev["acc_plus"],
                    "acc_minus": ev["acc_minus"],
                    "w2r_plus": ev["w2r_plus"],
                    "r2w_plus": ev["r2w_plus"],
                }
                for w in range(8):
                    row[f"w{w}"] = ds[f"w{w}"]
                result_rows.append(row)

            # Main Stage C contrasts: d(hl) - d(none)
            d_none = d_world_by_hl["none"]
            for hl in ("item", "name", "control_item", "control_name"):
                delta_hl = d_world_by_hl[hl] - d_none
                cs = summarize_world_vector(delta_hl)
                crow = {
                    "regime": reg_name,
                    "component": c_label,
                    "contrast": f"{hl}_minus_none",
                    "mean": cs["mean"],
                    "median": cs["median"],
                    "loo_min": cs["loo_min"],
                    "loo_max": cs["loo_max"],
                    "pos_worlds": cs["pos_worlds"],
                    "p_signflip": cs["p_signflip_2sided"],
                }
                for w in range(8):
                    crow[f"w{w}"] = cs[f"w{w}"]
                contrast_rows.append(crow)

    write_csv(out_dir / "stage_c_results.csv", result_rows)
    write_csv(out_dir / "stage_c_contrasts.csv", contrast_rows)
    write_csv(out_dir / "stage_c_side_effects.csv", side_effect_rows)
    write_json(out_dir / "stage_c_attn_layers.json", attn_dump)

    # Compact attention summary CSV (mean across layers 15-22 and all layers 0-27)
    attn_csv_rows = []
    for key, layers_list in attn_dump.items():
        reg_name, hl, arm = key.split("|")
        for span_name, l_lo, l_hi in (("all_0_27", 0, 28), ("win_15_22", 15, 23), ("old_11_18", 11, 19)):
            sub = layers_list[l_lo:l_hi]
            row = {"regime": reg_name, "highlight": hl, "arm": arm, "layers": span_name}
            for cat in ("in_E_item", "in_E_name", "in_E_rest", "other_item", "other_name", "other_rest", "header_nl", "evidence_inst", "question_self"):
                row[f"tot_{cat}"] = float(np.mean([x["cats_total"][cat] for x in sub]))
                row[f"tok_{cat}"] = float(np.mean([x["cats_per_tok"][cat] for x in sub]))
            row["blocked_max"] = float(max(x["blocked_max"] for x in sub))
            attn_csv_rows.append(row)
    write_csv(out_dir / "stage_c_attn_summary.csv", attn_csv_rows)

    elapsed = time.monotonic() - t0
    vram_mb = get_vram_peak_mb()
    summary = {
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": round(vram_mb, 1),
        "n_result_rows": len(result_rows),
        "n_contrast_rows": len(contrast_rows),
    }
    write_json(out_dir / "stage_c_summary.json", summary)
    print(f"Stage C done ({len(result_rows)} rows) in {elapsed:.1f}s, peak VRAM {vram_mb:.0f} MiB", flush=True)
    return {"summary": summary, "contrasts": contrast_rows, "attn_summary": attn_csv_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=HANDOFF_ROOT / "runs" / "phase15_main")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()

    # 1. Verify model hashes against phase1_7b/p1_results/model.json
    print("Verifying local Qwen2.5-7B-Instruct SHA-256 hashes...", flush=True)
    ref_model_json = HANDOFF_ROOT / "phase1_7b" / "p1_results" / "model.json"
    hash_report = verify_model_hashes(args.model_dir, ref_model_json)
    write_json(out_dir / "model_verification.json", hash_report)
    assert hash_report["all_match"], f"Model hash mismatch! See {out_dir / 'model_verification.json'}"
    print(f"  All 8 model files match Phase 1 revision {hash_report['expected_revision']}", flush=True)

    # 2. Load archived data & components
    cases = load_archived_cases()
    archived_logits = load_archived_logits()
    token_map = load_token_map()
    meta = build_position_metadata(cases, token_map)
    components, old_norm = load_archived_components(layers=28)
    B, F_case, S_case = decompose_binding(components)

    # 3. Load 7B model to GPU
    t_load = time.monotonic()
    engine, tok = Qwen7BEngine.from_pretrained_dir(args.model_dir, device=args.device, attn_implementation="sdpa")
    load_sec = time.monotonic() - t_load
    print(f"Loaded Qwen2.5-7B-Instruct BF16 to {args.device} in {load_sec:.1f}s", flush=True)

    questions = build_cyclic_questions(tok, cases)

    # Record run config
    config = {
        "model": hash_report["model"],
        "revision": hash_report["expected_revision"],
        "model_dir": str(args.model_dir),
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "dtype": "bfloat16",
        "attention": "sdpa",
        "readout": "float32",
        "load_sec": round(load_sec, 2),
        "n_cases": len(cases),
        "n_worlds": len(cases) // 2,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write_json(out_dir / "config.json", config)

    # Run Stages A, B, C
    res_a = run_stage_a(engine, cases, questions, meta, components, old_norm, archived_logits, out_dir)
    res_b = run_stage_b(engine, cases, questions, meta, B, F_case, S_case, old_norm, res_a["base_all_orders"], out_dir)
    res_c = run_stage_c(engine, cases, questions, meta, B, F_case, old_norm, out_dir)

    total_sec = time.monotonic() - t_total
    write_json(
        out_dir / "run_summary.json",
        {
            "total_elapsed_sec": round(total_sec, 2),
            "stage_a": res_a["summary"],
            "stage_b": res_b["summary"],
            "stage_c": res_c["summary"],
        },
    )
    print(f"=== ALL STAGES COMPLETE in {total_sec:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
