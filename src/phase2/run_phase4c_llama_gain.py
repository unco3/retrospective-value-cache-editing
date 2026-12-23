"""Phase 4-C: Effective readout transfer ratio (||W_O sum A_qi dV_i|| / ||dV||), 4-layer sensitivity map (Qwen vs Llama), and Llama-3.1-8B English gain calibration."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from transformers.models.qwen2.modeling_qwen2 import repeat_kv

from phase15.data_utils import HANDOFF_ROOT
from phase15.model_io import (
    DEFAULT_MODEL_DIR,
    LayerKV,
    Qwen7BEngine,
    build_attention_mask,
    compute_layer_attention_fp32,
)
from phase15.run_all import get_vram_peak_mb, reset_vram_peak, write_csv, write_json
from phase2.llama_engine import DEFAULT_LLAMA_DIR, Llama8BEngine
from phase2.replay_gpu import (
    extract_single_memo_deltas_on_gpu,
    fit_dev_lowrank_basis,
    generate_self_memos_greedy,
    project_out_basis,
)
from phase2.run_phase2 import _score_batched, load_full_lm_head
from phase2.run_phase3a import make_reweighted_deltas
from phase2.run_phase3b_confirm import compute_world_metrics, paired_test
from phase2.run_phase4b_llama_en import fit_llama_en_dev_svd, generate_en_llama_worlds
from phase2.stats import bootstrap_ci_mean, sign_flip_p_value_fast
from phase2.worlds import generate_phase2_worlds


@torch.inference_mode()
def measure_layerwise_readout(
    engine: Qwen7BEngine,
    cases: List[dict],
    q_ids_list: List[List[int]],
    d_raw: Dict[int, np.ndarray],
    scope_masks: List[np.ndarray],
    mask_mode: str = "M_off",
) -> List[dict]:
    """
    For every layer l, compute exact direct readout effect at q_last:
      dh_q = W_O ( sum_{i in edited} A_{q_last, i} * dV_i )
    and compare ||dh_q|| against written ||dV|| and attention mass on edited positions.
    """
    dev = engine.device
    n = len(cases)
    q_lens = [len(q) for q in q_ids_list]
    qi = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(q, device=dev, dtype=torch.long) for q in q_ids_list], batch_first=True
    )
    xq = engine.embed_weight[qi]
    offsets = engine.prefix_lens + engine.memo_lens
    visible = engine.prefix_lens if mask_mode == "M_off" else engine.p_ends

    rows = []
    for l, layer in enumerate(engine.layers):
        k_orig, v_orig = engine.prefix_cache[l]
        mask_4d, _ = build_attention_mask(
            batch=n, q_len=qi.size(1), device=dev, dtype=xq.dtype,
            past_len=k_orig.size(2), visible=visible, q_lens=q_lens,
        )
        attn_w = compute_layer_attention_fp32(layer, xq, engine.rope, offsets, k_orig, mask_4d)
        # attn_w: [n, num_heads, q_len, past_len + q_len]
        attn_mod = layer.self_attn
        n_groups = attn_mod.num_key_value_groups
        w_o = attn_mod.o_proj.weight.float()  # [hidden, hidden]

        w_norms, r_norms, masses, h_norms = [], [], [], []
        d_l = d_raw[l]  # [n, max_N, n_kv_heads, head_dim]
        for j, c in enumerate(cases):
            ql = q_lens[j]
            m = scope_masks[j]
            sel_local = np.where(m)[0]
            sel_prefix = [c["positions"][i] for i in sel_local]

            # A_last: [num_heads, n_sel]
            a_sel = attn_w[j, :, ql - 1, sel_prefix]  # FP32
            masses.append(float(a_sel.mean(dim=0).sum().item()))

            # dV_sel: [n_sel, n_kv_heads, head_dim] -> [1, n_kv_heads, n_sel, head_dim]
            dv_t = torch.from_numpy(d_l[j, sel_local]).to(dev, dtype=torch.float32)
            w_norms.append(float(dv_t.norm().item()))
            dv_kv = dv_t.permute(1, 0, 2).unsqueeze(0)  # [1, n_kv, n_sel, D]
            dv_rep = repeat_kv(dv_kv, n_groups).squeeze(0)  # [num_heads, n_sel, D]

            # weighted sum over edited tokens: [num_heads, D]
            ctx = torch.einsum("hs,hsd->hd", a_sel, dv_rep).reshape(-1)  # [hidden]
            dh = torch.matmul(w_o, ctx)  # [hidden]
            r_norms.append(float(dh.norm().item()))
            h_norms.append(float(xq[j, ql - 1].float().norm().item()))

        # Advance xq normally (unperturbed trajectory)
        cache = LayerKV((k_orig, v_orig))
        pos = offsets[:, None] + torch.arange(qi.size(1), device=dev)
        xq = layer(xq, position_embeddings=engine.rope(xq, pos), attention_mask=mask_4d, past_key_values=cache)

        wn = float(np.mean(w_norms))
        rn = float(np.mean(r_norms))
        hn = float(np.mean(h_norms))
        rows.append({
            "layer": l,
            "depth_frac": round((l + 0.5) / len(engine.layers), 3),
            "written_dv_norm": wn,
            "readout_dh_norm": rn,
            "hidden_h_norm": hn,
            "transfer_ratio_dh_over_dv": rn / max(wn, 1e-12),
            "rel_dh_over_h": rn / max(hn, 1e-12),
            "attn_mass_edited": float(np.mean(masses)),
        })
    return rows


def run_readout_and_layer_map_model(
    model_tag: str,
    engine: Qwen7BEngine,
    tok,
    lm_head_full: torch.Tensor,
    cases: List[dict],
    scope_masks: List[np.ndarray],
    qs: dict,
    beta_probe: float,
    out_dir: Path,
) -> Tuple[List[dict], List[dict]]:
    n_layers = len(engine.layers)
    all_layers = list(range(n_layers))
    engine.compute_prefix_cache(cases)
    self_ids, _ = generate_self_memos_greedy(engine, tok, cases, lm_head_full, max_new_tokens=48)
    d_raw = extract_single_memo_deltas_on_gpu(engine, cases, self_ids, all_layers, chunk_cases=16)

    # 1. Exact layerwise readout transfer ratio
    readout_rows = measure_layerwise_readout(engine, cases, qs["q1_r0"]["q_ids"], d_raw, scope_masks, mask_mode="M_off")
    for r in readout_rows:
        r["model"] = model_tag

    # 2. 4-layer block sensitivity map (M_off SAL, REL, ACC)
    bq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
    bq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
    bp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", batch_cases=32)
    bp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", batch_cases=32)

    block_rows = []
    for lo in range(0, n_layers, 4):
        hi = min(lo + 4, n_layers)
        # Raw edit in [lo, hi) at beta_probe
        d_ed, l2 = make_reweighted_deltas(d_raw, d_raw, scope_masks, (lo, hi), beta_probe, beta_probe)
        sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
        sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
        sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", d_ed, batch_cases=32)
        sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", d_ed, batch_cases=32)
        m = compute_world_metrics(sq1, sq2, sp1, sp2, bq1, bq2, bp1, bp2, qs)
        block_rows.append({
            "model": model_tag,
            "layers": f"L{lo:02d}_{hi-1:02d}",
            "beta": beta_probe,
            "l2_norm": round(l2, 1),
            "sal_shift": float(m["w_sal"].mean()),
            "rel_mean": float(m["w_rel"].mean()),
            "acc_delta": float((m["w_acc"] - m["w_acc_b"]).mean()),
            "p1_acc": float(m["w_p1_ok"].sum()) / len(cases),
            "p2_acc": float(m["w_p2_ok"].sum()) / len(cases),
        })
    return readout_rows, block_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HANDOFF_ROOT / "runs" / "phase4c_llama_gain")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()
    reset_vram_peak()

    all_readout, all_blocks = [], []

    # ================= PART 1A: Qwen2.5-7B Readout & 4-Layer Map (16 worlds) =================
    print("=== Part 1A: Qwen2.5-7B Readout Transfer & 4-Layer Sensitivity Map (16w) ===", flush=True)
    q_eng, q_tok = Qwen7BEngine.from_pretrained_dir(DEFAULT_MODEL_DIR, device=args.device, attn_implementation="sdpa")
    q_lm = load_full_lm_head(DEFAULT_MODEL_DIR, args.device)
    q_cases, q_scopes, q_qs = generate_phase2_worlds(q_tok, n_worlds=16, seed=202609, word_order="A")
    rr, br = run_readout_and_layer_map_model("Qwen2.5-7B_JP", q_eng, q_tok, q_lm, q_cases, q_scopes["item_tail"], q_qs, 1.3622, out_dir)
    all_readout.extend(rr); all_blocks.extend(br)
    del q_eng, q_lm
    torch.cuda.empty_cache()

    # ================= PART 1B: Llama-3.1-8B Readout & 4-Layer Map (16 worlds EN) =================
    print("=== Part 1B: Llama-3.1-8B Readout Transfer & 4-Layer Sensitivity Map (16w EN) ===", flush=True)
    l_eng, l_tok = Llama8BEngine.from_pretrained_dir(DEFAULT_LLAMA_DIR, device=args.device, attn_implementation="sdpa")
    l_lm = load_full_lm_head(DEFAULT_LLAMA_DIR, args.device)
    l_cases16, l_scopes16, l_qs16 = generate_en_llama_worlds(l_tok, n_worlds=16, seed=202609, word_order="A")
    rr, br = run_readout_and_layer_map_model("Llama-3.1-8B_EN", l_eng, l_tok, l_lm, l_cases16, l_scopes16["after_name"], l_qs16, 2.0, out_dir)
    all_readout.extend(rr); all_blocks.extend(br)

    write_csv(out_dir / "layerwise_readout_transfer.csv", all_readout)
    write_csv(out_dir / "layerblock_sensitivity_map.csv", all_blocks)

    # ================= PART 2: Llama-3.1-8B English Gain Calibration (50 worlds = 800 evals/arm) =================
    print("=== Part 2: Llama-3.1-8B English Gain Calibration (50w, beta up to 12, L13..20 & L10..25) ===", flush=True)
    n_worlds = 50
    all_layers_cal = list(range(10, 26))  # covers both L13..20 and L10..25
    basis_r16 = fit_llama_en_dev_svd(l_eng, l_tok, all_layers_cal, rank=16)

    cases50, scopes50, qs50 = generate_en_llama_worlds(l_tok, n_worlds=n_worlds, seed=202609, word_order="A")
    acc_store: Dict[str, Dict[str, List[np.ndarray]]] = {}

    def add_m(k: str, m: dict):
        if k not in acc_store:
            acc_store[k] = {x: [] for x in m}
        for x, v in m.items():
            acc_store[k][x].append(v)

    cal_specs = [
        # Narrow L13..20 sweep (beta = 1.36, 4, 8, 12)
        ("L13_20", (13, 21), "raw_b1.36", 1.3622, 1.3622),
        ("L13_20", (13, 21), "raw_b4", 4.0, 4.0),
        ("L13_20", (13, 21), "raw_b8", 8.0, 8.0),
        ("L13_20", (13, 21), "raw_b12", 12.0, 12.0),
        ("L13_20", (13, 21), "par_b4", 4.0, 0.0),
        ("L13_20", (13, 21), "par_b8", 8.0, 0.0),
        ("L13_20", (13, 21), "svd_b4", 0.0, 4.0),
        ("L13_20", (13, 21), "svd_b8", 0.0, 8.0),
        ("L13_20", (13, 21), "rw_4_8", 4.0, 8.0),
        ("L13_20", (13, 21), "rw_8_12", 8.0, 12.0),
        # Wide L10..25 sweep (beta = 1.36, 4, 8)
        ("L10_25", (10, 26), "raw_b1.36", 1.3622, 1.3622),
        ("L10_25", (10, 26), "raw_b4", 4.0, 4.0),
        ("L10_25", (10, 26), "raw_b8", 8.0, 8.0),
        ("L10_25", (10, 26), "par_b4", 4.0, 0.0),
        ("L10_25", (10, 26), "svd_b4", 0.0, 4.0),
        ("L10_25", (10, 26), "rw_4_8", 4.0, 8.0),
    ]

    for b_idx in range(2):
        c_lo, c_hi = b_idx * 50, (b_idx + 1) * 50
        sub_c = cases50[c_lo:c_hi]
        sc = scopes50["after_name"][c_lo:c_hi]
        qs = {qk: {"q_ids": qv["q_ids"][c_lo:c_hi], "gold": qv["gold"][c_lo:c_hi], "foil": qv["foil"][c_lo:c_hi] if qv["foil"] is not None else None} for qk, qv in qs50.items()}

        l_eng.compute_prefix_cache(sub_c)
        self_ids, _ = generate_self_memos_greedy(l_eng, l_tok, sub_c, l_lm, max_new_tokens=48)
        ora_ids = [c["memos_orig"][0] for c in sub_c]
        d_self_raw = extract_single_memo_deltas_on_gpu(l_eng, sub_c, self_ids, all_layers_cal, chunk_cases=16)
        d_self_perp = project_out_basis(d_self_raw, basis_r16)
        d_ora_raw = extract_single_memo_deltas_on_gpu(l_eng, sub_c, ora_ids, all_layers_cal, chunk_cases=16)
        d_ora_perp = project_out_basis(d_ora_raw, basis_r16)

        bq1 = [_score_batched(l_eng, sub_c, qs[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=25) for r in range(4)]
        bq2 = [_score_batched(l_eng, sub_c, qs[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=25) for r in range(4)]
        bp1 = _score_batched(l_eng, sub_c, qs["probe1"]["q_ids"], "M_off", batch_cases=25)
        bp2 = _score_batched(l_eng, sub_c, qs["probe2"]["q_ids"], "M_off", batch_cases=25)
        add_m("BASE", compute_world_metrics(bq1, bq2, bp1, bp2, bq1, bq2, bp1, bp2, qs))

        for src, dr, dp in (("self", d_self_raw, d_self_perp), ("ora", d_ora_raw, d_ora_perp)):
            for w_name, win_t, lbl, a, b in cal_specs:
                d_ed, _ = make_reweighted_deltas(dr, dp, sc, win_t, a, b)
                sq1 = [_score_batched(l_eng, sub_c, qs[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=25) for r in range(4)]
                sq2 = [_score_batched(l_eng, sub_c, qs[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=25) for r in range(4)]
                sp1 = _score_batched(l_eng, sub_c, qs["probe1"]["q_ids"], "M_off", d_ed, batch_cases=25)
                sp2 = _score_batched(l_eng, sub_c, qs["probe2"]["q_ids"], "M_off", d_ed, batch_cases=25)
                add_m(f"{src}|{w_name}|{lbl}", compute_world_metrics(sq1, sq2, sp1, sp2, bq1, bq2, bp1, bp2, qs))

    merged = {k: {x: np.concatenate(v, axis=0) for x, v in d.items()} for k, d in acc_store.items()}
    cal_rows = []
    for key, m in merged.items():
        if key == "BASE":
            cal_rows.append({
                "source": "BASE", "window": "none", "arm": "BASE",
                "avg_acc": float(m["w_acc"].mean()), "acc_delta": 0.0, "acc_p": 1.0,
                "sal_shift": 0.0, "rel_mean": 0.0, "rel_p": 1.0,
                "net_dist": 0, "net_foil": 0,
                "p1_acc": float(m["w_p1_ok"].sum()) / (2 * n_worlds),
                "p2_acc": float(m["w_p2_ok"].sum()) / (2 * n_worlds),
            })
            continue
        src, w_name, lbl = key.split("|")
        acc_d = m["w_acc"] - m["w_acc_b"]
        cal_rows.append({
            "source": src, "window": w_name, "arm": lbl,
            "avg_acc": float(m["w_acc"].mean()),
            "acc_delta": float(acc_d.mean()),
            "acc_p": sign_flip_p_value_fast(acc_d, n_perm=50000, seed=202609),
            "sal_shift": float(m["w_sal"].mean()),
            "rel_mean": float(m["w_rel"].mean()),
            "rel_p": sign_flip_p_value_fast(m["w_rel"], n_perm=50000, seed=202609),
            "net_dist": int(m["w_net_dist"].sum()),
            "net_foil": int(m["w_net_foil"].sum()),
            "p1_acc": float(m["w_p1_ok"].sum()) / (2 * n_worlds),
            "p2_acc": float(m["w_p2_ok"].sum()) / (2 * n_worlds),
        })
    write_csv(out_dir / "llama_en_gain_calibration.csv", cal_rows)
    elapsed = time.monotonic() - t_total
    write_json(out_dir / "run_summary.json", {"elapsed_sec": round(elapsed, 2), "peak_vram_mb": round(get_vram_peak_mb(), 1)})
    print(f"=== PHASE 4-C COMPLETE in {elapsed:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
