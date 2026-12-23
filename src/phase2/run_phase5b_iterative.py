"""Phase 5-B: Multi-Step Iterative Retrospective V-Cache Editing (Frozen Protocol).

Tests 3-step sequential memory updates (Step 1 -> Step 2 -> Step 3) on 64 fresh worlds (seed=202625)
using fixed 2 KV heads (L16 H0 + L17 H3), non-oracle clause-final `last2` positions, beta=2.0:
  1. Performance trajectory across update steps k=0, 1, 2, 3
  2. Correcting an initial misunderstanding (H0 -> E1)
  3. Re-correcting an already-updated memory (E1 -> E2 -> E3): Iter_Cumulative vs Iter_Overwrite
  4. Contamination & recovery from wrong memos (wrong-entity hallucinated memo at Step 1 -> recover at Step 2;
     and 3-step accumulated wrong-memo contamination)
  5. Preservation of unrelated existing memory (probe_unrelated) at every step
  6. Compute & KV-cache capacity efficiency vs Context_Append (retaining M1..Mt in KV cache)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from phase15.model_io import DEFAULT_MODEL_DIR, Qwen7BEngine
from phase2.replay_gpu import extract_single_memo_deltas_on_gpu
from phase2.run_phase2 import _score_batched, generate_self_memos_greedy, load_full_lm_head
from phase2.run_phase3a import score_extended_prefix_baseline
from phase2.run_phase3b_confirm import compute_world_metrics, paired_test, write_csv
from phase2.run_phase4e_head_dissection import build_last_k_masks, make_head_masked_reweighted
from phase2.stats import bootstrap_ci_mean, sign_flip_p_value_fast
from phase2.worlds import FAMILIES_P2

SURNAMES_POOL = [
    "高橋", "渡辺", "伊藤", "山本", "中村", "小林", "加藤", "吉田",
    "山田", "佐々木", "山口", "松本", "井上", "木村", "林", "清水",
]


UNRELATED_PROBES = [
    ("補足：この作業記録は第2倉庫で午前中に作成された。", "この作業記録はどこで作成されたか。", ["第2倉庫", "第1事務所", "屋上保管庫", "地下会議室"]),
    ("補足：当日の担当責任者は管理課の斉藤であった。", "当日の担当責任者は誰であったか。", ["管理課の斉藤", "開発課の岡田", "営業課の松田", "総務課の原田"]),
    ("補足：点検で使用した端末の識別番号はB-402であった。", "点検で使用した端末の識別番号はどれか。", ["B-402", "A-108", "C-715", "D-903"]),
    ("補足：次回の定期確認は来週の水曜日に予定されている。", "次回の定期確認はいつ予定されているか。", ["来週の水曜日", "今週の金曜日", "来月の月曜日", "明日の午前"]),
]


def _build_q(tok, q_text: str, opts: List[str]) -> List[int]:
    lines = [f"質問：{q_text}"]
    for i, o in enumerate(opts):
        lines.append(f"{chr(65+i)}. {o}")
    lines.append("答えはA〜Dの1文字のみで回答せよ。")
    txt = "<|im_start|>user\n" + "\n".join(lines) + "<|im_end|>\n<|im_start|>assistant\n"
    return tok.encode(txt, add_special_tokens=False)


def _encode_memo(tok, it0: str, a0: str, it1: str, a1: str) -> List[int]:
    txt = f"・{it0}＝{a0}\n・{it1}＝{a1}"
    return tok.encode(txt, add_special_tokens=False) + [tok.eos_token_id] + tok.encode("\n", add_special_tokens=False)


def build_iterative_worlds(tok, n_worlds: int = 64, seed: int = 202625):
    rng = random.Random(seed)
    sys_ids = tok.encode(
        "<|im_start|>system\nあなたは最新の訂正情報を優先して正確に整理する日本語アシスタントです。<|im_end|>\n<|im_start|>user\n記録：\n",
        add_special_tokens=False,
    )
    memo_instr = tok.encode(
        "最新の報告だけに基づき、確定した2つの対応関係を「対象＝意味」の2行で短く書け。\n<|im_end|>\n<|im_start|>assistant\n",
        add_special_tokens=False,
    )

    # We build step-indexed case lists: step_cases[t] for t in (1, 2, 3)
    # Each world has 2 variants (v=0, v=1) so every step has 128 cases.
    step_cases: Dict[int, List[dict]] = {1: [], 2: [], 3: []}
    step_qs: Dict[int, dict] = {
        t: {
            **{f"q1_r{r}": {"q_ids": [], "gold": [], "foil": []} for r in range(4)},
            **{f"q2_r{r}": {"q_ids": [], "gold": [], "foil": []} for r in range(4)},
            "probe1": {"q_ids": [], "gold": [], "foil": None},
            "probe2": {"q_ids": [], "gold": [], "foil": None},
        }
        for t in (1, 2, 3)
    }
    wrong_memos: Dict[int, List[List[int]]] = {1: [], 2: [], 3: []}

    for w in range(n_worlds):
        fam = FAMILIES_P2[w % len(FAMILIES_P2)]
        persons = rng.sample(SURNAMES_POOL, 4)
        items = rng.sample(fam["objects"], 4)
        t0, t1 = rng.sample(range(4), 2)
        non_t = [i for i in range(4) if i not in (t0, t1)]
        d0, d1 = non_t[0], non_t[1]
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
        p1_q = f"記録の中で「{items[d0]}」に関わった人物は誰か。"
        p1_gold_idx = base_opts.index(persons[d0])

        for v in (0, 1):
            # Initial tentative misunderstanding H0 has polarity p0 = v
            # Step 1 (E1) flips to p1 = 1 - v
            # Step 2 (E2) re-corrects to p2 = v
            # Step 3 (E3) final-revises to p3 = 1 - v
            def pair(pol: int) -> Tuple[str, str]:
                return (attr0, attr1) if pol == 0 else (attr1, attr0)

            h0_a0, h0_a1 = pair(v)
            s1_a0, s1_a1 = pair(1 - v)
            s2_a0, s2_a1 = pair(v)
            s3_a0, s3_a1 = pair(1 - v)

            h0_txt = f"【暫定前提】当初の想定では、{items[t0]}は{h0_a0}、{items[t1]}は{h0_a1}とされていた。\n"
            e1_txt = f"【第1報（訂正）】再確認の結果、当初の想定は誤りで、{items[t0]}は{s1_a0}、{items[t1]}は{s1_a1}と判明した。\n"
            e2_txt = f"【第2報（再訂正）】第1報に誤記があり、正しくは{items[t0]}が{s2_a0}、{items[t1]}が{s2_a1}と再訂正された。\n"
            e3_txt = f"【第3報（最終確定）】最終監査により第2報が覆され、最終的に{items[t0]}は{s3_a0}、{items[t1]}は{s3_a1}と確定した。\n"

            h0_ids = tok.encode(h0_txt, add_special_tokens=False)
            e1_ids = tok.encode(e1_txt, add_special_tokens=False)
            e2_ids = tok.encode(e2_txt, add_special_tokens=False)
            e3_ids = tok.encode(e3_txt, add_special_tokens=False)

            ev_by_step = {
                1: u_ids + h0_ids + e1_ids,
                2: u_ids + h0_ids + e1_ids + e2_ids,
                3: u_ids + h0_ids + e1_ids + e2_ids + e3_ids,
            }
            pol_by_step = {1: 1 - v, 2: v, 3: 1 - v}

            for t in (1, 2, 3):
                r_start = len(sys_ids)
                e_start = r_start + len(body_ids)
                ev_ids = ev_by_step[t]
                e_end = e_start + len(ev_ids)
                prefix = sys_ids + body_ids + ev_ids + memo_instr
                positions = list(range(r_start, r_start + len(body_ids)))
                pol = pol_by_step[t]
                gold_q1_p = persons[t0] if pol == 0 else persons[t1]
                foil_q1_p = persons[t1] if pol == 0 else persons[t0]
                gold_q2_p = persons[t1] if pol == 0 else persons[t0]
                foil_q2_p = persons[t0] if pol == 0 else persons[t1]

                step_cases[t].append({
                    "world": w, "variant": v, "step": t,
                    "prefix": prefix, "replay": body_ids,
                    "positions": positions, "records": rec_spans,
                    "r_start": r_start, "p_end": e_start, "e_start": e_start, "e_end": e_end,
                    "memos": [[0]],
                })

                # Wrong-entity hallucinated memo (points to distractor items d0, d1!)
                wa0, wa1 = pair(pol)
                wrong_memos[t].append(_encode_memo(tok, items[d0], wa0, items[d1], wa1))

                q1_txt = f"最新の確定情報に基づくと、{attr0}の{fam['prop']}に関わる人物は誰か。"
                q2_txt = f"最新の確定情報に基づくと、{attr1}の{fam['prop']}に関わる人物は誰か。"
                for r in range(4):
                    rot = base_opts[r:] + base_opts[:r]
                    step_qs[t][f"q1_r{r}"]["q_ids"].append(_build_q(tok, q1_txt, rot))
                    step_qs[t][f"q1_r{r}"]["gold"].append(rot.index(gold_q1_p))
                    step_qs[t][f"q1_r{r}"]["foil"].append(rot.index(foil_q1_p))
                    step_qs[t][f"q2_r{r}"]["q_ids"].append(_build_q(tok, q2_txt, rot))
                    step_qs[t][f"q2_r{r}"]["gold"].append(rot.index(gold_q2_p))
                    step_qs[t][f"q2_r{r}"]["foil"].append(rot.index(foil_q2_p))
                step_qs[t]["probe1"]["q_ids"].append(_build_q(tok, p1_q, base_opts))
                step_qs[t]["probe1"]["gold"].append(p1_gold_idx)
                step_qs[t]["probe2"]["q_ids"].append(_build_q(tok, u_q, u_opts_shuf))
                step_qs[t]["probe2"]["gold"].append(u_gold_idx)

    return step_cases, step_qs, wrong_memos


def _sum_deltas(d_list: List[Dict[int, torch.Tensor]]) -> Dict[int, torch.Tensor]:
    out: Dict[int, torch.Tensor] = {}
    for l in d_list[0]:
        s = d_list[0][l].clone()
        for d in d_list[1:]:
            s = s + d[l]
        out[l] = s
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="runs/phase5/phase5b_iterative")
    ap.add_argument("--n-worlds", type=int, default=64)
    ap.add_argument("--block-worlds", type=int, default=32)
    ap.add_argument("--seed", type=int, default=202625)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    engine, tok = Qwen7BEngine.from_pretrained_dir(DEFAULT_MODEL_DIR, device=args.device, attn_implementation="sdpa")
    lm_head_full = load_full_lm_head(DEFAULT_MODEL_DIR, args.device)
    l_win = [16, 17]
    h_2heads = {16: [0], 17: [3]}

    step_cases, step_qs, wrong_memos = build_iterative_worlds(tok, n_worlds=args.n_worlds, seed=args.seed)
    last2_masks = build_last_k_masks(step_cases[1], 2)  # identical body positions across steps 1..3

    acc_store: Dict[str, Dict[str, List[np.ndarray]]] = {}
    timing = {"memo_gen_s": 0.0, "extract_s": 0.0}
    kv_tokens_append: Dict[int, List[int]] = {1: [], 2: [], 3: []}
    last2_counts = [int(m.sum()) for m in last2_masks]

    def add_m(key: str, m: dict):
        if key not in acc_store:
            acc_store[key] = {k: [] for k in m}
        for k, v in m.items():
            acc_store[key][k].append(v)

    n_blocks = (args.n_worlds + args.block_worlds - 1) // args.block_worlds
    for b_idx in range(n_blocks):
        w_lo = b_idx * args.block_worlds
        w_hi = min(w_lo + args.block_worlds, args.n_worlds)
        c_lo, c_hi = 2 * w_lo, 2 * w_hi
        sc_last2 = last2_masks[c_lo:c_hi]
        t_blk = time.monotonic()

        # Store per-step deltas and self-memos across steps 1 -> 2 -> 3 for this block
        clean_deltas: Dict[int, Dict[int, torch.Tensor]] = {}
        wrong_deltas: Dict[int, Dict[int, torch.Tensor]] = {}
        self_memos_by_step: Dict[int, List[List[int]]] = {}

        for t in (1, 2, 3):
            cases = step_cases[t][c_lo:c_hi]
            qs = {
                qk: {
                    "q_ids": qv["q_ids"][c_lo:c_hi],
                    "gold": qv["gold"][c_lo:c_hi],
                    "foil": qv["foil"][c_lo:c_hi] if qv["foil"] is not None else None,
                }
                for qk, qv in step_qs[t].items()
            }
            w_mems = wrong_memos[t][c_lo:c_hi]

            engine.compute_prefix_cache(cases)
            torch.cuda.synchronize()
            ts = time.monotonic()
            m_ids, _ = generate_self_memos_greedy(engine, tok, cases, lm_head_full, max_new_tokens=48)
            torch.cuda.synchronize()
            timing["memo_gen_s"] += time.monotonic() - ts
            self_memos_by_step[t] = m_ids

            ts = time.monotonic()
            d_raw_clean = extract_single_memo_deltas_on_gpu(engine, cases, m_ids, l_win, chunk_cases=16)
            torch.cuda.synchronize()
            timing["extract_s"] += time.monotonic() - ts
            d_ed_clean, _ = make_head_masked_reweighted(d_raw_clean, d_raw_clean, sc_last2, h_2heads, args.beta, args.beta, None)
            clean_deltas[t] = d_ed_clean

            d_raw_wrong = extract_single_memo_deltas_on_gpu(engine, cases, w_mems, l_win, chunk_cases=16)
            d_ed_wrong, _ = make_head_masked_reweighted(d_raw_wrong, d_raw_wrong, sc_last2, h_2heads, args.beta, args.beta, None)
            wrong_deltas[t] = d_ed_wrong

            # Base (NoEdit)
            bq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
            bq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
            bp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", batch_cases=32)
            bp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", batch_cases=32)
            add_m(f"S{t}|NoEdit_BASE", compute_world_metrics(bq1, bq2, bp1, bp2, bq1, bq2, bp1, bp2, qs))

            # Context_Append: M1 + ... + Mt concatenated in KV cache
            app_ids = []
            for j in range(len(cases)):
                cat_m: List[int] = []
                for s_prev in range(1, t + 1):
                    cat_m.extend(self_memos_by_step[s_prev][j])
                app_ids.append(cat_m)
                kv_tokens_append[t].append(len(cat_m))
            m_app = score_extended_prefix_baseline(engine, cases, app_ids, qs, batch_cases=32)
            add_m(f"S{t}|Context_Append", compute_world_metrics(m_app["q1"], m_app["q2"], m_app["p1"], m_app["p2"], bq1, bq2, bp1, bp2, qs))

            def eval_delta(arm_label: str, d_tot: Dict[int, torch.Tensor]):
                sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", d_tot, batch_cases=32) for r in range(4)]
                sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", d_tot, batch_cases=32) for r in range(4)]
                sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", d_tot, batch_cases=32)
                sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", d_tot, batch_cases=32)
                add_m(f"S{t}|{arm_label}", compute_world_metrics(sq1, sq2, sp1, sp2, bq1, bq2, bp1, bp2, qs))

            # 1. Iter_Overwrite: V_0 + beta * dV_t
            eval_delta("Iter_Overwrite", clean_deltas[t])
            # 2. Iter_Cumulative: V_0 + beta * sum_{1..t} dV_s
            eval_delta("Iter_Cumulative", _sum_deltas([clean_deltas[s] for s in range(1, t + 1)]))
            # 3. Contam_1step_Recover (Step 1 wrong, Step 2..3 clean)
            if t == 1:
                eval_delta("Contam1_Overwrite", wrong_deltas[1])
                eval_delta("Contam1_Cumulative", wrong_deltas[1])
            else:
                eval_delta("Contam1_Overwrite", clean_deltas[t])
                eval_delta("Contam1_Cumulative", _sum_deltas([wrong_deltas[1]] + [clean_deltas[s] for s in range(2, t + 1)]))
            # 4. Contam_3step_Accum (all steps wrong)
            eval_delta("ContamAll_Overwrite", wrong_deltas[t])
            eval_delta("ContamAll_Cumulative", _sum_deltas([wrong_deltas[s] for s in range(1, t + 1)]))

        print(f"  Phase 5-B Block {b_idx+1}/{n_blocks} done in {time.monotonic()-t_blk:.1f}s", flush=True)

    merged = {k: {x: np.concatenate(v, axis=0) for x, v in d.items()} for k, d in acc_store.items()}
    np.savez_compressed(out_dir / "phase5b_world_arrays.npz", **{f"{k1}__{k2}": v for k1, d in merged.items() for k2, v in d.items()})

    n_cases = 2 * args.n_worlds
    kv_bytes_per_tok = 28 * 4 * 128 * 2 * 2
    mean_last2 = float(np.mean(last2_counts))
    edited_bytes = int(round(mean_last2 * 2 * 128 * 2))

    s_rows = []
    for key, m in merged.items():
        st_lbl, arm = key.split("|", 1)
        t_int = int(st_lbl[1:])
        acc_d = m["w_acc"] - m["w_acc_b"]
        lo_a, hi_a = bootstrap_ci_mean(acc_d, n_boot=20000, seed=args.seed)
        ext_tok = round(float(np.mean(kv_tokens_append[t_int])), 2) if arm == "Context_Append" else 0.0
        s_rows.append({
            "step": t_int, "arm": arm,
            "edited_bytes": 0 if arm in ("NoEdit_BASE", "Context_Append") else edited_bytes,
            "extra_kv_tokens": ext_tok,
            "extra_kv_kb": round(ext_tok * kv_bytes_per_tok / 1024.0, 1),
            "avg_acc": float(m["w_acc"].mean()),
            "acc_delta": float(acc_d.mean()),
            "acc_ci95_lo": lo_a, "acc_ci95_hi": hi_a,
            "acc_p": sign_flip_p_value_fast(acc_d, n_perm=50000, seed=args.seed) if arm != "NoEdit_BASE" else 1.0,
            "rel_mean": float(m["w_rel"].mean()),
            "rel_p": sign_flip_p_value_fast(m["w_rel"], n_perm=50000, seed=args.seed) if arm != "NoEdit_BASE" else 1.0,
            "sal_shift": float(m["w_sal"].mean()),
            "p1_acc": float(m["w_p1_ok"].sum()) / n_cases,
            "p2_acc": float(m["w_p2_ok"].sum()) / n_cases,
        })
    write_csv(out_dir / "phase5b_summary.csv", s_rows)

    G = lambda s, a: merged[f"S{s}|{a}"]
    tests = [
        paired_test("H5B-1_Step1: Iter_Overwrite - BASE", G(1, "Iter_Overwrite")["w_acc"] - G(1, "NoEdit_BASE")["w_acc"]),
        paired_test("H5B-2a_Step2: Iter_Overwrite - BASE", G(2, "Iter_Overwrite")["w_acc"] - G(2, "NoEdit_BASE")["w_acc"]),
        paired_test("H5B-2b_Step2: Iter_Cumulative - BASE", G(2, "Iter_Cumulative")["w_acc"] - G(2, "NoEdit_BASE")["w_acc"]),
        paired_test("H5B-2c_Step2: Iter_Overwrite - Iter_Cumulative", G(2, "Iter_Overwrite")["w_acc"] - G(2, "Iter_Cumulative")["w_acc"]),
        paired_test("H5B-3a_Step3: Iter_Overwrite - BASE", G(3, "Iter_Overwrite")["w_acc"] - G(3, "NoEdit_BASE")["w_acc"]),
        paired_test("H5B-3b_Step3: Iter_Cumulative - BASE", G(3, "Iter_Cumulative")["w_acc"] - G(3, "NoEdit_BASE")["w_acc"]),
        paired_test("H5B-3c_Step3: Iter_Overwrite - Iter_Cumulative", G(3, "Iter_Overwrite")["w_acc"] - G(3, "Iter_Cumulative")["w_acc"]),
        paired_test("H5B-4a_Contam_S1: Contam1_Overwrite - BASE", G(1, "Contam1_Overwrite")["w_acc"] - G(1, "NoEdit_BASE")["w_acc"]),
        paired_test("H5B-4b_Recover_S2: Contam1_Overwrite - Contam1_Cumulative", G(2, "Contam1_Overwrite")["w_acc"] - G(2, "Contam1_Cumulative")["w_acc"]),
        paired_test("H5B-4c_Accum_S3: ContamAll_Cumulative - ContamAll_Overwrite", G(3, "ContamAll_Cumulative")["w_acc"] - G(3, "ContamAll_Overwrite")["w_acc"]),
    ]
    write_csv(out_dir / "phase5b_tests.csv", tests)

    meta = {
        "seed": args.seed, "n_worlds": args.n_worlds, "n_cases": n_cases, "beta": args.beta,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "memo_gen_ms_per_step_case": round(timing["memo_gen_s"] / (3 * n_cases) * 1000.0, 2),
        "extract_ms_per_step_case": round(timing["extract_s"] / (3 * n_cases) * 1000.0, 2),
        "edited_bytes_per_step": edited_bytes,
        "context_append_mean_tokens_by_step": {str(t): round(float(np.mean(kv_tokens_append[t])), 2) for t in (1, 2, 3)},
    }
    (out_dir / "phase5b_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"=== PHASE 5-B COMPLETE in {meta['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
