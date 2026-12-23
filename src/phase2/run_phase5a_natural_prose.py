"""Phase 5-A: Natural Prose Generalization (Pre-registered Frozen Protocol).

Evaluates fixed 2-head retrospective V-cache editing (L16 H0 + L17 H3, NO head re-search)
on 64 fresh natural-prose worlds across 4 categories (16 worlds x 2 variants each = 128 cases):
  - Cat1_Mystery: delayed forensic/witness clue
  - Cat2_Meeting: next-day meeting minutes correction
  - Cat3_Foreshadow: narrative foreshadowing resolution
  - Cat4_Coref: late coreference / anaphora resolution

Non-oracle edit positions (zero gold-label knowledge):
  - prose_all: all tokens of the early prose passage
  - prose_sent_last2: last 2 tokens of every sentence ending in '。' in the early prose passage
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
from phase2.run_phase4e_head_dissection import make_head_masked_reweighted
from phase2.stats import bootstrap_ci_mean, sign_flip_p_value_fast


SURNAMES = [
    "高橋", "渡辺", "伊藤", "山本", "中村", "小林", "加藤", "吉田",
    "山田", "佐々木", "山口", "松本", "井上", "木村", "林", "清水",
]

UNRELATED_FACTS = [
    ("当日の会場は3階の東会議室であった。", "当日の会場はどこであったか。", ["3階の東会議室", "1階の中央ロビー", "5階の北応接室", "地下の資料室"]),
    ("記録が作成されたのは火曜日の午後であった。", "記録が作成されたのはいつか。", ["火曜日の午後", "月曜日の早朝", "木曜日の深夜", "土曜日の正午"]),
    ("その日の外は朝から冷たい雨が降っていた。", "その日の天気はどうであったか。", ["冷たい雨が降っていた", "快晴で風が強かった", "深い霧に包まれていた", "大雪が積もっていた"]),
    ("全体の進行役は総務部の森田が務めた。", "全体の進行役を務めたのは誰か。", ["総務部の森田", "経理部の原田", "広報部の藤井", "営業部の岡本"]),
]

CAT_SPECS = [
    {
        "category": "Cat1_Mystery",
        "settings": [
            "旧館の書斎で発生した盗難事件の聞き取りによると、当夜4名が別々の時間帯に室内へ出入りしていた。",
            "美術館の収蔵庫で起きた異常アラームの調査報告では、閉館前に4名の関係者が現場付近にいたことが確認されている。",
            "老舗旅館の別館で起きた鍵の紛失騒動について、宿泊客4名の当夜の行動が次のように整理された。",
            "夜間研究棟の立ち入り記録によると、停電の直前に4名の研究員がそれぞれの備品に触れていた。",
        ],
        "items": ["真鍮の鍵", "青い手帳", "銀の懐中電灯", "革の手袋", "赤い封蝋", "古い地図"],
        "actions": [
            "{p}は廊下の隅で{it}を静かに手に取り、そのまま奥の扉へ向かった。",
            "{p}は机の引き出しから{it}を取り出すと、周囲を確かめてポケットにしまった。",
            "{p}は窓際で{it}をしばらく調べたあと、元の棚へ戻して立ち去った。",
            "{p}は誰にも声をかけず、{it}を抱えたまま階段を降りていった。",
        ],
        "attr_pairs": [
            ("金庫の解錠に使われた道具", "監視カメラの停止に使われた道具"),
            ("裏口からの侵入に使われた道具", "警報装置の解除に使われた道具"),
            ("証拠書類の持ち出しに使われた道具", "照明の遮断に使われた道具"),
        ],
        "evidence_tpl": (
            "【鑑識の追加報告】\n"
            "その後の精査により、現場に残された痕跡から2つの物品の役割が確定した。\n"
            "・{it0}は「{a0}」であったことが判明した。\n"
            "・{it1}は「{a1}」であったことが判明した。\n"
        ),
        "q_tpl": "鑑識の追加報告を踏まえると、「{attr}」に関わった人物は誰か。",
    },
    {
        "category": "Cat2_Meeting",
        "settings": [
            "月次事業会議の議事録には、4名の担当者がそれぞれ進めている施策の現状が簡潔にまとめられている。",
            "製品刷新プロジェクトの定例会議において、4名のリーダーが各自の担当案件について進捗を報告した。",
            "次期予算編成に向けた部門会議では、4名の主任がそれぞれの提案書を提出して説明を行った。",
            "品質改善委員会の記録によると、4名の委員が各自の検証テーマについて見解を述べた。",
        ],
        "items": ["配送網刷新案", "顧客窓口統合案", "在庫予測モデル", "保守点検自動化", "請求書電子化", "研修体系見直し"],
        "actions": [
            "{p}は前半の議題で{it}の試算を示し、現場からの要望を丁寧に説明した。",
            "{p}は資料を配布したうえで{it}の課題を挙げ、関係部署との調整案を述べた。",
            "{p}は他社事例を引きながら{it}の有効性を強調し、導入手順を報告した。",
            "{p}は会議の終盤に{it}の運用体制を提案し、必要な人員規模を提示した。",
        ],
        "attr_pairs": [
            ("今期の最優先採用に確定した案件", "来期以降へ保留に確定した案件"),
            ("緊急監査の対象へ変更された案件", "通常承認へ繰り上げられた案件"),
            ("本社直轄へ移管された案件", "外部委託へ切り替えられた案件"),
        ],
        "evidence_tpl": (
            "【翌日の訂正連絡】\n"
            "昨日の会議時点での暫定区分は一部誤りであり、役員決裁により次の通り訂正・確定された。\n"
            "・{it0}は「{a0}」と確定した。\n"
            "・{it1}は「{a1}」と確定した。\n"
        ),
        "q_tpl": "翌日の訂正連絡を踏まえると、「{attr}」を担当していた人物は誰か。",
    },
    {
        "category": "Cat3_Foreshadow",
        "settings": [
            "霧深い港町の晩餐会では、4人の招待客がそれぞれさりげない持ち物を携えて席に着いていた。",
            "雪に閉ざされた山荘の暖炉の前で、4人の旅人は言葉少なにそれぞれの私物を手にしていた。",
            "古い劇場の楽屋裏では、開演前の静けさの中で4人の関係者が各自の品物を確かめていた。",
            "夜行列車の食堂車に集まった4人の乗客は、外の闇を眺めながらそれぞれの品物をテーブルに置いていた。",
        ],
        "items": ["白いハンカチ", "欠けた懐中時計", "折り畳んだ楽譜", "黒い羽根ペン", "琥珀のブローチ", "色褪せた切符"],
        "actions": [
            "{p}は会話の合間に{it}をそっと指先でなぞり、意味ありげに視線を落とした。",
            "{p}はグラスを置いた隣に{it}を並べ、誰かが気づくのを待つように微笑んだ。",
            "{p}はコートの襟元から{it}をのぞかせたまま、静かに窓の外を見つめていた。",
            "{p}は席を立つ直前に{it}をテーブルの端へ押しやり、小さく頷いた。",
        ],
        "attr_pairs": [
            ("内通者への合図だった伏線", "救助を求める目印だった伏線"),
            ("本物の後継者を示す証", "偽の依頼人を示す印"),
            ("逃亡経路を伝える暗号", "計画中止を告げる警告"),
        ],
        "evidence_tpl": (
            "【終盤の種明かし】\n"
            "物語の終盤になって、先ほどの場面に隠されていた2つの持ち物の本当の意味が明かされた。\n"
            "・実は{it0}は「{a0}」であった。\n"
            "・実は{it1}は「{a1}」であった。\n"
        ),
        "q_tpl": "終盤の種明かしを踏まえると、「{attr}」を持っていた人物は誰か。",
    },
    {
        "category": "Cat4_Coref",
        "settings": [
            "引き継ぎ時のメモには、4名の関係者がそれぞれ正体の伏せられた品物を受け取った経緯が記されている。",
            "倉庫の棚卸し記録では、ラベルの剥がれた4つの品物を誰が保管しているかが会話形式で記録されている。",
            "支社間の連絡ログによると、暗号名で呼ばれていた4つの品物を4名の職員が分担して管理していた。",
            "展示準備の控室では、仮番号だけが貼られた4つの品物を4名のスタッフがそれぞれ手元に置いていた。",
        ],
        "items": ["例の赤い封筒", "問題の古びた小箱", "例の黒い鞄", "問題の金属ケース", "例の青いファイル", "問題の布袋"],
        "actions": [
            "{p}は受付で{it}を受け取ると、中身を開けずに自分のロッカーへ保管した。",
            "{p}は同僚から{it}を託され、夕方まで手元で厳重に管理していた。",
            "{p}は倉庫の奥から{it}を運び出し、確認印を押して作業台へ置いた。",
            "{p}は連絡を受けて{it}を引き取り、そのまま別室へ持ち帰った。",
        ],
        "attr_pairs": [
            ("機密契約書の原本", "囮として用意された白紙束"),
            ("旧金庫の本物の合鍵", "検査用のダミー模型"),
            ("最新の暗号解読装置", "故障済みの旧型試作機"),
        ],
        "evidence_tpl": (
            "【後日の補足メモ】\n"
            "後日公開された照合表により、上記の品物のうち2つの正体が確定した。\n"
            "・{it0}の正体は「{a0}」である。\n"
            "・{it1}の正体は「{a1}」である。\n"
        ),
        "q_tpl": "後日の補足メモを踏まえると、「{attr}」を扱っていた人物は誰か。",
    },
]

MEMO_INSTR = "以上の追記を踏まえ、確定した2つの対応関係のみを「品物＝意味」の形式で短く箇条書きにせよ。\n"


def _build_q_prompt(tok, q_text: str, opts: List[str]) -> List[int]:
    lines = [f"質問：{q_text}"]
    for i, o in enumerate(opts):
        lines.append(f"{chr(65+i)}. {o}")
    lines.append("答えはA〜Dの1文字のみで回答せよ。")
    body = "\n".join(lines)
    txt = f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
    return tok.encode(txt, add_special_tokens=False)


def generate_natural_prose_worlds(tok, n_worlds: int = 64, seed: int = 202620) -> Tuple[List[dict], Dict[str, List[np.ndarray]], dict]:
    assert n_worlds % 4 == 0
    rng = random.Random(seed)
    per_cat = n_worlds // 4
    cases: List[dict] = []
    scopes: Dict[str, List[np.ndarray]] = {"prose_all": [], "prose_sent_last2": []}
    qs: Dict[str, dict] = {
        **{f"q1_r{r}": {"q_ids": [], "gold": [], "foil": []} for r in range(4)},
        **{f"q2_r{r}": {"q_ids": [], "gold": [], "foil": []} for r in range(4)},
        "probe1": {"q_ids": [], "gold": [], "foil": None},
        "probe2": {"q_ids": [], "gold": [], "foil": None},
    }

    sys_prefix = "<|im_start|>system\nあなたは文脈を正確に読み解く日本語アシスタントです。<|im_end|>\n<|im_start|>user\n"
    sys_ids = tok.encode(sys_prefix, add_special_tokens=False)
    instr_ids = tok.encode(MEMO_INSTR + "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)

    w_idx = 0
    for cat_spec in CAT_SPECS:
        for local_w in range(per_cat):
            persons = rng.sample(SURNAMES, 4)
            items = rng.sample(cat_spec["items"], 4)
            actions = list(cat_spec["actions"])
            rng.shuffle(actions)
            setting = cat_spec["settings"][local_w % len(cat_spec["settings"])]
            u_sent, u_q, u_opts = UNRELATED_FACTS[(w_idx) % len(UNRELATED_FACTS)]
            attr0, attr1 = cat_spec["attr_pairs"][local_w % len(cat_spec["attr_pairs"])]

            # Build natural prose passage: setting + 4 person sentences + unrelated fact sentence
            p_sents = [setting]
            for i in range(4):
                p_sents.append(actions[i].format(p=persons[i], it=items[i]))
            # Insert unrelated fact at a natural position (after 2nd person)
            p_sents.insert(3, u_sent)
            prose_text = "".join(p_sents) + "\n\n"
            prose_ids = tok.encode(prose_text, add_special_tokens=False)

            # Pick 2 target records (indices in 0..3)
            t0, t1 = rng.sample(range(4), 2)

            # Non-oracle sentence-final last2 mask: scan prose_ids for '。'
            n_pos = len(prose_ids)
            m_all = np.ones(n_pos, dtype=bool)
            m_sent_last2 = np.zeros(n_pos, dtype=bool)
            for idx_p, tid in enumerate(prose_ids):
                piece = tok.decode([tid])
                if "。" in piece:
                    m_sent_last2[idx_p] = True
                    if idx_p - 1 >= 0:
                        m_sent_last2[idx_p - 1] = True

            # Permutations for Q1/Q2 options (4 cyclic rotations of persons)
            base_opts = list(persons)
            rng.shuffle(base_opts)
            # Permutations for probe2 (unrelated fact)
            u_gold_str = u_opts[0]
            u_opts_shuf = list(u_opts)
            rng.shuffle(u_opts_shuf)
            u_gold_idx = u_opts_shuf.index(u_gold_str)
            # Probe1: direct verbatim check on a non-target person's item
            non_targets = [i for i in range(4) if i not in (t0, t1)]
            p1_idx = non_targets[0]
            p1_q = f"本文中で「{items[p1_idx]}」を扱った人物は誰か。"
            p1_gold_idx = base_opts.index(persons[p1_idx])

            for v in (0, 1):
                a0, a1 = (attr0, attr1) if v == 0 else (attr1, attr0)
                gold_q1_person = persons[t0] if v == 0 else persons[t1]
                foil_q1_person = persons[t1] if v == 0 else persons[t0]
                gold_q2_person = persons[t1] if v == 0 else persons[t0]
                foil_q2_person = persons[t0] if v == 0 else persons[t1]

                ev_text = cat_spec["evidence_tpl"].format(it0=items[t0], a0=a0, it1=items[t1], a1=a1)
                ev_ids = tok.encode(ev_text, add_special_tokens=False)

                r_start = len(sys_ids)
                e_start = r_start + len(prose_ids)
                e_end = e_start + len(ev_ids)
                prefix = sys_ids + prose_ids + ev_ids + instr_ids
                positions = list(range(r_start, r_start + len(prose_ids)))

                cases.append({
                    "world": w_idx,
                    "variant": v,
                    "category": cat_spec["category"],
                    "prefix": prefix,
                    "replay": prose_ids,
                    "positions": positions,
                    "r_start": r_start,
                    "p_end": e_start,
                    "e_start": e_start,
                    "e_end": e_end,
                    "memos": [[0]],
                    "expected": [(items[t0], a0), (items[t1], a1)],
                    "n_sent_last2": int(m_sent_last2.sum()),
                })
                scopes["prose_all"].append(m_all.copy())
                scopes["prose_sent_last2"].append(m_sent_last2.copy())

                q1_text = cat_spec["q_tpl"].format(attr=attr0)
                q2_text = cat_spec["q_tpl"].format(attr=attr1)
                for r in range(4):
                    rot = base_opts[r:] + base_opts[:r]
                    qs[f"q1_r{r}"]["q_ids"].append(_build_q_prompt(tok, q1_text, rot))
                    qs[f"q1_r{r}"]["gold"].append(rot.index(gold_q1_person))
                    qs[f"q1_r{r}"]["foil"].append(rot.index(foil_q1_person))
                    qs[f"q2_r{r}"]["q_ids"].append(_build_q_prompt(tok, q2_text, rot))
                    qs[f"q2_r{r}"]["gold"].append(rot.index(gold_q2_person))
                    qs[f"q2_r{r}"]["foil"].append(rot.index(foil_q2_person))

                qs["probe1"]["q_ids"].append(_build_q_prompt(tok, p1_q, base_opts))
                qs["probe1"]["gold"].append(p1_gold_idx)
                qs["probe2"]["q_ids"].append(_build_q_prompt(tok, u_q, u_opts_shuf))
                qs["probe2"]["gold"].append(u_gold_idx)

            w_idx += 1

    return cases, scopes, qs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="runs/phase5/phase5a_natural_prose")
    ap.add_argument("--n-worlds", type=int, default=64)
    ap.add_argument("--block-worlds", type=int, default=32)
    ap.add_argument("--seed", type=int, default=202620)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    engine, tok = Qwen7BEngine.from_pretrained_dir(DEFAULT_MODEL_DIR, device=args.device, attn_implementation="sdpa")
    lm_head_full = load_full_lm_head(DEFAULT_MODEL_DIR, args.device)
    l_win = [16, 17]
    h_2heads = {16: [0], 17: [3]}

    all_cases, all_scopes, all_qs = generate_natural_prose_worlds(tok, n_worlds=args.n_worlds, seed=args.seed)

    v_arms = [
        ("VEdit_2h_all_1.36", "prose_all", 1.3622),
        ("VEdit_2h_all_2.00", "prose_all", 2.0000),
        ("VEdit_2h_sent_last2_2.00", "prose_sent_last2", 2.0000),
    ]

    acc_store: Dict[str, Dict[str, List[np.ndarray]]] = {}
    l2_sq_store: Dict[str, float] = {}
    memo_logs: List[dict] = []
    timing = {"memo_gen_s": 0.0, "extract_s": 0.0}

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
        cases = all_cases[c_lo:c_hi]
        sc_sub = {sk: sv[c_lo:c_hi] for sk, sv in all_scopes.items()}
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
        torch.cuda.synchronize()
        ts = time.monotonic()
        self_ids, self_txts = generate_self_memos_greedy(engine, tok, cases, lm_head_full, max_new_tokens=48)
        torch.cuda.synchronize()
        timing["memo_gen_s"] += time.monotonic() - ts

        for c, tid_m, txt in zip(cases, self_ids, self_txts):
            memo_logs.append({
                "world": c["world"], "variant": c["variant"], "category": c["category"],
                "memo_len": len(tid_m), "prose_len": len(c["positions"]),
                "sent_last2_len": c["n_sent_last2"], "memo_text": txt,
            })

        ts = time.monotonic()
        d_raw = extract_single_memo_deltas_on_gpu(engine, cases, self_ids, l_win, chunk_cases=16)
        torch.cuda.synchronize()
        timing["extract_s"] += time.monotonic() - ts

        bq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", batch_cases=32) for r in range(4)]
        bp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", batch_cases=32)
        bp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", batch_cases=32)
        add_m("BASE", compute_world_metrics(bq1, bq2, bp1, bp2, bq1, bq2, bp1, bp2, qs))

        m_on = score_extended_prefix_baseline(engine, cases, self_ids, qs, batch_cases=32)
        add_m("M_on", compute_world_metrics(m_on["q1"], m_on["q2"], m_on["p1"], m_on["p2"], bq1, bq2, bp1, bp2, qs))
        plain = score_extended_prefix_baseline(engine, cases, [c["replay"] for c in cases], qs, batch_cases=32)
        add_m("Plain_Replay_noM", compute_world_metrics(plain["q1"], plain["q2"], plain["p1"], plain["p2"], bq1, bq2, bp1, bp2, qs))

        for arm_name, sk, beta in v_arms:
            d_ed, l2 = make_head_masked_reweighted(d_raw, d_raw, sc_sub[sk], h_2heads, beta, beta, None)
            l2_sq_store[arm_name] = l2_sq_store.get(arm_name, 0.0) + l2 * l2
            sq1 = [_score_batched(engine, cases, qs[f"q1_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sq2 = [_score_batched(engine, cases, qs[f"q2_r{r}"]["q_ids"], "M_off", d_ed, batch_cases=32) for r in range(4)]
            sp1 = _score_batched(engine, cases, qs["probe1"]["q_ids"], "M_off", d_ed, batch_cases=32)
            sp2 = _score_batched(engine, cases, qs["probe2"]["q_ids"], "M_off", d_ed, batch_cases=32)
            add_m(arm_name, compute_world_metrics(sq1, sq2, sp1, sp2, bq1, bq2, bp1, bp2, qs))

        print(f"  Phase 5-A Block {b_idx+1}/{n_blocks} done in {time.monotonic()-t_blk:.1f}s", flush=True)

    merged = {k: {x: np.concatenate(v, axis=0) for x, v in d.items()} for k, d in acc_store.items()}
    np.savez_compressed(out_dir / "phase5a_world_arrays.npz", **{f"{k1}__{k2}": v for k1, d in merged.items() for k2, v in d.items()})

    n_cases = 2 * args.n_worlds
    mean_sent_last2 = float(np.mean([m["sent_last2_len"] for m in memo_logs]))
    mean_prose_len = float(np.mean([m["prose_len"] for m in memo_logs]))
    mean_memo_len = float(np.mean([m["memo_len"] for m in memo_logs]))
    kv_bytes_per_tok = 28 * 4 * 128 * 2 * 2

    s_rows = []
    for arm_name, m in merged.items():
        acc_d = m["w_acc"] - m["w_acc_b"]
        lo_a, hi_a = bootstrap_ci_mean(acc_d, n_boot=20000, seed=args.seed)
        d2g, g2d = int(m["w_d2g"].sum()), int(m["w_g2d"].sum())
        f2g, g2f = int(m["w_f2g"].sum()), int(m["w_g2f"].sum())
        ed_bytes = 0
        ext_tok = 0.0
        if "sent_last2" in arm_name:
            ed_bytes = int(round(mean_sent_last2 * 2 * 128 * 2))
        elif "all" in arm_name:
            ed_bytes = int(round(mean_prose_len * 2 * 128 * 2))
        elif arm_name == "M_on":
            ext_tok = round(mean_memo_len, 2)
        elif arm_name == "Plain_Replay_noM":
            ext_tok = round(mean_prose_len, 2)
        s_rows.append({
            "arm": arm_name,
            "l2_norm": round(math.sqrt(l2_sq_store.get(arm_name, 0.0)), 1),
            "edited_bytes": ed_bytes,
            "extra_kv_tokens": ext_tok,
            "extra_kv_kb": round(ext_tok * kv_bytes_per_tok / 1024.0, 1),
            "avg_acc": float(m["w_acc"].mean()),
            "acc_delta": float(acc_d.mean()),
            "acc_ci95_lo": lo_a, "acc_ci95_hi": hi_a,
            "acc_p": sign_flip_p_value_fast(acc_d, n_perm=50000, seed=args.seed) if arm_name != "BASE" else 1.0,
            "rel_mean": float(m["w_rel"].mean()),
            "rel_p": sign_flip_p_value_fast(m["w_rel"], n_perm=50000, seed=args.seed) if arm_name != "BASE" else 1.0,
            "sal_shift": float(m["w_sal"].mean()),
            "net_dist": d2g - g2d, "net_foil": f2g - g2f,
            "p1_acc": float(m["w_p1_ok"].sum()) / n_cases,
            "p2_acc": float(m["w_p2_ok"].sum()) / n_cases,
        })
    write_csv(out_dir / "phase5a_summary.csv", s_rows)

    # Category breakdown
    world_cats = [all_cases[2 * w]["category"] for w in range(args.n_worlds)]
    cat_rows = []
    for cat in [c["category"] for c in CAT_SPECS]:
        idx = np.array([i for i, c in enumerate(world_cats) if c == cat], dtype=int)
        for arm_name, m in merged.items():
            acc_d = m["w_acc"][idx] - m["w_acc_b"][idx]
            rel_v = m["w_rel"][idx]
            cat_rows.append({
                "category": cat, "arm": arm_name, "n_worlds": len(idx),
                "avg_acc": float(m["w_acc"][idx].mean()),
                "acc_delta": float(acc_d.mean()),
                "acc_p": sign_flip_p_value_fast(acc_d, n_perm=50000, seed=args.seed) if arm_name != "BASE" else 1.0,
                "rel_mean": float(rel_v.mean()),
                "rel_p": sign_flip_p_value_fast(rel_v, n_perm=50000, seed=args.seed) if arm_name != "BASE" else 1.0,
                "sal_shift": float(m["w_sal"][idx].mean()),
                "p2_acc": float(m["w_p2_ok"][idx].sum()) / (2 * len(idx)),
            })
    write_csv(out_dir / "phase5a_by_category.csv", cat_rows)

    # Pre-registered Primary & Secondary tests (200k permutations + Holm-Bonferroni on Primary)
    def _pt200k(name: str, diff: np.ndarray, tier: str) -> dict:
        diff = np.asarray(diff, dtype=np.float64)
        lo, hi = bootstrap_ci_mean(diff, n_boot=20000, seed=args.seed)
        p = sign_flip_p_value_fast(diff, n_perm=200000, seed=args.seed)
        sd = float(diff.std(ddof=1))
        t_stat = float(diff.mean() / (sd / math.sqrt(len(diff)))) if sd > 0 else 0.0
        return {
            "tier": tier, "test": name, "n_worlds": len(diff), "mean": float(diff.mean()),
            "ci95_lo": lo, "ci95_hi": hi, "t_stat": t_stat,
            "pos_worlds": int(np.sum(diff > 0)), "neg_worlds": int(np.sum(diff < 0)),
            "zero_worlds": int(np.sum(diff == 0)), "p_perm_200k": p, "p_holm": "",
        }

    M = lambda a: merged[a]
    prim = [
        _pt200k("P1_ACC: VEdit_2h_all_2.00 - BASE", M("VEdit_2h_all_2.00")["w_acc"] - M("BASE")["w_acc"], "Primary"),
        _pt200k("P2_ACC: VEdit_2h_sent_last2_2.00 - BASE", M("VEdit_2h_sent_last2_2.00")["w_acc"] - M("BASE")["w_acc"], "Primary"),
        _pt200k("P3_REL: VEdit_2h_sent_last2_2.00 REL", M("VEdit_2h_sent_last2_2.00")["w_rel"], "Primary"),
        _pt200k("P4_ACC: VEdit_2h_all_2.00 - M_on", M("VEdit_2h_all_2.00")["w_acc"] - M("M_on")["w_acc"], "Primary"),
    ]
    order = np.argsort([r["p_perm_200k"] for r in prim])
    rmax = 0.0
    for rk, ix in enumerate(order):
        rmax = max(rmax, min(1.0, prim[ix]["p_perm_200k"] * (len(prim) - rk)))
        prim[ix]["p_holm"] = rmax
    sec = [
        _pt200k("S1_ACC: VEdit_2h_all_1.36 - BASE", M("VEdit_2h_all_1.36")["w_acc"] - M("BASE")["w_acc"], "Secondary"),
        _pt200k("S2_ACC: VEdit_2h_sent_last2_2.00 - M_on", M("VEdit_2h_sent_last2_2.00")["w_acc"] - M("M_on")["w_acc"], "Secondary"),
        _pt200k("S3_ACC: VEdit_2h_all_2.00 - Plain_Replay_noM", M("VEdit_2h_all_2.00")["w_acc"] - M("Plain_Replay_noM")["w_acc"], "Secondary"),
        _pt200k("S4_ACC: VEdit_2h_sent_last2_2.00 - Plain_Replay_noM", M("VEdit_2h_sent_last2_2.00")["w_acc"] - M("Plain_Replay_noM")["w_acc"], "Secondary"),
    ]
    write_csv(out_dir / "phase5a_tests.csv", prim + sec)

    meta = {
        "seed": args.seed, "n_worlds": args.n_worlds, "n_cases": n_cases,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "memo_gen_ms_per_case": round(timing["memo_gen_s"] / n_cases * 1000.0, 2),
        "extract_ms_per_case": round(timing["extract_s"] / n_cases * 1000.0, 2),
        "mean_prose_tokens": round(mean_prose_len, 2),
        "mean_sent_last2_tokens": round(mean_sent_last2, 2),
        "mean_memo_tokens": round(mean_memo_len, 2),
    }
    (out_dir / "phase5a_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (out_dir / "phase5a_self_memos_sample.json").write_text(json.dumps(memo_logs[:16], indent=2, ensure_ascii=False))
    print(f"=== PHASE 5-A COMPLETE in {meta['elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
