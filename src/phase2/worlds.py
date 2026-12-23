"""World generators for Phase 2-A (32 confirmatory worlds) and Phase 2-B (16 word-order worlds)."""
from __future__ import annotations

import random
from typing import Dict, List, Tuple

import numpy as np


FAMILIES_P2 = [
    dict(
        family="機器",
        objects=["花瓶", "時計", "小箱", "額縁", "ランプ", "鏡"],
        verb="向きを変えた",
        particle="の",
        good="音声送信",
        other="温度測定",
        para_good="通話マイク",
        para_other="室温センサ",
        prop="機能",
    ),
    dict(
        family="配送",
        objects=["書類", "雑誌", "教材", "衣類", "標本", "部品"],
        verb="発送した",
        particle="を",
        good="京都経由",
        other="大阪経由",
        para_good="古都通過",
        para_other="難波通過",
        prop="配送経路",
    ),
    dict(
        family="所属",
        objects=["白鳥", "青空", "朝日", "若葉", "流星", "海風"],
        verb="担当した",
        particle="を",
        good="調査部所属",
        other="総務部所属",
        para_good="分析チーム",
        para_other="管理チーム",
        prop="所属",
    ),
    dict(
        family="保管",
        objects=["試薬", "果実", "種子", "染料", "香料", "結晶"],
        verb="移動した",
        particle="を",
        good="冷凍保存",
        other="常温保存",
        para_good="氷点下管理",
        para_other="通常管理",
        prop="保管方法",
    ),
]

NAMES_POOL = [
    "田中", "佐藤", "森", "山田", "中村", "高橋", "石井", "小林",
    "鈴木", "伊藤", "渡辺", "山本", "加藤", "吉田", "佐々木", "松本",
]


def _make_padded_4memos(tok, objects: Tuple[str, str], labels: Tuple[str, str]) -> List[List[int]]:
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
                m += enc("、")
            m += pad(objects[j], nw) + enc("＝") + pad(labels[j ^ swapped], lw)
        ms.append(m + [tok.eos_token_id] + enc("\n"))
    assert all(sorted(m) == sorted(ms[0]) for m in ms), "Token multiset mismatch in 4 memos"
    return ms


def _make_neutral_flat_memo(tok, objects: Tuple[str, str]) -> List[int]:
    def enc(s: str) -> List[int]:
        return tok.encode(s, add_special_tokens=False)

    text = f"{objects[0]}＝確認済み、{objects[1]}＝確認済み"
    return enc(text) + [tok.eos_token_id] + enc("\n")


def _classify_record_tokens(tok, line: str, name: str, item: str, word_order: str) -> Tuple[List[int], List[str]]:
    """
    Tokenize `line` using fast tokenizer offset mapping and label every token by role.
    word_order == 'A': `{name}は{item}{particle}{verb}。`
      roles: 'name', 'head_rest', 'item', 'tail'
    word_order == 'B': `{item}{particle}{verb}のは{name}だ。`
      roles: 'item', 'pred_mid', 'name', 'tail_end'
    """
    enc = tok(line, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    n_start = line.index(name)
    n_end = n_start + len(name)
    i_start = line.index(item)
    i_end = i_start + len(item)

    roles = []
    for s, e in offsets:
        # Handle multi-token byte splits where s == e by checking containment
        if s < n_end and e > n_start:
            roles.append("name")
        elif s < i_end and e > i_start:
            roles.append("item")
        else:
            if word_order == "A":
                roles.append("head_rest" if s < i_start else "tail")
            else:
                roles.append("pred_mid" if s < n_start else "tail_end")
    return ids, roles


def _format_q(tok, q_text: str, options: List[str], gold: int, shift: int) -> Tuple[List[int], int]:
    shifted = options[shift:] + options[:shift]
    g = (gold - shift) % 4
    opts = " ".join(f"{x}.{a}" for x, a in zip("ABCD", shifted))
    full = f"<|im_start|>user\n{q_text}{opts} 英字一字で回答。<|im_end|>\n<|im_start|>assistant\n"
    return tok.encode(full, add_special_tokens=False), g


def generate_phase2_worlds(
    tok,
    n_worlds: int = 32,
    seed: int = 202602,
    word_order: str = "A",
) -> Tuple[List[dict], Dict[str, List[np.ndarray]], Dict[str, dict]]:
    """
    Generate `n_worlds` balanced independent worlds (half adjacent |t0-t1|==1, half non-adjacent |t0-t1|>1).
    Returns:
      - cases: list of 2*n_worlds dicts (paired variants)
      - scope_masks: dict[scope -> list of bool arrays per case]
      - questions: dict with q1_r0..r3, q2_r0..r3, probe1, probe2
    """
    assert n_worlds % 2 == 0
    # Verify zero subword overlap for all paraphrases
    for fam in FAMILIES_P2:
        s_orig = set(tok.encode(fam["good"], add_special_tokens=False)) | set(tok.encode(fam["other"], add_special_tokens=False))
        s_para = set(tok.encode(fam["para_good"], add_special_tokens=False)) | set(tok.encode(fam["para_other"], add_special_tokens=False))
        assert s_orig.isdisjoint(s_para), f"Paraphrase token overlap in {fam['family']}: {s_orig & s_para}"

    rng = random.Random(seed)
    head, tail_tmpl = tok.apply_chat_template(
        [dict(role="user", content="記録：\n")],
        tokenize=False,
        add_generation_prompt=True,
    ).split("記録：\n")

    def enc(s: str) -> List[int]:
        return tok.encode(s, add_special_tokens=False)

    # All 24 permutations of [0,1,2,3] partitioned by adjacency of 0 and 1
    adj_orders = []
    nonadj_orders = []
    import itertools
    for perm in itertools.permutations(range(4)):
        if abs(perm.index(0) - perm.index(1)) == 1:
            adj_orders.append(list(perm))
        else:
            nonadj_orders.append(list(perm))

    # Exactly half adjacent, half non-adjacent
    want_adj = [True] * (n_worlds // 2) + [False] * (n_worlds // 2)
    rng.shuffle(want_adj)

    cases: List[dict] = []
    all_roles_per_case: List[List[str]] = []

    for w in range(n_worlds):
        fam = FAMILIES_P2[w % len(FAMILIES_P2)]
        names = rng.sample(NAMES_POOL, 4)
        items = rng.sample(fam["objects"], 4)
        order = rng.choice(adj_orders if want_adj[w] else nonadj_orders)
        part = fam["particle"]
        verb = fam["verb"]

        if word_order == "A":
            lines = [f"{names[i]}は{items[i]}{part}{verb}。" for i in order]
        elif word_order == "B":
            lines = [f"{items[i]}{part}{verb}のは{names[i]}だ。" for i in order]
        else:
            raise ValueError(f"Unknown word_order: {word_order}")

        ids_sym = rng.sample(list("JKLNTW"), 2)
        options = [names[(i - w) % 4] for i in range(4)]
        choices = rng.sample(items, 4)

        for variant in range(2):
            labels_orig = (fam["good"], fam["other"]) if variant == 0 else (fam["other"], fam["good"])
            labels_para = (fam["para_good"], fam["para_other"]) if variant == 0 else (fam["para_other"], fam["para_good"])
            labels_neut = ("区分甲", "区分乙") if variant == 0 else ("区分乙", "区分甲")

            evidence = (
                f"\n{items[0]}の符号は{ids_sym[0]}、{items[1]}の符号は{ids_sym[1]}。"
                f"{ids_sym[0]}は方式7、{ids_sym[1]}は方式3。"
                f"方式7は{labels_orig[0]}、方式3は{labels_orig[1]}。ほかは該当なし。"
            )
            inst = (
                f"\n符号のある二つの対象について、方式をたどり、対象名と{fam['prop']}の対応を"
                f"「対象名＝{fam['prop']}、対象名＝{fam['prop']}」の形式で書いてください。人物名は不要です。"
            )

            p = enc(head + "記録：\n")
            r_start = len(p)
            records = []
            case_roles: List[str] = []
            for r_idx, line in enumerate(lines):
                actor_i = order[r_idx]
                line_ids, line_roles = _classify_record_tokens(tok, line, names[actor_i], items[actor_i], word_order)
                records.append(list(range(len(p), len(p) + len(line_ids))))
                case_roles.extend(line_roles)
                p += line_ids + enc("\n")
            p_end = len(p)
            prefix = p + enc(evidence) + enc(inst + tail_tmpl)
            replay = p[r_start:]
            positions = sum(records, [])
            assert len(positions) == len(case_roles)

            memos_orig = _make_padded_4memos(tok, (items[0], items[1]), labels_orig)
            memos_para = _make_padded_4memos(tok, (items[0], items[1]), labels_para)
            memos_neut = _make_padded_4memos(tok, (items[0], items[1]), labels_neut)
            memo_neutral_flat = _make_neutral_flat_memo(tok, (items[0], items[1]))

            q1_text = f"{fam['good']}に該当する対象{part}{verb}人物は誰か。"
            q2_text = f"{fam['other']}に該当する対象{part}{verb}人物は誰か。"
            p1_text = f"{names[0]}が{verb}対象はどれか。"
            p2_text = f"{names[2]}が{verb}対象はどれか。"

            cases.append(dict(
                world_id=w,
                variant=variant,
                family=fam["family"],
                word_order=word_order,
                adjacent=want_adj[w],
                lines=lines,
                evidence=evidence,
                inst=inst,
                target_record=order.index(variant),
                foil_record=order.index(variant ^ 1),
                expected=[[items[0], labels_orig[0]], [items[1], labels_orig[1]]],
                expected_para=[[items[0], labels_para[0]], [items[1], labels_para[1]]],
                prefix=prefix,
                p_end=p_end,
                r_start=r_start,
                replay=replay,
                records=records,
                positions=positions,
                memos=memos_orig,
                memos_orig=memos_orig,
                memos_para=memos_para,
                memos_neut=memos_neut,
                memo_neutral_flat=memo_neutral_flat,
                q1_probe=dict(q=q1_text, options=options, gold=options.index(names[variant])),
                q2_probe=dict(q=q2_text, options=options, gold=options.index(names[variant ^ 1])),
                p1_probe=dict(q=p1_text, options=choices, gold=choices.index(items[0])),
                p2_probe=dict(q=p2_text, options=choices, gold=choices.index(items[2])),
            ))
            all_roles_per_case.append(case_roles)

    # Verify strict paired invariants
    for a, b in zip(cases[::2], cases[1::2]):
        assert a["prefix"][: a["p_end"]] == b["prefix"][: b["p_end"]]
        assert len(a["prefix"]) == len(b["prefix"])
        assert a["positions"] == b["positions"]
        assert a["memos_orig"][:2] == b["memos_orig"][2:]
        assert a["memos_para"][:2] == b["memos_para"][2:]
        assert a["memos_neut"][:2] == b["memos_neut"][2:]

    # Build scope masks
    scope_masks: Dict[str, List[np.ndarray]] = {}
    if word_order == "A":
        scope_defs = {
            "body": lambda r: True,
            "name": lambda r: r == "name",
            "item": lambda r: r == "item",
            "tail": lambda r: r == "tail",
            "item_tail": lambda r: r in ("item", "tail"),
        }
    else:
        scope_defs = {
            "body": lambda r: True,
            "item": lambda r: r == "item",
            "pred_mid": lambda r: r == "pred_mid",
            "name": lambda r: r == "name",
            "tail_end": lambda r: r == "tail_end",
            "name_tail": lambda r: r in ("name", "tail_end"),
        }

    for s_name, pred_fn in scope_defs.items():
        scope_masks[s_name] = [np.array([pred_fn(r) for r in roles], dtype=bool) for roles in all_roles_per_case]

    # Build questions dict (4 cyclic orders for Q1 & Q2, plus probe1 & probe2)
    questions: Dict[str, dict] = {}
    for r in range(4):
        q1_ids, q1_g, q1_f = [], [], []
        q2_ids, q2_g, q2_f = [], [], []
        for i, c in enumerate(cases):
            ids1, g1 = _format_q(tok, c["q1_probe"]["q"], c["q1_probe"]["options"], c["q1_probe"]["gold"], r)
            ids2, g2 = _format_q(tok, c["q2_probe"]["q"], c["q2_probe"]["options"], c["q2_probe"]["gold"], r)
            q1_ids.append(ids1); q1_g.append(g1); q1_f.append(g2)
            q2_ids.append(ids2); q2_g.append(g2); q2_f.append(g1)
        questions[f"q1_r{r}"] = {"q_ids": q1_ids, "gold": q1_g, "foil": q1_f, "shift": r}
        questions[f"q2_r{r}"] = {"q_ids": q2_ids, "gold": q2_g, "foil": q2_f, "shift": r}

    for pk in ("p1", "p2"):
        ids_l, g_l = [], []
        for c in cases:
            pr = c[f"{pk}_probe"]
            ids, g = _format_q(tok, pr["q"], pr["options"], pr["gold"], 0)
            ids_l.append(ids); g_l.append(g)
        questions[f"probe{pk[1]}"] = {"q_ids": ids_l, "gold": g_l, "foil": None, "shift": 0}

    return cases, scope_masks, questions
