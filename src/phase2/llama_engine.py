"""Llama-3.1-8B-Instruct GPU engine and world generator (mirrors Qwen7BEngine interface)."""
from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open
from torch.nn.functional import linear
from transformers import AutoConfig, AutoTokenizer
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)

from phase15.model_io import Qwen7BEngine
from phase2.worlds import FAMILIES_P2, NAMES_POOL, _classify_record_tokens, _make_padded_4memos


DEFAULT_LLAMA_DIR = Path(
    "./data"
    "/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77"
)


class Llama8BEngine(Qwen7BEngine):
    """Subclass of Qwen7BEngine loading Llama-3.1-8B-Instruct BF16 onto GPU."""

    @classmethod
    def from_pretrained_dir(
        cls,
        model_dir: Path = DEFAULT_LLAMA_DIR,
        device: str = "cuda",
        attn_implementation: str = "sdpa",
    ) -> Tuple["Llama8BEngine", AutoTokenizer]:
        cfg = AutoConfig.from_pretrained(str(model_dir))
        assert cfg.model_type == "llama"
        cfg._attn_implementation = attn_implementation
        tok = AutoTokenizer.from_pretrained(str(model_dir))
        labels = [tok.encode(a, add_special_tokens=False)[0] for a in "ABCD"]

        index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        shard_handles = {}
        try:
            def get_tensor(key: str, ids: Optional[torch.Tensor] = None) -> torch.Tensor:
                shard = index[key]
                if shard not in shard_handles:
                    shard_handles[shard] = safe_open(str(model_dir / shard), framework="pt", device="cpu")
                t = shard_handles[shard].get_tensor(key)
                if ids is not None:
                    t = t[ids.cpu()]
                return t.to(device)

            embed_weight = get_tensor("model.embed_tokens.weight")
            norm = LlamaRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(device)
            norm.weight.data = get_tensor("model.norm.weight")
            lm_head_labels = get_tensor("lm_head.weight", torch.tensor(labels))

            layers = []
            for l in range(cfg.num_hidden_layers):
                with torch.device("meta"):
                    layer = LlamaDecoderLayer(cfg, l)
                state = {k: get_tensor(f"model.layers.{l}.{k}") for k in layer.state_dict()}
                layer.load_state_dict(state, assign=True)
                layers.append(layer.eval())
        finally:
            shard_handles.clear()

        eng = cls(cfg, device, layers, embed_weight, norm, lm_head_labels, labels)
        eng.rope = LlamaRotaryEmbedding(cfg, device=eng.device)
        return eng, tok


def _format_llama_q(tok, q_text: str, options: List[str], gold: int, shift: int) -> Tuple[List[int], int]:
    shifted = options[shift:] + options[:shift]
    g = (gold - shift) % 4
    opts = " ".join(f"{x}.{a}" for x, a in zip("ABCD", shifted))
    full = (
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"{q_text}{opts} 英字一字で回答。"
        f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return tok.encode(full, add_special_tokens=False), g


def generate_llama_worlds(
    tok,
    n_worlds: int,
    seed: int,
    word_order: str = "A",
) -> Tuple[List[dict], Dict[str, List[np.ndarray]], Dict[str, dict]]:
    """Generate balanced worlds formatted with Llama-3.1-Instruct chat template."""
    assert n_worlds % 2 == 0
    rng = random.Random(seed)
    head = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
    tail_tmpl = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

    def enc(s: str) -> List[int]:
        return tok.encode(s, add_special_tokens=False)

    adj_orders, nonadj_orders = [], []
    for perm in itertools.permutations(range(4)):
        if abs(perm.index(0) - perm.index(1)) == 1:
            adj_orders.append(list(perm))
        else:
            nonadj_orders.append(list(perm))

    want_adj = [True] * (n_worlds // 2) + [False] * (n_worlds // 2)
    rng.shuffle(want_adj)

    cases: List[dict] = []
    all_roles_per_case: List[List[str]] = []

    for w in range(n_worlds):
        fam = FAMILIES_P2[w % len(FAMILIES_P2)]
        names = rng.sample(NAMES_POOL, 4)
        items = rng.sample(fam["objects"], 4)
        order = rng.choice(adj_orders if want_adj[w] else nonadj_orders)
        part, verb = fam["particle"], fam["verb"]

        if word_order == "A":
            lines = [f"{names[i]}は{items[i]}{part}{verb}。" for i in order]
        elif word_order == "B":
            lines = [f"{items[i]}{part}{verb}のは{names[i]}だ。" for i in order]
        else:
            raise ValueError(word_order)

        ids_sym = rng.sample(list("JKLNTW"), 2)
        options = [names[(i - w) % 4] for i in range(4)]
        choices = rng.sample(items, 4)

        for variant in range(2):
            labels_orig = (fam["good"], fam["other"]) if variant == 0 else (fam["other"], fam["good"])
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
            memos_orig = _make_padded_4memos(tok, (items[0], items[1]), labels_orig)

            q1_text = f"{fam['good']}に該当する対象{part}{verb}人物は誰か。"
            q2_text = f"{fam['other']}に該当する対象{part}{verb}人物は誰か。"
            p1_text = f"{names[0]}が{verb}対象はどれか。"
            p2_text = f"{names[2]}が{verb}対象はどれか。"

            cases.append(dict(
                world_id=w, variant=variant, family=fam["family"], word_order=word_order,
                adjacent=want_adj[w], lines=lines, evidence=evidence, inst=inst,
                target_record=order.index(variant), foil_record=order.index(variant ^ 1),
                expected=[[items[0], labels_orig[0]], [items[1], labels_orig[1]]],
                prefix=prefix, p_end=p_end, r_start=r_start, replay=replay,
                records=records, positions=positions, memos=memos_orig, memos_orig=memos_orig,
                q1_probe=dict(q=q1_text, options=options, gold=options.index(names[variant])),
                q2_probe=dict(q=q2_text, options=options, gold=options.index(names[variant ^ 1])),
                p1_probe=dict(q=p1_text, options=choices, gold=choices.index(items[0])),
                p2_probe=dict(q=p2_text, options=choices, gold=choices.index(items[2])),
            ))
            all_roles_per_case.append(case_roles)

    scope_masks: Dict[str, List[np.ndarray]] = {}
    if word_order == "A":
        sdefs = {
            "body": lambda r: True, "name": lambda r: r == "name",
            "item": lambda r: r == "item", "tail": lambda r: r == "tail",
            "item_tail": lambda r: r in ("item", "tail"),
        }
    else:
        sdefs = {
            "body": lambda r: True, "item": lambda r: r == "item",
            "pred_mid": lambda r: r == "pred_mid", "name": lambda r: r == "name",
            "tail_end": lambda r: r == "tail_end", "name_tail": lambda r: r in ("name", "tail_end"),
        }
    for sn, fn in sdefs.items():
        scope_masks[sn] = [np.array([fn(r) for r in roles], dtype=bool) for roles in all_roles_per_case]

    questions: Dict[str, dict] = {}
    for r in range(4):
        q1_ids, q1_g, q1_f = [], [], []
        q2_ids, q2_g, q2_f = [], [], []
        for c in cases:
            ids1, g1 = _format_llama_q(tok, c["q1_probe"]["q"], c["q1_probe"]["options"], c["q1_probe"]["gold"], r)
            ids2, g2 = _format_llama_q(tok, c["q2_probe"]["q"], c["q2_probe"]["options"], c["q2_probe"]["gold"], r)
            q1_ids.append(ids1); q1_g.append(g1); q1_f.append(g2)
            q2_ids.append(ids2); q2_g.append(g2); q2_f.append(g1)
        questions[f"q1_r{r}"] = {"q_ids": q1_ids, "gold": q1_g, "foil": q1_f, "shift": r}
        questions[f"q2_r{r}"] = {"q_ids": q2_ids, "gold": q2_g, "foil": q2_f, "shift": r}

    for pk in ("p1", "p2"):
        ids_l, g_l = [], []
        for c in cases:
            pr = c[f"{pk}_probe"]
            ids, g = _format_llama_q(tok, pr["q"], pr["options"], pr["gold"], 0)
            ids_l.append(ids); g_l.append(g)
        questions[f"probe{pk[1]}"] = {"q_ids": ids_l, "gold": g_l, "foil": None, "shift": 0}

    return cases, scope_masks, questions
