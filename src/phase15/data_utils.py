"""Archived data, token maps, component decomposition, scopes, and symmetric highlight sets."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from safetensors.numpy import load_file


HANDOFF_ROOT = Path(__file__).resolve().parents[1]
PHASE1_RESULTS = HANDOFF_ROOT / "phase1_7b" / "p1_results"
TOKEN_MAP_PATH = HANDOFF_ROOT / "reference" / "token_map.json"


def load_archived_cases(root: Path = HANDOFF_ROOT) -> List[dict]:
    return json.loads((root / "phase1_7b" / "p1_results" / "cases.json").read_text())


def load_archived_logits(root: Path = HANDOFF_ROOT) -> dict:
    return json.loads((root / "phase1_7b" / "p1_results" / "logits.json").read_text())


def load_token_map(root: Path = HANDOFF_ROOT) -> List[dict]:
    return json.loads((root / "reference" / "token_map.json").read_text())


def load_archived_components(root: Path = HANDOFF_ROOT, layers: int = 28) -> Tuple[np.ndarray, np.ndarray]:
    """Return components [L, 16, 4, N, 4, 128] float32 and old_norm [L, 16, N] float32."""
    p1 = root / "phase1_7b" / "p1_results"
    comps = []
    norms = []
    for l in range(layers):
        d = load_file(str(p1 / f"layer_{l:02d}.safetensors"))
        comps.append(d["components"])
        norms.append(d["old_norm"])
    return np.stack(comps, axis=0), np.stack(norms, axis=0)


def decompose_binding(components: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Given components [L, 16, 4, N, 4, 128]:
      B = components[:, :, 1]  (BINDING, positive = each variant's true memo)
      For each world w (cases 2w and 2w+1):
        F_w = (B[2w] - B[2w+1]) / 2  -> case 2w gets +F_w, case 2w+1 gets -F_w
        S_w = (B[2w] + B[2w+1]) / 2  -> both variants get +S_w
      Verifies B[2w] == S_w + F_w and B[2w+1] == S_w - F_w.
    Returns (B, F_case, S_case), each shape [L, 16, N, 4, 128] float32.
    """
    B = components[:, :, 1].astype(np.float32)
    B0 = B[:, 0::2]
    B1 = B[:, 1::2]
    F_w = (B0 - B1) * 0.5
    S_w = (B0 + B1) * 0.5

    F_case = np.empty_like(B)
    F_case[:, 0::2] = F_w
    F_case[:, 1::2] = -F_w

    S_case = np.empty_like(B)
    S_case[:, 0::2] = S_w
    S_case[:, 1::2] = S_w

    # Exact algebraic reconstruction check
    assert np.allclose(S_case + F_case, B, atol=1e-6, rtol=1e-5), "B != S + F reconstruction failed"
    return B, F_case, S_case


def build_position_metadata(cases: List[dict], token_map: List[dict]) -> dict:
    """
    Validate token_map against cases.json and build:
      - scope_masks[scope][case_idx]: boolean array of length len(case['positions'])
        for scope in ('body', 'item', 'name')
      - highlight_prefix_indices[mode][case_idx]: sorted list of prefix KV indices
        for mode in ('none', 'item', 'name', 'control_item', 'control_name')
      - category_prefix_indices[case_idx]: dict mapping category name -> list of prefix indices
        for attention mass accounting.
    """
    n_cases = len(cases)
    by_case: List[List[dict]] = [[] for _ in range(n_cases)]
    for row in token_map:
        c = row["case"]
        case = cases[c]
        assert case["positions"][row["position"]] == row["prefix_index"], f"pos mismatch case {c}"
        assert case["prefix"][row["prefix_index"]] == row["token_id"], f"tok mismatch case {c}"
        by_case[c].append(row)

    scope_masks: Dict[str, List[np.ndarray]] = {"body": [], "item": [], "name": []}
    highlight_prefix_indices: Dict[str, List[List[int]]] = {
        "none": [],
        "item": [],
        "name": [],
        "control_item": [],
        "control_name": [],
    }
    category_prefix_indices: List[Dict[str, List[int]]] = []

    for c, case in enumerate(cases):
        rows = sorted(by_case[c], key=lambda r: r["position"])
        n_pos = len(case["positions"])
        assert len(rows) == n_pos, f"row count mismatch case {c}"

        # Identify evidence-related records ONLY by item names appearing in E (no Q or gold!)
        e_items = {pair[0] for pair in case["expected"]}
        ev_records = set()
        for r_idx, line in enumerate(case["lines"]):
            if any(item in line for item in e_items):
                ev_records.add(r_idx)
        assert len(ev_records) == 2, f"Expected 2 evidence records in case {c}, got {ev_records}"
        # Sanity check: matches {target_record(2w), target_record(2w+1)}
        assert ev_records == {case["target_record"], cases[c ^ 1]["target_record"]}

        body_m = np.ones(n_pos, dtype=bool)
        item_m = np.array([r["part"] == "item" for r in rows], dtype=bool)
        name_m = np.array([r["part"] == "name" for r in rows], dtype=bool)
        scope_masks["body"].append(body_m)
        scope_masks["item"].append(item_m)
        scope_masks["name"].append(name_m)

        in_e_item = [r["prefix_index"] for r in rows if r["record"] in ev_records and r["part"] == "item"]
        in_e_name = [r["prefix_index"] for r in rows if r["record"] in ev_records and r["part"] == "name"]
        in_e_rest = [r["prefix_index"] for r in rows if r["record"] in ev_records and r["part"] == "rest"]
        other_item = [r["prefix_index"] for r in rows if r["record"] not in ev_records and r["part"] == "item"]
        other_name = [r["prefix_index"] for r in rows if r["record"] not in ev_records and r["part"] == "name"]
        other_rest = [r["prefix_index"] for r in rows if r["record"] not in ev_records and r["part"] == "rest"]

        highlight_prefix_indices["none"].append([])
        highlight_prefix_indices["item"].append(sorted(in_e_item))
        highlight_prefix_indices["name"].append(sorted(in_e_name))
        highlight_prefix_indices["control_item"].append(sorted(other_item))
        highlight_prefix_indices["control_name"].append(sorted(other_name))

        pos_set = set(case["positions"])
        p_end = case["p_end"]
        prefix_len = len(case["prefix"])
        # Non-record prefix tokens before p_end (system prompt, header, newlines)
        header_and_nl = [i for i in range(p_end) if i not in pos_set]
        evidence_inst = list(range(p_end, prefix_len))

        category_prefix_indices.append({
            "in_E_item": sorted(in_e_item),
            "in_E_name": sorted(in_e_name),
            "in_E_rest": sorted(in_e_rest),
            "other_item": sorted(other_item),
            "other_name": sorted(other_name),
            "other_rest": sorted(other_rest),
            "header_nl": header_and_nl,
            "evidence_inst": evidence_inst,
        })

    # Verify strict pair symmetry of highlight positions and scope masks
    for w in range(n_cases // 2):
        c0, c1 = 2 * w, 2 * w + 1
        for mode, lists in highlight_prefix_indices.items():
            assert lists[c0] == lists[c1], f"Highlight mismatch between variants in world {w} mode {mode}"
        for scope, masks in scope_masks.items():
            assert np.array_equal(masks[c0], masks[c1]), f"Scope mask mismatch in world {w} scope {scope}"

    return {
        "scope_masks": scope_masks,
        "highlight_prefix_indices": highlight_prefix_indices,
        "category_prefix_indices": category_prefix_indices,
    }


def format_probe_question(tok, probe: dict, cyclic_shift: int = 0) -> Tuple[List[int], int]:
    """
    Format a probe with cyclic option shift r in {0, 1, 2, 3}.
    Returns (token_ids, remapped_gold).
    """
    opts_list = probe["options"]
    shifted = opts_list[cyclic_shift:] + opts_list[:cyclic_shift]
    gold = (probe["gold"] - cyclic_shift) % 4
    opts_str = " ".join(f"{x}.{a}" for x, a in zip("ABCD", shifted))
    q_text = f"<|im_start|>user\n{probe['q']}{opts_str} 英字一字で回答。<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(q_text, add_special_tokens=False)
    return ids, gold


def build_cyclic_questions(tok, cases: List[dict]) -> Dict[str, dict]:
    """
    Build tokenized questions for:
      - probe0_r0..r3 (4 cyclic orders of novel person query)
      - probe1 (original text verification)
      - probe2 (unrelated query)
    """
    out = {}
    for r in range(4):
        q_ids = []
        golds = []
        foils = []
        for i, c in enumerate(cases):
            ids, g = format_probe_question(tok, c["probes"][0], cyclic_shift=r)
            q_ids.append(ids)
            golds.append(g)
            # Foil is the paired variant's gold under the same cyclic shift
            _, f = format_probe_question(tok, cases[i ^ 1]["probes"][0], cyclic_shift=r)
            foils.append(f)
            if r == 0:
                assert ids == c["question"], f"Re-tokenized probe0 r=0 mismatch at case {i}"
        out[f"probe0_r{r}"] = {"q_ids": q_ids, "gold": golds, "foil": foils, "shift": r}

    for p_idx in (1, 2):
        q_ids = []
        golds = []
        for c in cases:
            ids, g = format_probe_question(tok, c["probes"][p_idx], cyclic_shift=0)
            q_ids.append(ids)
            golds.append(g)
        out[f"probe{p_idx}"] = {"q_ids": q_ids, "gold": golds, "foil": None, "shift": 0}

    return out


def make_random_matched(
    target_tensor: torch.Tensor,
    seed: int,
    layer: int,
) -> torch.Tensor:
    """
    Generate paired-world random directions matching per-position norm of target_tensor.
    target_tensor: [n_cases, N, H, D] float32 (n_cases even, paired by world).
    Uses identical random direction for variant 0 and variant 1 within each world.
    """
    dev = target_tensor.device
    g = torch.Generator(device=dev).manual_seed(seed + layer)
    n_worlds = target_tensor.shape[0] // 2
    noise = torch.randn(
        (n_worlds, *target_tensor.shape[1:]),
        device=dev,
        dtype=torch.float32,
        generator=g,
    ).repeat_interleave(2, dim=0)
    noise_norm = noise.flatten(-2).norm(dim=-1, keepdim=False)[..., None, None].clamp_min(1e-12)
    target_norm = target_tensor.flatten(-2).norm(dim=-1, keepdim=False)[..., None, None]
    return (noise / noise_norm) * target_norm
