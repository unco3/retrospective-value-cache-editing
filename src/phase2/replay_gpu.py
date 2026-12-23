"""GPU replay extraction (Hadamard 4-memo & single-memo), greedy self-memo generation, and dev-world SVD basis."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors.numpy import load_file

from phase15.data_utils import HANDOFF_ROOT
from phase15.model_io import LayerKV, Qwen7BEngine


def _run_replay_block(
    layer,
    x: torch.Tensor,
    rope,
    offsets: torch.Tensor,
    visible: torch.Tensor,
    past: Tuple[torch.Tensor, torch.Tensor],
    cut: torch.Tensor,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Exact Phase 1 replay block with optional memo-block cut."""
    b, n = x.shape[:2]
    j = torch.arange(n, device=x.device)
    pos = offsets[:, None] + j
    invalid = (j[None, :] > j[:, None]).expand(b, -1, -1).clone()
    invalid |= (j[None, :, None] >= cut[:, None, None]) & (j[None, None, :] < cut[:, None, None])
    pad = torch.arange(past[0].size(2), device=x.device)[None, :] >= visible[:, None]
    invalid = torch.cat([pad[:, None, :].expand(-1, n, -1), invalid], dim=-1)
    mask = torch.zeros_like(invalid, dtype=x.dtype).masked_fill_(invalid, -torch.inf)
    cache = LayerKV(past)
    out = layer(x, position_embeddings=rope(x, pos), attention_mask=mask[:, None], past_key_values=cache)
    if not torch.isfinite(out).all():
        raise FloatingPointError("Non-finite replay hidden states")
    return out, cache.kv


@torch.inference_mode()
def extract_hadamard_on_gpu(
    engine: Qwen7BEngine,
    cases: List[dict],
    memo_key: str,
    active_layers: Sequence[int],
    chunk_cases: int = 8,
) -> Dict[str, Dict[int, np.ndarray]]:
    """
    Run 5-branch replay (C1, C2, S1, S2, blocked) on GPU using engine.prefix_cache.
    Returns dict with keys 'B', 'F', 'S', 'C1_raw', each mapping layer_idx -> np.ndarray [n_cases, max_N, H, D] float32.
    """
    assert engine.prefix_cache is not None
    dev = engine.device
    n_cases = len(cases)
    max_n = max(len(c["positions"]) for c in cases)
    n_kv_heads = engine.cfg.num_key_value_heads
    head_dim = engine.cfg.hidden_size // engine.cfg.num_attention_heads
    max_layer = max(active_layers)
    active_set = set(active_layers)

    B_out = {l: np.zeros((n_cases, max_n, n_kv_heads, head_dim), dtype=np.float32) for l in active_layers}
    C1_out = {l: np.zeros((n_cases, max_n, n_kv_heads, head_dim), dtype=np.float32) for l in active_layers}

    for start_c in range(0, n_cases, chunk_cases):
        end_c = min(start_c + chunk_cases, n_cases)
        sub = cases[start_c:end_c]
        bsz = len(sub)
        p_lens = engine.prefix_lens[start_c:end_c]
        m_lens = torch.tensor([len(c[memo_key][0]) for c in sub], device=dev, dtype=torch.long)

        ri_list = [
            torch.tensor(t + c["replay"], device=dev, dtype=torch.long)
            for c in sub
            for t in (c[memo_key] + [c[memo_key][0]])
        ]
        ri = torch.nn.utils.rnn.pad_sequence(ri_list, batch_first=True)
        xr = engine.embed_weight[ri]
        cut = torch.zeros((bsz, 5), dtype=torch.long, device=dev)
        cut[:, 4] = m_lens
        cut_flat = cut.flatten()
        offsets = p_lens.repeat_interleave(5)
        vis = p_lens.repeat_interleave(5)

        for l in range(max_layer + 1):
            layer = engine.layers[l]
            k_sub = engine.prefix_cache[l][0][start_c:end_c].repeat_interleave(5, dim=0)
            v_sub = engine.prefix_cache[l][1][start_c:end_c].repeat_interleave(5, dim=0)
            xr, (_, rv) = _run_replay_block(layer, xr, engine.rope, offsets, vis, (k_sub, v_sub), cut_flat)
            if l in active_set:
                # rv: [bsz*5, H, seq_len, D] -> [bsz, 5, seq_len, H, D]
                rv_5 = rv.transpose(1, 2).reshape(bsz, 5, rv.size(2), n_kv_heads, head_dim)
                for j, c in enumerate(sub):
                    idx = torch.tensor(c["positions"], device=dev, dtype=torch.long)
                    body = idx - c["r_start"] + len(c[memo_key][0])
                    r = rv_5[j].index_select(1, body).float()  # [5, n_pos, H, D]
                    d = r[:4] - r[4:]  # [4, n_pos, H, D]
                    c1, c2, s1, s2 = d.unbind(0)
                    b_comp = (c1 + c2 - s1 - s2) * 0.25
                    n_pos = len(idx)
                    B_out[l][start_c + j, :n_pos] = b_comp.cpu().numpy()
                    C1_out[l][start_c + j, :n_pos] = c1.cpu().numpy()

    # Build F and S from B
    F_out, S_out = {}, {}
    for l in active_layers:
        B_l = B_out[l]
        F_w = 0.5 * (B_l[0::2] - B_l[1::2])
        S_w = 0.5 * (B_l[0::2] + B_l[1::2])
        F_l = np.empty_like(B_l)
        F_l[0::2] = F_w
        F_l[1::2] = -F_w
        S_l = np.empty_like(B_l)
        S_l[0::2] = S_w
        S_l[1::2] = S_w
        F_out[l] = F_l
        S_out[l] = S_l

    return {"B": B_out, "F": F_out, "S": S_out, "C1_raw": C1_out}


@torch.inference_mode()
def extract_single_memo_deltas_on_gpu(
    engine: Qwen7BEngine,
    cases: List[dict],
    memo_ids_per_case: List[List[int]],
    active_layers: Sequence[int],
    chunk_cases: int = 16,
) -> Dict[int, np.ndarray]:
    """
    Extract single-memo replay delta V(memo visible) - V(memo blocked) for each case.
    Returns dict[layer_idx -> np.ndarray [n_cases, max_N, H, D] float32].
    """
    assert engine.prefix_cache is not None
    dev = engine.device
    n_cases = len(cases)
    max_n = max(len(c["positions"]) for c in cases)
    n_kv_heads = engine.cfg.num_key_value_heads
    head_dim = engine.cfg.hidden_size // engine.cfg.num_attention_heads
    max_layer = max(active_layers)
    active_set = set(active_layers)

    out = {l: np.zeros((n_cases, max_n, n_kv_heads, head_dim), dtype=np.float32) for l in active_layers}

    for start_c in range(0, n_cases, chunk_cases):
        end_c = min(start_c + chunk_cases, n_cases)
        sub = cases[start_c:end_c]
        sub_m = memo_ids_per_case[start_c:end_c]
        bsz = len(sub)
        p_lens = engine.prefix_lens[start_c:end_c]
        m_lens = torch.tensor([len(m) for m in sub_m], device=dev, dtype=torch.long)

        ri_list = [
            torch.tensor(m + c["replay"], device=dev, dtype=torch.long)
            for c, m in zip(sub, sub_m)
            for _ in range(2)
        ]
        ri = torch.nn.utils.rnn.pad_sequence(ri_list, batch_first=True)
        xr = engine.embed_weight[ri]
        cut = torch.zeros((bsz, 2), dtype=torch.long, device=dev)
        cut[:, 1] = m_lens
        cut_flat = cut.flatten()
        offsets = p_lens.repeat_interleave(2)
        vis = p_lens.repeat_interleave(2)

        for l in range(max_layer + 1):
            layer = engine.layers[l]
            k_sub = engine.prefix_cache[l][0][start_c:end_c].repeat_interleave(2, dim=0)
            v_sub = engine.prefix_cache[l][1][start_c:end_c].repeat_interleave(2, dim=0)
            xr, (_, rv) = _run_replay_block(layer, xr, engine.rope, offsets, vis, (k_sub, v_sub), cut_flat)
            if l in active_set:
                rv_2 = rv.transpose(1, 2).reshape(bsz, 2, rv.size(2), n_kv_heads, head_dim)
                for j, (c, m) in enumerate(zip(sub, sub_m)):
                    idx = torch.tensor(c["positions"], device=dev, dtype=torch.long)
                    body = idx - c["r_start"] + len(m)
                    r = rv_2[j].index_select(1, body).float()
                    d = r[0] - r[1]
                    out[l][start_c + j, : len(idx)] = d.cpu().numpy()
    return out


@torch.inference_mode()
def generate_self_memos_greedy(
    engine: Qwen7BEngine,
    tok,
    cases: List[dict],
    lm_head_full: torch.Tensor,
    max_new_tokens: int = 48,
) -> Tuple[List[List[int]], List[str]]:
    """
    Greedy decode self-generated memos M starting directly from the cached prefix KV (P+E+I).
    Returns (memo_token_ids_with_eos_nl, decoded_texts).
    """
    assert engine.prefix_cache is not None
    dev = engine.device
    n = len(cases)
    eos_id = tok.eos_token_id
    nl_ids = tok.encode("\n", add_special_tokens=False)

    # First token comes from the last prefix token hidden state: re-score last prefix token?
    # Even simpler & exact: run the full prefix through engine once? Wait: prefix_cache stores K,V
    # for all prefix tokens, and we need the logits at prefix_len - 1!
    # Re-run prefix once to get last hidden state (takes ~0.2s for 64 cases!).
    p_lens = engine.prefix_lens
    pi = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(c["prefix"], device=dev, dtype=torch.long) for c in cases], batch_first=True
    )
    xp = engine.embed_weight[pi]
    zeros = torch.zeros_like(p_lens)
    from phase15.model_io import run_block
    past_kv = []
    for layer in engine.layers:
        xp, (k, v), _ = run_block(layer, xp, engine.rope, zeros)
        past_kv.append([k, v])

    last_h = xp[torch.arange(n, device=dev), p_lens - 1]
    logits = torch.nn.functional.linear(engine.norm(last_h).float(), lm_head_full.float())
    next_tok = logits.argmax(dim=-1)  # [n]

    generated: List[List[int]] = [[] for _ in range(n)]
    finished = [False] * n
    cur_pos = p_lens.clone()

    for step in range(max_new_tokens):
        for i in range(n):
            if not finished[i]:
                tid = int(next_tok[i].item())
                if tid == eos_id:
                    finished[i] = True
                else:
                    generated[i].append(tid)
        if all(finished):
            break

        x_step = engine.embed_weight[next_tok[:, None]]  # [n, 1, hidden]
        past_len = past_kv[0][0].size(2)
        # Mask out right-padding of prefix for each row (indices p_lens[i]..initial_past_len-1)
        # Note: newly appended tokens are at >= initial_past_len and are always valid!
        init_pmax = pi.size(1)
        k_idx = torch.arange(past_len + 1, device=dev)[None, :]
        invalid = (k_idx >= p_lens[:, None]) & (k_idx < init_pmax)
        mask_4d = torch.zeros((n, 1, 1, past_len + 1), device=dev, dtype=x_step.dtype)
        mask_4d.masked_fill_(invalid[:, None, None, :], -torch.inf)

        for l, layer in enumerate(engine.layers):
            cache = LayerKV((past_kv[l][0], past_kv[l][1]))
            pos = cur_pos[:, None]
            x_step = layer(x_step, position_embeddings=engine.rope(x_step, pos), attention_mask=mask_4d, past_key_values=cache)
            past_kv[l][0] = torch.cat([past_kv[l][0], cache.kv[0]], dim=2)
            past_kv[l][1] = torch.cat([past_kv[l][1], cache.kv[1]], dim=2)

        cur_pos = cur_pos + 1
        logits = torch.nn.functional.linear(engine.norm(x_step[:, 0]).float(), lm_head_full.float())
        next_tok = logits.argmax(dim=-1)

    texts = [tok.decode(g, skip_special_tokens=True).strip() for g in generated]
    memo_ids_full = [g + [eos_id] + nl_ids for g in generated]
    return memo_ids_full, texts


def fit_dev_lowrank_basis(
    active_layers: Sequence[int],
    rank: int = 8,
    root: Path = HANDOFF_ROOT,
) -> Dict[int, np.ndarray]:
    """
    Fit per-layer, per-KV-head top-`rank` SVD subspace U_r [H, D, rank]
    strictly from the 8 frozen dev worlds' COMMON + ORDER components.
    """
    p1 = root / "phase1_7b" / "p1_results"
    basis = {}
    for l in active_layers:
        d = load_file(str(p1 / f"layer_{l:02d}.safetensors"))
        # components: [16, 4, N, H, D]; 0=COMMON, 2=ORDER
        comps = d["components"].astype(np.float64)
        H, D = comps.shape[3], comps.shape[4]
        U_l = np.zeros((H, D, rank), dtype=np.float32)
        for h in range(H):
            # Stack COMMON and ORDER vectors across all 16 dev cases and valid positions
            mat = np.concatenate([comps[:, 0, :, h, :].reshape(-1, D), comps[:, 2, :, h, :].reshape(-1, D)], axis=0)
            # Filter zero-padded rows
            norms = np.linalg.norm(mat, axis=1)
            mat = mat[norms > 1e-8]
            _, _, vt = np.linalg.svd(mat, full_matrices=False)
            U_l[h] = vt[:rank].T.astype(np.float32)
        basis[l] = U_l
    return basis


def project_out_basis(
    deltas: Dict[int, np.ndarray],
    basis: Dict[int, np.ndarray],
) -> Dict[int, np.ndarray]:
    """Apply (I - U_r U_r^T) per layer and KV head to deltas[l]: [n_cases, N, H, D]."""
    out = {}
    for l, arr in deltas.items():
        U = basis[l]  # [H, D, rank]
        # proj: einsum('cnhd,hdr->cnhr') then back
        coeff = np.einsum("cnhd,hdr->cnhr", arr, U)
        recon = np.einsum("cnhr,hdr->cnhd", coeff, U)
        out[l] = (arr - recon).astype(np.float32)
    return out
