"""Model loading, SHA-256 verification, prefix KV caching, question scoring, and FP32 attention analysis."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open
from torch.nn.functional import linear
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)


DEFAULT_MODEL_DIR = Path(
    "./data"
    "/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_model_hashes(model_dir: Path, ref_model_json: Path) -> dict:
    """Verify local model files against phase1_7b/p1_results/model.json."""
    ref = json.loads(ref_model_json.read_text())
    results = {}
    all_ok = True
    for fname, expected_sha in ref["sha256"].items():
        fpath = model_dir / fname
        if not fpath.exists():
            results[fname] = {"exists": False, "match": False, "expected": expected_sha, "actual": None}
            all_ok = False
            continue
        actual_sha = sha256_file(fpath)
        ok = actual_sha == expected_sha
        if not ok:
            all_ok = False
        results[fname] = {"exists": True, "match": ok, "expected": expected_sha, "actual": actual_sha}
    return {
        "model": ref["model"],
        "expected_revision": ref["revision"],
        "model_dir": str(model_dir),
        "all_match": all_ok,
        "files": results,
    }


class LayerKV:
    def __init__(self, past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        self.past = past
        self.kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def update(self, k: torch.Tensor, v: torch.Tensor, *args):
        self.kv = (k, v)
        if self.past is None:
            return self.kv
        return tuple(torch.cat((p, x), dim=2) for p, x in zip(self.past, self.kv))


def build_attention_mask(
    batch: int,
    q_len: int,
    device: torch.device,
    dtype: torch.dtype,
    past_len: int = 0,
    visible: Optional[torch.Tensor] = None,
    q_lens: Optional[Sequence[int]] = None,
    attn_bias_indices: Optional[List[List[int]]] = None,
    attn_bias_value: float = 0.0,
    attn_bias_query_mode: str = "last",
    num_heads: Optional[int] = None,
    attn_bias_head_indices: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build additive attention mask [batch, 1 or num_heads, q_len, past_len + q_len] in `dtype`
    and boolean `invalid` mask [batch, q_len, past_len + q_len].
    Blocked positions remain strictly -inf even when attn_bias_value != 0.
    """
    j = torch.arange(q_len, device=device)
    invalid = (j[None, :] > j[:, None]).expand(batch, -1, -1).clone()
    if past_len > 0:
        assert visible is not None
        pad = torch.arange(past_len, device=device)[None, :] >= visible[:, None]
        invalid = torch.cat([pad[:, None, :].expand(-1, q_len, -1), invalid], dim=-1)

    per_head = (
        attn_bias_head_indices is not None
        and attn_bias_indices is not None
        and attn_bias_value != 0.0
    )
    if per_head:
        assert num_heads is not None, "num_heads required for head-selective attention bias"
        mask_4d = torch.zeros(
            (batch, num_heads, q_len, past_len + q_len), device=device, dtype=dtype
        )
        mask_4d.masked_fill_(invalid[:, None, :, :], -torch.inf)
        head_t = torch.tensor(list(attn_bias_head_indices), device=device, dtype=torch.long)
        for b in range(batch):
            key_idxs = attn_bias_indices[b]
            if not key_idxs or len(head_t) == 0:
                continue
            vis_b = int(visible[b].item())
            valid_keys = [k for k in key_idxs if 0 <= k < vis_b]
            if not valid_keys:
                continue
            ql = int(q_lens[b]) if q_lens is not None else q_len
            key_t = torch.tensor(valid_keys, device=device, dtype=torch.long)
            if attn_bias_query_mode == "last":
                mask_4d[b, head_t[:, None], ql - 1, key_t[None, :]] += attn_bias_value
            elif attn_bias_query_mode == "all":
                for h_idx in head_t.tolist():
                    mask_4d[b, h_idx, :ql, key_t] += attn_bias_value
            else:
                raise ValueError(f"Unknown attn_bias_query_mode: {attn_bias_query_mode}")
        mask_4d.masked_fill_(invalid[:, None, :, :], -torch.inf)
        return mask_4d, invalid

    mask = torch.zeros_like(invalid, dtype=dtype).masked_fill_(invalid, -torch.inf)

    if attn_bias_indices is not None and attn_bias_value != 0.0:
        assert past_len > 0, "Attention bias targets prefix KV keys"
        for b in range(batch):
            key_idxs = attn_bias_indices[b]
            if not key_idxs:
                continue
            vis_b = int(visible[b].item())
            valid_keys = [k for k in key_idxs if 0 <= k < vis_b]
            if not valid_keys:
                continue
            ql = int(q_lens[b]) if q_lens is not None else q_len
            key_t = torch.tensor(valid_keys, device=device, dtype=torch.long)
            if attn_bias_query_mode == "last":
                mask[b, ql - 1, key_t] = mask[b, ql - 1, key_t] + attn_bias_value
            elif attn_bias_query_mode == "all":
                mask[b, :ql, key_t] = mask[b, :ql, key_t] + attn_bias_value
            else:
                raise ValueError(f"Unknown attn_bias_query_mode: {attn_bias_query_mode}")

    # Guarantee blocked positions are strictly -inf
    mask.masked_fill_(invalid, -torch.inf)
    return mask[:, None, :, :], invalid


def compute_layer_attention_fp32(
    layer: Qwen2DecoderLayer,
    x: torch.Tensor,
    rope: Qwen2RotaryEmbedding,
    offsets: torch.Tensor,
    past_k: torch.Tensor,
    mask_4d: torch.Tensor,
) -> torch.Tensor:
    """
    Exact FP32 recomputation of attention weights [batch, num_heads, q_len, past_len + q_len]
    using the layer's input_layernorm, q_proj, k_proj, RoPE, GQA repeat_kv, scaling, and mask.
    """
    b, q_len, _ = x.shape
    j = torch.arange(q_len, device=x.device)
    pos = offsets[:, None] + j
    cos, sin = rope(x, pos)

    normed = layer.input_layernorm(x)
    attn = layer.self_attn
    head_dim = attn.head_dim
    num_heads = attn.config.num_attention_heads
    num_kv_heads = attn.config.num_key_value_heads

    q_states = attn.q_proj(normed).view(b, q_len, num_heads, head_dim).transpose(1, 2)
    k_states = attn.k_proj(normed).view(b, q_len, num_kv_heads, head_dim).transpose(1, 2)
    q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)

    full_k = torch.cat([past_k, k_states], dim=2)
    full_k = repeat_kv(full_k, attn.num_key_value_groups)

    scores = torch.matmul(q_states.float(), full_k.float().transpose(-2, -1)) * (head_dim ** -0.5)
    scores = scores + mask_4d.float()
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32)
    return weights


def run_block(
    layer: Qwen2DecoderLayer,
    x: torch.Tensor,
    rope: Qwen2RotaryEmbedding,
    offsets: torch.Tensor,
    visible: Optional[torch.Tensor] = None,
    past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    q_lens: Optional[Sequence[int]] = None,
    attn_bias_indices: Optional[List[List[int]]] = None,
    attn_bias_value: float = 0.0,
    attn_bias_query_mode: str = "last",
    attn_bias_head_indices: Optional[Sequence[int]] = None,
    return_attn_fp32: bool = False,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
    b, n = x.shape[:2]
    j = torch.arange(n, device=x.device)
    pos = offsets[:, None] + j
    past_len = past[0].size(2) if past is not None else 0
    mask_4d, _ = build_attention_mask(
        batch=b,
        q_len=n,
        device=x.device,
        dtype=x.dtype,
        past_len=past_len,
        visible=visible,
        q_lens=q_lens,
        attn_bias_indices=attn_bias_indices,
        attn_bias_value=attn_bias_value,
        attn_bias_query_mode=attn_bias_query_mode,
        num_heads=layer.self_attn.config.num_attention_heads,
        attn_bias_head_indices=attn_bias_head_indices,
    )
    attn_w = None
    if return_attn_fp32 and past is not None:
        attn_w = compute_layer_attention_fp32(layer, x, rope, offsets, past[0], mask_4d)
    cache = LayerKV(past)
    out = layer(x, position_embeddings=rope(x, pos), attention_mask=mask_4d, past_key_values=cache)
    if not torch.isfinite(out).all():
        raise FloatingPointError("Non-finite hidden states detected")
    return out, cache.kv, attn_w


class Qwen7BEngine:
    """
    Fast GPU engine for Phase 1.5.
    Preloads all 28 BF16 layers onto GPU (fits in ~15.2GB on RTX 5090 32GB),
    computes prefix (P+E+I) KV cache once, and scores arbitrary V-edits and
    attention-bias conditions without recomputing the prefix.
    """

    def __init__(
        self,
        cfg,
        device: str,
        layers: List[Qwen2DecoderLayer],
        embed_weight: torch.Tensor,
        norm: Qwen2RMSNorm,
        lm_head_labels: torch.Tensor,
        labels: List[int],
    ):
        self.cfg = cfg
        self.device = torch.device(device)
        self.layers = layers
        self.embed_weight = embed_weight
        self.norm = norm
        self.lm_head_labels = lm_head_labels  # [4, hidden_size]
        self.labels = labels
        self.rope = Qwen2RotaryEmbedding(cfg, device=self.device)
        self.prefix_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        self.prefix_lens: Optional[torch.Tensor] = None
        self.p_ends: Optional[torch.Tensor] = None
        self.memo_lens: Optional[torch.Tensor] = None
        self.live_old_norm: Optional[np.ndarray] = None

    @classmethod
    def from_pretrained_dir(
        cls,
        model_dir: Path,
        device: str = "cuda",
        attn_implementation: str = "sdpa",
    ) -> Tuple["Qwen7BEngine", AutoTokenizer]:
        cfg = AutoConfig.from_pretrained(str(model_dir))
        assert cfg.model_type == "qwen2" and not cfg.use_sliding_window
        cfg._attn_implementation = attn_implementation
        tok = AutoTokenizer.from_pretrained(str(model_dir))
        labels = [tok.encode(a, add_special_tokens=False)[0] for a in "ABCD"]

        index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        # Group keys by shard for fast loading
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
            norm = Qwen2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(device)
            norm.weight.data = get_tensor("model.norm.weight")
            lm_head_labels = get_tensor("lm_head.weight", torch.tensor(labels))

            layers = []
            for l in range(cfg.num_hidden_layers):
                with torch.device("meta"):
                    layer = Qwen2DecoderLayer(cfg, l)
                state = {k: get_tensor(f"model.layers.{l}.{k}") for k in layer.state_dict()}
                layer.load_state_dict(state, assign=True)
                layers.append(layer.eval())
        finally:
            shard_handles.clear()

        return cls(cfg, device, layers, embed_weight, norm, lm_head_labels, labels), tok

    @classmethod
    def from_model(cls, model, labels: List[int], device: str = "cpu") -> "Qwen7BEngine":
        cfg = model.config
        dev = torch.device(device)
        model = model.to(dev).eval()
        layers = [model.model.layers[l] for l in range(cfg.num_hidden_layers)]
        embed_weight = model.model.embed_tokens.weight.detach()
        norm = model.model.norm
        lm_head_labels = model.lm_head.weight.detach()[torch.tensor(labels, device=dev)]
        return cls(cfg, device, layers, embed_weight, norm, lm_head_labels, labels)

    @torch.inference_mode()
    def compute_prefix_cache(self, cases: List[dict]) -> np.ndarray:
        """Compute and cache prefix (P+E+I) K, V for all layers. Returns live_old_norm [L, n_cases, max_N]."""
        dev = self.device
        n = len(cases)
        p_lens = torch.tensor([len(c["prefix"]) for c in cases], device=dev, dtype=torch.long)
        p_ends = torch.tensor([c["p_end"] for c in cases], device=dev, dtype=torch.long)
        m_lens = torch.tensor([len(c["memos"][0]) for c in cases], device=dev, dtype=torch.long)
        pi = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(c["prefix"], device=dev, dtype=torch.long) for c in cases],
            batch_first=True,
        )
        xp = self.embed_weight[pi]
        max_pos = max(len(c["positions"]) for c in cases)
        n_layers = len(self.layers)
        live_norms = np.zeros((n_layers, n, max_pos), dtype=np.float32)
        cache = []
        zeros = torch.zeros_like(p_lens)
        for l, layer in enumerate(self.layers):
            xp, (k, v), _ = run_block(layer, xp, self.rope, zeros)
            cache.append((k, v))
            for j, c in enumerate(cases):
                idx = torch.tensor(c["positions"], device=dev, dtype=torch.long)
                v_sel = v[j].transpose(0, 1).index_select(0, idx).float()
                live_norms[l, j, : len(idx)] = v_sel.flatten(-2).norm(dim=-1).cpu().numpy()

        self.prefix_cache = cache
        self.prefix_lens = p_lens
        self.p_ends = p_ends
        self.memo_lens = m_lens
        self.live_old_norm = live_norms
        return live_norms

    @torch.inference_mode()
    def score_questions(
        self,
        cases: List[dict],
        q_ids_list: List[List[int]],
        mask_mode: str,
        layer_deltas: Optional[Dict[int, torch.Tensor]] = None,
        attn_bias_indices: Optional[List[List[int]]] = None,
        attn_bias_value: float = 0.0,
        attn_bias_query_mode: str = "last",
        attn_bias_layers: Optional[Iterable[int]] = None,
        attn_bias_heads_by_layer: Optional[Dict[int, Sequence[int]]] = None,
        collect_attn: bool = False,
        category_prefix_indices: Optional[List[Dict[str, List[int]]]] = None,
        collect_bf16_stats: bool = False,
    ) -> dict:
        """
        Score a batch of questions (one per case) using the cached prefix KV.
        layer_deltas: dict[layer_idx -> tensor [n_cases, max_N, n_kv_heads, head_dim] float32]
        """
        assert self.prefix_cache is not None, "Call compute_prefix_cache first"
        dev = self.device
        n = len(cases)
        q_lens = [len(q) for q in q_ids_list]
        qi = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(q, device=dev, dtype=torch.long) for q in q_ids_list],
            batch_first=True,
        )
        xq = self.embed_weight[qi]
        offsets = self.prefix_lens + self.memo_lens
        if mask_mode == "M_off":
            visible = self.prefix_lens
        elif mask_mode == "EIM_off":
            visible = self.p_ends
        else:
            raise ValueError(f"Unknown mask_mode: {mask_mode}")

        bias_layer_set = set(range(len(self.layers))) if attn_bias_layers is None else set(attn_bias_layers)

        attn_layers_summary = [] if collect_attn else None
        bf16_total_elems = 0
        bf16_zero_rounded = 0
        bf16_eff_sq = 0.0
        bf16_req_sq = 0.0

        for l, layer in enumerate(self.layers):
            k_orig, v_orig = self.prefix_cache[l]
            if layer_deltas is not None and l in layer_deltas:
                v = v_orig.clone()
                delta_l = layer_deltas[l].to(dev)
                for j, c in enumerate(cases):
                    idx = c["positions"]
                    vals = v[j].transpose(0, 1)  # [seq_len, kv_heads, head_dim]
                    before = vals[idx]
                    d_j = delta_l[j, : len(idx)]
                    after = (before.float() + d_j).to(v.dtype)
                    vals[idx] = after
                    if collect_bf16_stats:
                        nonzero_pos = d_j.flatten(-2).norm(dim=-1) > 0
                        if nonzero_pos.any():
                            eff = (after.float() - before.float())[nonzero_pos]
                            req = d_j[nonzero_pos]
                            bf16_total_elems += int(nonzero_pos.sum().item())
                            bf16_zero_rounded += int((eff.flatten(-2).norm(dim=-1) == 0).sum().item())
                            bf16_eff_sq += float(eff.square().sum().item())
                            bf16_req_sq += float(req.square().sum().item())
            else:
                v = v_orig

            use_bias = (attn_bias_indices is not None) and (attn_bias_value != 0.0) and (l in bias_layer_set)
            head_sel = attn_bias_heads_by_layer.get(l) if (use_bias and attn_bias_heads_by_layer is not None) else None
            if use_bias and attn_bias_heads_by_layer is not None and not head_sel:
                use_bias = False
            xq, _, attn_w = run_block(
                layer,
                xq,
                self.rope,
                offsets,
                visible=visible,
                past=(k_orig, v),
                q_lens=q_lens,
                attn_bias_indices=attn_bias_indices if use_bias else None,
                attn_bias_value=attn_bias_value if use_bias else 0.0,
                attn_bias_query_mode=attn_bias_query_mode,
                attn_bias_head_indices=head_sel,
                return_attn_fp32=collect_attn,
            )

            if collect_attn and attn_w is not None:
                # Extract last-query-token attention [n, num_heads, kv_len]
                past_len = k_orig.size(2)
                layer_rec = {
                    "layer": l,
                    "blocked_max": 0.0,
                    "cats_total": {},
                    "cats_per_tok": {},
                    "heads_in_E_item": None,
                    "heads_in_E_name": None,
                }
                num_heads = attn_w.size(1)
                cat_names = list(category_prefix_indices[0].keys()) + ["question_self"]
                totals = {k: [] for k in cat_names}
                per_toks = {k: [] for k in cat_names}
                head_e_item = []
                head_e_name = []
                max_blocked = 0.0
                for j in range(n):
                    ql = q_lens[j]
                    w_last = attn_w[j, :, ql - 1, :]  # [num_heads, past_len + q_len_padded]
                    vis_j = int(visible[j].item())
                    if vis_j < past_len:
                        blk = float(w_last[:, vis_j:past_len].max().item())
                        if blk > max_blocked:
                            max_blocked = blk
                    # Mean over heads for category totals
                    w_mean = w_last.mean(dim=0)  # [kv_len]
                    cats = category_prefix_indices[j]
                    for cname, cidx in cats.items():
                        if cidx:
                            val = float(w_mean[cidx].sum().item())
                            totals[cname].append(val)
                            per_toks[cname].append(val / len(cidx))
                        else:
                            totals[cname].append(0.0)
                            per_toks[cname].append(0.0)
                    q_self = float(w_mean[past_len : past_len + ql].sum().item())
                    totals["question_self"].append(q_self)
                    per_toks["question_self"].append(q_self / ql)

                    head_e_item.append(w_last[:, cats["in_E_item"]].sum(dim=-1).cpu().numpy())
                    head_e_name.append(w_last[:, cats["in_E_name"]].sum(dim=-1).cpu().numpy())

                layer_rec["blocked_max"] = max_blocked
                for cname in cat_names:
                    layer_rec["cats_total"][cname] = float(np.mean(totals[cname]))
                    layer_rec["cats_per_tok"][cname] = float(np.mean(per_toks[cname]))
                layer_rec["heads_in_E_item"] = np.mean(head_e_item, axis=0).tolist()
                layer_rec["heads_in_E_name"] = np.mean(head_e_name, axis=0).tolist()
                attn_layers_summary.append(layer_rec)

        last_idx = torch.tensor([ql - 1 for ql in q_lens], device=dev, dtype=torch.long)
        final_h = xq[torch.arange(n, device=dev), last_idx]
        scores = linear(self.norm(final_h).float(), self.lm_head_labels.float())
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite logits detected")

        bf16_stats = None
        if collect_bf16_stats:
            bf16_stats = {
                "edited_positions_total": bf16_total_elems,
                "zero_rounded_positions": bf16_zero_rounded,
                "zero_rounding_rate": (bf16_zero_rounded / bf16_total_elems) if bf16_total_elems else 0.0,
                "eff_to_req_norm_ratio": math.sqrt(bf16_eff_sq / bf16_req_sq) if bf16_req_sq > 0 else 1.0,
            }

        return {
            "scores": scores.cpu().numpy(),
            "attn_layers": attn_layers_summary,
            "bf16_stats": bf16_stats,
        }
