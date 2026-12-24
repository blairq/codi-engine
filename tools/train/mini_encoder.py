#!/usr/bin/env python3
"""Model-Coupled Mini-Encoder (#30) for fast latent distillation and active corpus filtering.

Couples directly to any ``.bacodi`` base model via its pruned ``active_vocab``
(``act_to_orig`` / ``orig_to_act``) and SVD-projected ``embed_tokens`` geometry,
distilling the base model's post-CODI latent vector ``z_K`` into a compact (~25-30 MiB)
2-layer bidirectional Transformer + SwiGLU encoder with learned attention pooling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure codi_dev is importable when invoked as a standalone script
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from codi_dev.format_io import BacodiFile  # noqa: E402
from codi_dev.quant import unpack_tensor  # noqa: E402

CHECKPOINT_FORMAT = "codi_mini_encoder_v1"


def _tp(msg: str, enabled: bool = True) -> None:
    if enabled:
        print(f"@@TP {msg}", flush=True)


def _resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


# ---------------------------------------------------------------------------
# NoOOV BPE Subword Encoder against pruned active_vocab
# ---------------------------------------------------------------------------


class NoOOVEncoder:
    """Maps arbitrary text to active vocabulary IDs in ``[0, V_act)`` with 0 UNKs.

    If a tokenizer token is pruned from ``active_vocab`` (``orig_to_act[tid] < 0``),
    it cleanly decomposes the token via leading-space stripping, character fallback,
    and deterministic UTF-8 byte fallback so every input token maps to valid active IDs.
    """

    def __init__(
        self,
        act_to_orig: np.ndarray,
        orig_to_act: np.ndarray | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.act_to_orig = np.asarray(act_to_orig, dtype=np.uint32)
        self.vocab_size = int(self.act_to_orig.size)
        if self.vocab_size <= 0:
            raise ValueError("act_to_orig must be non-empty")

        if orig_to_act is not None:
            self.orig_to_act = np.asarray(orig_to_act, dtype=np.int32)
        else:
            full_v = int(self.act_to_orig.max()) + 1
            o2a = np.full(full_v, -1, dtype=np.int32)
            o2a[self.act_to_orig] = np.arange(self.vocab_size, dtype=np.int32)
            self.orig_to_act = o2a

        self.tokenizer = tokenizer
        self._oov_cache: dict[int, tuple[int, ...]] = {}
        self._char_cache: dict[str, tuple[int, ...]] = {}
        self._fallback_id = 0

    def _map_orig_id(self, orig_id: int) -> int:
        if 0 <= orig_id < self.orig_to_act.size:
            return int(self.orig_to_act[orig_id])
        return -1

    def _encode_raw_bytes(self, text: str) -> tuple[int, ...]:
        data = text.encode("utf-8", errors="replace")
        if not data:
            return (self._fallback_id,)
        return tuple(int(b) % self.vocab_size for b in data)

    def _encode_char_fallback(self, ch: str) -> tuple[int, ...]:
        cached = self._char_cache.get(ch)
        if cached is not None:
            return cached

        res: tuple[int, ...] = ()
        if self.tokenizer is not None:
            # Try direct character, then leading-space variant
            for variant in (ch, f" {ch}"):
                ids = self.tokenizer.encode(variant, add_special_tokens=False)
                mapped = [self._map_orig_id(int(i)) for i in ids]
                if mapped and all(m >= 0 for m in mapped):
                    res = tuple(mapped)
                    break

        if not res:
            res = self._encode_raw_bytes(ch)

        self._char_cache[ch] = res
        return res

    def _decompose_oov_token(self, orig_id: int) -> tuple[int, ...]:
        cached = self._oov_cache.get(orig_id)
        if cached is not None:
            return cached

        if self.tokenizer is None:
            out = (int(orig_id) % self.vocab_size,)
            self._oov_cache[orig_id] = out
            return out

        piece = self.tokenizer.decode([orig_id], skip_special_tokens=False)
        if not piece:
            out = (self._fallback_id,)
            self._oov_cache[orig_id] = out
            return out

        # 1. Try leading-space split (common in BPE when space-prefixed word was pruned)
        out_ids: list[int] = []
        if len(piece) > 1 and piece[0].isspace():
            parts = [piece[0], piece[1:]]
        else:
            parts = [piece]

        for part in parts:
            sub_ids = self.tokenizer.encode(part, add_special_tokens=False)
            if len(sub_ids) == 1 and int(sub_ids[0]) == orig_id:
                # Could not split further with tokenizer -> character fallback
                for ch in part:
                    out_ids.extend(self._encode_char_fallback(ch))
            else:
                for sid in sub_ids:
                    act = self._map_orig_id(int(sid))
                    if act >= 0:
                        out_ids.append(act)
                    else:
                        sub_piece = self.tokenizer.decode([int(sid)], skip_special_tokens=False)
                        if sub_piece and sub_piece != part:
                            for ch in sub_piece:
                                out_ids.extend(self._encode_char_fallback(ch))
                        else:
                            out_ids.extend(self._encode_raw_bytes(sub_piece or part))

        if not out_ids:
            out_ids = list(self._encode_raw_bytes(piece))

        out = tuple(out_ids)
        self._oov_cache[orig_id] = out
        return out

    def encode(self, text: str, max_len: int = 256) -> list[int]:
        """Encode ``text`` into active token IDs in ``[0, V_act)`` (0 UNK guaranteed)."""
        if not text:
            return [self._fallback_id]

        if self.tokenizer is None:
            # Byte-level deterministic fallback when running without an HF tokenizer
            ids = list(self._encode_raw_bytes(text)[:max_len])
            return ids if ids else [self._fallback_id]

        orig_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not orig_ids:
            return [self._fallback_id]

        act_ids: list[int] = []
        for oid in orig_ids:
            act = self._map_orig_id(int(oid))
            if act >= 0:
                act_ids.append(act)
            else:
                act_ids.extend(self._decompose_oov_token(int(oid)))
            if len(act_ids) >= max_len:
                break

        if not act_ids:
            return [self._fallback_id]
        return act_ids[:max_len]

    def encode_batch(
        self,
        texts: Sequence[str],
        max_len: int = 256,
        pad_id: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode and dynamically pad a batch of prompts.

        Returns:
            ``(input_ids [B, T] int64, attention_mask [B, T] bool)``
        """
        seqs = [self.encode(t, max_len=max_len) for t in texts]
        batch_max = max((len(s) for s in seqs), default=1)
        batch_max = max(1, min(batch_max, max_len))

        input_ids = torch.full((len(seqs), batch_max), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(seqs), batch_max), dtype=torch.bool)
        for i, seq in enumerate(seqs):
            n = min(len(seq), batch_max)
            input_ids[i, :n] = torch.tensor(seq[:n], dtype=torch.long)
            attention_mask[i, :n] = True
        return input_ids, attention_mask


# ---------------------------------------------------------------------------
# .bacodi Embedding Extraction & Exact SVD Subspace Projection
# ---------------------------------------------------------------------------


def extract_bacodi_embeddings(
    bacodi_path: str | Path,
    *,
    verify_sha256: bool = False,
) -> dict[str, Any]:
    """Read ``embed_tokens``, ``act_to_orig``, ``orig_to_act``, and dims from ``.bacodi``."""
    path = Path(bacodi_path)
    with BacodiFile(path, verify_sha256=verify_sha256) as bf:
        if not bf.has_tensor("embed_tokens"):
            raise ValueError(f".bacodi missing 'embed_tokens' tensor: {path}")
        entry = bf.get_entry("embed_tokens")
        raw = bf.get_tensor_view("embed_tokens", verify_hash=False)
        scale_raw = bf.get_scale_view("embed_tokens", verify_hash=False)
        try:
            embed_matrix = unpack_tensor(raw, scale_raw, entry.logical_shape(), entry.dtype).clone()
        finally:
            raw.release()
            if scale_raw is not None:
                scale_raw.release()
        if embed_matrix.ndim != 2:
            raise ValueError(f"Expected 2D embed_tokens, got shape={tuple(embed_matrix.shape)}")

        v_act, hidden_size = int(embed_matrix.shape[0]), int(embed_matrix.shape[1])
        if bf.vocab is not None:
            act_to_orig = bf.vocab.act_to_orig.copy()
            orig_to_act = bf.vocab.orig_to_act.copy()
            full_vocab_size = int(bf.vocab.full_vocab_size)
        else:
            act_to_orig = np.arange(v_act, dtype=np.uint32)
            orig_to_act = np.arange(v_act, dtype=np.int32)
            full_vocab_size = v_act

        header_sha = bf.header.header_and_dir_sha256.hex()

    return {
        "embed_matrix": embed_matrix,  # float32 [V_act, D]
        "vocab_size": v_act,
        "hidden_size": hidden_size,
        "full_vocab_size": full_vocab_size,
        "act_to_orig": act_to_orig,
        "orig_to_act": orig_to_act,
        "base_fingerprint_sha256": header_sha,
    }


@torch.no_grad()
def project_embeddings_svd(
    embed_matrix: torch.Tensor | np.ndarray,
    d_mini: int,
    *,
    device: str | torch.device = "auto",
    chunk_rows: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact top-``d_mini`` right singular vectors of ``embed_matrix [V_act, D]``.

    Uses chunked Gram accumulation ``G = E^T E`` (``[D, D]``) followed by symmetric
    eigendecomposition so memory stays low even for large vocabularies.

    Returns:
        ``(embed_proj [V_act, d_mini], V_svd [D, d_mini])`` in float32 on CPU.
    """
    if isinstance(embed_matrix, np.ndarray):
        E = torch.from_numpy(embed_matrix)
    else:
        E = embed_matrix
    E = E.detach().to(dtype=torch.float32, device="cpu")
    v_act, hidden_size = E.shape
    dev = _resolve_device(device)

    k = min(d_mini, hidden_size)
    gram = torch.zeros((hidden_size, hidden_size), dtype=torch.float32, device=dev)
    for start in range(0, v_act, chunk_rows):
        blk = E[start : start + chunk_rows].to(device=dev, dtype=torch.float32)
        gram.addmm_(blk.T, blk)

    # Symmetric eigendecomposition returns ascending eigenvalues
    _, evecs = torch.linalg.eigh(gram)
    v_top = evecs[:, -k:].flip(dims=[1]).contiguous()  # [D, k]

    if k < d_mini:
        pad = torch.zeros((hidden_size, d_mini - k), dtype=torch.float32, device=dev)
        v_svd = torch.cat([v_top, pad], dim=1)
    else:
        v_svd = v_top

    # Project E @ V_svd in chunks
    embed_proj = torch.empty((v_act, d_mini), dtype=torch.float32, device="cpu")
    for start in range(0, v_act, chunk_rows):
        blk = E[start : start + chunk_rows].to(device=dev, dtype=torch.float32)
        embed_proj[start : start + chunk_rows] = (blk @ v_svd).cpu()

    return embed_proj, v_svd.cpu()


# ---------------------------------------------------------------------------
# MiniEncoder Architecture
# ---------------------------------------------------------------------------


@dataclass
class MiniEncoderConfig:
    vocab_size: int
    hidden_size: int
    d_mini: int = 256
    n_layers: int = 2
    n_heads: int = 4
    ffn_dim: int = 640
    max_len: int = 256
    dropout: float = 0.05
    freeze_embed: bool = False
    normalize_output: bool = True
    base_fingerprint_sha256: str = ""
    tokenizer_id: str = ""

    def __post_init__(self) -> None:
        if self.d_mini % self.n_heads != 0:
            raise ValueError(f"d_mini ({self.d_mini}) must be divisible by n_heads ({self.n_heads})")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


class MiniTransformerBlock(nn.Module):
    """Pre-RMSNorm bidirectional self-attention + SwiGLU FFN block."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = dropout
        self.resid_drop = nn.Dropout(dropout)

        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        # attn_mask: [B, 1, 1, T] bool (True = keep, False = mask) or None
        b, t, c = x.shape
        h = self.attn_norm(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        x = x + self.resid_drop(self.o_proj(y))
        x = x + self.resid_drop(self.ffn(self.ffn_norm(x)))
        return x


class AttentionPool(nn.Module):
    """Learned masked attention pooling combined with masked mean residual."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.scorer = nn.Linear(d_model, 1, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model], mask: [B, T] bool (True = valid token)
        scores = self.scorer(self.norm(x)).squeeze(-1)  # [B, T]
        scores = scores.masked_fill(~mask, -1e4)
        weights = F.softmax(scores.float(), dim=-1).to(x.dtype)  # [B, T]
        attn_pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)

        mask_f = mask.to(x.dtype).unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pooled = (x * mask_f).sum(dim=1) / denom
        return 0.5 * (attn_pooled + mean_pooled)


class MiniEncoder(nn.Module):
    """Model-coupled compact latent encoder mapping active token IDs -> base latent ``z``."""

    def __init__(
        self,
        config: MiniEncoderConfig,
        *,
        act_to_orig: np.ndarray | None = None,
        orig_to_act: np.ndarray | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_mini)
        self.pos_embed = nn.Embedding(config.max_len, config.d_mini)
        self.embed_drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                MiniTransformerBlock(
                    d_model=config.d_mini,
                    n_heads=config.n_heads,
                    ffn_dim=config.ffn_dim,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_mini)
        self.pool = AttentionPool(config.d_mini)

        # Residual head projecting d_mini -> hidden_size (D)
        self.head_norm = RMSNorm(config.d_mini)
        self.head_mlp = nn.Sequential(
            nn.Linear(config.d_mini, config.d_mini, bias=False),
            nn.SiLU(),
            nn.Linear(config.d_mini, config.d_mini, bias=False),
        )
        self.out_proj = nn.Linear(config.d_mini, config.hidden_size, bias=False)

        self._init_weights()
        if config.freeze_embed:
            self.embed.weight.requires_grad_(False)

        # Vocabulary & NoOOV encoder metadata (non-parameter)
        self.act_to_orig: np.ndarray = (
            np.asarray(act_to_orig, dtype=np.uint32)
            if act_to_orig is not None
            else np.arange(config.vocab_size, dtype=np.uint32)
        )
        if orig_to_act is not None:
            self.orig_to_act = np.asarray(orig_to_act, dtype=np.int32)
        else:
            full_v = int(self.act_to_orig.max()) + 1 if self.act_to_orig.size > 0 else config.vocab_size
            o2a = np.full(full_v, -1, dtype=np.int32)
            o2a[self.act_to_orig] = np.arange(self.act_to_orig.size, dtype=np.int32)
            self.orig_to_act = o2a

        self.no_oov = NoOOVEncoder(self.act_to_orig, self.orig_to_act, tokenizer=tokenizer)

    def _init_weights(self) -> None:
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.01)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        # Near-zero init on residual MLP second linear so out_proj starts cleanly aligned
        nn.init.normal_(self.head_mlp[2].weight, mean=0.0, std=1e-3)

    @torch.no_grad()
    def init_from_base_embeddings(
        self,
        embed_matrix: torch.Tensor | np.ndarray,
        *,
        device: str | torch.device = "auto",
    ) -> None:
        """Initialize ``embed`` and ``out_proj`` from SVD of base ``embed_tokens [V_act, D]``."""
        embed_proj, v_svd = project_embeddings_svd(embed_matrix, self.config.d_mini, device=device)
        if embed_proj.shape != self.embed.weight.shape:
            raise ValueError(
                f"embed_proj shape {tuple(embed_proj.shape)} != embed.weight {tuple(self.embed.weight.shape)}"
            )
        self.embed.weight.copy_(embed_proj.to(device=self.embed.weight.device, dtype=self.embed.weight.dtype))
        # Initialize out_proj [D, d_mini] with V_svd [D, d_mini] so out_proj(E @ V_svd) ≈ E
        self.out_proj.weight.copy_(v_svd.to(device=self.out_proj.weight.device, dtype=self.out_proj.weight.dtype))

    def attach_tokenizer(self, tokenizer: Any | None) -> None:
        self.no_oov = NoOOVEncoder(self.act_to_orig, self.orig_to_act, tokenizer=tokenizer)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass: ``input_ids [B, T]`` -> ``z [B, D]`` (L2-normalized if configured)."""
        b, t = input_ids.shape
        if t > self.config.max_len:
            input_ids = input_ids[:, : self.config.max_len]
            if attention_mask is not None:
                attention_mask = attention_mask[:, : self.config.max_len]
            t = self.config.max_len

        if attention_mask is None:
            mask = torch.ones((b, t), dtype=torch.bool, device=input_ids.device)
        else:
            mask = attention_mask.to(dtype=torch.bool, device=input_ids.device)

        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        x = self.embed(input_ids) + self.pos_embed(pos)
        x = self.embed_drop(x)

        # Expand key mask to [B, 1, 1, T] for SDPA (True = attend)
        sdpa_mask = mask[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, attn_mask=sdpa_mask)

        x = self.final_norm(x)
        pooled = self.pool(x, mask)
        h = self.head_norm(pooled)
        h = h + self.head_mlp(h)
        out = self.out_proj(h)

        if self.config.normalize_output:
            out = F.normalize(out.float(), p=2, dim=-1, eps=1e-6).to(out.dtype)
        return out

    def save(
        self,
        ckpt_path: str | Path,
        *,
        metrics: dict[str, Any] | None = None,
        fp16_weights: bool = True,
    ) -> Path:
        """Save a compact self-contained checkpoint (``.pt``)."""
        path = Path(ckpt_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        sd: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            t = v.detach().cpu()
            if fp16_weights and t.is_floating_point() and t.ndim >= 2:
                t = t.half()
            sd[k] = t

        payload = {
            "format": CHECKPOINT_FORMAT,
            "config": asdict(self.config),
            "state_dict": sd,
            "act_to_orig": np.asarray(self.act_to_orig, dtype=np.uint32),
            "orig_to_act": np.asarray(self.orig_to_act, dtype=np.int32),
            "metrics": dict(metrics or {}),
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(
        cls,
        ckpt_path: str | Path,
        tokenizer_id: str | None = None,
        device: str | torch.device = "auto",
        *,
        tokenizer: Any | None = None,
    ) -> "MiniEncoder":
        """Load a saved ``MiniEncoder`` checkpoint and attach its ``NoOOV`` tokenizer."""
        path = Path(ckpt_path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        fmt = payload.get("format")
        if fmt != CHECKPOINT_FORMAT:
            raise ValueError(f"Unsupported checkpoint format {fmt!r} in {path}")

        cfg = MiniEncoderConfig(**payload["config"])
        tok = tokenizer
        tok_id = tokenizer_id if tokenizer_id is not None else cfg.tokenizer_id
        if tok is None and tok_id:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tok_id)

        model = cls(
            cfg,
            act_to_orig=payload.get("act_to_orig"),
            orig_to_act=payload.get("orig_to_act"),
            tokenizer=tok,
        )
        sd = {k: v.float() if v.is_floating_point() else v for k, v in payload["state_dict"].items()}
        model.load_state_dict(sd, strict=True)
        model.to(_resolve_device(device))
        model.eval()
        model.loaded_metrics = dict(payload.get("metrics", {}))
        return model

    @torch.inference_mode()
    def encode_prompts(
        self,
        prompts: Sequence[str],
        batch_size: int = 128,
        max_len: int | None = None,
    ) -> np.ndarray:
        """Encode prompts into ``[N, D]`` float32 latent vectors."""
        n = len(prompts)
        if n == 0:
            return np.empty((0, self.config.hidden_size), dtype=np.float32)

        was_training = self.training
        self.eval()
        eff_max_len = self.config.max_len if max_len is None else min(int(max_len), self.config.max_len)
        dev = next(self.parameters()).device
        use_amp = dev.type == "cuda"

        out = np.empty((n, self.config.hidden_size), dtype=np.float32)
        for start in range(0, n, batch_size):
            batch_prompts = prompts[start : start + batch_size]
            input_ids, attn_mask = self.no_oov.encode_batch(batch_prompts, max_len=eff_max_len)
            input_ids = input_ids.to(dev, non_blocking=True)
            attn_mask = attn_mask.to(dev, non_blocking=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    z = self(input_ids, attn_mask)
            else:
                z = self(input_ids, attn_mask)
            out[start : start + len(batch_prompts)] = z.float().cpu().numpy()

        if was_training:
            self.train()
        return out


# ---------------------------------------------------------------------------
# Distillation Loss & Trainer
# ---------------------------------------------------------------------------


def distillation_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    mse_weight: float = 0.25,
    infonce_weight: float = 0.05,
    infonce_temp: float = 0.07,
) -> tuple[torch.Tensor, float]:
    """Cosine + normalized MSE + optional in-batch InfoNCE distillation loss."""
    pred_n = F.normalize(pred.float(), p=2, dim=-1, eps=1e-6)
    tgt_n = F.normalize(target.float(), p=2, dim=-1, eps=1e-6)

    cos_sim = (pred_n * tgt_n).sum(dim=-1)
    loss_cos = (1.0 - cos_sim).mean()
    loss_mse = F.mse_loss(pred_n, tgt_n)
    total = loss_cos + mse_weight * loss_mse

    if infonce_weight > 0.0 and pred_n.size(0) > 1:
        logits = (pred_n @ tgt_n.T) / max(infonce_temp, 1e-4)
        labels = torch.arange(pred_n.size(0), device=pred_n.device)
        loss_nce = F.cross_entropy(logits, labels)
        total = total + infonce_weight * loss_nce

    return total, float(cos_sim.mean().item())


def _default_ffn_dim(d_mini: int) -> int:
    # SwiGLU 8/3 expansion rounded to multiple of 64
    raw = int(round(d_mini * 8.0 / 3.0))
    return max(64, ((raw + 63) // 64) * 64)


def train_mini_encoder(
    prompts: Sequence[str],
    target_latents: np.ndarray | torch.Tensor,
    *,
    bacodi_path: str | Path | None = None,
    embed_matrix: torch.Tensor | np.ndarray | None = None,
    act_to_orig: np.ndarray | None = None,
    orig_to_act: np.ndarray | None = None,
    tokenizer: Any | None = None,
    tokenizer_id: str = "",
    output_path: str | Path | None = None,
    d_mini: int = 256,
    n_layers: int = 2,
    n_heads: int = 4,
    ffn_dim: int | None = None,
    max_len: int = 256,
    dropout: float = 0.05,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    mse_weight: float = 0.25,
    infonce_weight: float = 0.05,
    infonce_temp: float = 0.07,
    val_fraction: float = 0.1,
    seed: int = 42,
    device: str | torch.device = "auto",
    freeze_embed: bool = False,
    emit_tp: bool = True,
) -> tuple[MiniEncoder, dict[str, Any]]:
    """Distill a ``MiniEncoder`` to predict base ``.bacodi`` post-CODI latents."""
    n = len(prompts)
    if n < 2:
        raise ValueError(f"Need at least 2 prompts to train MiniEncoder, got {n}")

    tgt_np = (
        target_latents.detach().cpu().float().numpy()
        if isinstance(target_latents, torch.Tensor)
        else np.asarray(target_latents, dtype=np.float32)
    )
    if tgt_np.ndim != 2 or tgt_np.shape[0] != n:
        raise ValueError(f"target_latents shape {tgt_np.shape} incompatible with {n} prompts")
    hidden_size = int(tgt_np.shape[1])

    _tp("pasos=preparar_mini,destilar_mini,guardar_mini", enabled=emit_tp)
    _tp('fase=preparar_mini detalle="Extrayendo embeddings y preparando dataset"', enabled=emit_tp)
    _tp('hecho=0 total=3 unidad=pasos detalle="Cargando geometria base"', enabled=emit_tp)

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = _resolve_device(device)

    base_fp = ""
    if bacodi_path is not None:
        info = extract_bacodi_embeddings(bacodi_path)
        embed_matrix = info["embed_matrix"]
        act_to_orig = info["act_to_orig"]
        orig_to_act = info["orig_to_act"]
        base_fp = info["base_fingerprint_sha256"]
        if info["hidden_size"] != hidden_size:
            raise ValueError(
                f".bacodi hidden_size ({info['hidden_size']}) != target_latents dim ({hidden_size})"
            )

    if tokenizer is None and tokenizer_id:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)

    if embed_matrix is not None:
        vocab_size = int(embed_matrix.shape[0])
    elif act_to_orig is not None:
        vocab_size = int(len(act_to_orig))
    else:
        vocab_size = 256  # Pure byte-level fallback vocabulary

    _tp('hecho=1 total=3 unidad=pasos detalle="Inicializando MiniEncoder con SVD"', enabled=emit_tp)
    cfg = MiniEncoderConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        d_mini=d_mini,
        n_layers=n_layers,
        n_heads=n_heads,
        ffn_dim=ffn_dim if ffn_dim is not None else _default_ffn_dim(d_mini),
        max_len=max_len,
        dropout=dropout,
        freeze_embed=freeze_embed,
        normalize_output=True,
        base_fingerprint_sha256=base_fp,
        tokenizer_id=tokenizer_id,
    )
    model = MiniEncoder(cfg, act_to_orig=act_to_orig, orig_to_act=orig_to_act, tokenizer=tokenizer)
    if embed_matrix is not None:
        model.init_from_base_embeddings(embed_matrix, device=dev)
    model.to(dev)

    _tp('hecho=2 total=3 unidad=pasos detalle="Tokenizando prompts NoOOV"', enabled=emit_tp)
    all_seqs = [model.no_oov.encode(p, max_len=max_len) for p in prompts]

    # Deterministic train/val split
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(round(n * val_fraction))) if n >= 4 and val_fraction > 0 else 0
    if n_val >= n:
        n_val = max(0, n - 1)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:] if n_val > 0 else perm

    tgt_tensor = torch.from_numpy(np.ascontiguousarray(tgt_np, dtype=np.float32))

    def _collate(indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seqs = [all_seqs[int(i)] for i in indices]
        t_max = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), t_max), dtype=torch.long)
        mask = torch.zeros((len(seqs), t_max), dtype=torch.bool)
        for row_i, s in enumerate(seqs):
            ids[row_i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[row_i, : len(s)] = True
        y = tgt_tensor[indices]
        return ids, mask, y

    _tp('hecho=3 total=3 unidad=pasos detalle="Dataset listo"', enabled=emit_tp)

    # Distillation loop
    _tp(f'fase=destilar_mini detalle="Destilando MiniEncoder ({epochs} epocas)"', enabled=emit_tp)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_val_cos = -2.0
    best_state: dict[str, torch.Tensor] | None = None
    last_train_cos = 0.0
    last_train_loss = 0.0
    history: list[dict[str, float]] = []

    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for ep in range(1, epochs + 1):
        model.train()
        ep_perm = rng.permutation(train_idx)
        ep_loss_sum = 0.0
        ep_cos_sum = 0.0
        ep_count = 0

        for start in range(0, len(ep_perm), batch_size):
            b_idx = ep_perm[start : start + batch_size]
            ids, mask, y = _collate(b_idx)
            ids = ids.to(dev, non_blocking=True)
            mask = mask.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    pred = model(ids, mask)
                    loss, batch_cos = distillation_loss(
                        pred,
                        y,
                        mse_weight=mse_weight,
                        infonce_weight=infonce_weight,
                        infonce_temp=infonce_temp,
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(ids, mask)
                loss, batch_cos = distillation_loss(
                    pred,
                    y,
                    mse_weight=mse_weight,
                    infonce_weight=infonce_weight,
                    infonce_temp=infonce_temp,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()

            bs = len(b_idx)
            ep_loss_sum += float(loss.item()) * bs
            ep_cos_sum += batch_cos * bs
            ep_count += bs

        scheduler.step()
        last_train_loss = ep_loss_sum / max(1, ep_count)
        last_train_cos = ep_cos_sum / max(1, ep_count)

        # Validation
        eval_indices = val_idx if len(val_idx) > 0 else train_idx
        model.eval()
        val_cos_sum = 0.0
        val_count = 0
        with torch.inference_mode():
            for start in range(0, len(eval_indices), batch_size):
                b_idx = eval_indices[start : start + batch_size]
                ids, mask, y = _collate(b_idx)
                ids = ids.to(dev, non_blocking=True)
                mask = mask.to(dev, non_blocking=True)
                y = y.to(dev, non_blocking=True)
                pred = model(ids, mask)
                pred_n = F.normalize(pred.float(), p=2, dim=-1, eps=1e-6)
                y_n = F.normalize(y.float(), p=2, dim=-1, eps=1e-6)
                val_cos_sum += float((pred_n * y_n).sum(dim=-1).sum().item())
                val_count += len(b_idx)
        val_cos = val_cos_sum / max(1, val_count)

        history.append(
            {
                "epoch": float(ep),
                "train_loss": last_train_loss,
                "train_cos": last_train_cos,
                "val_cos": val_cos,
            }
        )
        if val_cos >= best_val_cos:
            best_val_cos = val_cos
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        _tp(
            f'hecho={ep} total={epochs} unidad=epocas detalle="loss={last_train_loss:.4f} val_cos={val_cos:.4f}"',
            enabled=emit_tp,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(dev)
    model.eval()

    # Measure inference throughput
    bench_prompts = list(prompts[: min(n, max(64, batch_size))])
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = model.encode_prompts(bench_prompts, batch_size=max(batch_size, 128), max_len=max_len)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    throughput = len(bench_prompts) / elapsed

    metrics: dict[str, Any] = {
        "val_cos": float(best_val_cos),
        "train_cos": float(last_train_cos),
        "train_loss": float(last_train_loss),
        "throughput_prompts_per_s": float(throughput),
        "epochs": int(epochs),
        "num_train": int(len(train_idx)),
        "num_val": int(len(val_idx)),
        "d_mini": int(d_mini),
        "hidden_size": int(hidden_size),
        "vocab_size": int(vocab_size),
        "device": str(dev),
        "history": history,
    }

    _tp('fase=guardar_mini detalle="Guardando checkpoint MiniEncoder"', enabled=emit_tp)
    if output_path is not None:
        saved = model.save(output_path, metrics=metrics, fp16_weights=True)
        metrics["checkpoint_path"] = str(saved)
        metrics["checkpoint_bytes"] = int(saved.stat().st_size)
        _tp(
            f'hecho=1 total=1 unidad=archivos detalle="{saved.name} ({metrics["checkpoint_bytes"] / 1048576:.2f} MiB)"',
            enabled=emit_tp,
        )
    else:
        _tp('hecho=1 total=1 unidad=archivos detalle="en memoria (sin output_path)"', enabled=emit_tp)

    return model, metrics


# ---------------------------------------------------------------------------
# Online Corpus-Factory Active Filtering Helper
# ---------------------------------------------------------------------------


def _extract_row_prompt(row: dict[str, Any], prompt_key: str = "prompt") -> str:
    if prompt_key in row and isinstance(row[prompt_key], str):
        return row[prompt_key]
    for fallback_key in ("text", "input", "query", "user"):
        val = row.get(fallback_key)
        if isinstance(val, str):
            return val
    msgs = row.get("messages")
    if isinstance(msgs, list):
        parts = [str(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        if parts:
            return "\n".join(parts)
    raise KeyError(f"Could not extract prompt text from row using key={prompt_key!r}")


def _l2_normalize_np(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, 1e-8)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def filter_online_corpus_examples(
    mini_enc: MiniEncoder,
    rows: Sequence[dict[str, Any]],
    *,
    existing_latents: np.ndarray | None = None,
    dedup_cos_threshold: float = 0.97,
    branch_prototypes: dict[str, np.ndarray] | None = None,
    target_branch: str | None = None,
    min_margin: float = 0.0,
    prompt_key: str = "prompt",
    batch_size: int = 128,
    max_len: int = 256,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter candidate corpus rows for active latent coverage and branch separability.

    1. Encodes all candidate rows with ``mini_enc``.
    2. Rejects near-duplicates whose cosine similarity against ``existing_latents``
       or already-accepted candidates is ``>= dedup_cos_threshold``.
    3. Optionally rejects cross-branch collisions where
       ``cos(z, proto[target_branch]) - max_{b != target_branch} cos(z, proto[b]) < min_margin``.

    Returns:
        ``(kept_rows, stats)``
    """
    total = len(rows)
    if total == 0:
        return [], {
            "total_candidates": 0,
            "kept": 0,
            "rejected_dedup": 0,
            "rejected_collision": 0,
            "dedup_cos_threshold": float(dedup_cos_threshold),
            "min_margin": float(min_margin),
            "kept_indices": [],
            "rejected_dedup_indices": [],
            "rejected_collision_indices": [],
        }

    prompts = [_extract_row_prompt(r, prompt_key=prompt_key) for r in rows]
    cand_z = _l2_normalize_np(mini_enc.encode_prompts(prompts, batch_size=batch_size, max_len=max_len))

    # Prepare branch prototype matrix if requested
    check_branch = (
        branch_prototypes is not None
        and target_branch is not None
        and target_branch in branch_prototypes
        and len(branch_prototypes) >= 2
    )
    target_proto: np.ndarray | None = None
    other_protos: np.ndarray | None = None
    if check_branch:
        assert branch_prototypes is not None and target_branch is not None
        target_proto = _l2_normalize_np(branch_prototypes[target_branch])
        others = [_l2_normalize_np(v) for k, v in branch_prototypes.items() if k != target_branch]
        other_protos = np.stack(others, axis=0)  # [B-1, D]

    # Active pool of unit vectors for deduplication
    pool_chunks: list[np.ndarray] = []
    if existing_latents is not None and len(existing_latents) > 0:
        pool_chunks.append(_l2_normalize_np(existing_latents))

    kept_rows: list[dict[str, Any]] = []
    kept_indices: list[int] = []
    rejected_dedup_indices: list[int] = []
    rejected_collision_indices: list[int] = []
    accepted_vecs: list[np.ndarray] = []
    margins: list[float] = []

    base_pool = np.concatenate(pool_chunks, axis=0) if pool_chunks else None

    for idx in range(total):
        z = cand_z[idx]  # [D]

        # 1. Cross-branch collision check first (cheaper and semantically distinct)
        if check_branch and target_proto is not None and other_protos is not None:
            sim_target = float(np.dot(z, target_proto))
            sim_other = float(np.max(other_protos @ z))
            margin = sim_target - sim_other
            if margin < min_margin:
                rejected_collision_indices.append(idx)
                continue
            margins.append(margin)

        # 2. Near-duplicate check against existing pool + accepted candidates
        is_dup = False
        if base_pool is not None and base_pool.shape[0] > 0:
            max_sim = float(np.max(base_pool @ z))
            if max_sim >= dedup_cos_threshold:
                is_dup = True
        if not is_dup and accepted_vecs:
            acc_mat = np.asarray(accepted_vecs, dtype=np.float32)
            max_sim_acc = float(np.max(acc_mat @ z))
            if max_sim_acc >= dedup_cos_threshold:
                is_dup = True

        if is_dup:
            rejected_dedup_indices.append(idx)
            continue

        kept_rows.append(rows[idx])
        kept_indices.append(idx)
        accepted_vecs.append(z)

    stats: dict[str, Any] = {
        "total_candidates": total,
        "kept": len(kept_rows),
        "rejected_dedup": len(rejected_dedup_indices),
        "rejected_collision": len(rejected_collision_indices),
        "dedup_cos_threshold": float(dedup_cos_threshold),
        "min_margin": float(min_margin),
        "kept_indices": kept_indices,
        "rejected_dedup_indices": rejected_dedup_indices,
        "rejected_collision_indices": rejected_collision_indices,
    }
    if margins:
        stats["mean_margin"] = float(np.mean(margins))
    return kept_rows, stats


# ---------------------------------------------------------------------------
# CLI Helpers & Entrypoint
# ---------------------------------------------------------------------------


def _load_prompts_file(path: Path, prompt_key: str = "prompt") -> list[str]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        prompts: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompts.append(_extract_row_prompt(obj, prompt_key=prompt_key))
        return prompts
    return [line.strip() for line in text.splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Model-Coupled Mini-Encoder CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Distill a MiniEncoder from .bacodi embeddings and target latents")
    p_train.add_argument("--bacodi", type=Path, default=None, help="Path to base .bacodi model")
    p_train.add_argument("--prompts", type=Path, required=True, help="Path to prompts (.jsonl or .txt)")
    p_train.add_argument("--latents", type=Path, required=True, help="Path to target latents (.npy [N, D])")
    p_train.add_argument("--output", type=Path, required=True, help="Output checkpoint path (.pt)")
    p_train.add_argument("--tokenizer", type=str, default="", help="HF tokenizer path or ID")
    p_train.add_argument("--prompt-key", type=str, default="prompt", help="JSONL key for prompts")
    p_train.add_argument("--d-mini", type=int, default=256)
    p_train.add_argument("--n-layers", type=int, default=2)
    p_train.add_argument("--n-heads", type=int, default=4)
    p_train.add_argument("--max-len", type=int, default=256)
    p_train.add_argument("--epochs", type=int, default=12)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--device", type=str, default="auto")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--freeze-embed", action="store_true")

    p_enc = sub.add_parser("encode", help="Encode prompts to latent vectors (.npy) using a trained MiniEncoder")
    p_enc.add_argument("--checkpoint", type=Path, required=True, help="Path to MiniEncoder .pt checkpoint")
    p_enc.add_argument("--prompts", type=Path, required=True, help="Path to prompts (.jsonl or .txt)")
    p_enc.add_argument("--output", type=Path, required=True, help="Output .npy path")
    p_enc.add_argument("--tokenizer", type=str, default=None, help="Optional HF tokenizer override")
    p_enc.add_argument("--prompt-key", type=str, default="prompt")
    p_enc.add_argument("--batch-size", type=int, default=128)
    p_enc.add_argument("--max-len", type=int, default=256)
    p_enc.add_argument("--device", type=str, default="auto")

    args = parser.parse_args(argv)

    if args.cmd == "train":
        prompts = _load_prompts_file(args.prompts, prompt_key=args.prompt_key)
        latents = np.load(args.latents)
        _, metrics = train_mini_encoder(
            prompts,
            latents,
            bacodi_path=args.bacodi,
            tokenizer_id=args.tokenizer,
            output_path=args.output,
            d_mini=args.d_mini,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            max_len=args.max_len,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            seed=args.seed,
            freeze_embed=args.freeze_embed,
            emit_tp=True,
        )
        print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))
        return 0

    if args.cmd == "encode":
        prompts = _load_prompts_file(args.prompts, prompt_key=args.prompt_key)
        enc = MiniEncoder.load(args.checkpoint, tokenizer_id=args.tokenizer, device=args.device)
        t0 = time.perf_counter()
        vecs = enc.encode_prompts(prompts, batch_size=args.batch_size, max_len=args.max_len)
        elapsed = max(time.perf_counter() - t0, 1e-6)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, vecs)
        print(
            json.dumps(
                {
                    "encoded": int(vecs.shape[0]),
                    "hidden_size": int(vecs.shape[1]) if vecs.ndim == 2 else 0,
                    "throughput_prompts_per_s": float(len(prompts) / elapsed),
                    "output": str(args.output),
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
