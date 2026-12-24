"""Fast MiniFrontRouter (~3 ms pre-router + state_keys pre-filter) and DraftSpeculator interface.

Provides:
  - `MiniFrontRouter`: wraps a `MiniEncoder` checkpoint + modular `CODIRT03` multi-prototype table
    (loaded from `.codirouter` binary OR constructed from per-branch prototype arrays with zero
    cross-class coupling) to pre-route prompts in ~1-3 ms and pre-filter large JSON state blocks
    before the main model prefills.
  - `DraftSpeculator` / `LinearMtpSpeculator`: lightweight speculative drafting interface
    compatible with `CodiRuntime.verify_tokens([cur] + draft)` for EAGLE / 1-layer MTP heads.
"""
from __future__ import annotations

import re
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from .engine import Codirt03Table, _load_codirt03_table, _score_codirt03_table
from .state_filter import filter_state_for_branch, rebuild_user_turn, split_state_and_intent

_USER_TURN_RE = re.compile(r"(<\|im_start\|>user\n)(.*?)(<\|im_end\|>)", flags=re.S)


def _normalize_prototypes(arr: np.ndarray, hidden_size: int | None = None) -> np.ndarray:
    p = np.asarray(arr, dtype=np.float32)
    if p.ndim == 1:
        p = p[None, :]
    if p.ndim != 2 or p.shape[0] == 0:
        raise ValueError(f"Expected 1D [D] or 2D [M, D] prototypes, got shape {p.shape}")
    if hidden_size is not None and p.shape[1] != hidden_size:
        raise ValueError(f"Prototype dim {p.shape[1]} != expected hidden_size {hidden_size}")
    norms = np.linalg.norm(p, axis=1, keepdims=True) + 1e-8
    return (p / norms).astype(np.float32)


def build_codirt03_table_from_dict(
    prototypes_by_branch: Mapping[str, np.ndarray],
    *,
    tau: float = 20.0,
    temperature: float = 1.0,
    parent: str = "",
    route_layer: int = 0,
) -> Codirt03Table:
    """Build a modular `Codirt03Table` directly from per-branch prototype arrays (zero coupling)."""
    if not prototypes_by_branch:
        raise ValueError("prototypes_by_branch must contain at least one class")

    classes: list[str] = []
    proto_blocks: list[np.ndarray] = []
    cid_blocks: list[np.ndarray] = []
    hidden_size: int | None = None

    for idx, (branch, raw_p) in enumerate(prototypes_by_branch.items()):
        p_unit = _normalize_prototypes(raw_p, hidden_size=hidden_size)
        hidden_size = int(p_unit.shape[1])
        classes.append(str(branch))
        proto_blocks.append(p_unit * float(tau))
        cid_blocks.append(np.full((p_unit.shape[0],), idx, dtype=np.int32))

    assert hidden_size is not None
    protos_scaled = np.concatenate(proto_blocks, axis=0).astype(np.float32)
    cids = np.concatenate(cid_blocks, axis=0).astype(np.int32)
    return Codirt03Table(
        classes=classes,
        parent=str(parent),
        hidden_size=hidden_size,
        prototypes_scaled=protos_scaled,
        proto_class_ids=cids,
        proto_bias=np.zeros((protos_scaled.shape[0],), dtype=np.float32),
        class_bias=np.zeros((len(classes),), dtype=np.float32),
        temperature=float(temperature) if float(temperature) > 0.0 else 1.0,
        route_layer=int(route_layer),
        tau=float(tau),
    )


def _extract_encode_text(prompt_text: str) -> str:
    """Extract clean user intent for the MiniEncoder without truncating on large JSON state blocks."""
    m = _USER_TURN_RE.search(prompt_text)
    user_body = m.group(2) if m else prompt_text
    state, _label, intent = split_state_and_intent(user_body)
    if state is not None and intent.strip():
        return intent.strip()
    return user_body.strip() or prompt_text


def _filter_prompt_state(
    prompt_text: str,
    branch: str,
    state_keys_map: Mapping[str, list[str]],
) -> str:
    """Filter leading JSON state block in `prompt_text` (raw or ChatML) for `branch`."""
    explicit_keys = state_keys_map.get(branch, ())
    m = _USER_TURN_RE.search(prompt_text)
    if m:
        user_body = m.group(2)
        state, label, intent = split_state_and_intent(user_body)
        if state is None:
            return prompt_text
        filtered = filter_state_for_branch(state, branch, explicit_keys=explicit_keys)
        new_body = rebuild_user_turn(filtered, label, intent)
        return prompt_text[: m.start(2)] + new_body + prompt_text[m.end(2) :]

    state, label, intent = split_state_and_intent(prompt_text)
    if state is None:
        return prompt_text
    filtered = filter_state_for_branch(state, branch, explicit_keys=explicit_keys)
    return rebuild_user_turn(filtered, label, intent)


def _load_mini_encoder_checkpoint(
    ckpt_path: str | Path,
    *,
    tokenizer_id: str | None = None,
    tokenizer: Any | None = None,
    device: str = "cpu",
) -> Any:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from tools.train.mini_encoder import MiniEncoder  # type: ignore

    return MiniEncoder.load(ckpt_path, tokenizer_id=tokenizer_id, device=device, tokenizer=tokenizer)


class MiniFrontRouter:
    """~1-3 ms modular pre-router wrapping `MiniEncoder` + `CODIRT03` multi-prototype table.

    Every branch owns its independent prototype cluster(s) with zero cross-class weight coupling,
    supporting O(1) hot-plug via `add_branch` / `remove_branch` and automatic JSON state filtering
    before the main model prefills.
    """

    def __init__(
        self,
        encoder: Any,
        *,
        router_path: str | Path | None = None,
        table: Codirt03Table | None = None,
        prototypes_by_branch: Mapping[str, np.ndarray] | None = None,
        tau: float = 20.0,
        temperature: float = 1.0,
        max_len: int | None = None,
        tokenizer_id: str | None = None,
        tokenizer: Any | None = None,
        device: str = "cpu",
    ) -> None:
        if isinstance(encoder, (str, Path)):
            self.encoder = _load_mini_encoder_checkpoint(
                encoder,
                tokenizer_id=tokenizer_id,
                tokenizer=tokenizer,
                device=device,
            )
        else:
            self.encoder = encoder

        self.max_len = max_len
        if table is not None:
            self.table = table
        elif router_path is not None:
            self.table = _load_codirt03_table(router_path)
        elif prototypes_by_branch is not None:
            self.table = build_codirt03_table_from_dict(
                prototypes_by_branch,
                tau=tau,
                temperature=temperature,
            )
        else:
            raise ValueError("Provide one of router_path, table, or prototypes_by_branch")

    @property
    def classes(self) -> list[str]:
        return list(self.table.classes)

    def add_branch(
        self,
        branch_name: str,
        prototypes: np.ndarray,
        *,
        proto_bias: Optional[np.ndarray] = None,
        class_bias: float = 0.0,
    ) -> None:
        """Hot-plug (or replace) a single branch's prototypes without touching any other class."""
        bname = str(branch_name).strip()
        if not bname:
            raise ValueError("branch_name must be non-empty")
        if bname in self.table.classes:
            self.remove_branch(bname)

        p_unit = _normalize_prototypes(prototypes, hidden_size=self.table.hidden_size)
        p_scaled = (p_unit * float(self.table.tau)).astype(np.float32)
        new_cid = len(self.table.classes)
        cids_new = np.full((p_scaled.shape[0],), new_cid, dtype=np.int32)
        pb_new = (
            np.zeros((p_scaled.shape[0],), dtype=np.float32)
            if proto_bias is None
            else np.asarray(proto_bias, dtype=np.float32).reshape(p_scaled.shape[0])
        )

        self.table = Codirt03Table(
            classes=[*self.table.classes, bname],
            parent=self.table.parent,
            hidden_size=self.table.hidden_size,
            prototypes_scaled=np.concatenate([self.table.prototypes_scaled, p_scaled], axis=0),
            proto_class_ids=np.concatenate([self.table.proto_class_ids, cids_new], axis=0),
            proto_bias=np.concatenate([self.table.proto_bias, pb_new], axis=0),
            class_bias=np.concatenate([self.table.class_bias, np.array([float(class_bias)], dtype=np.float32)], axis=0),
            temperature=self.table.temperature,
            route_layer=self.table.route_layer,
            tau=self.table.tau,
            sign_seed=self.table.sign_seed,
        )

    def remove_branch(self, branch_name: str) -> bool:
        """Hot-unplug a branch without retraining or modifying remaining classes."""
        bname = str(branch_name)
        if bname not in self.table.classes:
            return False
        rm_idx = self.table.classes.index(bname)
        keep_mask = self.table.proto_class_ids != rm_idx
        new_cids = self.table.proto_class_ids[keep_mask].copy()
        new_cids[new_cids > rm_idx] -= 1
        new_classes = [c for i, c in enumerate(self.table.classes) if i != rm_idx]
        new_cb = np.delete(self.table.class_bias, rm_idx).astype(np.float32)

        self.table = Codirt03Table(
            classes=new_classes,
            parent=self.table.parent,
            hidden_size=self.table.hidden_size,
            prototypes_scaled=self.table.prototypes_scaled[keep_mask].copy(),
            proto_class_ids=new_cids,
            proto_bias=self.table.proto_bias[keep_mask].copy(),
            class_bias=new_cb,
            temperature=self.table.temperature,
            route_layer=self.table.route_layer,
            tau=self.table.tau,
            sign_seed=self.table.sign_seed,
        )
        return True

    def pre_route(
        self,
        prompt_text: str,
        *,
        margin_tau: float = 0.65,
        state_keys_map: Optional[dict[str, list[str]]] = None,
    ) -> dict[str, Any]:
        """Pre-route `prompt_text` via `MiniEncoder` + `CODIRT03` and optionally pre-filter JSON state.

        Returns:
            `{branch, confidence, margin, confident, prose_score, filtered_prompt, latency_ms}`
        """
        t0 = time.perf_counter()
        enc_text = _extract_encode_text(prompt_text)
        z = self.encoder.encode_prompts([enc_text], batch_size=1, max_len=self.max_len)[0]
        probs = _score_codirt03_table(self.table, z)

        order = np.argsort(-probs)
        top1_idx = int(order[0])
        top1_p = float(probs[top1_idx])
        top2_p = float(probs[int(order[1])]) if len(order) >= 2 else 0.0
        margin = float(top1_p - top2_p)

        branch = self.table.classes[top1_idx]
        prose_idx = self.table.classes.index("prose") if "prose" in self.table.classes else -1
        prose_score = float(probs[prose_idx]) if prose_idx >= 0 else 0.0
        confident = bool(margin >= float(margin_tau))

        filtered_prompt: Optional[str] = None
        if confident and branch != "prose" and state_keys_map is not None:
            filtered_prompt = _filter_prompt_state(prompt_text, branch, state_keys_map)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "branch": branch,
            "confidence": top1_p,
            "margin": margin,
            "confident": confident,
            "prose_score": prose_score,
            "filtered_prompt": filtered_prompt,
            "latency_ms": latency_ms,
        }


class DraftSpeculator(ABC):
    """Abstract interface for speculative draft proposers compatible with `CodiRuntime.verify_tokens`."""

    @abstractmethod
    def propose_draft(
        self,
        hidden_z: np.ndarray,
        last_token_id: int,
        max_draft: int = 4,
    ) -> list[int]:
        """Propose up to `max_draft` candidate continuation token IDs from `(hidden_z, last_token_id)`."""


class LinearMtpSpeculator(DraftSpeculator):
    """Lightweight 1-layer linear/autoregressive MTP draft head for speculative decoding.

    Compatible with `CodiRuntime.verify_tokens([cur_token] + speculator.propose_draft(z, cur_token))`.
    """

    def __init__(
        self,
        lm_head: np.ndarray,
        *,
        step_proj: Optional[np.ndarray] = None,
        token_embed: Optional[np.ndarray] = None,
        active_to_orig: Optional[np.ndarray] = None,
        eos_ids: Optional[set[int]] = None,
    ) -> None:
        self.lm_head = np.asarray(lm_head, dtype=np.float32)
        if self.lm_head.ndim != 2:
            raise ValueError(f"lm_head must be 2D [V, D], got {self.lm_head.shape}")
        self.vocab_size, self.hidden_size = int(self.lm_head.shape[0]), int(self.lm_head.shape[1])

        self.step_proj = None
        if step_proj is not None:
            sp = np.asarray(step_proj, dtype=np.float32)
            if sp.shape != (self.hidden_size, self.hidden_size):
                raise ValueError(f"step_proj shape {sp.shape} != ({self.hidden_size}, {self.hidden_size})")
            self.step_proj = sp

        self.token_embed = None
        if token_embed is not None:
            te = np.asarray(token_embed, dtype=np.float32)
            if te.ndim != 2 or te.shape[1] != self.hidden_size:
                raise ValueError(f"token_embed shape {te.shape} incompatible with hidden_size={self.hidden_size}")
            self.token_embed = te

        self.active_to_orig = (
            np.asarray(active_to_orig, dtype=np.int64).reshape(-1) if active_to_orig is not None else None
        )
        self.eos_ids = set(eos_ids) if eos_ids is not None else set()

    def propose_draft(
        self,
        hidden_z: np.ndarray,
        last_token_id: int,
        max_draft: int = 4,
    ) -> list[int]:
        if max_draft <= 0:
            return []
        h = np.asarray(hidden_z, dtype=np.float32).reshape(-1)
        if h.shape[0] != self.hidden_size:
            raise ValueError(f"hidden_z dim {h.shape[0]} != hidden_size {self.hidden_size}")

        draft: list[int] = []
        cur_tok = int(last_token_id)
        for _ in range(int(max_draft)):
            if self.token_embed is not None and 0 <= cur_tok < self.token_embed.shape[0]:
                h = 0.5 * (h + self.token_embed[cur_tok])
            if self.step_proj is not None:
                h = self.step_proj @ h
            logits = self.lm_head @ h
            act_id = int(np.argmax(logits))
            tok_id = int(self.active_to_orig[act_id]) if self.active_to_orig is not None else act_id
            draft.append(tok_id)
            if tok_id in self.eos_ids:
                break
            cur_tok = act_id
        return draft
