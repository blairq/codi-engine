"""Clean-intent routing & post-routing state filtering for large JSON state blocks.

When a user prompt carries a large `Estado: {...}` / `State: {...}` context block
(e.g. 500-1000+ tokens), routing on the clean user intent and then injecting only
the branch-relevant keys of the state reduces prefill cost 5x-10x and avoids
distracting the branch LoRA during parameter extraction.
"""
from __future__ import annotations

import json
import re
from typing import Any, Sequence

_STATE_PREFIX_RE = re.compile(r"^\s*(Estado|State)\s*:\s*([\{\[])", re.IGNORECASE)


def split_state_and_intent(text: str) -> tuple[dict[str, Any] | None, str, str]:
    """Split `(state_dict, state_label, clean_intent)` from a user turn.

    Supports both `Estado: {...}` and `Estado: [{...}]`.
    Returns `(None, "", text)` if no leading JSON state block is present.
    """
    raw = text or ""
    m = _STATE_PREFIX_RE.match(raw)
    if not m:
        return None, "", raw
    label = m.group(1)
    json_start = m.start(2)
    dec = json.JSONDecoder()
    try:
        obj, end_idx = dec.raw_decode(raw, json_start)
    except json.JSONDecodeError:
        return None, "", raw
    if isinstance(obj, list):
        obj = obj[0] if (len(obj) > 0 and isinstance(obj[0], dict)) else None
    if not isinstance(obj, dict):
        return None, "", raw
    intent = raw[end_idx:].lstrip(" \t\r\n")
    return obj, label, intent


def filter_state_for_branch(
    state: dict[str, Any],
    branch_name: str,
    *,
    branch_tools: Sequence[str] = (),
    explicit_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Keep only state keys relevant to the routed branch (fallback to full state if none match)."""
    if not state:
        return {}
    if explicit_keys:
        ek = {k.strip().lower() for k in explicit_keys if k.strip()}
        filtered = {k: v for k, v in state.items() if k.lower() in ek}
        return filtered if filtered else dict(state)

    # Derive domain keywords from branch_name and its tool names (domain-agnostic)
    tokens: set[str] = set()
    for src in (branch_name, *branch_tools):
        for tok in re.split(r"[^a-zA-Z0-9]+", str(src or "").lower()):
            if len(tok) >= 3 and tok not in ("get", "set", "run", "list", "update", "create", "delete", "check", "tool"):
                tokens.add(tok)

    if not tokens:
        return dict(state)

    filtered: dict[str, Any] = {}
    for k, v in state.items():
        kl = str(k).lower()
        if any(t in kl or kl in t for t in tokens):
            filtered[k] = v
    return filtered if filtered else dict(state)


def load_branch_state_keys(tree_spec_path: str | Any) -> dict[str, list[str]]:
    """Load optional declarative `state_keys` per branch from `tree_spec.json` (Upgrade #9)."""
    from pathlib import Path
    p = Path(str(tree_spec_path)) if tree_spec_path else None
    if not p or not p.is_file():
        return {}
    try:
        spec = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[str, list[str]] = {}
    branches = spec.get("branches") or {}
    if isinstance(branches, dict):
        for bname, cfg in branches.items():
            if isinstance(cfg, dict) and isinstance(cfg.get("state_keys"), list):
                keys = [str(k).strip() for k in cfg["state_keys"] if str(k).strip()]
                if keys:
                    out[str(bname)] = keys
    return out


def rebuild_user_turn(state: dict[str, Any] | None, label: str, intent: str) -> str:
    if not state:
        return intent
    lbl = label or "Estado"
    return f"{lbl}: {json.dumps(state, ensure_ascii=False, separators=(',', ':'))}\n{intent}"
