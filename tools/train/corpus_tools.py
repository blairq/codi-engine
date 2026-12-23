#!/usr/bin/env python3
"""Generic, domain-agnostic corpus utilities for Tool Tree generation and partitioning.

Provides:
  - N-gram / Jaccard near-duplicate filtering (`deduplicate_by_jaccard`).
  - Tool Tree corpus partitioning (`split_corpus_for_tree`):
      * Loads `tree_spec.json` (flat or 1..4-level hierarchical branches).
      * Automatically strips `<tools>...</tools>` and system prompts (`short_system=""`).
      * Routes each example to its leaf branch (including resolving `missing_param_fn`
        calls back to the original tool's branch via `tool`/`herramienta` metadata)
        and general conversation to `"prose"`.
      * Optionally caps `missing_param_fn` ratio per leaf branch to prevent over-triggering.
      * Emits `<branch>.jsonl`, `prosa_neg.jsonl`, `router_cal.jsonl` (strictly from train,
        zero data leakage), `eval_holdout.jsonl` (from eval, deduplicated & cross-split
        filtered against train), and `split_summary.json`.
      * Reports linear `@@TP` progress across every stage.
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .dataset import (
    CHATML_IM_END,
    CHATML_IM_START,
    extract_user_text,
    parse_row,
    strip_tools_from_prompt,
)

FN_CALL_RE = re.compile(r"<function=([^>\s]+)>")
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_CHATML_TAG_RE = re.compile(r"<\|im_start\|>\w*\n?|<\|im_end\|>")
_STATE_LINE_RE = re.compile(r"^(?:estado|state)\s*:\s*\{.*?\}\s*\n?", re.IGNORECASE)
_WS_PUNCT_RE = re.compile(r"[^\w]+", re.UNICODE)


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def extract_called_functions(completion: str) -> list[str]:
    """Return ordered list of `<function=...>` names found in a completion."""
    return [m.group(1).strip() for m in FN_CALL_RE.finditer(completion or "") if m.group(1).strip()]


def extract_call_params(completion: str) -> dict[str, str]:
    """Extract `<parameter=name>value</parameter>` pairs from a completion."""
    return {
        m.group(1).strip(): m.group(2).strip()
        for m in PARAM_RE.finditer(completion or "")
        if m.group(1).strip()
    }


def branch_to_filename(branch: str) -> str:
    """Convert a branch path (e.g. `audio`, `devops/git`) to a flat `.jsonl` filename."""
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", branch.strip().strip("/"))
    if not clean:
        raise ValueError(f"Invalid branch name: {branch!r}")
    return f"{clean}.jsonl"


def normalize_text_for_dedup(text: str, *, strip_state: bool = False) -> str:
    """Normalize prompt or user text for exact and n-gram Jaccard deduplication."""
    s = _CHATML_TAG_RE.sub(" ", text or "").strip()
    if strip_state:
        s = _STATE_LINE_RE.sub("", s).strip()
    s = _WS_PUNCT_RE.sub(" ", s.lower()).strip()
    return s


def compute_ngrams(text: str, ngram_size: int = 3, mode: str = "char") -> set[str]:
    """Compute character or word n-gram set over normalized text."""
    norm = normalize_text_for_dedup(text)
    if not norm:
        return set()
    n = max(1, int(ngram_size))
    if mode == "word":
        words = norm.split()
        if len(words) < n:
            return {" ".join(words)}
        return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}
    if mode == "char":
        if len(norm) < n:
            return {norm}
        return {norm[i : i + n] for i in range(len(norm) - n + 1)}
    raise ValueError(f"Unsupported n-gram mode {mode!r}; expected 'char' or 'word'")


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Exact Jaccard similarity |A ∩ B| / |A ∪ B| in [0.0, 1.0]."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a) + len(b) - inter)


def deduplicate_by_jaccard(
    items: Sequence[dict[str, Any]],
    *,
    threshold: float = 0.85,
    ngram_size: int = 3,
    mode: str = "char",
    text_fn: Optional[Callable[[dict[str, Any]], str]] = None,
    strip_state: bool = False,
    emit_progress: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter exact and near-duplicate rows using n-gram Jaccard similarity.

    Uses an inverted n-gram index plus exact set-size ratio pruning so the result is
    mathematically identical to all-pairs Jaccard while remaining fast on large corpora.

    Returns `(kept_items, stats)`.
    """
    total = len(items)
    if total == 0:
        return [], {"input": 0, "kept": 0, "removed_exact": 0, "removed_near": 0}

    def _default_text(row: dict[str, Any]) -> str:
        ut = str(row.get("user_text") or "").strip()
        if ut:
            return ut
        p = str(row.get("prompt") or "")
        extracted = extract_user_text(p)
        return extracted or p

    get_text = text_fn or _default_text

    kept: list[dict[str, Any]] = []
    seen_exact: set[str] = set()
    kept_grams: list[set[str]] = []
    inverted: dict[str, list[int]] = defaultdict(list)

    removed_exact = 0
    removed_near = 0
    use_near = threshold is not None and 0.0 < float(threshold) <= 1.0
    thr = float(threshold) if use_near else 2.0

    report_every = max(1, total // 20)

    for idx, item in enumerate(items, start=1):
        raw_text = get_text(item)
        norm = normalize_text_for_dedup(raw_text, strip_state=strip_state)

        if norm in seen_exact:
            removed_exact += 1
        else:
            is_near_dup = False
            grams: set[str] = set()
            if use_near and thr < 1.0:
                grams = compute_ngrams(norm, ngram_size=ngram_size, mode=mode)
                glen = len(grams)
                if glen > 0:
                    overlap_counts: dict[int, int] = defaultdict(int)
                    for g in grams:
                        for cand_idx in inverted.get(g, ()):
                            overlap_counts[cand_idx] += 1
                    for cand_idx, inter in overlap_counts.items():
                        clen = len(kept_grams[cand_idx])
                        # Necessary upper bound on Jaccard before exact check
                        if min(glen, clen) / float(max(glen, clen)) < thr:
                            continue
                        sim = inter / float(glen + clen - inter)
                        if sim >= thr:
                            is_near_dup = True
                            break

            if is_near_dup:
                removed_near += 1
            else:
                seen_exact.add(norm)
                kept_idx = len(kept)
                kept.append(item)
                if use_near and thr < 1.0:
                    kept_grams.append(grams)
                    for g in grams:
                        inverted[g].append(kept_idx)

        if emit_progress and (idx % report_every == 0 or idx == total):
            _tp(
                f'hecho={idx} total={total} unidad=items '
                f'detalle="kept={len(kept)} dup={removed_exact + removed_near}"'
            )

    stats = {
        "input": total,
        "kept": len(kept),
        "removed_exact": removed_exact,
        "removed_near": removed_near,
    }
    return kept, stats


def load_tree_spec(
    tree_spec: str | Path | dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Load `tree_spec.json` and return `(branches_meta, tool_to_branch)`.

    Expected JSON structure:
    ```json
    {
      "branches": {
        "audio": {"parent": "", "tools": ["audio_set", "audio_mute"]},
        "devops/git": {"parent": "devops", "tools": ["git_create_branch", "git_status"]}
      }
    }
    ```
    """
    if isinstance(tree_spec, dict):
        raw = tree_spec
    else:
        p = Path(tree_spec).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Tree spec file not found: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))

    raw_branches = raw.get("branches") if isinstance(raw.get("branches"), dict) else raw
    if not isinstance(raw_branches, dict) or not raw_branches:
        raise ValueError("tree_spec must define a non-empty 'branches' mapping")

    branches_meta: dict[str, dict[str, Any]] = {}
    tool_to_branch: dict[str, str] = {}

    for bname, spec in raw_branches.items():
        branch = str(bname).strip()
        if not branch or branch == "prose":
            raise ValueError(f"Invalid branch name in tree_spec: {bname!r}")
        if isinstance(spec, list):
            parent = ""
            tools = [str(t).strip() for t in spec if str(t).strip()]
            desc = ""
        elif isinstance(spec, dict):
            parent = str(spec.get("parent") or "").strip()
            tools = [str(t).strip() for t in (spec.get("tools") or []) if str(t).strip()]
            desc = str(spec.get("description") or "").strip()
        else:
            raise ValueError(f"Invalid spec for branch {branch!r}: expected dict or list")

        branches_meta[branch] = {
            "parent": parent,
            "tools": tools,
            "description": desc,
        }
        for tool_name in tools:
            prev = tool_to_branch.get(tool_name)
            if prev is not None and prev != branch:
                raise ValueError(
                    f"Tool {tool_name!r} is assigned to multiple branches ({prev!r} and {branch!r})"
                )
            tool_to_branch[tool_name] = branch

    return branches_meta, tool_to_branch


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"JSONL file not found: {p}")
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _extract_meta_tool(row: dict[str, Any], completion: str) -> str:
    for key in ("tool", "herramienta", "target_tool", "original_tool", "function", "funcion"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    params = extract_call_params(completion)
    for key in ("tool", "herramienta", "target_tool", "function", "funcion"):
        val = params.get(key)
        if val:
            return val.strip()
    return ""


def _prompt_leakage_key(prompt: str, user_text: str) -> str:
    """Canonical key used for deduplication and 0-leakage checks across splits."""
    base = user_text.strip() if user_text and user_text.strip() else (extract_user_text(prompt) or prompt)
    return normalize_text_for_dedup(base, strip_state=False)


def _clean_and_assign_row(
    row: dict[str, Any],
    *,
    branches_meta: dict[str, dict[str, Any]],
    tool_to_branch: dict[str, str],
    missing_param_fn: str,
) -> tuple[Optional[dict[str, Any]], bool, str]:
    """Clean `<tools>` from a row and assign it to a leaf branch, composite label, or `'prose'`.

    Returns `(cleaned_row_or_None, is_missing_param, leakage_key)`.
    """
    ex = parse_row(row, bake_tools=True, short_system="")
    clean_prompt = strip_tools_from_prompt(ex.prompt, short_system="")
    clean_user = ex.user_text or extract_user_text(clean_prompt)
    leak_key = _prompt_leakage_key(clean_prompt, clean_user)

    fns = extract_called_functions(ex.completion)
    primary_fn = fns[0] if fns else ""
    meta_tool = _extract_meta_tool(row, ex.completion)

    raw_branch = str(row.get("branch") or "").strip()
    is_missing_param = bool(missing_param_fn and primary_fn == missing_param_fn)

    assigned_branch: Optional[str] = None
    resolved_tool = ""

    if is_missing_param:
        # Resolve missing_param_fn back to the leaf branch of its original tool
        if meta_tool and meta_tool in tool_to_branch:
            assigned_branch = tool_to_branch[meta_tool]
            resolved_tool = meta_tool
        elif raw_branch in branches_meta:
            assigned_branch = raw_branch
            resolved_tool = meta_tool or primary_fn
    elif fns:
        mapped_branches: list[str] = []
        for fn in fns:
            b = tool_to_branch.get(fn)
            if b and b not in mapped_branches:
                mapped_branches.append(b)
        if len(mapped_branches) == 1:
            assigned_branch = mapped_branches[0]
            resolved_tool = primary_fn
        elif len(mapped_branches) > 1:
            assigned_branch = "+".join(sorted(mapped_branches))
            resolved_tool = primary_fn
        elif meta_tool and meta_tool in tool_to_branch:
            assigned_branch = tool_to_branch[meta_tool]
            resolved_tool = meta_tool
        elif raw_branch in branches_meta:
            assigned_branch = raw_branch
            resolved_tool = primary_fn
        elif "+" in raw_branch and all(p in branches_meta for p in raw_branch.split("+")):
            assigned_branch = raw_branch
            resolved_tool = primary_fn
    else:
        if raw_branch.lower() in ("prose", "prosa", "charla"):
            assigned_branch = "prose"
        elif raw_branch in branches_meta:
            assigned_branch = raw_branch
            resolved_tool = meta_tool
        elif "+" in raw_branch and all(p in branches_meta for p in raw_branch.split("+")):
            assigned_branch = raw_branch
            resolved_tool = meta_tool
        elif ex.kind == "prose":
            assigned_branch = "prose"
        elif meta_tool and meta_tool in tool_to_branch:
            assigned_branch = tool_to_branch[meta_tool]
            resolved_tool = meta_tool

    if not assigned_branch:
        return None, is_missing_param, leak_key

    out_row: dict[str, Any] = {
        "prompt": clean_prompt,
        "completion": ex.completion,
        "kind": "prose" if assigned_branch == "prose" else ex.kind,
        "branch": assigned_branch,
    }
    if resolved_tool:
        out_row["tool"] = resolved_tool
    if primary_fn:
        out_row["called_function"] = primary_fn
    if assigned_branch in branches_meta and branches_meta[assigned_branch]["parent"]:
        out_row["parent"] = branches_meta[assigned_branch]["parent"]
    if ex.think:
        out_row["think"] = ex.think

    return out_row, is_missing_param, leak_key


def split_corpus_for_tree(
    train_jsonl: str | Path,
    eval_jsonl: Optional[str | Path],
    tree_spec_json: str | Path | dict[str, Any],
    output_dir: str | Path,
    prose_neg_max: int = 400,
    router_cal_per_branch: int = 100,
    missing_param_fn: str = "falta_dato",
    missing_param_max_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Partition train and eval JSONL corpora for hierarchical Tool Tree training.

    Guarantees:
      - Strips `<tools>...</tools>` blocks from every prompt (`short_system=""`).
      - Assigns each row to its leaf branch from `tree_spec_json` (routing `missing_param_fn`
        rows to the original tool's branch via `tool`/`herramienta` metadata) and prose to `"prose"`.
      - Caps `missing_param_fn` ratio per leaf branch to `missing_param_max_ratio`.
      - Builds `router_cal.jsonl` STRICTLY from `train_jsonl` (0 data leakage).
      - Builds `eval_holdout.jsonl` from `eval_jsonl` (deduplicated internally AND filtered
        against every train prompt so leakage is guaranteed 0). If `eval_jsonl` is None/empty,
        carves a disjoint 10% holdout per branch/prose before generating train artifacts.
      - Emits linear `@@TP` progress in every stage.
    """
    rng = random.Random(int(seed))
    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    _tp("pasos=cargar_spec,procesar_train,balancear_escribir,procesar_eval")

    # ------------------------------------------------------------------
    # Stage 1: Load tree_spec.json
    # ------------------------------------------------------------------
    _tp('fase=cargar_spec detalle="Loading tree_spec.json and input corpora"')
    branches_meta, tool_to_branch = load_tree_spec(tree_spec_json)
    train_raw = _read_jsonl(train_jsonl)
    eval_raw: Optional[list[dict[str, Any]]] = None
    if eval_jsonl is not None and str(eval_jsonl).strip():
        eval_raw = _read_jsonl(eval_jsonl)
    _tp(
        f'hecho=1 total=1 unidad=specs '
        f'detalle="branches={len(branches_meta)} tools={len(tool_to_branch)} train={len(train_raw)}"'
    )
    _tp(f'resultado="ok cargar_spec: {len(branches_meta)} branches, {len(tool_to_branch)} tools"')

    # ------------------------------------------------------------------
    # Stage 2: Clean & assign train rows
    # ------------------------------------------------------------------
    _tp(f'fase=procesar_train detalle="Cleaning <tools> and assigning {len(train_raw)} train rows"')
    branch_normal: dict[str, list[dict[str, Any]]] = {b: [] for b in branches_meta}
    branch_missing: dict[str, list[dict[str, Any]]] = {b: [] for b in branches_meta}
    composite_train: dict[str, list[dict[str, Any]]] = defaultdict(list)
    prose_train: list[dict[str, Any]] = []
    train_keys: set[str] = set()
    unmapped_train = 0

    n_train = max(1, len(train_raw))
    report_every = max(1, n_train // 20)
    for idx, row in enumerate(train_raw, start=1):
        cleaned, is_missing, leak_key = _clean_and_assign_row(
            row,
            branches_meta=branches_meta,
            tool_to_branch=tool_to_branch,
            missing_param_fn=missing_param_fn,
        )
        if leak_key:
            train_keys.add(leak_key)
        if cleaned is None:
            unmapped_train += 1
        else:
            b = cleaned["branch"]
            if b == "prose":
                prose_train.append(cleaned)
            elif b in branches_meta:
                if is_missing:
                    branch_missing[b].append(cleaned)
                else:
                    branch_normal[b].append(cleaned)
            else:
                composite_train[b].append(cleaned)

        if idx % report_every == 0 or idx == len(train_raw):
            _tp(f'hecho={idx} total={n_train} unidad=items detalle="Train rows assigned"')

    if not train_raw:
        _tp('hecho=1 total=1 unidad=items detalle="Empty train input"')

    # If no eval_jsonl was provided, carve a disjoint 10% holdout BEFORE balancing/router_cal
    carved_eval_rows: list[dict[str, Any]] = []
    if eval_raw is None:
        train_keys.clear()
        for b in sorted(branches_meta):
            for bucket in (branch_normal[b], branch_missing[b]):
                if len(bucket) >= 2:
                    rng.shuffle(bucket)
                    n_hold = max(1, int(round(len(bucket) * 0.10)))
                    carved_eval_rows.extend(bucket[:n_hold])
                    del bucket[:n_hold]
                for r in bucket:
                    train_keys.add(_prompt_leakage_key(r["prompt"], ""))
        if len(prose_train) >= 2:
            rng.shuffle(prose_train)
            n_hold = max(1, int(round(len(prose_train) * 0.10)))
            carved_eval_rows.extend(prose_train[:n_hold])
            del prose_train[:n_hold]
        for r in prose_train:
            train_keys.add(_prompt_leakage_key(r["prompt"], ""))
        for comp_rows in composite_train.values():
            for r in comp_rows:
                train_keys.add(_prompt_leakage_key(r["prompt"], ""))

    _tp(
        f'resultado="ok procesar_train: {len(train_raw) - unmapped_train} mapped, '
        f'{unmapped_train} unmapped"'
    )

    # ------------------------------------------------------------------
    # Stage 3: Balance missing_param_fn & write train branch files, prosa_neg, router_cal
    # ------------------------------------------------------------------
    sorted_branches = sorted(branches_meta.keys())
    total_writes = len(sorted_branches) + 2  # branches + prosa_neg + router_cal
    _tp(f'fase=balancear_escribir detalle="Balancing missing_param_fn and writing {total_writes} train files"')

    branch_files: dict[str, str] = {}
    branch_counts: dict[str, int] = {}
    missing_param_stats: dict[str, dict[str, Any]] = {}
    balanced_by_branch: dict[str, list[dict[str, Any]]] = {}

    write_idx = 0
    for b in sorted_branches:
        normal_rows = list(branch_normal[b])
        miss_rows = list(branch_missing[b])
        raw_miss = len(miss_rows)

        if missing_param_max_ratio is not None and 0.0 <= missing_param_max_ratio < 1.0:
            if missing_param_max_ratio == 0.0:
                max_miss = 0
            elif len(normal_rows) > 0:
                max_miss = int(
                    math.floor((missing_param_max_ratio / (1.0 - missing_param_max_ratio)) * len(normal_rows))
                )
            else:
                max_miss = len(miss_rows)
            if len(miss_rows) > max_miss:
                rng.shuffle(miss_rows)
                miss_rows = miss_rows[:max_miss]

        combined = normal_rows + miss_rows
        rng.shuffle(combined)
        balanced_by_branch[b] = combined

        out_path = out_dir / branch_to_filename(b)
        _write_jsonl(out_path, combined)
        branch_files[b] = str(out_path)
        branch_counts[b] = len(combined)
        ratio = (len(miss_rows) / float(len(combined))) if combined else 0.0
        missing_param_stats[b] = {
            "normal": len(normal_rows),
            "missing_raw": raw_miss,
            "missing_kept": len(miss_rows),
            "missing_ratio": round(ratio, 4),
        }

        write_idx += 1
        _tp(f'hecho={write_idx} total={total_writes} unidad=archivos detalle="{out_path.name} ({len(combined)})"')

    # Write prosa_neg.jsonl (from train prose)
    prose_pool = list(prose_train)
    rng.shuffle(prose_pool)
    prose_neg = prose_pool[:prose_neg_max] if prose_neg_max > 0 else prose_pool
    prosa_neg_path = out_dir / "prosa_neg.jsonl"
    _write_jsonl(prosa_neg_path, prose_neg)
    write_idx += 1
    _tp(f'hecho={write_idx} total={total_writes} unidad=archivos detalle="prosa_neg.jsonl ({len(prose_neg)})"')

    # Write router_cal.jsonl (STRICTLY from train — 0 data leakage)
    router_cal: list[dict[str, Any]] = []
    router_cal_counts: dict[str, int] = {}
    for b in sorted_branches:
        pool = list(balanced_by_branch[b])
        rng.shuffle(pool)
        take = pool[:router_cal_per_branch] if router_cal_per_branch > 0 else pool
        router_cal.extend(take)
        router_cal_counts[b] = len(take)

    prose_cal_pool = list(prose_train)
    rng.shuffle(prose_cal_pool)
    prose_cal = prose_cal_pool[:router_cal_per_branch] if router_cal_per_branch > 0 else prose_cal_pool
    router_cal.extend(prose_cal)
    router_cal_counts["prose"] = len(prose_cal)

    for comp_lbl in sorted(composite_train.keys()):
        cpool = list(composite_train[comp_lbl])
        rng.shuffle(cpool)
        ctake = cpool[:router_cal_per_branch] if router_cal_per_branch > 0 else cpool
        router_cal.extend(ctake)
        router_cal_counts[comp_lbl] = len(ctake)

    rng.shuffle(router_cal)
    router_cal_path = out_dir / "router_cal.jsonl"
    _write_jsonl(router_cal_path, router_cal)
    write_idx += 1
    _tp(f'hecho={write_idx} total={total_writes} unidad=archivos detalle="router_cal.jsonl ({len(router_cal)})"')
    _tp(f'resultado="ok balancear_escribir: {len(sorted_branches)} branch files + prosa_neg + router_cal"')

    # ------------------------------------------------------------------
    # Stage 4: Process eval_holdout.jsonl (deduplicated + 0 leakage vs train)
    # ------------------------------------------------------------------
    eval_holdout: list[dict[str, Any]] = []
    eval_counts: dict[str, int] = defaultdict(int)
    seen_eval_keys: set[str] = set()
    leakage_filtered = 0
    eval_dedup_removed = 0
    unmapped_eval = 0

    if eval_raw is not None:
        n_eval = max(1, len(eval_raw))
        eval_report = max(1, n_eval // 20)
        _tp(f'fase=procesar_eval detalle="Deduplicating & filtering {len(eval_raw)} eval holdout rows"')
        for idx, row in enumerate(eval_raw, start=1):
            cleaned, _is_miss, leak_key = _clean_and_assign_row(
                row,
                branches_meta=branches_meta,
                tool_to_branch=tool_to_branch,
                missing_param_fn=missing_param_fn,
            )
            if cleaned is None:
                unmapped_eval += 1
            elif leak_key and leak_key in train_keys:
                leakage_filtered += 1
            elif leak_key and leak_key in seen_eval_keys:
                eval_dedup_removed += 1
            else:
                if leak_key:
                    seen_eval_keys.add(leak_key)
                eval_holdout.append(cleaned)
                eval_counts[cleaned["branch"]] += 1

            if idx % eval_report == 0 or idx == len(eval_raw):
                _tp(f'hecho={idx} total={n_eval} unidad=items detalle="Eval rows processed"')
        if not eval_raw:
            _tp('hecho=1 total=1 unidad=items detalle="Empty eval input"')
    else:
        n_carved = max(1, len(carved_eval_rows))
        _tp(f'fase=procesar_eval detalle="Writing {len(carved_eval_rows)} disjoint carved holdout rows"')
        for idx, cleaned in enumerate(carved_eval_rows, start=1):
            leak_key = _prompt_leakage_key(cleaned["prompt"], "")
            if leak_key and leak_key in train_keys:
                leakage_filtered += 1
            elif leak_key and leak_key in seen_eval_keys:
                eval_dedup_removed += 1
            else:
                if leak_key:
                    seen_eval_keys.add(leak_key)
                eval_holdout.append(cleaned)
                eval_counts[cleaned["branch"]] += 1
            _tp(f'hecho={idx} total={n_carved} unidad=items detalle="Carved holdout"')
        if not carved_eval_rows:
            _tp('hecho=1 total=1 unidad=items detalle="No carved holdout"')

    eval_holdout_path = out_dir / "eval_holdout.jsonl"
    _write_jsonl(eval_holdout_path, eval_holdout)
    _tp(
        f'resultado="ok procesar_eval: {len(eval_holdout)} eval_holdout '
        f'(leakage_filtered={leakage_filtered}, dedup_removed={eval_dedup_removed})"'
    )

    summary_path = out_dir / "split_summary.json"
    summary: dict[str, Any] = {
        "output_dir": str(out_dir),
        "seed": int(seed),
        "missing_param_fn": missing_param_fn,
        "missing_param_max_ratio": missing_param_max_ratio,
        "prose_neg_max": int(prose_neg_max),
        "router_cal_per_branch": int(router_cal_per_branch),
        "branches": {
            b: {
                "parent": branches_meta[b]["parent"],
                "tools": branches_meta[b]["tools"],
                "file": branch_files[b],
                "train_count": branch_counts[b],
                "router_cal_count": router_cal_counts.get(b, 0),
                "eval_holdout_count": eval_counts.get(b, 0),
                "missing_param": missing_param_stats[b],
            }
            for b in sorted_branches
        },
        "files": {
            "branches": branch_files,
            "prosa_neg": str(prosa_neg_path),
            "router_cal": str(router_cal_path),
            "eval_holdout": str(eval_holdout_path),
            "summary": str(summary_path),
        },
        "counts": {
            "train_input": len(train_raw),
            "eval_input": len(eval_raw) if eval_raw is not None else len(carved_eval_rows),
            "prosa_neg": len(prose_neg),
            "router_cal": len(router_cal),
            "router_cal_by_label": router_cal_counts,
            "eval_holdout": len(eval_holdout),
            "eval_holdout_by_label": dict(eval_counts),
            "unmapped_train": unmapped_train,
            "unmapped_eval": unmapped_eval,
            "leakage_filtered": leakage_filtered,
            "eval_dedup_removed": eval_dedup_removed,
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Directional CDNV (Class-Distance Normalized Variance, arXiv 2603.03530)
# ---------------------------------------------------------------------------


def compute_directional_cdnv(
    latents: np.ndarray,
    labels: Sequence[str],
    *,
    cdnv_warn: float = 0.03,
    cdnv_high: float = 0.15,
    texts: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Compute pairwise directional CDNV over latent vectors (e.g. post-CODI `z_{K-1}`).

    For each pair of distinct classes `(A, B)` with >= 2 samples:
      - Normalize each vector onto the RMSNorm unit sphere `x_unit = x / ||x|| * sqrt(D)`.
      - `mu_A, mu_B` = class centroids in `x_unit`.
      - `diff = mu_B - mu_A`, `dist_sq = ||diff||^2`, `u = diff / ||diff||`.
      - `var_A = mean(((X_A - mu_A) @ u)^2)`, `var_B = mean(((X_B - mu_B) @ u)^2)`.
      - `cdnv_dir = (var_A + var_B) / (2 * max(dist_sq, 1e-12))`.

    Thresholds (arXiv 2603.03530):
      - `< cdnv_warn` (`0.03`): well-separated classes.
      - `[cdnv_warn, cdnv_high)` (`0.03 .. 0.15`): moderate overlap.
      - `>= cdnv_high` (`0.15`): high collision — contrast prompts or regroup in `tree_spec.json`.
    """
    arr = np.asarray(latents, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"latents must be 2D [N, D], got shape {arr.shape}")
    n_samples, dim = arr.shape
    lbl_list = [str(lbl).strip() for lbl in labels]
    if len(lbl_list) != n_samples:
        raise ValueError(f"labels length ({len(lbl_list)}) != latents rows ({n_samples})")
    if texts is not None and len(texts) != n_samples:
        raise ValueError(f"texts length ({len(texts)}) != latents rows ({n_samples})")
    if n_samples == 0:
        raise ValueError("latents array is empty")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    x_unit = arr / np.maximum(norms, 1e-12) * math.sqrt(float(dim))

    idx_by_class: dict[str, list[int]] = defaultdict(list)
    for i, lbl in enumerate(lbl_list):
        if lbl:
            idx_by_class[lbl].append(i)

    all_classes = sorted(idx_by_class.keys())
    centroids: dict[str, np.ndarray] = {}
    class_mats: dict[str, np.ndarray] = {}
    for c in all_classes:
        mat = x_unit[idx_by_class[c]]
        class_mats[c] = mat
        centroids[c] = mat.mean(axis=0)

    eligible = [c for c in all_classes if len(idx_by_class[c]) >= 2]

    # Dual CDNV: compute intra-class whitened projection (CDNV_clean) to separate
    # prompt/state noise from true semantic branch collisions (offline, <0.1s).
    clean_class_mats: dict[str, np.ndarray] = {}
    clean_centroids: dict[str, np.ndarray] = {}
    if len(eligible) >= 2:
        centered_parts = [class_mats[c] - centroids[c] for c in eligible]
        x_centered = np.concatenate(centered_parts, axis=0)  # [N_elig, D]
        n_elig = max(1, x_centered.shape[0])
        try:
            _, s_vals, vt = np.linalg.svd(x_centered, full_matrices=False)
            eig_vals = (s_vals * s_vals) / float(n_elig)
            lam = max(1e-6, 0.15 * float(np.mean(eig_vals)))
            # Shrinkage whitening: dampens high intra-class variance directions while preserving unit gain elsewhere
            scales = np.sqrt(lam / (eig_vals + lam)) - 1.0  # [R]
            proj = (x_unit @ vt.T) * scales  # [N, R]
            x_clean = x_unit + proj @ vt
            c_norms = np.linalg.norm(x_clean, axis=1, keepdims=True)
            x_clean_unit = x_clean / np.maximum(c_norms, 1e-12) * math.sqrt(float(dim))
            for c in eligible:
                cmat = x_clean_unit[idx_by_class[c]]
                clean_class_mats[c] = cmat
                clean_centroids[c] = cmat.mean(axis=0)
        except Exception:
            clean_class_mats = {}

    def _pair_cdnv(xa_m: np.ndarray, mu_a_v: np.ndarray, xb_m: np.ndarray, mu_b_v: np.ndarray) -> tuple[float, float, float, float]:
        diff_v = mu_b_v - mu_a_v
        d2 = float(np.dot(diff_v, diff_v))
        if d2 > 1e-12:
            u_v = diff_v / math.sqrt(d2)
            pa = (xa_m - mu_a_v) @ u_v
            pb = (xb_m - mu_b_v) @ u_v
            va = float(np.mean(pa * pa))
            vb = float(np.mean(pb * pb))
        else:
            va = float(np.mean(np.sum((xa_m - mu_a_v) ** 2, axis=1))) / float(dim)
            vb = float(np.mean(np.sum((xb_m - mu_b_v) ** 2, axis=1))) / float(dim)
        return float((va + vb) / (2.0 * max(d2, 1e-12))), va, vb, d2

    def _severity(val: float) -> str:
        if val >= cdnv_high:
            return "high"
        if val >= cdnv_warn:
            return "warn"
        return "ok"

    pair_records: list[dict[str, Any]] = []
    class_neighbors: dict[str, list[tuple[str, float]]] = {c: [] for c in eligible}

    for i in range(len(eligible)):
        ca = eligible[i]
        xa = class_mats[ca]
        mu_a = centroids[ca]
        for j in range(i + 1, len(eligible)):
            cb = eligible[j]
            xb = class_mats[cb]
            mu_b = centroids[cb]

            cdnv_dir, var_a, var_b, dist_sq = _pair_cdnv(xa, mu_a, xb, mu_b)
            if ca in clean_class_mats and cb in clean_class_mats:
                cdnv_clean, _, _, _ = _pair_cdnv(clean_class_mats[ca], clean_centroids[ca], clean_class_mats[cb], clean_centroids[cb])
            else:
                cdnv_clean = cdnv_dir
            sev = _severity(cdnv_dir)
            if cdnv_dir < cdnv_warn:
                diag_kind = "ok"
            elif cdnv_clean < 0.10:
                diag_kind = "noise_only"
            else:
                diag_kind = "semantic_collision"
            pair_records.append(
                {
                    "class_a": ca,
                    "class_b": cb,
                    "cdnv_dir": round(cdnv_dir, 6),
                    "cdnv_clean": round(cdnv_clean, 6),
                    "diagnosis": diag_kind,
                    "var_a": round(var_a, 6),
                    "var_b": round(var_b, 6),
                    "dist_sq": round(dist_sq, 6),
                    "severity": sev,
                }
            )
            class_neighbors[ca].append((cb, cdnv_dir))
            class_neighbors[cb].append((ca, cdnv_dir))

    worst_pairs = sorted(pair_records, key=lambda r: r["cdnv_dir"], reverse=True)

    per_class: dict[str, dict[str, Any]] = {}
    for c in all_classes:
        neigh = class_neighbors.get(c, [])
        if neigh:
            worst_n, worst_v = max(neigh, key=lambda kv: kv[1])
            mean_v = sum(v for _, v in neigh) / float(len(neigh))
            per_class[c] = {
                "count": len(idx_by_class[c]),
                "worst_neighbor": worst_n,
                "worst_cdnv_dir": round(worst_v, 6),
                "mean_cdnv_dir": round(mean_v, 6),
                "severity": _severity(worst_v),
            }
        else:
            per_class[c] = {
                "count": len(idx_by_class[c]),
                "worst_neighbor": None,
                "worst_cdnv_dir": None,
                "mean_cdnv_dir": None,
                "severity": "insufficient_samples",
            }

    # Nearest-centroid misplaced examples
    misplaced_examples: list[dict[str, Any]] = []
    if len(all_classes) >= 2:
        c_names = all_classes
        c_mat = np.stack([centroids[c] for c in c_names], axis=0)  # [C, D]
        c_idx_map = {c: ci for ci, c in enumerate(c_names)}
        # Squared Euclidean distances: ||x - mu||^2 = ||x||^2 + ||mu||^2 - 2 x @ mu^T
        x_sq = np.sum(x_unit * x_unit, axis=1, keepdims=True)
        c_sq = np.sum(c_mat * c_mat, axis=1, keepdims=True).T
        dists_sq = np.maximum(0.0, x_sq + c_sq - 2.0 * (x_unit @ c_mat.T))

        for idx, lbl in enumerate(lbl_list):
            if lbl not in c_idx_map:
                continue
            own_ci = c_idx_map[lbl]
            nearest_ci = int(np.argmin(dists_sq[idx]))
            if nearest_ci != own_ci:
                own_d = math.sqrt(float(dists_sq[idx, own_ci]))
                near_d = math.sqrt(float(dists_sq[idx, nearest_ci]))
                rec: dict[str, Any] = {
                    "index": idx,
                    "label": lbl,
                    "nearest_class": c_names[nearest_ci],
                    "own_dist": round(own_d, 6),
                    "nearest_dist": round(near_d, 6),
                    "margin": round(own_d - near_d, 6),
                }
                if texts is not None:
                    rec["text"] = str(texts[idx])
                misplaced_examples.append(rec)

        misplaced_examples.sort(key=lambda r: r["margin"], reverse=True)

    suggested_merges = [
        {
            "class_a": p["class_a"],
            "class_b": p["class_b"],
            "cdnv_dir": p["cdnv_dir"],
            "recommendation": (
                f"High directional overlap ({p['cdnv_dir']:.4f} >= {cdnv_high:.2f}): "
                f"add contrastive prompts separating {p['class_a']!r} vs {p['class_b']!r} "
                f"or merge/regroup them in tree_spec.json."
            ),
        }
        for p in worst_pairs
        if p["cdnv_dir"] >= cdnv_high
    ]

    num_warn = sum(1 for p in worst_pairs if cdnv_warn <= p["cdnv_dir"] < cdnv_high)
    num_high = len(suggested_merges)
    mean_cdnv = (
        sum(p["cdnv_dir"] for p in worst_pairs) / float(len(worst_pairs))
        if worst_pairs
        else 0.0
    )
    max_cdnv = worst_pairs[0]["cdnv_dir"] if worst_pairs else 0.0
    mean_cdnv_clean = (
        sum(p["cdnv_clean"] for p in worst_pairs) / float(len(worst_pairs))
        if worst_pairs
        else 0.0
    )
    max_cdnv_clean = max((p["cdnv_clean"] for p in worst_pairs), default=0.0)
    num_noise_only = sum(1 for p in worst_pairs if p.get("diagnosis") == "noise_only")
    num_semantic = sum(1 for p in worst_pairs if p.get("diagnosis") == "semantic_collision")
    valid_labeled = sum(len(v) for v in idx_by_class.values())
    nc_acc = (
        (valid_labeled - len(misplaced_examples)) / float(valid_labeled)
        if valid_labeled > 0
        else 0.0
    )

    return {
        "num_examples": int(n_samples),
        "dim": int(dim),
        "num_classes": len(all_classes),
        "eligible_classes": len(eligible),
        "thresholds": {"warn": float(cdnv_warn), "high": float(cdnv_high)},
        "summary": {
            "num_pairs": len(worst_pairs),
            "mean_cdnv_dir": round(mean_cdnv, 6),
            "max_cdnv_dir": round(max_cdnv, 6),
            "mean_cdnv_clean": round(mean_cdnv_clean, 6),
            "max_cdnv_clean": round(max_cdnv_clean, 6),
            "num_noise_only_pairs": num_noise_only,
            "num_semantic_collisions": num_semantic,
            "num_warn_pairs": num_warn,
            "num_high_pairs": num_high,
            "num_misplaced": len(misplaced_examples),
            "nearest_centroid_accuracy": round(nc_acc, 6),
        },
        "worst_pairs": worst_pairs,
        "per_class": per_class,
        "misplaced_examples": misplaced_examples,
        "suggested_merges": suggested_merges,
    }


def format_cdnv_report(report: dict[str, Any], *, top_k: int = 15) -> str:
    """Format a directional CDNV report into a concise human-readable table."""
    s = report["summary"]
    thr = report["thresholds"]
    lines = [
        f"Directional CDNV Diagnostic (N={report['num_examples']}, D={report['dim']}, classes={report['num_classes']})",
        f"Thresholds         : warn={thr['warn']:.3f}, high={thr['high']:.3f}",
        f"Pairs evaluated    : {s['num_pairs']} (high={s['num_high_pairs']}, warn={s['num_warn_pairs']}, noise_only={s.get('num_noise_only_pairs', 0)}, semantic={s.get('num_semantic_collisions', 0)})",
        f"Mean / Max CDNV_raw: {s['mean_cdnv_dir']:.4f} / {s['max_cdnv_dir']:.4f}  |  CDNV_clean: {s.get('mean_cdnv_clean', 0.0):.4f} / {s.get('max_cdnv_clean', 0.0):.4f}",
        f"Nearest-centroid   : {s['nearest_centroid_accuracy'] * 100:.2f}% ({s['num_misplaced']} misplaced)",
    ]
    if report["worst_pairs"]:
        lines.append("\nWorst Class Pairs (descending CDNV_raw):")
        for p in report["worst_pairs"][: max(1, int(top_k))]:
            tag = p["severity"].upper().ljust(4)
            cln = p.get("cdnv_clean", p["cdnv_dir"])
            dg = p.get("diagnosis", "ok")
            lines.append(
                f"  [{tag}] {p['class_a']} <-> {p['class_b']}  "
                f"raw={p['cdnv_dir']:.4f} clean={cln:.4f} ({dg})  (var_a={p['var_a']:.3f}, var_b={p['var_b']:.3f}, d2={p['dist_sq']:.3f})"
            )
    if report["suggested_merges"]:
        lines.append("\nSuggested Actions (cdnv_dir >= high):")
        for sug in report["suggested_merges"][: max(1, int(top_k))]:
            lines.append(f"  - {sug['recommendation']}")
    else:
        lines.append("\nSuggested Actions: None — no high-collision pairs detected.")
    return "\n".join(lines)


def extract_latents_with_engine(
    bacodi_path: str | Path,
    prompts: Sequence[str],
    *,
    tokenizer_id: str = "Qwen/Qwen3.5-4B",
    backend: str = "auto",
    device_index: int = 0,
    codi_k_override: Optional[int] = None,
    progress_prefix: str = "cdnv",
) -> tuple[np.ndarray, int]:
    """Extract post-CODI z_{K-1} directly from the target quantized .bacodi via codi-engine.

    Zero PyTorch model loading (~2.2 GB VRAM on CUDA or runs on CPU/Metal/Vulkan). Because Q_res
    is orthogonal, directional CDNV computed on rotated x_res is mathematically identical to
    unrotated space AND matches the exact quantized production model (zero BF16<->W4 shift).
    """
    from codi_runtime import CodiRuntime

    rt = CodiRuntime(
        model_path=Path(bacodi_path).expanduser(),
        tokenizer=tokenizer_id,
        backend=backend,
        device_index=device_index,
        max_slots=1,
        enable_trie=False,
    )
    try:
        codi_k = int(codi_k_override) if codi_k_override is not None else int(rt.info.codi_k)
        d = int(rt.info.hidden_size)
        n = len(prompts)
        out = np.zeros((n, d), dtype=np.float32)
        for i, prompt in enumerate(prompts, start=1):
            ids = rt.encode(prompt) or [0]
            rt.reset_slot(0, False)
            rt.set_slot_toolpacks(0, [], [])
            rt.prefill_slot(0, ids)
            if codi_k > 0:
                rt.step_codi_batch([0], codi_k)
            out[i - 1] = rt.copy_slot_x_res(0)
            if progress_prefix and (i == 1 or i % 25 == 0 or i == n):
                _tp(f'hecho={i} total={max(1, n)} unidad=ejemplos detalle="{progress_prefix}[{rt.backend_name}] {i}/{n}"')
        return out, codi_k
    finally:
        rt.close()


def run_cdnv_diagnostic(
    *,
    latents_npz: Optional[str | Path] = None,
    base_model: Optional[str] = None,
    bacodi_path: Optional[str | Path] = None,
    data_path: Optional[str | Path] = None,
    label_field: str = "branch",
    codi_k_override: Optional[int] = None,
    use_chat_template: bool = False,
    device: str = "cuda:0",
    engine_backend: str = "auto",
    cdnv_warn: float = 0.03,
    cdnv_high: float = 0.15,
    out_json: Optional[str | Path] = None,
    save_latents: Optional[str | Path] = None,
    only_branches: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Run directional CDNV from pre-extracted `.npz` latents (CPU, < 1 s) or live `z_{K-1}` via codi-engine/PyTorch."""
    if latents_npz:
        _tp("pasos=cargar_latentes,calcular_cdnv")
        _tp(f'fase=cargar_latentes detalle="Loading pre-extracted latents from {Path(latents_npz).name}"')
        npz = np.load(Path(latents_npz).expanduser(), allow_pickle=True)
        if "X" not in npz or "y" not in npz:
            raise ValueError(f"Latents .npz must contain arrays 'X' and 'y'; found {list(npz.keys())}")
        x_arr = np.asarray(npz["X"], dtype=np.float32)
        y_arr = [str(v) for v in npz["y"].tolist()]
        texts_arr: Optional[list[str]] = None
        for tk in ("texts", "prompts"):
            if tk in npz:
                texts_arr = [str(v) for v in npz[tk].tolist()]
                break
        _tp(f'hecho=1 total=1 unidad=archivos detalle="Loaded X={x_arr.shape}"')
        _tp(f'resultado="ok cargar_latentes: {x_arr.shape[0]} vectors, dim={x_arr.shape[1]}"')
    else:
        if not bacodi_path or not data_path:
            raise ValueError("Specify either --latents <file.npz> OR (--bacodi and --data)")
        model_id = base_model or "Qwen/Qwen3.5-4B"
        _tp("pasos=extraer_latentes,calcular_cdnv")
        _tp(f'fase=extraer_latentes detalle="Extracting z_{{K-1}} ({engine_backend}) from {Path(data_path).name}"')

        from transformers import AutoTokenizer
        raw_rows = _read_jsonl(data_path)
        tokenizer = AutoTokenizer.from_pretrained(model_id)

        only_set = {str(b).strip() for b in (only_branches or []) if str(b).strip()}
        cached_x: Optional[np.ndarray] = None
        cached_y: list[str] = []
        cached_texts: list[str] = []
        if only_set and save_latents and Path(save_latents).expanduser().is_file():
            try:
                old_npz = np.load(Path(save_latents).expanduser(), allow_pickle=True)
                if "X" in old_npz and "y" in old_npz:
                    old_x = np.asarray(old_npz["X"], dtype=np.float32)
                    old_y = [str(v) for v in old_npz["y"].tolist()]
                    old_t = [str(v) for v in old_npz["texts"].tolist()] if "texts" in old_npz else [""] * len(old_y)
                    keep_idx = [i for i, lbl in enumerate(old_y) if lbl not in only_set]
                    if keep_idx:
                        cached_x = old_x[keep_idx]
                        cached_y = [old_y[i] for i in keep_idx]
                        cached_texts = [old_t[i] for i in keep_idx]
            except Exception:
                cached_x = None

        prompts: list[str] = []
        y_arr = []
        texts_arr = []
        for obj in raw_rows:
            ex = parse_row(obj, tokenizer=tokenizer, use_chat_template=use_chat_template, bake_tools=True, short_system="")
            lbl = str(obj.get(label_field) or "").strip()
            if not lbl:
                if label_field == "branch":
                    lbl = "prose" if ex.kind == "prose" else str(obj.get("tool") or "").strip()
                else:
                    fns = extract_called_functions(ex.completion)
                    lbl = fns[0] if fns else ("prose" if ex.kind == "prose" else "")
            if not lbl:
                continue
            if only_set and lbl not in only_set:
                continue
            prompts.append(ex.prompt)
            y_arr.append(lbl)
            texts_arr.append(ex.user_text or extract_user_text(ex.prompt) or ex.prompt)

        if only_set:
            print(
                f"[cdnv] Incremental refresh for {sorted(only_set)}: "
                f"reusing {len(cached_y)} cached latents, extracting {len(prompts)} new prompt(s).",
                flush=True,
            )

        if prompts:
            if engine_backend == "pytorch":
                import torch
                from transformers import AutoModelForCausalLM
                from codi_dev.format_io import BacodiFile
                from .train_toolpack import extract_post_codi_latents

                with BacodiFile(Path(bacodi_path).expanduser(), verify_sha256=True) as bf:
                    codi_k = int(codi_k_override) if codi_k_override is not None else int(bf.manifest.get("codi_k", 0))
                model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=device)
                model.eval()
                x_new = extract_post_codi_latents(
                    model, tokenizer, prompts, codi_k=codi_k, device=device, progress_prefix="cdnv"
                )
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                dev_idx = 0
                if isinstance(device, str) and ":" in device:
                    try:
                        dev_idx = int(device.split(":")[-1])
                    except ValueError:
                        dev_idx = 0
                x_new, codi_k = extract_latents_with_engine(
                    bacodi_path,
                    prompts,
                    tokenizer_id=model_id,
                    backend=engine_backend,
                    device_index=dev_idx,
                    codi_k_override=codi_k_override,
                    progress_prefix="cdnv",
                )
            if cached_x is not None and len(cached_x) > 0:
                x_arr = np.concatenate([cached_x, x_new.astype(np.float32)], axis=0)
                y_arr = cached_y + y_arr
                texts_arr = cached_texts + texts_arr
            else:
                x_arr = x_new.astype(np.float32)
        elif cached_x is not None and len(cached_x) > 0:
            x_arr = cached_x
            y_arr = cached_y
            texts_arr = cached_texts
            codi_k = int(codi_k_override or 0)
        else:
            raise ValueError(f"No matching rows found in {data_path} for only_branches={sorted(only_set)}")

        if save_latents:
            sp = Path(save_latents).expanduser()
            sp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sp, X=x_arr.astype(np.float32), y=np.array(y_arr), texts=np.array(texts_arr))

        _tp(f'resultado="ok extraer_latentes: {len(x_arr)} vectors (codi_k={codi_k}, backend={engine_backend})"')

    _tp('fase=calcular_cdnv detalle="Computing pairwise directional CDNV"')
    report = compute_directional_cdnv(
        x_arr,
        y_arr,
        cdnv_warn=cdnv_warn,
        cdnv_high=cdnv_high,
        texts=texts_arr,
    )
    _tp(
        f'hecho={max(1, report["summary"]["num_pairs"])} '
        f'total={max(1, report["summary"]["num_pairs"])} unidad=pares '
        f'detalle="max_cdnv={report["summary"]["max_cdnv_dir"]:.4f} '
        f'high={report["summary"]["num_high_pairs"]}"'
    )
    if out_json:
        op = Path(out_json).expanduser()
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _tp(
        f'resultado="ok calcular_cdnv: pairs={report["summary"]["num_pairs"]}, '
        f'high={report["summary"]["num_high_pairs"]}, '
        f'nc_acc={report["summary"]["nearest_centroid_accuracy"]:.3f}"'
    )
    return report
