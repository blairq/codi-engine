"""Incremental Tool Tree change detection & SHA-256 branch fingerprinting.

Shared by both the CLI (`tools/train/codi_train.py tree-status` / `train-tree`)
and `codi-studio` so incremental single-branch retraining works identically
headless in CI/terminal and in the web UI.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

FINGERPRINTS_FILENAME = ".fingerprints.json"


def _read_json(path: Path) -> Any:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def compute_tree_depth(branch: str, branches_meta: dict[str, Any], max_depth: int = 4) -> tuple[str, int]:
    """Compute (parent_branch, tree_depth 1..max_depth) for arbitrary N-level trees."""
    meta = branches_meta.get(branch) if isinstance(branches_meta.get(branch), dict) else {}
    parent = str(meta.get("parent") or "").strip().strip("/")
    if not parent:
        return "", 1
    depth = 1
    cur = parent
    seen: set[str] = {branch}
    while cur and depth < max_depth:
        if cur in seen:
            break
        seen.add(cur)
        if cur in branches_meta and isinstance(branches_meta[cur], dict) and str(branches_meta[cur].get("parent") or "").strip():
            depth += 1
            cur = str(branches_meta[cur].get("parent") or "").strip().strip("/")
        else:
            depth += len([seg for seg in cur.split("/") if seg])
            break
    return parent, min(max_depth, max(1, depth))


def compute_branch_fingerprint(
    branch: str,
    tree_spec: dict[str, Any],
    tools_schema: list[Any],
    split_dir: Path,
    bacodi_path: str = "",
) -> str:
    """Compute a deterministic 16-hex SHA-256 fingerprint for a single branch.

    Hashes:
      - branch metadata in tree_spec (parent, description, sorted tool names)
      - OpenAI JSON schema definitions of all tools in this branch
      - frozen base .bacodi filename + byte size
      - branch training split file (`<split_dir>/<branch>.jsonl`) contents
    """
    h = hashlib.sha256()
    b_meta = ((tree_spec or {}).get("branches") or {}).get(branch) or {}
    tools_list = sorted(str(t) for t in (b_meta.get("tools") or []))
    h.update(
        json.dumps(
            {
                "branch": branch,
                "parent": str(b_meta.get("parent") or ""),
                "description": str(b_meta.get("description") or ""),
                "tools": tools_list,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    )
    tset = set(tools_list)
    for item in sorted(tools_schema or [], key=lambda x: str((x.get("function") or x).get("name") or "")):
        fn = item.get("function") or item
        if str(fn.get("name") or "") in tset:
            h.update(json.dumps(fn, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    bp = Path(bacodi_path) if bacodi_path else None
    if bp and bp.is_file():
        st_b = bp.stat()
        h.update(f"bacodi:{bp.name}:{st_b.st_size}".encode("utf-8"))
    data_file = Path(split_dir) / f"{branch}.jsonl"
    if data_file.is_file():
        h.update(data_file.read_bytes())
    return h.hexdigest()[:16]


def load_fingerprints(toolpacks_dir: Path) -> dict[str, str]:
    data = _read_json(Path(toolpacks_dir) / FINGERPRINTS_FILENAME)
    return data if isinstance(data, dict) else {}


def save_branch_fingerprint(toolpacks_dir: Path, branch: str, fp: str) -> None:
    tp_dir = Path(toolpacks_dir)
    tp_dir.mkdir(parents=True, exist_ok=True)
    fps = load_fingerprints(tp_dir)
    fps[branch] = fp
    (tp_dir / FINGERPRINTS_FILENAME).write_text(
        json.dumps(fps, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def inspect_tree_sync(
    tree_spec_path: Path,
    tools_schema_path: Path,
    split_dir: Path,
    toolpacks_dir: Path,
    bacodi_path: str = "",
) -> dict[str, dict[str, Any]]:
    """Inspect every branch in tree_spec and classify it as up_to_date / modified / untrained."""
    tree_spec = _read_json(Path(tree_spec_path)) or {"branches": {}}
    tools_schema = _read_json(Path(tools_schema_path)) or []
    branches_dict = (tree_spec or {}).get("branches") or {}
    saved_fps = load_fingerprints(Path(toolpacks_dir))
    tp_dir = Path(toolpacks_dir)
    tp_names = {p.stem for p in tp_dir.glob("*.toolpack")} if tp_dir.is_dir() else set()

    out: dict[str, dict[str, Any]] = {}
    for b_name in branches_dict:
        cur_fp = compute_branch_fingerprint(b_name, tree_spec, tools_schema, Path(split_dir), bacodi_path)
        has_tp = b_name in tp_names
        if not has_tp:
            status = "untrained"
        elif saved_fps.get(b_name) == cur_fp:
            status = "up_to_date"
        else:
            status = "modified"
        parent, depth = compute_tree_depth(b_name, branches_dict)
        out[b_name] = {
            "status": status,
            "fingerprint": cur_fp,
            "saved_fingerprint": saved_fps.get(b_name, ""),
            "has_toolpack": has_tp,
            "parent": parent,
            "tree_depth": depth,
            "data_exists": (Path(split_dir) / f"{b_name}.jsonl").is_file(),
        }
    return out


def format_tree_sync_table(sync_map: dict[str, dict[str, Any]]) -> str:
    if not sync_map:
        return "[tree-status] No branches found in tree_spec.json."
    lines = [
        f"{'BRANCH':<22} {'STATUS':<12} {'DEPTH':<6} {'PARENT':<16} {'FINGERPRINT':<18} {'DATA'}",
        "-" * 84,
    ]
    dirty = 0
    for b, info in sync_map.items():
        st = str(info.get("status") or "unknown")
        if st != "up_to_date":
            dirty += 1
        lines.append(
            f"{b:<22} {st:<12} {int(info.get('tree_depth') or 1):<6} "
            f"{(info.get('parent') or '-'):<16} {info.get('fingerprint', ''):<18} "
            f"{'ok' if info.get('data_exists') else 'missing'}"
        )
    lines.append("-" * 84)
    lines.append(f"Total: {len(sync_map)} branches | {len(sync_map) - dirty} up_to_date | {dirty} need training")
    return "\n".join(lines)
