"""Standard Hugging Face Hub distribution & versioning system for codi-engine.

Implements a single-repo, versioned layout (`codi-manifest.json` + HF Model Card
`README.md`) supporting:
  - Multiple base `.bacodi` quantization profiles (`w4_lm8_g32`, `e8_mlp_w3_gdn`, ...)
  - Per-branch versioned `.toolpack` (CODITP01) modules with incremental history
  - Per-parent versioned `.codirouter` (CODIRT01) MLP routers
  - Full-bundle releases (`v1.0.0`, `v1.1.0`, ..., `latest`) pinned to Git revisions/tags
  - Strict pre-download compatibility validation against engine geometry, rotation seed,
    and base fingerprint SHA-256

100% domain-agnostic; `huggingface_hub` is imported lazily with a clear error message.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

MANIFEST_FORMAT = "codi_hub_manifest_v1"
MANIFEST_FILENAME = "codi-manifest.json"
ENGINE_VERSION = "0.2.0"
MIN_ENGINE_VERSION = "0.2.0"
SUPPORTED_BACODI_VERSION = 1
SUPPORTED_TOOLPACK_VERSION = 1
SUPPORTED_ROUTER_VERSION = 1

_CODIROUTER_MAGIC = b"CODIRT01"
_CODIROUTER_HEADER_FMT = "<8sIIIIIQfI20s"
assert struct.calcsize(_CODIROUTER_HEADER_FMT) == 64

_VERSION_NUM_RE = re.compile(r"^v(\d+)$")
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)")


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file using streaming reads."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_semver(ver: str) -> tuple[int, int, int] | None:
    m = _SEMVER_RE.match(str(ver or "").strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _normalize_fp_hex(fp: str | bytes | bytearray | None) -> str:
    if fp is None:
        return ""
    if isinstance(fp, (bytes, bytearray)):
        if all(b == 0 for b in fp):
            return ""
        return bytes(fp).hex().lower()
    s = str(fp).strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    if not s or set(s) == {"0"}:
        return ""
    return s


def _ensure_repo_imports() -> None:
    """Ensure repo root and python/ are importable for codi_dev and tools.train."""
    py_dir = Path(__file__).resolve().parents[1]
    repo_root = py_dir.parent
    for p in (str(py_dir), str(repo_root)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _infer_profile_from_filename(path: Path) -> str:
    stem = path.stem
    for known in ("w4_lm8_g32", "e8_mlp_w3_gdn", "w4_lm8_g64", "fp16_ref"):
        if known in stem:
            return known
    if "-" in stem:
        return stem.split("-", 1)[1]
    return stem


def _collect_paths(
    source: str | Path | Sequence[str | Path] | None,
    suffix: str,
) -> list[Path]:
    if source is None:
        return []
    if isinstance(source, (str, Path)):
        items: Sequence[str | Path] = [source]
    else:
        items = source
    out: list[Path] = []
    seen: set[Path] = set()
    for raw in items:
        if not raw:
            continue
        p = Path(raw).expanduser()
        if p.is_dir():
            for child in sorted(p.rglob(f"*{suffix}")):
                if child.is_file():
                    rp = child.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        out.append(child)
        elif p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(p)
        else:
            raise FileNotFoundError(f"Artifact path not found: {p}")
    return out


def _repo_relative_filename(
    file_path: Path,
    *,
    repo_root: Path | None,
    default_subdir: str,
    source_dir: Path | None = None,
) -> str:
    rp = file_path.resolve()
    if repo_root is not None:
        try:
            return rp.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            pass
    if source_dir is not None and source_dir.is_dir():
        try:
            rel = rp.relative_to(source_dir.resolve()).as_posix()
            return f"{default_subdir}/{rel}" if default_subdir else rel
        except ValueError:
            pass
    return f"{default_subdir}/{file_path.name}" if default_subdir else file_path.name


def _next_version_label(existing_versions: dict[str, Any]) -> str:
    max_n = 0
    for key in existing_versions:
        m = _VERSION_NUM_RE.match(str(key))
        if m:
            max_n = max(max_n, int(m.group(1)))
    return f"v{max_n + 1}"


def _format_size_human(size_bytes: int) -> str:
    val = float(max(0, int(size_bytes)))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{int(size_bytes)} B"


# ---------------------------------------------------------------------------
# Artifact binary inspectors (.bacodi, .toolpack, .codirouter)
# ---------------------------------------------------------------------------


def inspect_bacodi(path: str | Path, *, verify_sha256: bool = True) -> dict[str, Any]:
    """Inspect a .bacodi file using BacodiFile and compute its base fingerprint."""
    _ensure_repo_imports()
    from codi_dev.format_io import BacodiFile, Flags

    p = Path(path).expanduser()
    with BacodiFile(p, verify_sha256=verify_sha256) as bf:
        h = hashlib.sha256()
        if bf.hadamard is not None:
            h.update(bf.hadamard.pack())
        geom = {
            "hidden_size": bf.manifest.get("hidden_size"),
            "intermediate_size": bf.manifest.get("intermediate_size"),
            "num_layers": bf.manifest.get("num_layers"),
            "layer_types": bf.manifest.get("layer_types"),
            "codi_k": bf.manifest.get("codi_k", 0),
        }
        h.update(json.dumps(geom, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        base_fp_hex = h.hexdigest()

        hidden_size = int(bf.manifest.get("hidden_size") or (bf.hadamard.hidden_size if bf.hadamard else 0))
        num_layers = int(bf.manifest.get("num_layers") or 0)
        codi_k = int(bf.manifest.get("codi_k") or (bf.hadamard.codi_k if bf.hadamard else 0))
        if bf.vocab is not None:
            active_vocab_size = int(bf.vocab.act_to_orig.size)
        else:
            active_vocab_size = int(
                bf.manifest.get("active_vocab_size")
                or bf.manifest.get("vocab_size")
                or 0
            )
        is_rotated = bool(bf.header.flags & int(Flags.HADAMARD_ROTATED))
        sign_seed = int(bf.hadamard.sign_seed) if bf.hadamard is not None else 0
        arch = str(bf.manifest.get("architecture") or bf.manifest.get("arch") or "qwen3_5_hybrid")
        profile = str(bf.manifest.get("profile") or _infer_profile_from_filename(p))
        bacodi_version = int(bf.header.version)

    return {
        "bacodi_version": bacodi_version,
        "arch": arch,
        "profile": profile,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "codi_k": codi_k,
        "active_vocab_size": active_vocab_size,
        "is_rotated": is_rotated,
        "sign_seed": sign_seed,
        "base_fingerprint_sha256": base_fp_hex,
        "size_bytes": int(p.stat().st_size),
        "sha256": sha256_file(p),
    }


def inspect_toolpack(path: str | Path, *, verify_sha256: bool = True) -> dict[str, Any]:
    """Inspect a .toolpack (CODITP01) file via ToolpackFile."""
    _ensure_repo_imports()
    from tools.train.toolpack_io import ToolpackFile, ToolpackFlags

    p = Path(path).expanduser()
    with ToolpackFile(p, verify_sha256=verify_sha256) as tf:
        tools_meta = tf.metadata.get("tools")
        tools: list[str] = []
        if isinstance(tools_meta, list):
            for item in tools_meta:
                if isinstance(item, str) and item.strip():
                    tools.append(item.strip())
                elif isinstance(item, dict) and item.get("name"):
                    tools.append(str(item["name"]).strip())
        if not tools and isinstance(tf.trie_json, dict):
            for item in tf.trie_json.get("tools") or []:
                if isinstance(item, dict) and item.get("name"):
                    tools.append(str(item["name"]).strip())

        lora_r = int(tf.header.lora_rank_max or tf.metadata.get("lora_r") or 0)
        profile = str(tf.metadata.get("profile") or "")
        raw_pack_mode = str(tf.metadata.get("pack_mode") or "").strip().lower()
        if not raw_pack_mode and isinstance(tf.trie_json, dict):
            raw_pack_mode = str(tf.trie_json.get("pack_mode") or "").strip().lower()
        pack_mode = "knowledge" if raw_pack_mode == "knowledge" else "tool"
        info = {
            "toolpack_version": int(tf.header.version),
            "branch_name": str(tf.router.meta.branch_name),
            "parent_branch": str(tf.router.meta.parent_branch),
            "profile": profile,
            "pack_mode": pack_mode,
            "lora_r": lora_r,
            "hidden_size": int(tf.header.hidden_size),
            "num_layers": int(tf.header.num_layers),
            "is_rotated": bool(tf.header.flags & int(ToolpackFlags.HADAMARD_ROTATED)),
            "sign_seed": int(tf.header.sign_seed),
            "base_fingerprint_sha256": tf.header.base_fingerprint_sha256.hex(),
            "tools": tools,
            "description": str(tf.metadata.get("description") or ""),
            "size_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
    return info


def inspect_codirouter(path: str | Path) -> dict[str, Any]:
    """Inspect a .codirouter (CODIRT01) binary router via its 64-byte header + metadata JSON."""
    p = Path(path).expanduser()
    size_bytes = int(p.stat().st_size)
    if size_bytes < 64:
        raise ValueError(f"Router file too small ({size_bytes} B): {p}")

    with open(p, "rb") as fh:
        hdr_raw = fh.read(64)
        (
            magic,
            version,
            hidden_size,
            mlp_hidden,
            num_classes,
            is_rotated,
            sign_seed,
            temperature,
            meta_json_bytes,
            _reserved,
        ) = struct.unpack(_CODIROUTER_HEADER_FMT, hdr_raw)

        if magic not in (b"CODIRT01", b"CODIRT02", b"CODIRT03"):
            raise ValueError(f"Invalid .codirouter magic {magic!r} in {p} (expected CODIRT01/02/03)")
        if version != SUPPORTED_ROUTER_VERSION:
            raise ValueError(f"Unsupported .codirouter version {version} in {p}")
        if mlp_hidden == 0 or num_classes < 2:
            raise ValueError(f"Invalid .codirouter dimensions (H={mlp_hidden}, C={num_classes}) in {p}")

        if magic == b"CODIRT01":
            expected_weights_bytes = (
                mlp_hidden * hidden_size + mlp_hidden + num_classes * mlp_hidden + num_classes
            ) * 4
        elif magic == b"CODIRT02":
            _rl, n_nodes, n_proj = struct.unpack_from("<IHH", _reserved, 0)
            expected_weights_bytes = (
                n_proj * hidden_size + n_proj * 4 + num_classes * mlp_hidden * n_nodes * 8 + num_classes * 4
            )
        else:
            expected_weights_bytes = (
                mlp_hidden * hidden_size + mlp_hidden * 4 + mlp_hidden * 2 + mlp_hidden * 4 + num_classes * 4
            )
        expected_min_size = 64 + meta_json_bytes + expected_weights_bytes
        if size_bytes < expected_min_size:
            raise ValueError(
                f"Truncated .codirouter file {p}: {size_bytes} B < expected {expected_min_size} B"
            )

        meta_raw = fh.read(meta_json_bytes) if meta_json_bytes > 0 else b"{}"
        meta_obj = json.loads(meta_raw.decode("utf-8")) if meta_raw else {}

    parent_branch = str(meta_obj.get("parent") or "")
    classes = [str(c) for c in (meta_obj.get("classes") or [])]

    return {
        "router_format": magic.decode("ascii"),
        "router_version": int(version),
        "hidden_size": int(hidden_size),
        "mlp_hidden": int(mlp_hidden),
        "num_classes": int(num_classes),
        "is_rotated": bool(is_rotated),
        "sign_seed": int(sign_seed),
        "temperature": float(temperature),
        "parent_branch": parent_branch,
        "classes": classes,
        "size_bytes": size_bytes,
        "sha256": sha256_file(p),
    }


# ---------------------------------------------------------------------------
# Manifest builder, Model Card generator, Compatibility checker
# ---------------------------------------------------------------------------


def build_codi_manifest(
    base_bacodi: str | Path | Sequence[str | Path] | None,
    toolpacks_dir: str | Path | Sequence[str | Path] | None = None,
    routers_dir: str | Path | Sequence[str | Path] | None = None,
    release_version: str = "v1.0.0",
    revision: str = "main",
    base_model: str = "Qwen/Qwen3.5-4B",
    language: str = "en",
    existing_manifest: dict[str, Any] | str | Path | None = None,
    *,
    notes: str = "",
    base_profile: str | None = None,
    min_engine_version: str = MIN_ENGINE_VERSION,
    repo_root: str | Path | None = None,
    license_id: str = "apache-2.0",
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Build or incrementally merge a `codi-manifest.json` (codi_hub_manifest_v1).

    Inspects real binary artifacts (.bacodi via BacodiFile, .toolpack via ToolpackFile,
    .codirouter via 64B CODIRT01 header) and merges new versions without deleting
    previous releases, base profiles, toolpack versions, or router versions.
    """
    prev: dict[str, Any] = {}
    if isinstance(existing_manifest, (str, Path)):
        ep = Path(existing_manifest).expanduser()
        if ep.is_file():
            prev = json.loads(ep.read_text(encoding="utf-8"))
    elif isinstance(existing_manifest, dict):
        prev = copy.deepcopy(existing_manifest)

    root_path = Path(repo_root).expanduser() if repo_root is not None else None
    now = _utc_now_iso()

    engine_compat: dict[str, Any] = copy.deepcopy(prev.get("engine_compat") or {})
    releases: dict[str, Any] = copy.deepcopy(prev.get("releases") or {})
    base_map: dict[str, Any] = copy.deepcopy(prev.get("base") or {})
    toolpacks_map: dict[str, Any] = copy.deepcopy(prev.get("toolpacks") or {})
    routers_map: dict[str, Any] = copy.deepcopy(prev.get("routers") or {})

    # 1. Inspect .bacodi base file(s)
    bacodi_paths = _collect_paths(base_bacodi, ".bacodi")
    base_src_dir = (
        Path(base_bacodi).expanduser()
        if isinstance(base_bacodi, (str, Path)) and Path(base_bacodi).expanduser().is_dir()
        else None
    )
    inspected_bases: list[tuple[Path, dict[str, Any]]] = []
    for bp in bacodi_paths:
        info = inspect_bacodi(bp, verify_sha256=verify_sha256)
        inspected_bases.append((bp, info))
        prof_key = info["profile"]
        base_map[prof_key] = {
            "filename": _repo_relative_filename(bp, repo_root=root_path, default_subdir="base", source_dir=base_src_dir),
            "sha256": info["sha256"],
            "size_bytes": info["size_bytes"],
            "revision": revision,
            "codi_k": info["codi_k"],
            "active_vocab_size": info["active_vocab_size"],
        }

    if inspected_bases:
        primary_info = inspected_bases[0][1]
        engine_compat.update(
            {
                "min_engine_version": str(min_engine_version),
                "bacodi_version": primary_info["bacodi_version"],
                "toolpack_version": int(engine_compat.get("toolpack_version", SUPPORTED_TOOLPACK_VERSION)),
                "router_version": int(engine_compat.get("router_version", SUPPORTED_ROUTER_VERSION)),
                "arch": primary_info["arch"],
                "hidden_size": primary_info["hidden_size"],
                "num_layers": primary_info["num_layers"],
                "is_rotated": primary_info["is_rotated"],
                "sign_seed": primary_info["sign_seed"],
                "base_fingerprint_sha256": primary_info["base_fingerprint_sha256"],
            }
        )
    else:
        engine_compat.setdefault("min_engine_version", str(min_engine_version))
        engine_compat.setdefault("bacodi_version", SUPPORTED_BACODI_VERSION)
        engine_compat.setdefault("toolpack_version", SUPPORTED_TOOLPACK_VERSION)
        engine_compat.setdefault("router_version", SUPPORTED_ROUTER_VERSION)

    # 2. Inspect .toolpack file(s) and merge incrementally
    tp_paths = _collect_paths(toolpacks_dir, ".toolpack")
    tp_src_dir = (
        Path(toolpacks_dir).expanduser()
        if isinstance(toolpacks_dir, (str, Path)) and Path(toolpacks_dir).expanduser().is_dir()
        else None
    )
    release_toolpacks: dict[str, str] = {}
    for tp_path in tp_paths:
        tp_info = inspect_toolpack(tp_path, verify_sha256=verify_sha256)
        bname = tp_info["branch_name"]
        entry = {
            "filename": _repo_relative_filename(
                tp_path, repo_root=root_path, default_subdir="toolpacks", source_dir=tp_src_dir
            ),
            "sha256": tp_info["sha256"],
            "size_bytes": tp_info["size_bytes"],
            "revision": revision,
            "parent_branch": tp_info["parent_branch"],
            "profile": tp_info["profile"],
            "lora_r": tp_info["lora_r"],
            "base_fingerprint_sha256": tp_info["base_fingerprint_sha256"],
            "tools": tp_info["tools"],
        }
        rec = toolpacks_map.setdefault(bname, {"latest": "", "versions": {}})
        versions = rec.setdefault("versions", {})
        cur_latest = rec.get("latest") or ""
        if cur_latest and cur_latest in versions and versions[cur_latest].get("sha256") == entry["sha256"]:
            ver_label = cur_latest
        else:
            ver_label = _next_version_label(versions)
            versions[ver_label] = entry
            rec["latest"] = ver_label
        release_toolpacks[bname] = ver_label

        # Fill missing engine_compat geometry if no .bacodi was passed
        engine_compat.setdefault("hidden_size", tp_info["hidden_size"])
        engine_compat.setdefault("num_layers", tp_info["num_layers"])
        engine_compat.setdefault("is_rotated", tp_info["is_rotated"])
        engine_compat.setdefault("sign_seed", tp_info["sign_seed"])
        if not engine_compat.get("base_fingerprint_sha256"):
            engine_compat["base_fingerprint_sha256"] = tp_info["base_fingerprint_sha256"]

    # 3. Inspect .codirouter file(s) and merge incrementally
    rt_paths = _collect_paths(routers_dir, ".codirouter")
    rt_src_dir = (
        Path(routers_dir).expanduser()
        if isinstance(routers_dir, (str, Path)) and Path(routers_dir).expanduser().is_dir()
        else None
    )
    release_routers: dict[str, str] = {}
    for rt_path in rt_paths:
        rt_info = inspect_codirouter(rt_path)
        parent_key = rt_info["parent_branch"] or "root"
        if rt_path.stem.endswith("_k0") and not parent_key.endswith("_k0"):
            parent_key = f"{parent_key}_k0"
        entry = {
            "filename": _repo_relative_filename(
                rt_path, repo_root=root_path, default_subdir="routers", source_dir=rt_src_dir
            ),
            "sha256": rt_info["sha256"],
            "size_bytes": rt_info["size_bytes"],
            "revision": revision,
            "parent_branch": rt_info["parent_branch"],
            "classes": rt_info["classes"],
        }
        rec = routers_map.setdefault(parent_key, {"latest": "", "versions": {}})
        versions = rec.setdefault("versions", {})
        cur_latest = rec.get("latest") or ""
        if cur_latest and cur_latest in versions and versions[cur_latest].get("sha256") == entry["sha256"]:
            ver_label = cur_latest
        else:
            ver_label = _next_version_label(versions)
            versions[ver_label] = entry
            rec["latest"] = ver_label
        release_routers[parent_key] = ver_label

    # 4. Determine release base_profile and record release + "latest"
    chosen_base_profile = base_profile
    if not chosen_base_profile:
        if "w4_lm8_g32" in base_map:
            chosen_base_profile = "w4_lm8_g32"
        elif base_map:
            chosen_base_profile = next(iter(base_map.keys()))
        else:
            chosen_base_profile = ""

    release_entry = {
        "revision": revision,
        "base_profile": chosen_base_profile,
        "toolpacks": release_toolpacks,
        "routers": release_routers,
        "notes": notes,
    }
    releases[release_version] = release_entry
    releases["latest"] = dict(release_entry)

    manifest: dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "base_model": str(base_model),
        "language": str(language),
        "license": str(license_id),
        "created_at": prev.get("created_at") or now,
        "updated_at": now,
        "latest_release": release_version,
        "engine_compat": engine_compat,
        "releases": releases,
        "base": base_map,
        "toolpacks": toolpacks_map,
        "routers": routers_map,
    }
    return manifest


def build_hf_model_card(
    manifest: dict[str, Any],
    repo_id: str,
    description: str = "",
) -> str:
    """Generate a standard Hugging Face Hub README.md with YAML front-matter."""
    base_model = str(manifest.get("base_model") or "Qwen/Qwen3.5-4B")
    lang_raw = manifest.get("language") or "en"
    if isinstance(lang_raw, str):
        languages = [x.strip() for x in lang_raw.split(",") if x.strip()] or ["en"]
    else:
        languages = [str(x).strip() for x in lang_raw if str(x).strip()] or ["en"]
    license_id = str(manifest.get("license") or "apache-2.0")

    ec = manifest.get("engine_compat") or {}
    base_map = manifest.get("base") or {}
    toolpacks_map = manifest.get("toolpacks") or {}
    routers_map = manifest.get("routers") or {}
    releases_map = manifest.get("releases") or {}
    latest_rel = str(manifest.get("latest_release") or "")

    lines: list[str] = [
        "---",
        "library_name: codi-engine",
        f"base_model: {base_model}",
        "tags:",
        "- codi-engine",
        "- bacodi",
        "- toolpack",
        "- tool-calling",
        "language:",
    ]
    for lg in languages:
        lines.append(f"- {lg}")
    lines.extend([
        f"license: {license_id}",
        "---",
        "",
        f"# {repo_id}",
        "",
    ])
    if description.strip():
        lines.extend([description.strip(), ""])
    else:
        lines.extend([
            f"Versioned **codi-engine** bundle built on `{base_model}` containing quantized `.bacodi` base weights, "
            "hot-plug `.toolpack` LoRA branches, and optional `.codirouter` MLP routers.",
            "",
        ])

    # Compatibility section
    fp = str(ec.get("base_fingerprint_sha256") or "")
    fp_short = f"`{fp[:16]}...`" if fp else "n/a"
    lines.extend([
        "## Engine Compatibility",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Manifest Format | `{manifest.get('format', MANIFEST_FORMAT)}` |",
        f"| Min Engine Version | `{ec.get('min_engine_version', MIN_ENGINE_VERSION)}` |",
        f"| Architecture | `{ec.get('arch', 'unknown')}` |",
        f"| Hidden Size / Layers | `{ec.get('hidden_size', 0)}` / `{ec.get('num_layers', 0)}` |",
        f"| Hadamard Rotated | `{bool(ec.get('is_rotated', False))}` (seed: `{ec.get('sign_seed', 0)}`) |",
        f"| Base Fingerprint SHA-256 | {fp_short} |",
        f"| Binary Formats | `bacodi v{ec.get('bacodi_version', 1)}` / `toolpack v{ec.get('toolpack_version', 1)}` / `router v{ec.get('router_version', 1)}` |",
        "",
    ])

    # Base profiles table
    if base_map:
        lines.extend([
            "## Base `.bacodi` Profiles",
            "",
            "| Profile | File | Size | CODI K | Active Vocab | Revision |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for prof, entry in sorted(base_map.items()):
            lines.append(
                f"| `{prof}` | `{entry.get('filename', '')}` | "
                f"{_format_size_human(int(entry.get('size_bytes', 0)))} | "
                f"{entry.get('codi_k', 0)} | {entry.get('active_vocab_size', 0)} | "
                f"`{entry.get('revision', 'main')}` |"
            )
        lines.append("")

    # Toolpacks table
    if toolpacks_map:
        lines.extend([
            "## Modular `.toolpack` Branches",
            "",
            "| Branch | Parent | Latest | Versions | Profile | LoRA r | Size | Tools |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for branch, rec in sorted(toolpacks_map.items()):
            latest_v = str(rec.get("latest") or "")
            vers = rec.get("versions") or {}
            entry = vers.get(latest_v) or {}
            ver_list = ", ".join(sorted(vers.keys()))
            tools_list = ", ".join(entry.get("tools") or []) or "-"
            parent = entry.get("parent_branch") or "-"
            lines.append(
                f"| `{branch}` | `{parent}` | `{latest_v}` | {ver_list} | "
                f"`{entry.get('profile') or '-'}` | {entry.get('lora_r', 0)} | "
                f"{_format_size_human(int(entry.get('size_bytes', 0)))} | {tools_list} |"
            )
        lines.append("")

    # Routers table
    if routers_map:
        lines.extend([
            "## Routers (`.codirouter`)",
            "",
            "| Parent Node | Latest | Versions | Size | Classes |",
            "| --- | --- | --- | --- | --- |",
        ])
        for parent_key, rec in sorted(routers_map.items()):
            latest_v = str(rec.get("latest") or "")
            vers = rec.get("versions") or {}
            entry = vers.get(latest_v) or {}
            ver_list = ", ".join(sorted(vers.keys()))
            classes_str = ", ".join(entry.get("classes") or []) or "-"
            lines.append(
                f"| `{parent_key}` | `{latest_v}` | {ver_list} | "
                f"{_format_size_human(int(entry.get('size_bytes', 0)))} | {classes_str} |"
            )
        lines.append("")

    # Releases table
    concrete_releases = [k for k in releases_map if k != "latest"]
    if concrete_releases:
        lines.extend([
            "## Releases",
            "",
            "| Release | Revision | Base Profile | Toolpacks | Notes |",
            "| --- | --- | --- | --- | --- |",
        ])
        for rel_name in concrete_releases:
            rel = releases_map[rel_name]
            tps = ", ".join(f"{k}@{v}" for k, v in sorted((rel.get("toolpacks") or {}).items())) or "-"
            tag = f"`{rel_name}` (latest)" if rel_name == latest_rel else f"`{rel_name}`"
            notes_txt = str(rel.get("notes") or "-").replace("\n", " ")
            lines.append(
                f"| {tag} | `{rel.get('revision', 'main')}` | `{rel.get('base_profile', '')}` | {tps} | {notes_txt} |"
            )
        lines.append("")

    # Usage snippet
    sample_branch = next(iter(sorted(toolpacks_map.keys())), "my-branch")
    sample_profile = next(iter(sorted(base_map.keys())), "w4_lm8_g32")
    lines.extend([
        "## Quickstart (`codi-engine`)",
        "",
        "```python",
        "from codi_runtime.hub import CodiHubClient, check_manifest_compatibility",
        "",
        "hub = CodiHubClient()",
        f'manifest = hub.fetch_manifest("{repo_id}")',
        "ok, reasons = check_manifest_compatibility(manifest)",
        "assert ok, reasons",
        "",
        "# Download a single hot-plug .toolpack (no base re-download needed)",
        f'tp_path = hub.download_toolpack("{repo_id}", "{sample_branch}", version="latest")',
        "",
        "# Or download a complete pinned release",
        f'bundle = hub.download_release("{repo_id}", release="latest", base_profile="{sample_profile}")',
        "```",
        "",
    ])
    return "\n".join(lines)


def _extract_engine_field(engine_info: Any, key: str, default: Any = None) -> Any:
    if engine_info is None:
        return default
    if isinstance(engine_info, dict):
        return engine_info.get(key, default)
    return getattr(engine_info, key, default)


def check_manifest_compatibility(
    manifest: dict[str, Any],
    engine_info: Any = None,
    expected_sign_seed: int | None = None,
    expected_base_fp: str | bytes | None = None,
) -> tuple[bool, list[str]]:
    """Validate manifest compatibility BEFORE downloading large binary weights.

    Returns `(ok, reasons)` where `reasons` is empty when compatible.
    """
    reasons: list[str] = []
    if not isinstance(manifest, dict):
        return False, ["Manifest must be a JSON object"]

    fmt = manifest.get("format")
    if fmt != MANIFEST_FORMAT:
        reasons.append(f"Unsupported manifest format: {fmt!r} (expected {MANIFEST_FORMAT!r})")

    ec = manifest.get("engine_compat")
    if not isinstance(ec, dict):
        reasons.append("Missing or invalid 'engine_compat' section in manifest")
        return False, reasons

    # Binary container version checks
    bacodi_ver = ec.get("bacodi_version")
    if bacodi_ver is not None and int(bacodi_ver) != SUPPORTED_BACODI_VERSION:
        reasons.append(f"Unsupported bacodi_version={bacodi_ver} (supported: {SUPPORTED_BACODI_VERSION})")

    tp_ver = ec.get("toolpack_version")
    if tp_ver is not None and int(tp_ver) != SUPPORTED_TOOLPACK_VERSION:
        reasons.append(f"Unsupported toolpack_version={tp_ver} (supported: {SUPPORTED_TOOLPACK_VERSION})")

    rt_ver = ec.get("router_version")
    if rt_ver is not None and int(rt_ver) != SUPPORTED_ROUTER_VERSION:
        reasons.append(f"Unsupported router_version={rt_ver} (supported: {SUPPORTED_ROUTER_VERSION})")

    # Engine semver check
    min_ver_str = str(ec.get("min_engine_version") or "").strip()
    cur_ver_str = str(_extract_engine_field(engine_info, "engine_version", ENGINE_VERSION) or ENGINE_VERSION).strip()
    min_ver = _parse_semver(min_ver_str)
    cur_ver = _parse_semver(cur_ver_str)
    if min_ver is not None and cur_ver is not None and cur_ver < min_ver:
        reasons.append(f"Engine version {cur_ver_str} < required min_engine_version {min_ver_str}")

    # Geometry checks against engine_info (dict, CodiModelInfo, or object)
    if engine_info is not None:
        eng_h = _extract_engine_field(engine_info, "hidden_size")
        man_h = ec.get("hidden_size")
        if eng_h and man_h and int(eng_h) != int(man_h):
            reasons.append(f"hidden_size mismatch: engine={int(eng_h)}, manifest={int(man_h)}")

        eng_layers = _extract_engine_field(engine_info, "num_layers")
        man_layers = ec.get("num_layers")
        if eng_layers and man_layers and int(eng_layers) != int(man_layers):
            reasons.append(f"num_layers mismatch: engine={int(eng_layers)}, manifest={int(man_layers)}")

        eng_arch = _extract_engine_field(engine_info, "arch") or _extract_engine_field(engine_info, "architecture")
        man_arch = ec.get("arch")
        if eng_arch and man_arch and str(eng_arch) != str(man_arch):
            reasons.append(f"architecture mismatch: engine={eng_arch!r}, manifest={man_arch!r}")

        eng_rot = _extract_engine_field(engine_info, "is_rotated")
        man_rot = ec.get("is_rotated")
        if eng_rot is not None and man_rot is not None and bool(eng_rot) != bool(man_rot):
            reasons.append(f"Hadamard rotation mismatch: engine={bool(eng_rot)}, manifest={bool(man_rot)}")

    # Sign seed validation
    exp_seed = expected_sign_seed
    if exp_seed is None:
        exp_seed = _extract_engine_field(engine_info, "sign_seed")
    if exp_seed is not None:
        man_rot = ec.get("is_rotated", True)
        man_seed = ec.get("sign_seed")
        if man_rot and (man_seed is None or int(man_seed) != int(exp_seed)):
            reasons.append(f"sign_seed mismatch: expected={int(exp_seed)}, manifest={man_seed}")

    # Base fingerprint validation
    exp_fp = _normalize_fp_hex(expected_base_fp)
    if not exp_fp:
        exp_fp = _normalize_fp_hex(_extract_engine_field(engine_info, "base_fingerprint_sha256"))
    if exp_fp:
        man_fp = _normalize_fp_hex(ec.get("base_fingerprint_sha256"))
        if not man_fp:
            reasons.append("Manifest is missing base_fingerprint_sha256")
        elif man_fp != exp_fp:
            reasons.append(
                f"base_fingerprint_sha256 mismatch: expected={exp_fp[:16]}..., manifest={man_fp[:16]}..."
            )

    return (len(reasons) == 0, reasons)


# ---------------------------------------------------------------------------
# Hugging Face Hub client (lazy import)
# ---------------------------------------------------------------------------


def _import_hf_hub() -> Any:
    try:
        import huggingface_hub  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required for CodiHubClient. "
            "Install it with: pip install huggingface_hub"
        ) from exc
    return huggingface_hub


class CodiHubClient:
    """Thin, version-aware Hugging Face Hub client for single-repo codi-engine bundles."""

    def __init__(
        self,
        *,
        cache_dir: str | Path | None = None,
        token: str | None = None,
        hf_hub_download_fn: Callable[..., str | Path] | None = None,
        hf_api_cls: Any = None,
    ):
        self.cache_dir = str(Path(cache_dir).expanduser()) if cache_dir is not None else None
        self.token = token
        self._hf_hub_download_fn = hf_hub_download_fn
        self._hf_api_cls = hf_api_cls

    def _download(
        self,
        *,
        repo_id: str,
        filename: str,
        revision: str = "main",
        token: str | None = None,
        local_dir: str | Path | None = None,
    ) -> Path:
        eff_token = token if token is not None else self.token
        kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "filename": filename,
            "revision": revision,
            "token": eff_token,
        }
        if self.cache_dir is not None:
            kwargs["cache_dir"] = self.cache_dir
        if local_dir is not None:
            kwargs["local_dir"] = str(Path(local_dir).expanduser())

        if self._hf_hub_download_fn is not None:
            return Path(self._hf_hub_download_fn(**kwargs))

        hf = _import_hf_hub()
        kwargs["library_name"] = "codi-engine"
        kwargs["library_version"] = ENGINE_VERSION
        return Path(hf.hf_hub_download(**kwargs))

    def _get_api(self, token: str | None = None) -> Any:
        eff_token = token if token is not None else self.token
        if self._hf_api_cls is not None:
            return self._hf_api_cls(token=eff_token)
        hf = _import_hf_hub()
        return hf.HfApi(token=eff_token)

    def fetch_manifest(
        self,
        repo_id: str,
        revision: str = "main",
        token: str | None = None,
    ) -> dict[str, Any]:
        """Download and parse only `codi-manifest.json` (~2 KB)."""
        manifest_path = self._download(
            repo_id=repo_id,
            filename=MANIFEST_FILENAME,
            revision=revision,
            token=token,
        )
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid {MANIFEST_FILENAME} in {repo_id}: expected JSON object")
        return data

    def list_versions(self, manifest: dict[str, Any]) -> dict[str, Any]:
        """List available bundle releases, base profiles, toolpack versions, and router versions."""
        releases_map = manifest.get("releases") or {}
        toolpacks_map = manifest.get("toolpacks") or {}
        routers_map = manifest.get("routers") or {}
        base_map = manifest.get("base") or {}

        return {
            "latest_release": manifest.get("latest_release") or ("latest" if "latest" in releases_map else ""),
            "releases": sorted(k for k in releases_map.keys() if k != "latest"),
            "base_profiles": sorted(base_map.keys()),
            "toolpacks": {
                branch: {
                    "latest": rec.get("latest", ""),
                    "versions": sorted((rec.get("versions") or {}).keys()),
                }
                for branch, rec in sorted(toolpacks_map.items())
            },
            "routers": {
                parent: {
                    "latest": rec.get("latest", ""),
                    "versions": sorted((rec.get("versions") or {}).keys()),
                }
                for parent, rec in sorted(routers_map.items())
            },
        }

    def download_toolpack(
        self,
        repo_id: str,
        branch_name: str,
        version: str = "latest",
        token: str | None = None,
        *,
        revision: str = "main",
        engine_info: Any = None,
        expected_sign_seed: int | None = None,
        expected_base_fp: str | bytes | None = None,
        verify_sha256: bool = True,
        local_dir: str | Path | None = None,
    ) -> Path:
        """Download a single `.toolpack` version after verifying manifest compatibility."""
        manifest = self.fetch_manifest(repo_id, revision=revision, token=token)
        ok, reasons = check_manifest_compatibility(
            manifest,
            engine_info=engine_info,
            expected_sign_seed=expected_sign_seed,
            expected_base_fp=expected_base_fp,
        )
        if not ok:
            raise ValueError(f"Incompatible codi-manifest for {repo_id}: {'; '.join(reasons)}")

        toolpacks_map = manifest.get("toolpacks") or {}
        if branch_name not in toolpacks_map:
            avail = ", ".join(sorted(toolpacks_map.keys())) or "(none)"
            raise KeyError(f"Toolpack branch {branch_name!r} not found in {repo_id}. Available: {avail}")

        rec = toolpacks_map[branch_name]
        versions = rec.get("versions") or {}
        resolved_ver = str(rec.get("latest") or "") if version == "latest" else str(version)
        if resolved_ver not in versions:
            avail_v = ", ".join(sorted(versions.keys())) or "(none)"
            raise KeyError(
                f"Version {version!r} (resolved={resolved_ver!r}) not found for toolpack {branch_name!r}. "
                f"Available: {avail_v}"
            )

        ver_entry = versions[resolved_ver]
        # Verify per-toolpack base_fingerprint_sha256 if caller expects a specific base
        exp_fp = _normalize_fp_hex(expected_base_fp) or _normalize_fp_hex(
            _extract_engine_field(engine_info, "base_fingerprint_sha256")
        )
        tp_fp = _normalize_fp_hex(ver_entry.get("base_fingerprint_sha256"))
        if exp_fp and tp_fp and tp_fp != exp_fp:
            raise ValueError(
                f"Toolpack {branch_name}@{resolved_ver} base_fingerprint_sha256 mismatch: "
                f"expected={exp_fp[:16]}..., toolpack={tp_fp[:16]}..."
            )

        dl_rev = str(ver_entry.get("revision") or revision)
        dl_path = self._download(
            repo_id=repo_id,
            filename=str(ver_entry["filename"]),
            revision=dl_rev,
            token=token,
            local_dir=local_dir,
        )
        expected_sha = str(ver_entry.get("sha256") or "").strip().lower()
        if verify_sha256 and expected_sha:
            actual_sha = sha256_file(dl_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {branch_name}@{resolved_ver} ({dl_path.name}): "
                    f"expected={expected_sha[:16]}..., got={actual_sha[:16]}..."
                )
        return dl_path

    def download_release(
        self,
        repo_id: str,
        release: str = "latest",
        base_profile: str = "w4_lm8_g32",
        branches: Sequence[str] | None = None,
        token: str | None = None,
        *,
        revision: str = "main",
        engine_info: Any = None,
        expected_sign_seed: int | None = None,
        expected_base_fp: str | bytes | None = None,
        verify_sha256: bool = True,
        local_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Download a full or partial release (base .bacodi + selected toolpacks + routers)."""
        manifest = self.fetch_manifest(repo_id, revision=revision, token=token)
        ok, reasons = check_manifest_compatibility(
            manifest,
            engine_info=engine_info,
            expected_sign_seed=expected_sign_seed,
            expected_base_fp=expected_base_fp,
        )
        if not ok:
            raise ValueError(f"Incompatible codi-manifest for {repo_id}: {'; '.join(reasons)}")

        releases_map = manifest.get("releases") or {}
        if release not in releases_map:
            avail = ", ".join(sorted(releases_map.keys())) or "(none)"
            raise KeyError(f"Release {release!r} not found in {repo_id}. Available: {avail}")
        rel_entry = releases_map[release]
        rel_rev = str(rel_entry.get("revision") or revision)

        # Base .bacodi
        base_map = manifest.get("base") or {}
        prof = base_profile or str(rel_entry.get("base_profile") or "")
        if prof not in base_map:
            avail_p = ", ".join(sorted(base_map.keys())) or "(none)"
            raise KeyError(f"Base profile {prof!r} not found in {repo_id}. Available: {avail_p}")
        base_entry = base_map[prof]
        base_path = self._download(
            repo_id=repo_id,
            filename=str(base_entry["filename"]),
            revision=str(base_entry.get("revision") or rel_rev),
            token=token,
            local_dir=local_dir,
        )
        if verify_sha256 and base_entry.get("sha256"):
            got = sha256_file(base_path)
            if got != str(base_entry["sha256"]).lower():
                raise ValueError(f"SHA-256 mismatch for base profile {prof}")

        # Selected toolpacks
        rel_tps = rel_entry.get("toolpacks") or {}
        toolpacks_map = manifest.get("toolpacks") or {}
        selected_branches = list(branches) if branches is not None else sorted(rel_tps.keys())
        downloaded_toolpacks: dict[str, Path] = {}
        for bname in selected_branches:
            if bname not in toolpacks_map:
                raise KeyError(f"Toolpack branch {bname!r} not found in {repo_id}")
            rec = toolpacks_map[bname]
            ver_label = str(rel_tps.get(bname) or rec.get("latest") or "")
            ver_entry = (rec.get("versions") or {}).get(ver_label)
            if not ver_entry:
                raise KeyError(f"Toolpack {bname}@{ver_label} not found in manifest")
            tp_path = self._download(
                repo_id=repo_id,
                filename=str(ver_entry["filename"]),
                revision=str(ver_entry.get("revision") or rel_rev),
                token=token,
                local_dir=local_dir,
            )
            if verify_sha256 and ver_entry.get("sha256"):
                got = sha256_file(tp_path)
                if got != str(ver_entry["sha256"]).lower():
                    raise ValueError(f"SHA-256 mismatch for toolpack {bname}@{ver_label}")
            downloaded_toolpacks[bname] = tp_path

        # Routers pinned in the release
        rel_routers = rel_entry.get("routers") or {}
        routers_map = manifest.get("routers") or {}
        downloaded_routers: dict[str, Path] = {}
        for parent_key, ver_label in sorted(rel_routers.items()):
            rec = routers_map.get(parent_key) or {}
            ver_entry = (rec.get("versions") or {}).get(ver_label)
            if not ver_entry:
                raise KeyError(f"Router {parent_key}@{ver_label} not found in manifest")
            rt_path = self._download(
                repo_id=repo_id,
                filename=str(ver_entry["filename"]),
                revision=str(ver_entry.get("revision") or rel_rev),
                token=token,
                local_dir=local_dir,
            )
            if verify_sha256 and ver_entry.get("sha256"):
                got = sha256_file(rt_path)
                if got != str(ver_entry["sha256"]).lower():
                    raise ValueError(f"SHA-256 mismatch for router {parent_key}@{ver_label}")
            downloaded_routers[parent_key] = rt_path

        return {
            "repo_id": repo_id,
            "release": release,
            "revision": rel_rev,
            "base_profile": prof,
            "manifest": manifest,
            "base": base_path,
            "toolpacks": downloaded_toolpacks,
            "routers": downloaded_routers,
        }

    def publish_to_hf(
        self,
        repo_id: str,
        local_dir: str | Path,
        release_version: str = "v1.0.0",
        toolpack_tags: dict[str, str] | Sequence[str] | None = None,
        create_repo: bool = True,
        private: bool = True,
        token: str | None = None,
        *,
        commit_message: str | None = None,
    ) -> dict[str, Any]:
        """Upload a staged bundle directory to HF Hub and create native Git tags."""
        folder = Path(local_dir).expanduser().resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"Local staging directory not found: {folder}")

        api = self._get_api(token=token)
        if create_repo:
            api.create_repo(
                repo_id=repo_id,
                repo_type="model",
                private=bool(private),
                exist_ok=True,
            )

        msg = commit_message or f"Release {release_version} (codi-engine)"
        commit_info = api.upload_folder(
            repo_id=repo_id,
            folder_path=str(folder),
            repo_type="model",
            commit_message=msg,
        )

        # Build list of Git tags: release tag + per-toolpack tags (tp/<branch>-<ver>)
        tags_to_create: list[str] = []
        if release_version and release_version != "main":
            tags_to_create.append(str(release_version))

        if isinstance(toolpack_tags, dict):
            for branch, ver in sorted(toolpack_tags.items()):
                tags_to_create.append(f"tp/{branch}-{ver}")
        elif toolpack_tags is not None:
            for raw_tag in toolpack_tags:
                t = str(raw_tag).strip()
                if t:
                    tags_to_create.append(t)
        else:
            # Auto-derive per-toolpack tags from codi-manifest.json if present
            manifest_file = folder / MANIFEST_FILENAME
            if manifest_file.is_file():
                man = json.loads(manifest_file.read_text(encoding="utf-8"))
                rel = (man.get("releases") or {}).get(release_version) or (man.get("releases") or {}).get("latest") or {}
                for branch, ver in sorted((rel.get("toolpacks") or {}).items()):
                    tags_to_create.append(f"tp/{branch}-{ver}")

        created_tags: list[str] = []
        seen_tags: set[str] = set()
        for tag in tags_to_create:
            if tag in seen_tags:
                continue
            seen_tags.add(tag)
            api.create_tag(
                repo_id=repo_id,
                tag=tag,
                repo_type="model",
                exist_ok=True,
            )
            created_tags.append(tag)

        return {
            "repo_id": repo_id,
            "release_version": release_version,
            "tags": created_tags,
            "commit_url": getattr(commit_info, "commit_url", None),
        }
