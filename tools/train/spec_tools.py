"""Shared spec, CSV, hardware detection, and release-versioning utilities.

Used by both `tools/train/codi_train.py` CLI subcommands (`hardware`,
`import-csv`, `export-csv`, `manifest --version auto`, `publish-hf --version auto`)
and `codi-studio`.
"""
from __future__ import annotations

import csv
import io
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


def detect_hardware(workdir: Path, repo_root: Path | None = None) -> dict[str, Any]:
    """Detect GPUs, Apple Silicon MPS, CPU, RAM, Disk, and compiled native libs."""
    root = repo_root or Path(__file__).resolve().parents[2]
    gpus: list[dict[str, Any]] = []
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0:
            for line in proc.stdout.strip().splitlines():
                parts = [c.strip() for c in line.split(",")]
                if len(parts) >= 4:
                    total_mb = int(float(parts[2]))
                    free_mb = int(float(parts[3]))
                    gpus.append(
                        {
                            "index": int(parts[0]),
                            "name": parts[1],
                            "vram_total_gb": round(total_mb / 1024.0, 1),
                            "vram_free_gb": round(free_mb / 1024.0, 1),
                            "driver": parts[4] if len(parts) > 4 else "",
                            "vendor": "nvidia",
                        }
                    )
    except Exception:
        pass

    sys_name = platform.system()
    machine = platform.machine().lower()
    has_mps = sys_name == "Darwin" and machine in ("arm64", "aarch64")

    cpu_cores = os.cpu_count() or 1
    cpu_model = platform.processor() or machine
    if sys_name == "Linux" and Path("/proc/cpuinfo").exists():
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass

    ram_total_gb = 0.0
    ram_avail_gb = 0.0
    if sys_name == "Linux" and Path("/proc/meminfo").exists():
        try:
            mem_kv: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    num = v.strip().split()[0]
                    if num.isdigit():
                        mem_kv[k.strip()] = int(num)
            ram_total_gb = round(mem_kv.get("MemTotal", 0) / (1024.0 ** 2), 1)
            ram_avail_gb = round(mem_kv.get("MemAvailable", mem_kv.get("MemFree", 0)) / (1024.0 ** 2), 1)
        except Exception:
            pass
    elif hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            ram_total_gb = round((pages * page_sz) / (1024.0 ** 3), 1)
            ram_avail_gb = ram_total_gb
        except Exception:
            pass

    disk_free_gb = 0.0
    disk_total_gb = 0.0
    try:
        Path(workdir).mkdir(parents=True, exist_ok=True)
        du = shutil.disk_usage(workdir)
        disk_free_gb = round(du.free / (1024.0 ** 3), 1)
        disk_total_gb = round(du.total / (1024.0 ** 3), 1)
    except Exception:
        pass

    backend_candidates = {
        "cuda": [root / "build" / "libcodi.so"],
        "cpu": [root / "build-cpu" / "libcodi_cpu.so", root / "build-cpu" / "libcodi_cpu_avx2.so"],
        "vulkan": [root / "build-vulkan" / "libcodi_vulkan.so", root / "build" / "libcodi_vulkan.so"],
        "metal": [root / "build-metal" / "libcodi_metal.dylib"],
    }
    backends: dict[str, dict[str, Any]] = {}
    for name, paths in backend_candidates.items():
        found = next((p for p in paths if p.exists()), None)
        backends[name] = {
            "available": found is not None,
            "path": str(found.relative_to(root)) if found else str(paths[0].relative_to(root)),
        }

    max_vram = max((g["vram_total_gb"] for g in gpus), default=0.0)
    if gpus:
        device = "cuda:0"
        engine_backend = "cuda" if backends["cuda"]["available"] else ("cpu" if backends["cpu"]["available"] else "auto")
        if max_vram >= 22.0:
            rec_model = "Qwen/Qwen3.5-4B"
            rec_profile = "toolpack_std"
            rec_r = 16
            eta_hint = "~6-9 min / branch (24 GB+ GPU)"
        elif max_vram >= 12.0:
            rec_model = "Qwen/Qwen3.5-4B"
            rec_profile = "toolpack_std"
            rec_r = 16
            eta_hint = "~8-12 min / branch (12-16 GB GPU)"
        elif max_vram >= 7.5:
            rec_model = "Qwen/Qwen3.5-2B"
            rec_profile = "toolpack_lite"
            rec_r = 16
            eta_hint = "~5-8 min / branch (8 GB GPU)"
        else:
            rec_model = "Qwen/Qwen3.5-0.8B"
            rec_profile = "toolpack_lite"
            rec_r = 8
            eta_hint = "~4-6 min / branch (< 8 GB GPU)"
    elif has_mps:
        device = "mps"
        engine_backend = "metal" if backends["metal"]["available"] else "cpu"
        rec_model = "Qwen/Qwen3.5-4B" if ram_total_gb >= 24.0 else "Qwen/Qwen3.5-2B"
        rec_profile = "toolpack_lite"
        rec_r = 16
        eta_hint = "~15-25 min / branch (Apple Silicon MPS)"
    else:
        device = "cpu"
        engine_backend = "cpu" if backends["cpu"]["available"] else "auto"
        rec_model = "Qwen/Qwen3.5-0.8B" if ram_total_gb < 16.0 else "Qwen/Qwen3.5-2B"
        rec_profile = "toolpack_lite"
        rec_r = 8
        eta_hint = "~30-60+ min / branch (CPU-only; GPU recommended for training)"

    return {
        "os": sys_name,
        "arch": machine,
        "gpus": gpus,
        "mps": has_mps,
        "cpu": {"cores": cpu_cores, "model": cpu_model},
        "ram": {"total_gb": ram_total_gb, "available_gb": ram_avail_gb},
        "disk": {"free_gb": disk_free_gb, "total_gb": disk_total_gb},
        "backends": backends,
        "recommended": {
            "base_model": rec_model,
            "profile": rec_profile,
            "lora_r": rec_r,
            "device": device,
            "engine_backend": engine_backend,
            "eta_hint": eta_hint,
        },
    }


def parse_csv_to_specs(csv_text: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse CSV with columns:
    [parent_branch,]branch,tool_name,tool_description,param_name,param_type,required,param_description
    into (tools_schema, tree_spec). Supports arbitrary N-level parent_branch paths.
    """
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if not reader.fieldnames:
        raise ValueError("Empty CSV or missing header row.")

    norm_fields = {f.strip().lower(): f for f in reader.fieldnames if f}
    if "branch" not in norm_fields or "tool_name" not in norm_fields:
        raise ValueError("CSV must include at least 'branch' and 'tool_name' columns.")

    def _col(row: dict[str, Any], key: str) -> str:
        orig = norm_fields.get(key)
        return (row.get(orig) or "").strip() if orig else ""

    branches: dict[str, dict[str, Any]] = {}
    tools_by_name: dict[str, dict[str, Any]] = {}
    tool_order: list[str] = []

    for row in reader:
        branch = _col(row, "branch")
        parent_branch = (_col(row, "parent_branch") or _col(row, "parent")).strip().strip("/")
        tool_name = _col(row, "tool_name")
        if not branch or not tool_name:
            continue

        if branch not in branches:
            branches[branch] = {
                "parent": parent_branch,
                "description": f"{branch} tools",
                "tools": [],
            }
        elif parent_branch and not branches[branch].get("parent"):
            branches[branch]["parent"] = parent_branch
        if tool_name not in branches[branch]["tools"]:
            branches[branch]["tools"].append(tool_name)

        tool_desc = _col(row, "tool_description")
        param_name = _col(row, "param_name")
        param_type_raw = _col(row, "param_type") or "string"
        required_raw = _col(row, "required").lower()
        param_desc = _col(row, "param_description")

        if tool_name not in tools_by_name:
            tools_by_name[tool_name] = {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": tool_desc or f"Execute {tool_name}.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                    },
                },
            }
            tool_order.append(tool_name)
        elif tool_desc and tools_by_name[tool_name]["function"]["description"].startswith("Execute "):
            tools_by_name[tool_name]["function"]["description"] = tool_desc

        if param_name:
            prop: dict[str, Any] = {}
            if param_type_raw.lower().startswith("enum:"):
                vals = [v.strip() for v in param_type_raw.split(":", 1)[1].split("|") if v.strip()]
                prop["type"] = "string"
                if vals:
                    prop["enum"] = vals
            else:
                pt = param_type_raw.lower()
                if pt not in ("string", "integer", "number", "boolean", "array", "object"):
                    pt = "string"
                prop["type"] = pt
            if param_desc:
                prop["description"] = param_desc

            params = tools_by_name[tool_name]["function"]["parameters"]
            params["properties"][param_name] = prop
            if required_raw in ("true", "1", "yes", "y", "si", "sí") and param_name not in params["required"]:
                params["required"].append(param_name)

    tools_schema = [tools_by_name[name] for name in tool_order if name != "escalate"]
    tree_spec = {"branches": branches}
    return tools_schema, tree_spec


def export_specs_to_csv(tools_schema: list[dict[str, Any]], tree_spec: dict[str, Any]) -> str:
    """Serialize tools_schema + tree_spec to CSV."""
    tool_to_branch: dict[str, str] = {}
    branches = (tree_spec or {}).get("branches") or {}
    for b_name, b_meta in branches.items():
        for t_name in (b_meta.get("tools") or []):
            tool_to_branch[t_name] = b_name

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["parent_branch", "branch", "tool_name", "tool_description", "param_name", "param_type", "required", "param_description"]
    )

    seen_tools: set[str] = set()
    for item in tools_schema or []:
        fn = item.get("function") or item
        t_name = str(fn.get("name") or "").strip()
        if not t_name:
            continue
        seen_tools.add(t_name)
        b_name = tool_to_branch.get(t_name, "default")
        p_branch = str((branches.get(b_name) or {}).get("parent") or "").strip()
        t_desc = str(fn.get("description") or "")
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        req_set = set(params.get("required") or [])
        if not props:
            writer.writerow([p_branch, b_name, t_name, t_desc, "", "", "", ""])
        else:
            for p_name, p_meta in props.items():
                p_type = str(p_meta.get("type") or "string")
                if p_meta.get("enum"):
                    p_type = "enum:" + "|".join(str(x) for x in p_meta["enum"])
                p_req = "true" if p_name in req_set else "false"
                p_desc = str(p_meta.get("description") or "")
                writer.writerow([p_branch, b_name, t_name, t_desc, p_name, p_type, p_req, p_desc])

    for b_name, b_meta in branches.items():
        p_branch = str((b_meta or {}).get("parent") or "").strip()
        for t_name in (b_meta.get("tools") or []):
            if t_name not in seen_tools:
                writer.writerow([p_branch, b_name, t_name, b_meta.get("description") or "", "reason", "string", "true", "Reason for escalation."])

    return buf.getvalue()


def bump_patch_version(ver: str) -> str:
    m = re.match(r"^(v?)(\d+)\.(\d+)\.(\d+)(.*)$", (ver or "").strip())
    if not m:
        return "v1.0.1"
    prefix, maj, min_, pat, suffix = m.groups()
    return f"{prefix or 'v'}{maj}.{min_}.{int(pat) + 1}{suffix}"


def resolve_next_version(
    requested: str,
    release_dir: Path,
    repo_id: str = "",
    token: str = "",
) -> str:
    """Fetch existing remote codi-manifest.json (if any) and auto-bump version if already released."""
    rel_dir = Path(release_dir)
    rel_dir.mkdir(parents=True, exist_ok=True)
    local_mf_path = rel_dir / "codi-manifest.json"

    def _read_mf() -> dict[str, Any]:
        if local_mf_path.is_file():
            try:
                return json.loads(local_mf_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    local_mf = _read_mf()
    if repo_id and "/" in repo_id and (not local_mf or local_mf.get("repo_id") != repo_id):
        try:
            from huggingface_hub import hf_hub_download  # type: ignore

            dl = hf_hub_download(
                repo_id=repo_id,
                filename="codi-manifest.json",
                token=token or None,
            )
            shutil.copy2(dl, local_mf_path)
            local_mf = _read_mf()
        except Exception:
            pass

    existing_versions = {
        str(r.get("version") or "").strip()
        for r in (local_mf.get("releases") or [])
        if isinstance(r, dict)
    }
    if isinstance(local_mf.get("releases"), dict):
        existing_versions.update(str(k).strip() for k in local_mf["releases"].keys())

    cur = (requested or "").strip()
    if not cur or cur.lower() == "auto":
        cur = str(local_mf.get("latest_release") or "v1.0.0").strip()
        if cur in existing_versions:
            cur = bump_patch_version(cur)
    while cur in existing_versions:
        cur = bump_patch_version(cur)
    return cur
