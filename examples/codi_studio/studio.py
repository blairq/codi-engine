#!/usr/bin/env python3
"""codi-studio — Self-contained 7-Step Tool Tree Wizard for codi-engine.

Pure Python standard library HTTP/SSE backend orchestrating:
  1. Hardware detection & frozen base .bacodi preparation (`codi_train.py prepare-base`)
  2. Tools schema & Tool Tree design (JSON + CSV import/export + 20-tool demo)
  3. Synthetic corpus generation & zero-leakage partitioning (`gen_corpus.py` + `split-tree`)
  4. Native directional CDNV separability audit (`codi_train.py cdnv --engine-backend auto`)
  5. Modular .toolpack LoRA training & joint router calibration (`toolpack` + `router`)
  6. Hold-out evaluation (`eval_tooltree_detailed.py`) & managed `codi-server` test launcher
  7. Manifest generation & single-repo Hugging Face Hub publishing (`manifest` + `publish-hf`)

Usage:
  python3 examples/codi_studio/studio.py --host 0.0.0.0 --port 8090 --workdir ./runs/studio
"""
from __future__ import annotations

import argparse
import atexit
import csv
import hashlib
import io
import json
import os
import platform
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import urllib.request
from urllib.parse import parse_qs, quote, urlparse

STUDIO_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDIO_DIR.parent.parent
STATIC_DIR = STUDIO_DIR / "static"
SAMPLE_JSON_PATH = STUDIO_DIR / "sample_20_tools.json"
SAMPLE_CSV_PATH = STUDIO_DIR / "sample_20_tools.csv"

CODI_TRAIN_SCRIPT = REPO_ROOT / "tools" / "train" / "codi_train.py"
ROUTER_TREE_SCRIPT = REPO_ROOT / "tools" / "train" / "train_mlp_router_tree.py"
GEN_CORPUS_SCRIPT = REPO_ROOT / "tools" / "train" / "gen_corpus.py"
EVAL_SCRIPT = REPO_ROOT / "tools" / "eval_tooltree_detailed.py"
CODI_SERVER_SCRIPT = REPO_ROOT / "examples" / "codi_server" / "server.py"

for _p in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# Optional codi_runtime inspectors (fast metadata without full SHA-256)
# ---------------------------------------------------------------------------

def safe_inspect_bacodi(path: Path, verify_sha256: bool = False) -> dict[str, Any]:
    """Inspect a .bacodi file quickly, returning metadata or error info."""
    p = Path(path).expanduser()
    if not p.exists() or not p.is_file():
        return {"valid": False, "path": str(p), "error": "File not found"}
    size_bytes = p.stat().st_size
    try:
        from codi_runtime.hub import inspect_bacodi  # type: ignore

        info = inspect_bacodi(p, verify_sha256=verify_sha256)
        info["valid"] = True
        info["path"] = str(p.resolve())
        info["name"] = p.name
        info["size_gib"] = round(size_bytes / (1024 ** 3), 3)
        return info
    except Exception as exc:
        # Fallback minimal header check if codi_dev isn't importable
        try:
            with p.open("rb") as f:
                magic = f.read(8)
            valid = magic.startswith(b"BACODI")
            return {
                "valid": valid,
                "path": str(p.resolve()),
                "name": p.name,
                "size_bytes": size_bytes,
                "size_gib": round(size_bytes / (1024 ** 3), 3),
                "warning": f"Fallback inspection ({exc})",
            }
        except Exception as inner:
            return {"valid": False, "path": str(p), "error": str(inner)}


def safe_inspect_toolpack(path: Path) -> dict[str, Any]:
    """Inspect a .toolpack (CODITP01) file quickly."""
    p = Path(path).expanduser()
    if not p.exists() or not p.is_file():
        return {"valid": False, "path": str(p), "error": "File not found"}
    size_bytes = p.stat().st_size
    try:
        from codi_runtime.hub import inspect_toolpack  # type: ignore

        info = inspect_toolpack(p, verify_sha256=False)
        info["valid"] = True
        info["path"] = str(p.resolve())
        info["name"] = p.name
        info["size_mib"] = round(size_bytes / (1024 ** 2), 2)
        return info
    except Exception as exc:
        return {
            "valid": True,
            "path": str(p.resolve()),
            "name": p.name,
            "branch_name": p.stem,
            "size_bytes": size_bytes,
            "size_mib": round(size_bytes / (1024 ** 2), 2),
            "warning": str(exc),
        }


# ---------------------------------------------------------------------------
# Hardware & Compiled Backends Detection
# ---------------------------------------------------------------------------

def detect_hardware(workdir: Path) -> dict[str, Any]:
    """Detect GPUs, Apple Silicon MPS, CPU, RAM, Disk, and compiled native libs."""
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

    # CPU model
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

    # RAM GB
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

    # Disk free GB
    disk_free_gb = 0.0
    disk_total_gb = 0.0
    try:
        workdir.mkdir(parents=True, exist_ok=True)
        du = shutil.disk_usage(workdir)
        disk_free_gb = round(du.free / (1024.0 ** 3), 1)
        disk_total_gb = round(du.total / (1024.0 ** 3), 1)
    except Exception:
        pass

    # Native backends in repo
    backend_candidates = {
        "cuda": [REPO_ROOT / "build" / "libcodi.so"],
        "cpu": [REPO_ROOT / "build-cpu" / "libcodi_cpu.so", REPO_ROOT / "build-cpu" / "libcodi_cpu_avx2.so"],
        "vulkan": [REPO_ROOT / "build-vulkan" / "libcodi_vulkan.so", REPO_ROOT / "build" / "libcodi_vulkan.so"],
        "metal": [REPO_ROOT / "build-metal" / "libcodi_metal.dylib"],
    }
    backends: dict[str, dict[str, Any]] = {}
    for name, paths in backend_candidates.items():
        found = next((p for p in paths if p.exists()), None)
        backends[name] = {
            "available": found is not None,
            "path": str(found.relative_to(REPO_ROOT)) if found else str(paths[0].relative_to(REPO_ROOT)),
        }

    # Recommendations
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


# ---------------------------------------------------------------------------
# CSV <-> tools_schema.json + tree_spec.json conversion
# ---------------------------------------------------------------------------

def _compute_tree_depth(branch: str, branches_meta: dict[str, Any], max_depth: int = 4) -> tuple[str, int]:
    """Compute (parent_branch, tree_depth 1..max_depth) for arbitrary N-level trees."""
    meta = branches_meta.get(branch) if isinstance(branches_meta.get(branch), dict) else {}
    parent = str(meta.get("parent") or "").strip().strip("/")
    if not parent:
        return "", 1
    # Support both explicit parent chains in tree_spec and slash-delimited paths like "devops/k8s"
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


def parse_csv_to_specs(csv_text: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse CSV with columns:
    [parent_branch,]branch,tool_name,tool_description,param_name,param_type,required,param_description
    into (tools_schema, tree_spec). Supports arbitrary N-level parent_branch paths.
    """
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if not reader.fieldnames:
        raise ValueError("Empty CSV or missing header row.")

    # Normalize fieldnames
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

        # Keep escalate out of domain tools_schema if it's the special escalation tool
        # (it stays in tree_spec.branches["escalate"])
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

    # Filter out 'escalate' from tools_schema so gen_corpus generates escalation via --escalate-fn
    tools_schema = [
        tools_by_name[name]
        for name in tool_order
        if name != "escalate"
    ]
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

    # Include escalate or any branch-only tools
    for b_name, b_meta in branches.items():
        p_branch = str((b_meta or {}).get("parent") or "").strip()
        for t_name in (b_meta.get("tools") or []):
            if t_name not in seen_tools:
                writer.writerow([p_branch, b_name, t_name, b_meta.get("description") or "", "reason", "string", "true", "Reason for escalation."])

    return buf.getvalue()


# ---------------------------------------------------------------------------
# @@TP Progress Line Parser
# ---------------------------------------------------------------------------

_TP_KV_RE = re.compile(r'(\w+)=(?:"([^"]*)"|\'([^\']*)\'|(\S+))')


def parse_tp_line(line: str) -> dict[str, Any] | None:
    """Parse a `@@TP ...` line into a structured dict, or return None."""
    s = line.strip()
    if not s.startswith("@@TP"):
        return None
    rest = s[4:].strip()
    if not rest:
        return None
    kv: dict[str, str] = {}
    for m in _TP_KV_RE.finditer(rest):
        k = m.group(1)
        v = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else m.group(4))
        kv[k] = v

    out: dict[str, Any] = {}
    if "pasos" in kv:
        out["steps"] = [x.strip() for x in kv["pasos"].split(",") if x.strip()]
    if "fase" in kv:
        out["phase"] = kv["fase"]
    if "hecho" in kv:
        try:
            out["done"] = float(kv["hecho"])
        except ValueError:
            pass
    if "total" in kv:
        try:
            out["total"] = float(kv["total"])
        except ValueError:
            pass
    if "unidad" in kv:
        out["unit"] = kv["unidad"]
    if "detalle" in kv:
        out["detail"] = kv["detalle"]
    if "resultado" in kv:
        out["result"] = kv["resultado"]

    if "done" in out and "total" in out and out["total"] > 0:
        out["pct"] = round(min(100.0, max(0.0, 100.0 * out["done"] / out["total"])), 1)
    return out if out else None


# ---------------------------------------------------------------------------
# Background Job Manager with Live SSE Replay & Cancellation
# ---------------------------------------------------------------------------

class Job:
    def __init__(self, job_id: str, kind: str, title: str) -> None:
        self.id = job_id
        self.kind = kind
        self.title = title
        self.status = "running"  # running | done | error | cancelled
        self.rc: int | None = None
        self.created_at = time.time()
        self.finished_at: float | None = None
        self.progress: dict[str, Any] = {
            "phase": "starting",
            "done": 0,
            "total": 0,
            "unit": "",
            "pct": 0.0,
            "detail": "",
            "steps": [],
        }
        self.summary: dict[str, Any] = {}
        self.cancelled = False

        self._lock = threading.Lock()
        self._history: list[dict[str, Any]] = []
        self._subscribers: list[queue.Queue[dict[str, Any] | None]] = []
        self._proc: subprocess.Popen[str] | None = None

    def set_proc(self, proc: subprocess.Popen[str] | None) -> None:
        with self._lock:
            self._proc = proc

    def emit(self, event: dict[str, Any]) -> None:
        with self._lock:
            if event.get("type") == "progress":
                for k in ("phase", "done", "total", "unit", "pct", "detail", "steps", "result"):
                    if k in event and event[k] is not None:
                        self.progress[k] = event[k]
            if len(self._history) < 4000:
                self._history.append(event)
            for q in list(self._subscribers):
                try:
                    q.put_nowait(event)
                except queue.Full:
                    pass

    def finish(self, rc: int, summary: dict[str, Any] | None = None) -> None:
        with self._lock:
            self.rc = rc
            self.finished_at = time.time()
            if summary:
                self.summary.update(summary)
            if self.cancelled:
                self.status = "cancelled"
            elif rc == 0:
                self.status = "done"
            else:
                self.status = "error"
            evt = {
                "type": "done",
                "rc": rc,
                "status": self.status,
                "cancelled": self.cancelled,
                "summary": self.summary,
            }
            self._history.append(evt)
            for q in list(self._subscribers):
                try:
                    q.put_nowait(evt)
                    q.put_nowait(None)
                except queue.Full:
                    pass

    def cancel(self) -> bool:
        with self._lock:
            if self.status != "running":
                return False
            self.cancelled = True
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            time.sleep(0.3)
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        self.emit({"type": "log", "line": "[studio] Job cancelled by user."})
        return True

    def subscribe(self) -> tuple[list[dict[str, Any]], queue.Queue[dict[str, Any] | None], bool]:
        q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=1000)
        with self._lock:
            hist = list(self._history)
            done = self.status != "running"
            if not done:
                self._subscribers.append(q)
        return hist, q, done

    def unsubscribe(self, q: queue.Queue[dict[str, Any] | None]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "status": self.status,
            "rc": self.rc,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "progress": dict(self.progress),
            "summary": self.summary,
        }


# ---------------------------------------------------------------------------
# Automatic Local vLLM Teacher Teardown (VRAM Freeing before GPU Jobs)
# ---------------------------------------------------------------------------

_VLLM_PATTERNS = (
    "vllm.entrypoints.openai.api_server",
    "vllm serve",
    "VLLM::EngineCore",
    "vllm.v1.engine.core",
)


def _find_local_vllm_pids() -> list[int]:
    my_pid = os.getpid()
    pids: set[int] = set()
    for pat in _VLLM_PATTERNS:
        try:
            r = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True, timeout=3)
            if r.returncode == 0:
                for tok in r.stdout.split():
                    if tok.isdigit():
                        pid = int(tok)
                        if pid != my_pid:
                            pids.add(pid)
        except Exception:
            pass
    return sorted(pids)


def _query_gpu_vram_str() -> str:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if r.returncode == 0 and r.stdout.strip():
            return " | ".join(line.strip() for line in r.stdout.strip().splitlines())
    except Exception:
        pass
    return ""


def stop_local_vllm_teacher(log_fn=None) -> bool:
    """Stop any local vLLM teacher (including V1 EngineCore) so GPU VRAM is free for PyTorch/CODI."""
    if os.environ.get("CODI_STUDIO_KEEP_TEACHER") == "1":
        return False
    pids = _find_local_vllm_pids()
    if not pids:
        return False
    if log_fn:
        log_fn(f"[studio] Stopping local vLLM teacher (PIDs: {', '.join(map(str, pids))}) to free GPU VRAM...")
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.time() + 6.0
    while time.time() < deadline:
        alive = _find_local_vllm_pids()
        if not alive:
            break
        time.sleep(0.3)
    alive = _find_local_vllm_pids()
    if alive:
        for pid in alive:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(1.0)
    else:
        time.sleep(0.5)
    vram = _query_gpu_vram_str()
    if log_fn:
        msg = f"[studio] Local vLLM teacher stopped. GPU VRAM: {vram}" if vram else "[studio] Local vLLM teacher stopped."
        log_fn(msg)
    return True


# ---------------------------------------------------------------------------
# Managed codi-server Test Server
# ---------------------------------------------------------------------------

class ManagedTestServer:
    def __init__(self, python_exe: str) -> None:
        self.python_exe = python_exe
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._logs: deque[str] = deque(maxlen=150)
        self.config: dict[str, Any] = {}

    def _reader_loop(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            self._logs.append(line.rstrip("\r\n"))

    def start(self, cfg: dict[str, Any]) -> dict[str, Any]:
        self.stop()
        port = int(cfg.get("port") or 8091)
        host = str(cfg.get("host") or "0.0.0.0")
        api_key = str(cfg.get("api_key") or "codi-dev-key")
        toolpacks_dir = str(cfg.get("toolpacks_dir") or "")
        router_path = str(cfg.get("router") or "")
        model_path = str(cfg.get("model") or "")
        tokenizer = str(cfg.get("tokenizer") or "Qwen/Qwen3.5-4B")
        backend = str(cfg.get("backend") or "auto")
        no_prose = bool(cfg.get("no_prose", False))
        use_mock = bool(cfg.get("mock", False)) or not (model_path and Path(model_path).is_file())

        cmd = [
            self.python_exe,
            "-u",
            str(CODI_SERVER_SCRIPT),
            "--host",
            host,
            "--port",
            str(port),
            "--api-key",
            api_key,
        ]
        if use_mock:
            cmd.append("--mock")
        else:
            cmd.extend(["--model", model_path, "--tokenizer", tokenizer, "--backend", backend])
        if toolpacks_dir and Path(toolpacks_dir).is_dir():
            cmd.extend(["--toolpacks-dir", toolpacks_dir])
            for tp_file in sorted(Path(toolpacks_dir).glob("*.toolpack")):
                cmd.extend(["--toolpack", str(tp_file)])
        if router_path and Path(router_path).exists():
            cmd.extend(["--router", router_path])
        if no_prose:
            cmd.append("--no-prose")

        if not use_mock:
            stop_local_vllm_teacher(log_fn=lambda m: self._logs.append(m))

        with self._lock:
            if use_mock:
                self._logs.clear()
            self._logs.append(f"[studio] Launching codi-server on port {port} (mock={use_mock}, no_prose={no_prose})")
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self._proc = proc
            self.config = {
                "port": port,
                "host": host,
                "api_key": api_key,
                "mock": use_mock,
                "no_prose": no_prose,
                "model": "" if use_mock else model_path,
                "toolpacks_dir": toolpacks_dir,
                "router": router_path,
            }
            t = threading.Thread(target=self._reader_loop, args=(proc,), daemon=True)
            t.start()

        # Brief wait to catch immediate startup crash
        time.sleep(0.5)
        return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            self._logs.append("[studio] codi-server stopped.")
        return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            running = proc is not None and proc.poll() is None
            pid = proc.pid if running and proc else None
            cfg = dict(self.config)
            logs = list(self._logs)[-40:]
        port = cfg.get("port", 8080)
        return {
            "running": running,
            "pid": pid,
            "port": port,
            "url": f"http://127.0.0.1:{port}/",
            "mock": cfg.get("mock", False),
            "no_prose": cfg.get("no_prose", False),
            "api_key": cfg.get("api_key", "codi-dev-key"),
            "model": cfg.get("model", ""),
            "toolpacks_dir": cfg.get("toolpacks_dir", ""),
            "recent_logs": logs,
        }


# ---------------------------------------------------------------------------
# Studio Application State & Job Runner
# ---------------------------------------------------------------------------

def _dir_size_bytes(path: Path) -> int:
    """Recursively compute directory size in bytes without following symlinks."""
    total = 0
    if not path.exists():
        return 0
    if path.is_file() or path.is_symlink():
        try:
            return path.stat().st_size if not path.is_symlink() else 0
        except OSError:
            return 0
    stack = [path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total


def _format_bytes(num_bytes: int) -> str:
    n = float(max(0, int(num_bytes)))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024.0 or unit == "TB":
            return f"{int(n)} B" if unit == "B" else f"{n:.2f} {unit}" if n < 10 else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{num_bytes} B"


def _drive_info_for_path(path: Path) -> dict[str, Any]:
    """Detect if path is inside Google Drive FUSE mount and build a Drive web link."""
    raw = str(path.resolve())
    for marker, prefix in (("/drive/MyDrive", "MyDrive"), ("/drive/Shareddrives", "Shareddrives")):
        idx = raw.find(marker)
        if idx != -1:
            rel_tail = raw[idx + len(marker):].strip("/")
            drive_rel = f"{prefix}/{rel_tail}" if rel_tail else prefix
            if not rel_tail:
                drive_url = "https://drive.google.com/drive/my-drive"
            else:
                q = quote(f'type:folder "{path.name}"')
                drive_url = f"https://drive.google.com/drive/search?q={q}"
            return {"is_drive": True, "drive_rel": drive_rel, "drive_url": drive_url}
    return {"is_drive": False, "drive_rel": "", "drive_url": ""}


class StudioApp:
    def __init__(self, workdir: Path, python_exe: str) -> None:
        self.root_workdir = workdir.resolve()
        self.root_workdir.mkdir(parents=True, exist_ok=True)
        self.projects_root = self.root_workdir / "projects"
        self.projects_root.mkdir(parents=True, exist_ok=True)
        self._state_lock = threading.Lock()
        self.python_exe = python_exe
        self.hf_user: dict[str, Any] | None = None
        self._load_saved_hf_token()
        self._migrate_legacy_root_project()

        existing = self._list_project_slugs()
        cfg = self._read_json(self.root_workdir / "studio_projects.json") or {}
        desired = str(cfg.get("active_project") or "").strip()
        if desired and (self.projects_root / desired).is_dir():
            self.active_project = desired
        elif existing:
            self.active_project = existing[0]
        else:
            self.active_project = "default"
            (self.projects_root / self.active_project).mkdir(parents=True, exist_ok=True)

        self.workdir = self._project_dir(self.active_project)
        self._ensure_dirs()
        self._save_projects_config()
        self.jobs: dict[str, Job] = {}
        self.test_server = ManagedTestServer(python_exe)
        atexit.register(self.test_server.stop)

    def _list_project_slugs(self) -> list[str]:
        if not self.projects_root.is_dir():
            return []
        return sorted(
            child.name for child in self.projects_root.iterdir()
            if child.is_dir() and not child.name.startswith(".")
        )

    def _save_projects_config(self) -> None:
        (self.root_workdir / "studio_projects.json").write_text(
            json.dumps({"active_project": self.active_project}, indent=2) + "\n", encoding="utf-8"
        )

    def _migrate_legacy_root_project(self) -> None:
        """If legacy project artifacts exist directly in root_workdir, move them into projects/default."""
        legacy_markers = (
            self.root_workdir / "specs" / "tools_schema.json",
            self.root_workdir / "specs" / "tree_spec.json",
            self.root_workdir / "studio_state.json",
            self.root_workdir / "cdnv_report.json",
            self.root_workdir / "eval_report.json",
            self.root_workdir / "split" / "split_summary.json",
        )
        has_legacy = any(m.exists() for m in legacy_markers) or (
            (self.root_workdir / "toolpacks").is_dir() and any((self.root_workdir / "toolpacks").glob("*.toolpack"))
        )
        if not has_legacy:
            return
        dest = self.projects_root / "default"
        if dest.exists():
            return
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("specs", "raw", "split", "toolpacks", "routers", "release", "studio_state.json", "cdnv_report.json", "eval_report.json"):
            src = self.root_workdir / name
            if src.exists():
                try:
                    shutil.move(str(src), str(dest / name))
                except Exception:
                    pass

    def _project_dir(self, slug: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", str(slug or "").strip()).strip("_") or "default"
        return self.projects_root / safe

    def _load_saved_hf_token(self) -> None:
        if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
            return
        tok_file = self.root_workdir / ".hf_token"
        if tok_file.is_file():
            try:
                tok = tok_file.read_text(encoding="utf-8").strip()
                if tok:
                    os.environ["HF_TOKEN"] = tok
                    os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
            except Exception:
                pass

    def _ensure_dirs(self) -> None:
        for sub in ("specs", "raw", "split", "base", "toolpacks", "routers", "release"):
            (self.workdir / sub).mkdir(parents=True, exist_ok=True)

    def _inspect_project(self, slug: str, pdir: Path) -> dict[str, Any]:
        st = self._read_json(pdir / "studio_state.json") or {}
        ts = self._read_json(pdir / "specs" / "tree_spec.json") or {}
        sc = self._read_json(pdir / "specs" / "tools_schema.json") or []
        mf = self._read_json(pdir / "release" / "codi-manifest.json") or {}
        tp_cnt = len(list((pdir / "toolpacks").glob("*.toolpack"))) if (pdir / "toolpacks").is_dir() else 0
        has_local_bacodi = bool((pdir / "base").is_dir() and any((pdir / "base").glob("*.bacodi")))
        has_shared_bacodi = bool((self.root_workdir / "base").is_dir() and any((self.root_workdir / "base").glob("*.bacodi")))
        has_bacodi = bool(
            (st.get("bacodi_path") and Path(str(st.get("bacodi_path"))).is_file())
            or has_local_bacodi
            or has_shared_bacodi
        )
        repo_id = str(st.get("repo_id") or mf.get("repo_id") or "").strip()
        name = str(st.get("project_name") or ("Default Workspace" if slug == "default" else slug)).strip()
        version = str(mf.get("latest_release") or st.get("version") or "v1.0.0").strip()
        sz = _dir_size_bytes(pdir)
        dinfo = _drive_info_for_path(pdir)
        return {
            "id": slug,
            "name": name,
            "description": str(st.get("description") or "").strip(),
            "path": str(pdir.resolve()),
            "size_bytes": sz,
            "size_human": _format_bytes(sz),
            "is_drive": dinfo["is_drive"],
            "drive_rel": dinfo["drive_rel"],
            "drive_url": dinfo["drive_url"],
            "repo_id": repo_id,
            "hf_url": f"https://huggingface.co/{repo_id}" if (repo_id and "/" in repo_id) else "",
            "version": version,
            "branch_count": len((ts.get("branches") or {}).keys()) if isinstance(ts, dict) else 0,
            "tool_count": len(sc) if isinstance(sc, list) else 0,
            "toolpack_count": tp_cnt,
            "has_bacodi": has_bacodi,
            "has_local_bacodi": has_local_bacodi,
            "active": slug == self.active_project,
        }

    def list_projects(self) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for slug in self._list_project_slugs():
            items.append(self._inspect_project(slug, self.projects_root / slug))
        tok_set = bool((os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip())
        shared_base_dir = self.root_workdir / "base"
        shared_sz = _dir_size_bytes(shared_base_dir) if shared_base_dir.is_dir() else 0
        total_proj_sz = sum(int(p.get("size_bytes") or 0) for p in items)
        disk_free_gb = 0.0
        disk_total_gb = 0.0
        try:
            du = shutil.disk_usage(self.projects_root)
            disk_free_gb = round(du.free / (1024.0 ** 3), 1)
            disk_total_gb = round(du.total / (1024.0 ** 3), 1)
        except Exception:
            pass
        return {
            "active_project": self.active_project,
            "root_workdir": str(self.root_workdir),
            "projects_root": str(self.projects_root),
            "projects_root_drive": _drive_info_for_path(self.projects_root),
            "shared_base_dir": str(shared_base_dir),
            "shared_base_bytes": shared_sz,
            "shared_base_human": _format_bytes(shared_sz),
            "projects_total_bytes": total_proj_sz,
            "projects_total_human": _format_bytes(total_proj_sz),
            "disk_free_gb": disk_free_gb,
            "disk_total_gb": disk_total_gb,
            "hf_token_set": tok_set,
            "hf_user": self.hf_user,
            "projects": items,
        }

    def select_project(self, slug: str) -> dict[str, Any]:
        target = self._project_dir(slug)
        if not target.is_dir():
            raise ValueError(f"Proyecto '{slug}' no encontrado.")
        self.active_project = target.name
        self.workdir = target
        self._ensure_dirs()
        self._save_projects_config()
        return self.list_projects()

    def delete_project(self, slug: str) -> dict[str, Any]:
        clean = str(slug or "").strip()
        if not clean:
            raise ValueError("Indicá el id del proyecto a eliminar.")
        if any(j.status == "running" for j in self.jobs.values()):
            raise ValueError("Hay un trabajo en ejecución. Esperá o cancelalo antes de eliminar un proyecto.")
        target = (self.projects_root / clean).resolve()
        root_res = self.projects_root.resolve()
        if target.parent != root_res or not target.is_dir():
            raise ValueError(f"Proyecto '{clean}' no encontrado dentro de {self.projects_root}.")

        # Stop managed test server if it was serving files from this project
        srv_st = self.test_server.status()
        if srv_st.get("running") and str(target) in str(srv_st.get("toolpacks_dir") or ""):
            self.test_server.stop()

        freed_bytes = _dir_size_bytes(target)
        shutil.rmtree(target)

        if self.active_project == target.name:
            remaining = self._list_project_slugs()
            if remaining:
                self.active_project = remaining[0]
            else:
                self.active_project = "default"
                (self.projects_root / self.active_project).mkdir(parents=True, exist_ok=True)
            self.workdir = self._project_dir(self.active_project)
            self._ensure_dirs()
            self._save_projects_config()

        res = self.list_projects()
        res["deleted"] = target.name
        res["freed_bytes"] = freed_bytes
        res["freed_human"] = _format_bytes(freed_bytes)
        return res

    def create_project(self, name: str, repo_id: str = "", description: str = "") -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Ingresá un nombre de proyecto.")
        slug = re.sub(r"[^a-z0-9_-]+", "-", clean_name.lower()).strip("-_")[:40]
        if not slug or slug == "default":
            slug = f"proj-{uuid.uuid4().hex[:6]}"
        pdir = self.projects_root / slug
        if pdir.exists():
            slug = f"{slug}-{uuid.uuid4().hex[:4]}"
            pdir = self.projects_root / slug
        pdir.mkdir(parents=True, exist_ok=True)
        self.active_project = slug
        self.workdir = pdir
        self._ensure_dirs()
        default_user = (self.hf_user or {}).get("username") or "org"
        final_repo = repo_id.strip() or f"{default_user}/{slug}"
        self.save_state({
            "project_name": clean_name,
            "repo_id": final_repo,
            "description": description.strip(),
            "version": "v1.0.0",
        })
        self._save_projects_config()
        return self.list_projects()

    def test_hf_token(self, token: str = "", save: bool = True) -> dict[str, Any]:
        tok = (token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
        if not tok:
            return {"ok": False, "error": "No hay HF_TOKEN configurado. Pegá tu token (hf_...) arriba."}
        try:
            req = urllib.request.Request(
                "https://huggingface.co/api/whoami-v2",
                headers={"Authorization": f"Bearer {tok}", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=12) as r:
                info = json.loads(r.read().decode("utf-8", errors="replace"))
            username = str(info.get("name") or "")
            fullname = str(info.get("fullname") or "")
            orgs = [str(o.get("name") or "") for o in (info.get("orgs") or []) if o.get("name")]
            auth_role = str(((info.get("auth") or {}).get("accessToken") or {}).get("role") or info.get("type") or "user")
            self.hf_user = {"username": username, "fullname": fullname, "orgs": orgs, "role": auth_role}
            os.environ["HF_TOKEN"] = tok
            os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
            if save:
                tf = self.root_workdir / ".hf_token"
                tf.write_text(tok + "\n", encoding="utf-8")
                try:
                    os.chmod(tf, 0o600)
                except OSError:
                    pass
            return {"ok": True, "username": username, "fullname": fullname, "orgs": orgs, "role": auth_role, "saved": save}
        except Exception as exc:
            return {"ok": False, "error": f"Token inválido o sin conexión a Hugging Face: {exc}"}

    @property
    def state_path(self) -> Path:
        return self.workdir / "studio_state.json"

    def load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "base_model": "Qwen/Qwen3.5-4B",
            "bacodi_path": "",
            "repo_id": "org/qwen3.5-4b-20tools-codi",
            "version": "v1.0.0",
            "language": "es",
        }

    def save_state(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            st = self.load_state()
            st.update(patch)
            self.state_path.write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return st

    def _read_json(self, path: Path) -> Any:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def _count_jsonl(self, path: Path) -> int:
        if not path.exists():
            return 0
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                return sum(1 for line in f if line.strip())
        except Exception:
            return 0

    def active_bacodi_path(self) -> str:
        st = self.load_state()
        p = str(st.get("bacodi_path") or "").strip()
        if p and Path(p).is_file():
            return p
        candidates = sorted((self.workdir / "base").glob("*.bacodi"))
        if candidates:
            return str(candidates[0])
        shared = sorted((self.root_workdir / "base").glob("*.bacodi"))
        return str(shared[0]) if shared else ""

    def _branch_fingerprint(
        self,
        branch: str,
        tree_spec: dict[str, Any],
        tools_schema: list[Any],
        bacodi_path: str,
    ) -> str:
        h = hashlib.sha256()
        b_meta = ((tree_spec or {}).get("branches") or {}).get(branch) or {}
        tools_list = sorted(str(t) for t in (b_meta.get("tools") or []))
        h.update(json.dumps({
            "branch": branch,
            "parent": str(b_meta.get("parent") or ""),
            "description": str(b_meta.get("description") or ""),
            "tools": tools_list,
        }, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        tset = set(tools_list)
        for item in sorted(tools_schema or [], key=lambda x: str((x.get("function") or x).get("name") or "")):
            fn = item.get("function") or item
            if str(fn.get("name") or "") in tset:
                h.update(json.dumps(fn, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        bp = Path(bacodi_path) if bacodi_path else None
        if bp and bp.is_file():
            st_b = bp.stat()
            h.update(f"bacodi:{bp.name}:{st_b.st_size}".encode("utf-8"))
        data_file = self.workdir / "split" / f"{branch}.jsonl"
        if data_file.is_file():
            h.update(data_file.read_bytes())
        return h.hexdigest()[:16]

    def _fingerprints_path(self) -> Path:
        return self.workdir / "toolpacks" / ".fingerprints.json"

    def _load_fingerprints(self) -> dict[str, str]:
        data = self._read_json(self._fingerprints_path())
        return data if isinstance(data, dict) else {}

    def _save_branch_fingerprint(self, branch: str, fp: str) -> None:
        fps = self._load_fingerprints()
        fps[branch] = fp
        p = self._fingerprints_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(fps, indent=2, sort_keys=True), encoding="utf-8")

    def get_workspace_snapshot(self) -> dict[str, Any]:
        self._ensure_dirs()
        st = self.load_state()
        tools_schema = self._read_json(self.workdir / "specs" / "tools_schema.json") or []
        tree_spec = self._read_json(self.workdir / "specs" / "tree_spec.json") or {"branches": {}}

        # Base .bacodi detection
        bacodi_files: list[dict[str, Any]] = []
        seen_paths: set[str] = set()
        reg_path = str(st.get("bacodi_path") or "").strip()
        if reg_path and Path(reg_path).is_file():
            info = safe_inspect_bacodi(Path(reg_path), verify_sha256=False)
            bacodi_files.append(info)
            seen_paths.add(str(Path(reg_path).resolve()))
        for bp in sorted((self.workdir / "base").glob("*.bacodi")):
            rp = str(bp.resolve())
            if rp not in seen_paths:
                bacodi_files.append(safe_inspect_bacodi(bp, verify_sha256=False))
                seen_paths.add(rp)
        if self.workdir != self.root_workdir and (self.root_workdir / "base").is_dir():
            for bp in sorted((self.root_workdir / "base").glob("*.bacodi")):
                rp = str(bp.resolve())
                if rp not in seen_paths:
                    bacodi_files.append(safe_inspect_bacodi(bp, verify_sha256=False))
                    seen_paths.add(rp)

        active_bacodi = bacodi_files[0] if bacodi_files else None

        # Corpus & split
        split_summary = self._read_json(self.workdir / "split" / "split_summary.json")
        raw_train_n = self._count_jsonl(self.workdir / "raw" / "train.jsonl")
        raw_eval_n = self._count_jsonl(self.workdir / "raw" / "eval.jsonl")

        # CDNV
        cdnv_report = self._read_json(self.workdir / "cdnv_report.json")

        # Toolpacks & Routers
        toolpacks = [
            safe_inspect_toolpack(tp)
            for tp in sorted((self.workdir / "toolpacks").glob("*.toolpack"))
        ]
        routers = [
            {
                "name": rp.name,
                "path": str(rp.resolve()),
                "size_mib": round(rp.stat().st_size / (1024 ** 2), 2),
            }
            for rp in sorted((self.workdir / "routers").glob("*.codirouter"))
        ]

        # Eval
        eval_report = self._read_json(self.workdir / "eval_report.json")

        # Manifest & README
        manifest_json = self._read_json(self.workdir / "release" / "codi-manifest.json")
        readme_path = self.workdir / "release" / "README.md"
        readme_md = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

        branches_dict = (tree_spec or {}).get("branches") or {}
        saved_fps = self._load_fingerprints()
        active_bacodi_str = str((active_bacodi or {}).get("path") or "")
        tp_names = {p.stem for p in (self.workdir / "toolpacks").glob("*.toolpack")}
        branch_sync: dict[str, dict[str, Any]] = {}
        for b_name in branches_dict:
            cur_fp = self._branch_fingerprint(b_name, tree_spec, tools_schema, active_bacodi_str)
            has_tp = b_name in tp_names
            if not has_tp:
                b_status = "untrained"
            elif saved_fps.get(b_name) == cur_fp:
                b_status = "up_to_date"
            else:
                b_status = "modified"
            branch_sync[b_name] = {
                "status": b_status,
                "fingerprint": cur_fp,
                "has_toolpack": has_tp,
            }

        step_status = {
            "1": bool(active_bacodi and active_bacodi.get("valid")),
            "2": len(tools_schema) > 0 and len(branches_dict) > 0,
            "3": split_summary is not None,
            "4": cdnv_report is not None,
            "5": len(toolpacks) > 0,
            "6": eval_report is not None or self.test_server.status()["running"],
            "7": manifest_json is not None,
        }

        recent_jobs = [
            j.to_dict()
            for j in sorted(self.jobs.values(), key=lambda x: x.created_at, reverse=True)[:10]
        ]

        return {
            "workdir": str(self.workdir),
            "active_project": self.active_project,
            "repo_root": str(REPO_ROOT),
            "state": st,
            "specs": {
                "tools_schema": tools_schema,
                "tree_spec": tree_spec,
                "tool_count": len(tools_schema),
                "branch_count": len(branches_dict),
            },
            "base": {
                "active": active_bacodi,
                "files": bacodi_files,
                "base_model": st.get("base_model", "Qwen/Qwen3.5-4B"),
            },
            "corpus": {
                "raw_train_count": raw_train_n,
                "raw_eval_count": raw_eval_n,
                "split_summary": split_summary,
            },
            "cdnv": cdnv_report,
            "toolpacks": toolpacks,
            "branch_sync": branch_sync,
            "routers": routers,
            "eval_report": eval_report,
            "manifest": {
                "json": manifest_json,
                "readme": readme_md,
            },
            "test_server": self.test_server.status(),
            "jobs": recent_jobs,
            "step_status": step_status,
        }

    # --- Subprocess Runner for Jobs ---

    def _run_subprocess(
        self,
        job: Job,
        cmd: list[str],
        *,
        env_extra: dict[str, str] | None = None,
        redact_flags: set[str] | None = None,
    ) -> int:
        """Run a subprocess, streaming stdout/stderr to job SSE and parsing @@TP lines."""
        display_parts: list[str] = []
        skip_next = False
        for arg in cmd:
            if skip_next:
                display_parts.append("***")
                skip_next = False
                continue
            if redact_flags and arg in redact_flags:
                display_parts.append(arg)
                skip_next = True
                continue
            display_parts.append(shlex.quote(arg))
        job.emit({"type": "log", "line": "$ " + " ".join(display_parts)})

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if env_extra:
            env.update(env_extra)

        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )
        job.set_proc(proc)
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            tp = parse_tp_line(line)
            if tp is not None:
                job.emit({"type": "progress", **tp})
            else:
                job.emit({"type": "log", "line": line})
        rc = proc.wait()
        job.set_proc(None)
        return rc

    def start_job(self, kind: str, params: dict[str, Any]) -> Job:
        job_id = uuid.uuid4().hex[:10]
        titles = {
            "prepare-base": "Prepare Frozen Base (.bacodi)",
            "gen-corpus": "Generate & Partition Corpus",
            "cdnv": "Native CDNV Separability Audit",
            "train-tree": "Train .toolpacks & Router",
            "eval": "Hold-Out Evaluation",
            "manifest": "Generate Manifest & Model Card",
            "publish-hf": "Publish to Hugging Face Hub",
        }
        if kind not in titles:
            raise ValueError(f"Unsupported job kind: {kind}")

        job = Job(job_id, kind, titles[kind])
        self.jobs[job_id] = job
        t = threading.Thread(target=self._execute_job, args=(job, params), daemon=True)
        t.start()
        return job

    def _free_gpu_before_job(self, job: Job, min_free_gb: float = 0.0) -> None:
        st = self.test_server.status()
        if st.get("running") and not st.get("config", {}).get("mock", False):
            job.emit({"type": "log", "line": "[studio] Stopping running codi-server to free GPU VRAM..."})
            self.test_server.stop()
            time.sleep(0.5)
        if min_free_gb > 0:
            try:
                r = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=3,
                )
                if r.returncode == 0 and r.stdout.strip():
                    free_gb = float(r.stdout.strip().splitlines()[0].strip()) / 1024.0
                    if free_gb >= min_free_gb:
                        job.emit({"type": "log", "line": f"[studio] {free_gb:.1f} GiB VRAM free (>= {min_free_gb:.0f} GiB) — keeping local Teacher online for CDNV auto-fix."})
                        return
            except Exception:
                pass
        stop_local_vllm_teacher(log_fn=lambda m: job.emit({"type": "log", "line": m}))

    def _execute_job(self, job: Job, params: dict[str, Any]) -> None:
        try:
            kind = job.kind
            if kind == "cdnv":
                self._free_gpu_before_job(job, min_free_gb=8.0)
            elif kind in ("train-tree", "eval") or (kind == "prepare-base" and not str(params.get("local_bacodi") or "").strip()):
                self._free_gpu_before_job(job, min_free_gb=0.0)
            if kind == "prepare-base":
                self._job_prepare_base(job, params)
            elif kind == "gen-corpus":
                self._job_gen_corpus(job, params)
            elif kind == "cdnv":
                self._job_cdnv(job, params)
            elif kind == "train-tree":
                self._job_train_tree(job, params)
            elif kind == "eval":
                self._job_eval(job, params)
            elif kind == "manifest":
                self._job_manifest(job, params)
            elif kind == "publish-hf":
                self._job_publish_hf(job, params)
        except Exception as exc:
            job.emit({"type": "log", "line": f"[studio] ERROR: {exc}"})
            job.finish(1, {"error": str(exc)})

    def _job_prepare_base(self, job: Job, params: dict[str, Any]) -> None:
        local_bacodi = str(params.get("local_bacodi") or "").strip()
        base_model = str(params.get("base_model") or "Qwen/Qwen3.5-4B").strip()
        self.save_state({"base_model": base_model})

        if local_bacodi:
            job.emit({"type": "progress", "phase": "validate", "done": 1, "total": 2, "unit": "steps", "pct": 50.0, "detail": "Inspecting local .bacodi"})
            info = safe_inspect_bacodi(Path(local_bacodi), verify_sha256=False)
            if not info.get("valid"):
                job.emit({"type": "log", "line": f"[studio] Invalid .bacodi: {info.get('error', 'unknown error')}"})
                job.finish(1, {"error": info.get("error", "Invalid .bacodi")})
                return
            self.save_state({"bacodi_path": info["path"]})
            job.emit({"type": "log", "line": f"[studio] Registered valid .bacodi: {info['path']} ({info.get('size_gib', 0)} GiB)"})
            job.emit({"type": "progress", "phase": "validate", "done": 2, "total": 2, "unit": "steps", "pct": 100.0, "detail": "Validated"})
            job.finish(0, {"bacodi": info})
            return

        profile = str(params.get("profile") or "w4_lm8_g32").strip()
        vocab_max = int(params.get("vocab_max") or 49152)
        codi_steps = int(params.get("codi_steps") or 4)
        device = str(params.get("device") or "cuda:0").strip()

        cmd = [
            self.python_exe,
            "-u",
            str(CODI_TRAIN_SCRIPT),
            "prepare-base",
            "--base",
            base_model,
            "--output",
            str(self.workdir / "base"),
            "--model-prefix",
            "base",
            "--profiles",
            profile,
            "--vocab-max",
            str(vocab_max),
            "--codi-steps",
            str(codi_steps),
            "--device",
            device,
        ]
        router_cal = self.workdir / "split" / "router_cal.jsonl"
        if router_cal.exists():
            cmd.extend(["--vocab-corpus", str(router_cal)])

        rc = self._run_subprocess(job, cmd)
        if rc == 0:
            found = sorted((self.workdir / "base").glob("*.bacodi"))
            if found:
                info = safe_inspect_bacodi(found[0], verify_sha256=False)
                self.save_state({"bacodi_path": info["path"]})
                job.finish(0, {"bacodi": info})
                return
        job.finish(rc)

    def _job_gen_corpus(self, job: Job, params: dict[str, Any]) -> None:
        tools_schema_path = self.workdir / "specs" / "tools_schema.json"
        tree_spec_path = self.workdir / "specs" / "tree_spec.json"
        if not tools_schema_path.exists() or not tree_spec_path.exists():
            job.emit({"type": "log", "line": "[studio] Missing tools_schema.json or tree_spec.json. Configure Step 2 first."})
            job.finish(1, {"error": "Missing tools_schema.json or tree_spec.json"})
            return

        mode = str(params.get("mode") or "offline").strip()
        language = str(params.get("language") or "es").strip()
        self.save_state({"language": language})
        per_tool = int(params.get("per_tool") or 30)
        missing_per_tool = int(params.get("missing_per_tool") or 5)
        escalate_count = int(params.get("escalate_count") or 40)
        prose_count = int(params.get("prose_count") or 120)
        eval_ratio = float(params.get("eval_ratio") or 0.20)
        dedup_threshold = float(params.get("dedup_threshold") or 0.85)
        missing_param_fn = str(params.get("missing_param_fn") or "ask_clarification").strip()
        escalate_fn = str(params.get("escalate_fn") or "escalate").strip()
        missing_max_ratio = float(params.get("missing_param_max_ratio") or 0.15)
        seed = int(params.get("seed") or 42)

        raw_train = self.workdir / "raw" / "train.jsonl"
        raw_eval = self.workdir / "raw" / "eval.jsonl"

        job.emit({"type": "progress", "steps": ["gen_corpus", "split_tree"], "phase": "gen_corpus", "done": 0, "total": 2, "unit": "stages", "pct": 0.0, "detail": "Generating synthetic corpus"})

        cmd_gen = [
            self.python_exe,
            "-u",
            str(GEN_CORPUS_SCRIPT),
            "--tools-schema",
            str(tools_schema_path),
            "--output",
            str(raw_train),
            "--eval-out",
            str(raw_eval),
            "--eval-ratio",
            str(eval_ratio),
            "--language",
            language,
            "--per-tool",
            str(per_tool),
            "--missing-per-tool",
            str(missing_per_tool),
            "--escalate-count",
            str(escalate_count),
            "--prose-count",
            str(prose_count),
            "--missing-param-fn",
            missing_param_fn,
            "--escalate-fn",
            escalate_fn,
            "--dedup-threshold",
            str(dedup_threshold),
            "--seed",
            str(seed),
        ]
        if mode == "offline":
            cmd_gen.append("--offline-template")
        else:
            api_base = str(params.get("api_base") or "http://127.0.0.1:8080/v1").strip()
            teacher_model = str(params.get("model") or "gpt-4o-mini").strip()
            api_key = str(params.get("api_key") or "").strip()
            cmd_gen.extend(["--api-base", api_base, "--model", teacher_model])
            if api_key:
                cmd_gen.extend(["--api-key", api_key])

        rc = self._run_subprocess(job, cmd_gen, redact_flags={"--api-key"})
        if rc != 0 or job.cancelled:
            job.finish(rc)
            return

        job.emit({"type": "progress", "phase": "split_tree", "done": 1, "total": 2, "unit": "stages", "pct": 50.0, "detail": "Partitioning corpus (0 leakage)"})

        cmd_split = [
            self.python_exe,
            "-u",
            str(CODI_TRAIN_SCRIPT),
            "split-tree",
            "--train",
            str(raw_train),
            "--eval",
            str(raw_eval),
            "--tree-spec",
            str(tree_spec_path),
            "--output",
            str(self.workdir / "split"),
            "--prose-neg-max",
            str(max(prose_count, 400)),
            "--router-cal-per-branch",
            str(int(params.get("router_cal_per_branch") or 100)),
            "--missing-param-fn",
            missing_param_fn,
            "--missing-param-max-ratio",
            str(missing_max_ratio),
            "--seed",
            str(seed),
        ]
        rc2 = self._run_subprocess(job, cmd_split)
        summary = self._read_json(self.workdir / "split" / "split_summary.json") or {}
        if rc2 == 0:
            job.emit({"type": "progress", "phase": "split_tree", "done": 2, "total": 2, "unit": "stages", "pct": 100.0, "detail": "Corpus partitioned"})
        job.finish(rc2, {"split_summary": summary})

    def _job_cdnv(self, job: Job, params: dict[str, Any]) -> None:
        bacodi = str(params.get("bacodi") or self.active_bacodi_path()).strip()
        if not bacodi or not Path(bacodi).is_file():
            job.emit({"type": "log", "line": "[studio] No valid .bacodi base model found. Complete Step 1 first."})
            job.finish(1, {"error": "No valid .bacodi base model found"})
            return

        base_model = str(params.get("base_model") or self.load_state().get("base_model") or "Qwen/Qwen3.5-4B").strip()
        label_field = str(params.get("label_field") or "branch").strip()
        engine_backend = str(params.get("engine_backend") or "auto").strip()
        cdnv_warn = float(params.get("cdnv_warn") or 0.08)
        cdnv_high = float(params.get("cdnv_high") or 0.15)
        device = str(params.get("device") or "cuda:0").strip()
        branch_data = str(params.get("branch_data") or "").strip()

        if branch_data and (self.workdir / "split" / f"{branch_data}.jsonl").exists():
            data_path = self.workdir / "split" / f"{branch_data}.jsonl"
        else:
            data_path = self.workdir / "split" / "router_cal.jsonl"

        if not data_path.exists():
            job.emit({"type": "log", "line": f"[studio] Missing corpus file {data_path}. Complete Step 3 first."})
            job.finish(1, {"error": f"Missing {data_path}"})
            return

        out_json = self.workdir / "cdnv_report.json"
        latents_npz = self.workdir / "router_cal_latents.npz"

        cmd = [
            self.python_exe,
            "-u",
            str(CODI_TRAIN_SCRIPT),
            "cdnv",
            "--base",
            base_model,
            "--bacodi",
            bacodi,
            "--data",
            str(data_path),
            "--label-field",
            label_field,
            "--engine-backend",
            engine_backend,
            "--cdnv-warn",
            str(cdnv_warn),
            "--cdnv-high",
            str(cdnv_high),
            "--save-latents",
            str(latents_npz),
            "--out-json",
            str(out_json),
            "--device",
            device,
        ]
        rc = self._run_subprocess(job, cmd)
        report = self._read_json(out_json) or {}
        job.finish(rc, {"cdnv_report": report})

    def _job_train_tree(self, job: Job, params: dict[str, Any]) -> None:
        bacodi = str(params.get("bacodi") or self.active_bacodi_path()).strip()
        if not bacodi or not Path(bacodi).is_file():
            job.emit({"type": "log", "line": "[studio] No valid .bacodi base model found. Complete Step 1 first."})
            job.finish(1, {"error": "No valid .bacodi base model found"})
            return

        base_model = str(params.get("base_model") or self.load_state().get("base_model") or "Qwen/Qwen3.5-4B").strip()
        train_router = bool(params.get("train_router", True))
        if "branches" in params and isinstance(params["branches"], list):
            branches = [str(b) for b in params["branches"] if str(b).strip()]
        else:
            tree_spec = self._read_json(self.workdir / "specs" / "tree_spec.json") or {}
            branches = list((tree_spec.get("branches") or {}).keys())

        profile = str(params.get("profile") or "toolpack_std").strip()
        lora_r = int(params.get("lora_r") or 16)
        lora_alpha = float(params.get("lora_alpha") or lora_r)
        epochs = float(params.get("epochs") or 4.0)
        lr = str(params.get("lr") or "3e-4").strip()
        device = str(params.get("device") or "cuda:0").strip()

        total_stages = len(branches) + (1 if train_router else 0)
        if total_stages == 0:
            job.emit({"type": "log", "line": "[studio] All branches are up-to-date and router recalibration is disabled. Nothing to do."})
            job.finish(0, {"toolpacks": [p.name for p in sorted((self.workdir / "toolpacks").glob("*.toolpack"))]})
            return
        stage_names = [f"train:{b}" for b in branches] + (["router"] if train_router else [])
        job.emit({"type": "progress", "steps": stage_names, "phase": stage_names[0] if stage_names else "train", "done": 0, "total": total_stages, "unit": "branches", "pct": 0.0, "detail": "Starting incremental training"})

        tree_spec = self._read_json(self.workdir / "specs" / "tree_spec.json") or {}
        tools_schema = self._read_json(self.workdir / "specs" / "tools_schema.json") or []
        branches_meta = tree_spec.get("branches") if isinstance(tree_spec.get("branches"), dict) else {}
        negatives_path = self.workdir / "split" / "prosa_neg.jsonl"
        for idx, branch in enumerate(branches):
            if job.cancelled:
                job.finish(130)
                return
            data_file = self.workdir / "split" / f"{branch}.jsonl"
            if not data_file.exists():
                job.emit({"type": "log", "line": f"[studio] Skipping branch '{branch}': missing {data_file}"})
                continue
            out_tp = self.workdir / "toolpacks" / f"{branch}.toolpack"
            job.emit({"type": "progress", "phase": f"train:{branch}", "done": idx, "total": total_stages, "unit": "branches", "pct": round(100.0 * idx / max(1, total_stages), 1), "detail": f"Training {branch}.toolpack"})

            parent_branch, tree_depth = _compute_tree_depth(str(branch), branches_meta)

            cmd = [
                self.python_exe,
                "-u",
                str(CODI_TRAIN_SCRIPT),
                "toolpack",
                "--base",
                base_model,
                "--bacodi",
                bacodi,
                "--branch",
                str(branch),
                "--parent",
                parent_branch,
                "--tree-depth",
                str(tree_depth),
                "--data",
                str(data_file),
                "--output",
                str(out_tp),
                "--profile",
                profile,
                "--lora-r",
                str(lora_r),
                "--lora-alpha",
                str(lora_alpha),
                "--epochs",
                str(epochs),
                "--lr",
                lr,
                "--device",
                device,
            ]
            if negatives_path.exists():
                cmd.extend(["--negatives", str(negatives_path)])

            rc = self._run_subprocess(job, cmd)
            if rc != 0 or job.cancelled:
                job.finish(rc)
                return
            fp = self._branch_fingerprint(str(branch), tree_spec, tools_schema, bacodi)
            self._save_branch_fingerprint(str(branch), fp)

        if train_router and not job.cancelled:
            router_cal = self.workdir / "split" / "router_cal.jsonl"
            if router_cal.exists():
                job.emit({"type": "progress", "phase": "router", "done": len(branches), "total": total_stages, "unit": "stages", "pct": round(100.0 * len(branches) / max(1, total_stages), 1), "detail": "Calibrating joint router"})
                cmd_r = [
                    self.python_exe,
                    "-u",
                    str(CODI_TRAIN_SCRIPT),
                    "router",
                    "--base",
                    base_model,
                    "--bacodi",
                    bacodi,
                    "--toolpacks",
                    str(self.workdir / "toolpacks"),
                    "--data",
                    str(router_cal),
                    "--device",
                    device,
                ]
                rc_r = self._run_subprocess(job, cmd_r)
                if rc_r != 0:
                    job.finish(rc_r)
                    return

                tree_spec_path = self.workdir / "specs" / "tree_spec.json"
                if tree_spec_path.exists() and ROUTER_TREE_SCRIPT.exists():
                    job.emit({"type": "progress", "phase": "router", "done": len(branches), "total": total_stages, "unit": "stages", "pct": round(100.0 * len(branches) / max(1, total_stages), 1), "detail": "Training hierarchical MlpRouterTree (W4)"})
                    cmd_rt = [
                        self.python_exe,
                        "-u",
                        str(ROUTER_TREE_SCRIPT),
                        "--bacodi",
                        bacodi,
                        "--tree-spec",
                        str(tree_spec_path),
                        "--data",
                        str(router_cal),
                        "--out-dir",
                        str(self.workdir / "routers"),
                        "--tokenizer",
                        base_model,
                        "--device",
                        device,
                    ]
                    rc_rt = self._run_subprocess(job, cmd_rt)
                    if rc_rt != 0:
                        job.finish(rc_rt)
                        return

        job.emit({"type": "progress", "phase": "done", "done": total_stages, "total": total_stages, "unit": "stages", "pct": 100.0, "detail": "Training complete"})
        job.finish(0, {"toolpacks": [p.name for p in sorted((self.workdir / "toolpacks").glob("*.toolpack"))]})

    def _job_eval(self, job: Job, params: dict[str, Any]) -> None:
        bacodi = str(params.get("bacodi") or self.active_bacodi_path()).strip()
        if not bacodi or not Path(bacodi).is_file():
            job.emit({"type": "log", "line": "[studio] No valid .bacodi base model found."})
            job.finish(1, {"error": "No valid .bacodi base model found"})
            return

        eval_jsonl = self.workdir / "split" / "eval_holdout.jsonl"
        if not eval_jsonl.exists():
            job.emit({"type": "log", "line": "[studio] Missing split/eval_holdout.jsonl."})
            job.finish(1, {"error": "Missing split/eval_holdout.jsonl"})
            return

        base_model = str(params.get("base_model") or self.load_state().get("base_model") or "Qwen/Qwen3.5-4B").strip()
        backend = str(params.get("backend") or "auto").strip()
        device_idx = str(params.get("device") or "0").strip()
        if device_idx.startswith("cuda:"):
            device_idx = device_idx.split(":", 1)[1]
        out_json = self.workdir / "eval_report.json"

        cmd = [
            self.python_exe,
            "-u",
            str(EVAL_SCRIPT),
            "--base-bacodi",
            bacodi,
            "--toolpacks",
            str(self.workdir / "toolpacks"),
            "--eval-jsonl",
            str(eval_jsonl),
            "--tokenizer",
            base_model,
            "--backend",
            backend,
            "--device",
            device_idx,
            "--constrained-schema",
            "--out-json",
            str(out_json),
        ]
        routers = sorted((self.workdir / "routers").glob("*.codirouter"))
        if routers:
            cmd.extend(["--router", str(self.workdir / "routers") if len(routers) > 1 else str(routers[0])])

        rc = self._run_subprocess(job, cmd)
        report = self._read_json(out_json) or {}
        job.finish(rc, {"eval_report": report})

    @staticmethod
    def _bump_patch_version(ver: str) -> str:
        m = re.match(r"^(v?)(\d+)\.(\d+)\.(\d+)(.*)$", (ver or "").strip())
        if not m:
            return "v1.0.1"
        prefix, maj, min_, pat, suffix = m.groups()
        return f"{prefix or 'v'}{maj}.{min_}.{int(pat) + 1}{suffix}"

    def _resolve_next_version(self, requested: str, repo_id: str, token: str = "") -> str:
        """Fetch existing remote codi-manifest.json (if any) and auto-bump version if already released."""
        rel_dir = self.workdir / "release"
        rel_dir.mkdir(parents=True, exist_ok=True)
        local_mf_path = rel_dir / "codi-manifest.json"

        # Pull remote codi-manifest.json when local copy is missing or belongs to another repo
        local_mf = self._read_json(local_mf_path) or {}
        if repo_id and "/" in repo_id and (not local_mf or local_mf.get("repo_id") != repo_id):
            try:
                from huggingface_hub import hf_hub_download  # type: ignore

                dl = hf_hub_download(
                    repo_id=repo_id,
                    filename="codi-manifest.json",
                    token=token or None,
                )
                shutil.copy2(dl, local_mf_path)
                local_mf = self._read_json(local_mf_path) or {}
            except Exception:
                pass

        existing_versions = {
            str(r.get("version") or "").strip()
            for r in (local_mf.get("releases") or [])
            if isinstance(r, dict)
        }
        cur = (requested or "").strip()
        if not cur or cur.lower() == "auto":
            cur = str(local_mf.get("latest_release") or "v1.0.0").strip()
            if cur in existing_versions:
                cur = self._bump_patch_version(cur)
        while cur in existing_versions:
            cur = self._bump_patch_version(cur)
        return cur

    def _job_manifest(self, job: Job, params: dict[str, Any]) -> None:
        bacodi = str(params.get("bacodi") or self.active_bacodi_path()).strip()
        if not bacodi:
            job.emit({"type": "log", "line": "[studio] No .bacodi found for manifest generation."})
            job.finish(1, {"error": "No .bacodi found"})
            return

        repo_id = str(params.get("repo_id") or self.load_state().get("repo_id") or "org/my-codi-tooltree").strip()
        token = str(params.get("token") or "").strip()
        req_ver = str(params.get("version") or self.load_state().get("version") or "v1.0.0").strip()
        version = self._resolve_next_version(req_ver, repo_id, token=token)
        if version != req_ver:
            job.emit({"type": "log", "line": f"[studio] Version {req_ver!r} already in codi-manifest.json -> auto-bumped to {version}"})
        base_model = str(params.get("base_model") or self.load_state().get("base_model") or "Qwen/Qwen3.5-4B").strip()
        language = str(params.get("language") or "en").strip()
        description = str(params.get("description") or "Modular codi-engine Tool Tree bundle").strip()
        notes = str(params.get("notes") or "").strip()
        self.save_state({"repo_id": repo_id, "version": version, "language": language})

        cmd = [
            self.python_exe,
            "-u",
            str(CODI_TRAIN_SCRIPT),
            "manifest",
            "--bacodi",
            bacodi,
            "--toolpacks",
            str(self.workdir / "toolpacks"),
            "--output-dir",
            str(self.workdir / "release"),
            "--stage-files",
            "--repo-id",
            repo_id,
            "--version",
            version,
            "--base",
            base_model,
            "--language",
            language,
            "--description",
            description,
        ]
        if notes:
            cmd.extend(["--notes", notes])
        if list((self.workdir / "routers").glob("*.codirouter")):
            cmd.extend(["--routers", str(self.workdir / "routers")])

        rc = self._run_subprocess(job, cmd)
        manifest_json = self._read_json(self.workdir / "release" / "codi-manifest.json")
        readme_path = self.workdir / "release" / "README.md"
        readme_md = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
        job.finish(rc, {"manifest": manifest_json, "readme": readme_md, "version": version})

    def _job_publish_hf(self, job: Job, params: dict[str, Any]) -> None:
        repo_id = str(params.get("repo_id") or self.load_state().get("repo_id") or "").strip()
        token = str(params.get("token") or "").strip()
        req_ver = str(params.get("version") or self.load_state().get("version") or "v1.0.0").strip()
        private = bool(params.get("private", True))
        tag_toolpacks = bool(params.get("tag_toolpacks", True))
        dry_run = bool(params.get("dry_run", False))

        if not repo_id:
            job.emit({"type": "log", "line": "[studio] Missing Hugging Face repo_id (e.g. org/my-codi-model)."})
            job.finish(1, {"error": "Missing repo_id"})
            return

        version = self._resolve_next_version(req_ver, repo_id, token=token)
        if version != req_ver:
            job.emit({"type": "log", "line": f"[studio] Version {req_ver!r} already released -> auto-bumped to {version}"})
        commit_message = str(params.get("commit_message") or f"Release {version}: codi-engine Tool Tree").strip()

        # Save edited README if provided before publishing
        custom_readme = params.get("readme")
        if isinstance(custom_readme, str) and custom_readme.strip():
            (self.workdir / "release" / "README.md").write_text(custom_readme, encoding="utf-8")

        bacodi = str(params.get("bacodi") or self.active_bacodi_path()).strip()
        cmd = [
            self.python_exe,
            "-u",
            str(CODI_TRAIN_SCRIPT),
            "publish-hf",
            "--output-dir",
            str(self.workdir / "release"),
            "--repo-id",
            repo_id,
            "--version",
            version,
            "--commit-message",
            commit_message,
            "--private" if private else "--no-private",
            "--tag-toolpacks" if tag_toolpacks else "--no-tag-toolpacks",
        ]
        if bacodi and Path(bacodi).is_file():
            cmd.extend(["--bacodi", bacodi, "--toolpacks", str(self.workdir / "toolpacks"), "--stage-files"])
            if list((self.workdir / "routers").glob("*.codirouter")):
                cmd.extend(["--routers", str(self.workdir / "routers")])
        if dry_run:
            cmd.append("--dry-run")

        # Pass HF token strictly via environment variable; never log it
        env_extra = {"HF_TOKEN": token} if token else None
        rc = self._run_subprocess(job, cmd, env_extra=env_extra)
        if rc == 0 and not dry_run:
            self.save_state({"repo_id": repo_id, "version": self._bump_patch_version(version)})
        job.finish(rc, {"repo_id": repo_id, "version": version, "dry_run": dry_run})


# ---------------------------------------------------------------------------
# HTTP Request Handler
# ---------------------------------------------------------------------------

def make_handler(app: StudioApp, api_token: str = ""):
    class StudioHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _check_api_token(self) -> bool:
            if not api_token:
                return True
            # Localhost / Google Colab native proxy requests (already Google-authenticated)
            # do not carry external tunnel headers (CF-Connecting-IP / X-Forwarded-Host).
            is_external_tunnel = bool(
                self.headers.get("CF-Connecting-IP")
                or (self.headers.get("X-Forwarded-Host") and any(d in (self.headers.get("X-Forwarded-Host") or "") for d in ("trycloudflare.com", "lhr.life", "serveo.net", "pinggy")))
            )
            if not is_external_tunnel:
                return True
            auth = (self.headers.get("Authorization") or "").strip()
            tok = auth[7:].strip() if auth.lower().startswith("bearer ") else (self.headers.get("X-API-Key") or "").strip()
            if tok == api_token:
                return True
            self._send_json({"error": "Unauthorized: invalid or missing Bearer token"}, 401)
            return False

        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep terminal output clean; log only errors
            if args and len(args) >= 2 and str(args[1]).startswith(("4", "5")):
                sys.stderr.write(f"[studio] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, data: Any, status: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, data: bytes, content_type: str, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return b""
            return self.rfile.read(length)

        def _read_json_body(self) -> dict[str, Any]:
            raw = self._read_body()
            if not raw:
                return {}
            return json.loads(raw.decode("utf-8"))

        def _proxy_test_server(self, method: str) -> None:
            import http.client

            st = app.test_server.status()
            if not st.get("running"):
                self._send_json({"error": "codi-server is not running"}, 503)
                return
            port = int(st.get("port") or 8091)
            parsed = urlparse(self.path)
            if parsed.path == "/test-server":
                self.send_response(302)
                self.send_header("Location", "/test-server/")
                self.end_headers()
                return
            subpath = parsed.path[len("/test-server") :] or "/"
            if parsed.query:
                subpath += "?" + parsed.query
            body = self._read_body() if method in ("POST", "PUT", "PATCH") else None
            fwd_headers = {}
            for k in ("Content-Type", "Authorization", "X-API-Key", "Accept"):
                v = self.headers.get(k)
                if v:
                    fwd_headers[k] = v
            # Google Colab's reverse proxy strips/overwrites Authorization; inject managed key if missing
            managed_key = str(st.get("api_key") or "").strip()
            if managed_key and "X-API-Key" not in fwd_headers:
                fwd_headers["X-API-Key"] = managed_key
                if "Authorization" not in fwd_headers:
                    fwd_headers["Authorization"] = f"Bearer {managed_key}"
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
            try:
                conn.request(method, subpath, body=body, headers=fwd_headers)
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type") or "application/octet-stream"
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache")
                if "text/event-stream" in ctype.lower():
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    while True:
                        chunk = resp.read(256)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    data = resp.read()
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except Exception as exc:
                self._send_json({"error": f"Proxy to codi-server failed: {exc}"}, 502)
            finally:
                conn.close()

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path.startswith("/test-server/"):
                self._proxy_test_server("DELETE")
                return
            self._send_json({"error": "Not found"}, 404)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/test-server" or path.startswith("/test-server/"):
                self._proxy_test_server("GET")
                return

            if path == "/" or path == "/index.html":
                index_file = STATIC_DIR / "index.html"
                if not index_file.exists():
                    self._send_json({"error": "static/index.html not found"}, 404)
                    return
                self._send_bytes(index_file.read_bytes(), "text/html; charset=utf-8")
                return

            if path.startswith("/api/") and not self._check_api_token():
                return

            if path == "/api/hardware":
                self._send_json(detect_hardware(app.workdir))
                return

            if path == "/api/workspace":
                self._send_json(app.get_workspace_snapshot())
                return

            if path == "/api/tools/export-csv":
                tools_schema = app._read_json(app.workdir / "specs" / "tools_schema.json") or []
                tree_spec = app._read_json(app.workdir / "specs" / "tree_spec.json") or {"branches": {}}
                csv_str = export_specs_to_csv(tools_schema, tree_spec)
                self._send_bytes(
                    csv_str.encode("utf-8"),
                    "text/csv; charset=utf-8",
                    extra_headers={"Content-Disposition": 'attachment; filename="codi_tools.csv"'},
                )
                return

            if path == "/api/jobs":
                jobs = [j.to_dict() for j in sorted(app.jobs.values(), key=lambda x: x.created_at, reverse=True)[:20]]
                self._send_json({"jobs": jobs})
                return

            if path.startswith("/api/jobs/") and path.endswith("/stream"):
                parts = path.strip("/").split("/")
                if len(parts) == 4:
                    job_id = parts[2]
                    self._handle_sse(job_id)
                    return

            if path.startswith("/api/jobs/") and path.endswith("/logs"):
                parts = path.strip("/").split("/")
                if len(parts) == 4:
                    job = app.jobs.get(parts[2])
                    if not job:
                        self._send_json({"error": "Job not found"}, 404)
                        return
                    qs = parse_qs(parsed.query)
                    tail = max(1, min(500, int((qs.get("tail") or ["150"])[0])))
                    with job._lock:
                        hist = list(job._history)
                    logs: list[str] = []
                    for e in hist:
                        t = e.get("type")
                        if t == "log":
                            logs.append(str(e.get("line", "")))
                        elif t == "progress":
                            if e.get("detail"):
                                logs.append(f"[progress:{e.get('phase') or ''}] {e.get('done', '')}/{e.get('total', '')} {e.get('unit', '')} — {e.get('detail')}")
                            if e.get("result"):
                                logs.append(f"[result] {e.get('result')}")
                    self._send_json({"id": job.id, "status": job.status, "rc": job.rc, "progress": job.progress, "logs": logs[-tail:]})
                    return

            if path == "/api/projects":
                self._send_json(app.list_projects())
                return

            if path == "/api/test-server/status":
                self._send_json(app.test_server.status())
                return

            if path == "/api/tools/sample-prompts":
                by_tool: dict[str, list[str]] = {}
                for cand in (
                    app.workdir / "split" / "eval_holdout.jsonl",
                    app.workdir / "raw" / "eval.jsonl",
                    app.workdir / "raw" / "train.jsonl",
                ):
                    if not cand.is_file():
                        continue
                    try:
                        for line in cand.read_text(encoding="utf-8", errors="replace").splitlines():
                            line = line.strip()
                            if not line:
                                continue
                            row = json.loads(line)
                            msgs = row.get("messages") or []
                            u_txt = ""
                            a_txt = ""
                            for m in msgs:
                                if m.get("role") == "user" and not u_txt:
                                    u_txt = str(m.get("content") or "").strip()
                                elif m.get("role") == "assistant" and not a_txt:
                                    a_txt = str(m.get("content") or "").strip()
                            if not u_txt:
                                continue
                            fn_m = re.search(r"<function=([^>\s]+)>", a_txt)
                            key = fn_m.group(1) if fn_m else (str(row.get("tool") or "").strip() or "__prose__")
                            lst = by_tool.setdefault(key, [])
                            if u_txt not in lst and len(lst) < 6:
                                lst.append(u_txt)
                    except Exception:
                        pass
                self._send_json({"prompts": by_tool})
                return

            self._send_json({"error": "Not found"}, 404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path.startswith("/test-server/"):
                self._proxy_test_server("POST")
                return

            if path.startswith("/api/") and not self._check_api_token():
                return

            try:
                if path == "/api/projects/create":
                    body = self._read_json_body()
                    res = app.create_project(
                        name=str(body.get("name") or ""),
                        repo_id=str(body.get("repo_id") or ""),
                        description=str(body.get("description") or ""),
                    )
                    self._send_json(res)
                    return

                if path == "/api/projects/select":
                    body = self._read_json_body()
                    res = app.select_project(str(body.get("id") or "default"))
                    self._send_json(res)
                    return

                if path == "/api/projects/delete":
                    body = self._read_json_body()
                    res = app.delete_project(str(body.get("id") or ""))
                    self._send_json(res)
                    return

                if path == "/api/projects/update":
                    body = self._read_json_body()
                    patch: dict[str, Any] = {}
                    if "name" in body and str(body["name"]).strip():
                        patch["project_name"] = str(body["name"]).strip()
                    if "repo_id" in body:
                        patch["repo_id"] = str(body["repo_id"]).strip()
                    if "description" in body:
                        patch["description"] = str(body["description"]).strip()
                    app.save_state(patch)
                    self._send_json(app.list_projects())
                    return

                if path == "/api/hf/test-token":
                    body = self._read_json_body()
                    res = app.test_hf_token(
                        token=str(body.get("token") or ""),
                        save=bool(body.get("save", True)),
                    )
                    self._send_json(res, 200 if res.get("ok") else 400)
                    return

                if path == "/api/eval/assist":
                    body = self._read_json_body()
                    lang = str(body.get("language") or "es").strip()
                    api_base = str(body.get("api_base") or "").strip().rstrip("/")
                    model = str(body.get("model") or "").strip()
                    api_key = str(body.get("api_key") or os.environ.get("CODI_TEACHER_API_KEY") or "").strip()
                    cur_params = body.get("current_params") or {}

                    ev = app._read_json(app.workdir / "eval_report.json")
                    if not ev:
                        self._send_json({"error": "No hay eval_report.json todavía. Corré la evaluación primero."}, 400)
                        return
                    cdnv = app._read_json(app.workdir / "cdnv_report.json") or {}
                    split = app._read_json(app.workdir / "split" / "split_summary.json") or {}
                    ts = app._read_json(app.workdir / "specs" / "tree_spec.json") or {}
                    st_app = app.load_state()

                    def _parse_ratio(val: Any) -> float | None:
                        m = re.match(r"^\s*(\d+)\s*/\s*(\d+)", str(val or ""))
                        if not m or int(m.group(2)) == 0:
                            return None
                        return int(m.group(1)) / int(m.group(2))

                    # Build rich deterministic CODI-expert heuristic diagnosis as baseline/fallback
                    branches_ev = ev.get("branches") or {}
                    branch_advice: list[dict[str, Any]] = []
                    quick_apply: dict[str, Any] = {}
                    cur_per_tool = int(cur_params.get("per_tool") or 30)
                    cur_prose = int(cur_params.get("prose_count") or 120)
                    cur_epochs = float(cur_params.get("epochs") or 4)
                    cur_rank = int(cur_params.get("lora_r") or 16)
                    cur_lr = str(cur_params.get("lr") or "3e-4")
                    base_model = str(st_app.get("base_model") or "Qwen/Qwen3.5-4B")

                    worst_cdnv = (cdnv.get("worst_pairs") or [])[:5]
                    for b_name, bm in branches_ev.items():
                        r_acc = _parse_ratio(bm.get("route"))
                        f_acc = _parse_ratio(bm.get("fn_name"))
                        e_acc = _parse_ratio(bm.get("fn_exact"))
                        n_tools = len((((ts.get("branches") or {}).get(b_name) or {}).get("tools")) or [])
                        recs: list[dict[str, Any]] = []
                        if b_name in ("prose", "prosa"):
                            if r_acc is not None and r_acc < 0.90:
                                new_p = max(cur_prose + 80, 160)
                                quick_apply["prose_count"] = new_p
                                recs.append({"step": 3, "param": "prose_count", "from": str(cur_prose), "to": str(new_p), "why": "Más ejemplos negativos de prosa reducen falsos disparos de tools."})
                                branch_advice.append({"branch": b_name, "bottleneck": "prose", "diagnosis": f"Prosa ruteada a {r_acc*100:.0f}% (falsos positivos hacia tools).", "recommended_changes": recs})
                            else:
                                branch_advice.append({"branch": b_name, "bottleneck": "ok", "diagnosis": f"Prosa saludable ({bm.get('route')}).", "recommended_changes": []})
                            continue

                        if r_acc is not None and r_acc < 0.88:
                            bn_type = "routing"
                            diag = f"Routing bajo ({bm.get('route')} = {r_acc*100:.0f}%): el router confunde esta rama con otra."
                            recs.append({"step": 4, "param": "CDNV Rewrite", "from": "actual", "to": "Reescribir descripciones", "why": "Usá '⚡ Reescribir descripciones y Re-probar CDNV' en Paso 4 o agrupá las ramas que colisionan bajo un sub-router en Paso 2."})
                            recs.append({"step": 3, "param": "per_tool", "from": str(cur_per_tool), "to": str(max(cur_per_tool + 15, 40)), "why": "Más diversidad de prompts mejora la calibración del MlpRouterTree."})
                            quick_apply["per_tool"] = max(int(quick_apply.get("per_tool") or cur_per_tool), cur_per_tool + 15, 40)
                        elif f_acc is not None and f_acc < 0.80:
                            bn_type = "fn_name"
                            diag = f"Rutea bien ({bm.get('route')}) pero falla eligiendo la tool ({bm.get('fn_name')} = {f_acc*100:.0f}%): el LoRA de esta rama está sub-entrenado o tiene demasiadas tools parecidas."
                            new_ep = max(int(cur_epochs) + 2, 5)
                            new_pt = max(cur_per_tool + 20, 45)
                            quick_apply["epochs"] = max(int(quick_apply.get("epochs") or 0), new_ep)
                            quick_apply["per_tool"] = max(int(quick_apply.get("per_tool") or 0), new_pt)
                            recs.append({"step": 5, "param": "epochs", "from": str(cur_epochs), "to": str(new_ep), "why": "Más épocas permiten al adaptador LoRA memorizar los límites entre tools de la rama."})
                            recs.append({"step": 3, "param": "per_tool", "from": str(cur_per_tool), "to": str(new_pt), "why": "Generar más ejemplos por tool (ideal con Teacher LLM en vez de plantilla offline)."})
                            if cur_rank < 32:
                                quick_apply["lora_r"] = 32
                                recs.append({"step": 5, "param": "lora_r", "from": str(cur_rank), "to": "32", "why": "Subir rank LoRA da más capacidad a esta rama."})
                            if n_tools > 5:
                                recs.append({"step": 2, "param": "split_branch", "from": f"{n_tools} tools", "to": "2 ramas (<=5 tools)", "why": "Ramas con >5 tools degradan FnName; dividila bajo un sub-router."})
                        elif e_acc is not None and f_acc is not None and e_acc < f_acc - 0.10:
                            bn_type = "parameters"
                            diag = f"Elige bien la función ({bm.get('fn_name')}) pero falla en los parámetros ({bm.get('fn_exact')})."
                            quick_apply["lr"] = "2e-4"
                            quick_apply["per_tool"] = max(int(quick_apply.get("per_tool") or 0), cur_per_tool + 15, 40)
                            recs.append({"step": 2, "param": "param_descriptions/enum", "from": "libres", "to": "más específicos + enum", "why": "Aclarar tipos, enums y formatos esperados en el Paso 2 mejora extracción exacta."})
                            recs.append({"step": 5, "param": "lr", "from": cur_lr, "to": "2e-4", "why": "Learning rate más suave reduce ruido en valores de argumentos."})
                        else:
                            bn_type = "ok"
                            diag = f"Rama sólida (Route {bm.get('route')}, FnName {bm.get('fn_name')}, FnExact {bm.get('fn_exact')})."
                        branch_advice.append({"branch": b_name, "bottleneck": bn_type, "diagnosis": diag, "recommended_changes": recs})

                    overall = (
                        f"Modelo base: {base_model}. Totales: Route={ev.get('totals', {}).get('route', '—')}, "
                        f"FnName={ev.get('totals', {}).get('fn_name', '—')}, FnExact={ev.get('totals', {}).get('fn_exact', '—')}."
                    )
                    if "0.8B" in base_model:
                        overall += " Nota: Qwen3.5-0.8B es ultra rápido pero tiene techo bajo en argumentos complejos; para producción considerá Qwen3.5-4B en Paso 1."

                    heur_out: dict[str, Any] = {
                        "source": "heuristic",
                        "overall_diagnosis": overall,
                        "branch_advice": branch_advice,
                        "quick_apply": quick_apply,
                    }

                    if api_base and model:
                        try:
                            sys_prompt = (
                                "You are a principal ML engineer specialized in codi-engine (modular Tool Trees: frozen W4 .bacodi base + "
                                "class-0 prose without LoRA + N-level W4 MlpRouterTree + per-branch LoRA .toolpacks trained with CODI latents).\n"
                                "Analyze the user's hold-out evaluation metrics, CDNV report, split counts, and current hyperparameters. "
                                "Map each metric failure to the EXACT codi-engine lever:\n"
                                "- Low Route (<90%): CDNV overlap -> rewrite descriptions in Step 4, group colliding branches under a 'parent' sub-router in Step 2, or increase per_tool / router_cal_per_branch in Step 3.\n"
                                "- Good Route (>=90%) but low FnName (<80%): LoRA underfitting or crowded branch -> increase epochs (4-6), lora_r (16->32), per_tool (40-60 with Teacher LLM instead of offline templates), or split branches with >5 tools.\n"
                                "- Good FnName but low FnExact: argument extraction errors -> sharpen parameter descriptions/enums in Step 2, lower lr (3e-4->2e-4), increase per_tool & missing_per_tool.\n"
                                "- Low Prose accuracy: false tool triggers -> increase prose_count (120-250) in Step 3, or use --no-prose if tool-only.\n"
                                "- Base model 0.8B with low FnExact despite good routing -> recommend upgrading to Qwen/Qwen3.5-4B in Step 1.\n"
                                "Respond in " + ("Spanish" if lang == "es" else "English") + " as ONLY valid JSON with exact keys:\n"
                                '{"overall_diagnosis":"...",'
                                '"branch_advice":[{"branch":"...","bottleneck":"routing|fn_name|parameters|prose|ok","diagnosis":"...","recommended_changes":[{"step":3,"param":"per_tool","from":"15","to":"45","why":"..."}]}],'
                                '"quick_apply":{"per_tool":45,"prose_count":150,"epochs":4,"lora_r":16,"lr":"2e-4"}}'
                            )
                            user_ctx = json.dumps({
                                "base_model": base_model,
                                "current_params": cur_params,
                                "eval_totals": ev.get("totals"),
                                "eval_branches": branches_ev,
                                "cdnv_summary": cdnv.get("summary"),
                                "cdnv_worst_pairs": worst_cdnv,
                                "split_counts": split.get("counts"),
                                "tree_branches": {k: {"parent": v.get("parent", ""), "n_tools": len(v.get("tools") or [])} for k, v in (ts.get("branches") or {}).items()},
                            }, ensure_ascii=False)
                            payload = json.dumps({
                                "model": model,
                                "messages": [
                                    {"role": "system", "content": sys_prompt},
                                    {"role": "user", "content": user_ctx},
                                ],
                                "temperature": 0.15,
                                "max_tokens": 1400,
                            }).encode("utf-8")
                            hdrs = {"Content-Type": "application/json"}
                            if api_key:
                                hdrs["Authorization"] = f"Bearer {api_key}"
                            req = urllib.request.Request(f"{api_base}/chat/completions", data=payload, headers=hdrs, method="POST")
                            with urllib.request.urlopen(req, timeout=45) as r:
                                raw = json.loads(r.read().decode("utf-8", errors="replace"))
                            txt = (((raw.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                            txt = re.sub(r"<think>[\s\S]*?</think>", "", txt).strip()
                            m = re.search(r"\{[\s\S]*\}", txt)
                            if m:
                                parsed_ev = json.loads(m.group(0))
                                if parsed_ev.get("overall_diagnosis"):
                                    parsed_ev["source"] = f"teacher:{model}"
                                    self._send_json(parsed_ev)
                                    return
                        except Exception as exc:
                            heur_out["teacher_note"] = f"Teacher no disponible ({exc}); diagnóstico experto local:"

                    self._send_json(heur_out)
                    return

                if path == "/api/tools/assist-tree":
                    body = self._read_json_body()
                    user_prompt = str(body.get("prompt") or "").strip()
                    lang = str(body.get("language") or "es").strip()
                    api_base = str(body.get("api_base") or "").strip().rstrip("/")
                    model = str(body.get("model") or "").strip()
                    api_key = str(body.get("api_key") or os.environ.get("CODI_TEACHER_API_KEY") or "").strip()
                    if not user_prompt:
                        self._send_json({"error": "Escribí una descripción de tu dominio o herramientas."}, 400)
                        return

                    result_spec: dict[str, Any] | None = None
                    source = "heuristic"
                    teacher_err = ""

                    if api_base and model:
                        try:
                            sys_p = (
                                "You are a CODI Tool Tree architect. Design a clean hierarchical N-level tool tree "
                                "for the user's domain. Rules:\n"
                                "- Each leaf branch has 2 to 5 focused, non-overlapping tools (snake_case).\n"
                                "- If there are >= 4 leaf branches, group closely related branches under a shared 'parent' sub-router (snake_case, e.g. 'media', 'ops', 'home').\n"
                                "- Always include an 'escalate' leaf branch with 1 tool 'escalate' (param: reason: string).\n"
                                "- Write sharp, domain-distinct descriptions in " + ("Spanish" if lang == "es" else "English") + " so CDNV stays low.\n"
                                "- Return ONLY valid JSON with exact keys: "
                                '{"tree_spec":{"branches":{"branch_name":{"parent":"","description":"...","tools":["tool_a"]}}},'
                                '"tools_schema":[{"type":"function","function":{"name":"tool_a","description":"...","parameters":{"type":"object","properties":{"arg":{"type":"string","description":"..."}},"required":["arg"]}}}]}.'
                            )
                            payload = json.dumps({
                                "model": model,
                                "messages": [
                                    {"role": "system", "content": sys_p},
                                    {"role": "user", "content": user_prompt},
                                ],
                                "temperature": 0.2,
                                "max_tokens": 2000,
                            }).encode("utf-8")
                            hdrs = {"Content-Type": "application/json"}
                            if api_key:
                                hdrs["Authorization"] = f"Bearer {api_key}"
                            req = urllib.request.Request(f"{api_base}/chat/completions", data=payload, headers=hdrs, method="POST")
                            with urllib.request.urlopen(req, timeout=45) as r:
                                raw = json.loads(r.read().decode("utf-8", errors="replace"))
                            txt = (((raw.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                            # Strip <think>...</think> if present
                            txt = re.sub(r"<think>[\s\S]*?</think>", "", txt).strip()
                            m = re.search(r"\{[\s\S]*\}", txt)
                            if m:
                                parsed_obj = json.loads(m.group(0))
                                if isinstance(parsed_obj.get("tree_spec"), dict) and isinstance(parsed_obj.get("tools_schema"), list):
                                    if parsed_obj["tree_spec"].get("branches"):
                                        result_spec = parsed_obj
                                        source = f"teacher:{model}"
                        except Exception as exc:
                            teacher_err = str(exc)

                    if result_spec is None:
                        # Instant structured offline builder from user's prompt tokens
                        chunks = [c.strip() for c in re.split(r"[,;\n]+|\s+y\s+|\s+and\s+", user_prompt) if c.strip()]
                        raw_names: list[str] = []
                        for ch in chunks:
                            tok = re.sub(r"[^a-z0-9_]+", "_", ch.lower().split(":")[0].strip())
                            tok = "_".join(w for w in tok.split("_") if len(w) > 2)[:18].strip("_")
                            if tok and tok not in raw_names and tok != "escalate":
                                raw_names.append(tok)
                        if not raw_names:
                            raw_names = ["general", "consultas", "acciones"]
                        raw_names = raw_names[:6]
                        branches_out: dict[str, Any] = {}
                        schema_out: list[dict[str, Any]] = []
                        use_parent = len(raw_names) >= 4
                        for idx, bn in enumerate(raw_names):
                            parent = "operaciones" if (use_parent and idx >= 2) else ""
                            t_get = f"{bn}_consultar" if lang == "es" else f"{bn}_get"
                            t_set = f"{bn}_actualizar" if lang == "es" else f"{bn}_set"
                            branches_out[bn] = {
                                "parent": parent,
                                "description": f"Herramientas exclusivas del dominio {bn}.",
                                "tools": [t_get, t_set],
                            }
                            schema_out.append({
                                "type": "function",
                                "function": {
                                    "name": t_get,
                                    "description": f"[{bn}] Consultar estado o información actual de {bn}.",
                                    "parameters": {"type": "object", "properties": {"objetivo": {"type": "string", "description": f"Elemento de {bn} a consultar."}}, "required": ["objetivo"]},
                                },
                            })
                            schema_out.append({
                                "type": "function",
                                "function": {
                                    "name": t_set,
                                    "description": f"[{bn}] Modificar o ejecutar una acción en {bn}.",
                                    "parameters": {"type": "object", "properties": {"objetivo": {"type": "string", "description": f"Elemento de {bn}."}, "valor": {"type": "string", "description": "Nuevo valor o acción."}}, "required": ["objetivo", "valor"]},
                                },
                            })
                        branches_out["escalate"] = {"parent": "", "description": "Escalar a un humano o modelo mayor.", "tools": ["escalate"]}
                        schema_out.append({
                            "type": "function",
                            "function": {
                                "name": "escalate",
                                "description": "Escalar el pedido cuando excede las herramientas disponibles.",
                                "parameters": {"type": "object", "properties": {"reason": {"type": "string", "description": "Motivo del escalado."}}, "required": ["reason"]},
                            },
                        })
                        result_spec = {"tree_spec": {"branches": branches_out}, "tools_schema": schema_out}

                    specs_dir = app.workdir / "specs"
                    specs_dir.mkdir(parents=True, exist_ok=True)
                    (specs_dir / "tree_spec.json").write_text(json.dumps(result_spec["tree_spec"], indent=2, ensure_ascii=False), encoding="utf-8")
                    (specs_dir / "tools_schema.json").write_text(json.dumps(result_spec["tools_schema"], indent=2, ensure_ascii=False), encoding="utf-8")
                    self._send_json({
                        "ok": True,
                        "source": source,
                        "teacher_note": f"Teacher no disponible ({teacher_err}); árbol base generado localmente." if teacher_err else "",
                        "tree_spec": result_spec["tree_spec"],
                        "tools_schema": result_spec["tools_schema"],
                    })
                    return

                if path == "/api/cdnv/suggest-fix":
                    body = self._read_json_body()
                    ba = str(body.get("branch_a") or "").strip()
                    bb = str(body.get("branch_b") or "").strip()
                    cdnv_val = float(body.get("cdnv") or 0.0)
                    force_action = str(body.get("force_action") or "").strip()
                    api_base = str(body.get("api_base") or "").strip().rstrip("/")
                    model = str(body.get("model") or "").strip()
                    api_key = str(body.get("api_key") or os.environ.get("CODI_TEACHER_API_KEY") or "").strip()
                    ts = app._read_json(app.workdir / "specs" / "tree_spec.json") or {}
                    tools_schema = app._read_json(app.workdir / "specs" / "tools_schema.json") or []
                    branches = ts.get("branches") or {}
                    tools_a = (branches.get(ba) or {}).get("tools") or []
                    tools_b = (branches.get(bb) or {}).get("tools") or []
                    desc_map = {}
                    for item in tools_schema:
                        fn = item.get("function") or item
                        n = str(fn.get("name") or "")
                        if n in tools_a or n in tools_b:
                            desc_map[n] = str(fn.get("description") or "")

                    # Heuristic fallback
                    total_t = len(tools_a) + len(tools_b)
                    if force_action == "rewrite_descriptions":
                        rew_heur = {}
                        for n in tools_a:
                            old = desc_map.get(n, "").strip().rstrip(".")
                            rew_heur[n] = f"[{ba}] {old} (exclusivo de {ba}; NO usar para {bb})." if old else f"Acción exclusiva de {ba}: {n}."
                        for n in tools_b:
                            old = desc_map.get(n, "").strip().rstrip(".")
                            rew_heur[n] = f"[{bb}] {old} (exclusivo de {bb}; NO usar para {ba})." if old else f"Acción exclusiva de {bb}: {n}."
                        heur = {
                            "action": "rewrite_descriptions",
                            "reason": f"Descripciones diferenciadas explícitamente entre '{ba}' y '{bb}' para reducir CDNV ({cdnv_val:.3f}).",
                            "parent_name": "",
                            "rewritten_descriptions": rew_heur,
                            "source": "heuristic",
                        }
                    elif ba == "prosa" or bb == "prosa" or ba == "prose" or bb == "prose":
                        heur = {
                            "action": "rewrite_descriptions",
                            "reason": f"'{ba}' colisiona con prosa: las descripciones o prompts son demasiado conversacionales; aclaralas y regenerá el corpus.",
                            "parent_name": "",
                            "rewritten_descriptions": {},
                            "source": "heuristic",
                        }
                    elif total_t <= 6 and ba and bb and ba in branches and bb in branches:
                        heur = {
                            "action": "merge",
                            "reason": f"'{ba}' ({len(tools_a)} tools) y '{bb}' ({len(tools_b)} tools) suman {total_t} tools (<=6). Fusionarlas en una sola rama elimina la colisión CDNV ({cdnv_val:.3f}).",
                            "parent_name": "",
                            "rewritten_descriptions": {},
                            "source": "heuristic",
                        }
                    else:
                        heur = {
                            "action": "group_parent",
                            "reason": f"'{ba}' y '{bb}' se solapan (CDNV={cdnv_val:.3f}) y suman {total_t} tools. Agruparlas bajo una rama padre común crea un sub-router dedicado.",
                            "parent_name": f"{ba}_{bb}"[:24],
                            "rewritten_descriptions": {},
                            "source": "heuristic",
                        }

                    if api_base and model:
                        try:
                            if force_action == "rewrite_descriptions":
                                prompt = (
                                    f"Two tool-routing branches collide with directional CDNV={cdnv_val:.4f} (>0.08).\n"
                                    f"Branch A '{ba}': tools={tools_a}\n"
                                    f"Branch B '{bb}': tools={tools_b}\n"
                                    f"Current descriptions: {json.dumps(desc_map, ensure_ascii=False)}\n"
                                    "Rewrite EVERY tool description in Branch A and Branch B so their vocabulary, intent, and domain cues are maximally distinct and non-overlapping. "
                                    "Return ONLY a JSON object with keys: "
                                    '"action": "rewrite_descriptions", '
                                    '"reason": short Spanish summary of what changed, '
                                    '"parent_name": "", '
                                    '"rewritten_descriptions": {tool_name: "new sharp description", ...}.'
                                )
                            else:
                                prompt = (
                                    f"Two tool-routing branches collide with directional CDNV={cdnv_val:.4f} (>0.08).\n"
                                    f"Branch A '{ba}': tools={tools_a}\n"
                                    f"Branch B '{bb}': tools={tools_b}\n"
                                    f"Descriptions: {json.dumps(desc_map, ensure_ascii=False)}\n"
                                    "Return ONLY a JSON object with keys: "
                                    '"action" ("merge" | "group_parent" | "rewrite_descriptions"), '
                                    '"reason" (short Spanish explanation), '
                                    '"parent_name" (short snake_case if group_parent else ""), '
                                    '"rewritten_descriptions" (dict of tool_name->sharper Spanish description if rewrite_descriptions else {}).'
                                )
                            payload = json.dumps({
                                "model": model,
                                "messages": [{"role": "user", "content": prompt}],
                                "temperature": 0.1,
                                "max_tokens": 450,
                            }).encode("utf-8")
                            hdrs = {"Content-Type": "application/json"}
                            if api_key:
                                hdrs["Authorization"] = f"Bearer {api_key}"
                            req = urllib.request.Request(f"{api_base}/chat/completions", data=payload, headers=hdrs, method="POST")
                            with urllib.request.urlopen(req, timeout=25) as r:
                                raw = json.loads(r.read().decode("utf-8", errors="replace"))
                            txt = (((raw.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                            m = re.search(r"\{[\s\S]*\}", txt)
                            if m:
                                parsed_fix = json.loads(m.group(0))
                                parsed_fix["source"] = f"teacher:{model}"
                                self._send_json(parsed_fix)
                                return
                        except Exception as exc:
                            heur["teacher_note"] = f"Teacher no disponible ({exc}); sugerencia heurística:"
                    self._send_json(heur)
                    return

                if path == "/api/cdnv/apply-fix":
                    body = self._read_json_body()
                    action = str(body.get("action") or "").strip()
                    ba = str(body.get("branch_a") or "").strip()
                    bb = str(body.get("branch_b") or "").strip()
                    ts_path = app.workdir / "specs" / "tree_spec.json"
                    sc_path = app.workdir / "specs" / "tools_schema.json"
                    ts = app._read_json(ts_path) or {"branches": {}}
                    tools_schema = app._read_json(sc_path) or []
                    branches = ts.setdefault("branches", {})

                    if action == "group_parent":
                        pname = re.sub(r"[^a-zA-Z0-9_-]", "_", str(body.get("parent_name") or f"{ba}_{bb}").strip()) or "group"
                        if ba in branches:
                            branches[ba]["parent"] = pname
                        if bb in branches:
                            branches[bb]["parent"] = pname
                        msg = f"Agrupadas '{ba}' y '{bb}' bajo rama padre '{pname}'."
                    elif action == "merge":
                        if ba not in branches or bb not in branches:
                            self._send_json({"error": f"Ramas '{ba}' / '{bb}' no encontradas en tree_spec.json"}, 400)
                            return
                        merged = list(dict.fromkeys((branches[ba].get("tools") or []) + (branches[bb].get("tools") or [])))
                        branches[ba]["tools"] = merged
                        del branches[bb]
                        msg = f"Fusionadas '{bb}' dentro de '{ba}' ({len(merged)} tools)."
                    elif action == "rewrite_descriptions":
                        rew = body.get("rewritten_descriptions") or {}
                        cnt = 0
                        for item in tools_schema:
                            fn = item.get("function") or item
                            n = str(fn.get("name") or "")
                            if n in rew and str(rew[n]).strip():
                                fn["description"] = str(rew[n]).strip()
                                cnt += 1
                        msg = f"Actualizadas {cnt} descripciones de tools. Regenerá el corpus en Paso 3."
                    else:
                        self._send_json({"error": f"Acción no soportada: {action}"}, 400)
                        return

                    ts_path.write_text(json.dumps(ts, indent=2, ensure_ascii=False), encoding="utf-8")
                    sc_path.write_text(json.dumps(tools_schema, indent=2, ensure_ascii=False), encoding="utf-8")
                    self._send_json({"ok": True, "message": msg})
                    return

                if path == "/api/teacher/ping":
                    body = self._read_json_body()
                    api_base = str(body.get("api_base") or "").strip().rstrip("/")
                    api_key = str(body.get("api_key") or "").strip()
                    if not api_base:
                        self._send_json({"ok": False, "error": "api_base is required"}, 400)
                        return
                    hdrs = {"Accept": "application/json"}
                    if api_key:
                        hdrs["Authorization"] = f"Bearer {api_key}"
                    req = urllib.request.Request(f"{api_base}/models", headers=hdrs, method="GET")
                    try:
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            raw = resp.read().decode("utf-8", errors="replace")
                            data = json.loads(raw) if raw.strip().startswith("{") else {}
                            models = [str(m.get("id")) for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]
                            self._send_json({"ok": True, "status": resp.status, "models": models[:20]})
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, 200)
                    return

                if path == "/api/sample/load":
                    sample = json.loads(SAMPLE_JSON_PATH.read_text(encoding="utf-8"))
                    tools_schema = sample["tools_schema"]
                    tree_spec = sample["tree_spec"]
                    (app.workdir / "specs" / "tools_schema.json").write_text(
                        json.dumps(tools_schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    (app.workdir / "specs" / "tree_spec.json").write_text(
                        json.dumps(tree_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    self._send_json(
                        {
                            "ok": True,
                            "tool_count": len(tools_schema),
                            "branch_count": len(tree_spec.get("branches") or {}),
                            "tools_schema": tools_schema,
                            "tree_spec": tree_spec,
                        }
                    )
                    return

                if path == "/api/tools/save":
                    body = self._read_json_body()
                    tools_schema = body.get("tools_schema")
                    tree_spec = body.get("tree_spec")
                    if not isinstance(tools_schema, list) or not isinstance(tree_spec, dict):
                        self._send_json({"error": "tools_schema (list) and tree_spec (dict) required"}, 400)
                        return
                    (app.workdir / "specs" / "tools_schema.json").write_text(
                        json.dumps(tools_schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    (app.workdir / "specs" / "tree_spec.json").write_text(
                        json.dumps(tree_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    self._send_json(
                        {
                            "ok": True,
                            "tool_count": len(tools_schema),
                            "branch_count": len((tree_spec.get("branches") or {})),
                        }
                    )
                    return

                if path == "/api/tools/import-csv":
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    raw = self._read_body().decode("utf-8", errors="replace")
                    if "application/json" in ctype:
                        payload = json.loads(raw) if raw.strip() else {}
                        csv_text = str(payload.get("csv") or "")
                    else:
                        csv_text = raw
                    tools_schema, tree_spec = parse_csv_to_specs(csv_text)
                    (app.workdir / "specs" / "tools_schema.json").write_text(
                        json.dumps(tools_schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    (app.workdir / "specs" / "tree_spec.json").write_text(
                        json.dumps(tree_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    self._send_json(
                        {
                            "ok": True,
                            "tool_count": len(tools_schema),
                            "branch_count": len(tree_spec.get("branches") or {}),
                            "tools_schema": tools_schema,
                            "tree_spec": tree_spec,
                        }
                    )
                    return

                if path == "/api/base/validate":
                    body = self._read_json_body()
                    bpath = str(body.get("path") or "").strip()
                    if not bpath:
                        self._send_json({"error": "path is required"}, 400)
                        return
                    info = safe_inspect_bacodi(Path(bpath), verify_sha256=False)
                    if info.get("valid"):
                        app.save_state({"bacodi_path": info["path"]})
                    self._send_json(info, 200 if info.get("valid") else 400)
                    return

                if path == "/api/release/readme":
                    body = self._read_json_body()
                    readme = str(body.get("readme") or "")
                    (app.workdir / "release" / "README.md").write_text(readme, encoding="utf-8")
                    self._send_json({"ok": True})
                    return

                if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                    parts = path.strip("/").split("/")
                    if len(parts) == 4:
                        job_id = parts[2]
                        job = app.jobs.get(job_id)
                        if not job:
                            self._send_json({"error": "Job not found"}, 404)
                            return
                        ok = job.cancel()
                        self._send_json({"ok": ok, "job_id": job_id})
                        return

                if path.startswith("/api/jobs/"):
                    kind = path[len("/api/jobs/"):].strip("/")
                    body = self._read_json_body()
                    job = app.start_job(kind, body)
                    self._send_json({"ok": True, "job_id": job.id, "job": job.to_dict()}, 202)
                    return

                if path == "/api/test-server/start":
                    body = self._read_json_body()
                    st = app.load_state()
                    cfg = {
                        "port": int(body.get("port") or 8080),
                        "host": str(body.get("host") or "0.0.0.0"),
                        "api_key": str(body.get("api_key") or "codi-dev-key"),
                        "model": str(body.get("model") or app.active_bacodi_path()),
                        "tokenizer": str(body.get("tokenizer") or st.get("base_model") or "Qwen/Qwen3.5-4B"),
                        "backend": str(body.get("backend") or "auto"),
                        "toolpacks_dir": str(body.get("toolpacks_dir") or (app.workdir / "toolpacks")),
                        "router": str(body.get("router") or ""),
                        "no_prose": bool(body.get("no_prose", False)),
                        "mock": bool(body.get("mock", False)),
                    }
                    if not cfg["router"]:
                        routers = sorted((app.workdir / "routers").glob("*.codirouter"))
                        if routers:
                            cfg["router"] = str(app.workdir / "routers") if len(routers) > 1 else str(routers[0])
                    status = app.test_server.start(cfg)
                    self._send_json(status)
                    return

                if path == "/api/test-server/stop":
                    status = app.test_server.stop()
                    self._send_json(status)
                    return

                self._send_json({"error": "Not found"}, 404)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)

        def _handle_sse(self, job_id: str) -> None:
            job = app.jobs.get(job_id)
            if not job:
                self._send_json({"error": "Job not found"}, 404)
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            hist, q, already_done = job.subscribe()
            try:
                for evt in hist:
                    payload = f"data: {json.dumps(evt, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                self.wfile.flush()
                if already_done:
                    return

                while True:
                    try:
                        evt = q.get(timeout=15.0)
                    except queue.Empty:
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        continue
                    if evt is None:
                        break
                    payload = f"data: {json.dumps(evt, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                job.unsubscribe(q)

    return StudioHandler


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="codi-studio — 7-Step Tool Tree Wizard for codi-engine")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8090, help="Bind port (default: 8090)")
    parser.add_argument("--workdir", default="./runs/studio", help="Workspace directory (default: ./runs/studio)")
    parser.add_argument("--python", default=sys.executable, help="Python executable for background jobs")
    parser.add_argument("--api-token", default=os.environ.get("CODI_STUDIO_TOKEN", ""), help="Optional Bearer token protecting /api/*")
    args = parser.parse_args(argv)

    workdir = Path(args.workdir)
    app = StudioApp(workdir=workdir, python_exe=args.python)
    handler_cls = make_handler(app, api_token=str(args.api_token or "").strip())

    class ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = ReusableThreadingHTTPServer((args.host, args.port), handler_cls)

    def _shutdown(signum: int, _frame: Any) -> None:
        app.test_server.stop()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print(f"codi-studio running at http://{display_host}:{args.port}/ (workdir: {app.workdir})", flush=True)
    try:
        server.serve_forever()
    finally:
        app.test_server.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
