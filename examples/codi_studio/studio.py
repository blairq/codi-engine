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
SLEEP_SCRIPT = REPO_ROOT / "tools" / "train" / "sleep_consolidator.py"
BEATS_BENCHMARK = REPO_ROOT / "benchmarks" / "beats" / "beats_4b_standard.json"

for _p in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.train.assist_tools import (
    apply_cdnv_fix,
    design_tree_from_prompt,
    diagnose_eval_report,
    resplit_project_if_raw_exists,
    suggest_cdnv_fix,
)
from tools.train.corpus_prompt_pack import (
    generate_prompt_pack,
    refine_prompt_pack,
    save_prompt_pack,
    summarize_prompt_pack,
    validate_and_sanitize_prompt_pack,
)
from tools.train.sleep_consolidator import (
    SleepStore,
    sleep_assist_episode,
)
from tools.train.spec_tools import (
    bump_patch_version,
    detect_hardware as _detect_hardware_shared,
    export_specs_to_csv,
    parse_csv_to_specs,
    resolve_next_version as _resolve_next_version_shared,
)
from tools.train.tree_sync import (
    compute_tree_depth as _compute_tree_depth,
    inspect_tree_sync,
)


def detect_hardware(workdir: Path) -> dict[str, Any]:
    return _detect_hardware_shared(workdir, repo_root=REPO_ROOT)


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
        raw_mode = info.get("pack_mode")
        if not raw_mode and isinstance(info.get("metadata"), dict):
            raw_mode = info["metadata"].get("pack_mode")
        info["pack_mode"] = "knowledge" if str(raw_mode or "").strip().lower() == "knowledge" else "tool"
        return info
    except Exception as exc:
        return {
            "valid": True,
            "path": str(p.resolve()),
            "name": p.name,
            "branch_name": p.stem,
            "pack_mode": "tool",
            "size_bytes": size_bytes,
            "size_mib": round(size_bytes / (1024 ** 2), 2),
            "warning": str(exc),
        }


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
        max_slots = int(cfg.get("max_slots") or 4)
        max_context = int(cfg.get("max_context") or 4096)
        vram_reserve_mb = int(cfg.get("vram_reserve_mb") or 1536)
        idle_hibernate_sec = float(cfg.get("idle_hibernate_sec") or 0.0)
        vram_pressure_mb = int(cfg.get("vram_pressure_mb") or 0)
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
            "--max-slots",
            str(max_slots),
            "--max-context",
            str(max_context),
            "--vram-reserve-mb",
            str(vram_reserve_mb),
        ]
        if idle_hibernate_sec > 0.0:
            cmd.extend(["--idle-hibernate-sec", str(idle_hibernate_sec)])
        if vram_pressure_mb > 0:
            cmd.extend(["--vram-pressure-mb", str(vram_pressure_mb)])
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
        if bool(cfg.get("filter_state", False)):
            cmd.append("--filter-state")
        banach_tau = float(cfg.get("banach_tau") or 0.0)
        if banach_tau > 0.0 and not use_mock:
            cmd.extend(["--banach-tau", str(banach_tau)])
        ep_cal = str(cfg.get("epistemic_cal") or "").strip()
        if ep_cal and Path(ep_cal).is_file() and not use_mock:
            cmd.extend(["--epistemic-cal", ep_cal])
        ep_jsonl = str(cfg.get("episodes_jsonl") or "").strip()
        if ep_jsonl:
            cmd.extend(["--episodes-jsonl", ep_jsonl])
        dev_idx = cfg.get("device")
        if dev_idx is not None and not use_mock:
            cmd.extend(["--device", str(int(dev_idx))])

        if not use_mock:
            stop_local_vllm_teacher(log_fn=lambda m: self._logs.append(m))

        with self._lock:
            if use_mock:
                self._logs.clear()
            self._logs.append(f"[studio] Launching codi-server on port {port} (mock={use_mock}, no_prose={no_prose}, banach_tau={banach_tau})")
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
                "banach_tau": banach_tau,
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
            "banach_tau": cfg.get("banach_tau", 0.0),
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
                parts = [p for p in rel_tail.split("/") if p]
                # If pointing to generic 'projects' folder, search the parent workspace name (e.g. 'codi-studio')
                search_name = parts[-2] if (len(parts) >= 2 and parts[-1] == "projects") else parts[-1]
                drive_url = f"https://drive.google.com/drive/search?q={quote(search_name)}"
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

    @property
    def corpus_prompts_path(self) -> Path:
        return self.workdir / "specs" / "corpus_prompts.json"

    def get_corpus_prompts(self) -> dict[str, Any]:
        p = self.corpus_prompts_path
        tools_schema = self._read_json(self.workdir / "specs" / "tools_schema.json") or []
        tree_spec = self._read_json(self.workdir / "specs" / "tree_spec.json") or {}
        if not p.is_file():
            return {
                "exists": False,
                "path": str(p),
                "prompt_pack": None,
                "summary": summarize_prompt_pack(None, tools=tools_schema),
                "validation": None,
            }
        raw = self._read_json(p)
        if not isinstance(raw, dict):
            return {
                "exists": False,
                "path": str(p),
                "prompt_pack": None,
                "summary": summarize_prompt_pack(None, tools=tools_schema),
                "validation": {"valid": False, "warnings": ["Invalid JSON in specs/corpus_prompts.json"]},
            }
        clean, validation = validate_and_sanitize_prompt_pack(
            raw, tools=tools_schema or None, tree_spec=tree_spec or None
        )
        return {
            "exists": True,
            "path": str(p),
            "prompt_pack": raw,
            "summary": validation["summary"],
            "validation": validation,
        }

    def save_corpus_prompts(self, pack: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(pack, dict):
            raise ValueError("prompt_pack must be a JSON object.")
        tools_schema = self._read_json(self.workdir / "specs" / "tools_schema.json") or []
        tree_spec = self._read_json(self.workdir / "specs" / "tree_spec.json") or {}
        clean, validation = validate_and_sanitize_prompt_pack(
            pack, tools=tools_schema or None, tree_spec=tree_spec or None
        )
        out_p = save_prompt_pack(clean, self.corpus_prompts_path)
        return {
            "ok": True,
            "exists": True,
            "path": str(out_p),
            "prompt_pack": clean,
            "summary": validation["summary"],
            "validation": validation,
        }

    def assist_corpus_prompts(self, params: dict[str, Any]) -> dict[str, Any]:
        tools_schema = self._read_json(self.workdir / "specs" / "tools_schema.json") or []
        if not tools_schema:
            raise ValueError("Falta specs/tools_schema.json. Definí herramientas en el Paso 2 primero.")
        tree_spec = self._read_json(self.workdir / "specs" / "tree_spec.json") or {}
        mode = str(params.get("mode") or "generate").strip().lower()
        langs_raw = params.get("languages") or params.get("language") or self.load_state().get("language") or "es_ar"
        user_notes = str(params.get("user_notes") or "").strip()
        feedback = str(params.get("feedback") or "").strip()
        bad_raw = params.get("bad_examples")
        if isinstance(bad_raw, str):
            bad_examples = [ln.strip() for ln in bad_raw.splitlines() if ln.strip()]
        elif isinstance(bad_raw, list):
            bad_examples = list(bad_raw)
        else:
            bad_examples = []

        api_base = str(params.get("api_base") or "").strip().rstrip("/")
        model = str(params.get("model") or "").strip()
        api_key = str(params.get("api_key") or "").strip()
        extra_body = params.get("teacher_extra_body") if isinstance(params.get("teacher_extra_body"), dict) else None
        should_save = bool(params.get("save", True))

        existing_pack = params.get("prompt_pack") if isinstance(params.get("prompt_pack"), dict) else None
        if mode == "refine" and existing_pack is None and self.corpus_prompts_path.is_file():
            loaded = self._read_json(self.corpus_prompts_path)
            if isinstance(loaded, dict):
                existing_pack = loaded

        if mode == "refine" and existing_pack is not None:
            res = refine_prompt_pack(
                prompt_pack=existing_pack,
                tools_schema=tools_schema,
                tree_spec=tree_spec,
                languages=langs_raw,
                feedback=feedback,
                bad_examples=bad_examples,
                user_notes=user_notes,
                api_base=api_base,
                model=model,
                api_key=api_key,
                extra_body=extra_body,
            )
        else:
            combined_notes = user_notes
            if feedback:
                combined_notes = f"{combined_notes}\n{feedback}".strip()
            res = generate_prompt_pack(
                tools_schema=tools_schema,
                tree_spec=tree_spec,
                languages=langs_raw,
                user_notes=combined_notes,
                api_base=api_base,
                model=model,
                api_key=api_key,
                extra_body=extra_body,
            )

        if should_save:
            out_p = save_prompt_pack(res["prompt_pack"], self.corpus_prompts_path)
            res["path"] = str(out_p)
            res["saved"] = True
        else:
            res["path"] = str(self.corpus_prompts_path)
            res["saved"] = False
        return res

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

    def compute_capacity_audit(self, active_bacodi: dict[str, Any] | None = None) -> dict[str, Any] | None:
        tools_schema = self._read_json(self.workdir / "specs" / "tools_schema.json") or []
        tree_spec_path = self.workdir / "specs" / "tree_spec.json"
        tree_spec = self._read_json(tree_spec_path) or {}
        branches_dict = (tree_spec.get("branches") or {}) if isinstance(tree_spec, dict) else {}
        if not tools_schema and not branches_dict:
            return None
        hidden_size = 2560
        if active_bacodi and active_bacodi.get("hidden_size"):
            try:
                hidden_size = int(active_bacodi["hidden_size"])
            except Exception:
                hidden_size = 2560
        else:
            bp = self.active_bacodi_path()
            if bp:
                info = safe_inspect_bacodi(Path(bp), verify_sha256=False)
                if info.get("hidden_size"):
                    try:
                        hidden_size = int(info["hidden_size"])
                    except Exception:
                        hidden_size = 2560
        try:
            from tools.train.gen_corpus import audit_group_capacity

            result = audit_group_capacity(
                tools_schema,
                tree_spec_path=tree_spec_path if tree_spec_path.is_file() else None,
                model_hidden_size=hidden_size,
            )
            if isinstance(result, dict) and isinstance(result.get("groups"), list):
                for grp in result["groups"]:
                    if isinstance(grp, dict):
                        b_meta = branches_dict.get(grp.get("group") or "")
                        if isinstance(b_meta, dict):
                            b_mode = str(b_meta.get("mode") or "tool").strip().lower()
                            grp["mode"] = "knowledge" if b_mode == "knowledge" else "tool"
            return result
        except Exception:
            return None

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
        capacity_audit = self.compute_capacity_audit(active_bacodi=active_bacodi)
        pp_raw = self._read_json(self.corpus_prompts_path) if self.corpus_prompts_path.is_file() else None
        prompt_pack_info = {
            "exists": isinstance(pp_raw, dict),
            "path": str(self.corpus_prompts_path),
            "summary": summarize_prompt_pack(pp_raw if isinstance(pp_raw, dict) else None, tools=tools_schema),
        }

        # CDNV & Mini-Encoder
        cdnv_report = self._read_json(self.workdir / "cdnv_report.json")
        mini_enc_file = self.workdir / "mini_encoder.pt"
        has_mini_encoder = mini_enc_file.is_file()
        mini_encoder_path = str(mini_enc_file.resolve()) if has_mini_encoder else ""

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
        active_bacodi_str = str((active_bacodi or {}).get("path") or "")
        branch_sync = inspect_tree_sync(
            tree_spec_path=self.workdir / "specs" / "tree_spec.json",
            tools_schema_path=self.workdir / "specs" / "tools_schema.json",
            split_dir=self.workdir / "split",
            toolpacks_dir=self.workdir / "toolpacks",
            bacodi_path=active_bacodi_str,
        )

        step_status = {
            "1": bool(active_bacodi and active_bacodi.get("valid")),
            "2": len(branches_dict) > 0,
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
                "capacity_audit": capacity_audit,
                "prompt_pack": prompt_pack_info,
            },
            "cdnv": cdnv_report,
            "has_mini_encoder": has_mini_encoder,
            "mini_encoder_path": mini_encoder_path,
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
        active = next((j for j in self.jobs.values() if j.status == "running"), None)
        if active is not None:
            raise ValueError(
                f"Ya hay un trabajo en ejecución: {active.title} (#{active.id}). "
                "Esperá a que termine o cancelalo antes de lanzar otro."
            )
        job_id = uuid.uuid4().hex[:10]
        titles = {
            "prepare-base": "Prepare Frozen Base (.bacodi)",
            "gen-corpus": "Generate & Partition Corpus",
            "cdnv": "Native CDNV Separability Audit",
            "mini_encoder": "Train Model-Coupled Mini-Encoder",
            "train-tree": "Train .toolpacks & Router",
            "eval": "Hold-Out Evaluation",
            "beats": "BEATS — Behavioral & Epistemic Analysis Test Suite",
            "manifest": "Generate Manifest & Model Card",
            "publish-hf": "Publish to Hugging Face Hub",
            "epistemic-cal": "Calibrate Epistemic Detector (Mondrian 3D Dual k=0/k=4)",
            "epistemic-autotune": "Online Epistemic Auto-Tune (Level 0 · Mondrian 3D + Theorem 4)",
            "sleep-cycle": "Sleep Consolidation Cycle (Dream–Consolidate–Swap)",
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
                if not (bool(params.get("use_mini_encoder", False)) and (self.workdir / "mini_encoder.pt").is_file()):
                    self._free_gpu_before_job(job, min_free_gb=8.0)
            elif kind == "mini_encoder":
                self._free_gpu_before_job(job, min_free_gb=6.0)
            elif kind in ("epistemic-cal", "epistemic-autotune", "sleep-cycle"):
                # Keep codi-server alive for 0-downtime Hot-Swap when running on a separate GPU or with >= 10 GiB free
                srv_st = self.test_server.status()
                srv_dev = int((srv_st.get("config") or {}).get("device") or 0)
                req_dev_raw = str(params.get("device") or "cuda:0").strip()
                req_dev = int(req_dev_raw.split(":")[-1]) if ":" in req_dev_raw and req_dev_raw.split(":")[-1].isdigit() else int(params.get("device_index") or 0)
                if not (srv_st.get("running") and req_dev != srv_dev):
                    self._free_gpu_before_job(job, min_free_gb=10.0)
            elif kind in ("train-tree", "eval") or (kind == "prepare-base" and not str(params.get("local_bacodi") or "").strip()):
                self._free_gpu_before_job(job, min_free_gb=0.0)
            if kind == "prepare-base":
                self._job_prepare_base(job, params)
            elif kind == "gen-corpus":
                self._job_gen_corpus(job, params)
            elif kind == "cdnv":
                self._job_cdnv(job, params)
            elif kind == "mini_encoder":
                self._job_mini_encoder(job, params)
            elif kind == "train-tree":
                self._job_train_tree(job, params)
            elif kind == "eval":
                self._job_eval(job, params)
            elif kind == "beats":
                self._job_beats(job, params)
            elif kind == "manifest":
                self._job_manifest(job, params)
            elif kind == "publish-hf":
                self._job_publish_hf(job, params)
            elif kind == "epistemic-cal":
                self._job_epistemic_cal(job, params)
            elif kind == "epistemic-autotune":
                self._job_epistemic_autotune(job, params)
            elif kind == "sleep-cycle":
                self._job_sleep_cycle(job, params)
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
        vocab_max = int(params.get("vocab_max") or 147456)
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
        if bool(params.get("atomic_tool_tokens", False)):
            cmd.append("--atomic-tool-tokens")
        state_reader_steps = int(params.get("train_state_reader_steps") or 0)
        if state_reader_steps > 0:
            cmd.extend(["--train-state-reader-steps", str(state_reader_steps)])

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

        mode = str(params.get("mode") or "llm").strip()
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
        grounding_missing_ratio = float(
            params.get("grounding_missing_ratio")
            if params.get("grounding_missing_ratio") is not None
            else 0.15
        )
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
            "--grounding-missing-ratio",
            str(grounding_missing_ratio),
            "--dedup-threshold",
            str(dedup_threshold),
            "--seed",
            str(seed),
        ]
        if mode == "repair":
            if not raw_train.is_file():
                job.emit({"type": "log", "line": "[studio] Nothing to repair: raw/train.jsonl does not exist yet."})
                job.finish(1, {"error": "Missing raw/train.jsonl"})
                return
            cmd_gen.append("--repair")
            if not raw_eval.is_file():
                at = cmd_gen.index("--eval-out")
                del cmd_gen[at:at + 2]
        if params.get("concurrency"):
            cmd_gen.extend(["--concurrency", str(int(params["concurrency"]))])
        if isinstance(params.get("teacher_extra_body"), dict):
            cmd_gen.extend(["--teacher-extra-body", json.dumps(params["teacher_extra_body"])])
        if params.get("temperature") is not None:
            cmd_gen.extend(["--temperature", str(float(params["temperature"]))])
        if mode == "offline":
            cmd_gen.append("--offline-template")
        else:
            api_base = str(params.get("api_base") or "http://127.0.0.1:8080/v1").strip()
            teacher_model = str(params.get("model") or "gpt-4o-mini").strip()
            api_key = str(params.get("api_key") or "").strip()
            cmd_gen.extend(["--api-base", api_base, "--model", teacher_model])
            if api_key:
                cmd_gen.extend(["--api-key", api_key])

        use_prompt_pack = bool(params.get("use_prompt_pack", True))
        explicit_prompt_pack = str(params.get("prompt_pack") or "").strip()
        if explicit_prompt_pack and Path(explicit_prompt_pack).expanduser().is_file():
            cmd_gen.extend(["--prompt-pack", str(Path(explicit_prompt_pack).expanduser())])
            job.emit({"type": "log", "line": f"[studio] Using Corpus Prompt Pack: {explicit_prompt_pack}"})
        elif use_prompt_pack and self.corpus_prompts_path.is_file():
            cmd_gen.extend(["--prompt-pack", str(self.corpus_prompts_path)])
            job.emit({"type": "log", "line": f"[studio] Using Corpus Prompt Pack: {self.corpus_prompts_path}"})

        use_mini_encoder = bool(params.get("use_mini_encoder", False))
        mini_enc_path = self.workdir / "mini_encoder.pt"
        if use_mini_encoder:
            if mini_enc_path.is_file():
                online_dedup_cos = float(
                    params.get("online_dedup_cos")
                    if params.get("online_dedup_cos") is not None
                    else 0.97
                )
                cmd_gen.extend([
                    "--mini-encoder",
                    str(mini_enc_path),
                    "--online-dedup-cos",
                    str(online_dedup_cos),
                ])
            else:
                job.emit({"type": "log", "line": "[studio] mini_encoder.pt not found in workspace; proceeding without online Mini-Encoder dedup."})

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
        if raw_eval.is_file():
            cmd_split.extend(["--eval", str(raw_eval)])
        rc2 = self._run_subprocess(job, cmd_split)
        summary = self._read_json(self.workdir / "split" / "split_summary.json") or {}
        if rc2 == 0:
            job.emit({"type": "progress", "phase": "split_tree", "done": 2, "total": 2, "unit": "stages", "pct": 100.0, "detail": "Corpus partitioned"})
        job.finish(rc2, {"split_summary": summary})

    def _job_mini_encoder(self, job: Job, params: dict[str, Any]) -> None:
        bacodi = str(params.get("bacodi") or self.active_bacodi_path()).strip()
        if not bacodi or not Path(bacodi).is_file():
            job.emit({"type": "log", "line": "[studio] No valid .bacodi base model found. Complete Step 1 first."})
            job.finish(1, {"error": "No valid .bacodi base model found"})
            return

        latents_path = Path(str(params.get("latents") or (self.workdir / "router_cal_latents.npz")))
        if not latents_path.is_file():
            job.emit({"type": "log", "line": f"[studio] Missing latents file {latents_path}. Run CDNV once first to extract target latents."})
            job.finish(1, {"error": f"Missing latents file: {latents_path}"})
            return

        base_model = str(params.get("base_model") or self.load_state().get("base_model") or "Qwen/Qwen3.5-4B").strip()
        out_pt = Path(str(params.get("output") or (self.workdir / "mini_encoder.pt")))
        device = str(params.get("device") or "cuda:0").strip()
        router_cal = self.workdir / "split" / "router_cal.jsonl"

        cmd = [
            self.python_exe,
            "-u",
            str(CODI_TRAIN_SCRIPT),
            "mini-encoder",
            "--bacodi",
            bacodi,
            "--base",
            base_model,
            "--latents",
            str(latents_path),
            "--output",
            str(out_pt),
            "--device",
            device,
        ]
        if router_cal.is_file():
            cmd.extend(["--data", str(router_cal)])

        rc = self._run_subprocess(job, cmd)
        job.finish(rc, {"mini_encoder_path": str(out_pt.resolve()) if out_pt.is_file() else ""})

    def _job_cdnv(self, job: Job, params: dict[str, Any]) -> None:
        use_prompt_pack = bool(params.get("use_prompt_pack", True))
        explicit_prompt_pack = str(params.get("prompt_pack") or "").strip()
        if explicit_prompt_pack and Path(explicit_prompt_pack).expanduser().is_file():
            cmd_gen.extend(["--prompt-pack", str(Path(explicit_prompt_pack).expanduser())])
            job.emit({"type": "log", "line": f"[studio] Using Corpus Prompt Pack: {explicit_prompt_pack}"})
        elif use_prompt_pack and self.corpus_prompts_path.is_file():
            cmd_gen.extend(["--prompt-pack", str(self.corpus_prompts_path)])
            job.emit({"type": "log", "line": f"[studio] Using Corpus Prompt Pack: {self.corpus_prompts_path}"})

        use_mini_encoder = bool(params.get("use_mini_encoder", False))
        mini_enc_path = self.workdir / "mini_encoder.pt"
        mini_mode = use_mini_encoder and mini_enc_path.is_file()

        bacodi = str(params.get("bacodi") or self.active_bacodi_path()).strip()
        if not mini_mode and (not bacodi or not Path(bacodi).is_file()):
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
            "--out-json",
            str(out_json),
            "--device",
            device,
        ]
        if mini_mode:
            cmd.extend(["--mini-encoder", str(mini_enc_path)])
            job.emit({"type": "log", "line": f"[studio] Using Mini-Encoder (< 1s mode): {mini_enc_path}"})
        else:
            cmd.extend(["--bacodi", bacodi, "--save-latents", str(latents_npz)])
        only_branches = params.get("only_branches")
        if isinstance(only_branches, list):
            ob_clean = [str(b).strip() for b in only_branches if str(b).strip()]
            if ob_clean:
                cmd.extend(["--only-branches", ",".join(ob_clean)])
        elif isinstance(only_branches, str) and only_branches.strip():
            cmd.extend(["--only-branches", only_branches.strip()])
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
        profile = str(params.get("profile") or "toolpack_std").strip()
        lora_r = int(params.get("lora_r") or 16)
        lora_alpha = float(params.get("lora_alpha") or lora_r)
        epochs = float(params.get("epochs") or 4.0)
        lr = str(params.get("lr") or "3e-4").strip()
        device = str(params.get("device") or "cuda:0").strip()

        cmd = [
            self.python_exe,
            "-u",
            str(CODI_TRAIN_SCRIPT),
            "train-tree",
            "--base",
            base_model,
            "--bacodi",
            bacodi,
            "--tree-spec",
            str(self.workdir / "specs" / "tree_spec.json"),
            "--tools-schema",
            str(self.workdir / "specs" / "tools_schema.json"),
            "--split-dir",
            str(self.workdir / "split"),
            "--toolpacks-dir",
            str(self.workdir / "toolpacks"),
            "--routers-dir",
            str(self.workdir / "routers"),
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
        if "branches" in params and isinstance(params["branches"], list):
            branches = [str(b).strip() for b in params["branches"] if str(b).strip()]
            cmd.extend(["--branches", ",".join(branches)])
        if bool(params.get("force", False)):
            cmd.append("--force")
        router_type = str(params.get("router_type") or "mproto").strip()
        dual_anytime = bool(params.get("dual_anytime", router_type == "mproto"))
        run_dual_router_here = train_router and dual_anytime and router_type == "mproto"
        if not train_router or run_dual_router_here:
            cmd.append("--skip-router")
        if bool(params.get("boost_hard_examples", True)):
            cmd.append("--boost-hard-examples")
        else:
            cmd.append("--no-boost-hard-examples")
        cdnv_lw = float(params.get("cdnv_loss_weight") or 0.0)
        if cdnv_lw > 0.0:
            cmd.extend(["--cdnv-loss-weight", str(cdnv_lw)])
        lora_plus_ratio = float(params.get("lora_plus_ratio") or 4.0)
        cmd.extend(["--lora-plus-ratio", str(lora_plus_ratio)])
        cmd.append("--exact-w4-quant" if bool(params.get("exact_w4_quant", True)) else "--no-exact-w4-quant")
        cmd.append("--clean-intent" if bool(params.get("clean_intent", True)) else "--no-clean-intent")
        cmd.append("--readout-adapter" if bool(params.get("readout_adapter", True)) else "--no-readout-adapter")
        if router_type in ("mproto", "gbdt", "mlp"):
            cmd.extend(["--router-type", router_type])
        route_layer = int(params.get("route_layer") or 31)
        cmd.extend(["--route-layer", str(route_layer)])
        cmd.append("--fisher-lda" if bool(params.get("fisher_lda", True)) else "--no-fisher-lda")
        asvd_energy = float(params.get("asvd_energy") if params.get("asvd_energy") is not None else 0.98)
        cmd.extend(["--asvd-energy", str(asvd_energy)])
        codi_distill_w = float(params.get("codi_distill_weight") if params.get("codi_distill_weight") is not None else 0.15)
        cmd.extend(["--codi-distill-weight", str(codi_distill_w)])
        if codi_distill_w > 0.0:
            codi_distill_min = float(params.get("codi_distill_min_weight") if params.get("codi_distill_min_weight") is not None else 0.03)
            cmd.extend(["--codi-distill-min-weight", str(codi_distill_min)])
        cmd.append("--permute-state-lists" if bool(params.get("permute_state_lists", True)) else "--no-permute-state-lists")
        cmd.append("--entropy-value-focus" if bool(params.get("entropy_value_focus", False)) else "--no-entropy-value-focus")
        devices = str(params.get("devices") or "").strip()
        if devices:
            cmd.extend(["--devices", devices])

        rc = self._run_subprocess(job, cmd)
        if rc != 0 or job.cancelled:
            job.finish(130 if job.cancelled else rc)
            return

        if run_dual_router_here:
            router_cal = self.workdir / "split" / "router_cal.jsonl"
            if router_cal.is_file():
                job.emit({"type": "progress", "phase": "router", "detail": "Calibrating joint router & Dual Anytime k=0 CODIRT03"})
                cmd_joint = [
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
                rc_j = self._run_subprocess(job, cmd_joint)
                if rc_j != 0 or job.cancelled:
                    job.finish(130 if job.cancelled else rc_j)
                    return

                if ROUTER_TREE_SCRIPT.is_file():
                    cmd_rt = [
                        self.python_exe,
                        "-u",
                        str(ROUTER_TREE_SCRIPT),
                        "--bacodi",
                        bacodi,
                        "--tree-spec",
                        str(self.workdir / "specs" / "tree_spec.json"),
                        "--data",
                        str(router_cal),
                        "--out-dir",
                        str(self.workdir / "routers"),
                        "--tokenizer",
                        base_model,
                        "--router-type",
                        router_type,
                        "--route-layer",
                        str(route_layer),
                        "--fisher-lda" if bool(params.get("fisher_lda", True)) else "--no-fisher-lda",
                        "--clean-intent" if bool(params.get("clean_intent", True)) else "--no-clean-intent",
                        "--dual-anytime",
                        "--device",
                        device,
                    ]
                    rc_rt = self._run_subprocess(job, cmd_rt)
                    if rc_rt != 0 or job.cancelled:
                        job.finish(130 if job.cancelled else rc_rt)
                        return

        job.finish(0, {"toolpacks": [p.name for p in sorted((self.workdir / "toolpacks").glob("*.toolpack"))]})

    def _live_server_endpoint(self) -> tuple[str, str]:
        st = self.test_server.status()
        if not st.get("running"):
            return "", ""
        port = int(st.get("port") or 8080)
        api_key = str((st.get("config") or {}).get("api_key") or "codi-dev-key")
        return f"http://127.0.0.1:{port}", api_key

    def get_sleep_state(self) -> dict[str, Any]:
        store = SleepStore(self.workdir)
        srv_url, srv_key = self._live_server_endpoint()
        snap = store.snapshot(live_server_url=srv_url, live_api_key=srv_key)
        tree_spec = self._read_json(self.workdir / "specs" / "tree_spec.json") or {}
        branches = []
        for bname, bmeta in (tree_spec.get("branches") or {}).items():
            branches.append({
                "name": bname,
                "mode": str((bmeta or {}).get("mode") or "tool"),
                "description": str((bmeta or {}).get("description") or ""),
                "tools": list((bmeta or {}).get("tools") or []),
            })
        snap["branches"] = branches
        snap["test_server"] = self.test_server.status()
        snap["project"] = self.active_project
        return snap

    def sleep_probe(self, params: dict[str, Any]) -> dict[str, Any]:
        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt is required")
        srv_url, srv_key = self._live_server_endpoint()
        if not srv_url:
            raise ValueError("codi-server no está corriendo. Inicialo en el Paso 6 o desde el botón 'Iniciar servidor'.")
        payload = {
            "model": "codi",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(params.get("max_tokens") or 160),
            "stream": False,
            "include_epistemic": True,
            "include_telemetry": bool(params.get("include_telemetry", False)),
        }
        req = urllib.request.Request(
            f"{srv_url}/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {srv_key}",
                "X-API-Key": srv_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        text = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        return {
            "ok": True,
            "prompt": prompt,
            "output_text": text,
            "codi_metrics": data.get("codi_metrics") or {},
            "epistemic_telemetry": data.get("epistemic_telemetry") or (data.get("codi_metrics") or {}).get("epistemic_telemetry") or {},
        }

    def sleep_curate(self, params: dict[str, Any]) -> dict[str, Any]:
        store = SleepStore(self.workdir)
        raw_items = params.get("items")
        if not isinstance(raw_items, list):
            raw_items = [params]
        saved: list[dict[str, Any]] = []
        srv_url, srv_key = self._live_server_endpoint()
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            item = store.add_verified_item(
                user_prompt=str(entry.get("user_prompt") or entry.get("prompt") or ""),
                truth=str(entry.get("truth") or ""),
                target_pack=str(entry.get("target_pack") or entry.get("branch") or "prose"),
                pack_mode=str(entry.get("pack_mode") or "tool"),
                recommended_level=str(entry.get("recommended_level") or "L2"),
                episode_id=str(entry.get("episode_id") or ""),
                verdict=str(entry.get("verdict") or "wrong"),
                trust_tier=str(entry.get("trust_tier") or "tier_1"),
                verifier=str(entry.get("verifier") or "operator"),
                language=str(entry.get("language") or self.load_state().get("language") or "es_ar").split(",")[0].strip(),
                diagnosis=str(entry.get("diagnosis") or ""),
                source_regime=str(entry.get("source_regime") or ""),
            )
            saved.append(item)
            ep_id = item.get("episode_id")
            if ep_id and srv_url:
                try:
                    req = urllib.request.Request(
                        f"{srv_url}/v1/epistemic/feedback",
                        data=json.dumps({
                            "episode_id": ep_id,
                            "verdict": item["verdict"],
                            "truth": item["truth"],
                            "target_pack": item["target_pack"],
                            "trust_tier": item["trust_tier"],
                            "verifier": item["verifier"],
                        }, ensure_ascii=False).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Authorization": f"Bearer {srv_key}", "X-API-Key": srv_key},
                        method="POST",
                    )
                    urllib.request.urlopen(req, timeout=5).read()
                except Exception:
                    pass
        return {"ok": True, "saved_count": len(saved), "items": saved, "sleep_state": self.get_sleep_state()}

    def sleep_assist(self, params: dict[str, Any]) -> dict[str, Any]:
        tree_spec = self._read_json(self.workdir / "specs" / "tree_spec.json") or {}
        tools_schema = self._read_json(self.workdir / "specs" / "tools_schema.json") or []
        lang = str(params.get("language") or self.load_state().get("language") or "es_ar").split(",")[0].strip()
        return sleep_assist_episode(
            user_prompt=str(params.get("user_prompt") or params.get("prompt") or ""),
            output_text=str(params.get("output_text") or ""),
            epistemic=params.get("epistemic") if isinstance(params.get("epistemic"), dict) else {},
            tree_spec=tree_spec,
            tools_schema=tools_schema,
            operator_note=str(params.get("operator_note") or ""),
            language=lang,
            api_base=str(params.get("api_base") or "").strip(),
            api_key=str(params.get("api_key") or "").strip(),
            model=str(params.get("model") or "").strip(),
            extra_body=params.get("teacher_extra_body") if isinstance(params.get("teacher_extra_body"), dict) else None,
        )

    def _job_epistemic_cal(self, job: Job, params: dict[str, Any]) -> None:
        bacodi = str(params.get("bacodi") or self.active_bacodi_path()).strip()
        if not bacodi or not Path(bacodi).is_file():
            job.emit({"type": "log", "line": "[studio] No valid .bacodi base model found."})
            job.finish(1, {"error": "No valid .bacodi base model found"})
            return
        base_model = str(params.get("base_model") or self.load_state().get("base_model") or "Qwen/Qwen3.5-4B").strip()
        dev_raw = str(params.get("device") or params.get("device_index") or "0").strip()
        dev_idx = dev_raw.split(":")[-1] if ":" in dev_raw else dev_raw
        cmd = [
            self.python_exe, "-u", str(SLEEP_SCRIPT), "calibrate",
            "--project-dir", str(self.workdir),
            "--base", base_model,
            "--bacodi", bacodi,
            "--device-index", str(int(dev_idx) if dev_idx.isdigit() else 0),
            "--max-per-class", str(int(params.get("max_per_class") or 150)),
            "--conformal-alpha", str(float(params.get("conformal_alpha") or 0.05)),
            "--abtt-k", str(int(params.get("abtt_k") if params.get("abtt_k") is not None else 2)),
        ]
        rc = self._run_subprocess(job, cmd)
        if rc == 0:
            srv_url, srv_key = self._live_server_endpoint()
            if srv_url:
                try:
                    req = urllib.request.Request(
                        f"{srv_url}/v1/router/reload",
                        data=json.dumps({"epistemic_cal": str((self.workdir / "routers" / "epistemic_cal.npz").resolve())}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Authorization": f"Bearer {srv_key}", "X-API-Key": srv_key},
                        method="POST",
                    )
                    urllib.request.urlopen(req, timeout=10).read()
                    job.emit({"type": "log", "line": "[studio] Hot-reloaded epistemic_cal.npz on running codi-server."})
                except Exception as exc:
                    job.emit({"type": "log", "line": f"[studio] Warning: hot-reload epistemic_cal failed: {exc}"})
        job.finish(rc, {"epistemic_calibration": self.get_sleep_state().get("epistemic_calibration")})

    def _job_epistemic_autotune(self, job: Job, params: dict[str, Any]) -> None:
        bacodi = str(params.get("bacodi") or self.active_bacodi_path()).strip()
        if not bacodi or not Path(bacodi).is_file():
            job.emit({"type": "log", "line": "[studio] No valid .bacodi base model found."})
            job.finish(1, {"error": "No valid .bacodi base model found"})
            return
        base_model = str(params.get("base_model") or self.load_state().get("base_model") or "Qwen/Qwen3.5-4B").strip()
        dev_raw = str(params.get("device") or params.get("device_index") or "0").strip()
        dev_idx = dev_raw.split(":")[-1] if ":" in dev_raw else dev_raw
        cmd = [
            self.python_exe, "-u", str(SLEEP_SCRIPT), "autotune",
            "--project-dir", str(self.workdir),
            "--base", base_model,
            "--bacodi", bacodi,
            "--device-index", str(int(dev_idx) if dev_idx.isdigit() else 0),
            "--eta", str(float(params.get("eta") or 0.25)),
            "--alpha-fwer", str(float(params.get("alpha_fwer") or 0.05)),
            "--conformal-alpha", str(float(params.get("conformal_alpha") or 0.05)),
            "--abtt-k", str(int(params.get("abtt_k") if params.get("abtt_k") is not None else 2)),
        ]
        rc = self._run_subprocess(job, cmd)
        if rc == 0:
            srv_url, srv_key = self._live_server_endpoint()
            if srv_url:
                try:
                    req = urllib.request.Request(
                        f"{srv_url}/v1/router/reload",
                        data=json.dumps({"epistemic_cal": str((self.workdir / "routers" / "epistemic_cal.npz").resolve())}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Authorization": f"Bearer {srv_key}", "X-API-Key": srv_key},
                        method="POST",
                    )
                    urllib.request.urlopen(req, timeout=10).read()
                    job.emit({"type": "log", "line": "[studio] Hot-reloaded auto-tuned epistemic_cal.npz on running codi-server."})
                except Exception as exc:
                    job.emit({"type": "log", "line": f"[studio] Warning: hot-reload epistemic_cal failed: {exc}"})
        job.finish(rc, {"epistemic_calibration": self.get_sleep_state().get("epistemic_calibration")})

    def _job_sleep_cycle(self, job: Job, params: dict[str, Any]) -> None:
        bacodi = str(params.get("bacodi") or self.active_bacodi_path()).strip()
        if not bacodi or not Path(bacodi).is_file():
            job.emit({"type": "log", "line": "[studio] No valid .bacodi base model found."})
            job.finish(1, {"error": "No valid .bacodi base model found"})
            return
        base_model = str(params.get("base_model") or self.load_state().get("base_model") or "Qwen/Qwen3.5-4B").strip()
        level = str(params.get("level") or "L2").strip().upper()
        branch = str(params.get("branch") or "").strip()
        device = str(params.get("device") or "cuda:0").strip()
        srv_url, srv_key = self._live_server_endpoint()
        cmd = [
            self.python_exe, "-u", str(SLEEP_SCRIPT), "sleep",
            "--project-dir", str(self.workdir),
            "--base", base_model,
            "--bacodi", bacodi,
            "--level", level,
            "--eta", str(float(params.get("eta") or 0.20)),
            "--alpha-fwer", str(float(params.get("alpha_fwer") or 0.05)),
            "--epochs", str(float(params.get("epochs") or 3.0)),
            "--lr", str(float(params.get("lr") or 2e-4)),
            "--device", device,
        ]
        if branch:
            cmd.extend(["--branch", branch])
        if params.get("new_branch_description"):
            cmd.extend(["--new-branch-description", str(params["new_branch_description"])])
        if params.get("new_branch_mode"):
            cmd.extend(["--new-branch-mode", str(params["new_branch_mode"])])
        if bool(params.get("strict_mcnemar", False)):
            cmd.append("--strict-mcnemar")
        if not bool(params.get("auto_hotswap", True)):
            cmd.append("--no-hotswap")
        if srv_url:
            cmd.extend(["--live-server-url", srv_url, "--live-api-key", srv_key])
        rc = self._run_subprocess(job, cmd, redact_flags={"--live-api-key"})
        hist = SleepStore(self.workdir).load_history()
        job.finish(rc, {"latest_cycle": hist[0] if hist else None})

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

    def _beats_dirs(self) -> tuple[Path, Path]:
        proj_dir = self.workdir / "beats"
        global_dir = REPO_ROOT / "reports" / "beats"
        return proj_dir, global_dir

    def get_beats_state(self) -> dict[str, Any]:
        proj_dir, global_dir = self._beats_dirs()
        scope = "project"
        use_dir = proj_dir
        if not (proj_dir / "beats_summary.json").is_file() and (global_dir / "beats_summary.json").is_file():
            scope = "workspace_global"
            use_dir = global_dir
        summary = self._read_json(use_dir / "beats_summary.json")
        diff = self._read_json(use_dir / "beats_diff.json")
        has_dash = (use_dir / "beats_dashboard.html").is_file()
        has_cal = (use_dir / "epistemic_cal_beats_v4.npz").is_file()
        return {
            "scope": scope,
            "dir": str(use_dir),
            "has_summary": summary is not None,
            "has_dashboard": has_dash,
            "has_v4_cal": has_cal,
            "dashboard_url": "/api/beats/dashboard" if has_dash else "",
            "summary": summary,
            "diff": diff,
            "project": self.active_project,
        }

    def apply_beats_calibration(self) -> dict[str, Any]:
        proj_dir, global_dir = self._beats_dirs()
        src = proj_dir / "epistemic_cal_beats_v4.npz"
        if not src.is_file():
            src = global_dir / "epistemic_cal_beats_v4.npz"
        if not src.is_file():
            raise FileNotFoundError("No epistemic_cal_beats_v4.npz found. Run BEATS first.")
        routers_dir = self.workdir / "routers"
        routers_dir.mkdir(parents=True, exist_ok=True)
        dst = routers_dir / "epistemic_cal.npz"
        backup = routers_dir / "epistemic_cal.prev.npz"
        if dst.is_file():
            shutil.copy2(dst, backup)
        shutil.copy2(src, dst)
        reloaded = False
        srv_url, srv_key = self._live_server_endpoint()
        if srv_url:
            try:
                req = urllib.request.Request(
                    f"{srv_url}/v1/router/reload",
                    data=json.dumps({"epistemic_cal": str(dst.resolve())}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {srv_key}", "X-API-Key": srv_key},
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=10).read()
                reloaded = True
            except Exception:
                reloaded = False
        return {
            "ok": True,
            "source": str(src),
            "target": str(dst),
            "backup": str(backup) if backup.is_file() else "",
            "server_reloaded": reloaded,
        }

    def _job_beats(self, job: Job, params: dict[str, Any]) -> None:
        backend = str(params.get("backend") or "cpu").strip().lower()
        profile = str(params.get("profile") or "quick").strip().lower()
        threads = max(1, int(params.get("threads") or 16))
        live_early_stop = bool(params.get("live_early_stop", False))
        out_dir = self.workdir / "beats"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Preserve previous summary for automatic regression diffing
        prev_summary = out_dir / "beats_summary.prev.json"
        cur_summary = out_dir / "beats_summary.json"
        if cur_summary.is_file():
            shutil.copy2(cur_summary, prev_summary)

        cmd = [
            self.python_exe,
            "-u",
            "-m",
            "tools.beats",
            "run",
            "--profile",
            profile,
            "--backend",
            backend,
            "--threads",
            str(threads),
            "--benchmark",
            str(params.get("benchmark") or BEATS_BENCHMARK),
            "--out-dir",
            str(out_dir),
        ]

        if backend == "http":
            srv_url, srv_key = self._live_server_endpoint()
            http_url = str(params.get("http_url") or srv_url).strip()
            api_key = str(params.get("api_key") or srv_key or "codi-dev-key").strip()
            if not http_url:
                job.emit({"type": "log", "line": "[studio] BEATS HTTP mode requires a running codi-server."})
                job.finish(1, {"error": "No running codi-server for BEATS HTTP mode"})
                return
            cmd.extend(["--http-url", http_url, "--api-key", api_key])
        else:
            bacodi = str(params.get("bacodi") or self.active_bacodi_path()).strip()
            if not bacodi or not Path(bacodi).is_file():
                job.emit({"type": "log", "line": "[studio] No valid .bacodi base model found. Complete Step 1 first."})
                job.finish(1, {"error": "No valid .bacodi base model found"})
                return
            tok_dir = self.workdir / "base" / "base_merged"
            if not tok_dir.is_dir():
                tok_dir = Path(bacodi).parent / "base_merged"
            tokenizer_arg = str(tok_dir) if tok_dir.is_dir() else str(params.get("base_model") or self.load_state().get("base_model") or "Qwen/Qwen3.5-4B")
            cmd.extend(["--model", bacodi, "--tokenizer", tokenizer_arg])
            if (self.workdir / "toolpacks").is_dir():
                cmd.extend(["--toolpacks-dir", str(self.workdir / "toolpacks")])
            if (self.workdir / "routers").is_dir():
                cmd.extend(["--router", str(self.workdir / "routers")])
            cal_p = self.workdir / "routers" / "epistemic_cal.npz"
            if cal_p.is_file():
                cmd.extend(["--epistemic-cal", str(cal_p)])

        if live_early_stop:
            cmd.append("--live-early-stop")

        compare_base = str(params.get("compare") or (str(prev_summary) if prev_summary.is_file() else "")).strip()
        if compare_base and Path(compare_base).is_file():
            cmd.extend(["--compare", compare_base])

        env_extra = {"CUDA_VISIBLE_DEVICES": ""} if backend in ("cpu", "http") else None
        rc = self._run_subprocess(job, cmd, env_extra=env_extra, redact_flags={"--api-key"})
        summary = self._read_json(cur_summary) or {}
        diff = self._read_json(out_dir / "beats_diff.json")
        job.finish(rc, {"beats_summary": summary, "beats_diff": diff})

    def _resolve_next_version(self, requested: str, repo_id: str, token: str = "") -> str:
        return _resolve_next_version_shared(requested, self.workdir / "release", repo_id=repo_id, token=token)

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

            if path == "/api/corpus/capacity-audit":
                self._send_json({"capacity_audit": app.compute_capacity_audit()})
                return

            if path == "/api/corpus-prompts":
                self._send_json(app.get_corpus_prompts())
                return

            if path == "/api/sleep/state":
                self._send_json(app.get_sleep_state())
                return

            if path == "/api/beats/state":
                self._send_json(app.get_beats_state())
                return

            if path == "/api/beats/dashboard":
                proj_dir, global_dir = app._beats_dirs()
                dash = proj_dir / "beats_dashboard.html"
                if not dash.is_file():
                    dash = global_dir / "beats_dashboard.html"
                if not dash.is_file():
                    self._send_text("BEATS dashboard not generated yet. Run BEATS from Step 6 first.", status=404)
                    return
                body = dash.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path.startswith("/api/beats/asset/"):
                fname = Path(path.split("/api/beats/asset/", 1)[1]).name
                if not fname or not fname.endswith((".svg", ".json")):
                    self._send_json({"error": "Invalid BEATS asset"}, status=400)
                    return
                proj_dir, global_dir = app._beats_dirs()
                cand = proj_dir / fname
                if not cand.is_file():
                    cand = global_dir / fname
                if not cand.is_file():
                    self._send_json({"error": "Asset not found"}, status=404)
                    return
                ctype = "image/svg+xml; charset=utf-8" if fname.endswith(".svg") else "application/json; charset=utf-8"
                body = cand.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/tools/sample-prompts":
                from codi_runtime.state_filter import split_state_and_intent

                _u_turn_re = re.compile(r"<\|im_start\|>user\s*\n([\s\S]*?)<\|im_end\|>")
                _chatml_re = re.compile(r"<\|im_start\|>(?:system|user|assistant)\s*\n?|<\|im_end\|>")

                def _clean_u(raw_u: str) -> str:
                    s = str(raw_u or "").strip()
                    if "<|im_start|>" in s or "<|im_end|>" in s:
                        mu = _u_turn_re.search(s)
                        if mu:
                            s = mu.group(1).strip()
                        else:
                            s = re.sub(r"^[\s\S]*?<\|im_start\|>user\s*\n?", "", s)
                            s = re.sub(r"<\|im_end\|>[\s\S]*$", "", s)
                            s = re.sub(r"<\|im_start\|>assistant[\s\S]*$", "", s)
                        s = _chatml_re.sub("", s).strip()
                    st_p, _, clean_i = split_state_and_intent(s)
                    if st_p and clean_i:
                        s = clean_i.strip()
                    return s

                by_tool: dict[str, list[str]] = {}
                fallback_clar: dict[str, list[str]] = {}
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
                            u_txt = ""
                            a_txt = ""
                            msgs = row.get("messages") or []
                            if isinstance(msgs, list) and msgs:
                                for m in msgs:
                                    if m.get("role") == "user" and not u_txt:
                                        u_txt = str(m.get("content") or "").strip()
                                    elif m.get("role") == "assistant" and not a_txt:
                                        a_txt = str(m.get("content") or "").strip()
                            elif isinstance(row.get("text"), str) and row["text"]:
                                u_txt = row["text"]
                                a_txt = row["text"]
                            else:
                                u_txt = str(row.get("prompt") or row.get("input") or "").strip()
                                a_txt = str(row.get("completion") or row.get("response") or "").strip()
                            u_txt = _clean_u(u_txt)
                            if not u_txt:
                                continue
                            fn_m = re.search(r"<function=([^>\s]+)>", a_txt)
                            called = str(row.get("called_function") or (fn_m.group(1) if fn_m else "") or "").strip()
                            declared_tool = str(row.get("tool") or "").strip()
                            if called == "ask_clarification":
                                key = "ask_clarification"
                                lst = by_tool.setdefault(key, [])
                                if u_txt not in lst and len(lst) < 6:
                                    lst.append(u_txt)
                                if declared_tool and declared_tool != "ask_clarification":
                                    fl = fallback_clar.setdefault(declared_tool, [])
                                    if u_txt not in fl and len(fl) < 6:
                                        fl.append(u_txt)
                                continue
                            key = called or declared_tool or ("__prose__" if str(row.get("kind") or "") == "prose" or str(row.get("branch") or "") == "prose" else "__prose__")
                            lst = by_tool.setdefault(key, [])
                            if u_txt not in lst and len(lst) < 6:
                                lst.append(u_txt)
                    except Exception:
                        pass
                for tk, fl in fallback_clar.items():
                    if tk not in by_tool:
                        by_tool[tk] = fl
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
                    ev = app._read_json(app.workdir / "eval_report.json")
                    if not ev:
                        self._send_json({"error": "No hay eval_report.json todavía. Corré la evaluación primero."}, 400)
                        return
                    st_app = app.load_state()
                    res = diagnose_eval_report(
                        ev,
                        cdnv_report=app._read_json(app.workdir / "cdnv_report.json") or {},
                        split_summary=app._read_json(app.workdir / "split" / "split_summary.json") or {},
                        tree_spec=app._read_json(app.workdir / "specs" / "tree_spec.json") or {},
                        base_model=str(st_app.get("base_model") or "Qwen/Qwen3.5-4B"),
                        current_params=body.get("current_params") or {},
                        language=str(body.get("language") or "es").strip(),
                        api_base=str(body.get("api_base") or "").strip().rstrip("/"),
                        model=str(body.get("model") or "").strip(),
                        api_key=str(body.get("api_key") or "").strip(),
                    )
                    self._send_json(res)
                    return

                if path == "/api/corpus-prompts/assist":
                    body = self._read_json_body()
                    res = app.assist_corpus_prompts(body)
                    self._send_json(res)
                    return

                if path == "/api/corpus-prompts/save":
                    body = self._read_json_body()
                    pack_obj = body.get("prompt_pack") if isinstance(body.get("prompt_pack"), dict) else body
                    res = app.save_corpus_prompts(pack_obj)
                    self._send_json(res)
                    return

                if path == "/api/sleep/probe":
                    body = self._read_json_body()
                    res = app.sleep_probe(body)
                    self._send_json(res)
                    return

                if path == "/api/sleep/curate":
                    body = self._read_json_body()
                    res = app.sleep_curate(body)
                    self._send_json(res)
                    return

                if path == "/api/sleep/assist":
                    body = self._read_json_body()
                    res = app.sleep_assist(body)
                    self._send_json(res)
                    return

                if path == "/api/sleep/buffer/delete":
                    body = self._read_json_body()
                    ok = SleepStore(app.workdir).remove_buffer_item(str(body.get("id") or ""))
                    self._send_json({"ok": ok, "sleep_state": app.get_sleep_state()})
                    return

                if path == "/api/beats/apply-calibration":
                    res = app.apply_beats_calibration()
                    self._send_json(res)
                    return

                if path == "/api/tools/assist-tree":
                    body = self._read_json_body()
                    res = design_tree_from_prompt(
                        str(body.get("prompt") or ""),
                        language=str(body.get("language") or "es").strip(),
                        api_base=str(body.get("api_base") or "").strip().rstrip("/"),
                        model=str(body.get("model") or "").strip(),
                        api_key=str(body.get("api_key") or "").strip(),
                    )
                    specs_dir = app.workdir / "specs"
                    specs_dir.mkdir(parents=True, exist_ok=True)
                    (specs_dir / "tree_spec.json").write_text(json.dumps(res["tree_spec"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    (specs_dir / "tools_schema.json").write_text(json.dumps(res["tools_schema"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    self._send_json(res)
                    return

                if path == "/api/cdnv/suggest-fix":
                    body = self._read_json_body()
                    ba = str(body.get("branch_a") or "").strip()
                    bb = str(body.get("branch_b") or "").strip()
                    cdnv_rep = app._read_json(app.workdir / "cdnv_report.json") or {}
                    matched_pair: dict[str, Any] | None = None
                    for p in (cdnv_rep.get("worst_pairs") or []):
                        if (p.get("class_a") == ba and p.get("class_b") == bb) or (p.get("class_a") == bb and p.get("class_b") == ba):
                            matched_pair = p
                            break
                    res = suggest_cdnv_fix(
                        ba,
                        bb,
                        float(body.get("cdnv") or 0.0),
                        app._read_json(app.workdir / "specs" / "tree_spec.json") or {},
                        app._read_json(app.workdir / "specs" / "tools_schema.json") or [],
                        force_action=str(body.get("force_action") or "").strip(),
                        pair_metrics=matched_pair,
                        cdnv_summary=cdnv_rep.get("summary") or {},
                        api_base=str(body.get("api_base") or "").strip().rstrip("/"),
                        model=str(body.get("model") or "").strip(),
                        api_key=str(body.get("api_key") or "").strip(),
                    )
                    self._send_json(res)
                    return

                if path == "/api/cdnv/apply-fix":
                    body = self._read_json_body()
                    res = apply_cdnv_fix(
                        str(body.get("action") or "").strip(),
                        str(body.get("branch_a") or "").strip(),
                        str(body.get("branch_b") or "").strip(),
                        app.workdir / "specs" / "tree_spec.json",
                        app.workdir / "specs" / "tools_schema.json",
                        parent_name=str(body.get("parent_name") or "").strip(),
                        rewritten_descriptions=body.get("rewritten_descriptions") or {},
                    )
                    self._send_json(res)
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
                    resplit_ok = resplit_project_if_raw_exists(app.workdir) is not None
                    self._send_json(
                        {
                            "ok": True,
                            "tool_count": len(tools_schema),
                            "branch_count": len((tree_spec.get("branches") or {})),
                            "resplit": resplit_ok,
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

                if path == "/api/mini-encoder/train":
                    body = self._read_json_body()
                    job = app.start_job("mini_encoder", body)
                    self._send_json({"ok": True, "job_id": job.id, "job": job.to_dict()}, 202)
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
                        "epistemic_cal": str(body.get("epistemic_cal") or (app.workdir / "routers" / "epistemic_cal.npz")),
                        "episodes_jsonl": str(body.get("episodes_jsonl") or (app.workdir / "sleep" / "episodes.jsonl")),
                        "device": int(body.get("device") or 0),
                        "no_prose": bool(body.get("no_prose", False)),
                        "filter_state": bool(body.get("filter_state", False)),
                        "banach_tau": float(body.get("banach_tau") if body.get("banach_tau") is not None else 0.70),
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
