#!/usr/bin/env python3
"""codi-server — OpenAI-compatible HTTP server with API key auth, SSE streaming,
Continuous Batching, Prometheus /metrics (vLLM-style) and built-in web console.

Zero external Python dependencies beyond the standard library (+ codi_runtime).
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import signal
import sys
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Ensure repo/python is on sys.path when executed directly
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from codi_runtime import (  # noqa: E402
    CodiHubClient,
    CodiRuntime,
    ContinuousBatchScheduler,
    EpistemicTelemetry,
    ExperienceStore,
    PrometheusMetrics,
    check_manifest_compatibility,
    inspect_bacodi,
    parse_feedback_tags,
)
from codi_runtime.state_filter import (  # noqa: E402
    filter_state_for_branch,
    rebuild_user_turn,
    split_state_and_intent,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

_USER_TURN_RE = re.compile(r"<\|im_start\|>user\s*\n([\s\S]*?)<\|im_end\|>")
_ASSISTANT_TURN_RE = re.compile(r"<\|im_start\|>assistant\s*\n([\s\S]*?)<\|im_end\|>")
_CHATML_ANY_RE = re.compile(r"<\|im_start\|>(?:system|user|assistant)\s*\n?|<\|im_end\|>")
_FUNC_TAG_RE = re.compile(r"<function=([^>\s]+)>")
_TOOL_CALL_RE = re.compile(r"<tool_call>([\s\S]*?)</tool_call>")
_JSON_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')


def _strip_chatml_user(raw: str) -> str:
    """Extract clean human user text from a raw prompt string that may contain ChatML control tags."""
    s = str(raw or "").strip()
    if not s:
        return ""
    if "<|im_start|>" in s or "<|im_end|>" in s:
        m_u = _USER_TURN_RE.search(s)
        if m_u:
            s = m_u.group(1).strip()
        else:
            s = re.sub(r"^[\s\S]*?<\|im_start\|>user\s*\n?", "", s)
            s = re.sub(r"<\|im_end\|>[\s\S]*$", "", s)
            s = re.sub(r"<\|im_start\|>assistant[\s\S]*$", "", s)
        s = _CHATML_ANY_RE.sub("", s).strip()
    return s


def _extract_tool_call_info(text: str) -> tuple[bool, str | None]:
    """Return (has_tool_call, tool_name) from an assistant response string."""
    raw = str(text or "")
    m_tc = _TOOL_CALL_RE.search(raw)
    if not m_tc:
        m_fn_only = _FUNC_TAG_RE.search(raw)
        if m_fn_only:
            return True, m_fn_only.group(1).strip()
        return False, None
    inner = m_tc.group(1)
    m_fn = _FUNC_TAG_RE.search(inner)
    if m_fn:
        return True, m_fn.group(1).strip()
    m_jn = _JSON_NAME_RE.search(inner)
    if m_jn:
        return True, m_jn.group(1).strip()
    return True, None


def _normalize_sample_entry(item: Any, *, default_source: str) -> dict[str, Any] | None:
    if isinstance(item, str):
        p = _strip_chatml_user(item)
        if not p:
            return None
        st_parsed, _, clean_intent = split_state_and_intent(p)
        if st_parsed and clean_intent:
            return {"prompt": clean_intent.strip(), "expected_tool": "", "state": st_parsed, "source": default_source}
        return {"prompt": p, "expected_tool": "", "state": None, "source": default_source}
    if isinstance(item, dict):
        p = _strip_chatml_user(str(item.get("prompt") or item.get("text") or item.get("input") or ""))
        if not p:
            return None
        et = str(item.get("expected_tool") or item.get("tool") or item.get("function") or "").strip()
        st = item.get("state")
        if not isinstance(st, dict):
            st = None
        st_parsed, _, clean_intent = split_state_and_intent(p)
        if st_parsed and clean_intent:
            if st is None:
                st = st_parsed
            p = clean_intent.strip()
        src = str(item.get("source") or default_source).strip() or default_source
        return {"prompt": p, "expected_tool": et, "state": st, "source": src}
    return None


def _peek_sidecar_pack_mode(
    path: Path,
    branch_name: str,
    samples_dir: Path | None = None,
) -> str:
    safe_branch = branch_name.replace("/", "_").strip()
    candidates: list[Path] = []
    if path.parent.exists():
        candidates.append(path.with_suffix(".samples.json"))
        if safe_branch:
            candidates.append(path.parent / f"{safe_branch}.samples.json")
    if samples_dir and samples_dir.is_dir():
        candidates.append(samples_dir / f"{path.stem}.samples.json")
        if safe_branch:
            candidates.append(samples_dir / f"{safe_branch}.samples.json")

    seen_paths: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen_paths:
            continue
        seen_paths.add(key)
        if not cand.is_file():
            continue
        try:
            raw = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(raw, dict):
            pm = str(raw.get("pack_mode") or "").strip().lower()
            if pm in ("knowledge", "tool"):
                return pm
    return ""


def _extract_from_sidecar_json(
    path: Path,
    branch_name: str,
    samples_dir: Path | None = None,
    max_items: int = 6,
) -> list[dict[str, Any]]:
    safe_branch = branch_name.replace("/", "_").strip()
    candidates: list[Path] = []
    if path.parent.exists():
        candidates.append(path.with_suffix(".samples.json"))
        if safe_branch:
            candidates.append(path.parent / f"{safe_branch}.samples.json")
    if samples_dir and samples_dir.is_dir():
        candidates.append(samples_dir / f"{path.stem}.samples.json")
        if safe_branch:
            candidates.append(samples_dir / f"{safe_branch}.samples.json")

    seen_paths: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen_paths:
            continue
        seen_paths.add(key)
        if not cand.is_file():
            continue
        try:
            raw = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
        entries = raw
        if isinstance(raw, dict):
            entries = raw.get("samples") or raw.get("prompts") or raw.get("items") or []
        if not isinstance(entries, list):
            continue
        out: list[dict[str, Any]] = []
        seen_prompts: set[str] = set()
        for item in entries:
            norm = _normalize_sample_entry(item, default_source="sidecar")
            if norm and norm["prompt"] not in seen_prompts:
                seen_prompts.add(norm["prompt"])
                out.append(norm)
                if len(out) >= max_items:
                    break
        if out:
            return out
    return []


def _parse_jsonl_row(row: dict[str, Any]) -> tuple[str, str, dict[str, Any] | None, str]:
    """Extract (user_prompt, expected_tool, state_dict, row_branch) from a JSONL dict."""
    row_branch = str(
        row.get("branch") or row.get("branch_name") or row.get("domain") or row.get("category") or ""
    ).strip()
    called_fn = str(row.get("called_function") or "").strip()
    expected_tool = str(row.get("expected_tool") or row.get("tool") or row.get("function") or "").strip()
    state_obj = row.get("state") if isinstance(row.get("state"), dict) else None
    user_raw = ""
    assistant_raw = ""

    if isinstance(row.get("text"), str) and row["text"]:
        txt = row["text"]
        m_u = _USER_TURN_RE.search(txt)
        if m_u:
            user_raw = m_u.group(1).strip()
        m_a = _ASSISTANT_TURN_RE.search(txt)
        if m_a:
            assistant_raw = m_a.group(1).strip()
    elif isinstance(row.get("messages"), list):
        for msg in row["messages"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip().lower()
            content = str(msg.get("content") or "").strip()
            if role == "user" and not user_raw:
                user_raw = content
            elif role == "assistant" and not assistant_raw:
                assistant_raw = content
    else:
        user_raw = str(row.get("prompt") or row.get("input") or row.get("query") or "").strip()
        assistant_raw = str(row.get("completion") or row.get("response") or row.get("output") or "").strip()

    user_raw = _strip_chatml_user(user_raw)

    if called_fn == "ask_clarification":
        expected_tool = "ask_clarification"
    elif not expected_tool and assistant_raw:
        _, fn_name = _extract_tool_call_info(assistant_raw)
        if fn_name:
            expected_tool = fn_name
    elif assistant_raw and expected_tool:
        _, fn_name = _extract_tool_call_info(assistant_raw)
        if fn_name == "ask_clarification":
            expected_tool = "ask_clarification"

    if user_raw:
        st_parsed, _, clean_intent = split_state_and_intent(user_raw)
        if st_parsed and clean_intent:
            if state_obj is None:
                state_obj = st_parsed
            user_raw = clean_intent.strip()

    return user_raw, expected_tool, state_obj, row_branch


def _extract_from_split_jsonl(
    path: Path,
    branch_name: str,
    tools: list[str],
    samples_dir: Path | None = None,
    max_items: int = 6,
) -> list[dict[str, Any]]:
    safe_branch = branch_name.replace("/", "_").strip()
    leaf_branch = branch_name.split("/")[-1].strip()
    tool_set = {t.strip() for t in tools if t and t.strip()}
    branch_names = {b for b in (branch_name.strip(), safe_branch, leaf_branch, path.stem) if b}

    # (candidate_path, is_shared_eval)
    candidates: list[tuple[Path, bool]] = []
    search_roots: list[Path] = []
    if samples_dir and samples_dir.is_dir():
        search_roots.append(samples_dir)
        if (samples_dir / "split").is_dir():
            search_roots.append(samples_dir / "split")
    if path.parent.exists():
        for d in (path.parent / "split", path.parent.parent / "split", path.parent):
            if d.is_dir():
                search_roots.append(d)

    for root in search_roots:
        for bname in (branch_name, safe_branch, leaf_branch, path.stem):
            if bname:
                candidates.append((root / f"{bname}.jsonl", False))
        candidates.append((root / "eval_v2.jsonl", True))
        candidates.append((root / "eval.jsonl", True))

    seen_paths: set[str] = set()
    for cand, is_shared in candidates:
        key = str(cand.resolve()) if cand.exists() else str(cand)
        if key in seen_paths:
            continue
        seen_paths.add(key)
        if not cand.is_file():
            continue

        by_tool: dict[str, dict[str, Any]] = {}
        extras: list[dict[str, Any]] = []
        clarifications: list[dict[str, Any]] = []
        seen_prompts: set[str] = set()
        target_real_tools = {t for t in tool_set if t != "ask_clarification"}
        try:
            with cand.open("r", encoding="utf-8", errors="replace") as fh:
                for idx, line in enumerate(fh):
                    if idx >= 4000:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(row, dict):
                        continue
                    prompt, exp_tool, st_obj, row_branch = _parse_jsonl_row(row)
                    if not prompt or prompt in seen_prompts:
                        continue
                    if is_shared:
                        branch_match = bool(row_branch and row_branch in branch_names)
                        tool_match = bool(exp_tool and tool_set and exp_tool in tool_set)
                        if not (branch_match or tool_match):
                            continue
                    seen_prompts.add(prompt)
                    entry = {
                        "prompt": prompt,
                        "expected_tool": exp_tool,
                        "state": st_obj,
                        "source": f"jsonl:{cand.name}",
                    }
                    if exp_tool == "ask_clarification":
                        if len(clarifications) < max_items:
                            clarifications.append(entry)
                        continue
                    cat_key = exp_tool or f"__cat_{len(by_tool)}"
                    if cat_key not in by_tool:
                        by_tool[cat_key] = entry
                    else:
                        if len(extras) < max_items:
                            extras.append(entry)
                    if target_real_tools and target_real_tools.issubset(by_tool.keys()) and len(by_tool) >= min(max_items, len(target_real_tools)):
                        break
                    if not target_real_tools and len(by_tool) >= max_items:
                        break
        except Exception:
            continue

        picked = list(by_tool.values())[:max_items]
        if len(picked) < max_items and extras:
            picked.extend(extras[: max_items - len(picked)])
        if len(picked) < max_items and clarifications:
            picked.extend(clarifications[: max_items - len(picked)])
        if picked:
            return picked
    return []


def _synthesize_sample_prompts(
    branch_name: str,
    tools: list[str],
    description: str,
    max_items: int = 6,
) -> list[dict[str, Any]]:
    clean_branch = (branch_name or "layer").strip()
    human_branch = clean_branch.replace("/", " ").replace("_", " ").replace("-", " ").strip() or "layer"
    real_tools = [t.strip() for t in (tools or []) if t and t.strip()]
    primary_tools = [t for t in real_tools if t != "ask_clarification"] or real_tools

    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(prompt: str, expected_tool: str = "") -> None:
        p = prompt.strip()
        if p and p not in seen and len(out) < max_items:
            seen.add(p)
            out.append({"prompt": p, "expected_tool": expected_tool, "state": None, "source": "synthetic"})

    for tool_name in primary_tools[:max_items]:
        human_tool = tool_name.replace("_", " ").replace("-", " ").strip()
        _add(f"Please run {human_tool} in {human_branch}.", expected_tool=tool_name)

    if len(out) < 3:
        if description and description.strip():
            desc_short = " ".join(description.strip().split())[:110]
            _add(f"Help me with {human_branch}: {desc_short}", expected_tool=primary_tools[0] if primary_tools else "")
        _add(f"Check current {human_branch} status and list available actions.", expected_tool=primary_tools[0] if primary_tools else "")
        _add(f"Perform a standard {human_branch} operation now.", expected_tool=primary_tools[0] if primary_tools else "")
        _add(f"Show details for {human_branch}.", expected_tool="")

    return out[:max_items]


def _extract_sample_prompts(
    path: Path,
    branch_name: str,
    tools: list[str],
    description: str,
    samples_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Discover up to 6 typical prompts for a layer (sidecar JSON -> split JSONL -> synthetic)."""
    prompts = _extract_from_sidecar_json(path, branch_name, samples_dir=samples_dir)
    if prompts:
        return prompts
    prompts = _extract_from_split_jsonl(path, branch_name, tools, samples_dir=samples_dir)
    if prompts:
        return prompts
    return _synthesize_sample_prompts(branch_name, tools, description)


class CodiHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        runtime: CodiRuntime,
        scheduler: ContinuousBatchScheduler,
        metrics: PrometheusMetrics,
        api_key: str | None,
    ):
        self.runtime = runtime
        self.scheduler = scheduler
        self.metrics = metrics
        self.api_key = api_key  # None => auth disabled
        self.created_ts = int(time.time())
        self.toolpacks_dir: Path | None = None
        self.samples_dir: Path | None = None
        self.known_toolpacks: dict[str, dict[str, Any]] = {}  # abs_path -> {name, path, file_bytes, ...}
        self.hub_client = CodiHubClient()
        self._engine_compat_cache: dict[str, Any] | None = None
        self._compare_lock = threading.Lock()
        self.epistemic_tag: bool = False
        self.router_path: Path | None = None
        self.k0_router_path: Path | None = None
        self.epistemic_cal_path: Path | None = None
        super().__init__(server_address, CodiRequestHandler)

    def get_engine_compat_info(self) -> dict[str, Any]:
        """Build compatibility dict for validating codi-manifest.json against the loaded engine."""
        if self._engine_compat_cache is not None:
            return dict(self._engine_compat_cache)
        hw = self.runtime.hardware_info()
        info: dict[str, Any] = {
            "hidden_size": int(hw.get("hidden_size") or 0),
            "num_layers": int(hw.get("num_layers") or 0),
        }
        model_path = getattr(self.runtime, "model_path", None)
        if not hw.get("mock") and model_path and Path(model_path).is_file():
            try:
                binfo = inspect_bacodi(model_path, verify_sha256=False)
                info.update(
                    {
                        "arch": binfo.get("arch"),
                        "is_rotated": binfo.get("is_rotated"),
                        "sign_seed": binfo.get("sign_seed"),
                        "base_fingerprint_sha256": binfo.get("base_fingerprint_sha256"),
                    }
                )
            except Exception:
                pass
        self._engine_compat_cache = info
        return dict(info)

    @staticmethod
    def _peek_toolpack_meta(path: Path) -> tuple[str, list[str], str, str]:
        """Read (parent_branch, tools, description, pack_mode) from a .toolpack header."""
        try:
            from codi_runtime.hub import inspect_toolpack  # type: ignore

            info = inspect_toolpack(path, verify_sha256=False)
            pb = str(info.get("parent_branch") or "").strip()
            tools = [str(t) for t in (info.get("tools") or []) if str(t).strip()]
            desc = str(info.get("description") or "").strip()
            raw_mode = info.get("pack_mode")
            if not raw_mode and isinstance(info.get("metadata"), dict):
                raw_mode = info["metadata"].get("pack_mode")
            pack_mode = "knowledge" if str(raw_mode or "").strip().lower() == "knowledge" else "tool"
            return pb, tools, desc, pack_mode
        except Exception:
            # Fallback for lightweight JSON mock .toolpack files in unit tests
            try:
                if path.is_file() and path.stat().st_size <= 65536:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        pb = str(raw.get("parent_branch") or "").strip()
                        tools = [str(t) for t in (raw.get("tools") or []) if str(t).strip()]
                        desc = str(raw.get("description") or "").strip()
                        raw_mode = raw.get("pack_mode")
                        if not raw_mode and isinstance(raw.get("metadata"), dict):
                            raw_mode = raw["metadata"].get("pack_mode")
                        pack_mode = "knowledge" if str(raw_mode or "").strip().lower() == "knowledge" else "tool"
                        return pb, tools, desc, pack_mode
            except Exception:
                pass
            return "", [], "", "tool"

    def register_toolpack_path(
        self,
        path: str | Path,
        branch_name: str | None = None,
        parent_branch: str | None = None,
    ) -> dict[str, Any]:
        raw_str = str(path).strip()
        is_mock_uri = raw_str.startswith("mock://")
        p = Path(raw_str) if is_mock_uri else Path(raw_str).expanduser().resolve()
        key = raw_str if is_mock_uri else str(p)
        prev = self.known_toolpacks.get(key) or {}
        size = p.stat().st_size if (not is_mock_uri and p.is_file()) else prev.get("file_bytes", 0)
        peek_pb, peek_tools, peek_desc, peek_mode = ("", [], "", "")
        if not is_mock_uri and p.is_file() and (
            not prev.get("pack_mode")
            or not prev.get("tools")
            or (parent_branch is None and not prev.get("parent_branch"))
        ):
            peek_pb, peek_tools, peek_desc, peek_mode = self._peek_toolpack_meta(p)
        pb = (
            parent_branch.strip()
            if parent_branch is not None and parent_branch.strip()
            else (prev.get("parent_branch") or peek_pb)
        )
        resolved_name = branch_name or prev.get("name") or (raw_str[len("mock://"):].strip("/") if is_mock_uri else p.stem)
        resolved_tools = prev.get("tools") or peek_tools
        resolved_desc = prev.get("description") or peek_desc
        resolved_mode = peek_mode if peek_mode == "knowledge" else (prev.get("pack_mode") or peek_mode or "")
        if resolved_mode != "knowledge" and not is_mock_uri:
            sidecar_mode = _peek_sidecar_pack_mode(p, resolved_name, samples_dir=self.samples_dir)
            if sidecar_mode == "knowledge":
                resolved_mode = "knowledge"
        if resolved_mode not in ("knowledge", "tool"):
            resolved_mode = "tool"
        sample_prompts = prev.get("sample_prompts")
        if not sample_prompts:
            sample_prompts = _extract_sample_prompts(
                p,
                resolved_name,
                resolved_tools,
                resolved_desc,
                samples_dir=self.samples_dir,
            )
        entry = {
            "name": resolved_name,
            "path": key,
            "file_bytes": size,
            "parent_branch": pb,
            "tools": resolved_tools,
            "description": resolved_desc,
            "pack_mode": resolved_mode,
            "sample_prompts": sample_prompts,
        }
        self.known_toolpacks[key] = entry
        return entry

    def scan_toolpacks_dir(self) -> None:
        if self.toolpacks_dir and self.toolpacks_dir.is_dir():
            for p in sorted(self.toolpacks_dir.glob("*.toolpack")):
                key = str(p.resolve())
                if key not in self.known_toolpacks:
                    self.register_toolpack_path(p)


class CodiRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: CodiHTTPServer

    def log_message(self, fmt: str, *args: Any) -> None:
        if os.environ.get("CODI_SERVER_QUIET") == "1":
            return
        sys.stderr.write(f"[codi-server] {self.address_string()} - {fmt % args}\n")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, status: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self, allow_query_param: bool = False) -> bool:
        expected = self.server.api_key
        if not expected:
            return True

        provided: str | None = None
        auth_hdr = self.headers.get("Authorization", "").strip()
        if auth_hdr.lower().startswith("bearer "):
            provided = auth_hdr[7:].strip()
        elif self.headers.get("X-API-Key"):
            provided = self.headers.get("X-API-Key", "").strip()
        elif allow_query_param:
            qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            if "api_key" in qs and qs["api_key"]:
                provided = qs["api_key"][0].strip()

        if provided and hmac.compare_digest(provided, expected):
            return True

        self.server.metrics.inc_request("auth_failed")
        self._send_json(
            HTTPStatus.UNAUTHORIZED,
            {
                "error": {
                    "message": "Invalid or missing API key. Provide 'Authorization: Bearer <key>' or 'X-API-Key: <key>'.",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
        )
        return False

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Missing Content-Length header"}})
            return None
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid Content-Length"}})
            return None
        if length <= 0 or length > 4 * 1024 * 1024:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Request body empty or too large"}})
            return None
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid JSON: {exc}"}})
            return None
        if not isinstance(data, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "JSON body must be an object"}})
            return None
        return data

    # ------------------------------------------------------------------
    # HTTP verbs
    # ------------------------------------------------------------------
    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path.rstrip("/") or "/"

        if route == "/":
            index_file = STATIC_DIR / "index.html"
            if not index_file.is_file():
                self._send_text(HTTPStatus.NOT_FOUND, "static/index.html not found")
                return
            html = index_file.read_text(encoding="utf-8")
            self._send_text(HTTPStatus.OK, html, "text/html; charset=utf-8")
            return

        if route == "/health":
            hw = self.server.runtime.hardware_info()
            pwr = self.server.scheduler.power_status()
            scache = self.server.scheduler.session_cache_stats()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "backend": hw["backend"],
                    "model": hw["model"],
                    "max_slots": hw["max_slots"],
                    "max_context": hw.get("max_context", 4096),
                    "vram_used_mb": hw.get("vram_used_mb", 0),
                    "vram_free_mb": hw.get("vram_free_mb", 0),
                    "vram_total_mb": hw.get("vram_total_mb", 0),
                    "ram_available_mb": hw.get("ram_available_mb", 0),
                    "hibernated": pwr["hibernated"],
                    "idle_hibernate_sec": pwr["idle_hibernate_sec"],
                    "vram_pressure_mb": pwr["vram_pressure_mb"],
                    "hibernate_count": pwr["hibernate_count"],
                    "last_wake_ms": pwr["last_wake_ms"],
                    "session_cache": scache,
                    "level2_batching": hw["level2_batching"],
                    "auth_enabled": bool(self.server.api_key),
                    "mock": hw["mock"],
                    "router_format": getattr(self.server.runtime, "router_format", ""),
                    "router_route_layer": getattr(self.server.runtime, "router_route_layer", 0),
                    "mid_layer_routing": bool(self.server.runtime.uses_mid_layer_routing()) if hasattr(self.server.runtime, "uses_mid_layer_routing") else False,
                    "filter_state": bool(getattr(self.server, "filter_state", False)),
                    "banach_tau": float(getattr(self.server.scheduler, "banach_tau", 0.0)),
                },
            )
            return

        if route == "/metrics":
            prom_text = self.server.metrics.render_prometheus()
            self._send_text(HTTPStatus.OK, prom_text, "text/plain; version=0.0.4; charset=utf-8")
            return

        if route == "/api/stats":
            if not self._check_auth(allow_query_param=True):
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "hardware": self.server.runtime.hardware_info(),
                    "power": self.server.scheduler.power_status(),
                    "session_cache": self.server.scheduler.session_cache_stats(),
                    "metrics": self.server.metrics.snapshot_dict(),
                },
            )
            return

        if route == "/api/telemetry":
            if not self._check_auth(allow_query_param=True):
                return
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                limit = int(qs.get("limit", ["60"])[0])
            except ValueError:
                limit = 60
            events = self.server.scheduler.get_recent_telemetry(limit=limit)
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "count": len(events),
                    "events": events,
                },
            )
            return

        if route == "/v1/models":
            if not self._check_auth():
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.server.runtime.model_name,
                            "object": "model",
                            "created": self.server.created_ts,
                            "owned_by": "codi-engine",
                            "codi_backend": self.server.runtime.backend_name,
                            "max_slots": self.server.runtime.max_slots,
                        }
                    ],
                },
            )
            return

        if route == "/v1/router/config":
            if not self._check_auth():
                return
            rcfg = self.server.runtime.get_router_config()
            self._send_json(HTTPStatus.OK, {"status": "ok", "router_config": rcfg.to_dict()})
            return

        if route == "/v1/epistemic/summary":
            if not self._check_auth(allow_query_param=True):
                return
            summary = self.server.scheduler.experience_store.summary()
            det = self.server.runtime.get_epistemic_detector(auto_bootstrap=False)
            cal_info: dict[str, Any] = {"loaded": det is not None, "calibrated": False}
            c = getattr(det, "calibration", None) or getattr(det, "cal", None) if det is not None else None
            if c is not None:
                cal_info.update(
                    {
                        "calibrated": bool(getattr(c, "calibrated", False)),
                        "classes": list(getattr(c, "classes", []) or []),
                        "d_eff": round(float(getattr(c, "d_eff", 0.0)), 2),
                        "tau_e": round(float(getattr(c, "tau_e", 0.5)), 4),
                        "tau_e_prose": round(float(c.tau_e_prose), 4) if getattr(c, "tau_e_prose", None) is not None else None,
                        "tau_e_tool": round(float(c.tau_e_tool), 4) if getattr(c, "tau_e_tool", None) is not None else None,
                        "tau_e_prose_k0": round(float(c.tau_e_prose_k0), 4) if getattr(c, "tau_e_prose_k0", None) is not None else None,
                        "tau_e_tool_k0": round(float(c.tau_e_tool_k0), 4) if getattr(c, "tau_e_tool_k0", None) is not None else None,
                        "tau_h": round(float(getattr(c, "tau_h", 1.8)), 3),
                        "has_k0_space": getattr(c, "U_r_k0", None) is not None,
                    }
                )
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "summary": summary,
                    "calibration": cal_info,
                    "router_path": str(self.server.router_path) if self.server.router_path else "",
                    "k0_router_path": str(self.server.k0_router_path) if self.server.k0_router_path else "",
                    "epistemic_cal_path": str(self.server.epistemic_cal_path) if self.server.epistemic_cal_path else "",
                    "episodes_jsonl": str(self.server.scheduler.experience_store.jsonl_path or ""),
                },
            )
            return

        if route == "/v1/epistemic/episodes":
            if not self._check_auth(allow_query_param=True):
                return
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                limit = int(qs.get("limit", ["50"])[0])
            except ValueError:
                limit = 50
            episodes = self.server.scheduler.experience_store.list_recent(limit=limit)
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "count": len(episodes),
                    "episodes": episodes,
                },
            )
            return

        if route == "/v1/toolpacks":
            if not self._check_auth():
                return
            self.server.scan_toolpacks_dir()
            packs = self.server.runtime.list_toolpacks()
            rcfg = self.server.runtime.get_router_config()
            loaded_by_name: dict[str, Any] = {}
            loaded_by_path: dict[str, Any] = {}
            for p in packs:
                loaded_by_name[p.branch_name] = p
                raw_p = getattr(p, "path", None)
                if raw_p:
                    rp = raw_p if str(raw_p).startswith("mock://") else str(Path(raw_p).expanduser().resolve())
                    loaded_by_path[rp] = p
                    self.server.register_toolpack_path(
                        rp, branch_name=p.branch_name, parent_branch=getattr(p, "parent_branch", "")
                    )
            catalog = []
            seen_names: set[str] = set()
            for kpath, meta in sorted(self.server.known_toolpacks.items(), key=lambda kv: kv[1]["name"]):
                lp = loaded_by_path.get(kpath) or loaded_by_name.get(meta["name"])
                seen_names.add(meta["name"])
                lp_mode = str(getattr(lp, "pack_mode", "") or "").strip().lower() if lp else ""
                pack_mode = lp_mode if lp_mode in ("knowledge", "tool") else (meta.get("pack_mode") or "tool")
                catalog.append(
                    {
                        "name": lp.branch_name if lp else meta["name"],
                        "path": kpath,
                        "file_bytes": lp.file_bytes if lp else meta["file_bytes"],
                        "loaded": lp is not None,
                        "pack_id": lp.pack_id if lp else None,
                        "lora_rank_max": lp.lora_rank_max if lp else 0,
                        "parent_branch": (lp.parent_branch if (lp and lp.parent_branch) else meta.get("parent_branch", "")),
                        "tools": meta.get("tools") or [],
                        "description": meta.get("description") or "",
                        "pack_mode": pack_mode,
                        "sample_prompts": meta.get("sample_prompts") or [],
                    }
                )
            for p in packs:
                if p.branch_name not in seen_names:
                    sp = _extract_sample_prompts(
                        Path(getattr(p, "path", "") or p.branch_name),
                        p.branch_name,
                        [],
                        "",
                        samples_dir=self.server.samples_dir,
                    )
                    p_mode = str(getattr(p, "pack_mode", "") or "").strip().lower()
                    catalog.append(
                        {
                            "name": p.branch_name,
                            "path": getattr(p, "path", "") or "",
                            "file_bytes": p.file_bytes,
                            "loaded": True,
                            "pack_id": p.pack_id,
                            "lora_rank_max": p.lora_rank_max,
                            "parent_branch": p.parent_branch,
                            "tools": [],
                            "description": "",
                            "pack_mode": p_mode if p_mode in ("knowledge", "tool") else "tool",
                            "sample_prompts": sp,
                        }
                    )
            prompts_by_name = {c["name"]: c.get("sample_prompts") or [] for c in catalog}
            modes_by_name = {c["name"]: c.get("pack_mode") or "tool" for c in catalog}
            data_list = []
            for p in packs:
                d = p.to_dict()
                d["sample_prompts"] = prompts_by_name.get(p.branch_name, [])
                d["pack_mode"] = d.get("pack_mode") or modes_by_name.get(p.branch_name, "tool")
                data_list.append(d)
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "count": len(packs),
                    "router_config": rcfg.to_dict(),
                    "data": data_list,
                    "catalog": catalog,
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown endpoint: {route}"}})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path.rstrip("/")

        if route == "/v1/chat/completions":
            if not self._check_auth():
                return
            self._handle_chat_completions()
            return

        if route == "/v1/router/config":
            if not self._check_auth():
                return
            self._handle_router_config_update()
            return

        if route == "/v1/router/reload":
            if not self._check_auth():
                return
            self._handle_router_reload()
            return

        if route == "/v1/toolpacks/load":
            if not self._check_auth():
                return
            self._handle_toolpack_load()
            return

        if route == "/v1/toolpacks/hotswap":
            if not self._check_auth():
                return
            self._handle_toolpack_hotswap()
            return

        if route == "/v1/toolpacks/group":
            if not self._check_auth():
                return
            self._handle_toolpack_group()
            return

        if route == "/v1/toolpacks/compare":
            if not self._check_auth():
                return
            self._handle_toolpack_compare()
            return

        if route == "/v1/hub/inspect":
            if not self._check_auth():
                return
            self._handle_hub_inspect()
            return

        if route == "/v1/hub/install":
            if not self._check_auth():
                return
            self._handle_hub_install()
            return

        if route == "/v1/epistemic/feedback":
            if not self._check_auth():
                return
            self._handle_epistemic_feedback()
            return

        if route == "/v1/epistemic/calibrate-pack":
            if not self._check_auth():
                return
            self._handle_epistemic_calibrate_pack()
            return

        if route == "/v1/engine/hibernate":
            if not self._check_auth():
                return
            self._handle_engine_hibernate()
            return

        if route == "/v1/engine/wake":
            if not self._check_auth():
                return
            self._handle_engine_wake()
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown endpoint: {route}"}})

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path.rstrip("/")

        if route.startswith("/v1/toolpacks/"):
            if not self._check_auth():
                return
            raw_id = route[len("/v1/toolpacks/") :].strip("/")
            try:
                pack_id = int(raw_id)
                if pack_id <= 0:
                    raise ValueError("pack_id must be positive")
            except ValueError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": {"message": f"Invalid toolpack pack_id: {raw_id!r}"}},
                )
                return
            try:
                self.server.runtime.unload_toolpack(pack_id)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": str(exc)}})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                return
            self.server.metrics.set_tooltree_loaded_packs(len(self.server.runtime.list_toolpacks()))
            self._send_json(HTTPStatus.OK, {"status": "unloaded", "pack_id": pack_id})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown endpoint: {route}"}})

    def _handle_toolpack_group(self) -> None:
        """Cascade-load or cascade-unload all .toolpacks under a parent_branch subtree."""
        body = self._read_json_body()
        if body is None:
            return
        parent = str(body.get("parent_branch") or "").strip().strip("/")
        if not parent:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Field 'parent_branch' is required."}})
            return
        want_loaded = bool(body.get("loaded", False))
        self.server.scan_toolpacks_dir()
        packs = self.server.runtime.list_toolpacks()
        for p in packs:
            if getattr(p, "path", None):
                self.server.register_toolpack_path(
                    p.path, branch_name=p.branch_name, parent_branch=getattr(p, "parent_branch", "")
                )

        def _in_subtree(pb: str) -> bool:
            c = str(pb or "").strip().strip("/")
            return c == parent or c.startswith(parent + "/")

        affected: list[str] = []
        errors: list[str] = []
        if not want_loaded:
            for p in packs:
                rp = str(Path(p.path).expanduser().resolve()) if getattr(p, "path", None) else ""
                pb = getattr(p, "parent_branch", "") or (self.server.known_toolpacks.get(rp) or {}).get("parent_branch", "")
                if _in_subtree(pb):
                    try:
                        self.server.runtime.unload_toolpack(p.pack_id)
                        affected.append(p.branch_name)
                    except Exception as exc:
                        errors.append(f"{p.branch_name}: {exc}")
        else:
            loaded_paths = {
                str(Path(p.path).expanduser().resolve())
                for p in packs
                if getattr(p, "path", None)
            }
            loaded_names = {p.branch_name for p in packs}
            for kpath, meta in sorted(self.server.known_toolpacks.items(), key=lambda kv: kv[1]["name"]):
                if _in_subtree(meta.get("parent_branch", "")):
                    if kpath in loaded_paths or meta["name"] in loaded_names:
                        continue
                    try:
                        lp = self.server.runtime.load_toolpack(kpath)
                        self.server.register_toolpack_path(
                            kpath, branch_name=lp.branch_name, parent_branch=getattr(lp, "parent_branch", "")
                        )
                        affected.append(lp.branch_name)
                    except Exception as exc:
                        errors.append(f"{meta['name']}: {exc}")

        now_packs = self.server.runtime.list_toolpacks()
        self.server.metrics.set_tooltree_loaded_packs(len(now_packs))
        self._send_json(
            HTTPStatus.OK,
            {
                "status": "ok",
                "parent_branch": parent,
                "loaded": want_loaded,
                "affected": affected,
                "errors": errors,
                "count": len(now_packs),
            },
        )

    def _handle_router_config_update(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        cur = self.server.runtime.get_router_config()
        try:
            if "prose_threshold" in body:
                cur.prose_threshold = float(body["prose_threshold"])
            if "multi_branch_tau" in body:
                cur.multi_branch_tau = float(body["multi_branch_tau"])
            if "multi_branch_ratio" in body:
                cur.multi_branch_ratio = float(body["multi_branch_ratio"])
            if "merge_gain" in body:
                cur.merge_gain = float(body["merge_gain"])
            if "max_active_packs" in body:
                cur.max_active_packs = int(body["max_active_packs"])
            if "commit_steps" in body:
                cur.commit_steps = int(body["commit_steps"])
            if "disable_prose" in body:
                cur.disable_prose = bool(body["disable_prose"])
            self.server.runtime.set_router_config(cur)
        except (TypeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid router config: {exc}"}})
            return
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
            return
        updated = self.server.runtime.get_router_config()
        self._send_json(HTTPStatus.OK, {"status": "ok", "router_config": updated.to_dict()})

    def _handle_toolpack_load(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        path = body.get("path")
        if not isinstance(path, str) or not path.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "'path' must be a non-empty string pointing to a .toolpack file"}},
            )
            return
        try:
            info = self.server.runtime.load_toolpack(path.strip())
            meta = self.server.register_toolpack_path(
                path.strip(),
                branch_name=info.branch_name,
                parent_branch=getattr(info, "parent_branch", ""),
            )
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": str(exc)}})
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": {"message": str(exc)}})
            return
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
            return
        self.server.metrics.set_tooltree_loaded_packs(len(self.server.runtime.list_toolpacks()))
        tp_dict = info.to_dict()
        sample_prompts = meta.get("sample_prompts") or []
        tp_dict["sample_prompts"] = sample_prompts
        tp_dict["pack_mode"] = tp_dict.get("pack_mode") or meta.get("pack_mode") or "tool"
        self._send_json(
            HTTPStatus.OK,
            {"status": "loaded", "toolpack": tp_dict, "sample_prompts": sample_prompts},
        )

    def _apply_optional_state_filter(
        self,
        messages: list[dict[str, Any]],
        filter_state: bool,
    ) -> list[dict[str, Any]]:
        if not (filter_state and messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "user"):
            return messages
        st_obj, st_lbl, clean_intent = split_state_and_intent(str(messages[-1].get("content") or ""))
        if not (st_obj and len(st_obj) > 2):
            return messages
        active_tps = self.server.runtime.list_toolpacks()
        branch_names = [tp.branch_name for tp in active_tps]
        merged_st: dict[str, Any] = {}
        for bn in branch_names:
            merged_st.update(filter_state_for_branch(st_obj, bn))
        if merged_st and len(merged_st) < len(st_obj):
            return list(messages[:-1]) + [
                {**messages[-1], "content": rebuild_user_turn(merged_st, st_lbl, clean_intent)}
            ]
        return messages

    def _handle_toolpack_compare(self) -> None:
        """Run the exact same prompt with target layer ON vs OFF and restore prior state."""
        body = self._read_json_body()
        if body is None:
            return

        messages = body.get("messages")
        if (not isinstance(messages, list) or not messages) and isinstance(body.get("prompt"), str) and body["prompt"].strip():
            messages = [{"role": "user", "content": body["prompt"].strip()}]
        if not isinstance(messages, list) or not messages:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "'messages' must be a non-empty list of {role, content} objects"}},
            )
            return

        max_tokens = max(1, min(2048, int(body.get("max_tokens", 128))))
        filter_state = bool(body.get("filter_state", getattr(self.server, "filter_state", False)))
        raw_path = str(body.get("path") or "").strip()
        raw_branch = str(body.get("branch_name") or "").strip()
        raw_pack_id = body.get("pack_id")
        target_pack_id: int | None = None
        if raw_pack_id is not None and str(raw_pack_id).strip() != "":
            try:
                target_pack_id = int(raw_pack_id)
            except (TypeError, ValueError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid pack_id: {raw_pack_id!r}"}})
                return

        self.server.scan_toolpacks_dir()

        def _norm_key(p_str: str) -> str:
            if not p_str:
                return ""
            return p_str if p_str.startswith("mock://") else str(Path(p_str).expanduser().resolve())

        def _find_loaded(branch_name: str, norm_path: str, pid: int | None = None) -> Any:
            for tp in self.server.runtime.list_toolpacks():
                if pid is not None and tp.pack_id == pid:
                    return tp
                tp_path = _norm_key(str(getattr(tp, "path", "") or ""))
                if norm_path and tp_path == norm_path:
                    return tp
                if branch_name and tp.branch_name == branch_name:
                    return tp
            return None

        def _run_once() -> dict[str, Any]:
            eff_msgs = self._apply_optional_state_filter(messages, filter_state)
            t0 = time.perf_counter()
            res = self.server.scheduler.generate(
                messages=eff_msgs,
                max_tokens=max_tokens,
                priority=0,
                use_prefix_snapshot=False,
                include_telemetry=False,
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            raw_text = res.text or ""
            m_dict = res.metrics_dict()
            has_tc, tool_name = _extract_tool_call_info(raw_text)
            return {
                "text": raw_text,
                "has_tool_call": has_tc,
                "tool_name": tool_name,
                "routed_packs": m_dict.get("routed_packs") or [],
                "latency_ms": float(m_dict.get("total_ms") or wall_ms),
                "epistemic_telemetry": res.epistemic,
            }

        with self.server._compare_lock:
            norm_path = _norm_key(raw_path)
            loaded_match = _find_loaded(raw_branch, norm_path, target_pack_id)

            if not norm_path and loaded_match is not None:
                norm_path = _norm_key(str(getattr(loaded_match, "path", "") or ""))
            if not raw_branch and loaded_match is not None:
                raw_branch = loaded_match.branch_name

            if not norm_path and raw_branch:
                for kpath, meta in self.server.known_toolpacks.items():
                    if meta.get("name") == raw_branch:
                        norm_path = kpath
                        break
            if not raw_branch and norm_path and norm_path in self.server.known_toolpacks:
                raw_branch = str(self.server.known_toolpacks[norm_path].get("name") or "")

            if not norm_path:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": {"message": "Provide 'path' (or a loaded 'pack_id' / known 'branch_name') to compare"}},
                )
                return

            was_loaded = loaded_match is not None
            target_branch = raw_branch

            try:
                # 1. Ensure target layer is ON
                if loaded_match is None:
                    loaded_info = self.server.runtime.load_toolpack(norm_path)
                    target_branch = loaded_info.branch_name
                    self.server.register_toolpack_path(
                        norm_path,
                        branch_name=loaded_info.branch_name,
                        parent_branch=getattr(loaded_info, "parent_branch", ""),
                    )
                    cur_pid = loaded_info.pack_id
                else:
                    target_branch = loaded_match.branch_name
                    cur_pid = loaded_match.pack_id

                self.server.metrics.set_tooltree_loaded_packs(len(self.server.runtime.list_toolpacks()))
                on_result = _run_once()

                # 2. Ensure target layer is OFF
                cur_loaded = _find_loaded(target_branch, norm_path, cur_pid)
                if cur_loaded is not None:
                    self.server.runtime.unload_toolpack(cur_loaded.pack_id)
                self.server.metrics.set_tooltree_loaded_packs(len(self.server.runtime.list_toolpacks()))
                off_result = _run_once()
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": str(exc)}})
                return
            except ValueError as exc:
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": {"message": str(exc)}})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                return
            finally:
                # 3. Restore exact previous loaded state
                try:
                    now_loaded = _find_loaded(target_branch, norm_path)
                    if was_loaded and now_loaded is None:
                        restored = self.server.runtime.load_toolpack(norm_path)
                        self.server.register_toolpack_path(
                            norm_path,
                            branch_name=restored.branch_name,
                            parent_branch=getattr(restored, "parent_branch", ""),
                        )
                    elif not was_loaded and now_loaded is not None:
                        self.server.runtime.unload_toolpack(now_loaded.pack_id)
                    self.server.metrics.set_tooltree_loaded_packs(len(self.server.runtime.list_toolpacks()))
                except Exception:
                    pass

        pack_mode = str(
            (self.server.known_toolpacks.get(norm_path) or {}).get("pack_mode")
            or getattr(loaded_match, "pack_mode", "")
            or body.get("pack_mode")
            or ""
        ).strip().lower()
        if pack_mode not in ("knowledge", "tool"):
            for _meta in self.server.known_toolpacks.values():
                if target_branch and _meta.get("name") == target_branch:
                    pm = str(_meta.get("pack_mode") or "").strip().lower()
                    if pm in ("knowledge", "tool"):
                        pack_mode = pm
                        break
        if pack_mode not in ("knowledge", "tool"):
            pack_mode = "tool"

        on_routed_names = {str(p.get("name") or "") for p in on_result["routed_packs"] if isinstance(p, dict)}
        off_routed_names = {str(p.get("name") or "") for p in off_result["routed_packs"] if isinstance(p, dict)}
        route_effect = bool(target_branch and (target_branch in on_routed_names) and (target_branch not in off_routed_names))
        if pack_mode == "knowledge":
            text_effect = bool(on_result["text"].strip() != off_result["text"].strip())
            layer_effect_verified = bool(route_effect or text_effect)
        else:
            tool_effect = bool(on_result["has_tool_call"] and not off_result["has_tool_call"])
            layer_effect_verified = bool(tool_effect or route_effect)

        self._send_json(
            HTTPStatus.OK,
            {
                "status": "ok",
                "branch_name": target_branch,
                "path": norm_path,
                "pack_mode": pack_mode,
                "on": on_result,
                "off": off_result,
                "layer_effect_verified": layer_effect_verified,
            },
        )

    def _handle_hub_inspect(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        repo_id = body.get("repo_id")
        if not isinstance(repo_id, str) or not repo_id.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "'repo_id' must be a non-empty Hugging Face repository ID"}},
            )
            return
        revision = str(body.get("revision") or "main").strip() or "main"
        token = body.get("token")
        try:
            manifest = self.server.hub_client.fetch_manifest(repo_id.strip(), revision=revision, token=token)
        except ImportError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": {"message": str(exc)}})
            return
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": str(exc)}})
            return
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {"message": str(exc)}})
            return

        eng_info = self.server.get_engine_compat_info()
        compatible, reasons = check_manifest_compatibility(manifest, engine_info=eng_info)
        self._send_json(
            HTTPStatus.OK,
            {
                "repo_id": repo_id.strip(),
                "revision": revision,
                "compatible": compatible,
                "reasons": reasons,
                "engine_compat": manifest.get("engine_compat") or {},
                "releases": manifest.get("releases") or {},
                "toolpacks": manifest.get("toolpacks") or {},
                "routers": manifest.get("routers") or {},
            },
        )

    def _handle_hub_install(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        repo_id = body.get("repo_id")
        branch = body.get("branch")
        if not isinstance(repo_id, str) or not repo_id.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "'repo_id' must be a non-empty Hugging Face repository ID"}},
            )
            return
        if not isinstance(branch, str) or not branch.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "'branch' must be a non-empty toolpack branch name"}},
            )
            return

        version = str(body.get("version") or "latest").strip() or "latest"
        revision = str(body.get("revision") or "main").strip() or "main"
        load_now = bool(body.get("load", False))
        token = body.get("token")
        eng_info = self.server.get_engine_compat_info()

        try:
            tp_path = self.server.hub_client.download_toolpack(
                repo_id.strip(),
                branch.strip(),
                version=version,
                token=token,
                revision=revision,
                engine_info=eng_info,
            )
        except ImportError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": {"message": str(exc)}})
            return
        except (KeyError, FileNotFoundError) as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": str(exc)}})
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": {"message": str(exc)}})
            return
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {"message": str(exc)}})
            return

        self.server.register_toolpack_path(tp_path, branch_name=branch.strip())
        loaded_info = None
        if load_now:
            try:
                loaded_info = self.server.runtime.load_toolpack(tp_path)
                self.server.register_toolpack_path(tp_path, branch_name=loaded_info.branch_name)
                self.server.metrics.set_tooltree_loaded_packs(len(self.server.runtime.list_toolpacks()))
            except ValueError as exc:
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": {"message": str(exc)}})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                return

        self._send_json(
            HTTPStatus.OK,
            {
                "status": "loaded" if load_now else "installed",
                "repo_id": repo_id.strip(),
                "branch": branch.strip(),
                "version": version,
                "path": str(tp_path.resolve()),
                "loaded": load_now,
                "toolpack": loaded_info.to_dict() if loaded_info is not None else None,
            },
        )

    def _handle_epistemic_feedback(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        episode_id = str(body.get("episode_id") or "").strip()
        verdict = str(body.get("verdict") or "").strip()
        if not episode_id:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "'episode_id' is required"}},
            )
            return
        try:
            fb = self.server.scheduler.experience_store.add_feedback(
                episode_id,
                verdict=verdict,
                truth=str(body.get("truth") or ""),
                target_pack=str(body.get("target_pack") or ""),
                verifier=str(body.get("verifier") or "operator"),
                trust_tier=str(body.get("trust_tier") or "tier_1"),
            )
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": str(exc)}})
            return
        self._send_json(HTTPStatus.OK, {"status": "ok", "feedback": fb})

    def _handle_engine_hibernate(self) -> None:
        st = self.server.scheduler.hibernate_now(reason="api")
        if st.get("busy"):
            self._send_json(
                HTTPStatus.CONFLICT,
                {"status": "busy", "error": {"message": "Engine has active or waiting requests"}, **st},
            )
            return
        self._send_json(HTTPStatus.OK, {"status": "ok", **st})

    def _handle_engine_wake(self) -> None:
        try:
            st = self.server.scheduler.wake_now()
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
            return
        self._send_json(HTTPStatus.OK, {"status": "ok", **st})

    def _handle_epistemic_calibrate_pack(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        branch = str(body.get("branch") or body.get("branch_name") or "").strip()
        if not branch:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "'branch' is required"}})
            return
        raw_prompts = body.get("prompts")
        prompts: list[str] = []
        if isinstance(raw_prompts, list):
            for item in raw_prompts:
                if isinstance(item, str) and item.strip():
                    prompts.append(item.strip())
                elif isinstance(item, dict) and str(item.get("prompt") or "").strip():
                    prompts.append(str(item["prompt"]).strip())
        if not prompts:
            for meta in self.server.known_toolpacks.values():
                if str(meta.get("name") or "") == branch:
                    for sp in meta.get("sample_prompts") or []:
                        if isinstance(sp, str) and sp.strip():
                            prompts.append(sp.strip())
                        elif isinstance(sp, dict) and str(sp.get("prompt") or "").strip():
                            prompts.append(str(sp["prompt"]).strip())
                    break
        if not prompts:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": f"No prompts provided and no sample_prompts found for branch {branch!r}"}},
            )
            return

        import hashlib
        import numpy as np  # type: ignore
        from codi_runtime.epistemic import EpistemicCalibration, EpistemicDetector  # type: ignore

        save_flag = bool(body.get("save", False))
        with self.server._compare_lock:
            self.server.scheduler.wake_now()
            rt = self.server.runtime
            det = rt.get_epistemic_detector()
            d_dim = (
                int(det.calibration.U_r_raw.shape[0])
                if det is not None
                else max(16, int(getattr(rt.info, "hidden_size", 64) or 64))
            )
            z_list: list[np.ndarray] = []
            if rt.mock:
                b_seed = int.from_bytes(hashlib.sha256(branch.encode("utf-8")).digest()[:4], "little")
                base_rng = np.random.default_rng(b_seed)
                center = base_rng.standard_normal(d_dim).astype(np.float32)
                center /= float(np.linalg.norm(center)) + 1e-8
                for idx_p, pr in enumerate(prompts):
                    p_seed = int.from_bytes(hashlib.sha256(f"{branch}:{idx_p}:{pr}".encode("utf-8")).digest()[:4], "little")
                    rng = np.random.default_rng(p_seed)
                    v = center + 0.05 * rng.standard_normal(d_dim).astype(np.float32)
                    v /= float(np.linalg.norm(v)) + 1e-8
                    z_list.append(v)
            else:
                for pr in prompts:
                    txt, restore = rt.format_chat_prompt([{"role": "user", "content": pr}], use_prefix_snapshot=True)
                    ids = rt.encode(txt)
                    rt.reset_slot(0, restore_prefix=restore)
                    rt.prefill_slot(0, ids)
                    rt.step_codi_batch([0])
                    z_vec = np.asarray(rt.copy_slot_x_res(0), dtype=np.float32)
                    z_list.append(z_vec)
            Z = np.stack(z_list, axis=0).astype(np.float32)
            if det is not None:
                cal = det.calibration
                summary = cal.update_pack_centroid(branch, Z)
                rt._epistemic_detector = EpistemicDetector(cal)
            else:
                norms = np.linalg.norm(Z, axis=1, keepdims=True)
                Z_u = Z / np.maximum(norms, 1e-8)
                mu = np.mean(Z_u.astype(np.float64), axis=0)
                mu /= max(float(np.linalg.norm(mu)), 1e-8)
                U = mu[:, None].astype(np.float32)
                cal = EpistemicCalibration(
                    classes=[branch],
                    U_r_raw=U,
                    mu_proj=(mu[None, :] @ U.astype(np.float64)).astype(np.float32),
                    inv_eigs=np.ones((1,), dtype=np.float32),
                    d_eff=1.0,
                    calibrated=True,
                )
                summary = cal.update_pack_centroid(branch, Z)
                rt._epistemic_detector = EpistemicDetector(cal)
            saved_path = ""
            if save_flag and self.server.epistemic_cal_path is not None:
                cal.save(self.server.epistemic_cal_path)
                saved_path = str(self.server.epistemic_cal_path)

        self._send_json(
            HTTPStatus.OK,
            {
                "status": "ok",
                "calibration": summary,
                "saved": bool(saved_path),
                "saved_path": saved_path,
            },
        )

    def _handle_toolpack_hotswap(self) -> None:
        """Atomically replace a loaded .toolpack (unload old -> load new with rollback on failure)."""
        body = self._read_json_body()
        if body is None:
            return
        raw_path = str(body.get("path") or "").strip()
        branch_name = str(body.get("branch_name") or body.get("branch") or "").strip()
        if not raw_path and branch_name and self.server.toolpacks_dir:
            raw_path = str((self.server.toolpacks_dir / f"{branch_name}.toolpack").resolve())
        if not raw_path:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "'path' or 'branch_name' is required"}})
            return
        tp_path = Path(raw_path).expanduser().resolve()
        if not tp_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Toolpack file not found: {tp_path}"}})
            return
        with self.server._compare_lock:
            old_packs = list(self.server.runtime.list_toolpacks())
            prev_match = None
            for p in old_packs:
                p_path = str(getattr(p, "path", "") or "")
                try:
                    same_path = bool(p_path) and Path(p_path).expanduser().resolve() == tp_path
                except Exception:
                    same_path = p_path == str(tp_path)
                if same_path or (branch_name and p.branch_name == branch_name):
                    prev_match = p
                    break
            old_pid = prev_match.pack_id if prev_match is not None else None
            old_path = str(getattr(prev_match, "path", "") or "") if prev_match is not None else ""
            try:
                if old_pid is not None:
                    self.server.runtime.unload_toolpack(old_pid)
                loaded = self.server.runtime.load_toolpack(tp_path)
                self.server.register_toolpack_path(
                    tp_path,
                    branch_name=loaded.branch_name,
                    parent_branch=getattr(loaded, "parent_branch", ""),
                )
                self.server.metrics.set_tooltree_loaded_packs(len(self.server.runtime.list_toolpacks()))
            except Exception as exc:
                if old_path and Path(old_path).is_file():
                    try:
                        self.server.runtime.load_toolpack(old_path)
                    except Exception:
                        pass
                self.server.metrics.set_tooltree_loaded_packs(len(self.server.runtime.list_toolpacks()))
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": f"Hot-swap failed: {exc}"}})
                return
        self._send_json(
            HTTPStatus.OK,
            {
                "status": "swapped",
                "replaced_pack_id": old_pid,
                "toolpack": loaded.to_dict(),
                "path": str(tp_path),
            },
        )

    def _handle_router_reload(self) -> None:
        """Hot-reload root.codirouter, root_k0.codirouter, and/or epistemic_cal.npz without restart."""
        body = self._read_json_body()
        if body is None:
            return
        raw_router = str(body.get("router") or body.get("router_path") or "").strip()
        raw_k0 = str(body.get("k0_router") or body.get("k0_router_path") or "").strip()
        raw_ep = str(body.get("epistemic_cal") or body.get("epistemic_cal_path") or "").strip()

        r_path = Path(raw_router).expanduser().resolve() if raw_router else self.server.router_path
        k0_path = Path(raw_k0).expanduser().resolve() if raw_k0 else self.server.k0_router_path
        ep_path = Path(raw_ep).expanduser().resolve() if raw_ep else self.server.epistemic_cal_path

        if r_path and not k0_path:
            cand_k0 = r_path.parent / "root_k0.codirouter"
            if cand_k0.is_file():
                k0_path = cand_k0
        if r_path and not ep_path:
            cand_ep = r_path.parent / "epistemic_cal.npz"
            if cand_ep.is_file():
                ep_path = cand_ep

        reloaded: dict[str, Any] = {}
        with self.server._compare_lock:
            try:
                if r_path and r_path.is_file():
                    self.server.runtime.load_router(r_path)
                    self.server.router_path = r_path
                    reloaded["router"] = str(r_path)
                if k0_path and k0_path.is_file():
                    self.server.runtime.load_anytime_k0_router(k0_path)
                    self.server.k0_router_path = k0_path
                    reloaded["k0_router"] = str(k0_path)
                if ep_path and ep_path.is_file():
                    self.server.runtime.load_epistemic_calibration(ep_path)
                    self.server.epistemic_cal_path = ep_path
                    reloaded["epistemic_cal"] = str(ep_path)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": f"Router/epistemic reload failed: {exc}"}})
                return

        self._send_json(HTTPStatus.OK, {"status": "reloaded", "reloaded": reloaded})

    def _handle_chat_completions(self) -> None:
        body = self._read_json_body()
        if body is None:
            return

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "'messages' must be a non-empty list of {role, content} objects"}},
            )
            return

        max_tokens = int(body.get("max_tokens", 128))
        max_tokens = max(1, min(2048, max_tokens))
        stream = bool(body.get("stream", False))
        priority = int(body.get("priority", 1))
        use_prefix = bool(body.get("use_prefix_snapshot", True))
        include_telemetry = bool(body.get("include_telemetry", False))
        include_epistemic = bool(body.get("include_epistemic", True))
        tpl_kwargs = body.get("chat_template_kwargs")
        enable_thinking = bool(
            body.get("enable_thinking", tpl_kwargs.get("enable_thinking", False) if isinstance(tpl_kwargs, dict) else False)
        )
        include_epistemic_tag = bool(
            body.get("include_epistemic_tag", getattr(self.server, "epistemic_tag", False))
        )
        req_episode_id = str(body.get("episode_id") or "").strip() or None
        filter_state = bool(body.get("filter_state", getattr(self.server, "filter_state", False)))
        model_id = str(body.get("model") or self.server.runtime.model_name)

        # Intercept inline <feedback ...>...</feedback> tags in the last user turn
        if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "user":
            raw_user = str(messages[-1].get("content") or "")
            fb_items, remaining_user = parse_feedback_tags(raw_user)
            if fb_items:
                recorded_ids: list[str] = []
                fb_errors: list[str] = []
                for item in fb_items:
                    try:
                        fb = self.server.scheduler.experience_store.add_feedback(
                            item["episode_id"],
                            verdict=item["verdict"],
                            truth=item.get("truth", ""),
                            target_pack=item.get("target_pack", ""),
                            verifier=item.get("verifier", "operator"),
                            trust_tier=item.get("trust_tier", "tier_1"),
                        )
                        recorded_ids.append(fb["episode_id"])
                    except Exception as exc:
                        fb_errors.append(str(exc))

                if not remaining_user:
                    if recorded_ids:
                        ack_text = f"✓ Feedback registrado para {', '.join(recorded_ids)}"
                        if fb_errors:
                            ack_text += f" (errores: {'; '.join(fb_errors)})"
                    else:
                        ack_text = f"⚠ No se pudo registrar feedback: {'; '.join(fb_errors) or 'sin episodios válidos'}"
                    ack_id = f"chatcmpl-fb-{int(time.time() * 1000)}"
                    if not stream:
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "id": ack_id,
                                "object": "chat.completion",
                                "created": int(time.time()),
                                "model": model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": ack_text},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                                "feedback_recorded": recorded_ids,
                                "feedback_errors": fb_errors,
                            },
                        )
                        return
                    self.send_response(HTTPStatus.OK)
                    self._send_cors_headers()
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    created = int(time.time())
                    evt1 = {
                        "id": ack_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ack_text}, "finish_reason": None}],
                    }
                    evt2 = {
                        "id": ack_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "feedback_recorded": recorded_ids,
                    }
                    self.wfile.write(f"data: {json.dumps(evt1, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(f"data: {json.dumps(evt2, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                messages = list(messages[:-1]) + [{**messages[-1], "content": remaining_user}]

        if filter_state and messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "user":
            st_obj, st_lbl, clean_intent = split_state_and_intent(str(messages[-1].get("content") or ""))
            if st_obj and len(st_obj) > 2:
                active_tps = self.server.runtime.list_toolpacks()
                branch_names = [tp.branch_name for tp in active_tps]
                merged_st: dict[str, Any] = {}
                for bn in branch_names:
                    merged_st.update(filter_state_for_branch(st_obj, bn))
                if merged_st and len(merged_st) < len(st_obj):
                    messages = list(messages[:-1]) + [
                        {**messages[-1], "content": rebuild_user_turn(merged_st, st_lbl, clean_intent)}
                    ]

        if not stream:
            try:
                res = self.server.scheduler.generate(
                    messages=messages,
                    max_tokens=max_tokens,
                    priority=priority,
                    use_prefix_snapshot=use_prefix,
                    include_telemetry=include_telemetry,
                    include_epistemic=include_epistemic,
                    enable_thinking=enable_thinking,
                    episode_id=req_episode_id,
                )
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                return

            raw_text = res.text or ""
            msg_obj: dict[str, Any] = {"role": "assistant", "content": raw_text}
            if "<think>" in raw_text:
                import re as _re
                m_th = _re.match(r"^\s*<think>([\s\S]*?)</think>\s*([\s\S]*)$", raw_text)
                if m_th:
                    msg_obj["reasoning_content"] = m_th.group(1).strip()
                    msg_obj["content"] = m_th.group(2).strip()
                elif raw_text.lstrip().startswith("<think>"):
                    msg_obj["reasoning_content"] = raw_text.lstrip()[len("<think>"):].strip()
                    msg_obj["content"] = ""
            if include_epistemic_tag and res.epistemic is not None:
                tag_str = EpistemicTelemetry.format_tag_from_dict(res.epistemic)
                msg_obj["content"] = f"{tag_str}\n{msg_obj['content']}"

            payload: dict[str, Any] = {
                "id": res.request_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": res.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "total_tokens": res.prompt_tokens + res.completion_tokens,
                },
                "codi_metrics": res.metrics_dict(),
            }
            if res.epistemic is not None:
                payload["epistemic_telemetry"] = res.epistemic
            if include_telemetry:
                payload["codi_telemetry"] = res.telemetry
            self._send_json(HTTPStatus.OK, payload)
            return

        # Streaming SSE response
        self.send_response(HTTPStatus.OK)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        created = int(time.time())
        sent_role = False
        req_id = f"chatcmpl-{int(time.time() * 1000)}"
        buffered_deltas: list[str] = []

        try:
            for chunk in self.server.scheduler.stream(
                messages=messages,
                max_tokens=max_tokens,
                priority=priority,
                use_prefix_snapshot=use_prefix,
                include_telemetry=include_telemetry,
                include_epistemic=include_epistemic,
                enable_thinking=enable_thinking,
                episode_id=req_episode_id,
            ):
                if chunk.error:
                    err_evt = {"error": {"message": chunk.error}}
                    self.wfile.write(f"data: {json.dumps(err_evt, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    break

                if not chunk.done:
                    if include_epistemic_tag:
                        if chunk.text_delta:
                            buffered_deltas.append(chunk.text_delta)
                        continue
                    delta: dict[str, Any] = {}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    if chunk.text_delta:
                        delta["content"] = chunk.text_delta
                    if not delta:
                        continue
                    evt = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(evt, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                else:
                    res = chunk.result
                    if include_epistemic_tag:
                        if res is not None and res.epistemic is not None:
                            tag_delta = EpistemicTelemetry.format_tag_from_dict(res.epistemic) + "\n"
                            tag_evt = {
                                "id": res.request_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"role": "assistant", "content": tag_delta},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            self.wfile.write(f"data: {json.dumps(tag_evt, ensure_ascii=False)}\n\n".encode("utf-8"))
                            sent_role = True
                        for piece in buffered_deltas:
                            d_obj: dict[str, Any] = {"content": piece}
                            if not sent_role:
                                d_obj["role"] = "assistant"
                                sent_role = True
                            p_evt = {
                                "id": res.request_id if res else req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": d_obj, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(p_evt, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    final_evt: dict[str, Any] = {
                        "id": res.request_id if res else req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": res.finish_reason if res else "stop",
                            }
                        ],
                    }
                    if res is not None:
                        final_evt["usage"] = {
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "total_tokens": res.prompt_tokens + res.completion_tokens,
                        }
                        final_evt["codi_metrics"] = res.metrics_dict()
                        if res.epistemic is not None:
                            final_evt["epistemic_telemetry"] = res.epistemic
                        if include_telemetry:
                            final_evt["codi_telemetry"] = res.telemetry
                    self.wfile.write(f"data: {json.dumps(final_evt, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="codi-server — OpenAI-compatible HTTP server for codi-engine")
    ap.add_argument("--model", default=None, help="Path to .bacodi model file (not required with --mock)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B", help="HuggingFace model ID or local tokenizer dir")
    ap.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "cuda", "cpu", "cpu-avx2", "cpu-scalar", "vulkan", "metal"],
        help="Native backend to load (default: auto)",
    )
    ap.add_argument("--device", type=int, default=0, help="GPU device index (default: 0)")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads for CPU backend (default: 16)")
    ap.add_argument("--max-slots", type=int, default=4, help="Max concurrent slots for Continuous Batching (default: 4)")
    ap.add_argument("--max-context", type=int, default=4096, help="Max KV context tokens per slot (default: 4096)")
    ap.add_argument("--vram-reserve-mb", type=int, default=1536, help="GPU VRAM headroom reserved for other processes in MiB (default: 1536)")
    ap.add_argument("--idle-hibernate-sec", type=float, default=0.0, help="Auto-hibernate GPU VRAM after N idle seconds (0 disables; wakes transparently on next request)")
    ap.add_argument("--vram-pressure-mb", type=int, default=0, help="Auto-hibernate when idle if free GPU VRAM drops below N MiB (0 disables)")
    ap.add_argument("--no-session-cache", action="store_true", help="Disable host-RAM Session Prefix Snapshot Cache")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    ap.add_argument(
        "--api-key",
        default=os.environ.get("CODI_API_KEY", "codi-dev-key"),
        help="API key for Bearer / X-API-Key auth (default: $CODI_API_KEY or 'codi-dev-key')",
    )
    ap.add_argument("--no-auth", action="store_true", help="Disable API key authentication")
    ap.add_argument("--no-trie", action="store_true", help="Disable lossless Trie speculative decoding")
    ap.add_argument("--codi-k", type=int, default=None, help="Override CODI latent steps K (default: model header)")
    ap.add_argument(
        "--toolpack",
        action="append",
        default=[],
        help="Path to .toolpack file to preload at startup (repeatable)",
    )
    ap.add_argument(
        "--toolpacks-dir",
        default=None,
        help="Directory of .toolpack files to expose as toggleable checkboxes in the Web UI",
    )
    ap.add_argument(
        "--samples-dir",
        default=None,
        help="Optional directory with .samples.json or split/*.jsonl files for layer sample prompts (default: auto-probe)",
    )
    ap.add_argument(
        "--router",
        default=None,
        help="Optional CODIRT01 MLP router file (.codirouter) to load at startup",
    )
    ap.add_argument(
        "--no-prose",
        action="store_true",
        help="Block free-form prose at the root router (mask class 0; force tool/escalation branch)",
    )
    ap.add_argument(
        "--filter-state",
        action="store_true",
        help="Filter large Estado/State JSON blocks to active branch-relevant keys before prefill (-5x..-10x prefill)",
    )
    ap.add_argument(
        "--route-margin",
        type=float,
        default=0.0,
        help="Margin-adaptive top-2 routing threshold (e.g. 0.25): activates 2nd pack only when p1 - p2 < margin (default: 0.0).",
    )
    ap.add_argument(
        "--banach-tau",
        type=float,
        default=0.70,
        help="Anytime Adaptive Banach Halting confidence threshold (default: 0.70; 0.0 disables).",
    )
    ap.add_argument(
        "--epistemic-cal",
        default=None,
        help="Optional EpistemicCalibration .npz file (auto-probes epistemic_cal.npz in --router or --model dir).",
    )
    ap.add_argument(
        "--epistemic-tag",
        action="store_true",
        help="Prepend inline <epistemic .../> tag to assistant responses (default: off).",
    )
    ap.add_argument(
        "--episodes-jsonl",
        default=None,
        help="Optional JSONL path to persist epistemic episodes & feedback for the Sleep Consolidator.",
    )
    ap.add_argument("--mock", action="store_true", help="Run lightweight mock runtime (no .bacodi weights needed)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.mock and not args.model:
        sys.stderr.write("Error: --model es obligatorio (o usá --mock para modo simulación).\n")
        return 2

    runtime = CodiRuntime(
        model_path=args.model,
        tokenizer=args.tokenizer,
        backend=args.backend,
        device_index=args.device,
        threads=args.threads,
        max_slots=args.max_slots,
        max_context=args.max_context,
        vram_reserve_mb=args.vram_reserve_mb,
        enable_trie=not args.no_trie,
        codi_k_override=args.codi_k,
        toolpacks=args.toolpack,
        mock=args.mock,
    )
    loaded_router_path: Path | None = None
    loaded_k0_path: Path | None = None
    if args.router:
        rp = Path(args.router).expanduser().resolve()
        if rp.is_dir():
            main_cand = rp / "root.codirouter"
            k0_cand = rp / "root_k0.codirouter"
            if main_cand.is_file():
                runtime.load_router(main_cand)
                loaded_router_path = main_cand
            else:
                for rf in sorted(rp.glob("*.codirouter")):
                    if not rf.name.endswith("_k0.codirouter"):
                        runtime.load_router(rf)
                        loaded_router_path = rf
                        break
            if k0_cand.is_file():
                runtime.load_anytime_k0_router(k0_cand)
                loaded_k0_path = k0_cand
        else:
            runtime.load_router(rp)
            loaded_router_path = rp
            k0_cand = rp.parent / f"{rp.stem}_k0.codirouter"
            if not k0_cand.is_file():
                k0_cand = rp.parent / "root_k0.codirouter"
            if k0_cand.is_file() and k0_cand != rp:
                runtime.load_anytime_k0_router(k0_cand)
                loaded_k0_path = k0_cand
    if args.no_prose:
        rcfg = runtime.get_router_config()
        rcfg.disable_prose = True
        runtime.set_router_config(rcfg)

    ep_cal_path: Path | None = None
    if getattr(args, "epistemic_cal", None):
        ep_cal_path = Path(args.epistemic_cal).expanduser().resolve()
    else:
        probe_dirs: list[Path] = []
        if args.router:
            rp = Path(args.router).expanduser().resolve()
            probe_dirs.append(rp if rp.is_dir() else rp.parent)
        if args.model:
            probe_dirs.append(Path(args.model).expanduser().resolve().parent)
        for pdir in probe_dirs:
            cand = pdir / "epistemic_cal.npz"
            if cand.is_file():
                ep_cal_path = cand
                break
    if ep_cal_path is not None and ep_cal_path.is_file():
        runtime.load_epistemic_calibration(ep_cal_path)

    metrics = PrometheusMetrics()
    scheduler = ContinuousBatchScheduler(
        runtime,
        metrics,
        banach_tau=float(getattr(args, "banach_tau", 0.70)),
        idle_hibernate_sec=float(getattr(args, "idle_hibernate_sec", 0.0) or 0.0),
        vram_pressure_mb=int(getattr(args, "vram_pressure_mb", 0) or 0),
        enable_session_cache=not bool(getattr(args, "no_session_cache", False)),
    )
    if getattr(args, "episodes_jsonl", None):
        ep_jsonl = Path(args.episodes_jsonl).expanduser().resolve()
        scheduler.experience_store = ExperienceStore(maxlen=1000, jsonl_path=ep_jsonl, load_existing=True)
    scheduler.route_margin = float(getattr(args, "route_margin", 0.0) or 0.0)
    scheduler.start()

    api_key = None if args.no_auth else args.api_key
    httpd = CodiHTTPServer((args.host, args.port), runtime, scheduler, metrics, api_key)
    httpd.router_path = loaded_router_path
    httpd.k0_router_path = loaded_k0_path
    httpd.epistemic_cal_path = ep_cal_path if (ep_cal_path and ep_cal_path.is_file()) else None
    httpd.filter_state = bool(args.filter_state)
    httpd.epistemic_tag = bool(getattr(args, "epistemic_tag", False))
    if args.samples_dir:
        httpd.samples_dir = Path(args.samples_dir).expanduser().resolve()
    elif args.toolpacks_dir:
        tp_dir = Path(args.toolpacks_dir).expanduser().resolve()
        sibling_split = tp_dir.parent / "split"
        httpd.samples_dir = sibling_split if sibling_split.is_dir() else tp_dir
    for tp_p in args.toolpack:
        httpd.register_toolpack_path(tp_p)
    if args.toolpacks_dir:
        httpd.toolpacks_dir = Path(args.toolpacks_dir).expanduser().resolve()
        httpd.scan_toolpacks_dir()

    def _shutdown(signum: int, _frame: Any) -> None:
        sys.stderr.write(f"\n[codi-server] Señal {signum} recibida, cerrando...\n")
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _shutdown)

    hw = runtime.hardware_info()
    print(
        f"[codi-server] ONLINE http://{args.host}:{args.port} | "
        f"backend={hw['backend']} model={hw['model']} slots={hw['max_slots']} "
        f"L2={hw['level2_batching']} auth={'ON' if api_key else 'OFF'}",
        flush=True,
    )

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        scheduler.stop()
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
