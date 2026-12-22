#!/usr/bin/env python3
"""Minimal zero-dependency stdio MCP server for codi-studio (local or remote Colab GPU).

Configure in Claude Code / Cursor / Antigravity / Codex:
  {
    "command": "python3",
    "args": ["examples/codi_studio/mcp_server.py"],
    "env": {
      "CODI_STUDIO_URL": "http://127.0.0.1:8090",
      "CODI_STUDIO_TOKEN": ""
    }
  }
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any

STUDIO_URL = os.environ.get("CODI_STUDIO_URL", "http://127.0.0.1:8090").rstrip("/")
STUDIO_TOKEN = os.environ.get("CODI_STUDIO_TOKEN", "").strip()


def _http(method: str, path: str, body: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    url = STUDIO_URL + path
    headers = {"Accept": "application/json", "User-Agent": "codi-studio-mcp/1.0"}
    if STUDIO_TOKEN:
        headers["Authorization"] = f"Bearer {STUDIO_TOKEN}"
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip().startswith(("{", "[")) else {"text": raw}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {err_body[:400]}") from exc


TOOLS: list[dict[str, Any]] = [
    {
        "name": "studio_hardware",
        "description": "Inspect codi-studio host hardware (GPUs, VRAM, CPU, RAM, compiled backends) and recommended model/profile.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "studio_workspace",
        "description": "Inspect current codi-studio workspace state (steps done, tools, corpus, CDNV report, toolpacks, routers, test server).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "studio_load_sample",
        "description": "Load the built-in 2-level 5-tools/branch demo catalog into codi-studio.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "studio_import_csv",
        "description": "Import an N-level tool catalog CSV (parent_branch,branch,tool_name,tool_description,param_name,param_type,required,param_description).",
        "inputSchema": {
            "type": "object",
            "properties": {"csv": {"type": "string", "description": "Full CSV text"}},
            "required": ["csv"],
        },
    },
    {
        "name": "studio_run_job",
        "description": "Launch a codi-studio pipeline job: prepare-base, gen-corpus, cdnv, train-tree, eval, manifest, or publish-hf.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["prepare-base", "gen-corpus", "cdnv", "train-tree", "eval", "manifest", "publish-hf"],
                },
                "params": {"type": "object", "description": "Job parameters matching Studio REST API"},
            },
            "required": ["kind"],
        },
    },
    {
        "name": "studio_wait_job",
        "description": "Poll a codi-studio job_id until completion (or timeout_sec) and return its final status, summary, and last log lines.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "timeout_sec": {"type": "integer", "default": 1800},
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "studio_job_logs",
        "description": "Read the latest live console log lines and progress of a running or finished codi-studio job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Job ID (omit to inspect the most recent job)"},
                "tail": {"type": "integer", "default": 80},
            },
        },
    },
    {
        "name": "studio_test_server",
        "description": "Start, stop, or check status of codi-studio's managed codi-server (accessible at /test-server/).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["status", "start", "stop"]},
                "params": {"type": "object", "description": "Optional start params: port, api_key, no_prose, mock"},
            },
            "required": ["action"],
        },
    },
]


def _call_tool(name: str, args: dict[str, Any]) -> Any:
    if name == "studio_hardware":
        return _http("GET", "/api/hardware")
    if name == "studio_workspace":
        return _http("GET", "/api/workspace")
    if name == "studio_load_sample":
        return _http("POST", "/api/sample/load", {})
    if name == "studio_import_csv":
        return _http("POST", "/api/tools/import-csv", {"csv": str(args.get("csv") or "")})
    if name == "studio_run_job":
        kind = str(args["kind"])
        return _http("POST", f"/api/jobs/{kind}", dict(args.get("params") or {}))
    if name == "studio_wait_job":
        jid = str(args["job_id"])
        deadline = time.time() + int(args.get("timeout_sec") or 1800)
        while time.time() < deadline:
            jobs = _http("GET", "/api/jobs").get("jobs") or []
            me = next((j for j in jobs if j.get("id") == jid), None)
            if not me:
                return {"error": f"Job {jid} not found"}
            if me.get("status") in ("done", "failed", "cancelled"):
                return {
                    "id": jid,
                    "status": me.get("status"),
                    "rc": me.get("rc"),
                    "progress": me.get("progress"),
                    "summary": me.get("summary"),
                }
            time.sleep(2.0)
        return {"id": jid, "status": "timeout", "message": "Still running on codi-studio"}
    if name == "studio_job_logs":
        jid = str(args.get("job_id") or "").strip()
        tail = int(args.get("tail") or 80)
        if not jid:
            jobs = _http("GET", "/api/jobs").get("jobs") or []
            if not jobs:
                return {"error": "No jobs found"}
            jid = str(jobs[0].get("id"))
        return _http("GET", f"/api/jobs/{jid}/logs?tail={tail}")
    if name == "studio_test_server":
        act = str(args.get("action") or "status")
        if act == "status":
            return _http("GET", "/api/test-server/status")
        if act == "start":
            return _http("POST", "/api/test-server/start", dict(args.get("params") or {}))
        if act == "stop":
            return _http("POST", "/api/test-server/stop", {})
        raise ValueError(f"Unknown action: {act}")
    raise ValueError(f"Unknown tool: {name}")


def _send(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "codi-studio-mcp", "version": "1.0.0"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            tname = params.get("name", "")
            targs = params.get("arguments") or {}
            try:
                res = _call_tool(tname, targs)
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)}]},
                })
            except Exception as exc:
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
                })
        elif req_id is not None:
            _send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
