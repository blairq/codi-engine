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
        headers["X-API-Key"] = STUDIO_TOKEN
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
        "name": "studio_projects",
        "description": "List all projects in the codi-studio workspace, active project ID, HF token status, and HF repo links.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "studio_create_project",
        "description": "Create a new isolated project in codi-studio (shares root base .bacodi) and switch to it.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Human-readable project name"},
                "repo_id": {"type": "string", "description": "Optional Hugging Face repo_id (user/repo)"},
                "description": {"type": "string", "description": "Optional project description"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "studio_select_project",
        "description": "Switch the active codi-studio project by ID (e.g. 'default' or a project slug).",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        },
    },
    {
        "name": "studio_update_project",
        "description": "Update metadata (name, repo_id, description) of the active codi-studio project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "repo_id": {"type": "string"},
                "description": {"type": "string"},
            },
        },
    },
    {
        "name": "studio_delete_project",
        "description": "Permanently delete a project directory inside projects/<id> and return freed disk space + updated project list.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Project slug/id to delete"},
            },
            "required": ["id"],
        },
    },
    {
        "name": "studio_test_hf_token",
        "description": "Validate a Hugging Face token (or existing env HF_TOKEN) via whoami-v2 and optionally save it in the workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "token": {"type": "string", "description": "Optional hf_... token (omit to test env HF_TOKEN)"},
                "save": {"type": "boolean", "default": True},
            },
        },
    },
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
        "description": (
            "Launch a codi-studio pipeline job: prepare-base, gen-corpus, cdnv, train-tree, eval, beats "
            "(BEATS Behavioral & Epistemic Analysis Test Suite), manifest, publish-hf, "
            "epistemic-cal (Pure Mondrian Dual k=0/k=4 calibration), or sleep-cycle (Dream-Consolidate-Swap L1/L2/L3C/L3D). "
            "For kind='gen-corpus', params supports mode ('llm' | 'offline' | 'repair'), language, per_tool, missing_per_tool, "
            "escalate_count, prose_count, api_base, model, api_key, teacher_extra_body, use_prompt_pack (default true: auto-uses "
            "specs/corpus_prompts.json when present), and prompt_pack (optional custom path)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["prepare-base", "gen-corpus", "cdnv", "train-tree", "eval", "beats", "manifest", "publish-hf", "epistemic-cal", "sleep-cycle"],
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Job parameters matching Studio REST API. For gen-corpus: mode='llm'|'offline'|'repair', "
                        "use_prompt_pack=true|false, prompt_pack='<path>', language='es_ar', teacher_extra_body={...}, etc."
                    ),
                },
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
        "name": "studio_assist_tree",
        "description": "Generate an N-level Tool Tree and OpenAI JSON Schema from a natural-language domain prompt (via Teacher LLM or structured offline builder).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Natural-language description of the domain/tools"},
                "language": {"type": "string", "default": "es"},
                "api_base": {"type": "string", "description": "Optional Teacher OpenAI-compatible API base URL"},
                "model": {"type": "string", "description": "Optional Teacher model name"},
                "api_key": {"type": "string"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "studio_save_tools",
        "description": "Save custom tools_schema (OpenAI function list) and tree_spec (branches with optional parent sub-routers) directly.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tools_schema": {"type": "array"},
                "tree_spec": {"type": "object"},
            },
            "required": ["tools_schema", "tree_spec"],
        },
    },
    {
        "name": "studio_sample_prompts",
        "description": "Fetch real held-out / eval test prompts grouped by tool name (and '__prose__').",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "studio_teacher_ping",
        "description": "Ping an OpenAI-compatible Teacher LLM endpoint (e.g. local vLLM on http://127.0.0.1:8000/v1) and list available models.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_base": {"type": "string", "default": "http://127.0.0.1:8000/v1"},
                "api_key": {"type": "string"},
            },
        },
    },
    {
        "name": "studio_get_corpus_prompts",
        "description": "Read the active project's Corpus Prompt Pack (specs/corpus_prompts.json), existence status, summary, and validation report.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "studio_assist_corpus_prompts",
        "description": (
            "Generate from scratch (mode='generate') or refine (mode='refine') a domain-tailored Corpus Prompt Pack "
            "(spoken glossary, per-tool guides, styles, prose counterexamples, judge/proofread rubrics, anti-patterns) "
            "using the Teacher LLM and save it to specs/corpus_prompts.json."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["generate", "refine"], "default": "generate"},
                "languages": {"type": "string", "description": "Comma-separated language varieties (e.g. 'es_ar', 'es_ar,en_us')"},
                "user_notes": {"type": "string", "description": "Domain context and persona notes"},
                "feedback": {"type": "string", "description": "Refinement instructions (for mode='refine')"},
                "bad_examples": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Rejected/bad utterances generated by the teacher to prevent in future runs",
                },
                "api_base": {"type": "string", "description": "Teacher OpenAI-compatible API base URL"},
                "model": {"type": "string", "description": "Teacher model ID"},
                "api_key": {"type": "string"},
                "teacher_extra_body": {"type": "object", "description": "Optional extra JSON merged into LLM requests"},
                "save": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "studio_save_corpus_prompts",
        "description": "Validate, auto-sanitize leaked internal identifiers, and save an edited Corpus Prompt Pack JSON to specs/corpus_prompts.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt_pack": {"type": "object", "description": "Full Corpus Prompt Pack JSON object"},
            },
            "required": ["prompt_pack"],
        },
    },
    {
        "name": "studio_cdnv_suggest_fix",
        "description": "Ask Teacher LLM (or CODI heuristic) how to fix a colliding CDNV pair (branch_a, branch_b). Pass force_action='rewrite_descriptions' to rewrite tool descriptions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "branch_a": {"type": "string"},
                "branch_b": {"type": "string"},
                "cdnv": {"type": "number"},
                "force_action": {"type": "string", "enum": ["", "rewrite_descriptions", "group_parent", "merge"]},
                "api_base": {"type": "string"},
                "model": {"type": "string"},
                "api_key": {"type": "string"},
            },
            "required": ["branch_a", "branch_b"],
        },
    },
    {
        "name": "studio_cdnv_apply_fix",
        "description": "Apply a CDNV fix (group_parent, merge, or rewrite_descriptions) directly to tree_spec.json / tools_schema.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["group_parent", "merge", "rewrite_descriptions"]},
                "branch_a": {"type": "string"},
                "branch_b": {"type": "string"},
                "parent_name": {"type": "string"},
                "rewritten_descriptions": {"type": "object"},
            },
            "required": ["action", "branch_a", "branch_b"],
        },
    },
    {
        "name": "studio_eval_assist",
        "description": "Analyze hold-out evaluation metrics (Route, FnName, FnExact, Prose) + CDNV + hyperparameters and get per-branch CODI tuning recommendations + quick_apply params.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "default": "es"},
                "current_params": {"type": "object"},
                "api_base": {"type": "string"},
                "model": {"type": "string"},
                "api_key": {"type": "string"},
            },
        },
    },
    {
        "name": "studio_test_chat",
        "description": "Send a live chat completion prompt to the running managed codi-server via /test-server/v1/chat/completions to test tool routing & arguments.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "User message to test"},
                "max_tokens": {"type": "integer", "default": 96},
                "temperature": {"type": "number", "default": 0.0},
                "api_key": {"type": "string", "default": "codi-dev-key"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "studio_test_server",
        "description": "Start, stop, or check status of codi-studio's managed codi-server (accessible at /test-server/).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["status", "start", "stop"]},
                "params": {"type": "object", "description": "Optional start params: port, api_key, no_prose, mock, device"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "studio_sleep_state",
        "description": "Get live Dream-Consolidate-Swap (Sleep) state: epistemic regimes A/B/C/D, doubting episodes queue, verified replay buffer, calibration status, and cycle history.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "studio_sleep_probe",
        "description": "Send a live probe prompt to codi-server and return output + full epistemic telemetry (regime A/B/C/D, r_perp, d_M, delta_g, H_payload).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "max_tokens": {"type": "integer", "default": 160},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "studio_sleep_assist",
        "description": "Ask the AI Sleep Curator to diagnose a doubting episode and recommend sleep level (L1/L2/L3C/L3D), verified truth, and contrastive variants.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "user_prompt": {"type": "string"},
                "output_text": {"type": "string"},
                "epistemic": {"type": "object"},
                "operator_note": {"type": "string"},
                "api_base": {"type": "string"},
                "model": {"type": "string"},
                "api_key": {"type": "string"},
            },
            "required": ["user_prompt"],
        },
    },
    {
        "name": "studio_sleep_curate",
        "description": "Save verified episode(s) into the Sleep Verified Replay Buffer (and forward feedback to live codi-server).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "items": {"type": "array", "items": {"type": "object"}},
                "user_prompt": {"type": "string"},
                "truth": {"type": "string"},
                "target_pack": {"type": "string"},
                "pack_mode": {"type": "string"},
                "recommended_level": {"type": "string"},
                "episode_id": {"type": "string"},
                "verdict": {"type": "string"},
            },
        },
    },
]


def _call_tool(name: str, args: dict[str, Any]) -> Any:
    if name == "studio_projects":
        return _http("GET", "/api/projects")
    if name == "studio_create_project":
        return _http("POST", "/api/projects/create", dict(args))
    if name == "studio_select_project":
        return _http("POST", "/api/projects/select", {"id": str(args.get("id") or "default")})
    if name == "studio_update_project":
        return _http("POST", "/api/projects/update", dict(args))
    if name == "studio_delete_project":
        return _http("POST", "/api/projects/delete", {"id": str(args.get("id") or "")})
    if name == "studio_test_hf_token":
        return _http("POST", "/api/hf/test-token", dict(args))
    if name == "studio_hardware":
        return _http("GET", "/api/hardware")
    if name == "studio_workspace":
        return _http("GET", "/api/workspace")
    if name == "studio_load_sample":
        return _http("POST", "/api/sample/load", {})
    if name == "studio_import_csv":
        return _http("POST", "/api/tools/import-csv", {"csv": str(args.get("csv") or "")})
    if name == "studio_assist_tree":
        return _http("POST", "/api/tools/assist-tree", dict(args), timeout=60)
    if name == "studio_save_tools":
        return _http("POST", "/api/tools/save", dict(args))
    if name == "studio_sample_prompts":
        return _http("GET", "/api/tools/sample-prompts")
    if name == "studio_teacher_ping":
        return _http("POST", "/api/teacher/ping", dict(args))
    if name == "studio_get_corpus_prompts":
        return _http("GET", "/api/corpus-prompts")
    if name == "studio_assist_corpus_prompts":
        return _http("POST", "/api/corpus-prompts/assist", dict(args), timeout=180)
    if name == "studio_save_corpus_prompts":
        return _http("POST", "/api/corpus-prompts/save", {"prompt_pack": args.get("prompt_pack")})
    if name == "studio_cdnv_suggest_fix":
        return _http("POST", "/api/cdnv/suggest-fix", dict(args), timeout=45)
    if name == "studio_cdnv_apply_fix":
        return _http("POST", "/api/cdnv/apply-fix", dict(args))
    if name == "studio_eval_assist":
        return _http("POST", "/api/eval/assist", dict(args), timeout=60)
    if name == "studio_test_chat":
        body = {
            "model": "codi",
            "messages": [{"role": "user", "content": str(args.get("prompt") or "")}],
            "max_tokens": int(args.get("max_tokens") or 96),
            "temperature": float(args.get("temperature") or 0.0),
        }
        return _http("POST", "/test-server/v1/chat/completions", body, timeout=60)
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
            if me.get("status") in ("done", "error", "failed", "cancelled"):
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
    if name == "studio_sleep_state":
        return _http("GET", "/api/sleep/state")
    if name == "studio_sleep_probe":
        return _http("POST", "/api/sleep/probe", dict(args), timeout=60)
    if name == "studio_sleep_assist":
        return _http("POST", "/api/sleep/assist", dict(args), timeout=90)
    if name == "studio_sleep_curate":
        return _http("POST", "/api/sleep/curate", dict(args))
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
