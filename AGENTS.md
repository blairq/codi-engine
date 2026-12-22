# `AGENTS.md` — Driving `codi-engine` & `codi-studio` with an AI Agent

This repository ships **`codi-studio`** (`examples/codi_studio/studio.py`) and a zero-dependency **stdio MCP server** (`examples/codi_studio/mcp_server.py`) so any coding agent (Claude Code, Antigravity, Cursor, Codex, etc.) can build, audit, train, evaluate, serve, and publish N-level Tool Tree models automatically.

> Full Studio & AI Assistants guide: [`docs/en/tools/studio.md`](docs/en/tools/studio.md) · [`docs/es/tools/studio.md`](docs/es/tools/studio.md)

## 1. Local Workflow (Zero Extra Setup)

1. Start `codi-studio` locally:
   ```bash
   make studio   # http://127.0.0.1:8090/
   ```
2. Drive the full 8-step (Step 0–7) pipeline via MCP (`examples/codi_studio/mcp_server.py`, **21 tools**) or direct HTTP calls:
   - **Projects & HF (Step 0):** `studio_projects`, `studio_create_project`, `studio_select_project`, `studio_update_project`, `studio_test_hf_token`.
   - **Hardware & Base (Step 1):** `studio_hardware`, `studio_workspace`, `studio_run_job("prepare-base")`.
   - **Tools & Tree (Step 2):** `studio_load_sample`, `studio_import_csv`, `studio_assist_tree` (AI/guided N-level tree builder), `studio_save_tools`.
   - **Corpus & Teacher (Step 3):** `studio_teacher_ping`, `studio_run_job("gen-corpus")`.
   - **CDNV Audit & Auto-Fix (Step 4):** `studio_run_job("cdnv")`, `studio_cdnv_suggest_fix`, `studio_cdnv_apply_fix`.
   - **Incremental Training (Step 5):** `studio_run_job("train-tree")` (auto-tracks per-branch SHA-256 fingerprints in `branch_sync`).
   - **Eval, AI Tuning & Live Test (Step 6):** `studio_run_job("eval")`, `studio_eval_assist`, `studio_sample_prompts`, `studio_test_server`, `studio_test_chat`.
   - **Publish & Job Control (Step 7):** `studio_run_job("manifest")`, `studio_run_job("publish-hf")`, `studio_wait_job`, `studio_job_logs`.

## 2. Remote Google Colab GPU Workflow (via MCP)

1. User opens [`examples/codi_studio/colab.ipynb`](examples/codi_studio/colab.ipynb) (`make studio-colab`), sets `ENABLE_AGENT_API = True` in Cell 2, and runs all cells.
2. Colab prints `CODI_STUDIO_URL` and a one-time `CODI_STUDIO_TOKEN`.
3. Configure the stdio MCP server with those two environment variables:
   ```json
   {
     "command": "python3",
     "args": ["examples/codi_studio/mcp_server.py"],
     "env": {
       "CODI_STUDIO_URL": "https://<id>.trycloudflare.com",
       "CODI_STUDIO_TOKEN": "<one-time-token>"
     }
   }
   ```
4. Use `studio_hardware`, `studio_import_csv`, `studio_run_job`, `studio_wait_job`, and `studio_test_server` to drive the Colab GPU end-to-end.
