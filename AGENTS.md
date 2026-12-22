# `AGENTS.md` — Driving `codi-engine` & `codi-studio` with an AI Agent

This repository ships **`codi-studio`** (`examples/codi_studio/studio.py`) and a zero-dependency **stdio MCP server** (`examples/codi_studio/mcp_server.py`) so any coding agent (Claude Code, Antigravity, Cursor, Codex, etc.) can build, audit, train, evaluate, serve, and publish N-level Tool Tree models automatically.

## 1. Local Workflow (Zero Extra Setup)

1. Start `codi-studio` locally:
   ```bash
   make studio   # http://127.0.0.1:8090/
   ```
2. Drive the 7-step pipeline either via MCP (`examples/codi_studio/mcp_server.py`) or direct HTTP calls:
   - `GET /api/hardware` — inspect GPUs, VRAM, CPU, and compiled native backends.
   - `POST /api/sample/load` or `POST /api/tools/import-csv` — load/import N-level tools (`parent_branch,branch,tool_name,...`).
   - `POST /api/jobs/prepare-base` — download & quantize base `.bacodi` (or `POST /api/base/validate` for an existing `.bacodi`).
   - `POST /api/jobs/gen-corpus` — generate corpus (`--offline-template` or OpenAI-compatible teacher) + `split-tree`.
   - `POST /api/jobs/cdnv` — run native `codi-engine` CDNV collision audit.
   - `POST /api/jobs/train-tree` — train `.toolpack`s + N-level hierarchical W4 `MlpRouterTree` (`.codirouter`).
   - `POST /api/jobs/eval` — live hold-out evaluation with `--constrained-schema`.
   - `POST /api/test-server/start` — launch `codi-server` (proxied at `/test-server/`, supports `no_prose: true`).
   - `POST /api/jobs/publish-hf` — auto-bump `codi-manifest.json` and publish to 1 versioned Hugging Face repo.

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
