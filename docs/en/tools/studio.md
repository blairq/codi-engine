# `codi-studio` — Complete Guide (Projects, AI Assistants, Incremental Training & Hot-Plug)

`codi-studio` is the visual **8-step (Step 0 → Step 7)** web workbench to design, audit, train, evaluate, hot-plug test, and publish modular **Tool Trees** on `codi-engine`, both locally and on **Google Colab** (A100 / Blackwell 96 GB).

---

## 1. Launching `codi-studio`

- **Local:** `make studio` → `http://127.0.0.1:8090/`
- **Google Colab (1-click):** open [`examples/codi_studio/colab.ipynb`](../../../examples/codi_studio/colab.ipynb) and run **Cell 1**.
  - Persists trained artifacts in Google Drive (`/content/drive/MyDrive/codi-studio`) while downloading large Teacher weights directly to fast local NVMe (`/content/hf_cache`, `/content/models_fast`).
  - **Cell 2** optionally launches a local GPU Teacher LLM on `http://127.0.0.1:8000/v1` (`unsloth/gemma-3-27b-it` ungated default, `Qwen/Qwen2.5-72B-Instruct-AWQ`, `BlairQ/qwen3.8_27b_idiotSavant_sm_86`, or `BlairQ/qwen4-35b-a3b-idiotsavant_sm_86`).
  - **Cell 3** (OFF by default) exposes an optional token-protected remote debug tunnel.

---

## 2. Using the Built-In AI Assistants (Teacher LLM)

`codi-studio` includes **3 integrated assistants** backed by the Teacher LLM configured in **Step 3** (local vLLM on `http://127.0.0.1:8000/v1` or an external OpenAI-compatible API such as Gemini / OpenAI):

| Step | Button | What it does |
|---|---|---|
| **Step 2 · Tools & Tree** | `✨ Generate Tree` | Designs a full N-level Tool Tree from a natural-language description (sub-routers, 2–5 tools per leaf, typed parameters, non-overlapping descriptions, and `escalate` branch). |
| **Step 4 · CDNV Audit** | `Fix →` · `⚡ Rewrite Descriptions & Re-test CDNV` | 1-click closed loop: rewrites overlapping descriptions for a colliding pair (`CDNV >= 0.08`), regenerates the corpus, and re-runs CDNV with before/after comparison. Also supports 1-click `Group under parent` and `Merge`. |
| **Step 6 · Evaluation** | `✨ Analyze Results & Suggest Fixes` | Inspects per-branch `Route`, `FnName`, `FnExact`, `Prose`, CDNV, and current hyperparameters, diagnoses each bottleneck, and offers **1-click `✓ Apply suggested parameters (Steps 3 & 5)`**. |

### When the Teacher LLM is offline
If you click any Assistant button while the Teacher LLM is not running:
1. Studio displays a clear amber notice showing how to start it (Colab Cell 2, `vllm serve <model> --port 8000` locally, or external API in Step 3) with a 1-click shortcut to Step 3.
2. It automatically falls back to a deterministic CODI-expert heuristic so your workflow is never blocked.
3. On high-VRAM GPUs (e.g., Blackwell 96 GB), if `>= 8 GiB` VRAM is free, Studio keeps the local Teacher running during CDNV so you can iterate the rewrite loop without restarting vLLM; before Step 5 training, Studio auto-stops vLLM to free full GPU VRAM.

---

## 3. End-to-End Highlights (Step 0 → Step 7)

- **Step 0 · Projects & Hugging Face:** Manage multiple isolated projects under `<workdir>/projects/<slug>/` sharing a single frozen `.bacodi` in `<workdir>/base/`. Verify `HF_TOKEN` live via `whoami-v2` and preview your Hugging Face repo link.
- **Step 5 · Incremental Per-Branch Training:** Persists SHA-256 fingerprints per branch in `toolpacks/.fingerprints.json`. Unchanged branches show `✓ up to date` and are auto-unchecked; only modified/new branches + the W4 `MlpRouterTree` are retrained.
- **Step 6 · 1-Click Tool Tester & Hot-Plug A/B Comparator:**
  - Click any tool button in Studio to test held-out prompts live with `✓ MATCH` / `⚠ MISMATCH` verdicts.
  - In `codi-server`'s Test Web UI (port `8091`, proxied at `/test-server/`), toggle individual leaves or **cascade-toggle entire sub-routers** (`POST /v1/toolpacks/group`) and use the **Hot-Plug A/B Comparator** (`🔁 Replay`) to compare TTFT, `tok/s`, `logit_margin`, and routed tool across layer combinations.
- **MCP Server (21 tools):** Drive every step programmatically via [`examples/codi_studio/mcp_server.py`](../../../examples/codi_studio/mcp_server.py) (see [`AGENTS.md`](../../../AGENTS.md)).
