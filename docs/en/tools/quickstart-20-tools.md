# Visual Quickstart: Training a 20-Tool Tree from Scratch

> Language: **English** | [Versión en Español](../../es/tools/quickstart-20-tools.md) | [Tool Tree Training Guide](train.md) | [Corpus & CDNV Guide](corpus.md) | [Full English Docs](../README.md) | [Hugging Face Hub](../huggingface-hub.md)

This hands-on visual guide walks through building, auditing, training, evaluating, publishing, and serving a complete **20-tool `codi-engine` Tool Tree** from scratch — using a 100% domain-agnostic catalog split across **3 domain branches** (`audio` [6], `calendar` [7], `devops` [7]), a Level 1 **`escalate`** branch, and **`prose` as class 0 (`0` LoRA)**.

> [!TIP]
> **Prefer a visual Web UI instead of CLI commands?** Launch **`codi-studio`** (`python3 examples/codi_studio/studio.py --port 8090`) and open `http://127.0.0.1:8090/` — it guides you through all 7 steps below with hardware detection, CSV import, a 1-click **Load 20-Tool Example** button, live SVG tree preview, native CDNV heatmap, SSE training progress, test server launcher, and Hugging Face Hub publishing.

![codi-engine 20-Tool End-to-End Training and Hot-Plug Workflow](../../images/workflow-20-tools.svg)

---

## 20-Tool Tree Topology

General conversation (`prose`) is **never** trained as a `.toolpack`: it stays `class 0` on the frozen `.bacodi` base (`0.00 ms` overhead, `242.3 tok/s` on RTX 3090, `0%` catastrophic forgetting). Each domain leaf owns 6–7 related tools plus its own missing-parameter clarification examples (`ask_clarification`, capped at $\le 15\%$).

```mermaid
flowchart TD
    Z["Post-CODI Latent State z_{K-1} (Frozen Base · 0 LoRA · Q_res^T)"]
    ROOT{"Root Router (CODIRT01 · 2.5 MiB · < 0.02 ms · Live Hot-Plug Mask)"}

    PROSE["class 0: prose\n0 LoRA · Frozen Base · 0 MiB\n242.3 tok/s · 0% forgetting"]
    ESC["escalate (Level 1)\nescalate.toolpack · 14.8 MiB\n• escalate"]

    AUD["audio [6 tools]\naudio.toolpack · 14.8 MiB\n• audio_set_volume\n• audio_mute / audio_unmute\n• audio_set_eq\n• audio_route_output\n• audio_get_status\n+ ask_clarification (<= 15%)"]

    CAL["calendar [7 tools]\ncalendar.toolpack · 14.8 MiB\n• calendar_create_event\n• calendar_list_events\n• calendar_update_event\n• calendar_cancel_event\n• calendar_find_free_slot\n• calendar_set_reminder\n• calendar_rsvp_event\n+ ask_clarification (<= 15%)"]

    DEV["devops [7 tools]\ndevops.toolpack · 14.8 MiB\n• devops_deploy_service\n• devops_rollback_release\n• devops_get_logs\n• devops_scale_replicas\n• devops_check_health\n• devops_create_branch\n• devops_list_prs\n+ ask_clarification (<= 15%)"]

    Z --> ROOT
    ROOT --> PROSE
    ROOT --> ESC
    ROOT --> AUD
    ROOT --> CAL
    ROOT --> DEV
```

---

## Time, Compute & Disk Footprint Budget (`Qwen3.5-4B`)

Measured reference budget on a single **RTX 3090 (24 GB VRAM)** + standard multi-core CPU:

| Step | Command / Tool | Hardware | Peak VRAM | Wall Time | Output on Disk |
|---|---|---|---:|---:|---|
| **1. Schema & Tree** | `tools_schema.json` + `tree_spec.json` | CPU | `0 GB` | `~5 min` | `~12 KB` JSON specs |
| **2. Corpus + Dedup** | `tools/train/gen_corpus.py` | CPU / Teacher API | `0 GB` *(or `2.4 GB` w/ CDNV)* | `1–4 min` *(API)* / `< 3 s` *(offline)* | `~4 MB` (`train.jsonl` + `eval.jsonl`) |
| **3. Partition (0 leak)** | `codi_train.py split-tree` | CPU | `0 GB` | `< 2 s` | 7 partitioned JSONLs + `split_summary.json` |
| **4. Frozen Base** *(once)* | `codi_train.py prepare-base` | 1× GPU | `~16 GB` | `12–18 min` | **`2.16 GiB`** (`base-w4_lm8_g32.bacodi`) + `base_meta.json` |
| **5. CDNV Audit** *(loop)* | `codi_train.py cdnv --engine-backend auto` | `codi-engine` (GPU/CPU) | `~2.4 GB` *(0 PyTorch!)* | `5–20 s` *(`< 1 s` cached `.npz`)* | `cdnv_report.json` + `router_cal_latents.npz` |
| **6A. Train 4 `.toolpack`s** | `codi_train.py toolpack` (`toolpack_std`, `r=16`) | 1× GPU | `~12–16 GB` | `~25–35 min` *(`~6–9 min` each)* | **`4 × 14.8 MiB = 59.2 MiB`** |
| **6B. Calibrate Router** | `codi_train.py router` (+ `CODIRT01` MLP) | 1× GPU | `~10 GB` | `~10–30 s` | **`~2.5 MiB`** (`root.codirouter`) |
| **6C. Hold-Out Eval** | `tools/eval_tooltree_detailed.py` | `codi-engine` (GPU/CPU) | `~2.5 GB` | `~30 s` | `eval_report.json` |
| **7. Publish & Serve** | `manifest` / `publish-hf` + `codi-server` | CPU / GPU | `~2.6 GB` *(serve)* | `1–3 min` *(upload)* | **Total bundle: `~2.22 GiB`** in 1 HF repo |

> **Pre-GPU Discipline:** Run **Step 4 (`prepare-base`) once** per base model lineage, then iterate **Steps 2 → 3 → 5 (`gen_corpus` → `split-tree` → `cdnv`)** until every pair has $\mathrm{CDNV}_{\mathrm{dir}} < 0.15$. Only spend GPU training minutes in **Step 6** once geometry is clean.

---

## Step 1 — Design `tools_schema.json` (20 Tools) & `tree_spec.json` (3 Branches + `escalate`)

Create a working folder for the 20-tool project:

```bash
mkdir -p ./runs/20tools/{specs,raw,split,base,toolpacks,routers,release}
```

### 1.1 The 20-Tool Inventory

| Branch (`.toolpack`) | Count | Tools | Leaf Clarification |
|---|---:|---|---|
| **`audio`** | **6** | `audio_set_volume`, `audio_mute`, `audio_unmute`, `audio_set_eq`, `audio_route_output`, `audio_get_status` | `ask_clarification` ($\le 15\%$) |
| **`calendar`** | **7** | `calendar_create_event`, `calendar_list_events`, `calendar_update_event`, `calendar_cancel_event`, `calendar_find_free_slot`, `calendar_set_reminder`, `calendar_rsvp_event` | `ask_clarification` ($\le 15\%$) |
| **`devops`** | **7** | `devops_deploy_service`, `devops_rollback_release`, `devops_get_logs`, `devops_scale_replicas`, `devops_check_health`, `devops_create_branch`, `devops_list_prs` | `ask_clarification` ($\le 15\%$) |
| **`escalate`** *(L1)* | *1* | `escalate` (complex / multi-domain / out-of-scope handoff) | — |
| **`prose`** *(class 0)* | *0* | *Not a `.toolpack`* — handled by the frozen `.bacodi` base | — |

### 1.2 `runs/20tools/specs/tools_schema.json` (OpenAI Function Schema)

Define all 20 domain tools in standard OpenAI JSON Schema format (excerpt below shows representative tools from each of the 3 branches — follow the exact same structure for all 20):

```json
[
  {
    "type": "function",
    "function": {
      "name": "audio_set_volume",
      "description": "Set the volume percentage of a specific audio channel.",
      "parameters": {
        "type": "object",
        "properties": {
          "channel": {"type": "string", "enum": ["master", "music", "voice", "alerts"]},
          "level": {"type": "integer", "minimum": 0, "maximum": 100},
          "fade_ms": {"type": "integer", "minimum": 0, "maximum": 5000}
        },
        "required": ["channel", "level"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "audio_mute",
      "description": "Mute an audio output channel immediately.",
      "parameters": {
        "type": "object",
        "properties": {
          "channel": {"type": "string", "enum": ["master", "music", "voice", "alerts"]}
        },
        "required": ["channel"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "calendar_create_event",
      "description": "Schedule a new calendar event with title, date, and start time.",
      "parameters": {
        "type": "object",
        "properties": {
          "title": {"type": "string"},
          "date": {"type": "string"},
          "time": {"type": "string"},
          "duration_min": {"type": "integer", "minimum": 5, "maximum": 480}
        },
        "required": ["title", "date", "time"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "devops_deploy_service",
      "description": "Deploy a service version to a target environment.",
      "parameters": {
        "type": "object",
        "properties": {
          "service": {"type": "string"},
          "environment": {"type": "string", "enum": ["dev", "staging", "production"]},
          "version": {"type": "string"}
        },
        "required": ["service", "environment", "version"]
      }
    }
  }
]
```

### 1.3 `runs/20tools/specs/tree_spec.json` (3 Domain Branches + Level 1 `escalate`)

Write the complete `tree_spec.json` assigning all 20 tools to their 3 branches plus the Level 1 `escalate` branch:

```bash
cat <<'EOF' > ./runs/20tools/specs/tree_spec.json
{
  "branches": {
    "audio": {
      "parent": "",
      "description": "Audio channel volume, mute, EQ, routing, and device status",
      "tools": [
        "audio_set_volume",
        "audio_mute",
        "audio_unmute",
        "audio_set_eq",
        "audio_route_output",
        "audio_get_status"
      ]
    },
    "calendar": {
      "parent": "",
      "description": "Calendar events, availability lookup, reminders, and RSVPs",
      "tools": [
        "calendar_create_event",
        "calendar_list_events",
        "calendar_update_event",
        "calendar_cancel_event",
        "calendar_find_free_slot",
        "calendar_set_reminder",
        "calendar_rsvp_event"
      ]
    },
    "devops": {
      "parent": "",
      "description": "Service deployments, rollbacks, logs, scaling, health checks, and Git PRs",
      "tools": [
        "devops_deploy_service",
        "devops_rollback_release",
        "devops_get_logs",
        "devops_scale_replicas",
        "devops_check_health",
        "devops_create_branch",
        "devops_list_prs"
      ]
    },
    "escalate": {
      "parent": "",
      "description": "Escalate complex, multi-step, or out-of-scope requests",
      "tools": ["escalate"]
    }
  }
}
EOF
```

---

## Step 2 — Generate & Deduplicate the Corpus (`gen_corpus.py`)

[`tools/train/gen_corpus.py`](../../../tools/train/gen_corpus.py) synthesizes balanced ChatML JSONL pairs with **zero `<tools>` block**, **zero default system prompt**, exact `<tool_call>` formatting, missing-parameter clarifications, escalation examples, prose negatives, and **n-gram Jaccard near-duplicate filtering** (`--dedup-threshold 0.85`).

If you already built the frozen `.bacodi` base (Step 4), pass `--audit-cdnv-bacodi` to run an **immediate native CDNV check right after generation**:

```bash
# Option A — Teacher LLM (any OpenAI-compatible API: OpenAI, vLLM, SGLang, llama.cpp)
python3 tools/train/gen_corpus.py \
  --tools-schema ./runs/20tools/specs/tools_schema.json \
  --output ./runs/20tools/raw/train.jsonl \
  --eval-out ./runs/20tools/raw/eval.jsonl \
  --eval-ratio 0.20 \
  --language en \
  --api-base https://api.openai.com/v1 \
  --api-key "$OPENAI_API_KEY" \
  --model gpt-4o-mini \
  --per-tool 50 \
  --missing-per-tool 8 \
  --escalate-count 60 \
  --prose-count 200 \
  --missing-param-fn ask_clarification \
  --escalate-fn escalate \
  --dedup-threshold 0.85 \
  --audit-cdnv-bacodi ./runs/20tools/base/base-w4_lm8_g32.bacodi \
  --audit-backend auto \
  --audit-cdnv-json ./runs/20tools/cdnv_raw_tools.json \
  --tokenizer Qwen/Qwen3.5-4B \
  --seed 42
```

For fast offline scaffolding or CI tests without an API key, swap the API flags for `--offline-template` (and omit `--audit-cdnv-bacodi` if you have not run Step 4 yet):

```bash
# Option B — Offline deterministic template mode (0 API key, runs in < 3 s on CPU)
python3 tools/train/gen_corpus.py \
  --tools-schema ./runs/20tools/specs/tools_schema.json \
  --output ./runs/20tools/raw/train.jsonl \
  --eval-out ./runs/20tools/raw/eval.jsonl \
  --eval-ratio 0.20 \
  --language en \
  --offline-template \
  --per-tool 40 \
  --missing-per-tool 6 \
  --escalate-count 50 \
  --prose-count 160 \
  --missing-param-fn ask_clarification \
  --escalate-fn escalate \
  --dedup-threshold 0.85 \
  --seed 42
```

> With 20 tools × (`50` calls + `8` clarifications) + `60` escalations + `200` prose rows, you get `~1,420` raw rows (`~1,136` train / `~284` disjoint eval) before deduplication — compact, balanced, and fast to iterate.

---

## Step 3 — Partition Without Data Leakage (`codi_train.py split-tree`)

`split-tree` strips any residual `<tools>` tags, assigns each tool call and its `ask_clarification` rows to the owning branch, caps leaf clarification ratio at `15%`, samples `router_cal.jsonl` **strictly from `--train`**, and drops any `--eval` prompt whose normalized text appeared in `--train`:

```bash
python3 tools/train/codi_train.py split-tree \
  --train ./runs/20tools/raw/train.jsonl \
  --eval ./runs/20tools/raw/eval.jsonl \
  --tree-spec ./runs/20tools/specs/tree_spec.json \
  --output ./runs/20tools/split \
  --prose-neg-max 400 \
  --router-cal-per-branch 100 \
  --missing-param-fn ask_clarification \
  --missing-param-max-ratio 0.15 \
  --seed 42
```

Expected output layout in `./runs/20tools/split/`:
- `audio.jsonl`, `calendar.jsonl`, `devops.jsonl`, `escalate.jsonl` — per-branch train sets
- `prosa_neg.jsonl` — train prose negatives (passed to `--negatives` during `.toolpack` training)
- `router_cal.jsonl` — balanced 5-class calibration set (`prose`, `audio`, `calendar`, `devops`, `escalate`), **strictly from train**
- `eval_holdout.jsonl` — clean, deduplicated hold-out evaluation set (`0` leakage)
- `split_summary.json` — full counts and `leakage_filtered` audit

---

## Step 4 — Prepare the Frozen 0-OOV Base Model (`codi_train.py prepare-base`)

Run this **once** per base model lineage (`Qwen/Qwen3.5-4B`). It exports a clean `2.16 GiB` `w4_lm8_g32` `.bacodi` with `0` `<tools>`, `0` default system prompt, `FP64` Hadamard rotation $Q_{\text{res}}$, `K=4` CODI steps, and a broad **`49,152`-token 0-OOV vocabulary** (protecting all 256 raw bytes, XML/JSON syntax, and every token seen in `--vocab-corpus`):

```bash
python3 tools/train/codi_train.py prepare-base \
  --base Qwen/Qwen3.5-4B \
  --output ./runs/20tools/base \
  --model-prefix base \
  --profiles w4_lm8_g32 \
  --vocab-max 49152 \
  --codi-steps 4 \
  --vocab-corpus ./runs/20tools/split/router_cal.jsonl \
  --device cuda:0
```

Produces:
- `./runs/20tools/base/base-w4_lm8_g32.bacodi` (`~2.16 GiB`)
- `./runs/20tools/base/base_meta.json` (records `base_fingerprint_sha256` and Hadamard `sign_seed` verified by every `.toolpack`)

---

## Step 5 — Audit Separability with Native CDNV in `codi-engine` & Fix Collisions (`CDNV > 0.15`)

Before spending GPU time training LoRAs, measure **Directional CDNV** ($\mathrm{CDNV}_{\mathrm{dir}}$) over the exact quantized `.bacodi` post-CODI latents $z_{K-1}$ using **`codi-engine` natively** (`--engine-backend auto` — loads **zero PyTorch model weights**!):

```bash
# 5A. Branch-level audit across all 5 root classes (prose, audio, calendar, devops, escalate)
python3 tools/train/codi_train.py cdnv \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/20tools/base/base-w4_lm8_g32.bacodi \
  --data ./runs/20tools/split/router_cal.jsonl \
  --label-field branch \
  --engine-backend auto \
  --cdnv-warn 0.03 \
  --cdnv-high 0.15 \
  --save-latents ./runs/20tools/router_cal_latents.npz \
  --out-json ./runs/20tools/cdnv_branches.json \
  --device cuda:0

# 5B. Optional: tool-vs-tool audit inside a single branch (e.g. devops)
python3 tools/train/codi_train.py cdnv \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/20tools/base/base-w4_lm8_g32.bacodi \
  --data ./runs/20tools/split/devops.jsonl \
  --label-field tool \
  --engine-backend auto \
  --cdnv-warn 0.03 \
  --cdnv-high 0.15 \
  --out-json ./runs/20tools/cdnv_devops_tools.json \
  --device cuda:0
```

### How to Diagnose & Fix a Colliding Pair (`CDNV > 0.15`)

Suppose `cdnv_branches.json` reports a high collision between `audio` and `devops` (for example, because user prompts like *"mute alerts"* and *"silence monitoring alerts"* overlap):

```text
[CDNV] Worst pairs (warn >= 0.03, high >= 0.15):
  1. audio <-> devops       CDNV_dir = 0.184  [HIGH]  <- suggested_merge / sharpen prompts
  2. devops <-> escalate    CDNV_dir = 0.041  [WARN]
  3. calendar <-> prose     CDNV_dir = 0.019  [OK]
```

Follow this fast **3-step pre-GPU fix loop**:

1. **Inspect `misplaced_examples` in the JSON report:**
   ```bash
   python3 -c "import json; r=json.load(open('./runs/20tools/cdnv_branches.json')); print(json.dumps(r['misplaced_examples'][:5], indent=2))"
   ```
   Look at which exact prompts landed closer to the neighbor's centroid (e.g., `"Turn off alerts"` lacking context `State: {"active_channel": "alerts"}` vs `"Silence production pager alerts"`).
2. **Apply one of two surgical fixes:**
   - **Fix A — Sharpen contrastive wording & schema descriptions:** make `audio_mute` explicitly reference *audio/speaker/sound channels* and add realistic `State: {...}` cues in `tools_schema.json` / corpus prompts, then re-run **Step 2 (`gen_corpus.py`)** and **Step 3 (`split-tree`)**.
   - **Fix B — Regroup overlapping tools in `tree_spec.json`:** if two branches truly share the same user intent (e.g., two sub-branches of `devops`), merge them into one branch in `tree_spec.json` and re-run **Step 3 (`split-tree`)** — no corpus regeneration needed!
3. **Re-verify in seconds (or `< 1 s` on cached `.npz`):**
   ```bash
   # Re-extract only modified splits with codi-engine (~5-20 s) or re-check cached .npz (< 1 s):
   python3 tools/train/codi_train.py cdnv \
     --latents ./runs/20tools/router_cal_latents.npz \
     --cdnv-warn 0.03 --cdnv-high 0.15
   ```
   Once every branch pair is below `0.15` (ideally `< 0.03–0.08`), proceed to GPU training in Step 6.

---

## Step 6 — Train 4 `.toolpack`s, Calibrate Router & Evaluate on Hold-Out

### 6A. Train the 4 Modular `.toolpack`s (`toolpack_std`, `r=16`, `14.8 MiB` Each)

During training, `prefill + K=4 CODI` run frozen (`model.disable_adapter(), torch.no_grad()`), and gradients flow **only** through `commit_steps = 1` + completion tokens. Each branch exports pre-rotated `FP16` weights in Hadamard $Q_{\text{res}}$ space + its own CSR Trie + initial router prototype:

```bash
for branch in audio calendar devops escalate; do
  python3 tools/train/codi_train.py toolpack \
    --base Qwen/Qwen3.5-4B \
    --bacodi ./runs/20tools/base/base-w4_lm8_g32.bacodi \
    --branch "${branch}" \
    --data "./runs/20tools/split/${branch}.jsonl" \
    --negatives ./runs/20tools/split/prosa_neg.jsonl \
    --output "./runs/20tools/toolpacks/${branch}.toolpack" \
    --profile toolpack_std \
    --lora-r 16 --lora-alpha 16 \
    --epochs 4 --lr 3e-4 --batch-size 8 --micro-batch 1 \
    --commit-steps 1 --device cuda:0
done
```

Output: `audio.toolpack`, `calendar.toolpack`, `devops.toolpack`, and `escalate.toolpack` (`4 × 14.8 MiB = 59.2 MiB` total).

### 6B. Calibrate the Joint Router (`~10–30 s`, Strictly on `router_cal.jsonl`)

Calibrate the root router over $z_{K-1}$ without touching any LoRA weights:

```bash
python3 tools/train/codi_train.py router \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/20tools/base/base-w4_lm8_g32.bacodi \
  --toolpacks ./runs/20tools/toolpacks \
  --data ./runs/20tools/split/router_cal.jsonl \
  --prose-threshold 0.50 \
  --multi-branch-tau 0.45 \
  --multi-branch-ratio 0.65 \
  --device cuda:0
```

> **Optional `CODIRT01` MLP sidecar (`~2.5 MiB`):** When you grow beyond 4 branches or want nonlinear decision boundaries on $z_{K-1}$, export `runs/20tools/routers/root.codirouter` via `write_codirouter()` in [`tools/train/toolpack_io.py`](../../../tools/train/toolpack_io.py) and pass `--router ./runs/20tools/routers/root.codirouter` below.

### 6C. Evaluate End-to-End on Unseen `eval_holdout.jsonl`

Run live inference through `codi-engine` (`libcodi.so` / `libcodi_cpu.so`) to measure **Routing Accuracy**, **Function-Name Accuracy (`FnName`)**, **Exact Call Accuracy (`FnExact`)**, and **Prose Preservation**:

```bash
python3 tools/eval_tooltree_detailed.py \
  --base-bacodi ./runs/20tools/base/base-w4_lm8_g32.bacodi \
  --toolpacks ./runs/20tools/toolpacks \
  --eval-jsonl ./runs/20tools/split/eval_holdout.jsonl \
  --tokenizer Qwen/Qwen3.5-4B \
  --backend cuda --device 0 \
  --codi-k 4 --commit-steps 1 \
  --constrained-schema \
  --out-json ./runs/20tools/eval_report.json
```

*(If you exported an MLP router sidecar, add `--router ./runs/20tools/routers/root.codirouter`.)*

---

## Step 7 — Generate Manifest, Publish in 1 HF Repo & Launch `codi-server` with Hot-Plug Web UI

### 7A. Build `codi-manifest.json` (`~2 KB`) & Publish to a Single Hugging Face Repo

Everything — the `2.16 GiB` base `.bacodi`, the `4 × 14.8 MiB` `.toolpack`s, and optional `2.5 MiB` `.codirouter` — lives inside **one Hugging Face Hub repository** with native Git tags (`v1.0.0` + `tp/audio-v1`, `tp/calendar-v1`, `tp/devops-v1`, `tp/escalate-v1`) and Git LFS content deduplication:

```bash
# 1. Stage artifacts and generate codi-manifest.json (~2 KB) + HF Model Card README.md
python3 tools/train/codi_train.py manifest \
  --bacodi ./runs/20tools/base \
  --toolpacks ./runs/20tools/toolpacks \
  --routers ./runs/20tools/routers \
  --output-dir ./runs/20tools/release \
  --stage-files \
  --repo-id org/qwen3.5-4b-20tools-codi \
  --version v1.0.0 \
  --base Qwen/Qwen3.5-4B \
  --language en \
  --notes "20-tool Tool Tree: audio (6), calendar (7), devops (7) + escalate"

# 2. Publish to 1 HF Hub repo with bundle + per-branch tags (add --dry-run to preview first)
python3 tools/train/codi_train.py publish-hf \
  --output-dir ./runs/20tools/release \
  --repo-id org/qwen3.5-4b-20tools-codi \
  --version v1.0.0 \
  --tag-toolpacks \
  --commit-message "Release v1.0.0: 20-tool Tool Tree"
```

### 7B. Launch `codi-server` with Live Hot-Plug Checkboxes

Point `--toolpacks-dir` at your toolpacks folder (and optionally `--router` if you exported `root.codirouter`):

```bash
python3 examples/codi_server/server.py \
  --model ./runs/20tools/base/base-w4_lm8_g32.bacodi \
  --tokenizer Qwen/Qwen3.5-4B \
  --toolpacks-dir ./runs/20tools/toolpacks \
  --backend auto --max-slots 8 --port 8080 --api-key codi-dev-key
```

Open **`http://127.0.0.1:8080/`** in your browser:
- Every `.toolpack` in `--toolpacks-dir` appears as a **live Hot-Plug checkbox** (`audio`, `calendar`, `devops`, `escalate`).
- Checking or unchecking any branch immediately calls `POST /v1/toolpacks/load` or `DELETE /v1/toolpacks/{id}` and updates the router's live hot-plug mask in **`0 s`** with zero server restart.
- **Block free-form chat (Tool-Only mode):** toggle the **"Solo tools (bloquear prosa)"** checkbox in the Web UI, start with `--no-prose`, or toggle live via HTTP without restarting (never use a system prompt to block prose):

```bash
# Block prose live (masks class 0 at root router; casual chat routes to escalate/tools)
curl -X POST http://127.0.0.1:8080/v1/router/config \
  -H "Authorization: Bearer codi-dev-key" \
  -H "Content-Type: application/json" \
  -d '{"disable_prose": true}'

# Re-enable prose live
curl -X POST http://127.0.0.1:8080/v1/router/config \
  -H "Authorization: Bearer codi-dev-key" \
  -H "Content-Type: application/json" \
  -d '{"disable_prose": false}'
```

- Test from the CLI with route inspection and live stats:

```bash
python3 examples/codi_cli.py \
  --url http://127.0.0.1:8080 --api-key codi-dev-key \
  --show-route --stats \
  "Set voice volume to 65 and schedule a release review tomorrow at 10:00"
```

---

## Next Steps

- **Iterate on a single branch without touching the rest:** see [Section 5 — Local Recalibration of a Single Sub-Branch](train.md#5-local-recalibration-of-a-single-sub-branch).
- **Deep dive into corpus deduplication and CDNV math:** see the [Corpus & CDNV Guide](corpus.md).
- **Automate pre-flight downloads & live Hub installs (`/v1/hub/install`):** see [Hugging Face Hub Publishing](../huggingface-hub.md).
