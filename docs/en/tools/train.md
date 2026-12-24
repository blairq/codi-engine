# Tool Tree Training & Instrumentation Guide

> Language: **English** | [Versión en Español](../../es/tools/train.md) | [Visual Quickstart (20 Tools)](quickstart-20-tools.md) | [Corpus & CDNV Guide](corpus.md) | [Full English Docs](../README.md) | [Architecture](../architecture.md) | [Hugging Face Hub](../huggingface-hub.md)

This guide explains how to format corpora, design a hierarchical **Tool Tree** (1..4 levels), audit branch separability, train modular **`.toolpack`** adapters (`CODITP01`), calibrate **`MlpRouterTree`** routers (`CODIRT01`), recalibrate individual sub-branches locally, and publish versioned bundles to Hugging Face Hub using [`tools/train/codi_train.py`](../../../tools/train/codi_train.py).

For a complete copy-pasteable visual walkthrough of 20 tools from scratch (with SVG workflow, resource budget, and live Hot-Plug server), start with the **[Visual Quickstart: 20-Tool Tree](quickstart-20-tools.md)**. For generating synthetic corpora from `tools_schema.json`, deduplicating with n-gram Jaccard, zero-leakage partitioning (`split-tree`), and pre-training directional CDNV audits (`cdnv`), see the dedicated **[Corpus & CDNV Guide](corpus.md)** and the CPU-runnable example in [`examples/train_minimal/`](../../../examples/train_minimal/).

---

## End-to-End Tool Tree Workflow

```mermaid
flowchart LR
    SCHEMA["tools_schema.json"]
    GEN["gen_corpus.py (generate + dedup)"]
    SPLIT["codi_train.py split-tree (0 leakage)"]
    CDNV["codi_train.py cdnv (audit collisions)"]
    FIX["Adjust prompts or tree_spec.json"]
    PB["prepare-base (.bacodi)"]
    TP["toolpack (per-branch LoRA)"]
    RT["router (router_cal.jsonl)"]
    EVAL["eval_tooltree_detailed.py"]
    HUB["manifest / publish-hf"]

    SCHEMA --> GEN --> SPLIT --> CDNV
    CDNV -. "CDNV_dir >= 0.15 (iterate pre-GPU)" .-> FIX -. "re-split & re-measure" .-> SPLIT
    CDNV -- "well separated" --> PB --> TP --> RT --> EVAL --> HUB
```

> **Iterate pre-GPU with `cdnv` & `mini-encoder`:** Before training any `.toolpack` on GPU, run `codi_train.py cdnv` on the frozen base latents $z_{K-1}$ (or via a distilled `--mini-encoder` checkpoint) to inspect **CDNV v2** metrics (`CDNV_dir`, `LOO-CODIRT03`, `D_eff`, `rho_codi`) and catch overlapping branches or tools ($\mathrm{CDNV}_{\mathrm{dir}} \ge 0.15$). Loop `cdnv -> adjust prompts or tree_spec.json -> split-tree -> cdnv` until separation is clean — saving hours of GPU training.

---

## 1. JSONL Corpus Format (`0` `<tools>`, `0` Default System Prompt)

`codi-engine` bakes tool knowledge directly into modular LoRA weights instead of stuffing thousands of `<tools>` tokens into the prompt. By default, [`tools/train/dataset.py`](../../../tools/train/dataset.py) strips `<tools>...</tools>` blocks when `--bake-tools` is active and injects **no default system prompt** (`DEFAULT_SHORT_SYSTEM = ""`).

Two input formats are supported transparently (and can be mixed in the same file):

### Format A — `prompt` / `completion`

```json
{"prompt": "<|im_start|>user\nSchedule a design review tomorrow at 10:00 with Alice<|im_end|>\n<|im_start|>assistant\n", "completion": "<tool_call>\n<function=calendar_create_event>\n<parameter=title>Design review</parameter>\n<parameter=date>tomorrow</parameter>\n<parameter=time>10:00</parameter>\n<parameter=attendees>Alice</parameter>\n</function>\n</tool_call><|im_end|>", "kind": "tool"}
{"prompt": "<|im_start|>user\nExplain the difference between TCP and UDP in two sentences.<|im_end|>\n<|im_start|>assistant\n", "completion": "TCP is connection-oriented and guarantees ordered, reliable delivery. UDP is connectionless and trades reliability for lower latency.<|im_end|>", "kind": "prose"}
```

### Format B — OpenAI `messages`

```json
{"messages": [{"role": "user", "content": "Create a branch named feat/auth from main"}, {"role": "assistant", "content": "<tool_call>\n<function=git_create_branch>\n<parameter=name>feat/auth</parameter>\n<parameter=base>main</parameter>\n</function>\n</tool_call>"}], "kind": "tool"}
```

- `kind` values: `"tool"`, `"prose"`, or `"other"` (auto-inferred from `<tool_call>` / `<function=` if omitted).
- Optional `"think"` field (or `<think>...</think>` prefix): used as teacher trace during monolithic CODI distillation (`codi_train.py train --codi-steps K`).
- **Multi-branch router dataset (`router` command):** each row adds a `"branch"` label (`"prose"`, `"<branch_name>"`, or composite `"<branch_a>+<branch_b>"`):

```json
{"prompt": "<|im_start|>user\nWhat is the capital of Japan?<|im_end|>\n<|im_start|>assistant\n", "branch": "prose"}
{"prompt": "<|im_start|>user\nMute desktop notifications<|im_end|>\n<|im_start|>assistant\n", "branch": "audio"}
{"prompt": "<|im_start|>user\nList open pull requests in repo api<|im_end|>\n<|im_start|>assistant\n", "branch": "devops/git"}
{"prompt": "<|im_start|>user\nMute audio alerts and schedule a standup at 9 AM<|im_end|>\n<|im_start|>assistant\n", "branch": "audio+calendar"}
```

Inspect any corpus before training:

```bash
python3 tools/train/codi_train.py inspect \
  --data ./data/calendar/ \
  --tokenizer Qwen/Qwen3.5-4B \
  --bake-tools
```

---

## 2. Designing & Instrumenting the Tool Tree (1..4 Levels)

A well-structured Tool Tree keeps every branch focused (typically 5–30 closely related tools) and cleanly separates **conversation**, **escalation**, and **domain tool execution**:

```text
Root (Level 1 — root.codirouter, parent="")
├── class 0: prose                  <-- NOT a .toolpack (0 LoRA, frozen base at 242.3 tok/s)
├── escalation                      <-- Level 1 sibling .toolpack (escalate to larger model / workflow)
├── audio                           <-- Level 1 branch (or parent node for audio/*)
│   ├── audio/mixer                 <-- Level 2 leaf .toolpack (--parent audio --tree-depth 2)
│   └── audio/dsp                   <-- Level 2 leaf .toolpack (--parent audio --tree-depth 2)
├── calendar                        <-- Level 1 leaf .toolpack (includes leaf clarification examples)
└── devops                          <-- Level 1 parent node (devops.codirouter, parent="devops")
    ├── devops/git                  <-- Level 2 leaf .toolpack (--parent devops --tree-depth 2)
    └── devops/k8s                  <-- Level 2 parent node (devops_k8s.codirouter)
        └── devops/k8s/logs         <-- Level 3 leaf .toolpack (--parent devops/k8s --tree-depth 3)
```

### Three Architectural Rules

1. **Prose is always `class 0` at the root (`0` LoRA):**
   - Never train a `.toolpack` for general chat.
   - Include diverse prose examples (`"branch": "prose"`) in the root router dataset and optionally pass `--negatives ./prose_negatives.jsonl` when training each branch so the branch's binary probe and negative prototype stay sharp.
   - **Want to block free-form chat completely (Tool-Only mode)?** Do **not** inject a system prompt ("never reply in prose") — that shifts $z_{K-1}$, wastes prefill tokens, and is still probabilistic. Instead, toggle `disable_prose` at runtime (masks `class 0` at the root router so every prompt routes to a domain tool branch or `escalation`):
     - Startup flag: `--no-prose` on `codi-server` or `codi_cli.py`
     - Live HTTP toggle (no restart): `POST /v1/router/config` with `{"disable_prose": true}` (or `false` to re-enable)
     - Web UI: check **"Solo tools (bloquear prosa)"** in the Tool Tree panel
     - C / Python API: `RouterConfig(disable_prose=True)` via `set_router_config(...)`
2. **Zero-Shot Escalation via Epistemic Regime `D` (replaces supervised `escalate` cartridges):**
   - Prefer the built-in **Epistemic Detector** (`codi_runtime.epistemic`) over training a supervised `escalate` branch. Supervised negative branches try to model the infinite complement of the domain and frequently collide in CDNV with real branches; Regime `D` (`Frontera Epistémica`) detects out-of-distribution queries, inter-cluster cavities, and high factual entropy **zero-shot** via `r_perp_raw`, `d_maha_cls`, and `h_payload`. See the **[Epistemic & Knowledge Guide](../epistemic-and-knowledge.md)**.
   - Only add a dedicated Level 1 `escalation` `.toolpack` if your workflow specifically requires emitting a structured `<function=escalate_request>` tool call for a known, well-defined set of escalation intents.
3. **Missing-data / clarification (`missing_info` / `ask_clarification`) belongs inside each leaf `.toolpack`:**
   - Whether a required parameter is missing depends on that leaf's specific tools and entities (for example, `calendar_create_event` missing a date/time, or `git_merge` missing a target branch).
   - Include `10–20%` clarification examples directly inside each leaf's training JSONL (either a structured `<function=ask_clarification>` call or a concise natural-language question) so the leaf handles incomplete prompts without misrouting to prose.

---

## 3. Choosing a `.toolpack` Profile

Every `.toolpack` stores only the `(layer_idx, target_id)` pairs defined by its profile (`Qwen3.5-4B`, 32 layers):

| Profile | Active Layers | Projections (`LoraTargetId`) | FP16 Size (`r=8`) | FP16 Size (`r=16`) | When to Use |
|---|---|---|---:|---:|---|
| `toolpack_lite` | `16..31` | `GDN_OUT`, `ATTN_O`, `MLP_DOWN` | `4.50 MiB` | `9.00 MiB` | Small leaves (1–8 tools), CPU / edge targets |
| **`toolpack_std`** *(default)* | `16..31` | `GDN_IN_QKV`, `GDN_OUT`, `ATTN_Q/V/O`, `MLP_DOWN` | **`7.34 MiB`** | **`14.69 MiB`** | Best default balance of accuracy, size, and latency |
| **`toolpack_knowledge`** | `10..31` | `GDN_OUT`, `ATTN_O`, `MLP_GATE/UP/DOWN` | `15.50 MiB` | **`31.00 MiB`** | Pure knowledge cartridges (`--pack-mode knowledge`, FFN key-value memory) |
| **`toolpack_rich`** | `16..31` | `GDN_IN_QKV`, `GDN_OUT`, `ATTN_Q/K/V/O`, `MLP_GATE/UP/DOWN` | `13.34 MiB` | **`26.69 MiB`** | Dense branches (10–30+ tools) or rich argument schemas |
| `toolpack_all_mid` | `0..31` | `GDN_OUT`, `ATTN_O`, `MLP_DOWN` | `9.00 MiB` | `18.00 MiB` | Syntax very far from the frozen base distribution |
| `toolpack_full` | `0..31` | All 10 primary projections (`0..9`) | `29.06 MiB` | `58.13 MiB` | Macro-branches of 50+ tools |

> **Why upper half (`16..31`) is the default:** Layers `0..15` compute shared semantics during frozen `prefill + K CODI` steps, while layers `16..31` specialize in function selection, argument extraction, and `<tool_call>` formatting — halving file size and reducing `top-2` interference.

---

## 4. End-to-End Commands (`codi_train.py`)

### Step 1 — `prepare-base`: Export the Frozen `.bacodi` Base

Run this **once** per base model lineage. It creates a clean `.bacodi` with `0` `<tools>`, `0` default system prompt, broad active vocabulary (`49,152` tokens protecting all bytes, XML tags, JSON punctuation, and optional `--vocab-corpus` tokens), `FP64` Hadamard rotation `Q_res`, and `base_meta.json` containing `base_fingerprint_sha256`.

Pass `--atomic-tool-tokens` to add universal atomic XML tool-call syntax tokens (plus JSON state punctuation via `--atomic-json-tokens`, enabled by default with it) initialized via Fast Vocabulary Transfer (FVT). Optionally pass `--train-state-reader-steps N` (with `--state-reader-layer-end 3`) to warm up the atomic tokens and low-layer `L0..L3` state reader with a prose KL anchor before merging into the frozen base weights:

```bash
python3 tools/train/codi_train.py prepare-base \
  --base Qwen/Qwen3.5-4B \
  --output ./runs/base \
  --model-prefix base \
  --profiles w4_lm8_g32,e8_mlp_w3_gdn \
  --vocab-max 49152 \
  --codi-steps 4 \
  --atomic-tool-tokens \
  --train-state-reader-steps 0 \
  --vocab-corpus ./data/all_domains_sample.jsonl \
  --device cuda:0
```

### Step 2 — `toolpack` & `train-tree`: Train & Export Modular Branches

During training, `prefill + K CODI steps` run under `model.disable_adapter(), torch.no_grad()` so gradients flow **only** through `commit_steps = 1` + completion tokens. Upon export, LoRA weights are pre-rotated in `FP64` into `Q_res` space, Frobenius-balanced into `FP16`, verified for `< 2e-3` max-abs parity, and bundled with their branch Trie (`Section 4`) and initial router prototype (`Section 1B`).

**Recommended v2 `.toolpack` & `train-tree` flags:**
- `--asvd-energy 0.98`: exact $r \times r$ Activation-Weighted SVD compression retaining 98% activation energy (compact, clean rank pruning).
- `--readout-adapter` (`--readout-rank 32`): modular rank-$r$ readout residual adapter right before `lm_head` inside `.toolpack`.
- `--codi-distill-weight 0.15` (optional `--codi-distill-min-weight`): intra-branch Logit-KL CODI distillation against the symbolic plan.
- `--permute-state-lists`: domain-agnostic State-Set Permutation Equivariance (shuffles unordered entity lists in JSON state during training).
- `--entropy-value-focus`: domain-agnostic 10:1 Entropy-Classified Value-Focus loss (auto-detects grounded vs open-prose slots from corpus).
- `--fact-token-weight 2.5`: domain-agnostic loss boost for digits, codes, units, and mid-sentence entities when training `--pack-mode knowledge` with `--profile toolpack_knowledge`.
- `--minority-floor 1.0`: minimum per-function weight floor for `minority_balance` so multi-mode tools are never under-weighted.
- `--devices 0,1` (`train-tree`): parallelize branch training across multiple GPUs automatically.

```bash
# Recommended: train all dirty/untrained branches + CODIRT03 router in one command (multi-GPU ready)
python3 tools/train/codi_train.py train-tree \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --tree-spec ./specs/tree_spec.json \
  --tools-schema ./specs/tools_schema.json \
  --split-dir ./out/split \
  --toolpacks-dir ./runs/toolpacks \
  --routers-dir ./runs/routers \
  --profile toolpack_std \
  --lora-r 16 --lora-alpha 16 --epochs 4 \
  --asvd-energy 0.98 \
  --readout-adapter \
  --codi-distill-weight 0.15 \
  --permute-state-lists \
  --entropy-value-focus \
  --minority-floor 1.0 \
  --devices 0,1

# Or train a single Level 1 leaf branch manually: calendar
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch calendar \
  --description "Calendar events, reminders, and availability" \
  --data ./data/calendar/ \
  --negatives ./data/prose_negatives.jsonl \
  --output ./runs/toolpacks/calendar.toolpack \
  --profile toolpack_std \
  --lora-r 16 --lora-alpha 16 \
  --epochs 4 --lr 3e-4 --batch-size 8 --micro-batch 1 \
  --asvd-energy 0.98 --readout-adapter \
  --codi-distill-weight 0.15 --permute-state-lists \
  --commit-steps 1 --device cuda:0

# Level 1 derivation / escalation branch
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch escalation \
  --description "Escalate complex queries to external reasoning model" \
  --data ./data/escalation/ \
  --negatives ./data/prose_negatives.jsonl \
  --output ./runs/toolpacks/escalation.toolpack \
  --profile toolpack_lite \
  --lora-r 16 --lora-alpha 16 \
  --epochs 3 --device cuda:0

# Knowledge cartridge (--pack-mode knowledge: unconstrained prose, has_trie=False)
# Declare "mode": "knowledge" and "tools": [] in specs/tree_spec.json to include in train-tree
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch tech_manual \
  --pack-mode knowledge \
  --description "Technical reference manual and operating procedures" \
  --data ./data/tech_manual/ \
  --negatives ./data/prose_negatives.jsonl \
  --output ./runs/toolpacks/tech_manual.toolpack \
  --profile toolpack_std \
  --lora-r 16 --lora-alpha 16 --epochs 4 \
  --readout-adapter --readout-rank 32 \
  --asvd-energy 0.98 \
  --device cuda:0

# Level 2 hierarchical sub-branch: devops/git (parent = "devops")
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch devops/git \
  --parent devops \
  --tree-depth 2 \
  --description "Git branches, commits, diffs, and pull requests" \
  --data ./data/devops_git/ \
  --negatives ./data/prose_negatives.jsonl \
  --output ./runs/toolpacks/devops_git.toolpack \
  --profile toolpack_std \
  --lora-r 16 --lora-alpha 16 \
  --asvd-energy 0.98 --readout-adapter \
  --epochs 4 --device cuda:0
```

### Step 3 — `router` & `train_mlp_router_tree.py`: Calibrate `CODIRT03` Routing & Dual Anytime Halting (~10 s)

Calibrate the joint router over the frozen base's post-CODI latents $z_{K-1}$ without retraining any LoRA weights. For production Tool Trees, use [`tools/train/train_mlp_router_tree.py`](../../../tools/train/train_mlp_router_tree.py) with **`CODIRT03`** (`--router-type mproto`, Spherical K-Means INT8), optional `k=0`/`k=4` latent fusion (`--fuse-k0-k4`), and dual anytime tables (`--dual-anytime`) for **Anytime Banach CODIRT03** serving (`codi_server --banach-tau 0.70`):

```bash
# Recommended: train CODIRT03 router with k=0/k=4 fusion + companion k=0 dual-anytime table
python3 tools/train/train_mlp_router_tree.py \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --tree-spec ./specs/tree_spec.json \
  --data ./out/split/router_cal.jsonl \
  --out-dir ./runs/routers \
  --router-type mproto \
  --fuse-k0-k4 --k0-weight 0.35 \
  --dual-anytime \
  --device 0

# Serve with Anytime Banach CODIRT03 halting + Epistemic Detector:
python3 examples/codi_server/server.py \
  --model ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpacks-dir ./runs/toolpacks \
  --router ./runs/routers/root.codirouter \
  --banach-tau 0.70 \
  --epistemic-cal ./runs/routers/epistemic_cal.npz

# Lightweight linear/joint router calibration via codi_train.py router:
python3 tools/train/codi_train.py router \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpacks ./runs/toolpacks \
  --data ./data/val_multibranch.jsonl \
  --prose-threshold 0.50 \
  --multi-branch-tau 0.45 \
  --multi-branch-ratio 0.65 \
  --device cuda:0
```

### Step 4 — `manifest` & `publish-hf`: Package and Publish to Hugging Face Hub

`codi_train.py manifest` inspects your `.bacodi`, `.toolpack`, and `.codirouter` binaries via [`python/codi_runtime/hub.py`](../../../python/codi_runtime/hub.py), writes the `~2 KB` `codi-manifest.json` (`codi_hub_manifest_v1`) + standard HF Model Card `README.md`, and `publish-hf` uploads to a single Hugging Face Hub repo with native bundle tags (`v1.0.0`) and per-branch tags (`tp/<branch>-v1`). See [docs/en/huggingface-hub.md](../huggingface-hub.md) for the full manifest schema and live `/v1/hub/install` endpoints.

```bash
# Generate ~2 KB codi-manifest.json + HF Model Card README.md (and stage files into ./release)
python3 tools/train/codi_train.py manifest \
  --bacodi ./runs/base \
  --toolpacks ./runs/toolpacks \
  --routers ./runs/routers \
  --output-dir ./release \
  --stage-files \
  --repo-id org/qwen3.5-4b-codi-tooltree \
  --version v1.0.0 \
  --base Qwen/Qwen3.5-4B \
  --language en,es \
  --notes "Initial Tool Tree release"

# Publish full bundle to a single HF Hub repo and tag v1.0.0 + tp/<branch>-v1
python3 tools/train/codi_train.py publish-hf \
  --output-dir ./release \
  --repo-id org/qwen3.5-4b-codi-tooltree \
  --version v1.0.0 \
  --tag-toolpacks \
  --commit-message "Initial release v1.0.0"
```

---

## 5. Local Recalibration of a Single Sub-Branch

One of the core advantages of `MlpRouterTree` is **localized iteration**. Suppose you add new tools to `devops/git` or add a new sibling `devops/ci` under `devops`:

1. **Train or update ONLY the affected leaf** (`devops_git.toolpack` or `devops_ci.toolpack`) against the same frozen `.bacodi` base (`~5–10 min`). No other `.toolpack` is touched.
2. **Recalibrate ONLY the `devops` parent router** (`routers/devops.codirouter`, `parent="devops"`), using only the labeled examples for `devops/*` children (`~10 s`). The root router (`root.codirouter`) and all sibling domains (`audio`, `calendar`, `escalation`) remain untouched.
3. **Hot-swap in production** via `POST /v1/toolpacks/load` (or restart/reload the sub-branch router) and optionally publish an incremental tag (`tp/devops-git-v2`) to Hugging Face Hub **without duplicating the `2.26 GiB` `.bacodi` base**:

```bash
# 1. Retrain only devops/git
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch devops/git --parent devops --tree-depth 2 \
  --data ./data/devops_git_v2/ \
  --output ./runs/toolpacks/devops_git.toolpack \
  --profile toolpack_std --lora-r 16 --epochs 4

# 2. Recalibrate only the devops sub-branch group
python3 tools/train/codi_train.py router \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpacks ./runs/toolpacks/devops_git.toolpack,./runs/toolpacks/devops_k8s.toolpack \
  --data ./data/val_devops_subbranch.jsonl

# 3. Incrementally merge manifest and publish + tag only the updated branch (tp/devops-git-v2)
python3 tools/train/codi_train.py publish-hf \
  --toolpacks ./runs/toolpacks/devops_git.toolpack \
  --routers ./runs/routers/devops.codirouter \
  --output-dir ./release --stage-files \
  --repo-id org/qwen3.5-4b-codi-tooltree \
  --version v1.0.1 --tag-toolpacks \
  --notes "Update devops/git v2 + recalibrated devops router"
```

---

## 6. Monolithic SFT / CODI Pipeline (`inspect`, `train`, `export`, `all`)

When you prefer a single merged `.bacodi` without modular `.toolpack` hot-plugging, `codi_train.py` also provides the monolithic pipeline:

```bash
# Full monolithic run: inspect -> train (CODI K=4 with BPTT) -> export (.bacodi w4 + e8)
python3 tools/train/codi_train.py all \
  --config tools/train/example_config.json \
  --data ./data/monolithic_corpus/ \
  --output ./runs/monolithic \
  --codi-steps 4 --bake-tools --fsdp
```

---

## Verification & Evaluation

After training your Tool Tree, verify end-to-end routing, per-branch function accuracy, and prose preservation with [`tools/eval_tooltree_detailed.py`](../../../tools/eval_tooltree_detailed.py):

```bash
python3 tools/eval_tooltree_detailed.py \
  --model ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpacks-dir ./runs/toolpacks \
  --router ./runs/routers/root.codirouter \
  --data ./data/val_multibranch.jsonl
```
