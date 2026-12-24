# Tool Tree Corpus Generation, Partitioning & CDNV Audit Guide

> Language: **English** | [Versión en Español](../../es/tools/corpus.md) | [Tool Tree Training Guide](train.md) | [Full English Docs](../README.md) | [Architecture](../architecture.md)

This guide covers the complete **pre-training data engineering workflow** for `codi-engine` Tool Trees: defining `tools_schema.json` and `tree_spec.json`, generating balanced JSONL corpora with [`tools/train/gen_corpus.py`](../../../tools/train/gen_corpus.py) (using an OpenAI-compatible teacher LLM or `--offline-template`), deduplicating via n-gram Jaccard similarity, partitioning with **zero data leakage** via `codi_train.py split-tree`, and auditing branch/tool separability with **directional CDNV** (`codi_train.py cdnv`) before spending GPU hours training `.toolpack` adapters.

---

## 1. Where Every Step Fits in the End-to-End Tool Tree Workflow

The full lifecycle separates **fast data & geometry iteration** (left) from **GPU adapter training & deployment** (right):

```mermaid
flowchart LR
    SCHEMA["tools_schema.json"]
    GEN["gen_corpus.py (generate + Jaccard dedup)"]
    SPLIT["codi_train.py split-tree (0 data leakage)"]
    CDNV["codi_train.py cdnv (audit collisions before GPU)"]
    FIX["Adjust prompts or tree_spec.json"]
    PB["prepare-base (.bacodi frozen base)"]
    TP["toolpack (per-branch LoRA + Trie)"]
    RT["router (calibrate on router_cal.jsonl)"]
    EVAL["eval_tooltree_detailed.py (eval_holdout.jsonl)"]
    HUB["manifest / publish-hf (codi-manifest.json)"]

    SCHEMA --> GEN --> SPLIT --> CDNV
    CDNV -. "CDNV_dir >= 0.15 (iterate pre-GPU)" .-> FIX -. "re-split & re-measure" .-> SPLIT
    CDNV -- "clean separation" --> PB --> TP --> RT --> EVAL --> HUB
```

> **Pre-GPU Iteration Loop (`cdnv -> adjust -> cdnv`):** Always run `codi_train.py cdnv` on the frozen base latents $z_{K-1}$ **before** training `.toolpack` LoRAs. If two branches or tools show high directional overlap ($\mathrm{CDNV}_{\mathrm{dir}} \ge 0.15$), tighten their contrastive user utterances or regroup them in `tree_spec.json`, re-run `split-tree`, and re-verify with `cdnv` (which runs in `< 1 s` on cached `.npz` latents or a few seconds on the frozen base) — avoiding wasted GPU training runs.

---

## 2. Defining `tools_schema.json` and `tree_spec.json`

### 2.1 `tools_schema.json` (Standard OpenAI Function Schema)

[`tools/train/gen_corpus.py`](../../../tools/train/gen_corpus.py) reads any standard OpenAI tool list (`[{"type": "function", "function": {...}}]`, `{"tools": [...]}`, or flat `[{"name": ..., "parameters": {...}}]`) for any domain:

```json
[
  {
    "type": "function",
    "function": {
      "name": "audio_set",
      "description": "Set the volume level of an audio channel.",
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
      "name": "calendar_add",
      "description": "Schedule a new event in the calendar.",
      "parameters": {
        "type": "object",
        "properties": {
          "title": {"type": "string"},
          "date": {"type": "string"},
          "time": {"type": "string"}
        },
        "required": ["title", "date", "time"]
      }
    }
  }
]
```

### 2.2 `tree_spec.json` (Flat or Hierarchical 1..4-Level Branches)

`tree_spec.json` maps every leaf branch to its optional `parent` and its list of `tools`. General conversation (`"prose"`) is **never** declared as a branch — it is always root class 0 (`0` LoRA).

```json
{
  "branches": {
    "audio": {
      "parent": "",
      "description": "Audio channel volume and mute controls",
      "tools": ["audio_set", "audio_mute"]
    },
    "calendar": {
      "parent": "",
      "description": "Calendar event creation and lookup",
      "tools": ["calendar_add", "calendar_list"]
    },
    "devops/git": {
      "parent": "devops",
      "description": "Git branches, status, and pull requests",
      "tools": ["git_create_branch", "git_status"]
    },
    "escalate": {
      "parent": "",
      "description": "Escalate complex or out-of-scope requests",
      "tools": ["escalate"]
    }
  }
}
```

---

## 3. Generating Balanced Corpora with `gen_corpus.py`

[`tools/train/gen_corpus.py`](../../../tools/train/gen_corpus.py) synthesizes clean ChatML JSONL rows with **zero `<tools>` block** and **zero default system prompt**, covering four balanced categories:

1. **Exact tool calls** — formatted deterministically as `<tool_call>\n<function=...>\n<parameter=...></parameter>\n</function>\n</tool_call><|im_end|>` with dynamic `State: {...}` (`en`) or `Estado: {...}` (`es`, `pt`) context.
2. **Missing-parameter clarifications** (`--missing-param-fn ask_clarification`) — omits a required argument and records `"tool": "<original_tool>"` in metadata so `split-tree` automatically places it inside the original tool's leaf branch.
3. **Entity-missing-from-state contrastive pairs** (`--grounding-missing-ratio 0.15`) — automatically clones a fraction of valid tool rows with the referenced state entity removed so leaf adapters learn grounded abstention instead of hallucinating missing entities (`0.0` disables).
4. **Derivation / escalation** (`--escalate-fn escalate` or `derivar`) — complex, multi-step, or out-of-scope prompts routed to a Level 1 sibling branch.
5. **General prose negatives** (`kind="prose"`, `branch="prose"`) — conversational/general-knowledge pairs used as router negatives and `--negatives` during `.toolpack` training.

### v2 Capacity Audit by Latent Dimension `D` & Online Mini-Encoder Dedup

- **Per-branch capacity audit (`--tree-spec`, `--model-hidden-size`, `--bacodi`):** `gen_corpus.py` checks how many tools and parameters each leaf branch packs relative to the target model's hidden dimension $D$ (auto-read from `--bacodi` or set via `--model-hidden-size`, default `2560`), warning early if a branch is overcrowded before spending GPU time.
- **Online latent near-duplicate filtering (`--mini-encoder`, `--online-dedup-cos`):** when passed a distilled `MiniEncoder` `.pt` checkpoint, `gen_corpus.py` filters semantically near-duplicate tool prompts in latent space online during generation.

### Mode A — Teacher LLM (Any OpenAI-Compatible Endpoint)

Works with OpenAI, vLLM, SGLang, llama.cpp server, or any OpenAI-compatible `/v1/chat/completions` endpoint:

```bash
python3 tools/train/gen_corpus.py \
  --tools-schema ./tools_schema.json \
  --tree-spec ./tree_spec.json \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --output ./data/raw/train.jsonl \
  --eval-out ./data/raw/eval.jsonl \
  --eval-ratio 0.20 \
  --language en \
  --api-base https://api.openai.com/v1 \
  --api-key "$OPENAI_API_KEY" \
  --model gpt-4o-mini \
  --per-tool 40 \
  --missing-per-tool 6 \
  --grounding-missing-ratio 0.15 \
  --escalate-count 30 \
  --prose-count 80 \
  --missing-param-fn ask_clarification \
  --escalate-fn escalate \
  --dedup-threshold 0.85 \
  --seed 42
```

**What the teacher path does**

- **Varied registers:** every batch asks for a different way of speaking (terse, colloquial, indirect, polite, hurried, with context). `--language es_ar` uses Rioplatense voseo.
- **Validated labels:** rows are dropped when parameters fall outside the schema, dates are relative where `YYYY-MM-DD` is required, a value is not stated in the message, or internal function names leak into the text.
- **Blind second reading (`--teacher-verify`, on by default):** the teacher labels each message again without seeing the first label, and only matching rows are kept. It costs extra tokens; turn it off with `--no-teacher-verify`.
- **Prose in four topics:** small talk, general questions, writing favours, and tool look-alikes that request no action. Aim for prose to be 30% to 50% of the corpus.
- **Partial state (`--state-ratio 0.5`):** half of the requests carry no `State`, as in a real chat.
- `--concurrency` sets the parallel requests and `--teacher-extra-body` adds server-specific fields, such as `'{"chat_template_kwargs": {"enable_thinking": false}}'` on vLLM with reasoning models.

The summary reports `teacher_rejected` with the number of drops per reason.

### Mode B — Offline Template Mode (Zero API Key, Instant Scaffolding & CI)

> **For tests and scaffolding only.** This mode builds sentences out of the function name, so a model trained on them misses natural requests. Use Mode A for a real corpus.

Pass `--offline-template` to synthesize diverse, deterministic JSONL examples directly from JSON Schema types (`enum`, `integer`, `number`, `boolean`, `string`, `array`) with zero external network calls:

```bash
python3 tools/train/gen_corpus.py \
  --tools-schema examples/train_minimal/tools_schema.json \
  --tree-spec examples/train_minimal/tree_spec.json \
  --model-hidden-size 2560 \
  --output ./out/raw/train.jsonl \
  --eval-out ./out/raw/eval.jsonl \
  --eval-ratio 0.20 \
  --language en \
  --offline-template \
  --per-tool 24 \
  --missing-per-tool 5 \
  --grounding-missing-ratio 0.15 \
  --escalate-count 20 \
  --prose-count 40 \
  --missing-param-fn ask_clarification \
  --escalate-fn escalate \
  --dedup-threshold 0.85 \
  --seed 42
```

### N-Gram Jaccard Deduplication

Both modes automatically run `deduplicate_by_jaccard()` (from [`tools/train/corpus_tools.py`](../../../tools/train/corpus_tools.py)) before writing outputs:

- Exact normalized duplicates are always removed.
- Any candidate whose n-gram Jaccard similarity $\mathrm{J}(A, B) = \frac{|A \cap B|}{|A \cup B|}$ against an already-kept prompt reaches `--dedup-threshold` (default `0.85`, `--dedup-ngram 3`, `--dedup-mode char|word`) is discarded.
- Pass `--dedup-threshold 0` to keep only exact deduplication.

---

## 4. Partitioning with Zero Data Leakage (`codi_train.py split-tree`)

`codi_train.py split-tree` calls `split_corpus_for_tree()` in [`tools/train/corpus_tools.py`](../../../tools/train/corpus_tools.py) to prepare every file needed by `toolpack`, `router`, and `eval_tooltree_detailed.py`:

```bash
python3 tools/train/codi_train.py split-tree \
  --train ./out/raw/train.jsonl \
  --eval ./out/raw/eval.jsonl \
  --tree-spec examples/train_minimal/tree_spec.json \
  --output ./out/split \
  --prose-neg-max 400 \
  --router-cal-per-branch 100 \
  --missing-param-fn ask_clarification \
  --missing-param-max-ratio 0.15 \
  --seed 42
```

### What `split-tree` Guarantees

| Guarantee | Details |
|---|---|
| **Automatic `<tools>` stripping** | Runs `strip_tools_from_prompt(..., short_system="")` on every train and eval row (supports both Format A and OpenAI Format B `messages`). |
| **Leaf branch assignment** | Maps each tool call via `tree_spec.json`; routes `missing_param_fn` calls to the original tool's branch via `tool`/`herramienta` metadata; assigns prose to `"prose"`. |
| **Missing-param ratio cap** | Caps `missing_param_fn` to at most `--missing-param-max-ratio` (default `0.15`) per leaf branch so the adapter never over-triggers clarifications on complete requests. |
| **Strict `0` data leakage** | `router_cal.jsonl` is sampled **exclusively from `--train`**. `eval_holdout.jsonl` comes from `--eval`, is internally deduplicated, and automatically drops any prompt whose normalized text appeared in `--train`. |
| **Linear `@@TP` progress** | Reports exact item/file progress in every phase (`cargar_spec`, `procesar_train`, `balancear_escribir`, `procesar_eval`). |

### Generated Output Directory

```text
out/split/
├── audio.jsonl           # Leaf branch train corpus (tools in "audio" + capped missing_param)
├── calendar.jsonl        # Leaf branch train corpus (tools in "calendar" + capped missing_param)
├── devops_git.jsonl      # Hierarchical branch "devops/git" (sanitized filename, parent="devops")
├── escalate.jsonl        # Level 1 escalation branch train corpus
├── prosa_neg.jsonl       # Up to --prose-neg-max train prose negatives (--negatives for toolpack)
├── router_cal.jsonl      # Balanced multi-branch + prose calibration set (STRICTLY from train)
├── eval_holdout.jsonl    # Clean, deduplicated hold-out eval set (0 overlap with train/router_cal)
└── split_summary.json    # Full counts, missing-param ratios, and leakage audit metrics
```

---

## 5. CDNV v2 Audit & Model-Coupled Mini-Encoder (`cdnv`, `mini-encoder`)

Before spending GPU time training `.toolpack` branches, audit whether your branches (or tools within a branch) collide in the frozen base model's post-CODI latent space $z_{K-1}$ using **CDNV v2**: Directional Class-Distance Normalized Variance (*arXiv 2603.03530*) paired with **LOO-CODIRT03** leave-one-out router accuracy, effective dimensionality **$D_{\mathrm{eff}}$**, and CODI contraction ratio **$\rho_{\mathrm{codi}}$**.

### Definition & v2 Metrics

Each latent vector $x \in \mathbb{R}^{D}$ is normalized onto the `RMSNorm` unit sphere $x_{\mathrm{unit}} = \frac{x}{\|x\|_2}\sqrt{D}$. For every pair of classes $(A, B)$ with centroids $\mu_A, \mu_B$, difference vector $d = \mu_B - \mu_A$, and unit direction $u = d / \|d\|_2$:

$$\mathrm{Var}_A = \frac{1}{|A|} \sum_{x \in A} \big((x - \mu_A) \cdot u\big)^2, \qquad \mathrm{Var}_B = \frac{1}{|B|} \sum_{x \in B} \big((x - \mu_B) \cdot u\big)^2$$

$$\mathrm{CDNV}_{\mathrm{dir}}(A, B) = \frac{\mathrm{Var}_A + \mathrm{Var}_B}{2\,\|d\|_2^2}$$

Alongside $\mathrm{CDNV}_{\mathrm{dir}}$, the CDNV v2 report computes:
- **`LOO-CODIRT03`**: exact leave-one-out accuracy of the Spherical K-Means `CODIRT03` router on the same latents (direct predictor of production routing accuracy).
- **`D_eff`**: participation-ratio effective dimensionality of the latent cloud.
- **`rho_codi`**: ratio measuring how strongly CODI steps contract intra-class spread relative to inter-class separation.

### Interpreting Thresholds

| Range of $\mathrm{CDNV}_{\mathrm{dir}}$ | Severity | Interpretation & Action |
|---|---|---|
| **`< 0.03`** | `OK` | **Well-separated classes.** The `CODIRT03` or MLP router on $z_{K-1}$ will separate these branches cleanly. |
| **`0.03 – 0.15`** | `WARN` | **Moderate overlap.** Inspect `misplaced_examples` in the JSON report; add a few contrastive phrasing examples if boundary prompts look ambiguous. |
| **`>= 0.15`** | `HIGH` | **High collision (`suggested_merges`).** The two classes heavily overlap along the line connecting their centroids. Either sharpen contrastive prompts/tool descriptions **or** merge/regroup the branches in `tree_spec.json` before training LoRAs. |

### Distilling a Model-Coupled Mini-Encoder (`codi_train.py mini-encoder`)

To iterate on corpus phrasing or run online latent deduplication (`gen_corpus.py --mini-encoder`) without repeatedly loading the full `.bacodi` model, distill a compact 2-layer bidirectional `MiniEncoder` (`--d-mini 256`, `--n-layers 2`) onto cached $z_{K-1}$ latents:

```bash
python3 tools/train/codi_train.py mini-encoder \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --base Qwen/Qwen3.5-4B \
  --latents ./out/router_cal_latents.npz \
  --data ./out/split/router_cal.jsonl \
  --output ./runs/mini_encoder.pt \
  --d-mini 256 --n-layers 2 --epochs 8 \
  --device cuda:0
```

### Running `codi_train.py cdnv`

```bash
# Option 1 — Extract z_{K-1} directly via codi-engine on the exact quantized .bacodi (zero PyTorch weights!)
python3 tools/train/codi_train.py cdnv \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --data ./out/split/router_cal.jsonl \
  --label-field branch \
  --engine-backend auto \
  --cdnv-warn 0.03 \
  --cdnv-high 0.15 \
  --save-latents ./out/router_cal_latents.npz \
  --out-json ./out/cdnv_report.json \
  --device cuda:0

# Option 1b — Fast CDNV v2 audit via a distilled Mini-Encoder (no .bacodi load needed!)
python3 tools/train/codi_train.py cdnv \
  --mini-encoder ./runs/mini_encoder.pt \
  --data ./out/split/router_cal.jsonl \
  --label-field branch \
  --out-json ./out/cdnv_mini_report.json

# Option 1c — Audit CDNV right after generating a corpus with gen_corpus.py
python3 tools/train/gen_corpus.py \
  --tools-schema ./examples/train_minimal/tools_schema.json \
  --tree-spec ./examples/train_minimal/tree_spec.json \
  --output ./out/corpus_train.jsonl --offline-template \
  --audit-cdnv-bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --audit-backend auto --audit-cdnv-json ./out/cdnv_audit.json

# Option 2 — Instant CPU re-analysis (< 1 s) from pre-extracted .npz (arrays 'X' and 'y')
python3 tools/train/codi_train.py cdnv \
  --latents ./out/router_cal_latents.npz \
  --cdnv-warn 0.03 \
  --cdnv-high 0.15 \
  --out-json ./out/cdnv_report.json
```

The JSON report includes `worst_pairs` (sorted descending by `cdnv_dir`), `per_class` (worst neighbor per class), `misplaced_examples` (samples closer to another class's centroid), and `suggested_merges` (all pairs with `cdnv_dir >= cdnv_high`). You can also pass `--label-field tool` to audit tool-vs-tool collisions inside a single dense branch.

---

## 6. Minimal Runnable Example (`examples/train_minimal/`)

Test the entire offline corpus pipeline end-to-end on CPU in under 2 seconds:

```bash
bash examples/train_minimal/run_minimal.sh
```

This script uses [`examples/train_minimal/tools_schema.json`](../../../examples/train_minimal/tools_schema.json) (`audio_set`, `audio_mute`, `calendar_add`, `calendar_list`) and [`examples/train_minimal/tree_spec.json`](../../../examples/train_minimal/tree_spec.json) (`audio`, `calendar`, `escalate`) to run `gen_corpus.py --offline-template` -> `codi_train.py split-tree` -> `codi_train.py inspect`, and prints the exact ready-to-run `prepare-base`, `cdnv`, `toolpack`, `router`, and `manifest` commands.
