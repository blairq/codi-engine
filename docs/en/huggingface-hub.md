# Publishing & Versioning on Hugging Face Hub

> Language: **English** | [Full English Docs](README.md) | [Documentación en Español](../es/README.md) | [Root README](../../README.md)

`codi-engine` models, modular `.toolpack` branches, and `.codirouter` sidecars are distributed cleanly from **a single Hugging Face Hub repository** — avoiding repo sprawl and never duplicating the multi-gigabyte frozen `.bacodi` base when individual tool branches evolve.

The distribution standard (implemented in [`python/codi_runtime/hub.py`](../../python/codi_runtime/hub.py) and [`tools/train/codi_train.py`](../../tools/train/codi_train.py)) rests on three components:
1. **Standard Hugging Face Model Card (`README.md`)** with `library_name: codi-engine` YAML front-matter.
2. **Pre-flight manifest (`codi-manifest.json`, ~2 KB, `codi_hub_manifest_v1`)** fetched *first* to verify compatibility before downloading any LFS binary.
3. **Git LFS + Native Git Tags** for both full-bundle releases (`v1.0.0`, `v1.1.0`) and independent per-branch releases (`tp/<branch>-v1`, `tp/<branch>-v2`).

---

## 1. Single-Repository Layout

All artifacts sharing the same frozen base lineage (`base_fingerprint_sha256` and `sign_seed`) live in one Hugging Face Hub repo (for example, `org/qwen3.5-4b-codi-tooltree`):

```text
org/qwen3.5-4b-codi-tooltree/
├── README.md                          # Standard HF Model Card (YAML front-matter + usage)
├── codi-manifest.json                 # ~2 KB pre-flight manifest (always downloaded first)
├── base/
│   ├── base-w4_lm8_g32.bacodi         # ~2.26 GiB (Git LFS) — primary high-precision profile
│   └── base-e8_mlp_w3_gdn.bacodi      # ~1.55 GiB (Git LFS) — optional ultra-compact profile
├── routers/
│   ├── root.codirouter                # ~2.5 MiB (Git LFS) — Level 1 root MlpRouterTree node
│   └── devops.codirouter              # ~2.5 MiB (Git LFS) — Level 2 sub-branch router (optional)
└── toolpacks/
    ├── audio.toolpack                 # ~14.7 MiB (Git LFS)
    ├── calendar.toolpack              # ~14.7 MiB (Git LFS)
    ├── escalation.toolpack            # ~9.0 MiB  (Git LFS) — Level 1 derivation branch
    ├── devops_git.toolpack            # ~14.7 MiB (Git LFS) — parent: "devops"
    └── devops_k8s.toolpack            # ~14.7 MiB (Git LFS) — parent: "devops"
```

---

## 2. Standard Model Card (`README.md`)

`codi_train.py manifest` automatically generates a standard Hugging Face YAML header so Hub discovery, tags, and library attribution work out of the box:

```yaml
---
library_name: codi-engine
base_model: Qwen/Qwen3.5-4B
pipeline_tag: text-generation
license: apache-2.0
language:
  - en
  - es
tags:
  - codi-engine
  - bacodi
  - toolpack
  - tool-tree
  - codi-latent-reasoning
  - hadamard-qres
  - qwen3.5
---
```

---

## 3. Pre-Flight Manifest (`codi-manifest.json`, ~2 KB)

Before pulling a `2.26 GiB` `.bacodi` file or any `.toolpack` binary, `CodiHubClient` downloads **`codi-manifest.json`** (`~2 KB`, plain JSON, not LFS) and validates `engine_compat`:

- `min_engine_version` & format versions (`bacodi_version`, `toolpack_version`, `router_version`)
- `arch`, `hidden_size`, and `num_layers` (`qwen3_5_hybrid`, `hidden_size: 2560`, `num_layers: 32`)
- `is_rotated` & `sign_seed` (`20260924`)
- `base_fingerprint_sha256` binding all `.toolpack` and `.codirouter` modules to the frozen `.bacodi` lineage
- `releases`, `base`, `toolpacks`, and `routers`: full version history, Git revisions, byte sizes, SHA-256 digests, and tree hierarchy (`parent_branch`).

### Example `codi-manifest.json` (`codi_hub_manifest_v1`)

```json
{
  "format": "codi_hub_manifest_v1",
  "base_model": "Qwen/Qwen3.5-4B",
  "language": "en,es",
  "license": "apache-2.0",
  "created_at": "2026-04-01T12:00:00Z",
  "updated_at": "2026-04-10T15:30:00Z",
  "latest_release": "v1.1.0",
  "engine_compat": {
    "min_engine_version": "0.2.0",
    "bacodi_version": 1,
    "toolpack_version": 1,
    "router_version": 1,
    "arch": "qwen3_5_hybrid",
    "hidden_size": 2560,
    "num_layers": 32,
    "is_rotated": true,
    "sign_seed": 20260924,
    "base_fingerprint_sha256": "9f3a...e41c"
  },
  "releases": {
    "v1.0.0": {
      "revision": "v1.0.0",
      "base_profile": "w4_lm8_g32",
      "toolpacks": { "audio": "v1", "calendar": "v1", "devops/git": "v1" },
      "routers": { "root": "v1", "devops": "v1" },
      "notes": "Initial Tool Tree bundle"
    },
    "v1.1.0": {
      "revision": "v1.1.0",
      "base_profile": "w4_lm8_g32",
      "toolpacks": { "audio": "v1", "calendar": "v2", "devops/git": "v1" },
      "routers": { "root": "v2", "devops": "v1" },
      "notes": "Updated calendar v2 + recalibrated root router"
    },
    "latest": {
      "revision": "v1.1.0",
      "base_profile": "w4_lm8_g32",
      "toolpacks": { "audio": "v1", "calendar": "v2", "devops/git": "v1" },
      "routers": { "root": "v2", "devops": "v1" },
      "notes": "Updated calendar v2 + recalibrated root router"
    }
  },
  "base": {
    "w4_lm8_g32": {
      "filename": "base/base-w4_lm8_g32.bacodi",
      "sha256": "4b12...8a09",
      "size_bytes": 2426847232,
      "revision": "v1.0.0",
      "codi_k": 4,
      "active_vocab_size": 49152
    },
    "e8_mlp_w3_gdn": {
      "filename": "base/base-e8_mlp_w3_gdn.bacodi",
      "sha256": "7c04...1d22",
      "size_bytes": 1664299008,
      "revision": "v1.0.0",
      "codi_k": 4,
      "active_vocab_size": 49152
    }
  },
  "toolpacks": {
    "calendar": {
      "latest": "v2",
      "versions": {
        "v1": {
          "filename": "toolpacks/calendar.toolpack",
          "sha256": "c201...99ab",
          "size_bytes": 15433728,
          "revision": "v1.0.0",
          "parent_branch": "",
          "profile": "toolpack_std",
          "lora_r": 16,
          "base_fingerprint_sha256": "9f3a...e41c",
          "tools": ["calendar_create_event", "calendar_list_events"]
        },
        "v2": {
          "filename": "toolpacks/calendar.toolpack",
          "sha256": "d845...10fe",
          "size_bytes": 15433728,
          "revision": "v1.1.0",
          "parent_branch": "",
          "profile": "toolpack_std",
          "lora_r": 16,
          "base_fingerprint_sha256": "9f3a...e41c",
          "tools": ["calendar_create_event", "calendar_list_events", "calendar_cancel_event"]
        }
      }
    }
  },
  "routers": {
    "root": {
      "latest": "v2",
      "versions": {
        "v2": {
          "filename": "routers/root.codirouter",
          "sha256": "1a88...3f90",
          "size_bytes": 2641920,
          "revision": "v1.1.0",
          "parent_branch": "",
          "classes": ["prose", "escalation", "audio", "calendar", "devops"]
        }
      }
    }
  }
}
```

---

## 4. Versioning Strategy: Git LFS + Native Tags

Because Hugging Face Hub repositories are Git + Git LFS repositories, **LFS stores files by content hash (SHA-256)**. Updating a single `15 MiB` `.toolpack` and tagging a new revision **never duplicates the `2.26 GiB` `.bacodi` base**:

| Tag Pattern | Scope | When to Use | Storage Cost |
|---|---|---|---|
| **`v1.0.0`**, **`v1.1.0`** | Full compatible bundle (base + all toolpacks + routers) | Coordinated release pinning for production | Only changed blobs stored in LFS |
| **`tp/<branch>-v1`**, **`tp/<branch>-v2`** | Individual branch (`.toolpack` + updated parent `.codirouter` + `codi-manifest.json`) | Iterating on one tool branch without re-releasing the entire bundle | `~15–18 MiB` delta (`0 B` base duplication) |

> **Incremental history preservation:** `build_codi_manifest()` merges into an existing `codi-manifest.json` automatically — unchanged `.toolpack` / `.codirouter` SHA-256 hashes keep their existing version (`v1`), while changed artifacts increment cleanly (`v2`, `v3`, ...) without deleting older releases.

### Client Resolution & Selective Download Flow

```mermaid
flowchart TD
    START["Client requests repo + revision (e.g. v1.1.0 or tp/calendar-v2)"]
    MAN["1. Download codi-manifest.json (~2 KB) via CodiHubClient.fetch_manifest()"]
    CHK{"2. Pre-flight check: min_engine_version, arch, hidden_size, sign_seed, base_fingerprint_sha256"}
    ABORT["Abort immediately before any GiB download (clear mismatch error)"]
    BASE["3. Check local HF cache for base_fingerprint_sha256 (.bacodi)"]
    PULL_B["Download selected base profile only if missing (~1.55 or 2.26 GiB)"]
    PULL_TP["4. Download only requested .toolpack(s) + matching .codirouter(s) (~15 MiB each)"]
    VERIFY["5. Verify SHA-256 + C++ load checks (ToolpackFile::validate_against_model)"]
    READY["Ready to serve (Hot-Plug into codi-server or codi_cli.py)"]

    START --> MAN --> CHK
    CHK -- "incompatible" --> ABORT
    CHK -- "valid" --> BASE
    BASE -- "cache miss" --> PULL_B --> PULL_TP
    BASE -- "cache hit (0 B)" --> PULL_TP
    PULL_TP --> VERIFY --> READY
```

---

## 5. Publishing & Hot-Installing Commands

### Generate Manifest + Model Card Locally (`codi_train.py manifest`)

```bash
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
  --license apache-2.0 \
  --notes "Initial release: frozen base + 4 branches + CODIRT01 routers"
```

### Publish & Tag to Hugging Face Hub (`codi_train.py publish-hf`)

```bash
# Dry-run first (generates manifest + README.md and prints planned upload + tags)
python3 tools/train/codi_train.py publish-hf \
  --bacodi ./runs/base \
  --toolpacks ./runs/toolpacks \
  --routers ./runs/routers \
  --output-dir ./release \
  --stage-files \
  --repo-id org/qwen3.5-4b-codi-tooltree \
  --version v1.0.0 \
  --tag-toolpacks \
  --dry-run

# Live upload + native bundle tag (v1.0.0) + per-branch tags (tp/<branch>-v1)
python3 tools/train/codi_train.py publish-hf \
  --output-dir ./release \
  --repo-id org/qwen3.5-4b-codi-tooltree \
  --version v1.0.0 \
  --tag-toolpacks \
  --commit-message "Release v1.0.0: frozen base + toolpacks + routers"
```

### Incremental Branch Update (Zero Base Duplication)

When updating only `calendar.toolpack` + `root.codirouter`, pass `--existing-manifest` (or reuse `--output-dir ./release`) so `codi-manifest.json` bumps `calendar` to `v2` and creates native tag `tp/calendar-v2` without re-uploading the `2.26 GiB` `.bacodi` base:

```bash
python3 tools/train/codi_train.py publish-hf \
  --toolpacks ./runs/toolpacks/calendar.toolpack \
  --routers ./runs/routers/root.codirouter \
  --output-dir ./release \
  --stage-files \
  --repo-id org/qwen3.5-4b-codi-tooltree \
  --version v1.1.0 \
  --tag-toolpacks \
  --notes "Update calendar.toolpack v2 + recalibrated root.codirouter"
```

### Live Inspection & Hot-Install on a Running `codi-server`

`codi-server` exposes built-in Hub endpoints backed by `CodiHubClient` that check `codi-manifest.json` against the running `.bacodi` engine before downloading and hot-loading `.toolpack` modules:

```bash
# 1. Inspect manifest compatibility against the loaded engine (~2 KB fetch)
curl -X POST http://127.0.0.1:8080/v1/hub/inspect \
  -H "Authorization: Bearer codi-dev-key" \
  -H "Content-Type: application/json" \
  -d '{"repo_id": "org/qwen3.5-4b-codi-tooltree", "revision": "v1.1.0"}'

# 2. Download & hot-load a single branch (e.g. calendar v2) into the live server
curl -X POST http://127.0.0.1:8080/v1/hub/install \
  -H "Authorization: Bearer codi-dev-key" \
  -H "Content-Type: application/json" \
  -d '{"repo_id": "org/qwen3.5-4b-codi-tooltree", "branch": "calendar", "version": "v2"}'
```

---

## See Also

- [Tool Tree Training Guide (EN)](tools/train.md) | [Guía de Entrenamiento (ES)](../es/tools/train.md) — Corpus formatting, branch training, and local sub-branch recalibration.
- [Architecture Deep-Dive](architecture.md) — Binary specifications for `.bacodi`, `CODITP01`, and `CODIRT01`.
