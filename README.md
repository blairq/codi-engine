> [!WARNING]
> **Work in Progress — Active Development.**  
> APIs, binary formats (`.bacodi` / `.toolpack` / `.codirouter`), and Tool Tree benchmarks are under active iteration and may change without notice.

<div align="center">

# `codi-engine`

**Multi-backend C++20 local inference engine for hybrid `Qwen3.5` models (`24x Gated DeltaNet + 8x Full Attention`)**  
with **CODI continuous latent reasoning (`K` steps)**, **hot-plug hierarchical Tool Tree (`.toolpack` + `.codirouter`)**,  
**Hadamard `Q_res` rotations**, **`W4` / `E8P 2-bit` quantization**, and **Level 2 Zero-Copy Concurrency**.

[![Status: WIP](https://img.shields.io/badge/Status-Work%20in%20Progress-F59E0B?style=flat-square)](#)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20(%2DO3)-00599C?style=flat-square&logo=cplusplus&logoColor=white)](docs/en/architecture.md)
[![CUDA PTX](https://img.shields.io/badge/CUDA-sm__75..89%20%2B%20PTX-76B900?style=flat-square&logo=nvidia&logoColor=white)](docs/en/benchmarks.md)
[![Metal 3.0](https://img.shields.io/badge/Apple%20Silicon-Metal%203.0%20Zero--Copy-000000?style=flat-square&logo=apple&logoColor=white)](docs/en/benchmarks.md)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.2%2F1.3%20Wave32%2F64%20%2B%20WMMA-AC162C?style=flat-square&logo=vulkan&logoColor=white)](docs/en/benchmarks.md)
[![CPU Multi-ISA](https://img.shields.io/badge/CPU-AVX--512%20%7C%20AVX2%20%7C%20Scalar-F59E0B?style=flat-square)](docs/en/benchmarks.md)
[![Tool Tree](https://img.shields.io/badge/Tool%20Tree-Hot--Plug%201..4%20Levels-8B5CF6?style=flat-square)](docs/en/architecture.md)
[![License: Source-Available](https://img.shields.io/badge/License-Source--Available%20(%3C%242k%2Fmo%20Free)-0EA5E9?style=flat-square)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blairq/codi-engine/blob/master/examples/codi_studio/colab.ipynb)

**[Full English Docs](docs/en/README.md)** · **[Documentación en Español](docs/es/README.md)** · **[codi-studio Guide (EN)](docs/en/tools/studio.md)** · **[Guía codi-studio (ES)](docs/es/tools/studio.md)**

*No vLLM · No PyTorch in release · No llama.cpp · `0` PTX spills · `0` `<tools>` in prompt · `0%` catastrophic forgetting*

</div>

---

> [!TIP]
> ### No GPU or Powerful PC? Build Your Own CODI Model in Google Colab (`codi-studio`)
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blairq/codi-engine/blob/master/examples/codi_studio/colab.ipynb)
>
> **Run the full 7-step visual wizard straight from your browser — zero local GPU or CPU required:**
> - **Use Cloud GPUs via Google Colab** (T4 / L4 / A100 / Blackwell) with an optional local Teacher LLM (`Gemma 3 27B`, `Qwen2.5-72B-AWQ`, `Qwen4-35B`) or external API.
> - **Save everything safely in your own Google Drive:** each project lives in its own isolated directory (`projects/<slug>/`), shares the quantized `.bacodi` base, tracks disk usage, and **only retrains modified `.toolpack` branches** (SHA-256 incremental sync).
> - **Create & publish your own Hugging Face Hub repository in 1 click:** automatic Model Card (`README.md`), `codi-manifest.json`, and per-branch Git tags (`tp/<branch>-v1`) uploaded directly from Colab at datacenter speeds.
> - **Multilingual & guided from start to finish:** AI Tool Tree designer, multilingual corpus generation (`es_ar`, `es`, `en_us`, `en_gb`, `pt_br`), incremental CDNV collision audit, hold-out evaluation with AI diagnostics, and a live Hot-Plug test server UI.
> - **100% CLI parity:** everything `codi-studio` orchestrates is also available headless in `tools/train/codi_train.py` (`hardware`, `design-tree`, `import-csv`, `cdnv --only-branches`, `tree-status`, `train-tree`, `diagnose-eval`, `publish-hf`).

## Overview

`codi-engine` is a self-contained **C++20 (`-O3`)** inference runtime with native **CUDA PTX**, **Metal 3.0**, **Vulkan SPIR-V**, and **CPU (AVX-512 / AVX2 / Scalar)** backends sharing a unified C ABI ([`include/codi/c_api.h`](include/codi/c_api.h)).

Instead of injecting thousands of `<tools>` tokens into the prompt or retraining a monolithic LoRA every time tools change, `codi-engine` decouples a **frozen base model** (`.bacodi`) from **hot-pluggable modular branches** (`.toolpack`), routed in `< 0.02 ms` over the post-CODI latent state $z_{K-1}$ (`.codirouter`).

- **Knowledge Cartridges (`--pack-mode knowledge`, `toolpack_knowledge`) & Built-In Epistemic Detector (`A/B/C/D`):** Hot-plug unconstrained factual knowledge cartridges alongside tool cartridges with Global Softmax Hot-Unplug (`0%` sibling-branch leakage), Dual Anytime `CODIRT03` routing (`k=0` prose halting + `K=4` U-Valley invariant), **Mondrian route-conditional conformal thresholds + ABTT prose de-biasing** for zero-shot OOD Regime `D` escalation, deterministic runtime state/schema validation (`validate_tool_call_against_state`), and episode-level feedback APIs (`/v1/epistemic/feedback`, `/v1/epistemic/episodes`). See **[Epistemic & Knowledge Guide (EN)](docs/en/epistemic-and-knowledge.md)** · **[Guía Detector Epistémico (ES)](docs/es/detector-epistemico-y-conocimiento.md)**.

![codi-engine architecture and CODI continuous latent loop](docs/images/codi-architecture.svg)

## Key Metrics (`Qwen3.5-4B` `w4_lm8_g32`)

| Metric | Measured Value | Context |
|---|---:|---|
| **Prose decode (frozen base, `0` LoRA)** | **`242.3 tok/s`** | RTX 3090 (`4.13 ms/tok`, `0.00 ms` overhead) |
| **Tool Tree decode (`top-1` / `top-2`)** | **`201.7` / `180.1 tok/s`** | RTX 3090 (`toolpack_rich`, `r=16`, 109 tools) |
| **Parallel batch throughput (`B=8`)** | **`272.6 tok/s`** CUDA · **`69.8 tok/s`** CPU | Level 2 Concurrency + Prefix KV Zero-Copy |
| **Memory per concurrent slot** | **`82.5 MB/slot`** (`16 slots = 1.60 GB`) | `-6.86x` CUDA VRAM · `reset = 0.224 ms` |
| **Apple Silicon (`M1 Pro`, Metal 3.0)** | **`51.3 tok/s`** (`open = 31 ms`) | Zero-Copy `16 KB` + lossless Trie (`d=6`) |
| **Tool Tree routing (`z_{K-1}` post-CODI)** | **`98.9%`** (2 branches) · **`85.3%`** (8-branch MLP) | Read-only `CODIRT01` (`< 0.02 ms`) + Hot-Plug |

---

## Quickstart

### 1. Build Native Backends (`Makefile`)

```bash
make all       # Build CUDA (sm_75..89 + PTX) + Vulkan + CPU (AVX-512/AVX2/Scalar)
make metal     # Build MSL 3.0 (.metallib) + libcodi_metal.dylib (macOS Apple Silicon)
make test      # Run parity suites (Phase 1 + CUDA + Vulkan + CPU)
make bench     # Run -O3 benchmark matrix across CUDA, CPU, and Vulkan
```

### 2. Start OpenAI-Compatible Server + Hot-Plug Web UI

Quick shortcut: `make http-server MODEL=./runs/base/base-w4_lm8_g32.bacodi` (or `make http-server-mock` with zero weights; add `NO_PROSE=1` for tool-only mode).

```bash
python3 examples/codi_server/server.py \
  --model ./runs/base/base-w4_lm8_g32.bacodi \
  --tokenizer Qwen/Qwen3.5-4B \
  --toolpacks-dir ./runs/toolpacks \
  --router ./runs/routers/root.codirouter \
  --banach-tau 0.70 \
  --epistemic-cal ./runs/routers/epistemic_cal.npz \
  --backend auto --max-slots 8 --port 8080 --api-key codi-dev-key
```

Open `http://127.0.0.1:8080/` for live SSE chat, **Hot-Plug `.toolpack` toggles**, **Epistemic Regime pills (`A/B/C/D`) + `✓ Bien` / `✗ Mal` feedback**, **Tool-Only (`disable_prose`) toggle**, concurrent burst testing, hidden-state inspection, and Prometheus metrics at `/metrics`.

### 3. Query with `codi_cli.py` (Remote, Local, or REPL)

Quick shortcuts: `make cli PROMPT="Schedule a team sync tomorrow at 10 AM"` (remote) · `make example2` (instant `--mock` demo) · `make example1` (zero-GPU corpus + `split-tree` + CDNV demo).

```bash
# Remote mode against codi-server
python3 examples/codi_cli.py \
  --url http://127.0.0.1:8080 --api-key codi-dev-key \
  --show-route --stats \
  "Schedule a team sync tomorrow at 10 AM"

# Direct local mode with hot-plugged .toolpacks
python3 examples/codi_cli.py \
  --model ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpack ./runs/toolpacks/audio.toolpack \
  --toolpack ./runs/toolpacks/devops.toolpack \
  --show-route --stats \
  "Check the deployment status and mute audio alerts"
```

### 4. Visual 7-Step Training Wizard (`codi-studio` Web UI & Google Colab)

Quick shortcuts: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blairq/codi-engine/blob/master/examples/codi_studio/colab.ipynb) · `make studio` (local) · [Full Studio Guide (EN)](docs/en/tools/studio.md) / [Guía (ES)](docs/es/tools/studio.md).

```bash
python3 examples/codi_studio/studio.py --host 0.0.0.0 --port 8090 --workdir ./runs/studio
```

Open `http://127.0.0.1:8090/` (or launch directly in **Google Colab** with persistent **Google Drive** storage) for the zero-Node guided Web UI: multi-project management with Drive links & disk usage, hardware auto-detection, Qwen3.5 base quantization, AI Tool Tree designer + CSV import/export + 1-click **20-Tool Demo**, multilingual Teacher corpus generation (`es_ar`, `es`, `en_us`, `en_gb`, `pt_br`), incremental native CDNV audit + AI auto-fix, incremental per-branch `.toolpack` + `.codirouter` training, live Hot-Plug test server with A/B comparison, and 1-click Hugging Face Hub repo publishing.

---

## Documentation Map

| Document | Language | What It Covers |
|---|:-:|---|
| **[Full Documentation (EN)](docs/en/README.md)** | EN | Complete overview, Mermaid diagrams, binary stack, benchmarks, API & repo layout |
| **[Documentación Completa (ES)](docs/es/README.md)** | ES | Documentación completa en español con diagramas, benchmarks reales e inicio rápido |
| **[Epistemic Detector & Knowledge Cartridges (EN)](docs/en/epistemic-and-knowledge.md)** | EN | Pure Knowledge Cartridges (`--pack-mode knowledge`), Global Softmax Hot-Unplug, Dual Anytime `CODIRT03`, built-in Epistemic Detector (`A/B/C/D`, zero-shot OOD), `/v1/epistemic/*` API & Web UI |
| **[Detector Epistémico y Cartuchos de Conocimiento (ES)](docs/es/detector-epistemico-y-conocimiento.md)** | ES | Cartuchos de conocimiento puro (`--pack-mode knowledge`), Softmax Global Hot-Unplug, `CODIRT03` Dual Anytime, Detector Epistémico (`A/B/C/D`), API `/v1/epistemic/*` y Web UI |
| **[Architecture Deep-Dive](docs/en/architecture.md)** | EN | CODI `K`-step latent loop, Hadamard `Q_res` invariance, 1..4-level Tool Tree, `.bacodi` / `.toolpack` / `.codirouter` formats, Level 2 Concurrency |
| **[Benchmarks](docs/en/benchmarks.md)** | EN | Full real-world numbers: Tool Tree, CODI `K` sweep, RTX 3090, M1 Pro Metal 3.0, Ryzen 9 7950X AVX-512, ThinkPad 4750U AVX2/Vega 6, Level 2 batching |
| **[Hugging Face Hub Publishing](docs/en/huggingface-hub.md)** | EN | Single-repo Model Card, `codi-manifest.json` (~2 KB pre-flight check), Git LFS + native tags (`v1.x.y` & `tp/<branch>-vN`) |
| **[Visual Quickstart: 20-Tool Tree (EN)](docs/en/tools/quickstart-20-tools.md)** | EN | Step-by-step visual guide + SVG workflow to train, CDNV-audit, publish, and hot-plug 20 tools (`audio` + `calendar` + `devops` + `escalate`) |
| **[Guía Visual: 20 Herramientas (ES)](docs/es/tools/quickstart-20-tools.md)** | ES | Guía gráfica paso a paso con diagrama SVG para entrenar, auditar con CDNV, publicar y servir 20 herramientas en caliente |
| **[Tool Tree Corpus & CDNV Guide (EN)](docs/en/tools/corpus.md)** | EN | `tools_schema.json`, `gen_corpus.py` (teacher LLM or `--offline-template`), Jaccard dedup, `split-tree` (0 leakage), directional CDNV audit |
| **[Guía de Corpus y CDNV (ES)](docs/es/tools/corpus.md)** | ES | Generación y deduplicación de corpus, particionado `split-tree` sin data leakage y auditoría CDNV direccional antes de entrenar |
| **[Tool Tree Training Guide (EN)](docs/en/tools/train.md)** | EN | JSONL corpus format, tree design (Prose / Derivation / Leaf clarification), profiles, `codi_train.py`, local sub-branch recalibration |
| **[Guía de Entrenamiento Tool Tree (ES)](docs/es/tools/train.md)** | ES | Guía completa en español para diseñar, entrenar, recalibrar y publicar árboles `.toolpack` + `.codirouter` |
| **[Architectural Upgrades & Roadmap (EN)](docs/en/roadmap-upgrades.md)** | EN | Mid-network Layer-16 routing, GBDT INT8 router, Hard-Example Boosting, Dual CDNV & Fisher-LDA `W1` whitening |
| **[Hoja de Ruta y Upgrades (ES)](docs/es/roadmap-upgrades.md)** | ES | Ruteo en capa 16, router GBDT INT8, Hard-Example Boosting, CDNV doble y pre-acondicionado Fisher-LDA |
| **[Historia Matemática CODI (ES)](docs/es/historia-matematica-codi.md)** · **[PDF](docs/es/historia-matematica-codi.pdf)** | ES | Evolución matemática completa de 65+ ablaciones: Hadamard, `Exact-.bacodi`, `ASVD`, `Logit-KL`, `Readout Adapter` |
| **[Paper: Detector Epistémico y Sueño Modular (ES)](docs/es/paper-detector-epistemico-sueno-codi.md)** · **[PDF](docs/es/paper-detector-epistemico-sueno-codi.pdf)** | ES | Preprint matemático: trayectorias latentes $\gamma(x)$, 4 teoremas, 4 regímenes cognitivos y *Dream–Consolidate–Swap* |
| **[PDF Generator (`render_paper_pdf.py`)](docs/render_paper_pdf.py)** | — | Headless Chrome + MathJax 3 + Mermaid SVG + GFM Footnotes script to rebuild any doc/paper PDF (`python3 docs/render_paper_pdf.py <doc.md>`) |
| **[Tool Tree Design Spec](docs/diseno-tool-tree-codi.md)** | ES | Low-level executable engineering specification for `CODITP01` & Tool Tree runtime |

---

## License

`codi-engine` is dual-licensed under the **[CODI Engine Source-Available License v1.0](LICENSE)**:

- **Free (Community & Small Commercial):** Free for personal, academic, research, and commercial use as long as aggregate gross revenue attributable to deployments using `codi-engine` does **not exceed USD 2,000/month**.
- **Commercial Per-Token License (`> USD 2,000/month`):** Deployments exceeding USD 2,000/month require a usage-based **per-token Commercial License** (see [COMMERCIAL.md](COMMERCIAL.md)). Contact **`ortegajorge@gmail.com`** for commercial licensing.
