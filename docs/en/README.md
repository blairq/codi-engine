> [!WARNING]
> **Work in Progress — Active Development.**  
> APIs, binary formats (`.bacodi` / `.toolpack` / `.codirouter`), and Tool Tree benchmarks are under active iteration and may change without notice.

<div align="center">

# `codi-engine` — Full Documentation

**Multi-backend C++20 local inference engine for hybrid `Qwen3.5` models (`24x Gated DeltaNet + 8x Full Attention`)**  
with **CODI continuous latent reasoning (`K` steps)**, **hot-plug hierarchical Tool Tree (`.toolpack` + `.codirouter`)**,  
**Hadamard `Q_res` rotations**, **`W4` / `E8P 2-bit` quantization**, and **Level 2 Zero-Copy Concurrency**.

[![Status: WIP](https://img.shields.io/badge/Status-Work%20in%20Progress-F59E0B?style=flat-square)](#)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20(%2DO3)-00599C?style=flat-square&logo=cplusplus&logoColor=white)](#multi-backend-stack--generic-training-pipeline-toolstrain)
[![CUDA PTX](https://img.shields.io/badge/CUDA-sm__75..89%20%2B%20PTX-76B900?style=flat-square&logo=nvidia&logoColor=white)](#multi-backend-stack--generic-training-pipeline-toolstrain)
[![Metal 3.0](https://img.shields.io/badge/Apple%20Silicon-Metal%203.0%20Zero--Copy-000000?style=flat-square&logo=apple&logoColor=white)](#multi-backend-stack--generic-training-pipeline-toolstrain)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.2%2F1.3%20Wave32%2F64%20%2B%20WMMA-AC162C?style=flat-square&logo=vulkan&logoColor=white)](#multi-backend-stack--generic-training-pipeline-toolstrain)
[![CPU Multi-ISA](https://img.shields.io/badge/CPU-AVX--512%20%7C%20AVX2%20%7C%20Scalar-F59E0B?style=flat-square)](#multi-backend-stack--generic-training-pipeline-toolstrain)
[![CODI](https://img.shields.io/badge/CODI-K%20Latent%20Steps-06B6D4?style=flat-square)](#codi-continuous-latent-loop-k-steps)
[![Tool Tree](https://img.shields.io/badge/Tool%20Tree-Hot--Plug%201..4%20Levels-8B5CF6?style=flat-square)](#hierarchical-tool-tree-and-router-mlproutertree)

**[Root README](../../README.md)** · **[Documentación en Español](../es/README.md)** · **[Epistemic & Knowledge](epistemic-and-knowledge.md)** · **[Epistemic Paper (ES, PDF)](../es/paper-detector-epistemico-sueno-codi.pdf)** · **[Math History (ES, PDF)](../es/historia-matematica-codi.pdf)** · **[Architecture](architecture.md)** · **[Benchmarks](benchmarks.md)** · **[Hugging Face Hub](huggingface-hub.md)** · **[Training Guide](tools/train.md)**

*No vLLM · No PyTorch in release · No llama.cpp · `0` PTX spills · `0` `<tools>` in prompt · `0%` catastrophic forgetting*

</div>

---

| Key Metric (`Qwen3.5-4B` `w4_lm8_g32`) | Measured Value | Context |
|---|---:|---|
| **Prose decode (frozen base, `0` LoRA)** | **`242.3 tok/s`** | RTX 3090 (`4.13 ms/tok`, `0.00 ms` overhead) |
| **Tool Tree decode (`top-1` / `top-2`)** | **`201.7` / `180.1 tok/s`** | RTX 3090 (`toolpack_rich`, `r=16`, 109 tools) |
| **Parallel batch throughput (`B=8`)** | **`272.6 tok/s`** CUDA · **`69.8 tok/s`** CPU | Level 2 Concurrency + Prefix KV Zero-Copy |
| **Memory per concurrent slot** | **`82.5 MB/slot`** (`16 slots = 1.60 GB`) | `-6.86x` CUDA VRAM · `reset = 0.224 ms` |
| **Apple Silicon (`M1 Pro`, Metal 3.0)** | **`51.3 tok/s`** (`open = 31 ms`) | Zero-Copy `16 KB` + lossless Trie (`d=6`) |
| **Tool Tree routing (`z_{K-1}` post-CODI)** | **`98.9%`** (2 branches) · **`85.3%`** (8-branch MLP) | Read-only `CODIRT01` (`< 0.02 ms`) + Hot-Plug |

---

## Table of Contents

1. [Overview and Dual Architecture](#overview-and-dual-architecture)
2. [CODI Continuous Latent Loop (`K` Steps)](#codi-continuous-latent-loop-k-steps)
3. [Hierarchical Tool Tree and Router (`MlpRouterTree`)](#hierarchical-tool-tree-and-router-mlproutertree)
4. [Binary Anatomy: `.bacodi`, `.toolpack` (`CODITP01`), and `.codirouter` (`CODIRT01`)](#binary-anatomy-bacodi-toolpack-coditp01-and-codirouter-codirt01)
5. [Level 2 Concurrency + Prefix KV Zero-Copy](#level-2-concurrency--prefix-kv-zero-copy)
6. [Multi-Backend Stack & Generic Training Pipeline (`tools/train/`)](#multi-backend-stack--generic-training-pipeline-toolstrain)
7. [Real Benchmarks](#real-benchmarks)
8. [Quickstart (`Makefile`, HTTP Server, Hot-Plug Web UI, Prometheus & CLI)](#quickstart-makefile-http-server-hot-plug-web-ui-prometheus--cli)
9. [Repository Structure](#repository-structure)

---

## Overview and Dual Architecture

`codi-engine` is a self-contained runtime written in **C++20 (`-O3`)** with native kernels (**CUDA PTX**, **Metal 3.0**, **Vulkan SPIR-V**, and **CPU AVX-512/AVX2/Scalar**) tailored for hybrid **`Qwen3.5`** models (`24x Gated DeltaNet` constant-memory layers + `8x Full Attention` layers with `H256`-rotated `INT8` KV cache).

Instead of injecting thousands of `<tools>` tokens into every prompt or retraining a monolithic LoRA whenever tools change, `codi-engine` decouples the **frozen base model** (`.bacodi`) from **hot-pluggable modular branches** (`.toolpack`), coordinated by a **hierarchical router over the post-CODI latent state $z_{K-1}$** (`.codirouter`). See [Architecture Deep-Dive](architecture.md) for the full mathematical specification and [Hugging Face Hub Publishing](huggingface-hub.md) for single-repo distribution.

![codi-engine architecture and CODI continuous latent loop](../images/codi-architecture.svg)

### Dual Architecture (`development` vs `release`)

- **`development` mode ([`python/codi_dev/`](../../python/codi_dev/)):** Modular reference oracle (`float_ref` and `bit_exact`) for iterating on `Gated DeltaNet` math, `W4` / `E8P 2-bit` vector lattice quantization, `FP64` Hadamard rotations, deterministic CSR Trie generation, and `.bacodi` export.
- **`release` mode (C++20 `-O3` + [`tools/release.py`](../../tools/release.py)):** 100% automated pipeline compiling all native backends behind a unified C ABI ([`include/codi/c_api.h`](../../include/codi/c_api.h)), auditing `ptxas -v` (**`0 spills`**, `regs <= 128`), validating numerical parity against `development` (`cos >= 0.9999`, `KL < 1e-4`), verifying bit-for-bit determinism (`20/20` SHA-256), and running performance gates.

---

## CODI Continuous Latent Loop (`K` Steps)

In standard explicit Chain-of-Thought, the model emits hundreds of discrete `<think>...</think>` tokens through `lm_head` at every step. In **`codi-engine`**, the **CODI** block runs **`K` continuous latent reflection steps** directly inside the rotated residual stream $Q_{\text{res}}^T \in \mathbb{R}^{D}$ (`D = 2560`), **without invoking `lm_head` or materializing discrete tokens**:

1. **`prefill_slot()`** processes the user turn on the **frozen base model (`0` LoRA)** and leaves $z_0 = h_{\text{pre}} \in \mathbb{R}^{2560}$ in the residual stream.
2. **`step_codi_batch(K)`** loops `k = 0 .. K-1`: applies `codi_kronecker_bridge` (`RMSNorm(z_k)` in the `H20 x H128` basis) and traverses all **32 hybrid layers (`24x GDN + 8x QSA`)**, updating the slot's `GDN + KV` state *in-place*. On CUDA, the entire `CODI K=4 + lm_head + argmax` block runs inside a **persistent CUDA Graph with `0` CPU synchronizations** (`15.1 ms` on RTX 3090).
3. **`route_slot(z_{K-1})`** inspects the reflected latent state $z_{K-1}$ in a **strictly read-only** pass (`< 0.02 ms`) before generating the first token.
4. **Frictionless dispatch:**
   - **Prose (`0` packs):** applies `lm_head(z_{K-1})` directly (`commit_steps = 0`, `0` extra layers, `0.00 ms` overhead, bit-identical to the frozen base model).
   - **Tool Call (`1` or `2` packs):** binds the chosen `.toolpack`(s) and executes **`commit_steps = 1`** (`Base + sum g_m * LoRA_m` reading the `GDN + KV` state accumulated across all `K` steps), followed by `lm_head(z_K)` and **lossless Trie speculative decoding**.

```mermaid
flowchart TD
    IN["User prompt (0 tools, 0 default system prompt)"]
    PRE["1. Frozen Base Prefill (0 LoRA, INT8 embed in Q_res^T)"]
    Z0["Initial state z_0 = h_pre in R^2560"]

    subgraph CODI_LOOP["2. CODI Continuous Latent Loop (k = 0 .. K-1 · 0 lm_head · 0 discrete tokens)"]
        direction LR
        NORM["CODI Bridge: RMSNorm(z_k) + Kronecker H20 x H128"]
        LAYERS["32 Hybrid Layers (24x GDN + 8x QSA, Frozen Base)"]
        ZK["Next state z_{k+1} + in-place KV/GDN update"]
        NORM --> LAYERS --> ZK
        ZK -. "k + 1 < K (zero CPU sync)" .-> NORM
    end

    RTR{"3. Read-Only Router on z_{K-1} (< 0.02 ms)"}

    PROSA["PROSE Path: 0 active LoRAs (commit_steps = 0)"]
    LM_P["lm_head(z_{K-1}) + argmax"]
    DEC_P["Frozen Base Decode (242.3 tok/s · 0% forgetting)"]

    TOOL["TOOL Path: 1 or 2 .toolpacks (top-1 or top-2 composite)"]
    COMMIT["commit_steps = 1: RMSNorm(z_{K-1}) -> 32 Layers (Base + sum g_m*LoRA_m)"]
    LM_T["lm_head(z_K) + argmax"]
    DEC_T["Base + LoRA(s) Decode + Lossless Trie Speculation (verify_tokens)"]

    IN --> PRE --> Z0 --> NORM
    ZK -- "k = K - 1" --> RTR
    RTR -- "Prose wins or max_score < tau_prose" --> PROSA --> LM_P --> DEC_P
    RTR -- "Single or composite branch selected" --> TOOL --> COMMIT --> LM_T --> DEC_T
```

### Exact Hadamard Invariance (`Q_res`) for LoRA

The `.bacodi` base absorbs residual `RMSNorm` scales and applies the global orthogonal rotation $Q_{\text{res}} = \mathrm{diag}(s)(H_{20} \otimes H_{128})$ plus online block rotations (`H512` MLP down, `H256` Attn `o_proj`, `H128` GDN `out_proj`). To eliminate all runtime rotations, every `.toolpack` **pre-rotates its LoRA matrices in `FP64`** at export time with Frobenius norm balancing $c = \sqrt{\|B_{\text{rot}}\|_F / \|A_{\text{rot}}\|_F}$ before casting to `FP16`:

- **Input projections from the residual** (`in_proj_qkv`, `in_proj_z`, `q/k/v_proj`, `gate/up_proj`, `in_proj_b/a`):  
  $A_{\text{rot}} = (A\,\mathrm{diag}(g))\,Q_{\text{res}}, \quad B_{\text{rot}} = \frac{\alpha}{r} B$
- **Output projections back to the residual** (`gdn.out_proj`, `attn.o_proj`, `mlp.down_proj`):  
  $A_{\text{rot}} = A\,\mathrm{diag}(H_{\text{blk}}), \quad B_{\text{rot}} = \frac{\alpha}{r} Q_{\text{res}}^T B$

At runtime the engine computes `y += g_m * (B_rot @ (A_rot @ x_rot))` directly in Hadamard space without un-rotating or re-rotating activations.

---

## Hierarchical Tool Tree and Router (`MlpRouterTree`)

The tool catalog is structured as a **1-to-4 level tree** (`parent_branch`), where every branch/leaf is an independent `.toolpack` file (`~4.5–26.7 MiB`) and each parent node can load a lightweight 2-layer MLP router **`.codirouter` (`CODIRT01`, `~2.5 MiB`)** (full low-level spec in [`docs/diseno-tool-tree-codi.md`](../diseno-tool-tree-codi.md)).

- **Unified evaluation on $z_{K-1}$:** `MlpRouterTree` normalizes $x_{\text{unit}} = \mathrm{RMSNorm}(z_{K-1})$ once and runs `SiLU(W1 @ x_unit + b1) -> W2` with a **joint softmax that includes explicit class `prose`**.
- **Live Hot-Plug masking:** Before softmax, the router masks classes to evaluate **only nodes that have at least one loaded `.toolpack` descendant**. Toggling branches live (`POST /v1/toolpacks/load`, `DELETE /v1/toolpacks/{id}`, or Web UI checkboxes) updates routing instantly without retraining.
- **Instant mixed mode:** Hot-plugging a brand-new `.toolpack` not yet in `.codirouter` falls back immediately to its Section 1B cosine prototype or linear probe (**`0 s` calibration**).
- **`top-1` vs `top-2` composition policy:**
  - **Prose:** if $q_{\text{prose}} \ge q_1$ or $(1 - q_{\text{prose}}) < \tau_{\text{prose}}$ $\implies$ `0` adapters.
  - **`top-1`:** 1 active branch with exact weight `g_1 = 1.0` + `Trie_1`.
  - **`top-2` composite:** if $q_2 \ge \tau_{\text{multi}}$ and $q_2 \ge \rho_{\text{multi}} \cdot q_1$ $\implies$ convex blend $g_1 \cdot \text{LoRA}_1 + g_2 \cdot \text{LoRA}_2$ ($g_1 + g_2 = 1.0$) + union `Trie_1 U Trie_2`.

```mermaid
flowchart TD
    Z["Post-CODI latent state: z_{K-1} in Q_res^T space"]
    MASK["Live Hot-Plug Mask (only branches with loaded .toolpack)"]
    ROOT{"Level 1 — Root: MlpRouterTree (CODIRT01) + Joint Softmax"}

    P["PROSE (0 LoRA · 0.00 ms overhead)"]

    B_AUD["Branch: audio (parent='')"]
    B_VID["Branch: video (parent='')"]
    B_CAL["Branch: calendar (parent='')"]
    B_DEV["Branch: devops (parent='')"]

    S_MIX["Level 2 sub-branch: audio/mixer"]
    S_DSP["Level 2 sub-branch: audio/dsp (DISABLED - masked out)"]
    S_GIT["Level 2 sub-branch: devops/git"]
    S_K8S["Level 2 sub-branch: devops/k8s"]
    S_LOG["Level 3 sub-branch: devops/k8s/logs"]

    DEC{"Leaf selection policy"}
    TOP1["Top-1: 1x LoRA (g = 1.0) + Trie_i"]
    TOP2["Top-2 Composite: g1*LoRA_i + g2*LoRA_j (g1 + g2 = 1.0) + Trie_i U Trie_j"]

    Z --> ROOT
    MASK -. "filters active classes" .-> ROOT

    ROOT -- "q_prose wins" --> P
    ROOT --> B_AUD
    ROOT --> B_VID
    ROOT --> B_CAL
    ROOT --> B_DEV

    B_AUD --> S_MIX
    B_AUD -. "hot-unplug" .-> S_DSP
    B_DEV --> S_GIT
    B_DEV --> S_K8S --> S_LOG

    S_MIX --> DEC
    B_VID --> DEC
    B_CAL --> DEC
    S_GIT --> DEC
    S_LOG --> DEC

    DEC -- "clear top-1" --> TOP1
    DEC -- "q2 >= tau_multi and q2 >= rho*q1" --> TOP2
```

> **Clean separation of responsibilities (Prose · Derivation · Clarification):**
> - **Prose (`class 0` at root, `0` LoRA):** Not a `.toolpack` — when `prose` wins (or `prose_threshold` is not crossed), the frozen base model answers directly at peak speed (`242.3 tok/s`) with `0%` degradation.
> - **Derivation / Escalation (dedicated Level 1 branch):** Requests needing escalation to a larger model or external workflow live as a dedicated Level 1 sibling branch competing against domain tool branches.
> - **Missing-Data Clarification (inside each leaf `.toolpack`):** Prompting for missing or ambiguous arguments lives inside each leaf branch, where the domain schema and entities are known.

### Standard `.toolpack` Profiles (`Qwen3.5-4B`, 32 layers, sparse storage)

| `.toolpack` Profile | Active Layers | Projections (`LoraTargetId`) | FP16 Size (`r=8`) | FP16 Size (`r=16`) | Recommended Use |
|---|---|---|---:|---:|---|
| `toolpack_lite` | `16..31` | `GDN_OUT`, `ATTN_O`, `MLP_DOWN` | `4.50 MiB` | `9.00 MiB` | Small branches (1–8 tools), CPU / edge |
| **`toolpack_std`** *(default)* | `16..31` | `GDN_IN_QKV`, `GDN_OUT`, `ATTN_Q/V/O`, `MLP_DOWN` | **`7.34 MiB`** | **`14.69 MiB`** | Optimal quality / size / speed balance |
| **`toolpack_rich`** | `16..31` | `GDN_IN_QKV`, `GDN_OUT`, `ATTN_Q/K/V/O`, `MLP_GATE/UP/DOWN` | `13.34 MiB` | **`26.69 MiB`** | Dense branches with complex args (10–30+ tools) |
| `toolpack_all_mid` | `0..31` | `GDN_OUT`, `ATTN_O`, `MLP_DOWN` | `9.00 MiB` | `18.00 MiB` | Domains with syntax distant from base model |
| `toolpack_full` | `0..31` | All 10 primary projections (`0..9`) | `29.06 MiB` | `58.13 MiB` | Macro-branches of 50+ tools |

---

## Binary Anatomy: `.bacodi`, `.toolpack` (`CODITP01`), and `.codirouter` (`CODIRT01`)

All three formats are **little-endian POD** layouts validated at compile time with `static_assert`, using **16 KB section alignment** (simultaneously compatible with Linux `4 KB` pages and Apple Silicon `MTLDevice::newBufferWithBytesNoCopy:` `16 KB` pages) and **256 B tensor alignment** (CUDA `uint4` and CPU AVX-512 vectorization).

![Binary anatomy of .bacodi, .toolpack (CODITP01), and .codirouter (CODIRT01)](../images/binary-formats.svg)

| Feature | `.bacodi` ([`format.hpp`](../../include/codi/format.hpp)) | `.toolpack` ([`toolpack.hpp`](../../include/codi/toolpack.hpp)) | `.codirouter` ([`toolpack.hpp`](../../include/codi/toolpack.hpp)) |
|---|---|---|---|
| **Magic & Version** | `"CODI"` (v1) | `"CODITP01"` (v1) | `"CODIRT01"` (v1) |
| **Typical Size (`4B`)** | `2.26 GB` (`w4_lm8_g32`) · `1.55 GB` (`e8_mlp_w3_gdn`) | `4.5 – 26.7 MiB` (sparse `(layer, target_id)`) | `~2.5 MiB` per parent node (`H = 256..384`) |
| **Alignment** | `16 KB` sections · `256 B` tensors | `16 KB` sections · `256 B` tensors | Packed `64 B` header + contiguous `FP32` tensors |
| **Header & Integrity** | `FileHeader` (`256 B`) + `SHA-256 [0..weights_off)` + `XXH3-64` per tensor | `CodiToolpackHeader` (`256 B`) + `SHA-256` + `base_fingerprint_sha256` + `XXH3-64` | `CodiRouterHeader` (`64 B`) verifying `D`, `is_rotated`, `sign_seed` |
| **Hadamard Rotation** | Sec. 2: `HadamardCodiMeta` (`32 B`), `sign_bitmask`, `H20` Paley, `gamma_final` | `A_rot`/`B_rot` pre-rotated in `FP64` + norm balance `c` -> `FP16` | `W1 [H x D]` pre-rotated in `Q_res^T` (`FP32`), `SiLU` + `W2 [C x H]` |
| **Vocab / Weights** | Pruned `32k–49k` vocab + `256` byte-fallback (`0 UNK`, `INT8`, `-1.19 GB`); `W4_SYM_G32` / `W2_E8_G64` / `W3_LLOYD_G64` | Sec. 1B: `RouterMeta` (`192 B`) + `prototype[D]` + `[router_w[D]]` + `[neg_prototype[D]]`; Sec. 3: LoRA `FP16` | JSON `{"parent": "...", "classes": ["prose", ...]}` + `W1, b1, W2, b2` |
| **Snapshot / Trie** | Sec. 5: `24x GDN FP32` + `8x KV INT8 H256` (`0.2 ms`); Sec. 6: `TrieNodeCSR/TrieEdgeCSR` (`8 B`) | Sec. 4: `CodiToolpackTrieHeader` (`32 B`) + binary `CSR` + UTF-8 `JSON` | N/A (pure routing over $z_{K-1}$) |

---

## Level 2 Concurrency + Prefix KV Zero-Copy

Multi-user concurrency is built into the CUDA and CPU kernels with **heterogeneous Continuous Batching**:

- **Shared base weights:** Loaded **once** per decode step across all active slots.
- **Prefix KV Zero-Copy:** A shared prompt prefix (e.g., `11,747` tokens) lives in **a single read-only `INT8` KV buffer** shared across all 16 slots. Each slot only allocates its `24x` GDN states + private KV suffix (`2,048` tokens) = **`82.5 MB/slot`** (**`16 slots = 1.60 GB`** on CUDA, `-6.86x` VRAM).
- **Heterogeneous slots per batch:** Prose (`0` packs), `top-1` (`1` pack), and `top-2` (`2` packs) slots from different branches execute concurrently in the same step.

![Level 2 Concurrency with Prefix KV Zero-Copy and heterogeneous slots](../images/concurrency-l2.svg)

```mermaid
sequenceDiagram
    autonumber
    participant C as HTTP / CLI Client
    participant S as ContinuousBatchScheduler
    participant E as Engine (CUDA / CPU)
    participant R as MlpRouterTree (CODIRT01)
    participant P as .toolpack Pool + Trie

    C->>S: POST /v1/chat/completions (stream=true)
    S->>E: reset_slot(slot_id, restore_prefix=1) [0.224 ms CUDA]
    S->>E: prefill_slot(slot_id, prompt_ids) [Frozen base, 0 LoRA]
    S->>E: step_codi_batch(slots, K) [K latent steps -> z_{K-1}]
    E->>R: route_slot(z_{K-1}) [read-only, Hot-Plug mask, < 0.02 ms]
    alt PROSE route (0 packs)
        R-->>S: n_selected = 0 (prose_score wins)
        S->>E: run_codi_batch(slot, commit_steps=0) -> lm_head(z_{K-1})
        loop Prose Decode (0.00 ms overhead)
            E-->>C: SSE token delta
        end
    else TOOL route (top-1 or top-2 composite)
        R-->>S: pack_ids=[i] or [i,j], weights=[g1,g2]
        S->>P: set_slot_toolpacks(slot_id, pack_ids, weights) + Trie_i (U Trie_j)
        S->>E: run_codi_batch(slot, commit_steps=1) [Base + sum g_m*LoRA_m -> lm_head(z_K)]
        loop Tool Decode + Lossless Trie Speculation
            E->>P: Propose deterministic burst (d = 3..6)
            E->>E: verify_tokens() lossless (1 step = up to d+1 tokens)
            E-->>C: SSE token delta (tool_call + codi_metrics + route)
        end
    end
```

### Measured Level 2 Concurrency (`v10-codi-es-w4lm8g32.bacodi`, `11,747`-token prefix)

Verified **`96/96` tokens 100.00% bit-exact** vs serial `B=1`, **`0 spills`** across `sm_75/80/86/89`, tested up to **`max_slots = 16`**:

| Metric | CUDA (RTX 3090) | CPU (Ryzen 9 7950X AVX-512 16T) |
|---|---:|---:|
| **Memory per slot (Zero-Copy)** | **`82.5 MB/slot`** *(was `566.3 MB`, `-6.86x`)* | **`82.5 MB/slot`** *(was `299.7 MB`, `-3.63x`)* |
| **Total state for 16 slots** | **`1.60 GB`** | **`1.47 GB`** |
| **`reset_slot(restore_prefix=1)`** | **`0.224 ms`** *(GDN copy only)* | **`3.37 ms`** |
| **Decode `B=1`** | **`170.0 tok/s`** (`5.88 ms/step`, `+14.2%` from L2) | **`20.0 tok/s`** (`49.97 ms/step`) |
| **Decode `B=4` parallel** | **`250.7 tok/s`** (`15.95 ms/step`, `1.47x`) | **`49.4 tok/s`** (`80.96 ms/step`, `2.47x`) |
| **Decode `B=8` parallel** | **`272.6 tok/s`** (`29.34 ms/step`, `1.60x`) | **`69.8 tok/s`** (`114.56 ms/step`, **`3.49x`**) |

> *Live HTTP test on RTX 3090 (`codi-server --max-slots 4`): **simultaneous burst of 4 full requests completed in `695 ms` total**; single remote CLI query measured `TTFT = 53.6 ms`, `Total = 313.5 ms` (`161.6 tok/s`).*

---

## Multi-Backend Stack & Generic Training Pipeline (`tools/train/`)

The training pipeline in [`tools/train/`](../../tools/train/) is **100% domain- and language-agnostic**: it accepts `{prompt, completion, kind}` or OpenAI `{messages: [...]}` JSONL corpora with no hardcoded system prompt or tool schema, and exports artifacts consumable directly by all 4 native backends. See the full [Tool Tree Training Guide](tools/train.md) for details.

```mermaid
flowchart LR
    subgraph TRAIN["Generic Training Pipeline (tools/train/codi_train.py)"]
        direction TB
        DATA["JSONL Corpus (prompt/completion or OpenAI messages)"]
        PB["1. prepare-base: Frozen base (0 tools, Hadamard Q_res, pruned vocab)"]
        BAC[("base-w4_lm8_g32.bacodi")]
        TP1["2a. toolpack --branch audio"]
        TP2["2b. toolpack --branch calendar"]
        TP3["2c. toolpack --branch devops --parent ''"]
        TP4["2d. toolpack --branch devops/git --parent devops"]
        RT["3. router (~10 s on z_{K-1}, no LoRA retraining)"]
        RTF[("root.codirouter + sub.codirouter")]

        DATA --> PB --> BAC
        BAC --> TP1 & TP2 & TP3 & TP4
        TP1 & TP2 & TP3 & TP4 --> RT --> RTF
    end

    subgraph SERVE["Inference & Observability"]
        SRV["codi-server (OpenAI HTTP + Hot-Plug Web UI + /metrics) & codi_cli.py"]
        ABI["Unified C ABI (include/codi/c_api.h)"]
        SRV --> ABI
    end

    subgraph BACKENDS["4 Compiled Native Backends (-O3)"]
        CUDA["CUDA PTX (sm_75..89 + PTX 89 · 6 super-kernels · CUDA Graph)"]
        METAL["Apple Silicon Metal 3.0 (25 MSL kernels · Zero-Copy 16 KB)"]
        VULKAN["Vulkan 1.2/1.3 SPIR-V (auto Wave32/64 + WMMA FP16)"]
        CPU["CPU Multi-ISA (AVX-512 · AVX2+F16C · Scalar · Zero-Copy mmap)"]
    end

    BAC --> SRV
    RTF --> SRV
    ABI --> CUDA & METAL & VULKAN & CPU
```

### Native Backends Comparison

| Backend | Binary | Architecture / Hardware | Key Optimizations |
|---|---|---|---|
| **CUDA PTX** | `build/libcodi.so` | Fatbin `sm_75;80;86;89` + PTX `compute_89` (Turing, Ampere, Ada, Blackwell) | 6 PTX super-kernels (`0 spills`), **persistent CUDA Graph**, Tensor Core prefill (`mma.sync`), Level 2 Zero-Copy, Hot-Plug `.toolpack`, lossless Trie |
| **Metal 3.0** | `build-metal/libcodi_metal.dylib` | Apple Silicon (`M1/M2/M3/M4`, Unified Memory) | 25 MSL 3.0+ kernels, **`newBufferWithBytesNoCopy:` on `16 KB` `.bacodi`** (`open = 31 ms`), `1 MTLCommandBuffer`/step, `simdgroup_half8x8`, `W4/E8/W3/W8`, lossless Trie |
| **Vulkan 1.2/1.3** | `build/libcodi_vulkan.so` | Vendor-agnostic: AMD Vega / RDNA2–4, Intel Iris Xe / Arc, NVIDIA Vulkan | 20 GLSL->SPIR-V compute shaders, auto **`Wave32`/`Wave64`** (`VK_EXT_subgroup_size_control`), **`VK_KHR_cooperative_matrix`** (`FP16` WMMA), `1` pre-recorded `VkCommandBuffer`/step |
| **CPU Multi-ISA** | `build-cpu/libcodi_cpu*.so` | **AVX-512** (Zen 4/5), **AVX2 + F16C** (`x86-64-v3`), **Scalar** portable | Zero-copy `mmap`, persistent thread pool (`--threads`), batched prefill (`5.3x`), Level 2 Zero-Copy (`69.8 tok/s` at `B=8`), Hot-Plug `.toolpack`, lossless Trie — keeps iGPU 100% free |

### Tool Tree Training Flow (`prepare-base -> toolpack -> router`)

```bash
# 1. Prepare frozen base model (0 <tools>, 0 default system prompt)
python3 tools/train/codi_train.py prepare-base \
  --base Qwen/Qwen3.5-4B \
  --output ./runs/base \
  --profiles w4_lm8_g32

# 2. Train an incremental .toolpack (~5-10 min, FP16 pre-rotated in Q_res)
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch calendar \
  --data ./corpus_calendar.jsonl \
  --output ./runs/toolpacks/calendar.toolpack \
  --profile toolpack_std

# 2b. (Optional) Hierarchical sub-branch (Levels 2..4) with --parent
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch devops/git --parent devops --tree-depth 2 \
  --data ./corpus_devops_git.jsonl \
  --output ./runs/toolpacks/devops_git.toolpack \
  --profile toolpack_std

# 3. Calibrate joint router on post-CODI z_{K-1} (~10 s, zero LoRA retraining)
python3 tools/train/codi_train.py router \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpacks ./runs/toolpacks \
  --data ./val_multibranch.jsonl
```

---

## Real Benchmarks

Full benchmark methodology and extended tables live in [docs/en/benchmarks.md](benchmarks.md).

### 1. Hierarchical Tool Tree + `.toolpack` + `MlpRouterTree` (`Qwen3.5-4B`, `0` `<tools>`, RTX 3090)

| Scenario | Active Packs | `Decode B=1` | `ms/tok` | `Routing` | `FnName \| route` | `Prose OK` |
|---|---:|---:|---:|---:|---:|---:|
| **Frozen base (prose)** | `0` | **`242.3 tok/s`** | `4.13 ms` | `20/20` (`100%`) | — | **`100%`** |
| **2-branch pilot** (`toolpack_std`, `r=16`, `14.8 MiB`) | `1` | **`207.2 tok/s`** | `4.83 ms` | **`87/88` (`98.9%`)** | `87.1%` *(branch 1)* | **`100%`** |
| **Full 8 branches** (`toolpack_rich`, `r=16`, `26.7 MiB`/branch, 109 tools) | `1` | **`201.7 tok/s`** | `4.96 ms` | **`85.3%`** *(MLP `CODIRT01`)* · `482/787` (`61.2%` linear OOD) | **`83.0%`** *(`83–100%` per branch / `96–100%` clean branches)* | **`96.7%`** |
| **Multi-branch composition** (`top-2`, `toolpack_rich`, `r=16`) | `2` | **`180.1 tok/s`** | `5.55 ms` | — | — | — |

### 2. Real CODI Latent Step Sweep `K` (`v10-codi-es-w4lm8g32.bacodi`, RTX 3090)

Evaluated on `30` tool calls + `10` prose conversations (`935`-token suffix):

| `K` | `FnName` | `FnExact` | `Prose OK` | `TTFT` *(935 tok)* | `Total` |
|---:|---:|---:|---:|---:|---:|
| `K = 0` | `28/30` (`93.3%`) | `24/30` (`80.0%`) | `10/10` | `1,757 ms` | `1,946 ms` |
| **`K = 1`** | **`29/30` (`96.7%`)** | **`25/30` (`83.3%`)** | `0/10`\* | `1,774 ms` | `1,955 ms` |
| `K = 2` | `29/30` (`96.7%`) | `25/30` (`83.3%`) | `0/10`\* | `1,783 ms` | `1,965 ms` |
| `K = 4` | `29/30` (`96.7%`) | `25/30` (`83.3%`) | `0/10`\* | `1,796 ms` | `1,978 ms` |

*\*In `v10-codi-es`, prose samples had `0/4082` `<think>` traces and the student ran `K` steps only when `<think>` was present. Fixed in [`tools/train/trainer_codi.py`](../../tools/train/trainer_codi.py).*

### 3. Multi-Backend Matrix (`Qwen3.5-4B` `v10-codi-es`, CODI `K=4`, `11,747`-token cached prefix)

Measured on release `-O3` binaries with warmup (`30` tool calls + `5` chats):

| Backend | Hardware | Profile | Suffix | Trie | `Open` | `TTFT` | `Total Tool` | `Decode` | `FnExact` |
|---|---|---|---:|:---:|---:|---:|---:|---:|---:|
| **CUDA PTX** | RTX 3090 (`sm_86`) | `w4_lm8_g32` (`2.26 GB`) | `935 tok` | OFF | `642 ms` | `1,828 ms` | `2,009 ms` | **`158.9 tok/s`** | **`29/30`** |
| **CUDA PTX** | RTX 3090 (`sm_86`) | `w4_lm8_g32` (`2.26 GB`) | `24 tok` | ON | `591 ms` | **`65.9 ms`** | **`205 ms`** | **`181.4 tok/s`** *(peak `238.8`)* | `29/30` |
| **CUDA PTX** | RTX 3090 (`sm_86`) | `e8_mlp_w3_gdn` (`1.55 GB`) | `24 tok` | OFF | `453 ms` | `109.5 ms` | `264.1 ms` | `152.6 tok/s` | `22/30` |
| **CPU AVX-512** | Ryzen 9 7950X (16T) | `w4_lm8_g32` (`2.26 GB`) | `24 tok` | ON | **`117 ms`** | **`487 ms`** | **`1,275 ms`** | **`37.1 tok/s`** (`1.89x`) | `29/30` |
| **CPU AVX-512** | Ryzen 9 7950X (16T) | `e8_mlp_w3_gdn` (`1.55 GB`) | `24 tok` | ON | **`119 ms`** | **`416 ms`** | **`1,055 ms`** | **`45.9 tok/s`** (`1.79x`) | `22/30` |
| **Metal 3.0** | **MacBook Pro — Apple M1 Pro (32 GB)** | **`w4_lm8_g32` (`2.26 GB`)** | **`24 tok`** | **ON (`d=6`)** | **`31 ms`** | **`298 ms`** | **`800 ms`** | **`51.3 tok/s`** *(peak `63.9`, `acc=2.66`)* | `29/30` |
| **CPU AVX2** | ThinkPad X13 — Ryzen 7 PRO 4750U (8T) | `w4_lm8_g32` (`2.26 GB`) | `24 tok` | ON (`d=3`) | `282 ms` | `1,966 ms` | **`4,473 ms`** | **`9.6 tok/s`** *(peak `10.2`, `acc=2.23`)* | — |
| **Vulkan 1.3** | ThinkPad X13 — Vega 6 (6 CUs, Wave64) | `w4_lm8_g32` (`2.26 GB`) | `24 tok` | OFF | `806 ms` | `2,168 ms` | `4,644 ms` | **`9.5 tok/s`** | — |
| **Vulkan 1.3** | ThinkPad X13 — Vega 6 (6 CUs, Wave64) | `e8_mlp_w3_gdn` (`1.55 GB`) | `24 tok` | OFF | `854 ms` | `3,222 ms` | `7,115 ms` | `6.5 tok/s` | — |
| **Vulkan 1.3** | RADV Raphael (2 CUs, Wave32) | `w4_lm8_g32` (`2.26 GB`) | `24 tok` | OFF | `1,028 ms` | `3,949 ms` | `9,119 ms` | `5.2 tok/s` | — |

> *Short context on RTX 3090 (`w4_lm8_g32`): **`257–261 tok/s`**, **`CODI K=4 + lm_head + argmax = 15.1 ms`**.*

---

## Quickstart (`Makefile`, HTTP Server, Hot-Plug Web UI, Prometheus & CLI)

### 1. Build & Test (`Makefile`)

```bash
make help        # Show all targets and variables
make all         # Build CUDA (75/80/86/89+PTX) + Vulkan + CPU (AVX-512/AVX2/Scalar)
make metal       # Build MSL 3.0 (.metallib) + libcodi_metal.dylib (macOS Apple Silicon)
make release     # Automated release: build + ptxas audit (0 spills) + parity + 3090 bench
make test        # Run all parity suites (Phase 1 + CUDA + Vulkan + CPU)
make bench       # Compiled -O3 matrix (30 tool calls + 5 chats) on CUDA, CPU, Vulkan
make clean       # Clean build/, build-vulkan/, build-cpu/, and build-metal/
```

### 2. OpenAI HTTP Server + Hot-Plug Web UI + Prometheus `/metrics`

All inference is packaged as a reusable library ([`python/codi_runtime/`](../../python/codi_runtime/__init__.py)) with `ContinuousBatchScheduler`, zero-overhead internal telemetry callbacks (`add_telemetry_callback`), and vLLM-style Prometheus metrics:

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

- **Interactive Web Console (`http://127.0.0.1:8080/`):** Real-time SSE chat, `tool_call` cards, **live Hot-Plug checkboxes** to enable/disable every `.toolpack` under `--toolpacks-dir`, **Epistemic Regime pills (`A/B/C/D`) with `✓ Bien` / `✗ Mal` feedback buttons**, concurrent burst testing (`x4` / `x8`), and a **Hidden-State Inspector**.
- **Knowledge Cartridges & Epistemic Detector ([full guide](epistemic-and-knowledge.md)):**
  - Supports `--pack-mode knowledge` cartridges (unconstrained prose, `has_trie=False`) with **Global Softmax Hot-Unplug** (`0%` sibling leakage) and Dual Anytime `CODIRT03` halting (`--banach-tau 0.70`).
  - CLI flags: `--epistemic-cal <path.npz>` (auto-probes `epistemic_cal.npz` in `--router`/`--model` dir, with `CODIRT03` prototype fallback) and `--epistemic-tag` (optional inline `<epistemic .../>` tag auto-stripped on next turn).
  - Emits `epistemic_telemetry` (`regime`, `s_epist`, `s_aleat`, `r_perp_raw`, `d_maha_cls`, `t2_bound`, `h_payload`, `episode_id`) in `/v1/chat/completions` and `/v1/toolpacks/compare`, replacing supervised `escalate` cartridges with zero-shot Regime `D` detection.
- **REST Endpoints:**
  - `POST /v1/chat/completions` (OpenAI-compatible, SSE streaming, `codi_metrics`, `epistemic_telemetry`, inline `<feedback>` interception, and optional `codi_telemetry`)
  - `POST /v1/epistemic/feedback` · `GET /v1/epistemic/episodes` (episode store + `trust_tier` provenance)
  - `GET /v1/models` · `GET /v1/toolpacks` · `POST /v1/toolpacks/load` · `POST /v1/toolpacks/compare` · `DELETE /v1/toolpacks/{id}` · `POST /v1/hub/inspect` · `POST /v1/hub/install`
  - `GET /metrics` (Prometheus) · `GET /api/stats` · `GET /api/telemetry`
- **Prometheus Metrics (`/metrics`):**
  - *Traffic & latency:* `codi_num_requests_running`, `codi_num_requests_waiting`, `codi_requests_total`, `codi_batch_size_current`, `codi_state_slots_used`, `codi_state_slots_max`, `codi_tokens_per_second_current`, `codi_time_to_first_token_seconds`, `codi_inter_token_latency_seconds`, `codi_e2e_request_latency_seconds`.
  - *Tool Tree & Router:* `codi_tooltree_routes_total`, `codi_tooltree_router_confidence`, `codi_tooltree_loaded_packs`, `codi_tooltree_multi_branch_total`.
  - *Internal health & hidden states:* `codi_hidden_l2_norm{stage}`, `codi_hidden_max_abs{stage}`, `codi_latent_cosine_similarity{codi_step="1|2|3"}`, `codi_logit_margin`, `codi_logit_entropy`, `codi_numerical_anomalies_total{kind}`.

### 3. CLI (`examples/codi_cli.py`) — Remote, Local, and Interactive REPL

```bash
# Remote mode against codi-server (prints Tool Tree route + metrics)
python3 examples/codi_cli.py \
  --url http://127.0.0.1:8080 --api-key codi-dev-key \
  --show-route --stats \
  "Schedule a team sync tomorrow at 10 AM"

# Local direct mode loading multiple .toolpacks live
python3 examples/codi_cli.py \
  --model ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpack ./runs/toolpacks/audio.toolpack \
  --toolpack ./runs/toolpacks/devops.toolpack \
  --show-route --stats \
  "Check the deployment status and mute audio notifications"

# Interactive REPL (/stats, /toolpacks, /reset, /exit)
python3 examples/codi_cli.py --url http://127.0.0.1:8080 --api-key codi-dev-key --show-route
```

---

## Repository Structure

```text
codi-engine/
├── README.md                       # Concise English overview & documentation map
├── Makefile                        # Unified build, release, test, and benchmark targets
├── CMakeLists.txt                  # C++20 + multi-arch CUDA + optional Vulkan build
├── docs/
│   ├── en/                         # Full English docs (README, architecture, benchmarks, epistemic-and-knowledge, huggingface-hub, tools/train)
│   ├── es/                         # Full Spanish docs (README, paper-detector-epistemico-sueno-codi.{md,pdf}, historia-matematica-codi.{md,pdf}, tools/)
│   ├── render_paper_pdf.py         # PDF generator (MathJax 3 + Mermaid SVG + footnotes via headless Chrome)
│   ├── diseno-tool-tree-codi.md    # Low-level executable spec for Tool Tree + CODITP01
│   └── images/                     # Vector SVG diagrams (architecture, binary formats, Level 2)
├── include/codi/
│   ├── format.hpp                  # .bacodi POD structs (16 KB align)
│   ├── toolpack.hpp                # .toolpack (CODITP01) + MlpRouterTree (CODIRT01) binary contracts
│   ├── engine.hpp                  # C++20 codi::Engine API
│   └── c_api.h                     # Unified C ABI + Level 2 + Tool Tree (CUDA, Metal, Vulkan, CPU)
├── src/
│   ├── bacodi_mmap.{hpp,cpp}       # Zero-copy mmap loader + zero-dependency SHA-256
│   ├── engine_cuda.cpp             # CUDA runtime + CUDA Graphs + Level 2 + Hot-Plug LoRA
│   ├── engine_metal.{hpp,mm}       # Apple Silicon Metal 3.0+ runtime (16 KB Zero-Copy)
│   ├── engine_vulkan.{hpp,cpp}     # Vulkan 1.2/1.3 runtime (Wave32/64 + WMMA)
│   ├── engine_cpu.{hpp,cpp}        # Multi-ISA CPU runtime + Level 2 + Hot-Plug LoRA
│   └── codi_cli.cpp                # Standalone C++ CLI
├── kernels/
│   ├── cuda/                       # 6 multi-slot PTX super-kernels + e8_codebook.cuh (0 spills)
│   ├── metal/                      # 25 MSL 3.0+ kernels (Apple7/M1 <= 32 KB threadgroup)
│   └── vulkan/                     # 20 GLSL 4.50 -> SPIR-V compute shaders
├── python/
│   ├── codi_runtime/               # Public library: CodiRuntime, ContinuousBatchScheduler, PrometheusMetrics
│   └── codi_dev/                   # Development oracle + .bacodi exporter + Trie builder
├── examples/
│   ├── codi_server/                # OpenAI HTTP server + API key + /metrics + Hot-Plug Web UI
│   └── codi_cli.py                 # Remote/local CLI + --toolpack + --show-route + REPL
├── tools/
│   ├── train/                      # Generic pipeline: codi_train.py (prepare-base|toolpack|router|manifest|publish-hf|inspect|train|export|all)
│   ├── release.py                  # Automated release pipeline + ptxas audit (0 spills)
│   ├── build_{metal,vulkan,cpu}.py # Native backend build scripts
│   ├── export_v10_es.py            # HF + LoRA -> .bacodi exporter
│   ├── eval_tooltree_detailed.py   # Detailed Tool Tree + CODIRT01 evaluator
│   └── bench_{matrix,remote_4750u}.py
└── tests/                          # Binary parity, Level 2 Zero-Copy, Tool Tree, Metal, Vulkan, CPU, Server/CLI
```
