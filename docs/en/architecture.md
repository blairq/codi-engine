# Architecture Deep-Dive

> Language: **English** | [Full English Docs](README.md) | [Documentación en Español](../es/README.md) | [Root README](../../README.md)

`codi-engine` is a native **C++20 (`-O3`)** inference runtime built specifically for hybrid **`Qwen3.5`** architectures (`24x Gated DeltaNet` constant-memory recurrence + `8x Full Attention` with `H256`-rotated `INT8` KV cache). Its architecture combines five tightly integrated pillars:

1. **Dual `development` vs `release` architecture** for bit-exact mathematical parity.
2. **CODI continuous latent reasoning (`K` steps)** directly in residual space without emitting discrete `<think>` tokens.
3. **Exact Hadamard invariance (`Q_res` + block rotations)** folded into both `.bacodi` weights and `.toolpack` LoRA matrices.
4. **Hierarchical Hot-Plug Tool Tree (1..4 levels)** routed over post-CODI latent state $z_{K-1}$ via `MlpRouterTree` (`.codirouter`).
5. **Level 2 Concurrency + Prefix KV Zero-Copy** for heterogeneous continuous batching across CUDA and CPU.

![codi-engine architecture and CODI continuous latent loop](../images/codi-architecture.svg)

---

## 1. Dual Architecture (`development` vs `release`)

- **`development` mode ([`python/codi_dev/`](../../python/codi_dev/)):** Modular reference oracle (`float_ref` and `bit_exact`) for iterating on `Gated DeltaNet` math, `W4` / `E8P 2-bit` vector lattice quantization, `FP64` Hadamard rotations, deterministic CSR Trie construction, and `.bacodi` export.
- **`release` mode (C++20 `-O3` + [`tools/release.py`](../../tools/release.py)):** Fully automated build and verification pipeline compiling all native backends behind a single C ABI ([`include/codi/c_api.h`](../../include/codi/c_api.h)), auditing `ptxas -v` (**`0 spills`**, `regs <= 128`), validating numerical parity against `development` (`cos >= 0.9999`, `KL < 1e-4`), verifying bit-for-bit determinism (`20/20` SHA-256), and enforcing latency gates.

---

## 2. CODI Continuous Latent Loop (`K` Steps)

Traditional explicit Chain-of-Thought forces a small model to materialize hundreds of discrete `<think>...</think>` tokens, invoking `lm_head` at every single step. In **`codi-engine`**, the **CODI** block runs **`K` continuous latent reflection steps** directly inside the rotated residual stream $Q_{\text{res}}^T \in \mathbb{R}^{D}$ (`D = 2560`), with **zero `lm_head` calls and zero discrete thinking tokens**:

1. **`prefill_slot(slot_id, prompt_ids)`** processes the user turn on the **frozen base model (`0` LoRA)** and leaves $z_0 = h_{\text{pre}} \in \mathbb{R}^{2560}$ in `ws.x_res[slot_id]`.
2. **`step_codi_batch(slot_ids, K)`** loops `k = 0 .. K-1`: applies `codi_kronecker_bridge` (`RMSNorm(z_k)` in the `H20 x H128` basis using `gamma_final`) and executes all **32 hybrid layers (`24x GDN + 8x QSA`)**, updating the slot's `GDN + KV` state *in-place*. On CUDA, the entire `CODI K=4 + lm_head + argmax` sequence executes inside a **persistent CUDA Graph with `0` CPU synchronizations** (`15.1 ms` on RTX 3090).
3. **`route_slot(slot_id)`** reads the post-CODI latent vector $z_{K-1}$ in a **strictly read-only** pass (`< 0.02 ms`, without mutating `ws.x_res` or calling `codi_bridge`) before sampling the first token.
4. **Zero-friction branch dispatch:**
   - **Prose (`0` packs):** calls `run_codi_batch(slot, commit_steps=0)` to apply `RMSNorm -> lm_head(z_{K-1}) -> argmax` directly. **Overhead: `0` extra layers, `0.00 ms`, bit-identical to the frozen base model.**
   - **Tool Call (`1` or `2` packs):** binds the selected `.toolpack`(s) via `set_slot_toolpacks()` and executes **`commit_steps = 1`** (`Base + sum g_m * LoRA_m`, attending to the full prompt + `K` latent states already stored in `GDN + KV`), followed by `lm_head(z_K)` and decode accelerated by **lossless Trie speculative decoding** (`verify_tokens`).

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
    RTR -- "Prose wins or (1 - q_prose) < tau_prose" --> PROSA --> LM_P --> DEC_P
    RTR -- "Single or composite branch selected" --> TOOL --> COMMIT --> LM_T --> DEC_T
```

Why `commit_steps = 1` matters for modular Tool Trees:
- The frozen base model has never seen hot-plugged branches added later; a single adapted commit step transitions from the shared latent representation $z_{K-1}$ to the branch's `<tool_call>` syntax.
- Every `.toolpack` is trained on the exact same frozen `prefill + K CODI` states (`model.disable_adapter(), torch.no_grad()`), giving exact train/inference parity and aligned `top-2` composition.

---

## 3. Exact Hadamard Invariance (`Q_res`) for Base & LoRA

In `.bacodi`, residual `RMSNorm` scales are absorbed into base linear weights and an orthogonal global rotation is applied to the residual stream (`D = 2560 = 20 * 128`):

$$Q_{\text{res}} = \mathrm{diag}(s)\,(H_{20} \otimes H_{128}), \qquad s \in \{+1, -1\}^{2560}\;(\text{seed}=20260924)$$

Even though the Paley matrix $H_{20}$ is non-symmetric ($H_{20}^T \neq H_{20}$), $Q_{\text{res}}$ is strictly orthogonal ($Q_{\text{res}} Q_{\text{res}}^T = Q_{\text{res}}^T Q_{\text{res}} = I_D$). Every residual vector in the runtime lives in rotated coordinates $x_{\text{rot}} = Q_{\text{res}}^T x$, and because Euclidean norm is orthogonal-invariant, unit RMSNorm commutes with $Q_{\text{res}}^T$:

$$\hat{x}_{\text{rot}} = \mathrm{rms\_norm\_unit}(x_{\text{rot}}) = Q_{\text{res}}^T \hat{x}$$

In addition, output projections use online symmetric block Hadamard rotations ($H_{\text{blk}}^T = H_{\text{blk}}$, $H_{\text{blk}}^2 = I$): `H512` for `mlp.down_proj`, `H256` for `attn.o_proj`, and `H128` for `gdn.out_proj`.

To guarantee **zero runtime rotation overhead**, each `.toolpack` **pre-rotates its LoRA weights in `FP64`** during export:

- **Input projections from the residual stream** (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj`) with absorbed RMSNorm scale $g = \mathbf{1} + w_{\text{norm}}$:

$$A_{\text{rot}} = \bigl(A\,\mathrm{diag}(g)\bigr)\,Q_{\text{res}}, \qquad B_{\text{rot}} = \frac{\alpha}{r}\,B$$

- **Output projections back to the residual stream** (`gdn.out_proj` with $H_{128}$, `attn.o_proj` with $H_{256}$, `mlp.down_proj` with $H_{512}$):

$$A_{\text{rot}} = A\,\mathrm{diag}(H_{\text{blk}}), \qquad B_{\text{rot}} = \frac{\alpha}{r}\,Q_{\text{res}}^T B$$

### Frobenius Norm Balancing for `FP16` Precision

Before casting `(A_rot, B_rot)` to IEEE-754 `FP16`, `codi-engine` applies an exact product-invariant scale factor $c$ so `A` and `B` share the same dynamic range (eliminating `FP16` underflow, max absolute error `< 1e-3`, cosine `>= 0.99999`):

$$c = \sqrt{\frac{\|B_{\text{rot}}\|_F + 10^{-12}}{\|A_{\text{rot}}\|_F + 10^{-12}}}, \qquad A_{\text{rot}}^{\text{fp16}} = \mathrm{fp16}(c \cdot A_{\text{rot}}), \qquad B_{\text{rot}}^{\text{fp16}} = \mathrm{fp16}(c^{-1} \cdot B_{\text{rot}})$$

At inference time, kernels execute `y += g_m * (B_rot @ (A_rot @ x_rot))` directly in Hadamard space.

### `LoraTargetId` Master Table (`Qwen3.5-4B`)

| `target_id` | C++ Enum | HF Module | `in_f` | `out_f` | Runtime Destination | `A_rot` (`FP64`) | `B_rot` (`FP64`) |
|---:|---|---|---:|---:|---|---|---|
| `0` | `GDN_IN_QKV` | `linear_attn.in_proj_qkv` | 2560 | 8192 | `proj_buf[0..8192)` | `(A * g_in) @ Q_res` | `(alpha/r) * B` |
| `1` | `GDN_IN_Z` | `linear_attn.in_proj_z` | 2560 | 4096 | `proj_buf[8192..12288)` | `(A * g_in) @ Q_res` | `(alpha/r) * B` |
| `2` | `GDN_OUT_PROJ` | `linear_attn.out_proj` | 4096 | 2560 | `x_res` (`+=`) | `A @ diag(H_128)` | `(alpha/r) * Q_res^T @ B` |
| `3` | `ATTN_Q_PROJ` | `self_attn.q_proj` | 2560 | 8192 | `proj_buf[0..8192)` | `(A * g_in) @ Q_res` | `(alpha/r) * B` |
| `4` | `ATTN_K_PROJ` | `self_attn.k_proj` | 2560 | 1024 | `proj_buf[8192..9216)` | `(A * g_in) @ Q_res` | `(alpha/r) * B` |
| `5` | `ATTN_V_PROJ` | `self_attn.v_proj` | 2560 | 1024 | `proj_buf[9216..10240)` | `(A * g_in) @ Q_res` | `(alpha/r) * B` |
| `6` | `ATTN_O_PROJ` | `self_attn.o_proj` | 4096 | 2560 | `x_res` (`+=`) | `A @ diag(H_256)` | `(alpha/r) * Q_res^T @ B` |
| `7` | `MLP_GATE` | `mlp.gate_proj` | 2560 | 9216 | `proj_buf` (interleaved `H_512`) | `(A * g_mlp) @ Q_res` | `(alpha/r) * B` |
| `8` | `MLP_UP` | `mlp.up_proj` | 2560 | 9216 | `proj_buf` (interleaved `H_512`) | `(A * g_mlp) @ Q_res` | `(alpha/r) * B` |
| `9` | `MLP_DOWN` | `mlp.down_proj` | 9216 | 2560 | `x_res` (`+=`) | `A @ diag(H_512)` | `(alpha/r) * Q_res^T @ B` |
| `10` | `GDN_IN_B` | `linear_attn.in_proj_b` | 2560 | 32 | `ab_buf[0..32)` | `(A * g_in) @ Q_res` | `(alpha/r) * B` |
| `11` | `GDN_IN_A` | `linear_attn.in_proj_a` | 2560 | 32 | `ab_buf[32..64)` | `(A * g_in) @ Q_res` | `(alpha/r) * B` |

> **Interleaved `MLP_GATE` / `MLP_UP` row layout:** In `.bacodi`, `mlp.w_gate_up` is interleaved in `blk = had_down_block = 512` row blocks (`[gate_blk0; up_blk0; ...]`). Storing `MLP_GATE` and `MLP_UP` separately in `.toolpack` avoids zero padding, and the kernel maps logical row `r` to `dst = (r / blk) * (2 * blk) + (r % blk)` for `MLP_GATE` and `+ blk` for `MLP_UP`.

---

## 4. Hierarchical Tool Tree (1..4 Levels) & `MlpRouterTree`

Tools are organized into a **1-to-4 level hierarchy** (`parent_branch`), where every leaf is an independent `.toolpack` (`~4.5–26.7 MiB`) and each parent node can load an optional 2-layer MLP router sidecar **`.codirouter` (`CODIRT01`, `~2.5 MiB`)** implemented in [`include/codi/toolpack.hpp`](../../include/codi/toolpack.hpp).

### Clean Separation of Responsibilities

1. **Prose (`class 0` at root, `0` LoRA):** Prose is **not** a `.toolpack`. When `prose` wins (or `(1 - q_prose) < prose_threshold`), the engine activates `0` adapters and decodes directly with the frozen base model at full speed (`242.3 tok/s`) with `0%` catastrophic forgetting.
2. **Derivation / Escalation (dedicated Level 1 sibling branch):** Requests that require escalating to a larger external model or workflow live as a dedicated Level 1 `.toolpack` branch competing alongside domain tool branches (and can optionally serve as a low-confidence fallback when the request is not prose).
3. **Missing-Data Clarification (inside each leaf `.toolpack`):** Asking follow-up clarification questions for missing or ambiguous arguments lives inside each leaf branch, because required slots depend on that specific domain's schema and entities.

### Routing Mechanics & Live Hot-Plug Masking

- **Unified latent input:** `MlpRouterTree` computes $x_{\text{unit}} = \mathrm{RMSNorm}(z_{K-1}) = \sqrt{D} \cdot z_{K-1} / (\|z_{K-1}\|_2 + 10^{-8})$ **once** and evaluates `SiLU(W1 @ x_unit + b1) -> W2` at each active tree level with a joint softmax over eligible classes.
- **Live Hot-Plug masking:** Before softmax at any node, `MlpRouterTree` checks `has_active_descendant(class_name)` and masks out any branch that has no loaded `.toolpack` leaf beneath it. Loading or unloading packs via REST (`POST /v1/toolpacks/load`, `DELETE /v1/toolpacks/{id}`) or the Web UI updates routing immediately without retraining.
- **Deterministic Prose-Blocked / Tool-Only mode (`disable_prose`):** Instead of injecting a fragile system prompt (which shifts $z_{K-1}$, wastes prefill tokens, and remains probabilistic), setting `codi_router_config_t.disable_prose = 1` (live via `POST /v1/router/config`, `--no-prose`, or the Web UI checkbox) masks `class 0` (`prose`) out of the root softmax (`prose_score = 0.0`). Every request is deterministically routed to the best-matching active branch (or your Level 1 `escalation` branch for out-of-scope chat). Combined with Trie Constrained Schema Decoding, free-form prose output becomes mathematically impossible.
- **Instant zero-calibration fallback (mixed mode):** Newly hot-plugged `.toolpack` files that are not yet registered in a `.codirouter` are scored immediately via their embedded Section 1B cosine prototype (`COSINE_PROTOTYPE`) or calibrated linear probe (`LINEAR_CALIBRATED`).
- **`top-1` vs `top-2` composition policy:**
  - **Prose:** $q_{\text{prose}} \ge q_1$ or $(1 - q_{\text{prose}}) < \tau_{\text{prose}}$ $\implies$ `0` packs.
  - **`top-1`:** 1 leaf active with exact weight `g_1 = 1.0` + `Trie_1`.
  - **`top-2` composite:** if $q_2 \ge \tau_{\text{multi}}$ and $q_2 \ge \rho_{\text{multi}} \cdot q_1$ $\implies$ convex blend $g_1 \cdot \text{LoRA}_1 + g_2 \cdot \text{LoRA}_2$ ($g_1 + g_2 = \gamma_{\text{merge}}$, default `1.0`) + union `Trie_1 U Trie_2`.

```mermaid
flowchart TD
    Z["Post-CODI latent state: z_{K-1} in Q_res^T space"]
    MASK["Live Hot-Plug Mask (only nodes with >= 1 loaded .toolpack leaf)"]
    ROOT{"Level 1 — Root: MlpRouterTree (CODIRT01) + Joint Softmax"}

    P["PROSE (class 0 · 0 LoRA · 0.00 ms overhead)"]
    ESC["Branch: escalation / derivation (Level 1 sibling)"]
    B_AUD["Branch: audio (parent='')"]
    B_VID["Branch: video (parent='')"]
    B_CAL["Branch: calendar (parent='')"]
    B_DEV["Branch: devops (parent='')"]

    S_MIX["Level 2 sub-branch: audio/mixer"]
    S_DSP["Level 2 sub-branch: audio/dsp (UNLOADED - masked out)"]
    S_GIT["Level 2 sub-branch: devops/git"]
    S_K8S["Level 2 sub-branch: devops/k8s"]
    S_LOG["Level 3 sub-branch: devops/k8s/logs"]

    DEC{"Leaf selection policy (clarification handled inside each leaf)"}
    TOP1["Top-1: 1x LoRA (g = 1.0) + Trie_i"]
    TOP2["Top-2 Composite: g1*LoRA_i + g2*LoRA_j (g1 + g2 = 1.0) + Trie_i U Trie_j"]

    Z --> ROOT
    MASK -. "filters eligible classes" .-> ROOT

    ROOT -- "q_prose wins" --> P
    ROOT --> ESC
    ROOT --> B_AUD
    ROOT --> B_VID
    ROOT --> B_CAL
    ROOT --> B_DEV

    B_AUD --> S_MIX
    B_AUD -. "hot-unplug" .-> S_DSP
    B_DEV --> S_GIT
    B_DEV --> S_K8S --> S_LOG

    ESC --> DEC
    S_MIX --> DEC
    B_VID --> DEC
    B_CAL --> DEC
    S_GIT --> DEC
    S_LOG --> DEC

    DEC -- "clear top-1" --> TOP1
    DEC -- "q2 >= tau_multi and q2 >= rho*q1" --> TOP2
```

### Standard `.toolpack` Profiles (`Qwen3.5-4B`, 32 layers, sparse storage)

| Profile | Active Layers | Target Projections (`LoraTargetId`) | FP16 Size (`r=8`) | FP16 Size (`r=16`) | Recommended Use |
|---|---|---|---:|---:|---|
| `toolpack_lite` | `16..31` | `GDN_OUT`, `ATTN_O`, `MLP_DOWN` | `4.50 MiB` | `9.00 MiB` | Small branches (1–8 tools), CPU / edge |
| **`toolpack_std`** *(default)* | `16..31` | `GDN_IN_QKV`, `GDN_OUT`, `ATTN_Q/V/O`, `MLP_DOWN` | **`7.34 MiB`** | **`14.69 MiB`** | Best quality / size / latency balance |
| **`toolpack_rich`** | `16..31` | `GDN_IN_QKV`, `GDN_OUT`, `ATTN_Q/K/V/O`, `MLP_GATE/UP/DOWN` | `13.34 MiB` | **`26.69 MiB`** | Dense branches with complex schemas (10–30+ tools) |
| `toolpack_all_mid` | `0..31` | `GDN_OUT`, `ATTN_O`, `MLP_DOWN` | `9.00 MiB` | `18.00 MiB` | Domains with syntax far from base distribution |
| `toolpack_full` | `0..31` | All 10 primary projections (`0..9`) | `29.06 MiB` | `58.13 MiB` | Macro-branches with 50+ tools |

---

## 5. Binary Anatomy: `.bacodi`, `.toolpack` (`CODITP01`), and `.codirouter` (`CODIRT01`)

All three formats are **little-endian POD** contracts verified at compile time with `static_assert`. Sections in `.bacodi` and `.toolpack` are **16 KB aligned** (simultaneously satisfying Linux `4 KB` pages and Apple Silicon `MTLDevice::newBufferWithBytesNoCopy:` `16 KB` page requirements), while every tensor payload is **256 B aligned** (for CUDA `uint4` vectorized loads and CPU AVX-512).

![Binary anatomy of .bacodi, .toolpack (CODITP01), and .codirouter (CODIRT01)](../images/binary-formats.svg)

| Property | `.bacodi` ([`format.hpp`](../../include/codi/format.hpp)) | `.toolpack` ([`toolpack.hpp`](../../include/codi/toolpack.hpp)) | `.codirouter` ([`toolpack.hpp`](../../include/codi/toolpack.hpp)) |
|---|---|---|---|
| **Magic & Version** | `"CODI"` (v1) | `"CODITP01"` (v1) | `"CODIRT01"` (v1) |
| **Typical Size (`4B`)** | `2.26 GB` (`w4_lm8_g32`) · `1.55 GB` (`e8_mlp_w3_gdn`) | `4.5 – 26.7 MiB` (sparse `(layer, target_id)`) | `~2.5 MiB` per parent node (`H = 256..384`) |
| **Alignment** | `16 KB` sections · `256 B` tensors | `16 KB` sections · `256 B` tensors | Packed `64 B` header + contiguous `FP32` arrays |
| **Header & Integrity** | `FileHeader` (`256 B`) + `SHA-256 [0..weights_off)` + `XXH3-64` per tensor | `CodiToolpackHeader` (`256 B`) + `SHA-256` + `base_fingerprint_sha256` + `XXH3-64` | `CodiRouterHeader` (`64 B`) checking `D`, `is_rotated`, `sign_seed` |
| **Hadamard State** | Sec. 2: `HadamardCodiMeta` (`32 B`), `sign_bitmask`, `H20` Paley, `gamma_final` | `A_rot` / `B_rot` pre-rotated in `FP64` + norm-balanced `FP16` | `W1 [H x D]` pre-rotated in `Q_res^T` (`FP32`), `SiLU`, `W2 [C x H]` |
| **Vocab / Weights** | Pruned `32k–49k` vocab + `256` byte-fallback (`0 UNK`, `INT8`, `-1.19 GB`); `W4_SYM_G32` / `W2_E8_G64` / `W3_LLOYD_G64` | Sec. 1B: `RouterMeta` (`192 B`) + `prototype[D]` + `[router_w[D]]` + `[neg_prototype[D]]`; Sec. 3: `FP16` LoRA | UTF-8 JSON `{"parent":"...","classes":["prose",...]}` + `W1, b1, W2, b2` |
| **Snapshot / Trie** | Sec. 5: `24x GDN FP32` + `8x KV INT8 H256` (`0.2 ms` restore); Sec. 6: `TrieNodeCSR`/`TrieEdgeCSR` (`8 B`) | Sec. 4: `CodiToolpackTrieHeader` (`32 B`) + binary `CSR` + UTF-8 `JSON` | N/A (pure routing over $z_{K-1}$) |

### Compatibility Guardrails on Load

When a `.toolpack` or `.codirouter` is hot-loaded against a running `.bacodi` base, [`ToolpackFile::validate_against_model`](../../include/codi/toolpack.hpp) enforces strict compatibility checks:
- Exact match on `hidden_size`, `intermediate_size`, and `num_layers`.
- Exact match on `HADAMARD_ROTATED`, `sign_seed`, `had_down_block`, `had_o_block`, and `had_out_block`.
- Optional `base_fingerprint_sha256` verification tying each adapter to its exact frozen `.bacodi` lineage.

---

## 6. Level 2 Concurrency & Prefix KV Zero-Copy

Multi-user concurrency is implemented directly at the kernel level (CUDA and CPU) with **heterogeneous Continuous Batching**:

- **Shared base weights:** Base matrix weights are read **once per decode step** across all active slots in the batch.
- **Prefix KV Zero-Copy:** When a shared prompt prefix is present (e.g., `11,747` tokens), its KV cache lives in **a single read-only `INT8` buffer** shared across all 16 slots. Each slot allocates only its `24x` GDN recurrent states plus its private KV suffix (`2,048` tokens) = **`82.5 MB/slot`** (**`16 slots = 1.60 GB`** on CUDA, `-6.86x` memory reduction).
- **Heterogeneous slots per batch:** A single inference step seamlessly mixes **Prose slots (`0` packs)**, **`top-1` slots (`1` pack)**, and **`top-2` composite slots (`2` packs)** from completely different branches of the Tool Tree.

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

---

## See Also

- [Benchmarks](benchmarks.md) — Complete hardware and routing numbers across CUDA, Metal 3.0, Vulkan, and CPU.
- [Hugging Face Hub Publishing](huggingface-hub.md) — Single-repo Model Card, `codi-manifest.json`, and Git LFS + Tag versioning.
- [Tool Tree Training Guide (EN)](tools/train.md) | [Guía de Entrenamiento (ES)](../es/tools/train.md).
- [Low-Level Tool Tree Spec (`CODITP01`)](../diseno-tool-tree-codi.md).
