# Architectural Upgrades & Research Roadmap

> Language: **English** | [Versión en Español](../es/roadmap-upgrades.md) | [Architecture](architecture.md) | [Tool Tree Training Guide](tools/train.md) | [Corpus & CDNV Guide](tools/corpus.md)

This document tracks the planned next-generation upgrades for `codi-engine` centered on one unifying engineering principle: **find the cleanest geometric representation of the problem, discard nuisance noise early, and compile structure offline so runtime inference stays minimal and deterministic.**

---

## Summary Matrix

| Upgrade | Target Component | Runtime Overhead | Expected Gain | Priority |
|---|---|---:|---|---|
| **1. Mid-Network Routing (Layer 15/16)** | `engine_cuda.cpp`, `engine_cpu.cpp`, `.codirouter` | **`-50%` commit forward** | Eliminates the extra `commit_steps=1` pass by activating `.toolpack` inside the same forward | **P0** |
| **2. GBDT / Boosted-Tree Router (`CODIRT02`)** | `toolpack.hpp`, `codi_train.py router` | **`~30–100 KB`, `< 0.01 ms`** | `25×–80×` smaller router, higher robustness to `W4` quantization noise | **P0** |
| **3. Hard-Example Boosting Schedule** | `tools/train/train_toolpack.py` | **`0.00 ms`** | Higher `FnExact` / parameter accuracy with fewer total GPU epochs | **P0** |
| **4. Dual CDNV (`CDNV_raw` vs `CDNV_clean`)** | `tools/train/corpus_tools.py`, `codi-studio` | **Offline diagnostic** | Separates prompt/state noise from true semantic branch overlap before training | **P1** |
| **5. Fisher-LDA / Whitening Pre-Conditioning** | `codi_train.py router` (`W1` absorption) | **`0.00 ms`** | Absorbs intra-class noise rejection into `W1` offline (same zero-cost trick as $Q_{\mathrm{res}}$) | **P1** |
| **6. Intent-Only Routing + Context Slicing** | `codi_runtime`, `codi_server` | **`-5×` to `-10×` prefill** | Routes on clean user intent, then injects only branch-relevant state | **P1** |
| **7. Differentiable CDNV Link Loss ($\mathcal{F}_{\mathrm{link}}$)** | `tools/train/train_toolpack.py` | **`0.00 ms`** | Jointly collapses intra-class variance ($\sigma^2_c \to 0$) across the $K$-step CODI loop | **P2** |
| **8. Remote GPU Offloading (`codi-studio` ↔ Google Colab)** | `examples/codi_studio/`, `colab_worker.ipynb` | **Offline training** | Trains `.toolpack` / `prepare-base` on cheap Colab T4/L4/A100 GPUs from any CPU-only laptop | **P1** |

---

## 1. Mid-Network Routing at Layer 15/16 (Save on Forward Inference)

### Current Bottleneck
Today, `codi-engine` executes all 32 layers of the frozen base model to obtain $z_{K-1}$, runs the router, and then executes `commit_steps=1` (another 32-layer pass with the selected `.toolpack` LoRA active).

### Upgrade
Every `.toolpack` profile (`toolpack_lite`, `toolpack_std`, `toolpack_rich`) only modifies layers **`16..31`** — layers **`0..15`** are 100% frozen and bit-identical across prose and all tool branches.

```mermaid
flowchart LR
    IN["Prompt Prefill"] --> L0["Layers 0..15 (100% Frozen Base)"]
    L0 --> R16{"Layer-16 Router (< 0.02 ms)"}
    R16 -- "Prose (class 0)" --> L16P["Layers 16..31 (0 LoRA)"]
    R16 -- "Tool branch i" --> L16T["Layers 16..31 (+ LoRA_i active in SAME forward)"]
    L16P --> OUTP["Prose Decode (242 tok/s)"]
    L16T --> OUTT["Constrained <tool_call> Decode"]
```

By training the router on the post-Layer-15 residual state $h_{15}$ (in rotated $Q_{\mathrm{res}}$ space), the engine activates the selected `.toolpack` **mid-forward** before entering Layer 16, eliminating the extra commit forward pass completely.

---

## 2. Gain / Gradient-Boosted Decision Tree (GBDT) Style Training & Inference

Inspired by gain-boosted decision tree schedules and compact compiled inference engines:

### 2A. Compact INT8 Boosted-Tree Router (`CODIRT02`)
Instead of relying solely on a dense `256 × 2560` FP32 MLP (`~2.5 MiB`), add a second router backend inside `CODIRT02`:
- A shallow **gradient-boosted decision tree ensemble** (e.g., 32–64 trees of depth 3–4, quantized to INT8 thresholds) trained on the top Fisher-whitened projections of $z_{K-1}$ (or $h_{15}$).
- **Footprint:** `~30–100 KB` (vs `2.5 MiB` MLP) — fits entirely in L1/L2 CPU cache.
- **Benefit:** Naturally robust to `W4`/`E8P` quantization jitter, zero matrix-multiply overhead on CPU/edge targets, and fast to recalibrate locally per sub-branch.

### 2B. Hard-Example Boosting Schedule for `.toolpack` Training
Replace uniform multi-epoch LoRA training with a 2-round boosted schedule in `tools/train/train_toolpack.py`:
1. **Round 1 (Base fit):** Train `1.5` uniform epochs on the branch corpus.
2. **Gain / Residual Audit:** Score training/validation examples through the quantized `.bacodi` + draft `.toolpack` to find exact `FnName`, parameter-key, and parameter-value errors.
3. **Round 2 (Boosted residual fit):** Up-weight failed and high-loss examples by `3×–4×` (keeping a `1×` floor on easy examples to prevent drift) and train `1.5` focused epochs.

This concentrates LoRA rank capacity on the exact boundary cases instead of overfitting already-solved templates.

---

## 3. Representation Geometry: Rotations ($Q_{\mathrm{res}}$), Noise Rejection & Dual CDNV

### Why Hadamard Rotations ($Q_{\mathrm{res}}$) Always Help
An orthogonal rotation ($Q^\top Q = I$) preserves all inner products, angles, and distances ($(Qx)^\top (Qy) = x^\top y$), so it loses zero signal. Its power comes from **destroying massive activation outliers**: spreading extreme spikes across all $D$ dimensions turns activations and weights into a nearly isotropic Gaussian distribution, eliminating low-bit (`W4` / `E8P`) rounding noise without adding runtime cost.

### Adding Noise Rejection to CDNV
Because orthogonal rotations preserve norms and variances, `Q_res` alone leaves raw CDNV unchanged:

$$\mathrm{CDNV}(c_1, c_2) = \frac{\sigma^2_{c_1} + \sigma^2_{c_2}}{2 \, \|\mu_{c_1} - \mu_{c_2}\|^2}$$

When prompts contain large shared context blocks (e.g., 900+ tokens of JSON application state) plus a short 10-token user request, intra-class variance $\sigma^2_c$ is dominated by state noise rather than user intent. Three upgrades directly address this:

1. **Dual CDNV Diagnostic (`CDNV_raw` vs `CDNV_clean`):**
   - `codi_train.py cdnv` will report both **`CDNV_raw`** (full $D$-dimensional space) and **`CDNV_clean`** (after projecting out the top intra-class nuisance variance directions via regularized within-class whitening $\Sigma_W^{-1/2}$).
   - **High `CDNV_raw` + Low `CDNV_clean` (`< 0.10`):** Branches are cleanly separable; the issue is prompt/state noise (fixable at the router with zero corpus changes).
   - **High `CDNV_raw` + High `CDNV_clean` (`> 0.15`):** Genuine semantic overlap between branches (refine tool descriptions, add contrastive examples, or restructure the tree).

2. **Zero-Overhead Fisher-LDA Pre-Conditioning in `.codirouter` (`W1`):**
   - Compute the regularized intra-class whitening / Fisher discriminant basis $P_{\mathrm{LDA}}$ directly on the quantized `W4` latents (`copy_slot_x_res`).
   - Initialize or pre-multiply the router's input projection $W_1 \leftarrow W_1 P_{\mathrm{LDA}}$ **offline**.
   - **Runtime cost:** **`0.00 ms`** — absorbed directly into `W1` just like $Q_{\mathrm{res}}$!

3. **Intent-Only Routing + Post-Route Context Slicing:**
   - Route on the clean user intent (or whitened latent), then inject only the slice of application state required by the selected branch.
   - Cuts prefill tokens by **`5×–10×`** and prevents irrelevant state keys from distracting parameter extraction.

---

## 4. Differentiable CDNV Structural Link Loss ($\mathcal{F}_{\mathrm{link}}$)

Viewing the $K$-step CODI loop as a discrete-time optimal-control trajectory $\psi(0) \to \psi(K)$ with terminal task loss $\mathcal{F}_{\mathrm{out}}(\psi(K))$ and a structural link regularizer $\mathcal{F}_{\mathrm{link}}[\mathcal{A}, \psi, \theta]$:

$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CE}}(\text{tool\_call} \mid z_K) + \lambda \cdot \mathrm{CDNV}_{\mathrm{diff}}(z_{K-1})$$

When training shared CODI latent steps or input adapters, adding a differentiable CDNV penalty directly encourages the $K$-step latent dynamics to collapse intra-class nuisance variance ($\sigma^2_c \to 0$) while maximizing inter-branch margin ($\|\mu_i - \mu_j\| \uparrow$) before the router ever runs.

---

## 5. Remote GPU Offloading for `codi-studio` (Google Colab / RunPod / Vast.ai)

Because `codi-engine` runs inference and CDNV audits natively on any CPU-only laptop, the only step that benefits strongly from a GPU is LoRA backpropagation (`prepare-base` and `.toolpack` training). Two complementary integration modes will let `codi-studio` offload training to cheap cloud GPUs (Colab T4 / L4 / A100, Vast.ai, RunPod, or a LAN GPU box):

### 5A. Recommended: Live Remote GPU Worker (`colab_worker.ipynb` + HTTPS Tunnel)
1. **One-click Colab Notebook (`examples/codi_studio/colab_worker.ipynb`):** Launched directly from a button inside `codi-studio` (*"Open in Google Colab"*).
2. **Ephemeral authenticated worker:** Running the single cell in Colab installs minimal dependencies, starts a lightweight HTTP+SSE worker (`colab_worker.py`) protected by a one-time Bearer token, and exposes it over a zero-signup HTTPS tunnel (e.g., `cloudflared tunnel --url http://127.0.0.1:8765`, or optional Tailscale/ngrok).
3. **Seamless Studio offloading:** Paste the tunnel URL + token into `codi-studio` (Step 1 / Step 5). Local steps (tool/CSV editing, corpus generation, native CPU CDNV, test server) stay on your machine; when you click **Train**, `codi-studio` uploads only the small branch JSONL (`~1–5 MiB`), streams live `@@TP` progress bars over SSE into the local Studio drawer, and automatically downloads each finished `.toolpack` (`~14–26 MiB`) and `.codirouter` (`~2.5 MiB`) back to your local workspace as soon as each branch finishes (so a Colab disconnect never loses completed branches).
4. **Provider-agnostic:** The exact same worker protocol works on Google Colab, RunPod, Vast.ai, Kaggle, or another GPU machine on your local network.

### 5B. Fallback: Self-Contained `.ipynb` + Bundle Export (Zero Tunnels)
For environments behind strict corporate firewalls, `codi-studio` can export a single `studio_bundle.zip` (`specs/`, `split/*.jsonl`, and a pre-filled `train_in_colab.ipynb`). Upload to Colab, click **Run All** (optionally saving artifacts to Google Drive), and import the resulting `toolpacks.zip` back into Step 6 of `codi-studio` to evaluate, serve, and publish to Hugging Face Hub.

