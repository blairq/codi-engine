# Architectural Upgrades & Research Roadmap

> Language: **English** | [Versión en Español](../es/roadmap-upgrades.md) | [Architecture](architecture.md) | [Tool Tree Training Guide](tools/train.md) | [Corpus & CDNV Guide](tools/corpus.md)

This document tracks the planned next-generation upgrades for `codi-engine` centered on one unifying engineering principle: **find the cleanest geometric representation of the problem, discard nuisance noise early, and compile structure offline so runtime inference stays minimal and deterministic.**

---

## Summary Matrix

| Upgrade | Target Component | Measured Cost / Footprint | Verified Gain (RTX 3090 + CPU AVX-512) | Status |
|---|---|---:|---|---|
| **1. Mid-Network Routing (Layer 15/16)** | `engine_cuda.cpp`, `engine_cpu.cpp`, `.codirouter`, `codi-studio` | **`-46.9%` CUDA / `-50.8%` CPU** | `5.1 ms` vs `9.6 ms` (3090) and `44.0 ms` vs `89.5 ms` (CPU) activating `.toolpack` mid-forward | **✅ Implemented** |
| **2. GBDT / Boosted-Tree Router (`CODIRT02`)** | `toolpack.hpp`, `toolpack_io.py`, `codi_train.py`, `codi-studio` | **`36.5 KB` (`35×` smaller)** | `36.5 KB` vs `1282.6 KB` MLP, `100.0%` `val_acc`, bit-exact CUDA/CPU routing parity | **✅ Implemented** |
| **3. Hard-Example Boosting Schedule** | `tools/train/train_toolpack.py`, `codi_train.py`, `codi-studio` | **`0.00 ms` runtime** | 2-round schedule (`3.0×` weight on top-30% hardest examples at 50% of training steps) | **✅ Implemented** |
| **4. Dual CDNV (`CDNV_raw` vs `CDNV_clean`)** | `tools/train/corpus_tools.py`, `codi-studio` | **Offline diagnostic (`<0.1s`)** | Separates `noise_only` (`raw=0.137 -> clean=0.003`) from true semantic collisions before training | **✅ Implemented** |
| **5. Fisher-LDA / Whitening Pre-Conditioning** | `train_mlp_router_tree.py`, `codi-studio` | **`0.00 ms` runtime** | Offline intra-class whitening absorbed into `W1` (`100.0%` `val_acc` at Layer 15 and 31) | **✅ Implemented** |
| **6. Intent-Only Routing + Context Slicing** | `codi_runtime/state_filter.py`, `codi_server`, `codi-studio` | **`-5×` to `-10×` prefill** | `--filter-state` flag slices large JSON state blocks to branch-relevant keys | **✅ Implemented** |
| **7. Differentiable CDNV Link Loss ($\mathcal{F}_{\mathrm{link}}$)** | `tools/train/train_toolpack.py`, `codi_train.py`, `codi-studio` | **`0.00 ms` runtime** | `--cdnv-loss-weight λ`: penalizes differentiable intra-class variance during CODI commit | **✅ Implemented** |
| **8. Google Colab Zero-Tunnel GPU Execution** | `examples/codi_studio/colab.ipynb` | **Offline training** | `make studio-colab` with zero third-party tunnels and persistent Google Drive storage | **✅ Implemented** |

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

## 5. Google Colab Zero-Tunnel GPU Execution (`make studio-colab`) — *Implemented*

Instead of maintaining a separate remote worker API or third-party tunnels (`ngrok` / `cloudflared`), **`codi-studio` runs directly inside Google Colab** with a single API, persistent **Google Drive** storage (`/content/drive/MyDrive/codi-studio`), and Google's native authenticated HTTPS proxy:

- **Notebook:** [`examples/codi_studio/colab.ipynb`](../../examples/codi_studio/colab.ipynb) (`make studio-colab`)
- **Zero external tunnels:** Cell 2 calls `google.colab.output.serve_kernel_port_as_window(8090)`, opening the full `codi-studio` HTML UI over a Google-authenticated HTTPS URL.
- **Zero giant uploads from home:** Base `.bacodi` (`2.16 GiB`), `.toolpack`s, and HF Hub publishing (`~500 MB/s` datacenter uplink) all happen right next to the Colab GPU (T4 / L4 / A100 / Blackwell).
- **Future CLI-only cloud runner (`make studio-cloud`):** Optional headless launcher for API-driven GPU clouds (RunPod, Vast.ai, or GCP Colab Enterprise).

---

## 6. Next Wave of Optimizations (Wave 2 — 109-Tool / 10-Branch + Prose Benchmark)

Concrete engineering improvements discovered and validated while scaling to **109 tools (10 branches + prose, ~10k examples)** on 2× RTX 3090:

| # | Upgrade | Target Component | Measured / Expected Impact | Status |
|---|---|---|---|---|
| **9** | **Declarative per-branch `state_keys` in `tree_spec.json`** | `state_filter.py`, `codi_server`, `codi-studio` | Cut prompt size **`5.82×`**, sped up live end-to-end latency **`3.87×`** (`1,393 ms → 360 ms`), and lifted `FnExact` `+5.2` pts (`56.4% → 61.6%`) | **✅ Implemented** |
| **10** | **Compact `CODIRT02` `ResLin+GBDT` router (distilled CE + Boundary-Jacobian SVD)** | `toolpack.hpp`, `train_mlp_router_tree.py` | INT8 linear residual shortcut (`reserved[0]&1`) + 16 `d=3` trees over Boundary-Jacobian SVDs (`92.5 KB`, `17.0 us` C++ = `35.8×` faster & `69×` smaller than `6.4 MB` MLP at equal `94.36%` accuracy) | **✅ Implemented** |
| **11** | **Native Multi-GPU parallelism (`--devices 0,1,...`)** | `codi_train.py train-tree`, `train_mlp_router_tree.py`, `codi-studio` | Linearly scales latent extraction and branch training across 2+ GPUs out of the box (`2×` speedup) | **Pending (P1)** |
| **12** | **Regime-aware Fisher-LDA auto-gating ($N$ vs $D$ & `--clean-intent`)** | `train_mlp_router_tree.py` | Automatically disables Fisher-LDA when `--clean-intent` is active or $N < 1.2 D$ (avoids whitening spectral inversion) | **✅ Implemented** |
| **13** | **Joint backward without `retain_graph=True` for `--cdnv-loss-weight`** | `tools/train/train_toolpack.py` | Accumulates latent representations per micro-batch for a single joint backward pass, saving ~20% VRAM and training time | **Pending (P1)** |
| **14** | **Automatic round-1 minority/clarification tool weighting** | `train_toolpack.py`, `state_filter.py` | Inverse-frequency `count^(-0.35)` balancing from step 1 + `Estado: [{...}]` support; lifted clarification/missing-data tool from `0% → 48.5%` | **✅ Implemented** |
| **15** | **Margin-adaptive `max_k=2` routing (`--route-margin 0.25`)** | `scheduler.py`, `codi_server` | Activates 2 `.toolpack`s only when `p1 - p2 < margin` (`+2.7%` routing recall on 1,171 eval cases) | **✅ Implemented** |
| **16** | **LoRA `alpha = 2 × r` ratio + parameter-value entropy check under Trie** | `train_toolpack.py`, `codi_runtime` | `alpha = 2r` (`arXiv:2606.08051`) verified in `v4` (`91.1%` `FnName` and `80.2%` `FnExact` conditioned on correct route); Trie entropy check pending | **🟡 Partial (P1)** |
| **17** | **Full multi-step CODI CoT distillation ($K = 4\text{--}6$ base + `commit_steps = 2..3`)** | `train_codi_base_router.py`, `codi_train.py pretune-k4` | Validated on 109 tools: `CODI K=4` + `LoRA+ 3×` + `rsLoRA α=8` + Kurtosis jumps `84.2% → 95.73%` (`2×` faster: `94.28%` at step 450) | **✅ Implemented** |
| **18** | **Exact-`.bacodi` QLoRA for `.toolpack` training (exact unpack + unrotate)** | `tools/train/train_toolpack.py`, `codi_train.py`, `codi-studio` | `--exact-w4-quant`: unpacks & unrotates the exact quantized tensors from `.bacodi` (`W4`/`E8`/`GPTQ`, `cos=0.9997` vs CUDA W4, `12.4×` less drift than BF16) to cancel $\Delta W_{\text{quant}}$ at `0.00 ms` runtime | **✅ Implemented** |
| **19** | **Rotations 2.0: $z_k$ Kurtosis Regularizer + Learned Rotation (*SpinQuant*)** | `train_codi_base_router.py`, `exporter_bacodi.py` | Kurtosis regularizer (`0.005`) on $z_k$ shipped and verified (`95.73%`); Cayley *SpinQuant* optimizer pending | **🟡 Partial (Kurtosis ✅)** |
| **20** | **Clean layer split (`L0..15` = CODI `K=4` routing + prose `KL` anchor; `L16..31` = `.toolpack`)** | `train_codi_base_router.py` (`--layer-start/--layer-end --route-layer 15 --kl-anchor-weight`) | Shipped in `codi_train.py pretune-k4`: isolates `L0..15` with prose `KL` anchor and captures `h_15` for Upgrade #1 | **✅ Implemented** |
| **21** | **Convergence accelerators (`LoRA+` `lr_B = 3–4× lr_A` + calibrated `rsLoRA` `α = 2√r`)** | `train_toolpack.py`, `train_codi_base_router.py`, `codi_train.py` | Validated on 109 tools: `2×` faster convergence (`94.28%` at 450 steps vs `92.23%`, peak `95.73%` vs `95.22%`) | **✅ Implemented** |
| **22** | **Soft label-outlier handling without hard pruning (*Symmetric CE* / *CausalNeg*)** | `train_codi_base_router.py` (`--rce-weight 0.10`), `gen_corpus.py` | *Symmetric Cross-Entropy* shipped in `pretune-k4`; *CausalNeg* counterfactual pair synthesis pending | **🟡 Partial (SymCE ✅)** |
| **23** | **⭐ `CODIRT03` Multi-Prototype Spherical K-Means INT8 router (`mproto` — Best technique to date)** | `toolpack.hpp`, `toolpack_io.py`, `train_mlp_router_tree.py`, `codi_train.py`, `codi-studio` | `M=6` INT8 spherical centroids per class + `LogSumExp` (`166 KB`, `53.6 us` C++ = `39×` smaller & `11.3×` faster than `6.4 MB` MLP [`608 us`]); **beats the MLP on held-out eval (`94.53%–94.79%` `eval_1171`, up to `93.79%` `eval_290`)**, `< 3s` CPU fit, zero overfit, 100% hot-plug | **✅ Implemented (⭐ Default)** |
| **24** | **Transfer to `.toolpack` layer generation (LoRA Trajectory-EMA/SWA, Per-Layer Adaptive Rank & Intra-Branch Multi-Proto Pre-Check)** | `train_toolpack.py`, `toolpack.hpp` | (a) Trajectory EMA/SWA over final 25% of LoRA epochs (`0.00 ms` runtime), (b) per-branch / per-layer adaptive rank `r` (`ToolpackWriter` already stores rank per tensor), (c) intra-branch Multi-Proto boundary weighting from step 1 + `15 KB` per-branch tool/clarification pre-check | **Pending (P1)** |

### Measured Progression on 109-Tool Benchmark (290 Live W4 Cases, RTX 3090)

| Metric | Baseline (`v2`) | Wave 1 (`v3`: Boost `3×` + CDNV + Clean-Intent) | Wave 2 (`v4`: + `state_keys` + `alpha=2r` + Minority + Margin `0.25`) | Total Gain |
|---|---:|---:|---:|---:|
| **Route accuracy** | `75.2%` | `79.3%` | **`79.7%`** | **`+4.5` pts** |
| **Global `FnName` (conditional on route)** | `44.4%` | `66.0%` | **`70.0%` (`91.1%` cond.)** | **`+25.6` pts** |
| **Global `FnExact` (conditional on route)** | `36.0%` | `56.4%` | **`61.6%` (`80.2%` cond.)** | **`+25.6` pts** |
| **Clarification / missing-data tool** | `0.0%` | `39.4%` | **`48.5%`** | **`+48.5` pts** |
| **Route TTFT** | `1,227.1 ms` | `47.9 ms` | **`47.2 ms`** | **`26.0×` faster** |
| **Total end-to-end latency** | `1,392.9 ms` | `1,276.6 ms` | **`360.1 ms`** | **`3.87×` faster** |

### Applicable Literature Notes (arXiv)
- **#9 Structure-Preserving Context Pruning (TSCG, DTOC, SWE-Pruner / LaMR):** token-dropping compressors break JSON and parameter fidelity in 4B models; use **deterministic schema-preserving slicing** (declarative per-branch `state_keys`) plus entity-aware filtering of long JSON arrays.
- **#10 Soft-Logit Distillation MLP → Oblique GBDT (`CODIRT02`):** distill soft logits ($T=2$) from the teacher MLP (`5.1 MB`) into compact `CODIRT02` (`~120 KB`) using top $W_1$ directions as INT8 projections to close the accuracy gap at `< 0.01 ms`.
- **#12 Whitening vs Ledoit-Wolf (*Whitening Not Recommended for Classification Tasks in LLMs*; *Whitening Inverts the Hierarchy*, 2026; *Exact Degeneracy Under Balanced k-Shot Sampling*, 2026):** full whitening inverts spectral hierarchy and amplifies degenerate noise when $N < D$; switch to **analytic Ledoit-Wolf shrinkage** or **centering-only** whenever `--clean-intent` is enabled.
- **#13 Directional Neural Collapse (*Directional Neural Collapse*; *AnchorSim / Mental Simulation Collapse*; *CSCR*):** applying a **hard-negative directional CDNV** auxiliary loss in a single micro-batch `backward()` prevents latent step collapse without `retain_graph=True`.
- **#14 Abstention Under Constrained Decoding (*Decomposing Constrained Decoding in Tool-Call Abstention*; *Uncertainty Quantification for Function-Calling*, 2026; *RLAAR*; *ClarifyMT-Bench*):** grammar/Trie constraints can force parameter guessing when required arguments are missing; add a **first-value-token entropy/confidence check** to trigger clarification/abstention instead of hallucinating.
- **High-Leverage Acceptance Boosters (*How Small Can You Go? Qwen 3.5 4B LoRA*, `arXiv:2606.08051`):**
  - **Margin-adaptive `max_k=2` routing (`p1 - p2 < 0.25`):** when the router is uncertain between two sibling branches, activate both `.toolpack`s with their merged Trie (already natively supported in `codi-engine`) to recover borderline routing errors.
  - **LoRA `alpha = 2 × r` + clean structured state:** in `arXiv:2606.08051`, **Qwen 3.5 (4B)** reaches **96.60% F1 / 91.67% Exact Match** on structured parameter extraction using `alpha = 2r` and noise-free structured inputs.

