# Epistemic Detector, Knowledge Cartridges & Dual Anytime Routing

> Language: **English** | [Versión en Español](../es/detector-epistemico-y-conocimiento.md) | [Full English Docs](README.md) | [Training Guide](tools/train.md) | [Mathematical Preprint (ES)](../es/paper-detector-epistemico-sueno-codi.md)

This engineering & API guide covers the latest **`codi-engine`** capabilities:

1. **Pure Knowledge Cartridges (`--pack-mode knowledge`)** alongside Tool Cartridges (`--pack-mode tool`), backed by **Global Softmax Hot-Unplug** (`0%` sibling-branch leakage).
2. **Dual Anytime Multi-Prototype Router (`CODIRT03`)** with adaptive `k = 0` halting (`--banach-tau 0.70`) and the **U-Valley Invariant**.
3. **Built-In Epistemic Detector (`codi_runtime.epistemic`)** with a dual `k=0 / k=4` unified orthonormal basis, class-conditional Mahalanobis distance, Theorem 2 tight spherical bound, exact full-vocab payload entropy, and **4 Cognitive Regimes (`A`, `B`, `C`, `D`)** enabling **Zero-Shot Escalation**.
4. **Epistemic Telemetry & Episode Feedback Protocol** in `codi-server` and the built-in Web UI.

---

## Quick-Reference Architecture

```mermaid
flowchart TD
    IN["User prompt (0 tools in prompt)"]
    PRE["1. Frozen Base Prefill (.bacodi · 0 LoRA)"]
    Z0["Initial state z_0 in Q_res^T space"]
    K0{"2. k=0 Router (root_k0.codirouter · CODIRT03)"}
    HALT_P["Early halt at k=0 (prose_score >= banach_tau)"]
    CODI["3. CODI Loop K=4 steps (frozen base)"]
    ZK["Reflected state z_{K-1} and trajectory z_traj"]
    RTR{"4. CODIRT03 Router + Global Softmax over all C trained classes"}
    PROSA["PROSE Path: 0 LoRA · commit_steps=0"]
    KNOW["Knowledge Cartridge (mode=knowledge · has_trie=False · commit_steps=1)"]
    TOOL["Tool Cartridge (mode=tool · ToolSpecTrie · commit_steps=1)"]
    DEC["5. Decode + Exact full-vocab H_payload entropy"]
    EPI["6. EpistemicDetector: r_perp, d_M_cls, T_2, rho_max, kappa_max, H_payload"]
    REG["Regime Classification: A / B / C / D + episode_id"]
    STORE["7. ExperienceStore + /v1/epistemic/feedback + Web UI"]

    IN --> PRE --> Z0 --> K0
    K0 -- "Confident prose at k=0" --> HALT_P --> PROSA
    K0 -- "Cartridge or low confidence" --> CODI --> ZK --> RTR
    RTR -- "Prose or unloaded branch (Hot-Unplug)" --> PROSA
    RTR -- "Loaded knowledge cartridge" --> KNOW
    RTR -- "Loaded tool cartridge" --> TOOL
    PROSA --> DEC
    KNOW --> DEC
    TOOL --> DEC
    ZK -. "z_traj" .-> EPI
    Z0 -. "z_0 (when k=0)" .-> EPI
    DEC --> EPI --> REG --> STORE
```

---

## 1. Pure Knowledge Cartridges (`--pack-mode knowledge`) vs. Tool Cartridges (`--pack-mode tool`)

A `.toolpack` (`CODITP01`) is no longer restricted to structured XML `<tool_call>` emissions. `codi-engine` supports two native cartridge modes hot-plugged onto the same frozen `.bacodi` base:

| Capability | `--pack-mode tool` *(default)* | `--pack-mode knowledge` |
|---|---|---|
| **Purpose** | Function selection and strict XML argument extraction | Factual reference knowledge, technical manuals, policies, specialized prose |
| **Training loss weighting** | Boosts `<function=...>` (`--function-weight`) and `<parameter=...>` (`--param-weight`) + `minority_balance` | Natural-language prose loss + optional domain-agnostic **`--fact-token-weight`** (boosts numbers, codes, units, and mid-sentence entities; `minority_balance` disabled) |
| **Recommended profile** | `toolpack_std` (`L16..L31`, GDN/Attn + `MLP_DOWN`) | **`toolpack_knowledge`** (`L10..L31`, `GDN_OUT`, `ATTN_O`, `MLP_GATE/UP/DOWN` — targets mid-to-upper FFN key-value memory) |
| **Section 4 (Trie JSON)** | `tools` and `sequences` extracted from corpus; `has_trie = True` | `"pack_mode": "knowledge"`, `"tools": []`, `"sequences": []`; `has_trie = False` |
| **Speculative Trie decode** | Active (`ToolSpecTrie` proposes lossless XML bursts) | Cleanly disabled (`ToolSpecTrie` returns empty; unconstrained natural prose) |
| **Readout residual adapter** | Optional (`--readout-adapter`) | **Strongly recommended** (`--readout-adapter --readout-rank 32`) for crisp factual recall |
| **A/B verification (`/v1/toolpacks/compare`)** | Verifies `has_tool_call` or routed branch difference | Verifies routed branch or generated text difference (`ON` vs `OFF`) |

### Declaring a Knowledge Cartridge in `specs/tree_spec.json`

Declare `"mode": "knowledge"` with `"tools": []` in `tree_spec.json` (supported by `split-tree`, `train-tree`, and `train_mlp_router_tree.py`):

```json
{
  "branches": {
    "audio": {
      "parent": "",
      "mode": "tool",
      "description": "Mixer, volume, and audio routing controls",
      "tools": ["audio_set_volume", "audio_mute_channel"]
    },
    "calendar": {
      "parent": "",
      "mode": "tool",
      "description": "Events, reminders, and availability",
      "tools": ["calendar_create_event", "calendar_list_events"]
    },
    "tech_manual": {
      "parent": "",
      "mode": "knowledge",
      "description": "Technical reference manual and operating procedures",
      "tools": []
    }
  }
}
```

### Training a Knowledge Cartridge (`codi_train.py`)

Combine `--pack-mode knowledge`, `--profile toolpack_knowledge` (targeting mid-to-upper FFN key-value memory across `L10..L31`), `--fact-token-weight 2.5` (domain-agnostic weighting on numbers, codes, units, and proper nouns), `--readout-adapter` (modular rank-$r$ readout residual right before `lm_head`), and `--asvd-energy 0.995` (preserving crisp factual recall under exact $r \times r$ Activation-Weighted SVD compression):

```bash
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch tech_manual \
  --pack-mode knowledge \
  --description "Technical reference manual and operating procedures" \
  --data ./out/split/tech_manual.jsonl \
  --negatives ./out/split/prosa_neg.jsonl \
  --output ./runs/toolpacks/tech_manual.toolpack \
  --profile toolpack_knowledge \
  --fact-token-weight 2.5 \
  --lora-r 16 --lora-alpha 16 --epochs 5 \
  --readout-adapter --readout-rank 32 \
  --asvd-energy 0.995 \
  --device cuda:0
```

When `CodiRuntime.load_toolpack()` loads a knowledge cartridge, it inspects Section 4 (`pack_mode == "knowledge"` or empty `tools` & `sequences`), skips `ToolSpecTrie` construction, and sets `info.has_trie = False`. Decoding runs as unconstrained natural prose with zero XML grammar bias.

### Global Softmax Hot-Unplug (`0%` Sibling-Branch Leakage)

When a cartridge is turned **OFF** live (`DELETE /v1/toolpacks/{id}` or Web UI toggle), masking its logit *before* softmax would renormalize its probability mass onto the remaining sibling branches — causing spurious false activations in unrelated packs.

Instead, `score_node()` (`include/codi/toolpack.hpp`) computes a **Global Softmax over all $C$ trained classes** (including unloaded ones) and only then filters eligible loaded packs:

$$p_c = \frac{\exp(\ell_c / T)}{\sum_{j=0}^{C-1} \exp(\ell_j / T)}$$

When a user asks a `tech_manual` question while `tech_manual.toolpack` is **unloaded (OFF)**, the high logit of `tech_manual` still anchors the global denominator, keeping all loaded sibling branches (`audio`, `calendar`, `devops`) near `0` (below `prose_threshold`). The engine falls back cleanly to **frozen base prose (`0` LoRA)** with **`0%` sibling-branch leakage**.

---

## 2. Dual Anytime Multi-Prototype Router (`CODIRT03`)

The **`CODIRT03`** format stores **INT8** unit-hypersphere prototypes trained with 3-restart *Spherical K-Means++* (`~165 KB`, `~15 µs`, zero gradient overfitting).

For each class $c \in \{0, \dots, C-1\}$ with unit prototypes $\{p_m\}_{m \in \mathcal{M}_c}$, the cosine-scale score and logit are:

$$g_c(\hat{z}) = \frac{1}{\tau}\left(\mathrm{LogSumExp}_{m \in \mathcal{M}_c}(\tau \langle \hat{z}, p_m \rangle + b_m) + b_c\right), \qquad \ell_c(\hat{z}) = \frac{\tau \cdot g_c(\hat{z})}{T}$$

### Training Dual Anytime Tables (`root.codirouter` + `root_k0.codirouter`)

With `--router-type mproto --dual-anytime`, [`tools/train/train_mlp_router_tree.py`](../../tools/train/train_mlp_router_tree.py) extracts both $z_0$ (post-prefill, `k=0`) and $z_{K-1}$ (post-CODI, `k=4`) directly from the quantized `.bacodi` model and exports two companion routers:

- `root.codirouter`: main `CODIRT03` table trained on $z_{K-1}$ (or `--fuse-k0-k4 --k0-weight 0.35`).
- `root_k0.codirouter`: companion `CODIRT03` table trained strictly on the $z_0$ (`k=0`) manifold.

```bash
python3 tools/train/train_mlp_router_tree.py \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --tree-spec ./specs/tree_spec.json \
  --data ./out/split/router_cal.jsonl \
  --out-dir ./runs/routers \
  --router-type mproto \
  --mproto-k 6 --mproto-tau 20.0 \
  --dual-anytime \
  --device cuda:0
```

### Adaptive `k=0` Halting (`--banach-tau 0.70`) & the U-Valley Invariant

With `--banach-tau 0.70` (default in `codi-server` and `ContinuousBatchScheduler`), `CodiRuntime.route_slot_anytime()` evaluates `root_k0.codirouter` at `k=0` before running any CODI steps:

- **Prose path (early halt at `k=0`):** if `root_k0.codirouter` selects `prose` with `prose_score >= banach_tau`, the slot **halts immediately at `k=0`**, skips all `K=4` CODI steps, and decodes directly on the frozen base (`0` LoRA, peak throughput, lowest TTFT).
- **Cartridge path (U-Valley Invariant):** if a tool or knowledge cartridge is selected at `k=0` or an intermediate step $s < K$, the scheduler **always completes the remaining CODI steps up to $K_{\mathrm{exec}} = K$** (`K=4`) before running `commit_steps = 1` and decoding. This preserves the **U-Valley Invariant**: every cartridge executes on the exact $K_{\mathrm{exec}} = K$ latent attractor it was trained on.

---

## 3. Built-In Epistemic Detector (`codi_runtime.epistemic`)

[`python/codi_runtime/epistemic.py`](../../python/codi_runtime/epistemic.py) implements a pure Python + NumPy epistemic and aleatoric uncertainty engine with zero extra model forward passes.

### Geometric, Trajectory, and Readout Signals

1. **Dual `k=0 / k=4` Unified Orthonormal Basis ($U_r^{\mathrm{joint}}$):**
   - `EpistemicCalibration._build_unified_basis()` constructs an orthonormal basis $U_r^{\mathrm{joint}} \in \mathbb{R}^{D \times r}$ that:
     1. Spans all class centroids $\mu_c$ exactly ($\varepsilon_\mu = 0$).
     2. Augments orthogonally with the top right singular vectors of $M_2$ up to rank $r$.
     3. Diagonalizes the projected within-class covariance $\tilde{\Sigma}_W = U_{\mathrm{raw}}^T \Sigma_W U_{\mathrm{raw}} = V \mathrm{diag}(\tilde{\lambda}) V^T$, setting $U_r^{\mathrm{joint}} = U_{\mathrm{raw}} V$.
   - When `Z_k0` is supplied, a companion `U_r_k0` basis (`mu_proj_k0`, `inv_eigs_k0`, `mu_perp_k0`, `sigma_perp_k0`, `mu_m_k0`, `sigma_m_k0`, `eps_p_k0`, `l_p_k0`) is stored so `k=0`-halted prose queries are evaluated on the exact $z_0$ manifold while `K=4` queries use $z_{K-1}$.

2. **Exact Orthogonal Residual ($r_\perp^{\mathrm{raw}}$) & Class-Conditional Mahalanobis ($d_M^{\mathrm{cls}}$):**
   - `compute_r_perp_raw()` computes $c_z = (U_r^{\mathrm{joint}})^T \hat{z}$ and $r_\perp^{\mathrm{raw}} = \|\hat{z} - U_r^{\mathrm{joint}} c_z\|_2$ via explicit subtraction (never $\sqrt{1 - \|c_z\|^2}$, preventing catastrophic cancellation near $0$).
   - `compute_d_maha_cls()` computes the minimum within-class Mahalanobis distance across class centroids inside $U_r^{\mathrm{joint}}$, closing **inter-cluster cavities under Neural Collapse**:
     $$d_M^{\mathrm{cls}}(\hat{z}) = \min_{c} \sqrt{\sum_{i=1}^{r} \frac{(\mu_{c,i}^{\mathrm{proj}} - c_{z,i})^2}{\tilde{\lambda}_i + \lambda_0}}$$

3. **Tight Spherical Prototype Bound (Theorem 2):**
   - `compute_t2_bound(r_perp, eps_p, l_p)` upper-bounds the maximum achievable prototype cosine score given $r_\perp^{\mathrm{raw}}$ and prototype residual $\varepsilon_p$:
     $$T_2(r_\perp, \varepsilon_p, L_p) = \begin{cases} L_p & \text{if } r_\perp < \varepsilon_p / L_p \\ \sqrt{\max(0, 1 - r_\perp^2)}\sqrt{\max(0, L_p^2 - \varepsilon_p^2)} + \varepsilon_p r_\perp & \text{otherwise} \end{cases}$$

4. **Fixed-Point-Safe Latent Trajectory Dynamics ($\rho_t$, $\kappa_t$):**
   - `compute_trajectory_stats(z_traj, delta_floor=1e-3)` computes unit-sphere step norms $\delta_t = \|\hat{z}_{t+1} - \hat{z}_t\|_2$, contraction ratio $\rho_{\max} = \max_t (\delta_t / (\delta_{t-1} + 10^{-8}))$, and turning curvature $\kappa_{\max} = \max_t (1 - \cos(\Delta \hat{z}_t, \Delta \hat{z}_{t-1}))$.
   - Fixed-point guard: if $\max(\delta_t, \delta_{t-1}) < \text{delta\_floor}$ then $\rho_t = 0$, and if $\min(\delta_t, \delta_{t-1}) < \text{delta\_floor}$ then $\kappa_t = 0$, preventing numerical-noise curvature spikes on converged trajectories.

5. **Exact Full-Vocab Payload Entropy ($H_{\mathrm{payload}}^{(W)}$) & Readout JSD:**
   - `compute_exact_entropy_and_top64(logits)` computes exact full-vocab Shannon entropy in **float64** ($H = \log Z - \frac{1}{Z}\sum_i e^{x_i - m}(x_i - m)$) plus top-64 token IDs/probabilities and `tail_prob`.
   - Over a 24-token prose window, the scheduler **skips `<think>...</think>` blocks, control tags, punctuation, and Spanish/English syntactic stopwords** via `is_payload_token()`, tracking peak $H_{\mathrm{payload}}^{(W)}$ and the most uncertain token (`h_payload_token`).
   - When `k=0` vs `k=K` readouts are available, `compute_js_top64_union()` computes exact Jensen-Shannon divergence over `union(top64_0, top64_K)` + tail bucket.

6. **Pure Mondrian Route-Conditional Split-Conformal Thresholds & Pre-$r_\perp$ ABTT Prose De-Biasing:**
   - Open-ended prose has systematically wider latent variance than structured tool calls; sharing a single global `tau_e` inflates false positives on in-distribution prose.
   - `EpistemicCalibration.fit_from_latents(..., conformal_alpha=0.05, abtt_k=0, h_payload_prose_val=...)` implements **Pure Mondrian Conformal Prediction**: it keeps a **single globally standardized nonconformity score** $S_{\mathrm{epist}}^{\mathrm{dom}}$ (preserving cross-route AUROC/ECE and heterogeneous knowledge vs. tool cartridges) while partitioning the finite-sample split-conformal threshold per route/class (`tau_e_prose` on prose, `tau_e_tool = max_c q_{1-\alpha}(S_dom | c)` across all non-prose classes) at both `k=4` and `k=0` (`tau_e_tool_k0`, `tau_e_prose_k0`), plus calibrated `tau_h` on ID prose `h_payload`.
   - When `abtt_k > 0`, it also fits the top-`k` principal nuisance directions of centered ID prose (`abtt_prose`, `abtt_prose_k0`) and projects them out + re-normalizes onto $\mathbb{S}^{D-1}$ *before* computing $r_\perp^{\mathrm{raw}}$ and $d_M^{\mathrm{cls}}$ on prose-routed queries (preserving exact $O(D)$ rotational invariance per Theorem 1).
   - Regime `D` uses decoupled gates: `(s_epist_dom > tau_e_eff) or (routed_to_prose and s_epist_prose > tau_e)`, reporting the exact effective threshold in `telemetry.tau_e_used`.

7. **Deterministic Runtime State/Schema Grounding (`codi_runtime.validate_tool_call_against_state`):**
   - When prompts include a leading `State: {...}` / `Estado: {...}` JSON block with allowed-option lists (`available_*`, `valid_*`, `allowed_*`, `disponibles_*`, containing strings or `{id, name}` objects), `validate_tool_call_against_state(prompt, output_text, auto_rewrite=True)` deterministically validates extracted XML `<tool_call>` arguments against state in `< 0.1 ms` and can rewrite out-of-state hallucinations into `<function=ask_clarification>`.

### The 4 Cognitive Regimes (`A`, `B`, `C`, `D`)

The detector fuses domain epistemic risk $S_{\mathrm{epist}}^{\mathrm{dom}}$ ($r_\perp^{\mathrm{raw}}$, $d_M^{\mathrm{cls}}$, $s_{\max}$), prose epistemic risk $S_{\mathrm{epist}}^{\mathrm{prose}}$ ($H_{\mathrm{payload}}$, $J_{\mathrm{readout}}$, active only when `routed_to_prose=True`), and aleatoric risk $S_{\mathrm{aleat}}$ (class margin $\Delta g$, curvature $\kappa_{\max}$):

$$S_{\mathrm{epist}} = \max\!\left(S_{\mathrm{epist}}^{\mathrm{dom}},\; S_{\mathrm{epist}}^{\mathrm{prose}}\right)$$

| Regime | Label (`regime_label`) | Exact Rule in `EpistemicDetector.evaluate()` | Operational Meaning |
| :---: |---|---|---|
| **`A`** | `Reflejo` | $S_{\mathrm{epist}} \le \tau_e$, non-ambiguous, `k_steps_used == 0` | Familiar query resolved at `k=0` (direct frozen-base prose, zero CODI steps) |
| **`B`** | `Razonado` | $S_{\mathrm{epist}} \le \tau_e$, non-ambiguous, `k_steps_used > 0` | In-distribution query resolved after `K`-step CODI latent reflection |
| **`C`** | `Ambiguo` | $S_{\mathrm{epist}} \le \tau_e$ and ($\Delta g < \tau_\Delta$ or $\kappa_{\max} > 0.8$ or $S_{\mathrm{aleat}} \ge 0.55$) | Aleatoric ambiguity / boundary between known branches (ideal for clarification or `top-2` composition) |
| **`D`** | `Frontera Epistémica` | $S_{\mathrm{epist}}^{\mathrm{dom}} > \tau_e^{\mathrm{eff}}$ (Mondrian route/step threshold `tau_e_used`) or ($S_{\mathrm{epist}}^{\mathrm{prose}} > \tau_e$) | Out-of-distribution (OOD), inter-cluster cavity, or high factual entropy — **Zero-Shot Escalation** |

### Zero-Shot Escalation: Eliminating Supervised `escalate` Cartridges

Training a supervised `escalate` branch attempts to approximate the **infinite complement of the domain** using a finite set of synthetic negative prompts. That objective is mathematically ill-posed: novel OOD queries still land inside the known-class simplex, while synthetic negatives often collide in CDNV with legitimate branches.

With the built-in Epistemic Detector, **you no longer need a supervised `escalate` cartridge**:
- Out-of-domain prompts trigger high orthogonal residual ($r_\perp^{\mathrm{raw}}$), high within-class Mahalanobis distance ($d_M^{\mathrm{cls}}$), or high payload entropy ($H_{\mathrm{payload}}$).
- The detector classifies the episode directly into **Regime `D` (`Frontera Epistémica`)** **zero-shot**, allowing your orchestrator to abstain, ask for confirmation, or escalate to a larger model with zero synthetic negative data.

### Complete Python API Walkthrough

```python
import numpy as np
from codi_runtime import (
    CodiRuntime,
    EpistemicCalibration,
    EpistemicDetector,
    ExperienceStore,
)
from codi_runtime.engine import _load_codirt03_table

# 1. Fit dual k=0 / k=4 calibration from router_cal.jsonl latents
#    Z_k4: [N, D] post-CODI (k=4), Z_k0: [N, D] post-prefill (k=0)
#    y:    [N] class indices in [0..C-1]
rt_main = _load_codirt03_table("./runs/routers/root.codirouter")
rt_k0 = _load_codirt03_table("./runs/routers/root_k0.codirouter")

cal = EpistemicCalibration.fit_from_latents(
    Z_k4,
    y,
    classes=rt_main.classes,
    r=64,
    router_table=rt_main,
    Z_k0=Z_k0,
    router_table_k0=rt_k0,
    val_fraction=0.25,
    conformal_alpha=0.05,
    abtt_k=2,
    seed=42,
)
cal.save("./runs/routers/epistemic_cal.npz")

# 2. Load calibration into the production runtime
rt = CodiRuntime(
    model_path="./runs/base/base-w4_lm8_g32.bacodi",
    tokenizer="Qwen/Qwen3.5-4B",
    toolpacks=["./runs/toolpacks/audio.toolpack", "./runs/toolpacks/tech_manual.toolpack"],
)
rt.load_router("./runs/routers/root.codirouter")
rt.load_anytime_k0_router("./runs/routers/root_k0.codirouter")
rt.load_epistemic_calibration("./runs/routers/epistemic_cal.npz")

# 3. Direct manual evaluation with EpistemicDetector
detector: EpistemicDetector = rt.get_epistemic_detector()
telemetry = detector.evaluate(
    z_traj=[z_0, z_1, z_2, z_3, z_4],
    router_table=rt_main,
    router_table_k0=rt_k0,
    routed_packs=[{"name": "tech_manual", "weight": 1.0}],
    k_steps_used=4,
    h_tok_0=0.21,
    h_payload=0.45,
    h_payload_token="voltage",
)
print(telemetry.regime, telemetry.s_epist, telemetry.to_dict())

# 4. Episode logging & verified feedback via ExperienceStore
store = ExperienceStore(maxlen=1000, jsonl_path="./runs/episodes.jsonl")
store.record(
    telemetry.episode_id,
    messages=[{"role": "user", "content": "What is the module thermal limit?"}],
    output_text="The nominal thermal limit is 75 °C.",
    epistemic=telemetry,
    routed_packs=[{"name": "tech_manual", "weight": 1.0}],
)
store.add_feedback(
    telemetry.episode_id,
    verdict="ok",
    verifier="operator",
    trust_tier="tier_1",
)
```

> **Zero-file fallback:** if no `.npz` calibration file is present on disk, `runtime.get_epistemic_detector(auto_bootstrap=True)` automatically bootstraps an uncalibrated fallback (`calibrated=False`) directly from loaded `CODIRT03` prototypes via `EpistemicCalibration.from_router_table(table)`.

---

## 4. Epistemic Telemetry & Episode Feedback Protocol (`codi-server` + Web UI)

### `codi-server` CLI Flags

```bash
python3 examples/codi_server/server.py \
  --model ./runs/base/base-w4_lm8_g32.bacodi \
  --tokenizer Qwen/Qwen3.5-4B \
  --toolpacks-dir ./runs/toolpacks \
  --router ./runs/routers/root.codirouter \
  --banach-tau 0.70 \
  --epistemic-cal ./runs/routers/epistemic_cal.npz \
  --epistemic-tag \
  --max-slots 8 --port 8080 --api-key codi-dev-key
```

- `--epistemic-cal <path.npz>`: explicitly loads an `EpistemicCalibration` `.npz` file. If omitted, `codi-server` automatically probes for `epistemic_cal.npz` in the `--router` directory first, then in the `--model` directory, and finally falls back to `CODIRT03` prototype bootstrap.
- `--epistemic-tag`: prepends an inline `<epistemic ... />` tag to assistant responses (off by default; also toggleable per request via `"include_epistemic_tag": true`).
- `--banach-tau <float>`: Anytime Adaptive Banach Halting threshold (default `0.70`; `0.0` disables).

### Exact `epistemic_telemetry` JSON Schema

Returned at the top level (and inside `codi_metrics.epistemic_telemetry`) of:
- `POST /v1/chat/completions` (both sync JSON and the final SSE chunk before `[DONE]`).
- `POST /v1/toolpacks/compare` (on both `on.epistemic_telemetry` and `off.epistemic_telemetry`).

```json
{
  "episode_id": "ep_9f3a1c2b8d4e0712a5c6f109e2b4d8a1",
  "regime": "B",
  "regime_label": "Razonado",
  "routed_to_prose": false,
  "routed_pack": "tech_manual",
  "k_steps_used": 4,
  "r_perp_raw": 0.2184,
  "d_maha_cls": 1.4215,
  "s_max": 0.8412,
  "t2_bound": 0.9758,
  "delta_g": 0.3105,
  "h_cls": 0.0412,
  "rho_max": 0.6241,
  "kappa_max": 0.1830,
  "deltas": [0.412, 0.2571, 0.1512, 0.0943],
  "h_tok_0": 0.194,
  "h_payload": 0.382,
  "h_payload_token": "75",
  "js_readout": null,
  "s_epist_dom": 0.0521,
  "s_epist_prose": 0.0,
  "s_epist": 0.0521,
  "s_aleat": 0.1128,
  "calibrated": true,
  "tau_e_used": 0.1942
}
```

### Runtime-Injected `<epistemic ... />` Tag (Auto-Stripped on Next Turn)

When `--epistemic-tag` or `"include_epistemic_tag": true` is enabled, the runtime prepends:

```xml
<epistemic id="ep_9f3a1c2b8d4e0712a5c6f109e2b4d8a1" regime="B" risk="0.052" aleat="0.113" ood="0.218" dm="1.42" h_pay="0.38" k="4" pack="tech_manual" />
```

On subsequent turns, `CodiRuntime.format_chat_prompt()` automatically calls `strip_epistemic_tags()` across all conversation messages so telemetry tags **never pollute prefill tokens or latent states**.

### Feedback Endpoints & Inline Interception

#### 1. `POST /v1/epistemic/feedback`

Records a verdict for a previously generated episode:

```bash
curl -X POST http://127.0.0.1:8080/v1/epistemic/feedback \
  -H "Authorization: Bearer codi-dev-key" \
  -H "Content-Type: application/json" \
  -d '{
    "episode_id": "ep_9f3a1c2b8d4e0712a5c6f109e2b4d8a1",
    "verdict": "wrong",
    "truth": "The nominal thermal limit is 80 °C.",
    "target_pack": "tech_manual",
    "verifier": "operator",
    "trust_tier": "tier_1"
  }'
```

Allowed verdicts (`VALID_FEEDBACK_VERDICTS`): `ok`, `good`, `correct`, `bien`, `wrong`, `bad`, `mal`, `hallucination`, `abstain`, `wrong_pack`, `missing_tool`, `needs_review`.

#### 2. `GET /v1/epistemic/episodes?limit=50`

Lists recent episodes from `ExperienceStore` with full epistemic telemetry, routed packs, and attached feedback records.

#### 3. Inline `<feedback ...>...</feedback>` Interception in `/v1/chat/completions`

A client or agent can submit feedback directly inside the last `user` message of `/v1/chat/completions`:

```xml
<feedback id="ep_9f3a1c2b8d4e0712a5c6f109e2b4d8a1" verdict="wrong" pack="tech_manual" trust_tier="tier_1">The nominal thermal limit is 80 °C.</feedback>
```

- `codi-server` intercepts the tag via `parse_feedback_tags()`, stores the verdict in `ExperienceStore`, and **if no other user text remains**, returns an immediate acknowledgment without running model inference.
- If additional user text follows the tag, the feedback is stored and only the remaining text is forwarded to the scheduler.

#### 4. `trust_tier` Anti-Poisoning Provenance Model

Every feedback record tracks `verifier` and `trust_tier` to isolate consolidation pipelines against data poisoning:

| `trust_tier` | Typical Source | Consolidation Policy |
|---|---|---|
| **`tier_0`** | Deterministic oracle / programmatic verifier (unit tests, tool exit code, schema validator) | High trust — eligible for automated consolidation |
| **`tier_1`** | Authenticated operator or human reviewer *(default in Web UI & API)* | Verified trust — eligible for review and incremental retraining |
| **`tier_2`** | Unverified end user or external heuristic | Quarantined — telemetry/audit only; never consolidated into weights without promotion |

#### 5. Interactive Web UI (`http://127.0.0.1:8080/`)

Every assistant turn (in both SSE chat and `/v1/toolpacks/compare` A/B cards) renders:
- **Regime Pill (`A` / `B` / `C` / `D`)** showing `risk`, `r⊥`, `H_pay`, `k`, and short `episode_id`; clicking expands all underlying metrics (`S_epist`, `S_aleat`, `d_M`, `T2`, `delta_g`, `rho_max`, `kappa_max`, `H_tok0`, `H_payload`).
- **`✓ Bien` and `✗ Mal` buttons** wired directly to `POST /v1/epistemic/feedback` (`verdict="ok"` / `"wrong"`).
