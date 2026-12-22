# Benchmarks

> Language: **English** | [Full English Docs](README.md) | [Documentación en Español](../es/README.md) | [Root README](../../README.md)

All measurements below were collected on compiled **release `-O3`** native binaries with warmup enabled, verifying bit-exact parity and `0` PTX register spills (`sm_75/80/86/89`).

---

## 1. Hierarchical Tool Tree + `.toolpack` + `MlpRouterTree`

**Setup:** `Qwen3.5-4B` frozen base (`w4_lm8_g32`), **`0` `<tools>` in prompt**, **`0` default system prompt**, NVIDIA RTX 3090 (`sm_86`).

| Scenario | Active Packs | `Decode B=1` | `ms/tok` | `Routing` | `FnName \| route` | `Prose OK` |
|---|---:|---:|---:|---:|---:|---:|
| **Frozen base (prose)** | `0` | **`242.3 tok/s`** | `4.13 ms` | `20/20` (`100%`) | — | **`100%`** |
| **2-branch pilot** (`toolpack_std`, `r=16`, `14.8 MiB`) | `1` | **`207.2 tok/s`** | `4.83 ms` | **`87/88` (`98.9%`)** | `87.1%` *(branch 1)* | **`100%`** |
| **Full 8 branches** (`toolpack_rich`, `r=16`, `26.7 MiB`/branch, 109 tools) | `1` | **`201.7 tok/s`** | `4.96 ms` | **`85.3%`** *(MLP `CODIRT01`)* · `482/787` (`61.2%` linear OOD) | **`83.0%`** *(`83–100%` per branch / `96–100%` clean branches)* | **`96.7%`** |
| **Multi-branch composition** (`top-2`, `toolpack_rich`, `r=16`) | `2` | **`180.1 tok/s`** | `5.55 ms` | — | — | — |

Key observations:
- Prose pays **`0.00 ms`** LoRA overhead (`242.3 tok/s`), preserving `100%` base capabilities.
- Upgrading from a single linear probe to the 2-layer `MlpRouterTree` (`CODIRT01`, `~2.5 MiB`, `< 0.02 ms` latency) lifted out-of-distribution 8-branch routing accuracy from `61.2%` to **`85.3%`**.

---

## 2. Real CODI Latent Step Sweep (`K`)

**Setup:** `v10-codi-es-w4lm8g32.bacodi` on NVIDIA RTX 3090, evaluated over `30` tool calls + `10` prose conversations (`935`-token suffix).

| `K` | `FnName` | `FnExact` | `Prose OK` | `TTFT` *(935 tok)* | `Total` |
|---:|---:|---:|---:|---:|---:|
| `K = 0` | `28/30` (`93.3%`) | `24/30` (`80.0%`) | `10/10` | `1,757 ms` | `1,946 ms` |
| **`K = 1`** | **`29/30` (`96.7%`)** | **`25/30` (`83.3%`)** | `0/10`\* | `1,774 ms` | `1,955 ms` |
| `K = 2` | `29/30` (`96.7%`) | `25/30` (`83.3%`) | `0/10`\* | `1,783 ms` | `1,965 ms` |
| `K = 4` | `29/30` (`96.7%`) | `25/30` (`83.3%`) | `0/10`\* | `1,796 ms` | `1,978 ms` |

*\*In `v10-codi-es`, prose training samples had `0/4082` `<think>` traces and the student only ran `K` latent steps when `<think>` was present. Fixed in [`tools/train/trainer_codi.py`](../../tools/train/trainer_codi.py) for subsequent runs.*

---

## 3. Multi-Backend Matrix (`CUDA`, `Metal 3.0`, `CPU`, `Vulkan`)

**Setup:** `Qwen3.5-4B` (`v10-codi-es`, CODI `K=4`, cached `11,747`-token prefix), evaluated on `30` real tool-calling prompts + `5` general chat prompts on release `-O3` binaries (`make bench`).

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

> **Short-context RTX 3090 (`w4_lm8_g32`):** **`257–261 tok/s`** sustained decode, with **`CODI K=4 + lm_head + argmax = 15.1 ms`** inside the persistent CUDA Graph.

---

## 4. Low-Power Laptop Deep-Dive (`ThinkPad X13 Gen 1` — 4750U 15W + Vega 6)

Remote suite of 10 real cases (`8` tool-calling + `2` prose, `11,747`-token cached prefix) executed via [`tools/bench_remote_4750u.py`](../../tools/bench_remote_4750u.py):

| Cell | Backend | Profile | `Open` | `Prefill` | `TTFT` | `Total` | `Decode` | `Acc` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `cpu_w4_off` | CPU AVX2+F16C (8T) | `w4_lm8_g32` | `295 ms` | `1,579 ms` | `2,017 ms` | `4,766 ms` | `8.6 tok/s` | `1.00` |
| **`cpu_w4_trie (d=3)`** | **CPU AVX2+F16C (8T) + Trie** | **`w4_lm8_g32`** | **`282 ms`** | **`1,528 ms`** | **`1,966 ms`** | **`4,473 ms`** | **`9.6 tok/s`** *(tool `9.6` / prose `9.8`)* | **`2.23`** |
| `cpu_w4_trie (d=6)` | CPU AVX2+F16C (8T) + Trie | `w4_lm8_g32` | `286 ms` | `1,557 ms` | `1,999 ms` | `4,549 ms` | `9.7 tok/s` | `2.66` |
| `cpu_e8_off` | CPU AVX2+F16C (8T) | `e8_mlp_w3_gdn` | `288 ms` | `3,234 ms` | `4,424 ms` | `12,258 ms` | `3.2 tok/s` | `1.00` |
| `cpu_e8_trie (d=6)` | CPU AVX2+F16C (8T) + Trie | `e8_mlp_w3_gdn` | `289 ms` | `3,320 ms` | `4,533 ms` | `11,136 ms` | `4.0 tok/s` | `2.74` |
| **`vk_w4_vega`** | **Vulkan `RADV RENOIR` (`wave=64`)** | **`w4_lm8_g32`** | `806 ms` | `1,774 ms` | `2,168 ms` | `4,644 ms` | **`9.5 tok/s`** | `1.00` |
| `vk_e8_vega` | Vulkan `RADV RENOIR` (`wave=64`) | `e8_mlp_w3_gdn` | `854 ms` | `2,636 ms` | `3,222 ms` | `7,115 ms` | `6.5 tok/s` | `1.00` |

**Zen 2 (15W AVX2) vs Zen 4 (AVX-512) takeaway:**
- On Ryzen 9 7950X (AVX-512), Trie speculation yields a **`1.89x`** speedup (`19.6 -> 37.1 tok/s`) because SIMD compute headroom is abundant.
- On the 15W Ryzen 7 PRO 4750U (Zen 2 AVX2), `B=1` is already close to the AVX2 compute ceiling, so Trie speculation delivers **`+12–13%`** net throughput (`8.6 -> 9.6–9.7 tok/s`, lowering total latency from `4.77 s` to `4.47 s` at `d=3`). On both Zen 2 and Vega 6, **`w4_lm8_g32` is `1.5x–2.4x` faster** than `e8_mlp_w3_gdn`.

---

## 5. Level 2 Concurrency + Prefix KV Zero-Copy

**Setup:** `v10-codi-es-w4lm8g32.bacodi` with `11,747`-token shared prefix, verified **`96/96` tokens 100.00% bit-exact** vs serial `B=1`, `0` PTX spills on `sm_75/80/86/89`, tested up to **`max_slots = 16`**.

| Metric | CUDA (RTX 3090) | CPU (Ryzen 9 7950X AVX-512 16T) |
|---|---:|---:|
| **Memory per slot (Zero-Copy)** | **`82.5 MB/slot`** *(down from `566.3 MB`, `-6.86x`)* | **`82.5 MB/slot`** *(down from `299.7 MB`, `-3.63x`)* |
| **Total state for 16 slots** | **`1.60 GB`** | **`1.47 GB`** |
| **`reset_slot(restore_prefix=1)`** | **`0.224 ms`** *(GDN copy only)* | **`3.37 ms`** |
| **Decode `B=1`** | **`170.0 tok/s`** (`5.88 ms/step`, `+14.2%` from L2) | **`20.0 tok/s`** (`49.97 ms/step`) |
| **Decode `B=4` parallel** | **`250.7 tok/s`** (`15.95 ms/step`, `1.47x`) | **`49.4 tok/s`** (`80.96 ms/step`, `2.47x`) |
| **Decode `B=8` parallel** | **`272.6 tok/s`** (`29.34 ms/step`, `1.60x`) | **`69.8 tok/s`** (`114.56 ms/step`, **`3.49x`**) |

> **Live HTTP end-to-end test on RTX 3090 (`codi-server --max-slots 4`):** a simultaneous burst of **4 full requests completed in `695 ms` total**; single remote CLI query measured `TTFT = 53.6 ms`, `Total = 313.5 ms` (`161.6 tok/s`).

---

## Reproducing Benchmarks

```bash
# Run full compiled -O3 matrix (CUDA, CPU, Vulkan)
make bench CPU_THREADS=16 CUDA_DEV=0

# Evaluate Tool Tree + CODIRT01 routing and per-branch accuracy
python3 tools/eval_tooltree_detailed.py \
  --model ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpacks-dir ./runs/toolpacks \
  --router ./runs/routers/root.codirouter \
  --data ./val_multibranch.jsonl
```
