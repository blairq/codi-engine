# codi-engine

Runtime de inferencia local ultra-rápido, autocontenido y multi-backend (sin vLLM, sin PyTorch en release y sin llama.cpp) diseñado para modelos híbridos **Qwen3.5** (`Gated DeltaNet + Full Attention`) con soporte nativo para **CODI (`K` pasos latentes continuos)**, **rotaciones Hadamard offline/online**, **cuantización `W4` / retículo vectorial `E8` 2-bit**, **vocabulario podado por idioma (`embed_tokens` + `lm_head` en `INT8`)** y **snapshot híbrido del prefijo**.

---

## Características principales

- **Arquitectura Dual (`development` vs `release`):**
  - **Modo `development` (`python/codi_dev/`):** oráculo modular y legible (`float_ref` y `bit_exact`) para iterar sobre matemática, cuantización, rotaciones Hadamard y exportador `.bacodi`.
  - **Modo `release` (C++20 `-O3` + `tools/release.py`):** pipeline 100 % automático que compila los backends nativos, audita `ptxas -v` (**`0 spills`**, `regs <= 128`), verifica paridad numérica contra `development` (`cos >= 0.9999`, `KL < 1e-4`), determinismo bit-a-bit (`20/20` SHA-256) y puertas de rendimiento.
- **Cuatro backends compilados con la misma C ABI ([`include/codi/c_api.h`](include/codi/c_api.h)):**
  - **CUDA (`build/libcodi.so`):** 6 super-kernels PTX fusionados + **CUDA Graph Persistente** (`0` syncs CPU durante `CODI K=4 + lm_head + argmax`), prefill batcheado Tensor Core (`mma.sync` `m16n8k16` en Ampere/Ada/Blackwell y `2× m16n8k8` en Turing), **Continuous Batching Nivel 2 + Prefix KV Zero-Copy** (`82,5 MB/slot`, `16` slots en `1,60 GB`), verificación lossless de especulación por **Trie determinístico** y fatbin multi-arquitectura **`sm_75;80;86;89` + PTX `compute_89`**.
  - **Apple Silicon Metal (`build-metal/libcodi_metal.dylib`):** 25 kernels MSL 3.0+ con **Unified Memory Zero-Copy** (`newBufferWithBytesNoCopy:` sobre `.bacodi` alineado a 16 KB, `open = 31 ms`), `1 MTLCommandBuffer` por paso, `simdgroup_half8x8`, `W4`/`E8`/`W3`/`W8` y verificación Trie lossless.
  - **Vulkan 1.2/1.3 (`build/libcodi_vulkan.so`):** compute shaders SPIR-V vendor-agnostic (AMD Vega/RDNA2/RDNA3/RDNA3.5/RDNA4, Intel Iris Xe/Arc, NVIDIA Vulkan) con auto-detección de **`Wave32`/`Wave64`** (`VK_EXT_subgroup_size_control`), **`VK_KHR_cooperative_matrix`** (WMMA `FP16`) y `1 VkCommandBuffer` pre-grabado por paso.
  - **CPU Multi-ISA (`build-cpu/libcodi_cpu*.so`):** zero-copy `mmap`, thread pool persistente configurable (`--threads`), prefill batcheado GEMM/GDN/QSA (`5,3×` más rápido), **Continuous Batching Nivel 2 + Prefix KV Zero-Copy** (`69,8 tok/s` a `B=8`), especulación **Trie lossless** (`1,8–1,9×` decode) y compilado para **AVX-512** (Zen 4/5), **AVX2 + F16C** (`x86-64-v3`, notebooks Zen 2 como Ryzen 7 PRO 4750U) y **escalar portable** — deja la iGPU 100 % libre para video.
- **Formato binario unificado `.bacodi` ([`include/codi/format.hpp`](include/codi/format.hpp)):**
  - Alineado a **16 KB** (compatible con `mmap` zero-copy en Linux y `MTLDevice::newBufferWithBytesNoCopy` en Apple Silicon).
  - Soporta **`w4_lm8_g32`** (`~2,26 GB` totales con snapshot 11,7k tok — máxima fidelidad) y **`e8_mlp_w3_gdn`** (`~1,55 GB` totales — retículo vectorial `E8P` 2-bit para bajo ancho de banda y GPUs de 4 GB).
  - **`embed_tokens` y `lm_head` podados** al vocabulario activo del idioma (`32.768` tokens con 256 byte-fallback = cero UNK) en `W8_SYM_PC`, ahorrando `~1,19 GB` de disco y VRAM.
  - **Snapshot híbrido del prefijo:** `24× GDN` (`FP32`) + `8× KV INT8 H256`, restaurable en **`0,2 ms`**.

---

## Inicio rápido (`Makefile`)

```bash
make help        # Ver todos los targets y variables
make all         # Compila CUDA (75/80/86/89+PTX) + Vulkan + CPU (AVX-512/AVX2/Scalar)
make release     # Pipeline automático: compila + audita ptxas (0 spills) + paridad + bench 3090
make test        # Corre todas las suites de paridad (Fase 1 + CUDA + Vulkan + CPU)
make bench       # Matriz compilada -O3 (30 tool-calls + 5 chats español) en CUDA, CPU y Vulkan
make clean       # Limpia build/, build-vulkan/ y build-cpu/
```

Variables configurables:
```bash
make cuda CUDA_ARCH="75-real;80-real;86-real;89-real;89-virtual"
make bench CPU_THREADS=16 CUDA_DEV=0
```

---

## Entrenamiento genérico (`tools/train/`) — Tool Calling, Prosa y CODI

El repo incluye un pipeline **100 % agnóstico del dominio** (sin ningún system prompt ni herramientas hardcodeadas) para entrenar adaptadores LoRA en cualquier idioma, tanto en **SFT estándar** como en **CODI real (`K` pasos de estado interno latente continuo con BPTT)**, y exportar directamente a `.bacodi`:

```bash
# 1. Inspeccionar corpus JSONL (formato prompt/completion o OpenAI messages)
python3 tools/train/codi_train.py inspect --data /ruta/al/corpus --prefer-codi

# 2. Pipeline completo: inspect -> train (CODI K pasos) -> export (.bacodi w4 + e8)
python3 tools/train/codi_train.py all \
  --config tools/train/example_config.json \
  --data /ruta/al/corpus --output /ruta/salida --codi-steps 4 --bake-tools --fsdp
```

- **`--bake-tools` (activo por defecto):** elimina definiciones gigantes de `<tools>` del prompt para hornear las herramientas en los pesos del LoRA (baja el prefijo de `11.747` tokens a `0` / lo que pase el usuario, sin inyectar ningún system prompt propio).
- **Tool Tree jerárquico + `.toolpack` (`CODITP01`) enchufables en caliente** (ver diseño completo en [`docs/diseno-tool-tree-codi.md`](docs/diseno-tool-tree-codi.md)):
  ```bash
  # 1. Preparar modelo base congelado (sin <tools> ni system prompt)
  python3 tools/train/codi_train.py prepare-base --base Qwen/Qwen3.5-4B --output ./runs/base --profiles w4_lm8_g32

  # 2. Entrenar un .toolpack incremental (~5–10 min, ~7–11 MiB FP16 en base Hadamard Q_res)
  python3 tools/train/codi_train.py toolpack --base Qwen/Qwen3.5-4B --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
    --branch mi_rama --data ./corpus_rama.jsonl --output ./runs/toolpacks/mi_rama.toolpack --profile toolpack_std

  # 3. Calibrar router conjunto sobre z_{K-1} post-CODI (~10 s, sin re-entrenar LoRAs)
  python3 tools/train/codi_train.py router --base Qwen/Qwen3.5-4B --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
    --toolpacks ./runs/toolpacks --data ./val_multibranch.jsonl
  ```
  En inferencia (`codi-server` y `codi_cli.py --toolpack ... --show-route`), los `.toolpack`s se cargan/descargan en caliente vía `GET/POST/DELETE /v1/toolpacks`, el router decide sobre $z_{K-1}$ vía **softmax conjunto con clase prosa implícita** (**Prosa** `0` LoRA / `top-1` / `top-2` compuesto), y exporta métricas Prometheus (`codi_tooltree_routes_total`, `codi_tooltree_router_confidence`, `codi_tooltree_loaded_packs`, `codi_tooltree_multi_branch_total`).
- **Benchmarks reales de Tool Tree + `.toolpack` (`Qwen3.5-4B` base congelada `w4_lm8_g32`, `0` `<tools>` en prompt, RTX 3090):**

| Escenario | Packs activos | `Decode B=1` | `ms/tok` | `Routing` | `FnName \| route` | `Prosa OK` |
|---|---:|---:|---:|---:|---:|---:|
| Base congelada (prosa) | `0` | **`242,3 tok/s`** | `4,13 ms` | `20/20` (`100%`) | — | **`100%`** |
| Piloto 2 ramas (`toolpack_std`, `r=16`, `14,8 MiB`) | `1` | **`207,2 tok/s`** | `4,83 ms` | **`87/88` (`98,9%`)** | `87,1%` *(rama 1)* | **`100%`** |
| Full 8 ramas (`toolpack_rich`, `r=16`, `26,7 MiB`/rama, 109 tools) | `1` | **`201,7 tok/s`** | `4,96 ms` | `482/787` (`61,2%` OOD) | **`83,0%` (`96–100%` ramas limpias)** | **`96,7%`** |
| Composición multi-rama (`top-2`, `toolpack_rich`, `r=16`) | `2` | **`180,1 tok/s`** | `5,55 ms` | — | — | — |

- **Barrido real de `K` (pasos CODI) en `v10-codi-es-w4lm8g32.bacodi` (`30` tool calls + `10` charlas en RTX 3090):**

| `K` | `FnName` | `FnExact` | `Prosa OK` | `TTFT` *(935 tok)* | `Total` |
|---:|---:|---:|---:|---:|---:|
| `K = 0` | `28/30` (`93,3%`) | `24/30` (`80,0%`) | `10/10` | `1.757 ms` | `1.946 ms` |
| **`K = 1`** | **`29/30` (`96,7%`)** | **`25/30` (`83,3%`)** | `0/10`\* | `1.774 ms` | `1.955 ms` |
| `K = 2` | `29/30` (`96,7%`) | `25/30` (`83,3%`) | `0/10`\* | `1.783 ms` | `1.965 ms` |
| `K = 4` | `29/30` (`96,7%`) | `25/30` (`83,3%`) | `0/10`\* | `1.796 ms` | `1.978 ms` |

*\*En `v10-codi-es`, las charlas tenían `0/4082` trazas `<think>` y el Alumno solo corría `K` pasos cuando había `<think>`. Ya corregido en `tools/train/trainer_codi.py` para futuras corridas.*

---

## Exportar manualmente un modelo Hugging Face + LoRA a `.bacodi`

```bash
# Perfil w4_lm8_g32 (~2,26 GB, máxima precisión: FnExact 96,7% / 98,15%)
python tools/export_v10_es.py \
  --base Qwen/Qwen3.5-4B \
  --lora /ruta/al/adaptador \
  --corpus /ruta/al/corpus/validar_codi.jsonl \
  --out modelo-w4lm8g32.bacodi \
  --perfil w4_lm8_g32 \
  --vocab-max 32768 --n-calib 12 --device cuda:0

# Perfil e8_mlp_w3_gdn (~1,55 GB, ultra-compacto con retículo E8 2-bit)
python tools/export_v10_es.py \
  --base Qwen/Qwen3.5-4B \
  --lora /ruta/al/adaptador \
  --corpus /ruta/al/corpus/validar_codi.jsonl \
  --out modelo-e8mlp.bacodi \
  --perfil e8_mlp_w3_gdn \
  --vocab-max 32768 --n-calib 12 --device cuda:0
```

---

## Benchmarks reales (`Qwen3.5-4B` `v10-codi-es`, CODI `K=4`, prefijo cacheado `11.747` tok)

Medidos sobre binarios **release `-O3`** con warmup previo (`30` tool-callings reales + `5` chats español):

| Backend | Hardware | Modelo | Sufijo | Trie | `Open` | `TTFT` | `Total Tool` | `Decode` | `FnExact` |
|---|---|---|---:|:---:|---:|---:|---:|---:|---:|
| **CUDA PTX** | RTX 3090 (`sm_86`) | `w4_lm8_g32` (`2,26 GB`) | `935 tok` | OFF | `642 ms` | `1.828 ms` | `2.009 ms` | **`158,9 tok/s`** | **`29/30`** |
| **CUDA PTX** | RTX 3090 (`sm_86`) | `w4_lm8_g32` (`2,26 GB`) | `24 tok` | ON | `591 ms` | **`65,9 ms`** | **`205 ms`** | **`181,4 tok/s`** (pico `238,8`) | `29/30` |
| **CUDA PTX** | RTX 3090 (`sm_86`) | `e8_mlp_w3_gdn` (`1,55 GB`) | `24 tok` | OFF | `453 ms` | `109,5 ms` | `264,1 ms` | `152,6 tok/s` | `22/30` |
| **CPU AVX-512** | Ryzen 9 7950X (16T) | `w4_lm8_g32` (`2,26 GB`) | `24 tok` | ON | **`117 ms`** | **`487 ms`** | **`1.275 ms`** | **`37,1 tok/s`** (`1,89×`) | `29/30` |
| **CPU AVX-512** | Ryzen 9 7950X (16T) | `e8_mlp_w3_gdn` (`1,55 GB`) | `24 tok` | ON | **`119 ms`** | **`416 ms`** | **`1.055 ms`** | **`45,9 tok/s`** (`1,79×`) | `22/30` |
| **Metal 3.0** | **MacBook Pro — Apple M1 Pro (32 GB)** | **`w4_lm8_g32` (`2,26 GB`)** | **`24 tok`** | **ON (`d=6`)** | **`31 ms`** | **`298 ms`** | **`800 ms`** | **`51,3 tok/s`** (pico `63,9`, `acc=2,66`) | `29/30` |
| **CPU AVX2** | ThinkPad X13 — Ryzen 7 PRO 4750U (8T) | `w4_lm8_g32` (`2,26 GB`) | `24 tok` | ON (`d=3`) | `282 ms` | `1.966 ms` | **`4.473 ms`** | **`9,6 tok/s`** (pico `10,2`, `acc=2,23`) | — |
| **Vulkan 1.3** | ThinkPad X13 — Vega 6 (6 CUs, Wave64) | `w4_lm8_g32` (`2,26 GB`) | `24 tok` | OFF | `806 ms` | `2.168 ms` | `4.644 ms` | **`9,5 tok/s`** | — |
| **Vulkan 1.3** | ThinkPad X13 — Vega 6 (6 CUs, Wave64) | `e8_mlp_w3_gdn` (`1,55 GB`) | `24 tok` | OFF | `854 ms` | `3.222 ms` | `7.115 ms` | `6,5 tok/s` | — |
| **Vulkan 1.3** | RADV Raphael (2 CUs, Wave32) | `w4_lm8_g32` (`2,26 GB`) | `24 tok` | OFF | `1.028 ms` | `3.949 ms` | `9.119 ms` | `5,2 tok/s` | — |

### Detalle en notebook gama baja (`ThinkPad X13 Gen 1` — Ryzen 7 PRO 4750U 15W + Radeon RX Vega 6 Wave64)

Suite remota de 10 casos reales (`8` tool calling + `2` prosa español, prefijo cacheado `11.747` tok, ejecutada con [`tools/bench_remote_4750u.py`](tools/bench_remote_4750u.py)):

| Celda | Backend | Modelo | `Open` | `Prefill` | `TTFT` | `Total` | `Decode` | `Acc` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `cpu_w4_off` | CPU AVX2+F16C (8T) | `w4_lm8_g32` | `295 ms` | `1.579 ms` | `2.017 ms` | `4.766 ms` | `8,6 tok/s` | `1,00` |
| **`cpu_w4_trie (d=3)`** | **CPU AVX2+F16C (8T) + Trie** | **`w4_lm8_g32`** | **`282 ms`** | **`1.528 ms`** | **`1.966 ms`** | **`4.473 ms`** | **`9,6 tok/s`** (`tool 9,6 / prosa 9,8`) | **`2,23`** |
| `cpu_w4_trie (d=6)` | CPU AVX2+F16C (8T) + Trie | `w4_lm8_g32` | `286 ms` | `1.557 ms` | `1.999 ms` | `4.549 ms` | `9,7 tok/s` | `2,66` |
| `cpu_e8_off` | CPU AVX2+F16C (8T) | `e8_mlp_w3_gdn` | `288 ms` | `3.234 ms` | `4.424 ms` | `12.258 ms` | `3,2 tok/s` | `1,00` |
| `cpu_e8_trie (d=6)` | CPU AVX2+F16C (8T) + Trie | `e8_mlp_w3_gdn` | `289 ms` | `3.320 ms` | `4.533 ms` | `11.136 ms` | `4,0 tok/s` | `2,74` |
| **`vk_w4_vega`** | **Vulkan `RADV RENOIR` (`wave=64`)** | **`w4_lm8_g32`** | `806 ms` | `1.774 ms` | `2.168 ms` | `4.644 ms` | **`9,5 tok/s`** | `1,00` |
| `vk_e8_vega` | Vulkan `RADV RENOIR` (`wave=64`) | `e8_mlp_w3_gdn` | `854 ms` | `2.636 ms` | `3.222 ms` | `7.115 ms` | `6,5 tok/s` | `1,00` |

> **Nota Zen 2 (15W) vs Zen 4 (AVX-512):** En Ryzen 9 7950X (AVX-512), el Trie acelera el decode **`1,89×`** (`19,6 → 37,1 tok/s`) porque sobra cómputo SIMD. En la 4750U (Zen 2 AVX2 a 15W), la CPU ya está cerca de su techo de cómputo AVX2 con `B=1`, por lo que el Trie aporta **`+12–13%`** neto (`8,6 → 9,6–9,7 tok/s`, bajando el total de `4,77 s` a `4,47 s` con `d=3`). Además, en Zen 2/Vega, **`w4_lm8_g32` es `1,5×–2,4×` más rápido** que `e8_mlp_w3_gdn`.

*Contexto corto en RTX 3090 (`w4_lm8_g32`): **`257–261 tok/s`**, **`CODI K=4 + lm_head + argmax = 15,1 ms`**.*

---

## Concurrencia Nivel 2 — Multi-Slot Continuous Batching + Prefix KV Zero-Copy

Los `11.747` tokens del system prompt se mantienen en **un único buffer KV INT8 read-only compartido** entre todos los slots. Cada slot solo aloja sus `24×` estados GDN + su sufijo KV privado (`2.048` tokens = **`82,5 MB/slot`**), compartiendo 100 % los pesos del modelo (`2,26 GB`) y leyéndolos una sola vez por paso de batch.

Medido sobre `v10-codi-es-w4lm8g32.bacodi` (`11.747` tok de prefijo, paridad **`96/96` tokens 100,00 % bit-exacta** vs `B=1` en serie, `0 spills` en `sm_75/80/86/89`, probado hasta **`max_slots = 16`**):

| Métrica | CUDA (RTX 3090) | CPU (Ryzen 9 7950X AVX-512 16T) |
|---|---:|---:|
| **Memoria por slot (Zero-Copy)** | **`82,5 MB/slot`** *(antes `566,3 MB`, `-6,86×`)* | **`82,5 MB/slot`** *(antes `299,7 MB`, `-3,63×`)* |
| **Estado total 16 slots** | **`1,60 GB`** | **`1,47 GB`** |
| **`reset_slot(restore_prefix=1)`** | **`0,224 ms`** *(solo copia GDN)* | **`3,37 ms`** |
| **Decode `B=1`** | **`170,0 tok/s`** (`5,88 ms/paso`, `+14,2%` por L2) | **`20,0 tok/s`** (`49,97 ms/paso`) |
| **Decode `B=4` paralelo** | **`250,7 tok/s`** (`15,95 ms/paso`, `1,47×`) | **`49,4 tok/s`** (`80,96 ms/paso`, `2,47×`) |
| **Decode `B=8` paralelo** | **`272,6 tok/s`** (`29,34 ms/paso`, `1,60×`) | **`69,8 tok/s`** (`114,56 ms/paso`, **`3,49×`**) |

*Prueba end-to-end HTTP real en RTX 3090 (`codi-server --max-slots 4`): **ráfaga simultánea de 4 alertas completas en `695 ms` totales**; CLI remoto con `TTFT = 53,6 ms`, `Total = 313,5 ms` (`161,6 tok/s`).*

---

## Servidor HTTP, Métricas Prometheus, Consola Web y CLI (`examples/`)

Toda la inferencia está empaquetada como librería reutilizable ([`python/codi_runtime/`](python/codi_runtime/__init__.py)) con scheduler Continuous Batching, callbacks zero-overhead de telemetría interna (`add_telemetry_callback`) y métricas Prometheus estilo vLLM:

```bash
# 1. Levantar servidor HTTP (OpenAI /v1/chat/completions + Web UI en / + Prometheus en /metrics)
python3 examples/codi_server/server.py \
  --model /ruta/a/v10-codi-es-w4lm8g32.bacodi \
  --tokenizer /ruta/al/adaptador \
  --backend auto --max-slots 8 --port 8080 --api-key codi-dev-key

# 2. Abrir consola web demo (chat, tarjetas de tool_call, ráfagas x4/x8 e Inspector Hidden States)
#    http://127.0.0.1:8080/
#    Métricas Prometheus: http://127.0.0.1:8080/metrics

# 3. CLI rápido (modo remoto contra codi-server o modo local directo)
python3 examples/codi_cli.py --url http://127.0.0.1:8080 --api-key codi-dev-key --stats "Apagá las luces del estudio 2"
python3 examples/codi_cli.py --model /ruta/a/v10-codi-es-w4lm8g32.bacodi --stats "Apagá las luces del estudio 2"
```

**Métricas Prometheus expuestas (`/metrics`):**
- Tráfico y latencias: `codi_num_requests_running`, `codi_num_requests_waiting`, `codi_requests_total`, `codi_batch_size_current`, `codi_state_slots_used/max`, `codi_tokens_per_second_current`, `codi_time_to_first_token_seconds`, `codi_inter_token_latency_seconds`, `codi_e2e_request_latency_seconds`.
- Salud interna y hidden states (activable por callback o `"include_telemetry": true`): `codi_hidden_l2_norm{stage}`, `codi_hidden_max_abs{stage}`, `codi_latent_cosine_similarity{codi_step="1|2|3"}`, `codi_logit_margin`, `codi_logit_entropy`, `codi_numerical_anomalies_total{kind}`.

---

## Estructura del repositorio

```text
codi-engine/
├── Makefile                    # Build, release, tests y benchmarks unificados
├── CMakeLists.txt              # Build C++20 + CUDA multi-arch + Vulkan opcional
├── include/codi/
│   ├── format.hpp              # Structs POD canónicos del formato .bacodi (16 KB align)
│   ├── engine.hpp              # API C++20 codi::Engine
│   └── c_api.h                 # C ABI común + Concurrencia Nivel 2 (CUDA, Metal, Vulkan, CPU)
├── src/
│   ├── bacodi_mmap.{hpp,cpp}   # Cargador zero-copy mmap + SHA-256 sin dependencias
│   ├── engine_cuda.cpp         # Runtime CUDA + CUDA Graphs + Nivel 2 + Prefix KV Zero-Copy
│   ├── engine_metal.{hpp,mm}   # Runtime Apple Silicon Metal 3.0+ (Zero-Copy 16 KB)
│   ├── engine_vulkan.{hpp,cpp} # Runtime Vulkan 1.2/1.3 (Wave32/64 + WMMA)
│   ├── engine_cpu.{hpp,cpp}    # Runtime CPU multi-ISA + Nivel 2 + Prefix KV Zero-Copy
│   └── codi_cli.cpp            # CLI C++ standalone
├── kernels/
│   ├── cuda/                   # 6 super-kernels PTX multi-slot + e8_codebook.cuh (0 spills)
│   ├── metal/                  # 25 kernels MSL 3.0+ (Apple7/M1 <= 32 KB threadgroup)
│   └── vulkan/                 # 20 compute shaders GLSL 4.50 -> SPIR-V
├── python/
│   ├── codi_runtime/           # Librería pública: CodiRuntime, ContinuousBatchScheduler, PrometheusMetrics
│   └── codi_dev/               # Modo development (oráculo de referencia + exportador .bacodi + Trie)
├── examples/
│   ├── codi_server/            # Servidor HTTP OpenAI + API key + /metrics + Web UI demo (static/index.html)
│   └── codi_cli.py             # CLI remoto/local + REPL interactivo
├── tools/
│   ├── train/                  # Pipeline genérico agnóstico: codi_train.py (inspect|train|export|mtp|all) + example_config.json
│   ├── release.py              # Pipeline automático de release + auditoría ptxas
│   ├── build_metal.py          # Compilador Metal (.metallib + libcodi_metal.dylib)
│   ├── build_vulkan.py         # Compilador SPIR-V + libcodi_vulkan.so
│   ├── build_cpu.py            # Compilador multi-ISA (AVX-512 / AVX2 / Scalar)
│   ├── export_v10_es.py        # Exportador HF + LoRA -> .bacodi con progreso @@TP
│   ├── eval_live_v10.py        # Evaluación en vivo sobre casos reales
│   ├── bench_matrix.py         # Matriz de benchmarks compilados (CUDA / CPU / Vulkan)
│   └── bench_remote_4750u.py   # Benchmark autónomo para notebooks remotas
└── tests/                      # Paridad binaria, Nivel 2 Zero-Copy, Metal, Vulkan, CPU, Server/CLI
```
