# codi-engine

Runtime de inferencia local ultra-rápido, autocontenido y multi-backend (sin vLLM, sin PyTorch en release y sin llama.cpp) diseñado para modelos híbridos **Qwen3.5** (`Gated DeltaNet + Full Attention`) con soporte nativo para **CODI (`K` pasos latentes continuos)**, **rotaciones Hadamard offline/online**, **cuantización `W4` / retículo vectorial `E8` 2-bit**, **vocabulario podado por idioma (`embed_tokens` + `lm_head` en `INT8`)** y **snapshot híbrido del prefijo**.

---

## Características principales

- **Arquitectura Dual (`development` vs `release`):**
  - **Modo `development` (`python/codi_dev/`):** oráculo modular y legible (`float_ref` y `bit_exact`) para iterar sobre matemática, cuantización, rotaciones Hadamard y exportador `.bacodi`.
  - **Modo `release` (C++20 `-O3` + `tools/release.py`):** pipeline 100 % automático que compila los backends nativos, audita `ptxas -v` (**`0 spills`**, `regs <= 128`), verifica paridad numérica contra `development` (`cos >= 0.9999`, `KL < 1e-4`), determinismo bit-a-bit (`20/20` SHA-256) y puertas de rendimiento.
- **Tres backends compilados con la misma C ABI ([`include/codi/c_api.h`](include/codi/c_api.h)):**
  - **CUDA (`build/libcodi.so`):** 6 super-kernels PTX fusionados + **CUDA Graph Persistente** (`0` syncs CPU durante `CODI K=4 + lm_head + argmax`), prefill batcheado Tensor Core (`mma.sync` `m16n8k16` en Ampere/Ada/Blackwell y `2× m16n8k8` en Turing), verificación lossless de especulación por **Trie determinístico** (`codi_engine_verify_tokens`) y fatbin multi-arquitectura **`sm_75;80;86;89` + PTX `compute_89`** (Turing GTX 16xx/RTX 20xx, Ampere RTX 30xx, Ada RTX 40xx y forward-compat Blackwell RTX 50xx).
  - **Vulkan 1.2/1.3 (`build/libcodi_vulkan.so`):** compute shaders SPIR-V vendor-agnostic (AMD Vega/RDNA2/RDNA3/RDNA3.5/RDNA4, Intel Iris Xe/Arc, NVIDIA Vulkan) con auto-detección de **`Wave32`/`Wave64`** (`VK_EXT_subgroup_size_control`), **`VK_KHR_cooperative_matrix`** (WMMA `FP16`) y `1 VkCommandBuffer` pre-grabado por paso.
  - **CPU Multi-ISA (`build-cpu/libcodi_cpu*.so`):** zero-copy `mmap`, thread pool persistente configurable (`--threads`), prefill batcheado GEMM/GDN/QSA (`5,3×` más rápido), especulación **Trie lossless** (`1,8–1,9×` decode) y compilado para **AVX-512** (Zen 4/5), **AVX2 + F16C** (`x86-64-v3`, notebooks Zen 2 como Ryzen 7 PRO 4750U) y **escalar portable** — deja la iGPU 100 % libre para video.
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

## Exportar un modelo Hugging Face + LoRA a `.bacodi`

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

## Estructura del repositorio

```text
codi-engine/
├── Makefile                  # Build, release, tests y benchmarks unificados
├── CMakeLists.txt            # Build C++20 + CUDA multi-arch + Vulkan opcional
├── include/codi/
│   ├── format.hpp            # Structs POD canónicos del formato .bacodi (16 KB align)
│   ├── engine.hpp            # API C++20 codi::Engine
│   └── c_api.h               # C ABI común (CUDA, Vulkan y CPU)
├── src/
│   ├── bacodi_mmap.{hpp,cpp} # Cargador zero-copy mmap + SHA-256 sin dependencias
│   ├── engine_cuda.cpp       # Runtime CUDA + CUDA Graphs Persistentes + prefill batcheado
│   ├── engine_vulkan.{hpp,cpp} # Runtime Vulkan 1.2/1.3 (Wave32/64 + WMMA)
│   ├── engine_cpu.{hpp,cpp}  # Runtime CPU multi-ISA (AVX-512 / AVX2+F16C / Scalar)
│   └── codi_cli.cpp          # CLI standalone
├── kernels/
│   ├── cuda/                 # 6 super-kernels PTX + e8_codebook.cuh (0 spills)
│   └── vulkan/               # 20 compute shaders GLSL 4.50 -> SPIR-V
├── python/codi_dev/          # Modo development (oráculo de referencia + exportador .bacodi)
├── tools/
│   ├── release.py            # Pipeline automático de release + auditoría ptxas
│   ├── build_vulkan.py       # Compilador SPIR-V + libcodi_vulkan.so
│   ├── build_cpu.py          # Compilador multi-ISA (AVX-512 / AVX2 / Scalar)
│   ├── export_v10_es.py      # Exportador HF + LoRA -> .bacodi con progreso @@TP
│   ├── eval_live_v10.py      # Evaluación en vivo sobre casos reales
│   └── bench_matrix.py       # Matriz de benchmarks compilados (CUDA / CPU / Vulkan)
└── tests/                    # Paridad binaria C++20↔Python, Hadamard/CODI, Vulkan y CPU
```
