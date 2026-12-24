> [!WARNING]
> **Work in Progress — Proyecto en desarrollo activo.**  
> Las APIs, los formatos binarios (`.bacodi` / `.toolpack` / `.codirouter`) y las métricas del Tool Tree están en iteración activa y pueden cambiar sin previo aviso.

<div align="center">

# `codi-engine` — Documentación Completa

**Motor de inferencia local C++20 multi-backend para modelos híbridos `Qwen3.5` (`24x Gated DeltaNet + 8x Full Attention`)**  
con razonamiento latente continuo **CODI (`K` pasos)**, **Tool Tree jerárquico hot-plug (`.toolpack` + `.codirouter`)**,  
rotaciones **Hadamard `Q_res`**, cuantización **`W4` / `E8P 2-bit`** y **Concurrencia Nivel 2 Zero-Copy**.

[![Status: WIP](https://img.shields.io/badge/Status-Work%20in%20Progress-F59E0B?style=flat-square)](#)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20(%2DO3)-00599C?style=flat-square&logo=cplusplus&logoColor=white)](#stack-multi-backend--pipeline-de-entrenamiento-genérico-toolstrain)
[![CUDA PTX](https://img.shields.io/badge/CUDA-sm__75..89%20%2B%20PTX-76B900?style=flat-square&logo=nvidia&logoColor=white)](#stack-multi-backend--pipeline-de-entrenamiento-genérico-toolstrain)
[![Metal 3.0](https://img.shields.io/badge/Apple%20Silicon-Metal%203.0%20Zero--Copy-000000?style=flat-square&logo=apple&logoColor=white)](#stack-multi-backend--pipeline-de-entrenamiento-genérico-toolstrain)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.2%2F1.3%20Wave32%2F64%20%2B%20WMMA-AC162C?style=flat-square&logo=vulkan&logoColor=white)](#stack-multi-backend--pipeline-de-entrenamiento-genérico-toolstrain)
[![CPU Multi-ISA](https://img.shields.io/badge/CPU-AVX--512%20%7C%20AVX2%20%7C%20Scalar-F59E0B?style=flat-square)](#stack-multi-backend--pipeline-de-entrenamiento-genérico-toolstrain)
[![CODI](https://img.shields.io/badge/CODI-K%20Pasos%20Latentes-06B6D4?style=flat-square)](#loop-de-estados-internos-codi-k-pasos-latentes-continuos)
[![Tool Tree](https://img.shields.io/badge/Tool%20Tree-Hot--Plug%201..4%20Niveles-8B5CF6?style=flat-square)](#árbol-de-herramientas-jerárquico-tool-tree-y-router-mlproutertree)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blairq/codi-engine/blob/master/examples/codi_studio/colab.ipynb)

**[README Raíz](../../README.md)** · **[Full English Docs](../en/README.md)** · **[Detector Epistémico y Conocimiento](detector-epistemico-y-conocimiento.md)** · **[Paper Epistémico (PDF)](paper-detector-epistemico-sueno-codi.pdf)** · **[Historia Matemática (PDF)](historia-matematica-codi.pdf)** · **[Guía codi-studio (ES)](tools/studio.md)** · **[Guía de Entrenamiento (ES)](tools/train.md)** · **[Hoja de Ruta (ES)](roadmap-upgrades.md)**

*Sin vLLM · Sin PyTorch en release · Sin llama.cpp · `0` spills en PTX · `0` `<tools>` en prompt · `0 %` catastrophic forgetting*

</div>

---

> [!TIP]
> ### ¿No tenés GPU ni PC potente? Entrená y publicá tu propio modelo CODI en Google Colab (`codi-studio`)
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blairq/codi-engine/blob/master/examples/codi_studio/colab.ipynb)
>
> **Usá todo el asistente visual de 7 pasos directo desde el navegador, sin instalar nada ni necesitar GPU/CPU local:**
> - **Entrená en la nube vía Google Colab** (T4 / L4 / A100 / Blackwell) con Teacher LLM integrado (`Gemma 3 27B`, `Qwen2.5-72B-AWQ`, `Qwen4-35B`) o tu propia API.
> - **Guardá tus datos en tu propio Google Drive:** cada proyecto vive aislado en su propia carpeta (`projects/<slug>/`), comparte el `.bacodi` base sin duplicar gigabytes, muestra el espacio ocupado y **reentrena solo las ramas que modificaste** (fingerprints SHA-256 incrementales).
> - **Creá y publicá tu propio repositorio en Hugging Face Hub en 1 click:** genera automáticamente la Model Card (`README.md`), `codi-manifest.json` y etiquetas Git por rama (`tp/<rama>-v1`), subiendo directo a velocidad de datacenter.
> - **Multilingüe y guiado de punta a punta:** diseñador IA de Tool Trees, generación de corpus multilingüe (`es_ar`, `es`, `en_us`, `en_gb`, `pt_br`), auditoría CDNV incremental con auto-fix IA, evaluación hold-out con diagnóstico experto y servidor web Hot-Plug para probar tus capas en vivo.
> - **100 % paridad por CLI:** todo lo que orquesta `codi-studio` también está disponible sin interfaz en `tools/train/codi_train.py` (`hardware`, `design-tree`, `import-csv`, `cdnv --only-branches`, `tree-status`, `train-tree`, `diagnose-eval`, `publish-hf`).

---

| Métrica clave (`Qwen3.5-4B` `w4_lm8_g32`) | Valor medido | Contexto |
|---|---:|---|
| **Decode prosa (base congelada, `0` LoRA)** | **`242,3 tok/s`** | RTX 3090 (`4,13 ms/tok`, `0,00 ms` overhead) |
| **Decode Tool Tree (`top-1` / `top-2`)** | **`201,7` / `180,1 tok/s`** | RTX 3090 (`toolpack_rich`, `r=16`, 109 tools) |
| **Throughput batch paralelo (`B=8`)** | **`272,6 tok/s`** CUDA · **`69,8 tok/s`** CPU | Concurrencia Nivel 2 + Prefix KV Zero-Copy |
| **Memoria por slot concurrente** | **`82,5 MB/slot`** (`16 slots = 1,60 GB`) | `-6,86x` VRAM en CUDA · `reset = 0,224 ms` |
| **Apple Silicon (`M1 Pro`, Metal 3.0)** | **`51,3 tok/s`** (`open = 31 ms`) | Zero-Copy `16 KB` + Trie lossless (`d=6`) |
| **Routing Tool Tree (`z_{K-1}` post-CODI)** | **`98,9 %`** (2 ramas) · **`85,3 %`** (8 ramas MLP) | `CODIRT01` read-only (`< 0,02 ms`) + Hot-Plug |

---

## Tabla de contenidos

1. [Visión general y arquitectura dual](#visión-general-y-arquitectura-dual)
2. [Loop de estados internos CODI (`K` pasos latentes continuos)](#loop-de-estados-internos-codi-k-pasos-latentes-continuos)
3. [Árbol de herramientas jerárquico (`Tool Tree`) y Router (`MlpRouterTree`)](#árbol-de-herramientas-jerárquico-tool-tree-y-router-mlproutertree)
4. [Anatomía binaria: `.bacodi`, `.toolpack` (`CODITP01`) y `.codirouter` (`CODIRT01`)](#anatomía-binaria-bacodi-toolpack-coditp01-y-codirouter-codirt01)
5. [Concurrencia Nivel 2 + Prefix KV Zero-Copy](#concurrencia-nivel-2--prefix-kv-zero-copy)
6. [Stack Multi-Backend & Pipeline de Entrenamiento Genérico (`tools/train/`)](#stack-multi-backend--pipeline-de-entrenamiento-genérico-toolstrain)
7. [Benchmarks reales](#benchmarks-reales)
8. [Inicio rápido (`Makefile`, Servidor HTTP, Web UI Hot-Plug, Prometheus y CLI)](#inicio-rápido-makefile-servidor-http-web-ui-hot-plug-prometheus-y-cli)
9. [Estructura del repositorio](#estructura-del-repositorio)

---

## Visión general y arquitectura dual

`codi-engine` es un runtime autocontenido escrito en **C++20 (`-O3`)** y kernels nativos (**CUDA PTX**, **Metal 3.0**, **Vulkan SPIR-V** y **CPU AVX-512/AVX2/Scalar**) diseñado específicamente para modelos híbridos **`Qwen3.5`** (`24x Gated DeltaNet` de memoria constante + `8x Full Attention` con KV cache `INT8` rotada `H256`).

En lugar de inyectar miles de tokens de `<tools>` en el prompt o re-entrenar un LoRA monolítico cada vez que cambia el catálogo de funciones, `codi-engine` separa el **modelo base congelado** (`.bacodi`) de **ramas modulares enchufables en caliente** (`.toolpack`), coordinadas por un **router jerárquico sobre el estado interno post-CODI $z_{K-1}$** (`.codirouter`). Consultá la [guía de entrenamiento del Tool Tree](tools/train.md), la [especificación de arquitectura](../en/architecture.md) y la guía de [publicación en Hugging Face Hub](../en/huggingface-hub.md).

![Arquitectura general y bucle latente continuo CODI de codi-engine](../images/codi-architecture.svg)

### Arquitectura Dual (`development` vs `release`)

- **Modo `development` ([`python/codi_dev/`](../../python/codi_dev/)):** oráculo modular de referencia (`float_ref` y `bit_exact`) para iterar sobre matemática de `Gated DeltaNet`, cuantización `W4` / retículo vectorial `E8P 2-bit`, rotaciones Hadamard en `FP64`, generación de Trie determinístico y exportación `.bacodi`.
- **Modo `release` (C++20 `-O3` + [`tools/release.py`](../../tools/release.py)):** pipeline 100 % automatizado que compila los backends nativos bajo la misma C ABI ([`include/codi/c_api.h`](../../include/codi/c_api.h)), audita `ptxas -v` (**`0 spills`**, `regs <= 128`), valida paridad numérica contra `development` (`cos >= 0.9999`, `KL < 1e-4`), verifica determinismo bit-a-bit (`20/20` SHA-256) y ejecuta puertas de rendimiento.

---

## Loop de estados internos CODI (`K` pasos latentes continuos)

En el razonamiento tradicional (*Chain-of-Thought* explícito), el modelo debe emitir cientos de tokens discretos `<think>...</think>` pasando por `lm_head` en cada paso. En **`codi-engine`**, el bloque **CODI** ejecuta **`K` pasos de reflexión latente continua** directamente en el flujo residual rotado $Q_{\text{res}}^T \in \mathbb{R}^{D}$ (`D = 2560`), **sin invocar `lm_head` ni materializar tokens discretos**:

1. **`prefill_slot()`** procesa el turno del usuario sobre el **modelo base congelado (`0` LoRA)** y deja $z_0 = h_{\text{pre}} \in \mathbb{R}^{2560}$ en el flujo residual.
2. **`step_codi_batch(K)`** itera `k = 0 .. K-1`: aplica el puente `codi_kronecker_bridge` (`RMSNorm(z_k)` en base `H20 x H128`) y atraviesa las **32 capas híbridas (`24x GDN + 8x QSA`)** actualizando el estado `GDN + KV` del slot *in-place*. En CUDA, todo el bucle `CODI K=4 + lm_head + argmax` corre dentro de un **CUDA Graph persistente con `0` sincronizaciones de CPU** (`15,1 ms` en RTX 3090).
3. **`route_slot(z_{K-1})`** inspecciona el estado latente ya reflexionado $z_{K-1}$ de forma **estrictamente read-only** (`< 0,02 ms`) antes de generar el primer token.
4. **Bifurcación sin fricción:**
   - **Prosa (`0` packs):** aplica `lm_head(z_{K-1})` directamente (`commit_steps = 0`, `0` capas extra, `0,00 ms` de overhead, salida bit-idéntica al modelo base).
   - **Tool Call (`1` o `2` packs):** enlaza los `.toolpack`s elegidos y ejecuta **`commit_steps = 1`** (`Base + sum g_m * LoRA_m` leyendo el estado `GDN + KV` acumulado en los `K` pasos), seguido de `lm_head(z_K)` y decode acelerado por **especulación Trie lossless**.

```mermaid
flowchart TD
    IN["Prompt de usuario (0 tools, 0 system prompt por defecto)"]
    PRE["1. Prefill Base congelado (0 LoRA, embed INT8 en Q_res^T)"]
    Z0["Estado inicial z_0 = h_pre en R^2560"]

    subgraph CODI_LOOP["2. Bucle Latente Continuo CODI (k = 0 .. K-1 · 0 lm_head · 0 tokens discretos)"]
        direction LR
        NORM["CODI Bridge: RMSNorm(z_k) + Kronecker H20 x H128"]
        LAYERS["32 Capas Hibridas (24x GDN + 8x QSA, Base congelado)"]
        ZK["Nuevo estado z_{k+1} + actualizacion KV/GDN in-place"]
        NORM --> LAYERS --> ZK
        ZK -. "k + 1 < K (sin sync CPU)" .-> NORM
    end

    RTR{"3. Router Read-Only sobre z_{K-1} (< 0,02 ms)"}

    PROSA["Ruta PROSA: 0 LoRA activos (commit_steps = 0)"]
    LM_P["lm_head(z_{K-1}) + argmax"]
    DEC_P["Decode Base congelado (242,3 tok/s · 0% forgetting)"]

    TOOL["Ruta TOOL: 1 o 2 .toolpacks (top-1 o top-2 compuesto)"]
    COMMIT["commit_steps = 1: RMSNorm(z_{K-1}) -> 32 Capas (Base + sum g_m*LoRA_m)"]
    LM_T["lm_head(z_K) + argmax"]
    DEC_T["Decode Base + LoRA(s) + Especulacion Trie Lossless (verify_tokens)"]

    IN --> PRE --> Z0 --> NORM
    ZK -- "k = K - 1" --> RTR
    RTR -- "Prosa gana o max_score < tau_prose" --> PROSA --> LM_P --> DEC_P
    RTR -- "Rama unica o compuesta seleccionada" --> TOOL --> COMMIT --> LM_T --> DEC_T
```

### Invariancia exacta Hadamard (`Q_res`) para LoRA

El modelo `.bacodi` absorbe las `RMSNorm` del residual y aplica la rotación ortogonal global $Q_{\text{res}} = \mathrm{diag}(s)(H_{20} \otimes H_{128})$ más rotaciones online por bloques (`H512` MLP down, `H256` Attn `o_proj`, `H128` GDN `out_proj`). Para evitar cualquier rotación en tiempo de inferencia, cada `.toolpack` **pre-rota sus matrices LoRA en `FP64`** durante la exportación con balanceo de norma $c = \sqrt{\|B_{\text{rot}}\|_F / \|A_{\text{rot}}\|_F}$ antes de cuantizar a `FP16`:

- **Proyecciones de entrada desde el residual** (`in_proj_qkv`, `in_proj_z`, `q/k/v_proj`, `gate/up_proj`, `in_proj_b/a`):  
  $A_{\text{rot}} = (A\,\mathrm{diag}(g))\,Q_{\text{res}}, \quad B_{\text{rot}} = \frac{\alpha}{r} B$
- **Proyecciones de salida hacia el residual** (`gdn.out_proj`, `attn.o_proj`, `mlp.down_proj`):  
  $A_{\text{rot}} = A\,\mathrm{diag}(H_{\text{blk}}), \quad B_{\text{rot}} = \frac{\alpha}{r} Q_{\text{res}}^T B$

En runtime solo se calcula `y += g_m * (B_rot @ (A_rot @ x_rot))` directamente en espacio Hadamard, **sin des-rotar ni re-rotar activaciones**.

---

## Árbol de herramientas jerárquico (`Tool Tree`) y Router (`MlpRouterTree`)

El catálogo de herramientas se organiza como un **árbol de 1 a 4 niveles** (`parent_branch`), donde cada rama u hoja es un archivo `.toolpack` independiente (~`4,5–26,7 MiB`) y cada nodo padre puede opcionalmente cargar un router MLP liviano **`.codirouter` (`CODIRT01`, ~`2,5 MiB`)** (especificación completa en [`docs/diseno-tool-tree-codi.md`](../diseno-tool-tree-codi.md)).

- **Evaluación unificada sobre $z_{K-1}$:** `MlpRouterTree` normaliza $x_{\text{unit}} = \mathrm{RMSNorm}(z_{K-1})$ una sola vez y ejecuta una red de 2 capas `SiLU(W1 @ x_unit + b1) -> W2` con **softmax conjunto incluyendo la clase explícita `prose`**.
- **Hot-Plug con máscara automática en vivo:** antes del softmax, el router filtra las clases para evaluar **únicamente los nodos que tienen al menos un `.toolpack` descendiente cargado**. Activar o desactivar una rama en caliente (`POST /v1/toolpacks/load`, `DELETE /v1/toolpacks/{id}` o checkbox en la Web UI) ajusta la máscara al instante sin re-entrenar ningún peso.
- **Modo mixto instantáneo:** si se enchufa un `.toolpack` nuevo que todavía no está en el `.codirouter`, el motor puede evaluarlo con su prototipo coseno o sonda lineal embebida en la Sección 1B del propio `.toolpack` (**0 segundos de calibración**).
- **Política `top-1` vs `top-2` compuesto:**
  - **Prosa:** si $q_{\text{prose}} \ge q_1$ o $(1 - q_{\text{prose}}) < \tau_{\text{prose}}$ $\implies$ `0` adapters.
  - **`top-1`:** 1 rama activa con peso exacto `g_1 = 1,0` + su `Trie_1`.
  - **`top-2` compuesto:** si $q_2 \ge \tau_{\text{multi}}$ y $q_2 \ge \rho_{\text{multi}} \cdot q_1$ $\implies$ composición convexa $g_1 \cdot \text{LoRA}_1 + g_2 \cdot \text{LoRA}_2$ ($g_1 + g_2 = 1,0$) + unión `Trie_1 U Trie_2`.

```mermaid
flowchart TD
    Z["Estado latente post-CODI: z_{K-1} en espacio Q_res^T"]
    MASK["Mascara Hot-Plug en vivo (solo ramas con .toolpack cargado)"]
    ROOT{"Nivel 1 — Raiz: MlpRouterTree (CODIRT01) + Softmax conjunto"}

    P["PROSA (0 LoRA · 0,00 ms overhead)"]

    B_AUD["Rama: audio (parent='')"]
    B_VID["Rama: video (parent='')"]
    B_CAL["Rama: calendar (parent='')"]
    B_DEV["Rama: devops (parent='')"]

    S_MIX["Sub-rama Nivel 2: audio/mixer"]
    S_DSP["Sub-rama Nivel 2: audio/dsp (DESACTIVADA - excluida por mascara)"]
    S_GIT["Sub-rama Nivel 2: devops/git"]
    S_K8S["Sub-rama Nivel 2: devops/k8s"]
    S_LOG["Sub-rama Nivel 3: devops/k8s/logs"]

    DEC{"Politica de seleccion en hoja"}
    TOP1["Top-1: 1x LoRA (g = 1,0) + Trie_i"]
    TOP2["Top-2 Compuesto: g1*LoRA_i + g2*LoRA_j (g1 + g2 = 1,0) + Trie_i U Trie_j"]

    Z --> ROOT
    MASK -. "filtra clases activas" .-> ROOT

    ROOT -- "q_prose gana" --> P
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

    DEC -- "top-1 claro" --> TOP1
    DEC -- "q2 >= tau_multi y q2 >= rho*q1" --> TOP2
```

> **Separación limpia de responsabilidades en el árbol (Prosa · Derivación · Clarificación):**
> - **Prosa (`clase 0` en la raíz, `0` LoRA):** no es una capa `.toolpack` — cuando el router raíz elige `prose` (o no supera `prose_threshold`), el motor mantiene `0` adaptadores activos y responde el modelo base congelado a velocidad máxima (`242,3 tok/s`), sin degradar conversación general.
> - **Derivación / Escalamiento (rama dedicada en Nivel 1):** cuando un pedido requiere escalar a un modelo mayor o a un flujo externo mediante un tool call estructurado, vive como una rama hermana en Nivel 1 que compite con las ramas de herramientas (y puede actuar además como fallback por baja confianza cuando no es prosa).
> - **Falta de dato / Clarificación (adentro de cada hoja `.toolpack`):** las validaciones de parámetros faltantes o ambiguos viven dentro de cada rama hoja, ya que dependen del contexto y las entidades específicas de ese dominio.

### Perfiles estándar de `.toolpack` (`Qwen3.5-4B`, 32 capas, almacenamiento disperso)

| Perfil `.toolpack` | Capas activas | Proyecciones (`LoraTargetId`) | Tamaño FP16 (`r=8`) | Tamaño FP16 (`r=16`) | Uso recomendado |
|---|---|---|---:|---:|---|
| `toolpack_lite` | `16..31` | `GDN_OUT`, `ATTN_O`, `MLP_DOWN` | `4,50 MiB` | `9,00 MiB` | Ramas pequeñas (1–8 tools), CPU / edge |
| **`toolpack_std`** *(default)* | `16..31` | `GDN_IN_QKV`, `GDN_OUT`, `ATTN_Q/V/O`, `MLP_DOWN` | **`7,34 MiB`** | **`14,69 MiB`** | Balance óptimo calidad / tamaño / velocidad |
| **`toolpack_rich`** | `16..31` | `GDN_IN_QKV`, `GDN_OUT`, `ATTN_Q/K/V/O`, `MLP_GATE/UP/DOWN` | `13,34 MiB` | **`26,69 MiB`** | Ramas densas con argumentos complejos (10–30+ tools) |
| `toolpack_all_mid` | `0..31` | `GDN_OUT`, `ATTN_O`, `MLP_DOWN` | `9,00 MiB` | `18,00 MiB` | Dominios con sintaxis distante al modelo base |
| `toolpack_full` | `0..31` | Las 10 proyecciones principales (`0..9`) | `29,06 MiB` | `58,13 MiB` | Macro-ramas de 50+ herramientas |

---

## Anatomía binaria: `.bacodi`, `.toolpack` (`CODITP01`) y `.codirouter` (`CODIRT01`)

Los tres formatos son **little-endian POD** validados en tiempo de compilación con `static_assert`, con secciones alineadas a **16 KB** (compatible simultáneamente con páginas de `4 KB` en Linux y `MTLDevice::newBufferWithBytesNoCopy:` de `16 KB` en Apple Silicon) y tensores alineados a **256 B** (vectorización CUDA `uint4` y CPU AVX-512).

![Anatomía binaria de los formatos .bacodi, .toolpack (CODITP01) y .codirouter (CODIRT01)](../images/binary-formats.svg)

| Característica | `.bacodi` ([`format.hpp`](../../include/codi/format.hpp)) | `.toolpack` ([`toolpack.hpp`](../../include/codi/toolpack.hpp)) | `.codirouter` ([`toolpack.hpp`](../../include/codi/toolpack.hpp)) |
|---|---|---|---|
| **Magic & Versión** | `"CODI"` (v1) | `"CODITP01"` (v1) | `"CODIRT01"` (v1) |
| **Tamaño típico (`4B`)** | `2,26 GB` (`w4_lm8_g32`) · `1,55 GB` (`e8_mlp_w3_gdn`) | `4,5 – 26,7 MiB` (disperso por `(layer, target_id)`) | `~2,5 MiB` por nodo padre (`H = 256..384`) |
| **Alineación** | Secciones `16 KB` · Tensores `256 B` | Secciones `16 KB` · Tensores `256 B` | Header `64 B` empaquetado + tensores `FP32` contiguos |
| **Cabecera & Integridad** | `FileHeader` (`256 B`) + `SHA-256 [0..weights_off)` + `XXH3-64` por tensor | `CodiToolpackHeader` (`256 B`) + `SHA-256` + `base_fingerprint_sha256` + `XXH3-64` | `CodiRouterHeader` (`64 B`) con validación de `D`, `is_rotated` y `sign_seed` |
| **Rotación Hadamard** | Sec. 2: `HadamardCodiMeta` (`32 B`), `sign_bitmask`, `H20` Paley, `gamma_final` | Pesos `A_rot`/`B_rot` pre-rotados en `FP64` + balanceo `c` -> `FP16` | `W1 [H x D]` pre-rotada en `Q_res^T` (`FP32`), `SiLU` + `W2 [C x H]` |
| **Vocabulario / Pesos** | Vocab podado `32k–49k` + `256` byte-fallback (`0 UNK`, `INT8`, `-1,19 GB`); pesos `W4_SYM_G32` / `W2_E8_G64` / `W3_LLOYD_G64` | Sec. 1B: `RouterMeta` (`192 B`) + `prototype[D]` + `[router_w[D]]` + `[neg_prototype[D]]`; Sec. 3: LoRA `FP16` | JSON `{"parent": "...", "classes": ["prose", ...]}` + `W1, b1, W2, b2` |
| **Snapshot / Trie** | Sec. 5: `24x GDN FP32` + `8x KV INT8 H256` (`0,2 ms`); Sec. 6: `TrieNodeCSR/TrieEdgeCSR` (`8 B`) | Sec. 4: `CodiToolpackTrieHeader` (`32 B`) + `CSR` binario + `JSON UTF-8` (Constrained & Speculative Decoding) | N/A (routing puro sobre $z_{K-1}$) |

---

## Concurrencia Nivel 2 + Prefix KV Zero-Copy

En `codi-engine`, la concurrencia multi-usuario está integrada a nivel de kernel (CUDA y CPU) con **Continuous Batching heterogéneo**:

- **Pesos base compartidos:** leídos **una sola vez** por paso de batch para todos los slots activos.
- **Prefix KV Zero-Copy:** cuando existe un prefijo compartido (p. ej. `11.747` tokens), se mantiene en **un único buffer KV `INT8` read-only** compartido por los 16 slots. Cada slot solo aloja sus `24x` estados GDN + su sufijo KV privado (`2.048` tokens) = **`82,5 MB/slot`** (**`16 slots = 1,60 GB`** en CUDA, `-6,86x` memoria).
- **Slots heterogéneos en un mismo batch:** en un mismo paso de inferencia conviven slots de **Prosa (`0` packs)**, slots **`top-1` (`1` pack)** y slots **`top-2` (`2` packs)** con rutas y árboles de herramientas distintos.

![Concurrencia Nivel 2 con Prefix KV Zero-Copy y slots heterogéneos](../images/concurrency-l2.svg)

```mermaid
sequenceDiagram
    autonumber
    participant C as Cliente HTTP / CLI
    participant S as ContinuousBatchScheduler
    participant E as Engine (CUDA / CPU)
    participant R as MlpRouterTree (CODIRT01)
    participant P as Pool .toolpacks + Trie

    C->>S: POST /v1/chat/completions (stream=true)
    S->>E: reset_slot(slot_id, restore_prefix=1) [0,224 ms CUDA]
    S->>E: prefill_slot(slot_id, prompt_ids) [Base congelado, 0 LoRA]
    S->>E: step_codi_batch(slots, K) [K pasos latentes -> z_{K-1}]
    E->>R: route_slot(z_{K-1}) [read-only, mascara Hot-Plug, < 0,02 ms]
    alt Ruta PROSA (0 packs)
        R-->>S: n_selected = 0 (prose_score gana)
        S->>E: run_codi_batch(slot, commit_steps=0) -> lm_head(z_{K-1})
        loop Decode Prosa (0,00 ms overhead)
            E-->>C: SSE token delta
        end
    else Ruta TOOL (top-1 o top-2 compuesto)
        R-->>S: pack_ids=[i] o [i,j], weights=[g1,g2]
        S->>P: set_slot_toolpacks(slot_id, pack_ids, weights) + Trie_i (U Trie_j)
        S->>E: run_codi_batch(slot, commit_steps=1) [Base + sum g_m*LoRA_m -> lm_head(z_K)]
        loop Decode Tool + Especulacion Trie Lossless
            E->>P: Proponer rafaga determinista (d = 3..6)
            E->>E: verify_tokens() lossless (1 paso = hasta d+1 tokens)
            E-->>C: SSE token delta (tool_call + codi_metrics + ruta)
        end
    end
```

### Resultados medidos de Concurrencia Nivel 2 (`v10-codi-es-w4lm8g32.bacodi`, prefijo `11.747` tok)

Paridad **`96/96` tokens 100,00 % bit-exacta** vs `B=1` en serie, **`0 spills`** en `sm_75/80/86/89`, probado hasta **`max_slots = 16`**:

| Métrica | CUDA (RTX 3090) | CPU (Ryzen 9 7950X AVX-512 16T) |
|---|---:|---:|
| **Memoria por slot (Zero-Copy)** | **`82,5 MB/slot`** *(antes `566,3 MB`, `-6,86x`)* | **`82,5 MB/slot`** *(antes `299,7 MB`, `-3,63x`)* |
| **Estado total 16 slots** | **`1,60 GB`** | **`1,47 GB`** |
| **`reset_slot(restore_prefix=1)`** | **`0,224 ms`** *(solo copia GDN)* | **`3,37 ms`** |
| **Decode `B=1`** | **`170,0 tok/s`** (`5,88 ms/paso`, `+14,2%` por L2) | **`20,0 tok/s`** (`49,97 ms/paso`) |
| **Decode `B=4` paralelo** | **`250,7 tok/s`** (`15,95 ms/paso`, `1,47x`) | **`49,4 tok/s`** (`80,96 ms/paso`, `2,47x`) |
| **Decode `B=8` paralelo** | **`272,6 tok/s`** (`29,34 ms/paso`, `1,60x`) | **`69,8 tok/s`** (`114,56 ms/paso`, **`3,49x`**) |

> *Prueba end-to-end HTTP real en RTX 3090 (`codi-server --max-slots 4`): **ráfaga simultánea de 4 peticiones completas en `695 ms` totales**; CLI remoto con `TTFT = 53,6 ms`, `Total = 313,5 ms` (`161,6 tok/s`).*

---

## Stack Multi-Backend & Pipeline de Entrenamiento Genérico (`tools/train/`)

El pipeline de entrenamiento en [`tools/train/`](../../tools/train/) es **100 % agnóstico del dominio y del idioma**: acepta corpus JSONL en formato `{prompt, completion, kind}` o OpenAI `{messages: [...]}` sin ningún system prompt ni esquema de herramientas hardcodeado, y compila artefactos directamente consumibles por los 4 backends nativos. Consultá la [Guía de Entrenamiento del Tool Tree (ES)](tools/train.md).

```mermaid
flowchart LR
    subgraph TRAIN["Pipeline de Entrenamiento Generico (tools/train/codi_train.py)"]
        direction TB
        DATA["Corpus JSONL (prompt/completion o OpenAI messages)"]
        PB["1. prepare-base: Modelo base congelado (0 tools, Hadamard Q_res, vocab podado)"]
        BAC[("base-w4_lm8_g32.bacodi")]
        TP1["2a. toolpack --branch audio"]
        TP2["2b. toolpack --branch calendar"]
        TP3["2c. toolpack --branch devops --parent ''"]
        TP4["2d. toolpack --branch devops/git --parent devops"]
        RT["3. router (~10 s sobre z_{K-1}, sin re-entrenar LoRAs)"]
        RTF[("root.codirouter + sub.codirouter")]

        DATA --> PB --> BAC
        BAC --> TP1 & TP2 & TP3 & TP4
        TP1 & TP2 & TP3 & TP4 --> RT --> RTF
    end

    subgraph SERVE["Inferencia y Observabilidad"]
        SRV["codi-server (OpenAI HTTP + Web UI Hot-Plug + /metrics) y codi_cli.py"]
        ABI["C ABI Unificada (include/codi/c_api.h)"]
        SRV --> ABI
    end

    subgraph BACKENDS["4 Backends Nativos Compilados (-O3)"]
        CUDA["CUDA PTX (sm_75..89 + PTX 89 · 6 super-kernels · CUDA Graph)"]
        METAL["Apple Silicon Metal 3.0 (25 kernels MSL · Zero-Copy 16 KB)"]
        VULKAN["Vulkan 1.2/1.3 SPIR-V (Wave32/64 auto + WMMA FP16)"]
        CPU["CPU Multi-ISA (AVX-512 · AVX2+F16C · Scalar · mmap Zero-Copy)"]
    end

    BAC --> SRV
    RTF --> SRV
    ABI --> CUDA & METAL & VULKAN & CPU
```

### Comparativa de Backends Nativos

| Backend | Binario | Arquitectura / Hardware | Optimizaciones clave |
|---|---|---|---|
| **CUDA PTX** | `build/libcodi.so` | Fatbin `sm_75;80;86;89` + PTX `compute_89` (Turing, Ampere, Ada, Blackwell) | 6 super-kernels PTX (`0 spills`), **CUDA Graph persistente**, prefill Tensor Core (`mma.sync`), Nivel 2 Zero-Copy, Hot-Plug `.toolpack`, Trie lossless |
| **Metal 3.0** | `build-metal/libcodi_metal.dylib` | Apple Silicon (`M1/M2/M3/M4`, Unified Memory) | 25 kernels MSL 3.0+, **`newBufferWithBytesNoCopy:` sobre `.bacodi` 16 KB** (`open = 31 ms`), `1 MTLCommandBuffer`/paso, `simdgroup_half8x8`, `W4/E8/W3/W8`, Trie lossless |
| **Vulkan 1.2/1.3** | `build/libcodi_vulkan.so` | Vendor-agnostic: AMD Vega / RDNA2–4, Intel Iris Xe / Arc, NVIDIA Vulkan | 20 compute shaders GLSL->SPIR-V, auto-detección **`Wave32`/`Wave64`** (`VK_EXT_subgroup_size_control`), **`VK_KHR_cooperative_matrix`** (WMMA `FP16`), `1 VkCommandBuffer` pre-grabado/paso |
| **CPU Multi-ISA** | `build-cpu/libcodi_cpu*.so` | **AVX-512** (Zen 4/5), **AVX2 + F16C** (`x86-64-v3`), **Scalar** portable | Zero-copy `mmap`, thread pool persistente (`--threads`), prefill batcheado (`5,3x`), Nivel 2 Zero-Copy (`69,8 tok/s` a `B=8`), Hot-Plug `.toolpack`, Trie lossless — deja la iGPU 100 % libre |

### Flujo de entrenamiento Tool Tree (`prepare-base -> toolpack -> router`)

```bash
# 1. Preparar modelo base congelado (sin <tools> ni system prompt)
python3 tools/train/codi_train.py prepare-base \
  --base Qwen/Qwen3.5-4B \
  --output ./runs/base \
  --profiles w4_lm8_g32

# 2. Entrenar un .toolpack incremental (~5-10 min, FP16 rotado en espacio Q_res)
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch calendar \
  --data ./corpus_calendar.jsonl \
  --output ./runs/toolpacks/calendar.toolpack \
  --profile toolpack_std

# 2b. (Opcional) Sub-rama jerárquica Nivel 2..4 usando --parent
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch devops/git --parent devops --tree-depth 2 \
  --data ./corpus_devops_git.jsonl \
  --output ./runs/toolpacks/devops_git.toolpack \
  --profile toolpack_std

# 3. Calibrar router conjunto sobre z_{K-1} post-CODI (~10 s, sin re-entrenar LoRAs)
python3 tools/train/codi_train.py router \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpacks ./runs/toolpacks \
  --data ./val_multibranch.jsonl
```

---

## Benchmarks reales

### 1. Tool Tree jerárquico + `.toolpack` + `MlpRouterTree` (`Qwen3.5-4B`, `0` `<tools>` en prompt, RTX 3090)

| Escenario | Packs activos | `Decode B=1` | `ms/tok` | `Routing` | `FnName \| route` | `Prosa OK` |
|---|---:|---:|---:|---:|---:|---:|
| **Base congelada (prosa)** | `0` | **`242,3 tok/s`** | `4,13 ms` | `20/20` (`100%`) | — | **`100%`** |
| **Piloto 2 ramas** (`toolpack_std`, `r=16`, `14,8 MiB`) | `1` | **`207,2 tok/s`** | `4,83 ms` | **`87/88` (`98,9%`)** | `87,1%` *(rama 1)* | **`100%`** |
| **Full 8 ramas** (`toolpack_rich`, `r=16`, `26,7 MiB`/rama, 109 tools) | `1` | **`201,7 tok/s`** | `4,96 ms` | **`85,3%`** *(MLP `CODIRT01`)* · `482/787` (`61,2%` lineal OOD) | **`83,0%`** *(`83–100%` por rama / `96–100%` ramas limpias)* | **`96,7%`** |
| **Composición multi-rama** (`top-2`, `toolpack_rich`, `r=16`) | `2` | **`180,1 tok/s`** | `5,55 ms` | — | — | — |

### 2. Barrido real de pasos latentes CODI `K` (`v10-codi-es-w4lm8g32.bacodi`, RTX 3090)

Evaluado sobre `30` tool calls + `10` conversaciones de prosa (`935` tokens de sufijo):

| `K` | `FnName` | `FnExact` | `Prosa OK` | `TTFT` *(935 tok)* | `Total` |
|---:|---:|---:|---:|---:|---:|
| `K = 0` | `28/30` (`93,3%`) | `24/30` (`80,0%`) | `10/10` | `1.757 ms` | `1.946 ms` |
| **`K = 1`** | **`29/30` (`96,7%`)** | **`25/30` (`83,3%`)** | `0/10`\* | `1.774 ms` | `1.955 ms` |
| `K = 2` | `29/30` (`96,7%`) | `25/30` (`83,3%`) | `0/10`\* | `1.783 ms` | `1.965 ms` |
| `K = 4` | `29/30` (`96,7%`) | `25/30` (`83,3%`) | `0/10`\* | `1.796 ms` | `1.978 ms` |

*\*En `v10-codi-es`, las conversaciones de prosa tenían `0/4082` trazas `<think>` y el Alumno solo corría `K` pasos cuando existía `<think>`. Ya corregido en [`tools/train/trainer_codi.py`](../../tools/train/trainer_codi.py) para futuras corridas.*

### 3. Matriz Multi-Backend (`Qwen3.5-4B` `v10-codi-es`, CODI `K=4`, prefijo cacheado `11.747` tok)

Medidos sobre binarios **release `-O3`** con warmup previo (`30` tool-callings reales + `5` chats en español):

| Backend | Hardware | Modelo | Sufijo | Trie | `Open` | `TTFT` | `Total Tool` | `Decode` | `FnExact` |
|---|---|---|---:|:---:|---:|---:|---:|---:|---:|
| **CUDA PTX** | RTX 3090 (`sm_86`) | `w4_lm8_g32` (`2,26 GB`) | `935 tok` | OFF | `642 ms` | `1.828 ms` | `2.009 ms` | **`158,9 tok/s`** | **`29/30`** |
| **CUDA PTX** | RTX 3090 (`sm_86`) | `w4_lm8_g32` (`2,26 GB`) | `24 tok` | ON | `591 ms` | **`65,9 ms`** | **`205 ms`** | **`181,4 tok/s`** *(pico `238,8`)* | `29/30` |
| **CUDA PTX** | RTX 3090 (`sm_86`) | `e8_mlp_w3_gdn` (`1,55 GB`) | `24 tok` | OFF | `453 ms` | `109,5 ms` | `264,1 ms` | `152,6 tok/s` | `22/30` |
| **CPU AVX-512** | Ryzen 9 7950X (16T) | `w4_lm8_g32` (`2,26 GB`) | `24 tok` | ON | **`117 ms`** | **`487 ms`** | **`1.275 ms`** | **`37,1 tok/s`** (`1,89x`) | `29/30` |
| **CPU AVX-512** | Ryzen 9 7950X (16T) | `e8_mlp_w3_gdn` (`1,55 GB`) | `24 tok` | ON | **`119 ms`** | **`416 ms`** | **`1.055 ms`** | **`45,9 tok/s`** (`1,79x`) | `22/30` |
| **Metal 3.0** | **MacBook Pro — Apple M1 Pro (32 GB)** | **`w4_lm8_g32` (`2,26 GB`)** | **`24 tok`** | **ON (`d=6`)** | **`31 ms`** | **`298 ms`** | **`800 ms`** | **`51,3 tok/s`** *(pico `63,9`, `acc=2,66`)* | `29/30` |
| **CPU AVX2** | ThinkPad X13 — Ryzen 7 PRO 4750U (8T) | `w4_lm8_g32` (`2,26 GB`) | `24 tok` | ON (`d=3`) | `282 ms` | `1.966 ms` | **`4.473 ms`** | **`9,6 tok/s`** *(pico `10,2`, `acc=2,23`)* | — |
| **Vulkan 1.3** | ThinkPad X13 — Vega 6 (6 CUs, Wave64) | `w4_lm8_g32` (`2,26 GB`) | `24 tok` | OFF | `806 ms` | `2.168 ms` | `4.644 ms` | **`9,5 tok/s`** | — |
| **Vulkan 1.3** | ThinkPad X13 — Vega 6 (6 CUs, Wave64) | `e8_mlp_w3_gdn` (`1,55 GB`) | `24 tok` | OFF | `854 ms` | `3.222 ms` | `7.115 ms` | `6,5 tok/s` | — |
| **Vulkan 1.3** | RADV Raphael (2 CUs, Wave32) | `w4_lm8_g32` (`2,26 GB`) | `24 tok` | OFF | `1.028 ms` | `3.949 ms` | `9.119 ms` | `5,2 tok/s` | — |

> *Contexto corto en RTX 3090 (`w4_lm8_g32`): **`257–261 tok/s`**, **`CODI K=4 + lm_head + argmax = 15,1 ms`**.*

### 4. Detalle en notebook gama baja (`ThinkPad X13 Gen 1` — Ryzen 7 PRO 4750U 15W + Radeon RX Vega 6 Wave64)

Suite remota de 10 casos reales (`8` tool calling + `2` prosa español, prefijo cacheado `11.747` tok, ejecutada con [`tools/bench_remote_4750u.py`](../../tools/bench_remote_4750u.py)):

| Celda | Backend | Modelo | `Open` | `Prefill` | `TTFT` | `Total` | `Decode` | `Acc` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `cpu_w4_off` | CPU AVX2+F16C (8T) | `w4_lm8_g32` | `295 ms` | `1.579 ms` | `2.017 ms` | `4.766 ms` | `8,6 tok/s` | `1,00` |
| **`cpu_w4_trie (d=3)`** | **CPU AVX2+F16C (8T) + Trie** | **`w4_lm8_g32`** | **`282 ms`** | **`1.528 ms`** | **`1.966 ms`** | **`4.473 ms`** | **`9,6 tok/s`** *(tool `9,6` / prosa `9,8`)* | **`2,23`** |
| `cpu_w4_trie (d=6)` | CPU AVX2+F16C (8T) + Trie | `w4_lm8_g32` | `286 ms` | `1.557 ms` | `1.999 ms` | `4.549 ms` | `9,7 tok/s` | `2,66` |
| `cpu_e8_off` | CPU AVX2+F16C (8T) | `e8_mlp_w3_gdn` | `288 ms` | `3.234 ms` | `4.424 ms` | `12.258 ms` | `3,2 tok/s` | `1,00` |
| `cpu_e8_trie (d=6)` | CPU AVX2+F16C (8T) + Trie | `e8_mlp_w3_gdn` | `289 ms` | `3.320 ms` | `4.533 ms` | `11.136 ms` | `4,0 tok/s` | `2,74` |
| **`vk_w4_vega`** | **Vulkan `RADV RENOIR` (`wave=64`)** | **`w4_lm8_g32`** | `806 ms` | `1.774 ms` | `2.168 ms` | `4.644 ms` | **`9,5 tok/s`** | `1,00` |
| `vk_e8_vega` | Vulkan `RADV RENOIR` (`wave=64`) | `e8_mlp_w3_gdn` | `854 ms` | `2.636 ms` | `3.222 ms` | `7.115 ms` | `6,5 tok/s` | `1,00` |

> **Nota Zen 2 (15W) vs Zen 4 (AVX-512):** en Ryzen 9 7950X (AVX-512), el Trie acelera el decode **`1,89x`** (`19,6 -> 37,1 tok/s`) porque sobra cómputo SIMD. En la 4750U (Zen 2 AVX2 a 15W), la CPU ya está cerca de su techo de cómputo AVX2 con `B=1`, por lo que el Trie aporta **`+12–13%`** neto (`8,6 -> 9,6–9,7 tok/s`, bajando el total de `4,77 s` a `4,47 s` con `d=3`). Además, en Zen 2/Vega, **`w4_lm8_g32` es `1,5x–2,4x` más rápido** que `e8_mlp_w3_gdn`.

---

## Inicio rápido (`Makefile`, Servidor HTTP, Web UI Hot-Plug, Prometheus y CLI)

### 1. Compilación y tests (`Makefile`)

```bash
make help        # Ver todos los targets y variables
make all         # Compila CUDA (75/80/86/89+PTX) + Vulkan + CPU (AVX-512/AVX2/Scalar)
make metal       # Compila shaders MSL 3.0 (.metallib) + libcodi_metal.dylib (macOS Apple Silicon)
make release     # Pipeline automático: compila + audita ptxas (0 spills) + paridad + bench 3090
make test        # Corre todas las suites de paridad (Fase 1 + CUDA + Vulkan + CPU)
make bench       # Matriz compilada -O3 (30 tool-calls + 5 chats) en CUDA, CPU y Vulkan
make clean       # Limpia build/, build-vulkan/, build-cpu/ y build-metal/
```

### 2. Servidor HTTP OpenAI + UI Web Hot-Plug + Prometheus `/metrics`

Toda la inferencia está empaquetada como librería reutilizable ([`python/codi_runtime/`](../../python/codi_runtime/__init__.py)) con `ContinuousBatchScheduler`, callbacks zero-overhead de telemetría interna (`add_telemetry_callback`) y métricas Prometheus estilo vLLM:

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

- **Consola Web Interactiva (`http://127.0.0.1:8080/`):** chat SSE en tiempo real, tarjetas `tool_call`, **checkboxes Hot-Plug en vivo** para activar/desactivar cada `.toolpack` del directorio `--toolpacks-dir`, **píldoras de Régimen Epistémico (`A/B/C/D`) con botones `✓ Bien` / `✗ Mal`**, pruebas de ráfagas concurrentes (`x4` / `x8`) e **Inspector de Hidden States**.
- **Cartuchos de Conocimiento y Detector Epistémico ([guía completa](detector-epistemico-y-conocimiento.md)):**
  - Soporta cartuchos `--pack-mode knowledge` (prosa libre, `has_trie=False`) con **Hot-Unplug por Softmax Global** (`0 %` de fuga a ramas hermanas) y parada Dual Anytime `CODIRT03` (`--banach-tau 0.70`).
  - Flags CLI: `--epistemic-cal <path.npz>` (auto-detecta `epistemic_cal.npz` en `--router`/`--model` con fallback desde prototipos `CODIRT03`) y `--epistemic-tag` (etiqueta inline `<epistemic .../>` opcional, auto-limpiada en el siguiente turno).
  - Emite `epistemic_telemetry` (`regime`, `s_epist`, `s_aleat`, `r_perp_raw`, `d_maha_cls`, `t2_bound`, `h_payload`, `episode_id`) en `/v1/chat/completions` y `/v1/toolpacks/compare`, reemplazando cartuchos supervisados `escalate` por detección Zero-Shot en Régimen `D`.
- **Endpoints REST:**
  - `POST /v1/chat/completions` (OpenAI-compatible, SSE streaming, `codi_metrics`, `epistemic_telemetry`, intercepción inline `<feedback>` y `codi_telemetry` opcional)
  - `POST /v1/epistemic/feedback` · `GET /v1/epistemic/episodes` (registro de episodios + procedencia `trust_tier`)
  - `GET /v1/models` · `GET /v1/toolpacks` · `POST /v1/toolpacks/load` · `POST /v1/toolpacks/compare` · `DELETE /v1/toolpacks/{id}` · `POST /v1/hub/inspect` · `POST /v1/hub/install`
  - `GET /metrics` (Prometheus) · `GET /api/stats` · `GET /api/telemetry`
- **Métricas Prometheus expuestas (`/metrics`):**
  - *Tráfico y latencias:* `codi_num_requests_running`, `codi_num_requests_waiting`, `codi_requests_total`, `codi_batch_size_current`, `codi_state_slots_used`, `codi_state_slots_max`, `codi_tokens_per_second_current`, `codi_time_to_first_token_seconds`, `codi_inter_token_latency_seconds`, `codi_e2e_request_latency_seconds`.
  - *Tool Tree & Router:* `codi_tooltree_routes_total`, `codi_tooltree_router_confidence`, `codi_tooltree_loaded_packs`, `codi_tooltree_multi_branch_total`.
  - *Salud interna y hidden states:* `codi_hidden_l2_norm{stage}`, `codi_hidden_max_abs{stage}`, `codi_latent_cosine_similarity{codi_step="1|2|3"}`, `codi_logit_margin`, `codi_logit_entropy`, `codi_numerical_anomalies_total{kind}`.

### 3. CLI (`examples/codi_cli.py`) — Remoto, Local y REPL interactivo

```bash
# Modo remoto contra codi-server (muestra ruta del Tool Tree + métricas)
python3 examples/codi_cli.py \
  --url http://127.0.0.1:8080 --api-key codi-dev-key \
  --show-route --stats \
  "Agendá una reunión mañana a las 10 con el equipo"

# Modo local directo cargando múltiples .toolpacks en caliente
python3 examples/codi_cli.py \
  --model ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpack ./runs/toolpacks/audio.toolpack \
  --toolpack ./runs/toolpacks/devops.toolpack \
  --show-route --stats \
  "Revisá el estado del despliegue y silenciá las notificaciones de audio"

# Modo REPL interactivo (comandos: /stats, /toolpacks, /reset, /exit)
python3 examples/codi_cli.py --url http://127.0.0.1:8080 --api-key codi-dev-key --show-route
```

---

## Estructura del repositorio

```text
codi-engine/
├── README.md                       # Resumen corto en inglés y mapa de documentación
├── Makefile                        # Build, release, tests y benchmarks unificados
├── CMakeLists.txt                  # Build C++20 + CUDA multi-arch + Vulkan opcional
├── docs/
│   ├── en/                         # Docs en inglés (README, architecture, benchmarks, epistemic-and-knowledge, huggingface-hub, tools/train)
│   ├── es/                         # Docs en español (README, detector-epistemico, paper-detector-epistemico-sueno-codi.{md,pdf}, historia-matematica-codi.{md,pdf}, tools/)
│   ├── render_paper_pdf.py         # Generador de PDFs (MathJax 3 + Mermaid SVG + notas al pie vía Chrome headless)
│   ├── diseno-tool-tree-codi.md    # Especificación técnica completa: Tool Tree + CODI + CODITP01
│   └── images/                     # Diagramas vectoriales SVG (arquitectura, formatos, Nivel 2)
├── include/codi/
│   ├── format.hpp                  # Structs POD del formato .bacodi (16 KB align)
│   ├── toolpack.hpp                # Contratos binarios .toolpack (CODITP01) + MlpRouterTree (CODIRT01)
│   ├── engine.hpp                  # API C++20 codi::Engine
│   └── c_api.h                     # C ABI común + Nivel 2 + Tool Tree (CUDA, Metal, Vulkan, CPU)
├── src/
│   ├── bacodi_mmap.{hpp,cpp}       # Cargador zero-copy mmap + SHA-256 sin dependencias
│   ├── engine_cuda.cpp             # Runtime CUDA + CUDA Graphs + Nivel 2 + Hot-Plug LoRA
│   ├── engine_metal.{hpp,mm}       # Runtime Apple Silicon Metal 3.0+ (Zero-Copy 16 KB)
│   ├── engine_vulkan.{hpp,cpp}     # Runtime Vulkan 1.2/1.3 (Wave32/64 + WMMA)
│   ├── engine_cpu.{hpp,cpp}        # Runtime CPU multi-ISA + Nivel 2 + Hot-Plug LoRA
│   └── codi_cli.cpp                # CLI C++ standalone
├── kernels/
│   ├── cuda/                       # 6 super-kernels PTX multi-slot + e8_codebook.cuh (0 spills)
│   ├── metal/                      # 25 kernels MSL 3.0+ (Apple7/M1 <= 32 KB threadgroup)
│   └── vulkan/                     # 20 compute shaders GLSL 4.50 -> SPIR-V
├── python/
│   ├── codi_runtime/               # Librería pública: CodiRuntime, ContinuousBatchScheduler, PrometheusMetrics
│   └── codi_dev/                   # Modo development (oráculo de referencia + exportador .bacodi + Trie)
├── examples/
│   ├── codi_server/                # Servidor HTTP OpenAI + API key + /metrics + Web UI Hot-Plug
│   └── codi_cli.py                 # CLI remoto/local + --toolpack + --show-route + REPL
├── tools/
│   ├── train/                      # Pipeline genérico: codi_train.py (prepare-base|toolpack|router|manifest|publish-hf|inspect|train|export|all)
│   ├── release.py                  # Pipeline automático de release + auditoría ptxas (0 spills)
│   ├── build_{metal,vulkan,cpu}.py # Compiladores de backends nativos
│   ├── export_v10_es.py            # Exportador HF + LoRA -> .bacodi
│   ├── eval_tooltree_detailed.py   # Evaluación detallada de Tool Tree + CODIRT01
│   └── bench_{matrix,remote_4750u}.py
└── tests/                          # Paridad binaria, Nivel 2 Zero-Copy, Tool Tree, Metal, Vulkan, CPU, Server/CLI
```
