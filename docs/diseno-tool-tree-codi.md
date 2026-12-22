# Diseño Técnico: Arquitectura Tool Tree Jerárquico + CODI en `codi-engine`

> **Estado:** Especificación ejecutable v1.0 (lista para implementación paralela en 3 Workstreams)  
> **Modelo base de referencia:** `Qwen/Qwen3.5-4B` congelado (`.bacodi` W4/E8 + Hadamard `Q_res` + vocabulario podado)  
> **Garantías clave:** 0 `<tools>` en prompt · 0 system prompt hardcodeado · 0 % catastrophic forgetting · 0.00 ms de overhead en prosa · Hot-plug de `.toolpack` (~4.5–11 MB) · Compatible con Concurrencia Nivel 2, CUDA Graphs y Prefix KV Zero-Copy.

---

## 1. Visión Arquitectónica y Principios de Diseño

### 1.1 Problema que resuelve
Los enfoques tradicionales de *tool calling* en modelos pequeños (`4B`) presentan dos fallas estructurales:
1. **Inyección de `<tools>` en el prompt:** consume entre 2 000 y 12 000 tokens de contexto, degrada el TTFT y no escala cuando se agregan decenas o cientos de herramientas de distintos dominios.
2. **Fine-tuning monolítico de un único LoRA fusionado:** obliga a re-entrenar todo el modelo al agregar una herramienta nueva y sufre *catastrophic forgetting* entre dominios y sobre la conversación general (prosa).

### 1.2 Arquitectura Tool Tree Jerárquico + CODI
`codi-engine` resuelve ambos problemas separando **razonamiento base compartido** de **especialización modular enchufable**:

- **Modelo base único congelado (`.bacodi`):** `Qwen3.5-4B` optimizado (`w4_lm8_g32` o `e8_mlp_w3_gdn`) con rotación Hadamard `Q_res`, bloques `H512/H256/H128` y vocabulario podado multipropósito (`V_act = 48 128..65 536`). **No contiene definiciones `<tools>` en el prompt ni system prompt por defecto.**
- **Árbol jerárquico de herramientas (`Tool Tree`):**
  - **Raíz (Nivel 1, extensible a niveles 2..4):** router liviano que evalúa el estado interno latente **post-CODI** $z_{K-1}$ del modelo base congelado para decidir entre:
    - `prosa` (**0 adapters**, 0.00 ms de overhead, salida idéntica al modelo base).
    - `rama única i` (`LoRA_i` + `Trie_i`, `top-1`).
    - `orden compuesta (i, j)` (`g_i · LoRA_i + g_j · LoRA_j` + `Trie_i ∪ Trie_j`, `top-2` estilo MoLE/JumpLoRA).
  - **Hojas / Packs enchufables (`.toolpack`, formato `CODITP01`, ~4.5–11 MB c/u):** cada archivo autocontenido empaqueta un adapter LoRA pre-rotado en espacio Hadamard (`FP16`), su vector prototipo / sonda lineal de routing en espacio $z_{K-1}$, metadatos de árbol (`branch_name`, `parent_branch`) y su **Trie determinístico propio**.
- **Hot-plug con 0 % catastrophic forgetting:** cargar o descargar un `.toolpack` ocurre en caliente (< 10 ms en GPU, < 2 ms en CPU vía `mmap`) sin tocar el `.bacodi` base ni re-entrenar ninguna otra rama.

### 1.3 Flujo End-to-End por Turno

```mermaid
flowchart TD
    U["Turno usuario (sin &lt;tools&gt;, sin system prompt por defecto)"] --> P["1. reset_slot + prefill_slot (Base congelado, 0 LoRA)"]
    P --> C["2. step_codi_batch: K pasos latentes CODI (z_0 -> ... -> z_{K-1}, Base congelado)"]
    C --> R["3. route_slot(z_{K-1}): Router jerárquico read-only en espacio Q_res (< 0.02 ms)"]
    R -->|"max_score < tau_prose"| PROSA["Ruta PROSA: 0 LoRA activos"]
    R -->|"top-1 claro"| T1["Ruta RAMA ÚNICA i: set_slot_toolpacks([i], [1.0]) + Trie_i"]
    R -->|"q1 >= tau_1 y q2 >= max(tau_2, rho*q1)"| T2["Ruta COMPUESTA (i,j): set_slot_toolpacks([i,j], [g1,g2]) + Trie_i ∪ Trie_j"]
    PROSA --> S0["4a. run_codi_batch(num_steps=0): lm_head(z_{K-1}) + argmax (0 capas extra)"]
    T1 --> S1["4b. run_codi_batch(num_steps=1): 1 paso commit Base+LoRA_i -> lm_head(z_K)"]
    T2 --> S2["4c. run_codi_batch(num_steps=1): 1 paso commit Base+g1*LoRA_i+g2*LoRA_j -> lm_head(z_K)"]
    S0 --> D0["5a. Decode Base (0 LoRA, MTP opcional si cargado)"]
    S1 --> D1["5b. Decode Base+LoRA_i + especulación Trie_i (verify_tokens)"]
    S2 --> D2["5c. Decode Base+g1*LoRA_i+g2*LoRA_j + especulación Trie_i ∪ Trie_j"]
```

---

## 2. Integración Profunda con CODI ($K$ Pasos) y Álgebra Hadamard (`Q_res`)

### 2.1 Ubicación Exacta del Router respecto a los $K$ Pasos Latentes CODI

En `codi-engine`, el modelo base ejecuta $K$ pasos latentes continuos (por defecto $K = 4$ en `manifest.codi_k`) retroalimentando el residual mediante `codi_kronecker_bridge` sin pasar por `lm_head`.

La secuencia canónica por turno es:
1. **`prefill_slot(slot_id, prompt_ids)`** sobre el **modelo base congelado** (`n_packs = 0`). Al finalizar, `ws.x_res[slot_id]` contiene $h_{\text{pre}} \in \mathbb{R}^D$ (pre-norma final, en base rotada $Q_{\text{res}}^T$).
2. **`step_codi_batch(slot_ids, num_steps=K)`** sobre el **modelo base congelado** (`n_packs = 0`). Ejecuta `codi_bridge -> all_layers` $K$ veces y actualiza el estado GDN/KV de cada slot. Al finalizar, `ws.x_res[slot_id]` contiene $z_{K-1} \in \mathbb{R}^D$: el estado interno ya *"pensado"* por el modelo base.
3. **`route_slot(slot_id, ...)`** lee `ws.x_res[slot_id]` de forma **estrictamente read-only** (sin sobrescribir `ws.x_res` ni invocar `codi_bridge`), evalúa el árbol de herramientas y devuelve `0`, `1` o `2` packs con sus pesos.
4. **Activación + Commit + Primer Token:**
   - **Caso `Prosa` (`n_packs == 0`):** se llama a `run_codi_batch(prose_slots, num_steps=0)`. El bucle de capas corre 0 veces: se aplica directamente `rmsnorm -> lm_head -> argmax` sobre $z_{K-1}$. **Overhead total: 0 capas extra, 0 LoRA.**
   - **Caso `Rama única` o `Compuesta` (`n_packs >= 1`):** se enlazan los adapters con `set_slot_toolpacks(slot_id, pack_ids, weights)` y se llama a `run_codi_batch(tool_slots, num_steps=commit_steps)` con `commit_steps = 1` (configurable). Este único paso de *commit* ejecuta `codi_bridge(z_{K-1}) -> all_layers(Base + Σ g_m · LoRA_m) -> lm_head(z_K) -> argmax`.
   - **Por qué `commit_steps = 1` es crítico:**
     1. El modelo base congelado **no conoce** ramas hot-plug agregadas posteriormente; sin el paso de commit adaptado, `lm_head(z_{K-1})` emitiría prosa en lugar de `<tool_call>`.
     2. Permite que los adapters lean el estado KV/GDN completo del prompt y de los $K$ pensamientos $z_0 \dots z_{K-1}$ antes de emitir el primer token.
     3. **Paridad exacta entrenamiento/inferencia y entrenamiento 4× más rápido:** en `train_toolpack.py`, `prefill + K pasos CODI` corren bajo `with model.disable_adapter(), torch.no_grad():`, produciendo el **mismo** estado KV/GDN y $z_{K-1}$ exactos que en inferencia, y solo se hace *backward* sobre `1 + len(completion)` tokens (~40–70 tokens).
     4. **Composición `top-2` alineada:** todas las ramas fueron entrenadas condicionadas sobre el mismo espacio de estado KV/GDN y $z_{K-1}$ del modelo base congelado, eliminando deriva de representación al sumar `g1·LoRA1 + g2·LoRA2`.
   - *(Caso degenerado `codi_k == 0`)*: `step_codi_batch(..., 0)` es no-op, el router evalúa directamente $h_{\text{pre}}$, prosa muestrea `lm_head(h_pre)` y las ramas de herramientas ejecutan su paso `commit_steps = 1`.

### 2.2 Invariante Matemática Exacta: LoRA en Espacio Rotado Hadamard (`Q_res`)

En `python/codi_dev/hadamard.py` (`rotate_qwen35_model`), la rotación ortogonal global del flujo residual para `Qwen3.5-4B` ($D = 2560 = 20 \times 128$) es:

$$Q_{\text{res}} = \operatorname{diag}(s)\,(H_{20} \otimes H_{128}), \qquad s \in \{+1,-1\}^{2560}\;(\text{seed}=20260924)$$

Aunque $H_{20}$ (Paley) **no es simétrica** ($H_{20}^T \neq H_{20}$), $Q_{\text{res}}$ es estrictamente ortogonal:

$$Q_{\text{res}} Q_{\text{res}}^T = Q_{\text{res}}^T Q_{\text{res}} = I_D$$

En notación vector-columna (consistente con `F.linear(x, W)` donde $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$):
- El embedding rotado es $E' = E Q_{\text{res}}$, por lo que todo vector residual en el runtime vive en base $x_{\text{rot}} = Q_{\text{res}}^T x$.
- Las normas RMS del residual (`input_layernorm`, `post_attention_layernorm`) fueron absorbidas en los pesos base y fijadas en identidad (`in_norm_w == nullptr`, `post_norm_w == nullptr`). Para Qwen3.5, la escala efectiva absorbida es:
  $$g_{\text{in}} = \mathbf{1} + w_{\text{input\_layernorm}}, \qquad g_{\text{mlp}} = \mathbf{1} + w_{\text{post\_attention\_layernorm}}$$
- Dado que la norma euclidiana es invariante bajo transformaciones ortogonales ($\|Q_{\text{res}}^T x\|_2 = \|x\|_2$), el runtime calcula:
  $$\hat{x}_{\text{rot}} = \operatorname{rms\_norm\_unit}(x_{\text{rot}}) = Q_{\text{res}}^T \hat{x}$$

Considere ahora un adapter LoRA entrenado sobre el modelo base **sin rotar**, con $\Delta W = \frac{\alpha}{r} B A$, donde $A \in \mathbb{R}^{r \times d_{\text{in}}}$ y $B \in \mathbb{R}^{d_{\text{out}} \times r}$.

#### Caso 1: Proyecciones de entrada desde el flujo residual
Aplica a: `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj`.  
En el modelo original sin rotar:
$$y = (W + \tfrac{\alpha}{r} B A)\,(\operatorname{diag}(g)\,\hat{x}) = W \operatorname{diag}(g)\,\hat{x} + \tfrac{\alpha}{r} B\,\bigl(A \operatorname{diag}(g)\bigr)\,\hat{x}$$
Insertando $Q_{\text{res}} Q_{\text{res}}^T = I_D$ y definiendo:
$$\boxed{A_{\text{rot}} = \bigl(A \operatorname{diag}(g)\bigr)\,Q_{\text{res}}, \qquad B_{\text{rot}} = \tfrac{\alpha}{r}\,B}$$
se cumple **exactamente**:
$$W'\hat{x}_{\text{rot}} + B_{\text{rot}}(A_{\text{rot}}\hat{x}_{\text{rot}}) = W \operatorname{diag}(g) Q_{\text{res}} Q_{\text{res}}^T \hat{x} + \tfrac{\alpha}{r} B A \operatorname{diag}(g) Q_{\text{res}} Q_{\text{res}}^T \hat{x} = y$$
*(La salida $y$ de estas proyecciones entra a `conv1d`, `q_norm`/`k_norm` o `SwiGLU` en su base natural no rotada, por lo que $B$ **no** se multiplica por $Q_{\text{res}}^T$.)*

> **Detalle crítico de `mlp.w_gate_up` en `codi-engine`:** en `exporter.py` (`_interleave_gate_up`), `mlp.w_gate_up` está intercalado en bloques de `had_down_block = 512` (`[gate_blk0; up_blk0; gate_blk1; up_blk1; ...]`). Al guardar `MLP_GATE` y `MLP_UP` como entradas separadas en `.toolpack`, **cero ceros** se desperdician en $B_{\text{rot}}$ y el kernel escribe cada fila lógica `row` en:
> - `MLP_GATE`: `dst_row = (row / blk) * (2 * blk) + (row % blk)`
> - `MLP_UP`:   `dst_row = (row / blk) * (2 * blk) + blk + (row % blk)`
> (cuando `had_down_block == 0`, `blk = intermediate_size`).

#### Caso 2: Proyecciones de salida hacia el flujo residual
Aplica a: `gdn.out_proj` ($H_{\text{blk}} = H_{128}$), `attn.o_proj` ($H_{\text{blk}} = H_{256}$), `mlp.down_proj` ($H_{\text{blk}} = H_{512}$).  
En el runtime, la activación de entrada ya fue rotada online por bloques simétricos ortogonales ($H_{\text{blk}}^T = H_{\text{blk}}$, $H_{\text{blk}}^2 = I$): $u_{\text{rot}} = \operatorname{diag}(H_{\text{blk}})\,u$. La salida se acumula en `ws.x_res`, que vive en espacio $Q_{\text{res}}^T$. Definiendo:
$$\boxed{A_{\text{rot}} = A\,\operatorname{diag}(H_{\text{blk}}), \qquad B_{\text{rot}} = \tfrac{\alpha}{r}\,Q_{\text{res}}^T B}$$
se cumple **exactamente**:
$$W' u_{\text{rot}} + B_{\text{rot}}(A_{\text{rot}} u_{\text{rot}}) = Q_{\text{res}}^T W \operatorname{diag}(H_{\text{blk}})^2 u + \tfrac{\alpha}{r} Q_{\text{res}}^T B A \operatorname{diag}(H_{\text{blk}})^2 u = Q_{\text{res}}^T (W + \Delta W) u$$
**Resultado:** en inferencia basta calcular `y += g_m * (B_rot @ (A_rot @ x_rot))` directamente en espacio Hadamard, **sin des-rotar ni re-rotar absolutamente nada**.

#### Balanceo de Norma para Precisión FP16 (sin underflow)
Dado que en LoRA $\|A\|_F$ y $\|\tfrac{\alpha}{r} B\|_F$ pueden diferir en 1–2 órdenes de magnitud, al exportar a `FP16` en FP64 aplicamos re-escalado exacto invariante al producto:
$$c = \sqrt{\frac{\|B_{\text{rot}}\|_F + 10^{-12}}{\|A_{\text{rot}}\|_F + 10^{-12}}}, \qquad A_{\text{rot}}^{\text{fp16}} = \operatorname{fp16}(c \cdot A_{\text{rot}}), \qquad B_{\text{rot}}^{\text{fp16}} = \operatorname{fp16}(c^{-1} \cdot B_{\text{rot}})$$
Esto preserva $B_{\text{rot}}^{\text{fp16}} A_{\text{rot}}^{\text{fp16}} = B_{\text{rot}} A_{\text{rot}}$ y maximiza el rango dinámico efectivo de IEEE-754 `FP16` (error máximo $< 10^{-3}$). Cuando el `.bacodi` base no está rotado (`FLAG_HADAMARD_ROTATED == 0`), se omite $Q_{\text{res}}$, $H_{\text{blk}}$ y $g_{\text{in}}/g_{\text{mlp}}$ (solo se pliega $\alpha/r$ y el balanceo $c$) y se deja `TP_FLAG_HADAMARD_ROTATED = 0`.

#### Tabla Maestra de Proyecciones (`LoraTargetId`)

| `target_id` | Enum C++ | Módulo HF | `in_f` | `out_f` | Buffer destino en runtime | Transformación `A_rot` (FP64) | Transformación `B_rot` (FP64) |
|---:|---|---|---:|---:|---|---|---|
| `0` | `GDN_IN_QKV` | `linear_attn.in_proj_qkv` | 2560 | 8192 | `proj_buf[0..8192)` | `(A * g_in) @ Q_res` | `(α/r) * B` |
| `1` | `GDN_IN_Z` | `linear_attn.in_proj_z` | 2560 | 4096 | `proj_buf[8192..12288)` | `(A * g_in) @ Q_res` | `(α/r) * B` |
| `2` | `GDN_OUT_PROJ` | `linear_attn.out_proj` | 4096 | 2560 | `x_res` (+=) | `A @ diag(H_128)` | `(α/r) * Q_res^T @ B` |
| `3` | `ATTN_Q_PROJ` | `self_attn.q_proj` | 2560 | 8192 | `proj_buf[0..8192)` | `(A * g_in) @ Q_res` | `(α/r) * B` |
| `4` | `ATTN_K_PROJ` | `self_attn.k_proj` | 2560 | 1024 | `proj_buf[8192..9216)` | `(A * g_in) @ Q_res` | `(α/r) * B` |
| `5` | `ATTN_V_PROJ` | `self_attn.v_proj` | 2560 | 1024 | `proj_buf[9216..10240)` | `(A * g_in) @ Q_res` | `(α/r) * B` |
| `6` | `ATTN_O_PROJ` | `self_attn.o_proj` | 4096 | 2560 | `x_res` (+=) | `A @ diag(H_256)` | `(α/r) * Q_res^T @ B` |
| `7` | `MLP_GATE` | `mlp.gate_proj` | 2560 | 9216 | `proj_buf` (intercalado `H_512`) | `(A * g_mlp) @ Q_res` | `(α/r) * B` |
| `8` | `MLP_UP` | `mlp.up_proj` | 2560 | 9216 | `proj_buf` (intercalado `H_512`) | `(A * g_mlp) @ Q_res` | `(α/r) * B` |
| `9` | `MLP_DOWN` | `mlp.down_proj` | 9216 | 2560 | `x_res` (+=) | `A @ diag(H_512)` | `(α/r) * Q_res^T @ B` |
| `10` | `GDN_IN_B` | `linear_attn.in_proj_b` | 2560 | 32 | `ab_buf[0..32)` | `(A * g_in) @ Q_res` | `(α/r) * B` |
| `11` | `GDN_IN_A` | `linear_attn.in_proj_a` | 2560 | 32 | `ab_buf[32..64)` | `(A * g_in) @ Q_res` | `(α/r) * B` |

*(Nota sobre `apply_q_res` en Python: en `hadamard.py`, para una matriz de filas `M` de forma `[N, D]`, `M @ Q_res` se computa vía `apply_q_res(M, signs, h_outer, transpose=False)`, y para `Q_res^T @ B` de forma `[D, r]`, se computa como `(B^T @ Q_res)^T = apply_q_res(B.T, signs, h_outer, transpose=False).T`.)*

### 2.3 Selección de Capas/Proyecciones y Estimación Exacta de Tamaño y Latencia

El formato `.toolpack` es **disperso** (solo almacena los pares `(layer_idx, target_id)` presentes). Para `Qwen3.5-4B` (32 capas: 24 GDN + 8 Full-Attn + 32 MLP), definimos 4 perfiles estándar:

| Perfil `.toolpack` | Capas activas | Proyecciones (`LoraTargetId`) | Parámetros / rank $r$ | Tamaño FP16 ($r=8$) | Tamaño FP16 ($r=12$) | Tamaño FP16 ($r=16$) | Uso recomendado |
|---|---|---|---:|---:|---:|---:|---|
| `toolpack_lite` | `16..31` (mitad sup.) | `GDN_OUT_PROJ`, `ATTN_O_PROJ`, `MLP_DOWN` | `294 912 · r` | **4.50 MiB** | **6.75 MiB** | **9.00 MiB** | Ramas pequeñas (1–8 tools), edge/CPU |
| **`toolpack_std`** *(default)* | **`16..31` (mitad sup.)** | `GDN_IN_QKV`, `GDN_OUT_PROJ`, `ATTN_Q_PROJ`, `ATTN_V_PROJ`, `ATTN_O_PROJ`, `MLP_DOWN` | **`481 280 · r`** | **7.34 MiB** | **11.02 MiB** | **14.69 MiB** | **Recomendado por defecto (balance óptimo calidad / tamaño 4–12 MB)** |
| `toolpack_all_mid` | `0..31` (todas) | `GDN_OUT_PROJ`, `ATTN_O_PROJ`, `MLP_DOWN` | `589 824 · r` | **9.00 MiB** | **13.50 MiB** | **18.00 MiB** | Ramas con vocabulario/sintaxis muy distinta al base |
| `toolpack_full` | `0..31` (todas) | Las 10 proyecciones principales (`0..9`) | `1 904 640 · r` | **29.06 MiB** | **43.59 MiB** | **58.13 MiB** | Macro-ramas de 50+ herramientas |

**Por qué `toolpack_std` en capas `16..31` ($L/2 \dots L-1$) es el óptimo:**
- Las capas `0..15` extraen semántica general compartida y ya procesaron el turno del usuario durante `prefill + K pasos CODI` en el modelo base congelado.
- Las capas `16..31` gobiernan la selección de función, extracción de argumentos y formato XML `<tool_call>`.
- Reduce a la mitad el tamaño del archivo, la VRAM por pack y el número de kernels por token, y minimiza interferencia en `top-2`.

#### Estimación de Latencia Adicional por Token (`toolpack_std`, $r=8$, 7.34 MiB, 36 sitios LoRA)

| Hardware | Base W4/E8 (ms/tok) | Prosa (`0` packs) | `top-1` (`1` pack, 7.34 MiB) | `top-2` (`2` packs, 14.69 MiB) | Costo `commit_steps=1` (1 vez por turno tool) |
|---|---:|---:|---:|---:|---:|
| **NVIDIA RTX 3090** (~820 GB/s HBM, CUDA Graph) | ~3.3 ms (W4) / ~2.2 ms (E8) | **+0.00 ms (0.0 %)** | **+0.12–0.22 ms (+4–6 %)** | **+0.18–0.30 ms (+6–9 %)** | ~2.4–3.5 ms (TTFT) |
| **Apple M1 Pro** (~170 GB/s unified) | ~15–18 ms | **+0.00 ms (0.0 %)** | **+0.20–0.35 ms (+1.5–2.2 %)** | **+0.35–0.55 ms (+2.5–3.5 %)** | ~15–18 ms (TTFT) |
| **CPU AVX-512** (Zen 4 16 hilos, 64 MB L3) | ~42–55 ms | **+0.00 ms (0.0 %)** | **+0.35–0.65 ms (+1.0–1.5 %)** | **+0.60–1.05 ms (+1.5–2.2 %)** | ~43–55 ms (TTFT) |

*(En CPU AVX-512, hasta 4–6 packs activos caben completos en L3 cache de 64 MB, eliminando presión sobre DDR5.)*

### 2.4 Router Jerárquico, Hot-Plug y Política `top-1` vs `top-2`

#### Característica canónica de routing (read-only e invariante bajo $Q_{\text{res}}$)
Al finalizar `step_codi_batch(K)`, `ws.x_res[slot_id]` contiene $z_{K-1} \in \mathbb{R}^D$ (pre-norma final, en base rotada $Q_{\text{res}}^T$). Dado que $Q_{\text{res}}$ es ortogonal, tanto la similitud coseno como el producto interno con vectores rotados son **100 % exactos sin des-rotar**:

$$\hat{x} = \frac{z_{K-1}}{\|z_{K-1}\|_2 + 10^{-8}}, \qquad x_{\text{unit}} = \sqrt{D}\,\hat{x} = \operatorname{rms\_norm\_unit}(z_{K-1})$$

*(En `train_toolpack.py`, el equivalente exacto sobre el modelo HF sin rotar es la salida de `backbone.layers[-1]` — antes de `backbone.norm` — normalizada y rotada vía `apply_q_res(v, signs, h_outer, transpose=False)`.)*

#### Dos modos de scoring unificados (soporte hot-plug inmediato + calibración conjunta)
Cada `.toolpack` almacena obligatoriamente su prototipo normalizado $\hat{p}_m \in \mathbb{S}^{D-1}$ (en espacio $Q_{\text{res}}^T$), opcionalmente su prototipo negativo de prosa $\hat{p}_{m,\text{neg}}$ y opcionalmente su sonda lineal calibrada $(w_m \in \mathbb{R}^D, b_m \in \mathbb{R}, T_m > 0)$:

1. **Modo `0 = COSINE_PROTOTYPE` (hot-plug instantáneo, 0 s de entrenamiento):**
   $$s_m = \langle \hat{x}, \hat{p}_m \rangle - \lambda_{\text{neg}} \max\!\bigl(0, \langle \hat{x}, \hat{p}_{m,\text{neg}} \rangle\bigr)$$
   Convertido a probabilidad calibrada comparable con umbral $\tau_m$:
   $$q_m = \sigma\!\left(\frac{s_m - \tau_m}{T_m}\right) \quad (T_m = 0.05\text{ por defecto en modo coseno})$$
   *(Para decisiones puras por umbral de coseno sin sigmoide, `score_raw = s_m` y el umbral directo es `threshold_tau`, p.ej. `0.35`; si `router_mode == 0` y no se mezcla con packs modo `1`, se compara `s_m >= max(threshold_tau, prose_threshold_cos)` directamente y se mapea $q_m = \operatorname{clamp}((s_m + 1)/2, 0, 1)$ para los pesos.)*
2. **Modo `1 = LINEAR_CALIBRATED` (sonda logística por rama o `train_router` conjunto en ~10 s):**
   $$\ell_m = \frac{\langle x_{\text{unit}}, w_m \rangle + b_m}{T_m}, \qquad q_m = \sigma(\ell_m) \in (0, 1)$$
   Si **todos** los candidatos del nivel actual están en modo `1` calibrado conjuntamente, se permite además normalización softmax con clase implícita `prose` ($\ell_{\text{prose}} = 0$):
   $$q_m = \frac{e^{\ell_m}}{1 + \sum_{j} e^{\ell_j}}, \qquad q_{\text{prose}} = \frac{1}{1 + \sum_{j} e^{\ell_j}}$$
   En modo mixto (algunos packs modo `1` + un pack recién enchufado modo `0`), cada pack produce su confianza individual $q_m \in [0, 1]$ mediante su propia función sigmoide calibrada, garantizando **hot-plug 100 % inmediato** sin degradar los packs ya calibrados.

#### Algoritmo Exacto de Recorrido del Tool Tree y Política `top-1` vs `top-2`

Parámetros configurables en `codi_router_config_t`:
- `prose_threshold` ($\tau_{\text{prose}}$): defecto `0.50`
- `multi_branch_tau` ($\tau_{\text{multi}}$): defecto `0.45`
- `multi_branch_ratio` ($\rho_{\text{multi}}$): defecto `0.65`
- `merge_gain` ($\gamma_{\text{merge}}$): defecto `1.00` (combinación convexa $g_1 + g_2 = 1.0$; admite hasta `1.414` para normalización $L_2$)
- `max_active_packs`: defecto `2` (`1` desactiva `top-2`)

**Algoritmo `evaluate_tool_tree_router(x_res, packs, cfg)` (implementado header-only en `include/codi/toolpack.hpp` y compartido por CUDA y CPU):**
1. Si `packs` está vacío $\implies$ retornar `n_selected = 0`, `prose_score = 1.0`.
2. Calcular $\hat{x}$ y $x_{\text{unit}}$ a partir de `x_res[0..D-1]` en `float32`.
3. **Nivel 1 (hijos de la raíz: `parent_branch == ""`):**
   - Evaluar $q_m \in [0, 1]$ para todos los packs raíz.
   - Ordenar descendentemente por `(q_m, priority, pack_id)` $\implies$ $(m_1, q_1), (m_2, q_2), \dots$
   - Calcular `prose_score = 1.0 - q_1` (o $q_{\text{prose}}$ en softmax conjunto).
   - **Corte Prosa:** si $q_1 < \max(\tau_{\text{prose}}, \text{pack}[m_1].\text{threshold\_tau})$ $\implies$ **retornar `n_selected = 0` (PROSA)**.
4. **Selección `top-1` vs `top-2` en el nivel actual:**
   - Candidatos seleccionados inicialmente: `S = [(m_1, q_1)]`.
   - Si `max_k >= 2` y `cfg.max_active_packs >= 2` y existe $m_2$:
     - Condición de orden compuesta:
       $$q_2 \ge \max(\tau_{\text{multi}}, \text{pack}[m_2].\text{threshold\_tau}) \quad \land \quad q_2 \ge \rho_{\text{multi}} \cdot q_1$$
     - Si se cumple: agregar `(m_2, q_2)` a `S`.
5. **Descenso jerárquico (Niveles 2..4, máx. profundidad = 4):**
   - Para cada rama seleccionada `(m, q)` en `S`: si existen packs cargados con `parent_branch == pack[m].branch_name`:
     - Evaluar esos hijos y tomar el mejor hijo `(c_1, q_{c1})`.
     - Si $q_{c1} \ge \max(\tau_{\text{prose}}, \text{pack}[c_1].\text{threshold\_tau})$, sustituir `(m, q)` por `(c_1, q \cdot q_{c1})` y repetir hasta hoja (o máx. profundidad 4).
     - Si ningún hijo supera el umbral: si `m` tiene tensores LoRA (`num_lora_entries > 0`), mantener `m` como fallback; si `m` es nodo puramente interno (`TP_FLAG_IS_INTERNAL_NODE`), descartarlo (si `S` queda vacío, fallback a PROSA).
6. **Cálculo final de pesos de mezcla:**
   - Si $|S| == 1$: `out_pack_ids[0] = m_1`, `out_weights[0] = 1.0f` (sin atenuar!).
   - Si $|S| == 2$:
     $$g_1 = \gamma_{\text{merge}} \cdot \frac{q_1}{q_1 + q_2}, \qquad g_2 = \gamma_{\text{merge}} \cdot \frac{q_2}{q_1 + q_2}$$
     (con $\gamma_{\text{merge}} = 1.0$, $g_1 + g_2 = 1.0$, idéntico a MoLE/JumpLoRA).

---

## 3. Contrato Compartido 1: Formato Binario `.toolpack` (`CODITP01`)

Este contrato conecta **Workstream A** (`include/codi/toolpack.hpp`) y **Workstream B** (`tools/train/toolpack_io.py`). Todos los campos son **little-endian**, POD sin padding implícito y verificados con `static_assert`.

### 3.1 Layout del Archivo (Alineación 16 KB por sección, 256 B por tensor)

```
Offset 0x00000  [Página 0, 16 KB]   CodiToolpackHeader (256 B) + ceros hasta 16384 B
Offset 0x04000  [Sección 1A, 16 KB] Metadata JSON UTF-8 (nombre, herramientas, perfil, origen)
Offset align16K [Sección 1B, 16 KB] CodiToolpackRouterMeta (192 B) + prototype[D] + [router_w[D]] + [neg_prototype[D]]
Offset align16K [Sección 2,  16 KB] CodiToolpackLoraEntry[num_lora_entries] (64 B c/u)
                                    --- FIN DE REGIÓN CUBIERTA POR header_and_dir_sha256 ---
Offset align16K [Sección 3,  16 KB] Pesos LoRA FP16: A_rot [rank, in_f] y B_rot [out_f, rank] (cada tensor alineado a 256 B)
Offset align16K [Sección 4,  16 KB] Trie embebido (opcional): CodiToolpackTrieHeader (32 B) + [CSR] + [JSON UTF-8]
EOF             Pad final a múltiplo de 16384 B (SECTION_ALIGN)
```

### 3.2 Structs Exactos C++20 (`include/codi/toolpack.hpp`) y Python (`struct`)

```cpp
// include/codi/toolpack.hpp — Contrato binario inmutable .toolpack (CODITP01)
#pragma once

#include "codi/format.hpp"
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace codi::tp {

inline constexpr uint8_t  MAGIC[8]                  = {'C','O','D','I','T','P','0','1'};
inline constexpr uint32_t FORMAT_VERSION            = 1;
inline constexpr uint64_t SECTION_ALIGN             = 16384; // 16 KB (Apple Silicon + Linux 4 KB)
inline constexpr uint64_t TENSOR_ALIGN              = 256;   // 256 B (CUDA uint4 + AVX-512)
inline constexpr uint32_t MAX_LOADED_TOOLPACKS      = 64;
inline constexpr uint32_t MAX_ACTIVE_PACKS_PER_SLOT = 4;
inline constexpr uint32_t MAX_LORA_RANK             = 64;
inline constexpr uint32_t MAX_TREE_DEPTH            = 4;

enum ToolpackFlags : uint32_t {
    TP_FLAG_NONE              = 0u,
    TP_FLAG_HADAMARD_ROTATED  = 1u << 0, // A_rot, B_rot y vectores router en espacio Q_res + H_blk
    TP_FLAG_HAS_ROUTER_LINEAR = 1u << 1, // Sección 1B incluye router_w[D] (float32)
    TP_FLAG_HAS_NEG_PROTOTYPE = 1u << 2, // Sección 1B incluye neg_prototype[D] (float32)
    TP_FLAG_HAS_TRIE_CSR      = 1u << 3, // Sección 4 incluye Trie binario CSR
    TP_FLAG_HAS_TRIE_JSON     = 1u << 4, // Sección 4 incluye Trie JSON UTF-8
    TP_FLAG_IS_INTERNAL_NODE  = 1u << 5, // Nodo interno de routing (num_lora_entries puede ser 0)
};

enum class RouterMode : uint32_t {
    COSINE_PROTOTYPE  = 0,
    LINEAR_CALIBRATED = 1,
};

enum class LoraTargetId : uint16_t {
    GDN_IN_QKV   = 0,
    GDN_IN_Z     = 1,
    GDN_OUT_PROJ = 2,
    ATTN_Q_PROJ  = 3,
    ATTN_K_PROJ  = 4,
    ATTN_V_PROJ  = 5,
    ATTN_O_PROJ  = 6,
    MLP_GATE     = 7,
    MLP_UP       = 8,
    MLP_DOWN     = 9,
    GDN_IN_B     = 10,
    GDN_IN_A     = 11,
    COUNT        = 12,
};

// 256 bytes fijos, alineado a 64 B. Python struct: "<8sIIQ4If5I10Q32s32s48s"
struct alignas(64) CodiToolpackHeader {
    uint8_t  magic[8];                     // 0..7     "CODITP01"
    uint32_t version;                      // 8..11    1
    uint32_t flags;                        // 12..15   Bitmask ToolpackFlags
    uint64_t total_file_bytes;             // 16..23   Tamaño exacto del archivo
    uint32_t hidden_size;                  // 24..27   2560
    uint32_t intermediate_size;            // 28..31   9216
    uint32_t num_layers;                   // 32..35   32
    uint32_t lora_rank_max;                // 36..39   ej. 8 o 16
    float    lora_alpha;                   // 40..43   Informativo (escala ya plegada en B_rot)
    uint32_t sign_seed;                    // 44..47   20260924 (debe coincidir con .bacodi si rotado)
    uint32_t had_down_block;               // 48..51   512
    uint32_t had_o_block;                  // 52..55   256
    uint32_t had_out_block;                // 56..59   128
    uint32_t num_lora_entries;             // 60..63   Cantidad de entradas CodiToolpackLoraEntry
    uint64_t metadata_json_off;            // 64..71   Sección 1A (múltiplo 16 KB)
    uint64_t metadata_json_len;            // 72..79
    uint64_t router_off;                   // 80..87   Sección 1B (múltiplo 16 KB)
    uint64_t router_len;                   // 88..95
    uint64_t lora_dir_off;                 // 96..103  Sección 2  (múltiplo 16 KB)
    uint64_t lora_dir_len;                 // 104..111
    uint64_t weights_off;                  // 112..119 Sección 3  (múltiplo 16 KB)
    uint64_t weights_len;                  // 120..127
    uint64_t trie_off;                     // 128..135 Sección 4  (múltiplo 16 KB, 0 si ausente)
    uint64_t trie_len;                     // 136..143
    uint8_t  base_fingerprint_sha256[32];  // 144..175 SHA-256 opcional de Hadamard+manifest del .bacodi (0 = ignorar)
    uint8_t  header_and_dir_sha256[32];    // 176..207 SHA-256 de [0 .. weights_off) con [176..208) en 0
    uint8_t  reserved[48];                 // 208..255 Ceros
};

static_assert(sizeof(CodiToolpackHeader) == 256);
static_assert(alignof(CodiToolpackHeader) == 64);
static_assert(std::is_standard_layout_v<CodiToolpackHeader> && std::is_trivially_copyable_v<CodiToolpackHeader>);
static_assert(offsetof(CodiToolpackHeader, total_file_bytes) == 16);
static_assert(offsetof(CodiToolpackHeader, lora_alpha) == 40);
static_assert(offsetof(CodiToolpackHeader, num_lora_entries) == 60);
static_assert(offsetof(CodiToolpackHeader, metadata_json_off) == 64);
static_assert(offsetof(CodiToolpackHeader, weights_off) == 112);
static_assert(offsetof(CodiToolpackHeader, base_fingerprint_sha256) == 144);
static_assert(offsetof(CodiToolpackHeader, header_and_dir_sha256) == 176);

// 192 bytes fijos al inicio de Sección 1B. Python struct: "<64s64sIIffffII32s"
// Seguido inmediatamente por:
//   float prototype[hidden_size];          // Obligatorio (L2-normalizado en espacio Q_res si rotado)
//   float router_w[hidden_size];           // Solo si (flags & TP_FLAG_HAS_ROUTER_LINEAR)
//   float neg_prototype[hidden_size];      // Solo si (flags & TP_FLAG_HAS_NEG_PROTOTYPE)
struct CodiToolpackRouterMeta {
    char     branch_name[64];              // 0..63    UTF-8 NUL-terminated (ej. "calendar", "devops/git")
    char     parent_branch[64];            // 64..127  "" si hijo directo de raíz
    uint32_t router_mode;                  // 128..131 0=COSINE_PROTOTYPE, 1=LINEAR_CALIBRATED
    uint32_t hidden_size;                  // 132..135 Debe coincidir con header.hidden_size
    float    threshold_tau;                // 136..139 Umbral de activación (0.35 coseno / 0.50 prob)
    float    router_bias;                  // 140..143 Bias lineal (modo 1)
    float    router_temperature;           // 144..147 Temperatura T > 0 (default 1.0 lineal, 0.05 coseno)
    float    neg_weight;                   // 148..151 Penalización neg_prototype (default 0.0)
    uint32_t tree_depth;                   // 152..155 1 = Nivel 1, 2 = Nivel 2, ...
    uint32_t priority;                     // 156..159 Desempate determinista (mayor gana)
    uint8_t  reserved[32];                 // 160..191 Ceros
};

static_assert(sizeof(CodiToolpackRouterMeta) == 192);
static_assert(std::is_standard_layout_v<CodiToolpackRouterMeta> && std::is_trivially_copyable_v<CodiToolpackRouterMeta>);
static_assert(offsetof(CodiToolpackRouterMeta, router_mode) == 128);
static_assert(offsetof(CodiToolpackRouterMeta, threshold_tau) == 136);
static_assert(offsetof(CodiToolpackRouterMeta, tree_depth) == 152);

// 64 bytes fijos por par (A_rot, B_rot) en Sección 2. Python struct: "<4H2I6Q"
struct CodiToolpackLoraEntry {
    uint16_t layer_idx;                    // 0..1     0 .. num_layers - 1
    uint16_t target_id;                    // 2..3     LoraTargetId (0..11)
    uint16_t rank;                         // 4..5     1 .. MAX_LORA_RANK
    uint16_t dtype;                        // 6..7     fmt::Dtype::FP16 (1)
    uint32_t in_features;                  // 8..11    Columnas de A_rot
    uint32_t out_features;                 // 12..15   Filas de B_rot
    uint64_t a_offset;                     // 16..23   Offset absoluto de A_rot [rank, in_f] (256B aligned)
    uint64_t a_bytes;                      // 24..31   rank * in_features * 2
    uint64_t b_offset;                     // 32..39   Offset absoluto de B_rot [out_f, rank] (256B aligned)
    uint64_t b_bytes;                      // 40..47   out_features * rank * 2
    uint64_t a_xxh3_64;                    // 48..55   XXH3-64 de A_rot (0 = omitir si flag test)
    uint64_t b_xxh3_64;                    // 56..63   XXH3-64 de B_rot
};

static_assert(sizeof(CodiToolpackLoraEntry) == 64);
static_assert(std::is_standard_layout_v<CodiToolpackLoraEntry> && std::is_trivially_copyable_v<CodiToolpackLoraEntry>);
static_assert(offsetof(CodiToolpackLoraEntry, a_offset) == 16);
static_assert(offsetof(CodiToolpackLoraEntry, b_offset) == 32);
static_assert(offsetof(CodiToolpackLoraEntry, a_xxh3_64) == 48);

// 32 bytes fijos al inicio de Sección 4. Python struct: "<4I16s"
// Seguido inmediatamente por:
//   uint8_t csr_payload[csr_len];   // Formato TrieSection de format_io.py (si csr_len > 0)
//   char    json_payload[json_len]; // JSON UTF-8 del esquema 3.3 (si json_len > 0)
struct CodiToolpackTrieHeader {
    uint32_t csr_len;                      // 0..3
    uint32_t json_len;                     // 4..7
    uint32_t num_tools;                    // 8..11
    uint32_t flags;                        // 12..15
    uint8_t  reserved[16];                 // 16..31
};

static_assert(sizeof(CodiToolpackTrieHeader) == 32);
static_assert(std::is_standard_layout_v<CodiToolpackTrieHeader> && std::is_trivially_copyable_v<CodiToolpackTrieHeader>);

} // namespace codi::tp
```

### 3.3 Esquema JSON de Metadata (Sección 1A) y Trie Embebido (Sección 4)

**Sección 1A (`metadata_json`):**
```json
{
  "format": "codi_toolpack_v1",
  "branch_name": "calendar",
  "parent_branch": "",
  "description": "Event scheduling and reminder tools",
  "profile": "toolpack_std",
  "base_model": "Qwen/Qwen3.5-4B",
  "codi_k": 4,
  "commit_steps": 1,
  "lora_r": 8,
  "lora_alpha": 8.0,
  "tools": ["create_event", "list_events", "cancel_event"],
  "created_at": "2026-12-22T00:00:00Z"
}
```

**Sección 4 (`json_payload` de Trie embebido):**
```json
{
  "format": "codi_tool_trie_v1",
  "branch_name": "calendar",
  "max_ctx": 8,
  "tools": [
    {"name": "create_event", "parameters": ["title", "start_time", "duration_min"]},
    {"name": "cancel_event", "parameters": ["event_id"]}
  ],
  "sequences": [
    {"tokens": [151657, 198, 27, 1688, 28], "weight": 50}
  ]
}
```

### 3.4 Reglas de Validación en `codi_engine_load_toolpack`
Al cargar un `.toolpack`, el runtime valida estrictamente (y devuelve error descriptivo en `err_buf` si falla):
1. `magic == "CODITP01"`, `version == 1`, `total_file_bytes == file_size`, alineación de secciones a 16 KB y de tensores a 256 B.
2. **SHA-256** sobre `[0 .. weights_off)` (con bytes `[176..208)` en cero) coincide con `header_and_dir_sha256`.
3. **Compatibilidad con el `.bacodi` cargado:**
   - `hidden_size`, `intermediate_size`, `num_layers` coinciden exactamente.
   - `bool(flags & TP_FLAG_HADAMARD_ROTATED) == engine.is_rotated`.
   - Si está rotado: `sign_seed`, `had_down_block`, `had_o_block`, `had_out_block` coinciden con `HadamardCodiMeta` del `.bacodi`.
   - Si `base_fingerprint_sha256` es no-nulo: debe coincidir con el fingerprint del `.bacodi` abierto.
4. Ninguna entrada tiene `layer_idx >= num_layers`, `target_id >= COUNT`, `rank == 0 || rank > MAX_LORA_RANK`, `dtype != FP16` o rango fuera de EOF.
5. `branch_name` no está vacío y no colisiona con otro pack ya cargado (recargar la misma rama requiere `unload` previo o se rechaza con error claro).

---

## 4. Contrato Compartido 2: C ABI (`include/codi/c_api.h`) y Runtime CUDA / CPU

### 4.1 Firmas Exactas a Agregar en `include/codi/c_api.h`

```c
// -----------------------------------------------------------------------------
// Tool Tree Jerárquico — Hot-Plug .toolpack (CODITP01) + Router post-CODI
// -----------------------------------------------------------------------------
#define CODI_MAX_LOADED_TOOLPACKS      64
#define CODI_MAX_ACTIVE_PACKS_PER_SLOT 4

typedef struct codi_toolpack_info {
    uint32_t pack_id;              // ID estable asignado al cargar (1..UINT32_MAX; 0 = inválido)
    uint32_t flags;                // Bitmask codi::tp::ToolpackFlags
    uint32_t lora_rank_max;
    uint32_t num_lora_entries;
    uint32_t router_mode;          // 0 = COSINE_PROTOTYPE, 1 = LINEAR_CALIBRATED
    uint32_t tree_depth;           // 1 = Nivel 1 (hijo de raíz), 2..4 = sub-rama
    float    threshold_tau;
    uint32_t reserved_pad;
    uint64_t file_bytes;
    uint64_t vram_bytes;           // VRAM en GPU o RSS/mmap en CPU
    char     branch_name[64];
    char     parent_branch[64];
    char     path[256];
} codi_toolpack_info_t;

typedef struct codi_router_config {
    float    prose_threshold;      // Defecto: 0.50 (lineal) / 0.35 (coseno puro)
    float    multi_branch_tau;     // Defecto: 0.45 (score mínimo para activar 2da rama)
    float    multi_branch_ratio;   // Defecto: 0.65 (exige q2 >= ratio * q1)
    float    merge_gain;           // Defecto: 1.00 (g1+g2=1.0; hasta 1.414 para norma L2)
    uint32_t max_active_packs;     // Defecto: 2 (1 = solo top-1, 2 = top-2 compuesto)
    uint32_t commit_steps;         // Defecto: 1 (pasos CODI con LoRA tras routing)
    uint32_t reserved[2];
} codi_router_config_t;

// Carga en caliente un archivo .toolpack (CODITP01). Retorna 0 en éxito, -1 en error.
int codi_engine_load_toolpack(codi_engine_t* eng,
                              const char* path,
                              uint32_t* out_pack_id,
                              char* err_buf,
                              size_t err_cap);

// Descarga un .toolpack por pack_id (y lo desvincula de cualquier slot). Retorna 0 en éxito, -1 si no existe.
int codi_engine_unload_toolpack(codi_engine_t* eng, uint32_t pack_id);

// Lista todos los .toolpack cargados actualmente. Si out_infos == NULL, solo escribe *out_count.
int codi_engine_list_toolpacks(codi_engine_t* eng,
                               codi_toolpack_info_t* out_infos,
                               size_t max_infos,
                               size_t* out_count);

// Ejecuta K pasos latentes CODI sobre batch_size slots SIN correr lm_head ni argmax,
// dejando z_{K-1} en ws.x_res[slot_id] listo para codi_engine_route_slot().
int codi_engine_step_codi_batch(codi_engine_t* eng,
                                const uint32_t* slot_ids,
                                size_t batch_size,
                                uint32_t num_steps);

// Evalúa el router jerárquico sobre ws.x_res[slot_id] (read-only, post-CODI z_{K-1}).
// Escribe 0..max_k packs seleccionados en out_pack_ids y pesos en out_weights, y la cantidad en *out_n_selected.
// *out_n_selected == 0 significa PROSA (0 LoRA). Retorna 0 en éxito, -1 en error.
int codi_engine_route_slot(codi_engine_t* eng,
                           uint32_t slot_id,
                           uint32_t* out_pack_ids,
                           float* out_weights,
                           size_t max_k,
                           size_t* out_n_selected);

// Devuelve la confianza del último route_slot() ejecutado en slot_id (para telemetría/Prometheus).
int codi_engine_get_slot_route_confidence(codi_engine_t* eng,
                                          uint32_t slot_id,
                                          float* out_top_confidence,
                                          float* out_prose_score);

// Asigna 0..CODI_MAX_ACTIVE_PACKS_PER_SLOT packs activos y sus pesos a un slot específico.
// Compatible con Concurrencia Nivel 2: cada slot puede tener distintos packs o 0 packs simultáneamente.
// Nota: codi_engine_reset_slot() siempre limpia el slot a n_packs = 0.
int codi_engine_set_slot_toolpacks(codi_engine_t* eng,
                                   uint32_t slot_id,
                                   const uint32_t* pack_ids,
                                   const float* weights,
                                   size_t n_packs);

// Configura o consulta los umbrales del router en tiempo de ejecución.
int codi_engine_set_router_config(codi_engine_t* eng, const codi_router_config_t* cfg);
int codi_engine_get_router_config(codi_engine_t* eng, codi_router_config_t* out_cfg);

// Copia el Trie JSON embebido del pack_id en out_buf (si out_buf == NULL o buf_cap == 0, retorna el tamaño requerido).
size_t codi_engine_get_toolpack_trie_json(codi_engine_t* eng,
                                          uint32_t pack_id,
                                          char* out_buf,
                                          size_t buf_cap);
```

### 4.2 Diseño del Backend CUDA (`src/engine_cuda.cpp` + `kernels/cuda/sk_lora_toolpack.cu`)

> **Recordatorio de build:** `libcodi.so` enlaza `src/codi_c_api.cpp` + `src/engine_cuda.cpp` + `kernels/cuda/*.cu` vía `CMakeLists.txt` con `-Wall -Wextra -Werror` y `--ptxas-options=-v` (auditoría estricta de **0 bytes spill stores / 0 bytes spill loads**).

#### Estructuras GPU y Tabla de Indirección (cero re-captura de CUDA Graph en hot-plug)
```cpp
// En kernels/cuda/common.cuh:
struct LoraMatrixPairGpu {
    const __half* A;       // [rank, in_f] FP16 row-major (256B aligned; nullptr si ausente)
    const __half* B_T;     // [rank, out_f] FP16 col-major transpuesto al cargar! (100% coalesced!)
    uint16_t      rank;    // 0 si no existe para esta (pack, layer, target)
    uint16_t      pad;
    uint32_t      in_f;
    uint32_t      out_f;
    uint32_t      dst_off; // Offset base en proj_buf/ab_buf (0 para salidas a x_res)
};

struct SlotLoraDescGpu {
    uint32_t n_packs;                                   // 0..4
    uint32_t pack_slot[CODI_MAX_ACTIVE_PACKS_PER_SLOT]; // Índice interno 0..63 en d_pack_table
    float    weight[CODI_MAX_ACTIVE_PACKS_PER_SLOT];    // g_p
};
```

1. **Al iniciar `Engine::Impl::init_gpu`:**
   - Alojar `ws.d_pack_table` (`64 * num_layers * 12 * sizeof(LoraMatrixPairGpu)` $\approx$ 768 KB para 32 capas, inicializado en 0).
   - Alojar `ws.d_lora_mid_b` (`kPrefillTile * 4 * 64 * sizeof(float)` = **16 KB**).
   - Alojar `ws.d_slot_lora` (`kMaxSupportedSlots * sizeof(SlotLoraDescGpu)` = **1.1 KB**, inicializado en 0).
2. **Al ejecutar `load_toolpack(path)`:**
   - Parsear y verificar SHA-256 + compatibilidad en CPU mediante `codi::tp::ToolpackFile` (`include/codi/toolpack.hpp`).
   - Asignar un `pack_slot` libre en `0..63` y un `pack_id` monotónico (`next_pack_id++`).
   - Subir en un único bloque contiguo `cudaMalloc` los tensores `A_rot` (row-major `[rank, in_f]`) y transponer `B_rot` `[out_f, rank]` $\to$ `B_T` `[rank, out_f]` (en host o en GPU vía `k_transpose_fp16`, < 0.2 ms para 7 MB!).
   - Copiar los `LoraMatrixPairGpu` del `pack_slot` a `ws.d_pack_table` y actualizar la máscara por capa `uint64_t lora_active_layer_mask` (si la máscara creció, invalidar únicamente los grafos `*_lora` para que incluyan las nuevas capas).
   - Mantener en host `prototype`, `router_w`, `neg_prototype` y `trie_json` para `route_slot` (< 0.02 ms) y `get_toolpack_trie_json`.
3. **Al ejecutar `set_slot_toolpacks(slot_id, pack_ids, weights, n_packs)`:**
   - Actualizar `host_slot_lora[slot_id]` y copiar **36 bytes** a `ws.d_slot_lora + slot_id` vía `cudaMemcpyAsync`. **No destruye ningún CUDA Graph.**
4. **Cero overhead cuando `n_packs == 0`:**
   - Antes de lanzar `decode_step_graph`, `decode_batch` o `verify_tokens`: revisar `bool any_lora = ...` sobre los slots participantes (en host, O(B)).
   - Si `!any_lora`: lanzar los grafos base originales (`decode_graph_exec`, `decode_batch_graph_execs[B]`, `verify_graph_execs[M]`). **Literalmente 0 kernels LoRA lanzados, 0.000 ms de overhead.**
   - Si `any_lora`: lanzar el grafo gemelo `decode_graph_lora_exec`, `decode_batch_graph_lora_execs[B]` o `verify_graph_lora_execs[M]`. Estos grafos solo inyectan llamadas a `launch_lora_apply_batch` en las capas donde `(lora_active_layer_mask & (1ULL << l)) != 0`!
5. **Especificación de los 2 Kernels Zero-Spill (`kernels/cuda/sk_lora_toolpack.cu`):**
   - `launch_lora_apply_batch(d_x, x_stride, d_y, y_stride, d_pack_table, d_slot_lora, d_slot_ids_or_null, d_lora_mid_b, num_layers, layer_idx, target_id, out_f, in_f, had_down_block, batch_m, stream)`:
     - **Kernel A (`k_lora_stage_a_batch`):**
       - Grid: `dim3(max_rank_for_target, 4, batch_m)` (donde `max_rank_for_target` es el máximo rank cargado para esa `(layer, target)` o `max_loaded_rank`, acotado $\le 64$); Block: `256` threads (8 warps).
       - `uint32_t sid = d_slot_ids_or_null ? d_slot_ids_or_null[b] : 0u;`
       - Lee `SlotLoraDescGpu desc = d_slot_lora[sid]`. Si `p >= desc.n_packs`, `return;`.
       - Lee `LoraMatrixPairGpu e = d_pack_table[(desc.pack_slot[p] * num_layers + layer_idx) * 12 + target_id]`. Si `r >= e.rank || e.A == nullptr`, `return;`.
       - Acumula `dot(e.A[r, :], d_x[b, :])` con cargas vectorizadas `float4`/`uint4` en FP32, reduce con `warp_reduce_sum` + `__shared__ float s_w[8]`, escribe `d_lora_mid_b[(b * 4 + p) * 64 + r]`.
       - **Presión de registros:** ~22–26 regs/thread, **0 spills**.
     - **Kernel B (`k_lora_stage_b_batch`):**
       - Grid: `dim3((out_f + 255) / 256, batch_m)`; Block: `256` threads.
       - `int row = blockIdx.x * 256 + threadIdx.x; if (row >= out_f) return;`
       - `uint32_t sid = d_slot_ids_or_null ? d_slot_ids_or_null[b] : 0u;`
       - Lee `SlotLoraDescGpu desc = d_slot_lora[sid]`. Si `desc.n_packs == 0`, `return;`.
       - Bucle `for (uint32_t p = 0; p < desc.n_packs; ++p)`: lee `e`, si `e.B_T != nullptr`, acumula `acc += desc.weight[p] * sum_{r=0}^{e.rank-1} __half2float(e.B_T[r * out_f + row]) * d_lora_mid_b[(b * 4 + p) * 64 + r]`. *(Todas las lecturas de `e.B_T` en el warp son 100 % coalesced consecutivas!)*
       - Calcula `dst_row`:
         - Si `target_id == MLP_GATE && had_down_block > 0`: `dst_row = (row / had_down_block) * (2 * had_down_block) + (row % had_down_block)`.
         - Si `target_id == MLP_UP && had_down_block > 0`: `dst_row = (row / had_down_block) * (2 * had_down_block) + had_down_block + (row % had_down_block)`.
         - En otro caso: `dst_row = e.dst_off + row`.
       - `d_y[static_cast<size_t>(b) * y_stride + dst_row] += acc;`
       - **Presión de registros:** ~20–24 regs/thread, **0 spills**.
6. **Sitios de inyección en `enqueue_all_layers_slot`, `enqueue_layers_chunk_device_slot` (para `verify_tokens`) y `enqueue_all_layers_multislot`:**
   - **GDN:** tras `w_qkvz` (`GDN_IN_QKV` sobre `proj_buf[0..]`, `GDN_IN_Z` sobre `proj_buf[conv_dim..]`), tras `w_ab` (`GDN_IN_B`, `GDN_IN_A` sobre `ab_buf`), y tras `w_out` (`GDN_OUT_PROJ` sobre `x_res`).
   - **Full-Attn:** tras `w_qkvg` (`ATTN_Q_PROJ`, `ATTN_K_PROJ`, `ATTN_V_PROJ` sobre `proj_buf`), y tras `w_o` (`ATTN_O_PROJ` sobre `x_res`).
   - **MLP:** tras `w_gate_up` (`MLP_GATE`, `MLP_UP` con intercalado `had_down_block` sobre `proj_buf`), y tras `w_down` (`MLP_DOWN` sobre `x_res`).
   - **Verificación especulativa (`verify_tokens`) + Prefix KV Zero-Copy:**
     - `verify_tokens` guarda `proj_buf_b` (ya con el delta LoRA de `GDN_IN_QKV`/`GDN_IN_Z` sumado!) en `bak_qkvz`, por lo que el rollback GDN de `< 0.4 ms` es **100 % exacto** con cualquier ToolPack activo.
     - Prefix KV Zero-Copy no se modifica (es 100 % ortogonal).
7. **Implementación de `route_slot(slot_id)` en CUDA:**
   - Copia `ws.x_res + slot_id * D` (10 KB) D2H en `stream` + `cudaStreamSynchronize(stream)` (~3 $\mu$s) y ejecuta `codi::tp::evaluate_tool_tree_router(...)` en CPU (~12 $\mu$s). Total: **< 0.02 ms**, paridad bit-exacta garantizada con el backend CPU.
8. **Hibernación (`hibernate` / `wake`):**
   - `hibernate()` guarda la lista de rutas de packs cargados y libera sus buffers GPU; `wake()` los recarga automáticamente manteniendo sus `pack_id` originales.

### 4.3 Diseño del Backend CPU (`src/engine_cpu.cpp`)

> **Recordatorio de build:** `libcodi_cpu.so` compila `src/bacodi_mmap.cpp` + `src/engine_cpu.cpp` directamente (no enlaza `codi_c_api.cpp`), vía `python3 tools/build_cpu.py --all-targets` (`native` AVX-512, `avx2` AVX2+F16C, `scalar`), con `-Wall -Wextra -Werror`.

- Cada `.toolpack` se abre zero-copy vía `codi::tp::ToolpackFile` (`mmap` read-only) en `CpuEngine`.
- `slot_lora[max_slots]` almacena `SlotLoraDesc` por slot (reseteado a `n_packs = 0` en `reset_slot`).
- Helper `apply_slot_lora(slot_id, layer_idx, target_id, x_in, y_out)`:
  - Retorno inmediato si `slot_lora[slot_id].n_packs == 0` (0 ns en Prosa).
  - **Stage A:** para cada pack activo `p` con entrada `(layer_idx, target_id)`, calcula `mid[p][r] = dot_fp16_f32(A_row, x_in, in_f)` usando instrucciones SIMD de la ISA compilada (`_mm512_cvtph_ps` en AVX-512, `_mm256_cvtph_ps` en AVX2+F16C, `fp16_to_f32_scalar` en Scalar).
  - **Stage B:** si `out_f >= 2048`, distribuye filas con `pool.dispatch`; si `out_f < 2048`, ejecuta inline. Acumula `y_out[dst_row] += weight[p] * dot_fp16_f32(B_row, mid[p], rank)` respetando el intercalado `had_down_block` para `MLP_GATE` / `MLP_UP`.
- `step_codi_batch`, `route_slot`, `set_slot_toolpacks`, `load_toolpack`, `unload_toolpack`, `list_toolpacks`, `get_slot_route_confidence`, `set/get_router_config`, `get_toolpack_trie_json` se exportan al final de `src/engine_cpu.cpp` en el bloque `extern "C"`.
- **Nota sobre Vulkan/Metal:** `engine_vulkan.cpp` y `engine_metal.mm` no se modifican en esta fase; `CodiRuntime` detecta dinámicamente la presencia de `codi_engine_load_toolpack` vía `hasattr(lib, ...)`, garantizando cero regresiones.

---

## 5. Cambios en `tools/train/` (Base Congelada + Entrenador ToolPack + Router)

> **Regla absoluta:** Todos los scripts en `tools/train/` deben ser **100 % agnósticos del dominio**, **sin system prompt por defecto** (`DEFAULT_SHORT_SYSTEM = ""`) y con progreso numérico lineal `@@TP` obligatorio en todas las etapas.

### 5.1 `tools/train/toolpack_io.py` (Lector/Escritor Binario `CODITP01`)
Implementa la especificación de la Sección 3 en Python puro (`struct`, `hashlib`, `mmap`, `xxhash`, `numpy`):
- `ToolpackWriter`:
  - `set_router(branch_name, prototype, *, parent_branch="", router_mode=0, threshold_tau=0.35, router_w=None, router_bias=0.0, router_temperature=1.0, neg_prototype=None, neg_weight=0.0, tree_depth=1, priority=0)`
  - `add_lora_pair(layer_idx, target_id, a_rot_fp16, b_rot_fp16)` (valida contiguidad FP16 `<f2` y formas `[r, in_f]`, `[out_f, r]`).
  - `set_trie(trie_json_dict, csr_bytes=b"")`
  - `write(out_path) -> CodiToolpackHeader` (alinea secciones a 16 KB, tensores a 256 B, computa XXH3-64 por tensor y SHA-256 sobre `[0..weights_off)`).
- `ToolpackFile`: lector `mmap` con validación SHA-256 y XXH3-64, lectura de `header`, `metadata`, `router`, `lora_entries`, `get_lora_pair(layer, target)`, `trie_json`.
- `update_toolpack_router(path, *, router_w, router_bias, router_temperature, threshold_tau, router_mode=1)`: reescribe **únicamente** Sección 1B + `header_and_dir_sha256` copiando Sección 3 (pesos LoRA) y Sección 4 (Trie) byte-a-byte sin alterarlos!
- `compute_base_fingerprint(bacodi_path) -> bytes`: SHA-256 de `HadamardCodiMeta + sign_bitmask + h_outer + gamma_final + geometry JSON`.

### 5.2 `tools/train/prepare_base.py` (`codi_train.py prepare-base`)
Prepara el modelo base `Qwen3.5-4B` limpio y congelado:
- **Flags:** `--base Qwen/Qwen3.5-4B`, `--output <dir>`, `--profiles w4_lm8_g32,e8_mlp_w3_gdn`, `--vocab-max 49152` (default amplio para cubrir prosa general + futuros identificadores/parámetros de herramientas sin re-exportar!), `--codi-steps 4` (si `--data <corpus_codi_neutro>` se provee, entrena un LoRA CODI liviano genérico y lo fusiona en `base_merged/`; si se omite `--data`, exporta el base directamente), `--no-prefix-snapshot` (default: `True` — **0 system prompt, 0 `<tools>`**), `--device cuda:0`.
- **Vocabulario activo protegido (`_build_general_active_vocab`):** incluye obligatoriamente los 256 bytes, todos los special tokens, sintaxis `<tool_call>`, `</tool_call>`, `<function=`, `</function>`, `<parameter=`, `</parameter>`, puntuación JSON/YAML/código, dígitos, y los top-`vocab_max` tokens de un muestreo balanceado del vocabulario BPE (priorizando tokens más cortos/frecuentes del tokenizer para máxima cobertura de futuros ToolPacks).
- **Salida:**
  - `<output>/base_merged/` (modelo HF BF16 congelado, o symlink/referencia a `--base` si no hubo pre-tuning)
  - `<output>/base-<profile>.bacodi`
  - `<output>/base_meta.json` (con `base_fingerprint_sha256`, `sign_seed`, `had_down_block`, `had_o_block`, `had_out_block`, `codi_k`, `active_vocab_size`).

### 5.3 `tools/train/train_toolpack.py` (`codi_train.py toolpack` y `codi_train.py router`)

#### A. Entrenador de 1 Rama (`train_toolpack(cfg: ToolpackTrainConfig) -> Path`)
- **Entradas:**
  - `--base <hf_o_base_merged>` + `--bacodi <base.bacodi>`
  - `--branch <nombre>` (ej. `"calendar"` o `"devops/git"`), opcional `--parent <rama_padre>`
  - `--data <corpus_rama.jsonl>` (Format A o Format B; `bake_tools=True` por defecto, `short_system=""` siempre!)
  - `--negatives <corpus_prosa_negativos.jsonl>` (opcional; si falta, usa los ejemplos `kind == "prose"` del propio `--data`)
  - `--profile toolpack_std` (`toolpack_lite | toolpack_std | toolpack_all_mid | toolpack_full`)
  - `--lora-r 8`, `--lora-alpha 8`, `--epochs 3`, `--lr 3e-4`, `--commit-steps 1`, `--output <rama>.toolpack`
- **Etapas (con `@@TP pasos=preparar,extraer_latentes,entrenar_lora,calibrar_router,rotar_exportar`):**
  1. **`preparar`:** lee `HadamardCodiSection`, `active_vocab`, `codi_k` y `base_fingerprint_sha256` del `.bacodi` base. Carga splits train/val sin `<tools>` ni system prompt. Verifica cobertura 100 % de tokens de completion en `active_vocab` (advierte si algún token OOV requiere descomposición).
  2. **`extraer_latentes`:** sobre el modelo base congelado (`torch.no_grad()`), corre `prefill(user_turn)` + `K` pasos CODI y captura la salida pre-norma final de `backbone.layers[-1]` ($z_{K-1} \in \mathbb{R}^D$) para todos los positivos y negativos (reportando `hecho=i total=N unidad=ejemplos`).
  3. **`entrenar_lora`:** adjunta PEFT `LoraConfig` **exclusivamente** a las capas y `target_modules` del perfil elegido (`layers_to_transform=list(range(L//2, L))` para `toolpack_std`/`toolpack_lite`). En cada micro-paso:
     - Ejecuta `prefill + K pasos CODI` con `with model.disable_adapter(), torch.no_grad():` obteniendo `(kv_base, z_{K-1})` idénticos a inferencia.
     - Clona el cache como hojas `detach()` y corre `commit_steps` pasos latentes (`inputs_embeds = norm(z_{K-1})`) + completion teacher-forcing con el adapter **habilitado** (`torch.enable_grad()`), optimizando cross-entropy ponderada (`function_weight=4.0`, `per_example_norm=True`) con `AdamW` + cosine LR.
     - Incluye 10–15 % de ejemplos negativos/prosa en el entrenamiento para que el adapter no fuerce `<tool_call>` ante falsos positivos marginales.
     - Reporta `hecho=step total=total_steps unidad=pasos` en cada paso.
  4. **`calibrar_router`:** sobre los $z_{K-1}$ extraídos en Etapa 2:
     - Calcula prototipo positivo $\hat{p}_m = \operatorname{L2Norm}(\operatorname{mean}(\hat{z}_{\text{pos}}))$ y negativo $\hat{p}_{m,\text{neg}} = \operatorname{L2Norm}(\operatorname{mean}(\hat{z}_{\text{neg}}))$.
     - Ajusta regresión logística binaria L2 ($\lambda = 10^{-2}$, L-BFGS en PyTorch FP32, < 1 s) sobre $x_{\text{unit}}$ para obtener $(w_m, b_m)$ y busca `threshold_tau` óptimo en validación (max F1 con tasa de falsos positivos en prosa $< 1\,\%$).
     - Rota $\hat{p}_m$, $\hat{p}_{m,\text{neg}}$ y $w_m$ en FP64 mediante `apply_q_res(..., transpose=False)` si el `.bacodi` está rotado.
  5. **`rotar_exportar`:**
     - Toma `g_in` y `g_mlp` en FP64 del modelo base congelado.
     - Rota cada par `(A, B)` en FP64 según la Tabla Maestra de la Sección 2.2, aplica balanceo de norma Frobenius $c$ y convierte a `FP16`.
     - Construye el `ToolSpecTrie` de esta rama a partir de las completions `<tool_call>` del corpus de la rama (cero dependencia de un prompt `<tools>`) y lo serializa a JSON (+ CSR opcional).
     - Escribe `<rama>.toolpack` vía `ToolpackWriter` y ejecuta un **test automático de paridad de rotación** sobre 1 capa GDN + 1 capa Full-Attn + 1 capa MLP verificando error máximo `< 2e-3` respecto a la capa sin rotar!

#### B. Calibrador Conjunto del Router (`train_router(cfg: RouterTrainConfig)`)
- **Subcomando:** `codi_train.py router --base <hf> --bacodi <base.bacodi> --toolpacks <dir_o_lista> --data <val_multirama.jsonl>`
- **Duración:** ~10 segundos (0 entrenamiento de LoRAs).
- **Procedimiento:**
  1. Extrae $z_{K-1}$ (una sola pasada `no_grad` en el modelo base congelado) sobre los ejemplos etiquetados con `branch` (`"prose"`, `"branch_0"`, ..., `"branch_{N-1}"`).
  2. Por cada nivel del árbol (raíz y cada padre con hijos), ajusta un clasificador lineal multinomial (cross-entropy con clase `prose` anclada en logit 0 + regularización L2 + *temperature scaling* en validación).
  3. Rota cada fila $w_m$ por $Q_{\text{res}}$ y actualiza in-place la Sección 1B de cada `.toolpack` mediante `update_toolpack_router(...)` sin tocar sus pesos LoRA.
  4. Imprime matriz de confusión, precisión en prosa, accuracy `top-1` y recall en órdenes compuestas `top-2`.

### 5.4 Nuevos Subcomandos en `tools/train/codi_train.py`
Agregar 3 subcomandos conservando 100 % los existentes (`inspect`, `train`, `export`, `mtp`, `all`):
- `codi_train.py prepare-base [--config ...] [--base ...] [--output ...] [--profiles ...] [--vocab-max 49152] [--codi-steps 4]`
- `codi_train.py toolpack [--config ...] --base ... --bacodi ... --branch ... --data ... --output ... [--profile toolpack_std] [--lora-r 8] [--negatives ...]`
- `codi_train.py router [--config ...] --base ... --bacodi ... --toolpacks ... --data ...`

---

## 6. Runtime Python, Servidor HTTP, Prometheus, Web UI y CLI

### 6.1 `python/codi_runtime/engine.py` y `__init__.py`
Nuevos tipos públicos exportados en `codi_runtime`:
```python
@dataclass
class ToolpackInfo:
    pack_id: int
    branch_name: str
    parent_branch: str
    path: str
    flags: int
    lora_rank_max: int
    num_lora_entries: int
    router_mode: int
    tree_depth: int
    threshold_tau: float
    file_bytes: int
    vram_bytes: int
    has_trie: bool = False
    status: str = "loaded"

@dataclass
class RoutedPack:
    pack_id: int
    name: str
    weight: float

@dataclass
class RouteDecision:
    packs: list[RoutedPack]
    confidence: float
    prose_score: float

@dataclass
class RouterConfig:
    prose_threshold: float = 0.50
    multi_branch_tau: float = 0.45
    multi_branch_ratio: float = 0.65
    merge_gain: float = 1.00
    max_active_packs: int = 2
    commit_steps: int = 1
```
Cambios en `CodiRuntime`:
- Parámetro opcional `toolpacks: list[str | Path] | None = None` en `__init__` (los carga al iniciar).
- En `_bind_signatures`, enlaza opcionalmente (`if hasattr(L, ...):`) todas las funciones C ABI de la Sección 4.1 y define `self.has_toolpacks: bool`.
- Métodos públicos: `load_toolpack(path)`, `unload_toolpack(pack_id)`, `list_toolpacks()`, `step_codi_batch(slot_ids, num_steps=None)`, `route_slot(slot_id, max_k=2) -> RouteDecision`, `set_slot_toolpacks(slot_id, pack_ids, weights)`, `set_router_config(cfg)`, `get_router_config() -> RouterConfig`.
- **Gestión de Tries por rama:** al cargar un `.toolpack`, extrae el JSON vía `codi_engine_get_toolpack_trie_json` y construye `ToolSpecTrie.from_json_spec(tok, trie_json, eos_id=...)` guardado en `self._pack_tries[pack_id]`. `get_trie_for_packs(pack_ids, weights)` devuelve `None` (Prosa), el Trie de la rama (`top-1`) o la unión ponderada cacheada (`top-2`).
- **Modo `--mock` completo:** mantiene un registro en memoria `self._mock_packs: dict[int, ToolpackInfo]` (acepta tanto archivos `.toolpack` reales como rutas virtuales `mock://<branch_name>` o archivos `.toolpack` mínimos de test!) y simula `route_slot` de forma determinista para cubrir `prose`, `top-1` y `top-2` (ej. prompts que mencionan dos dominios simultáneamente activan `top-2` con pesos `[0.58, 0.42]`).

### 6.2 `python/codi_runtime/scheduler.py`
- En `GenerationResult`: agregar `routed_packs: list[dict[str, Any]] = field(default_factory=list)` y `router_confidence: float = 0.0`.
- En `GenerationResult.metrics_dict()`: agregar `"routed_packs": [{"name": p["name"], "weight": round(float(p["weight"]), 4)} for p in self.routed_packs]` y `"router_confidence": round(float(self.router_confidence), 4)`.
- En `_loop()` (fase de admisión de `admitted_slots`):
  - **Si no hay `.toolpack`s cargados (`not self.runtime.has_loaded_toolpacks()`):** mantener exactamente el camino actual `run_codi_batch(slot_ids)` (100 % retrocompatible).
  - **Si hay `.toolpack`s cargados:**
    1. `self.runtime.step_codi_batch(slot_ids)` (corre $K$ pasos CODI en modelo base congelado).
    2. Para cada `slot` en `admitted_slots`:
       - `dec = self.runtime.route_slot(slot.slot_id, max_k=self.runtime.get_router_config().max_active_packs)`
       - `self.runtime.set_slot_toolpacks(slot.slot_id, [p.pack_id for p in dec.packs], [p.weight for p in dec.packs])`
       - `slot.routed_packs = [{"pack_id": p.pack_id, "name": p.name, "weight": p.weight} for p in dec.packs]`
       - `slot.router_confidence = dec.confidence`
       - `slot.active_trie = self.runtime.get_trie_for_packs([p.pack_id for p in dec.packs], [p.weight for p in dec.packs])`
       - `self.metrics.observe_tooltree_route(dec)`
    3. Agrupar en `prose_slots` (`len(routed_packs) == 0`) y `tool_slots` (`len(routed_packs) > 0`):
       - `prose_slots`: `run_codi_batch(prose_ids, num_steps=0)` (0 pasos extra).
       - `tool_slots`: `run_codi_batch(tool_ids, num_steps=commit_steps)` (default `1` paso commit con LoRA).
    4. En especulación single-slot (paso 3 del loop): usar `slot.active_trie` si está definido; si es `None` (Prosa), usar MTP si está disponible.

### 6.3 `python/codi_runtime/metrics.py` (Nuevas Métricas Prometheus)
Agregar exactamente las 4 métricas solicitadas (más el gauge auxiliar `_last` para la UI):
- `codi_tooltree_routes_total{branch="<branch_name|prose>"}` (`counter`):
  - Si 0 packs $\implies$ incrementa `branch="prose"`.
  - Si 1 o 2 packs $\implies$ incrementa `branch=p.name` por cada pack activado (cardinalidad acotada $O(N+1)$, nunca $O(N^2)$).
- `codi_tooltree_router_confidence` (`histogram`, buckets `(0.1, 0.25, 0.4, 0.5, 0.65, 0.8, 0.9, 0.95, 0.99)`): observa `decision.confidence` en cada turno ruteado.
- `codi_tooltree_loaded_packs` (`gauge`): cantidad actual de `.toolpack`s cargados (actualizado en `load_toolpack` / `unload_toolpack` y al inicializar scheduler).
- `codi_tooltree_multi_branch_total` (`counter`): incrementado cada vez que `len(decision.packs) >= 2` (`top-2`).

En `snapshot_dict()`, añadir la clave `"tooltree"`:
```json
"tooltree": {
  "loaded_packs": 2,
  "routes_total": {"prose": 12, "calendar": 5, "email": 4},
  "multi_branch_total": 2,
  "router_confidence_p50": 0.91,
  "router_confidence_last": 0.94
}
```

### 6.4 `examples/codi_server/server.py` (Endpoints REST + CLI)
- Actualizar `_send_cors_headers()`: `"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"`.
- Implementar `do_DELETE(self)` en `CodiRequestHandler`.
- Agregar argumento CLI `--toolpack <path>` (`action="append"`, default `[]`, repetible) para pre-cargar `.toolpack`s al arrancar.
- Endpoints protegidos por `_check_auth()`:
  - **`GET /v1/toolpacks`** $\to$ `200 OK`:
    ```json
    {
      "object": "list",
      "count": 2,
      "router_config": {
        "prose_threshold": 0.5,
        "multi_branch_tau": 0.45,
        "multi_branch_ratio": 0.65,
        "merge_gain": 1.0,
        "max_active_packs": 2,
        "commit_steps": 1
      },
      "data": [
        {
          "pack_id": 1,
          "branch_name": "calendar",
          "parent_branch": "",
          "path": "/models/toolpacks/calendar.toolpack",
          "file_bytes": 7700480,
          "vram_bytes": 7700480,
          "lora_rank_max": 8,
          "num_lora_entries": 36,
          "router_mode": 1,
          "tree_depth": 1,
          "threshold_tau": 0.5,
          "has_trie": true,
          "status": "loaded"
        }
      ]
    }
    ```
  - **`POST /v1/toolpacks/load`** — Request `{"path": "/ruta/rama.toolpack"}` $\to$ `200 OK`:
    ```json
    {
      "status": "loaded",
      "toolpack": { "pack_id": 1, "branch_name": "calendar", "...": "..." }
    }
    ```
    Errores: `400` si falta `path`, `404` si el archivo no existe, `422` si la cabecera/SHA-256/geometría es inválida o la rama ya está cargada. Actualiza `metrics.set_tooltree_loaded_packs(len(list_toolpacks()))`.
  - **`DELETE /v1/toolpacks/{id}`** $\to$ `200 OK`:
    ```json
    { "status": "unloaded", "pack_id": 1 }
    ```
    Errores: `400` si `{id}` no es entero positivo, `404` si `pack_id` no existe. Actualiza `metrics.set_tooltree_loaded_packs(...)`.
  - **`POST /v1/chat/completions`**: sin cambios en request; tanto en respuesta JSON como en el chunk SSE final, `codi_metrics` incluye automáticamente `"routed_packs": [{"name": "...", "weight": 1.0}]` y `"router_confidence": 0.94`.

### 6.5 `examples/codi_server/static/index.html` (Panel Tool Tree en Vivo)
- En el panel lateral `<aside class="panel">`, agregar un bloque **Tool Tree (Hot-Plug)** entre Hidden States y `/metrics`:
  - Cabecera con título `Tool Tree (Hot-Plug)` y badge `Packs: N` + `Multi: M`.
  - Formulario compacto inline: `<input id="toolpackPathInput" placeholder="/ruta/rama.toolpack">` + botón `[+ Cargar]` (`POST /v1/toolpacks/load`) con feedback de estado/error.
  - Lista en vivo (actualizada en `pollTelemetry()` vía `GET /v1/toolpacks`): muestra por cada pack `branch_name` (indentado si tiene `parent_branch`), rango `r`, tamaño en MiB, estado `loaded`, y botón `[×]` (`DELETE /v1/toolpacks/{id}`).
- En `appendMessage()` y en la finalización de streaming/non-streaming de `sendChat()`:
  - Renderizar un **badge de ruta** en `.msg-badges` usando `metrics.routed_packs` y `metrics.router_confidence`:
    - Vacío (`[]`): `<span class="badge">ROUTE <strong>PROSA</strong></span>`
    - 1 pack: `<span class="badge amber">ROUTE <strong>{name} ({weight})</strong></span>`
    - 2 packs: `<span class="badge amber">MULTI <strong>{n1} ({w1}) + {n2} ({w2})</strong></span>`

### 6.6 `examples/codi_cli.py`
- Agregar flags en `build_arg_parser()`:
  - `--toolpack <path>` (`action="append"`, default `[]`, repetible):
    - En modo local (`--model` / `--mock`): pasa `toolpacks=args.toolpack` a `CodiRuntime(...)`.
    - En modo remoto (`--url`): llama a `POST /v1/toolpacks/load` para cada ruta antes de ejecutar el prompt/REPL (ignorando limpiamente si ya estaba cargada).
  - `--show-route` (`action="store_true"`): imprime en `stderr` tras cada respuesta la ruta elegida por el router tras CODI $z_{K-1}$:
    - `[route] PROSA (0 LoRA) | conf=0.92`
    - `[route] calendar (w=1.00) | conf=0.96`
    - `[route] calendar (w=0.58) + email (w=0.42) [top-2] | conf=0.84`
- En REPL interactivo: agregar comando `/toolpacks` que lista los packs cargados (remoto vía `GET /v1/toolpacks` o local vía `runtime.list_toolpacks()`).

---

## 7. Plan de Implementación en 3 Workstreams Paralelos (`Gemini Neon Medium`)

Los 3 workstreams tienen **frontera de archivos 100 % disjunta** y comparten únicamente los contratos congelados de las **Secciones 3, 4 y 6.4**. Pueden ejecutarse en paralelo total sin colisiones de merge.

### 7.1 Matriz de Propiedad de Archivos (100 % Disjunta)

| Workstream | Archivos NUEVOS | Archivos MODIFICADOS | Prohibido tocar |
|---|---|---|---|
| **A — Core C ABI + CUDA + CPU** | `include/codi/toolpack.hpp`<br>`kernels/cuda/sk_lora_toolpack.cu`<br>`tests/test_toolpack_runtime.py` | `include/codi/c_api.h`<br>`src/codi_c_api.cpp`<br>`kernels/cuda/common.cuh`<br>`CMakeLists.txt`<br>`src/engine_cuda.cpp`<br>`src/engine_cpu.cpp` | `tools/train/*`<br>`python/codi_runtime/*`<br>`examples/*` |
| **B — Entrenador ToolPacks + Router + Base** | `tools/train/toolpack_io.py`<br>`tools/train/prepare_base.py`<br>`tools/train/train_toolpack.py`<br>`tests/test_train_toolpack.py` | `tools/train/codi_train.py` | `include/*`, `src/*`, `kernels/*`<br>`CMakeLists.txt`<br>`python/codi_runtime/*`<br>`examples/*` |
| **C — Runtime Python + Server + Web UI + CLI** | *(ninguno)* | `python/codi_runtime/engine.py`<br>`python/codi_runtime/scheduler.py`<br>`python/codi_runtime/metrics.py`<br>`python/codi_runtime/__init__.py`<br>`examples/codi_server/server.py`<br>`examples/codi_server/static/index.html`<br>`examples/codi_cli.py`<br>`tests/test_server_cli.py` | `include/*`, `src/*`, `kernels/*`<br>`CMakeLists.txt`<br>`tools/train/*` |

---

### 7.2 Especificación Ejecutable por Workstream

#### Workstream A: Core C ABI + CUDA + CPU
1. Crear `include/codi/toolpack.hpp` con:
   - Todos los structs POD exactos y `static_assert` de la Sección 3.2.
   - `ToolpackFile` (cargador `mmap` con validación SHA-256 sin dependencias externas — reutilizando la clase `Sha256` local o inline — y verificación de offsets/alineación).
   - `evaluate_tool_tree_router(...)` header-only implementando exactamente el algoritmo de la Sección 2.4 (Nivel 1..4, Prosa, `top-1`, `top-2` con `merge_gain`).
2. Actualizar `include/codi/c_api.h` con los structs y 10 funciones de la Sección 4.1, y agregar los trampolines correspondientes en `src/codi_c_api.cpp` (a través de `codi::CapiBridge`).
3. Declarar en `kernels/cuda/common.cuh` e implementar en `kernels/cuda/sk_lora_toolpack.cu` los kernels `k_lora_stage_a_batch`, `k_lora_stage_b_batch` y `k_transpose_fp16`, registrando `sk_lora_toolpack.cu` en `CMakeLists.txt`. **Auditar compilación con `--ptxas-options=-v` verificando 0 bytes de local/spill memory.**
4. Implementar soporte completo en `src/engine_cuda.cpp`:
   - `d_pack_table`, `d_slot_lora`, `d_lora_mid_b`, registro de hasta 64 packs, grafos `*_lora` separados para mantener 0.00 ms de overhead cuando `n_packs == 0`.
   - `step_codi_batch`, `route_slot`, `get_slot_route_confidence`, `set_slot_toolpacks`, `load/unload/list_toolpacks`, `set/get_router_config`, `get_toolpack_trie_json`.
   - Limpieza de `slot_lora[slot_id]` en `reset_slot`.
   - Verificación en `verify_tokens` y `decode_batch` con slots heterogéneos (p.ej. slot 0 = prosa, slot 1 = pack A, slot 2 = `0.6*A + 0.4*B`).
5. Implementar soporte espejo en `src/engine_cpu.cpp` (AVX-512, AVX2+F16C, Scalar) exportando las mismas funciones `extern "C"`.
6. Crear `tests/test_toolpack_runtime.py` (con progreso lineal `@@TP` y ejecutable bajo `testspane-run`) validando:
   - Compilación limpia (`make cuda` con 0 spills en `ptxas`, y `python3 tools/build_cpu.py --all-targets`).
   - Paridad de structs/offsets `CODITP01` (rechazo de SHA-256 corrupto y seed incompatible).
   - Sobre un `.bacodi` sintético pequeño (rotado Hadamard + no rotado) y 2 `.toolpack` sintéticos:
     - Paridad numérica exacta (< `2e-3` FP16) entre `CodiOracle` con LoRA fusionado vs `libcodi.so` (CUDA) y `libcodi_cpu.so` (CPU) en **Prosa (0 packs)**, **`top-1` (1 pack)**, **`top-2` (`0.6*A + 0.4*B`)**, y **Level 2 multi-slot mixto** (3 slots simultáneos con 0, 1 y 2 packs).
     - `verify_tokens` con ToolPack activo 100 % bit-exacto respecto a decode paso a paso.
     - Hot-load + hot-unload sin memory leaks ni fallas en CUDA Graphs.

#### Workstream B: Entrenador de ToolPacks + Router + Base Congelada
1. Crear `tools/train/toolpack_io.py` 100 % bit-compatible con la Sección 3.2 (`struct.calcsize` asserts idénticos a los `static_assert` de C++, SHA-256 sobre `[0..weights_off)`, XXH3-64 por tensor, `update_toolpack_router`, `compute_base_fingerprint`).
2. Crear `tools/train/prepare_base.py` implementando la Sección 5.2 (vocabulario general podado, 0 `<tools>`, 0 system prompt, soporte opcional de pre-tuning CODI neutro, escritura de `base_meta.json`).
3. Crear `tools/train/train_toolpack.py` implementando la Sección 5.3:
   - `rotate_lora_weights_fp64(...)` siguiendo la Tabla Maestra de la Sección 2.2 + balanceo de norma Frobenius $c$.
   - `verify_lora_rotation_parity(...)` (assert max error < `2e-3` entre capa sin rotar + LoRA y capa rotada + `A_rot, B_rot` FP16).
   - `build_branch_trie_json(...)` (construye el esquema JSON de la Sección 3.3 únicamente desde las completions de la rama).
   - `train_toolpack(cfg)` (5 fases con `@@TP` lineal, `disable_adapter()` en prefill+$K$ CODI, `commit_steps=1`, exportación `.toolpack`).
   - `train_router(cfg)` (extracción `no_grad` de $z_{K-1}$ + clasificación multinomial por nivel + actualización in-place vía `update_toolpack_router`).
4. Actualizar `tools/train/codi_train.py` agregando los subcomandos `prepare-base`, `toolpack`, `router` (con soporte `--config` + overrides CLI).
5. Crear `tests/test_train_toolpack.py` (con `@@TP` lineal bajo `testspane-run`) validando:
   - `py_compile` de todos los archivos de `tools/train/`.
   - `--help` de todos los subcomandos (`prepare-base`, `toolpack`, `router`, más los 5 existentes).
   - Roundtrip binario `ToolpackWriter -> ToolpackFile -> update_toolpack_router` verificando tamaños exactos de structs (`256/192/64/32 B`), alineación 16 KB/256 B y SHA-256.
   - **Test matemático de invariancia Hadamard** sobre un mini-modelo Qwen3.5 sintético (GDN + Full-Attn + MLP con `Q_res = diag(s)(H_20 ⊗ H_8)`): comprobar que `(W_base_rot + B_rot @ A_rot)` iguala `(W_base + (alpha/r) B @ A)` con error `< 2e-3` en todas las 12 proyecciones `LoraTargetId`, incluyendo `MLP_GATE`/`MLP_UP` intercalados!
   - Smoke test de entrenamiento sintético + calibración de router + exportación `.toolpack`.
   - Verificación estricta de **agnosticismo de dominio** (cero cadenas específicas de dominio, cero system prompt hardcodeado).

#### Workstream C: Runtime Python + Server + Web UI + CLI
1. Actualizar `python/codi_runtime/engine.py` y `__init__.py` según Sección 6.1 (bindings `ctypes` de las 10 funciones C ABI de la Sección 4.1, clases `ToolpackInfo`/`RoutedPack`/`RouteDecision`/`RouterConfig`, `ToolSpecTrie.from_json_spec` + `merge_tries`, soporte completo en `--mock` para `prose`, `top-1` y `top-2`).
2. Actualizar `python/codi_runtime/scheduler.py` según Sección 6.2 (flujo `prefill -> step_codi_batch(K) -> route_slot -> set_slot_toolpacks -> prose(0)/tool(1)`, `routed_packs` y `router_confidence` en `GenerationResult.metrics_dict()`, uso de `slot.active_trie` en single-slot speculation).
3. Actualizar `python/codi_runtime/metrics.py` según Sección 6.3 (las 4 métricas Prometheus `codi_tooltree_routes_total{branch}`, `codi_tooltree_router_confidence`, `codi_tooltree_loaded_packs`, `codi_tooltree_multi_branch_total` + bloque `tooltree` en `snapshot_dict()`).
4. Actualizar `examples/codi_server/server.py` según Sección 6.4 (`GET /v1/toolpacks`, `POST /v1/toolpacks/load`, `DELETE /v1/toolpacks/{id}`, `do_DELETE`, CORS con `DELETE`, `--toolpack` repetible).
5. Actualizar `examples/codi_server/static/index.html` según Sección 6.5 (panel en vivo **Tool Tree (Hot-Plug)** con carga/descarga + badges de ruta en cada mensaje).
6. Actualizar `examples/codi_cli.py` según Sección 6.6 (`--toolpack` repetible, `--show-route`, comando REPL `/toolpacks`).
7. Ampliar `tests/test_server_cli.py` (con `@@TP` lineal bajo `testspane-run`) agregando checks para:
   - `GET /v1/toolpacks`, `POST /v1/toolpacks/load`, `DELETE /v1/toolpacks/{id}` (con auth 401/200/404).
   - Rutas `prose`, `top-1` y `top-2` en `/v1/chat/completions` (JSON y SSE) verificando `codi_metrics.routed_packs`.
   - Presencia y valores crecientes de las 4 métricas Prometheus en `/metrics`.
   - Presencia del panel Tool Tree en `GET /`.
   - CLI remoto y local `--mock` con `--toolpack` y `--show-route`.

---

### 7.3 Verificación Conjunta Post-Integración (Tras Completar A + B + C)

Una vez integrados los 3 workstreams, ejecutar en secuencia bajo `testspane-run`:
```bash
# 1. Compilar CUDA (verificar 0 spills en ptxas) + CPU multi-ISA
make cuda && python3 tools/build_cpu.py --all-targets

# 2. Suites individuales de los 3 workstreams
testspane-run --nombre "toolpack-runtime" --pasos "build,parity_cuda,parity_cpu" --tope 180 -- python3 tests/test_toolpack_runtime.py
testspane-run --nombre "train-toolpack"   --pasos "py_compile,cli_help,format,hadamard,smoke" --tope 180 -- python3 tests/test_train_toolpack.py
testspane-run --nombre "server-cli"       --pasos "py_compile,server_http,cli_e2e" --tope 120 -- python3 tests/test_server_cli.py

# 3. Smoke test de integración real B -> A -> C:
#    Generar un .toolpack con tools/train/toolpack_io.py (B),
#    cargarlo en codi-server real sobre libcodi.so / libcodi_cpu.so (A + C),
#    y verificar GET /v1/toolpacks + POST /v1/chat/completions + /metrics.
```
