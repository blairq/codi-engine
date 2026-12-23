# Hoja de Ruta y Upgrades de Arquitectura

> Idioma: **Español** | [English Version](../en/roadmap-upgrades.md) | [Arquitectura (EN)](../en/architecture.md) | [Guía de Entrenamiento](tools/train.md) | [Guía de Corpus y CDNV](tools/corpus.md)

Este documento reúne los próximos upgrades planificados para `codi-engine`, todos guiados por un mismo principio de ingeniería: **encontrar la mejor representación geométrica del problema, descartar el ruido cuanto antes y compilar la estructura offline para que el runtime sea mínimo, rápido y determinista.**

---

## Matriz Resumen de Upgrades

| Upgrade | Componente | Costo / Medición Real | Ganancia Verificada (RTX 3090 + CPU AVX-512) | Estado |
|---|---|---:|---|---|
| **1. Ruteo a Mitad de Red (Capa 15/16)** | `engine_cuda.cpp`, `engine_cpu.cpp`, `.codirouter`, `codi-studio` | **`-46.9%` CUDA / `-50.8%` CPU** | `5.1 ms` vs `9.6 ms` (3090) y `44.0 ms` vs `89.5 ms` (CPU) activando el `.toolpack` en el mismo forward | **✅ Implementado** |
| **2. Router GBDT / Árboles Boosteados (`CODIRT02`)** | `toolpack.hpp`, `toolpack_io.py`, `codi_train.py`, `codi-studio` | **`36.5 KB` (`35×` menor)** | `36.5 KB` vs `1282.6 KB` MLP, `100.0%` `val_acc` y paridad exacta CUDA/CPU | **✅ Implementado** |
| **3. Hard-Example Boosting al Entrenar** | `tools/train/train_toolpack.py`, `codi_train.py`, `codi-studio` | **`0.00 ms` runtime** | 2 rondas (`3.0×` sobre el 30% más difícil a mitad de entrenamiento) | **✅ Implementado** |
| **4. CDNV Doble (`CDNV_raw` vs `CDNV_clean`)** | `tools/train/corpus_tools.py`, `codi-studio` | **Diagnóstico offline (`<0.1s`)** | Separa `noise_only` (`raw=0.137 -> clean=0.003`) de choques semánticos reales antes de entrenar | **✅ Implementado** |
| **5. Pre-acondicionado Fisher-LDA en `W1`** | `train_mlp_router_tree.py`, `codi-studio` | **`0.00 ms` runtime** | Absorbe blanqueo intra-clase offline en `W1` (`100.0%` `val_acc` en capa 15 y 31) | **✅ Implementado** |
| **6. Ruteo por Intención + Estado Filtrado** | `codi_runtime/state_filter.py`, `codi_server`, `codi-studio` | **`-5×` a `-10×` prefill** | Flag `--filter-state`: recorta el JSON de estado a las claves relevantes a la rama elegida | **✅ Implementado** |
| **7. Pérdida Auxiliar CDNV ($\mathcal{F}_{\mathrm{link}}$)** | `tools/train/train_toolpack.py`, `codi_train.py`, `codi-studio` | **`0.00 ms` runtime** | `--cdnv-loss-weight λ`: penaliza varianza intra-clase diferenciable durante el commit CODI | **✅ Implementado** |
| **8. GPU Remota en `codi-studio` (Google Colab)** | `examples/codi_studio/colab.ipynb` | **Entrenamiento offline** | `make studio-colab` sin túneles externos, con Google Drive persistente | **✅ Implementado** |

---

## 1. Ruteo en Capa 15/16 (Ahorro Directo en Forward Inference)

### Cuello de Botella Actual
Hoy `codi-engine` ejecuta las 32 capas del modelo base congelado para obtener $z_{K-1}$, evalúa el router, y luego corre `commit_steps=1` (otro forward completo de 32 capas con la LoRA del `.toolpack` activa).

### Upgrade
Todos los perfiles `.toolpack` (`toolpack_lite`, `toolpack_std`, `toolpack_rich`) modifican únicamente las capas **`16..31`** — las capas **`0..15`** son 100 % congeladas e idénticas bit a bit para prosa y todas las ramas de herramientas.

```mermaid
flowchart LR
    IN["Prefill del Prompt"] --> L0["Capas 0..15 (Base 100% Congelada)"]
    L0 --> R16{"Router en Capa 16 (< 0.02 ms)"}
    R16 -- "Prosa (clase 0)" --> L16P["Capas 16..31 (0 LoRA)"]
    R16 -- "Rama de tool i" --> L16T["Capas 16..31 (+ LoRA_i activa en el MISMO forward)"]
    L16P --> OUTP["Decode Prosa (242 tok/s)"]
    L16T --> OUTT["Decode <tool_call> con Trie"]
```

Entrenando el router sobre el estado residual de la capa 15 ($h_{15}$, ya en espacio rotado $Q_{\mathrm{res}}$), el motor activa el `.toolpack` **a mitad del mismo forward** antes de entrar a la capa 16, eliminando por completo el paso extra de commit.

---

## 2. Entrenamiento e Inferencia Estilo Gain / Gradient-Boosted Decision Tree (GBDT)

Inspirado en esquemas de entrenamiento por boosting de ganancia y motores compilados ultracompactos:

### 2A. Router Compacto de Árboles Boosteados INT8 (`CODIRT02`)
Como alternativa o complemento al MLP FP32 de `256 × 2560` (`~2.5 MiB`), agregar un formato de router basado en árboles boosteados (`CODIRT02`):
- Ensamble **GBDT** poco profundo (ej. 32–64 árboles de profundidad 3–4, umbrales cuantizados a INT8) entrenado sobre las proyecciones discriminantes blanqueadas de $z_{K-1}$ (o $h_{15}$).
- **Tamaño:** `~30–100 KB` (contra `2.5 MiB` del MLP) — entra entero en caché L1/L2 de CPU.
- **Ventaja:** muy robusto al ruido de cuantización `W4`/`E8P`, costo despreciable en CPU/edge y recalibración instantánea por sub-rama.

### 2B. Schedule de Hard-Example Boosting en `train_toolpack.py`
Reemplazar el entrenamiento uniforme de 3–4 épocas por un ciclo boosteado en 2 rondas:
1. **Ronda 1 (ajuste base):** `1.5` épocas uniformes sobre el corpus de la rama.
2. **Auditoría de residuos reales:** evaluar sobre el `.bacodi` cuantizado + `.toolpack` preliminar para detectar exactamente dónde falló `FnName`, nombres de parámetros o valores (`FnExact`).
3. **Ronda 2 (boosting de errores difíciles):** multiplicar por `3×–4×` el peso de los ejemplos fallidos o de mayor pérdida (manteniendo piso `1×` en los fáciles para evitar olvido) y entrenar `1.5` épocas enfocadas.

Así el rango LoRA se concentra en los casos límite reales en vez de sobreajustar plantillas ya resueltas.

---

## 3. Geometría de Representación: Rotaciones ($Q_{\mathrm{res}}$), Descarte de Ruido y CDNV Doble

### Por Qué las Rotaciones de Hadamard ($Q_{\mathrm{res}}$) Ayudan Siempre
Una rotación ortogonal ($Q^\top Q = I$) conserva exactos todos los productos internos, ángulos y distancias ($(Qx)^\top (Qy) = x^\top y$), sin perder señal. Su impacto viene de **eliminar los outliers gigantes** (*massive activations*): al repartir la energía de unos pocos picos extremos entre las $D$ dimensiones, pesos y activaciones se vuelven casi gaussianos e isotrópicos, reduciendo drásticamente el error de cuantización en `W4` / `E8P` con costo cero en runtime.

### Sumar Descarte de Ruido al CDNV
Como una rotación ortogonal conserva normas y varianzas, $Q_{\mathrm{res}}$ por sí sola no modifica el CDNV crudo:

$$\mathrm{CDNV}(c_1, c_2) = \frac{\sigma^2_{c_1} + \sigma^2_{c_2}}{2 \, \|\mu_{c_1} - \mu_{c_2}\|^2}$$

Cuando los prompts incluyen bloques grandes de estado compartido (p. ej. 900+ tokens de JSON de estado) y una orden corta de 10 tokens, la varianza intra-clase $\sigma^2_c$ queda dominada por el ruido del estado en vez de la intención real. Tres upgrades atacan esto de raíz:

1. **Diagnóstico CDNV Doble (`CDNV_raw` vs `CDNV_clean`):**
   - `codi_train.py cdnv` reportará **`CDNV_raw`** (espacio completo de $D$ dims) junto a **`CDNV_clean`** (proyectando fuera las direcciones de mayor varianza intra-clase mediante blanqueo regularizado $\Sigma_W^{-1/2}$).
   - **`CDNV_raw` alto + `CDNV_clean` bajo (`< 0.10`):** las ramas se separan bien; el problema es solo ruido del prompt/estado (se resuelve en el router sin rearmar el corpus).
   - **`CDNV_raw` alto + `CDNV_clean` alto (`> 0.15`):** choque semántico real entre ramas (hay que refinar descripciones, sumar ejemplos contrastivos o reestructurar el árbol).

2. **Pre-acondicionado Fisher-LDA sin Costo en `.codirouter` (`W1`):**
   - Calcular la base discriminante / blanqueo intra-clase $P_{\mathrm{LDA}}$ directamente sobre los latentes cuantizados `W4` (`copy_slot_x_res`).
   - Inicializar o pre-multiplicar la primera capa del router $W_1 \leftarrow W_1 P_{\mathrm{LDA}}$ **offline**.
   - **Costo en runtime:** **`0.00 ms`** — queda absorbido dentro de `W1`, igual que $Q_{\mathrm{res}}$.

3. **Ruteo sobre Intención Limpia + Recorte de Estado Post-Ruteo:**
   - Rutear usando solo la orden del usuario (o el latente blanqueado) e inyectar al `.toolpack` únicamente el recorte del estado relevante a la rama elegida.
   - Reduce el prefill **`5×–10×`** y evita que claves irrelevantes del estado distraigan la extracción de parámetros.

---

## 4. Pérdida Auxiliar CDNV Diferenciable ($\mathcal{F}_{\mathrm{link}}$)

Interpretando el loop CODI de $K$ pasos como una trayectoria de control óptimo $\psi(0) \to \psi(K)$ con pérdida final $\mathcal{F}_{\mathrm{out}}(\psi(K))$ y un término estructural de acoplamiento $\mathcal{F}_{\mathrm{link}}[\mathcal{A}, \psi, \theta]$:

$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CE}}(\text{tool\_call} \mid z_K) + \lambda \cdot \mathrm{CDNV}_{\mathrm{diff}}(z_{K-1})$$

Al entrenar pasos latentes CODI o adaptadores de entrada compartidos, sumar el CDNV diferenciable hace que el propio backprop aprenda a colapsar la varianza de ruido intra-clase ($\sigma^2_c \to 0$) y abrir el margen entre ramas ($\|\mu_i - \mu_j\| \uparrow$) antes de llegar al router.

---

## 5. Ejecución en Google Colab Sin Túneles (`make studio-colab`) — *Implementado*

En vez de mantener dos APIs o túneles de terceros (`ngrok` / `cloudflared`), **`codi-studio` corre entero dentro de Google Colab** con una sola API, almacenamiento persistente en **Google Drive** (`/content/drive/MyDrive/codi-studio`) y el proxy HTTPS nativo autenticado de Google:

- **Notebook:** [`examples/codi_studio/colab.ipynb`](../../examples/codi_studio/colab.ipynb) (`make studio-colab`)
- **Cero túneles externos:** la Celda 2 invoca `google.colab.output.serve_kernel_port_as_window(8090)` y te da un enlace HTTPS directo protegido por tu sesión de Google para abrir la interfaz completa de `codi-studio`.
- **Cero subidas pesadas desde tu casa:** el `.bacodi` (`2,16 GiB`), los `.toolpack`s y la publicación en Hugging Face (`~500 MB/s` desde el datacenter de Google) ocurren directo al lado de la GPU (T4 / L4 / A100 / Blackwell).
- **Futuro launcher 100 % CLI (`make studio-cloud`):** despliegue *headless* opcional para nubes con API oficial (RunPod, Vast.ai o GCP Colab Enterprise).

---

## 6. Próxima Ola de Optimizaciones (Ola 2 — Benchmark de 109 Tools / 10 Ramas + Prosa)

Hallazgos concretos detectados y validados al escalar a **109 herramientas (10 ramas + prosa, ~10k ejemplos)** en 2× RTX 3090:

| # | Mejora | Componente | Impacto Medido / Esperado | Estado |
|---|---|---|---|---|
| **9** | **`state_keys` declarativos por rama en `tree_spec.json`** | `state_filter.py`, `codi_server`, `codi-studio` | Recortó el prompt **`5.82×`** y bajó la latencia total en vivo **`3.87×`** (`1,393 ms → 360 ms`) subiendo `FnExact` `+5.2` pts (`56.4% → 61.6%`) | **✅ Implementado** |
| **10** | **Router compacto `CODIRT02` `ResLin+GBDT` (CE destilado + Jacobiano de frontera)** | `toolpack.hpp`, `train_mlp_router_tree.py` | Atajo lineal INT8 (`reserved[0]&1`) + 16 árboles `d=3` sobre SVD del Jacobiano de frontera (`92.5 KB`, `17.0 µs` C++ = `35.8×` más rápido y `69×` menor que MLP `6.4 MB`, misma precisión `94.36%`) | **✅ Implementado** |
| **11** | **Paralelismo Multi-GPU nativo (`--devices 0,1,...`)** | `codi_train.py train-tree`, `train_mlp_router_tree.py`, `codi-studio` | Escala linealmente la extracción de latentes y el entrenamiento de ramas en máquinas con 2+ GPUs (`2×` más rápido out-of-the-box) | **Pendiente (P1)** |
| **12** | **Auto-selección de Fisher-LDA según régimen ($N$ vs $D$ y `--clean-intent`)** | `train_mlp_router_tree.py` | Desactiva automáticamente Fisher-LDA cuando `--clean-intent` está activo o $N < 1.2 D$ (evita inversión espectral por *whitening*) | **✅ Implementado** |
| **13** | **Backward conjunto sin `retain_graph=True` en `--cdnv-loss-weight`** | `tools/train/train_toolpack.py` | Acumula el grafo de latentes por micro-batch y hace un único `backward()`, ahorrando ~20% de VRAM y tiempo de GPU | **Pendiente (P1)** |
| **14** | **Ponderación automática de clases minoritarias / aclaración desde ronda 1** | `train_toolpack.py`, `state_filter.py` | Balanceo inverso `count^(-0.35)` desde paso 1 + soporte `Estado: [{...}]`; subió aclaración/dato faltante de `0% → 48.5%` | **✅ Implementado** |
| **15** | **Ruteo adaptativo `max_k=2` por margen (`--route-margin 0.25`)** | `scheduler.py`, `codi_server` | Activa 2 `.toolpack` solo cuando `p1 - p2 < margin` (`+2.7%` recall de ruteo en 1,171 casos) | **✅ Implementado** |
| **16** | **Ratio LoRA `alpha = 2 × r` + chequeo de entropía bajo Trie** | `train_toolpack.py`, `codi_runtime` | `alpha = 2r` (`arXiv:2606.08051`) verificado en `v4` (`91.1%` `FnName` y `80.2%` `FnExact` condicional al buen ruteo); chequeo de entropía en Trie pendiente | **🟡 Parcial (P1)** |
| **17** | **Destilación CODI multi-paso completa ($K = 4\text{--}6$ en el base + `commit_steps = 2..3`)** | `train_codi_base_router.py`, `codi_train.py pretune-k4` | Validado en 109 tools: `CODI K=4` + `LoRA+ 3×` + `rsLoRA α=8` + Kurtosis sube `84.2% → 95.73%` (`2×` más rápido: `94.28%` en paso 450) | **✅ Implementado** |
| **18** | **Exact-`.bacodi` QLoRA al entrenar `.toolpack` (desempaquetado + des-rotación real)** | `tools/train/train_toolpack.py`, `codi_train.py`, `codi-studio` | `--exact-w4-quant`: desempaqueta y des-rota los tensores exactos del `.bacodi` (`W4`/`E8`/`GPTQ`, `cos=0.9997` vs CUDA W4, `12.4×` menos deriva que BF16) para absorber $\Delta W_{\text{quant}}$ a `0.00 ms` runtime | **✅ Implementado** |
| **19** | **Rotaciones 2.0: Regularización de Kurtosis en $z_k$ + Rotación Aprendida (*SpinQuant*)** | `train_codi_base_router.py`, `exporter_bacodi.py` | Regularizador de Kurtosis (`0.005`) en $z_k$ implementado y validado (`95.73%`); optimizador Cayley *SpinQuant* pendiente | **🟡 Parcial (Kurtosis ✅)** |
| **20** | **Separación por capas (`L0..15` = Base CODI `K=4` + ancla `KL` prosa; `L16..31` = `.toolpack`)** | `train_codi_base_router.py` (`--layer-start/--layer-end --route-layer 15 --kl-anchor-weight`) | Implementado en `codi_train.py pretune-k4`: permite aislar `L0..15` con ancla `KL` sobre prosa y capturar `h_15` para Upgrade #1 | **✅ Implementado** |
| **21** | **Aceleradores de convergencia (`LoRA+` `lr_B = 3–4× lr_A` + `rsLoRA` calibrado `α = 2√r`)** | `train_toolpack.py`, `train_codi_base_router.py`, `codi_train.py` | Validado en 109 tools: `2×` más rápida convergencia (`94.28%` en 450 pasos vs `92.23%`, pico `95.73%` vs `95.22%`) | **✅ Implementado** |
| **22** | **Manejo de outliers de etiquetas sin borrado duro (*Symmetric CE* / *CausalNeg*)** | `train_codi_base_router.py` (`--rce-weight 0.10`), `gen_corpus.py` | *Symmetric Cross-Entropy* implementado en `pretune-k4`; síntesis *CausalNeg* de pares contrafactuales pendiente | **🟡 Parcial (SymCE ✅)** |
| **23** | **⭐ Router `CODIRT03` Multi-Prototype Spherical K-Means INT8 (`mproto` — Mejor técnica hasta ahora)** | `toolpack.hpp`, `toolpack_io.py`, `train_mlp_router_tree.py`, `codi_train.py`, `codi-studio` | `M=6` centroides esféricos INT8 por clase + `LogSumExp` (`166 KB`, `53.6 µs` C++ = `39×` menor y `11.3×` más rápido que MLP `6.4 MB` [`608 µs`]); **supera al MLP en held-out (`94.53%–94.79%` `eval_1171`, hasta `93.79%` `eval_290`)**, `< 3 s` CPU, cero overfit, 100% hot-plug | **✅ Implementado (⭐ Default)** |
| **24** | **Transferencia a generación de capas `.toolpack` (LoRA Trajectory-EMA/SWA, Rango Adaptativo por capa y Pre-Check Multi-Proto intra-rama)** | `train_toolpack.py`, `toolpack.hpp` | (a) EMA/SWA sobre el último 25% de épocas LoRA (`0.00 ms` runtime), (b) rango adaptativo `r` por complejidad de rama y capa (`ToolpackWriter` ya soporta rango por tensor), (c) clustering Multi-Proto intra-rama para ponderación de frontera desde paso 1 y detector de `falta_dato`/función de `15 KB` | **Pendiente (P1)** |

### Evolución Medida en Benchmark de 109 Herramientas (290 Casos Reales W4, RTX 3090)

| Métrica | Baseline (`v2`) | Ola 1 (`v3`: Boost `3×` + CDNV + Clean-Intent) | Ola 2 (`v4`: + `state_keys` + `alpha=2r` + Minority + Margin `0.25`) | Ganancia Total |
|---|---:|---:|---:|---:|
| **Route accuracy** | `75.2%` | `79.3%` | **`79.7%`** | **`+4.5` pts** |
| **`FnName` global (condicional al ruteo)** | `44.4%` | `66.0%` | **`70.0%` (`91.1%` cond.)** | **`+25.6` pts** |
| **`FnExact` global (condicional al ruteo)** | `36.0%` | `56.4%` | **`61.6%` (`80.2%` cond.)** | **`+25.6` pts** |
| **Aclaración / dato faltante** | `0.0%` | `39.4%` | **`48.5%`** | **`+48.5` pts** |
| **Route TTFT** | `1,227.1 ms` | `47.9 ms` | **`47.2 ms`** | **`26.0×` más rápido** |
| **Latencia total end-to-end** | `1,392.9 ms` | `1,276.6 ms` | **`360.1 ms`** | **`3.87×` más rápido** |

### Notas de Literatura (arXiv) Aplicables a Cada Mejora
- **#9 Poda de Contexto (TSCG, DTOC, SWE-Pruner / LaMR):** podar tokens sueltos rompe JSON y parámetros en modelos 4B; funciona la **compilación determinista preservando estructura** (`state_keys` declarativos por rama) más filtrado de listas largas dentro del JSON conservando los ítems mencionados en la intención.
- **#10 Destilación MLP → GBDT Oblicuo (`CODIRT02`):** entrenar `CODIRT02` (`~120 KB`) destilando los **logits suaves ($T=2$)** del MLP maestro (`5.1 MB`) usando las direcciones principales de $W_1$ como proyecciones INT8 cierra la brecha de precisión manteniendo `< 0.01 ms`.
- **#12 Whitening vs Ledoit-Wolf (*Whitening Not Recommended for Classification Tasks in LLMs*; *Whitening Inverts the Hierarchy*, 2026; *Exact Degeneracy Under Balanced k-Shot Sampling*, 2026):** el blanqueo completo invierte la jerarquía espectral y amplifica ruido cuando $N < D$; reemplazar por **Ledoit-Wolf shrinkage analítico** o **solo centrado** cuando `--clean-intent` está activo.
- **#13 Neural Collapse Direccional (*Directional Neural Collapse*; *AnchorSim / Mental Simulation Collapse*; *CSCR*):** en pasos latentes continuos, aplicar una pérdida auxiliar de **CDNV direccional sobre pares difíciles (*hard-negatives*)** en un único `backward()` por micro-batch evita el colapso del paso latente sin pagar `retain_graph=True`.
- **#14 Abstención y Aclaración (*Decomposing Constrained Decoding in Tool-Call Abstention*; *Uncertainty Quantification for Function-Calling*, 2026; *RLAAR*; *ClarifyMT-Bench*):** el decode restringido por Trie puede forzar a adivinar un parámetro cuando falta un dato; agregar **chequeo de entropía/confianza en el primer token de valor de parámetro** para disparar abstención/aclaración en vez de alucinar.
- **Palancas de Aceptación en Puntos Críticos (*How Small Can You Go? Qwen 3.5 4B LoRA*, `arXiv:2606.08051`):**
  - **Ruteo adaptativo `max_k=2` por margen (`p1 - p2 < 0.25`):** cuando el router duda entre dos ramas hermanas, activar ambos `.toolpack` con su Trie unido (soporte ya nativo en `codi-engine`) para rescatar la mayoría de los fallos de borde en ruteo.
  - **Ratio LoRA `alpha = 2 × r` + prompts estructurados sin ruido:** en `arXiv:2606.08051`, **Qwen 3.5 (4B)** alcanza **96.60% F1 / 91.67% Exact Match** en extracción de parámetros usando `alpha = 2r` y entrada limpia sin ruido de otras ramas.

---

## 7. Ola 3 — Arquitectura Matemática, Vocabulario Atómico, `CDNV v2` y Fábrica de Corpus (100 % Modular)

Hallazgos derivados del modelado matemático completo (ver [`historia-matematica-codi.md`](historia-matematica-codi.md)):

| # | Mejora | Componente | Impacto Medido / Esperado | Estado |
|---|---|---|---|---|
| **25** | **Parada Adaptativa de Banach en `CODIRT03` (`Anytime 0→1→2→4` / tabla única `0→4`)** | `toolpack.hpp`, `codi_server`, `train_mlp_router_tree.py` | Validado en 5 seeds: **`128 L → 9.8 L` (`13.1×` menos capas, `Δ = 0.00%`)** o **`20.9 L` (`6.1×`) con 0 bytes extra** manteniendo 100 % hot-plug | **🧪 Validado (integrar en C++/Py)** |
| **26** | **Receta Limpia `.toolpack`: `ASVD_commit >= 0.98` + `NoOOV` + `Logit-KL CODI` + `State-Set Permutation` + Simetría BPE** | `train_toolpack.py`, `engine.py`, `codi-studio` | `ASVD_commit`: **`-49%` a `-58%` tamaño (`~14 MB`) a `Δ = 0.0`** (11/11 corridas); `Logit-KL`: `+4.2` `FnName` / `+2.1` `FnExact` replicado 2×; Permutación `Estado`: **`+10.5` pts global (`+19.0` Rama A)**; `NoOOV`: hasta `+7.1` pts gratis | **🟡 En `train_toolpack.py` (llevar `NoOOV` a `engine.py` y Studio)** |
| **27** | **Tokens Atómicos de Sintaxis Tool-Calling (`6` XML + `~8` JSON) + Lector de `Estado` (`L0..L3`) en `.bacodi` base** | `trainer_codi.py`, `exporter_bacodi.py`, `train_toolpack.py` | Inicializados por *Fast Vocabulary Transfer* (promedio de sub-tokens) + ajuste ligero de `L0..L3` (fusionado en W4 = **`0.00 ms`** extra, ancla `KL` sobre prosa): acorta **`~40%` el decode (`39 → ~22`)** y **`~20%` el prefill JSON**, **elimina de raíz la asimetría BPE `=` vs `=x`**, da a todas las ramas un lector de `Estado JSON` ya entrenado y mantiene **100 % modularidad hot-plug** (nunca atomizar nombres concretos de tools ni agrupar dígitos) | **Pendiente (P1 — Alta prioridad)** |
| **27b** | **Readout Residual Adapter por `.toolpack` justo antes de `lm_head` (`320 KB`, `0.01 ms`)** | `train_toolpack.py`, `toolpack.hpp`, `codi_runtime` | Adaptador residual de bajo rango $h_{\text{out}} = h + B_{\text{out}}(A_{\text{out}} h)$ (`r=32`, **`320 KB`** por rama) aplicado después de `L31` justo antes de `lm_head`: afina directamente el espacio de logits (abstención vs acción y valores exactos) sin distorsionar el estado GDN/KV ni tocar el prefill congelado; 100 % hot-plug | **Pendiente (P1 — Alta prioridad)** |
| **28** | **`CDNV v2` Multimodal + `LOO-CODIRT03` + Intra-Rama + Capacidad $D_{\text{eff}}$ (`4B` vs `9B`)** | `corpus_tools.py`, `assist_tools.py`, `codi-studio` | Reemplaza CDNV unimodal por CDNV entre sub-prototipos (`M=6`) + accuracy real *Leave-One-Out* de `CODIRT03` (`< 0.5 s` CPU), tasa de contracción CODI $\rho_{ab} = \mathrm{CDNV}_{k=4}/\mathrm{CDNV}_{k=0}$, CDNV **intra-rama** y estimador de capacidad $D_{\text{eff}}$ invariante a la escala del modelo (`2B`/`4B`/`9B`) | **Pendiente (P1 — Alta prioridad)** |
| **29** | **Fábrica de Corpus `gen_corpus.py` v2 (Bordes del schema + Grounding de `Estado` + Alerta de capacidad por $D$)** | `gen_corpus.py`, `codi-studio` | (a) **Alerta temprana de saturación de grupo escalada al tamaño del espacio latente $D$** del modelo elegido (`2B/4B/9B`) antes de generar ejemplos (avisa y sugiere dividir el grupo cuando excede la capacidad de una capa); (b) grilla obligatoria de `min/max`, negativos, decimales intermedios, booleanos y ≥30 % de parámetros opcionales desde `tools_schema.json`; (c) pares mínimos contrastivos de *grounding* (clonar ejemplo borrando la entidad pedida del `Estado` → abstención); (d) variación de orden y distractores en `Estado` | **Pendiente (P1 — Alta prioridad)** |
| **30** | **Mini-Modelo Acoplado al Base ($T_M$, $\mathbb{R}^{D_M}$, 1–4 capas)** | `prepare_base.py`, `gen_corpus.py`, `codi_runtime` | *(A) Para creación de corpus/Studio:* Mini-Encoder destilado a $\mathbb{R}^{D_M}$ (`~50×` más rápido) para **filtro online de colisiones mientras genera el teacher**, deduplicación/cobertura activa en espacio latente y CDNV en `< 1 s`. *(B) Para runtime (opcional):* **Mini-Front (`~3 ms`)** para filtrar `Estado` antes del prefill grande usando la misma tabla `CODIRT03`, y **Mini-Draft EAGLE (`1` capa)** sobre `verify_tokens` (`2–3×` decode bit-exacto) | **Pendiente (P2 — Roadmap)** |

