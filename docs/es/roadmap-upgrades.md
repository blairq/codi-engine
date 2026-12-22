# Hoja de Ruta y Upgrades de Arquitectura

> Idioma: **Español** | [English Version](../en/roadmap-upgrades.md) | [Arquitectura (EN)](../en/architecture.md) | [Guía de Entrenamiento](tools/train.md) | [Guía de Corpus y CDNV](tools/corpus.md)

Este documento reúne los próximos upgrades planificados para `codi-engine`, todos guiados por un mismo principio de ingeniería: **encontrar la mejor representación geométrica del problema, descartar el ruido cuanto antes y compilar la estructura offline para que el runtime sea mínimo, rápido y determinista.**

---

## Matriz Resumen de Upgrades

| Upgrade | Componente | Costo en Runtime | Ganancia Esperada | Prioridad |
|---|---|---:|---|---|
| **1. Ruteo a Mitad de Red (Capa 15/16)** | `engine_cuda.cpp`, `engine_cpu.cpp`, `.codirouter` | **`-50 %` forward de commit** | Elimina el paso extra `commit_steps=1` activando el `.toolpack` en el mismo forward | **P0** |
| **2. Router GBDT / Árboles Boosteados (`CODIRT02`)** | `toolpack.hpp`, `codi_train.py router` | **`~30–100 KB`, `< 0.01 ms`** | Router `25×–80×` más liviano, más robusto al ruido de cuantización `W4` | **P0** |
| **3. Hard-Example Boosting al Entrenar** | `tools/train/train_toolpack.py` | **`0.00 ms`** | Sube `FnExact` / parámetros exactos usando menos épocas totales de GPU | **P0** |
| **4. CDNV Doble (`CDNV_raw` vs `CDNV_clean`)** | `tools/train/corpus_tools.py`, `codi-studio` | **Diagnóstico offline** | Separa ruido del prompt/estado de choques semánticos reales antes de entrenar | **P1** |
| **5. Pre-acondicionado Fisher-LDA en `W1`** | `codi_train.py router` (absorbido en `W1`) | **`0.00 ms`** | Descarta ruido intra-clase dentro de `W1` offline (mismo truco sin costo que $Q_{\mathrm{res}}$) | **P1** |
| **6. Ruteo por Intención + Estado Filtrado** | `codi_runtime`, `codi_server` | **`-5×` a `-10×` prefill** | Rutea sobre la orden limpia y luego inyecta solo el sub-estado relevante a la rama | **P1** |
| **7. Pérdida Auxiliar CDNV ($\mathcal{F}_{\mathrm{link}}$)** | `tools/train/train_toolpack.py` | **`0.00 ms`** | Colapsa varianza intra-clase ($\sigma^2_c \to 0$) durante el loop CODI de $K$ pasos | **P2** |
| **8. GPU Remota en `codi-studio` (Google Colab / Cloud)** | `examples/codi_studio/`, `colab_worker.ipynb` | **Entrenamiento offline** | Entrena `.toolpack` / `prepare-base` en GPUs baratas de Colab (T4/L4/A100) desde cualquier PC sin GPU | **P1** |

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

## 5. Conexión de `codi-studio` a GPUs Remotas (Google Colab / RunPod / Vast.ai)

Como `codi-engine` corre inferencia y auditoría CDNV nativamente en cualquier máquina solo-CPU, el único paso que realmente aprovecha una GPU es el backprop LoRA (`prepare-base` y entrenamiento de `.toolpack`). Hay dos modos complementarios para usar GPUs baratas de Google Colab (T4 / L4 / A100) desde tu `codi-studio` local:

### 5A. Recomendado: Worker Remoto en Vivo (`colab_worker.ipynb` + Túnel HTTPS)
1. **Plantilla de 1 clic (`examples/codi_studio/colab_worker.ipynb`):** botón *"Abrir en Google Colab"* directo dentro de `codi-studio`.
2. **Worker efímero autenticado:** al correr la única celda del notebook en Colab, levanta un mini servidor HTTP+SSE (`colab_worker.py`) protegido con un **Bearer token de un solo uso** y lo expone con un túnel HTTPS gratuito sin registro (ej. `cloudflared tunnel --url http://127.0.0.1:8765`, o Tailscale/ngrok opcional).
3. **Delegación transparente desde el Studio local:** pegás la URL del túnel + Token en el Paso 1 / Paso 5 de `codi-studio`. Todo lo liviano (editor de tools, CSV, corpus, CDNV en CPU local, servidor de prueba) sigue en tu PC; al apretar **Entrenar**, `codi-studio` sube solo el JSONL de la rama (`~1–5 MiB`), recibe las barras de progreso `@@TP` en vivo por SSE en tu consola local, y **descarga cada `.toolpack` (`~14–26 MiB`) y `.codirouter` (`~2.5 MiB`) apenas termina** (si Colab corta la sesión, no perdés las ramas ya terminadas).
4. **Agnóstico del proveedor:** el mismo worker sirve exactamente igual para Google Colab, RunPod, Vast.ai, Kaggle o una PC con GPU en tu red local.

### 5B. Alternativa Sin Túneles: Exportar `.ipynb` + Bundle `.zip`
Para redes con firewalls corporativos estrictos, `codi-studio` exporta un `studio_bundle.zip` (con `specs/`, `split/*.jsonl` y un `train_in_colab.ipynb` pre-configurado). Lo subís a Colab, corrés **Ejecutar todo** (con backup opcional en Google Drive) e importás el `toolpacks.zip` resultante directo en el Paso 6 del Studio para evaluar, levantar `codi-server` y publicar en Hugging Face Hub.

