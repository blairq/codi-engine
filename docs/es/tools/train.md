# Guía de Entrenamiento e Instrumentación del Tool Tree

> Idioma: **Español** | [English Version](../../en/tools/train.md) | [Guía Visual (20 Herramientas)](quickstart-20-tools.md) | [Guía de Corpus y CDNV](corpus.md) | [Documentación Completa (ES)](../README.md) | [Arquitectura (EN)](../../en/architecture.md) | [Hugging Face Hub (EN)](../../en/huggingface-hub.md)

Esta guía explica paso a paso cómo estructurar el corpus JSONL, diseñar e instrumentar un **Tool Tree jerárquico** (1..4 niveles), auditar la separación entre ramas, entrenar adaptadores modulares **`.toolpack`** (`CODITP01`), calibrar routers **`MlpRouterTree`** (`CODIRT01`), recalibrar localmente una sub-rama sin tocar el resto del árbol y publicar releases versionados en Hugging Face Hub mediante [`tools/train/codi_train.py`](../../../tools/train/codi_train.py).

Si buscás un recorrido visual y copiable de punta a punta con 20 herramientas desde cero (diagrama SVG, tabla de tiempos/VRAM y servidor Hot-Plug), empezá por la **[Guía Visual: 20 Herramientas](quickstart-20-tools.md)**. Para generar corpus desde `tools_schema.json`, deduplicar por n-gramas / Jaccard, particionar sin data leakage (`split-tree`) y auditar choques con CDNV direccional (`cdnv`), consultá la **[Guía de Corpus y CDNV](corpus.md)** y el ejemplo ejecutable en CPU en [`examples/train_minimal/`](../../../examples/train_minimal/).

---

## Workflow Completo del Tool Tree

```mermaid
flowchart LR
    SCHEMA["tools_schema.json"]
    GEN["gen_corpus.py (generar + dedup)"]
    SPLIT["codi_train.py split-tree (0 leakage)"]
    CDNV["codi_train.py cdnv (auditar choques)"]
    FIX["Ajustar frases o tree_spec.json"]
    PB["prepare-base (.bacodi)"]
    TP["toolpack (LoRA por rama)"]
    RT["router (router_cal.jsonl)"]
    EVAL["eval_tooltree_detailed.py"]
    HUB["manifest / publish-hf"]

    SCHEMA --> GEN --> SPLIT --> CDNV
    CDNV -. "CDNV_dir >= 0.15 (iterar pre-GPU)" .-> FIX -. "re-particionar y medir" .-> SPLIT
    CDNV -- "bien separadas" --> PB --> TP --> RT --> EVAL --> HUB
```

> **Iterá antes de entrenar en GPU con `cdnv` y `mini-encoder`:** antes de gastar tiempo de GPU entrenando `.toolpack`s, corré `codi_train.py cdnv` sobre los latentes $z_{K-1}$ del modelo base congelado (o mediante un checkpoint destilado `--mini-encoder`) para inspeccionar las métricas **CDNV v2** (`CDNV_dir`, `LOO-CODIRT03`, `D_eff`, `rho_codi`) y detectar ramas o herramientas que se pisan ($\mathrm{CDNV}_{\mathrm{dir}} \ge 0.15$). Iterá el bucle `cdnv -> ajustar frases o tree_spec.json -> split-tree -> cdnv` hasta lograr una separación limpia.

---

## 1. Formato del Corpus JSONL (Sin `<tools>` ni System Prompt por Defecto)

`codi-engine` hornea el conocimiento de las herramientas directamente en los pesos modulares LoRA en lugar de inyectar miles de tokens `<tools>` en cada prompt. Por defecto, [`tools/train/dataset.py`](../../../tools/train/dataset.py) elimina los bloques `<tools>...</tools>` cuando `--bake-tools` está activo y **no inyecta ningún system prompt por defecto** (`DEFAULT_SHORT_SYSTEM = ""`).

El cargador soporta de forma transparente dos formatos JSONL (incluso mezclados en un mismo archivo):

### Formato A — `prompt` / `completion`

```json
{"prompt": "<|im_start|>user\nAgendá una reunión de arquitectura mañana a las 10:00 con Lucía<|im_end|>\n<|im_start|>assistant\n", "completion": "<tool_call>\n<function=calendar_create_event>\n<parameter=title>Reunión de arquitectura</parameter>\n<parameter=date>mañana</parameter>\n<parameter=time>10:00</parameter>\n<parameter=attendees>Lucía</parameter>\n</function>\n</tool_call><|im_end|>", "kind": "tool"}
{"prompt": "<|im_start|>user\nExplicá la diferencia entre TCP y UDP en dos oraciones.<|im_end|>\n<|im_start|>assistant\n", "completion": "TCP está orientado a conexión y garantiza entrega ordenada y confiable. UDP es sin conexión y prioriza menor latencia sobre confiabilidad.<|im_end|>", "kind": "prose"}
```

### Formato B — OpenAI `messages`

```json
{"messages": [{"role": "user", "content": "Creá una rama llamada feat/auth desde main"}, {"role": "assistant", "content": "<tool_call>\n<function=git_create_branch>\n<parameter=name>feat/auth</parameter>\n<parameter=base>main</parameter>\n</function>\n</tool_call>"}], "kind": "tool"}
```

- Valores de `kind`: `"tool"`, `"prose"` u `"other"` (si se omite, se infiere automáticamente a partir de `<tool_call>` / `<function=`).
- Campo opcional `"think"` (o prefijo `<think>...</think>`): se utiliza como traza docente en entrenamiento monolítico CODI (`codi_train.py train --codi-steps K`).
- **Dataset multi-rama para el router (`router`):** cada fila agrega el campo `"branch"` con valor `"prose"`, `"<nombre_rama>"` o compuesto `"<rama_a>+<rama_b>"`:

```json
{"prompt": "<|im_start|>user\n¿Cuál es la capital de Japón?<|im_end|>\n<|im_start|>assistant\n", "branch": "prose"}
{"prompt": "<|im_start|>user\nSilenciá las notificaciones de audio<|im_end|>\n<|im_start|>assistant\n", "branch": "audio"}
{"prompt": "<|im_start|>user\nListá los pull requests abiertos en el repo api<|im_end|>\n<|im_start|>assistant\n", "branch": "devops/git"}
{"prompt": "<|im_start|>user\nSilenciá el audio y agendá una daily a las 9<|im_end|>\n<|im_start|>assistant\n", "branch": "audio+calendar"}
```

Inspeccioná cualquier corpus antes de entrenar:

```bash
python3 tools/train/codi_train.py inspect \
  --data ./data/calendar/ \
  --tokenizer Qwen/Qwen3.5-4B \
  --bake-tools
```

---

## 2. Cómo Diseñar e Instrumentar el Árbol de Herramientas (1..4 Niveles)

Un Tool Tree bien diseñado mantiene cada hoja acotada (idealmente 5–30 herramientas afines) y separa limpiamente **prosa**, **derivación** y **clarificación por falta de datos**:

```text
Raíz (Nivel 1 — root.codirouter, parent="")
├── clase 0: prose                  <-- NO es un .toolpack (0 LoRA, base congelada a 242,3 tok/s)
├── escalation                      <-- Rama hermana Nivel 1 (derivación a modelo mayor / flujo externo)
├── audio                           <-- Rama Nivel 1 (o nodo padre de audio/*)
│   ├── audio/mixer                 <-- Hoja Nivel 2 (--parent audio --tree-depth 2)
│   └── audio/dsp                   <-- Hoja Nivel 2 (--parent audio --tree-depth 2)
├── calendar                        <-- Hoja Nivel 1 (incluye casos de clarificación propios de calendar)
└── devops                          <-- Nodo padre Nivel 1 (devops.codirouter, parent="devops")
    ├── devops/git                  <-- Hoja Nivel 2 (--parent devops --tree-depth 2)
    └── devops/k8s                  <-- Nodo padre Nivel 2 (devops_k8s.codirouter)
        └── devops/k8s/logs         <-- Hoja Nivel 3 (--parent devops/k8s --tree-depth 3)
```

### Tres Reglas Clave de Instrumentación

1. **Nivel 1 raíz — Prosa es siempre `clase 0` (`0` LoRA):**
   - Nunca entrenes un `.toolpack` para conversación general.
   - Incluí ejemplos variados de prosa (`"branch": "prose"`) en el dataset del router raíz y pasá `--negatives ./prose_negatives.jsonl` al entrenar cada rama para calibrar con precisión su sonda binaria y prototipo negativo.
   - **¿Querés bloquear la charla en prosa (modo Solo Tools)?** **No** agregues un system prompt ("no respondas en prosa") porque desplaza $z_{K-1}$, gasta tokens de prefill y sigue siendo probabilístico. En su lugar, activá `disable_prose` en el motor (enmascara la `clase 0` en el router raíz y deriva todo a tus ramas de herramientas o a `escalation`):
     - Al arrancar: `--no-prose` en `codi-server` o `codi_cli.py`
     - En vivo por HTTP (sin reiniciar): `POST /v1/router/config` con `{"disable_prose": true}` (o `false` para volver a permitir prosa)
     - En la Web UI: tildá **"Solo tools (bloquear prosa)"** en el panel Tool Tree
     - En C / Python API: `RouterConfig(disable_prose=True)` con `set_router_config(...)`
2. **Escalamiento Zero-Shot vía Régimen Epistémico `D` (reemplaza cartuchos `escalate` supervisados):**
   - Preferí el **Detector Epistémico** integrado (`codi_runtime.epistemic`) en lugar de entrenar una rama supervisada `escalate`. Las ramas negativas supervisadas intentan modelar el complemento infinito del dominio y suelen colisionar en CDNV con ramas reales; el Régimen `D` (`Frontera Epistémica`) detecta consultas OOD, cavidades inter-cluster y alta entropía factual en modo **Zero-Shot** mediante `r_perp_raw`, `d_maha_cls` y `h_payload`. Consultá la **[Guía del Detector Epistémico y Conocimiento](../detector-epistemico-y-conocimiento.md)**.
   - Solo entrená una rama dedicada Nivel 1 (`--branch escalation`) si tu flujo requiere emitir explícitamente un `<function=escalate_request>` estructurado para un conjunto bien acotado de intenciones.
3. **Hojas — Clarificación (`pedir_aclaracion` / `ask_clarification`) adentro de cada hoja `.toolpack`:**
   - Saber si falta un parámetro obligatorio (por ejemplo, fecha/hora en `calendar_create_event`, o rama destino en `git_merge`) depende de las entidades y el esquema de **esa** rama específica.
   - Incluí entre `10 %` y `20 %` de ejemplos de clarificación dentro del corpus de cada hoja `.toolpack` (ya sea mediante una herramienta estructurada `<function=pedir_aclaracion>` / `<function=ask_clarification>` o una pregunta breve y directa), evitando que el modelo adivine parámetros inexistentes o caiga erróneamente en prosa.

---

## 3. Selección del Perfil `.toolpack`

El formato `.toolpack` es disperso y almacena únicamente los pares `(layer_idx, target_id)` del perfil seleccionado (`Qwen3.5-4B`, 32 capas):

| Perfil `.toolpack` | Capas activas | Proyecciones (`LoraTargetId`) | Tamaño FP16 (`r=8`) | Tamaño FP16 (`r=16`) | Cuándo usarlo |
|---|---|---|---:|---:|---|
| `toolpack_lite` | `16..31` | `GDN_OUT`, `ATTN_O`, `MLP_DOWN` | `4,50 MiB` | `9,00 MiB` | Hojas chicas (1–8 tools), despliegues CPU / edge |
| **`toolpack_std`** *(default)* | `16..31` | `GDN_IN_QKV`, `GDN_OUT`, `ATTN_Q/V/O`, `MLP_DOWN` | **`7,34 MiB`** | **`14,69 MiB`** | Mejor balance general calidad / tamaño / velocidad |
| **`toolpack_knowledge`** | `10..31` | `GDN_OUT`, `ATTN_O`, `MLP_GATE/UP/DOWN` | `15,50 MiB` | **`31,00 MiB`** | Cartuchos de conocimiento puro (`--pack-mode knowledge`, memoria FFN clave-valor) |
| **`toolpack_rich`** | `16..31` | `GDN_IN_QKV`, `GDN_OUT`, `ATTN_Q/K/V/O`, `MLP_GATE/UP/DOWN` | `13,34 MiB` | **`26,69 MiB`** | Ramas densas (10–30+ tools) o esquemas complejos |
| `toolpack_all_mid` | `0..31` | `GDN_OUT`, `ATTN_O`, `MLP_DOWN` | `9,00 MiB` | `18,00 MiB` | Dominios con sintaxis muy distinta al modelo base |
| `toolpack_full` | `0..31` | Las 10 proyecciones principales (`0..9`) | `29,06 MiB` | `58,13 MiB` | Macro-ramas de 50+ herramientas |

> **Por qué la mitad superior (`16..31`) es el estándar:** las capas `0..15` extraen la semántica compartida durante `prefill + K pasos CODI` en el modelo base congelado, mientras las capas `16..31` gobiernan la elección de herramienta, extracción de argumentos y sintaxis `<tool_call>`, reduciendo el archivo a la mitad y minimizando interferencia en composición `top-2`.

---

## 4. Comandos Exactos del Pipeline (`codi_train.py`)

### Paso 1 — `prepare-base`: Preparar el Modelo Base Congelado (`.bacodi`)

Se ejecuta **una sola vez** por linaje de modelo base. Exporta un `.bacodi` limpio (`0` `<tools>`, `0` system prompt por defecto, vocabulario amplio de `49.152` tokens protegiendo bytes, etiquetas XML y puntuación JSON, rotación Hadamard `Q_res` en `FP64`) junto con `base_meta.json` (`base_fingerprint_sha256`).

Pasá `--atomic-tool-tokens` para agregar tokens atómicos universales de sintaxis XML de tool-calls (más puntuación JSON de estado con `--atomic-json-tokens`, activo por defecto junto con el flag) inicializados con Fast Vocabulary Transfer (FVT). Opcionalmente pasá `--train-state-reader-steps N` (con `--state-reader-layer-end 3`) para precalentar los tokens atómicos y el lector de estado en capas bajas `L0..L3` con ancla KL de prosa antes de fusionar en la base congelada:

```bash
python3 tools/train/codi_train.py prepare-base \
  --base Qwen/Qwen3.5-4B \
  --output ./runs/base \
  --model-prefix base \
  --profiles w4_lm8_g32,e8_mlp_w3_gdn \
  --vocab-max 49152 \
  --codi-steps 4 \
  --atomic-tool-tokens \
  --train-state-reader-steps 0 \
  --vocab-corpus ./data/all_domains_sample.jsonl \
  --device cuda:0
```

### Paso 2 — `toolpack` y `train-tree`: Entrenar y Exportar Ramas Modulares

Durante el entrenamiento, `prefill + K pasos CODI` corren bajo `model.disable_adapter(), torch.no_grad()` y el gradiente fluye **solo** por `commit_steps = 1` + tokens de salida. Al exportar, las matrices LoRA se pre-rotan en `FP64` al espacio `Q_res`, se balancean por norma de Frobenius a `FP16`, se verifica paridad `< 2e-3` y se empaqueta el Trie propio (`Sección 4`) y el prototipo de router (`Sección 1B`).

**Flags v2 recomendados para `toolpack` y `train-tree`:**
- `--asvd-energy 0.98`: compresión exacta $r \times r$ Activation-Weighted SVD reteniendo 98% de energía de activación.
- `--readout-adapter` (`--readout-rank 32`): adaptador residual modular de rango $r$ justo antes de `lm_head` dentro del `.toolpack`.
- `--codi-distill-weight 0.15` (opcional `--codi-distill-min-weight`): destilación Logit-KL CODI intra-rama contra el plan simbólico.
- `--permute-state-lists`: equivariancia a permutaciones de listas de entidades no ordenadas en el estado JSON durante entrenamiento.
- `--entropy-value-focus`: pérdida 10:1 Entropy-Classified Value-Focus agnóstica al dominio (detecta automáticamente slots fundados vs texto abierto).
- `--fact-token-weight 2.5`: refuerzo de pérdida agnóstico al dominio sobre dígitos, códigos, unidades y entidades en cartuchos `--pack-mode knowledge` con `--profile toolpack_knowledge`.
- `--minority-floor 1.0`: piso mínimo de peso por función en `minority_balance` para no penalizar herramientas multimodales.
- `--devices 0,1` (`train-tree`): paraleliza el entrenamiento de ramas automáticamente en múltiples GPUs.

```bash
# Recomendado: entrenar todas las ramas modificadas/pendientes + router CODIRT03 en un comando (multi-GPU)
python3 tools/train/codi_train.py train-tree \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --tree-spec ./specs/tree_spec.json \
  --tools-schema ./specs/tools_schema.json \
  --split-dir ./out/split \
  --toolpacks-dir ./runs/toolpacks \
  --routers-dir ./runs/routers \
  --profile toolpack_std \
  --lora-r 16 --lora-alpha 16 --epochs 4 \
  --asvd-energy 0.98 \
  --readout-adapter \
  --codi-distill-weight 0.15 \
  --permute-state-lists \
  --entropy-value-focus \
  --minority-floor 1.0 \
  --devices 0,1

# O entrenar una rama hoja Nivel 1 individualmente: calendar
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch calendar \
  --description "Eventos de calendario, recordatorios y disponibilidad" \
  --data ./data/calendar/ \
  --negatives ./data/prose_negatives.jsonl \
  --output ./runs/toolpacks/calendar.toolpack \
  --profile toolpack_std \
  --lora-r 16 --lora-alpha 16 \
  --epochs 4 --lr 3e-4 --batch-size 8 --micro-batch 1 \
  --asvd-energy 0.98 --readout-adapter \
  --codi-distill-weight 0.15 --permute-state-lists \
  --commit-steps 1 --device cuda:0

# Rama dedicada Nivel 1: derivación / escalamiento
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch escalation \
  --description "Derivación de consultas complejas a modelo externo" \
  --data ./data/escalation/ \
  --negatives ./data/prose_negatives.jsonl \
  --output ./runs/toolpacks/escalation.toolpack \
  --profile toolpack_lite \
  --lora-r 16 --lora-alpha 16 \
  --epochs 3 --device cuda:0

# Cartucho de conocimiento puro (--pack-mode knowledge: prosa libre, has_trie=False)
# Declarar "mode": "knowledge" y "tools": [] en specs/tree_spec.json para incluirlo en train-tree
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch tech_manual \
  --pack-mode knowledge \
  --description "Manual técnico de referencia y procedimientos operativos" \
  --data ./data/tech_manual/ \
  --negatives ./data/prose_negatives.jsonl \
  --output ./runs/toolpacks/tech_manual.toolpack \
  --profile toolpack_std \
  --lora-r 16 --lora-alpha 16 --epochs 4 \
  --readout-adapter --readout-rank 32 \
  --asvd-energy 0.98 \
  --device cuda:0

# Sub-rama jerárquica Nivel 2: devops/git (con --parent devops)
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch devops/git \
  --parent devops \
  --tree-depth 2 \
  --description "Ramas Git, commits, diffs y pull requests" \
  --data ./data/devops_git/ \
  --negatives ./data/prose_negatives.jsonl \
  --output ./runs/toolpacks/devops_git.toolpack \
  --profile toolpack_std \
  --lora-r 16 --lora-alpha 16 \
  --asvd-energy 0.98 --readout-adapter \
  --epochs 4 --device cuda:0
```

### Paso 3 — `router` y `train_mlp_router_tree.py`: Calibrar Routing `CODIRT03` y Parada Dual Anytime (~10 s)

Calibrá el router sobre los estados latentes post-CODI $z_{K-1}$ del modelo base congelado **sin re-entrenar ningún LoRA**. Para árboles de producción, usá [`tools/train/train_mlp_router_tree.py`](../../../tools/train/train_mlp_router_tree.py) con **`CODIRT03`** (`--router-type mproto`, Spherical K-Means INT8), fusión opcional de latentes `k=0`/`k=4` (`--fuse-k0-k4`) y tabla compañera dual (`--dual-anytime`) para servir con **Anytime Banach CODIRT03** (`codi_server --banach-tau 0.70`):

```bash
# Recomendado: entrenar router CODIRT03 con fusión k=0/k=4 + tabla dual-anytime k=0
python3 tools/train/train_mlp_router_tree.py \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --tree-spec ./specs/tree_spec.json \
  --data ./out/split/router_cal.jsonl \
  --out-dir ./runs/routers \
  --router-type mproto \
  --fuse-k0-k4 --k0-weight 0.35 \
  --dual-anytime \
  --device 0

# Servir con parada temprana Anytime Banach CODIRT03 + Detector Epistémico:
python3 examples/codi_server/server.py \
  --model ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpacks-dir ./runs/toolpacks \
  --router ./runs/routers/root.codirouter \
  --banach-tau 0.70 \
  --epistemic-cal ./runs/routers/epistemic_cal.npz

# Calibración conjunta liviana vía codi_train.py router:
python3 tools/train/codi_train.py router \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpacks ./runs/toolpacks \
  --data ./data/val_multibranch.jsonl \
  --prose-threshold 0.50 \
  --multi-branch-tau 0.45 \
  --multi-branch-ratio 0.65 \
  --device cuda:0
```

### Paso 4 — `manifest` y `publish-hf`: Generar Manifiesto y Publicar en Hugging Face Hub

`codi_train.py manifest` inspecciona los binarios `.bacodi`, `.toolpack` y `.codirouter` mediante [`python/codi_runtime/hub.py`](../../../python/codi_runtime/hub.py), genera el archivo `codi-manifest.json` (`~2 KB`, `codi_hub_manifest_v1`) junto con la Model Card estándar `README.md`, y `publish-hf` publica todo en 1 solo repositorio de Hugging Face Hub creando los tags nativos del bundle (`v1.0.0`) y por rama (`tp/<branch>-v1`). Ver [docs/en/huggingface-hub.md](../../en/huggingface-hub.md) para el esquema completo y los endpoints `/v1/hub/install`.

```bash
# Generar codi-manifest.json (~2 KB) + Model Card README.md (preparando archivos en ./release)
python3 tools/train/codi_train.py manifest \
  --bacodi ./runs/base \
  --toolpacks ./runs/toolpacks \
  --routers ./runs/routers \
  --output-dir ./release \
  --stage-files \
  --repo-id org/qwen3.5-4b-codi-tooltree \
  --version v1.0.0 \
  --base Qwen/Qwen3.5-4B \
  --language en,es \
  --notes "Release inicial del Tool Tree"

# Publicar release completo en 1 solo repositorio de Hugging Face Hub (tags v1.0.0 + tp/<branch>-v1)
python3 tools/train/codi_train.py publish-hf \
  --output-dir ./release \
  --repo-id org/qwen3.5-4b-codi-tooltree \
  --version v1.0.0 \
  --tag-toolpacks \
  --commit-message "Release inicial v1.0.0"
```

---

## 5. Recalibración Local de una Sola Sub-Rama

Una ventaja central de `MlpRouterTree` es la **iteración localizada**. Si actualizás las herramientas de `devops/git` o agregás una nueva hija `devops/ci` debajo de `devops`:

1. **Re-entrená ÚNICAMENTE la hoja afectada** (`devops_git.toolpack` o `devops_ci.toolpack`) contra el mismo `.bacodi` base congelado (`~5–10 min`). El resto de los `.toolpack` no se modifica.
2. **Recalibrá ÚNICAMENTE el router del padre `devops`** (`routers/devops.codirouter`, `parent="devops"`) usando solo los ejemplos de las hijas `devops/*` (`~10 s`). Ni `root.codirouter` ni las ramas hermanas (`audio`, `calendar`, `escalation`) necesitan re-entrenarse.
3. **Actualizá en caliente** con `POST /v1/toolpacks/load` y publicá un tag individual (`tp/devops-git-v2`) en Hugging Face Hub **sin duplicar la base de `2,26 GiB`** gracias a la deduplicación por contenido de Git LFS:

```bash
# 1. Re-entrenar solo devops/git
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch devops/git --parent devops --tree-depth 2 \
  --data ./data/devops_git_v2/ \
  --output ./runs/toolpacks/devops_git.toolpack \
  --profile toolpack_std --lora-r 16 --epochs 4

# 2. Recalibrar solo el sub-grupo de devops
python3 tools/train/codi_train.py router \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpacks ./runs/toolpacks/devops_git.toolpack,./runs/toolpacks/devops_k8s.toolpack \
  --data ./data/val_devops_subbranch.jsonl

# 3. Actualizar incrementalmente el manifiesto y publicar + etiquetar solo la rama (tp/devops-git-v2)
python3 tools/train/codi_train.py publish-hf \
  --toolpacks ./runs/toolpacks/devops_git.toolpack \
  --routers ./runs/routers/devops.codirouter \
  --output-dir ./release --stage-files \
  --repo-id org/qwen3.5-4b-codi-tooltree \
  --version v1.0.1 --tag-toolpacks \
  --notes "Actualizacion devops/git v2 + router devops recalibrado"
```

---

## 6. Pipeline Monolítico SFT / CODI (`inspect`, `train`, `export`, `all`)

Si necesitás un único archivo `.bacodi` fusionado sin hot-plug modular, `codi_train.py` mantiene el flujo monolítico completo:

```bash
# Flujo completo: inspect -> train (CODI K=4 con BPTT) -> export (.bacodi w4 + e8)
python3 tools/train/codi_train.py all \
  --config tools/train/example_config.json \
  --data ./data/corpus_monolitico/ \
  --output ./runs/monolitico \
  --codi-steps 4 --bake-tools --fsdp
```

---

## Verificación y Evaluación

Tras entrenar el árbol, validá la precisión de routing, la exactitud de funciones por rama y la preservación de prosa con [`tools/eval_tooltree_detailed.py`](../../../tools/eval_tooltree_detailed.py):

```bash
python3 tools/eval_tooltree_detailed.py \
  --model ./runs/base/base-w4_lm8_g32.bacodi \
  --toolpacks-dir ./runs/toolpacks \
  --router ./runs/routers/root.codirouter \
  --data ./data/val_multibranch.jsonl
```
