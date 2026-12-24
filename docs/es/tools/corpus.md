# Guía de Generación de Corpus, Particionado y Auditoría CDNV para Tool Tree

> Idioma: **Español** | [English Version](../../en/tools/corpus.md) | [Guía de Entrenamiento Tool Tree](train.md) | [Documentación Completa (ES)](../README.md) | [Arquitectura (EN)](../../en/architecture.md)

Esta guía cubre todo el **flujo de ingeniería de datos previo al entrenamiento** para Tool Trees de `codi-engine`: cómo definir `tools_schema.json` y `tree_spec.json`, generar corpus JSONL balanceados con [`tools/train/gen_corpus.py`](../../../tools/train/gen_corpus.py) (con un LLM teacher OpenAI-compatible o en modo `--offline-template`), deduplicar por similitud de n-gramas / Jaccard, particionar con **cero data leakage** mediante `codi_train.py split-tree`, y auditar choques entre ramas o herramientas con **CDNV direccional** (`codi_train.py cdnv`) antes de gastar horas de GPU entrenando adaptadores `.toolpack`.

---

## 1. Dónde Entra Cada Paso en el Workflow Completo de Entrenamiento

El pipeline separa la **iteración rápida sobre datos y geometría** (izquierda) del **entrenamiento en GPU y publicación** (derecha):

```mermaid
flowchart LR
    SCHEMA["tools_schema.json"]
    GEN["gen_corpus.py (generar + dedup Jaccard)"]
    SPLIT["codi_train.py split-tree (0 data leakage)"]
    CDNV["codi_train.py cdnv (auditar choques antes de GPU)"]
    FIX["Ajustar frases o tree_spec.json"]
    PB["prepare-base (.bacodi base congelada)"]
    TP["toolpack (LoRA por rama + Trie)"]
    RT["router (calibrar sobre router_cal.jsonl)"]
    EVAL["eval_tooltree_detailed.py (eval_holdout.jsonl)"]
    HUB["manifest / publish-hf (codi-manifest.json)"]

    SCHEMA --> GEN --> SPLIT --> CDNV
    CDNV -. "CDNV_dir >= 0.15 (iterar pre-GPU)" .-> FIX -. "re-particionar y medir" .-> SPLIT
    CDNV -- "separacion limpia" --> PB --> TP --> RT --> EVAL --> HUB
```

> **Bucle de iteración previo a GPU (`cdnv -> ajustar -> cdnv`):** ejecutá siempre `codi_train.py cdnv` sobre los latentes $z_{K-1}$ del modelo base congelado **antes** de entrenar los `.toolpack`. Si dos ramas o herramientas muestran alto solapamiento ($\mathrm{CDNV}_{\mathrm{dir}} \ge 0.15$), ajustá frases contrastivas o reagrupá las ramas en `tree_spec.json`, volvé a correr `split-tree` y repetí `cdnv` (en `< 1 s` sobre `.npz` cacheados o pocos segundos en base congelada) antes de invertir tiempo de GPU entrenando LoRAs.

---

## 2. Cómo Armar `tools_schema.json` y `tree_spec.json`

### 2.1 `tools_schema.json` (Esquema Estándar OpenAI de Herramientas)

[`tools/train/gen_corpus.py`](../../../tools/train/gen_corpus.py) acepta cualquier lista estándar OpenAI de herramientas (`[{"type": "function", "function": {...}}]`, `{"tools": [...]}` o lista plana `[{"name": ..., "parameters": {...}}]`) de cualquier dominio:

```json
[
  {
    "type": "function",
    "function": {
      "name": "audio_set",
      "description": "Ajusta el nivel de volumen de un canal de audio.",
      "parameters": {
        "type": "object",
        "properties": {
          "channel": {"type": "string", "enum": ["master", "music", "voice", "alerts"]},
          "level": {"type": "integer", "minimum": 0, "maximum": 100},
          "fade_ms": {"type": "integer", "minimum": 0, "maximum": 5000}
        },
        "required": ["channel", "level"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "calendar_add",
      "description": "Agenda un nuevo evento en el calendario.",
      "parameters": {
        "type": "object",
        "properties": {
          "title": {"type": "string"},
          "date": {"type": "string"},
          "time": {"type": "string"}
        },
        "required": ["title", "date", "time"]
      }
    }
  }
]
```

### 2.2 `tree_spec.json` (Árbol Plano o Jerárquico de 1..4 Niveles)

`tree_spec.json` define cada rama hoja con su `parent` opcional y su lista de `tools`. La conversación general (`"prose"`) **nunca** se declara como rama `.toolpack` — siempre es la clase 0 en la raíz (`0` LoRA).

```json
{
  "branches": {
    "audio": {
      "parent": "",
      "description": "Control de volumen y silencio por canal de audio",
      "tools": ["audio_set", "audio_mute"]
    },
    "calendar": {
      "parent": "",
      "description": "Creación y consulta de eventos de calendario",
      "tools": ["calendar_add", "calendar_list"]
    },
    "devops/git": {
      "parent": "devops",
      "description": "Ramas Git, estado del repositorio y pull requests",
      "tools": ["git_create_branch", "git_status"]
    },
    "escalate": {
      "parent": "",
      "description": "Derivación de consultas complejas o fuera de alcance",
      "tools": ["escalate"]
    }
  }
}
```

---

## 3. Generación de Corpus Balanceado con `gen_corpus.py`

[`tools/train/gen_corpus.py`](../../../tools/train/gen_corpus.py) genera filas JSONL en ChatML limpio (**sin bloque `<tools>`** ni system prompt por defecto), cubriendo cuatro categorías balanceadas:

1. **Llamados exactos a herramientas** — salida determinista `<tool_call>\n<function=...>\n<parameter=...></parameter>\n</function>\n</tool_call><|im_end|>` con estado dinámico `Estado: {...}` (`es`, `pt`) o `State: {...}` (`en`).
2. **Casos de parámetro faltante** (`--missing-param-fn pedir_aclaracion` o `ask_clarification`) — omite un parámetro requerido y guarda `"tool": "<herramienta_original>"` en los metadatos para que `split-tree` lo asigne automáticamente a la rama hoja de esa herramienta.
3. **Pares contrastivos de entidad faltante en estado** (`--grounding-missing-ratio 0.15`) — clona automáticamente una fracción de filas válidas removiendo del estado JSON la entidad referenciada, para que cada hoja aprenda abstención fundada sin alucinar entidades inexistentes (`0.0` desactiva).
4. **Derivación / escalamiento** (`--escalate-fn derivar` o `escalate`) — pedidos complejos, multi-paso o fuera de dominio que corresponden a una rama hermana de Nivel 1.
5. **Prosa general (negativos)** (`kind="prose"`, `branch="prose"`) — preguntas y respuestas generales usadas como negativos para el router y como `--negatives` al entrenar cada `.toolpack`.

### Auditoría de Capacidad v2 por Dimensión Latente `D` y Deduplicación Online con Mini-Encoder

- **Auditoría de capacidad por rama (`--tree-spec`, `--model-hidden-size`, `--bacodi`):** `gen_corpus.py` evalúa cuántas herramientas y parámetros concentra cada rama hoja en función de la dimensión latente $D$ del modelo objetivo (leída automáticamente desde `--bacodi` o indicada con `--model-hidden-size`, default `2560`), alertando antes de entrenar si una rama está sobrecargada.
- **Filtro online de casi-duplicados latentes (`--mini-encoder`, `--online-dedup-cos`):** al pasar un checkpoint `.pt` de `MiniEncoder` destilado, `gen_corpus.py` descarta en vivo prompts semánticamente casi idénticos durante la generación.

### Modo A — Con LLM Teacher (Cualquier Endpoint OpenAI-Compatible)

Funciona con OpenAI, vLLM, SGLang, llama.cpp server o cualquier endpoint `/v1/chat/completions`:

```bash
python3 tools/train/gen_corpus.py \
  --tools-schema ./tools_schema.json \
  --tree-spec ./tree_spec.json \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --output ./data/raw/train.jsonl \
  --eval-out ./data/raw/eval.jsonl \
  --eval-ratio 0.20 \
  --language es \
  --api-base https://api.openai.com/v1 \
  --api-key "$OPENAI_API_KEY" \
  --model gpt-4o-mini \
  --per-tool 40 \
  --missing-per-tool 6 \
  --grounding-missing-ratio 0.15 \
  --escalate-count 30 \
  --prose-count 80 \
  --missing-param-fn pedir_aclaracion \
  --escalate-fn derivar \
  --dedup-threshold 0.85 \
  --seed 42
```

**Qué hace la ruta del teacher**

- **Registros variados:** cada lote pide otra forma de hablar (mensajes cortos, coloquial, indirecto, amable, apurado, con contexto). `--language es_ar` usa voseo rioplatense.
- **Etiquetas validadas:** se descarta toda fila con parámetros fuera del esquema, fechas relativas donde se pide `YYYY-MM-DD`, valores que el mensaje no dice o nombres internos de funciones en el texto.
- **Segunda lectura a ciegas (`--teacher-verify`, activa por defecto):** el teacher vuelve a etiquetar cada mensaje sin ver la primera respuesta. Solo quedan los que coinciden. Consume más tokens; se apaga con `--no-teacher-verify`.
- **Prosa en cuatro temas:** charla, preguntas generales, pedidos de escritura y frases parecidas a las herramientas que no piden ninguna acción. Conviene que la prosa sea entre 30% y 50% del corpus.
- **Estado parcial (`--state-ratio 0.5`):** la mitad de los pedidos va sin `Estado`, como en un chat real.
- `--concurrency` fija los pedidos simultáneos y `--teacher-extra-body` agrega campos propios del servidor, por ejemplo `'{"chat_template_kwargs": {"enable_thinking": false}}'` en vLLM con modelos que razonan.

El resumen incluye `teacher_rejected` con la cantidad de descartes por motivo.

### Modo B — Modo Offline por Plantillas (Sin API Key, Scaffolding y CI)

> **Solo para pruebas y scaffolding.** Este modo arma las frases con el nombre de la función, así que un modelo entrenado con ellas falla ante pedidos naturales. Para un corpus real usá el Modo A.

Con `--offline-template`, el script sintetiza ejemplos deterministas y variados directamente a partir de los tipos JSON Schema (`enum`, `integer`, `number`, `boolean`, `string`, `array`) sin llamadas de red:

```bash
python3 tools/train/gen_corpus.py \
  --tools-schema examples/train_minimal/tools_schema.json \
  --tree-spec examples/train_minimal/tree_spec.json \
  --model-hidden-size 2560 \
  --output ./out/raw/train.jsonl \
  --eval-out ./out/raw/eval.jsonl \
  --eval-ratio 0.20 \
  --language es \
  --offline-template \
  --per-tool 24 \
  --missing-per-tool 5 \
  --grounding-missing-ratio 0.15 \
  --escalate-count 20 \
  --prose-count 40 \
  --missing-param-fn pedir_aclaracion \
  --escalate-fn escalate \
  --dedup-threshold 0.85 \
  --seed 42
```

### Deduplicación por Similitud de N-Gramas / Jaccard

Ambos modos ejecutan `deduplicate_by_jaccard()` ([`tools/train/corpus_tools.py`](../../../tools/train/corpus_tools.py)) antes de escribir a disco:

- Los duplicados exactos normalizados se descartan siempre.
- Todo candidato cuya similitud Jaccard de n-gramas $\mathrm{J}(A, B) = \frac{|A \cap B|}{|A \cup B|}$ contra un prompt ya conservado alcance `--dedup-threshold` (por defecto `0.85`, `--dedup-ngram 3`, `--dedup-mode char|word`) se elimina para evitar memorización redundante.
- Pasá `--dedup-threshold 0` si solo querés deduplicación exacta.

---

## 4. Particionado sin Data Leakage (`codi_train.py split-tree`)

`codi_train.py split-tree` invoca `split_corpus_for_tree()` en [`tools/train/corpus_tools.py`](../../../tools/train/corpus_tools.py) y genera todos los archivos listos para `toolpack`, `router` y `eval_tooltree_detailed.py`:

```bash
python3 tools/train/codi_train.py split-tree \
  --train ./out/raw/train.jsonl \
  --eval ./out/raw/eval.jsonl \
  --tree-spec examples/train_minimal/tree_spec.json \
  --output ./out/split \
  --prose-neg-max 400 \
  --router-cal-per-branch 100 \
  --missing-param-fn pedir_aclaracion \
  --missing-param-max-ratio 0.15 \
  --seed 42
```

### Garantías de `split-tree`

| Garantía | Detalle |
|---|---|
| **Limpieza automática de `<tools>`** | Aplica `strip_tools_from_prompt(..., short_system="")` en cada fila de train y eval (soporta Formato A y Formato B OpenAI `messages`). |
| **Asignación a rama hoja** | Resuelve cada llamado según `tree_spec.json`; asigna `missing_param_fn` a la rama de su herramienta original mediante los metadatos `tool`/`herramienta`; asigna prosa a `"prose"`. |
| **Balanceo de `missing_param_fn`** | Limita la proporción de `pedir_aclaracion` / `ask_clarification` a `--missing-param-max-ratio` (default `0.15`) por rama hoja para evitar sobredisparo ante pedidos completos. |
| **`0` data leakage estricto** | `router_cal.jsonl` se construye **estrictamente desde `--train`**. `eval_holdout.jsonl` proviene de `--eval`, se deduplica internamente y filtra cualquier prompt cuyo texto normalizado haya aparecido en `--train`. |
| **Progreso lineal `@@TP`** | Reporta avance lineal (`hecho`/`total`/`unidad`) en todas las etapas (`cargar_spec`, `procesar_train`, `balancear_escribir`, `procesar_eval`). |

### Estructura de Salida

```text
out/split/
├── audio.jsonl           # Corpus de entrenamiento de la rama hoja "audio" (con missing_param acotado)
├── calendar.jsonl        # Corpus de entrenamiento de la rama hoja "calendar"
├── devops_git.jsonl      # Sub-rama jerárquica "devops/git" (archivo sanitizado, parent="devops")
├── escalate.jsonl        # Rama Nivel 1 de derivación / escalamiento
├── prosa_neg.jsonl       # Hasta --prose-neg-max negativos de prosa (--negatives de toolpack)
├── router_cal.jsonl      # Dataset balanceado multi-rama + prosa (ESTRICTAMENTE desde train)
├── eval_holdout.jsonl    # Hold-out limpio y deduplicado (0 solapamiento con train/router_cal)
└── split_summary.json    # Resumen con conteos, ratios de missing_param y auditoría de leakage
```

---

## 5. Diagnóstico CDNV v2 y Mini-Encoder Acoplado (`cdnv`, `mini-encoder`)

Antes de entrenar los adaptadores `.toolpack` en GPU, auditá si tus ramas (o herramientas dentro de una rama) se pisan en el espacio latente post-CODI $z_{K-1}$ del modelo base congelado usando **CDNV v2**: CDNV Direccional (*Class-Distance Normalized Variance*, arXiv 2603.03530) junto con **LOO-CODIRT03** (precisión leave-one-out del router), dimensión efectiva **$D_{\mathrm{eff}}$** y razón de contracción CODI **$\rho_{\mathrm{codi}}$**.

### Definición y Métricas v2

Cada vector latente $x \in \mathbb{R}^{D}$ se normaliza sobre la esfera unitaria de `RMSNorm`: $x_{\mathrm{unit}} = \frac{x}{\|x\|_2}\sqrt{D}$. Para cada par de clases $(A, B)$ con centroides $\mu_A, \mu_B$, vector diferencia $d = \mu_B - \mu_A$ y dirección unitaria $u = d / \|d\|_2$:

$$\mathrm{Var}_A = \frac{1}{|A|} \sum_{x \in A} \big((x - \mu_A) \cdot u\big)^2, \qquad \mathrm{Var}_B = \frac{1}{|B|} \sum_{x \in B} \big((x - \mu_B) \cdot u\big)^2$$

$$\mathrm{CDNV}_{\mathrm{dir}}(A, B) = \frac{\mathrm{Var}_A + \mathrm{Var}_B}{2\,\|d\|_2^2}$$

Además de $\mathrm{CDNV}_{\mathrm{dir}}$, el reporte CDNV v2 incluye:
- **`LOO-CODIRT03`**: precisión exacta leave-one-out del router Spherical K-Means `CODIRT03` sobre los mismos latentes (predictor directo de la precisión de routing en producción).
- **`D_eff`**: dimensionalidad efectiva (participation ratio) de la nube latente.
- **`rho_codi`**: razón que mide cuánto contraen los pasos CODI la dispersión intra-clase frente a la separación inter-clase.

### Cómo Interpretar los Umbrales

| Rango de $\mathrm{CDNV}_{\mathrm{dir}}$ | Severidad | Interpretación y Acción |
|---|---|---|
| **`< 0.03`** | `OK` | **Clases bien separadas.** El router `CODIRT03` o MLP sobre $z_{K-1}$ separará estas ramas con alta precisión. |
| **`0.03 – 0.15`** | `WARN` | **Solapamiento moderado.** Revisá `misplaced_examples` en el JSON y sumá frases contrastivas si hay pedidos ambiguos en el borde. |
| **`>= 0.15`** | `HIGH` | **Alto choque (`suggested_merges`).** Las dos nubes se pisan a lo largo del eje entre sus centroides. Conviene contrastar frases/descripciones **o** fusionar/reagrupar en `tree_spec.json` antes de entrenar los `.toolpack`. |

### Destilar un Mini-Encoder Acoplado al Modelo (`codi_train.py mini-encoder`)

Para iterar frases o ejecutar deduplicación latente online (`gen_corpus.py --mini-encoder`) sin recargar el `.bacodi` completo, destilá un `MiniEncoder` bidireccional compacto de 2 capas (`--d-mini 256`, `--n-layers 2`) sobre los latentes $z_{K-1}$ cacheados:

```bash
python3 tools/train/codi_train.py mini-encoder \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --base Qwen/Qwen3.5-4B \
  --latents ./out/router_cal_latents.npz \
  --data ./out/split/router_cal.jsonl \
  --output ./runs/mini_encoder.pt \
  --d-mini 256 --n-layers 2 --epochs 8 \
  --device cuda:0
```

### Comandos de `codi_train.py cdnv`

```bash
# Opción 1 — Extraer z_{K-1} directo con codi-engine sobre el .bacodi cuantizado (0 pesos PyTorch!)
python3 tools/train/codi_train.py cdnv \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --data ./out/split/router_cal.jsonl \
  --label-field branch \
  --engine-backend auto \
  --cdnv-warn 0.03 \
  --cdnv-high 0.15 \
  --save-latents ./out/router_cal_latents.npz \
  --out-json ./out/cdnv_report.json \
  --device cuda:0

# Opción 1b — Auditoría CDNV v2 ultrarrápida con un Mini-Encoder destilado (sin cargar .bacodi)
python3 tools/train/codi_train.py cdnv \
  --mini-encoder ./runs/mini_encoder.pt \
  --data ./out/split/router_cal.jsonl \
  --label-field branch \
  --out-json ./out/cdnv_mini_report.json

# Opción 1c — Auditar CDNV automáticamente apenas termina gen_corpus.py
python3 tools/train/gen_corpus.py \
  --tools-schema ./examples/train_minimal/tools_schema.json \
  --tree-spec ./examples/train_minimal/tree_spec.json \
  --output ./out/corpus_train.jsonl --offline-template \
  --audit-cdnv-bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --audit-backend auto --audit-cdnv-json ./out/cdnv_audit.json

# Opción 2 — Re-análisis instantáneo en CPU (< 1 s) desde .npz pre-extraído (arrays 'X' e 'y')
python3 tools/train/codi_train.py cdnv \
  --latents ./out/router_cal_latents.npz \
  --cdnv-warn 0.03 \
  --cdnv-high 0.15 \
  --out-json ./out/cdnv_report.json
```

El reporte JSON entrega `worst_pairs` (ordenados por `cdnv_dir` descendente), `per_class` (peor vecina de cada clase), `misplaced_examples` (ejemplos cuyo centroide más cercano pertenece a otra clase) y `suggested_merges` (pares con `cdnv_dir >= cdnv_high`). También podés pasar `--label-field tool` para auditar choques herramienta-contra-herramienta dentro de una rama densa.

---

## 6. Ejemplo Mínimo Ejecutable (`examples/train_minimal/`)

Probá todo el pipeline de corpus en CPU en menos de 2 segundos:

```bash
bash examples/train_minimal/run_minimal.sh
```

Este script usa [`examples/train_minimal/tools_schema.json`](../../../examples/train_minimal/tools_schema.json) (`audio_set`, `audio_mute`, `calendar_add`, `calendar_list`) y [`examples/train_minimal/tree_spec.json`](../../../examples/train_minimal/tree_spec.json) (`audio`, `calendar`, `escalate`) para correr `gen_corpus.py --offline-template` -> `codi_train.py split-tree` -> `codi_train.py inspect`, y deja impresos los comandos listos de `prepare-base`, `cdnv`, `toolpack`, `router` y `manifest`.
