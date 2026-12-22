# Guía Visual Paso a Paso: Entrenar un Tool Tree de 20 Herramientas desde Cero

> Idioma: **Español** | [English Version](../../en/tools/quickstart-20-tools.md) | [Guía de Entrenamiento](train.md) | [Guía de Corpus y CDNV](corpus.md) | [Documentación Completa (ES)](../README.md) | [Hugging Face Hub (EN)](../../en/huggingface-hub.md)

Esta guía práctica y visual muestra paso a paso cómo diseñar, auditar, entrenar, evaluar, publicar y servir un **Tool Tree completo de 20 herramientas** en `codi-engine` desde cero — con un catálogo 100 % agnóstico del dominio dividido en **3 ramas** (`audio` [6], `calendar` [7], `devops` [7]), una rama Nivel 1 **`escalate`** y **`prose` como clase 0 (`0` LoRA)**.

> [!TIP]
> **¿Preferís un asistente gráfico Web en vez de comandos?** Levantá **`codi-studio`** (`python3 examples/codi_studio/studio.py --port 8090`) y abrí `http://127.0.0.1:8090/` — te guía por los 7 pasos de esta guía con detector de hardware, importador CSV, botón **"Cargar ejemplo (20 tools)"**, árbol SVG en vivo, semáforo CDNV nativo, progreso SSE, lanzador del servidor de prueba y publicación en Hugging Face Hub.

![Workflow completo de 7 pasos para entrenar y servir un Tool Tree de 20 herramientas en codi-engine](../../images/workflow-20-tools.svg)

---

## Topología del Árbol de 20 Herramientas

La conversación general (`prose`) **nunca** se entrena como `.toolpack`: queda siempre en la `clase 0` sobre la base `.bacodi` congelada (`0,00 ms` de overhead, `242,3 tok/s` en RTX 3090, `0 %` catastrophic forgetting). Cada rama hoja agrupa 6–7 herramientas afines más sus propios casos de clarificación por dato faltante (`falta_dato`, acotados a $\le 15\%$).

```mermaid
flowchart TD
    Z["Estado Latente Post-CODI z_{K-1} (Base Congelada · 0 LoRA · Q_res^T)"]
    ROOT{"Router Raiz (CODIRT01 · 2.5 MiB · < 0.02 ms · Mascara Hot-Plug en vivo)"}

    PROSE["clase 0: prose\n0 LoRA · Base Congelada · 0 MiB\n242.3 tok/s · 0% forgetting"]
    ESC["escalate (Nivel 1)\nescalate.toolpack · 14.8 MiB\n• escalate"]

    AUD["audio [6 tools]\naudio.toolpack · 14.8 MiB\n• audio_set_volume\n• audio_mute / audio_unmute\n• audio_set_eq\n• audio_route_output\n• audio_get_status\n+ falta_dato (<= 15%)"]

    CAL["calendar [7 tools]\ncalendar.toolpack · 14.8 MiB\n• calendar_create_event\n• calendar_list_events\n• calendar_update_event\n• calendar_cancel_event\n• calendar_find_free_slot\n• calendar_set_reminder\n• calendar_rsvp_event\n+ falta_dato (<= 15%)"]

    DEV["devops [7 tools]\ndevops.toolpack · 14.8 MiB\n• devops_deploy_service\n• devops_rollback_release\n• devops_get_logs\n• devops_scale_replicas\n• devops_check_health\n• devops_create_branch\n• devops_list_prs\n+ falta_dato (<= 15%)"]

    Z --> ROOT
    ROOT --> PROSE
    ROOT --> ESC
    ROOT --> AUD
    ROOT --> CAL
    ROOT --> DEV
```

---

## Presupuesto de Tiempos, GPU/VRAM y Espacio en Disco (`Qwen3.5-4B`)

Referencia medida sobre una única **RTX 3090 (24 GB VRAM)** + CPU estándar multi-core:

| Paso | Comando / Herramienta | Hardware | VRAM Pico | Tiempo Real | Salida en Disco |
|---|---|---|---:|---:|---|
| **1. Esquema y Árbol** | `tools_schema.json` + `tree_spec.json` | CPU | `0 GB` | `~5 min` | `~12 KB` en JSON |
| **2. Corpus + Dedup** | `tools/train/gen_corpus.py` | CPU / API Teacher | `0 GB` *(o `2,4 GB` con CDNV)* | `1–4 min` *(API)* / `< 3 s` *(offline)* | `~4 MB` (`train.jsonl` + `eval.jsonl`) |
| **3. Particionado (0 leak)** | `codi_train.py split-tree` | CPU | `0 GB` | `< 2 s` | 7 JSONL particionados + `split_summary.json` |
| **4. Base Congelada** *(1 vez)* | `codi_train.py prepare-base` | 1× GPU | `~16 GB` | `12–18 min` | **`2,16 GiB`** (`base-w4_lm8_g32.bacodi`) + `base_meta.json` |
| **5. Auditoría CDNV** *(bucle)* | `codi_train.py cdnv --engine-backend auto` | `codi-engine` (GPU/CPU) | `~2,4 GB` *(0 PyTorch!)* | `5–20 s` *(`< 1 s` en `.npz`)* | `cdnv_report.json` + `router_cal_latents.npz` |
| **6A. Entrenar 4 `.toolpack`** | `codi_train.py toolpack` (`toolpack_std`, `r=16`) | 1× GPU | `~12–16 GB` | `~25–35 min` *(`~6–9 min` c/u)* | **`4 × 14,8 MiB = 59,2 MiB`** |
| **6B. Calibrar Router** | `codi_train.py router` (+ `CODIRT01` MLP) | 1× GPU | `~10 GB` | `~10–30 s` | **`~2,5 MiB`** (`root.codirouter`) |
| **6C. Eval Hold-Out** | `tools/eval_tooltree_detailed.py` | `codi-engine` (GPU/CPU) | `~2,5 GB` | `~30 s` | `eval_report.json` |
| **7. Publicar y Servir** | `manifest` / `publish-hf` + `codi-server` | CPU / GPU | `~2,6 GB` *(servidor)* | `1–3 min` *(subida)* | **Bundle total: `~2,22 GiB`** en 1 repo HF |

> **Disciplina pre-GPU:** ejecutá el **Paso 4 (`prepare-base`) una sola vez** por linaje de modelo base, y luego iterá el bucle **Pasos 2 → 3 → 5 (`gen_corpus` → `split-tree` → `cdnv`)** hasta que todos los pares cumplan $\mathrm{CDNV}_{\mathrm{dir}} < 0.15$. Recién cuando la geometría está limpia invertís minutos de GPU en el **Paso 6**.

---

## Paso 1 — Diseñar `tools_schema.json` (20 Herramientas) y `tree_spec.json` (3 Ramas + `escalate`)

Creá la carpeta de trabajo del proyecto:

```bash
mkdir -p ./runs/20tools/{specs,raw,split,base,toolpacks,routers,release}
```

### 1.1 Inventario de las 20 Herramientas

| Rama (`.toolpack`) | Cantidad | Herramientas | Clarificación en Hoja |
|---|---:|---|---|
| **`audio`** | **6** | `audio_set_volume`, `audio_mute`, `audio_unmute`, `audio_set_eq`, `audio_route_output`, `audio_get_status` | `falta_dato` ($\le 15\%$) |
| **`calendar`** | **7** | `calendar_create_event`, `calendar_list_events`, `calendar_update_event`, `calendar_cancel_event`, `calendar_find_free_slot`, `calendar_set_reminder`, `calendar_rsvp_event` | `falta_dato` ($\le 15\%$) |
| **`devops`** | **7** | `devops_deploy_service`, `devops_rollback_release`, `devops_get_logs`, `devops_scale_replicas`, `devops_check_health`, `devops_create_branch`, `devops_list_prs` | `falta_dato` ($\le 15\%$) |
| **`escalate`** *(Nivel 1)* | *1* | `escalate` (derivación de pedidos complejos, multi-paso o fuera de dominio) | — |
| **`prose`** *(clase 0)* | *0* | *No es un `.toolpack`* — lo atiende la base `.bacodi` congelada | — |

### 1.2 `runs/20tools/specs/tools_schema.json` (Esquema Estándar OpenAI)

Definí las 20 herramientas en formato OpenAI JSON Schema (el extracto siguiente muestra herramientas representativas de las 3 ramas; completá las 20 con la misma estructura):

```json
[
  {
    "type": "function",
    "function": {
      "name": "audio_set_volume",
      "description": "Ajusta el nivel porcentual de volumen de un canal de audio.",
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
      "name": "audio_mute",
      "description": "Silencia inmediatamente un canal de salida de audio.",
      "parameters": {
        "type": "object",
        "properties": {
          "channel": {"type": "string", "enum": ["master", "music", "voice", "alerts"]}
        },
        "required": ["channel"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "calendar_create_event",
      "description": "Agenda un nuevo evento en el calendario con título, fecha y hora.",
      "parameters": {
        "type": "object",
        "properties": {
          "title": {"type": "string"},
          "date": {"type": "string"},
          "time": {"type": "string"},
          "duration_min": {"type": "integer", "minimum": 5, "maximum": 480}
        },
        "required": ["title", "date", "time"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "devops_deploy_service",
      "description": "Despliega una versión de un servicio en un entorno destino.",
      "parameters": {
        "type": "object",
        "properties": {
          "service": {"type": "string"},
          "environment": {"type": "string", "enum": ["dev", "staging", "production"]},
          "version": {"type": "string"}
        },
        "required": ["service", "environment", "version"]
      }
    }
  }
]
```

### 1.3 `runs/20tools/specs/tree_spec.json` (3 Ramas de Dominio + `escalate` en Nivel 1)

Escribí el `tree_spec.json` completo asignando las 20 herramientas a sus 3 ramas más la rama Nivel 1 `escalate`:

```bash
cat <<'EOF' > ./runs/20tools/specs/tree_spec.json
{
  "branches": {
    "audio": {
      "parent": "",
      "description": "Control de volumen, silencio, ecualizador, ruteo y estado de audio",
      "tools": [
        "audio_set_volume",
        "audio_mute",
        "audio_unmute",
        "audio_set_eq",
        "audio_route_output",
        "audio_get_status"
      ]
    },
    "calendar": {
      "parent": "",
      "description": "Eventos de calendario, búsqueda de horarios libres, recordatorios y RSVP",
      "tools": [
        "calendar_create_event",
        "calendar_list_events",
        "calendar_update_event",
        "calendar_cancel_event",
        "calendar_find_free_slot",
        "calendar_set_reminder",
        "calendar_rsvp_event"
      ]
    },
    "devops": {
      "parent": "",
      "description": "Despliegues, rollbacks, logs, escalado, salud de servicios y PRs en Git",
      "tools": [
        "devops_deploy_service",
        "devops_rollback_release",
        "devops_get_logs",
        "devops_scale_replicas",
        "devops_check_health",
        "devops_create_branch",
        "devops_list_prs"
      ]
    },
    "escalate": {
      "parent": "",
      "description": "Derivación de consultas complejas, multi-paso o fuera de alcance",
      "tools": ["escalate"]
    }
  }
}
EOF
```

---

## Paso 2 — Generar y Deduplicar el Corpus (`gen_corpus.py`)

[`tools/train/gen_corpus.py`](../../../tools/train/gen_corpus.py) genera filas JSONL en ChatML limpio (**sin bloque `<tools>`** ni system prompt por defecto), con llamados exactos `<tool_call>`, casos `falta_dato`, derivaciones `escalate`, negativos de prosa y **deduplicación Jaccard por n-gramas** (`--dedup-threshold 0.85`).

Si ya generaste la base `.bacodi` congelada (Paso 4), pasá `--audit-cdnv-bacodi` para correr una **auditoría CDNV nativa inmediata apenas termina la generación**:

```bash
# Opción A — Con LLM Teacher (OpenAI, vLLM, SGLang, llama.cpp u otro endpoint compatible)
python3 tools/train/gen_corpus.py \
  --tools-schema ./runs/20tools/specs/tools_schema.json \
  --output ./runs/20tools/raw/train.jsonl \
  --eval-out ./runs/20tools/raw/eval.jsonl \
  --eval-ratio 0.20 \
  --language es \
  --api-base https://api.openai.com/v1 \
  --api-key "$OPENAI_API_KEY" \
  --model gpt-4o-mini \
  --per-tool 50 \
  --missing-per-tool 8 \
  --escalate-count 60 \
  --prose-count 200 \
  --missing-param-fn falta_dato \
  --escalate-fn escalate \
  --dedup-threshold 0.85 \
  --audit-cdnv-bacodi ./runs/20tools/base/base-w4_lm8_g32.bacodi \
  --audit-backend auto \
  --audit-cdnv-json ./runs/20tools/cdnv_raw_tools.json \
  --tokenizer Qwen/Qwen3.5-4B \
  --seed 42
```

Para prototipar rápido o correr en CI sin API key, usá `--offline-template` (y omití `--audit-cdnv-bacodi` si todavía no corriste el Paso 4):

```bash
# Opción B — Modo offline determinista por plantillas (0 API key, < 3 s en CPU)
python3 tools/train/gen_corpus.py \
  --tools-schema ./runs/20tools/specs/tools_schema.json \
  --output ./runs/20tools/raw/train.jsonl \
  --eval-out ./runs/20tools/raw/eval.jsonl \
  --eval-ratio 0.20 \
  --language es \
  --offline-template \
  --per-tool 40 \
  --missing-per-tool 6 \
  --escalate-count 50 \
  --prose-count 160 \
  --missing-param-fn falta_dato \
  --escalate-fn escalate \
  --dedup-threshold 0.85 \
  --seed 42
```

> Con 20 herramientas × (`50` llamados + `8` `falta_dato`) + `60` `escalate` + `200` prosa, obtenés `~1.420` filas brutas (`~1.136` train / `~284` eval disjunto) antes de deduplicación: compacto, balanceado y muy rápido de iterar.

---

## Paso 3 — Particionar sin Data Leakage (`codi_train.py split-tree`)

`split-tree` limpia cualquier bloque `<tools>` residual, asigna cada llamado y sus `falta_dato` a la rama dueña, limita los casos de clarificación al `15 %` por hoja, muestrea `router_cal.jsonl` **estrictamente desde `--train`** y descarta cualquier fila de `--eval` cuyo texto normalizado haya aparecido en `--train`:

```bash
python3 tools/train/codi_train.py split-tree \
  --train ./runs/20tools/raw/train.jsonl \
  --eval ./runs/20tools/raw/eval.jsonl \
  --tree-spec ./runs/20tools/specs/tree_spec.json \
  --output ./runs/20tools/split \
  --prose-neg-max 400 \
  --router-cal-per-branch 100 \
  --missing-param-fn falta_dato \
  --missing-param-max-ratio 0.15 \
  --seed 42
```

Archivos generados en `./runs/20tools/split/`:
- `audio.jsonl`, `calendar.jsonl`, `devops.jsonl`, `escalate.jsonl` — corpus de entrenamiento por rama
- `prosa_neg.jsonl` — negativos de prosa de train (se pasan por `--negatives` al entrenar cada `.toolpack`)
- `router_cal.jsonl` — set balanceado de 5 clases (`prose`, `audio`, `calendar`, `devops`, `escalate`), **estrictamente de train**
- `eval_holdout.jsonl` — set de evaluación hold-out limpio y deduplicado (`0` data leakage)
- `split_summary.json` — resumen con conteos y auditoría `leakage_filtered`

---

## Paso 4 — Preparar la Base Congelada 0-OOV (`codi_train.py prepare-base`)

Se ejecuta **una sola vez** por linaje de modelo base (`Qwen/Qwen3.5-4B`). Exporta un archivo `.bacodi` `w4_lm8_g32` limpio de **`2,16 GiB`** (`0` `<tools>`, `0` system prompt por defecto, rotación Hadamard $Q_{\text{res}}$ en `FP64`, `K=4` pasos CODI) y un vocabulario activo amplio de **`49.152` tokens 0-OOV** (protegiendo los 256 bytes, sintaxis XML/JSON y todo token visto en `--vocab-corpus`):

```bash
python3 tools/train/codi_train.py prepare-base \
  --base Qwen/Qwen3.5-4B \
  --output ./runs/20tools/base \
  --model-prefix base \
  --profiles w4_lm8_g32 \
  --vocab-max 49152 \
  --codi-steps 4 \
  --vocab-corpus ./runs/20tools/split/router_cal.jsonl \
  --device cuda:0
```

Genera:
- `./runs/20tools/base/base-w4_lm8_g32.bacodi` (`~2,16 GiB`)
- `./runs/20tools/base/base_meta.json` (contiene `base_fingerprint_sha256` y `sign_seed` Hadamard que valida cada `.toolpack`)

---

## Paso 5 — Auditar Separabilidad con CDNV Nativo en `codi-engine` y Corregir Pares con `CDNV > 0.15`

Antes de entrenar ningún LoRA en GPU, medí **CDNV Direccional** ($\mathrm{CDNV}_{\mathrm{dir}}$) sobre los estados latentes post-CODI $z_{K-1}$ del `.bacodi` cuantizado exacto usando **`codi-engine` de forma nativa** (`--engine-backend auto` — **0 pesos de PyTorch en memoria**):

```bash
# 5A. Auditoría entre las 5 clases raíz (prose, audio, calendar, devops, escalate)
python3 tools/train/codi_train.py cdnv \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/20tools/base/base-w4_lm8_g32.bacodi \
  --data ./runs/20tools/split/router_cal.jsonl \
  --label-field branch \
  --engine-backend auto \
  --cdnv-warn 0.03 \
  --cdnv-high 0.15 \
  --save-latents ./runs/20tools/router_cal_latents.npz \
  --out-json ./runs/20tools/cdnv_branches.json \
  --device cuda:0

# 5B. Opcional: auditoría herramienta-vs-herramienta dentro de una rama (ej. devops)
python3 tools/train/codi_train.py cdnv \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/20tools/base/base-w4_lm8_g32.bacodi \
  --data ./runs/20tools/split/devops.jsonl \
  --label-field tool \
  --engine-backend auto \
  --cdnv-warn 0.03 \
  --cdnv-high 0.15 \
  --out-json ./runs/20tools/cdnv_devops_tools.json \
  --device cuda:0
```

### Cómo Diagnosticar y Corregir un Par con `CDNV > 0.15`

Supongamos que `cdnv_branches.json` detecta un choque alto entre `audio` y `devops` (por ejemplo, porque pedidos como *"silenciá las alertas"* y *"callá las alertas del monitor"* se pisan):

```text
[CDNV] Worst pairs (warn >= 0.03, high >= 0.15):
  1. audio <-> devops       CDNV_dir = 0.184  [HIGH]  <- suggested_merge / ajustar frases
  2. devops <-> escalate    CDNV_dir = 0.041  [WARN]
  3. calendar <-> prose     CDNV_dir = 0.019  [OK]
```

Aplicá este **bucle rápido pre-GPU de 3 pasos**:

1. **Inspeccioná `misplaced_examples` en el reporte JSON:**
   ```bash
   python3 -c "import json; r=json.load(open('./runs/20tools/cdnv_branches.json')); print(json.dumps(r['misplaced_examples'][:5], indent=2, ensure_ascii=False))"
   ```
   Identificá qué frases cayeron más cerca del centroide vecino (por ejemplo, `"Apagá las alertas"` sin contexto `Estado: {"active_channel": "alerts"}` frente a `"Silenciá las alertas de producción"`).
2. **Aplicá una de dos correcciones quirúrgicas:**
   - **Corrección A — Contrastar frases y descripciones del esquema:** dejá explícito en `audio_mute` que opera sobre *canales de audio/parlantes/sonido* y agregá `Estado: {...}` realista en `tools_schema.json` o el corpus; luego re-ejecutá **Paso 2 (`gen_corpus.py`)** y **Paso 3 (`split-tree`)**.
   - **Corrección B — Reagrupar herramientas en `tree_spec.json`:** si dos ramas comparten realmente la misma intención de usuario, fusioná o mové las herramientas en `tree_spec.json` y re-corré solo **Paso 3 (`split-tree`)** sin regenerar el corpus.
3. **Volvé a medir en segundos (o `< 1 s` sobre `.npz` cacheado):**
   ```bash
   # Re-extraer solo los splits cambiados con codi-engine (~5-20 s) o re-analizar .npz (< 1 s):
   python3 tools/train/codi_train.py cdnv \
     --latents ./runs/20tools/router_cal_latents.npz \
     --cdnv-warn 0.03 --cdnv-high 0.15
   ```
   Una vez que todos los pares quedan por debajo de `0.15` (idealmente `< 0.03–0.08`), pasá al entrenamiento en GPU del Paso 6.

---

## Paso 6 — Entrenar los 4 `.toolpack`, Calibrar el Router y Evaluar en Hold-Out

### 6A. Entrenar los 4 `.toolpack` Modulares (`toolpack_std`, `r=16`, `14,8 MiB` c/u)

Durante el entrenamiento, `prefill + K=4 pasos CODI` corren congelados (`model.disable_adapter(), torch.no_grad()`) y los gradientes fluyen **únicamente** por `commit_steps = 1` + los tokens de salida. Cada rama exporta pesos `FP16` pre-rotados al espacio Hadamard $Q_{\text{res}}$ + su propio Trie CSR + prototipo inicial de router:

```bash
for branch in audio calendar devops escalate; do
  python3 tools/train/codi_train.py toolpack \
    --base Qwen/Qwen3.5-4B \
    --bacodi ./runs/20tools/base/base-w4_lm8_g32.bacodi \
    --branch "${branch}" \
    --data "./runs/20tools/split/${branch}.jsonl" \
    --negatives ./runs/20tools/split/prosa_neg.jsonl \
    --output "./runs/20tools/toolpacks/${branch}.toolpack" \
    --profile toolpack_std \
    --lora-r 16 --lora-alpha 16 \
    --epochs 4 --lr 3e-4 --batch-size 8 --micro-batch 1 \
    --commit-steps 1 --device cuda:0
done
```

Salida: `audio.toolpack`, `calendar.toolpack`, `devops.toolpack` y `escalate.toolpack` (`4 × 14,8 MiB = 59,2 MiB` en total).

### 6B. Calibrar el Router Conjunto (`~10–30 s`, Estrictamente sobre `router_cal.jsonl`)

Calibra el router raíz sobre $z_{K-1}$ sin volver a entrenar ningún peso LoRA:

```bash
python3 tools/train/codi_train.py router \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/20tools/base/base-w4_lm8_g32.bacodi \
  --toolpacks ./runs/20tools/toolpacks \
  --data ./runs/20tools/split/router_cal.jsonl \
  --prose-threshold 0.50 \
  --multi-branch-tau 0.45 \
  --multi-branch-ratio 0.65 \
  --device cuda:0
```

> **Sidecar MLP `CODIRT01` opcional (`~2,5 MiB`):** si ampliás el árbol más allá de 4 ramas o necesitás fronteras no lineales sobre $z_{K-1}$, exportá `runs/20tools/routers/root.codirouter` con `write_codirouter()` en [`tools/train/toolpack_io.py`](../../../tools/train/toolpack_io.py) y agregá `--router ./runs/20tools/routers/root.codirouter` en los pasos siguientes.

### 6C. Evaluar Punta a Punta sobre `eval_holdout.jsonl`

Corré inferencia real en `codi-engine` (`libcodi.so` / `libcodi_cpu.so`) para medir **Routing Accuracy**, **Exactitud de Función (`FnName`)**, **Llamado Exacto (`FnExact`)** y **Preservación de Prosa**:

```bash
python3 tools/eval_tooltree_detailed.py \
  --base-bacodi ./runs/20tools/base/base-w4_lm8_g32.bacodi \
  --toolpacks ./runs/20tools/toolpacks \
  --eval-jsonl ./runs/20tools/split/eval_holdout.jsonl \
  --tokenizer Qwen/Qwen3.5-4B \
  --backend cuda --device 0 \
  --codi-k 4 --commit-steps 1 \
  --constrained-schema \
  --out-json ./runs/20tools/eval_report.json
```

*(Si exportaste un router MLP sidecar, sumá `--router ./runs/20tools/routers/root.codirouter`.)*

---

## Paso 7 — Generar Manifiesto, Publicar en 1 Repo de HF y Levantar `codi-server` con Checkboxes Hot-Plug

### 7A. Armar `codi-manifest.json` (`~2 KB`) y Publicar en un Único Repositorio de Hugging Face

Todo el bundle — la base `.bacodi` de `2,16 GiB`, los `4 × 14,8 MiB` `.toolpack` y el `.codirouter` opcional de `2,5 MiB` — convive en **un solo repo de Hugging Face Hub** con tags nativos (`v1.0.0` + `tp/audio-v1`, `tp/calendar-v1`, `tp/devops-v1`, `tp/escalate-v1`) y deduplicación automática por contenido de Git LFS:

```bash
# 1. Preparar archivos y generar codi-manifest.json (~2 KB) + Model Card README.md
python3 tools/train/codi_train.py manifest \
  --bacodi ./runs/20tools/base \
  --toolpacks ./runs/20tools/toolpacks \
  --routers ./runs/20tools/routers \
  --output-dir ./runs/20tools/release \
  --stage-files \
  --repo-id org/qwen3.5-4b-20tools-codi \
  --version v1.0.0 \
  --base Qwen/Qwen3.5-4B \
  --language es \
  --notes "Tool Tree de 20 herramientas: audio (6), calendar (7), devops (7) + escalate"

# 2. Publicar en 1 solo repo HF con tags del bundle y por rama (agregá --dry-run para previsualizar)
python3 tools/train/codi_train.py publish-hf \
  --output-dir ./runs/20tools/release \
  --repo-id org/qwen3.5-4b-20tools-codi \
  --version v1.0.0 \
  --tag-toolpacks \
  --commit-message "Release v1.0.0: Tool Tree de 20 herramientas"
```

### 7B. Levantar `codi-server` con Checkboxes Hot-Plug en la Web UI

Apuntá `--toolpacks-dir` a tu carpeta de `.toolpack` (y opcionalmente `--router` si exportaste `root.codirouter`):

```bash
python3 examples/codi_server/server.py \
  --model ./runs/20tools/base/base-w4_lm8_g32.bacodi \
  --tokenizer Qwen/Qwen3.5-4B \
  --toolpacks-dir ./runs/20tools/toolpacks \
  --backend auto --max-slots 8 --port 8080 --api-key codi-dev-key
```

Abrí **`http://127.0.0.1:8080/`** en el navegador:
- Cada `.toolpack` dentro de `--toolpacks-dir` aparece como un **checkbox Hot-Plug en vivo** (`audio`, `calendar`, `devops`, `escalate`).
- Tildar o destildar cualquier rama dispara al instante `POST /v1/toolpacks/load` o `DELETE /v1/toolpacks/{id}` y actualiza la máscara del router en **`0 s`** sin reiniciar el servidor.
- **Bloquear charla en prosa (modo Solo Tools):** tildá **"Solo tools (bloquear prosa)"** en la Web UI, arrancá con `--no-prose`, o prendelo/apagalo en vivo por HTTP sin reiniciar (sin usar system prompts):

```bash
# Bloquear prosa en vivo (enmascara clase 0 en el router raíz; la charla cae en escalate/tools)
curl -X POST http://127.0.0.1:8080/v1/router/config \
  -H "Authorization: Bearer codi-dev-key" \
  -H "Content-Type: application/json" \
  -d '{"disable_prose": true}'

# Volver a habilitar prosa en vivo
curl -X POST http://127.0.0.1:8080/v1/router/config \
  -H "Authorization: Bearer codi-dev-key" \
  -H "Content-Type: application/json" \
  -d '{"disable_prose": false}'
```

- Probá desde la terminal con inspección de ruta y métricas en vivo:

```bash
python3 examples/codi_cli.py \
  --url http://127.0.0.1:8080 --api-key codi-dev-key \
  --show-route --stats \
  "Poné el volumen de voz en 65 y agendá una revisión de release mañana a las 10:00"
```

---

## Próximos Pasos

- **Re-entrenar una sola rama sin tocar el resto del árbol:** ver [Sección 5 — Recalibración Local de una Sola Sub-Rama](train.md#5-recalibración-local-de-una-sola-sub-rama).
- **Profundizar en deduplicación de corpus y matemática de CDNV:** ver la [Guía de Corpus y CDNV](corpus.md).
- **Automatizar descargas pre-flight e instalación en caliente (`/v1/hub/install`):** ver [Publicación en Hugging Face Hub (EN)](../../en/huggingface-hub.md).
