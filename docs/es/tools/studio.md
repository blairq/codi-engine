# `codi-studio` — Guía Completa (Proyectos, Asistente IA, Entrenamiento Incremental y Hot-Plug)

`codi-studio` es el entorno web visual de **8 pasos (Paso 0 → Paso 7)** para diseñar, auditar, entrenar, evaluar, probar en caliente y publicar árboles modulares de herramientas (**Tool Trees**) sobre `codi-engine`, tanto en local como en **Google Colab** (A100 / Blackwell 96 GB).

---

## 1. Arrancar `codi-studio`

- **Local:** `make studio` → `http://127.0.0.1:8090/`
- **Google Colab (1-click):** abrí [`examples/codi_studio/colab.ipynb`](../../../examples/codi_studio/colab.ipynb) y corré la **Celda 1**.
  - Almacena tus artefactos en Google Drive (`/content/drive/MyDrive/codi-studio`) y descarga los modelos grandes en el NVMe local (`/content/hf_cache` y `/content/models_fast`) para cargas rápidas.
  - La **Celda 2** levanta opcionalmente un **Teacher LLM local** en `http://127.0.0.1:8000/v1` (`unsloth/gemma-3-27b-it` ungated por defecto, `Qwen/Qwen2.5-72B-Instruct-AWQ`, `BlairQ/qwen3.8_27b_idiotSavant_sm_86`, o `BlairQ/qwen4-35b-a3b-idiotsavant_sm_86`).
  - La **Celda 3** (apagada por defecto) abre un túnel debug autenticado opcional para agentes externos.

---

## 2. Cómo usar el Asistente IA (Teacher LLM)

El Studio incluye **3 asistentes integrados** que consultan al Teacher LLM configurado en el **Paso 3** (`http://127.0.0.1:8000/v1` local o una API externa compatible con OpenAI como Gemini / OpenAI):

| Dónde | Botón | Qué hace |
|---|---|---|
| **Paso 2 · Tools & Árbol** | `✨ Generar Árbol` | A partir de una descripción en lenguaje natural, diseña un árbol N-nivel con sub-routers, ramas hoja (2–5 tools c/u), parámetros tipados, descripciones disjuntas y rama `escalate`. |
| **Paso 4 · Auditoría CDNV** | `Arreglar →` · `⚡ Reescribir descripciones y Re-probar CDNV` | Loop cerrado en 1 click: reescribe las descripciones de las dos ramas en colisión (`CDNV >= 0.08`), regenera el corpus y vuelve a correr CDNV mostrando el antes y después. También ofrece `Agrupar bajo rama padre` y `Fusionar`. |
| **Paso 6 · Evaluación** | `✨ Analizar resultados y sugerir mejoras` | Analiza tus métricas reales por rama (`Route`, `FnName`, `FnExact`, `Prosa`), CDNV e hiperparámetros actuales, diagnostica cada cuello de botella y ofrece **1-click `✓ Aplicar parámetros sugeridos (Pasos 3 y 5)`**. |

### ¿Qué pasa si el Teacher LLM no está levantado?
Si tocás cualquier botón del asistente y el Teacher no responde:
1. El Studio **avisa con un cartel amarillo** explicando cómo levantarlo (Celda 2 en Colab, `vllm serve <modelo> --port 8000` en local, o API externa en el Paso 3) con acceso directo al Paso 3.
2. En paralelo, aplica un **modo heurístico local experto** para no bloquearte nunca.
3. En GPUs grandes (ej. Blackwell 96 GB), si sobran `>= 8 GiB` de VRAM, el Studio **mantiene el Teacher local encendido durante CDNV** para que puedas iterar el loop de reescritura sin reiniciar vLLM. Antes de entrenar (`Paso 5`), `codi-studio` baja automáticamente vLLM para liberar toda la VRAM.

---

## 3. Flujo paso a paso (Paso 0 → Paso 7)

- **Paso 0 · Proyectos & Hugging Face:** Creá múltiples proyectos aislados en `<workdir>/projects/<slug>/` compartiendo el mismo `.bacodi` base de `<workdir>/base/`. Probá tu `HF_TOKEN` con **`Probar Token HF`** y previsualizá el link final `https://huggingface.co/<usuario>/<repo>`.
- **Paso 1 · Modelo Base (`.bacodi`):** Cuantizá una única vez (`Qwen3.5-0.8B` / `2B` / `4B` / `9B`) o vinculá un `.bacodi` existente.
- **Paso 2 · Tools & Árbol:** Usá el Asistente IA, cargá el ejemplo de 20 tools, importá CSV o editá visualmente con modales limpios (`+ Rama`, `+ Sub-router`, `✎ Editar`, `+ Tool`).
- **Paso 3 · Corpus & Split (0 Leakage):** Generá ejemplos (Offline Template o Teacher LLM, por defecto sincronizado al idioma de la UI `es`/`en`) y particioná sin fuga entre train y eval.
- **Paso 4 · Auditoría CDNV:** Medí separabilidad direccional nativa sobre `.bacodi` y repará cualquier par `>= 0.08` en 1 click.
- **Paso 5 · Entrenamiento Incremental:** Cada rama guarda su fingerprint SHA-256 en `toolpacks/.fingerprints.json`. Las ramas sin cambios figuran **`✓ al día`** y destildadas automáticamente; solo se entrenan las **`● modificada`** / **`○ nueva`** + el router jerárquico W4 (`MlpRouterTree`).
- **Paso 6 · Evaluación, Probador 1-Click y Hot-Plug A/B:**
  - Evaluá sobre `eval_holdout.jsonl` y usá **`✨ Analizar resultados y sugerir mejoras`**.
  - Probá cada herramienta en 1 click desde el **Probador Interactivo** (rota frases reales de `eval_holdout.jsonl` y muestra `✓ MATCH` / `⚠ MISMATCH`, rama ruteada y latencia).
  - En la Web UI de `codi-server` (puerto `8091`, proxy `/test-server/`): activá/desactivá hojas individuales o **sub-routers enteros en cascada** (`POST /v1/toolpacks/group`) y usá el **Comparador Hot-Plug (A/B)** con **`🔁 Re-probar`** para medir en vivo cómo cambia TTFT, `tok/s`, `logit_margin` y tool disparada al prender/apagar capas.
- **Paso 7 · Publicación en Hugging Face Hub:** Genera `codi-manifest.json` + `README.md`, auto-incrementa semver (`v1.0.0 → v1.0.1`) y sube todo a un único repo con tags por rama.

---

## 4. Control total por MCP (21 herramientas)

Cualquier agente (Claude Code, Cursor, Antigravity, Codex) puede operar los 8 pasos completos usando [`examples/codi_studio/mcp_server.py`](../../../examples/codi_studio/mcp_server.py). Ver [`AGENTS.md`](../../../AGENTS.md) para el listado completo de las 21 tools MCP.
