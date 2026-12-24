# Plan Maestro de Mejoras — `codi-engine` (Pipeline End-to-End, 100 % Modular)

> Mapa único y ordenado de **todas** las mejoras del proyecto, desde la generación de corpus hasta la inferencia CUDA, separando claramente:
> - **✅ Ya implementado y validado**
> - **🧪 Validado en experimento (listo para integrar en motor/Studio)**
> - **📋 Pendiente de implementar (priorizado en 4 bloques)**
> - **🔮 Fase avanzada (roadmap futuro)**
> - **❌ Descartado con evidencia experimental (no repetir)**

**Invariantes no negociables:**
1. **Modularidad absoluta (100 % hot-plug):** tanto los `.toolpack` como el router `CODIRT03` son independientes por rama; agregar o borrar una rama nunca re-entrena las demás.
2. **Razonamiento latente CODI (`K = 4`):** se respeta el atractor latente del `.bacodi` base.
3. **Código 100 % genérico:** cero nombres de herramientas, parámetros ni dominios hardcodeados en `codi-engine`.

---

## Mapa Completo por Etapa del Pipeline

### Etapa 1 — Fábrica de Corpus (`tools/train/gen_corpus.py` + `CODI Studio`)
| Ítem | Estado | Qué resuelve / Impacto |
|---|---|---|
| Generación teacher LLM + `--offline-template`, multi-idioma (`es/en/pt`), `missing_param`, `escalate`, `prose`, `state_keys` | ✅ Implementado | Base funcional actual |
| **1A. Grilla obligatoria de bordes, rangos, booleanos y parámetros opcionales** del `tools_schema.json` | ✅ Implementado (`gen_corpus.py`) | Ataca el **`40 %`** de los errores totales (valores con `0` ejemplos en train) |
| **1B. Pares contrastivos de *grounding* contra `Estado`** (clonar ejemplo válido y borrar la entidad pedida del `Estado` → abstención) | ✅ Implementado (`gen_corpus.py`) | Enseña a verificar que la entidad exista en `Estado` en vez de alucinar |
| **1C. Variación de orden y cantidad de distractores en listas de `Estado`** desde la generación | ✅ Implementado (`gen_corpus.py`) | Elimina el sesgo posicional `Estado[0]` de raíz |
| **1D. Alerta temprana de saturación de grupo escalada por espacio latente $D$** (antes de generar corpus!) | ✅ Implementado (`gen_corpus.py` + Studio) | Lee $D$ del modelo elegido (`2B/4B/9B`), cuenta tools + complejidad de parámetros por grupo y **avisa en CLI y Studio antes de gastar API** si querés meter demasiadas tools en una sola capa (ej. `>14–16` en `4B` $D=2560$, `>24–28` en `9B` $D=4096$), sugiriendo dividir el grupo |
| **1E. Mini-Encoder acoplado ($T_M, \mathbb{R}^{D_M}$) para filtro online y cobertura activa** mientras el teacher genera | ✅ Implementado (`mini_encoder.py`, `30.6 MiB`, `27k prompts/s`) | Rechaza colisiones en tiempo real y evita paráfrasis redundantes (`val_cos=0.9802` sobre `.bacodi` real) |

### Etapa 2 — Auditoría y Diseño del Árbol (`CDNV` en `corpus_tools.py` + `assist_tools.py` + `CODI Studio`)
| Ítem | Estado | Qué resuelve / Impacto |
|---|---|---|
| CDNV direccional unimodal + `cdnv_clean` + `cdnv-fix` + re-ejecución incremental (`--only-branches`) | ✅ Implementado | Base funcional actual |
| **2A. CDNV Multimodal (`M=6`) + `LOO-CODIRT03` real (`< 0.5 s` CPU)** | ✅ Implementado (`corpus_tools.py` + Studio) | Mide la separabilidad real que ve `CODIRT03` (`99.83%` en 109 tools) y elimina falsas alarmas unimodales |
| **2B. CDNV de Trayectoria CODI ($\rho_{ab} = \mathrm{CDNV}_{k=4}/\mathrm{CDNV}_{k=0}$)** | ✅ Implementado (`corpus_tools.py` + Studio) | Separa colisiones que CODI ya resuelve (`rho=0.599`, 45/55 pares) vs colisiones semánticas irreducibles |
| **2C. CDNV Intra-Rama + Capacidad $D_{\text{eff}}$ (invariante `2B / 4B / 9B`)** | ✅ Implementado (`corpus_tools.py` + Studio) | Detecta choques *dentro* de una capa y estima capacidad con fórmula exacta de Gram ($D_{\text{eff}} = 33.7$ en 109 tools) |
| **2D. Re-evaluación CDNV instantánea (`< 1 s`) en Studio con Mini-Encoder** | 🔮 Bloque 4 | Feedback en vivo al mover tools o comparar `4B` vs `9B` |

### Etapa 3 — Modelo Base `.bacodi` (`prepare_base.py`, `trainer_codi.py`, `train_codi_base_router.py`, `exporter_bacodi.py`)
| Ítem | Estado | Qué resuelve / Impacto |
|---|---|---|
| `CODI K=4` + `LoRA+ 3×` + `rsLoRA` + Kurtosis (`0.005`) + `SymCE` + aislamiento `L0..15` con ancla `KL` prosa + Hadamard $Q_{\text{res}}$ + `W4_g32 + lm8` + poda `active_vocab` | ✅ Implementado | Base estable de `94.55%–95.73%` en ruteo y `2.16 GiB` |
| **3A. Tokens atómicos de sintaxis tool-calling (`6` XML + `~8` JSON)** vía *Fast Vocabulary Transfer* | ✅ Implementado (`atomic_vocab.py` + `prepare_base.py`) | Acorta **`-32.1 %` el decode XML** y **`-16.1 %` el prefill JSON** en Qwen3.5 real, **`100 %` simetría BPE en `<function=`** y 100 % hot-plug |
| **3B. Ajuste ligero de lector de `Estado JSON` en capas bajas (`L0..L3`)** fusionado en W4 | ✅ Implementado (`atomic_vocab.py`, mask de gradiente en filas nuevas) | **`0.00 ms`** extra en runtime tras `merge_and_unload()`; todas las ramas futuras heredan mejor verificación contra `Estado` |
| **3C. SpinQuant (rotación Cayley aprendida)** | 🔮 Futuro | Reducción adicional de outliers W4 |

### Etapa 4 — Router 100 % Modular (`CODIRT03`, `train_mlp_router_tree.py`, `toolpack.hpp`, `codi_server`)
| Ítem | Estado | Qué resuelve / Impacto |
|---|---|---|
| **`CODIRT03` INT8 Multi-Prototype (`M=6`)** + margen adaptativo `max_k=2` (`0.25`) | ✅ Implementado (⭐ Default) | `166 KB`, `53.6 µs` C++, **`94.55%` (`1171`) / `92.83%` (`290`)**, 100 % hot-plug |
| **4A. Parada Adaptativa de Banach (`Anytime CODIRT03`)** (`0→4` o `0→1→2→4`) | ✅ Implementado (`engine.py`, `scheduler.py`, `codi_server`, Studio) | **`128 L → 9.8 L` (`13.1×` menos capas, `Δ = 0.00%`)** o `20.9 L` con **0 bytes extra** (`--banach-tau 0.70`) |
| **4B. Fusión modular `[z_0, z_4]` + Dual Anytime `k=0` en `CODIRT03`** | ✅ Implementado (`train_mlp_router_tree.py`, `engine.py`, Studio v3) | `dual(tau=0.70)`: **`94.53%` (`Δ = 0.00%`), `halt_k0 = 93.6%` (`8.2 L` prom. = `15.6×` menos capas!)** |
| **4C. `MiniFrontRouter` (`~1.65 ms`) sobre la misma tabla `CODIRT03`** | ✅ Implementado (`python/codi_runtime/mini_front.py`) | Clasificación ultrarrápida para pre-filtrar `Estado` con `state_keys` antes del prefill grande |

### Etapa 5 — Capas `.toolpack` (`train_toolpack.py`, `codi_train.py`, `CODI Studio`)
| Ítem | Estado | Qué resuelve / Impacto |
|---|---|---|
| `Exact-.bacodi QLoRA` (`cos=0.9997`) + `toolpack_std` (`L16..31`) + `K_exec=4, commit=1` + `α=2r` + `LoRA+ 6×` + `NoOOV` | ✅ Implementado | Núcleo ganador validado (`0/95` errores entre acciones) |
| **`Exact ASVD_commit >= 0.98`** (calibrado solo en `commit + completion`) | ✅ Implementado (`train_toolpack.py`, `codi_train.py`, Studio) | **`-49 %` a `-58 %` de tamaño (`~14 MB`) a `Δ = 0.0` pts** (11/11 corridas invicto) |
| **`Logit-KL CODI`** ($T=2.0$, annealing coseno) | ✅ Implementado (`train_toolpack.py`, `codi_train.py`, Studio) | Replicado 2×: **`+4.2` `FnName` / `+2.1` `FnExact`** y baja el rango intrínseco |
| **`State-Set Permutation Equivariance`** (`--permute-state-lists`) | ✅ Implementado (`train_toolpack.py`, `codi_train.py`, Studio) | **`+10.5` pts global (`+19.0` Rama A)** a costo `0 s` |
| **Simetría BPE en `<function=`** + `minority_floor = 1.0` + `Entropy-Focus` (`cap = 0`) | ✅ Validado (Bloque 1: `fp_abs 20 → 2`, `FnName +17.9`!) | Corrige asimetría `20×` en `=` vs `=x` |
| **5A. Limpieza de flags descartados + exposición limpia en `CODI Studio`** (con tooltips `?`) | ✅ Implementado (`-457` líneas netas!) | Código y UI prolijos con 100 % cobertura de tooltips `?` |
| **5B. Paralelismo Multi-GPU (`--devices 0,1`)** en `train-tree` | ✅ Implementado (`codi_train.py` + Studio) | `2×` velocidad en máquinas multi-GPU |
| **5C. `Readout Residual Adapter` por `.toolpack` antes de `lm_head` (`320 KB`, `0.01 ms`)** | ✅ Validado en Fase 2 (**`+9.6` pts** Rama A, **`+9.7` pts** PF1 Rama B, `fp_abs=0`!) | `LoraTargetId::READOUT_HEAD = 12` (`cos=1.000000`, `rel_err=2.77e-4`), **`90.5%/71.6%` raw** y **`88.4%/69.5%` a `14.62 MB`**, `-5.9 ms` más rápido |

### Etapa 6 — Motor de Inferencia y Decode (`codi_runtime`, C++/CUDA, `codi_server`)
| Ítem | Estado | Qué resuelve / Impacto |
|---|---|---|
| `state_keys` declarativos + **Absorción `verify_tokens` del Trie en CUDA Graph** | ✅ Implementado | `-5.8×` prompt y **`-56 %` llamadas de decode** (`Δ = 0.000` bit-exacto) |
| **6A. `NoOOV` subword BPE nativo en `CodiRuntime.encode()`** | ✅ Implementado (`engine.py` + `test_runtime_v2.py`) | Lleva el `+7.1` pts OOV al motor productivo con costo `0` |
| **6B. `Anytime Banach CODIRT03` en `CodiRuntime` / `codi_server`** | ✅ Implementado (`engine.py`, `scheduler.py`, `server.py`) | Activa la parada temprana de Banach (`--banach-tau 0.70`) preservando el atractor `K=4` en `.toolpack` |
| **6C. Chequeo de entropía en primer token de valor bajo Trie** | 📋 Bloque 3 | Evita forzar alucinación cuando falta un dato |
| **6D. `DraftSpeculator` (`1` capa en $\mathbb{R}^D$) sobre `verify_tokens`** | ✅ Implementado (`python/codi_runtime/mini_front.py`) | Speculative decoding ligero para valores y prosa, salida bit-exacta |

---

## ❌ Cementerio Científico (Descartado — Eliminar del Código Productivo)

Probados con ablación controlada y descartados definitivamente:
- Fork Causal `[intent → Estado]` (`-9.5` pts + OOM GDN)
- `K_exec = 2` en base `K = 4` (`-10.6` pts, valle en U fuera de `lm_head`)
- `--lora-prefill` (`m* = 0`) en ramas complejas (`-9.4` pts, pierde CODI) y BPTT `m* = 2` sin destilar (`-15.8` pts)
- `toolpack_rich` (`-15` pts) y `toolpack_std_k` (`+k_proj`, `-5.2` pts)
- `label_smoothing = 0.05` en vocab `248k` (`-7.4` pts, piso `0.621` nats)
- Ratio extremo `40:1` (`V3`/`W1`) y techo Huber `param_loss_cap = 2.0` (`-4` a `-6` pts por frenar `7×` gradientes tempranos)
- Alineación coseno cruda $k=0$ vs $k=5$ (`W2`), `Mini-SimPO` / `Divergent-Span SimPO` (`W3`/`P3`/`Q3`), `Hard-Example Boosting 3×` (`-7.1` pts) y `vMF Amos` isotrópico (`-2.5` pts)

---

## Orden Exacto de Ejecución (4 Bloques)

1. **✅ BLOQUE 1 — Cerrar la receta de entrenamiento:** completado (`fp_abs 20 → 2`, `FnName +17.9` tras simetría BPE).
2. **✅ BLOQUE 2 — Integrar todo lo ya probado en `codi-engine` + Studio + limpiar basura:** completado (`3905796`: `NoOOV` nativo, `Anytime Banach CODIRT03`, `ASVD_commit >= 0.98`, `Logit-KL`, `Permutación Estado`, Multi-GPU `--devices`, `-457` líneas de código muerto, Studio v2 con 100 % tooltips `?`).
3. **✅ BLOQUE 3 — Fábrica de Corpus v2 + `CDNV v2` + Benchmark Real a `3.5` Épocas:** completado (`gen_corpus v2` + `CDNV v2` con `LOO-CODIRT03=99.83%`, `rho_codi=0.599`, Gram `D_eff=0.165s`; benchmark `3.5` épocas alcanzó récord **`67.4%` raw / `66.3%` a `14.25 MB` `-51.6%`**, Rama B **`84.9%` a `15.2 MB` `Δ=0.0`, `+2.0` Param F1**, Rama A **`+4.8` pts por `NoOOV` nativo**).
4. **✅ BLOQUE 4 — Ola 3 Avanzada (Base v2 + Readout + Mini-Modelo + Studio v3 + Test Server ON/OFF):** completado, verificado en CUDA real y benchmarkeado en Fase 2 (`atomic_vocab.py` `-32.1%` decode / `-16.1%` prefill / `100%` simetría BPE + `L0..L3`; `mini_encoder.py` `30.6 MiB`, `27,038 prompts/s`, `val_cos=0.9802` integrado en CLI/CDNV/Studio; `CODIRT03 --dual-anytime` `15.6×` menos capas a `Δ=0.00%`; `READOUT_HEAD = 12` + `gen_corpus v2` sube a **`90.5% / 71.6%`** raw y **`88.4% / 69.5%`** a `14.62 MB` con **`0` falsas abstenciones**; Test Server interactivo con preguntas fijadas ON/OFF y `POST /v1/toolpacks/compare`).

---

## 🔮 Horizonte Futuro — Metacognición y Auto-Aprendizaje en Espacio Latente $\gamma(x)$

Línea de investigación derivada directamente de la contracción de Banach $\mathcal{T}_0^k$ sobre $\mathbb{S}^{D-1}$ (agnóstica al tokenizador, al formato de salida y casi independiente del idioma):

1. **Termómetro metacognitivo sobre $\gamma(x) = (z_0, \dots, z_K)$:** midiendo energía de pensamiento $\delta_t = \|z_{t+1}-z_t\|$, tasa de contracción local $\rho_t = \delta_t / \delta_{t-1}$ y residuo ortogonal al subespacio efectivo $r_\perp(z_t) = \|(I - U_r U_r^\top) z_t\|$ (usando el mismo Gram PCA de `CDNV v2`), se separan 4 regímenes antes de emitir el primer token: **A (Reflejo `k=0`)**, **B (Dudó → Pensó → Convergió)**, **C (Ambigüedad aleatórica entre conos conocidos)** y **D (Desconocido epistémico / OOD no preentrenado)**.
2. **Auto-compilación *System 2 → System 1* (Consistencia Latente):**
   - *Online (0 GPU, `< 0.01 ms`):* cuando una consulta duda en `root_k0` pero `root_k4` contrae fuerte ($\rho_t < 0.7$, alta confianza y estable bajo perturbación mínima), `z_4` supervisa automáticamente la actualización incremental de prototipos en `root_k0`.
   - *Offline ("Modo Sueño"):* destilar $z_K \to z_0$ (`Consistency Loss` + `Logit-KL`) sobre casos Régimen B verificados para transferir resoluciones cross-lingües y acelerar el reflejo `k=0` evitando *model collapse*.
3. **Descubrimiento automático de cartuchos `.toolpack` (Régimen D):** clusterizar en $\mathbb{S}^{D-1}$ las consultas huérfanas con alto $r_\perp$ que escalan a teacher/humano para detectar automáticamente dominios nuevos y fabricar nuevos `.toolpack` modulares (de tools o conocimiento) hot-plug.

---

## 🔧 TODO Interno Pendiente — Rotaciones Optimizadas (`SpinQuant` vs Hadamard Fijo)

- **Contexto:** Hoy nuestra implementación usa rotación **Hadamard fija** ($Q_{\mathrm{res}} = H S$, estilo QuaRot: `0` calibración previa, transformada rápida $O(D\log D)$, `cos = 0.9997` en `W4_g32`, aunque deja un residuo de cuantización $\|\eta_q\| \approx 0.0245$ — mayor en perfiles `W3` / `E8P 2-bit`).
- **Oportunidad (`SpinQuant` — Cayley-SGD sobre $R_1 \in SO(D)$):** reemplazar las rotaciones fijas por rotaciones ortogonales **aprendidas offline sobre un muestreo pequeño de calibración** (`~128–256` textos representativos durante `prepare-base`):
  - **100% compatible con toda nuestra teoría:** como $R_1 \in O(D)$ sigue siendo estrictamente ortogonal, el **Teorema 1** (invarianza de trayectoria CODI y Detector Epistémico), `CODIRT03`, `.toolpack` y `READOUT_HEAD = 12` se mantienen exactos sin cambiar las matemáticas.
  - **Impacto esperado:** menor error de cuantización $\|\eta_q\|$ (especialmente crítico en `E8P 2-bit` / `W3`), menor piso de ruido en el residuo ortogonal $r_\perp^{\mathrm{raw}}$ del Detector Epistémico, y posible ganancia extra en fidelidad base de prosa + tools.
  - **Trade-off a evaluar en ablación:** `prepare-base` suma ~2–3 min de calibración Cayley-SGD + almacenamiento de $R_1$ (`~12.5 MB` FP16 denso o factorizado en bloques ortogonales en el header `.bacodi`) y costo de rotación de *embeddings*/`lm_head` frente a FWHT $O(D\log D)$ — conviene evaluar si el salto en `W4_g32` y `E8P 2-bit` justifica reemplazar Hadamard fijo por defecto o dejarlo como perfil `--rotation spinquant`.

---

## 🎯 TODO Interno Pendiente — Eliminar Rama Supervisada `escalate` (Reemplazo *Zero-Shot* por Detector Epistémico)

- **Problema de fondo:** Entrenar a mano una rama supervisada de derivación/escalamiento (`escalate`) intenta aproximar con ~50–100 ejemplos sintéticos el **complemento infinito** de los dominios soportados (*problema mal planteado / ill-posed*): cualquier consulta fuera de alcance con fraseo nuevo queda mal cubierta, y además esa rama contamina $U_r^{\mathrm{raw}}$ y $s_{\max}$ al absorber direcciones de OOD dentro del subespacio "conocido".
- **Propuesta de mejora:** Dejar de entrenar una rama supervisada de derivación y delegar el escalamiento al **Detector Epistémico (Régimen D: $r_\perp^{\mathrm{raw}}$ + $d_M$ + $s_{\max}$ + señal anti-*Prose-Sink* $\mathrm{JS}(p_0 \| p_K)$ / $H_{\mathrm{tok}}$)**:
  - **Beneficio 1 (Coherencia geométrica):** Todo lo que cae fuera del soporte conocido se deriva automáticamente *zero-shot* sin tener que inventar corpus negativo de "todo lo que el modelo no hace".
  - **Beneficio 2 (Menos tamaño y menos tiempo de entrenamiento):** Se elimina 1 `.toolpack` entero (`~14 MB`), sus prototipos y su corpus sintético.
  - **Requisito estricto de validación científica (0 % fuga):** Medir $\mathrm{AUROC}_{\mathrm{epist}}$ sobre una base **100 % libre de fuga** (base congelada pura o `pretune-k4` entrenado *exclusivamente* sobre las ramas reales de dominio + prosa, excluyendo estrictamente tanto `escalate` como cualquier dominio propietario de prueba) y comprobar que el Detector Epistémico atrapa *zero-shot* tanto pedidos complejos fuera de alcance como conocimiento no preentrenado.

---

## 📡 TODO Interno Pendiente — Telemetría Epistémica en Respuestas del Motor + Escalera Lema→Teorema

- **Telemetría Epistémica al lector/cliente (`codi_runtime` + `codi-server` + UI):** incluir en cada respuesta de `/v1/chat/completions` (JSON y evento SSE final) un campo calibrado `epistemic_telemetry` (`episode_id`, `regime: A|B|C|D`, `risk_epist`, `score_aleat`, `r_perp_raw`, `d_maha_cls`, `rho_max`, `kappa_max`, `margin_g`, `k_steps_used`, `js_readout`, `h_payload`) y opcionalmente una etiqueta colapsable inyectada determinísticamente por el runtime (`<epistemic id="..." ... />`, stripeada automáticamente del historial antes del turno siguiente). Mostrar una insignia clara en la interfaz web (`Reflejo`, `Razonado`, `Ambiguo`, `⚠ Frontera Epistémica`) con controles de feedback enlazados al `episode_id`.
- **Protocolo de Retroalimentación por `episode_id` + *Hindsight Latent Rationalization* (TODO futuro):**
  - Almacenar por `episode_id` el paquete de episodio `(prompt, z_0..z_K, pack, métricas, salida)` en un búfer circular (`~32 KiB/episodio`) aceptando feedback diferido vía `POST /v1/epistemic/feedback` o `<feedback id="..." verdict="ok|wrong|partial">...</feedback>` con niveles de confianza anti-poisoning (`tier_0` oráculo determinista, `tier_1` operador/teacher autenticado, `tier_2` cuarentena de usuario final).
  - **Prototipado rápido con modelo grande (*LLM-as-a-Judge / Teacher*):** usar un modelo grande offline para evaluar automáticamente `ok/wrong` y proveer la respuesta correcta (`truth`) en pruebas rápidas antes de pasar a verificadores reales.
  - **Respuestas complejas (*Hindsight Latent Rationalization*, estilo STaR en espacio latente CODI):** cuando un `episode_id` complejo se marca como inválido y se aporta `truth`, ejecutar un pase offline condicionado `(prompt + pista/verdad)` para que el modelo encuentre una traza/trayectoria latente válida $(z_0^{\star}\dots z_K^{\star})$ que derive `truth`, verificar que el resultado coincida y luego **destilar esa trayectoria latente hacia el `prompt` original sin pista** dentro del Sueño Nivel 2 (sujeto a Compuerta Doble).
- **Escalera Composicional Auto-Verificada (*Slow Verified Crystallization*):** acoplar el Detector Epistémico (filtro de Zona de Desarrollo Próximo) a un árbitro externo inmutable (Lean/compilador/paridad FP64/simulador de post-condiciones) para compilar lentamente lemas verificados en cartuchos `.toolpack` apilables hacia teoremas compuestos.
