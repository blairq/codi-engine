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
| **1E. Mini-Encoder acoplado ($T_M, \mathbb{R}^{D_M}$) para filtro online y cobertura activa** mientras el teacher genera | 🔮 Bloque 4 | Rechaza colisiones en tiempo real y evita paráfrasis redundantes (`~50×` más rápido que el modelo grande) |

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
| **3A. Tokens atómicos de sintaxis tool-calling (`6` XML + `~8` JSON)** vía *Fast Vocabulary Transfer* | 📋 Bloque 4 | Acorta **`~40 %` el decode** y **`~20 %` el prefill JSON**, **mata de raíz el bug BPE `=` vs `=x`** y mantiene 100 % hot-plug |
| **3B. Ajuste ligero de lector de `Estado JSON` en capas bajas (`L0..L3`)** fusionado en W4 | 📋 Bloque 4 | **`0.00 ms`** extra en runtime; todas las ramas futuras heredan mejor verificación contra `Estado` |
| **3C. SpinQuant (rotación Cayley aprendida)** | 🔮 Futuro | Reducción adicional de outliers W4 |

### Etapa 4 — Router 100 % Modular (`CODIRT03`, `train_mlp_router_tree.py`, `toolpack.hpp`, `codi_server`)
| Ítem | Estado | Qué resuelve / Impacto |
|---|---|---|
| **`CODIRT03` INT8 Multi-Prototype (`M=6`)** + margen adaptativo `max_k=2` (`0.25`) | ✅ Implementado (⭐ Default) | `166 KB`, `53.6 µs` C++, **`94.55%` (`1171`) / `92.83%` (`290`)**, 100 % hot-plug |
| **4A. Parada Adaptativa de Banach (`Anytime CODIRT03`)** (`0→4` o `0→1→2→4`) | ✅ Implementado (`engine.py`, `scheduler.py`, `codi_server`, Studio) | **`128 L → 9.8 L` (`13.1×` menos capas, `Δ = 0.00%`)** o `20.9 L` con **0 bytes extra** (`--banach-tau 0.70`) |
| **4B. Fusión modular `[z_0, z_4]` en `CODIRT03`** | 📋 Bloque 3 | Combina señal léxica ($k=0$) y razonamiento ($k=4$) sin perder hot-plug |
| **4C. Mini-Front (`~3 ms`) sobre la misma tabla `CODIRT03`** | 🔮 Bloque 4 | Filtra `Estado` con `state_keys` *antes* de correr el prefill grande |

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
| **5C. `Readout Residual Adapter` por `.toolpack` antes de `lm_head` (`320 KB`, `0.01 ms`)** | 📋 Bloque 4 | Afina logits de tool calling sin distorsionar GDN/KV; 100 % hot-plug |

### Etapa 6 — Motor de Inferencia y Decode (`codi_runtime`, C++/CUDA, `codi_server`)
| Ítem | Estado | Qué resuelve / Impacto |
|---|---|---|
| `state_keys` declarativos + **Absorción `verify_tokens` del Trie en CUDA Graph** | ✅ Implementado | `-5.8×` prompt y **`-56 %` llamadas de decode** (`Δ = 0.000` bit-exacto) |
| **6A. `NoOOV` subword BPE nativo en `CodiRuntime.encode()`** | ✅ Implementado (`engine.py` + `test_runtime_v2.py`) | Lleva el `+7.1` pts OOV al motor productivo con costo `0` |
| **6B. `Anytime Banach CODIRT03` en `CodiRuntime` / `codi_server`** | ✅ Implementado (`engine.py`, `scheduler.py`, `server.py`) | Activa la parada temprana de Banach (`--banach-tau 0.70`) preservando el atractor `K=4` en `.toolpack` |
| **6C. Chequeo de entropía en primer token de valor bajo Trie** | 📋 Bloque 3 | Evita forzar alucinación cuando falta un dato |
| **6D. Mini-Draft EAGLE (`1` capa en $\mathbb{R}^D$) sobre `verify_tokens`** | 🔮 Bloque 4 | `2–3×` más velocidad en valores y prosa, salida bit-exacta |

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

1. **BLOQUE 1 — Cerrar la receta de entrenamiento (12 min en 2× 3090):**
   Validación limpia a `90p` ya sin el bug BPE (`T1_full` clásico + Permutación `Estado` + `Logit-KL` vs `Entropy-Focus` simétrico + Permutación + `Logit-KL`, con `ASVD_commit >= 0.98`) para fijar la fórmula ganadora definitiva.
2. **BLOQUE 2 — Integrar todo lo ya probado en `codi-engine` + Studio + limpiar basura:**
   `NoOOV` nativo en `engine.py`, `Anytime Banach CODIRT03` en runtime/server, `ASVD_commit >= 0.98` + `Logit-KL` + `Permutación Estado` + Multi-GPU en CLI/Studio, y borrar flags del cementerio antes de mergear a `master`.
3. **BLOQUE 3 — Fábrica de Corpus v2 + `CDNV v2` + Benchmark a Épocas Reales (`3.5–4` épocas):**
   Implementar `CDNV v2` (`M=6`, `LOO-CODIRT03`, intra-rama, $D_{\text{eff}}$) y `gen_corpus.py` v2 (grilla bordes/opcionales + grounding de `Estado` + variación de orden), probar y medir el salto real a épocas completas (`~90%+`).
4. **BLOQUE 4 — Ola 3 Avanzada (Base v2 + Readout + Mini-Modelo):**
   Tags atómicos XML+JSON + lector `L0..L3` al re-destilar el `.bacodi` base, `Readout Adapter 320 KB` por `.toolpack`, y Mini-Modelo acoplado (primero Mini-Encoder para corpus/Studio `< 1 s`, luego opcional Mini-Front/EAGLE en runtime).
