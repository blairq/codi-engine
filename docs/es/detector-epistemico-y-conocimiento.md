# Detector Epistémico, Cartuchos de Conocimiento y Routing Dual Anytime

> Idioma: **Español** | [English Version](../en/epistemic-and-knowledge.md) | [Documentación Completa (ES)](README.md) | [Guía de Entrenamiento (ES)](tools/train.md) | [Paper Matemático (ES)](paper-detector-epistemico-sueno-codi.md)

Esta guía técnica documenta las capacidades de segunda generación de **`codi-engine`**:

1. **Cartuchos de Conocimiento Puro (`--pack-mode knowledge`)** junto a los cartuchos de herramientas (`--pack-mode tool`), con **Hot-Unplug por Softmax Global** (`0 %` de fuga hacia ramas hermanas).
2. **Enrutador Multiprototipo Dual Anytime (`CODIRT03`)** con parada adaptativa en `k = 0` (`--banach-tau 0.70`) e **invariante U-Valley**.
3. **Detector Epistémico Integrado (`codi_runtime.epistemic`)** con base ortonormal unificada dual `k=0 / k=4`, distancia de Mahalanobis intra-clase, cota esférica del Teorema 2, entropía de payload exacta y **4 Regímenes Cognitivos (`A`, `B`, `C`, `D`)** para **escalamiento Zero-Shot**.
4. **Telemetría Epistémica y Protocolo de Retroalimentación por Episodio** en `codi-server` y la Consola Web.

---

## Arquitectura de Referencia

```mermaid
flowchart TD
    IN["Prompt de usuario (sin tools en prompt)"]
    PRE["1. Prefill sobre base congelada (.bacodi · 0 LoRA)"]
    Z0["Estado inicial z_0 en espacio Q_res^T"]
    K0{"2. Router k=0 (root_k0.codirouter · CODIRT03)"}
    HALT_P["Parada temprana k=0 (prose_score >= banach_tau)"]
    CODI["3. Bucle CODI K=4 pasos (base congelada)"]
    ZK["Estado reflejado z_{K-1} y trayectoria z_traj"]
    RTR{"4. Router CODIRT03 + Softmax Global sobre todas las C clases"}
    PROSA["Ruta PROSA: 0 LoRA · commit_steps=0"]
    KNOW["Cartucho de Conocimiento (mode=knowledge · has_trie=False · commit_steps=1)"]
    TOOL["Cartucho de Herramientas (mode=tool · ToolSpecTrie · commit_steps=1)"]
    DEC["5. Decode + Entropia exacta H_payload sobre vocabulario activo"]
    EPI["6. EpistemicDetector: r_perp, d_M_cls, T_2, rho_max, kappa_max, H_payload"]
    REG["Clasificacion de Regimen: A / B / C / D + episode_id"]
    STORE["7. ExperienceStore + /v1/epistemic/feedback + Web UI"]

    IN --> PRE --> Z0 --> K0
    K0 -- "Prosa confiable en k=0" --> HALT_P --> PROSA
    K0 -- "Cartucho o baja confianza" --> CODI --> ZK --> RTR
    RTR -- "Prosa o rama descargada (Hot-Unplug)" --> PROSA
    RTR -- "Cartucho knowledge activo" --> KNOW
    RTR -- "Cartucho tool activo" --> TOOL
    PROSA --> DEC
    KNOW --> DEC
    TOOL --> DEC
    ZK -. "z_traj" .-> EPI
    Z0 -. "z_0 (si k=0)" .-> EPI
    DEC --> EPI --> REG --> STORE
```

---

## 1. Cartuchos de Conocimiento Puro (`--pack-mode knowledge`) vs. Herramientas (`--pack-mode tool`)

Un `.toolpack` (`CODITP01`) ya no se limita a emitir llamadas estructuradas `<tool_call>`. `codi-engine` soporta dos modos nativos de cartucho modular enchufable en caliente sobre la misma base `.bacodi` congelada:

| Característica | `--pack-mode tool` *(default)* | `--pack-mode knowledge` |
|---|---|---|
| **Objetivo** | Selección de funciones y extracción estricta de argumentos XML | Conocimiento factual, manuales técnicos, políticas o prosa especializada |
| **Ponderación de pérdida** | Multiplica tokens `<function=...>` (`--function-weight`) y `<parameter=...>` (`--param-weight`) + `minority_balance` | Pérdida de lenguaje natural + **`--fact-token-weight`** agnóstico al dominio (pondera números, códigos, unidades y nombres propios; `minority_balance` desactivado) |
| **Perfil recomendado** | `toolpack_std` (`L16..L31`, GDN/Attn + `MLP_DOWN`) | **`toolpack_knowledge`** (`L10..L31`, `GDN_OUT`, `ATTN_O`, `MLP_GATE/UP/DOWN` — memoria clave-valor FFN media-alta) |
| **Sección 4 (Trie JSON)** | Esquema `tools` y `sequences` extraídos del corpus; `has_trie = True` | `"pack_mode": "knowledge"`, `"tools": []`, `"sequences": []`; `has_trie = False` |
| **Especulación Trie en decode** | Activa (`ToolSpecTrie` propone ráfagas XML sin pérdida) | Desactivada limpiamente (`ToolSpecTrie` devuelve vacío; prosa libre sin restricciones) |
| **Adaptador de readout** | Opcional (`--readout-adapter`) | **Altamente recomendado** (`--readout-adapter --readout-rank 32`) para factualidad fina |
| **Verificación A/B (`/v1/toolpacks/compare`)** | Verifica diferencia de `has_tool_call` o ruta activa | Verifica diferencia de ruta activa o texto generado (`ON` vs `OFF`) |

### Declaración en `specs/tree_spec.json`

Para declarar un cartucho de conocimiento puro dentro de un Tool Tree (compatible con `split-tree`, `train-tree` y `train_mlp_router_tree.py`), definí `"mode": "knowledge"` y `"tools": []`:

```json
{
  "branches": {
    "audio": {
      "parent": "",
      "mode": "tool",
      "description": "Control de mezclador, volumen y ruteo de audio",
      "tools": ["audio_set_volume", "audio_mute_channel"]
    },
    "calendar": {
      "parent": "",
      "mode": "tool",
      "description": "Eventos, recordatorios y disponibilidad",
      "tools": ["calendar_create_event", "calendar_list_events"]
    },
    "tech_manual": {
      "parent": "",
      "mode": "knowledge",
      "description": "Manual técnico de referencia y procedimientos operativos",
      "tools": []
    }
  }
}
```

### Entrenamiento de un Cartucho de Conocimiento (`codi_train.py`)

El entrenamiento combina `--pack-mode knowledge`, `--profile toolpack_knowledge` (enfocado en memoria clave-valor FFN media-alta en `L10..L31`), `--fact-token-weight 2.5` (ponderación agnóstica al dominio sobre dígitos, códigos, unidades y entidades), `--readout-adapter` (adaptador residual modular justo antes de `lm_head`) y `--asvd-energy 0.995` (compresión exacta $r \times r$ por SVD ponderada por activaciones preservando máxima precisión factual):

```bash
python3 tools/train/codi_train.py toolpack \
  --base Qwen/Qwen3.5-4B \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --branch tech_manual \
  --pack-mode knowledge \
  --description "Manual técnico y especificaciones de referencia" \
  --data ./out/split/tech_manual.jsonl \
  --negatives ./out/split/prosa_neg.jsonl \
  --output ./runs/toolpacks/tech_manual.toolpack \
  --profile toolpack_knowledge \
  --fact-token-weight 2.5 \
  --lora-r 16 --lora-alpha 16 --epochs 5 \
  --readout-adapter --readout-rank 32 \
  --asvd-energy 0.995 \
  --device cuda:0
```

Al cargar el archivo resultante con `CodiRuntime.load_toolpack()`, el runtime inspecciona la Sección 4 (`pack_mode == "knowledge"` o `tools == []` y `sequences == []`), descarta el `ToolSpecTrie` de ese `pack_id` y marca `info.has_trie = False`. Durante la generación, el decodificador jamás intenta forzar sintaxis `<tool_call>`.

### Hot-Unplug por Softmax Global (`0 %` de fuga entre ramas hermanas)

Al apagar un cartucho en vivo (`DELETE /v1/toolpacks/{id}` o checkbox OFF en la Web UI), un enfoque ingenuo que enmascara los logits de la clase descargada *antes* del softmax renormalizaría su probabilidad sobre las ramas hermanas restantes — causando activaciones falsas en cartuchos no relacionados.

En `codi-engine`, `score_node()` (`include/codi/toolpack.hpp`) calcula el **Softmax Global sobre la totalidad de las $C$ clases entrenadas** (incluidas las descargadas) y solo después filtra los candidatos elegibles presentes en memoria:

$$p_c = \frac{\exp(\ell_c / T)}{\sum_{j=0}^{C-1} \exp(\ell_j / T)}$$

Cuando el usuario hace una consulta sobre `tech_manual` estando `tech_manual.toolpack` **descargado (OFF)**, el logit alto de `tech_manual` sigue dominando el denominador global, por lo que todas las ramas hermanas cargadas (`audio`, `calendar`, `devops`) conservan probabilidades cercanas a `0` (por debajo de `prose_threshold`). El motor cae limpiamente a **prosa de base congelada (`0` LoRA)** con **`0 %` de fuga hacia ramas hermanas**.

---

## 2. Enrutador Multiprototipo Dual Anytime (`CODIRT03`)

El formato **`CODIRT03`** reemplaza el MLP pesado por prototipos esféricos cuantizados en **INT8** entrenados mediante *Spherical K-Means++* con 3 reinicios (`~165 KB`, `~15 µs`, sin sobreajuste por gradiente).

Para cada clase $c \in \{0, \dots, C-1\}$ con prototipos unitarios $\{p_m\}_{m \in \mathcal{M}_c}$, el puntaje en escala coseno y el logit son:

$$g_c(\hat{z}) = \frac{1}{\tau}\left(\mathrm{LogSumExp}_{m \in \mathcal{M}_c}(\tau \langle \hat{z}, p_m \rangle + b_m) + b_c\right), \qquad \ell_c(\hat{z}) = \frac{\tau \cdot g_c(\hat{z})}{T}$$

### Entrenamiento Dual Anytime (`root.codirouter` + `root_k0.codirouter`)

Con `--router-type mproto --dual-anytime`, [`tools/train/train_mlp_router_tree.py`](../../tools/train/train_mlp_router_tree.py) extrae en una sola pasada tanto $z_0$ (post-prefill, `k=0`) como $z_{K-1}$ (post-CODI, `k=4`) sobre el `.bacodi` cuantizado real y exporta **dos archivos complementarios**:

- `root.codirouter`: tabla principal `CODIRT03` entrenada sobre $z_{K-1}$ (o fusión `--fuse-k0-k4 --k0-weight 0.35`).
- `root_k0.codirouter`: tabla compañera `CODIRT03` entrenada exclusivamente sobre el espacio $z_0$ (`k=0`).

```bash
python3 tools/train/train_mlp_router_tree.py \
  --bacodi ./runs/base/base-w4_lm8_g32.bacodi \
  --tree-spec ./specs/tree_spec.json \
  --data ./out/split/router_cal.jsonl \
  --out-dir ./runs/routers \
  --router-type mproto \
  --mproto-k 6 --mproto-tau 20.0 \
  --dual-anytime \
  --device cuda:0
```

### Parada Adaptativa en `k=0` (`--banach-tau 0.70`) e Invariante U-Valley

Al servir con `--banach-tau 0.70` (valor por defecto en `codi-server` y `ContinuousBatchScheduler`), el método `CodiRuntime.route_slot_anytime()` evalúa primero `root_k0.codirouter` en `k=0` (antes de ejecutar ningún paso CODI):

- **Ruta Prosa (parada en `k=0`):** si el router `k=0` elige `prose` con `prose_score >= banach_tau`, el slot **se detiene inmediatamente en `k=0`**, salta los `K=4` pasos CODI y decodifica directo con la base congelada (`0` LoRA, máxima velocidad y latencia mínima).
- **Ruta Cartucho (Invariante U-Valley):** si en `k=0` o en un paso intermedio $s < K$ se selecciona un cartucho (de herramientas o de conocimiento), el scheduler **siempre completa los pasos CODI restantes hasta $K_{\mathrm{exec}} = K$** (`K=4`) antes de ejecutar `commit_steps = 1` y decodificar. Esto garantiza el **invariante U-Valley**: todo cartucho aterriza exactamente sobre el atractor $K_{\mathrm{exec}} = K$ en el que fue entrenado, evitando degradación por desalineación de pasos latentes.

---

## 3. Detector Epistémico Integrado (`codi_runtime.epistemic`)

El módulo [`python/codi_runtime/epistemic.py`](../../python/codi_runtime/epistemic.py) implementa en Python puro + NumPy un detector de incertidumbre epistémica y aleatoria sin dependencias externas ni pasadas adicionales del modelo.

### Fundamento Geométrico, Dinámico y de Readout

1. **Base Ortonormal Unificada Dual `k=0 / k=4` ($U_r^{\mathrm{joint}}$):**
   - `EpistemicCalibration._build_unified_basis()` construye una base ortonormal $U_r^{\mathrm{joint}} \in \mathbb{R}^{D \times r}$ que:
     1. Contiene exactamente el subespacio de todos los centroides de clase $\mu_c$ ($\varepsilon_\mu = 0$).
     2. Se extiende ortogonalmente con los principales vectores singulares derechos del segundo momento $M_2$ hasta rango $r$.
     3. Diagonaliza la covarianza intra-clase proyectada $\tilde{\Sigma}_W = U_{\mathrm{raw}}^T \Sigma_W U_{\mathrm{raw}} = V \mathrm{diag}(\tilde{\lambda}) V^T$, fijando $U_r^{\mathrm{joint}} = U_{\mathrm{raw}} V$.
   - Cuando se provee `Z_k0`, la calibración almacena una segunda base `U_r_k0` (`mu_proj_k0`, `inv_eigs_k0`, `mu_perp_k0`, `sigma_perp_k0`, `mu_m_k0`, `sigma_m_k0`, `eps_p_k0`, `l_p_k0`). Así, las consultas de prosa que paran en `k=0` se evalúan en la variedad $z_0$, mientras las consultas que ejecutan `K=4` se evalúan en $z_{K-1}$.

2. **Residual Ortogonal Exacto ($r_\perp^{\mathrm{raw}}$) y Mahalanobis Intra-Clase ($d_M^{\mathrm{cls}}$):**
   - `compute_r_perp_raw()` proyecta $c_z = (U_r^{\mathrm{joint}})^T \hat{z}$ y calcula $r_\perp^{\mathrm{raw}} = \|\hat{z} - U_r^{\mathrm{joint}} c_z\|_2$ por resta vectorial directa (nunca $\sqrt{1 - \|c_z\|^2}$, evitando cancelación catastrófica cerca de $0$).
   - `compute_d_maha_cls()` mide la distancia mínima de Mahalanobis al centroide más cercano dentro de $U_r^{\mathrm{joint}}$, cerrando las **cavidades inter-cluster bajo Neural Collapse** que escaparían a una proyección radial simple:
     $$d_M^{\mathrm{cls}}(\hat{z}) = \min_{c} \sqrt{\sum_{i=1}^{r} \frac{(\mu_{c,i}^{\mathrm{proj}} - c_{z,i})^2}{\tilde{\lambda}_i + \lambda_0}}$$

3. **Cota Esférica Ajustada (Teorema 2):**
   - `compute_t2_bound(r_perp, eps_p, l_p)` acota superiormente la similitud coseno máxima alcanzable contra los prototipos del router dado el residual ortogonal $r_\perp^{\mathrm{raw}}$ y el residuo de prototipos $\varepsilon_p$:
     $$T_2(r_\perp, \varepsilon_p, L_p) = \begin{cases} L_p & \text{si } r_\perp < \varepsilon_p / L_p \\ \sqrt{\max(0, 1 - r_\perp^2)}\sqrt{\max(0, L_p^2 - \varepsilon_p^2)} + \varepsilon_p r_\perp & \text{en caso contrario} \end{cases}$$

4. **Dinámica de Trayectoria Latente Segura ante Puntos Fijos ($\rho_t$, $\kappa_t$):**
   - `compute_trajectory_stats(z_traj, delta_floor=1e-3)` calcula en la hiperesfera unitaria los pasos $\delta_t = \|\hat{z}_{t+1} - \hat{z}_t\|_2$, la razón de contracción $\rho_{\max} = \max_t (\delta_t / (\delta_{t-1} + 10^{-8}))$ y la curvatura de giro $\kappa_{\max} = \max_t (1 - \cos(\Delta \hat{z}_t, \Delta \hat{z}_{t-1}))$.
   - Protección de punto fijo: cuando $\max(\delta_t, \delta_{t-1}) < \text{delta\_floor}$ se fija $\rho_t = 0$, y cuando $\min(\delta_t, \delta_{t-1}) < \text{delta\_floor}$ se fija $\kappa_t = 0$, evitando falsos picos de curvatura por ruido numérico en trayectorias ya convergidas.

5. **Entropía Exacta de Payload ($H_{\mathrm{payload}}^{(W)}$) y JSD de Readout:**
   - `compute_exact_entropy_and_top64(logits)` calcula la entropía de Shannon exacta en **float64 sobre todo el vocabulario activo** ($H = \log Z - \frac{1}{Z}\sum_i e^{x_i - m}(x_i - m)$) más los `top-64` tokens y la masa de cola (`tail_prob`).
   - El scheduler muestrea una ventana de hasta 24 tokens de prosa **ignorando bloques `<think>...</think>`, tags de control, puntuación y *stopwords* sintácticas en español e inglés** (`is_payload_token()`), registrando el máximo $H_{\mathrm{payload}}^{(W)}$ y el token más incierto (`h_payload_token`).
   - Cuando está disponible una comparación entre `k=0` y `k=K`, `compute_js_top64_union()` calcula la divergencia de Jensen-Shannon exacta sobre la unión de los `top-64` + cubeta de cola.

6. **Umbrales Conformes Mondrian Puros por Ruta y De-Biasing ABTT Pre-$r_\perp$ en Prosa:**
   - La prosa abierta tiene mayor varianza latente natural que las llamadas estructuradas a herramientas; compartir un único umbral global `tau_e` infla los falsos positivos sobre prosa en distribución.
   - `EpistemicCalibration.fit_from_latents(..., conformal_alpha=0.05, abtt_k=0, h_payload_prose_val=...)` implementa **Predicción Conformal Mondrian Pura**: conserva una **única puntuación global de no-conformidad** $S_{\mathrm{epist}}^{\mathrm{dom}}$ (preservando el ranking AUROC/ECE y conviviendo limpiamente con cartuchos de conocimiento y de herramientas) y particiona únicamente los cuantiles conformes de muestra finita por ruta/clase (`tau_e_prose` en prosa, `tau_e_tool = max_c q_{1-\alpha}(S_dom | c)` sobre todas las clases no-prosa) tanto en `k=4` como en `k=0` (`tau_e_tool_k0`, `tau_e_prose_k0`), además de calibrar `tau_h` sobre `h_payload` de prosa ID.
   - Cuando `abtt_k > 0`, estima las primeras `k` direcciones principales de ruido de la prosa ID centrada (`abtt_prose`, `abtt_prose_k0`), las proyecta fuera y renormaliza a $\mathbb{S}^{D-1}$ *antes* de calcular $r_\perp^{\mathrm{raw}}$ y $d_M^{\mathrm{cls}}$ en consultas ruteadas a prosa (preservando la invarianza ortogonal $O(D)$ del Teorema 1).
   - El Régimen `D` usa compuertas desacopladas: `(s_epist_dom > tau_e_eff) or (routed_to_prose and s_epist_prose > tau_e)`, informando el umbral efectivo en `telemetry.tau_e_used`.

7. **Validación Determinista de Estado/Esquema en Runtime (`codi_runtime.validate_tool_call_against_state`):**
   - Cuando el prompt incluye un bloque JSON inicial `State: {...}` / `Estado: {...}` con listas de opciones válidas (`available_*`, `valid_*`, `allowed_*`, `disponibles_*` de strings u objetos `{id, name}`), `validate_tool_call_against_state(prompt, output_text, auto_rewrite=True)` verifica deterministamente los argumentos XML `<tool_call>` contra el estado en `< 0,1 ms` y puede reescribir alucinaciones fuera de estado en `<function=ask_clarification>`.

### Los 4 Regímenes Cognitivos (`A`, `B`, `C`, `D`)

El detector combina el riesgo epistémico de dominio $S_{\mathrm{epist}}^{\mathrm{dom}}$ (función de $r_\perp^{\mathrm{raw}}$, $d_M^{\mathrm{cls}}$ y $s_{\max}$), el riesgo epistémico en prosa $S_{\mathrm{epist}}^{\mathrm{prose}}$ (función de $H_{\mathrm{payload}}$ y $J_{\mathrm{readout}}$, activo solo cuando `routed_to_prose=True`) y la incertidumbre aleatoria $S_{\mathrm{aleat}}$ (función del margen entre clases $\Delta g$ y la curvatura $\kappa_{\max}$):

$$S_{\mathrm{epist}} = \max\!\left(S_{\mathrm{epist}}^{\mathrm{dom}},\; S_{\mathrm{epist}}^{\mathrm{prose}}\right)$$

| Régimen | Etiqueta (`regime_label`) | Condición exacta en `EpistemicDetector.evaluate()` | Interpretación operativa |
| :---: |---|---|---|
| **`A`** | `Reflejo` | $S_{\mathrm{epist}} \le \tau_e$, no ambiguo y `k_steps_used == 0` | Consulta familiar resuelta en `k=0` (prosa directa sin pasos CODI) |
| **`B`** | `Razonado` | $S_{\mathrm{epist}} \le \tau_e$, no ambiguo y `k_steps_used > 0` | Consulta dentro de distribución resuelta tras reflexión CODI `K` pasos |
| **`C`** | `Ambiguo` | $S_{\mathrm{epist}} \le \tau_e$ y ($\Delta g < \tau_\Delta$ o $\kappa_{\max} > 0.8$ o $S_{\mathrm{aleat}} \ge 0.55$) | Incertidumbre aleatoria / frontera entre dos ramas conocidas (ideal para clarificar o composición `top-2`) |
| **`D`** | `Frontera Epistémica` | $S_{\mathrm{epist}}^{\mathrm{dom}} > \tau_e^{\mathrm{eff}}$ (umbral Mondrian por ruta/paso `tau_e_used`) o ($S_{\mathrm{epist}}^{\mathrm{prose}} > \tau_e$) | Consulta fuera de distribución (OOD), cavidad inter-cluster o alta entropía factual — **escalamiento Zero-Shot** |

### Escalamiento Zero-Shot: por qué el Régimen `D` reemplaza cartuchos `escalate` supervisados

Entrenar una rama supervisada `escalate` intenta modelar el **complemento infinito del dominio** con unos cientos de ejemplos sintéticos negativos. Eso es matemáticamente mal planteado: cualquier consulta OOD distinta de los negativos sintéticos cae en el interior del simplex de clases conocidas, y los propios ejemplos negativos suelen solaparse en CDNV con ramas reales.

Con el Detector Epistémico integrado, **no hace falta entrenar ni mantener un cartucho `escalate`**:
- Las consultas fuera de distribución disparan un residual ortogonal alto ($r_\perp^{\mathrm{raw}}$), una distancia de Mahalanobis elevada ($d_M^{\mathrm{cls}}$) o una entropía de payload alta ($H_{\mathrm{payload}}$).
- El detector clasifica el episodio directamente en **Régimen `D` (`Frontera Epistémica`)** en modo **Zero-Shot**, permitiendo al orquestador abstenerse, pedir confirmación o derivar a un modelo mayor sin ningún corpus negativo artificial.

### Recorrido Completo por la API de Python

```python
import numpy as np
from codi_runtime import (
    CodiRuntime,
    EpistemicCalibration,
    EpistemicDetector,
    ExperienceStore,
)
from codi_runtime.engine import _load_codirt03_table

# 1. Ajustar calibración dual k=0 / k=4 desde latentes de router_cal.jsonl
#    Z_k4: [N, D] post-CODI (k=4), Z_k0: [N, D] post-prefill (k=0)
#    y:    [N] índices de clase en [0..C-1]
rt_main = _load_codirt03_table("./runs/routers/root.codirouter")
rt_k0 = _load_codirt03_table("./runs/routers/root_k0.codirouter")

cal = EpistemicCalibration.fit_from_latents(
    Z_k4,
    y,
    classes=rt_main.classes,
    r=64,
    router_table=rt_main,
    Z_k0=Z_k0,
    router_table_k0=rt_k0,
    val_fraction=0.25,
    conformal_alpha=0.05,
    abtt_k=2,
    seed=42,
)
cal.save("./runs/routers/epistemic_cal.npz")

# 2. Cargar calibración en el runtime de producción
rt = CodiRuntime(
    model_path="./runs/base/base-w4_lm8_g32.bacodi",
    tokenizer="Qwen/Qwen3.5-4B",
    toolpacks=["./runs/toolpacks/audio.toolpack", "./runs/toolpacks/tech_manual.toolpack"],
)
rt.load_router("./runs/routers/root.codirouter")
rt.load_anytime_k0_router("./runs/routers/root_k0.codirouter")
rt.load_epistemic_calibration("./runs/routers/epistemic_cal.npz")

# 3. Evaluación manual directa con EpistemicDetector
detector: EpistemicDetector = rt.get_epistemic_detector()
telemetry = detector.evaluate(
    z_traj=[z_0, z_1, z_2, z_3, z_4],
    router_table=rt_main,
    router_table_k0=rt_k0,
    routed_packs=[{"name": "tech_manual", "weight": 1.0}],
    k_steps_used=4,
    h_tok_0=0.21,
    h_payload=0.45,
    h_payload_token="voltaje",
)
print(telemetry.regime, telemetry.s_epist, telemetry.to_dict())

# 4. Registro de episodios y feedback verificado con ExperienceStore
store = ExperienceStore(maxlen=1000, jsonl_path="./runs/episodes.jsonl")
store.record(
    telemetry.episode_id,
    messages=[{"role": "user", "content": "¿Cuál es el límite térmico del módulo?"}],
    output_text="El límite térmico nominal es 75 °C.",
    epistemic=telemetry,
    routed_packs=[{"name": "tech_manual", "weight": 1.0}],
)
store.add_feedback(
    telemetry.episode_id,
    verdict="ok",
    verifier="operator",
    trust_tier="tier_1",
)
```

> **Fallback sin archivo `.npz`:** si no existe `epistemic_cal.npz` en disco, `runtime.get_epistemic_detector(auto_bootstrap=True)` construye automáticamente una calibración inicial mediante `EpistemicCalibration.from_router_table(table)` a partir de los prototipos `CODIRT03` (`calibrated=False`).

---

## 4. Telemetría Epistémica y Protocolo de Retroalimentación (`codi-server` + Web UI)

### Flags CLI de `codi-server`

```bash
python3 examples/codi_server/server.py \
  --model ./runs/base/base-w4_lm8_g32.bacodi \
  --tokenizer Qwen/Qwen3.5-4B \
  --toolpacks-dir ./runs/toolpacks \
  --router ./runs/routers/root.codirouter \
  --banach-tau 0.70 \
  --epistemic-cal ./runs/routers/epistemic_cal.npz \
  --epistemic-tag \
  --max-slots 8 --port 8080 --api-key codi-dev-key
```

- `--epistemic-cal <path.npz>`: carga explícitamente el archivo `EpistemicCalibration`. Si se omite, `codi-server` busca automáticamente `epistemic_cal.npz` primero en el directorio de `--router` y luego en el directorio de `--model`; si tampoco existe, cae en bootstrap desde los prototipos `CODIRT03`.
- `--epistemic-tag`: antepone una etiqueta inline `<epistemic ... />` a cada respuesta del asistente (desactivado por defecto; también controlable por petición con `"include_epistemic_tag": true`).
- `--banach-tau <float>`: umbral de parada adaptativa en `k=0` (por defecto `0.70`; `0.0` desactiva Anytime).

### Esquema JSON Exacto de `epistemic_telemetry`

Presente en el nivel raíz (y dentro de `codi_metrics.epistemic_telemetry`) de:
- `POST /v1/chat/completions` (respuesta JSON síncrona y chunk final de SSE antes de `[DONE]`).
- `POST /v1/toolpacks/compare` (en ambos lados: `on.epistemic_telemetry` y `off.epistemic_telemetry`).

```json
{
  "episode_id": "ep_9f3a1c2b8d4e0712a5c6f109e2b4d8a1",
  "regime": "B",
  "regime_label": "Razonado",
  "routed_to_prose": false,
  "routed_pack": "tech_manual",
  "k_steps_used": 4,
  "r_perp_raw": 0.2184,
  "d_maha_cls": 1.4215,
  "s_max": 0.8412,
  "t2_bound": 0.9758,
  "delta_g": 0.3105,
  "h_cls": 0.0412,
  "rho_max": 0.6241,
  "kappa_max": 0.1830,
  "deltas": [0.412, 0.2571, 0.1512, 0.0943],
  "h_tok_0": 0.194,
  "h_payload": 0.382,
  "h_payload_token": "75",
  "js_readout": null,
  "s_epist_dom": 0.0521,
  "s_epist_prose": 0.0,
  "s_epist": 0.0521,
  "s_aleat": 0.1128,
  "calibrated": true,
  "tau_e_used": 0.1942
}
```

### Etiqueta Inline `<epistemic ... />` (Auto-Limpieza de Historial)

Cuando `--epistemic-tag` o `"include_epistemic_tag": true` está activo, el runtime antepone al contenido de la respuesta:

```xml
<epistemic id="ep_9f3a1c2b8d4e0712a5c6f109e2b4d8a1" regime="B" risk="0.052" aleat="0.113" ood="0.218" dm="1.42" h_pay="0.38" k="4" pack="tech_manual" />
```

En el turno siguiente, `CodiRuntime.format_chat_prompt()` invoca automáticamente `strip_epistemic_tags()` sobre todo el historial de conversación para que estas etiquetas **nunca contaminen el prefill ni el estado latente** del modelo.

### Endpoints de Retroalimentación e Intercepción Inline

#### 1. `POST /v1/epistemic/feedback`

Registra un veredicto sobre un episodio emitido previamente por el servidor:

```bash
curl -X POST http://127.0.0.1:8080/v1/epistemic/feedback \
  -H "Authorization: Bearer codi-dev-key" \
  -H "Content-Type: application/json" \
  -d '{
    "episode_id": "ep_9f3a1c2b8d4e0712a5c6f109e2b4d8a1",
    "verdict": "wrong",
    "truth": "El límite térmico nominal es 80 °C.",
    "target_pack": "tech_manual",
    "verifier": "operator",
    "trust_tier": "tier_1"
  }'
```

Veredictos válidos (`VALID_FEEDBACK_VERDICTS`): `ok`, `good`, `correct`, `bien`, `wrong`, `bad`, `mal`, `hallucination`, `abstain`, `wrong_pack`, `missing_tool`, `needs_review`.

#### 2. `GET /v1/epistemic/episodes?limit=50`

Devuelve los episodios más recientes del `ExperienceStore` junto con su telemetría epistémica, cartuchos ruteados y lista de feedbacks asociados.

#### 3. Intercepción Inline `<feedback ...>...</feedback>` en `/v1/chat/completions`

Un cliente o agente puede enviar retroalimentación directamente dentro del último mensaje `user` de `/v1/chat/completions`:

```xml
<feedback id="ep_9f3a1c2b8d4e0712a5c6f109e2b4d8a1" verdict="wrong" pack="tech_manual" trust_tier="tier_1">El límite térmico nominal es 80 °C.</feedback>
```

- `codi-server` intercepta el tag mediante `parse_feedback_tags()`, registra el feedback en `ExperienceStore` y **si el mensaje no contiene texto adicional**, responde de inmediato sin consumir inferencia del modelo (`✓ Feedback registrado para ep_...`).
- Si hay texto adicional del usuario después del tag, el feedback se registra y solo el texto restante pasa al scheduler.

#### 4. Modelo Anti-Envenenamiento por `trust_tier`

Cada feedback guarda su procedencia (`verifier` y `trust_tier`) para aislar señales de consolidación y evitar envenenamiento de datos:

| `trust_tier` | Origen típico | Uso recomendado en consolidación |
|---|---|---|
| **`tier_0`** | Oráculo determinista / verificación programática (tests, código de salida de tool, validador de esquema) | Alta confianza — elegible para consolidación automática directa |
| **`tier_1`** | Operador autenticado o revisor humano *(valor por defecto en Web UI y API)* | Confianza verificada — elegible para revisión y reentrenamiento incremental |
| **`tier_2`** | Usuario final no verificado o heurística externa | Cuarentena — solo auditoría/telemetría; nunca consolida pesos sin promoción previa |

#### 5. Consola Web Interactiva (`http://127.0.0.1:8080/`)

Cada respuesta del asistente (tanto en el chat SSE como en las tarjetas A/B de `/v1/toolpacks/compare`) muestra:
- **Píldora de Régimen (`A` / `B` / `C` / `D`)** con `risk`, `r⊥`, `H_pay`, `k` y sufijo de `episode_id`; al hacer clic se despliega el panel completo con todas las métricas (`S_epist`, `S_aleat`, `d_M`, `T2`, `delta_g`, `rho_max`, `kappa_max`, `H_tok0`, `H_payload`).
- **Botones `✓ Bien` y `✗ Mal`** conectados directamente a `POST /v1/epistemic/feedback` (`verdict="ok"` / `"wrong"`).
