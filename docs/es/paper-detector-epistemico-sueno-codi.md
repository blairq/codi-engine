# Detección Epistémica en Trayectorias Latentes y Consolidación Modular por Sueño: Hacia un Aprendizaje Continuo Acotado en Arquitecturas CODI

**Autor:** Jorge Ortega (`ortegajorge@gmail.com`) — Proyecto `codi-engine`  
**Fecha:** Diciembre 2026 (Versión 6 — Edición Ampliada con Estrés Hard-OOD `N=1.093` a 3 Semillas, Conformal Mondrian Puro, *Virgin vs. Aligned*, *Semantic Entropy* y `toolpack_knowledge` en Hardware Real)  
**Tipo de documento:** Preprint Técnico / Especificación Matemática y Arquitectónica  
**Código de referencia:** Arquitectura modular implementada en el repositorio `codi-engine` (referenciada de forma genérica por subsistema)

---

## Resumen (*Abstract*)

Los modelos de lenguaje grandes (LLMs) desplegados en producción sufren tres limitaciones estructurales cuando se intenta dotarlos de aprendizaje continuo o auto-mejora: (i) **ceguera epistémica** —emiten alucinaciones con alta confianza sobre dominios fuera de distribución (*Out-of-Distribution*, OOD) porque las decisiones convencionales solo inspeccionan probabilidades superficiales de salida—; (ii) **olvido catastrófico (*catastrophic forgetting*)** al modificar pesos monolíticos; y (iii) **colapso de modelo (*model collapse*)** cuando se re-entrenan recursivamente sobre salidas propias sin verificación externa [8].

En este trabajo presentamos un marco matemático y arquitectónico que aprovecha la geometría dinámica de las **trayectorias de razonamiento latente continuo** $\gamma_K(x) = (z_0, z_1, \dots, z_K) \in (\mathbb{S}^{D-1})^{K+1}$ producidas por un modelo base congelado con pasos **CODI** (*Continuous Chain-of-Thought via Self-Distillation*) [2] bajo rotación ortogonal fija de Hadamard $Q_{\mathrm{res}} \in O(D)$ [14] y enrutamiento multiprototipo modular. Definimos el **Detector Epistémico**, cuyo núcleo geométrico latente unificado tiene complejidad $O((2r + CM)D)$ (`< 0.08 ms` CPU / `< 0.06 ms` CUDA en parada rápida `k=0`, y `< 0.16 ms` CPU / `< 0.12 ms` CUDA en trayectoria completa `k=0..K`, ejecutado *antes de decodificar la respuesta*, invariante al tokenizador y transferible entre los idiomas presentes en la calibración). El detector integra **seis invariantes**: desplazamiento directo por paso $\delta_t$, razón local de contracción protegida en punto fijo $\rho_t$, curvatura angular segura $\kappa_t$, residuo ortogonal esférico $r_\perp^{\mathrm{raw}}(z_t)$ y **distancia de Mahalanobis condicional a la clase sobre una base ortonormal unificada** $U_r^{\mathrm{joint}}$ [4, 5, 6, 20], alineación/margen prototípico normalizado $(s_{\max}, \Delta_g)$, y un detector en dos etapas anti-*Prose-Sink* (divergencia de *readout* $\mathrm{JS}(p_0 \| p_K)$ más entropía exacta de vocabulario completo sobre tokens novedosos de contenido $H_{\mathrm{payload}}^{(W)}$) para detectar desconocimiento factual incluso dentro de la clase abierta de prosa.

Demostramos cuatro resultados teóricos endurecidos mediante doble auditoría adversa: **(1)** invarianza ortogonal exacta de los seis invariantes bajo la convención exacta de rotación de `codi-engine` (con plegado de `RMSNorm` en $\tilde{W}_{\mathrm{lm}}$) y evaluación numéricamente libre del piso $O(\sqrt{\epsilon_{\mathrm{mach}}})$ de cancelación; **(2)** cota superior esférica ajustada ($\le L_p$, nunca vacua) sin asumir isotropía ($\mu_{\mathrm{ID}} \ne 0$ [11]), complementada por una demostración por mayorización de entropía y el cierre exacto de cavidades inter-cluster bajo *Neural Collapse* mediante $U_r^{\mathrm{joint}}$; **(3)** propiedad exactamente **$L_p$-Lipschitz** del puntaje normalizado *LogSumExp* $g_c(z)$ (y $\beta L_p$-Lipschitz de los logits `CODIRT03` con temperatura inversa $\beta = \tau/T$) acoplada a una cota de Cauchy no autónoma de horizonte finito y asintótico (incluyendo el margen con umbral $\tau_{\mathrm{prose}}$); y **(4)** **monotonía empírica acotada, aislamiento bit-exacto sobre la partición enrutada y preservación de soporte real** para una arquitectura de **Consolidación por Sueño en 3 Niveles con Compuerta Doble Secuencial Exacta y *Hot-Swap* Atómico** (*Dream–Consolidate–Swap*) sobre cartuchos modulares comprimidos con `ASVD` [16]. Finalmente, especificamos un contrato de telemetría calibrada con protocolo seguro de retroalimentación por episodio y **validamos experimentalmente el marco en hardware real (`Qwen3.5-4B`, 2× NVIDIA RTX 3090, CUDA nativo)** bajo aislamiento estricto de 0% fuga en dos escalas: sobre `247` consultas *hold-out* nunca vistas (`139` ID vs. `108` OOD), el Detector Epistémico supera a `MSP`, `Energy`, `ViM` y `NECO` (**$\mathrm{AUROC} = 0.9912$**, **`FPR@95TPR = 1.44%`**), reemplaza *zero-shot* a la rama supervisada `escalate` (**`65/65 = 100.0%`** en Régimen D, $d_M^{\mathrm{cls}}$ $\mathrm{AUROC} = 0.9999$, **`0.0%`** falsas alarmas en herramientas ID) y demuestra una ganancia de **`+12.2` pts** de $H_{\mathrm{payload}}^{(W)}$ exacto sobre el token 0 en *Prose Sink*; y en la **batería ampliada de estrés Hard-OOD a 3 semillas (`N = 1.093`, Sección 7.3)**, la calibración **Conformal Mondrian Pura** (puntuación global compartida $S_{\mathrm{epist}}^{\mathrm{dom}}$ + cuantiles conformes separados por ruta/clase) recorta la tasa de falsos positivos en prosa ID de **`19.05% → 1.59% ± 2.75%`** sin degradar el ranking global (`AUROC = 0.9591 ± 0.0027`, `ECE` post-Platt `0.0769`, `0.076 ms`/consulta), atrapa el **`100.0%`** de dos dominios OOD nunca vistos con **idéntico prefijo estructurado JSON `State: {...}`** (`AUROC = 0.9653`), supera a `Qwen3.5-4B` puramente virgen por **`+10.7` a `+12.3` pts** de `AUROC` (reduciendo `FPR@95TPR` `3.0×–3.7×`), supera a *Semantic Entropy* (`5` muestras a $T=0.7$, `AUROC = 0.391` en `1,027.5 ms`) alcanzando **`AUROC = 1.000`** en **`0.257 ms` (`4,004×` más rápido)**, y eleva el cartucho de conocimiento puro (`toolpack_knowledge` + ponderación factual) hasta **`91.85%` de recall de hechos (`86.05%` todos los hechos exactos, `41/43 = 95.3%` Régimen A en ON, `0%` fuga XML)**.

---

## 1. Introducción, Motivación y Glosario Autocontenido

### 1.1 El problema de los LLMs estáticos y la falacia de la auto-mejora monolítica

Los motores de inferencia estándar sirven un modelo de lenguaje como un bloque monolítico inmutable de miles de millones de parámetros. Cuando una aplicación real necesita incorporar nuevas herramientas (*function calling*), adaptarse al vocabulario concreto de sus usuarios o absorber un manual técnico propietario ausente del preentrenamiento, los enfoques habituales tropiezan con dos barreras estructurales:

1. **Inyección masiva en el prompt (*in-context tooling* y generación aumentada por recuperación, RAG):** insertar decenas o cientos de definiciones de herramientas y documentos en cada turno encarece el cómputo de entrada (*prefill*) en miles de tokens, introduce distracción posicional y nunca compila el conocimiento en pesos reutilizables.
2. **Re-entrenamiento monolítico continuo:** actualizar todos los pesos de un único checkpoint frente a datos nuevos produce olvido catastrófico sobre capacidades previas; y si el modelo se entrena recursivamente sobre sus propias generaciones sin un verificador externo estricto ni preservación del soporte real, converge al **colapso de modelo** demostrado por Shumailov et al. (*Nature*, 2024) [8], borrando las colas de la distribución real.

### 1.2 La oportunidad de las arquitecturas modulares con razonamiento latente continuo

El motor de inferencia local `codi-engine`[^1] desacopla explícitamente el conocimiento general del lenguaje de las capacidades especializadas mediante cuatro piezas arquitectónicas:

1. **Modelo base congelado cuantizado (`.bacodi`)**[^2]: un modelo híbrido `Qwen3.5-4B` (24 capas recurrentes *Gated DeltaNet* [23][^3] + 8 capas de atención completa, $L = 32$, dimensión oculta $D = 2560$) cuantizado a 4 bits por grupos de 32 elementos con cabecera de salida a 8 bits (`W4_g32 + lm8`) bajo una rotación ortogonal fija de Hadamard $Q_{\mathrm{res}} \in O(D)$ [14]. Tras una fase opcional y única de alineación latente previa al empaquetado (Sección 7.2), el archivo `.bacodi` queda permanentemente congelado: sus pesos **nunca se re-entrenan** al agregar, refinar o quitar dominios.
2. **Bucle de razonamiento latente continuo (CODI) [1, 2]:** antes de emitir tokens visibles, el modelo ejecuta $K$ iteraciones internas ($K = 4$ por defecto) realimentando su propio estado oculto continuo en lugar de generar cadenas explícitas `<think>...</think>`.
3. **Enrutador multiprototipo modular cuantizado a INT8 (`CODIRT03`)**[^4]: decide en `< 0.06 ms` sobre el espacio latente $z \in \mathbb{S}^{D-1}$ si la consulta corresponde a prosa libre (clase $0$, ejecutada con `0` adaptadores) o a uno o más cartuchos especializados (clases $1 \dots C-1$). Cada clase almacena $M_c$ prototipos independientes entrenados por *K-Means esférico* [27], por lo que agregar o desconectar una clase es una operación $O(1)$ sin re-entrenar las demás.
4. **Cartuchos modulares enchufables en caliente (`.toolpack`)**[^5]: adaptadores de bajo rango LoRA (*Low-Rank Adaptation*) [21] entrenados con tasas diferenciales LoRA+ [15] y cuantización exacta sobre los pesos del archivo `.bacodi` (QLoRA exacto [22][^6]), aplicados únicamente en la mitad superior de la red (`L16..L31`) más un adaptador residual ligero justo antes de la proyección al vocabulario (*Readout Residual Adapter*, rango $r_{\mathrm{LoRA}} = 32$, `320 KiB`)[^7], comprimidos con SVD exacto ponderado por activaciones (`ASVD`, reteniendo $\ge 98\%$ de la energía singular ponderada) [16] hasta `~14–15 MiB` por dominio. Soportan tanto **cartuchos de herramientas** (emisión estructurada XML `<tool_call>` restringida y acelerada por un Trie de gramática) como **cartuchos de conocimiento puro** (respuesta en prosa libre sin formato XML ni Trie de gramática)[^8].

En nuestras evaluaciones previas sobre un banco estratificado de `1.171` consultas reales (8 dominios especializados de herramientas más prosa general, con `0%` de fuga entre entrenamiento y prueba)[^9], observamos un fenómeno geométrico decisivo al implementar una **parada temprana adaptativa sobre el bucle CODI**: **el `93.6%` de las consultas ya cae en el cono de clase correcto desde el paso `k=0` (antes de ejecutar ninguna capa de razonamiento latente)**, reduciendo el costo medio de enrutamiento de `128` capas (`4 × 32`) a **`8.2` capas promedio (`15.6×` menos cómputo de enrutamiento y `100%` de ahorro de pasos CODI en consultas de prosa)** manteniendo exactamente la misma precisión (`94.53%`, $\Delta = 0.00\%$). Solo el `6.4%` ambiguo o difícil necesita recorrer los pasos latentes profundos $k = 1 \dots 4$.

Esa constatación origina las dos preguntas centrales de este documento:

> **Pregunta 1 (Detección Epistémica):** *¿Puede la geometría de la trayectoria completa $\gamma_K(x) = (z_0, \dots, z_K)$ sobre $\mathbb{S}^{D-1}$, complementada por una señal exacta de lectura de logits, distinguir entre reflejo conocido, duda resuelta, ambigüedad aleatórica y desconocimiento epistémico (incluyendo desconocimiento factual dentro de prosa)?*
>
> **Pregunta 2 (Sueño Modular y Auto-Mejora Acotada):** *¿Cómo transformar esa señal metacognitiva y la retroalimentación verificada en un ciclo offline de refinación ("sueño") con verificador externo, compuerta estadística doble secuencial y reemplazo atómico en caliente (*Hot-Swap*) que mejore las capas con el uso sin sufrir olvido catastrófico ni colapso de modelo?*

### 1.3 Glosario de Términos y Notación Matemática

Para garantizar lectura 100% autocontenida y libre de colisiones de símbolos, la **Tabla 1** resume toda la notación utilizada en el trabajo. Salvo indicación expresa, $\log$ denota logaritmo natural ($\ln$, medido en *nats*) y la memoria usa unidades binarias IEC (`KiB` = $1024$ B, `MiB` = $1024^2$ B).

| Símbolo / Término | Definición exacta |
|---|---|
| $D$, $L$, $K$ | Dimensión oculta ($D=2560$), número de capas ($L=32$) y profundidad de pasos latentes CODI ($K=4$). |
| $\mathbb{S}^{D-1}$ | Hiperesfera unitaria en $\mathbb{R}^D$: $\{z \in \mathbb{R}^D : \|z\|_2 = 1\}$. |
| $\gamma_K(x) = (z_0, \dots, z_K)$ | Trayectoria discreta de $K+1$ estados latentes unitarios generados por el bucle CODI sobre la entrada $x$. |
| $Q_{\mathrm{res}}, Q_{\mathrm{col}} \in O(D)$ | Matriz ortogonal de rotación Hadamard fija almacenada en `.bacodi` ($Q_{\mathrm{res}}^\top Q_{\mathrm{res}} = I_D$) [14]; en notación de vectores columna, $Q_{\mathrm{col}} := Q_{\mathrm{res}}^\top$ equivale a la aplicación por fila $h Q_{\mathrm{res}}$ del motor. |
| $Z_{\mathrm{ID}} \in \mathbb{R}^{N \times D}$ | Matriz de $N$ vectores latentes calibrados sobre dominios conocidos (*In-Distribution*, ID), extraídos del `.bacodi` nativo cuantizado. |
| $U_r^{\mathrm{joint}} \in \mathbb{R}^{D \times r}$ | Base ortonormal FP32 **unificada** que abarca los centroides de clase $\{\mu_c\}$ y los principales modos del segundo momento $M_2$, rotada internamente ($U_r^{\mathrm{joint}} = U_r^{\mathrm{raw}} V$) para diagonalizar la covarianza intra-clase proyectada $\tilde{\Sigma}_W$. |
| $D_{\mathrm{eff}}$ | Dimensión efectiva (razón de participación [38], análogo Rényi-2 del rango efectivo [24]): $(\mathrm{tr}(G))^2 / \mathrm{tr}(G^2)$. |
| $r_\perp^{\mathrm{raw}}(z)$, $d_M^{\mathrm{cls}}(z)$ | Residuo ortogonal esférico fuera de $\mathrm{span}(U_r^{\mathrm{joint}})$ y distancia de Mahalanobis condicional a la clase [20] dentro de $\mathrm{span}(U_r^{\mathrm{joint}})$ con regularización $\lambda_0 > 0$. |
| $\delta_t, \rho_t, \hat{\rho}_K, \kappa_t, \kappa_{\max}$ | Desplazamiento $\|z_{t+1}-z_t\|_2$, razón local protegida $\rho_t$, máximo histórico $\hat{\rho}_K$, curvatura angular segura en punto fijo $\kappa_t \in [0, 2]$ y su máximo $\kappa_{\max}$. |
| $\hat{p}_{c,m}, L_p$ | $m$-ésimo prototipo de la clase $c$ (cuantizado a INT8 en `CODIRT03`) y cota de norma máxima $L_p = \max_{c,m}\|\hat{p}_{c,m}\|_2$ ($L_p = 1$ en FP32; $L_p \approx 1.0005$ en INT8). |
| $g_c(z), \tilde{\ell}_c(z), \beta, s_{\max}, \Delta_g$ | Puntaje normalizado *LogSumExp* $g_c(z)$ (escala coseno), logit real del enrutador $\tilde{\ell}_c(z) = \beta g_c(z)$ con temperatura inversa $\beta = \tau/T$, máxima similitud coseno $s_{\max}$ y margen normalizado $\Delta_g = g_{(1)} - g_{(2)}$. |
| $\phi(u)$, $w^{\mathrm{dom}}, w^{\mathrm{prose}}, w^{\mathrm{aleat}}$ | Sigmoide logística $\phi(u) = (1 + e^{-u})^{-1}$ y vectores de pesos calibrados de los tres puntajes de régimen. |
| $\mathrm{JS}(p_0 \| p_K), H_{\mathrm{payload}}^{(W)}$ | Divergencia de Jensen–Shannon sobre el soporte unión `Top64` entre $z_0$ y $z_K$, y entropía exacta de vocabulario completo máxima sobre tokens novedosos de contenido en la ventana de $W$ tokens. |
| ABTT, CDNV, ASVD | *All-but-the-Top* [12], *Class-Distance Normalized Variance* [17] y *Activation-aware SVD* [16] (`ASVD >= 0.98` retiene $\ge 98\%$ de energía singular ponderada; rango LoRA denotado $r_{\mathrm{LoRA}}$). |
| $N_{\mathrm{cyc}}, \alpha_{\mathrm{FWER}}$ | Número total de ciclos de sueño y presupuesto global de tasa de error familiar (*Family-Wise Error Rate*) para la compuerta secuencial. |
| SFT, KL, ECE | Ajuste supervisado (*Supervised Fine-Tuning*), divergencia de Kullback–Leibler y Error de Calibración Esperado (*Expected Calibration Error*) [25]. |
| *Prose Sink*, *Hot-Swap* | Absorción de preguntas factuales desconocidas por la clase abierta `prose` ($c=0$), y reemplazo atómico en memoria de un `.toolpack` o enrutador sin reiniciar el servidor. |

---

## 2. Preliminares: Dinámica Latente CODI sobre la Hiperesfera Rotada

### 2.1 Operador latente no autónomo del modelo base congelado

Sea $\mathcal{X}$ el conjunto de entradas de usuario. Tras procesar la secuencia de entrada (*prefill*) a través de las $L$ capas del modelo base congelado, obtenemos el vector residual previo a la normalización final $h^{(0)} \in \mathbb{R}^D \setminus \{0\}$ y su proyección exacta sobre la hiperesfera unitaria:

$$z_0 = \Pi_{\mathbb{S}}\bigl(h^{(0)}\bigr) = \frac{h^{(0)}}{\|h^{(0)}\|_2} \in \mathbb{S}^{D-1}$$

*(En implementación numérica se utiliza $\max(\|h^{(0)}\|_2, \varepsilon)$ con $\varepsilon = 10^{-8}$, coincidiendo exactamente con $\|h^{(0)}\|_2$ en todo estado no degenerado.)*

En cada paso latente $t \in \{0, 1, \dots, K-1\}$, la representación normalizada se reinyecta como *embedding* continuo al mismo *backbone* congelado, condicionada en el estado acumulado de atención y recurrencia (caché KV de las 8 capas de atención completa + estado matricial recurrente $S_t$ de las 24 capas *Gated DeltaNet* [23]), denotado conjuntamente como $\mathcal{C}_t(x)$:

$$h^{(t+1)} = F_{\mathrm{base}}\bigl(\mathrm{RMSNorm}(h^{(t)});\, \mathcal{C}_t(x)\bigr), \qquad z_{t+1} = \Pi_{\mathbb{S}}\bigl(h^{(t+1)}\bigr) \in \mathbb{S}^{D-1}$$

**Observación estructural crítica (no autonomía):** debido a que en cada paso $t$ el pensamiento latente $z_t$ se añade a la caché KV y actualiza el estado recurrente $\mathcal{C}_t(x) \mapsto \mathcal{C}_{t+1}(x)$, el operador de transición $\mathcal{T}_{x,t}: \mathbb{S}^{D-1} \to \mathbb{S}^{D-1}$ tal que $z_{t+1} = \mathcal{T}_{x,t}(z_t)$ **depende explícitamente del índice de paso $t$**. La trayectoria de profundidad $K$ resulta de una composición **no autónoma**:

$$\gamma_K(x) = \bigl(z_0,\, z_1,\, \dots,\, z_K\bigr), \qquad z_{t+1} = \mathcal{T}_{x,t}(z_t)$$

Dado que el teorema del punto fijo de Banach exige un operador autónomo fijo $\mathcal{T}$, formulamos la parada temprana como una **parada temprana adaptativa inspirada en contracción de Cauchy** y derivamos en el Teorema 3 una cota no autónoma explícita de horizonte finito y asintótico.

### 2.2 Rotación Ortogonal Hadamard $Q_{\mathrm{res}}$, Plegado de `RMSNorm` y Deriva de Cuantización `W4`

Para suprimir valores atípicos (*outliers*) de activación y habilitar cuantización precisa a 4 bits sin degradación [14], `codi-engine` aplica una transformación ortogonal determinista de Hadamard con signos aleatorios $Q_{\mathrm{res}} = \mathrm{diag}(s)(H_{20} \otimes H_{128}) \in O(D)$ (que no es simétrica porque $H_{20}^\top \ne H_{20}$ y $\mathrm{diag}(s)$ no conmuta con $H$). En el motor, $Q_{\mathrm{res}}$ actúa por la derecha sobre vectores fila ($h_{\mathrm{row}} \mapsto h_{\mathrm{row}} Q_{\mathrm{res}}$); expresado equivalentemente en notación de vectores columna mediante $Q_{\mathrm{col}} := Q_{\mathrm{res}}^\top \in O(D)$, y plegando los pesos diagonales $\gamma_{\mathrm{final}}$ de la `RMSNorm` final en la cabecera de salida rotada (esquema QuaRot [14]):

$$\tilde{h}^{(t)} = Q_{\mathrm{col}}\, h^{(t)}, \qquad \tilde{z}_t^{\text{exact}} = Q_{\mathrm{col}}\, z_t \in \mathbb{S}^{D-1}, \qquad \tilde{W}_{\mathrm{lm}} = W_{\mathrm{lm}}\,\mathrm{diag}(\gamma_{\mathrm{final}})\,Q_{\mathrm{col}}^\top$$

Dado que $\mathrm{RMS}(\tilde{h}^{(t)}) = \sqrt{\|Q_{\mathrm{col}} h^{(t)}\|_2^2 / D + \epsilon_{\mathrm{rms}}} = \mathrm{RMS}(h^{(t)})$ (con $\epsilon_{\mathrm{rms}} = 10^{-6}$), la proyección de logits resulta algebraicamente idéntica: $\tilde{W}_{\mathrm{lm}} (\tilde{h}^{(t)} / \mathrm{RMS}(\tilde{h}^{(t)})) = W_{\mathrm{lm}} \mathrm{RMSNorm}(h^{(t)})$.

En ejecución real sobre pesos cuantizados a 4 bits (`W4_g32`), la activación observada en el motor nativo difiere de la referencia BF16 sin cuantizar por una perturbación de cuantización $\eta_q(t)$:

$$\tilde{z}_t^{\text{W4}} = \Pi_{\mathbb{S}}\bigl(Q_{\mathrm{col}}\, z_t^{\text{BF16}} + \eta_q(t)\bigr)$$

En las pruebas de paridad de `codi-engine`, el emulador PyTorch desempaquetado con los **pesos W4 exactos** del `.bacodi` reproduce las activaciones nativas CUDA W4 con $\cos = 0.999708$ (`12.4×` menor deriva respecto del motor nativo que la referencia BF16 sin cuantizar). Esta deriva significativamente mayor entre BF16 y W4 proyecta sobre el complemento ortogonal de dimensión $D - r \approx 2496$; por consiguiente, **todas las estadísticas geométricas del Detector Epistémico ($U_r^{\mathrm{joint}}, \{\tilde{\mu}_c\}, \tilde{\Lambda}_r, \{\hat{p}_{c,m}\}$) deben calibrarse directamente sobre las activaciones nativas del archivo `.bacodi` cuantizado** (y nunca sobre BF16 sin cuantizar) para absorber el desplazamiento de cuantización en la línea base.

### 2.3 Enrutamiento Multiprototipo (`CODIRT03`), Base Unificada $U_r^{\mathrm{joint}}$ y Subespacio Efectivo

Sea $\mathcal{C} = \{0, 1, \dots, C-1\}$ el conjunto de clases registradas ($0$ = prosa general; $1 \dots C-1$ = cartuchos `.toolpack`). Cada clase $c$ posee $M_c$ prototipos cuantizados a INT8 $\{\hat{p}_{c,m}\}_{m=1}^{M_c}$ (obtenidos por K-Means esférico [27] sobre los latentes de la clase $c$, con cota de norma $L_p = \max_{c,m}\|\hat{p}_{c,m}\|_2$: exactamente $L_p = 1$ en FP32 y $L_p \approx 1.0005$ empíricamente tras cuantización por fila INT8), sesgos por prototipo $b_{c,m}^{\mathrm{proto}}$, sesgo por clase $b_c$, nitidez $\tau > 0$ ($\tau = 20.0$ por defecto) y temperatura de calibración $T > 0$ ($T = 1.0$ por defecto).

Para mantener paridad exacta tanto con la escala geométrica del coseno como con la implementación binaria de `CODIRT03`, distinguimos el **puntaje normalizado en escala coseno** $g_c(z)$ del **logit real del enrutador** $\tilde{\ell}_c(z) = \beta\, g_c(z)$ con temperatura inversa $\beta = \tau / T$:

$$g_c(z) = \frac{1}{\tau}\log\!\left(\sum_{m=1}^{M_c} \exp\!\bigl(\tau \langle z, \hat{p}_{c,m} \rangle + b_{c,m}^{\mathrm{proto}}\bigr)\right) + \frac{b_c}{\tau}$$

$$\tilde{\ell}_c(z) = \beta\, g_c(z) = \frac{1}{T}\!\left(\log\!\left(\sum_{m=1}^{M_c} \exp\!\bigl(\tau \langle z, \hat{p}_{c,m} \rangle + b_{c,m}^{\mathrm{proto}}\bigr)\right) + b_c\right), \qquad P(c \mid z) = \frac{\exp(\tilde{\ell}_c(z))}{\sum_{j=0}^{C-1} \exp(\tilde{\ell}_j(z))}$$

*(Nota sobre $M_c$ desiguales: si las clases poseen distinto número de prototipos $M_c$, sumar $-\log M_c$ en $b_c$ compensa exactamente el término $\frac{\log M_c}{\tau}$. Asimismo, el factor $\beta = \tau/T \approx 20$ es indispensable en el softmax: sin él, con $C=12$ clases, un emparejamiento perfecto $g_{c^*}=1$ contra 11 rivales ortogonales $g_j=0$ solo alcanzaría $e^1/(e^1+11e^0)=0.198 < 0.50$, mientras que con $\beta=20$ alcanza $e^{20}/(e^{20}+11) > 0.99999$.)*

**Invariante de desconexión en caliente (*Global Softmax Hot-Unplug*):** cuando un cartucho $c'$ está desconectado (OFF), su logit $\tilde{\ell}_{c'}(z)$ **se conserva en el denominador del softmax global** y la activación exige simultáneamente que la mejor clase *cargada* $c^*$ supere a prosa y al umbral absoluto ($P(c^* \mid z) \ge \tau_{\text{prose}}$ y $P(c^* \mid z) > P(0 \mid z)$)[^10], impidiendo que apagar una capa infle artificialmente las probabilidades de clases hermanas.

**Por qué una base unificada $U_r^{\mathrm{joint}}$ supera a dos bases separadas (cierre de cavidades bajo *Neural Collapse*):**
Las representaciones de Transformers presentan fuerte **anisotropía** [11] ($\|\mu_{\mathrm{ID}}\|_2 \in [0.5, 0.85]$), pero además, bajo separación inter-clase (*Neural Collapse* [17]), la covarianza intra-clase $\Sigma_W = \frac{1}{N}\sum_{c=0}^{C-1}\sum_{z \in Z_c}(z-\mu_c)(z-\mu_c)^\top$ tiende a anularse **precisamente a lo largo de las direcciones entre centroides $\mathrm{span}\{\mu_c\}$**. Si se tomara una base separada con los $r$ mayores autovectores de $\Sigma_W$, se descartaría justo el subespacio entre clases donde viven las cavidades OOD (dando $d_M = 0$ en el punto medio entre clusters!).

Resolvemos ambos problemas con **una única base ortonormal FP32 unificada $U_r^{\mathrm{joint}} \in \mathbb{R}^{D \times r}$** ($r \ge C$, p. ej. $r = 64$):
1. Construimos una base ortonormal inicial $U_r^{\mathrm{raw}} \in \mathbb{R}^{D \times r}$ tomando primero una base ortonormal QR de los $C$ centroides de clase $\{\mu_c\}_{c=0}^{C-1}$ (garantizando error de proyección de centroides $\epsilon_\mu = 0$) y completando las $r - C$ columnas restantes con los principales autovectores del segundo momento sin centrar $M_2 = \frac{1}{N} Z_{\mathrm{ID}}^\top Z_{\mathrm{ID}}$ proyectados en su complemento ortogonal.
2. Diagonalizamos la covarianza intra-clase **proyectada dentro de $\mathrm{span}(U_r^{\mathrm{raw}})$**:
   $$\tilde{\Sigma}_W = \bigl(U_r^{\mathrm{raw}}\bigr)^\top \Sigma_W U_r^{\mathrm{raw}} = V \tilde{\Lambda}_r V^\top \in \mathbb{R}^{r \times r}, \qquad U_r^{\mathrm{joint}} := U_r^{\mathrm{raw}}\, V \in \mathbb{R}^{D \times r}$$
   con autovalores $\tilde{\lambda}_1 \ge \dots \ge \tilde{\lambda}_r \ge 0$ y centroides proyectados $\tilde{\mu}_c = (U_r^{\mathrm{joint}})^\top \mu_c \in \mathbb{R}^r$.

Nótese la doble ventaja de $U_r^{\mathrm{joint}}$: **(i)** como $V \in O(r)$, $\mathrm{span}(U_r^{\mathrm{joint}}) = \mathrm{span}(U_r^{\mathrm{raw}})$, pero las direcciones entre centroides donde la varianza intra-clase es mínima reciben automáticamente la **máxima precisión** $(\tilde{\lambda}_i + \lambda_0)^{-1} \approx 1/\lambda_0$ (cerrando por completo las cavidades inter-cluster); y **(ii)** una única multiplicación $c_z = (U_r^{\mathrm{joint}})^\top z$ entrega simultáneamente $r_\perp^{\mathrm{raw}}(z)$ y $d_M^{\mathrm{cls}}(z)$, recortando casi a la mitad memoria y FLOPs. *(Cuando se utiliza parada temprana dual `k=0 / k=4`, se calibra un par $(U_{r,0}^{\mathrm{joint}}, \tilde{\mu}_{c,0}, \tilde{\Lambda}_{r,0})$ sobre $z_0$ y otro sobre $z_K$ para reflejar el desplazamiento de variedad entre $k=0$ y $k=K$.)*

La **dimensión efectiva** (razón de participación [38], análogo Rényi-2 del rango efectivo de Roy y Vetterli [24]) de la covarianza global centrada $G = \frac{1}{N} X_c^\top X_c \in \mathbb{R}^{D\times D}$ coincide espectralmente con la de la **matriz de Gram** $K_{\mathrm{Gram}} = \frac{1}{N} X_c X_c^\top \in \mathbb{R}^{N\times N}$, evaluable exactamente en $O(\min(N^2 D,\, N D^2))$ (`0.165 s` para $N \sim 10^3$):

$$D_{\mathrm{eff}} = \frac{(\mathrm{tr}(G))^2}{\mathrm{tr}(G^2)} = \frac{(\mathrm{tr}(K_{\mathrm{Gram}}))^2}{\mathrm{tr}(K_{\mathrm{Gram}}^2)} = \frac{\left(\sum_{i=1}^{D} \lambda_i(G)\right)^2}{\sum_{i=1}^{D} \lambda_i(G)^2}$$

En `Qwen3.5-4B` ($D=2560$), medimos empíricamente en el módulo CDNV [17][^11] que $D_{\mathrm{eff}} \approx 33.7 \ll 2560$, confirmando que $r = 64 \approx 2 D_{\mathrm{eff}}$ captura $>95\%$ de la energía in-distribution y deja un complemento ortogonal de dimensión $D - r = 2496$ altamente sensible a dominios OOD.

---

## 3. El Detector Epistémico: Formulación Matemática y Teoremas

### 3.1 Los Seis Invariantes del Detector Epistémico

Dada una trayectoria $\gamma_K(x) = (z_0, \dots, z_K)$, las estadísticas FP32 calibradas sobre el `.bacodi` nativo ($U_r^{\mathrm{joint}}, \{\tilde{\mu}_c\}, \tilde{\Lambda}_r, \{\hat{p}_{c,m}\}$), y la cabecera de salida plegada $\tilde{W}_{\mathrm{lm}}$, definimos **seis magnitudes** (cinco latentes y una señal de *readout* en dos etapas):

1. **Desplazamiento directo por paso (sin cancelación por diferencia de cuadrados):**

$$\delta_t(x) = \bigl\|z_{t+1} - z_t\bigr\|_2 \in [0, 2] \qquad (t = 0, \dots, K-1)$$

2. **Razón Local de Contracción Protegida en Punto Fijo y Máximo Histórico:**

Para impedir que una trayectoria que ya aterrizó en su atractor ($\delta_t, \delta_{t-1} < \delta_{\mathrm{floor}}$) explote $\rho_t > 1$ por ruido de cuantización `W4`, aplicamos el mismo piso $\delta_{\mathrm{floor}} = 10^{-3}$ que en la curvatura:

$$\rho_t(x) = \begin{cases} \dfrac{\delta_t(x)}{\delta_{t-1}(x)} & \text{si } \max\bigl(\delta_t(x),\, \delta_{t-1}(x)\bigr) \ge \delta_{\mathrm{floor}} \;\text{ y }\; \delta_{t-1}(x) > 0, \\[8pt] 0 & \text{si } \max\bigl(\delta_t(x),\, \delta_{t-1}(x)\bigr) < \delta_{\mathrm{floor}}, \end{cases} \qquad \hat{\rho}_K(x) = \max_{1 \le t \le K-1} \rho_t(x)$$

3. **Curvatura Angular Segura en Punto Fijo (Indicador de Oscilación entre Conos):**

$$\kappa_t(x) = \begin{cases} 1 - \dfrac{\langle z_{t+1} - z_t,\; z_t - z_{t-1} \rangle}{\delta_t(x)\,\delta_{t-1}(x)} & \text{si } \min\bigl(\delta_t(x),\, \delta_{t-1}(x)\bigr) \ge \delta_{\mathrm{floor}}, \\[8pt] 0 & \text{si } \min\bigl(\delta_t(x),\, \delta_{t-1}(x)\bigr) < \delta_{\mathrm{floor}}, \end{cases} \qquad \kappa_{\max}(x) = \max_{1 \le t \le K-1} \kappa_t(x) \in [0, 2]$$

Un avance monótono o ya convergido cumple $\kappa_{\max} \approx 0$; un rebote oscilatorio entre dos conos produce $\kappa_{\max} \to 2$.

4. **Residuo Ortogonal Esférico y Mahalanobis Condicional a la Clase sobre $U_r^{\mathrm{joint}}$:**

Una sola proyección FP32 $c_z(z_t) = (U_r^{\mathrm{joint}})^\top z_t \in \mathbb{R}^r$ entrega simultáneamente ambas distancias sin materializar matrices $D \times D$ y sin restar cuadrados casi iguales:

$$v_\perp^{\mathrm{raw}}(z_t) = z_t - U_r^{\mathrm{joint}}\, c_z(z_t) \in \mathbb{R}^D, \qquad r_\perp^{\mathrm{raw}}(z_t) = \bigl\|v_\perp^{\mathrm{raw}}(z_t)\bigr\|_2 \in [0, 1]$$

$$d_M^{\mathrm{cls}}(z_t) = \min_{c \in \mathcal{C}} \sqrt{\sum_{i=1}^{r} \frac{\bigl(c_{z,i}(z_t) - \tilde{\mu}_{c,i}\bigr)^2}{\tilde{\lambda}_i + \lambda_0}}$$

con regularización diagonal $\lambda_0 > 0$ (p. ej. $\lambda_0 = \max(10^{-4},\, 10^{-2}\bar{\tilde{\lambda}})$). *(Para clases multimodales con sub-clusters muy separados, la misma proyección $c_z$ admite evaluación por prototipo $\min_{c,m} d_{M,c,m}(z_t)$ con costo marginal $O(CMr)$.)*

5. **Alineación Prototípica Máxima, Margen Normalizado y Entropía de Clase:**

Sean $s_c(z_t) = \max_{1 \le m \le M_c} \langle z_t, \hat{p}_{c,m} \rangle$, $s_{\max}(z_t) = \max_{c \in \mathcal{C}} s_c(z_t)$, y $g_{(1)}(z_t) \ge g_{(2)}(z_t)$ los dos mayores puntajes normalizados:

$$\Delta_g(z_t) = g_{(1)}(z_t) - g_{(2)}(z_t) = \frac{\tilde{\ell}_{(1)}(z_t) - \tilde{\ell}_{(2)}(z_t)}{\beta}, \qquad H_{\mathrm{cls}}(z_t) = -\sum_{c=0}^{C-1} P(c \mid z_t) \log P(c \mid z_t)$$

6. **Señal Anti-*Prose-Sink* en Dos Etapas (Entropía Exacta de Vocabulario Completo + $\mathrm{JS}$ sobre Unión `Top64`):**

Cuando una consulta termina enrutada a prosa —sea porque gana la clase `prose` ($c^* = 0$) o por caída bajo umbral absoluto ($P(c^* \mid z) < \tau_{\text{prose}}$), evento denotado $\text{routed\_to\_prose}(x)$—, el enrutador no distingue por sí solo hechos bien preentrenados de hechos propietarios desconocidos. Dos trampas reales deben evitarse: **(i)** en modelos instruidos, tanto el token $j=0$ (*"La"*, *"El"*) como el eco inicial de la pregunta (*"La tolerancia de torque de la brida M6..."*) tienen entropía muy baja aun antes de alucinar un número; y **(ii)** truncar la entropía de Shannon a `Top64` produce **colapso severo de cola** (una distribución con $50\%$ en el token 1 y $50\%$ repartido en $10{,}000$ tokens tiene $H = 5.30$ nats reales, pero renormalizada en `Top64` colapsa a `0.064` nats).

Por ello definimos dos señales exactas[^12]:
- **Etapa 6a — Divergencia de *Readout* entre $z_0$ y $z_K$ (solo si $k_{\mathrm{used}} > 0$):** sobre la unión $\mathcal{U}_{64} = \mathrm{Top64}(p_0) \cup \mathrm{Top64}(p_K)$ más un cubo de cola $p_t(\mathrm{tail}) = 1 - \sum_{v \in \mathcal{U}_{64}} p_t(v)$ con $\bar{p} = \frac{1}{2}(p_0 + p_K)$:
  $$J_{\mathrm{readout}}(x) = \mathrm{JS}_{\mathcal{U}_{64}}(p_0 \,\|\, p_K) = \frac{1}{2}\mathrm{KL}(p_0 \| \bar{p}) + \frac{1}{2}\mathrm{KL}(p_K \| \bar{p}) \in [0, \ln 2]$$
- **Etapa 6b — Entropía Exacta de Vocabulario Completo sobre Tokens Novedosos de Contenido (indexación unificada desde $j=0$, `0` GEMV extra):** en cada paso de decodificación $j \in \{0, \dots, \min(W, L_{\mathrm{gen}}) - 1\}$ donde la proyección $\tilde{W}_{\mathrm{lm}}$ ya produjo los logits completos $\ell^{(j)} \in \mathbb{R}^{V_{\mathrm{act}}}$, calculamos la **entropía exacta de Shannon sobre todo el vocabulario activo** (fusionable en la misma pasada de `argmax` en `< 5 µs`, sin colapso de cola):
  $$H_{\mathrm{exact}}(p_j) = \log Z_j + m_j - \frac{S_j}{Z_j}, \qquad m_j = \max_v \ell_v^{(j)}, \quad Z_j = \sum_{v=1}^{V_{\mathrm{act}}} e^{\ell_v^{(j)} - m_j}, \quad S_j = \sum_{v=1}^{V_{\mathrm{act}}} \ell_v^{(j)} e^{\ell_v^{(j)} - m_j}$$
  Sea $\mathcal{I}_{\mathrm{nov}} = \{0 \le j < \min(W, L_{\mathrm{gen}}) : y_j \notin \mathcal{S}_{\mathrm{stop}} \cup \mathcal{S}_{\mathrm{prompt}}(x)\}$ el conjunto de índices dentro de la ventana de prefijo que excluye etiquetas de control, *stopwords* sintácticas y tokens copiados directamente del *prompt* (evitando la evasión por eco inicial). Definimos con respaldo no vacío garantizado:
  $$H_{\mathrm{payload}}^{(W)}(x) = \begin{cases} \max_{j \in \mathcal{I}_{\mathrm{nov}}} H_{\mathrm{exact}}(p_j) & \text{si } \mathcal{I}_{\mathrm{nov}} \ne \emptyset, \\[6pt] \max_{0 \le j < \min(W, L_{\mathrm{gen}})} H_{\mathrm{exact}}(p_j) & \text{si } \mathcal{I}_{\mathrm{nov}} = \emptyset. \end{cases}$$
  **Compromiso explícito de despliegue (búfer vs. *streaming*):** en modo **búfer de prefijo** (retener los primeros $W$ tokens —o hasta completar los primeros $W_{\mathrm{nov}} \approx 8$ tokens novedosos— antes de mostrarlos), se garantiza **`0` alucinación visible** al lector a cambio de sumar $+W \cdot t_{\mathrm{tok}}$ al TTFT (`~80 ms` a `200 tok/s`); en modo ***streaming* inmediato con aborto**, el TTFT se mantiene sin incremento pero el sistema emite una advertencia/reemplazo apenas $H_{\mathrm{payload}}^{(W)}$ supera $\tau_H$.

---

### 3.2 Teoremas Fundamentales y Demostraciones Rigurosas

#### Teorema 1 (Invarianza Ortogonal Exacta y Estabilidad Libre de Cancelación bajo $Q_{\mathrm{col}}$)
*Sean $Q_{\mathrm{col}} = Q_{\mathrm{res}}^\top \in O(D)$, $\tilde{h}^{(t)} = Q_{\mathrm{col}} h^{(t)}$, $\tilde{z}_t = Q_{\mathrm{col}} z_t$, $\tilde{U}_r^{\mathrm{joint}} = Q_{\mathrm{col}} U_r^{\mathrm{joint}}$, $\tilde{\mu}_c^{\mathrm{rot}} = Q_{\mathrm{col}} \mu_c$, $\tilde{p}_{c,m} = Q_{\mathrm{col}} \hat{p}_{c,m}$ y $\tilde{W}_{\mathrm{lm}} = W_{\mathrm{lm}}\,\mathrm{diag}(\gamma_{\mathrm{final}})\,Q_{\mathrm{col}}^\top$, suponiendo la equivalencia algebraica de toda la red rotada QuaRot [14] bajo decodificación determinista.*
1. *En aritmética exacta, **los seis invariantes** $(\delta_t, \rho_t, \kappa_t, r_\perp^{\mathrm{raw}}, d_M^{\mathrm{cls}}, s_{\max}, \Delta_g, H_{\mathrm{cls}}, J_{\mathrm{readout}}, H_{\mathrm{payload}}^{(W)})$ y la dimensión efectiva $D_{\mathrm{eff}}$ son **exactamente idénticos** en el espacio rotado del archivo `.bacodi` y en el espacio original sin rotar.*
2. *Al almacenar $U_r^{\mathrm{joint}}$ en `FP32` y evaluar directamente $r_\perp^{\mathrm{raw}}(\tilde{z}_t) = \|\tilde{z}_t - \tilde{U}_r^{\mathrm{joint}}((\tilde{U}_r^{\mathrm{joint}})^\top \tilde{z}_t)\|_2$ y $\delta_t = \|\tilde{z}_{t+1}-\tilde{z}_t\|_2$, ambas normas garantizan no-negatividad exacta ($\ge 0$) y error **absoluto** $O(\epsilon_{\mathrm{mach}})$ (error relativo $O(\epsilon_{\mathrm{mach}}/r_\perp^{\mathrm{raw}})$ y $O(\epsilon_{\mathrm{mach}}/\delta_t)$), eliminando el piso catastrófico $O(\sqrt{\epsilon_{\mathrm{mach}}})$ de las fórmulas por diferencias de cuadrados.*

**Demostración.**  
Para todo $a, b \in \mathbb{R}^D$, $Q_{\mathrm{col}}^\top Q_{\mathrm{col}} = I_D$ preserva productos internos y normas euclídeas, conservando inmediatamente $\delta_t, \rho_t, \kappa_t, s_{\max}, g_c, \tilde{\ell}_c, \Delta_g$ y $H_{\mathrm{cls}}$. En el subespacio unificado, $(\tilde{U}_r^{\mathrm{joint}})^\top \tilde{z}_t = (U_r^{\mathrm{joint}})^\top z_t = c_z(z_t)$ y $(\tilde{U}_r^{\mathrm{joint}})^\top \tilde{\mu}_c^{\mathrm{rot}} = \tilde{\mu}_c$; además, los autovalores de $\tilde{\Sigma}_W$ y $G$ son invariantes bajo semejanza ortogonal, preservando $r_\perp^{\mathrm{raw}}(z_t)$, $d_M^{\mathrm{cls}}(z_t)$ y $D_{\mathrm{eff}}$. Para los invariantes de lectura, $\mathrm{RMS}(\tilde{h}) = \sqrt{\|Q_{\mathrm{col}} h\|_2^2/D + \epsilon_{\mathrm{rms}}} = \mathrm{RMS}(h)$ y $\tilde{W}_{\mathrm{lm}}(\tilde{h}/\mathrm{RMS}(\tilde{h})) = W_{\mathrm{lm}}\,\mathrm{diag}(\gamma_{\mathrm{final}})Q_{\mathrm{col}}^\top Q_{\mathrm{col}}(h/\mathrm{RMS}(h)) = W_{\mathrm{lm}}\mathrm{RMSNorm}(h)$; bajo equivalencia QuaRot de las capas y decodificación determinista, la secuencia de estados decodificados cumple $\tilde{h}_{\mathrm{dec}}^{(j)} = Q_{\mathrm{col}} h_{\mathrm{dec}}^{(j)}$ para todo $j$, preservando exactamente $p_0, p_K, p_j$, $J_{\mathrm{readout}}$ y $H_{\mathrm{payload}}^{(W)}$. Para (2), en `FP32` ($\epsilon_{\mathrm{mach}} \approx 1.19\times 10^{-7}$), evaluar $\sqrt{1 - \|c_z\|_2^2}$ o $\sqrt{2(1-\langle z_{t+1}, z_t\rangle)}$ sufre un piso de error absoluto $O(\sqrt{\epsilon_{\mathrm{mach}}}) \sim 3.4\times 10^{-4}$ y radicandos negativos espurios; la norma directa del vector diferencia con $U_r^{\mathrm{joint}}$ ortonormal en `FP32` ($\|U^\top U - I_r\|_2 \sim 10^{-7}$) reduce el piso absoluto en tres órdenes de magnitud hasta $O(\epsilon_{\mathrm{mach}}) \sim 3\times 10^{-7}$. $\blacksquare$

---

#### Teorema 2 (Cota Superior Esférica Ajustada sin Asumir Isotropía)
*Sea $z \in \mathbb{S}^{D-1}$ ($\|z\|_2 = 1$, sin requerir $\mu_{\mathrm{ID}} = 0$) y sea $U_r^{\mathrm{joint}} \in \mathbb{R}^{D \times r}$ una base ortonormal tal que todo prototipo $\hat{p}_{c,m}$ cumple $\|\hat{p}_{c,m}\|_2 \le L_p$ y $\bigl\|(I_D - U_r^{\mathrm{joint}}(U_r^{\mathrm{joint}})^\top)\hat{p}_{c,m}\bigr\|_2 \le \epsilon_p$ con $0 \le \epsilon_p < L_p$. Entonces la máxima alineación prototípica satisface la **cota superior ajustada** ($\le L_p$ en todo el dominio):*

$$s_{\max}(z) = \max_{c, m} \langle z, \hat{p}_{c,m} \rangle \le \begin{cases} \sqrt{1 - \bigl(r_\perp^{\mathrm{raw}}(z)\bigr)^2}\,\sqrt{L_p^2 - \epsilon_p^2} + \epsilon_p\, r_\perp^{\mathrm{raw}}(z) & \text{si } r_\perp^{\mathrm{raw}}(z) \ge \epsilon_p / L_p, \\[6pt] L_p & \text{si } r_\perp^{\mathrm{raw}}(z) < \epsilon_p / L_p. \end{cases}$$

*En el caso exacto FP32 ($L_p = 1$), la cota equivale a la desigualdad triangular esférica exacta $\cos\bigl(\max(0,\, \arcsin(r_\perp^{\mathrm{raw}}(z)) - \arcsin(\epsilon_p))\bigr) \le 1$.*

**Demostración.**  
Descomponemos $z = z_\parallel + z_\perp$ y $\hat{p}_{c,m} = p_\parallel + p_\perp$ respecto de $\mathrm{span}(U_r^{\mathrm{joint}})$. Por ortogonalidad, $\|z_\parallel\|_2 = \sqrt{1 - r_\perp^2}$ exactamente (cualquiera sea $\mu_{\mathrm{ID}}$). Con $\epsilon := \|p_\perp\|_2 \in [0, \epsilon_p]$, tenemos $\|p_\parallel\|_2 = \sqrt{\|\hat{p}_{c,m}\|_2^2 - \epsilon^2} \le \sqrt{L_p^2 - \epsilon^2}$. Por Cauchy–Schwarz:
$$\langle z, \hat{p}_{c,m} \rangle = \langle z_\parallel, p_\parallel \rangle + \langle z_\perp, p_\perp \rangle \le f(\epsilon) := \sqrt{1 - r_\perp^2}\,\sqrt{L_p^2 - \epsilon^2} + r_\perp\, \epsilon$$
Si $r_\perp = 1$, entonces $f(\epsilon) = \epsilon$ es estrictamente creciente en $[0, \epsilon_p]$ con máximo $\epsilon_p$ (que coincide con la rama superior). Si $0 \le r_\perp < 1$, derivando respecto de $\epsilon \in [0, L_p)$: $f'(\epsilon) = r_\perp - \frac{\epsilon\sqrt{1-r_\perp^2}}{\sqrt{L_p^2-\epsilon^2}}$, positiva para $\epsilon < L_p r_\perp$, nula en $\epsilon^* = L_p r_\perp$ (donde $f(\epsilon^*) = L_p$) y negativa para $\epsilon > L_p r_\perp$. Luego si $r_\perp < \epsilon_p / L_p$, $\max_{[0,\epsilon_p]} f = f(\epsilon^*) = L_p$; si $r_\perp \ge \epsilon_p / L_p$, $f$ crece en $[0, \epsilon_p]$ y alcanza su máximo en $\epsilon = \epsilon_p$. Tomando el máximo sobre $(c, m)$ concluye la prueba. $\blacksquare$

#### Proposición 2.1 (Separación Geométrica Cuantitativa: Aleatórica vs. Cavidades Inter-Cluster vs. *Prose Sink*)
*Complementando el Teorema 2:*
1. ***(Incertidumbre aleatórica por mayorización de entropía)*** *Si $z$ presenta margen normalizado $\Delta_g(z) = g_{(1)}(z) - g_{(2)}(z)$ (margen de logits $\Delta_{\tilde{\ell}} = \beta\Delta_g$), entonces la entropía de clase satisface la cota inferior exacta:*
   $$H_{\mathrm{cls}}(z) \ge H_2\!\left(\frac{1}{1 + e^{-\beta\Delta_g}}\right) = \ln 2 - \frac{1}{8}(\beta\Delta_g)^2 + O\!\bigl((\beta\Delta_g)^4\bigr)$$
   *donde $H_2(q) = -q\ln q - (1-q)\ln(1-q)$.*
2. ***(Cierre exacto de cavidades inter-cluster mediante la base unificada $U_r^{\mathrm{joint}}$)*** *Como $\mu_c \in \mathrm{span}(U_r^{\mathrm{joint}})$ para todo $c \in \mathcal{C}$, cualquier punto OOD $z_{\mathrm{OOD}} \in \mathrm{span}(U_r^{\mathrm{joint}})$ que caiga en una cavidad vacía entre clusters conocidos tal que $r_\perp^{\mathrm{raw}}(z_{\mathrm{OOD}}) = 0$ pero $\min_{c \in \mathcal{C}} \|z_{\mathrm{OOD}} - \mu_c\|_2 \ge R_{\mathrm{cav}} > 0$ satisface **incondicionalmente**:*
   $$d_M^{\mathrm{cls}}(z_{\mathrm{OOD}}) \ge \frac{R_{\mathrm{cav}}}{\sqrt{\tilde{\lambda}_1 + \lambda_0}}$$
   *incluso en régimen de *Neural Collapse* donde $\Sigma_W$ se anula sobre $\mathrm{span}\{\mu_c\}$ (donde una base truncada de $\Sigma_W$ separada se colapsaría a $0$).*
3. ***(Limitación estructural en *Prose Sink*)*** *Si $z$ es una consulta factual desconocida absorbida dentro del soporte convexo de la clase `prose`, tanto $r_\perp^{\mathrm{raw}}(z)$ como $d_M^{\mathrm{cls}}(z)$ pueden permanecer in-distribution; su detección requiere entonces la Etapa 6 ($H_{\mathrm{payload}}^{(W)}$ y, si $k_{\mathrm{used}} > 0$, $J_{\mathrm{readout}}$).*

**Demostración.**  
*(1)* Sean $p_{(1)} \ge p_{(2)} \ge \dots \ge p_{(C)}$ las probabilidades ordenadas de $P(\cdot \mid z)$ y $q := \frac{p_{(1)}}{p_{(1)}+p_{(2)}} = (1 + e^{-\beta\Delta_g})^{-1} \ge \frac{1}{2}$. Como $p_{(1)} + p_{(2)} \le 1$, se cumple $q \ge p_{(1)}$ y $q + (1-q) = 1 \ge \sum_{i=1}^k p_{(i)}$ para todo $k \ge 2$. Por lo tanto, el vector $(q, 1-q, 0, \dots, 0)$ **mayoriza** a $(p_{(1)}, \dots, p_{(C)})$; por Schur-concavidad de la entropía de Shannon, $H_{\mathrm{cls}}(z) \ge H_2(q)$, y la expansión de Taylor alrededor de $\beta\Delta_g = 0$ da $\ln 2 - \frac{1}{8}(\beta\Delta_g)^2 + O((\beta\Delta_g)^4)$.  
*(2)* Al pertenecer tanto $z_{\mathrm{OOD}}$ como cada $\mu_c$ a $\mathrm{span}(U_r^{\mathrm{joint}})$, la proyección ortonormal preserva distancias exactas: $\|c_z(z_{\mathrm{OOD}}) - \tilde{\mu}_c\|_2 = \|z_{\mathrm{OOD}} - \mu_c\|_2 \ge R_{\mathrm{cav}}$. Puesto que $\tilde{\lambda}_1 \ge \dots \ge \tilde{\lambda}_r \ge 0$, cada peso satisface $(\tilde{\lambda}_i + \lambda_0)^{-1} \ge (\tilde{\lambda}_1 + \lambda_0)^{-1}$, luego $d_M^{\mathrm{cls}}(z_{\mathrm{OOD}})^2 \ge \min_c \|c_z(z_{\mathrm{OOD}}) - \tilde{\mu}_c\|_2^2 / (\tilde{\lambda}_1 + \lambda_0) \ge R_{\mathrm{cav}}^2 / (\tilde{\lambda}_1 + \lambda_0)$. $\blacksquare$

---

#### Teorema 3 (Propiedad $L_p$-Lipschitz de `CODIRT03` y Cota de Cauchy No-Autónoma)
*Considérese el enrutador multiprototipo `CODIRT03` con puntaje normalizado $g_c(z)$ y logit $\tilde{\ell}_c(z) = \beta\, g_c(z)$ ($\beta = \tau/T > 0$, $\|\hat{p}_{c,m}\|_2 \le L_p$) y la trayectoria no autónoma $z_{t+1} = \mathcal{T}_{x,t}(z_t)$.*

1. ***(Lema Lipschitz Exacto con Cuantización INT8 y Sesgos por Prototipo)*** *Para toda clase $c \in \mathcal{C}$, todo $M_c \ge 1$, toda $\tau > 0$ y cualesquiera sesgos $b_{c,m}^{\mathrm{proto}}, b_c \in \mathbb{R}$, el mapa $z \mapsto g_c(z)$ es **$L_p$-Lipschitz** en norma euclídea (exactamente **1-Lipschitz** en FP32), y el logit real $\tilde{\ell}_c(z)$ es **$\beta L_p$-Lipschitz**:*
   $$\bigl|g_c(z) - g_c(z')\bigr| \le L_p\,\|z - z'\|_2, \qquad \bigl|\tilde{\ell}_c(z) - \tilde{\ell}_c(z')\bigr| \le \beta L_p\,\|z - z'\|_2 \qquad \forall\, z, z' \in \mathbb{R}^D$$
   *En consecuencia, la diferencia inter-clase $g_{c^*}(z) - g_c(z)$ es **$2 L_p$-Lipschitz** (y $\tilde{\ell}_{c^*}(z) - \tilde{\ell}_c(z)$ es **$2 \beta L_p$-Lipschitz**).*
2. ***(Cota de Cauchy No-Autónoma de Horizonte Finito, Asintótico y con Umbral $\tau_{\mathrm{prose}}$)*** *Supóngase que a partir del paso $K$ la trayectoria satisface $\delta_t \le \rho_{\mathrm{fut}}\,\delta_{t-1}$ con $\rho_{\mathrm{fut}} \in [0, 1)$ para todo $t \ge K$. Entonces, para cualquier horizonte finito $H \ge 1$:*
   $$\|z_{K+H} - z_K\|_2 \le \frac{\rho_{\mathrm{fut}}(1 - \rho_{\mathrm{fut}}^H)}{1 - \rho_{\mathrm{fut}}}\,\delta_{K-1}(x) \le \frac{\rho_{\mathrm{fut}}}{1 - \rho_{\mathrm{fut}}}\,\delta_{K-1}(x)$$
   *y $\{z_t\}_{t \ge 0}$ converge a un límite $z^\infty \in \mathbb{S}^{D-1}$ cumpliendo la misma cota. Más aún:*
   - *Si $\Delta_g(z_K) > \dfrac{2 L_p\,\rho_{\mathrm{fut}}}{1 - \rho_{\mathrm{fut}}}\,\delta_{K-1}(x)$, entonces la clase líder no cambia: $\arg\max_c \tilde{\ell}_c(z') = c^*$ para todo $z' \in \{z_{K+H}, z^\infty\}$.*
   - *Si además $\Delta_g(z_K) > \dfrac{2 L_p\,\rho_{\mathrm{fut}}}{1 - \rho_{\mathrm{fut}}}\,\delta_{K-1}(x) + \dfrac{1}{\beta}\log\dfrac{\tau_{\mathrm{prose}}(C-1)}{1 - \tau_{\mathrm{prose}}}$ (con $\tau_{\mathrm{prose}} \in (0, 1)$), entonces se preserva también el umbral absoluto de activación $P(c^* \mid z') > \tau_{\mathrm{prose}}$ sin caída a prosa.*

**Demostración.**  
*(1)* Derivando $g_c(z)$ respecto de $z$, los sesgos constantes desaparecen fuera de los pesos softmax:
$$\nabla_z g_c(z) = \sum_{m=1}^{M_c} w_{c,m}(z)\, \hat{p}_{c,m}, \qquad w_{c,m}(z) = \frac{\exp(\tau \langle z, \hat{p}_{c,m} \rangle + b_{c,m}^{\mathrm{proto}})}{\sum_{j=1}^{M_c} \exp(\tau \langle z, \hat{p}_{c,j} \rangle + b_{c,j}^{\mathrm{proto}})}$$
Como $w_{c,m} \ge 0$, $\sum_m w_{c,m} = 1$ y $\|\hat{p}_{c,m}\|_2 \le L_p$, $\|\nabla_z g_c(z)\|_2 \le L_p$, de donde resultan las constantes $L_p$, $\beta L_p$, $2L_p$ y $2\beta L_p$.  
*(2)* Para todo $H \ge 1$ (incluidos $\rho_{\mathrm{fut}}=0$ y $\delta_{K-1}=0$), $\|z_{K+H}-z_K\|_2 \le \sum_{j=0}^{H-1}\delta_{K+j} \le \delta_{K-1}\sum_{j=1}^{H}\rho_{\mathrm{fut}}^j = \frac{\rho_{\mathrm{fut}}(1-\rho_{\mathrm{fut}}^H)}{1-\rho_{\mathrm{fut}}}\delta_{K-1} \le \frac{\rho_{\mathrm{fut}}}{1-\rho_{\mathrm{fut}}}\delta_{K-1}$, y la completitud de $\mathbb{S}^{D-1}$ garantiza la existencia de $z^\infty$. Por la propiedad $2L_p$-Lipschitz, para todo $c \ne c^*$ y $z' \in \{z_{K+H}, z^\infty\}$:
$$g_{c^*}(z') - g_c(z') \ge \Delta_g(z_K) - \frac{2L_p\,\rho_{\mathrm{fut}}}{1-\rho_{\mathrm{fut}}}\,\delta_{K-1} =: \underline{\Delta}_g$$
Si $\underline{\Delta}_g > 0$, entonces $\arg\max_c \tilde{\ell}_c(z') = c^*$. Finalmente, $P(c^*\mid z') = \bigl(1 + \sum_{c\ne c^*} e^{-\beta(g_{c^*}(z')-g_c(z'))}\bigr)^{-1} \ge \bigl(1 + (C-1)e^{-\beta\underline{\Delta}_g}\bigr)^{-1}$, que supera estrictamente a $\tau_{\mathrm{prose}}$ en cuanto $\underline{\Delta}_g > \frac{1}{\beta}\log\frac{\tau_{\mathrm{prose}}(C-1)}{1-\tau_{\mathrm{prose}}}$. $\blacksquare$

**Matiz metodológico honesto:** En tiempo real observamos el cociente histórico protegido $\hat{\rho}_K(x)$ sobre $K=4$ pasos finitos (no $\rho_{\mathrm{fut}}$ para $t \ge K$, y el crecimiento de la caché KV acota el horizonte práctico $H$). Sustituir $\rho_{\mathrm{fut}}$ por $\hat{\rho}_K(x)$ bajo $\hat{\rho}_K < 0.75$ y $\kappa_{\max} < 0.5$ actúa como un **certificado a posteriori empírico de horizonte corto**, reforzado antes del sueño mediante estabilidad bajo perturbación mínima de entrada.

---

### 3.3 Taxonomía Cognitiva de 4 Regímenes (Calibrada con Interceptos y *Prose Sink*)

Calibrando $(\mu_\perp, \sigma_\perp)$ de $r_\perp^{\mathrm{raw}}$ y $(\mu_M, \sigma_M)$ de $d_M^{\mathrm{cls}}$ sobre un split de validación in-distribution disjunto, definimos los puntajes crudos con **interceptos explícitos** $(w_0^{\mathrm{dom}}, w_0^{\mathrm{prose}}, w_0^{\mathrm{aleat}})$ y pesos no negativos usando $\phi(u) = (1 + e^{-u})^{-1}$:

$$S_{\mathrm{epist}}^{\mathrm{dom}}(x) = \phi\!\left(w_1^{\mathrm{dom}} \frac{r_\perp^{\mathrm{raw}}(z_K) - \mu_\perp}{\sigma_\perp} + w_2^{\mathrm{dom}} \frac{d_M^{\mathrm{cls}}(z_K) - \mu_M}{\sigma_M} + w_3^{\mathrm{dom}} \bigl(\tau_s - s_{\max}(z_K)\bigr) - w_0^{\mathrm{dom}}\right)$$

$$S_{\mathrm{epist}}^{\mathrm{prose}}(x) = \mathbb{I}\bigl[\text{routed\_to\_prose}(x)\bigr] \cdot \phi\!\Bigl(w_1^{\mathrm{prose}} \bigl(H_{\mathrm{payload}}^{(W)}(x) - \tau_H\bigr) + \mathbb{I}[k_{\mathrm{used}} > 0]\,w_2^{\mathrm{prose}} \bigl(J_{\mathrm{readout}}(x) - \tau_J\bigr) - w_0^{\mathrm{prose}}\Bigr)$$

$$S_{\mathrm{epist}}(x) = \max\!\bigl(S_{\mathrm{epist}}^{\mathrm{dom}}(x),\; S_{\mathrm{epist}}^{\mathrm{prose}}(x)\bigr), \qquad S_{\mathrm{aleat}}(x) = \bigl(1 - S_{\mathrm{epist}}(x)\bigr)\,\phi\!\Bigl(w_1^{\mathrm{aleat}}\bigl(\tau_\Delta - \Delta_g(z_K)\bigr) + w_2^{\mathrm{aleat}}\,\kappa_{\max}(x) - w_0^{\mathrm{aleat}}\Bigr)$$

*(En producción, estos puntajes pasan por calibración post-hoc antes de exponerse al usuario; véase Sección 4.2. La **Tabla 2** sintetiza los cuatro regímenes resultantes.)*

| Régimen | Firma Geométrica y de *Readout* | Interpretación Cognitiva | Acción en Vivo | Acción en el Ciclo de Sueño |
|---|---|---|---|---|
| **A. Reflejo (*System 1* [28])** | En $k=0$: $r_\perp^{\mathrm{raw}} \le \tau_{\perp,\mathrm{fast}}$, $d_M^{\mathrm{cls}}$ bajo, $P(c^* \mid z_0) \ge \tau_{\mathrm{early}}$, y si `prose`, $H_{\mathrm{exact}}(p_0) \le \tau_H$ y $H_{\mathrm{payload}}^{(W)} \le \tau_H$ | Dominio claro y compilado | Enrutamiento inmediato en `k=0` (`0` capas CODI para prosa; pre-selección inmediata para cartucho) | Ninguna |
| **B. Esfuerzo Resuelto (*System 2 → Aha!*)** | Dudó en `k=0`, corrió $k=1 \dots K$, y cumple $\hat{\rho}_K < 0.75$, $\kappa_{\max} < 0.5$, cota de margen del Teorema 3 con $S_{\mathrm{epist}}$ bajo | Entró a pensar y **aterrizó estable** en un atractor conocido | Ejecuta cartucho ganador con alta confianza | **Candidato a Sueño Nivel 1 (`k=4→k=0`) y Nivel 2 (si pasa verificador compuesto)** |
| **C. Ambigüedad Aleatórica** | $S_{\mathrm{epist}}$ bajo, $s_{\max}$ moderado/alto, pero $\Delta_g(z_K) < \tau_\Delta$ o $\kappa_{\max} > 0.8$ (oscilación entre 2 conos) | Dominio conocido, pero falta un dato o chocan 2 acciones | Pedir aclaración estructurada o activación `top-2` | **Candidato a Sueño Nivel 3C (pares contrastivos en frontera CDNV)** |
| **D. Frontera Epistémica (OOD)** | $S_{\mathrm{epist}}(x) > \tau_E$ (por alto $r_\perp^{\mathrm{raw}} / d_M^{\mathrm{cls}}$ en dominio, **o** por alto $H_{\mathrm{payload}}^{(W)} + J_{\mathrm{readout}}$ en *Prose Sink*) | **Tema no preentrenado o cartucho ausente** | **Escalar / abstenerse** (búfer de prefijo para `0` alucinación visible, o aborto en *streaming*) | **Candidato a Sueño Nivel 3D (clustering esférico con ABTT → nuevo `.toolpack` + recalibración $U_r^{\mathrm{joint}}$)** |

```mermaid
flowchart TD
    X["Prompt de usuario x"] --> P["Prefill congelado (.bacodi W4) -> z_0"]
    P --> E0{"Chequeo rapido k=0 (router k=0 + U_joint_0)"}
    E0 -->|"r_perp <= tau_fast y P(c* dado z_0) >= tau_early"| PR{"Es ruta prose?"}
    PR -->|"No (cartucho)"| RA1["Regimen A: Pre-seleccion k=0 -> completa atractor K=4"]
    PR -->|"Si (prose)"| HP0["Evalua H_exact(p_0) en lm_head ya ejecutado"]
    HP0 -->|"H_exact(p_0) <= tau_H"| RA2["Regimen A: Prosa 0L CODI + monitor H_payload^(W)"]
    RA2 -->|"Si H_payload^(W) > tau_H en ventana W"| RD["Regimen D: Frontera Epistemica (OOD o Prose Sink)"]
    HP0 -->|"H_exact(p_0) > tau_H"| LOOP["Bucle CODI K=4 pasos no autonomo: z_1..z_4"]
    E0 -->|"Duda en k=0 (P < tau_early o r_perp/d_M altos)"| LOOP
    LOOP --> DET["Detector Epistemico: delta, rho, kappa, r_perp_raw, d_M_cls, Delta_g (+ JS/H_payload si prose)"]
    DET -->|"S_epist > tau_E"| RD
    DET -->|"S_epist bajo, Delta_g chico u oscila"| RC["Regimen C: Ambiguedad Aleatoria"]
    DET -->|"S_epist bajo, rho < 0.75 y cota Teorema 3 OK"| RB["Regimen B: System 2 Resuelto"]

    RB --> VER["Ejecucion + Verificador Compuesto / Feedback por Episodio"]
    VER -->|"Verificado OK"| S12["Buffer Sueno Nivel 1 (router k=0) y Nivel 2 (.toolpack)"]
    RC --> S3C["Buffer Frontera CDNV (Sueno Nivel 3C)"]
    RD --> ESC["Escalar a Oraculo / RAG / Humano (bufer prefijo = 0 alucinacion visible)"]
    ESC --> S3D["ABTT + Clustering en S^(D-1) -> Nuevo .toolpack + Recalibrar U_joint (Nivel 3D)"]
```

---

## 4. Complejidad, Presupuesto de Latencia y Telemetría Epistémica

### 4.1 Complejidad Asintótica y Presupuesto de Memoria y Latencia

Para `Qwen3.5-4B` ($D = 2560$), con rango de subespacio unificado $r = 64$, $C = 12$ clases, $M = 6$ prototipos por clase y $K = 4$ pasos latentes, la **Tabla 3** separa **MACs**, **FLOPs** reales ($1\text{ MAC}=2\text{ FLOPs}$), memoria exacta FP32 (tanto para un subespacio único `k=4` como para el par **dual `k=0` + `k=4`**) y latencia por hardware:

| Componente | Cómputo Exacto (MACs / FLOPs) | Memoria (FP32) | Latencia (CPU AVX2 / CUDA) |
|---|---|---|---|
| Proyección unificada $c_z = (U_r^{\mathrm{joint}})^\top z$ + residuo $v_\perp^{\mathrm{raw}}$ | $2rD = 327{,}680$ MACs / **$663{,}040$ FLOPs** | `640.0 KiB` por etapa (`k=0` o `k=4`) | `~18 µs` CPU / `< 4 µs` CUDA |
| Mahalanobis condicional $d_M^{\mathrm{cls}}(z)$ *(reutiliza $c_z$ ya calculado)* | $Cr = 768$ MACs / **$3{,}072$ FLOPs** | `3.3 KiB` ($\tilde{\mu}_c, \tilde{\Lambda}_r$) por etapa | `< 0.5 µs` |
| Trayectoria $\delta_t, \rho_t, \kappa_t$ ($K = 4$: 4 dif., 4 normas, 3 prod. int.) | $18D =$ **$46{,}080$ FLOPs** | `50.0 KiB` ($K+1=5$ vectores) | `< 2 µs` |
| Enrutador multiprototipo INT8 (`CODIRT03`, $C=12, M=6$) | $CMD = 184{,}320$ MACs / **$368{,}640$ ops** | `180.9 KiB` INT8 por etapa (`k=0` o `k=4`) | `~58 µs` CPU (`53.6 µs` medido en $C=11$) / `< 50 µs` CUDA |
| **Total Núcleo Latente — 1 pasada (`k=0`, Régimen A)** | **`1.03 M` FLOPs/ops** | **`874 KiB`** (`0.85 MiB`) simple / **`1.66 MiB`** dual `k=0+k=4` | **`< 0.08 ms` CPU / `< 0.06 ms` CUDA** |
| **Total Núcleo Latente — 2 pasadas (`k=0` y `k=4`, Regímenes B/C/D)** | **`2.12 M` FLOPs/ops** | **`1.66 MiB`** (tablas y bases duales FP32 completas) | **`< 0.16 ms` CPU / `< 0.12 ms` CUDA** |
| Entropía exacta $H_{\mathrm{exact}}(p_j)$ en ventana $W$ (fusionada con `argmax`) | $O(V_{\mathrm{act}})$ sobre logits ya calculados | `0 KiB` | `< 5 µs`/token CUDA (`0` GEMV extra) |
| *Opcional:* proyección extra $p_0$ para $\mathrm{JS}(p_0 \| p_K)$ *(solo si escaló desde `k=0` y cayó en `prose` en `k=K`)* | $O(V_{\mathrm{act}} D)$ (1 GEMV `lm_head`) | `0 KiB` (pesos ya en VRAM) | `~0.15–0.5 ms` CUDA / `~2–15 ms` CPU |

Gracias a la base unificada $U_r^{\mathrm{joint}}$, incluso manteniendo **dos juegos completos de bases FP32 + enrutadores INT8 (`k=0` y `k=4`)** el presupuesto total de memoria permanece en **`1.66 MiB`** (`< 0.08%` de un `.bacodi` de `2.1 GiB`), frente al sobrecosto de `500%–1000%` (`+1,500 a +3,000 ms`) de *Semantic Entropy* [7].

### 4.2 Telemetría Epistémica Calibrada y Protocolo Seguro de Retroalimentación por Episodio

Para que el Detector Epistémico sea útil y seguro en producción —y cierre el lazo con el Sueño de la Sección 5— el motor expone telemetría calibrada y un identificador trazable por respuesta[^13]:

1. **Calibración probabilística post-hoc (obligatoria antes de exponer cifras):** los puntajes sigmoides crudos $(S_{\mathrm{epist}}, S_{\mathrm{aleat}})$ **no** deben mostrarse directamente como probabilidades de error. Antes del despliegue se aplica calibración post-hoc (escalado de temperatura / Platt o regresión isotónica sobre un conjunto de calibración independiente), verificando un **Error de Calibración Esperado (ECE)** [25] bajo y fijando $(\tau_E, \tau_\Delta)$ mediante **control de riesgo conforme dividido** [26] para acotar formalmente la tasa de falsos negativos OOD.
2. **Inyección determinista por el runtime (nunca generada por el LLM):** a diferencia de etiquetas autogeneradas por los pesos del modelo (como `<think>`), la telemetría y el `episode_id` son **estampados determinísticamente por el runtime** a partir de la geometría real medida. Se entrega por doble canal:
   - **API estructurada (JSON OpenAI-compatible):** campo `epistemic_telemetry` con `episode_id` (generado por CSPRNG de **$\ge 128$ bits**, vinculado criptográficamente a `(tenant_id, session_id)` para impedir adivinación o accesos cruzados IDOR), `regime` (`A|B|C|D`), riesgo calibrado $\hat{p}_{\mathrm{epist}}$, $r_\perp^{\mathrm{raw}}$, $d_M^{\mathrm{cls}}$, $\hat{\rho}_K$, $\kappa_{\max}$, $\Delta_g$, `k_used` y (si `prose`) $H_{\mathrm{payload}}^{(W)}$ / $J_{\mathrm{readout}}$.
   - **Etiqueta colapsable opcional para UIs de chat:** bloque ligero `<epistemic id="ep_9f3a2c..." regime="B" risk="0.06" k="4" pack="devops" />` que el runtime **elimina automáticamente del historial** antes del turno siguiente para no contaminar el contexto ni romper el cacheo KV.
3. **Almacén de episodios y retroalimentación con controles anti-*poisoning*:** cada `episode_id` guarda en un búfer circular con desborde a almacenamiento frío con TTL la tupla `(prompt_sanitizado, z_0..z_K en FP16, pack, métricas, salida_sanitizada)` —archivando los $K+1=5$ vectores latentes en `FP16` (`25.0 KiB`) más metadatos/texto (`~7 KiB`), total **`~32 KiB`/episodio** (`~57 KiB` si se archiva en `FP32`)— con depuración previa de PII/secretos. El retorno de veredictos sigue cuatro salvaguardas estrictas:
   - **Separación de canal de privilegio:** en despliegues multi-usuario o expuestos a texto no confiable, **jamás** se acepta una etiqueta `<feedback>` incrustada en el texto del chat para otorgar privilegio de entrenamiento (evitando *prompt injection* al copiar logs o tickets en una consola autenticada); el privilegio de entrenamiento exige el endpoint fuera de banda `POST /v1/epistemic/feedback` con credencial dedicada (reservando etiquetas inline `<feedback>` solo a consolas locales cerradas).
   - **Niveles de confianza (`trust_tier`):** **`tier_0`** (oráculo determinista de herramienta con post-condición verificada y *taint-tracking* para descartar entradas contaminadas por inyección indirecta), **`tier_1`** (operador/entrenador autenticado fuera de banda) y **`tier_2`** (usuario final en cuarentena, nunca entrenado directamente).
   - **Idempotencia de veredicto único:** cada `episode_id` acepta a lo sumo un veredicto efectivo en un registro de auditoría monotónico, evitando ataques de amplificación por envío repetido.

---

## 5. Consolidación Modular por Sueño (*Dream–Consolidate–Swap*) y Auto-Mejora Acotada

### 5.1 Los 3 Niveles de Sueño (y el Matiz Exacto del Valle en U)

A diferencia de un re-entrenamiento monolítico, el aprendizaje se divide en **tres niveles aislados**, cada uno con su presupuesto, verificador y mecanismo de reversión instantánea:

#### Nivel 1 — Consolidación del Enrutador Rápido (`k=4 → k=0`, 0 GPU, `< 2 s`)
- **Entrada:** Episodios de **Régimen B** donde el enrutador rápido `k=0` dudó ($P_0 < \tau_{\mathrm{early}}$), pero el bucle `k=4` convergió limpiamente ($\hat{\rho}_K < 0.70$, $\kappa_{\max} < 0.5$, cumple la cota de margen del Teorema 3, y es estable bajo micro-perturbación de entrada $\langle z_4(x), z_4(x') \rangle > 0.98$).
- **Operación:** Incorporar $(z_0(x), \hat{c}_4)$ mezclado con la calibración histórica original y recalibrar los prototipos INT8 del enrutador `k=0` en CPU (`181 KiB`, `< 2 s`), exigiendo no-regresión sobre $\mathcal{E}_{\mathrm{gold}}$ completo antes del *hot-swap*.
- **Aclaración técnica importante (Invariante del Valle en U)**[^14]: En `codi-engine`, los cartuchos `.toolpack` se entrenan sobre el atractor final $K_{\mathrm{exec}} = 4$. Por ello, acelerar el enrutamiento de `k=4` a `k=0` mediante Sueño Nivel 1 ahorra el **100% de las capas CODI en consultas de `prose`** y reduce el costo medio de enrutamiento (`128 L → 8.2 L`), **pero al seleccionar un cartucho `.toolpack` el planificador igual completa los pasos restantes hasta $K=4$ antes de iniciar la decodificación**.

#### Nivel 2 — Refinación de Cartucho `.toolpack` con *Verified Experience Replay* (`~2–4 min` GPU)
- **Verificador Compuesto (Anti-Falsos-Positivos de `HTTP 200`):** Un episodio $(x, y)$ entra al buffer verificado $\mathcal{B}_c^{(t)}$ solo si proviene de `tier_0` (libre de contaminación por inyección indirecta) o `tier_1` (Sección 4.2) y cumple validación técnica con post-condición consistente **y** ausencia de señal negativa implícita del usuario en el turno siguiente. Para cartuchos de **conocimiento puro**, $\mathcal{V}(x, y) = 1$ exige validación externa explícita (aprobación `tier_1`, documento fuente o verificador simbólico).
- **Muestreo estratificado (Anti-*Popularity Drift*):** El buffer $\mathcal{B}_c^{(t)}$ garantiza representación mínima equitativa por función/tema para impedir que una herramienta dominante degrade a las minoritarias.
- **Pérdida con doble ancla KL selectiva (solo sobre $\mathcal{D}_c^{(0)}$) y poda `ASVD`:** Inspirados en *Learning without Forgetting* [33] y *Experience Replay* [34], entrenamos el candidato $\hat{\theta}_c$ con LoRA+ [15] sobre la mezcla $P_t = (1-\eta)\mathcal{D}_c^{(0)} + \eta\mathcal{B}_c^{(t)}$ ($\eta \in [0.15, 0.25]$), aplicando las anclas KL **exclusivamente sobre los ejemplos fundacionales $(x, y) \sim \mathcal{D}_c^{(0)}$** (nunca sobre errores recién corregidos de $\mathcal{B}_c^{(t)}$, donde $\theta_c^{(0)}$ se equivocaba y el ancla combatiría la corrección):
  $$\mathcal{L}_{\mathrm{sleep}}(\theta) = \mathbb{E}_{(x,y)\sim P_t}\!\bigl[\mathcal{L}_{\mathrm{SFT}}(y \mid x; \theta) + \lambda_{\mathrm{CODI}}\,\mathcal{L}_{\mathrm{lat}}(\theta)\bigr] + \mathbb{E}_{x \sim \mathcal{D}_c^{(0)}}\!\Bigl[\lambda_{\mathrm{step}}\,\mathrm{KL}\!\bigl(p_{\theta_c^{(t)}}(\cdot \mid x) \,\|\, p_\theta(\cdot \mid x)\bigr) + \lambda_{\mathrm{init}}\,\mathrm{KL}\!\bigl(p_{\theta_c^{(0)}}(\cdot \mid x) \,\|\, p_\theta(\cdot \mid x)\bigr)\Bigr]$$
  Al finalizar, `ASVD` ($\ge 98\%$ de energía singular ponderada) [16] comprime el cartucho a `~14 MiB`, produciendo el binario candidato final $\hat{\theta}_c^{\mathrm{ASVD}}$.

#### Nivel 3 — Cirugía de Frontera (3C) y Descubrimiento Autónomo de Cartuchos (3D)
- **Nivel 3C (Régimen C — fronteras borrosas):** Los pares de acciones/clases con mayor tasa de oscilación ($\kappa_{\max}$ alto, $\Delta_g$ bajo) guían la generación focalizada de pares contrastivos (p. ej. entidad presente vs. ausente en el estado JSON), auditados en `< 1 s` mediante el *Mini-Encoder* acoplado[^15] para verificar caída de CDNV antes de invertir GPU.
- **Nivel 3D (Régimen D — frontera epistémica):** (1) Aplicar proyección **ABTT** [12] para remover el desplazamiento principal de idioma $\Delta_{\mathrm{lang}}$ antes de agrupar consultas huérfanas en clusters esféricos; (2) fabricar un nuevo `.toolpack` cuando un cluster alcanza masa crítica con resoluciones verificadas; y (3) **recalibrar inmediatamente $U_{r,0}^{\mathrm{joint}}, U_{r,K}^{\mathrm{joint}}, \{\tilde{\mu}_c\}, \tilde{\Lambda}_r$ (`0.165 s`)** y aprobar la compuerta de no-regresión global sobre todo $\mathcal{E}_{\mathrm{gold}}$.

---

### 5.2 Eliminación de Clases Negativas Supervisadas (`escalate`) mediante Frontera Epistémica *Zero-Shot*

Entrenar una rama supervisada auxiliar de derivación (`escalate`) con ejemplos sintéticos de pedidos "fuera de alcance" es un problema estadísticamente **mal planteado (*ill-posed*)**: intenta cubrir con decenas de muestras el complemento infinito $\mathcal{X} \setminus \bigcup_{c=1}^{C} \mathcal{X}_c$ y contamina la geometría del Detector Epistémico al absorber direcciones OOD dentro de $U_r^{\mathrm{joint}}$ y elevar artificialmente $s_{\max}$. Bajo nuestro marco, **el Régimen D reemplaza de forma *zero-shot* a la rama `escalate`**: el modelo solo entrena cartuchos positivos sobre sus dominios reales, ahorra un cartucho completo (`~14 MiB`) y delega la derivación a la geometría universal sobre $\mathbb{S}^{D-1}$.

---

### 5.3 Escalera Composicional Auto-Verificada (*Slow Verified Crystallization*: Lemas → Teoremas)

Una extensión natural —emparentada con *DreamCoder* [31] y *STP* [32]— consiste en un entrenamiento automático deliberadamente lento y verificado sobre dominios con árbitro externo $\mathcal{V}_{\mathrm{ext}}$:

1. **Árbitro inmutable externo y límite frente a *specification gaming*:** la inmunidad estricta contra el *reward hacking* existe **únicamente con kernels formales sólidos** (Lean/Coq, filtrando además tautologías vacuas). En pruebas basadas en propiedades o simuladores de APIs/física, el *specification gaming* sigue siendo un riesgo real que requiere auditorías adversariales periódicas.
2. **Selección de conjeturas en la Zona de Desarrollo Próximo [29]:** el Detector Epistémico filtra en `< 0.16 ms` variaciones y composiciones ubicadas en el borde aprendible entre Régimen B y C/D (tasa de éxito `20%–50%`), evitando ejercicios triviales (Régimen A) o inalcanzables (Régimen D profundo).
3. **Cristalización lenta y desafíos abiertos:** compilar lemas del nivel $k_{\mathrm{niv}}$ verificados al `100%` en cartuchos `.toolpack` acorta problemas del nivel $k_{\mathrm{niv}}+1$ de $6$ saltos a $1\text{--}2$ saltos. Permanecen explícitamente abiertos: (i) la explosión combinatoria $O(N^2)$ de conjeturas estériles, que exige valorar compresión [19] sobre un **banco externo fijo independiente**; (ii) la interferencia potencial de subespacios al componer `top-2` cartuchos LoRA en paralelo (aún sin validación empírica aquí); y (iii) la imposibilidad de inventar hechos empíricos del mundo sin fuente externa.

---

### 5.4 Teorema 4 (Monotonía Empírica Acotada, Aislamiento en Partición Enrutada y Preservación de Soporte)

Sea $\mathcal{E}_{\mathrm{gold}} = \mathcal{E}_{\mathrm{prose}} \cup \bigcup_{c=1}^{C} \mathcal{E}_c$ un conjunto de evaluación dorado inmutable. En cada ciclo de sueño $t \in \{1, \dots, N_{\mathrm{cyc}}\}$, particionamos los episodios verificados nuevos de la ventana temporal **estrictamente disjunta** de ese ciclo (p. ej. las últimas 24 h sin solapamiento con ciclos previos ni futuros) en un subconjunto de entrenamiento $\mathcal{B}_{c^*}^{(t)}$ y un conjunto *hold-out* fresco $\mathcal{E}_{\mathrm{recent}}^{(t)}$ (con $|\mathcal{E}_{\mathrm{recent}}^{(t)}| \ge N_{\min}$ y respuestas evaluadas por una métrica binaria $0/1$ por ejemplo, nunca reutilizado en entrenamiento ni en compuertas futuras). Denotemos el estado del sistema por $\Theta_t = (\theta_{\mathrm{base}},\, \{\theta_c^{(t)}\}_{c=1}^{C},\, R^{(t)})$ y el binario **comprimido post-`ASVD`** por $\hat{\theta}_{c^*}^{\mathrm{ASVD}}$.

**Teorema 4 (*Dual-Gated Bounded Monotonicity & Support Preservation*).**  
*Supóngase que en un ciclo de sueño Nivel 2 ($t \to t+1$) sobre una única rama $c^*$ se cumplen:*
1. *(Aislamiento estructural en modo `top-1`)* $\theta_{\mathrm{base}}$ permanece congelado, toda rama hermana $c \ne c^*$ mantiene $\theta_c^{(t+1)} = \theta_c^{(t)}$, el enrutador permanece fijo ($R^{(t+1)} = R^{(t)}$) y la inferencia opera en modo `top-1`.
2. *(Replay real acotado)* La mezcla de entrenamiento es $P_t = (1 - \eta)P_{\mathrm{real}}^{(0)} + \eta P_{\mathrm{verif}}^{(t)}$ con $0 < \eta < 0.5$.
3. *(Compuerta Doble Secuencial Exacta sobre el binario post-`ASVD`)* El candidato $\hat{\theta}_{c^*}^{\mathrm{ASVD}}$ reemplaza a $\theta_{c^*}^{(t)}$ únicamente si aprueba **ambas compuertas**:
   - **Compuerta A (No-regresión determinista en $\mathcal{E}_{\mathrm{gold}}$ anclada a $\theta^{(0)}$ en prosa):**
     $$J_{\mathcal{E}_{c^*}}(\hat{\theta}_{c^*}^{\mathrm{ASVD}}) \ge J_{\mathcal{E}_{c^*}}(\theta_{c^*}^{(t)}) \qquad\text{y}\qquad J_{\mathcal{E}_{\mathrm{prose}}}(\hat{\theta}_{c^*}^{\mathrm{ASVD}}) \ge J_{\mathcal{E}_{\mathrm{prose}}}(\theta^{(0)}) - \epsilon_0$$
   - **Compuerta B (Prueba binomial exacta unilateral de McNemar sobre $\mathcal{E}_{\mathrm{recent}}^{(t)}$ disjunto, i.i.d. binario $0/1$):**
     $$J_{\mathcal{E}_{\mathrm{recent}}^{(t)}}(\hat{\theta}_{c^*}^{\mathrm{ASVD}}) \ge J_{\mathcal{E}_{\mathrm{recent}}^{(t)}}(\theta_{c^*}^{(t)}) + \delta_{\min} \qquad\text{y}\qquad p_{\mathrm{McNemar,exact}}^{(t)} < \alpha_t$$
   donde $p_{\mathrm{McNemar,exact}}^{(t)} = \sum_{k=n_{01}}^{n_{01}+n_{10}} \binom{n_{01}+n_{10}}{k} 2^{-(n_{01}+n_{10})}$ es el p-valor binomial exacto (no la aproximación asintótica $\chi^2$) [18][^16] y $\{\alpha_t\}_{t \ge 1}$ satisface $\sum_{t=1}^{\infty} \alpha_t \le \alpha_{\mathrm{FWER}}$ (p. ej. $\alpha_t = \frac{6\alpha_{\mathrm{FWER}}}{\pi^2 t^2}$).
   En caso contrario se conserva $\theta_{c^*}^{(t+1)} = \theta_{c^*}^{(t)}$.

*Entonces se verifican tres garantías:*
1. **Aislamiento bit-exacto sobre la partición enrutada:** para todo $c \ne c^*$ y toda entrada $x \in \mathcal{E}_c^{\mathrm{routed}} := \{x : R(x) = c\}$ (así como para todo $x \in \mathcal{E}_{\mathrm{prose}}^{\mathrm{routed}} := \{x : R(x) = 0\}$), las activaciones y salidas del sistema son **bit-exactamente idénticas** ($J_{\mathcal{E}_c^{\mathrm{routed}}}(\Theta_{t+1}) = J_{\mathcal{E}_c^{\mathrm{routed}}}(\Theta_t)$). *(Las consultas mal enrutadas erróneamente hacia $c^*$ sí ejecutan $\hat{\theta}_{c^*}^{\mathrm{ASVD}}$; anclar la holgura $\epsilon_0$ respecto de $\theta^{(0)}$ acota cualquier regresión total acumulada sobre $\mathcal{E}_{\mathrm{prose}}$ en $\le \epsilon_0$, sin deriva lineal $-N_{\mathrm{cyc}}\epsilon_0$.)*
2. **Sucesión empírica no decreciente en $\mathcal{E}_{\mathrm{gold}}$ y control exacto de falsas promociones:** $J_{\mathcal{E}_{c^*}}(\Theta_{t+1}) \ge J_{\mathcal{E}_{c^*}}(\Theta_t)$ para todo $t \ge 0$, y bajo la hipótesis nula global de no mejora en la población fresca, la probabilidad de promover erróneamente al menos un candidato ruidoso a lo largo de todos los ciclos $t = 1, 2, \dots$ está acotada exactamente por $\alpha_{\mathrm{FWER}}$.
3. **Invariante de preservación del soporte de mezcla (*Anti-Collapse*):** para todo evento medible $A$ con $P_{\mathrm{real}}^{(0)}(A) > 0$, la distribución de entrenamiento satisface $P_t(A) \ge (1-\eta)P_{\mathrm{real}}^{(0)}(A) > 0$ uniformemente para todo $t \ge 0$, condición necesaria en la literatura reciente [8, 35, 36, 37] para impedir la extinción exponencial de colas asociada al *model collapse*. $\blacksquare$

**Demostración.**  
*(1)* Si $R(x) = c \ne c^*$ (o $R(x)=0$) en modo `top-1`, la inferencia solo accede a $\theta_{\mathrm{base}}$ y $\theta_c^{(t+1)} = \theta_c^{(t)}$, ejecutando operaciones bit-exactamente idénticas. *(2)* La no-decrecencia en $\mathcal{E}_{c^*}$ es inmediata por Compuerta A. En Compuerta B, cada $\mathcal{E}_{\mathrm{recent}}^{(t)}$ es estrictamente disjunto e independiente de ciclos previos y, bajo $H_0$ ($p_{01} \le p_{10}$), la distribución condicional de $n_{01}$ dado el total de pares discordantes $n_d = n_{01}+n_{10}$ está estocásticamente dominada por $\mathrm{Binomial}(n_d, \frac{1}{2})$, luego $\mathbb{P}(p_{\mathrm{McNemar,exact}}^{(t)} < \alpha_t \mid H_0) \le \alpha_t$ para todo $n_d$ finito; por la desigualdad de Boole, $\mathbb{P}(\exists t \ge 1 : \text{falsa promoción en } t \mid H_0) \le \sum_{t=1}^{\infty} \alpha_t \le \alpha_{\mathrm{FWER}}$. *(3)* Como $P_t = (1-\eta)P_{\mathrm{real}}^{(0)} + \eta P_{\mathrm{verif}}^{(t)}$ con $P_{\mathrm{verif}}^{(t)}(A) \ge 0$ y $1-\eta > 0.5$, se tiene $P_t(A) \ge (1-\eta)P_{\mathrm{real}}^{(0)}(A) > 0$ uniformemente en $t$. $\blacksquare$

**Aclaraciones prácticas y de alcance:**
- *Actualizaciones del enrutador (Niveles 1 y 3D), modo `top-2` y pérdidas auxiliares:* cuando cambia $R^{(t)} \mapsto R^{(t+1)}$, el softmax global acopla todas las ramas, exigiendo Compuerta A sobre todo $\mathcal{E}_{\mathrm{gold}}$ (y en modo `top-2`, sobre los pares co-activados con $c^*$). El ancla KL selectiva ($\lambda_{\mathrm{step}}, \lambda_{\mathrm{init}}$) y el muestreo estratificado de la Sección 5.1 actúan como regularizadores prácticos para maximizar la tasa de aprobación de la Compuerta A sin entrar como hipótesis formales de las garantías (1)–(3).
- *Decaimiento de potencia estadística y sobreajuste adaptativo:* el gasto $\alpha_t = 6\alpha_{\mathrm{FWER}}/(\pi^2 t^2)$ exige tamaños de muestra crecientes tras muchos ciclos (p. ej. $n_{01} \ge 19$ con $0$ regresiones en $t=100$ para $\alpha_{\mathrm{FWER}}=0.05$), por lo que en despliegues de largo plazo se recomiendan *e-values* siempre válidos o ciclos de sueño semanales/por lotes. Asimismo, para $N_{\mathrm{cyc}} \gg 100$ sobre $\mathcal{E}_{\mathrm{gold}}$ fijo, prevenir la ley de Goodhart [30] con garantías formales de privacidad diferencial (*Thresholdout* [13]) requiere añadir ruido de Laplace calibrado a las consultas de la Compuerta A o rotar periódicamente el conjunto de auditoría.
- *Límites de muestra finita en prevención de colapso:* la Garantía (3) acota la mezcla $P_t$; tal como establecen Bertrand et al. [35], Gerstgrasser et al. [36] y Feng et al. [37], evitar degradación poblacional con $\mathcal{D}_c^{(0)}$ finito requiere además acumular datos verificados con precisión del verificador superior a un umbral crítico y conservar el ancla $\lambda_{\mathrm{init}} > 0$ sobre $\mathcal{D}_c^{(0)}$.

---

## 6. Ejemplos Desarrollados (Cálculos Verificados y Ciclo Multi-Día)

### 6.1 Ejemplo Numérico Sintético Ilustrativo de los 5 Casos (4 Regímenes + *Prose Sink*)

La **Tabla 4** presenta un **ejemplo numérico sintético ilustrativo** (construido para verificar la consistencia exacta de los Teoremas 2 y 3 y las ecuaciones de la Sección 3.3, no mediciones experimentales de producción) sobre un sistema con $D = 2560$, base unificada $U_r^{\mathrm{joint}}$ ($r = 64$, $\epsilon_p = 0.04$, $L_p = 1.0$), $C = 4$ dominios (`audio`, `calendar`, `devops`, `prose`), $\beta = \tau/T = 20.0$, $\tau_{\mathrm{early}} = 0.70$, $\tau_{\mathrm{prose}} = 0.50$, $\tau_{\perp,\mathrm{fast}} = 0.275$, y calibración ID $\mu_\perp = 0.20, \sigma_\perp = 0.05, \mu_M = 1.20, \sigma_M = 0.35, \tau_s = 0.65, \tau_\Delta = 0.12, \tau_H = 1.80\text{ nats}, \tau_J = 0.15\text{ nats}$, con pesos $w^{\mathrm{dom}} = (3.0, 0.70, 0.50, 4.0)$, $w^{\mathrm{prose}} = (2.5, 2.0, 6.0)$ y $w^{\mathrm{aleat}} = (2.0, 15.0, 2.5)$. *(En la media ID $(r_\perp^{\mathrm{raw}}=0.20, d_M^{\mathrm{cls}}=1.20, s_{\max}=0.82)$, el puntaje epistémico base es $S_{\mathrm{epist}}^{\mathrm{dom}} = \phi(-3.68) = 0.025$.)*

| Caso y consulta $x$ *(paso evaluado)* | $r_\perp^{\mathrm{raw}}$ | Cota T2 | $d_M^{\mathrm{cls}}$ | $s_{\max}$ (`ruta`) | $\Delta_g$ | $\delta_0\to\delta_3$ ($\hat{\rho}_K$ / $\kappa_{\max}$) | $H_{\mathrm{payload}}^{(16)}$ / $\mathrm{JS}$ | $S_{\mathrm{epist}}$ / $S_{\mathrm{aleat}}$ | Diagnóstico |
|---|---:|---:|---:|---|---:|---|---|---:|---|
| **1.** *"Mute voice channel"* (`z_0`, frena `k=0`) | `0.18` | `0.990` | `1.05` | `0.87` (`audio`) | `0.44` | frena `k=0` (`0.00 / 0.00`) | — | `0.012 / 0.001` | **Régimen A (Reflejo)** |
| **2.** *"Bajame a cero el mic que acopla"* (`z_4`) | `0.23` | `0.982` | `1.35` | `0.81` (`audio`) | `0.31` | `0.42→0.21→0.10→0.04` (`0.50 / 0.18`) | — | `0.047 / 0.012` | **Régimen B (Resuelto → Sueño L1/L2)** |
| **3.** *"Silenciá alertas del servicio"* (`z_4`, cruce `audio`/`devops`) | `0.24` | `0.980` | `1.40` | `0.70` (`devops`) | `0.04` | `0.38→0.35→0.33→0.31` (`0.94 / 1.32`) | — | `0.087 / 0.844` | **Régimen C (Aleatórica → `top-2` / aclarar / L3C)** |
| **4.** *"Código KX-408 en controlador fotónico"* (`z_4`, fallback `prose`) | `0.68` | `0.760` | `4.85` | `0.33` (`prose`*)| `0.05` | `0.45→0.41→0.44→0.42` (`1.07 / 1.15`) | `2.90 / 0.41` | **`>0.999` / `0.000`** | **Régimen D (OOD de dominio: $+9.6\sigma$ en $r_\perp^{\mathrm{raw}}$)** |
| **5.** *"¿Cuál es la tolerancia de torque de la brida M6 del equipo Alpha-9?"* (`z_4`) | `0.29` | `0.968` | `1.55` | `0.76` (`prose`) | `0.35` | `0.28→0.25→0.24→0.23` (`0.96 / 0.42`) | **`3.40 / 0.38`** | **`0.889` / `0.001`** | **Régimen D (*Prose Sink*: $S_{\mathrm{dom}}=0.157$, $S_{\mathrm{prose}}=0.889$)** |

*\*En el Caso 4, los cuatro puntajes son bajos y cercanos (`0.33, 0.28, 0.28, 0.27`), dando $P(c^*\mid z_4) = 0.491 < \tau_{\mathrm{prose}} = 0.50$, por lo que el enrutador cae a `prose` por umbral absoluto (`routed_to_prose = 1`); además $S_{\mathrm{epist}}^{\mathrm{dom}} > 0.999$ ya dispara el Régimen D por sí solo.*

**Verificación aritmética directa de los Teoremas 2 y 3 sobre la Tabla 4:**
- **Caso 1 (Consistencia del softmax con $\beta = 20$):** con $g_{\mathrm{audio}} = 0.87$, segunda clase en $0.43$ ($\Delta_g = 0.44$) y dos clases restantes en $0.0$, resulta $P(\text{audio} \mid z_0) = \frac{e^{17.4}}{e^{17.4}+e^{8.6}+2e^0} = \mathbf{0.99985} \gg \tau_{\mathrm{early}} = 0.70$, habilitando la parada inmediata en `k=0`.
- **Caso 4 (Cota ajustada del Teorema 2):** con $r_\perp^{\mathrm{raw}} = 0.68 \ge \epsilon_p = 0.04$ y $L_p = 1.0$, la cota superior exacta es $\sqrt{1 - 0.68^2}\sqrt{1 - 0.04^2} + 0.04 \times 0.68 = \mathbf{0.7598}$ (`0.760`); el valor $s_{\max} = 0.33 \le 0.760$ cumple la cota y los z-scores $(+9.60\sigma, +10.43\sigma)$ producen $S_{\mathrm{epist}}^{\mathrm{dom}} = \phi(0.70\times 9.60 + 0.50\times 10.43 + 4.0\times 0.32 - 3.0) = \phi(10.22) = \mathbf{0.99996}$.
- **Caso 2 (Cota invariante a escala del Teorema 3 con umbral $\tau_{\mathrm{prose}}$):** con $\hat{\rho}_K = 0.50$, $\delta_3 = 0.04$ y $L_p = 1.0$, la cota base es $\frac{2 L_p \hat{\rho}_K}{1 - \hat{\rho}_K}\delta_3 = \mathbf{0.080}$, y sumando el término de umbral $\frac{1}{20}\log\frac{0.50 \times 3}{0.50} = 0.055$ resulta `0.135`. Como $\Delta_g(z_4) = 0.31 > 0.135$, bajo contracción eventual tanto la clase `audio` como su superación de $\tau_{\mathrm{prose}} = 0.50$ permanecen garantizadas.
- **Caso 5 (Valor crítico de la Etapa 6 anti-*Prose-Sink*):** como $r_\perp^{\mathrm{raw}} = 0.29 > \tau_{\perp,\mathrm{fast}} = 0.275$, la consulta escala a $k=4$; si solo miráramos la geometría de dominio, $S_{\mathrm{epist}}^{\mathrm{dom}} = 0.157$ dejaría pasar la pregunta como prosa normal. Sin embargo, al medir la entropía exacta sobre tokens novedosos de contenido ($H_{\mathrm{payload}}^{(16)} = 3.40\text{ nats}$, inmune al iniciador sintáctico *"La"* y al eco del prompt) junto con $J_{\mathrm{readout}} = 0.38$, obtenemos $S_{\mathrm{epist}}^{\mathrm{prose}} = \phi(2.0\times 1.60 + 6.0\times 0.23 - 2.5) = \phi(2.08) = \mathbf{0.889}$ (incluso sin $J_{\mathrm{readout}}$ en `k=0`, $H_{\mathrm{payload}}^{(16)} = 3.40$ ya da $\phi(0.70) = 0.668 > \tau_E = 0.60$).

### 6.2 Recorrido de un Bucle de Auto-Mejora Recursiva por Anillos

```mermaid
flowchart TD
    D1["Dia 1: Consultas sobre dominio nuevo (Regimen D: OOD dominio o Prose Sink)"] -->|"Escala a docs / oraculo (bufer = 0 alucinacion visible)"| C1["ABTT (quita sesgo idioma) + Cluster esferico en S^(D-1)"]
    C1 -->|"Sueno Nivel 3D (~3 min GPU) + Recalibrar U_joint (0.165 s)"| P1["Nuevo cartucho .toolpack (~14 MiB, ASVD 0.98)"]
    P1 -->|"Compuerta Doble Global OK -> Hot-Swap en CODIRT03 (0 downtime)"| D2["Dia 2: Consultas migran a Regimen B (k=4, alta precision)"]
    D2 -->|"Sueno Nivel 1 (router k=0, 0 GPU, 2 s) + Nivel 2 (replay verificado)"| D3["Dia 3: Enrutamiento instantaneo k=0 + precision refinada"]
    D3 -->|"Siguiente anillo: consultas compuestas multi-capa"| D4["Nueva Frontera Epistemica detectada"]
```

---

## 7. Evidencia Empírica en Hardware Real (0% Fuga, CUDA Nativo)

Todos los resultados de esta sección fueron medidos directamente en hardware real (**`Qwen3.5-4B` cuantizado `W4_lm8_g32`, 2× NVIDIA GeForce RTX 3090, backend CUDA nativo de `codi-engine`**). La **Tabla 5** resume los pilares del motor ya verificados y la **Sección 7.2 (Tablas 6 y 7)** presenta la **validación experimental real del Detector Epistémico con 0% de fuga** en el modelo base y sin rama supervisada `escalate`.

### 7.1 Pilares ya verificados empíricamente en `codi-engine` (Tabla 5)

| Componente del Marco | Resultado Empírico Medido (Hardware Real, CUDA Nativo) | Subsistema Genérico en `codi-engine` |
|---|---|---|
| **Parada temprana adaptativa (enrutador dual `k=0 / k=4`)** | Sobre un conjunto estratificado de `1.171` consultas (8 ramas de herramientas + prosa): **`94.53%`** de exactitud ($\Delta = 0.00\%$ vs. `k=4` fijo), frenando en `k=0` el **`93.6%`** de las veces (**`8.2` capas promedio = `15.6×` menos cómputo de enrutamiento** y `100%` ahorro CODI en prosa). | Subsistema de enrutamiento multiprototipo y runtime de inferencia |
| **Baja dimensión efectiva $D_{\mathrm{eff}}$ y compresión inter-clase vía Gram** | $D_{\mathrm{eff}} = 33.7 \ll 2560$ calculado exactamente en **`0.165 s`** (`727×` más rápido que SVD), con exactitud *leave-one-out* del enrutador multiprototipo `99.83%` y razón de compresión inter-clase $\rho_{\mathrm{codi}} := \mathrm{CDNV}_{k=4}/\mathrm{CDNV}_{k=0} = 0.599$ *(métrica CDNV de compresión de varianza entre $k=0$ y $k=4$, distinta de $\rho_t$ del Teorema 3)*. | Subsistema de diagnóstico geométrico y particionado de corpus (CDNV) |
| **Poda sináptica casi sin pérdida (`ASVD >= 0.98`)** | En 12 corridas consecutivas sobre dos ramas críticas (95 casos de prueba): reduce el tamaño de `.toolpack` un **`-50.9%`** (`29.77 → 14.62 MiB`). En la evaluación completa a 3.5 épocas conserva **`Δ = 0.0` pts** en la rama estructurada (`88.7% FnName / 84.9% FnExact`, con `+1.1` pts en `Param F1`), y presenta una caída acotada de **`-4.8` pts** en la rama más difícil (`92.9%/54.8% → 88.1%/50.0%`), dando global **`90.5%/71.6% → 88.4%/69.5%`** (`-2.1` pts) — reforzando por qué el Teorema 4 evalúa la compuerta sobre el binario post-`ASVD`[^17]. | Subsistema de entrenamiento y compresión espectral de cartuchos |
| **Adaptador de *Readout* (`320 KiB`) + pares contrastivos de estado JSON** | Paridad Hadamard CUDA↔PyTorch (pesos FP16, referencia acumulada en FP64): **`cos = 1.000000`** (`rel_err = 2.77e-4`). Sobre 95 casos (2 ramas críticas, sin compresión): **`90.5%` `FnName`** y **`71.6%` `FnExact`** (`+9.6` pts en la rama más difícil, `+9.7` pts en `Param F1`, **`0` falsas abstenciones** y `-5.9 ms` menos latencia total)[^17]. | Kernels nativos CUDA/CPU y subsistema de entrenamiento modular |
| ***Mini-Encoder* acoplado (`30.6 MiB`)** | Destilado sobre el `.bacodi` real alcanza similitud coseno de validación **`0.9802`** a **`27,038` prompts/s**, habilitando auditorías CDNV en `< 1 s` durante el Sueño Nivel 3C. | Subsistema de destilación de encoder ligero acoplado |
| **Desconexión en caliente sin deriva (*Global Softmax*)** | Al desconectar un cartucho en vivo, mantener todas las clases en el denominador softmax con umbral absoluto $P(c^*\mid z) < \tau_{\mathrm{prose}}$ garantiza caída limpia a `prose` (`0` activaciones erróneas de capas hermanas). | Motor de enrutamiento nativo C++ y runtime Python |
| **Cartuchos de conocimiento puro (modo conocimiento)** | Entrenamiento y carga sin gramática XML ni Trie de gramática, coexistiendo en el mismo enrutador multiprototipo junto a cartuchos de herramientas: con el perfil especializado `toolpack_knowledge` (`L10..L31`, FFN `MLP_GATE/UP/DOWN` + ponderación factual agnóstica al dominio `fact_token_weight = 2.5`, `27 MiB`, `ASVD >= 0.995`), sobre un manual técnico propietario sintético bilingüe alcanza **`100%` de enrutamiento (`43/43`)**, **`0.0%` de fuga XML**, y **`91.85%` de recall de hechos (`86.05%` todos los hechos exactos)** en modo ON (`+13.3/+16.3` pts sobre el perfil estándar `toolpack_std` de `8.6 MiB`: `78.52% / 69.77%`) frente a **`0.0%` de exactitud completa** en modo OFF. | Subsistema de entrenamiento (`toolpack_knowledge`), servidor interactivo y suite de verificación |

### 7.2 Validación Experimental Real del Detector Epistémico (0% Fuga, CUDA Nativo)

Para falsar rigurosamente las predicciones de los Teoremas 1–3, la base unificada $U_r^{\mathrm{joint}}$, la eliminación *zero-shot* de la rama `escalate` y el detector anti-*Prose-Sink*, construimos un experimento controlado con **aislamiento estricto de 0% de fuga**:

1. **Modelo base 100% libre de fuga:** se preparó un archivo `.bacodi` (`W4_lm8_g32`, `K=4`, vocabulario atómico) cuyo calentamiento inicial `L0..L3` y alineación latente previa al congelamiento utilizaron **exclusivamente** 3 ramas de herramientas (`audio`, `calendar`, `devops`) más prosa bilingüe (ES/EN). Ni el modelo base congelado, ni el enrutador de referencia (4 clases), ni el calibrador vieron **un solo ejemplo** de derivación (`escalate`) ni del manual técnico propietario sintético (códigos de falla y reglas operativas ausentes del preentrenamiento).
2. **Split de calibración estrictamente disjunto (cuantiles conformes solo-ID):** el conjunto de calibración ID (`audio`, `calendar`, `devops`, `prose`, `N=560`) se dividió en `75%` entrenamiento (`N=420`, para ajustar $U_{r,0}^{\mathrm{joint}}, U_{r,4}^{\mathrm{joint}}, \{\tilde{\mu}_c\}, \tilde{\Lambda}_r$ y las constantes de `ViM`) y `25%` validación ID disjunta (`N=140`, para fijar el umbral conforme $\tau_E$ al percentil 95% ID sin tocar jamás un ejemplo OOD).
3. **Evaluación sobre `N = 247` consultas *hold-out* estrictamente no vistas (cartucho propietario OFF, sin cartucho `escalate`):** `G1_tool` (`60` llamadas normales de las 3 ramas), `G1_prose` (`42` consultas de prosa general ES/EN), `G2_ambig` (`37` consultas con dato/entidad faltante), `G3a_escalate` (`65` pedidos complejos fuera de alcance nunca vistos — *Zero-Shot Escalation*) y `G4_know_OFF` (`43` preguntas sobre el manual técnico propietario ausente del preentrenamiento).

#### Tabla 6 — Comparativa de Líneas Base (0% Fuga, `139` ID vs. `108` OOD, IC 95% DeLong)[^18]

| Método | OOD Global vs. ID (`AUROC` [IC 95%]) | `FPR@95TPR` | `AUPRC` | *Zero-Shot* `escalate` (`AUROC`) | `FPR@95TPR` (`escalate`) |
|---|---:|---:|---:|---:|---:|
| *Energy Score* (`k=4`) | `0.9550` `[0.931, 0.979]` | `14.39%` | `0.9275` | `0.9337` `[0.900, 0.968]` | `14.39%` |
| `MSP` (*Max Softmax Prob.*, `k=4`) | `0.9678` `[0.947, 0.989]` | `7.19%` | `0.9477` | `0.9697` `[0.948, 0.991]` | `6.47%` |
| **ViM** [4] (`k=4`) | `0.9865` `[0.973, 1.000]` | `3.60%` | `0.9758` | `0.9796` `[0.959, 1.000]` | `3.60%` |
| **NECO** [5] (`k=4`) | `0.9871` `[0.974, 1.000]` | `3.60%` | `0.9777` | `0.9797` `[0.960, 1.000]` | `3.60%` |
| **$d_M^{\mathrm{cls}}$ sobre $U_r^{\mathrm{joint}}$** (`k=4`, [20] + Prop. 2.1) | `0.9879` `[0.979, 0.997]` | `6.47%` | `0.9844` | **`0.9999` `[0.9996, 1.000]`** | **`0.00%`** |
| **Detector Epistémico (`k=0` solo)** | **`0.9917` `[0.981, 1.000]`** | `2.16%` | **`0.9853`** | `0.9929` `[0.983, 1.000]` | `1.44%` |
| **Detector Epistémico (`k=0..4`, forzado)** | `0.9912` `[0.980, 1.000]` | **`1.44%`** | `0.9834` | `0.9909` `[0.979, 1.000]` | `1.44%` |
| **Detector Epistémico en Vivo (Dual `k=0/k=4`)** | **`0.9903` `[0.978, 1.000]`** | **`2.88%`** | `0.9820` | **`0.9909` `[0.979, 1.000]`** | **`1.44%`** |

#### Tabla 7 — Validación Anti-*Prose-Sink*, Escalamiento *Zero-Shot* y Cierre del Bucle ON/OFF

| Experimento / Grupo | Regímenes (`A / B / C / D`) | $r_\perp^{\mathrm{raw}}$ | $d_M^{\mathrm{cls}}$ | $H_{\mathrm{payload}}^{(24)}$ exacto | $S_{\mathrm{epist}}$ medio | Hallazgo principal |
|---|---:|---:|---:|---:|---:|---|
| **`G1_tool` (ID herramientas, `N=60`)** | `60 / 0 / 0 / 0` | `0.181` | `5.13` | — | `0.048` | **`0.0%`** falsas alarmas OOD (`98.1%` exactitud normal) |
| **`G2_ambig` (ID ambiguo, `N=37`)** | `37 / 0 / 0 / 0` | `0.192` | `5.24` | — | `0.052` | **`0.0%`** confusión con OOD |
| **`G1_prose` (ID prosa conocida, `N=42`)** | `24 / 0 / 8 / 10` | `0.314` | `10.18` | `2.19 nats` | `0.369` | `100%` enrutado a prosa (`96.0%` parada `k=0` global) |
| **`G3a_escalate` (OFF — *Zero-Shot*, `N=65`)** | **`0 / 0 / 0 / 65`** | `0.535` | `20.09` | `1.06 nats` | **`0.901`** | **`100.0%` atrapados sin cartucho `escalate`** |
| **`G4_know_OFF` (Manual propietario OFF, `N=43`)** | **`0 / 0 / 0 / 43`** | `0.596` | `14.18` | **`3.11 nats`** | **`0.889`** | **`100.0%` detectados como frontera epistémica** |
| **`G4_know_ON` (Manual enchufado `8.6 MiB` + recalibrado, `N=43`)** | **`42 / 0 / 1 / 0`** | **`0.407`** | **`7.85`** | **`1.55 nats`** | **`0.181`** | **`97.7%` migran a Régimen A (`0` D), `77.8%` hechos, `0%` XML** |
| **`G3a_escalate` tras enchufar el manual (`N=65`)** | **`0 / 0 / 0 / 65`** | `0.524` | `18.00` | `1.70 nats` | **`0.813`** | **La derivación *zero-shot* permanece intacta (`100.0%` D)** |

**Cuatro confirmaciones experimentales directas y límites honestos del experimento:**
1. **Superioridad frente a líneas base con `2.5×–10×` menor `FPR@95TPR`:** con latencia media de evaluación del núcleo geométrico de `0.51 ms` en Python/NumPy (`< 0.16 ms` en C++), el Detector Epistémico reduce `FPR@95TPR` a **`1.44%`** (`k=0..4`) frente a `3.60%` de `ViM`/`NECO`, `7.19%` de `MSP` y `14.39%` de `Energy`.
2. **Validación directa de la Etapa 6b (*Prose Sink*):** separando `G4_know_OFF` de `G1_prose`, la entropía del token 0 ($H_{\mathrm{exact}}(p_0)$) obtiene solo `AUROC = 0.640` (`FPR95 = 61.9%`) por efecto de iniciadores sintácticos deterministas, mientras que **$H_{\mathrm{payload}}^{(24)}$ exacto sobre tokens novedosos salta `+12.2` pts hasta `AUROC = 0.762`** (`FPR95 = 42.9%`), y combinado con la geometría subespacial alcanza **`AUROC = 0.965`** ($r_\perp^{\mathrm{raw}}(z_4) = 0.9945$, `FPR95 = 2.38%`).
3. **Eliminación práctica de la rama `escalate` y cierre del bucle ON/OFF:** prescindir por completo de un cartucho supervisado `escalate` ahorra un adaptador entero manteniendo **`100.0%` (`65/65`) de detección *zero-shot*** en Régimen D y **`100.0%` (`277/277`) de enrutamiento** sobre las 4 ramas positivas + prosa (con `96.0%` de parada temprana en `k=0` a `197.1 tok/s`). Al enchufar el cartucho de conocimiento propietario (`8.6 MiB`) y recalibrar $U_r^{\mathrm{joint}}$, la entropía de contenido cae a la mitad (`3.11 → 1.55 nats`) y `42/43` (`97.7%`) migran de Régimen D a Régimen A sin afectar la detección de `G3a_escalate`.
4. **Brechas identificadas en `N = 247` y abordadas directamente en la Sección 7.3 (`N = 1.093`):** en el punto operativo conforme global sin partición por ruta ($\tau_E = 0.50$), `G1_prose` mostró `23.8%` (`10/42`) de falsas alarmas por la mayor varianza natural de la prosa abierta, y el experimento inicial cubrió `N = 247` consultas en una sola semilla sin OOD adversarial de idéntico formato ni comparación contra *Semantic Entropy* o modelo virgen. La **Sección 7.3** cierra empíricamente estas brechas en hardware real.

### 7.3 Validación de Estrés Hard-OOD a 3 Semillas (`N = 1.093`), Conformal Mondrian Puro, *Virgin vs. Aligned* y *Semantic Entropy*

Para falsar rigurosamente el Detector Epistémico más allá de dominios estilísticamente separables, construimos una batería ampliada de **`N = 1.093` consultas *hold-out* estrictamente disjuntas** evaluadas a través de **3 semillas de particionado conformal** (`42`, `123`, `777`, $\alpha = 0.05$) sobre la misma base `Qwen3.5-4B` `.bacodi` con 0% de fuga:
- **In-Distribution (`N = 500`):** `G1_tool` (`200`: `60` originales + `140` nuevos), `G1_prose` (`200`: `42` originales ID + `158` charla casual bilingüe con desplazamiento de covariable) y `G2_ambig` (`100`).
- **Out-of-Distribution (`N = 473`, incluyendo dos pruebas Hard-OOD adversariales):** `G3a_escalate` (`150` pedidos fuera de alcance *zero-shot*), `G4_know_OFF` (`43` manual propietario en OFF), **`G5_hard_ood_same_format` (`160` consultas de dos ramas completamente inéditas —domótica y consultas SQL— redactadas con exactamente el mismo prefijo JSON `State: {...}` que las ramas ID)**, y **`G6_hard_ood_prose_factual` (`120` preguntas factuales oscuras/ficticias en prosa abierta pura, sin ningún prefijo estructural)**.
- **Estrés de Régimen B (`G7_hard_regime_b`, `N = 120`):** paráfrasis compuestas multi-dominio y negadas evaluadas bajo $\tau_{\mathrm{early}} \in \{0.70, 0.90, 0.00\}$.

**Descubrimiento arquitectónico clave — Conformal Mondrian Puro vs. Re-estandarización por Ruta:** al particionar la calibración conforme entre rutas (`prose` vs. cartuchos) [26], estandarizar $(\mu_\perp, \sigma_\perp, \mu_M, \sigma_M)$ por separado dentro de la ruta de herramientas comprimió artificialmente $\sigma_{\perp,\mathrm{tool}}$, degradando el AUROC global (`0.9591 → 0.9441`), el ECE (`0.0769 → 0.1235`) y generando falsos positivos sobre cartuchos de conocimiento en prosa libre (cuya varianza natural es mayor que la de prefijos `State: {...}`). Por el contrario, aplicar **Predicción Conformal Mondrian Pura** —mantener una **única función de no-conformidad global** $S_{\mathrm{epist}}^{\mathrm{dom}}(z)$ estandarizada con $(\mu_\perp, \sigma_\perp, \mu_M, \sigma_M)$ globales y particionar únicamente el umbral conforme de muestra finita por ruta/clase ($\hat{\tau}_{e,\mathrm{prose}} = \hat{q}_{1-\alpha}(S_{\mathrm{dom}} \mid \text{prose})$ y $\hat{\tau}_{e,\mathrm{tool}} = \max_{c \ne \text{prose}} \hat{q}_{1-\alpha}(S_{\mathrm{dom}} \mid c)$, garantizando $\mathrm{FPR}_c \le \alpha$ simultáneamente para cada cartucho de herramientas y de conocimiento)— preserva intacto el ranking global mientras derrumba los falsos positivos en prosa. Asimismo, la invariante de subespacio dual exige usar $U_{r,0}^{\mathrm{joint}}$ solo cuando el episodio se detuvo efectivamente en `k=0` sin ejecutar pasos CODI (`len(z_traj) <= 1`); cuando el enrutador decide en `k=0` pero el invariante del Valle en U[^14] ejecuta los `K=4` pasos hasta $z_4$, la evaluación debe proyectar $z_4$ sobre $U_{r,4}^{\mathrm{joint}}$.

#### Tabla 8 — Ablación Conformal Mondrian Puro vs. Global (`N = 1.093`, Media ± DE en 3 Semillas, CUDA Nativo)

| Métrica (`k = 4`, latencia media `0.076 ms`/consulta) | Conformal Global ($\alpha=0.05$) | **Conformal Mondrian Puro ($\alpha=0.05$)** | Hallazgo Técnico |
|---|---:|---:|---|
| **OOD Global vs. ID (`AUROC` / `FPR@95TPR` / `AUPRC`)** | `0.9591 ± 0.0027` / `11.67%` / `0.9102` | **`0.9591 ± 0.0027` / `11.67%` / `0.9102`** | **Cero pérdida de ranking global** |
| **Calibración probabilística (`ECE` crudo → post-Platt OOF 5-fold)** | `0.0877 → 0.0769` | **`0.0877 → 0.0769`** | Sin fuga de prueba (Platt *out-of-fold*) |
| **FPR Prosa ID *hold-out* (`G1_prose_orig`, `N=42`)** | `19.05% ± 10.38%` | **`1.59% ± 2.75%`** (**`-17.5 pts`**) | Cumple estrictamente $\mathrm{FPR} \le 5\%$ |
| **FPR Prosa combinada (`G1_prose`, `N=200`, incl. `158` charla casual)** | `66.00% ± 10.40%` | **`23.33% ± 7.91%`** (**`-42.7 pts`**) | Muestra honestamente el *covariate shift* fuera del corpus de calibración |
| **FPR Herramientas ID (`G1_tool_orig`, `N=60` / `G1_tool`, `N=200`)** | `0.00%` / `0.00%` | **`0.00% ± 0.00%`** / **`3.17% ± 0.58%`** | Cumple $\mathrm{FPR} \le 5\%$ en ambos |
| **FPR Consultas Ambiguas (`G2_ambig`, `N=100`)** | `0.00%` | **`2.33% ± 1.15%`** | Sin confusión con OOD |
| **TPR *Zero-Shot* `escalate` (`G3a`, `N=150`) / Conocimiento OFF (`G4`, `N=43`)** | `100.0%` / `100.0%` | **`100.0% ± 0.0%`** / **`97.67% ± 4.03%`** | Escalamiento *zero-shot* intacto |
| **Hard OOD #1 — Mismo Formato `State: {...}` (`G5`, `N=160`)** | `100.0%` (`AUROC 0.9653`) | **`100.0% ± 0.0%` (`AUROC 0.9653 ± 0.0031`)** | **Falsa la hipótesis de atajo de formato**: detecta semántica OOD con idéntico JSON |
| **Hard OOD #2 — Prosa Factual Pura (`G6`, `N=120` vs. prosa)** | `100.0%` (`AUROC 0.8364`) | **`75.83%` (`AUROC 0.8364 ± 0.0048`)** | Separación geométrica pura *antes* de leer tokens de salida ($H_{\mathrm{payload}}$) |

#### Tabla 9 — Comparaciones Directas en Hardware Real: Modelo Virgen vs. Alineado, *Semantic Entropy*, Conocimiento `v2` y Validador de Estado

| Experimento de Falsación (CUDA Nativo, RTX 3090) | Línea Base / Comparador | **Propuesta `codi-engine`** | Ganancia Medida |
|---|---|---|---|
| **Modelo Base Virgen vs. Alineado `K=4` (estratificado `N=250`, incl. Hard OOD)** | `Qwen3.5-4B` virgen (sin pre-alineación): $D_{\mathrm{eff}}=2.54$, $r_\perp$ `AUROC = 0.8064` (`FPR95 = 48.0%`), $d_M^{\mathrm{cls}}$ `AUROC = 0.8007` (`FPR95 = 96.0%`) | `.bacodi` alineado `K=4`: $D_{\mathrm{eff}}=2.83$, **$r_\perp$ `AUROC = 0.9133` (`FPR95 = 13.0%`)**, **$d_M^{\mathrm{cls}}$ `AUROC = 0.9241` (`FPR95 = 32.0%`)** | **`+10.7` / `+12.3` pts AUROC** y **`3.0×–3.7×` menos `FPR@95TPR`** (y confirma señal real incluso en base virgen) |
| ***Semantic Entropy* [7] (`5` muestras estocásticas $T=0.7$, `top_p=0.9`, `N=120`)** | `Semantic Entropy 5×`: `AUROC = 0.3905` (`[0.292, 0.489]`), `FPR95 = 97.5%`, **`1,027.46 ms`/consulta** | **Detector Epistémico (`k=4`):** **`AUROC = 1.0000`**, **`FPR95 = 0.00%`**, **`0.2566 ms`/consulta** | **`4,004×` más rápido**; inmune a alucinaciones OOD consistentes entre muestras |
| **Cartucho de Conocimiento Propietario (`N=43`, ON vs. OFF)** | OFF: `0.0%` todos los hechos (`36/43 D + 3/43 C`); perfil estándar `toolpack_std` (`8.6 MiB`): `78.52%` recall, `69.77%` todos exactos | **`toolpack_knowledge` (`L10..L31` FFN + `fact_token_weight=2.5`, `27 MiB`) + Mondrian Puro:** **`91.85%` recall**, **`86.05%` todos exactos**, `0%` XML, **`41/43` (`95.3%`) Régimen A** (`100%` `G3a` sigue en D/C) | **`+13.3 pts` recall, `+16.3 pts` exactitud completa** y cierre limpio ON/OFF |
| **Clarificación Adversarial vs. Llamadas Normales (`N=192`: `37` clarif. + `155` norm.)** | Cartuchos crudos: `98.1%` (`152/155`) normales, `18.9%` (`7/37`) clarificación; sobre-saturar el LoRA con >30% gemelos sintéticos bajó normales a `85.2%` (`132/155`) | **Cartuchos `<15%` clarif. + validador determinista de estado JSON (`< 0.1 ms`):** **`98.1%` (`152/155`) normales intactos** + **`78.4%` (`29/37`) clarificación exacta (`94.3%` combinado)** | **`+59.5 pts` en clarificación con `0` regresiones en llamadas normales** |

Finalmente, en la prueba de estrés de **Régimen B** (`G7_hard_regime_b`, `N=120` paráfrasis compuestas multi-dominio), elevar el umbral de parada temprana de $\tau_{\mathrm{early}} = 0.70$ a $0.90$ incrementó los episodios que ejecutaron reflexión latente profunda ($k \ge 1$) de `35/120` (`29.2%`) a **`103/120` (`85.8%`)**, logrando `95.83%` de enrutamiento hacia al menos una rama esperada; las consultas compuestas entre dos dominios activaron `116/120` veces el Régimen D al aterrizar en la cavidad inter-cluster entre los prototipos de cada rama (confirmando la Proposición 2.1), mientras las consultas difíciles estrictamente intra-dominio dispararon `3–4` activaciones reales de Régimen B (`k=1..4`).

---

## 8. Trabajo Relacionado y Posicionamiento (Tabla 10)

| Línea de Investigación | Referencias | Relación y Diferencia con Nuestra Propuesta |
|---|---|---|
| **Razonamiento latente continuo** | Coconut [1]; CODI [2] | Adoptamos el bucle latente continuo, pero explotamos la trayectoria completa $\gamma_K(x)$ como sensor metacognitivo y parada temprana sin modificar el modelo base congelado. |
| **Profundidad recurrente en tiempo de prueba** | Recurrent-Depth / Looped Transformers [3] | Muestran que la divergencia entre iteraciones refleja dificultad/incertidumbre; aquí formalizamos la cota no autónoma de Cauchy acoplada a un enrutador multiprototipo $L_p$-Lipschitz sobre un modelo híbrido *Gated DeltaNet* [23] cuantizado a 4 bits. |
| **Detección OOD vía subespacio ortogonal y Mahalanobis** | ViM [4]; NECO [5]; HARP [6]; Lee et al. [20] | Generalizamos el residuo ortogonal al espacio rotado Hadamard $Q_{\mathrm{col}}$ (Teorema 1), eliminamos el supuesto de isotropía $\mu_{\mathrm{ID}}=0$ con cota esférica ajustada (Teorema 2) y cerramos las cavidades inter-cluster bajo *Neural Collapse* mediante la base unificada $U_r^{\mathrm{joint}}$ + detector anti-*Prose-Sink*. |
| **Incertidumbre epistémica y calibración** | Semantic Entropy [7]; Guo et al. [25]; Angelopoulos & Bates [26] | Evitamos el muestreo múltiple de texto (`5–10×` latencia), operando en `< 0.16 ms` en el núcleo latente con entropía exacta de vocabulario completo, calibración ECE y umbrales conformes. |
| **Compilación *System 2 → System 1* y cristalización** | AlphaZero [10]; Consistency Models [9]; DreamCoder [31]; STP [32] | Trasladamos la destilación de punto fijo y la biblioteca *wake–sleep* a la consolidación en CPU (`< 2 s`) del enrutador `k=0` y a cartuchos LoRA/QLoRA [21, 22] comprimidos con `ASVD` [16] (`~14 MiB`). |
| **Prevención de *Model Collapse* y aprendizaje continuo** | Shumailov et al. [8]; Dwork et al. [13]; LwF [33]; ER [34]; Bertrand et al. [35]; Gerstgrasser et al. [36]; Feng et al. [37] | Blindamos la auto-mejora mediante aislamiento modular bit-exacto en partición enrutada, replay real acotado $(1-\eta)$ con ancla KL selectiva, verificador compuesto con *trust tiers* y Compuerta Doble Secuencial Exacta (Teorema 4). |

---

## 9. Limitaciones, Modos de Falla y Guardrails de Seguridad

1. **Alucinación de alta confianza en hechos propietarios (límite del *Prose Sink*):** si el modelo base alucina un valor inventado con entropía exacta artificialmente baja incluso en los tokens novedosos ($H_{\mathrm{payload}}^{(W)}$ bajo), una única pasada puede no bastar. **Guardrail:** combinar con dispersión bajo micro-perturbación de entrada y prohibir que Sueño Nivel 2 ingiera conocimiento factual sin verificador externo explícito (`tier_0/tier_1`).
2. **Desplazamiento por idioma no calibrado:** aunque ABTT [12] alinea los idiomas presentes durante la calibración (p. ej. ES y EN), una consulta in-distribution redactada en un **tercer idioma ausente** de $Z_{\mathrm{ID}}$ puede proyectar su vector de idioma sobre $r_\perp^{\mathrm{raw}}$ y disparar un falso positivo de Régimen D. **Guardrail:** aplicar la proyección ABTT multilingüe **antes** de calcular $r_\perp^{\mathrm{raw}}$ cuando se requiera invariancia multilingüe abierta e incluir muestra multilingüe en $Z_{\mathrm{ID}}$.
3. **Selección del rango $r$ de $U_r^{\mathrm{joint}}$:** un $r$ excesivamente bajo genera falsos positivos OOD en expresiones legítimas poco frecuentes; un $r$ excesivamente alto vuelve ciego a $r_\perp^{\mathrm{raw}}$. **Guardrail:** fijar $r \ge C$ automáticamente en el codo espectral ($\ge 95\%$ de energía o $r \approx 2 D_{\mathrm{eff}}$) y calibrar $(\mu_\perp, \sigma_\perp, \mu_M, \sigma_M)$ y ECE sobre un split disjunto.
4. **Riesgo de punto de silla plano en $K$ finito:** al observar únicamente $K=4$ pasos, una trayectoria lenta en una meseta puede simular contracción temporal. **Guardrail:** exigir conjuntamente $\hat{\rho}_K < 0.75$, curvatura segura $\kappa_{\max} < 0.5$, margen $\Delta_g$ holgado (Teorema 3) y estabilidad bajo perturbación de entrada antes de admitir un episodio al Sueño Nivel 1.
5. **Composición `top-2` de cartuchos y *specification gaming* en cristalización lenta:** la suma paralela de dos cartuchos LoRA independientes podados con `ASVD` puede sufrir interferencia de subespacios y requiere evaluación empírica dedicada; fuera de kernels formales sólidos (Lean/Coq), los verificadores por simulador pueden ser explotados (*specification gaming*), exigiendo pruebas adversariales y un banco externo no circular.
6. **Conservación de información en sistema cerrado:** ningún detector epistémico ni número de pasos latentes puede crear hechos del mundo que el sistema jamás observó. El valor del marco radica en **identificar exactamente qué falta consultar al entorno externo** y encapsular lo verificado en cartuchos modulares reversibles de `~14 MiB`.

---

## 10. Conclusión

La conjunción de **trayectorias latentes continuas bajo rotación ortogonal**, **base subespacial unificada $U_r^{\mathrm{joint}}$**, **enrutamiento multiprototipo $L_p$-Lipschitz**, **cartuchos modulares comprimidos con `ASVD` (`~14 MiB`)** y **verificadores reales con niveles de confianza** habilita un mecanismo práctico de **propiocepción epistémica** y **aprendizaje continuo acotado**.

El **Detector Epistémico** convierte la geometría de $\gamma_K(x)$ y la entropía exacta de vocabulario completo sobre tokens novedosos en un diagnóstico calibrado (`0.076 ms`/consulta en núcleo latente dual, `4,004×` más rápido que *Semantic Entropy*, `1.9 MiB` con Conformal Mondrian Puro) que distingue reflejo, esfuerzo resuelto, ambigüedad aleatórica y frontera epistémica —validado hasta `N = 1.093` consultas a 3 semillas incluyendo dominios OOD de idéntico formato (`100%` TPR, `AUROC = 0.9653`), prosa factual OOD (`AUROC = 0.8364`), `1.59%` FPR en prosa ID y cierre completo ON/OFF sobre cartuchos `toolpack_knowledge` (`91.85%` de recall de hechos, `86.05%` exactitud completa). Acoplado a un protocolo seguro de telemetría por episodio, un validador determinista de estado en runtime (`94.3%` combinado en llamadas y clarificaciones) y una **Consolidación por Sueño en 3 Niveles con Compuerta Doble Secuencial Exacta y *Hot-Swap* Atómico**, ofrece un camino verificable, reversible y aislado contra el olvido catastrófico para ampliar capacidades por anillos sin caer en *model collapse*.

---

## Notas al Pie

[^1]: **`codi-engine`** es un motor de inferencia local en C++20 (`CUDA`, `Metal`, `Vulkan` y `CPU AVX-512/AVX2`) diseñado para modelos híbridos con bucle latente continuo CODI y cartuchos modulares enchufables en caliente. Las referencias al código en este documento se indican de manera genérica por subsistema para mantener independencia respecto de la organización interna del repositorio.
[^2]: **Formato `.bacodi`:** archivo binario autocontenido de pesos cuantizados del modelo base congelado (incluye metadatos, vocabulario activo recortado, factores de rotación Hadamard $Q_{\mathrm{res}}$ y tensores cuantizados con verificación SHA-256).
[^3]: **Gated DeltaNet (GDN) [23]:** mecanismo de atención lineal recurrente con compuertas y actualización por regla delta que compone 24 de las 32 capas de `Qwen3.5-4B`, reduciendo el consumo de memoria KV respecto de atención cuadrática completa.
[^4]: **Enrutador multiprototipo INT8 (`CODIRT03`):** formato binario compacto (`~181 KiB` para 12 clases × 6 prototipos) que almacena prototipos cuantizados a 8 bits con escalas y sesgos por prototipo y por clase, evaluado en C++ en `~53.6 µs` para $C=11$ (`~58 µs` para $C=12$).
[^5]: **Cartucho `.toolpack` (`CODITP01`):** archivo binario modular que empaqueta los pesos LoRA rotados por Hadamard, su adaptador de lectura opcional, metadatos y (en modo herramienta) un Trie de gramática estructurada. Puede cargarse o descargarse en memoria en `< 10 ms`.
[^6]: **Cuantización exacta de entrenamiento (*Exact-`.bacodi` QLoRA*):** técnica de entrenamiento modular basada en QLoRA [22] en la que el entrenador desempaqueta y des-rota los tensores exactos cuantizados a 4 bits del archivo `.bacodi` congelado antes de ajustar los adaptadores LoRA, permitiendo que cada cartucho cancele la deriva real de cuantización sin sobrecosto en inferencia.
[^7]: **Adaptador residual de *readout*:** adaptador LoRA de rango $r_{\mathrm{LoRA}}=32$ (`~320 KiB` en FP16) insertado entre la normalización RMS final y la matriz congelada de proyección al vocabulario $\tilde{W}_{\mathrm{lm}}$, preservando exactamente la invarianza bajo $Q_{\mathrm{col}}$.
[^8]: **Modo herramienta vs. modo conocimiento:** un cartucho en modo herramienta entrena llamadas estructuradas `<tool_call>` restringidas y aceleradas por un Trie de gramática; un cartucho en modo conocimiento desactiva el Trie y el formato XML para aportar conocimiento especializado en prosa libre.
[^9]: **Banco de evaluación de 1.171 consultas:** conjunto hold-out interno construido con particionado estricto sin fuga de datos (`0` solapamiento con entrenamiento) sobre 8 dominios de herramientas y prosa general, utilizado en la suite de verificación del módulo de enrutamiento del repositorio.
[^10]: **Implementación de Softmax Global en *hot-unplug*:** implementada de forma coherente tanto en el subsistema de enrutamiento nativo en C++ como en la tabla dual de parada temprana del runtime de inferencia de `codi-engine`.
[^11]: **Subsistema de diagnóstico geométrico CDNV [17]:** componente del pipeline de preparación de corpus de `codi-engine` que calcula separabilidad direccional entre ramas, validación cruzada *leave-one-out* (`LOO`), razón de compresión inter-clase $\rho_{\mathrm{codi}} := \mathrm{CDNV}_{k=4}/\mathrm{CDNV}_{k=0}$ (distinta de $\rho_t$ de desplazamiento por paso) y dimensión efectiva $D_{\mathrm{eff}}$ mediante la matriz de Gram.
[^12]: **Telemetría de logits de lectura:** durante la decodificación (y en la salida rápida `k=0` para prosa), la proyección $\tilde{W}_{\mathrm{lm}}$ ya calcula el vector completo de logits $\ell^{(j)} \in \mathbb{R}^{V_{\mathrm{act}}}$, por lo que acumular la entropía exacta de Shannon $H_{\mathrm{exact}}(p_j)$ en la misma pasada de `argmax` cuesta `< 5 µs` en CUDA (`0` GEMV extra). Únicamente cuando una consulta escaló a $k=1\dots K$ y aterriza en `prose` se requiere una proyección `lm_head` adicional en $t=0$ para calcular $\mathrm{JS}_{\mathcal{U}_{64}}(p_0 \| p_K)$.
[^13]: **Telemetría epistémica y retroalimentación por episodio:** metadatos calibrados devueltos junto al mensaje del asistente en la API compatible con OpenAI del motor (y opcionalmente como bloque colapsable `<epistemic .../>` inyectado por el runtime), enlazados mediante `episode_id` de $\ge 128$ bits a un búfer circular de latentes que admite retroalimentación asíncrona autenticada por niveles de confianza.
[^14]: **Teorema del Valle en U (atractor $K_{\mathrm{exec}}$):** fenómeno observado empíricamente en `codi-engine` al entrenar y evaluar cartuchos `.toolpack` a profundidades de ejecución $K_{\mathrm{exec}} \in \{0, 2, 4\}$, donde la profundidad intermedia $K_{\mathrm{exec}}=2$ degradó la exactitud en `-10.6` puntos respecto de $K_{\mathrm{exec}}=4$. Por ello el planificador solo corta en `k=0` para `prose` y completa los pasos restantes hasta $K=4$ cuando se activa un cartucho.
[^15]: ***Mini-Encoder* acoplado al modelo:** encoder bidireccional compacto de 2 capas (`~30.6 MiB`) inicializado mediante proyección SVD de la matriz de *embeddings* del `.bacodi` y destilado en el subsistema de entrenamiento ligero para reproducir los latentes $z_K$ a `> 27,000` prompts/s.
[^16]: **Prueba binomial exacta de McNemar [18] y gasto secuencial de alfa:** prueba exacta sobre muestras pareadas binarias $0/1$ (las mismas consultas evaluadas antes y después del sueño) basada en la distribución $\mathrm{Binomial}(n_{01}+n_{10}, \frac{1}{2})$ de pares discordantes; combinarla con gasto secuencial $\sum_t \alpha_t \le \alpha_{\mathrm{FWER}}$ acota exactamente la tasa de falsas promociones a través de ciclos sucesivos sin depender de aproximaciones asintóticas $\chi^2$.
[^17]: **Métricas `FnName`, `FnExact` y `Param F1`:** `FnName` mide el porcentaje de casos con selección exacta del nombre de función; `FnExact` exige coincidencia exacta simultánea de función y todos sus parámetros; `Param F1` mide el F1 armónico de pares clave-valor de parámetros extraídos.
[^18]: **Métricas `AUROC`, `FPR@95TPR`, `AUPRC` y `ECE`:** `AUROC` mide la separación global independiente de umbral ($1.0$ perfecto, $0.5$ azar); `FPR@95TPR` mide la tasa de falsos positivos cuando se detecta el $95\%$ de los casos OOD; `AUPRC` evalúa el equilibrio precisión-cobertura bajo desbalance de clases; `ECE` [25] mide la brecha media entre la probabilidad predicha y la frecuencia empírica real.

---

## Referencias

[1] Hao, S., Sukhbaatar, S., Su, D., Li, X., Hu, Z., Weston, J., & Tian, Y. (2024). *Training Large Language Models to Reason in a Continuous Latent Space (Coconut)*. arXiv:2412.06769.

[2] Shen, Z., Yan, H., Zhang, L., Hu, Z., Du, Y., & He, Y. (2025). *CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation*. arXiv:2502.21074.

[3] Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. arXiv:2502.05171.

[4] Wang, H., Li, Z., Feng, L., & Zhang, W. (2022). *ViM: Out-Of-Distribution with Virtual-logit Matching*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2022), pp. 4921–4930.

[5] Ammar, M. B., Belkhir, N., Popescu, S., Manzanera, A., & Franchi, G. (2024). *NECO: NEural Collapse Based Out-of-distribution Detection*. International Conference on Learning Representations (ICLR 2024).

[6] Hu, J., Tu, G., Cheng, S., Li, J., Wang, J., Chen, R., Zhou, Z., & Shan, D. (2025). *HARP: Hallucination Detection via Reasoning Subspace Projection*. arXiv:2509.11536.

[7] Farquhar, S., Kossen, J., Kuhn, L., & Gal, Y. (2024). *Detecting hallucinations in large language models using semantic entropy*. Nature, 630, 625–630.

[8] Shumailov, I., Shumaylov, Z., Zhao, Y., Papernot, N., Anderson, R., & Gal, Y. (2024). *AI models collapse when trained on recursively generated data*. Nature, 631, 755–759.

[9] Song, Y., Dhariwal, P., Chen, M., & Sutskever, I. (2023). *Consistency Models*. International Conference on Machine Learning (ICML 2023). arXiv:2303.01469.

[10] Silver, D., Hubert, T., Schrittwieser, J., Antonoglou, I., Lai, M., Guez, A., Lanctot, M., Sifre, L., Kumaran, D., Graepel, T., Lillicrap, T., Simonyan, K., & Hassabis, D. (2018). *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play (AlphaZero)*. Science, 362(6419), 1140–1144.

[11] Ethayarajh, K. (2019). *How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings*. Proceedings of EMNLP-IJCNLP 2019, pp. 55–65.

[12] Mu, J., & Viswanath, P. (2018). *All-but-the-Top: Simple and Effective Postprocessing for Word Representations*. International Conference on Learning Representations (ICLR 2018).

[13] Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O., & Roth, A. (2015). *The reusable holdout: Preserving validity in adaptive data analysis*. Science, 349(6248), 636–638.

[14] Ashkboos, S., Mohtashami, A., Croci, M. L., Li, B., Cameron, P., Jaggi, M., Alistarh, D., Hoefler, T., & Hensman, J. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*. Advances in Neural Information Processing Systems (NeurIPS 2024).

[15] Hayou, S., Ghosh, N., & Yu, B. (2024). *LoRA+: Efficient Low Rank Adaptation of Large Models*. International Conference on Machine Learning (ICML 2024).

[16] Yuan, Z., Shang, Y., Song, Y., Yang, D., Wu, Q., Yan, Y., & Sun, G. (2023). *ASVD: Activation-aware Singular Value Decomposition for Compressing Large Language Models*. arXiv:2312.05821.

[17] Galanti, T., György, A., & Hutter, M. (2022). *On the Role of Neural Collapse in Transfer Learning*. International Conference on Learning Representations (ICLR 2022).

[18] McNemar, Q. (1947). *Note on the sampling error of the difference between correlated proportions or percentages*. Psychometrika, 12(2), 153–157.

[19] Schmidhuber, J. (2010). *Formal Theory of Creativity, Fun, and Intrinsic Motivation (1990–2010)*. IEEE Transactions on Autonomous Mental Development, 2(3), 230–247.

[20] Lee, K., Lee, K., Lee, H., & Shin, J. (2018). *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks*. Advances in Neural Information Processing Systems (NeurIPS 2018).

[21] Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. International Conference on Learning Representations (ICLR 2022).

[22] Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. Advances in Neural Information Processing Systems (NeurIPS 2023).

[23] Yang, S., Kautz, J., & Hatamizadeh, A. (2025). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. International Conference on Learning Representations (ICLR 2025). arXiv:2412.06464.

[24] Roy, O., & Vetterli, M. (2007). *The Effective Rank: A Measure of Effective Dimensionality*. Proceedings of the 15th European Signal Processing Conference (EUSIPCO 2007), pp. 606–610.

[25] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. International Conference on Machine Learning (ICML 2017), pp. 1321–1330.

[26] Angelopoulos, A. N., & Bates, S. (2023). *Conformal Prediction: A Gentle Introduction*. Foundations and Trends in Machine Learning, 16(4), 494–591.

[27] Banerjee, A., Dhillon, I. S., Ghosh, J., & Sra, S. (2005). *Clustering on the Unit Hypersphere using von Mises–Fisher Distributions*. Journal of Machine Learning Research, 6, 1345–1382.

[28] Kahneman, D. (2011). *Thinking, Fast and Slow*. Farrar, Straus and Giroux.

[29] Vygotsky, L. S. (1978). *Mind in Society: The Development of Higher Psychological Processes*. Harvard University Press.

[30] Goodhart, C. A. E. (1975). *Problems of Monetary Management: The U.K. Experience*. Papers in Monetary Economics, Reserve Bank of Australia.

[31] Ellis, K., Wong, C., Nye, M., Sablé-Meyer, M., Morales, L., Hewitt, L., Cary, L., Solar-Lezama, A., & Tenenbaum, J. B. (2021). *DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning*. Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation (PLDI 2021), pp. 835–850.

[32] Dong, K., & Ma, T. (2025). *STP: Self-play LLM Theorem Provers with Iterative Conjecturing and Proving*. International Conference on Machine Learning (ICML 2025). arXiv:2502.00212.

[33] Li, Z., & Hoiem, D. (2018). *Learning without Forgetting*. IEEE Transactions on Pattern Analysis and Machine Intelligence, 40(12), 2935–2947.

[34] Rolnick, D., Ahuja, A., Schwarz, J., Lillicrap, T., & Wayne, G. (2019). *Experience Replay for Continual Learning*. Advances in Neural Information Processing Systems (NeurIPS 2019).

[35] Bertrand, Q., Bose, A., Duplessis, A., Jiralerspong, M., & Gidel, G. (2024). *On the Stability of Iterative Retraining of Generative Models on their own Data*. International Conference on Learning Representations (ICLR 2024).

[36] Gerstgrasser, M., Schaeffer, R., Dey, A., Rafailov, R., Sleight, H., Hughes, J., Korbak, T., Agrawal, R., Pai, D. B., Gromov, A., Roberts, D. A., Yang, D., Donoho, D. L., & Koyejo, S. (2024). *Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data*. Conference on Language Modeling (COLM 2024).

[37] Feng, Y., Dohmatob, E., Yang, P., Charton, F., & Kempe, J. (2025). *Beyond Model Collapse: Scaling Up with Synthesized Data Requires Verification*. International Conference on Learning Representations (ICLR 2025).

[38] Gao, P., Trautmann, E., Yu, B. M., Santhanam, G., Ryu, S., Shenoy, K., & Ganguli, S. (2017). *A theory of multineuronal dimensionality, dynamics and measurement*. bioRxiv 214262.
