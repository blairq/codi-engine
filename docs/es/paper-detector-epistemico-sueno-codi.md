# Detección Epistémica en Trayectorias Latentes y Consolidación Modular por Sueño: Hacia un Aprendizaje Continuo Acotado en Arquitecturas CODI

**Autor:** Jorge Ortega (`ortegajorge@gmail.com`) — Proyecto `codi-engine`  
**Fecha:** Diciembre 2026 (Versión 2 — Edición Revisada y Autocontenida)  
**Tipo de documento:** Preprint Técnico / Especificación Matemática y Arquitectónica  
**Código de referencia:** Arquitectura modular implementada en el repositorio `codi-engine` (referenciada de forma genérica por subsistema)

---

## Resumen (*Abstract*)

Los modelos de lenguaje grandes (LLMs) desplegados en producción sufren tres limitaciones estructurales cuando se intenta dotarlos de aprendizaje continuo o auto-mejora: (i) **ceguera epistémica** —emiten alucinaciones con alta confianza sobre dominios fuera de distribución (*Out-of-Distribution*, OOD) porque las decisiones convencionales solo inspeccionan probabilidades superficiales de salida—; (ii) **olvido catastrófico (*catastrophic forgetting*)** al modificar pesos monolíticos; y (iii) **colapso de modelo (*model collapse*)** cuando se re-entrenan recursivamente sobre salidas propias sin verificación externa [8].

En este trabajo presentamos un marco matemático y arquitectónico que aprovecha la geometría dinámica de las **trayectorias de razonamiento latente continuo** $\gamma_K(x) = (z_0, z_1, \dots, z_K) \in (\mathbb{S}^{D-1})^{K+1}$ producidas por un modelo base congelado con pasos **CODI** (*Continuous Chain-of-Thought via Self-Distillation*) [2] bajo rotación ortogonal de Hadamard $Q_{\mathrm{res}} \in O(D)$ [14] y enrutamiento multiprototipo modular. Definimos el **Detector Epistémico**, un operador de complejidad $O((r + CM)D)$ (`< 0.08 ms`, ejecutado *antes de decodificar la respuesta*, invariante al tokenizador en su núcleo geométrico y casi independiente del idioma) que integra **seis invariantes**: desplazamiento por paso $\delta_t$, razón local de contracción $\rho_t$, curvatura angular $\kappa_t$, residuo ortogonal esférico $r_\perp^{\mathrm{raw}}(z_t)$ junto con distancia de Mahalanobis $d_M(z_t)$ en el subespacio paralelo [4, 5, 6], alineación/margen prototípico $(s_{\max}, m)$, y divergencia de *readout* $\mathrm{JS}(p_0 \| p_K)$ para detectar desconocimiento factual incluso dentro de la clase abierta de prosa (*Prose Sink*).

Demostramos cuatro resultados teóricos revisados rigurosamente: **(1)** invarianza ortogonal exacta bajo $Q_{\mathrm{res}}$ con evaluación numéricamente estable libre de cancelación catastrófica; **(2)** separabilidad geométrica sin asumir isotropía ($\mu_{\mathrm{ID}} \ne 0$ [11]) entre incertidumbre *aleatórica* (ambigüedad inter-clase dentro del soporte) e incertidumbre *epistémica* (novedad fuera de soporte u OOD factual); **(3)** cota a posteriori de Cauchy para operadores **no autónomos** acoplada a la propiedad **exactamente 1-Lipschitz** de la función de puntuación multiprototipo *LogSumExp*; y **(4)** **monotonía empírica acotada y prevención de colapso** para una arquitectura de **Consolidación por Sueño en 3 Niveles con Compuerta Doble y *Hot-Swap* Atómico** (*Dream–Consolidate–Swap*) sobre cartuchos modulares comprimidos por SVD ponderado por activaciones (`ASVD`) [16]. Finalmente, separamos rigurosamente la evidencia empírica ya medida en `codi-engine` del protocolo experimental propuesto para validar el AUROC epistémico en vivo.

---

## 1. Introducción, Motivación y Glosario Autocontenido

### 1.1 El problema de los LLMs estáticos y la falacia de la auto-mejora monolítica

Los motores de inferencia estándar sirven un modelo de lenguaje como un bloque monolítico inmutable de miles de millones de parámetros. Cuando una aplicación real necesita incorporar nuevas herramientas (*function calling*), adaptarse al vocabulario concreto de sus usuarios o absorber un manual técnico propietario ausente del preentrenamiento, los enfoques habituales tropiezan con dos barreras estructurales:

1. **Inyección masiva en el prompt (*in-context tooling* y RAG extensivo):** insertar decenas o cientos de definiciones de herramientas y reglas en cada turno encarece el cómputo de entrada (*prefill*) en miles de tokens, introduce distracción posicional y nunca compila el conocimiento en pesos reutilizables.
2. **Re-entrenamiento monolítico continuo:** actualizar todos los pesos de un único checkpoint frente a datos nuevos produce *catastrophic forgetting* sobre capacidades previas; y si el modelo se entrena recursivamente sobre sus propias generaciones sin un verificador externo estricto, converge al **colapso de modelo** demostrado por Shumailov et al. (*Nature*, 2024) [8], borrando las colas de la distribución real.

### 1.2 La oportunidad de las arquitecturas modulares con razonamiento latente continuo

El motor de inferencia local `codi-engine`[^1] desacopla explícitamente el conocimiento general del lenguaje de las capacidades especializadas mediante cuatro piezas arquitectónicas:

1. **Modelo base congelado cuantizado (`.bacodi`)**[^2]: un modelo híbrido `Qwen3.5-4B` (24 capas recurrentes *Gated DeltaNet*[^3] + 8 capas de atención completa, $L = 32$, dimensión oculta $D = 2560$) cuantizado a 4 bits por grupos de 32 elementos con cabecera de salida a 8 bits (`W4_g32 + lm8`) bajo una rotación ortogonal fija de Hadamard $Q_{\mathrm{res}} \in O(D)$ [14]. Sus pesos **nunca se re-entrenan** al agregar o quitar dominios.
2. **Bucle de razonamiento latente continuo (CODI) [1, 2]:** antes de emitir tokens visibles, el modelo ejecuta $K$ iteraciones internas ($K = 4$ por defecto) realimentando su propio estado oculto continuo en lugar de generar cadenas explícitas `<think>...</think>`.
3. **Enrutador multiprototipo modular cuantizado a INT8**[^4]: decide en `< 0.06 ms` sobre el espacio latente $z \in \mathbb{S}^{D-1}$ si la consulta corresponde a prosa libre (clase $0$, ejecutada con `0` adaptadores) o a uno o más cartuchos especializados (clases $1 \dots C-1$). Cada clase almacena $M$ prototipos independientes, por lo que agregar o desconectar una clase es una operación $O(1)$ sin re-entrenar las demás.
4. **Cartuchos modulares enchufables en caliente (`.toolpack`)**[^5]: adaptadores LoRA de bajo rango entrenados con tasas diferenciales LoRA+ [15] y cuantización exacta sobre los pesos del archivo `.bacodi`[^15], aplicados únicamente en la mitad superior de la red (`L16..L31`) más un adaptador residual ligero justo antes de la proyección al vocabulario (*Readout Residual Adapter*, `320 KB`)[^6], comprimidos con SVD exacto ponderado por activaciones (`ASVD`) [16] hasta `~14–15 MB` por dominio. Soportan tanto **cartuchos de herramientas** (emisión estructurada XML `<tool_call>`) como **cartuchos de conocimiento puro** (respuesta en prosa libre sin gramática XML ni Trie restrictivo)[^7].

En nuestras evaluaciones previas sobre un banco estratificado de `1.171` consultas reales (8 dominios especializados de herramientas más prosa general, con `0%` de fuga entre entrenamiento y prueba)[^8], observamos un fenómeno geométrico decisivo al implementar una **parada temprana adaptativa sobre el bucle CODI**: **el `93.6%` de las consultas ya cae en el cono de clase correcto desde el paso `k=0` (antes de ejecutar ninguna capa de razonamiento latente)**, reduciendo el costo medio de enrutamiento de `128` capas (`4 × 32`) a **`8.2` capas promedio (`15.6×` menos cómputo)** manteniendo exactamente la misma precisión (`94.53%`, $\Delta = 0.00\%$). Solo el `6.4%` ambiguo o difícil necesita recorrer los pasos latentes profundos $k = 1 \dots 4$.

Esa constatación origina las dos preguntas centrales de este documento:

> **Pregunta 1 (Detección Epistémica):** *¿Puede la geometría de la trayectoria completa $\gamma_K(x) = (z_0, \dots, z_K)$ sobre $\mathbb{S}^{D-1}$, complementada por una señal ligera de lectura de logits, distinguir —antes de generar la respuesta completa— entre reflejo conocido, duda resuelta, ambigüedad aleatórica y desconocimiento epistémico (incluyendo desconocimiento factual dentro de prosa)?*
>
> **Pregunta 2 (Sueño Modular y Auto-Mejora Acotada):** *¿Cómo transformar esa señal metacognitiva en un ciclo offline de refinación ("sueño") con verificador externo, compuerta estadística doble y reemplazo atómico en caliente (*Hot-Swap*) que mejore las capas con el uso sin sufrir olvido catastrófico ni colapso de modelo?*

### 1.3 Glosario de Términos y Notación Matemática

Para garantizar lectura 100% autocontenida, la Tabla 1 resume todos los símbolos y términos técnicos utilizados en el resto del trabajo.

| Símbolo / Término | Definición exacta |
|---|---|
| $D$, $L$, $K$ | Dimensión oculta del modelo ($D=2560$), número de capas ($L=32$) y profundidad de pasos latentes CODI ($K=4$). |
| $\mathbb{S}^{D-1}$ | Hiperesfera unitaria en $\mathbb{R}^D$: $\{z \in \mathbb{R}^D : \|z\|_2 = 1\}$. |
| $\gamma_K(x) = (z_0, \dots, z_K)$ | Trayectoria discreta de $K+1$ estados latentes unitarios generados por el bucle CODI sobre la entrada $x$. |
| $Q_{\mathrm{res}} \in O(D)$ | Matriz ortogonal de rotación Hadamard fija almacenada en el modelo base `.bacodi` ($Q_{\mathrm{res}}^\top Q_{\mathrm{res}} = I_D$) [14]. |
| $Z_{\mathrm{ID}} \in \mathbb{R}^{N \times D}$ | Matriz de $N$ vectores latentes calibrados sobre dominios conocidos (*In-Distribution*, ID), extraídos del `.bacodi` nativo cuantizado. |
| $U_r^{\mathrm{raw}}, U_r \in \mathbb{R}^{D \times r}$ | Bases ortonormales de rango $r \ll D$ de los principales vectores singulares de $Z_{\mathrm{ID}}$ sin centrar ($U_r^{\mathrm{raw}}$) y centrados respecto de $\mu_{\mathrm{ID}}$ ($U_r$). |
| $D_{\mathrm{eff}}$ | Dimensión efectiva de participación del espectro de Gram: $(\mathrm{tr}(G))^2 / \mathrm{tr}(G^2)$. |
| $r_\perp^{\mathrm{raw}}(z)$, $d_M(z)$ | Residuo ortogonal esférico fuera de $\mathrm{span}(U_r^{\mathrm{raw}})$ y distancia de Mahalanobis regularizada dentro de $\mathrm{span}(U_r)$. |
| $\delta_t, \rho_t, \kappa_t$ | Desplazamiento por paso $\|z_{t+1}-z_t\|_2$, razón local de contracción $\delta_t / (\delta_{t-1}+\varepsilon)$ y curvatura angular en $[0, 2]$. |
| $p_{c,m}, \ell_c(z), s_{\max}, m$ | $m$-ésimo prototipo de la clase $c$, logit *LogSumExp* $\ell_c(z)$, máxima similitud coseno $s_{\max}$ y margen inter-clase $m$. |
| $\mathrm{JS}(p_0 \| p_K)$ | Divergencia de Jensen–Shannon entre las distribuciones de probabilidad del primer token evaluadas en $z_0$ y en $z_K$. |
| CDNV | *Class-Distance Normalized Variance* [17]: razón entre la varianza intra-clase direccional y el cuadrado de la distancia entre centroides de clase; mide colisiones entre ramas antes de entrenar. |
| ASVD | *Activation-aware SVD* [16]: compresión exacta de adaptadores LoRA ponderada por la matriz de Gram de activaciones observadas durante los pasos de compromiso y generación. |
| *Prose Sink* | Fenómeno en el que preguntas factuales desconocidas son absorbidas por la clase abierta `prose` (clase $0$) porque comparten sintaxis de lenguaje natural. |
| *Hot-Swap* | Reemplazo atómico en memoria de un cartucho `.toolpack` o enrutador en vivo sin reiniciar el servidor ni interrumpir sesiones activas. |

---

## 2. Preliminares: Dinámica Latente CODI sobre la Hiperesfera Rotada

### 2.1 Operador latente no autónomo del modelo base congelado

Sea $\mathcal{X}$ el conjunto de entradas de usuario en cualquier idioma. Tras procesar la secuencia de entrada (*prefill*) a través de las $L$ capas del modelo base congelado, obtenemos el vector residual previo a la normalización final $h^{(0)} \in \mathbb{R}^D$ y su proyección unitaria:

$$z_0 = \Pi_{\mathbb{S}}\bigl(h^{(0)}\bigr) = \frac{h^{(0)}}{\|h^{(0)}\|_2 + \varepsilon} \in \mathbb{S}^{D-1}$$

En cada paso latente $t \in \{0, 1, \dots, K-1\}$, la representación normalizada se reinyecta como *embedding* continuo al mismo *backbone* congelado, condicionada en el estado acumulado de atención y recurrencia (caché KV de las 8 capas de atención completa + estado matricial recurrente $S_t$ de las 24 capas *Gated DeltaNet*), denotado conjuntamente como $\mathcal{C}_t(x)$:

$$h^{(t+1)} = F_{\mathrm{base}}\bigl(\mathrm{RMSNorm}(h^{(t)});\, \mathcal{C}_t(x)\bigr), \qquad z_{t+1} = \Pi_{\mathbb{S}}\bigl(h^{(t+1)}\bigr) \in \mathbb{S}^{D-1}$$

**Observación estructural crítica (no autonomía):** debido a que en cada paso $t$ el pensamiento latente $z_t$ se añade a la caché KV y actualiza el estado recurrente $\mathcal{C}_t(x) \mapsto \mathcal{C}_{t+1}(x)$, el operador de transición $\mathcal{T}_{x,t}: \mathbb{S}^{D-1} \to \mathbb{S}^{D-1}$ tal que $z_{t+1} = \mathcal{T}_{x,t}(z_t)$ **depende explícitamente del índice de paso $t$**. La trayectoria de profundidad $K$ resulta de una composición **no autónoma**:

$$\gamma_K(x) = \bigl(z_0,\, z_1,\, \dots,\, z_K\bigr), \qquad z_{t+1} = \mathcal{T}_{x,t}(z_t)$$

Esta distinción es indispensable para formular correctamente las garantías de convergencia de la Sección 3.2 (Teorema 3).

### 2.2 Rotación Ortogonal Hadamard $Q_{\mathrm{res}}$ y Efecto de Cuantización `W4`

Para suprimir valores atípicos (*outliers*) de activación y habilitar cuantización precisa a 4 bits sin degradación [14], el motor `codi-engine` exporta el modelo base aplicando una transformación ortogonal determinista $Q_{\mathrm{res}} \in O(D)$ ($Q_{\mathrm{res}}^\top Q_{\mathrm{res}} = I_D$) en la corriente residual:

$$\tilde{z}_t^{\text{exact}} = Q_{\mathrm{res}}\, z_t \in \mathbb{S}^{D-1}$$

En ejecución real sobre pesos cuantizados a 4 bits (`W4_g32`), la activación observada en el motor nativo difiere del modelo de precisión completa (BF16) por un término pequeño de perturbación de cuantización $\eta_q(t)$:

$$\tilde{z}_t^{\text{W4}} = \Pi_{\mathbb{S}}\bigl(Q_{\mathrm{res}}\, z_t^{\text{BF16}} + \eta_q(t)\bigr)$$

En `codi-engine`, la similitud coseno medida entre el motor nativo cuantizado y la referencia BF16 tras $K=4$ pasos CODI alcanza $\cos \approx 0.9997$, lo cual implica $\|\eta_q\|_2 \approx \sqrt{2(1 - 0.9997)} \approx 0.0245$. Aunque pequeño en norma total, ese ruido $\eta_q$ es aproximadamente isotrópico y proyecta casi por completo sobre el complemento ortogonal de dimensión $D - r \approx 2496$. Por consiguiente, **todas las estadísticas geométricas del Detector Epistémico ($U_r^{\mathrm{raw}}, U_r, \mu_{\mathrm{ID}}, \{p_{c,m}\}$) deben calibrarse directamente sobre las activaciones nativas del archivo `.bacodi` cuantizado** (y nunca sobre BF16 sin cuantizar) para eliminar cualquier sesgo sistemático en $r_\perp$.

### 2.3 Enrutamiento Multiprototipo (`CODIRT03`) y Anisotropía del Subespacio Efectivo

Sea $\mathcal{C} = \{0, 1, \dots, C-1\}$ el conjunto de clases registradas ($0$ = prosa general; $1 \dots C-1$ = cartuchos `.toolpack`). Cada clase $c$ posee $M$ prototipos unitarios $\{p_{c,m}\}_{m=1}^M \subset \mathbb{S}^{D-1}$ (entrenados independientemente por K-Means esférico dentro de la clase $c$), temperatura escalar $\tau > 0$ y sesgo escalar $b_c$:

$$\ell_c(z) = \frac{1}{\tau}\log\!\left(\sum_{m=1}^{M} \exp\!\bigl(\tau \langle z, p_{c,m} \rangle\bigr)\right) + b_c, \qquad P(c \mid z) = \frac{\exp(\ell_c(z))}{\sum_{j=0}^{C-1} \exp(\ell_j(z))}$$

**Invariante de desconexión en caliente (*Global Softmax Hot-Unplug*):** cuando un cartucho $c'$ está desconectado (OFF), su logit $\ell_{c'}(z)$ **debe conservarse en el denominador del softmax global** y la decisión de activación exige simultáneamente que la mejor clase *cargada* $c^*$ supere tanto a prosa como al umbral absoluto ($P(c^* \mid z) \ge \tau_{\text{prose}}$ y $P(c^* \mid z) > P(0 \mid z)$)[^9]. De lo contrario, omitir $\ell_{c'}$ del denominador renormalizaría artificialmente las probabilidades hacia una clase hermana no relacionada al apagar una capa.

Por otro lado, es bien conocido que las representaciones de Transformers presentan fuerte **anisotropía** [11]: todos los vectores unitarios $z \in \mathbb{S}^{D-1}$ se concentran en un cono estrecho alrededor de una media no nula $\mu_{\mathrm{ID}} = \frac{1}{N}\sum_{i=1}^N z_i$ con $\|\mu_{\mathrm{ID}}\|_2 \in [0.5, 0.85]$. Por esta razón definimos **dos** descomposiciones complementarias sobre la matriz de latentes in-distribution $Z_{\mathrm{ID}} \in \mathbb{R}^{N \times D}$:

1. **Subespacio esférico sin centrar ($U_r^{\mathrm{raw}}$):** primeros $r$ autovectores de la matriz de segundo momento $M_2 = \frac{1}{N} Z_{\mathrm{ID}}^\top Z_{\mathrm{ID}} \in \mathbb{R}^{D \times D}$ (incluye explícitamente la dirección media $\mu_{\mathrm{ID}}$, preservando $\|z\|_2 = 1$).
2. **Subespacio centrado de covarianza ($U_r$, $\Lambda_r$):** primeros $r$ autovectores y autovalores $\lambda_1 \ge \dots \ge \lambda_r$ de la matriz de covarianza centrada $G = \frac{1}{N}(Z_{\mathrm{ID}} - \mathbf{1}\mu_{\mathrm{ID}}^\top)^\top (Z_{\mathrm{ID}} - \mathbf{1}\mu_{\mathrm{ID}}^\top)$.

La **dimensión efectiva** del dominio se obtiene en $O(N^2 D)$ (o $O(ND^2)$ vía traza de Gram, `0.165 s` sin SVD completo) mediante:

$$D_{\mathrm{eff}} = \frac{(\mathrm{tr}(G))^2}{\mathrm{tr}(G^2)} = \frac{\left(\sum_{i=1}^D \lambda_i\right)^2}{\sum_{i=1}^D \lambda_i^2}$$

En `Qwen3.5-4B` ($D=2560$), medimos empíricamente en el módulo de diagnóstico geométrico CDNV[^10] que $D_{\mathrm{eff}} \approx 33.7 \ll 2560$, lo que confirma que la variedad in-distribution ocupa un subespacio de dimensión intrínseca muy baja ($r \approx 64 \approx 2 D_{\mathrm{eff}}$ captura $>95\%$ de la varianza), dejando un complemento ortogonal de dimensión $D - r \approx 2496$ altamente sensible a novedades fuera de soporte.

---

## 3. El Detector Epistémico: Formulación Matemática y Teoremas

### 3.1 Los Seis Invariantes del Detector Epistémico

Dada una trayectoria $\gamma_K(x) = (z_0, \dots, z_K)$, las estadísticas calibradas sobre el `.bacodi` nativo ($\mu_{\mathrm{ID}}, U_r^{\mathrm{raw}}, U_r, \Lambda_r, \{p_{c,m}\}$), y la cabecera de salida congelada $W_{\mathrm{lm}}$ evaluada solo en $z_0$ y $z_K$, definimos **seis magnitudes** (cinco puramente latentes y una de *readout*):

1. **Desplazamiento por paso y Energía de Pensamiento:**

$$\delta_t(x) = \|z_{t+1} - z_t\|_2 = \sqrt{2\bigl(1 - \langle z_{t+1}, z_t \rangle\bigr)}, \qquad E_{\mathrm{think}}(x) = \sum_{t=0}^{K-1} \delta_t(x)$$

2. **Razón Local de Contracción:**

$$\rho_t(x) = \frac{\delta_t(x)}{\delta_{t-1}(x) + \varepsilon}, \qquad \bar{\rho}(x) = \max_{1 \le t \le K-1} \rho_t(x)$$

3. **Curvatura Angular (Indicador de Oscilación entre Conos):**

$$\kappa_t(x) = 1 - \frac{\langle z_{t+1} - z_t,\; z_t - z_{t-1} \rangle}{\delta_t(x)\,\delta_{t-1}(x) + \varepsilon} \in [0, 2]$$

Un avance monótono hacia un atractor cumple $\kappa_t \approx 0$; un rebote oscilatorio entre dos clases produce $\kappa_t \to 2$.

4. **Residuo Ortogonal Esférico (Estable en FP32) y Distancia de Mahalanobis en Subespacio Paralelo:**

Para evitar cancelación catastrófica en coma flotante `FP32` (donde $\sqrt{\|z\|^2 - \|U^\top z\|^2}$ puede volverse negativo cuando $r_\perp \approx 0$), calculamos explícitamente el vector residual ortogonal en $2rD$ operaciones sin materializar nunca matrices $D \times D$:

$$c^{\mathrm{raw}}(z_t) = \bigl(U_r^{\mathrm{raw}}\bigr)^\top z_t \in \mathbb{R}^r, \qquad v_\perp^{\mathrm{raw}}(z_t) = z_t - U_r^{\mathrm{raw}} c^{\mathrm{raw}}(z_t) \in \mathbb{R}^D, \qquad r_\perp^{\mathrm{raw}}(z_t) = \bigl\|v_\perp^{\mathrm{raw}}(z_t)\bigr\|_2 \in [0, 1]$$

Complementariamente, para detectar consultas que caen *dentro* de $\mathrm{span}(U_r)$ pero en zonas vacías entre clusters conocidos, evaluamos la distancia de Mahalanobis regularizada en el subespacio centrado ($c(z_t) = U_r^\top (z_t - \mu_{\mathrm{ID}})$):

$$d_M(z_t) = \sqrt{\sum_{i=1}^{r} \frac{c_i(z_t)^2}{\lambda_i + \lambda_0}}$$

5. **Alineación Prototípica Máxima, Margen de Logits y Entropía de Clase:**

Sean $s_c(z_t) = \max_{1 \le m \le M} \langle z_t, p_{c,m} \rangle$, $\ell_{(1)}(z_t) \ge \ell_{(2)}(z_t)$ los dos mayores logits *LogSumExp* sobre $\mathcal{C}$, y $s_{\max}(z_t) = \max_{c \in \mathcal{C}} s_c(z_t)$:

$$\Delta_\ell(z_t) = \ell_{(1)}(z_t) - \ell_{(2)}(z_t), \qquad H_{\mathrm{cls}}(z_t) = -\sum_{c=0}^{C-1} P(c \mid z_t) \log P(c \mid z_t)$$

6. **Señal Anti-*Prose-Sink* (Divergencia de *Readout* $\mathrm{JS}$ y Entropía del Primer Token de Contenido):**

Cuando el enrutador asigna la consulta a la clase abierta `prose` ($c^* = 0$), la geometría inter-clase por sí sola no distingue entre una pregunta factual bien preentrenada (*"¿Cuál es la capital de Japón?"*) y una pregunta factual sobre un sistema propietario inexistente en el preentrenamiento (*"¿Qué significa el código KX-408?"*). Para cubrir este caso, evaluamos la distribución del primer token predicho $p_t(\cdot) = \mathrm{softmax}(W_{\mathrm{lm}}\, \mathrm{RMSNorm}(h^{(t)}))$ únicamente sobre los `top-64` logits (ya expuestos por la API de telemetría del motor[^11]) en $t=0$ y $t=K$:

$$J_{\mathrm{readout}}(x) = \mathrm{JS}\bigl(p_0 \,\|\, p_K\bigr) = \frac{1}{2}\mathrm{KL}(p_0 \| \bar{p}) + \frac{1}{2}\mathrm{KL}(p_K \| \bar{p}), \qquad H_{\mathrm{tok}}(z_K) = -\sum_{v \in \mathrm{Top64}} p_K(v) \log p_K(v)$$

donde $\bar{p} = \frac{1}{2}(p_0 + p_K)$. Una respuesta factual dominada en prosa exhibe baja entropía $H_{\mathrm{tok}}(z_K)$ y estabilidad bajo micro-perturbación $\epsilon$ de $z_0$; una laguna factual dentro de prosa exhibe $H_{\mathrm{tok}}(z_K)$ elevado y/o inestabilidad de *readout* (alta dispersión entre $z_0$ y $z_K$ o bajo perturbación).

---

### 3.2 Teoremas Fundamentales y Demostraciones Rigurosas

#### Teorema 1 (Invarianza Ortogonal Exacta y Estabilidad Numérica bajo $Q_{\mathrm{res}}$)
*Sean $\tilde{z}_t = Q_{\mathrm{res}} z_t$, $\tilde{\mu}_{\mathrm{ID}} = Q_{\mathrm{res}} \mu_{\mathrm{ID}}$, $\tilde{U}_r^{\mathrm{raw}} = Q_{\mathrm{res}} U_r^{\mathrm{raw}}$, $\tilde{U}_r = Q_{\mathrm{res}} U_r$ y $\tilde{p}_{c,m} = Q_{\mathrm{res}} p_{c,m}$ para cualquier transformación ortogonal $Q_{\mathrm{res}} \in O(D)$.*
1. *En aritmética exacta, los cinco invariantes latentes $(\delta_t, \rho_t, \kappa_t, r_\perp^{\mathrm{raw}}, d_M, s_{\max}, \Delta_\ell, H_{\mathrm{cls}})$ son **idénticos** en el espacio rotado del archivo `.bacodi` y en el espacio original sin rotar.*
2. *La evaluación explícita $r_\perp^{\mathrm{raw}}(\tilde{z}_t) = \|\tilde{z}_t - \tilde{U}_r^{\mathrm{raw}}((\tilde{U}_r^{\mathrm{raw}})^\top \tilde{z}_t)\|_2$ garantiza no-negatividad exacta ($\ge 0$) y estabilidad hacia atrás en coma flotante `FP32` sin cancelación catastrófica.*

**Demostración.**  
Para todo par $a, b \in \mathbb{R}^D$, $Q_{\mathrm{res}}^\top Q_{\mathrm{res}} = I_D$ preserva productos internos y normas euclídeas: $\langle Q_{\mathrm{res}} a, Q_{\mathrm{res}} b \rangle = \langle a, b \rangle$ y $\|Q_{\mathrm{res}} a\|_2 = \|a\|_2$. De inmediato se conservan $\delta_t, \rho_t, \kappa_t, s_{\max}, \ell_c, \Delta_\ell$ y $H_{\mathrm{cls}}$. Para las proyecciones subespaciales, nótese que $(\tilde{U}_r^{\mathrm{raw}})^\top \tilde{z}_t = (U_r^{\mathrm{raw}})^\top Q_{\mathrm{res}}^\top Q_{\mathrm{res}} z_t = c^{\mathrm{raw}}(z_t)$, luego:
$$\tilde{v}_\perp^{\mathrm{raw}}(\tilde{z}_t) = Q_{\mathrm{res}} z_t - Q_{\mathrm{res}} U_r^{\mathrm{raw}} c^{\mathrm{raw}}(z_t) = Q_{\mathrm{res}}\, v_\perp^{\mathrm{raw}}(z_t) \implies \bigl\|\tilde{v}_\perp^{\mathrm{raw}}(\tilde{z}_t)\bigr\|_2 = \bigl\|v_\perp^{\mathrm{raw}}(z_t)\bigr\|_2$$
Análogamente, $\tilde{U}_r^\top (\tilde{z}_t - \tilde{\mu}_{\mathrm{ID}}) = U_r^\top (z_t - \mu_{\mathrm{ID}}) = c(z_t)$ y los autovalores $\lambda_i$ de $Q_{\mathrm{res}} G Q_{\mathrm{res}}^\top$ coinciden con los de $G$, preservando $d_M(z_t)$. Finalmente, calcular la norma euclídea directa de $\tilde{v}_\perp^{\mathrm{raw}}$ evita restar dos cuadrados casi iguales ($\|z\|^2 - \|c\|^2$), eliminando raíces negativas espurias en `FP32`. $\blacksquare$

---

#### Teorema 2 (Separabilidad Geométrica sin Asumir Isotropía: Aleatórica vs. Epistémica)
*Sea $z \in \mathbb{S}^{D-1}$ ($\|z\|_2 = 1$, sin requerir $\mu_{\mathrm{ID}} = 0$) y sea $U_r^{\mathrm{raw}} \in \mathbb{R}^{D \times r}$ la base ortonormal del subespacio esférico sin centrar que cubre los prototipos de clases conocidas con error residual acotado $\bigl\|(I_D - U_r^{\mathrm{raw}}(U_r^{\mathrm{raw}})^\top) p_{c,m}\bigr\|_2 \le \epsilon_p$ para todo $c \in \mathcal{C}, m \in \{1,\dots,M\}$. Entonces:*

1. ***(Cota Epistémica Exacta sobre la Esfera)*** *Para todo prototipo conocido $p_{c,m} \in \mathbb{S}^{D-1}$, la similitud coseno satisface la cota superior exacta:*
   $$s_{\max}(z) = \max_{c, m} \langle z, p_{c,m} \rangle \le \sqrt{1 - \bigl(r_\perp^{\mathrm{raw}}(z)\bigr)^2} + \epsilon_p\, r_\perp^{\mathrm{raw}}(z)$$
2. ***(Desacoplamiento Aleatórica vs. Epistémica de Dominio)***
   - *Si $z$ cae en la frontera entre dos clases conocidas $c_1, c_2$ dentro del soporte (incertidumbre **aleatórica**), entonces $r_\perp^{\mathrm{raw}}(z)$ y $d_M(z)$ son pequeños y $s_{\max}(z)$ permanece alto, pero el margen de logits colapsa ($\Delta_\ell(z) \approx 0$, $H_{\mathrm{cls}}(z) \ge \log 2 - O(\Delta_\ell)$).*
   - *Si $z$ pertenece a un dominio fuera de soporte (incertidumbre **epistémica de dominio**), entonces o bien $r_\perp^{\mathrm{raw}}(z)$ es grande (forzando $s_{\max}(z)$ hacia abajo por la cota anterior), o bien cae en el espacio vacío paralelo con $d_M(z)$ elevado.*
3. ***(Condición Necesaria para el *Prose Sink*)*** *Si $z$ es una consulta factual desconocida que comparte estructura sintáctica con la clase abierta `prose` ($c^* = 0$), el residuo $r_\perp^{\mathrm{raw}}(z)$ puede permanecer moderado; la separación requiere entonces evaluar adicionalmente las señales de readout $(H_{\mathrm{tok}}(z_K), J_{\mathrm{readout}}(x))$ sobre el espacio de vocabulario.*

**Demostración.**  
Descomponemos cualquier vector unitario $u \in \mathbb{S}^{D-1}$ en su proyección ortogonal $u = u_\parallel + u_\perp$ con $u_\parallel = U_r^{\mathrm{raw}}(U_r^{\mathrm{raw}})^\top u$ y $u_\perp = (I_D - U_r^{\mathrm{raw}}(U_r^{\mathrm{raw}})^\top) u$. Por ortogonalidad, $\|u_\parallel\|_2^2 + \|u_\perp\|_2^2 = \|u\|_2^2 = 1$, por lo que $\|z_\parallel\|_2 = \sqrt{1 - (r_\perp^{\mathrm{raw}}(z))^2}$ **de forma exacta, independientemente de cuál sea $\mu_{\mathrm{ID}}$**. Aplicando Cauchy–Schwarz a $\langle z, p_{c,m} \rangle = \langle z_\parallel, p_\parallel \rangle + \langle z_\perp, p_\perp \rangle$ con $\|p_\parallel\|_2 \le \|p_{c,m}\|_2 = 1$ y $\|p_\perp\|_2 \le \epsilon_p$:
$$\langle z, p_{c,m} \rangle \le \|z_\parallel\|_2 \|p_\parallel\|_2 + \|z_\perp\|_2 \|p_\perp\|_2 \le \sqrt{1 - \bigl(r_\perp^{\mathrm{raw}}(z)\bigr)^2} + \epsilon_p\, r_\perp^{\mathrm{raw}}(z)$$
Tomando el máximo sobre $(c, m)$ se obtiene (1). Los incisos (2) y (3) se siguen de la ortogonalidad entre los ejes $(r_\perp^{\mathrm{raw}}, d_M)$ y el margen intra-soporte $\Delta_\ell$, y del hecho de que la clase `prose` posee un soporte convexo amplio sobre preguntas de lenguaje natural. $\blacksquare$

---

#### Teorema 3 (Propiedad 1-Lipschitz de `CODIRT03` y Cota de Cauchy No-Autónoma bajo Contracción Eventual)
*Considérese el enrutador multiprototipo con función de puntuación $\ell_c(z) = \frac{1}{\tau}\log\sum_{m=1}^M \exp(\tau \langle z, p_{c,m} \rangle) + b_c$ ($\|p_{c,m}\|_2 = 1$, $\tau > 0$) y la trayectoria no autónoma $z_{t+1} = \mathcal{T}_{x,t}(z_t)$.*

1. ***(Lema 1-Lipschitz Exacto)*** *Para toda clase $c \in \mathcal{C}$, todo número de prototipos $M \ge 1$, toda temperatura $\tau > 0$ y todo sesgo $b_c \in \mathbb{R}$, el mapa $z \mapsto \ell_c(z)$ es **1-Lipschitz** en norma euclídea:*
   $$\bigl|\ell_c(z) - \ell_c(z')\bigr| \le \|z - z'\|_2 \qquad \forall\, z, z' \in \mathbb{R}^D$$
   *En consecuencia, la diferencia entre cualesquiera dos clases $\ell_{c^*}(z) - \ell_c(z)$ es **2-Lipschitz**.*
2. ***(Cota de Cauchy No-Autónoma)*** *Supóngase que la trayectoria satisface la hipótesis de contracción eventual $\delta_t \le \bar{\rho}\,\delta_{t-1}$ con $\bar{\rho} \in (0, 1)$ para todo $t \ge K$. Entonces $\{z_t\}_{t \ge 0}$ es una sucesión de Cauchy que converge a un límite $z^\infty \in \mathbb{S}^{D-1}$ cuya distancia remanente a $z_K$ satisface:*
   $$\|z^\infty - z_K\|_2 \le \frac{\bar{\rho}}{1 - \bar{\rho}}\,\delta_{K-1}(x)$$
   *Más aún, si el margen de logits en el paso $K$ cumple:*
   $$\Delta_\ell(z_K) = \ell_{c^*}(z_K) - \max_{c \ne c^*} \ell_c(z_K) > \frac{2\bar{\rho}}{1 - \bar{\rho}}\,\delta_{K-1}(x)$$
   *entonces la clase límite coincide exactamente con $c^*$: $\arg\max_c \ell_c(z^\infty) = c^*$.*

**Demostración.**  
*(1)* Derivando $\ell_c(z)$ respecto de $z$:
$$\nabla_z \ell_c(z) = \sum_{m=1}^{M} w_{c,m}(z)\, p_{c,m}, \qquad w_{c,m}(z) = \frac{\exp(\tau \langle z, p_{c,m} \rangle)}{\sum_{j=1}^M \exp(\tau \langle z, p_{c,j} \rangle)}$$
Como $w_{c,m}(z) \ge 0$, $\sum_{m=1}^M w_{c,m}(z) = 1$ y $\|p_{c,m}\|_2 = 1$, por desigualdad triangular:
$$\|\nabla_z \ell_c(z)\|_2 \le \sum_{m=1}^{M} w_{c,m}(z)\, \|p_{c,m}\|_2 = \sum_{m=1}^{M} w_{c,m}(z) = 1$$
Por el teorema del valor medio, $|\ell_c(z) - \ell_c(z')| \le \sup_\xi \|\nabla_z \ell_c(\xi)\|_2 \|z - z'\|_2 \le \|z - z'\|_2$. Aplicando la desigualdad triangular a $(\ell_{c^*}(z) - \ell_c(z)) - (\ell_{c^*}(z') - \ell_c(z'))$ resulta la constante de Lipschitz $1 + 1 = 2$.  
*(2)* Para todo $n \ge 1$, por desigualdad triangular y la hipótesis de contracción eventual $\delta_{K+j} \le \bar{\rho}^{j+1} \delta_{K-1}$:
$$\|z_{K+n} - z_K\|_2 \le \sum_{j=0}^{n-1} \delta_{K+j} \le \delta_{K-1} \sum_{j=1}^{n} \bar{\rho}^j < \frac{\bar{\rho}}{1 - \bar{\rho}}\,\delta_{K-1}$$
Puesto que $\mathbb{S}^{D-1}$ es completo, existe $z^\infty = \lim_{n\to\infty} z_{K+n} \in \mathbb{S}^{D-1}$ con $\|z^\infty - z_K\|_2 \le \frac{\bar{\rho}}{1-\bar{\rho}}\delta_{K-1}$. Por la propiedad 2-Lipschitz demostrada en (1), para toda clase $c \ne c^*$:
$$\ell_{c^*}(z^\infty) - \ell_c(z^\infty) \ge \bigl(\ell_{c^*}(z_K) - \ell_c(z_K)\bigr) - 2\|z^\infty - z_K\|_2 \ge \Delta_\ell(z_K) - \frac{2\bar{\rho}}{1 - \bar{\rho}}\,\delta_{K-1} > 0$$
luego $\arg\max_c \ell_c(z^\infty) = c^*$. $\blacksquare$

**Matiz metodológico honesto:** En tiempo real solo se observan $K=4$ pasos finitos (tres cocientes $\rho_1, \rho_2, \rho_3$), lo cual no constituye una demostración lógica de que $\mathcal{T}_{x,t}$ no pueda escapar de un punto de silla plano en $t > K$. Por ello, el motor trata el cumplimiento de $\bar{\rho} < 0.75$ junto con baja curvatura ($\bar{\kappa} < 0.5$) y la desigualdad de margen del Teorema 3 como un **certificado a posteriori empírico de convergencia**, reforzado antes del sueño mediante estabilidad bajo perturbación mínima de entrada.

---

### 3.3 Taxonomía Cognitiva de 4 Regímenes (Incluyendo *Prose Sink*)

Calibrando los percentiles $(\mu_\perp, \sigma_\perp)$ de $r_\perp^{\mathrm{raw}}$ y $(\mu_M, \sigma_M)$ de $d_M$ sobre un split de validación in-distribution, definimos los puntajes epistémico de dominio $S_{\mathrm{epist}}^{\mathrm{dom}}(x)$, epistémico factual en prosa $S_{\mathrm{epist}}^{\mathrm{prose}}(x)$ y aleatórico $S_{\mathrm{aleat}}(x)$:

$$S_{\mathrm{epist}}^{\mathrm{dom}}(x) = \sigma\!\left(\alpha_1 \frac{r_\perp^{\mathrm{raw}}(z_K) - \mu_\perp}{\sigma_\perp} + \alpha_2 \frac{d_M(z_K) - \mu_M}{\sigma_M} + \alpha_3 \bigl(\tau_s - s_{\max}(z_K)\bigr)\right)$$

$$S_{\mathrm{epist}}^{\mathrm{prose}}(x) = \mathbb{I}[c^* = 0] \cdot \sigma\!\left(\gamma_1 (H_{\mathrm{tok}}(z_K) - \tau_H) + \gamma_2\, J_{\mathrm{readout}}(x)\right)$$

$$S_{\mathrm{epist}}(x) = \max\!\bigl(S_{\mathrm{epist}}^{\mathrm{dom}}(x),\; S_{\mathrm{epist}}^{\mathrm{prose}}(x)\bigr), \qquad S_{\mathrm{aleat}}(x) = \bigl(1 - S_{\mathrm{epist}}(x)\bigr)\,\sigma\!\bigl(\beta_1(\tau_\Delta - \Delta_\ell(z_K)) + \beta_2\,\bar{\kappa}(x)\bigr)$$

| Régimen | Firma Geométrica y de *Readout* | Interpretación Cognitiva | Acción en Vivo | Acción en el Ciclo de Sueño |
|---|---|---|---|---|
| **A. Reflejo (*System 1*)** | En $k=0$: $r_\perp^{\mathrm{raw}}, d_M$ bajos, $\Delta_\ell(z_0)$ alto, $P(c^* \mid z_0) \ge \tau_{\text{banach}}$ | Dominio claro y compilado | Enrutamiento inmediato en `k=0` (`0` capas CODI para prosa; pre-selección inmediata para cartucho) | Ninguna |
| **B. Esfuerzo Resuelto (*System 2 → Aha!*)** | Dudó en `k=0`, corrió $k=1 \dots K$, y cumple $\bar{\rho} < 0.75$, $\bar{\kappa} < 0.5$, $\Delta_\ell(z_K) > \frac{2\bar{\rho}}{1-\bar{\rho}}\delta_{K-1}$ con $S_{\mathrm{epist}}$ bajo | Entró a pensar y **aterrizó estable** en un atractor conocido | Ejecuta cartucho ganador con alta confianza | **Candidato a Sueño Nivel 1 (`k=4→k=0`) y Nivel 2 (si pasa verificador compuesto)** |
| **C. Ambigüedad Aleatórica** | $S_{\mathrm{epist}}$ bajo, $s_{\max}$ moderado/alto, pero $\Delta_\ell(z_K) < \tau_\Delta$ o $\bar{\kappa} > 0.8$ (oscilación entre 2 conos) | Dominio conocido, pero falta un dato o chocan 2 acciones | Pedir aclaración estructurada o activación `top-2` | **Candidato a Sueño Nivel 3C (pares contrastivos en frontera CDNV)** |
| **D. Frontera Epistémica (OOD)** | $S_{\mathrm{epist}}(x) > \tau_E$ (por alto $r_\perp^{\mathrm{raw}} / d_M$ en dominio, **o** por alto $H_{\mathrm{tok}} + J_{\mathrm{readout}}$ en *Prose Sink*) | **Tema no preentrenado o cartucho ausente** | **No alucinar:** escalar a oráculo / documentación / humano o abstenerse honestamente | **Candidato a Sueño Nivel 3D (clustering esférico con ABTT → nuevo `.toolpack` + recalibración $U_r$)** |

```mermaid
flowchart TD
    X["Prompt de usuario x (cualquier idioma)"] --> P["Prefill congelado (.bacodi W4) -> z_0"]
    P --> E0{"Chequeo rapido k=0 (enrutador k=0 + r_perp)"}
    E0 -->|"r_perp bajo y conf >= tau_banach"| RA["Regimen A: Reflejo System 1 (prosa: 0L CODI)"]
    E0 -->|"Duda en k=0 (conf < tau o r_perp alto)"| LOOP["Bucle CODI K=4 pasos no autonomo: z_1..z_4"]
    LOOP --> DET["Detector Epistemico O((r+CM)D): delta, rho, kappa, r_perp_raw, d_M, Delta_l, JS_readout"]
    DET -->|"S_epist > tau_E (OOD dominio o Prose Sink)"| RD["Regimen D: Frontera Epistemica"]
    DET -->|"S_epist bajo, Delta_l chico u oscila"| RC["Regimen C: Ambiguedad Aleatorica"]
    DET -->|"S_epist bajo, rho < 0.75 y cota Teorema 3 OK"| RB["Regimen B: System 2 Resuelto"]

    RB --> VER["Ejecucion + Verificador Compuesto (API OK + sin correccion)"]
    VER -->|"Verificado OK"| S12["Buffer Sueno Nivel 1 (router k=0) y Nivel 2 (.toolpack)"]
    RC --> S3C["Buffer Frontera CDNV (Sueno Nivel 3C)"]
    RD --> ESC["Escalar a Oraculo / RAG / Humano (0 alucinacion)"]
    ESC --> S3D["ABTT + Clustering en S^(D-1) -> Nuevo .toolpack + Recalibrar U_r (Nivel 3D)"]
```

---

## 4. Análisis de Complejidad, Memoria y Latencia

Para un modelo base `Qwen3.5-4B` ($D = 2560$), con rango de subespacio $r = 64$, $C = 12$ clases y $M = 6$ prototipos por clase:

| Operación | Complejidad | Memoria Adicional | Latencia Estimada (CPU AVX2 / CUDA) |
|---|---|---|---|
| Proyección estable $v_\perp^{\mathrm{raw}} = z - U_r^{\mathrm{raw}}((U_r^{\mathrm{raw}})^\top z)$ | $2rD = 327{,}680$ FLOPs | `320 KB` FP16 | `~14 µs` CPU / `< 4 µs` CUDA |
| Mahalanobis paralelo $d_M(z)$ vía $U_r^\top (z - \mu_{\mathrm{ID}})$ | $rD = 163{,}840$ FLOPs | `320 KB` FP16 | `~7 µs` CPU / `< 2 µs` CUDA |
| Trayectoria $\delta_t, \rho_t, \kappa_t$ ($K = 4$) | $O(KD) \approx 10{,}240$ FLOPs | `40 KB` | `< 1 µs` |
| Puntuación multiprototipo INT8 (`CODIRT03`) | $O(CMD) \approx 184{,}320$ ops | `166 KB` INT8 | `53.6 µs` (medido en C++) |
| Divergencia $\mathrm{JS}(p_0 \| p_K)$ y $H_{\mathrm{tok}}$ (`top-64`, solo si `prose`) | $O(64)$ sobre logits ya calculados | `0 KB` | `< 2 µs` |
| **Total Detector Epistémico Completo** | **$O((3r + CM)D)$** | **`~846 KB` totales** | **`< 0.08 ms` (< 0.03% de una respuesta)** |

Frente a *Semantic Entropy* (*Nature*, 2024) [7], que requiere samplear entre `5` y `10` respuestas completas en texto (`+1,500 a +3,000 ms`, sobrecosto `500%–1000%`), el Detector Epistémico corre en menos de una décima de milisegundo y no depende de muestrear texto múltiple.

---

## 5. Consolidación Modular por Sueño (*Dream–Consolidate–Swap*) y Auto-Mejora Acotada

### 5.1 Los 3 Niveles de Sueño (y el Matiz Exacto del Valle en U)

A diferencia de un re-entrenamiento monolítico, el aprendizaje se divide en **tres niveles aislados**, cada uno con su presupuesto, verificador y mecanismo de reversión instantánea:

#### Nivel 1 — Consolidación del Enrutador Rápido (`k=4 → k=0`, 0 GPU, `< 2 s`)
- **Entrada:** Episodios de **Régimen B** donde el enrutador rápido `k=0` dudó ($P_0 < 0.70$), pero el bucle `k=4` convergió limpiamente ($\bar{\rho} < 0.70$, cumple la cota de margen del Teorema 3, y es estable bajo micro-perturbación de entrada $\langle z_4(x), z_4(x') \rangle > 0.98$).
- **Operación:** Incorporar $(z_0(x), \hat{c}_4)$ mezclado con la calibración histórica original (para impedir deriva) y recalibrar los $M$ prototipos INT8 del enrutador `k=0` en CPU (`166 KB`, `< 2 s`), verificando que la validación cruzada *leave-one-out* (`LOO`) no caiga antes del *hot-swap*.
- **Aclaración técnica importante (Invariante del Valle en U)**[^12]: En el motor actual, los cartuchos `.toolpack` se entrenan sobre el atractor final `K_exec = 4`. Por lo tanto, acelerar la decisión de enrutamiento de `k=4` a `k=0` mediante Sueño Nivel 1 ahorra el **100% de las capas CODI en consultas de `prose`** y elimina la latencia de decisión de enrutamiento (`128 L → 8.2 L` promedio), **pero al seleccionar un cartucho `.toolpack` el planificador igual completa los pasos restantes hasta el atractor `K=4` antes del commit**. Reducir también los pasos CODI de *ejecución* del cartucho requiere destilar el propio `.toolpack` en modo multi-$K$ (Sueño Nivel 2).

#### Nivel 2 — Refinación de Cartucho `.toolpack` con *Verified Experience Replay* (`~2–4 min` GPU)
- **Verificador Compuesto (Anti-Falsos-Positivos de `HTTP 200`):** Un error clásico en sistemas con herramientas es asumir que una respuesta técnica `HTTP 200 OK` equivale a acierto semántico (por ejemplo, silenciar el canal `"voice"` cuando el usuario pidió `"music"` devuelve `200 OK`, pero fue un error). Por ello, un episodio $(x, y)$ entra al buffer verificado $\mathcal{B}_c^{(t)}$ solo si cumple **ambas** condiciones:
  1. **Validación técnica:** esquema válido y ejecución sin error del ejecutor/API; **y**
  2. **Ausencia de señal negativa implícita del usuario:** en el turno siguiente (o ventana temporal corta), el usuario no deshace la acción, no repite el pedido reformulado ni emite una corrección explícita. *(Si existe corrección explícita seguida de un turno exitoso, se reconstruye el par limpio `(prompt_inicial → acción_corregida)`.)*
  Para cartuchos de **conocimiento puro** (sin herramientas), $\mathcal{V}(x, y) = 1$ exige validación externa explícita (aprobación humana, contraste contra documento fuente/RAG o verificador simbólico) — nunca prosa libre sin verificar.
- **Muestreo estratificado (Anti-*Popularity Drift*):** El buffer $\mathcal{B}_c^{(t)}$ se estratifica por función/tema con piso mínimo (`minority_floor = 1.0`) para evitar que una herramienta muy frecuente degrade a las herramientas menos usadas de la misma rama.
- **Pérdida anclada + Poda Sináptica `ASVD`:** Se entrena el candidato $\hat{\theta}_c$ con LoRA+ [15] mezclando $(1-\eta)\mathcal{D}_c^{(0)} + \eta\mathcal{B}_c^{(t)}$ ($\eta \in [0.15, 0.25]$) con ancla de divergencia KL contra la versión vigente $\theta_c^{(t)}$:
  $$\mathcal{L}_{\mathrm{sleep}}(\theta) = \mathbb{E}_{(x,y)\sim P_t}\!\Bigl[\mathcal{L}_{\mathrm{SFT}}(y \mid x; \theta) + \lambda_{\mathrm{CODI}}\,\mathrm{KL}_{\mathrm{plan}}(\theta) + \lambda_{\mathrm{anchor}}\,\mathrm{KL}\!\bigl(p_{\theta_c^{(t)}}(\cdot \mid x) \,\|\, p_\theta(\cdot \mid x)\bigr)\Bigr]$$
  Al finalizar, `Exact ASVD >= 0.98` [16] comprime el cartucho otra vez a `~14 MB` (poda sináptica), evitando que el tamaño o el ruido crezcan con los ciclos.

#### Nivel 3 — Cirugía de Frontera (3C) y Descubrimiento Autónomo de Cartuchos (3D)
- **Nivel 3C (Régimen C — fronteras borrosas):** Los pares de acciones/clases con mayor tasa de oscilación ($\bar{\kappa}$ alto, $\Delta_\ell$ bajo) guían la generación focalizada de pares contrastivos, auditados en `< 1 s` mediante el modelo ligero acoplado *Mini-Encoder*[^13] para comprobar que la varianza CDNV disminuyó antes de invertir tiempo de GPU.
- **Nivel 3D (Régimen D — frontera epistémica):**
  1. **Corrección de desplazamiento de idioma (*ABTT*) [12]:** Aunque $z_K$ en la capa final es altamente semántico, conserva un componente pequeño dependiente del idioma $\Delta_{\mathrm{lang}} = \mu_{\mathrm{ES}} - \mu_{\mathrm{EN}}$. Antes de agrupar consultas huérfanas, se resta el componente principal de idioma (*All-but-the-Top* / centrado por idioma) para que consultas bilingües de un mismo dominio desconocido caigan en **un único cluster esférico** en $\mathbb{S}^{D-1}$.
  2. **Fabricación del cartucho nuevo:** Cuando un cluster alcanza masa crítica ($N_{\mathrm{cluster}} \ge N_{\min}$ con cohesión coseno $> 0.75$) junto con resoluciones verificadas del oráculo/documentación, se entrena un nuevo `.toolpack` (`tool` o `knowledge`) y se añade a `CODIRT03`.
  3. **Recalibración obligatoria de $U_r$ (`0.165 s`):** Inmediatamente tras enchufar el cartucho $C+1$, **se recomputan $U_r^{\mathrm{raw}}, U_r, \Lambda_r$ y $(\mu_\perp, \sigma_\perp)$** incorporando los latentes del nuevo dominio, de modo que el Detector Epistémico deje de marcar como OOD el territorio recién aprendido.

---

### 5.2 Teorema 4 (Monotonía Empírica Acotada, Compuerta Doble contra *Goodhart's Law* y Prevención de Colapso)

Sea $\mathcal{E}_{\mathrm{gold}} = \mathcal{E}_{\mathrm{prose}} \cup \bigcup_{c=1}^{C} \mathcal{E}_c$ un conjunto de evaluación dorado inmutable (nunca utilizado para ajustar hiperparámetros) y sea $\mathcal{E}_{\mathrm{recent}}^{(t)}$ un conjunto *hold-out* fresco de episodios verificados de las últimas 48 horas (disjunto de $\mathcal{B}_{c^*}^{(t)}$). Denotemos el estado del sistema por $\Theta_t = (\theta_{\mathrm{base}},\, \{\theta_c^{(t)}\}_{c=1}^{C},\, R^{(t)})$.

**Teorema 4 (*Dual-Gated Bounded Monotonicity & Anti-Collapse*).**  
*Supóngase que en cada ciclo de sueño $t \to t+1$ sobre una única rama $c^*$ se cumplen:*
1. *(Aislamiento estructural)* $\theta_{\mathrm{base}}$ permanece congelado y toda rama hermana $c \ne c^*$ mantiene $\theta_c^{(t+1)} = \theta_c^{(t)}$.
2. *(Replay real acotado + verificador)* La mezcla de entrenamiento es $P_t = (1 - \eta)P_{\mathrm{real}}^{(0)} + \eta P_{\mathrm{verif}}^{(t)}$ con $0 < \eta < 0.5$, ancla $\lambda_{\mathrm{anchor}} > 0$ y muestreo estratificado por herramienta.
3. *(Compuerta Doble — Dual-Gate)* El candidato $\hat{\theta}_{c^*}$ reemplaza a $\theta_{c^*}^{(t)}$ únicamente si aprueba **dos pruebas independientes**:
   - **No-regresión en $\mathcal{E}_{\mathrm{gold}}$:** $J_{\mathcal{E}_{c^*}}(\hat{\theta}_{c^*}) \ge J_{\mathcal{E}_{c^*}}(\theta_{c^*}^{(t)})$ sin caída significativa (prueba de McNemar [18][^16]) y $J_{\mathcal{E}_{\mathrm{prose}}}(\hat{\theta}_{c^*}) \ge J_{\mathcal{E}_{\mathrm{prose}}}(\theta_{c^*}^{(t)}) - \epsilon_0$; **y**
   - **Ganancia genuina en datos frescos:** $J_{\mathcal{E}_{\mathrm{recent}}^{(t)}}(\hat{\theta}_{c^*}) > J_{\mathcal{E}_{\mathrm{recent}}^{(t)}}(\theta_{c^*}^{(t)}) + \delta_{\min}$.
   En caso contrario se conserva $\theta_{c^*}^{(t+1)} = \theta_{c^*}^{(t)}$.

*Entonces se verifican tres garantías:*
1. **Cero olvido catastrófico en ramas hermanas y prosa:** para todo $c \ne c^*$, las activaciones y respuestas del sistema son bit-exactamente idénticas ($J_{\mathcal{E}_c}(\Theta_{t+1}) = J_{\mathcal{E}_c}(\Theta_t)$).
2. **Sucesión empírica no decreciente en $\mathcal{E}_{\mathrm{gold}}$ con protección frente a sobreajuste adaptativo:** $J_{\mathcal{E}_{c^*}}(\Theta_{t+1}) \ge J_{\mathcal{E}_{c^*}}(\Theta_t)$ para todo $t \ge 0$, mientras que la exigencia de ganancia en el hold-out renovado $\mathcal{E}_{\mathrm{recent}}^{(t)}$ mitiga la ley de Goodhart / sobreajuste por selección múltiple sobre un hold-out fijo [13].
3. **Preservación estricta del soporte real (*Anti-Collapse*):** para todo evento medible $A$ del soporte original, la masa de probabilidad en la distribución de entrenamiento $P_t(A) \ge (1-\eta)P_{\mathrm{real}}^{(0)}(A) > 0$ permanece acotada inferiormente de forma uniforme para todo $t \to \infty$, impidiendo la degeneración de colas que origina el *model collapse* [8]. $\blacksquare$

**Demostración.**  
*(1)* Como los pesos de $\theta_{\mathrm{base}}$ y de cada $\theta_c$ ($c \ne c^*$) no cambian y el enrutador `CODIRT03` conserva sus prototipos de $c \ne c^*$ inalterados con softmax global, cualquier entrada enrutada a $c \ne c^*$ o a prosa ejecuta exactamente las mismas operaciones matriciales que en el paso $t$. *(2)* La no-decrecencia en $\mathcal{E}_{\mathrm{gold}}$ es inmediata por inducción desde la regla de aceptación; a diferencia de una compuerta única fija, requerir ganancia estricta $+\delta_{\min}$ sobre una muestra fresca $\mathcal{E}_{\mathrm{recent}}^{(t)}$ independiente de ciclos anteriores evita aceptar perturbaciones que solo memorizan $\mathcal{E}_{\mathrm{gold}}$ [13]. *(3)* En [8], el colapso ocurre cuando $P_{t+1} = \hat{P}(\theta_t)$ sustituye completamente a $P_{\mathrm{real}}^{(0)}$, haciendo que la probabilidad en las colas decaiga exponencialmente con $t$. Aquí la mezcla fija $(1-\eta) > 0.5$ garantiza $P_t(A) \ge (1-\eta)P_{\mathrm{real}}^{(0)}(A)$ independientemente de $t$, mientras $\lambda_{\mathrm{anchor}} > 0$ acota la divergencia KL por ciclo. $\blacksquare$

---

## 6. Ejemplos Desarrollados (Cálculos Consistentes y Ciclo Multi-Día)

### 6.1 Cálculo Numérico Consistente de los 5 Casos (4 Regímenes + *Prose Sink*)

Considérese un sistema con $D = 2560$, subespacio esférico sin centrar $U_r^{\mathrm{raw}}$ ($r = 64$, $\epsilon_p = 0.04$) calibrado sobre cuatro dominios conocidos (`audio`, `calendar`, `devops`, `prose`), con estadística in-distribution $\mu_\perp = 0.20$, $\sigma_\perp = 0.05$, $\tau_s = 0.65$, $\tau_\Delta = 0.12$, $\tau_H = 1.8$ nats. Evaluamos cinco consultas concretas:

| Consulta de entrada $x$ | $r_\perp^{\mathrm{raw}}(z_4)$ | Cota T2 $\sqrt{1-r_\perp^2}+\epsilon_p r_\perp$ | $s_{\max}(z_4)$ | $\Delta_\ell(z_4)$ | $\delta_0 \to \delta_3$ ($\bar{\rho}$) | $H_{\mathrm{tok}}$ / $\mathrm{JS}$ | Diagnóstico |
|---|---:|---:|---:|---:|---:|---:|---|
| **1.** *"Mute voice channel"* | `0.18` | `0.991` | `0.87` (`audio`) | `0.44` | frena `k=0` | — | **Régimen A (Reflejo)** |
| **2.** *"Bajame a cero el mic que acopla"* *(jerga nueva)* | `0.23` | `0.982` | `0.81` (`audio`) | `0.31` | `0.42→0.21→0.10→0.04` (`0.50`) | — | **Régimen B (Resuelto → Sueño L1/L2)** |
| **3.** *"Silenciá alertas del servicio en producción"* *(cruce `audio`/`devops`)* | `0.24` | `0.980` | `0.70` | `0.04` | `0.38→0.35→0.33→0.31` (`0.94`, $\bar{\kappa}=1.32$) | — | **Régimen C (Aleatórica → `top-2` / aclarar / L3C)** |
| **4.** *"Código KX-408 en controlador fotónico industrial"* *(fuera de dominio)* | `0.68` | `0.760` | `0.33` | `0.05` | `0.45→0.41→0.44→0.42` (`1.07`) | `2.9 / 0.41` | **Régimen D (OOD de dominio: $+9.6\sigma$ en $r_\perp^{\mathrm{raw}}$)** |
| **5.** *"¿Cuál es la tolerancia de torque de la brida M6 del equipo Alpha-9?"* *(cae en `prose`)* | `0.29` | `0.969` | `0.76` (`prose`) | `0.35` | `0.28→0.25→0.24→0.23` (`0.96`) | **`3.4 / 0.38`** | **Régimen D (*Prose Sink* detectado por $H_{\mathrm{tok}} + \mathrm{JS}$)** |

**Verificación aritmética directa de los Teoremas 2 y 3 sobre la tabla:**
- **Caso 4 (Teorema 2 exacto sin asumir $\mu_{\mathrm{ID}}=0$):** con $r_\perp^{\mathrm{raw}} = 0.68$ y $\epsilon_p = 0.04$, la cota superior exacta es $\sqrt{1 - 0.68^2} + 0.04 \times 0.68 = 0.7332 + 0.0272 = 0.7604$; el valor observado $s_{\max} = 0.33 \le 0.7604$ cumple la cota holgadamente y el z-score $(0.68 - 0.20)/0.05 = +9.6\sigma$ dispara inmediatamente $S_{\mathrm{epist}}^{\mathrm{dom}} \approx 0.98$.
- **Caso 2 (Teorema 3 con constante 2-Lipschitz de `CODIRT03`):** con $\bar{\rho} = 0.50$ y $\delta_3 = 0.04$, la cota de margen exigida es $\frac{2\bar{\rho}}{1-\bar{\rho}}\delta_3 = \frac{1.0}{0.5} \times 0.04 = 0.08$. Como el margen real de logits *LogSumExp* es $\Delta_\ell(z_4) = 0.31 > 0.08$, bajo contracción eventual **ningún paso adicional puede cambiar la clase `audio`**.
- **Caso 5 (Valor crítico de la 6.ª señal anti-*Prose-Sink*):** nótese que si solo miráramos $r_\perp^{\mathrm{raw}} = 0.29$ y $s_{\max} = 0.76$ (`prose`), el Caso 5 pasaría inadvertido como prosa normal; sin embargo, la alta entropía del primer token de contenido ($H_{\mathrm{tok}} = 3.4$ nats frente a $< 0.8$ nats en hechos conocidos como *"Tokio"*) combinada con $J_{\mathrm{readout}} = 0.38$ delata que el modelo base desconoce el dato propietario y activa la escalada de Régimen D sin alucinar.

### 6.2 Recorrido de un Bucle de Auto-Mejora Recursiva por Anillos

```mermaid
flowchart TD
    D1["Dia 1: Consultas sobre dominio nuevo (Regimen D: OOD dominio o Prose Sink)"] -->|"Escala a docs / oraculo (0 alucinacion)"| C1["ABTT (quita sesgo idioma) + Cluster esferico en S^(D-1)"]
    C1 -->|"Sueno Nivel 3D (~3 min GPU) + Recalibrar U_r (0.165 s)"| P1["Nuevo cartucho .toolpack (~14 MB, ASVD 0.98)"]
    P1 -->|"Dual-Gate OK -> Hot-Swap en CODIRT03 (0 downtime)"| D2["Dia 2: Consultas migran a Regimen B (k=4, 90%+ acierto)"]
    D2 -->|"Sueno Nivel 1 (router k=0, 0 GPU, 2 s) + Nivel 2 (replay verificado)"| D3["Dia 3: Enrutamiento instantaneo k=0 + precision refinada"]
    D3 -->|"Siguiente anillo: consultas compuestas multi-capa"| D4["Nueva Frontera Epistemica detectada"]
```

---

## 7. Evidencia Empírica Ya Medida y Protocolo Experimental Propuesto

Para mantener máxima transparencia científica, separamos explícitamente **los resultados ya medidos en hardware real (`Qwen3.5-4B`, 2× NVIDIA RTX 3090)** dentro del desarrollo de `codi-engine` del **protocolo experimental propuesto** para validar el Detector Epistémico completo.

### 7.1 Pilares ya verificados empíricamente en `codi-engine`

| Componente del Marco | Resultado Empírico Medido (Hardware Real, CUDA Nativo) | Subsistema Genérico en `codi-engine` |
|---|---|---|
| **Parada adaptativa de Banach (enrutador dual `k=0 / k=4`)** | Sobre un conjunto estratificado de `1.171` consultas (8 ramas de herramientas + prosa): **`94.53%`** de exactitud ($\Delta = 0.00\%$ vs. `k=4` fijo), frenando en `k=0` el **`93.6%`** de las veces (**`8.2` capas promedio = `15.6×` menos cómputo de enrutamiento**). | Subsistema de enrutamiento multiprototipo y runtime de inferencia |
| **Baja dimensión efectiva $D_{\mathrm{eff}}$ vía Gram** | $D_{\mathrm{eff}} = 33.7 \ll 2560$ calculado exactamente en **`0.165 s`** (`727×` más rápido que SVD), con exactitud *leave-one-out* del enrutador multiprototipo `99.83%` y razón de contracción media $\rho_{\mathrm{codi}} = 0.599$. | Subsistema de diagnóstico geométrico y particionado de corpus (CDNV) |
| **Poda sináptica sin pérdida (`Exact ASVD >= 0.98`)** | En 12 corridas consecutivas sobre dos ramas críticas (95 casos de prueba): reduce el tamaño de `.toolpack` un **`-50.9%`** (`29.77 → 14.62 MB`) con **`Δ = 0.0` pts** en rama estructurada y mejora de **`+1.1` a `+2.0` pts** en F1 de parámetros[^14]. | Subsistema de entrenamiento y compresión espectral de cartuchos |
| **Adaptador de *Readout* (`320 KB`) + pares contrastivos de estado** | Paridad Hadamard FP64 CUDA↔PyTorch **`cos = 1.000000`** (`rel_err = 2.77e-4`). En evaluación completa a 3.5 épocas sobre 95 casos (2 ramas críticas): **`90.5%`** acierto de función y **`71.6%`** coincidencia exacta (`+9.6` pts en la rama más difícil, `+9.7` pts en F1 de parámetros, **`0` falsas abstenciones** y `-5.9 ms` menos latencia total). | Kernels nativos CUDA/CPU y subsistema de entrenamiento modular |
| ***Mini-Encoder* acoplado (`30.6 MiB`)** | Destilado sobre el `.bacodi` real alcanza similitud coseno de validación **`0.9802`** a **`27,038` prompts/s**, habilitando auditorías CDNV en `< 1 s` durante el Sueño Nivel 3C. | Subsistema de destilación de encoder ligero acoplado |
| **Desconexión en caliente sin deriva (*Global Softmax*)** | Al desconectar un cartucho en vivo, mantener todas las clases en el denominador softmax con corte absoluto `top1.prob < prose_threshold` garantiza caída limpia a `prose` (`0` activaciones erróneas de capas hermanas). | Motor de enrutamiento nativo C++ y runtime Python |
| **Cartuchos de conocimiento puro (`pack_mode=knowledge`)** | Entrenamiento y carga sin gramática XML ni Trie restrictivo, coexistiendo en el mismo enrutador multiprototipo junto a cartuchos de herramientas. | Subsistema de entrenamiento, servidor interactivo y suite de verificación |

### 7.2 Protocolo Experimental Propuesto para Validar el Detector Epistémico (AUROC en Vivo)

Para validar cuantitativamente las predicciones de los Teoremas 2 y 3 (y el detector anti-*Prose-Sink*), proponemos el siguiente experimento reproducible sobre un modelo de prueba con 4 ramas de herramientas, prosa bilingüe (ES/EN) y **1 cartucho de conocimiento técnico propietario 100% ausente del preentrenamiento** (activable ON/OFF):

1. **Calibración in-distribution ($U_r^{\mathrm{raw}}, U_r, \Lambda_r$):** ajustar las bases sobre las activaciones nativas `.bacodi` de las 4 ramas de herramientas + prosa, excluyendo estrictamente el dominio técnico propietario.
2. **Evaluación sobre 4 grupos etiquetados disjuntos (con el cartucho propietario OFF):**
   - **G1 (ID Claro — Regímenes A/B):** consultas normales de herramientas y prosa factual conocida (ES/EN).
   - **G2 (ID Ambiguo — Régimen C):** consultas con datos faltantes o entidad ausente en el estado JSON.
   - **G3 (OOD de Dominio — Régimen D):** consultas técnicas sobre códigos propietarios con estructura de consulta especializada.
   - **G4 (*Prose Sink* — Régimen D):** preguntas en prosa natural sobre parámetros numéricos del manual propietario que el enrutador asigna a `prose`.
3. **Métricas de falsación:**
   - $\mathrm{AUROC}_{\mathrm{dom}}$[^17] separando **G3 vs (G1+G2)** únicamente con $(r_\perp^{\mathrm{raw}}, d_M, s_{\max})$.
   - $\mathrm{AUROC}_{\mathrm{prose}}$ separando **G4 vs prosa conocida de G1** añadiendo $(H_{\mathrm{tok}}, J_{\mathrm{readout}})$ — cuantificando exactamente cuánto aporta la 6.ª señal frente a $r_\perp^{\mathrm{raw}}$ solo.
   - $\mathrm{AUROC}_{\mathrm{aleat}}$ separando **G2 vs G1** mediante $(\Delta_\ell, \bar{\kappa})$ condicionado en $S_{\mathrm{epist}}$ bajo.
   - **Cierre del bucle (ON vs OFF):** tras activar el cartucho propietario (ON) y recalibrar $U_r^{\mathrm{raw}}$ (`0.165 s`), verificar simultáneamente la migración de G3+G4 desde Régimen D hacia A/B y el salto de exactitud factual desde `~0%` (OFF) hasta `~85–95%+` (ON).

---

## 8. Trabajo Relacionado y Posicionamiento

| Línea de Investigación | Referencias | Relación y Diferencia con Nuestra Propuesta |
|---|---|---|
| **Razonamiento latente continuo** | Coconut [1]; CODI [2] | Adoptamos el bucle latente continuo, pero explotamos la trayectoria completa $\gamma_K(x)$ como sensor metacognitivo y parada temprana sin modificar el modelo base. |
| **Profundidad recurrente en tiempo de prueba** | Recurrent-Depth / Looped Transformers [3] | Muestran que la divergencia entre iteraciones refleja dificultad/incertidumbre; aquí formalizamos la cota no autónoma de Cauchy acoplada a un enrutador multiprototipo 1-Lipschitz sobre un modelo híbrido cuantizado a 4 bits. |
| **Detección OOD vía subespacio ortogonal** | ViM [4]; NECO [5]; HARP [6] | Generalizamos el residuo ortogonal al espacio rotado Hadamard $Q_{\mathrm{res}}$ (Teorema 1), eliminando el supuesto de isotropía $\mu_{\mathrm{ID}}=0$ (Teorema 2) y añadiendo Mahalanobis paralelo + señal anti-*Prose-Sink*. |
| **Incertidumbre epistémica vs. aleatórica** | Semantic Entropy [7] | Evitamos el muestreo múltiple de texto (`5–10×` latencia), operando en `< 0.08 ms` antes de decodificar la respuesta completa. |
| **Compilación *System 2 → System 1*** | AlphaZero [10]; Consistency Models [9] | Trasladamos la destilación de punto fijo a la consolidación en CPU (`< 2 s`) del enrutador `k=0` y al replay verificado de cartuchos `.toolpack` de `~14 MB`. |
| **Prevención de *Model Collapse* y sobreajuste adaptativo** | Shumailov et al. [8]; Dwork et al. [13]; McNemar [18] | Blindamos la auto-mejora mediante aislamiento modular, replay real acotado $(1-\eta)$, verificador compuesto, poda `ASVD` [16] y Compuerta Doble (Teorema 4). |

---

## 9. Limitaciones, Modos de Falla y Guardrails de Seguridad

1. **Alucinación de alta confianza en hechos propietarios (límite del *Prose Sink*):** si el modelo base alucina un valor inventado con entropía artificialmente baja ($H_{\mathrm{tok}}$ bajo), la señal de *readout* en un solo paso puede no bastar. **Guardrail:** combinar con una micro-perturbación de $z_0$ (dispersión bajo perturbación) y prohibir que Sueño Nivel 2 ingiera conocimiento factual sin verificador externo explícito.
2. **Selección del rango $r$ de $U_r^{\mathrm{raw}}$:** un $r$ excesivamente bajo genera falsos positivos OOD en expresiones legítimas poco frecuentes; un $r$ excesivamente alto vuelve ciego a $r_\perp^{\mathrm{raw}}$. **Guardrail:** fijar $r$ automáticamente en el codo espectral ($\ge 95\%$ de energía acumulada o $r \approx 2 D_{\mathrm{eff}}$) y calibrar $(\mu_\perp, \sigma_\perp)$ sobre un split de validación independiente.
3. **Conservación de información en sistema cerrado:** ningún detector epistémico ni número de pasos latentes puede crear hechos del mundo que el sistema jamás observó. El valor del marco radica en **identificar exactamente qué falta consultar al entorno externo** y encapsular lo verificado en cartuchos modulares reversibles de `~14 MB`.
4. **Riesgo de punto de silla plano en $K$ finito:** al observar únicamente $K=4$ pasos, una trayectoria lenta en una meseta puede simular contracción temporal. **Guardrail:** exigir conjuntamente $\bar{\rho} < 0.75$, curvatura baja $\bar{\kappa} < 0.5$, margen $\Delta_\ell$ holgado y estabilidad bajo perturbación de entrada antes de admitir un episodio al Sueño Nivel 1.

---

## 10. Conclusión

La conjunción de **trayectorias latentes continuas bajo rotación ortogonal**, **enrutamiento multiprototipo 1-Lipschitz**, **cartuchos modulares comprimidos con `ASVD` (`~14 MB`)** y **verificadores reales de ejecución** permite diseñar un mecanismo práctico de **propiocepción epistémica** y **aprendizaje continuo acotado**.

El **Detector Epistémico** convierte la geometría de $\gamma_K(x)$ y la lectura temprana de logits en un diagnóstico de `< 0.08 ms` que distingue reflejo, esfuerzo resuelto, ambigüedad aleatórica y frontera epistémica (incluyendo el *Prose Sink*). Acoplado a una **Consolidación por Sueño en 3 Niveles con Compuerta Doble y *Hot-Swap* Atómico**, ofrece un camino verificable, reversible y libre de olvido catastrófico para que un motor local amplíe sus capacidades por anillos sin caer en *model collapse*.

---

## Notas al Pie

[^1]: **`codi-engine`** es un motor de inferencia local en C++20 (`CUDA`, `Metal`, `Vulkan` y `CPU AVX-512/AVX2`) diseñado para modelos híbridos con bucle latente continuo CODI y cartuchos modulares enchufables en caliente. Las referencias al código en este documento se indican de manera genérica por subsistema dado que la rama experimental aún no ha sido integrada a la rama principal.
[^2]: **Formato `.bacodi`:** archivo binario autocontenido de pesos cuantizados del modelo base congelado (incluye metadatos, vocabulario activo recortado, factores de rotación Hadamard $Q_{\mathrm{res}}$ y tensores cuantizados con verificación SHA-256).
[^3]: **Gated DeltaNet (GDN):** mecanismo de atención lineal recurrente con compuertas y actualización por regla delta que compone 24 de las 32 capas de `Qwen3.5-4B`, reduciendo el consumo de memoria KV respecto de atención cuadrática completa.
[^4]: **Enrutador multiprototipo INT8 (`CODIRT03`):** formato binario compacto (`~166 KB` para 12 clases × 6 prototipos) que almacena prototipos unitarios cuantizados a 8 bits con escalas y sesgos por clase, evaluado en C++ en `~53.6 µs`.
[^5]: **Cartucho `.toolpack` (`CODITP01`):** archivo binario modular que empaqueta los pesos LoRA rotados por Hadamard, su adaptador de lectura opcional, metadatos y (en modo herramienta) un Trie de decodificación especulativa. Puede cargarse o descargarse en memoria en `< 10 ms`.
[^6]: **Adaptador residual de *readout* (`READOUT_HEAD`):** adaptador LoRA de rango $r=32$ (`~320 KB` en FP16) insertado entre la normalización RMS final y la matriz congelada de proyección al vocabulario $W_{\mathrm{lm}}$, preservando exactamente la invarianza bajo $Q_{\mathrm{res}}$.
[^7]: **Modo herramienta vs. modo conocimiento (`pack_mode`):** un cartucho en modo `tool` entrena llamadas estructuradas `<tool_call>` con aceleración por Trie; un cartucho en modo `knowledge` desactiva el Trie y el formato XML para aportar conocimiento especializado en prosa libre.
[^8]: **Banco de evaluación de 1.171 consultas:** conjunto hold-out interno construido con particionado estricto sin fuga de datos (`0` solapamiento con entrenamiento) sobre 8 dominios de herramientas y prosa general, utilizado en la suite de verificación del módulo de enrutamiento del repositorio.
[^9]: **Implementación de Softmax Global en hot-unplug:** implementada de forma coherente tanto en el subsistema de enrutamiento nativo en C++ como en la tabla dual de parada temprana del runtime de inferencia de `codi-engine`.
[^10]: **Subsistema de diagnóstico geométrico CDNV:** componente del pipeline de preparación de corpus de `codi-engine` que calcula separabilidad direccional entre ramas, validación cruzada *leave-one-out* (`LOO`) del enrutador multiprototipo, razón de contracción $\rho_{\mathrm{codi}}$ y dimensión efectiva $D_{\mathrm{eff}}$ mediante la matriz de Gram.
[^11]: **Telemetría de logits de primer paso:** la API nativa del motor de inferencia expone los últimos logits activos del paso latente o de decodificación, permitiendo extraer los `top-64` valores en CPU para entropía y margen sin una pasada extra por la red.
[^12]: **Teorema del Valle en U (atractor $K_{\mathrm{exec}}$):** fenómeno observado empíricamente en `codi-engine` por el cual evaluar un cartucho `.toolpack` entrenado para $K=4$ sobre un paso intermedio $k=2$ degrada la exactitud en `-10.6` puntos al abandonar el atractor de salida. Por ello el planificador solo corta en `k=0` para `prose` y completa los pasos restantes hasta $K=4$ cuando se activa un cartucho.
[^13]: ***Mini-Encoder* acoplado al modelo:** encoder bidireccional compacto de 2 capas (`~30.6 MiB`) inicializado mediante proyección SVD de la matriz de *embeddings* del `.bacodi` y destilado en el subsistema de entrenamiento ligero para reproducir los latentes $z_K$ a `> 27,000` prompts/s.
[^14]: **Métricas `FnName`, `FnExact` y `Param F1`:** `FnName` mide el porcentaje de casos con selección exacta del nombre de función; `FnExact` exige coincidencia exacta simultánea de función y todos sus parámetros; `Param F1` mide el F1 armónico de pares clave-valor de parámetros extraídos.
[^15]: **Cuantización exacta de entrenamiento (*Exact-`.bacodi` QLoRA*):** técnica de entrenamiento modular en la que el entrenador desempaqueta y des-rota los tensores exactos cuantizados a 4 bits del archivo `.bacodi` congelado antes de ajustar los adaptadores LoRA, permitiendo que cada cartucho cancele la deriva real de cuantización sin sobrecosto en inferencia.
[^16]: **Prueba de McNemar [18]:** prueba estadística no paramétrica sobre muestras pareadas (las mismas preguntas evaluadas antes y después del sueño) que contrasta si la tasa de desacuerdos a favor del candidato supera significativamente las regresiones.
[^17]: **AUROC (*Area Under the Receiver Operating Characteristic Curve*):** métrica independiente de umbral en $[0.5, 1.0]$ que mide la probabilidad de que un ejemplo positivo (p. ej. una consulta OOD) reciba un puntaje epistémico estrictamente mayor que un ejemplo negativo (una consulta in-distribution). `1.0` indica separación perfecta; `0.5` equivale al azar.

---

## Referencias

[1] Hao, S., Sukhbaatar, S., Su, D., Li, X., Hu, Z., Weston, J., & Tian, Y. (2024). *Training Large Language Models to Reason in a Continuous Latent Space (Coconut)*. arXiv:2412.06769.

[2] Shen, Z., Yan, H., Zhang, L., Hu, Z., Du, Y., & He, Y. (2025). *CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation*. arXiv:2502.21074.

[3] Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. arXiv:2502.05171.

[4] Wang, H., Li, Z., Feng, L., & Zhang, W. (2022). *ViM: Out-Of-Distribution with Virtual-logit Matching*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2022), pp. 4921–4930.

[5] Ammar, M. B., Belkhir, N., Popescu, S., Manzanera, A., & Franchi, G. (2024). *NECO: NEural Collapse Based Out-of-distribution Detection*. International Conference on Learning Representations (ICLR 2024).

[6] *HARP: Hallucination Detection via Reasoning Subspace Projection* (2025). arXiv:2509.11536.

[7] Farquhar, S., Kossen, J., Kuhn, L., & Gal, Y. (2024). *Detecting hallucinations in large language models using semantic entropy*. Nature, 630, 625–630.

[8] Shumailov, I., Shumaylov, Z., Zhao, Y., Papernot, N., Anderson, R., & Gal, Y. (2024). *AI models collapse when trained on recursively generated data*. Nature, 631, 755–759.

[9] Song, Y., Dhariwal, P., Chen, M., & Sutskever, I. (2023). *Consistency Models*. International Conference on Machine Learning (ICML 2023). arXiv:2303.01469.

[10] Silver, D., Hubert, T., Schrittwieser, J., Antonoglou, I., Lai, M., Guez, A., Lanctot, M., Sifre, L., Kumaran, D., Graepel, T., Lillicrap, T., Simonyan, K., & Hassabis, D. (2018). *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play (AlphaZero)*. Science, 362(6419), 1140–1144.

[11] Ethayarajh, K. (2019). *How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings*. Proceedings of EMNLP-IJCNLP 2019, pp. 55–65.

[12] Mu, J., & Viswanath, P. (2018). *All-but-the-Top: Simple and Effective Postprocessing for Word Representations*. International Conference on Learning Representations (ICLR 2018).

[13] Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O., & Roth, A. (2015). *The reusable holdout: Preserving validity in adaptive data analysis*. Science, 349(6248), 636–638.

[14] Ashkboos, S., Mohtashami, A., Croci, M. L., Li, B., Cameron, P., Jaggi, M., Alistarh, D., Hoefler, T., & Hensman, J. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*. Advances in Neural Information Processing Systems (NeurIPS 2024).

[15] Hayou, S., Ghosh, N., & Yu, B. (2024). *LoRA+: Efficient Low Rank Adaptation of Large Models*. International Conference on Machine Learning (ICML 2024).

[16] Yuan, Z., Shang, Y., Song, Y., Wu, Q., Yan, Y., & Sun, G. (2023). *ASVD: Activation-aware Singular Value Decomposition for Compressing Large Language Models*. arXiv:2312.05821.

[17] Galanti, T., György, A., & Hutter, M. (2022). *On the Role of Neural Collapse in Transfer Learning*. International Conference on Learning Representations (ICLR 2022).

[18] McNemar, Q. (1947). *Note on the sampling error of the difference between correlated proportions or percentages*. Psychometrika, 12(2), 153–157.
