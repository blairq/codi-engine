# Detección Epistémica en Trayectorias Latentes y Consolidación Modular por Sueño: Hacia un Aprendizaje Continuo Acotado en Arquitecturas CODI

**Autor:** Jorge Ortega (`ortegajorge@gmail.com`) — Proyecto `codi-engine`  
**Fecha:** Diciembre 2026  
**Tipo de documento:** Preprint Técnico / Especificación Matemática y Arquitectónica  
**Repositorio:** `codi-engine` (rama de investigación `feat/codi-math-ablation`)

---

## Resumen (*Abstract*)

Los modelos de lenguaje grandes (LLMs) desplegados en producción sufren tres limitaciones estructurales cuando se intenta dotarlos de aprendizaje continuo o auto-mejora: (i) **ceguera epistémica** —emiten alucinaciones con alta confianza sobre dominios fuera de distribución (OOD) porque solo observan probabilidades superficiales de salida—; (ii) **olvido catastrófico (*catastrophic forgetting*)** al actualizar pesos monolíticos; y (iii) **colapso de modelo (*model collapse*)** cuando se re-entrenan recursivamente sobre salidas propias sin verificación externa.

En este trabajo presentamos un marco matemático y arquitectónico que aprovecha la geometría dinámica de las **trayectorias de razonamiento latente continuo** $\gamma(x) = (z_0, z_1, \dots, z_K) \in (\mathbb{S}^{D-1})^{K+1}$ producidas por un modelo base congelado con pasos **CODI** (*Continuous Chain-of-Thought*) bajo rotación ortogonal de Hadamard $Q_{\mathrm{res}} \in O(D)$ y enrutamiento multiprototipo modular (`CODIRT03`). Definimos el **Detector Epistémico**, un operador de complejidad $O(D)$ (`< 0.02 ms`, ejecutado *antes de decodificar el primer token* e invariante al tokenizador y casi independiente del idioma) que combina cuatro invariantes geométricos: energía de desplazamiento $\delta_t$, tasa local de contracción de Banach $\rho_t$, residuo ortogonal fuera del subespacio efectivo $r_\perp(z_t)$ y similitud/margen prototípico $(s_{\max}, m)$.

Demostramos cuatro resultados teóricos: **(1)** invarianza ortogonal exacta de los cuatro invariantes bajo $Q_{\mathrm{res}}$; **(2)** separabilidad geométrica entre incertidumbre *aleatórica* (ambigüedad dentro del subespacio conocido) e incertidumbre *epistémica* (dominio no preentrenado o sin cartucho); **(3)** cota a posteriori de convergencia de Banach al punto fijo $z^*$; y **(4)** **monotonía acotada sin colapso** para una arquitectura de **Consolidación por Sueño en 3 Niveles con *Hot-Swap* Compuertado** (*Dream–Consolidate–Swap*) sobre cartuchos modulares `.toolpack` (~14 MB comprimidos por `ASVD` exacto). Mostramos además cómo esta arquitectura cierra un bucle de **auto-mejora recursiva acotada por anillos** (*Bounded Modular Recursive Self-Improvement*) respaldada por las mediciones empíricas ya obtenidas en `codi-engine` y proponemos el protocolo experimental de validación de AUROC epistémico en vivo.

---

## 1. Introducción y Motivación

### 1.1 El problema de los LLMs estáticos y la falacia de la auto-mejora monolítica

Un motor de inferencia convencional (`vLLM`, `llama.cpp`, `TensorRT-LLM`) trata al modelo como un bloque inmutable de miles de millones de parámetros. Si se requiere agregar nuevas herramientas, adaptar el sistema a la jerga real de los usuarios o incorporar un manual propietario no visto en el preentrenamiento, existen solo dos caminos clásicos, ambos defectuosos:

1. **Inyección en contexto (RAG / prompts gigantes con `<tools>`):** encarece el *prefill* en miles de tokens por turno, degrada la atención por distracción posicional y nunca compila el conocimiento en los pesos.
2. **Fine-tuning monolítico continuo:** modificar todos los pesos de un modelo único ante datos nuevos induce *catastrophic forgetting* sobre tareas previas; y si el modelo se re-entrena sobre sus propias respuestas generadas sin verificación estricta, converge al *model collapse* demostrado por Shumailov et al. (*Nature*, 2024), perdiendo las colas de la distribución real.

### 1.2 La oportunidad única del espacio latente continuo (CODI)

En `codi-engine` ya comprobamos empíricamente una arquitectura radicalmente distinta:

- Un **modelo base congelado** (`.bacodi`, `Qwen3.5-4B` cuantizado a `W4_g32 + lm8` bajo rotación Hadamard $Q_{\mathrm{res}}$) que **nunca se modifica** al agregar dominios.
- Un **loop latente continuo CODI** de $K$ pasos ($\mathcal{T}: \mathbb{S}^{D-1} \to \mathbb{S}^{D-1}$) que razona sin emitir tokens `<think>`.
- Un **router 100% modular** (`CODIRT03`, prototipos INT8 por clase independientes entre sí, `166 KB`, `53.6 µs`) con parada temprana adaptativa de Banach (`Dual Anytime k=0/k=4`).
- **Cartuchos modulares enchufables en caliente** (`.toolpack` de `~14.6 MB` con `Exact ASVD >= 0.98` + `Readout Residual Adapter` de `320 KB`), tanto en modo herramienta (`--pack-mode tool`) como en modo conocimiento puro sin XML (`--pack-mode knowledge`).

Al medir la parada temprana de Banach en `eval_1171` descubrimos un fenómeno geométrico clave: **en `k=0` (0 capas CODI ejecutadas), el `93.6%` de las consultas claras ya cae dentro del cono de clase de `k=4`**, permitiendo frenar en `8.2` capas promedio (`15.6×` menos cómputo que `128 L`) con `Δ = 0.00%` de pérdida (`94.53%`). Solo el `6.4%` ambiguo o complejo activa el razonamiento latente profundo $k = 1 \dots 4$.

Esta observación dispara dos preguntas fundamentales que estructuran el presente paper:

> **Pregunta 1 (Detección Epistémica):** *¿Puede la geometría de la trayectoria completa $\gamma(x) = (z_0, \dots, z_K)$ sobre $\mathbb{S}^{D-1}$ distinguir —antes de generar un solo token y de forma agnóstica al tokenizador y casi independiente del idioma— cuándo el modelo dominó la consulta, cuándo dudó y la resolvió, cuándo el pedido es ambiguo, y cuándo el tema simplemente **no estaba preentrenado**?*
>
> **Pregunta 2 (Sueño Modular y RSI Acotado):** *Al detectar exactamente cuándo el sistema "entró a pensar y salió convergido" vs. cuándo tocó su frontera epistémica, ¿podemos construir un ciclo de refinación offline ("sueño") con verificador y hot-swap atómico de `.toolpack` que produzca auto-mejora recursiva real sin colapso ni olvido?*

---

## 2. Preliminares: Dinámica Latente CODI sobre la Hiperesfera Rotada

### 2.1 Espacio de estados y operador latente congelado

Sea $\mathcal{X}$ el conjunto de entradas de usuario en cualquier idioma. Tras el *prefill* a través de las $L$ capas del modelo base congelado ($L = 32$, dimensión residual $D = 2560$), obtenemos el estado oculto pre-normalización final $h^{(0)} \in \mathbb{R}^D$ y su proyección sobre la hiperesfera unitaria (o escalada a radio $\sqrt{D}$):

$$z_0 = \Pi_{\mathbb{S}}(h^{(0)}) = \frac{h^{(0)}}{\|h^{(0)}\|_2 + \varepsilon} \in \mathbb{S}^{D-1}$$

Cada paso latente CODI $t \in \{0, 1, \dots, K-1\}$ realimenta la representación normalizada al mismo *backbone* congelado condicionada en la caché KV/GDN acumulada $\mathcal{C}_t(x)$:

$$h^{(t+1)} = F_{\text{base}}\bigl(\mathrm{RMSNorm}(h^{(t)});\, \mathcal{C}_t(x)\bigr), \qquad z_{t+1} = \Pi_{\mathbb{S}}(h^{(t+1)}) \in \mathbb{S}^{D-1}$$

Definimos el operador de transición condicional $\mathcal{T}_x: \mathbb{S}^{D-1} \to \mathbb{S}^{D-1}$ tal que $z_{t+1} = \mathcal{T}_x(z_t)$. La **trayectoria latente** de profundidad $K$ es la tupla ordenada:

$$\gamma_K(x) = \bigl(z_0,\, z_1,\, \dots,\, z_K\bigr) \in (\mathbb{S}^{D-1})^{K+1}$$

### 2.2 Rotación Ortogonal Hadamard $Q_{\mathrm{res}}$

En el formato binario `.bacodi`, el espacio residual del motor nativo opera bajo una transformación ortogonal fija $Q_{\mathrm{res}} \in O(D)$ ($Q_{\mathrm{res}}^\top Q_{\mathrm{res}} = I_D$) construida como producto de signos aleatorios deterministas $S$ y bloques Hadamard de Walsh–Sylvester $H$:

$$\tilde{z}_t = Q_{\mathrm{res}}\, z_t \in \mathbb{S}^{D-1}$$

Todo vector de prototipo $\tilde{p}_{c,m} = Q_{\mathrm{res}}\, p_{c,m}$ en `CODIRT03` y todo adaptador `.toolpack` (incluyendo `READOUT_HEAD = 12`) vive directamente en este espacio rotado.

### 2.3 Geometría Multiprototipo (`CODIRT03`) y Subespacio Efectivo ($U_r$)

Sea $\mathcal{C} = \{0, 1, \dots, C-1\}$ el conjunto de clases instaladas (con clase $0$ reservada para prosa general y $1 \dots C-1$ para cartuchos `.toolpack` de herramientas o conocimiento). Cada clase $c$ está representada de forma **100% independiente** por $M$ prototipos unitarios $\{p_{c,m}\}_{m=1}^M \subset \mathbb{S}^{D-1}$ con temperatura $\tau > 0$ y sesgo $b_c$:

$$\ell_c(z) = \frac{1}{\tau}\log\!\left(\sum_{m=1}^{M} \exp\!\bigl(\tau \langle z, p_{c,m} \rangle\bigr)\right) + b_c, \qquad P(c \mid z) = \frac{\exp(\ell_c(z))}{\sum_{j=0}^{C-1} \exp(\ell_j(z))}$$

Adicionalmente, dada la matriz de latentes calibrados in-distribution $Z_{\mathrm{ID}} \in \mathbb{R}^{N \times D}$ (la misma usada por `CDNV v2`), definimos la matriz de Gram centrada $G = \frac{1}{N} \bar{Z}_{\mathrm{ID}}^\top \bar{Z}_{\mathrm{ID}} \in \mathbb{R}^{D \times D}$ con descomposición espectral:

$$G = \sum_{i=1}^{D} \lambda_i u_i u_i^\top, \qquad \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_D \ge 0$$

La **dimensión efectiva** (*effective rank* de participación) viene dada por la identidad exacta de Frobenius de Gram (calculable en `0.165 s` sin SVD sobre $N \times D$):

$$D_{\mathrm{eff}} = \frac{\bigl(\mathrm{tr}(G)\bigr)^2}{\mathrm{tr}(G^2)} = \frac{\left(\sum_{i=1}^D \lambda_i\right)^2}{\sum_{i=1}^D \lambda_i^2}$$

En `Qwen3.5-4B` ($D = 2560$), medimos empíricamente en `CDNV v2` que $D_{\mathrm{eff}} \approx 33.7 \ll 2560$. Es decir, **más del 98% de la varianza semántica de un dominio real vive en un subespacio de rango $r \ll D$** (típicamente $r \in [32, 128]$, cubriendo $\ge 95\%$ de la energía espectral):

$$U_r = [u_1, u_2, \dots, u_r] \in \mathbb{R}^{D \times r}, \qquad U_r^\top U_r = I_r$$

El complemento ortogonal $\mathcal{V}_\perp = \mathrm{span}(U_r)^\perp$ de dimensión $D - r \approx 2496$ constituye el espacio donde proyectan las novedades fuera de soporte.

---

## 3. El Detector Epistémico: Formulación Matemática y Teoremas

### 3.1 Los Cinco Invariantes Geométricos de $\gamma_K(x)$

Dada una trayectoria $\gamma_K(x) = (z_0, \dots, z_K)$ y las estadísticas precomputadas $(\mu_{\mathrm{ID}}, U_r, \{p_{c,m}\})$, definimos cinco magnitudes escalares evaluables en $O(rD + CMD)$:

1. **Desplazamiento por paso y Energía de Pensamiento:**
   $$\delta_t(x) = \|z_{t+1} - z_t\|_2 = \sqrt{2\bigl(1 - \langle z_{t+1}, z_t \rangle\bigr)}, \qquad E_{\mathrm{think}}(x) = \sum_{t=0}^{K-1} \delta_t(x)$$
2. **Tasa Local de Contracción de Banach:**
   $$\rho_t(x) = \frac{\delta_t(x)}{\delta_{t-1}(x) + \varepsilon}, \qquad \bar{\rho}(x) = \max_{1 \le t \le K-1} \rho_t(x)$$
3. **Curvatura Angular (Indicador de Oscilación / Zigzag):**
   $$\kappa_t(x) = 1 - \frac{\langle z_{t+1} - z_t,\; z_t - z_{t-1} \rangle}{\delta_t(x)\,\delta_{t-1}(x) + \varepsilon} \in [0, 2]$$
   Un avance suave hacia un atractor cumple $\kappa_t \approx 0$; un rebote entre dos conos opuestos produce $\kappa_t \to 2$.
4. **Residuo Ortogonal al Subespacio Efectivo (Energía OOD, estilo ViM/NeCo/HARP):**
   Sea $v_t = \Pi_{\mathbb{S}}(z_t - \mu_{\mathrm{ID}})$ o directamente $z_t$ centrado:
   $$r_\perp(z_t) = \bigl\|(I_D - U_r U_r^\top)(z_t - \mu_{\mathrm{ID}})\bigr\|_2 = \sqrt{\|z_t - \mu_{\mathrm{ID}}\|_2^2 - \bigl\|U_r^\top (z_t - \mu_{\mathrm{ID}})\bigr\|_2^2}$$
   *(Nótese la identidad de Pitágoras: NO se forma nunca la matriz $D \times D$; basta un producto matriz-vector $U_r^\top (z_t - \mu_{\mathrm{ID}}) \in \mathbb{R}^r$, es decir $rD$ multiplicaciones!)*
5. **Alineación Prototípica Máxima, Margen Inter-Clase y Entropía:**
   Sean $s_c(z_t) = \max_{1 \le m \le M} \langle z_t, p_{c,m} \rangle$, y $s_{(1)}(z_t) \ge s_{(2)}(z_t)$ los dos mayores valores sobre $c \in \mathcal{C}$:
   $$s_{\max}(z_t) = s_{(1)}(z_t), \qquad m(z_t) = s_{(1)}(z_t) - s_{(2)}(z_t), \qquad H(z_t) = -\sum_{c=0}^{C-1} P(c \mid z_t) \log P(c \mid z_t)$$

---

### 3.2 Teoremas Fundamentales y Demostraciones

#### Teorema 1 (Invarianza Ortogonal Exacta bajo Rotación Hadamard $Q_{\mathrm{res}}$)
*Sean $\tilde{z}_t = Q_{\mathrm{res}} z_t$, $\tilde{\mu}_{\mathrm{ID}} = Q_{\mathrm{res}} \mu_{\mathrm{ID}}$, $\tilde{U}_r = Q_{\mathrm{res}} U_r$ y $\tilde{p}_{c,m} = Q_{\mathrm{res}} p_{c,m}$ para cualquier matriz ortogonal $Q_{\mathrm{res}} \in O(D)$. Entonces los cinco invariantes geométricos $(\delta_t, \rho_t, \kappa_t, r_\perp, s_{\max}, m, H)$ son **idénticos bit-a-bit (en aritmética exacta)** en el espacio rotado `.bacodi` y en el espacio original HF.*

**Demostración.**  
Para todo par $a, b \in \mathbb{R}^D$, la ortogonalidad $Q_{\mathrm{res}}^\top Q_{\mathrm{res}} = I_D$ implica $\langle Q_{\mathrm{res}} a, Q_{\mathrm{res}} b \rangle = a^\top Q_{\mathrm{res}}^\top Q_{\mathrm{res}} b = \langle a, b \rangle$ y $\|Q_{\mathrm{res}} a\|_2 = \|a\|_2$. Por lo tanto:
1. $\|\tilde{z}_{t+1} - \tilde{z}_t\|_2 = \|Q_{\mathrm{res}}(z_{t+1} - z_t)\|_2 = \delta_t$, de donde $\tilde{\rho}_t = \rho_t$ y $\tilde{\kappa}_t = \kappa_t$.
2. $\langle \tilde{z}_t, \tilde{p}_{c,m} \rangle = \langle z_t, p_{c,m} \rangle$, preservando exactamente $s_{\max}, m, \ell_c$ y $H$.
3. Para el residuo ortogonal, puesto que $\tilde{U}_r^\top \tilde{U}_r = U_r^\top Q_{\mathrm{res}}^\top Q_{\mathrm{res}} U_r = I_r$:
   $$\tilde{U}_r^\top (\tilde{z}_t - \tilde{\mu}_{\mathrm{ID}}) = U_r^\top Q_{\mathrm{res}}^\top Q_{\mathrm{res}} (z_t - \mu_{\mathrm{ID}}) = U_r^\top (z_t - \mu_{\mathrm{ID}})$$
   y por tanto $\tilde{r}_\perp(\tilde{z}_t) = \sqrt{\|\tilde{z}_t - \tilde{\mu}_{\mathrm{ID}}\|_2^2 - \|\tilde{U}_r^\top (\tilde{z}_t - \tilde{\mu}_{\mathrm{ID}})\|_2^2} = r_\perp(z_t)$. $\blacksquare$

**Consecuencia práctica:** El Detector Epistémico **NO necesita des-rotar el vector residual** ni cargar pesos PyTorch: opera directo sobre `ws.x_res` en el runtime C++/CUDA del `.bacodi` con costo nulo de transformación.

---

#### Teorema 2 (Separabilidad Geométrica: Incertidumbre Aleatórica vs. Epistémica)
*Considérese un punto $z \in \mathbb{S}^{D-1}$ con $z - \mu_{\mathrm{ID}} = v_\parallel + v_\perp$, donde $v_\parallel = U_r U_r^\top (z - \mu_{\mathrm{ID}}) \in \mathcal{V}_\parallel$ y $v_\perp = (I_D - U_r U_r^\top)(z - \mu_{\mathrm{ID}}) \in \mathcal{V}_\perp$. Supóngase que todos los prototipos de clases conocidas satisfacen $\|(I_D - U_r U_r^\top)(p_{c,m} - \mu_{\mathrm{ID}})\|_2 \le \epsilon_p \ll 1$ (concentración en el subespacio efectivo). Entonces:*

1. ***(Incertidumbre Aleatórica / Frontera Inter-Clase)*** *Si $z$ pertenece a la frontera entre dos clases conocidas $c_1, c_2$ dentro del soporte, entonces $r_\perp(z) = \|v_\perp\|_2$ es pequeño, $s_{\max}(z)$ permanece alto, pero el margen $m(z) = s_{c_1}(z) - s_{c_2}(z) \approx 0$ y la entropía $H(z) \ge \log 2 - O(m)$.*
2. ***(Incertidumbre Epistémica / Dominio No Preentrenado OOD)*** *Si $z$ presenta una componente novedosa sustancial $r_\perp(z) = \|v_\perp\|_2$, entonces para **todo** prototipo conocido $p_{c,m}$ la similitud coseno queda acotada superiormente por:*
   $$\langle z - \mu_{\mathrm{ID}},\, p_{c,m} - \mu_{\mathrm{ID}} \rangle \le \sqrt{\|z - \mu_{\mathrm{ID}}\|_2^2 - r_\perp(z)^2}\; \|p_{c,m} - \mu_{\mathrm{ID}}\|_2 + r_\perp(z)\,\epsilon_p$$
   *En particular, si $\mu_{\mathrm{ID}} \approx 0$ (esfera centrada) y $\epsilon_p \to 0$, entonces:*
   $$s_{\max}(z) \le \sqrt{1 - r_\perp(z)^2}$$

**Demostración.**  
Por ortogonalidad $\langle v_\parallel, w_\perp \rangle = 0$ y Cauchy–Schwarz en cada subespacio:
$$\langle z - \mu_{\mathrm{ID}}, p - \mu_{\mathrm{ID}} \rangle = \langle v_\parallel, p_\parallel \rangle + \langle v_\perp, p_\perp \rangle \le \|v_\parallel\|_2 \|p_\parallel\|_2 + \|v_\perp\|_2 \|p_\perp\|_2$$
Como $\|v_\parallel\|_2 = \sqrt{\|z - \mu_{\mathrm{ID}}\|_2^2 - r_\perp(z)^2}$, $\|p_\parallel\|_2 \le \|p - \mu_{\mathrm{ID}}\|_2$ y $\|p_\perp\|_2 \le \epsilon_p$, se obtiene la desigualdad general. Cuando $\mu_{\mathrm{ID}} = 0$ y $\|z\|_2 = \|p\|_2 = 1$, $\|v_\parallel\|_2 = \sqrt{1 - r_\perp(z)^2}$, dando $s_{\max}(z) \le \sqrt{1 - r_\perp(z)^2} + \epsilon_p r_\perp(z)$. $\blacksquare$

**Interpretación geométrica crucial:** Un clasificador softmax estándar (o solo mirar la entropía $H(z)$) **confunde** un empate entre dos herramientas conocidas (aleatórica) con un tema totalmente desconocido (epistémica), porque ambos pueden producir entropía alta —o peor aún, un softmax sin componente ortogonal puede asignar `99%` de probabilidad a la clase menos lejana en OOD! El par **$(r_\perp(z),\, m(z))$** desacopla ambos ejes de forma ortogonal:

- **Aleatórica (Régimen C):** $r_\perp$ bajo $\;\land\;$ $s_{\max}$ alto $\;\land\;$ $m$ bajo.
- **Epistémica (Régimen D):** $r_\perp$ alto $\;\land\;$ $s_{\max}$ bajo (todos los prototipos quedan lejos simultáneamente).

---

#### Teorema 3 (Certificado de Convergencia de Banach a Posteriori)
*Si sobre un entorno cerrado $B \subset \mathbb{S}^{D-1}$ visitado por la trayectoria $\gamma_K(x)$ el operador latente $\mathcal{T}_x$ es una contracción con constante local $\bar{\rho} \in (0, 1)$ —esto es, $\delta_t \le \bar{\rho}\,\delta_{t-1}$ para $t = 1, \dots, K-1$—, entonces existe un único punto fijo atractor $z^* = \mathcal{T}_x(z^*) \in B$ y la distancia remanente del último estado latente $z_K$ al atractor está acotada sin conocer $z^*$ por:*

$$\|z_K - z^*\|_2 \le \frac{\bar{\rho}}{1 - \bar{\rho}}\,\delta_{K-1}(x) = \frac{\bar{\rho}}{1 - \bar{\rho}}\,\|z_K - z_{K-1}\|_2$$

*Además, si la clase ganadora $c^*$ posee un margen angular $\Delta_{\text{cone}} = \min_{c \ne c^*} \bigl(\langle z_K, p_{c^*} \rangle - \langle z_K, p_c \rangle\bigr) > \frac{2\bar{\rho}}{1 - \bar{\rho}}\,\delta_{K-1}(x)$, entonces ningún paso latente adicional $t > K$ puede cambiar la clase predicha.*

**Demostración.**  
Por desigualdad triangular y serie geométrica de la iteración de Banach:
$$\|z_{K+n} - z_K\|_2 \le \sum_{j=0}^{n-1} \|z_{K+j+1} - z_{K+j}\|_2 \le \sum_{j=0}^{n-1} \bar{\rho}^{j+1} \delta_{K-1} < \frac{\bar{\rho}}{1-\bar{\rho}}\,\delta_{K-1}$$
Tomando $n \to \infty$ resulta $\|z^* - z_K\|_2 \le \frac{\bar{\rho}}{1-\bar{\rho}}\delta_{K-1}$. Para cualquier $c \ne c^*$, como $\|p_{c^*} - p_c\|_2 \le 2$:
$$\langle z^*, p_{c^*} - p_c \rangle = \langle z_K, p_{c^*} - p_c \rangle + \langle z^* - z_K, p_{c^*} - p_c \rangle \ge \Delta_{\text{cone}} - 2\|z^* - z_K\|_2 > 0$$
luego el punto fijo $z^*$ pertenece estrictamente al mismo cono de Voronoi de $c^*$. $\blacksquare$

**Consecuencia práctica:** Este teorema fundamenta tanto la **parada temprana de Banach** (`Dual Anytime k=0/k=4`) como el **certificado de resolución** para saber si el modelo realmente *resolvió* su duda en Régimen B antes de admitir ese episodio al sueño.

---

### 3.3 Taxonomía Cognitiva de 4 Regímenes y Puntaje Epistémico Compuesto

Combinando el Teorema 2 y el Teorema 3, definimos dos puntajes normalizados en $[0, 1]$ calibrados sobre el conjunto de validación in-distribution (mediante percentiles $\mu_\perp, \sigma_\perp$ de $r_\perp$ sobre $Z_{\mathrm{ID}}$):

$$S_{\mathrm{epist}}(x) = \sigma\!\left(\alpha_1 \frac{r_\perp(z_K) - \mu_\perp}{\sigma_\perp} + \alpha_2 \bigl(\tau_s - s_{\max}(z_K)\bigr) + \alpha_3 \max(0,\, \bar{\rho}(x) - \rho_0)\right)$$

$$S_{\mathrm{aleat}}(x) = \bigl(1 - S_{\mathrm{epist}}(x)\bigr) \cdot \sigma\!\left(\beta_1 \bigl(\tau_m - m(z_K)\bigr) + \beta_2\, \bar{\kappa}(x)\right)$$

Esto induce una partición exacta de toda consulta entrante $x$ en **4 regímenes operacionales**, ejecutada antes del primer token:

| Régimen | Condición Geométrica sobre $\gamma_K(x)$ | Interpretación Cognitiva | Acción en Tiempo Real | Acción en el Ciclo de Sueño |
|---|---|---|---|---|
| **A. Reflejo (*System 1*)** | $H(z_0)$ bajo, $m(z_0) > \tau_m$, $r_\perp(z_0)$ bajo $\Rightarrow$ frena en `k=0` | Dominio conocido, sin ambigüedad | Ejecución instantánea (`0` capas CODI, `0 ms` extra) | Ninguna (ya compilado) |
| **B. Esfuerzo Resuelto (*System 2 → Aha!*)** | Duda en `k=0` ($k_{\mathrm{halt}} > 0$), pero $\bar{\rho} < 0.75$, $\bar{\kappa} < 0.5$, $H(z_K) \ll H(z_0)$, $r_\perp(z_K)$ bajo | Entró a pensar y **aterrizó estable** en un atractor conocido | Ejecuta cartucho `.toolpack` ganador en `K_exec = 4` | **Candidato a Sueño Nivel 1 (`k=4→k=0`) y Nivel 2 (si verificado `OK`)** |
| **C. Ambigüedad Aleatórica** | $r_\perp(z_K)$ bajo, $s_{\max}(z_K)$ moderado/alto, pero $m(z_K) < \tau_m$ o $\bar{\kappa} > 0.8$ (rebote entre 2 conos) | Entiende el dominio, pero falta información o hay choque entre 2 acciones | Pedir aclaración (`ask_clarification`) o multi-branch `top-2` | **Candidato a Sueño Nivel 3C (cirugía contrastiva de frontera CDNV)** |
| **D. Frontera Epistémica (OOD)** | $S_{\mathrm{epist}}(x) > \tau_E$ ($r_\perp(z_K)$ alto, $s_{\max}(z_K)$ bajo, sin contracción a ningún cono) | **Tema no preentrenado o cartucho ausente** (*"sé que no sé"*) | **NO alucinar:** escalar a teacher/RAG/humano o responder con abstención honesta | **Candidato a Sueño Nivel 3D (clustering esférico → nuevo `.toolpack`)** |

```mermaid
flowchart TD
    X["Prompt de usuario x (cualquier idioma)"] --> P["Prefill congelado (.bacodi) -> z_0"]
    P --> E0{"Chequeo k=0 (root_k0 + r_perp)"}
    E0 -->|"r_perp bajo y conf >= tau_banach"| RA["Regimen A: Reflejo System 1 (0L CODI)"]
    E0 -->|"Duda en k=0 (conf < tau o r_perp alto)"| LOOP["Loop CODI K=4 pasos: z_1..z_4"]
    LOOP --> DET["Detector Epistemico O(rD): delta_t, rho_t, kappa_t, r_perp, s_max, m"]
    DET -->|"r_perp alto y s_max bajo"| RD["Regimen D: Frontera Epistemica (OOD)"]
    DET -->|"r_perp bajo, m chico u oscila"| RC["Regimen C: Ambiguedad Aleatorica"]
    DET -->|"r_perp bajo, rho < 0.75, H_4 << H_0"| RB["Regimen B: System 2 Resuelto"]

    RB --> VER["Ejecucion + Verificador (API OK / sin correccion)"]
    VER -->|"Verificado OK"| S12["Buffer de Sueno Nivel 1 (k=4->k=0) y Nivel 2 (.toolpack)"]
    RC --> S3C["Buffer Frontera CDNV (Sueno Nivel 3C)"]
    RD --> ESC["Escalar a Teacher / RAG / Humano (0 alucinacion)"]
    ESC --> S3D["Clustering Esferico en S^(D-1) -> Nuevo .toolpack (Sueno Nivel 3D)"]
```

---

## 4. Análisis de Complejidad, Memoria y Latencia

Para un modelo `Qwen3.5-4B` ($D = 2560$), con rango de subespacio $r = 64$, $C = 12$ clases y $M = 6$ prototipos por clase:

| Operación | Complejidad | Memoria Extra | Latencia Estimada (CPU AVX2 / CUDA) |
|---|---|---|---|
| Proyección subespacio $U_r^\top (z_t - \mu_{\mathrm{ID}})$ | $O(rD) = 163{,}840$ FLOPs | `320 KB` FP16 (`160 KB` INT8) | `~8 µs` CPU / `< 2 µs` CUDA |
| Desplazamiento $\delta_t$, contracción $\rho_t$, curvatura $\kappa_t$ | $O(K D) \approx 10{,}240$ FLOPs | `40 KB` (buffer de 5 vectores) | `< 1 µs` |
| Scoring multiprototipo `CODIRT03` INT8 | $O(C M D) \approx 184{,}320$ ops | `166 KB` INT8 | `53.6 µs` (medido en C++) |
| **Total Detector Epistémico Completo** | **$O((r + CM)D)$** | **`~526 KB` totales** | **`< 0.07 ms` (< 0.02% de una respuesta)** |

Compárese con *Semantic Entropy* (*Nature*, 2024), que exige $5\text{--}10$ generaciones completas de texto (`+1,500 a +3,000 ms`, `500%–1000%` de sobrecosto) y no separa el subespacio ortogonal antes de decodificar.

---

## 5. Consolidación Modular por Sueño (*Dream–Consolidate–Swap*) y Auto-Mejora Recursiva Acotada

### 5.1 Los 3 Niveles de Sueño

A diferencia del *fine-tuning* monolítico, el motor separa el aprendizaje en **tres niveles de sueño** estrictamente aislados, con presupuesto, verificador y mecanismo de rollback propios:

#### Nivel 1 — Consolidación Rápida del Router (`k=4 → k=0`, 0 GPU, `< 2 s`)
- **Entrada:** Episodios de **Régimen B** donde `root_k0` dudó ($p_0 < 0.70$), pero `root_k4` contrajo fuerte ($\bar{\rho} < 0.70$, $p_4 > 0.95$, certificado por Teorema 3) y la invariancia bajo perturbación mínima de entrada (ej. permutación de claves JSON o micro-ruido $\epsilon$ con $\|\epsilon\| = 0.02$ en $z_0$) mantuvo $\langle z_4(x), z_4(x') \rangle > 0.98$.
- **Objetivo:** Incorporar $(z_0(x), \hat{c}_4)$ en `root_k0.codirouter` re-estimando los $M$ prototipos K-Means de la clase $\hat{c}_4$ mezclados con la calibración histórica.
- **Resultado:** Jerga nueva, modismos y expresiones cross-lingües de usuarios reales pasan de *System 2* (`128 L`) a *System 1* (`0 L`) sin tocar ni un peso del LLM y con riesgo de alucinación virtualmente nulo.

#### Nivel 2 — Refinación de Cartucho `.toolpack` por *Verified Experience Replay* (`~2–4 min` GPU)
- **Entrada:** Para una única rama $c$, el buffer de episodios del día que pasaron **verificación externa** $\mathcal{V}(x, y) = 1$:
  1. **Éxitos difíciles (Régimen B verificados):** `tool_call` ejecutado con `HTTP 200 / schema OK` y sin corrección del usuario en el turno siguiente.
  2. **Auto-correcciones en diálogo:** pares `(prompt_inicial → tool_call_corregido)` reconstruidos cuando un error de validación fue enmendado exitosamente en el turno $t+1$.
- **Función de pérdida anclada (anti-deriva):** sea $\mathcal{D}_c^{(0)}$ el corpus base de la rama $c$, $\mathcal{B}_c^{(t)}$ el buffer verificado del día (mezclado en proporción $\eta \in [0.15, 0.25]$), y $\theta_c^{(t)}$ los parámetros del cartucho vigente `v_t`:
  $$\mathcal{L}_{\text{sleep}}(\theta) = \mathbb{E}_{(x,y)\sim (1-\eta)\mathcal{D}_c^{(0)} + \eta\mathcal{B}_c^{(t)}}\!\Bigl[\mathcal{L}_{\mathrm{SFT}}(y \mid x; \theta) + \lambda_{\mathrm{CODI}}\,\mathrm{KL}_{\text{plan}}(\theta) + \lambda_{\mathrm{anchor}}\,\mathrm{KL}\!\bigl(p_{\theta_c^{(t)}}(\cdot \mid x) \,\|\, p_\theta(\cdot \mid x)\bigr)\Bigr]$$
- **Poda sináptica (`Exact ASVD_commit >= 0.98`):** al terminar las épocas de refinación, se calcula la descomposición SVD ponderada por activaciones en `commit + completion` y se trunca cada par $(A, B)$ reteniendo $\ge 98\%$ de energía activa. El cartucho resultante vuelve a pesar **`~14 MB`** —**nunca engorda con los ciclos de sueño**.

#### Nivel 3 — Cirugía de Frontera (3C) y Descubrimiento Autónomo de Cartuchos (3D)
- **Nivel 3C (Régimen C — fronteras borrosas):** los pares de acciones/clases con alta frecuencia de oscilación ($\bar{\kappa}$ alto, margen $m$ bajo) disparan la síntesis focalizada de ejemplos contrastivos (vía `gen_corpus v2`), auditados en `< 1 s` con el **`MiniEncoder`** acoplado al modelo para verificar que el `CDNV` cae antes de re-entrenar la rama.
- **Nivel 3D (Régimen D — frontera epistémica):** los vectores huérfanos $\{z_K(x_i)\}$ que excedieron $S_{\mathrm{epist}} > \tau_E$ se almacenan junto con la resolución verificada del oráculo/teacher/documentación. Mediante clustering esférico (K-Means / HDBSCAN coseno en $\mathbb{S}^{D-1}$), cuando un cluster huérfano alcanza masa crítica ($N_{\mathrm{cluster}} \ge N_{\min}$ con cohesión coseno $> 0.75$), el sistema **propone y entrena un nuevo cartucho `.toolpack`** (`--pack-mode tool` o `--pack-mode knowledge`) y lo incorpora en `CODIRT03` sin tocar ninguna rama existente.

---

### 5.2 Teorema 4 (Monotonía Acotada y Prevención de *Model Collapse* en *Gated Modular Sleep*)

Sea $J_{\mathrm{glob}}(\Theta_t)$ el rendimiento global del sistema sobre un conjunto de evaluación dorado fijo $\mathcal{E}_{\mathrm{gold}} = \mathcal{E}_{\mathrm{prose}} \cup \bigcup_{c=1}^{C} \mathcal{E}_c$, donde $\Theta_t = (\theta_{\mathrm{base}},\, \{\theta_c^{(t)}\}_{c=1}^{C},\, R^{(t)})$.

**Teorema 4 (*Bounded Monotonicity & Zero Catastrophic Forgetting*).**  
*Supóngase que en cada ciclo de sueño $t \to t+1$ sobre una única rama $c^*$ se cumplen tres invariantes estructurales:*
1. *(Base congelada y ortogonalidad modular)* $\theta_{\mathrm{base}}$ permanece inmutable y cada rama $c \ne c^*$ mantiene $\theta_c^{(t+1)} = \theta_c^{(t)}$.
2. *(Verificación de oráculo en el buffer)* Todo par $(x, y) \in \mathcal{B}_{c^*}^{(t)}$ satisface un verificador externo sin sesgo $\mathcal{V}(x, y) = 1$, y el aprendizaje usa mezcla de replay con $(1 - \eta)\mathcal{D}_{c^*}^{(0)}$ ($\eta < 0.5$) más ancla KL $\lambda_{\mathrm{anchor}} > 0$.
3. *(Compuerta de Hot-Swap)* El candidato $\hat{\theta}_{c^*}$ solo reemplaza a $\theta_{c^*}^{(t)}$ si:
   $$J_{\mathcal{E}_{c^*}}(\hat{\theta}_{c^*}) \ge J_{\mathcal{E}_{c^*}}(\theta_{c^*}^{(t)}) \quad \land \quad J_{\mathcal{E}_{\mathrm{prose}}}(\hat{\theta}_{c^*}) \ge J_{\mathcal{E}_{\mathrm{prose}}}(\theta_{c^*}^{(t)}) - \epsilon_0$$
   *y en caso contrario $\theta_{c^*}^{(t+1)} = \theta_{c^*}^{(t)}$.*

*Entonces:*
1. **Cero olvido en prosa y ramas hermanas:** para toda rama $c \ne c^*$ y para prosa general, el rendimiento no se degrada en ningún ciclo ($J_{\mathcal{E}_c}(\Theta_{t+1}) = J_{\mathcal{E}_c}(\Theta_t)$).
2. **Sucesión monótona no decreciente en el golden set:** $J_{\mathcal{E}_{c^*}}(\Theta_{t+1}) \ge J_{\mathcal{E}_{c^*}}(\Theta_t)$ para todo $t \ge 0$.
3. **Ausencia de colapso de distribución (*Anti-Collapse*):** la varianza de la distribución de entrenamiento efectiva $P_t = (1-\eta)P_{\mathrm{real}}^{(0)} + \eta P_{\mathrm{verif}}^{(t)}$ nunca degenera hacia las alucinaciones propias del modelo porque el soporte real $(1-\eta)P_{\mathrm{real}}^{(0)}$ permanece acotado inferiormente en cada paso y la divergencia paso a paso cumple $\mathrm{KL}(p_{\theta^{(t)}} \| p_{\theta^{(t+1)}}) \le C_{\mathrm{step}} / \lambda_{\mathrm{anchor}}$. $\blacksquare$

**Demostración (esquema).**  
(1) Como los pesos de $\theta_{\mathrm{base}}$ y de $\theta_c$ ($c \ne c^*$) son idénticos y el router `CODIRT03` es independiente por clase (con softmax global sobre todas las clases cargadas), las activaciones y logits de cualquier consulta enrutada a $c \ne c^*$ o a prosa son bit-exactamente idénticos antes y después del hot-swap. (2) Se sigue directamente por inducción de la regla de aceptación compuertada (3): si el candidato cae, se descarta, garantizando $J_{t+1} \ge J_t$. (3) En Shumailov et al. (*Nature*, 2024), el colapso ocurre cuando $P_{t+1} = \hat{P}(\theta_t)$ reemplaza a $P_{\mathrm{real}}$ (pérdida de soporte en las colas en $O(t)$ pasos). Aquí $P_t$ mantiene peso fijo $(1-\eta) > 0.5$ sobre $P_{\mathrm{real}}^{(0)}$ y el complemento $\eta$ está filtrado por $\mathcal{V}(x,y)=1$, por lo que la masa en toda región del soporte real permanece acotada inferiormente por $(1-\eta)P_{\mathrm{real}}^{(0)}(A) > 0$ para todo $t \to \infty$. $\blacksquare$

---

## 6. Ejemplos Desarrollados (Cálculos Numéricos y Ciclo Multi-Día)

### 6.1 Cálculo Numérico Comparativo de los 4 Regímenes

Supóngase un sistema con $D = 2560$, subespacio efectivo $r = 64$ calibrado sobre 4 dominios conocidos (`audio`, `calendar`, `devops`, `prose`) con estadística in-distribution $\mu_\perp = 0.22$, $\sigma_\perp = 0.06$, $\tau_s = 0.65$, $\tau_m = 0.08$, $\rho_0 = 0.75$. Evaluamos cuatro consultas concretas:

| Consulta de entrada $x$ | $r_\perp(z_4)$ | $s_{\max}(z_4)$ | Margen $m(z_4)$ | $\delta_0 \to \delta_3$ ($\bar{\rho}$) | $\bar{\kappa}$ | $S_{\mathrm{epist}}$ | Diagnóstico |
|---|---:|---:|---:|---:|---:|---:|---|
| **1.** *"Mute voice channel"* | `0.19` | `0.86` (`audio`) | `0.41` | frena en `k=0` (`0 L`) | `0.00` | `0.03` | **Régimen A (Reflejo)** |
| **2.** *"Bajame a cero el mic que acopla"* *(jerga nueva)* | `0.24` | `0.81` (`audio`) | `0.29` | `0.42 → 0.21 → 0.10 → 0.04` (`0.50`) | `0.14` | `0.08` | **Régimen B (Pensó y resolvió → Sueño L1/L2)** |
| **3.** *"Silenciá alertas del servicio de producción"* *(cruce `audio`/`devops`)* | `0.25` | `0.69` (`audio` vs `devops`) | `0.03` | `0.38 → 0.35 → 0.33 → 0.31` (`0.94`) | `1.32` | `0.19` | **Régimen C (Aleatórica → `top-2` / aclarar / Sueño 3C)** |
| **4.** *"Código de falla KX-408 en controlador fotónico industrial"* *(dominio no entrenado)* | `0.64` | `0.31` *(todos lejos)* | `0.04` | `0.45 → 0.41 → 0.44 → 0.42` (`1.07`) | `1.18` | **`0.96`** | **Régimen D (Frontera Epistémica → NO alucinar, escalar + Sueño 3D)** |

Obsérvese la verificación directa del **Teorema 2** en la Consulta 4:
- Con $r_\perp(z_4) = 0.64$, la cota superior teórica de similitud con cualquier prototipo del subespacio conocido es $\sqrt{1 - 0.64^2} = \sqrt{0.5904} = 0.768$, y al proyectar sobre una dirección aleatoria de un complemento de dimensión $2496$, la similitud esperada cae a $s_{\max} \approx 0.31 \ll 0.65$, mientras que el z-score de $r_\perp$ alcanza $(0.64 - 0.22)/0.06 = +7.0\,\sigma$!
- Y obsérvese el **Teorema 3** en la Consulta 2: con $\bar{\rho} = 0.50$ y $\delta_3 = 0.04$, la distancia remanente al punto fijo $z^*$ queda acotada por $\frac{0.50}{1 - 0.50} \cdot 0.04 = 0.04$, mucho menor que el semi-margen de cono $0.29 / 2 = 0.145$: **es matemáticamente imposible que un paso 5 cambie la clase `audio`**.

### 6.2 Recorrido Completo de un Bucle de Auto-Mejora Recursiva por Anillos

```mermaid
flowchart LR
    D1["Dia 1: Tema nuevo (Regimen D, r_perp = 7 sigma)"] -->|"Escala a docs/teacher, 0 alucinacion"| C1["Cluster esferico en S^(D-1) (ES + EN)"]
    C1 -->|"Sueno Nivel 3D (~3 min GPU)"| P1["Nuevo cartucho .toolpack (~14 MB, ASVD 0.98)"]
    P1 -->|"Hot-Swap en CODIRT03 (0 downtime)"| D2["Dia 2: Consultas pasan a Regimen B (k=4, 92%+ acierto)"]
    D2 -->|"Sueno Nivel 1 (k=4 -> k=0, 0 GPU, 2s)"| D3["Dia 3: Consultas frecuentes pasan a Regimen A (k=0, 15x mas rapido)"]
    D3 -->|"Siguiente anillo: consultas compuestas multi-capa"| D4["Nueva Frontera Epistemica detectada"]
```

---

## 7. Base Empírica Ya Medida en `codi-engine` y Protocolo de Validación Epistémica

### 7.1 Componentes ya verificados experimentalmente en CUDA real (`Qwen3.5-4B`, 2× RTX 3090)

Para mantener rigor científico estricto, separamos aquí lo **ya medido empíricamente** en `codi-engine` (más de 65 ablaciones controladas) de lo **propuesto para medición inmediata**:

| Pilar de la Arquitectura | Evidencia Empírica Medida en `codi-engine` | Fuente en Repo |
|---|---|---|
| **Contracción de Banach & `Dual Anytime k=0/k=4`** | `eval_1171`: **`94.53%`** exactitud (`Δ = +0.00%` vs `k=4` fijo), frenando en `k=0` el **`93.6%`** de las veces (**`8.2 L` promedio = `15.6×` menos capas**) | `tests/test_fase1_upgrades.py` |
| **Baja dimensión efectiva del subespacio $U_r$ (`CDNV v2`)** | $D_{\mathrm{eff}} = 33.7 \ll 2560$ calculado vía matriz de Gram en **`0.165 s`** (`727×` más rápido que SVD), `LOO-CODIRT03 = 99.83%`, $\rho_{\mathrm{codi}} = 0.599$ | `tools/train/corpus_tools.py` |
| **Poda sináptica sin pérdida (`Exact ASVD_commit >= 0.98`)** | Invicto en **12/12 corridas consecutivas**: reduce `.toolpack` **`-50.9%`** (`29.77 → 14.62 MB`) con `Δ = 0.0` pts en rama estructurada y **`+1.1` a `+2.0` pts** en Param F1 | `docs/es/historia-matematica-codi.md` |
| **`Readout Residual Adapter` (`READOUT_HEAD = 12`, `320 KB`)** | Paridad Hadamard FP64 CUDA↔PyTorch **`cos = 1.000000` (`rel_err = 2.77e-4`)**; en Fase 2 subió **`+9.6` pts** FnName/FnExact en rama compleja, **`+9.7` pts** Param F1, **`0` falsas abstenciones** y `-5.9 ms` menos latencia | `tests/test_readout_adapter.py`, Cap. 11 |
| **Mini-Modelo acoplado (`MiniEncoder`, `30.6 MiB`)** | Destilación sobre `.bacodi` real alcanza **`val_cos = 0.9802`** a **`27,038 prompts/s`** para auditoría `CDNV` `< 1 s` en Sueño Nivel 3C | `tests/test_mini_encoder.py` |
| **Hot-Unplug sin deriva a ramas hermanas (Softmax Global)** | Al desconectar una capa en `toolpack.hpp`, mantener todas las clases entrenadas en el denominador softmax + corte `top1.prob < prose_threshold` garantiza caída limpia a `prose` (`0` misroutings) | `include/codi/toolpack.hpp` |
| **Cartuchos de Conocimiento puro (`--pack-mode knowledge`)** | `.toolpack` sin Trie XML ni `<tool_call>`, pérdida uniforme, coexistiendo en el mismo `CODIRT03` que capas de herramientas | `tests/test_knowledge_pack.py` |

### 7.2 Protocolo Experimental Propuesto para Validar el Detector Epistémico (AUROC en Vivo)

Una vez entrenado el modelo de prueba con 4 ramas de herramientas + prosa (EN/ES) + 1 cartucho propietario de conocimiento 100% ausente del preentrenamiento (activable ON/OFF), el experimento de validación mide en una sola pasada CUDA:

1. **Ajuste de $U_r$ ($r \in \{16, 32, 64, 128\}$):** sobre los latentes `router_cal` de las ramas conocidas (`audio`, `calendar`, `devops`, `escalate`, `prose`), excluyendo estrictamente el dominio propietario.
2. **Evaluación sobre 3 particiones etiquetadas en `eval_holdout`:**
   - **ID Claro (Régimen A/B):** consultas normales de los 4 dominios de tools + prosa.
   - **ID Ambiguo (Régimen C):** consultas `ask_clarification` / `missing_state_entity` dentro de los 4 dominios.
   - **OOD Epistémico (Régimen D):** consultas del manual propietario con el cartucho **apagado (OFF)**.
3. **Métricas objetivo:**
   - $\mathrm{AUROC}_{\mathrm{epist}}$ separando **Régimen D vs (A+B+C)** usando únicamente $(r_\perp, s_{\max}, \bar{\rho})$ antes del primer token.
   - $\mathrm{AUROC}_{\mathrm{aleat}}$ separando **Régimen C vs (A+B)** usando $(m, \bar{\kappa}, H)$ condicionado en $r_\perp$ bajo.
   - **Verificación de cierre de bucle:** al encender el cartucho propietario (ON) y añadir sus prototipos en `CODIRT03` + actualizar $U_r$, verificar que el **mismo** conjunto de consultas migra de **Régimen D → Régimen A/B** (`S_epist` colapsa de `> 0.85` a `< 0.15`) y el acierto factual salta de `~0%` a `~90%+`.

---

## 8. Trabajo Relacionado y Posicionamiento

| Línea de Investigación | Referencia Representativa | Relación y Diferencia con `codi-engine` |
|---|---|---|
| **Razonamiento latente continuo** | **Coconut** (Hao et al., 2024); **CODI** (Shen et al., 2025) | Adoptamos el loop latente CODI, pero explotamos la *trayectoria completa* $\gamma_K(x)$ como sensor metacognitivo y parada temprana de Banach sin tocar la base. |
| **Transformers con profundidad recurrente** | **Ouro / Looped Transformers** (2025–2026) | Confirman que la divergencia entre iteraciones mide incertidumbre epistémica; aquí lo combinamos con $r_\perp$ y prototipos modulares `CODIRT03` en un motor híbrido GDN+Attn cuantizado a `W4`. |
| **OOD y alucinación vía subespacio ortogonal** | **ViM** (Wang et al., CVPR 2022); **NeCo** (Ammar et al., ICLR 2024); **HARP** (`arXiv:2509.11536`) | Reutilizamos el principio del residuo ortogonal $r_\perp$, pero demostrando su **invarianza exacta bajo rotación Hadamard $Q_{\mathrm{res}}$** (Teorema 1) y acoplándolo al cálculo Gram $D_{\mathrm{eff}}$ de `CDNV v2`. |
| **Incertidumbre epistémica vs. aleatórica en LLMs** | **Semantic Entropy** (Farquhar et al., *Nature* 2024); **Epistemic Steering** (2026) | Evitamos el costo $5\text{--}10\times$ de muestreo en texto; la detección ocurre en `< 0.07 ms` antes del primer token y es casi independiente del idioma. |
| **Compilación *System 2 → System 1*** | **AlphaZero** (Silver et al.); **Consistency Models** (Song et al., 2023) | Trasladamos la destilación de punto fijo al espacio latente CODI (`k=4 → k=0`) con actualización en CPU (`< 2 s`) de `root_k0.codirouter`. |
| **Prevención de *Model Collapse*** | **Shumailov et al.** (*Nature*, 2024) | Blindamos el sueño modular mediante el Teorema 4: base congelada, replay real $(1-\eta)$, verificador externo $\mathcal{V}$, ancla KL y *Gated Hot-Swap*. |

---

## 9. Limitaciones, Modos de Falla y Guardrails de Seguridad

1. **Alucinación de alta confianza dentro del subespacio (falso Régimen B):** si un prompt malicioso o engañoso imita el estilo superficial del dominio y aterriza en un atractor equivocado con $\bar{\rho}$ bajo, la geometría sola no garantiza verdad factual. **Guardrail:** el Sueño Nivel 2 **jamás** ingiere salidas sin verificador externo $\mathcal{V}(x, y) = 1$ (ejecución `OK`, validador de esquema, ausencia de corrección del usuario o fuente externa).
2. **Sensibilidad del rango $r$ de $U_r$:** un $r$ demasiado pequeño dispara falsos positivos OOD (aumenta $r_\perp$ en frases legítimas raras); un $r$ demasiado grande vuelve ciego al detector. **Guardrail:** fijar $r$ automáticamente a partir de la curva espectral de Gram en el codo de energía acumulada ($\ge 95\%$ o $r \approx 2 D_{\mathrm{eff}}$) y calibrar $(\mu_\perp, \sigma_\perp)$ sobre el split de validación `eval_holdout`.
3. **Deriva lenta en ciclos largos de Sueño Nivel 1:** si los usuarios cambian gradualmente de vocabulario, actualizar `root_k0` infinitamente sin ancla podría desplazar prototipos hacia zonas ruidosas. **Guardrail:** mantener una mezcla fija con el dataset de calibración original y exigir que el `LOO-CODIRT03` en `eval_holdout` nunca caiga antes del hot-swap de `root_k0`.
4. **Límite de información en sistema cerrado:** el Detector Epistémico **no** crea conocimiento nuevo por sí mismo; su valor es identificar con precisión quirúrgica *dónde* consultar al entorno y encapsular lo aprendido en cartuchos modulares de `~14 MB` sin tocar el resto del modelo.

---

## 10. Conclusión

La convergencia de cuatro piezas que rara vez coexisten en un mismo motor —**trayectorias latentes CODI bajo rotación ortogonal**, **enrutamiento multiprototipo modular (`CODIRT03`)**, **cartuchos `.toolpack` comprimidos con `ASVD` (`~14 MB`)**, y **verificadores reales de ejecución**— habilita un diseño concreto para dotar a un modelo local de **propiocepción epistémica** y **auto-mejora continua acotada**.

El **Detector Epistémico** convierte la geometría del espacio latente $\mathbb{S}^{D-1}$ en un termómetro metacognitivo de `< 0.07 ms` capaz de distinguir reflejo, esfuerzo resuelto, ambigüedad y desconocimiento genuino antes de emitir el primer token. Acoplado a una **Consolidación por Sueño en 3 Niveles con *Hot-Swap* Compuertado**, ofrece un camino verificable, reversible y libre de olvido catastrófico para que un agente local se vuelva simultáneamente más rápido, más preciso y más amplio con cada ciclo de operación.
