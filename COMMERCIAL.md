# Commercial Licensing (`codi-engine`)

**Licensor / Contact:** Jorge Ortega — **`ortegajorge@gmail.com`**  
**License File:** [`LICENSE`](LICENSE) (CODI Engine Source-Available License v1.0)

---

## English Summary

### 1. Free Community & Small-Commercial Tier (`<= USD 2,000 / month`)
You can download, build, modify, and deploy `codi-engine` **completely free of charge** for:
- Personal projects, prototyping, benchmarking, and open/academic research.
- Commercial products, APIs, appliances, or services whose **aggregate gross revenue** using `codi-engine` does **not exceed USD 2,000 per month**.

### 2. Commercial Per-Token License (`> USD 2,000 / month`)
If your product, API, hosted service, or organization generates **more than USD 2,000/month in gross revenue** (across all affiliated entities) from deployments using `codi-engine`:
- You must enter into a **Commercial License Agreement** with the Licensor.
- Licensing is **usage-based per served token** (counting prompt/input tokens + generated/output tokens served by the engine).
- **30-day grace period:** Once you cross USD 2,000/month for the first time, you have **30 calendar days** to contact **`ortegajorge@gmail.com`** and execute a Commercial License.
- **Built-in token accounting:** `codi-server` already exposes standard Prometheus counters (`codi_prompt_tokens_total` and `codi_generation_tokens_total` at `/metrics`) for transparent monthly usage reporting.
- Custom **volume tiers**, **enterprise flat-rate caps**, and **OEM / embedded appliance licenses** are also available upon request.

### How to Request a Commercial License
Send an email to **`ortegajorge@gmail.com`** with:
1. Your organization name and primary contact.
2. Brief description of your deployment (self-hosted API, appliance, SaaS, internal).
3. Estimated monthly Served Token volume (input + output tokens).

---

## Resumen en Español

### 1. Uso Gratuito — Comunidad y Comercial Pequeño (`<= USD 2.000 / mes`)
Podés descargar, compilar, modificar y usar `codi-engine` **totalmente gratis** para:
- Proyectos personales, prototipos, pruebas, educación e investigación académica.
- Productos comerciales, APIs, servicios o equipos propios cuya **facturación bruta mensual agregada** vinculada al uso de `codi-engine` **no supere los USD 2.000 por mes**.

### 2. Licencia Comercial por Token Servido (`> USD 2.000 / mes`)
Si tu producto, API, servicio o empresa factura **más de USD 2.000 por mes** (sumando entidades afiliadas) usando `codi-engine`:
- Debés contratar una **Licencia Comercial** con el titular de los derechos.
- El esquema comercial es **por cada token servido por el motor** (tokens de entrada/prompt + tokens generados/salida).
- **Período de gracia de 30 días:** Al superar por primera vez los USD 2.000/mes, contás con **30 días corridos** para escribir a **`ortegajorge@gmail.com`** y formalizar la licencia comercial.
- **Medición transparente:** `codi-server` ya incluye métricas Prometheus (`codi_prompt_tokens_total` y `codi_generation_tokens_total` en `/metrics`) para reportar el volumen mensual sin fricción.
- También existen acuerdos por volumen, topes mensuales empresariales y licencias OEM/appliance a medida.

### Contacto para Licencias Comerciales
Escribí a **`ortegajorge@gmail.com`** indicando nombre de tu empresa/proyecto, tipo de despliegue y volumen estimado de tokens mensuales.

---

> **Note on Third-Party Weights:** Base model weights (e.g. `Qwen3.5`) remain governed by their respective upstream licenses and are not covered by this license.
