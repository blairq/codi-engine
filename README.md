# `codi-engine`

Motor de inferencia independiente, determinista y saturador de ancho de banda de memoria para modelos híbridos **Qwen3.5 (Gated DeltaNet + Full-Attention GQA con compuerta + MLP SwiGLU)** con razonamiento latente continuo **CODI (`K=4`)**, rotación ortogonal **Hadamard** y cuantización de precisión mixta quirúrgica (`W4_SYM_G64`, `W4_SYM_G32`, `W8_SYM_PC`, `W16_FP16`, `W2_LLOYD_G64`, `W3_LLOYD_G64` + `KV INT8 H256`).

## Arquitectura

- `include/codi/format.hpp`: Contrato binario POD inmutable v1 (`.codi` / `.bacodi`, secciones alineadas a `16384 B`, tensores a `256 B`).
- `include/codi/engine.hpp`: API pública C++20 (`codi::Engine`: carga `mmap`, `prefill`, `step_codi`, `decode`, `hibernate`/`wake`, métricas `TurnStats`).
- `python/codi_dev/`: Modo `development` y oráculo numérico de referencia (`format_io.py`, `hadamard.py`, `quant.py`, `oracle.py`, `exporter.py`).
- `tests/`: Suite de verificación de paridad binaria C++20 vs Python, round-trip de cuantización y validación end-to-end de invariancia Hadamard + CODI `K=4`.

## Tests de Fase 1

```bash
testspane-run \
  --nombre "codi-engine fase1" \
  --pasos "paridad_binaria,roundtrip_quant,invariancia_codi" \
  --tope 300 --silencio 60 -- \
  /home/usuario/proyectos/broadcast-appliance/.venv-entrenar/bin/python \
  /home/usuario/proyectos/codi-engine/tests/run_phase1_tests.py
```
