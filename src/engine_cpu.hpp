// src/engine_cpu.hpp — Backend CPU multi-hilo (AVX-512 + AVX2/F16C + fallback escalar) para codi-engine
#pragma once

#include "codi/c_api.h"

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Cambia la cantidad de hilos activos del thread pool persistente en tiempo de ejecución.
// Si num_threads <= 0, restaura el valor por defecto (núcleos físicos detectados).
// Retorna la cantidad efectiva de hilos configurada, o -1 en caso de error.
int codi_cpu_set_threads(codi_engine_t* eng, int32_t num_threads);

// Consulta información de CPU, hilos activos e ISA compilada ("AVX-512", "AVX2+F16C", "SCALAR").
int codi_cpu_get_device_info(codi_engine_t* eng,
                             char* name_buf,
                             size_t name_cap,
                             uint32_t* out_threads,
                             char* isa_buf,
                             size_t isa_cap);

#ifdef __cplusplus
}
#endif
