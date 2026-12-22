// src/engine_metal.hpp — Backend Apple Silicon Metal (MSL 3.0+) para codi-engine
#pragma once

#include "codi/c_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Información específica del dispositivo Metal activo (Apple M1/M2/M3/M4, etc.).
int codi_metal_get_device_info(codi_engine_t* eng,
                               char* name_buf,
                               size_t name_cap,
                               uint32_t* out_max_threads_per_threadgroup,
                               uint32_t* out_has_unified_memory,
                               uint64_t* out_recommended_max_working_set_bytes);

#ifdef __cplusplus
}
#endif
