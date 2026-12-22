// src/engine_vulkan.hpp — Backend Vulkan 1.2+ (SPIR-V) para codi-engine
#pragma once

#include "codi/c_api.h"

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Información específica del dispositivo Vulkan activo (útil para diagnóstico y benchmarks).
// out_subgroup_size reporta el wave size activo (p.ej. 32 en RDNA2/3/3.5/4, 64 en Vega/GCN5).
int codi_vulkan_get_device_info(codi_engine_t* eng,
                                char* name_buf,
                                size_t name_cap,
                                uint32_t* out_subgroup_size,
                                uint32_t* out_fp16_supported,
                                uint32_t* out_device_type,
                                uint32_t* out_coop_mat_supported);

#ifdef __cplusplus
}
#endif
