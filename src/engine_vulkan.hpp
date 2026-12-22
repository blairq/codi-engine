// src/engine_vulkan.hpp — Backend Vulkan 1.2+ (SPIR-V) para codi-engine
#pragma once

#include "codi/c_api.h"

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Información específica del dispositivo Vulkan activo (útil para diagnóstico y benchmarks).
int codi_vulkan_get_device_info(codi_engine_t* eng,
                                char* name_buf,
                                size_t name_cap,
                                uint32_t* out_subgroup_size,
                                uint32_t* out_fp16_supported,
                                uint32_t* out_device_type);

#ifdef __cplusplus
}
#endif
