cmake_minimum_required(VERSION 3.20)
project(codi-engine VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Interfaz pública de headers canónicos (cero dependencias externas)
add_library(codi_headers INTERFACE)
target_include_directories(codi_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(codi_headers INTERFACE cxx_std_20)
add_library(codi::headers ALIAS codi_headers)

option(CODI_BUILD_TESTS "Build C++ unit tests" ON)
option(CODI_ENABLE_CUDA "Build CUDA/PTX backend" ON)
option(CODI_ENABLE_VULKAN "Build Vulkan 1.2+ SPIR-V backend if Vulkan and glslc are available" ON)
set(CODI_CUDA_ARCH "75-real;80-real;86-real;89-real;89-virtual" CACHE STRING "CUDA SM architectures (Turing/Ampere/Ada + PTX forward-compat Blackwell)")

if(CODI_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_ARCHITECTURES ${CODI_CUDA_ARCH})

    add_library(codi SHARED
        src/bacodi_mmap.cpp
        src/engine_cuda.cpp
        src/codi_c_api.cpp
        kernels/cuda/sk_gemv_w4_w8.cu
        kernels/cuda/sk_gdn_fused.cu
        kernels/cuda/sk_qsa_prep_write.cu
        kernels/cuda/sk_qsa_decode.cu
        kernels/cuda/sk_qsa_reduce_gate_had.cu
        kernels/cuda/sk_mlp_swiglu_had.cu
        kernels/cuda/sk_codi_bridge.cu
        kernels/cuda/sk_lm_head_sample.cu
        kernels/cuda/sk_lora_toolpack.cu
    )
    target_include_directories(codi
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/kernels/cuda
    )
    target_link_libraries(codi PRIVATE CUDA::cudart)
    target_compile_options(codi PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Werror>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --ftz=true --ptxas-options=-v -lineinfo>
    )
    add_library(codi::codi ALIAS codi)

    add_executable(codi-cli src/codi_cli.cpp)
    target_link_libraries(codi-cli PRIVATE codi)
    target_compile_options(codi-cli PRIVATE -O3 -Wall -Wextra -Werror)
endif()

if(CODI_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
    find_program(CODI_GLSLC_EXECUTABLE glslc)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Vulkan_FOUND AND CODI_GLSLC_EXECUTABLE AND Python3_FOUND)
        set(CODI_VK_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/vulkan-gen")
        set(CODI_VK_EMBED_HDR "${CODI_VK_OUT_DIR}/vulkan_shaders_embedded.hpp")
        file(GLOB CODI_VK_SHADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/vulkan/*.comp")

        add_custom_command(
            OUTPUT "${CODI_VK_EMBED_HDR}"
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/build_vulkan.py"
                    --shaders-only --out-dir "${CODI_VK_OUT_DIR}"
            DEPENDS ${CODI_VK_SHADERS} "${CMAKE_CURRENT_SOURCE_DIR}/tools/build_vulkan.py"
            COMMENT "Compiling Vulkan SPIR-V compute shaders"
            VERBATIM
        )

        add_library(codi_vulkan SHARED
            src/bacodi_mmap.cpp
            src/engine_vulkan.cpp
            "${CODI_VK_EMBED_HDR}"
        )
        target_include_directories(codi_vulkan
            PUBLIC
                $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/src
                ${CODI_VK_OUT_DIR}
        )
        target_link_libraries(codi_vulkan PRIVATE Vulkan::Vulkan)
        target_compile_options(codi_vulkan PRIVATE -O3 -Wall -Wextra -Wno-missing-field-initializers)
        add_library(codi::vulkan ALIAS codi_vulkan)
    endif()
endif()

if(CODI_BUILD_TESTS)
    enable_testing()
    add_executable(test_format_parity tests/test_format_parity.cpp)
    target_link_libraries(test_format_parity PRIVATE codi::headers)
    target_compile_options(test_format_parity PRIVATE -Wall -Wextra -Werror)
    add_test(NAME format_parity COMMAND test_format_parity)
endif()
