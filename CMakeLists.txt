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
set(CODI_CUDA_ARCH "86" CACHE STRING "CUDA SM architecture (default 86 for RTX 3090)")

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

if(CODI_BUILD_TESTS)
    enable_testing()
    add_executable(test_format_parity tests/test_format_parity.cpp)
    target_link_libraries(test_format_parity PRIVATE codi::headers)
    target_compile_options(test_format_parity PRIVATE -Wall -Wextra -Werror)
    add_test(NAME format_parity COMMAND test_format_parity)
endif()
