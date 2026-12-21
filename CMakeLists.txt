cmake_minimum_required(VERSION 3.20)
project(codi-engine VERSION 0.1.0 LANGUAGES CXX)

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

if(CODI_BUILD_TESTS)
    enable_testing()
    add_executable(test_format_parity tests/test_format_parity.cpp)
    target_link_libraries(test_format_parity PRIVATE codi::headers)
    target_compile_options(test_format_parity PRIVATE -Wall -Wextra -Werror)
    add_test(NAME format_parity COMMAND test_format_parity)
endif()
