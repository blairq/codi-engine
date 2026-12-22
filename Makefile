# Makefile — codi-engine (CUDA multi-arch PTX + Vulkan 1.2/1.3 + CPU multi-ISA AVX-512/AVX2/Scalar)
.PHONY: help all cuda vulkan cpu metal test test-phase1 test-vulkan test-cpu test-metal release bench clean

PYTHON      ?= /home/usuario/proyectos/broadcast-appliance/.venv-entrenar/bin/python
BUILD_DIR   ?= build
CUDA_ARCH   ?= 75-real;80-real;86-real;89-real;89-virtual
CUDA_DEV    ?= 0
CPU_THREADS ?= 16
NPROC       ?= $(shell nproc 2>/dev/null || echo 8)

help:
	@echo "codi-engine — Targets disponibles:"
	@echo "  make all          Compila todos los backends (CUDA multi-arch + Vulkan + CPU multi-ISA)"
	@echo "  make cuda         Compila libcodi.so (sm_75/80/86/89 + PTX 89), codi-cli y libcodi_vulkan.so via CMake"
	@echo "  make vulkan       Compila shaders SPIR-V + build-vulkan/libcodi_vulkan.so (Wave32/64 + WMMA)"
	@echo "  make cpu          Compila CPU multi-ISA: AVX-512 (native), AVX2+F16C (x86-64-v3) y escalar"
	@echo "  make metal        Compila shaders MSL 3.0 (.metallib) + build-metal/libcodi_metal.dylib (macOS Apple Silicon)"
	@echo "  make release      Pipeline automatico completo: compila + audita ptxas (0 spills) + paridad + bench 3090"
	@echo "  make test         Corre todas las suites de paridad (Fase 1 + CUDA + Vulkan + CPU)"
	@echo "  make bench        Corre matriz compilada -O3 (30 tool-calls + 5 chats) en CUDA, CPU y Vulkan"
	@echo "  make clean        Borra directorios build/, build-vulkan/ y build-cpu/"
	@echo ""
	@echo "Variables: PYTHON=... CUDA_ARCH='$(CUDA_ARCH)' CUDA_DEV=$(CUDA_DEV) CPU_THREADS=$(CPU_THREADS)"

all: cuda vulkan cpu

cuda:
	cmake -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release -DCODI_CUDA_ARCH="$(CUDA_ARCH)"
	cmake --build $(BUILD_DIR) -j$(NPROC)
	ctest --test-dir $(BUILD_DIR) --output-on-failure

vulkan:
	$(PYTHON) tools/build_vulkan.py

cpu:
	$(PYTHON) tools/build_cpu.py

metal:
	$(PYTHON) tools/build_metal.py

release:
	$(PYTHON) tools/release.py --device $(CUDA_DEV) --cuda-arch "$(CUDA_ARCH)" --build-dir $(BUILD_DIR)

test-phase1:
	$(PYTHON) tests/run_phase1_tests.py

test-vulkan: vulkan
	$(PYTHON) tests/test_vulkan_parity.py

test-cpu: cpu
	$(PYTHON) tests/test_cpu_parity.py

test-metal: metal
	$(PYTHON) tests/test_metal_parity.py --model $(METAL_MODEL)

test: release test-vulkan test-cpu

bench: all
	$(PYTHON) tools/bench_matrix.py --n-tools 30 --n-chat 5 --cpu-threads $(CPU_THREADS)

clean:
	rm -rf $(BUILD_DIR) build-vulkan build-cpu build-metal
