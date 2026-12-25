# Makefile — codi-engine (CUDA multi-arch PTX + Vulkan 1.2/1.3 + CPU multi-ISA AVX-512/AVX2/Scalar)
.PHONY: help all cuda vulkan cpu metal test test-phase1 test-vulkan test-cpu test-metal release bench clean \
        studio studio-colab http-server http-server-mock cli example1 example2 \
        beats beats-cpu beats-quick beats-compare

PYTHON        ?= python3
BUILD_DIR     ?= build
CUDA_ARCH     ?= 75-real;80-real;86-real;89-real;89-virtual
CUDA_DEV      ?= 0
CPU_THREADS   ?= 16
NPROC         ?= $(shell nproc 2>/dev/null || echo 8)

# App / Server / Studio defaults (override on command line, e.g. make http-server MODEL=./base.bacodi)
HOST          ?= 0.0.0.0
PORT          ?= 8080
STUDIO_PORT   ?= 8090
STUDIO_DIR    ?= ./runs/studio
MODEL         ?= ./runs/base/base-w4_lm8_g32.bacodi
TOKENIZER     ?= Qwen/Qwen3.5-4B
TOOLPACKS_DIR ?= ./runs/toolpacks
TOOLPACKS     ?=
ROUTER        ?=
EPISTEMIC_CAL ?=
BANACH_TAU    ?= 0.70
API_KEY       ?= codi-dev-key
NO_AUTH       ?= 0
BACKEND       ?= auto
MAX_SLOTS     ?= 8
NO_PROSE      ?= 0
URL           ?= http://127.0.0.1:$(PORT)
PROMPT        ?=
BEATS_PROFILE ?= full
BEATS_OUT     ?= reports/beats
BEATS_BASELINE?=

help:
	@echo "codi-engine — Available targets:"
	@echo ""
	@echo "  Build & Verify:"
	@echo "    make all              Build all backends (CUDA multi-arch + Vulkan + CPU multi-ISA)"
	@echo "    make cuda             Build libcodi.so (sm_75/80/86/89 + PTX 89), codi-cli and libcodi_vulkan.so"
	@echo "    make vulkan           Build SPIR-V shaders + build-vulkan/libcodi_vulkan.so (Wave32/64 + WMMA)"
	@echo "    make cpu              Build CPU multi-ISA: AVX-512 (native), AVX2+F16C (x86-64-v3) and scalar"
	@echo "    make metal            Build MSL 3.0 (.metallib) + build-metal/libcodi_metal.dylib (Apple Silicon)"
	@echo "    make release          Full release pipeline: build + ptxas 0-spills audit + parity + bench"
	@echo "    make test             Run all parity suites (Phase 1 + CUDA + Vulkan + CPU)"
	@echo "    make bench            Run -O3 benchmark matrix across CUDA, CPU and Vulkan"
	@echo "    make clean            Remove build/, build-vulkan/ and build-cpu/"
	@echo ""
	@echo "  Apps & Quick Examples:"
	@echo "    make studio           Launch codi-studio 7-step Web UI Wizard (http://127.0.0.1:$(STUDIO_PORT)/)"
	@echo "    make studio-colab     Open codi-studio in Google Colab (zero tunnels, Google Drive storage)"
	@echo "    make http-server      Launch OpenAI-compatible codi-server + Hot-Plug Web UI (port $(PORT))"
	@echo "    make http-server-mock Launch codi-server Web UI in instant --mock mode (no weights needed)"
	@echo "    make cli              Query codi-server (PROMPT='...' or interactive REPL)"
	@echo "    make example1         Run zero-GPU corpus + Jaccard dedup + split-tree + CDNV demo (train_minimal)"
	@echo "    make example2         Run instant CLI demo with route inspection & stats (--mock)"
	@echo ""
	@echo "  BEATS — Behavioral & Epistemic Analysis Test Suite:"
	@echo "    make beats-quick      Run fast 18-case BEATS diagnostic suite on CPU (ZERO GPU, <45s)"
	@echo "    make beats-cpu        Run full 60-case BEATS suite on CPU AVX-512 (ZERO GPU, SVGs + HTML)"
	@echo "    make beats            Run BEATS suite on BACKEND=$(BACKEND) (BEATS_PROFILE=quick|full|stress)"
	@echo "    make beats-compare    Compare $(BEATS_OUT)/beats_summary.json vs BEATS_BASELINE=..."
	@echo ""
	@echo "  Variables: PYTHON=... MODEL=... TOOLPACKS_DIR=... ROUTER=... PORT=8080 STUDIO_PORT=8090 NO_PROSE=0|1"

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

studio:
	$(PYTHON) examples/codi_studio/studio.py \
		--host $(HOST) --port $(STUDIO_PORT) --workdir $(STUDIO_DIR) --python $(PYTHON)

COLAB_URL ?= https://colab.research.google.com/github/blairq/codi-engine/blob/master/examples/codi_studio/colab.ipynb
studio-colab:
	@echo "Open codi-studio in Google Colab (zero tunnels, Google Drive persistent storage):"
	@echo "  $(COLAB_URL)"
	@if command -v xdg-open >/dev/null 2>&1; then xdg-open "$(COLAB_URL)" >/dev/null 2>&1 & \
	 elif command -v open >/dev/null 2>&1; then open "$(COLAB_URL)" >/dev/null 2>&1 & fi

http-server:
	$(PYTHON) examples/codi_server/server.py \
		--model $(MODEL) \
		--tokenizer $(TOKENIZER) \
		$(if $(wildcard $(TOOLPACKS_DIR)),--toolpacks-dir $(TOOLPACKS_DIR),) \
		$(foreach tp,$(TOOLPACKS),--toolpack $(tp)) \
		$(if $(ROUTER),--router $(ROUTER),) \
		$(if $(EPISTEMIC_CAL),--epistemic-cal $(EPISTEMIC_CAL),) \
		--banach-tau $(BANACH_TAU) \
		$(if $(filter 1 true yes,$(NO_PROSE)),--no-prose,) \
		--backend $(BACKEND) --device $(CUDA_DEV) --max-slots $(MAX_SLOTS) \
		--host $(HOST) --port $(PORT) \
		$(if $(filter 1 true yes,$(NO_AUTH)),--no-auth,--api-key $(API_KEY))

http-server-mock:
	$(PYTHON) examples/codi_server/server.py \
		--mock --host $(HOST) --port $(PORT) --api-key $(API_KEY) \
		$(if $(filter 1 true yes,$(NO_PROSE)),--no-prose,)

cli:
	$(PYTHON) examples/codi_cli.py \
		--url $(URL) --api-key $(API_KEY) --show-route --stats \
		$(if $(filter 1 true yes,$(NO_PROSE)),--no-prose,) \
		$(if $(PROMPT),"$(PROMPT)",)

example1:
	PYTHON=$(PYTHON) bash examples/train_minimal/run_minimal.sh

example2:
	$(PYTHON) examples/codi_cli.py \
		--mock --show-route --stats \
		"Schedule a team sync tomorrow at 10 AM"

beats-quick:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -u -m tools.beats run \
		--profile quick --backend cpu --threads $(CPU_THREADS) --out-dir $(BEATS_OUT) \
		$(if $(BEATS_BASELINE),--compare $(BEATS_BASELINE),)

beats-cpu:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -u -m tools.beats run \
		--profile $(BEATS_PROFILE) --backend cpu --threads $(CPU_THREADS) --out-dir $(BEATS_OUT) \
		$(if $(BEATS_BASELINE),--compare $(BEATS_BASELINE),)

beats:
	$(PYTHON) -u -m tools.beats run \
		--profile $(BEATS_PROFILE) --backend $(if $(filter auto,$(BACKEND)),cpu,$(BACKEND)) \
		--device $(CUDA_DEV) --threads $(CPU_THREADS) --out-dir $(BEATS_OUT) \
		$(if $(BEATS_BASELINE),--compare $(BEATS_BASELINE),)

beats-compare:
	@if [ -z "$(BEATS_BASELINE)" ]; then echo "Usage: make beats-compare BEATS_BASELINE=path/to/baseline.json"; exit 1; fi
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -u -m tools.beats compare $(BEATS_OUT)/beats_summary.json $(BEATS_BASELINE)

clean:
	rm -rf $(BUILD_DIR) build-vulkan build-cpu build-metal
