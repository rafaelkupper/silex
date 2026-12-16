CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
PYTHON    ?= python3
ARCH      ?= sm_86

GIT_COMMIT ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)
GIT_DIRTY  ?= $(shell git rev-parse --is-inside-work-tree >/dev/null 2>&1 && (git status --porcelain | grep -q . && echo 1 || echo 0) || echo 1)
GIT_DEFS   := -DSILEX_GIT_COMMIT=\"$(GIT_COMMIT)\" -DSILEX_GIT_DIRTY=$(GIT_DIRTY)

CXXFLAGS  := -O3 -std=c++20 -Wall -Wextra -Isrc $(GIT_DEFS)
NVCCFLAGS := -O3 -std=c++20 -arch=$(ARCH) -Isrc --use_fast_math $(GIT_DEFS) -Xcompiler -Wall,-Wextra

BUILD_DIR ?= build
GIT_STAMP := $(BUILD_DIR)/.git_stamp
ifneq ($(MAKECMDGOALS),clean)
_UPDATE_STAMP := $(shell mkdir -p $(BUILD_DIR) && [ "$$(cat $(GIT_STAMP) 2>/dev/null)" = "$(GIT_COMMIT):$(GIT_DIRTY)" ] || printf '%s\n' "$(GIT_COMMIT):$(GIT_DIRTY)" > $(GIT_STAMP))
endif

.PHONY: all daemons tests test-cpu verify-sparse verify-kl-sweep m0 m1 m2b m3 m4 m5 clean

all: daemons tests

daemons: $(BUILD_DIR)/silex-daemon $(BUILD_DIR)/silex-1gpu-daemon
tests: m0 m1 m2b m3 $(BUILD_DIR)/test_m5_1gpu $(BUILD_DIR)/test_gpu_sampler_verify

m0: $(BUILD_DIR)/bench_pcie_allreduce $(BUILD_DIR)/test_gguf_inspect
m1: $(BUILD_DIR)/test_m1_parity
m2b: $(BUILD_DIR)/test_m2b_spec
m3: $(BUILD_DIR)/test_m3_longctx
m4: $(BUILD_DIR)/silex-daemon
m5: $(BUILD_DIR)/test_m5_1gpu $(BUILD_DIR)/silex-1gpu-daemon

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

CORE_SRCS := src/engine.cu src/model.cu src/dflash2.cu src/loop_adapter.cu src/gguf.cpp
CORE_HDRS := src/engine.hpp src/model.hpp src/model_arena.cuh src/model_common.hpp src/model_safetensors.cuh src/daemon_common.hpp \
             src/dflash2.hpp src/loop_adapter.hpp \
             src/kernels_q8.cuh src/kernels_layers.cuh src/kernels_batch.cuh \
             src/kernels_ragged.cuh src/kernels_tc.cuh src/kernels_q4_1_tc.cuh src/kv_cache.cuh \
             src/quant_host.hpp src/quant_soa.cuh src/quant_nvfp4.cuh src/comm_pcie.cuh \
             src/gguf.hpp src/safetensors.hpp src/sampler.hpp src/spec_driver.hpp src/spec_policy.hpp src/suffix_drafter.hpp

$(BUILD_DIR)/test_host_unit: tests/test_host_unit.cpp src/gguf.cpp src/gguf.hpp src/safetensors.hpp src/quant_host.hpp src/model_common.hpp src/sampler.hpp src/spec_driver.hpp src/spec_policy.hpp src/suffix_drafter.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ tests/test_host_unit.cpp src/gguf.cpp

$(BUILD_DIR)/test_scheduler_unit: tests/test_scheduler_unit.cpp src/daemon_common.hpp src/sampler.hpp src/spec_policy.hpp $(GIT_STAMP) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ tests/test_scheduler_unit.cpp -lpthread

test-cpu: $(BUILD_DIR)/test_host_unit $(BUILD_DIR)/test_scheduler_unit
	$(BUILD_DIR)/test_host_unit
	$(BUILD_DIR)/test_scheduler_unit
	$(PYTHON) -m unittest discover -s tests -p 'test_*_unit.py' -v

verify-sparse: $(BUILD_DIR)/test_m3_longctx $(BUILD_DIR)/test_m5_1gpu
	bash tests/run_sparse_parity.sh

verify-kl-sweep: $(BUILD_DIR)/test_m3_longctx $(BUILD_DIR)/test_m5_1gpu
	bash tests/run_kl_sweep.sh

$(BUILD_DIR)/bench_pcie_allreduce: tests/bench_pcie_allreduce.cu src/comm_pcie.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/bench_pcie_allreduce.cu -lpthread

$(BUILD_DIR)/test_gguf_inspect: tests/test_gguf_inspect.cpp src/gguf.cpp src/gguf.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ tests/test_gguf_inspect.cpp src/gguf.cpp

$(BUILD_DIR)/test_m1_parity: tests/test_m1_parity.cu $(CORE_SRCS) $(CORE_HDRS) $(GIT_STAMP) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/test_m1_parity.cu $(CORE_SRCS) -lpthread

$(BUILD_DIR)/test_m2b_spec: tests/test_m2b_spec.cu $(CORE_SRCS) $(CORE_HDRS) $(GIT_STAMP) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/test_m2b_spec.cu $(CORE_SRCS) -lpthread

$(BUILD_DIR)/test_m3_longctx: tests/test_m3_longctx.cu tests/sparse_parity_common.hpp $(CORE_SRCS) $(CORE_HDRS) $(GIT_STAMP) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/test_m3_longctx.cu $(CORE_SRCS) -lpthread

$(BUILD_DIR)/test_loop_state: tests/test_loop_state.cu tests/sparse_parity_common.hpp $(CORE_SRCS) $(CORE_HDRS) $(GIT_STAMP) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/test_loop_state.cu $(CORE_SRCS) -lpthread

$(BUILD_DIR)/silex-daemon: src/server_daemon.cu $(CORE_SRCS) $(CORE_HDRS) $(GIT_STAMP) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ src/server_daemon.cu $(CORE_SRCS) -lpthread

CORE_1GPU_SRCS := src/engine_1gpu.cu src/model.cu src/dflash2.cu src/gguf.cpp
CORE_1GPU_HDRS := src/engine_1gpu.hpp src/model_arena.cuh src/model_common.hpp src/model_safetensors.cuh src/daemon_common.hpp \
                  src/quant_host.hpp src/quant_soa.cuh src/quant_nvfp4.cuh src/dflash2.hpp \
                  src/kernels_q8.cuh src/kernels_layers.cuh src/kernels_batch.cuh src/kernels_ragged.cuh \
                  src/kernels_tc.cuh src/kernels_q4_1_tc.cuh src/kv_cache.cuh src/gguf.hpp src/safetensors.hpp \
                  src/sampler.hpp src/spec_driver.hpp src/spec_policy.hpp src/suffix_drafter.hpp

$(BUILD_DIR)/test_gpu_sampler_verify: tests/test_gpu_sampler_verify.cu src/kernels_batch.cuh src/kernels_tc.cuh src/kernels_q4_1_tc.cuh src/kv_cache.cuh src/quant_host.hpp src/quant_soa.cuh src/quant_nvfp4.cuh src/safetensors.hpp src/sampler.hpp $(GIT_STAMP) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/test_gpu_sampler_verify.cu

$(BUILD_DIR)/test_m5_1gpu: tests/test_m5_1gpu.cu tests/sparse_parity_common.hpp $(CORE_1GPU_SRCS) $(CORE_1GPU_HDRS) $(GIT_STAMP) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ tests/test_m5_1gpu.cu $(CORE_1GPU_SRCS) -lpthread

$(BUILD_DIR)/silex-1gpu-daemon: src/server_daemon_1gpu.cu $(CORE_1GPU_SRCS) $(CORE_1GPU_HDRS) $(GIT_STAMP) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ src/server_daemon_1gpu.cu $(CORE_1GPU_SRCS) -lpthread

clean:
	rm -rf $(BUILD_DIR)
