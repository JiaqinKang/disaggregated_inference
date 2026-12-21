# Builds on both nodes. x86_64 (3090 Ti, no libibverbs-dev installed) uses the user-space sysroot in
# third_party/sysroot (headers from the Ubuntu libibverbs-dev .deb, unpacked with dpkg -x — no root).
ARCH := $(shell uname -m)
BUILD := build/$(ARCH)
ifeq ($(ARCH),x86_64)
  CUDA ?= /usr/local/cuda-12.8
  SM ?= 86
  VERBS_INC := -Ithird_party/sysroot/usr/include
  VERBS_LIB := /usr/lib/x86_64-linux-gnu/libibverbs.so.1
  NV_VERBS := -Xlinker /usr/lib/x86_64-linux-gnu/libibverbs.so.1
else
  CUDA ?= /usr/local/cuda
  SM ?= 121
  VERBS_INC :=
  VERBS_LIB := -libverbs
  NV_VERBS := -libverbs
endif
NVCC := $(CUDA)/bin/nvcc
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter -pthread -Irdma -Icuda $(VERBS_INC) -I$(CUDA)/include
LDLIBS := $(VERBS_LIB) -L$(CUDA)/lib64 -lcudart -pthread -Wl,-rpath,$(CUDA)/lib64
NVFLAGS := -O3 -std=c++17 -gencode arch=compute_$(SM),code=sm_$(SM) -Xcompiler -fPIC,-Wall,-pthread -Irdma -Icuda $(VERBS_INC)

HDR := rdma/common.hpp rdma/endpoint.hpp
LIBHDR := $(HDR) cuda/pdx.hpp
LIBSRC := cuda/staging.cu cuda/synchronization.cu cuda/pdx_capi.cu
all: $(BUILD)/sender $(BUILD)/receiver $(BUILD)/libpdx.so $(BUILD)/gpu_rdma_sender $(BUILD)/gpu_rdma_receiver

# Transport library: Phase 2 benchmarks and the Python integration (ctypes) both use it.
$(BUILD)/libpdx.so: $(LIBSRC) $(LIBHDR)
	@mkdir -p $(BUILD)
	$(NVCC) $(NVFLAGS) -shared $(LIBSRC) -o $@ $(NV_VERBS) -cudart shared

$(BUILD)/gpu_rdma_%: rdma/gpu_rdma_%.cpp $(BUILD)/libpdx.so $(LIBHDR)
	g++ $(CXXFLAGS) $< -o $@ -L$(BUILD) -lpdx -Wl,-rpath,'$$ORIGIN' $(LDLIBS)

$(BUILD)/sender $(BUILD)/receiver: $(BUILD)/%: rdma/%.cpp $(HDR)
	@mkdir -p $(BUILD)
	g++ $(CXXFLAGS) $< -o $@ $(LDLIBS)

clean:
	rm -rf build
.PHONY: all clean
