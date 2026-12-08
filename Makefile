# Normally driven by run.sh, which picks a compatible nvcc and host compiler.
#   make                         build for the GPUs in this machine
#   make ARCHS="86 90 100"       build for specific compute capabilities
NVCC   ?= nvcc
ARCHS  ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d . | sort -u)
CCBIN  ?=
CUDA_LIB ?=

GENCODE := $(foreach a,$(ARCHS),-gencode arch=compute_$(a),code=sm_$(a))
FLAGS   := -O3 -std=c++17 $(GENCODE) $(if $(CCBIN),-ccbin $(CCBIN)) \
           $(if $(CUDA_LIB),-L$(CUDA_LIB) -Xlinker -rpath=$(CUDA_LIB))

rho: rho.cu
	@test -n "$(ARCHS)" || { echo "no GPU detected; pass ARCHS=..."; exit 1; }
	$(NVCC) $(FLAGS) -o $@ $< -lpthread

clean:
	rm -f rho .build-config

.PHONY: clean
