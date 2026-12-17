NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_89
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC --ptxas-options=-v

all: cm2_bench

cm2_bench: cm2_kernels.cu cm2_bench.cu cm2_common.cuh
	$(NVCC) $(NVCCFLAGS) cm2_kernels.cu cm2_bench.cu -o $@

clean:
	rm -f cm2_bench *.o
