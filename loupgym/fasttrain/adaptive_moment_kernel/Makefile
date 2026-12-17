NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_89
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC --ptxas-options=-v

all: am_bench

am_bench: am_kernels.cu am_fast.cu am_bench.cu am_common.cuh
	$(NVCC) $(NVCCFLAGS) am_kernels.cu am_fast.cu am_bench.cu -o $@

clean:
	rm -f am_bench *.o
