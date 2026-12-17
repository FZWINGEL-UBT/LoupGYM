NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_89
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC --ptxas-options=-v

all: v2_bench

v2_bench: v2_tc.cu v2_ref64.cu v2_bench.cu v2_common.cuh
	$(NVCC) $(NVCCFLAGS) v2_tc.cu v2_ref64.cu v2_bench.cu -o $@

clean:
	rm -f v2_bench *.o
