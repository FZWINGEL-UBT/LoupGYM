NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_89
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC --ptxas-options=-v

all: libmmp_kernel.so mmp_bench

libmmp_kernel.so: mmp_strict.cu mmp_hybrid.cu mmp_bench.cu mmp_common.cuh
	$(NVCC) $(NVCCFLAGS) -shared mmp_strict.cu mmp_hybrid.cu mmp_bench.cu -o $@

mmp_bench: mmp_strict.cu mmp_hybrid.cu mmp_bench.cu mmp_common.cuh
	$(NVCC) $(NVCCFLAGS) -DMMP_BUILD_BENCH mmp_strict.cu mmp_hybrid.cu mmp_bench.cu -o $@

clean:
	rm -f libmmp_kernel.so mmp_bench *.o
