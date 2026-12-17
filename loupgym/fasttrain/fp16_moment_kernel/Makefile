NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_89
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC --ptxas-options=-v

all: libfp16_moment.so fp16_moment_bench

libfp16_moment.so: fp16_moment_tc.cu fp16_moment_ref.cu fp16_moment_bench.cu fp16_moment_common.cuh
	$(NVCC) $(NVCCFLAGS) -shared fp16_moment_tc.cu fp16_moment_ref.cu fp16_moment_bench.cu -o $@

fp16_moment_bench: fp16_moment_tc.cu fp16_moment_ref.cu fp16_moment_bench.cu fp16_moment_common.cuh
	$(NVCC) $(NVCCFLAGS) -DFP16M_BUILD_BENCH fp16_moment_tc.cu fp16_moment_ref.cu fp16_moment_bench.cu -o $@

clean:
	rm -f libfp16_moment.so fp16_moment_bench *.o
