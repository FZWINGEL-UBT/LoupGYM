MD ?= ../../../../LoupMD-F3R
NVCC ?= /usr/local/cuda-13.3/bin/nvcc
ARCH ?= sm_120
COMMON := $(MD)/tools/loup_f_gate1/common
FLAGS := -std=c++17 -arch=$(ARCH) -O3 --expt-relaxed-constexpr -I$(COMMON) -I$(MD)/src -I$(MD)/include -Xcompiler=-Wall,-Wextra,-Wno-unused-function

build:
	mkdir -p $@

build/test_sampler: test_sampler.cu sampler.hpp $(COMMON)/extxyz_dataset.hpp | build
	$(NVCC) $(FLAGS) $< -o $@
