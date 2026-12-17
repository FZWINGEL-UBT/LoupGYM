MD ?= ../../../../LoupMD-F3R
NVCC ?= /usr/local/cuda-13.3/bin/nvcc
ARCH ?= sm_120
COMMON := $(MD)/tools/loup_f_gate1/common
FLAGS := -std=c++17 -arch=$(ARCH) -O3 --expt-relaxed-constexpr -I$(COMMON) -I$(MD)/src -I$(MD)/include -Xcompiler=-Wall,-Wextra,-Wno-unused-function

.PHONY: all
all: build/f3r_train

ENGINE := $(MD)/src/loup_f3r
build/train.o: train.cu $(wildcard *.hpp *.cuh) $(ENGINE)/engine.cuh $(wildcard $(COMMON)/*) | build
	$(NVCC) $(FLAGS) -MMD -MP -c $< -o $@

build/engine.o: $(ENGINE)/engine.cu $(wildcard $(ENGINE)/*.hpp $(ENGINE)/*.cuh) | build
	$(NVCC) $(FLAGS) -MMD -MP -c $< -o $@

build/f3r_train: build/train.o build/engine.o
	$(NVCC) -arch=$(ARCH) $^ -ldl -o $@

-include build/train.d build/engine.d

build/test_%: test_%.cu build/engine.o optimizer.cuh restart.cuh options.hpp sampler.hpp | build
	$(NVCC) $(FLAGS) $< build/engine.o -ldl -o $@

build/test_loss: test_loss.cu loss.cuh options.hpp sampler.hpp $(ENGINE)/engine.cuh $(COMMON)/extxyz_dataset.hpp | build
	$(NVCC) $(FLAGS) $< -o $@

build:
	mkdir -p $@

build/test_sampler: test_sampler.cu images.hpp sampler.hpp $(COMMON)/extxyz_dataset.hpp | build
	$(NVCC) $(FLAGS) $< -o $@
