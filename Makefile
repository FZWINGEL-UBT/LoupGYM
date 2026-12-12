GPU ?= cuda
ifneq ($(filter $(GPU),cuda hip),$(GPU))
$(error GPU must be 'cuda' or 'hip', got '$(GPU)')
endif

comma := ,
empty :=
space := $(empty) $(empty)

# Kernel headers embedded by src/jit.cu (JIT_DESIGN.md): each one embedded as a raw string.
JIT_HDRS = src/gpu_compat.cuh src/kernels_common.cuh src/generated_sh16.cuh src/layer0_kernels.cuh src/generated_conv.cuh

# Shared runtime helpers linked into libloupmd_ft.so.
FT_SHARED_SRCS = src/bundle.cu src/jit.cu src/polar.cu src/polar_mesh.cu src/hgemm2.cu

# Training library sources.
TRAIN_SRCS = src/train/strain/strain.cu
LRSK_TRAIN_SRCS = src/train/lrsk/lrsk_train.cu src/train/lrsk/lrsk_full_train.cu
TRAIN_LEAN ?= 0
TRAIN_DEFS = $(if $(filter 1,$(TRAIN_LEAN)),-DLST_LEAN=1,)

ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
HIP_ARCH ?= gfx90a,gfx942,gfx1100
HIP_ARCH_LIST = $(strip $(subst $(comma),$(space),$(HIP_ARCH)))
HIP_ARCH_TAG = $(subst $(space),-,$(HIP_ARCH_LIST))
HIP_ARCH_FLAGS = $(foreach a,$(HIP_ARCH_LIST),--offload-arch=$(a))

ifeq ($(GPU),hip)
# AMD ROCm / HIP build of the same single-source files: objects and libraries stay under build/hip/<arch>/
# (or build/wheel-hip/ for wheel builds) so they never overwrite CUDA artifacts.
OBJDIR = build/hip/$(HIP_ARCH_TAG)
HIPFLAGS = -O3 -std=c++17 -x hip -DLOUP_HIP -fPIC -Iinclude -Isrc $(HIP_ARCH_FLAGS) -MMD -MP -Wno-unused-value $(CPPFLAGS) $(EXTRA_HIPFLAGS)
LDFLAGS = -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lhipblas -lamdhip64 -ldl $(EXTRA_LDFLAGS)
TRAIN_LDFLAGS = -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lhipblas -lamdhip64 $(EXTRA_LDFLAGS)

JIT_INCS = $(patsubst src/%,$(OBJDIR)/jit_src/%.inc,$(JIT_HDRS))
FT_SHARED_OBJS = $(patsubst src/%.cu,$(OBJDIR)/%.o,$(FT_SHARED_SRCS))
TRAIN_OBJS = $(patsubst src/%.cu,$(OBJDIR)/%.o,$(TRAIN_SRCS))
LRSK_TRAIN_OBJS = $(patsubst src/train/lrsk/%.cu,$(OBJDIR)/train/lrsk/%.o,$(LRSK_TRAIN_SRCS))
MACE_FT_OBJS = $(OBJDIR)/train/mace_ft/mace_ft_train.o $(FT_SHARED_OBJS)

# Wheel HIP build: fixed /opt/rocm/lib rpath and build/wheel-hip/ output directory.
WHEEL_HIP_DIR = build/wheel-hip
WHEEL_HIP_FLAGS = -O3 -std=c++17 -x hip -DLOUP_HIP -fPIC -Iinclude -Isrc -I$(WHEEL_HIP_DIR) $(HIP_ARCH_FLAGS) -MMD -MP -Wno-unused-value $(CPPFLAGS) $(EXTRA_HIPFLAGS)
WHEEL_HIP_LDFLAGS = -fno-rtlib-add-rpath -L$(ROCM_PATH)/lib -Wl,-rpath,/opt/rocm/lib -lhipblas -lamdhip64 -ldl $(EXTRA_LDFLAGS)
WHEEL_HIP_TRAIN_LDFLAGS = -fno-rtlib-add-rpath -L$(ROCM_PATH)/lib -Wl,-rpath,/opt/rocm/lib -lhipblas -lamdhip64 $(EXTRA_LDFLAGS)
WHEEL_HIP_JIT_INCS = $(patsubst src/%,$(WHEEL_HIP_DIR)/jit_src/%.inc,$(JIT_HDRS))
WHEEL_HIP_FT_SHARED_OBJS = $(patsubst src/%.cu,$(WHEEL_HIP_DIR)/%.o,$(FT_SHARED_SRCS))
WHEEL_HIP_TRAIN_OBJS = $(patsubst src/%.cu,$(WHEEL_HIP_DIR)/%.o,$(TRAIN_SRCS))
WHEEL_HIP_LRSK_OBJS = $(patsubst src/train/lrsk/%.cu,$(WHEEL_HIP_DIR)/train/lrsk/%.o,$(LRSK_TRAIN_SRCS))
WHEEL_HIP_FT_OBJS = $(WHEEL_HIP_DIR)/train/mace_ft/mace_ft_train.o $(WHEEL_HIP_FT_SHARED_OBJS)
WHEEL_HIP_TRAIN_LIBS = $(WHEEL_HIP_DIR)/libloupstrain.so $(WHEEL_HIP_DIR)/libloup_lrsk_full_train_v3.so $(WHEEL_HIP_DIR)/libloupmd_ft.so

.PHONY: all mace-ft-lib lrsk-train-lib train-lib train-cli hip-all wheel-hip-train-libs clean

all: mace-ft-lib lrsk-train-lib train-lib

$(OBJDIR) $(WHEEL_HIP_DIR):
	mkdir -p $@

$(OBJDIR)/jit_src/%.inc: src/% | $(OBJDIR)
	@mkdir -p $(dir $@)
	{ printf 'R"LOUPJIT('; cat $<; printf ')LOUPJIT"\n'; } > $@

$(OBJDIR)/jit.o: $(JIT_INCS)
$(OBJDIR)/jit.o: HIPFLAGS += -I$(OBJDIR)

$(OBJDIR)/%.o: src/%.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(OBJDIR)/train/strain/strain.o: src/train/strain/strain.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPFLAGS) $(TRAIN_DEFS) -Isrc/train/strain -MF $(@:.o=.d) -c $< -o $@

train-lib: $(OBJDIR)/libloupstrain.so
$(OBJDIR)/libloupstrain.so: $(TRAIN_OBJS)
	$(HIPCC) -shared $(HIP_ARCH_FLAGS) $(TRAIN_OBJS) $(TRAIN_LDFLAGS) -o $@

$(OBJDIR)/train/lrsk/lrsk_train.o: src/train/lrsk/lrsk_train.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPFLAGS) -Isrc/train/lrsk -MF $(@:.o=.d) -c $< -o $@

$(OBJDIR)/train/lrsk/lrsk_full_train.o: src/train/lrsk/lrsk_full_train.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPFLAGS) -Isrc/train/lrsk -MF $(@:.o=.d) -c $< -o $@

lrsk-train-lib: $(OBJDIR)/libloup_lrsk_full_train_v3.so
$(OBJDIR)/libloup_lrsk_full_train_v3.so: $(LRSK_TRAIN_OBJS)
	$(HIPCC) -shared $(HIP_ARCH_FLAGS) $(LRSK_TRAIN_OBJS) $(TRAIN_LDFLAGS) -o $@

$(OBJDIR)/train/mace_ft/mace_ft_train.o: src/train/mace_ft/mace_ft_train.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPFLAGS) -Isrc/train/mace_ft -MF $(@:.o=.d) -c $< -o $@

mace-ft-lib: $(OBJDIR)/libloupmd_ft.so
$(OBJDIR)/libloupmd_ft.so: $(MACE_FT_OBJS)
	$(HIPCC) -shared $(HIP_ARCH_FLAGS) $(MACE_FT_OBJS) $(LDFLAGS) -o $@

train-cli: $(OBJDIR)/loupstrain_cli
$(OBJDIR)/loupstrain_cli: src/train/strain/loupstrain_cli.cu $(OBJDIR)/libloupstrain.so | $(OBJDIR)
	$(HIPCC) -O3 -std=c++17 -x hip -DLOUP_HIP $(HIP_ARCH_FLAGS) -Iinclude -Isrc -Isrc/train/strain -Wno-unused-value $(CPPFLAGS) $< -pthread -Wl,-rpath,'$$ORIGIN' -Wl,-rpath,$(ROCM_PATH)/lib -L$(OBJDIR) -lloupstrain -L$(ROCM_PATH)/lib -lamdhip64 -o $@

hip-all: $(OBJDIR)/libloupmd_ft.so $(OBJDIR)/libloup_lrsk_full_train_v3.so $(OBJDIR)/libloupstrain.so $(OBJDIR)/loupstrain_cli

# Wheel-ready HIP training libraries (build/wheel-hip/*.so)
$(WHEEL_HIP_DIR)/jit_src/%.inc: src/% | $(WHEEL_HIP_DIR)
	@mkdir -p $(dir $@)
	{ printf 'R"LOUPJIT('; cat $<; printf ')LOUPJIT"\n'; } > $@

$(WHEEL_HIP_DIR)/jit.o: $(WHEEL_HIP_JIT_INCS)

$(WHEEL_HIP_DIR)/%.o: src/%.cu | $(WHEEL_HIP_DIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(WHEEL_HIP_FLAGS) -MF $(@:.o=.d) -c $< -o $@

$(WHEEL_HIP_DIR)/train/strain/strain.o: src/train/strain/strain.cu | $(WHEEL_HIP_DIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(WHEEL_HIP_FLAGS) $(TRAIN_DEFS) -Isrc/train/strain -MF $(@:.o=.d) -c $< -o $@

$(WHEEL_HIP_DIR)/train/lrsk/%.o: src/train/lrsk/%.cu | $(WHEEL_HIP_DIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(WHEEL_HIP_FLAGS) -Isrc/train/lrsk -MF $(@:.o=.d) -c $< -o $@

$(WHEEL_HIP_DIR)/train/mace_ft/mace_ft_train.o: src/train/mace_ft/mace_ft_train.cu | $(WHEEL_HIP_DIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(WHEEL_HIP_FLAGS) -Isrc/train/mace_ft -MF $(@:.o=.d) -c $< -o $@

wheel-hip-train-libs: $(WHEEL_HIP_TRAIN_LIBS)
$(WHEEL_HIP_DIR)/libloupstrain.so: $(WHEEL_HIP_TRAIN_OBJS)
	$(HIPCC) -shared $(HIP_ARCH_FLAGS) $^ $(WHEEL_HIP_TRAIN_LDFLAGS) -o $@
$(WHEEL_HIP_DIR)/libloup_lrsk_full_train_v3.so: $(WHEEL_HIP_LRSK_OBJS)
	$(HIPCC) -shared $(HIP_ARCH_FLAGS) $^ $(WHEEL_HIP_TRAIN_LDFLAGS) -o $@
$(WHEEL_HIP_DIR)/libloupmd_ft.so: $(WHEEL_HIP_FT_OBJS)
	$(HIPCC) -shared $(HIP_ARCH_FLAGS) $^ $(WHEEL_HIP_LDFLAGS) -o $@

clean:
	rm -rf build libloupmd_ft.so

-include $(TRAIN_OBJS:.o=.d) $(LRSK_TRAIN_OBJS:.o=.d) $(MACE_FT_OBJS:.o=.d) \
         $(WHEEL_HIP_TRAIN_OBJS:.o=.d) $(WHEEL_HIP_LRSK_OBJS:.o=.d) $(WHEEL_HIP_FT_OBJS:.o=.d)

else

NVCC ?= /usr/local/cuda/bin/nvcc
CUDA_ARCH ?= sm_120
OBJDIR = build/$(CUDA_ARCH)
NVCCFLAGS = -O3 -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -Isrc -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP $(CPPFLAGS)

TRAIN_CC = $(patsubst sm_%,%,$(CUDA_ARCH))
TRAIN_GENCODE ?= -gencode arch=compute_$(TRAIN_CC),code=$(CUDA_ARCH)

JIT_INCS = $(patsubst src/%,$(OBJDIR)/jit_src/%.inc,$(JIT_HDRS))
FT_SHARED_OBJS = $(patsubst src/%.cu,$(OBJDIR)/%.o,$(FT_SHARED_SRCS))
TRAIN_OBJS = $(patsubst src/%.cu,$(OBJDIR)/%.o,$(TRAIN_SRCS))
LRSK_TRAIN_OBJS = $(patsubst src/train/lrsk/%.cu,$(OBJDIR)/train/lrsk/%.o,$(LRSK_TRAIN_SRCS))
MACE_FT_OBJS = $(OBJDIR)/train/mace_ft/mace_ft_train.o $(FT_SHARED_OBJS)

WHEEL_ARCHS ?= 80 86 89 90 100 120
ifeq ($(strip $(WHEEL_ARCHS)),)
override WHEEL_ARCHS = 80 86 89 90 100 120
endif
WHEEL_GENCODE = $(foreach a,$(WHEEL_ARCHS),-gencode arch=compute_$(a),code=sm_$(a))
WHEEL_COMPRESS ?= --compress-mode=size
WHEEL_THREADS ?= 0
WHEELDIR = build/wheel
WHEEL_JIT_INCS = $(patsubst src/%,$(WHEELDIR)/jit_src/%.inc,$(JIT_HDRS))
WHEEL_FT_SHARED_OBJS = $(patsubst src/%.cu,$(WHEELDIR)/%.o,$(FT_SHARED_SRCS))
WHEEL_TRAIN_OBJS = $(WHEELDIR)/train/strain/strain.o $(patsubst src/%.cu,$(WHEELDIR)/%.o,$(LRSK_TRAIN_SRCS)) \
                   $(WHEELDIR)/train/mace_ft/mace_ft_train.o
WHEEL_FT_OBJS = $(WHEELDIR)/train/mace_ft/mace_ft_train.o $(WHEEL_FT_SHARED_OBJS)
WHEEL_TRAIN_LIBS = $(WHEELDIR)/libloupstrain.so $(WHEELDIR)/libloup_lrsk_full_train_v3.so $(WHEELDIR)/libloupmd_ft.so

.PHONY: all mace-ft-lib lrsk-train-lib train-lib train-cli wheel-train-libs hip-all wheel-hip-train-libs clean

all: mace-ft-lib lrsk-train-lib train-lib

$(OBJDIR) $(WHEELDIR):
	mkdir -p $@

$(OBJDIR)/jit_src/%.inc: src/% | $(OBJDIR)
	@mkdir -p $(dir $@)
	{ printf 'R"LOUPJIT('; cat $<; printf ')LOUPJIT"\n'; } > $@

$(OBJDIR)/jit.o: $(JIT_INCS)
$(OBJDIR)/jit.o: NVCCFLAGS += -I$(OBJDIR)

$(OBJDIR)/%.o: src/%.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(OBJDIR)/train/strain/strain.o: src/train/strain/strain.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(TRAIN_GENCODE) $(TRAIN_DEFS) -Iinclude -Isrc -Isrc/train/strain -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP $(CPPFLAGS) -MF $(@:.o=.d) -c $< -o $@

train-lib: $(OBJDIR)/libloupstrain.so
$(OBJDIR)/libloupstrain.so: $(TRAIN_OBJS)
	$(NVCC) -shared $(TRAIN_GENCODE) $(TRAIN_OBJS) -lcublas -lcudart -o $@

$(OBJDIR)/train/lrsk/lrsk_train.o: src/train/lrsk/lrsk_train.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(TRAIN_GENCODE) -Iinclude -Isrc -Isrc/train/lrsk -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP $(CPPFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(OBJDIR)/train/lrsk/lrsk_full_train.o: src/train/lrsk/lrsk_full_train.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(TRAIN_GENCODE) -Iinclude -Isrc -Isrc/train/lrsk -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP $(CPPFLAGS) -MF $(@:.o=.d) -c $< -o $@

lrsk-train-lib: build/libloup_lrsk_full_train_v3.so
build/libloup_lrsk_full_train_v3.so: $(LRSK_TRAIN_OBJS)
	@mkdir -p build
	$(NVCC) -shared $(TRAIN_GENCODE) $(LRSK_TRAIN_OBJS) -lcublas -lcudart -o $@

$(OBJDIR)/train/mace_ft/mace_ft_train.o: src/train/mace_ft/mace_ft_train.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(TRAIN_GENCODE) -Iinclude -Isrc -Isrc/train/mace_ft -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP $(CPPFLAGS) -MF $(@:.o=.d) -c $< -o $@

mace-ft-lib: $(OBJDIR)/libloupmd_ft.so
	cp $(OBJDIR)/libloupmd_ft.so libloupmd_ft.so
$(OBJDIR)/libloupmd_ft.so: $(MACE_FT_OBJS)
	$(NVCC) -shared $(TRAIN_GENCODE) $(MACE_FT_OBJS) -lcublas -lcudart -ldl -o $@

train-cli: $(OBJDIR)/loupstrain_cli
$(OBJDIR)/loupstrain_cli: src/train/strain/loupstrain_cli.cu $(OBJDIR)/libloupstrain.so | $(OBJDIR)
	$(NVCC) -O3 -std=c++17 $(TRAIN_GENCODE) -Iinclude -Isrc -Isrc/train/strain $< -Xcompiler -pthread -Xlinker -rpath -Xlinker '$$ORIGIN' -Xlinker -L$(OBJDIR) -Xlinker -lloupstrain -lcudart -o $@

# Wheel-ready 6-arch CUDA training libraries (build/wheel/*.so)
$(WHEELDIR)/jit_src/%.inc: src/% | $(WHEELDIR)
	@mkdir -p $(dir $@)
	{ printf 'R"LOUPJIT('; cat $<; printf ')LOUPJIT"\n'; } > $@

$(WHEELDIR)/jit.o: $(WHEEL_JIT_INCS)

$(WHEELDIR)/%.o: src/%.cu | $(WHEELDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(WHEEL_GENCODE) $(WHEEL_COMPRESS) --threads $(WHEEL_THREADS) -Iinclude -Isrc -I$(WHEELDIR) -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(WHEELDIR)/train/strain/%.o: src/train/strain/%.cu | $(WHEELDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(WHEEL_GENCODE) $(WHEEL_COMPRESS) --threads $(WHEEL_THREADS) -Iinclude -Isrc -Isrc/train/strain -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(WHEELDIR)/train/lrsk/%.o: src/train/lrsk/%.cu | $(WHEELDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(WHEEL_GENCODE) $(WHEEL_COMPRESS) --threads $(WHEEL_THREADS) -Iinclude -Isrc -Isrc/train/lrsk -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(WHEELDIR)/train/mace_ft/%.o: src/train/mace_ft/%.cu | $(WHEELDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(WHEEL_GENCODE) $(WHEEL_COMPRESS) --threads $(WHEEL_THREADS) -Iinclude -Isrc -Isrc/train/mace_ft -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP -MF $(@:.o=.d) -c $< -o $@

wheel-train-libs: $(WHEEL_TRAIN_LIBS)
$(WHEELDIR)/libloupstrain.so: $(WHEELDIR)/train/strain/strain.o
	$(NVCC) -shared $^ -lcublas -lcudart -o $@
$(WHEELDIR)/libloup_lrsk_full_train_v3.so: $(patsubst src/%.cu,$(WHEELDIR)/%.o,$(LRSK_TRAIN_SRCS))
	$(NVCC) -shared $^ -lcublas -lcudart -o $@
$(WHEELDIR)/libloupmd_ft.so: $(WHEEL_FT_OBJS)
	$(NVCC) -shared $^ -lcublas -lcudart -ldl -o $@

hip-all:
	$(MAKE) GPU=hip HIP_ARCH="$(HIP_ARCH)" ROCM_PATH="$(ROCM_PATH)" HIPCC="$(HIPCC)" hip-all

wheel-hip-train-libs:
	$(MAKE) GPU=hip HIP_ARCH="$(HIP_ARCH)" ROCM_PATH="$(ROCM_PATH)" HIPCC="$(HIPCC)" wheel-hip-train-libs

clean:
	rm -rf build libloupmd_ft.so

-include $(TRAIN_OBJS:.o=.d) $(LRSK_TRAIN_OBJS:.o=.d) $(MACE_FT_OBJS:.o=.d) \
         $(WHEEL_TRAIN_OBJS:.o=.d) $(WHEEL_FT_SHARED_OBJS:.o=.d)

endif
