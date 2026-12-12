# Third-party notices

LoupGYM is distributed under the MIT licence (`LICENSE`).

## Compiled native training libraries

The `loupgym` wheel ships three compiled C++/CUDA shared libraries in `loupgym/_lib/` and three corresponding
AMD ROCm/HIP shared libraries in `loupgym/_lib/hip/`:

- `libloupmd_ft.so` — pure-GPU foundation MACE fine-tuning engine (`src/train/mace_ft/` + shared bundle/JIT/polar helpers)
- `libloup_lrsk_full_train_v3.so` — pure-GPU FastLR-SK distillation trainer (`src/train/lrsk/`)
- `libloupstrain.so` — pure-GPU Loup-S student training library (`src/train/strain/`)

All source files compiled into these libraries are original MIT-licensed code of LoupGYM / LoupMD. The
complete source of each release is this repository at the tag `v<version>`
(<https://github.com/FZWINGEL-UBT/LoupGYM>), and `tools/release/` holds the containerised Rocky Linux 8
(`manylinux_2_28`) build recipes.

## Run-time libraries that are not shipped

- **NVIDIA CUDA:** The CUDA libraries depend on NVIDIA's CUDA 13 runtime (`libcudart`), `libcublas`, and
  optional runtime-`dlopen`ed `libnvrtc` / `libcufft`, installed via `loupmd`'s `cuda-toolkit` dependency under
  NVIDIA's licence. None of them is copied into the wheel.
- **AMD ROCm/HIP:** The ROCm libraries depend on system-installed AMD ROCm runtime libraries (`libamdhip64`,
  `libhipblas`, and optional runtime-`dlopen`ed `libhiprtc` / `libhipfft`) under their respective ROCm licences.
  None of them is copied into the wheel.

## Run-time Python dependencies

`loupgym` depends on `loupmd>=0.0.9`, `numpy>=1.26` (BSD-3-Clause), `ase>=3.23` (LGPL-2.1-or-later), and
`scipy>=1.10` (BSD-3-Clause). Optional PyTorch / MACE reference and export dependencies live in the
`loupgym[pytorch]` extra.
