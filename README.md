# LoupGYM

Pure-CUDA and AMD ROCm/HIP training companion for [LoupMD](https://github.com/FZWINGEL-UBT/LoupMD):

- **Foundation MACE fine-tuning (`libloupmd_ft.so`)** — zero-PyTorch native GPU fine-tuning with exact
  double-backprop force & stress gradients, blocked SOAP / cautious AdamW + EMA + anchor regularisation,
  supporting all LoupMD foundation MACE families (residual, density, nonlinear, multi-head, and PolarLR).
- **Loup-S fast student training (`libloupstrain.so`, `loupstrain_cli`)** — native GPU student trainer with
  second-order force/stress gradients, SOAP / NorMuon / cautious Adam optimizers, and JSON training recipes.
- **FastLR-SK auto-distillation (`libloup_lrsk_full_train_v3.so`)** — native GPU long-range student distillation
  and active-learning / harvesting workflows.

## Installation

```bash
pip install loupgym
# Optional PyTorch / MACE reference & export tools:
pip install "loupgym[pytorch]"
```

The Linux `manylinux_2_28_x86_64` wheel bundles:

- `loupgym/_lib/*.so`: 6-architecture NVIDIA CUDA 13 binaries (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120`).
- `loupgym/_lib/hip/*.so`: 3-architecture AMD ROCm/HIP binaries (`gfx90a`, `gfx942`, `gfx1100`).

> **ROCm/HIP status:** Compiled & linked cleanly with ROCm 7.2.4 (`gfx90a`, `gfx942`, `gfx1100`), zero undefined
> symbols (`ldd -r`), and verified `manylinux_2_28` ABI compatibility; AMD GPU hardware validation pending.

## Building from source

```bash
# NVIDIA CUDA (default; set CUDA_ARCH=sm_80 / sm_89 / sm_90 / sm_120)
make -j4 all train-cli

# AMD ROCm / HIP (single or multi-arch)
tools/build_hip.sh --all
# or: HIP_ARCH=gfx942 tools/build_hip.sh --all

# Static ROCm/HIP portability audit
python3 tools/check_rocm_port.py
```

## Documentation

Full guides and CLI reference live at <https://fzwingel-ubt.github.io/LoupMD/loupgym/> and in `docs/`.

## Licence

MIT (`LICENSE`). See `NOTICE.md` for runtime dependency and binary packaging notices.
