# Changelog

## 0.0.9 — 2026-12-12

- **Standalone `loupgym` repository & package:** Split `loupgym` (`libloupmd_ft.so`,
  `libloup_lrsk_full_train_v3.so`, `libloupstrain.so`, `loupstrain_cli`, and Python fine-tuning, fast
  training, distillation, and active-learning workflows) out of `LoupMD` into `FZWINGEL-UBT/LoupGYM`,
  depending on `loupmd>=0.0.9`.
- **AMD ROCm/HIP backend & dual-backend wheel build:** Full single-source CUDA/HIP port of all three native
  training libraries (`gfx90a`, `gfx942`, `gfx1100`, wave64-safe 32-lane sub-group primitives, HIPRTC JIT for
  `mace_ft_prod_jit.cuh`, portable FP8/MMA/SOAP fallbacks, 64 KB LDS compliance) with dual-backend
  `loupgym/_lib/` + `loupgym/_lib/hip/` auto-discovery and Rocky Linux 8 `manylinux_2_28` wheel builds
  *(compiled & linked with ROCm 7.2.4, zero undefined symbols; AMD GPU hardware validation pending)*.
