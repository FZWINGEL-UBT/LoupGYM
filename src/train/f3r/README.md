# F3R native trainer

Build in this directory with `make MD=/path/to/LoupMD-F3R ARCH=sm_89 NVCC=nvcc`.
Use the `feat/loup-f3r` checkout of [LoupMD](https://github.com/FZWINGEL-UBT/LoupMD/tree/feat/loup-f3r)
for the conservative engine, ExtXYZ loader and Gate 1 optimizer kernels. The only
training executable is in LoupGYM. `build/f3r_train --help` lists the switches.
The local GPU is for queued non-timing checks only. Run training and `--timing`
under the workstation GPU guard.

## Matched fits

```sh
build/f3r_train --arm R6 --train-head matpes=matpes.xyz \
  --train-head omat24=ordinary.xyz --train-head omat24=protected.xyz \
  --valid-head matpes=matpes-dev.xyz --valid-head omat24=omat24-dev.xyz \
  --epoch-samples 1048576 --balance-low matpes=65536 --protect-tail omat24=229325 \
  --seed 42 --draw-seed 42 --epochs 12 --batch 256 --microbatch 16 \
  --lr .003 --lr-final .0001 --ema .98 --soap-refresh 32 --soap-center \
  --wE 1 --wF 20 --wS 100 --force-sites 12 --data-threads 8 --timing \
  --save-ema final.f3r --save-state state.bin --save-every 4096
```

The example assumes the **ordered** reference training pool. Repeat `--train-head`
instead of merging shards. Include 315,282 base MatPES structures, replay 65,536
where at least half the sites have force magnitude below 0.5 eV/Å, and keep
the last 229,325 OMat rows; this leaves 438,433 ordinary OMat draws without
replacement per epoch. Check `[Balance]`, `[Draw]` and cumulative `[Work]`
against the frozen baseline. For a CPU-only schedule audit, replace validation
and output options with `--draw-only`; `[Planned]` is not executed work.
On smaller inputs omit the quota flags and use complete epochs or specify
`--epoch-samples` alone. Set `--narrow` for a reduced-width smoke fit only.

Change only `--arm` for local R1, scalar R2, static R3, endpoint R4, joint R5
or endpoint plus joint R6. All use degree four. Initialization and sampling
have separate seeds. The default LR is .001; specify .003 explicitly for the
matched recipe. Gradient accumulation preserves the effective `--batch` and
the final partial update divides by its actual structure count. `[Timing]`
measures completed training intervals, including upload, excluding validation,
setup and checkpoint I/O. `[Wall]` includes these costs for the current
invocation through final model export. `--train-metrics N` scores the first N
presentations of each evaluated epoch using that epoch's EMA and reports
`[Train]`, independently of the held-out `[Valid]` split. The latter reports
EMA RMSE and MAE in meV/atom,
meV/Å and meV/Å³, with counts of energy labels and force/stress components;
`nan` with a zero count means absent labels. Pressure and shear are RMSE in
meV/Å³. No validation-based selection replaces the last EMA.

## Labels and objectives

Supply raw eV, eV/Å and ASE tensile stress in eV/Å³ (six ASE Voigt components
or a 3×3 tensor). Virial input is converted with `-virial/V`. Heads have
separate TRAIN-only atomic references fitted to energy minus shifted ZBL.
The engine adds E0 and ZBL once; do not subtract a baseline from labels.
Energy uses squared per-atom error, stress the mean squared error of six
independent components and force the squared vector error divided by `3N`.
`--force-sites` replaces N with a fixed denominator for training only.
`--force-huber D` applies vector pseudo-Huber at site RMS scale D.

For differential response, use `--paired-head PBEsol=pairs.xyz` for a separate
method containing adjacent +/- displacement frames. The default is `--pair-mode delta`.
Force-only heads get zero E0 and never contribute energy or stress supervision.
Both members of a doublet must have identical
ordered species, lattice, PBC and weight, with one site displaced. Use even
batch and microbatch, full epochs and no quota sampling. The force residual is
`(error_plus - error_minus) / separation` (eV/Å²), allowing different scales
per doublet. `--pair-weight` multiplies its squared loss; `--pair-center-weight`
adds squared mean error. Use `--pair-mode absolute` for identical grouping with
ordinary force supervision. Validation always uses absolute errors.

`[CSR]` reports resident host neighbor storage for both splits. A 32-bit
entry encodes the local neighbor and three integer image shifts wherever it
reconstructs the exact original displacement. Large indices, extreme images
and non-exact reconstructions keep the uncompressed coordinates for that frame.

## Restart and checks

Use `--stop-after K` to pause at **absolute** optimizer step K. Keep the
original total schedule and training inputs, remove that stop and add
`--resume state.bin`. To retain intermediate snapshots while continuing,
use `--save-every K --save-state 'state-{step}.bin'`; `{step}` expands to
the completed update count. The file includes live and EMA weights, SOAP bases,
covariances and moments, Adam state, step, counters, RNG and current
permutations. Incompatible recipes or labels and truncated/corrupt states are
rejected. Only `--save-ema` writes the inference format, at schedule completion.
CUDA atomic reductions can differ between executions, so exact saved state does
not imply bitwise identical independent fits.

Build `make build/test_sampler build/test_loss build/test_soap build/test_restart`.
The first two test host-side quotas, pair grouping and loss derivatives.
Run `build/test_soap` and `build/test_restart` only with GPU reservation.
They compare a wide strided matrix against separately packed tiles and check
exact continuation across a refresh and epoch change with fixed gradients.

| Source | Use |
|---|---|
| [Vyas et al., SOAP](https://arxiv.org/abs/2409.11321) | Two-sided preconditioning; here centered diagonal variance, coupled β=.995, tiles up to 64 per side |
| [Liang et al., Cautious Optimizers](https://arxiv.org/abs/2411.16085) | Cautious AMSGrad-Adam for vector parameters |
| Ziegler, Biersack & Littmark, *The Stopping and Range of Ions in Matter* (1985) | Screened core with Loup-F quadratic subtraction at the covalent-radius join |
