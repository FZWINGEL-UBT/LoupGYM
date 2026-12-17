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
`[Train]`, independently of the held-out `[Valid]` split. Epoch zero scores
the same prefix of the first draw before any optimizer step. `[Valid]` reports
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
ordinary force supervision. `--valid-head` reports absolute errors. To also
measure differential error on held-out doublets, use `--valid-paired-head`
with the same method as `--paired-head`. `[Response]` reports unweighted RMSE
and MAE in meV/Å², counting each pair's 3N Cartesian components once. The
absolute force metrics still count both frames.

`[CSR]` reports resident host neighbor storage for both splits. A 32-bit
entry encodes the local neighbor and three integer image shifts wherever it
reconstructs the exact original displacement. Large indices, extreme images
and non-exact reconstructions keep the uncompressed coordinates for that frame.

## Transferring an inference model

`--init-from SOURCE.f3r` starts **a new fit**. Do not combine with `--resume`
or `--draw-only`. Target TRAIN data alone defines the vocabulary, method
names and refitted E0, including zero references on force-only heads. The
optimizer, sampling sequence and schedule start from scratch. Live and EMA
start equal. To resume this new fit later, use its own `--save-state` file
and omit all `--init-*` flags.

The arm, irrep widths, projection rank, chemical width and cutoff must
match. All blocks must be present. Shared element embeddings follow atomic
number; method embeddings and every energy readout follow the exact
case-sensitive method name. No method is implicitly cloned or renamed.
Reordering is allowed; otherwise the default requires matching vocabularies.

- For each new TRAIN method, pass `--init-new-head NAME`. For each new
  TRAIN species, pass `--init-new-species Z` (atomic number). These options
  are repeatable. Only absent source rows can be declared new; their initial
  values match a scratch run on the **target** data with the same seed.
- `--init-drop-unused` explicitly discards source-only species and heads.
  It does not authorize any new rows. `[Init]` gives the counts.

To check a trained checkpoint with at least two methods, build
`make build/test_transfer` and run `build/test_transfer SOURCE.f3r
METHOD1-TRAIN.xyz METHOD2-TRAIN.xyz ...` under a GPU guard, one file per
method in checkpoint order. This reverses both dictionaries and checks
physical E/F/strain outputs, exact parameter round trips, incompatible
architecture rejection and fresh-row initialization.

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

`make build/test_mixed` builds the trained FP64 directional derivative
check. Run under the same GPU reservation with `build/test_mixed final.f3r
matpes.xyz omat24.xyz` (one TRAIN file per head, checkpoint order), or
`build/test_mixed --pair paired.f3r pairs.xyz` for a single force-only head.
It takes the first labelled row per file or the first displacement doublet,
then compares the packed GPU loss gradient with a central difference.

### Small engineering checks, not accuracy or stability screens

LoupGYM `a1f0c47ab9`, LoupMD `d94fbdde23`, CUDA 13.2.86, RTX 4000 Ada
(`leto`, no other compute process in the guard preflight), seed and draw
seed 42. The full R6 fit used FP32 parameters, 83 species and 2,673,568
parameters; 2,672,800 received two-sided SOAP and 768 cautious Adam. Six
draws from the smoke TRAIN files (`3a107a2112915fad`), batch/microbatch
2/2, force denominator 12, 0.001→0.0001 cosine, one epoch, 90 atoms and
5,240 directed edges. The three updates took 1.325 s in aggregate; invocation
wall 7.357 s included setup, evaluations, two restart writes and EMA export.
These small batches do not predict reference-schedule throughput.

The following shows the commands **inside a GPU reservation**. `$TRAIN` is
the Gate 1 `loup-f-million/data` directory; `$DEV` is `loup-f-large`. The
two validation prefixes are held out. Input order matters for both the
species table and the draw. E0 used the entire 8,253 + 8,526 TRAIN pool,
not just the six optimization examples. All 10,037,548 directed neighbors
across the pool and validation prefix packed without fallback: 41,096,880
bytes of resident CSR including rows versus 281,051,344 bytes for the
uncompressed edge values alone. This is not a process or GPU memory figure.

```sh
head -n 63 "$DEV/matpes128k/valid512.xyz" > valid-m.xyz
head -n 86 "$DEV/omat24_128k/validation.xyz" > valid-o.xyz
fit() {
  build/f3r_train --train-head matpes="$TRAIN/smoke-matpes.xyz" \
    --train-head omat24="$TRAIN/smoke-omat24.xyz" \
    --valid-head matpes=valid-m.xyz --valid-head omat24=valid-o.xyz \
    --data-threads 6 --wE 1 --wF 20 --wS 100 --soap-center --soap-refresh 32 \
    --force-sites 12 --batch 2 --microbatch 2 --epochs 1 --epoch-samples 6 \
    --timing --train-metrics 6 --arm R6 --seed 42 --draw-seed 42 \
    --lr .001 --lr-final .0001 "$@"
}
fit --save-state 'state-{step}.bin' --save-every 2 --save-ema continuous.f3r
fit --resume state-2.bin --save-ema restart.f3r
build/test_mixed continuous.f3r "$TRAIN/smoke-matpes.xyz" "$TRAIN/smoke-omat24.xyz"
```

| Final EMA split | Frames | E RMSE (meV/atom) | F RMSE (meV/Å) | S RMSE (meV/Å³) |
|---|---:|---:|---:|---:|
| MatPES TRAIN draws | 5 | 567.09 | 977.89 | 67.30 |
| OMat24 TRAIN draws | 1 | 17.64 | 2285.61 | 23.73 |
| MatPES validation | 4 | 956.26 | 747.58 | 118.98 |
| OMat24 validation | 4 | 739.54 | 2967.36 | 65.68 |

A separate narrow R6 fit used three [PhononDB](https://github.com/WMD-group/phononDB)
PBEsol TRAIN doublets (A. Togo, 2018-04-17 release, CC BY 4.0; mp-10474,
mp-10492, mp-10811), ±0.01 Å displacements. `--paired-head PBEsol=pairs.xyz
--wE 0 --wS 0 --wF 1 --batch 6 --microbatch 2 --epochs 1` gave differential
loss 15.43920736 (eV/Å²)² and post-step absolute TRAIN force RMSE
237.39 meV/Å. No E/S labels and all E0 entries zero. The packed FP64
directional checks on the two trained EMAs gave relative discrepancies of
1.63e-8 (one row per DFT method) and 5.19e-10 (one displacement pair).

`$HARMONIC` below is the locked `harmonic-dev` reconstruction, not the
development label split. The six records are TRAIN frames 82/83, 92/93
and 156/157 (zero-based). Check the extracted input hash before fitting.

```sh
sed -n '9081,9148p;9917,9992p;16817,16876p;16876q' "$HARMONIC/cart/train.xyz" > pairs.xyz
build/f3r_train --arm R6 --narrow --paired-head PBEsol=pairs.xyz \
  --wE 0 --wS 0 --wF 1 --batch 6 --microbatch 2 --epochs 1 --seed 42 \
  --draw-seed 42 --train-metrics 6 --timing --save-ema pairs.f3r
build/test_mixed --pair pairs.f3r pairs.xyz
```

| Artifact | SHA-256 |
|---|---|
| `smoke-matpes.xyz` | `2dd1572d997c86925c81783a4a42daffc25678439d67e210966fbdac6a96a441` |
| `smoke-omat24.xyz` | `d7d9b6820f5aa82f9d0fde78dd15a7996a5b9e98a609055a4794d9c8a8873d91` |
| MatPES validation prefix | `41f7a03a5cb8a09b073e0d5fa47a71a231d2a8609790109dfe0c6d8b8bd6d739` |
| OMat24 validation prefix | `dde832762e87efa67af2fbed1cf3e217035c1842ed8cc2c5ff2b1a38a8a29353` |
| `pairs.xyz` | `70cb34ec66f66c01323b003f66ef0f487e6e0c32e796e18d45ce7250d7b73bb2` |
| Full R6 EMA | `a84c890dcc1e111256ce34802d1484d594abad53610d41f4b30a6f29a1549828` |
| Paired R6 EMA | `841e46ebe0fa05c16c470aafb65551dcf24004109875d8b7db8219ba0d3aa321` |
| Cached full R6 EMA | `058f35f32671369bb12b38e9d4530ecabf334b8b32f8bae9575019a3096c14c1` |
| Cached step-2 state | `1235ac640d2adb98240ba7713e21dc56a8d53c51adb3c647d7f313162b3aa16f` |
| Cached resumed EMA | `5b684b680c87aca0e9b6de2beb5e0b3b87a36fdec1d7d80ce3202d51febc2cde` |

With the same three updates and LoupMD `3f17017fcc` (cached aggregates),
the trainer measured 1.0616 s training, 0.3539 s per update and 5.8290 s
through export. This is a separate short run, not a sustained throughput
comparison. Resuming the exact step-2 snapshot produced a final EMA differing
from the uninterrupted run by 4.93e-9 relative L2; the fixed-gradient
continuation test was bit-exact. Trained mixed derivative checks gave 1.20e-8
relative error for the cached full R6 and 8.22e-10 for the paired EMA.
The cached validation RMSE triples (E/F/S, same units as above) were
974.939307 / 740.707437 / 121.428684 for MatPES and
747.609802 / 2966.70159 / 65.9800883 for OMat24. Resuming changed the
two heads' scores by at most 0.000044 / 0.000057 / 0.000036 respectively.

An independent restart control used the earlier engine (`114488cf30`),
the same draw, and the same three-update command above. Continue through
step 3, then resume twice from that run's single step-2 file. For comparison,
repeat the entire fit twice with seed 42, then once with `--seed 43`
keeping `--draw-seed 42`. Both resumed EMAs were within 4.97e-9 relative
L2 of the uninterrupted EMA, versus 0.00490 and 0.00492 for the two fresh
repeats. Relative to the **distance between seeds** 42 and 43, those restart
differences were 3.46e-9 and 3.52e-9, versus 0.00347 and 0.00349 for the
fresh repeats. The step-2 workspace, live parameters and EMA were finite;
the first 41×41 basis had max absolute `QᵀQ−I` residual 1.03e-7.
These checks distinguish restoring the optimizer from reproducing a fresh
floating-point trajectory; they are not a statistical accuracy comparison.

For a reduced sampler comparison on the same smoke TRAIN files, seed 42,
`--epoch-samples 8397 --balance-low matpes=64 --protect-tail omat24=32`,
both the native Gate 1 sampler and F3R returned `fe5df0b475e02a54`,
`79c0e5907d26c7d1`, `52563fce0fee92b3` for epochs 1–3. This checks the
low-force boundary and replay order, not the full reference exposure.

### Matched three-update integration check

Using LoupGYM `7f160518f1` (includes epoch-zero TRAIN evaluation), rebuild
against each pinned LoupMD revision and repeat the `fit --save-state ...`
invocation above, with distinct outputs. Guarded `leto`, cached first then
joint, no compute PIDs at either preflight. Same supervision
`9a4e402d744f1cee`, recipe `f067a800d1fae010`, draw `3a107a2112915fad`,
90 atoms and 5,240 directed edges in both runs.

| LoupMD | Train (s) | s/update | Invocation (s) | Epoch loss |
|---|---:|---:|---:|---:|
| Cached `3f17017fcc` | 1.065305 | 0.355102 | 6.248212 | 45.31346 |
| Joint `147c62d50f` | 0.430257 | 0.143419 | 4.290598 | 45.50039 |

One short ordered pair, not a mirrored throughput benchmark. The joint
invocation followed a warm GPU; do not extrapolate to production batches or
interpret independently trained EMAs as numerical equivalence checks.
Final validation E/F/S RMSE (units above) changed from 997.47/737.05/123.67
to 999.21/740.39/119.53 on MatPES and from 741.82/2963.29/65.81 to
735.16/2971.50/65.90 on OMat24.

| Artifact | SHA-256 |
|---|---|
| `cached.f3r` | `921c061c463522a578f891497c035b37db8ce4c257de48beb5c657897698a3a7` |
| `integrated.f3r` | `5537849cbd756439de87092fed565b33c4afe4aedcfe05db6dc699a3f22ea50a` |
| `cached.log` | `b6d39dd9a54d402dc88d5a5f870628df626e24f674185ab3d422a8a58fac7bed` |
| `integrated.log` | `3acd8a231841a244e3bbde5c4809c30663aa47d703e6e92fe70e6f64b257fa0a` |

### Two-frame TRAIN learnability diagnostic

Fixed full-width arms, five species, one TRAIN example per head, no held-out
scoring, no intermediate snapshots or model selection. Use the smoke files
hashed above. These are zero-based examples 7 (MatPES `mp-1185409`) and 12
(OMat24 `agm005789921_ABC3_5112_spg46_4_0_rattled-500-subsampled_fwthjg`).
Under the same guard, with LoupMD `3f17017fcc`:

```sh
sed -n '98,103p;103q' "$TRAIN/smoke-matpes.xyz" > fit-matpes.xyz
sed -n '194,205p;205q' "$TRAIN/smoke-omat24.xyz" > fit-omat24.xyz
for arm in R1 R6; do
  build/f3r_train --arm "$arm" --train-head matpes=fit-matpes.xyz \
    --train-head omat24=fit-omat24.xyz --epochs 32 --batch 2 --microbatch 2 \
    --seed 42 --draw-seed 42 --lr .003 --lr-final .0001 --force-sites 12 \
    --wE 1 --wF 20 --wS 100 --soap-center --soap-refresh 32 --ema .98 \
    --eval-every 8 --train-metrics 2 --timing --save-ema "fit-$arm.f3r"
done
```

Both completed 32 updates (64 frame presentations, 448 atoms, 12,416 edges)
on guarded `leto`, supervision `d52b63f13661132c`. `[Work]` records the
live loss **before** each update. Both spiked at update 3, despite no
reported excess SOAP steps. Peak gradient norms were 952.47 and 1013.44
respectively. The EMA force errors initially rose on MatPES; neither final
OMat24 stress error improved. This diagnostic tests whether the trainer can
fit its inputs, not which arm to choose or how well it generalizes.

| Arm | Parameters | Live loss 1 → 3 → 32 | Final EMA loss¹ | Training / invocation (s) |
|---|---:|---|---:|---:|
| R1 | 2,447,248 | 6.26966 → 132.633 → 0.073020 | 0.066645 | 0.641 / 1.269 |
| R6 | 2,663,584 | 7.74823 → 149.115 → 0.063405 | 0.054438 | 3.476 / 4.215 |

¹ Reconstructed from each head's RMSE in eV units as the mean of
`E² + 20 (N/12) F² + 100 S²` for N = 4 and 10. Times are single short runs.

| Arm / method | E RMSE 0 → 32 | F RMSE 0 → 32 | S RMSE 0 → 32 |
|---|---:|---:|---:|
| R1 MatPES | 116.19 → 35.38 | 441.85 → 35.02 | 23.90 → 15.99 |
| R1 OMat24 | 138.40 → 26.63 | 816.00 → 50.21 | 22.45 → 23.57 |
| R6 MatPES | 185.60 → 7.52 | 455.20 → 19.03 | 25.60 → 13.06 |
| R6 OMat24 | 254.09 → 6.76 | 913.52 → 46.98 | 20.47 → 22.91 |

Units as above. SHA-256 receipts (logs include GPU preflight):

| Artifact | SHA-256 |
|---|---|
| `fit-matpes.xyz` | `d1905ad48a6fc918e9d5234315139042a9a726bf1a18240e9a957f56472a9e87` |
| `fit-omat24.xyz` | `4cc0c0fd20ae9e29f46d1ec83bf980fd0467657f24e89cf464566b31b340950c` |
| `fit-R1.log` | `19165f0617e1e11428e5d6479e32be6405b9994d094b3c58b26d08f89b1d6293` |
| `fit-R6.log` | `22f5afd8ddfd51db3d3a5056b95247fc27684cc2a6034fd452818a0be3b9d430` |
| `fit-R1.f3r` | `991c53ab4905a497fe033cd27818f4c9b12b345dd172f45d398b37cb9d266a7c` |
| `fit-R6.f3r` | `7444a9f5771f7a6d2a9af494194c97ad9b89d89033333eb9f6717c7992fb4b2f` |

### TRAIN-only transfer diagnostic

The source is the 32-update full R6 EMA on the `start32` 256 MatPES + 256
OMat24 TRAIN split. Both target runs used the same six PhononDB PBEsol
TRAIN pairs and a fixed three-pair **TRAIN** holdout, never the official
validation/test or locked labels. Each pair displaced one site by 0.02 Å
between frames. All nine parents and reduced formulas are distinct and
absent from both source TRAIN files (MatPES `mp_id`, OMat `sid` parent
prefix, and composition reduced by the atom-count GCD). Every held-out
element was present in the six fit pairs.

From the same PhononDB `cart/train.xyz` as above, inside the workstation
guard, LoupMD `ce0b95054c`:

```sh
D="$HARMONIC/cart/train.xyz"
sed -n '291063,291106p;387931,387990p;395767,395812p;524633,524684p;714665,714716p;1357689,1357732p;1357732q' "$D" > train.xyz
sed -n '291591,291634p;387871,387930p;1489093,1489144p;1489144q' "$D" > hold.xyz
paired_fit() {
  build/f3r_train --arm R6 --paired-head PBEsol=train.xyz \
    --valid-paired-head PBEsol=hold.xyz --wE 0 --wS 0 --wF 1 \
    --pair-center-weight 1 --epochs 8 --batch 12 --microbatch 6 \
    --seed 42 --draw-seed 42 --lr .001 --lr-final .0001 --ema .98 \
    --eval-every 8 --train-metrics 12 --timing "$@"
}
paired_fit --save-ema scratch.f3r
paired_fit --init-from "$START32/R6/final.f3r" --init-new-head PBEsol \
  --init-drop-unused --save-ema transfer.f3r
```

Both exported only PBEsol with 12 species and zero E0. Warm start copied
2,660,672 parameters and initialized 1,904 method-specific parameters
afresh. Reversing all 83 species and both methods of the source gave a
bit-exact parameter round trip; the largest absolute FP64 E/F/strain output
difference was 7.0e-15. All eight draws matched (`fe8c618ecd8cadc1` first,
`567fc4d6f48f067d` last), 96 frames, 2,192 atoms and 122,352 directed edges.

| Initialization | Holdout F RMSE 0 → 8 (meV/Å) | Holdout response RMSE 0 → 8 (meV/Å²) | Training / wall (s) |
|---|---:|---:|---:|
| Scratch | 1144.05 → 649.10 | 2366.97 → 1715.85 | 3.350 / 4.599 |
| Transfer | 370.16 → 427.42 | 1880.43 → 1661.00 | 3.352 / 4.435 |

Fixed final EMA, no checkpoint selection. On these three materials (432
force and 216 response components) the transferred model's absolute force
error **increased** during fitting, even as its response error fell. One
seed and a small TRAIN holdout do not establish generalization. Timings
are single runs on guarded `leto`, scratch first, excluding source training.

| Artifact | SHA-256 |
|---|---|
| `start32/R6/final.f3r` | `555cf1ba664d761b0d890d30c09936f160542a4143b392b5e10a376eec222a99` |
| `train.xyz` | `4f83b4f134fcc8f486090746b9487aca12f8012f7a16ea5bac1210d70cb9262b` |
| `hold.xyz` | `02a6f3fe5e2aa54e9da9e6acc26b509e88eaa428a39ea6c1022d140f49cd30c8` |
| `scratch.f3r` | `4ba2cbe4e52dad2b8ab8d0c2e05ca7411e4756fb8217551745d99f16f736967a` |
| `transfer.f3r` | `77cd18e7a3729f92cc30910a00c2b7c5b87664d5617570e0c4379ada34ba565a` |

### Sources

| Source | Use |
|---|---|
| [Vyas et al., SOAP](https://arxiv.org/abs/2409.11321) | Two-sided preconditioning; here centered diagonal variance, coupled β=.995, tiles up to 64 per side |
| [Liang et al., Cautious Optimizers](https://arxiv.org/abs/2411.16085) | Cautious AMSGrad-Adam for vector parameters |
| Ziegler, Biersack & Littmark, *The Stopping and Range of Ions in Matter* (1985) | Screened core with Loup-F quadratic subtraction at the covalent-radius join |
