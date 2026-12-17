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

### Training throughput and limits

**Numerical caveat:** the optimized engine is not trajectory-equivalent.
On a trained R6 first SOAP refresh, the difference between updates was
up to 97% of the reference EMA update norm (95% even between repeats).
See [first-refresh sensitivity](#first-refresh-sensitivity-the-updates-are-not-interchangeable)
before interpreting the timings.

**Cold reference shape.** One full-width R6 update on the two smoke TRAIN
files hashed above (no validation, no warmup). Guarded `leto`, RTX 4000 Ada,
no compute PIDs, 0% utilization and 2 MiB in use at preflight. CUDA 13.2.86,
`make ARCH=sm_89 NVCC=nvcc`, LoupMD `ce0b95054c`, LoupGYM `0a8034cc8b`.
Run inside the reservation with `$TRAIN` as above, and a fresh output directory:

```sh
train_args=(--arm R6 --train-head matpes="$TRAIN/smoke-matpes.xyz"
  --train-head omat24="$TRAIN/smoke-omat24.xyz" --data-threads 6
  --wE 1 --wF 20 --wS 100 --soap-center --soap-refresh 32 --force-sites 12
  --epochs 1 --timing --seed 42 --draw-seed 42 --lr .001 --lr-final .0001)
build/f3r_train "${train_args[@]}" --epoch-samples 256 --batch 256 \
  --microbatch 16 --save-ema reference.f3r
```

Supervision `9a4e402d744f1cee`, recipe `31a2f6ee51cf5326`, draw
`000b74680cba433f`: 256 frames, 3,612 atoms, 166,414 directed edges.
Loss 66.6428069, gradient norm 349.0638, no excess SOAP step. Training
including the first basis refresh took 5.011188 s; wall including setup
and EMA export was 5.836407 s. The historical log includes preflight.

| Artifact | SHA-256 |
|---|---|
| `reference.log` | `cae4e8884f0a9393e129b5eb73c1d75b33323115510cf7de09aec13e80507557` |
| `reference.f3r` | `d67e8db5d6184064f95d78b6e71d419a51b678a16ef2a2984eb57fa0e9cec158` |

**Final cold replay.** One new process on the same guarded workstation,
LoupMD `4d8c6b03da`, LoupGYM `e154fec2fc`. Rebuild both pins and run the
identical command in a fresh directory. Same supervision, recipe, draw,
structure, atom and edge counts. Loss 66.64280659, gradient norm 349.0638,
no excess SOAP step. Training took **1.729310 s** and invocation **2.558455 s**.
The historical and final times are individual observations, not a warmed
benchmark; the trainer revisions also differ. Neither run included validation.

| Final artifact | SHA-256 |
|---|---|
| `reference.log` | `10f0099d2552ae6e7efe0fbc5c04832f23c36232097742068d112d6c3d944497` |
| `reference.f3r` | `864e6dded62f05597aaf4ff4b6887c1f3fca85ed60f9c8bdbde33cf6a6ab0002` |

**Phase attribution, not a second cold benchmark.** LoupGYM `e154fec2fc`,
baseline LoupMD `ce0b95054c`, same workstation and TRAIN stream. Nsight Systems
2025.3.2, three separate 16-frame updates, draw `1a414cfd6a4b7e93`, 640
atoms and 30,048 edges. In the exported SQLite CUPTI kernel trace, use the
two `prepare` launches to identify evaluation and mixed reverse, with
`loss_seeds` between them and `k_grad_norm2` starting each optimizer step.
Sum GPU durations, not CPU API waits; the packed H2D copies are separate.

```sh
nsys profile --sample=none --cpuctxsw=none --trace=cuda --export=sqlite \
  --output=base build/f3r_train "${train_args[@]}" --epoch-samples 48 \
  --batch 16 --microbatch 16 --save-ema base.f3r
```

| Update | Atoms | H2D ms | E/F/strain ms | Seeds ms | Mixed ms | Optimizer ms |
|---|---:|---:|---:|---:|---:|---:|
| 1 (refresh) | 228 | 0.0162 | 103.262 | 0.0090 | 243.757 | 15.018 |
| 2 | 228 | 0.0127 | 85.593 | 0.0084 | 216.681 | 1.183 |
| 3 | 184 | 0.0118 | 74.909 | 0.0086 | 182.632 | 1.188 |

Kernels accounted for 924.25 of 926.59 ms training. The dominant kernels
across the three steps were `couple` (208.43 ms), `send_pull` (146.09),
`send_moments` (133.40), `mix` (101.81), `correlate_pull` (94.38), `refine`
(75.40), `correlate` (66.82) and `project` (56.48). Jacobi took 13.77 ms
on refresh only. This left about 0.25% of the training interval outside
kernels, including copies and gaps; no evidence here for CUDA graphs or
more elaborate transfers. This does not measure large-pool loading costs.

To recover these phases in each exported SQLite file, **only for this
one-microbatch-per-update, no-validation trace**:

```sql
WITH ks AS (
  SELECT k.start, k.end-k.start AS dt, s.value AS kernel
  FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
), p AS (
  SELECT *, sum(kernel='prepare') OVER (ORDER BY start) AS n,
            sum(kernel='k_grad_norm2') OVER (ORDER BY start) AS opt FROM ks
)
SELECT (n+1)/2 AS step,
       CASE WHEN kernel='loss_seeds' THEN 'loss' WHEN n%2=1 THEN 'eval'
            WHEN opt=n/2 THEN 'optimizer' ELSE 'mixed' END AS phase,
       count(*), round(sum(dt)/1.e6,4) AS milliseconds
FROM p WHERE n>0 GROUP BY step,phase ORDER BY min(start);
```

Repeating this trace in separate directories for interim MD `157ed54c70`
and final `4d8c6b03da` gave the same draw and counts. Times are milliseconds
for the entire three-update interval; kernels exclude setup and copies.

| Engine | Training | Kernels | E/F/strain | Mixed | Optimizer: refresh / ordinary / ordinary |
|---|---:|---:|---:|---:|---|
| Baseline | 926.594 | 924.248 | 263.764 | 643.070 | 15.018 / 1.183 / 1.188 |
| Interim | 518.178 | 492.812 | 176.450 | 297.853 | 16.103 / 1.193 / 1.188 |
| Final | 322.789 | 319.599 | 118.868 | 183.255 | 15.042 / 1.186 / 1.223 |

The interim first launch included 23.44 ms of CUDA library loading. Final
step 2 took 39.478 ms in evaluation and 61.361 ms in mixed kernels; all three
packed H2D transfers totaled 0.0424 ms. `cached_gradient` ran 18 times,
six per step. The largest remaining kernels were `send_pull` (23.13%),
`correlate_pull` (17.56%), `send_moments` (15.13%), `couple` (13.69%) and
`correlate` (7.25%) of final training kernel time. The raw `.nsys-rep`
SHA-256 digests in table order:

```
5a7026961e8ae58c51059a09a2f4dc67c8ac3473fffe5eb2f9eafa5fad0d81ce
b2905096baa587633844dedd5c86198e317292788bec7f35700b7e52bab74142
cfbf6c01609ff9e20dd31d0f803ee8c9abfc141a360cd85e15a28e6b58aab20f
```

**Packing sensitivity (baseline engine).** Starting each invocation from `--init-from
reference.f3r`, use the same arguments with `--epoch-samples 64 --batch 64`
and change only `--microbatch` and the output path. Draw `a83bdadad01718d2`
always covered 836 atoms and 39,696 edges. Mean training seconds per update
for 16 vs 32 were 1.187658 vs 1.167703 in 16/32/32/16 order and 1.188428 vs
1.169640 in reverse order. All eight losses were between 90.429682 and
90.429685. These are short, separate processes, not sustained throughput
measurements. The small observed difference does not justify changing the
default or the reference microbatch of 16. Recheck after engine changes.

**Warmed, matched updates (not the 256-frame cold runs).** The separate
native replay harness compared LoupMD A `14170c4758` against B
`4d8c6b03da`, both with LoupGYM `e154fec2fc`, on guarded `leto`.
Each architecture used its own trained `start32` EMA, 256 MatPES + 256
OMat24 TRAIN pool, seed 42, draw `2d3413d7365c4e51`, batch = microbatch = 16.
It replayed the same first 16 frames (180 atoms, 7,176 edges), **not** the
next 16 frames of a training trajectory. Step 1 starts with fresh optimizer
state and refreshes the bases. Step 2 starts from common serialized step-1
history and performs an ordinary update. Each timing block accumulated at
least 3 s of native updates after warmup. The isolated same-process builds
ran ABBA, then the reverse builds ran BAAB. Timers include gradient clear,
packing/upload, evaluation, seeds, mixed reverse, SOAP/EMA and synchronized
loss readback. They exclude history resets, probe copies, setup, validation
and checkpoint I/O.

For reproduction, the paired harness archive is `loup-f3r-speed/ab/recipe.tar.gz`
on the shared workstation volume, SHA-256
`37fa9a7ec386733ae9844a9478fe141ba9e26e3d8d16dbae1c2b5015535710ac`.
Use a fresh extraction with the pinned A/B source directories and the
original `start32` inputs. `tools/run.sh` owns the guard and refuses busy GPUs.

```sh
bash tools/build.sh AB A
bash tools/build.sh AB B
bash tools/build.sh BA B A
bash tools/run.sh R6 replay AB BA
bash tools/run.sh R1 replay AB BA
```

| Architecture / update | ABBA ms A → B | BAAB ms A → B | A/B speed ratios |
|---|---:|---:|---:|
| R1 ordinary | 121.616 → 24.082 | 122.186 → 24.147 | 5.05 / 5.06 |
| R1 refresh | 133.877 → 36.223 | 134.500 → 36.266 | 3.70 / 3.71 |
| R6 ordinary | 239.821 → 80.745 | 239.432 → 81.194 | 2.97 / 2.95 |
| R6 refresh | 253.018 → 94.611 | 253.325 → 95.172 | 2.67 / 2.66 |

The paired `receipt-matched.json` SHA-256 is
`a8984db4c1bf404367621525e495928275046f807353ed052d0c98c55d46f43c`.
These timings do **not** establish equal optimizer trajectories or equal
time to an accuracy target; see the sensitivity check below.

**Memory scope.** The harness samples `cudaMemGetInfo` immediately before
and after engine construction at capacity 512 atoms / 32,768 edges. This
allocator-rounded delta is not peak training VRAM; batch buffers, optimizer,
history snapshots and the runtime are outside it. R1 A → B consumed
160 → 316 MiB in AB order and 162 → 314 MiB in BA order. R6 consumed
198 → 1,392 MiB and 196 → 1,394 MiB respectively. Full-width R6 FP32
mixed send and joint response storage alone uses
`min(capacity_atoms, 517) × 2,073,600` bytes (1,012.5 MiB here), excluding
route metadata. Larger packed calls use recomputation, not unbounded growth.
These results do not predict the cost of other microbatch sizes or a full run.

**Final caller checks.** With the final pins, use the new cold `reference.f3r`,
the narrow paired EMA and `pairs.xyz` from the PhononDB check, and the same
`start32` TRAIN files used for transfer. Run the GPU binaries under the guard.

```sh
make ARCH=sm_89 NVCC=nvcc build/test_loss build/test_sampler build/test_soap \
  build/test_restart build/test_transfer build/test_mixed
build/test_loss
build/test_sampler
build/test_soap
build/test_restart
build/test_transfer "$START32/R6/final.f3r" "$START32/split/train-matpes.xyz" \
  "$START32/split/train-omat24.xyz"
build/test_mixed reference.f3r "$TRAIN/smoke-matpes.xyz" "$TRAIN/smoke-omat24.xyz"
build/test_mixed --pair pairs.f3r pairs.xyz
```

Both FP64 directional checks passed (relative error 1.871e-8 full E/F/strain,
5.24e-10 narrow differential). The trained permutation probe preserved outputs
to 6.86e-15 max absolute error with an exact parameter round trip. Strided
SOAP tiles, fixed-gradient continuation, pair derivatives and replay
boundaries passed. These checks cover separate contracts: the FP64 probe
does not exercise the FP32-only response cache.

### First-refresh sensitivity: the updates are not interchangeable

The warmed, trained comparisons above also checked pre-update force,
gradient and post-update EMA. On R6 the largest cross-build relative L2
gradient difference was 4.86e-7 (same-build repeats: 3.42e-7); maximum
force RMS difference was 4.89e-7 vs 3.07e-7 eV/Å. After the ordinary
update, relative EMA difference was at most 1.92e-6 vs 1.36e-6. The first
basis refresh behaved very differently:

| First refresh | ΔEMA / reference EMA norm¹ | ΔEMA / reference **update** norm¹ |
|---|---:|---:|
| R1 | 0.00617 / 0.00601 | 1.027 / 1.006 |
| R6 | 0.00480 / 0.00467 | 0.973 / 0.947 |

¹ Maxima across the two build orders, cross-build / same-build. For
post-update EMAs `x, y` and identical initial `p`, the ratios are
`‖y−x‖₂/‖x‖₂` and `‖y−x‖₂/‖x−p‖₂`. In the R6 AB-order probes, refresh
update cosines were 0.530–0.533 across builds and 0.550–0.569 on repeats;
ordinary updates from a common history were all above 0.99999999.
The independent FP64 norm audit (`norms-matched.json`, SHA-256
`8caeb1980412197f81c34a3b8ad7ffe33ab6ec717b074ab60877f54f445a221d`)
covered both orders. The first 41×64 element tile had only 19 nonzero rows
and numerical rank 19 at relative SVD cutoff 1e-6 in all 16 refresh probes.

A plausible mechanism, **not an isolated causal finding**, is the first
centered SOAP update. The first observation has zero centered variance.
After the Jacobi refresh, the bias-corrected projected mean `m` enters as
`m/(|m|+1e−8)` before rotation back into parameter coordinates. Small
perturbations to the projected coordinates or the basis can therefore
matter even when the unprojected gradients agree closely. The optimizer,
precision and schedule were not changed for this check. Nominal EMA decay
0.98 is capped at `(1+t)/(10+t)`; step 1 thus weights the **new** parameters
by 9/11, not 0.02.

**Eight-step diagnostic.** Two fresh runs per binary (A1, B1, B2, A2) used
A `ce0b95054c` (same engine sources as `14170c4758`) and B `4d8c6b03da`,
both with GYM `e154fec2fc`. The two trainer binaries were fixed throughout:
A `9a85dc493cb8ad95453ee70e95a126314d80a84c7ba017d868f12125e16af50b`,
B `d099088fc3ff9c4b0ff956189cffa6d10b4c588756dd7c637be601cbeb658889`.
This uses the original `start32` 256 + 256 TRAIN pool, **not** the full
smoke files, to keep the separate 16 + 16 internal holdout out of the E0 fit.
All four files originate from TRAIN; these are neither official development
nor locked labels. No validation-based selection. For each binary and seed,
under the guard with a distinct `$OUT`:

```sh
"$BIN" --arm R6 --train-head matpes="$START32/split/train-matpes.xyz" \
  --train-head omat24="$START32/split/train-omat24.xyz" \
  --valid-head matpes="$START32/split/valid-matpes.xyz" \
  --valid-head omat24="$START32/split/valid-omat24.xyz" \
  --batch 16 --epoch-samples 128 --epochs 1 --seed "$SEED" --draw-seed 42 \
  --microbatch 16 --lr .003 --lr-final .0001 --ema .98 --soap-refresh 32 \
  --soap-center --wE 1 --wF 20 --wS 100 --force-sites 12 --data-threads 8 \
  --train-metrics 128 --save-ema "$OUT"
```

At seed 42, all four had matching initial holdout RMSE to the precision
shown: MatPES E/F/S 1404.94 / 1606.08 / 41.48, OMat24 484.64 / 2164.18 /
49.15 (meV/atom, meV/Å, meV/Å³). Loss is the epoch mean of the eight
live pre-update objectives. All end metrics use the last EMA.

| Run | Loss | TRAIN MatPES F | Holdout MatPES E/F/S | Holdout OMat24 E/F/S |
|---|---:|---:|---|---|
| A1 | 84.141 | 2449.80 | 1195.75 / 1744.75 / 50.26 | 450.35 / 2282.18 / 49.13 |
| A2 | 82.672 | 2131.86 | 1230.62 / 1745.84 / 47.21 | 466.85 / 2376.51 / 48.31 |
| B1 | 85.726 | 2536.66 | 1206.29 / 1723.92 / 48.49 | 459.93 / 2318.82 / 48.14 |
| B2 | 86.031 | 2468.71 | 1162.82 / 1809.62 / 49.45 | 428.02 / 2272.77 / 48.96 |

At this seed, neither epoch loss nor TRAIN MatPES force ranges overlapped.
The loss mean shifted by +2.472 versus a maximum within-build difference
of 1.469. All six holdout RMSE ranges overlapped; **both** methods' force
errors rose in every run. Relative L2 distances of final EMA weights were
0.02578 and 0.02603 within builds vs 0.02485–0.02729 across builds.

**Paired seed check, not model selection.** Four additional initializations,
one run per binary per seed, alternating order. All 12 runs (including seed
42) used the same `--draw-seed 42` and supervision `4b32642275d04935`.
Draw `ebdbeecf8e0120e2` contained 67 MatPES + 61 OMat24 frames, 1,700 atoms
and 73,576 directed edges. No excess SOAP step was reported. Entries below
are **B minus A** within each seed; positive means higher error. Force RMSE
differences are in meV/Å. The paired summaries exclude seed 42.

| Seed / order | Loss A → B | Δ loss | Δ TRAIN MatPES F | Δ held MatPES F | Δ held OMat24 F |
|---|---:|---:|---:|---:|---:|
| 43 AB | 128.745 → 132.594 | +3.849 | +246.91 | −7.09 | −20.99 |
| 44 BA | 96.447 → 98.251 | +1.804 | −40.82 | +2.11 | +58.70 |
| 45 AB | 99.432 → 96.264 | −3.168 | +23.67 | +2.27 | −52.74 |
| 46 BA | 108.840 → 110.021 | +1.181 | −213.76 | +16.50 | +46.71 |
| Mean | — | +0.917 | +4.00 | +3.45 | +7.92 |
| Median | — | +1.492 | −8.57 | +2.19 | +12.86 |

Loss and held MatPES force error were higher on B in three of four pairs,
but the sign changed for every metric. TRAIN MatPES force shifts also
changed sign with execution order; order and seed cannot be separated
here. This is inconclusive about a systematic regression, not evidence
of equivalence, generalization, or time to accuracy. The four seed-42
and eight paired logs are retained in `loup-f3r-gym/sensitivity01` on the
shared volume (SHA-256 of `LC_ALL=C; export LC_ALL; cat *.log` output:
`e1c68d7443ce6dd2c3ee60c72f603115d1cf256d993cb8f0095b6fffa0778995`).

### Isolating the first SOAP update

**Keep the native default.** Increasing only the first projected denominator's
epsilon from 1e-8 to 1e-5 made the update direction much more repeatable,
but increased both held-out head losses in every short pair below. This
was a scratch experiment, not a training option or a change to the timing
or accuracy baselines. Unlike the [upstream SOAP initialization](https://github.com/nikhilvyas/SOAP/blob/main/soap.py#L134-L150),
which uses the first gradient to initialize the preconditioner and skips
the parameter update, native centered SOAP builds the basis **and** takes
the first step. Neither experimental control skipped an observation or step.

**Recorded-gradient replay.** On guarded `trillian` (RTX A4000), MD
`b94e683932` + GYM `27ec9d5083`, replayed each arm's eight measured first
gradients from the two matched build orders above against its own trained
`start32` EMA. Repeats with the identical A1 gradient reproduced the saved
baseline EMA bit for bit in both orders. The sole candidate, fixed before
scoring, used 1e-5 on the first matrix application after clipping; same
covariance, Jacobi refresh, loss, batch, EMA and learning-rate schedule.
The damping control used 1e-8 and scaled only step 1's learning rate to
match that gradient's candidate EMA displacement norm.

| Arm / first step | Mean ‖ΔEMA‖ | Mean cos(ΔEMA,−grad) | Min cross cosine | Max cross relative gap | Mean post-step force loss |
|---|---:|---:|---:|---:|---:|
| R1 native | .9334 | .0425 | .4715 | 1.0273 | 28.544 |
| R1 damped | .3218 | .0425 | .4715 | 1.0279 | 31.447 |
| R1 1e-5 | .3218 | .1214 | .9990 | .0441 | 28.590 |
| R6 native | .8623 | .0540 | .5276 | .9729 | 28.886 |
| R6 damped | .3539 | .0540 | .5276 | .9720 | 31.876 |
| R6 1e-5 | .3539 | .1297 | .9996 | .0270 | 28.963 |

Cross comparisons use A1/B1 and A2/B2 within each order; gap is the
update-relative ratio above. Force loss on the same first 16 TRAIN frames
was 33.277 / 34.604 before the R1 / R6 EMA updates, respectively. Matching
norm alone did not stabilize direction. Reapplying each measured first
moment in the **same A1 basis** per order reduced native maximum cross gaps
to .0529 / .0546 (1e-5: .000350 / .000278). This implicates basis variation,
not just sensitivity at fixed coordinates. The frozen basis was diagnostic
only. With alternating recorded A1/B1 gradients, first-step moment and
workspace bytes matched exactly. After copying candidate live and EMA
parameters into the native control at step 1, all persisted optimizer
tensors, live parameters and EMA were bit-identical at steps 2 and 32
(including the next refresh). This does not imply trajectory equality.

**Fresh fits on a separate development split.** One pass of 1,024 TRAIN
frames per head, excluding the smoke pool, with 96 MatPES and 192 OMat24
upstream validation frames from the public long120 development panel.
Historical `split=blind` metadata is retained there; no locked labels.
Score all atoms per head, not the separate site-mask benchmark.
`loup-f3r-curve/split/split.json` SHA-256
`70b9a257d806b1f6f12c6903c3cd776c831e1c4e25a7261c7f9e18065b419cf5`.
Each pair used `--seed N --draw-seed N`; draws for 42/43/44 were
`58a47dd7bdf2d969`, `316e4fe4898a4bbb`, `3302a8c0dedc21d9`.
Same losses and optimizer as above, `--epochs 4 --epoch-samples 2048
--batch 16 --microbatch 16 --stop-after 128` (128 of 512 updates,
30,124 atoms, 1,395,596 edges). At seed 42 only, a third fit matched the
first EMA norm using **its own** initial gradient and two shadow steps on
copies. The actual first learning-rate multipliers were .36474 (R1) and
.34533 (R6), not ratios borrowed from the trained replay. No later damping.

| Arm / seed / step 1 | ‖ΔEMA₁‖ | TRAIN mean loss | DEV Mat / OMat loss | DEV Mat / OMat F RMSE (meV/Å) |
|---|---:|---:|---:|---:|
| R1 42 native | .05934 | 56.579 | 2.084 / 72.920 | 231.01 / 1778.08 |
| R1 42 1e-5 | .02163 | 56.466 | 2.229 / 72.980 | 226.42 / 1778.60 |
| R1 42 damped | .02162 | 56.251 | 2.185 / 72.542 | 229.90 / 1773.35 |
| R1 43 native | .06922 | 55.646 | 2.368 / 71.909 | 245.71 / 1766.74 |
| R1 43 1e-5 | .02051 | 55.690 | 2.467 / 72.434 | 250.94 / 1773.00 |
| R1 44 native | .06190 | 56.003 | 2.314 / 71.015 | 255.16 / 1754.78 |
| R1 44 1e-5 | .02162 | 55.979 | 2.546 / 72.048 | 270.34 / 1767.50 |
| R6 42 native | .06486 | 57.497 | 2.701 / 73.740 | 272.98 / 1788.29 |
| R6 42 1e-5 | .02236 | 59.926 | 2.933 / 78.842 | 289.76 / 1849.50 |
| R6 42 damped | .02236 | 628333 | 5.728e8 / 88.485 | 4526543 / 1960.62 |

TRAIN is the mean pre-update objective. DEV is final EMA; reconstruct the
unit-weight objective per head from printed RMSE in meV units as
`(E² + 100 S² + 20 F² nF/(36 nE))/1e6` (`nF` counts components).
The candidate raised frame-weighted DEV loss by .412 on average over the
three R1 seeds and 3.479 in the R6 control. **R6 damping failed badly**
despite finite values and no SOAP excess-step warning. These small paired
checks do not identify a cause of that failure or establish long-run accuracy.

**Receipt.** `/mnt/homes/zwingel/loup-f3r-gym/soap-isolate01/receipt.tar.gz`
(SHA-256 `b86a517e1dd80bde3dacff17c1a7bd7ced3fb7d011f68fbe763b111520f134e1`)
contains the raw logs, `results.sha256` (EMA files retained alongside),
`check.py` and `recipe.tar.gz` with the native probes, source snapshots
and exact commands. To replay on an eligible reserved `trillian`, unpack
the receipt under `/mnt/homes/zwingel`, extract **only** the inner recipe
into a new empty run directory there and invoke `bash run.sh` from that
directory. It consumes the shared `loup-f3r-speed/ab` gradient archives,
`loup-f3r-screen/start32` models and `loup-f3r-curve/split` files and guards
each CUDA execution. Run `../check.py` with the shared `loup-f2-refs/.venv`
Python from the run directory to reconstruct DEV losses from logs.
The archive is a research control, not a resumable production trainer.

### Sources

| Source | Use |
|---|---|
| [Vyas et al., SOAP](https://arxiv.org/abs/2409.11321) | Two-sided preconditioning; here centered diagonal variance, coupled β=.995, tiles up to 64 per side |
| [Liang et al., Cautious Optimizers](https://arxiv.org/abs/2411.16085) | Cautious AMSGrad-Adam for vector parameters |
| Ziegler, Biersack & Littmark, *The Stopping and Range of Ions in Matter* (1985) | Screened core with Loup-F quadratic subtraction at the covalent-radius join |
