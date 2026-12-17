# Water information I0/I1 — frozen interventions, 17 Dec 2026

**One odd scalar is not a one-scalar sender.** Compressing just the tapered H difference while retaining its vector costs 0.179 meV/Å on 30 validation frames. Using the same rank for both the H common and difference fields costs 2.520. Sending one scalar and a vector instead of two scalars and a vector over **all** interactions costs 14.277 with the train-fitted orthogonal sender rank or 13.596 with a tied second scalar. These are frozen conservative interventions, not a trained smaller model or a latency measurement. The compactP checkpoint remains clearly better.

## What was measured

Pinned `water_s23n05w_original.loupt` (3.3/4.8 Å, Cm=2, Cv=1, Cq=0, H2=0, 3,934 parameters). CUDA FP64, no further rounding. Exact hashes in `inputs.sha256`. Inputs and mathematics: user-supplied *Loup-Information.md* §1 and *Loup-Information-Kit.zip*. No new neural model. The only fresh file is the supplied, previously reported 16-frame seed-96637 diagnostic (marked `teacher-test` by its producer); **not blind evidence**. No other held-out data used. All optimization uses only `train_aug.xyz`: 540 frames, 240 `close` weighted .03 and 300 ordinary frames at 1. `valid.xyz`: 30 frames on two trajectories, 20 and 10 frames. `frames.csv` identifies every frame and its stratum, O–H extrema and ordering. Each cell has 648 atoms; every triple was verified O,H,H with the same unique `mol_id`, no guessed nearest-two. Zero invalid or out-of-range [.65,1.25] Å arms; train extrema .723–1.101 Å. The close stratum is a **training diagnostic**, not a safety gate.

Per directed edge x=receiver−sender with the native periodic image, let f be the archived 2q,3p field and w = quintic smoothstep in distance from 3.3 to 3.6 Å. Preserve the checkpoint radial cutoff, core, local functions and tail. Subtract P times a selected component of Σwf before the quadratic head, with P=uuᵀ, u=(cos θ,sin θ) the discarded direction. `odd` uses (H₁−H₂)/2 with opposite signs back to the two H; `common` uses (H₁+H₂)/2 equally. `H` applies a single P to both parities, equivalent to individual H projections. `all` includes O receivers. `_r` means all radii, no outer gate. `_q` in `odd_q` additionally drops the odd vector. `_q0` suffix fixes the retained scalar to coordinate 0; `_preserve` optimizes force movement; `_joint` independently optimizes joint error to the teacher. `one_scalar*` are the supplied fixed 82.67° controls, **not** optimized angles.

`send` projects the **source** q at all radii before the archived filters, including scalar→vector mixing. `send_H` or `send_O` changes only that sender species. The same vector always survives. `tie` supplies q′=(q₀,b q₀) with b=.37021726. For a rank-one sender the source could transmit (v·q,p) and reconstruct v(v·q) in the filters, where v is the retained direction. For a tie, q₁'s filter could instead absorb b. This would allow four transmitted floats while keeping the receiver's native own q and the two received scalar accumulators. It would **not** eliminate the second receiver accumulator. Conversely a receiver-only projection does not eliminate the second source scalar under channel-dependent radial filters. The diagnostic actually computes full fields and subtracts corrections; no packing speedup claimed.

`intervention.cuh` applies the transpose of the pair and channel transformations to the field cotangents. The edge reverse includes w′f + wf′, direction derivatives and sender q,p pullbacks, and adds them to the native edge-gradient and latent buffers before the native local reverse and tensile virial calculation. The native ZBL switch remains in that path. `patch.py` generates the private include and two hooks in a pinned source copy, never modifies the base. The optimized projections come from five θ=kπ/5 evaluations. Interpolate each response row in [1,cos 2θ,sin 2θ,cos 4θ,sin 4θ], form the 5×5 weighted Gram G, minimize b(θ)ᵀGb(θ) with a 2048-point bracket and local scalar solve. `preserve` uses F−F_original. `joint` uses teacher mean-component F² + 100(E/N)² + 120 mean-nine S² in eV/Å conventions; no claim to reproduce the neural loss. The oblique tie uses three slopes −1,0,+1, then minimizes its quartic movement loss. Training sensitivity rows reconstruct those exact polynomials; validation and fixture rows are new direct native evaluations.

Training discard angles preserve / joint in degrees: odd 79.9513/80.5311, odd scalar alone 79.8482/80.2623, common 83.0102/87.8588, both H 82.5873/86.7342, all outer 82.4232/85.5035, all senders 84.3689/83.7499. `angles.json` records every axis, objective and sixth evaluation at θ=.317 rad; `gram.npz` stores the matrices. The train-only odd scalar is **.9846596654 q₀ − .1744859405 q₁** (raw tapered difference). Shared NFS supervision `outer.npy` FP64 shape [540,648,5] q₀,q₁,pₓ,pᵧ,p_z; `pair.npy` [540,216,2,5] = [common,odd] in original OHH order. No validation labels in these files.

## Validation and controls

F and movement are component RMS in meV/Å; E meV/atom, S meV/Å³ over nine entries. Trajectory columns show F for eab4 / fd5c. Trained-rank rows below use the preserve objective, except where noted. `results.csv` contains the complete per-split, per-temperature, per-regime and validation-trajectory results, including joint controls and signed changes. The two trajectories are correlated data, not 30 independent replicates.

| intervention | F | E | S | move | trajectory F | train close F |
|---|---:|---:|---:|---:|---|---:|
| original | 33.207 | .400 | .422 | 0 | 31.606 / 36.196 | 56.174 |
| remove common | 168.360 | 1.087 | 3.210 | 165.230 | 167.049 / 170.953 | 175.244 |
| remove odd | 40.151 | 1.612 | .452 | 23.391 | 38.789 / 42.746 | 60.993 |
| odd scalar + vector | 33.385 | .409 | .422 | 4.679 | 31.756 / 36.425 | 56.311 |
| odd scalar alone | 34.204 | .726 | .461 | 9.520 | 32.582 / 37.236 | 56.787 |
| same rank common + odd | 35.726 | .968 | .396 | 13.757 | 34.015 / 38.924 | 60.540 |
| all senders | 47.484 | 1.727 | .534 | 34.274 | 45.241 / 51.678 | 76.424 |
| tied q₁ | 46.803 | .908 | .284 | 33.354 | 44.937 / 50.327 | 74.693 |
| compactP, independent FP64 baseline | 23.733 | .222 | .431 | 25.225 | 22.587 / 25.874 | — |

Removing odd scalar(s) alone gives 39.490, odd vector alone 34.052; dropping just odd q₁ gives 33.879. Common scalar removal gives 168.112 vs vector 36.071. Removing only H-sender contributions to the odd field gives 34.648, O only 37.860. Same rank all **outer** receivers 36.583 versus 50.748 all radii. For all-radius sender compression, H only 37.552 and O only 41.533; dropping q₁ globally 51.818. Joint objective F for odd+vector / scalar alone / same rank both H / sender: 33.385 / 34.203 / 36.105 / 47.522. The joint H projection reduces E to .506 at worse F. Even odd+vector worsens 24/30 frames; scalar alone worsens 30/30. No case for a free weight-only conversion.

## Which forces actually change?

Ordered unweighted complete QR per molecule: 3 translations, rotations about bisector, transverse in-plane axis and normal, symmetric and antisymmetric stretch gradients, remaining internal direction. No inference-time decomposition, no normal-mode claim. For each block `*_rms` and `*_move` are per-independent-component RMS of error and movement. `*_error_frac` = fraction of error SSE; `*_move_frac` = fraction of movement SSE. `*_dMSE` = signed change of projected SSE divided by all 3N components, including `*_cross` = 2(original residual·movement)/(3N). Summing those dMSEs across the seven disjoint blocks gives the total force-MSE change. `stretch` combines the two stretches and must not be added twice.

| valid | symmetric / antisymmetric movement RMS | stretch movement fraction | stretch ΔMSE | stretch cross |
|---|---|---:|---:|---:|
| remove odd | 24.14 / 30.40 | 30.59% | 144.23 | −23.16 |
| odd scalar + vector | 4.94 / 10.27 | 65.97% | 5.22 | −9.22 |
| odd scalar only | 10.35 / 16.01 | 44.55% | 27.25 | −13.13 |
| both H parities | 20.20 / 23.01 | 55.04% | 88.75 | −15.42 |
| all senders | 59.73 / 55.76 | 63.15% | 713.79 | −28.07 |
| compactP vs original | 35.25 / 39.35 | 48.73% | −243.39 | −553.45 |

The original residual is 47.77% stretch, compactP 50.31%. For odd+vector the added stretch error is primarily antisymmetric (+4.82 of +5.22); the transverse rotation also worsens (+3.09). Removing the **whole** odd field is different: translation alone adds 141.23, comparable to both stretches combined. A high baseline stretch share is not an estimate of the ablation effect.

## Reproduction and limits

In `/mnt/homes/zwingel/loupi_oracle17` use the private `base/loupt` and `base/lrsk/lrsk_full_soap.cuh` from `../shell_probe17/base` (LoupMD-fasttiers 4f467a64902abefd2fe9e70c0331d79db944f2e1, `src/train`), supplied kit extracted at `../loupi_kit17`, and existing compactP binary `../shell_probe17/water.valid`. Run `bash run.sh build`, `bash run.sh prepare`, `bash run.sh external` on leto CPU. Only on a reserved GPU host: `RESERVED_GPU=murphy bash run.sh scan` then `RESERVED_GPU=murphy bash run.sh score`. Then `bash run.sh analysis` on leto CPU. The first attempted coraline guard exited 75 at 100%; no workload there. Murphy reserved and released; all six spaced guard reads 0%, 20,010 MiB free. No performance tests. `receipt.sha256` includes workstation-only generated `native.cu`, external kit sources and field arrays. NFS input and receipt hashes verified; local source and result hashes matched.

Supplied fresh16 diagnostic only: 8×300 K + 8×450 K. Fixed 82.67° F for original / remove odd / remove scalar odd / remove vector odd / keep q+p / keep q: 34.079802 / 41.192071 / 40.577139 / 34.820107 / 34.270560 / 34.977822, matching kit. Re-estimated q+p: 34.256 (32.054 / 36.326), q alone 34.963 (32.825 / 36.978). `external.py` independently regenerates all coordinates using the supplied unmodified evaluator for six rows plus common removal. Maximum discrepancy over 7×16: 6.16e−14 eV/Å force, 1.80e−13 eV/atom energy, 1.58e−16 eV/Å³ stress. Across 10 rank scans on train the sixth force check is <9.2e−14 eV/Å. `checks.json`: native central Richardson h=1e−5,h/2 on three displacement directions and all nine strains of positions **and** box, first validation configuration, constant e0 omitted. Seven cases including sender, common, odd, and same-rank H. Maximum absolute error <8.8e−9 eV/Å and <1.2e−8 eV respectively, net force <1.7e−14 eV/Å. This does not certify production mixed-precision parity, reactive assignment, MD stability, phonons or speed.
