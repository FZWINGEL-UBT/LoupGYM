# Loup-R: what a scalar water field bought

**Experimental, not qualified for MD.** At short reach the quadratic field improved validation force RMSE by 1.25 meV/Å over a refitted linear field. Extending the density beyond the short encoder mattered more (~5.9 meV/Å). Wider encoders reduced both the error and the consistency of the quadratic gain. A 110-epoch model suffered catastrophic energy drift. Bounding its quadratic energy prevented that collapse on a reconstructed trajectory, **not** the unphysical angular deformation. No test score, speed win over Loup-T, or general stability claim.

## Model and matched fits

The starting points are the user-supplied *Loup-Response* (17 Dec 2026), §§4–5, and the collective variant in `LoupEcosystem/playbooks/response-screening.md` §3. [Production generator](production.py), [central sweep](bridge.cuh), [schedule](schedule.cuh), [trainer](train.py). This uses Relay's stronger short encoder rather than the memo's minimal one. For each water site, eight scalar moments, six polar vectors, four symmetric traceless tensors and a learned scalar/vector contraction give 64 local invariant inputs. A species-specific 32-unit SiLU layer yields local energy and the linear and quadratic coefficients. The local polar source is mapped to `p=.15 v/sqrt(1+v·v)`. No incoming field enters it. Retain the same training-calibrated rational short core in every fit.

With `y=(xj+image−xi)/R`, `s=y·y`, accumulate `h_i=Σ f_ij(s)` alongside the local moments. Four **directed** density splines have 16 free controls each and three implicit zeros for a C² cutoff. Add `a_i h_i + k_i h_i²/2`; publish `(λ_i,p_i)` in one FP32 packet with `λ_i=a_i+k_i h_i`. Sum over unordered bridges

`(1−s)₊³ [Φ(t)+(p_i·p_j) Ψ(t)]`, `t=s+y·(p_j−p_i)`.

The two independent cubic profiles per unordered species pair share 29 intervals on [−.51,1.51], not clipped inputs. Each directed owner takes half the energy and affine derivative, full force and packet cotangent. Its explicit dimensionless gradient includes `2y(λ_i f′_ij+λ_j f′_ji)`. Short reverse receives `h_i` and `h_i²/2` site seeds, plus the complete packet pullback. Directional jets differentiate these adjoints, including the derivative of λ, for force and all nine strain components. The free B2-P control uses independent profiles for `q_i q_j`, `(q_i p_j−q_j p_i)·y`, `p_i·p_j` and `(p_i·y)(p_j·y)`; it is not the historical TC binary.

**Water:** 540 `train_aug` frames (200 target, 100 hot, 240 close at 3/100 weight); EMA selected by lowest Cartesian F RMSE on 30 validation frames. No test labels used. Offsets and feature norms use training frames only. Blocked SOAP and cautious Adam, one frame per step, LR .003, loss weights 4:1:30 on per-atom E, component F and stress. Matched cold starts, shuffled epochs, seeds 42/44; linear and quadratic start with identical predictions (`k=0`). All figures below are mean validation F RMSE in meV/Å; per-seed E, F, S, close metrics, learning curves and SHA-256s are in [receipt.json](receipt.json).

| Mode | 3.45 / 4.8 Å, 35 | 110 | 5.15 / 5.5 Å, 35 | 110 |
|---|---:|---:|---:|---:|
| 0 short-only | 57.018 | — | 43.095 | — |
| 1 shifted polar, no field | 50.026 | — | 41.902 | — |
| 2 linear field | 45.033 | 42.741 | 39.229 | 35.933 |
| 3 quadratic field | 43.956 | 41.487 | 39.058 | **35.626** |
| 4 independent `b` + polar (memo) | 49.818 | — | 40.339 | — |
| 5 free B2-P | 47.840 | 42.846 | 39.637 | 36.035 |

At 110 epochs the primary quadratic-minus-linear differences were −1.258/−1.250; wide +.261/−.875. `RIN1` changes **only** the density domain to 3.45 Å with 4.8 Å bridge unchanged. The same 16 controls and initial values now span a different physical resolution and initial band center. Its 35/110 means were 49.541/47.398. At 110, restricting reach costs +5.896/+5.927 across paired seeds. Contrast frozen reliance: `s342` (35 epochs, quadratic, seed 42) 42.806 → 52.068 deleting only k, 72.519 deleting the whole field. [Independent CPU Gram and long-only leaf tests](../../../tools/pareto/response_gram/README.md) separate reliance from refits.

## Failure, intervention and limits

`ls342` is the primary 110-epoch quadratic, seed 42. It failed 10 ps on the first saved start. A **separate** replay (`trace2`) captured a precursor. CSR fill order and trajectories are not deterministic: clean replays also occurred. The device ring records pre-Verlet states and actual moving forces. Relative to the earliest damaged frame (15949), by step 16012 the total energy of the potential fell 24.61 eV, with the quadratic part falling 35.02 eV. At step 16010 it supplied 37.14 of 45.34 eV/Å along the worst force. Independent CPU FP64 matched moving forces to 5.93×10⁻⁵ eV/Å maximum and rebuilt GPU FP64 to 3.49×10⁻¹³. This is evidence for a PES failure, not a missing neighbor at that event. It does not uniquely identify the cause of the original unsaved runaway.

Two new, mutually incompatible checkpoint formats append the cap (float64) after magic. For `q=k h²/2`, use `b(q)` instead of q, with `b′` multiplying **both** the k seed and `λ=a+b′kh`. Jets include `b″`. No force clipping or hard chemistry. Nonlinear dependence on summed h expands the energy support from two leaves to a whole scalar star; at fixed local state the off-diagonal radial Hessian still factors as `(b″k²h²+b′k) f′_j f′_l`.

* `RQB1` symmetric: `q / hypot(1,q/.20)` in eV. It changes the training tail.
* `RQL1` lower only: identity above −.08 eV; otherwise `−.08+(q+.08)/hypot(1,(q+.08)/.08)`. The unmodified fitted model's lowest training q was −.068931 eV. Frozen conversion preserved train/valid F to .000001 meV/Å at printed precision. Refitting is a different experiment: optimization can visit the modified range.

| Primary 110 | Seed 42 | Seed 44 | 42 E (meV/atom) | 42 stress (meV/Å³) |
|---|---:|---:|---:|---:|
| Linear | 42.424 | 43.058 | .638 | .171 |
| Quadratic | 41.166 | 41.808 | .613 | .152 |
| Symmetric refit | 40.577 | 41.864 | .606 | .147 |
| Lower-only refit | 40.475 | 41.836 | .625 | .160 |

The small fit gain does not replicate in seed 44. On identical damaged `trace2` geometries the two refits change the 15949→16012 energy difference to **+16.24/+19.77 eV**. These are not teacher errors. `rewind256` reverses momenta for 256 steps from frame 15949, then checks the forward return (maximum position mismatch 1.86×10⁻⁵ Å). This is an approximate reconstruction, not an earlier saved state. Its O5079 already has a 161° H–O–H angle. The parent replay loses both bonds and exceeds .1 meV/atom drift at replay step 319. From the identical start the frozen/refitted lower-only variants retain both bonds at 512 steps and have 10 ps absolute peaks .0240/.0261 meV/atom; symmetric .0246/.0234. **Angles are still 166–172° at step 512.** The angular opening predates the large quadratic instability. Energy conservation does not validate chemistry.

## Numerical gates

FP64 mixed-loss directional derivative maximum scaled error ≤1.2×10⁻⁷ across checked blocks and modes. All nine affine entries and both species tested, plus reflection/rotation, image/permutation, 45 knot/cutoff probes on quadratic variants and moving-vs-rebuilt lists through 16 rebuilds. Validation `ls342` deployed FP32 minus GPU FP64 F RMS .002404, signed mean −.0000334 meV/Å (`error × sign(reference)`), separately from teacher errors. Independent CPU vs GPU FP64 on the 35-epoch polar, linear and quadratic fits across 540+30 frames: max force difference <1.01×10⁻¹³ eV/Å. Graph-on memcheck and graph-off racecheck on `s342`, `bound42`, `lower42` reported zero errors/hazards. No tensor-core arithmetic on this force path.

**Close signs:** signed relative force projected along the closest pair, independently the closest intermolecular pair and every pair in its own core. Zero missed teacher-positive closest or closest-inter repulsions across 240 training-close frames for the four primary 110 epoch seed-42 variants. Across *all* core pairs, misses linear/quadratic/symmetric/lower = 1/1/0/1. This is in-sample, not a held-out pass. Isolated dimer switch regions also fail: quadratic OH .73305–.74520 and HH 1.2214–1.2338 Å; symmetric OO 2.0274–2.1364 and OH .69255–.77355; lower OO 1.9838–2.0492, OH .74925–.76140 and HH 1.0664–1.0726 Å. Intervals describe sampled points only.

10 ps NVE, 5,184 atoms, FP64 Verlet with production FP32 force, .5 fs, sampled every step including initial. Entries are **endpoint / absolute peak / least-squares slope** in meV/atom and meV/atom/ps. Same validation geometry, saved momenta or seeded Maxwell (7711, before repeating). These are not independent configurations.

| Model, seed 42 | Saved | Maxwell |
|---|---|---|
| Quadratic 35 | +.00197 / .04760 / −.000253 | +.02252 / .05832 / +.000338 |
| Linear 110 | −.00330 / .04856 / −.000526 | +.02637 / .05933 / +.000071 |
| Quadratic 110 | **failed**, endpoint +1.043×10⁹ | +.02022 / .05911 / −.000112 |
| Symmetric 110 | +.00408 / .04453 / −.000690 | +.01798 / .06284 / −.000122 |
| Lower-only 110 | +.00368 / .04428 / −.000696 | +.02287 / .06394 / +.000263 |

Every Maxwell start exceeds .05 on the peak and .01 on the endpoint. Neither bounded variant clears every gate. The test set remains sealed.

## Moving cost

RTX 4000 Ada, SM89, no GPU co-tenant in the three guard readings. Same process ABBA then BAAB, new engine and graph per leg, fresh cache directory per invocation. Fixed 331,776-atom start, .5 fs, .25 Å skin, 64 warmups then 512 measured steps (320 for bounded rows), including list rebuilds, integration, energy, force and full virial. Units are ns/atom-step, mean ± sample standard deviation over four legs per side. The two bounded binaries use **different seeds of the same model** for their two sides; these are absolute costs, **not** a paired speed comparison between continuations.

| Pair (A → B) | Host | A | B | Shortest leg |
|---|---|---:|---:|---:|
| `s342` union → partitioned reverse | murphy | 48.459 ± .513 | 42.392 ± .438 | 7.126 s |
| Free B2-P → quadratic 35, primary | murphy | 40.194 ± .178 | 43.082 ± .145 | 6.783 s |
| Symmetric refit 42 → 44 | murphy | 41.927 ± .342 | 41.948 ± .322 | 4.402 s |
| Lower-only refit 42 → 44 | murphy | 42.520 ± .218 | 42.710 ± .189 | 4.484 s |

The original short reverse wrote zero records and collected reverse slots across the **entire union**. [Partitioned fill](partition.py) allocates each pair from the front or back of both CSR rows at rebuild, preserving the short cutoff plus skin in a live prefix. Initial reverse slots fell from 17,710,080 to 6,806,528; time ratios .8746/.8750 across the two orders. The allocation, geometry gather and reciprocal sweep still span the union. FP32 collective central kernel: 56 registers, zero stack/local, two constant 128-bit packet loads in SASS; geometry kernel 96 registers. No claim follows from instruction counts alone. An already-launched 110-epoch timing involving the unstable `ls342` is retained in the receipt but excluded from the table.

## Reproduction and evidence

`/mnt/homes/zwingel/loupr17` contains the exact job directories, generated source trees, binary hashes, `raw-logs.tar.gz`, `source.tar.gz` and `witness.tar.gz`. The portable [weights](weights.zip) and [receipt](receipt.json) were checked by `verify.py` (44 fits, 66 additional jobs); [hashes](archives.sha256). The receipt includes split geometry digests and trajectory IDs, per-fit initialization, dose, selected epoch, command, GPU guard, resource/precision results, contact projections, timing legs and event traces. In `s342` the first digit denotes the mode; `s`/`w` denote radii, `l` denotes 110 epochs and the last two digits are the seed. `is`/`ils` restrict density reach.

For a portable check see the [campaign guide](../../../tools/pareto/RESPONSE.md). The [public logs](metrics.tar.gz) contain aggregate scores, fit histories, timings and verification logs; `archives.sha256` also identifies private source, trajectory and raw-log archives that are **not** distributed. [Matched angular relabeling](bend/README.md) is a separate data-only trial.

From a **fresh subdirectory** of `loupr17` with the scripts, headers and both `*_scale` files, use the same parent snapshots identified in [`replay.sh`](replay.sh) and the receipt. The generator verifies the pinned Relay sources. Run only on a coordinated station through the guards; do not overwrite existing job names.

```bash
bash replay.sh build
for seed in 42 44; do bash replay.sh fit "$seed"; done
bash replay.sh inner
bash replay.sh reference
bash replay.sh check s342
bash replay.sh sanitize s342
bash replay.sh dispatch s342
bash replay.sh compare s542 s342
for v in bound lower; do
    bash stable.sh "$v" build
    for seed in 42 44; do bash stable.sh "$v" fit "$seed"; done
    SHELL_BIN="$PWD/$v" bash run.sh pair "throughput-$v" "${v}44" "${v}42" 384
done
```

For identical event coordinates, extract `witness.tar.gz` into the fresh directory. Run `bash stable.sh bound gate` and `bash stable.sh lower gate` with `trace2` present. `history.sh` builds isolated instrumented binaries (`event`, `early`, `bound`, `lower` via `bash history.sh NAME build`); `bash history.sh NAME rescue` uses the recovered 256-step start. `bash history.sh event trace NEW_TAG` samples a fresh trajectory; a new run is **not** expected to reproduce an identical trigger. The snapshots use the moving force as `REF_forces` for comparison only; molecule IDs and stress header are not labels. Actual virials are in `steps.tsv`. A diagnostic frame or an intervention on the failure trace is never a fit sample.
