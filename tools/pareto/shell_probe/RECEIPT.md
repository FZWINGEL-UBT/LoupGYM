# Frozen shell response — STO and water, 17 Dec 2026

**Conclusion.** The added shell columns recover substantial information when a frozen checkpoint loses its B2 readout. That does **not** make them a substitute for B2. Against intact edge, the STO correction loses to the same number of ordinary one-hop columns, as well as to the raw checkpoint on forces. Water has a small repeatable within-validation signal, mainly in the longer range and the hub contractions. Even there the gain versus raw compactP is only 0.050 meV/Å, not evidence for a new production frontier. This is a linear diagnostic on fixed chemical packets, not a neural retraining, MD, stability, latency, phonon or test-set result.

## Residuals and controls

Reference: user-supplied *A sparse second interaction for Loup-T — Octahedral and tetrahedral response*, §8, and *Loup shell interaction — Reference implementation and checks*. Fast production response implementation was in place before these physics runs. Native FP64 evaluation on leto, then native C++/OpenBLAS on its CPU. No trainable neural component. Loup-T export weights and frozen checkpoint statistics; `calibrate` is scratch initialization before `load_checkpoint`, which overrides statistics. No WS rounding or extra `--q16` step. `stripped` zeros exactly the message columns of W3 (past H) and the message linear skip when present. It retains all other weights including layer 0 in edge, biases, local skips, pair/core terms. It is neither retrained nor guaranteed strictly one-hop. No claim that these physical packets reproduce the jointly learned shell encoder.

Raw validation F/E/S (component meV/Å, meV/atom, meV/Å³):

| data | archive training log | native export | stripped |
|---|---|---|---|
| STO | 8.141178 / .029903 / .104160 | 8.142501 / .049019 / .101022 | 81.71073 / 31.85628 / 6.89958 |
| water | 23.740681 / .222350 / .421661 | 23.733332 / .221558 / .431165 | 97.91899 / 35.65307 / .38908 |

Independent archive records are `pareto_dec17/relay/lift/edge/fit.log` and `pareto_dec17/water/compactP/run.log` (RESULT; both runs also log `--q16` final rounding). Native residual recomputation from XYZ labels plus the exported E/F/V agrees with the exporter and falls within .01 meV/Å of the archived forces. Not bitwise-equivalent evaluations: in particular, STO E differs by .0191 meV/atom. All comparisons below use the same frozen export, not the training log.

STO 366×320 train, water 540×648 train_aug (240 `close` at weight .03, repeated with weight 1 or 0); no validation rows used in fitting. Separate 30-frame `valid.xyz` per system. No held-out teacher-test access. Per-frame training objective in eV, Å: mean(F²) + (10 E/N)² + 100 mean(S²), all nine tensile stress entries. No E/F/S targets from fitted models other than subtracting the specified frozen checkpoint. Constant energy-per-atom offset absorbs the very large stripped bias. All feature scales and the nuisance projection use training data alone. Unit joint-norm columns; truncate eigendirections of training Gram ≤1e−9 of largest eigenvalue. With nuisance block B, extra columns X and residual y, solve on Z = X − B(B⁺X) with ridge 3e−4, β = B⁺y − (B⁺X)γ. Apply the same coefficients to the full validation energy/force/stress design. No hyperparameter search. `independent` = mean squared norm remaining after projection of normalized extra columns. Small gains are descriptive given the many related variants and only 2/4 validation groups.

## Results

Main comparison: condition on one constant and 20 ordinary local columns/species (`control=1`); same corrected baseline for all variants in a system. Raw and condition-only differ. F/E/S, intact checkpoints:

| case | STO | water |
|---|---:|---:|
| condition only | 8.15790 / .02606 / .08996 | 23.75770 / .21799 / .09429 |
| 15×5 joint, first bank | 8.15842 / .02567 / .08065 | 23.73456 / .21644 / .09349 |
| 19×5 enriched, first bank | 8.15352 / .02561 / .07909 | 23.73334 / .21456 / .09331 |
| 19×5 enriched, second bank | 8.15753 / .02576 / .08867 | 23.70427 / .22159 / .09092 |
| 190 enriched both | 8.15347 / .02596 / .07651 | 23.68339 / .21881 / .08998 |
| 190 extra local | 8.15156 / .02561 / .08352 | 23.75039 / .22209 / .09064 |

Both-bank enriched ΔF vs equal-count local: STO +.00191 [−.00084,+.00483], water −.06700 [−.07428,−.05469]. Weighting water close frames 0 / .03 / 1 gives 23.68340 / 23.68339 / 23.69733. With a stronger 100-column local nuisance (`control=2`), both-bank enriched F 8.1520 and 23.6775, respectively. With **only** an intercept (`control=0`) water both-bank F 23.7508 is worse than raw 23.7333: the small gain depends on joint local readjustment. Most of the water S change versus raw is from local conditioning itself. Extra columns are matched in number, not rank, compute cost or receptive field.

* Adding the two hub dot products on top of joint+linear T,U: ΔF STO −.00238 (first), −.00159 (moment); water +.00171 (3.5), −.01361 (4.8). Longer-range incidence is more interesting than short-range incidence in this probe.
* `add_cross` minus `no_cross` isolates T²−B, R²−Dn+B, J²−Dn in the presence of PL, D/B/Dn, all scalar terms and incidence. ΔF STO +.00106 [−.00044,+.00333] (first), +.00070 [−.00027,+.00129] (moment); water −.00343 [−.00454,−.00151] (3.5), −.00460 [−.00739,+.00023] (4.8). No large unrepresented transverse signal. Stripped: −.11450 / +.00478 STO, −.73959 / −.64466 water.
* Stripped, same control → enriched first / second / both: STO 64.5650 → 50.8835 / 57.8933 / 50.2900, water 79.6630 → 75.6200 / 73.3168 / 71.7518. Both-bank advantage over equal-count extra local −12.2668 and −1.4591 respectively. At 3.5 alone, stripped water **loses** to the 95-column control by 1.7136. This is conditional information in a damaged model, not an estimate of an independently fitted local architecture.
* Signed force projections (pred−ref)·unit(ref), meV/Å per atom, control → both: STO Sr −.307→−.053, Ti −.426→−.155, O −.155→−.129. Ti component RMSE nevertheless increases 10.7833→10.7850. Water O −1.086→−1.028, H −.861→−.808, component RMSE 28.970→28.860 and 20.664→20.613.

### Per-trajectory contrasts

Each triple is enriched minus the **condition-only** baseline in F/E/S RMSE. Group order = first appearance of `trajectory_id`: STO ed07/80d6/2a12/3028 (10/5/10/5 frames), water eab4/fd5c (20/10). Negative improves.

| bank | group 0 | group 1 | group 2 | group 3 |
|---|---|---|---|---|
| STO 2.6 | −.0025/−.0042/−.0085 | −.0019/−.0010/−.0250 | +.0024/−.0008/−.0063 | −.0170/+.0038/−.0062 |
| STO moment | −.0014/−.0009/−.0007 | −.0064/+.0003/−.0039 | −.0064/−.0002/−.0007 | +.0131/−.0001/−.0003 |
| STO both | −.0042/−.0045/−.0117 | −.0102/−.0003/−.0285 | −.0038/−.0011/−.0081 | −.0003/+.0050/−.0078 |
| water 3.5 | −.0297/−.0049/−.0013 | −.0151/−.0012/−.0001 | | |
| water 4.8 | −.0564/−.0008/−.0041 | −.0486/+.0104/−.0015 | | |
| water both | −.0831/−.0042/−.0055 | −.0593/+.0084/−.0014 | | |

Both ranges improve water F and S on both trajectories, but group 1 E worsens with the longer range. STO both improves F and S in every group versus the conditioned baseline, not versus raw or matched local. STO E worsens on group 3. Intervals are empirical 2.5/97.5% paired whole-trajectory resampling percentiles, enumerating all G^G ordered resamples and pooling frame errors with their original multiplicity. For two groups these bounds reduce to the individual group deltas, not persuasive confidence limits.

## Columns, signs and row conventions

`features.hpp` uses squared-distance C² inner contact guards, and outer falloff over the last .30 Å at STO 2.6, .55 Å at water 3.5/4.8. For sender O, x points toward Ti (STO) or H (water), p = Σw x/r₀, q = Σw(s/r₀²−1), s=|x|², r₀=1.95/.96. Ti's hub p uses its O cage; water's hub O uses its OH packet. Shell edge x points from hub to O, n=x/(1.95 or 2.8), sender v=w p and u=w q. STO second bank uses a signed radial moment w←w(s/1.95²−1), **not** a different cutoff. Five gates: 1, hub q, hub |p|², hub second radial moment, local 3.5 Å density moment. Every derivative includes both hops, gates, radial weights, guards and periodic image. With g=∂E/∂x, scatter +g to hub, −g to sender; affine derivative g⊗x divided by volume. Stress uses all nine entries, no pressure sign flip. Local control uses five species-weighted radial Chebyshev sums, squares and ten Gram entries of four vector sums. Degrees 0–4 for condition; 5–9 then 10–14 for extra gated controls, latter bank also includes 4.8 Å OO in water.

`sto.csv` and `water.csv` contain one validation result per frozen target, close weight, conditioning block, shell bank and variant. `control=0` offset only, `1` as above, `2` adds all 100 gated degree 5–9 local columns to nuisance. `count` is number of extras, except baseline counts nuisance itself; `rank` numerical rank of corresponding Gram. `groupN,gEN,gSN` absolute trajectory F/E/S. `FN,projectionN` species order Sr/Ti/O or O/H. `dF,lo,hi` vs same nuisance baseline; `vs_local` vs equal-count local extra (blank if unavailable); `vs_prior` vs previous nested variant as specified by `trial` in `probe.cpp`. `joint` all 15 oracle terms, `polar` first eight; `incident` = p_h·P,p_h·L,T,U; `enriched` = joint + incident. `diagonal` = D,B,Dn, Dn=Σ|n|²|v|². `no_cross` keeps Dn but removes T²,R²,J² from enriched; `add_cross` restores only their off-diagonals. `cross` those three off-diagonals alone. `constant` removes nonconstant hub gates. See exact lists in `probe.cpp`. No validation-dependent basis fitting.

## Reproduction and checks

Use `/mnt/homes/zwingel/shell_probe17` on leto, with home-only temporary/cache paths set by `run.sh`. Inputs `base/loupt` and `base/lrsk/lrsk_full_soap.cuh` copied unchanged from `atlas17/base`, from LoupMD-fasttiers `4f467a64902abefd2fe9e70c0331d79db944f2e1` `src/train/`. Copy sibling `shell_oracle/shell_response.cuh` unchanged beside these sources. Dataset, frozen checkpoint and output hashes in `targets.sha256`, native source and probe hashes in `native.sha256` and `regression.sha256`. Rerun from the directory above with `set -eo pipefail`, `bash run.sh buildref`, then **only after GPU reservation** `bash run.sh dump | tee reference.log` (guarded); CPU-only from saved dumps: `bash run.sh build` then `bash run.sh probe | tee probe.log`. The CSV files are overwritten; archived hashes identify the measured run, not guaranteed cross-host bitwise determinism. The reference dump per split is full then stripped, each block contiguous FP64 E[frames], F[frames×3N], affine V[frames×9]. No private training data or dumps bundled here.

Guard on leto 4/2/2% util and ≥19,982 MiB free, no running compute apps. GPU released immediately after export. Training and validation target files checked with `sha256sum -c`; source, log and CSV transfers checked independently. `probe.log` covers 461 STO and 441 water columns on one ordinary and one deliberately compressed guard-active configuration each. Two deterministic Cartesian directions, nine independent strain entries (including cell), fourth-order central differences h=8e−6 and h/2. Max |FD−analytic|/max(1,|analytic|) ≤3.00e−7 Cartesian and ≤4.96e−7 strain; max net feature force ≤3.44e−11 and antisymmetric affine component ≤1.53e−10. These are derivative checks of the probe, not accuracy or stability tests on close contacts.
