# Loup-Information — research receipt · 17 Dec 2026

**No promotion.** A compact field reproduces a specific response in frozen water, but that does not make it the bottleneck in a new fit. Optimized I6 saves time at an accuracy cost against its matched control. Force numbers are component RMSE in meV/Å; times are ns/atom-step. The splits below are existing benchmarks, not fresh blind tests.

## Water: what transferred?

- **Replay vs native.** The [CPU kit replay](../information_kit/receipt.json) reproduced the supplied aggregates (88.42% pooled one-scalar ρ on 16 reused diagnostic frames, fixed 82.67° removal). The separate [native FP64 intervention](RECEIPT.md) matched external forces to <6.16×10⁻¹⁴ eV/Å ([checks](checks.json)). On 30 validation frames, frozen s23n05w scored 33.207; deleting the tapered H common or odd response gave 168.360 or 40.151. Keeping the exact train-selected odd scalar and vector gave 33.385, **not** a model-wide rank reduction.
- **Substitution, not projection.** [Replacing that scalar](COUPLED.md) while keeping full common and the odd vector gave 34.277 (O only), 34.073 (+ narrow H), **33.464** (+ wide H). The wide field had validation cosine 0.9908, directional derivative cosine 0.9866 and cost +0.078 vs the exact oracle. Without the odd vector it scored 34.285 vs 34.204 exact. [Validation breakdown](coupled.csv) includes stress and force movement; this diagnostic still computes the archive fields.
- **Retraining.** [ARM1](../../../src/train/arms/receipt.json) ran 12 modes × seeds 42/44, validation only. Mode 40 (wide substitution) averaged 38.266 vs 38.297 for learned mode 38, but paired changes were −0.398 and +0.337. The new head barely used the odd contrast: on seed 42, mode 40 went from 37.358 to 37.357 without it, **49.751** without common. Paired Ada mode 30→38 cost 51.25→60.17; mode 40 measured 80.34 separately, not paired. It missed two O–O repulsions on training contacts; four O–O and 15 H–H switch samples were nonpositive in the dimer audit.

## Optimized I6: all sites, not just H-odd

[I6 scores, protocols and hashes](../../../src/train/information/receipt.json). Fit1 keeps one scalar and a dipole; fit2 is the matched two-scalar control. Both were locked on validation before scoring 60 teacher-test and 48 close frames (all below 1 Å). The archived base differs in training and radial design.

| Model | WS valid F | WS test F | WS close F | Test signed | Test S | NVE peak / end |
|---|---:|---:|---:|---:|---:|---:|
| s23n05w base | 33.711 | 33.739 | 80.639 | −0.360 | 0.3993 | 0.8421 / +0.7985 |
| fit1 · PACK16 | 32.824 | 33.164 | 77.612 | +1.249 | 0.1106 | 0.0301 / +0.0173 |
| fit2 · PACK20 | 31.606 | 31.707 | 74.418 | +1.296 | 0.1077 | 0.0447 / +0.0339 |

Signed = mean[(F_WS − F_FP64) × sign(F_FP64)] per component, not teacher bias. Stress RMSE S is native FP64 only (meV/Å³); WS exports no stress. NVE ΔE (meV/atom): one 10 ps, 5,184-atom trajectory per model from the same first validation frame, 300 K, seed 20261204, 0.5 fs, 100-step warmup. Peak is sampled absolute excursion every 100 steps, not a stepwise maximum.

**Ada whole-step graph MD** (331,776 atoms, 0.5 fs, 100 warmup, 832 steps/leg, ≥4.1 s): separate fresh-cache mirrored ABBA/BAAB comparisons on Murphy. Base→fit1 15.2878→14.9684 (−2.09%); matched fit2→fit1 16.0562→15.0577 (−6.22%). Only the latter isolates compression: **+1.457 test F**. A separate post-lock PACK20 control with species biases but constant scalar senders worsened validation F from 32.219 to 35.971. Neither the sampled NVE nor these timings establish deployment readiness.

## Physical probes

- **Water.** The [4.55 Å twist scan](../information_physics/receipts/water.json) shows a real torque deficit: sin(2φ) amplitudes 4.852 (OFF24), 0.708 (s23n05w), 2.519 (compactP) meV/rad. Yet the [liquid-fitted axis overlap](AXIS.md) with separate short/outer windows changed validation F by just −0.00533 and −0.00041 respectively (force objective, 0.03 close weight).
- **STO.** In the [conditioned STO fits](../information_physics/receipts/sto.json), the local H4 term changed wide-control F 8.1550→8.1547 (group interval crosses zero) and had essentially zero direct ideal M−R stiffness. A linear inter-O bridge can split ideal M/R but carries prestress. Its stress-free quadratic counterpart improved the grouped M/R projection, not total F conclusively, and did not split ideal M/R. No phonon claim.
