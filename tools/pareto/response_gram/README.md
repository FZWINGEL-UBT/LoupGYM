# What does the Loup-R water field use?

**The fitted quadratic model uses distinct neighbors outside 3.45 Å.** Removing only their mutual products costs 3.29 meV/Å even after rescaling every remaining column on training frames. This is dependence of one frozen fit, **not** the gain from retraining: the matched linear model trails by only 1.23 meV/Å.

## Matched fits and fixed-span controls

[Native RSP1](../../../src/train/response/) water, 35 epochs, seed 42, H=32, short/long cutoffs 3.45/4.80 Å, local taper 0.75 Å, LR 0.003. Numbers are validation Cartesian force RMSE (meV/Å; 30 × 648 sites). Calibration minimizes force MSE on `train_aug` only: 300 ordinary frames, 240 close at 0.03 relative weight (trainer scales 100 and 3). The last column is an in-sample diagnostic in the same **fixed span**, never used to choose coefficients. No test labels.

| Fit | Intact | Train rescaling | Validation same-set minimum |
|---|---:|---:|---:|
| [Polar](s142.json) | 49.2623 | 49.2631 | 49.2610 |
| [Linear](s242.json) | 44.0316 | 44.0339 | 44.0305 |
| [Quadratic](s342.json) | 42.8060 | 42.8058 | 42.8033 |

Following the user-supplied Loup-ATG kit’s empirical force Gram method (17 Dec 2026), differentiate each **summed** energy contribution independently. Keep the physical core and local energy fixed. Form the weighted Gram of the remaining force columns and `fixed − teacher`; its quadratic at `[coefficients, 1]` is the component MSE, including cross-site cancellation. Solve the column-normalized system on training frames. The receipts give the full Gram, splits, hashes, coefficients, and each deleted column's remaining norm after projection against the others. Correlated observations are allowed; this is not a bound for a different encoder.

For `s342`, deleting the linear, quadratic, Φ or Ψ term separately gives respectively **77.216, 52.068, 285.693, 45.742**; refitting the other three gives **71.330, 49.541, 257.425, 45.337**. Deleting the entire field gives 72.520 → 71.342. The native FP32 checkpoint masks (`loupr17/s342-ablate/ablate.log`) agree with these frozen scores to 0.001. Effects are not additive.

## Two distinct outer leaves or just local capacity?

For each center, let $f_j$ be its learned directed density contribution and $w_j$ the quintic smoothstep $10t^3-15t^4+6t^5$ with $t=\mathrm{clip}((r_j-r_0)/0.25,0,1)$ in Å. Define $u=\sum_j(1-w_j)f_j$, $o_j=w_j f_j$, $v=\sum_j o_j$, $D=\sum_j o_j^2$. Split $ah$ into $au,av$ and $kh^2/2$ into the four terms below. Include derivatives of the switch, density and short readouts $a,k$. Fit eight coefficients including Φ and Ψ; the full rescaled scores are 42.8055 and 42.8056. Each cell below shows **frozen deletion → train refit of all remaining columns**.

| Omit | [3.45→3.70 Å](s342-outer.json) | [3.20→3.45 Å](s342-inner.json) |
|---|---:|---:|
| Linear inner $au$ | 164.068 → 71.007 | 204.188 → 70.661 |
| Linear outer $av$ | 147.921 → 66.376 | 194.786 → 68.921 |
| Inner $ku^2/2$ | 113.726 → 49.535 | 183.690 → 49.546 |
| Mixed $kuv$ | 162.138 → 48.317 | 297.350 → 48.789 |
| Outer diagonal $kD/2$ | 49.786 → 44.717 | 65.426 → 46.282 |
| **Outer distinct $k(v^2-D)/2$** | **77.375 → 46.094** | **130.181 → 47.188** |
| All outer quadratic (mixed + diagonal + distinct) | 106.395 → 49.030 | 176.959 → 49.360 |
| Entire quadratic | 52.068 → 49.539 | 52.068 → 49.543 |

Only the first switch makes every outer leaf strictly long-only. The second keeps the inner part strictly local; the mixed term can include the same leaf in a transition. The distinct term is exactly $k\sum_{j<l}o_j o_l$. Its training force norm after projecting out the other columns retains 26.6% (16.0% for the second switch). Removing it changes the remaining inner/mixed/diagonal coefficients to 0.533/0.318/−0.026 on the primary split. Large raw deletions partly break cancellation of switch derivatives; neither the separate costs nor their sum identify an architectural gain.

## Runaway witness: a different, longer fit

`ls342` is the 110-epoch parent, **not** the 35-epoch fit above. Its original 10 ps, 0.5 fs, 5,184-atom saved-start run failed catastrophically (endpoint +1.04348×10⁹ meV/atom). No ring from that specific launch exists. [One instrumented replay](ls342-trace.json) finished at +0.002145 meV/atom; [another](ls342-trace2.json) triggered at step 16,012 (−0.190579 meV/atom). A clean repeat does not erase the failure. These diagnostic runs are not throughput evidence.

**Same coordinates, different implementations.** On the second replay's 16 captured states, max force difference from independent CPU FP64 was 5.93×10⁻⁵ eV/Å for moving FP32 and 3.49×10⁻¹³ for static GPU FP64. CPU total-energy drift on the stored moving states was −0.190573 meV/atom. The peak-atom directional finite difference at trigger agreed within 2.01×10⁻⁷ scaled error. This supports a potential-energy failure rather than a stale list at sampled steps; it does not identify an unrecorded first fault.

**Negative quadratic energy dominates.** From step 15,949 to 16,012 total potential fell 24.610 eV, summed $q=kh^2/2$ fell 35.025 eV, and kinetic energy rose 23.667 eV. On O5079 alone $(h,k,q)$ changed from (−5.58, −0.652, −10.16 eV) to (−8.50, −0.778, −28.11 eV). At step 16,010, H3764's force was 45.34 eV/Å. Projected on its direction, 37.14 came from the quadratic: 31.16 through the short readout $k$, 5.98 through $h$. The H5080–H5081 contact at 0.606 Å happened after the oxygen was already abnormal.

[Training-only scale reference](ls342-scales.json): 349,920 sites, separate unweighted distributions within ordinary and close strata (the latter have 0.03 relative weight in fitting). Ordinary/close minimum $q$ on O: −0.01975/−0.03344 eV; H: approximately 0/−0.06893. Positive maxima across species: +0.06193/+0.23364 eV. Oxygen $h,k$ minima including close were −1.459, −0.134. The lower-only threshold below is inactive on **all** these sites at the parent checkpoint, not necessarily throughout training. Symmetric saturation alters both tails.

**Earlier states are approximate reconstructions.** Reverse equal-time momenta at the first saved suspect step, advance, reverse again and replay forward. The native worker reported maximum endpoint position deviations of 3.22×10⁻⁶, 3.12×10⁻⁶ and 1.86×10⁻⁵ Å over [64](bonds64.json), [128](bonds128.json) and [256](bonds256.json) steps. Even the 256-step start had O5079 angle 161.0°, $k=-0.316$, $q=-0.187$ eV despite ordinary bond lengths. The 64-step start had 161.8°, $q=-0.517$ eV; its two outward bond-force projections at fixed pair center of mass were +1.30/+1.58 eV/Å (quadratic +1.28/+1.04). By step 32 the second projection was +9.80, including +6.89 quadratic. The opening force holds both lengths and O fixed, increases the angle symmetrically and uses eV/rad. These states show amplification, not the original cause of the angle excursion. See the [64-step independent witness](ls342-rewind.json).

**Static interventions on the damaged frames**, not stability qualifications. For $g_C(t)=t/\sqrt{1+(t/C)^2}$, RQB1 uses $g_{0.20}(q)$, RQL1 is identity above −0.08 eV and $-0.08+g_{0.08}(q+0.08)$ below. CPU differentiates each complete site bound through both $h$ and $k$. Frozen changes only the bound; refit uses separately learned weights. Compare changes within each fit because energy offsets differ.

| Correction | Δpotential, 15949→16012 (eV) frozen / refit | H3764 force along parent at 16010 (eV/Å) frozen / refit |
|---|---:|---:|
| [Symmetric](bound42-trace2.json) | +8.832 / +16.243 | +8.230 / +6.588 |
| [Lower only](lower42-trace2.json) | +9.260 / +19.768 | +8.292 / +0.865 |

Across all four checks CPU vs GPU FP64 max force difference was below 1.31×10⁻¹³ eV/Å, trigger directional error below 7.74×10⁻⁸. The lower refit's linear projection ranged −2.65 to +1.26 eV/Å at sampled parent peak atoms: no comparable spike transferred there. Its raw minimum $q$ at trigger was still −70.17 eV before the bound. Check actual independent trajectories separately in the [native experiment](../../../src/train/response/).

## Is the wrong angular force induced by the solvent?

**No.** At the 256-step reconstruction start, all six student variants open the angle while OFF24 closes it, even in isolation. [Same-coordinate comparison](angles.json) using [native OFF24 labels](../response_physics/RECEIPT.md), not new training data. Hold O5079 and both lengths fixed (0.978, 0.999 Å), rotate H5080 and H5081 symmetrically in their plane, and compare the unmodified fluid to its three-site subset in the same box. Indices are zero-based. At 160.9645°, $Q=-dE/d\theta$ in meV/rad (positive opens):

| Checkpoint | Fluid | Monomer |
|---|---:|---:|
| OFF24 | −1447.81 | −1161.92 |
| `ls342` quadratic | +926.17 | +723.13 |
| `ls242` linear | +334.56 | +473.26 |
| RQB1 frozen / refit | +809.88 / +258.20 | +723.12 / +289.33 |
| RQL1 frozen / refit | +775.96 / +474.00 | +723.13 / +430.96 |

In the parent monomer, core + local contribute +638.19 and quadratic only +10.47. In liquid those terms contribute +529.58 and +189.64. Among sampled angles from 120° upward, `ls342` first opposes OFF24 at 130° in fluid and 135° in isolation. Over 100–178° the nearest moving H to an external O/H is 2.078/1.813 Å or farther: no crossing of the short-range core by those pairs. The solvent remains frozen, not relaxed. Forces were projected on the exact rotation tangents; a separate four-point energy derivative at the start confirmed both OFF24 signs (±1°, ±2°) and each student contribution (±0.0002, ±0.0004 rad; max discrepancy <0.000014 meV/rad).

The [512](bonds512.json) and [768](bonds768.json) step reconstructions start at 171.5° and 137.3°. In the latter, the parent opens at +724 meV/rad but the quadratic contributes only +33. These are reconstructed probes, not a time-resolved record of the original escape. The angular defect and subsequent negative quadratic amplification are distinct; bounding the latter does not fix the former.

## Paired data-only control: replay versus bends

Same lower-only RQL1 trainer, 110 epochs, seeds 42/44. Both fits use the same 540 original frames plus [24 ordinary training parents](../response_physics/receipts/bend.json), three per trajectory. For replay, relabel those parents unchanged. For bent, modify 12 dispersed waters per parent with stratified angles from 115–178° and relabel each full cell. The recovered geometry, its scan and its OFF24 labels are **post hoc diagnostics only**. They never enter either fit. [Training, MD and contact checks](../../../src/train/response/bend/receipt.json).

[Opening torque RMSE](torque.json) is the square root of the mean squared $Q-Q_{\rm OFF24}$ on **13 equally weighted angles**: 100, 104, 120, 130, 135, 145, 150, 155, 160, 165, 170, 175, 178°. Exclude the reconstructed start and its four ±1°, ±2° finite-difference points. Values below are replay → bent in meV/rad. All angles on one configuration are correlated, not independent samples.

| Seed | Fluid RMSE | Monomer RMSE | Fluid $Q$ at start | Monomer $Q$ at start |
|---|---:|---:|---:|---:|
| [42](paired42.json) | 669.65 → 66.19 | 418.82 → 77.54 | −371.40 → −1361.24 | −563.95 → −1256.55 |
| [44](paired44.json) | 1052.33 → 65.29 | 884.31 → 108.93 | −138.84 → −1411.33 | −122.80 → −1354.88 |

**Replay already closes at 160.9645° in both seeds.** Bends improve magnitude, not uniquely the sign: still slightly too weak in liquid (teacher −1447.81) and too strong in isolation (−1161.92). The same energy-derivative checks as above agree within 0.000009 meV/rad per channel. Ordinary validation force RMSE changed 40.372→41.152 and 41.640→41.475 meV/Å. Both seed-42 variants recovered bent angles on the reconstructed start; neither passed all contact or NVE gates. This is a targeted improvement on the scan, not a bulk or production win.

## Verification and replay

Independent C++ FP64 CPU evaluation uses unordered periodic pairs and reverse differentiation of local invariants. Across the three fits, 540+30 frames each, maximum absolute discrepancies against native GPU FP64 were below 4.11e−12 eV (energy without constant offset), 1.70e−11 eV (virial), 1.01e−13 eV/Å (force), 1.04e−13 eV/Å (molecule net). Both partitions independently reconstruct original linear and quadratic energies/virials/forces within 2.23e−13 / 1.26e−12 / 3.38e−15 in those units. Five-point differences on close training frame 300 and validation frame 0, whole-frame direction and nine affine strains: maximum error divided by `max(1, |analytic|)` below 6.59e−8 overall, 8.85e−9 for the six split terms.

Run on `leto` CPU from `/mnt/homes/zwingel/loupr_gram17` with these sources. The sibling experiment has the fitted weights and `response dump` TSVs with `.ew` companions. No new training or GPU required.

```bash
set -eu
export TMPDIR=$PWD/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=10 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
g++ -std=c++17 -O3 -march=native -fopenmp reference.cpp -o reference
p=../loupr17
score() {
  tag=$1; shift
  ../environments/mace_cueq/bin/python3 gram.py "$p/$tag/model.shl" "$p/data" \
    "$p/ref$tag/train_aug.tsv" "$p/ref$tag/valid.tsv" "$@"
}
for t in s142 s242 s342; do score "$t" > "$t.json"; done
score s342 0 > s342-outer.json
score s342 -.25 > s342-inner.json

# Existing NFS captures only. No raw snapshots or teacher data in this folder.
py=../environments/mace_cueq/bin/python3
for t in trace trace2; do
  "$py" witness.py "$p/ls342/model.shl" "$p/$t" > "ls342-$t.json"
done
"$py" scales.py "$p/ls342/model.shl" "$p/data/train_aug.xyz" "$p/trace2/frames.xyz" > ls342-scales.json
"$py" witness.py "$p/ls342/model.shl" "$p/rewind64/forward" > ls342-rewind.json
for d in 64 128 256 512 768; do
  "$py" bonds.py "$p" "rewind$d/forward" 5079 5080 5081 > "bonds$d.json"
done
for t in bound42 lower42; do
  "$py" bounded.py "$p" "$t" trace2 > "$t-trace2.json"
done
"$py" angles.py "$p" ../loupr_physics17 > angles.json
for seed in 42 44; do
  "$py" paired.py ../loupr_physics17 "$p/bend/replay$seed/model.shl" "$p/bend/bent$seed/model.shl" > "paired$seed.json"
done
"$py" torque.py > torque.json
```
