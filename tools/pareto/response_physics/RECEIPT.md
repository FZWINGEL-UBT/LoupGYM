# Loup-R: what one O–O bridge cannot transmit

**Native OFF24-medium, 17 Dec 2026.** On one tilted pair of congruent waters, the teacher's transverse force points away from the only axis available to the shifted bridge. The Cartesian force RMSE must be at least **0.301641 meV/Å on that panel**. The unrestricted rank-one test gives only 0.002890. This is a geometric obstruction on constructed six-atom configurations, not a liquid error estimate or a comparison of trained students.

## Geometry and selection

[Panels](panels.py) were fixed before teacher evaluation. All distance scans use 24 equally spaced O–O distances 4.35–4.78 Å, outward OHH caps, fixed internal coordinates, and a 26 Å cubic cell. At short/bridge radii 3.45/4.80 Å, there is no short crossing, exactly one student bridge, and no interacting periodic image. All other interfragment distances in the six tilted scans are ≥4.906 Å. OFF24 sees additional contacts at its own 6 Å cutoff; this is a restriction on the **student**, not the teacher.

- **`asym0` means asymmetric placement, not asymmetric molecules.** Both caps have two equal 0.96 Å bonds and a 104.5° angle. Left/right bisector tilts from outward −z/+z are 7°/10°, azimuths 13°/117°, rolls 28°/61°. Their short environments are congruent. The fixed-axis projection below is **post hoc**, not an independent confirmation panel.
- `asym1`–`asym5` also vary lengths and angles. Do not impose equal polar coefficients or the equal-arm bisector rule there. The predeclared rank tests pool the six tilted panels with equal weights.
- `symmetric` is a separate **coaxial** distance control, relative roll 0.37 radians. Both transverse bisectors vanish; the generic transverse rank-one floor was 6.63×10⁻⁹ meV/Å. `twist*` instead rotate one coaxial plane through 24 angles at each fixed distance. These outward caps are not the earlier same-bisector [Loup-Information scans](../information_physics/receipts/water.json).

## Fixed-axis witness and free alternatives

Let $n$ point along the bridge, $P=I-nn^T$, and $b_L,b_R$ be unit OH bisectors. Reflection in the molecular plane and H exchange force any short, equivariant polar packet to lie on its bisector. On `asym0` the two copies must have **the same coefficient**, $p_i=\alpha b_i$. Rigid translation keeps the short maps fixed. Thus $g=2y(\cdots)+G(p_R-p_L)$ has transverse axis $d=P(b_R-b_L)$ at every distance, even with Loup-R's scalar long field. The independent scalar shift does not change it.

For $M=24$, compute $N=P(F_L-F_R)/\sqrt{6}$ from **fragment sums**. This is an orthonormal relative-translation projection, robust to finite common net error. For any unit transverse $u$ normal to $d$, the Cartesian floor is $\|Nu\|/\sqrt{18M}$. All four equivalent native poses gave 0.30164090–0.30164106 meV/Å. The post-hoc calculation is in [report.py](report.py), with numbers under `congruent_asym0` in [bridge.json](receipts/bridge.json).

| Term at fixed packets | Explicit transverse response on `asym0` |
|---|---|
| Scalar–polar difference with identical scalar gates | Along $d$; same restriction as the shifted slope. |
| Free B2-P longitudinal $(p_L\cdot y)(p_R\cdot y)$ | Along $P[(b_R\cdot n)b_L+(b_L\cdot n)b_R]$. Alone: floor **0.302630** meV/Å. Using a unit bond changes radial scaling, not this axis. |
| Independent scalar–polar and longitudinal profiles | The two lines differ by **0.16650°**. They span the transverse plane but the unit-column condition number is **688.2**. No direction-only floor follows for the combination; this neither fits a radial model nor guarantees numerically stable cancellation. |
| $p_L\cdot p_R$ or $T_L:T_R$ with no explicit bond direction | No independent transverse direction. A tensor overlap in the shifted bridge can modulate the shared slope, not rotate its axis. In contrast it can resolve coaxial plane twist, which polar longitudinal products cannot. Terms such as $y^T T y$ require a new analysis. |

## Rank and twist screens

Direct FP64 SVD uses fixed 12 H coordinates and a 16-coordinate view adding the two O transverse pairs. Only H probes fix both endpoints, so no-$b$ ceilings tighten **only there**. [spectrum.py](spectrum.py) also checks the common slope by appending $PX^2N$ to the lifted 16-coordinate panel (here $P$ projects off constant and linear scan rows, $X$ is the rescaled distance diagonal), and appending $(r/r_{max})N$ to the no-$b$ H panel. Squared operator bounds are 3 for the former and 2/4 before/after lifting for the latter. Maximize overlapping floors within a panel, then RMS across disjoint panels. The post-hoc axis refinement is not in this table.

| Architecture | H centered/lifted | 16 centered/lifted | Internal Cartesian floor | Including freely oriented rank-one net |
|---|---:|---:|---:|---:|
| Single shifted spline | 2/3 | 2/3 | .016582 | .016582 |
| Two with independent shift | 3/5 | 3/5 | .002157 | .003342 |
| Loup-R no field | 2/4 | 3/5 | .014550 | .014550 |
| Loup-R linear | 3/6 | 4/7 | .001896 | .003312 |
| Loup-R quadratic | 4/8 | 5/9 | .000233 | .003272 |

Units meV/Å. Pooled centered H RMS 0.4563, full centered RMS 0.9386, relative transverse net component RMS 1.3028, axial net RMS 34.85. The rank tails are small; the lift did not dominate. Max pose difference in centered Cartesian RMS 0.0001195, in normalized transverse Cartesian RMS 0.00000089. These are native numerical controls, not uncertainty bounds on unrounded OFF24. The smallest internal tails warrant caution.

For the coaxial twist panels the sin(2φ) torque was 1.20616 / .70252 / .27951 meV at 4.35 / 4.55 / 4.78 Å. Projecting on both disjoint normalized rotation directions gives Cartesian floors .26484 / .15425 / .06137 for a twist-blind model. The isolated 8 Å control gave .0000098. The discrepancy between sin(2φ) torque and twice the cosine energy coefficient was under .00045 meV.

## Receipts

[Force curves](receipts/forces.csv), [spectra and pose checks](receipts/bridge.json), [support-batch metadata](receipts/support_teacher.json). Source: user-supplied *Loup-Response.md* §6 and *Loup-Response-Kit.zip*, `response.mjs`; [methodology](../RESPONSE.md). WSL `bash run.sh preflight`, `bridge`, `analyse`; `support` separately consumes the pinned `boxes.npz` staged in `.run`. GPU calls use the WSL queue and the existing [native adapter](../information_physics/teacher.py), no timing. `bridge.npz` and `bridge_teacher.json` under `/mnt/homes/zwingel/loupr_physics17/` suffice for an offline `analyse` replay when staged in `.run`. Native FP64 I/O does not imply FP64 model arithmetic. The independent 1,056 support labels went to the support study; they are not part of this cut.
