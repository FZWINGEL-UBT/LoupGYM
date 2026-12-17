# Water axis overlap: liquid projection vs dimer torque

**No useful frozen liquid correction.** The optimum signed coefficient of the single 5.5 Å overlap column is −3.124×10⁻⁶ for s23n05w and −2.208×10⁻⁷ for compactP (eV/Å⁴). The nonnegative optimum is zero for both. Splitting short and outer contributions exposes opposite signs, but the gain is only thousandths of a meV/Å. A geometry blind spot does not establish a liquid error reduction. No inference about retraining, MD safety or speed.

## Matched projection

Native double-precision C++ `axis.cpp` follows *Loup-Information.md* §2 and `src/train/arms/probe.cuh`. Each O sums **all** O→H displacements h with covalent weight w (rise .65–.81 Å, fall 1.10–1.32). No molecule labels, nearest-pair choice, normalization or coordination cap. C = WΣw hhᵀ − HHᵀ, W=Σw, H=Σwh. Each undirected O pair contributes k(s) Cᵢ:Cⱼ, s=r², k = [25.81/(9+s)]⁵ times a 1.60–2.18 rise and 4.95–5.50 fall. All switches quintic in s. The independent isotropic control uses tr Cᵢ tr Cⱼ / 3; `traceless` subtracts it from the overlap. `joint` fits both independently. `split` partitions k at 3.30–3.60 Å; `split3` additionally splits the outer window at 4.10–4.55. `short` and `outer` are the individual first split columns. Energies, forces and all nine tensile affine derivatives include radial, arm, and gate terms from both endpoints, with periodic images. Saved native derivatives on NFS `axes.{train,valid,dimer}` as little-endian FP64 [frames,6,10+3N], interleaved axis/iso in the three windows; rows E, nine dE/dstrain, forces.

Closed-form regression **only** on 540 `train_aug.xyz` frames, ordinary weight 1, close .03. No dimer or validation fitting. All comparisons reuse intact native FP64 outputs from the intervention and shell probes. Default fit = force component MSE, with energy offset from train mean residual per atom afterwards (no effect on F/S/torque). `EFS` sensitivity adds 100(E/N)²+120 mean(S²) with train intercept. Also repeated excluding close. `raw` is untouched; `init` applies kernel strength .002 (θ=0) without fitting that coefficient. `positive` minimizes over nonnegative coefficients. `axes.liquid.csv` includes absolute validation F/E/S, pre-offset E, coefficients, pooled and both trajectory deltas. `axes.dimer.csv` scores every frozen fit on four independent 64-angle OFF24 scans supplied by `loupi_physics17` (`kπ/64`, torque about +z of rotating first OHH about its oxygen, E centered separately per scan). Dimer labels do not enter any coefficient.

## Numbers

30-frame validation ΔF (negative improves), meV/Å, force-only fit:

| model | raw F | native | short | outer | split | split3 | outer iso | outer traceless | outer joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s23n05w | 33.20676 | −.00102 | −.00280 | −.00104 | −.00533 | −.00449 | −.00002 | −.00155 | −.00161 |
| compactP | 23.73333 | −.00005 | −.00022 | −.00004 | −.00041 | +.00105 | −.00023 | −.00204 | −.00223 |

Split signed short/outer coefficients −9.81/+22.04 and −1.53/+4.70 (×10⁻⁶ eV/Å⁴). Split ΔF on eab4 / fd5c: −.00461/−.00660 and −.00008/−.00100. With the joint EFS objective compactP split **worsens** F by .00353. CompactP outer joint axis+iso ΔF −.00228/−.00218; pooled E .22156→.22216 meV/atom, S .43116→.43145 meV/Å³. This is a tiny conditional angular signal; not a new accuracy frontier.

Torque RMSE in meV, raw → outer joint → fixed native .002:

| model | roll 4.1 | roll 4.55 | twist 4.1 | twist 4.55 |
|---|---|---|---|---|
| s23n05w | 2.891→2.965→10.022 | 10.779→10.736→7.207 | 3.838→3.749→3.675 | 2.930→2.886→.792 |
| compactP | 1.965→1.918→6.512 | 5.438→5.413→4.107 | 2.934→2.855→4.578 | 1.650→1.611→2.072 |

The fixed .002 scale moves liquid forces by **100.496 meV/Å** (O 48.32, H 118.24) and worsens all 30 frames: 106.119 and 103.370 meV/Å respectively. Although it helps the 4.55 Å s23n05w twist, it is not transferable as a frozen correction.

Reproduce CPU-only on leto in `/mnt/homes/zwingel/loupi_oracle17`: `bash axis.sh build` then `bash axis.sh fit`. Uses the same pinned `base` and train/valid paths as `RECEIPT.md`; `axis.sha256` pins sources, arrays, outputs, frozen baselines and dimers. Transferred local hashes matched. `axes.fd`: 3 displacement directions, 9 affine components, centered Richardson h=2×10⁻⁵ and h/2, first validation structure plus a constructed overcoordinated active-guard dimer. Worst error divided by max(1,|analytic|) ≤5.44×10⁻⁹ Cartesian, ≤2.37×10⁻⁹ strain; net ≤1.67×10⁻¹³ and skew ≤1.37×10⁻¹². The pinned host header emitted GCC's possible-uninitialized `inv` warning; all measured columns and derivatives were finite.
