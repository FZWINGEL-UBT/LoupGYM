# shell_oracle — extracted sparse-shell reference + CPU oracle checks

Mechanical extraction of the user-supplied reference (17 Dec 2026, Downloads:
`Loup shell interaction _ Reference implementation and checks.md` §1) with
independent executable checks. Pure algebra only — no training, MD, physics,
GPU, or cloud activity. This is an oracle, not a production kernel.

## Files

- `shell_response.cuh` — verbatim §1 C++17 header (attribution banner on top;
  code below it unchanged). Interface: `loup_shell::{V,Sums,accumulate,
  features,seed,Pull,pull,Grad,unweight}`, templated on scalar `S`.
  SHA-256 `1fa757b0f5b2462e84ced4f23a7849da34ebfe6d7a9ffaeefd2a5b04ba7c9def`.
- `test_shell_response.cpp` — independent FD test: each of the 15 features
  one-by-one (nonunit $n$ via $n=x/r_0$, $r_0=1.7$; nonconstant
  $w(s)=1/(1+s)$, $dw/ds$ analytic) vs central FD on $x,p,q$; coupled-feature
  constant-$w$ case; zero neighbors; 40-neighbor row; proper-rotation and
  improper-reflection invariance; swirl expected values ({R²=16/0, D=4,
  ‖J‖²=8}); dilation counterexamples — swirl shell dilated ×1.37 (R², ‖J‖²
  scale ×1.37², D unchanged) and tetrahedral shell ($p_0=\hat n_0$, others 0,
  $w=1$): $L^2=(4B-T^2)/3=1$ at $\lambda=1$ yet derivatives are 4 vs 2, and
  $L$ scales as $\lambda^2$, not $\lambda$. All max-reductions reject
  nonfinite values (no silent `fmax` NaN-swallowing).
- `evidence.json` — compact results receipt (hashes, per-feature maxabs,
  JS probe comparisons).

## Reproduce

```bash
# C++ (CPU; run on leto — no local pytest/GPU):
g++ -std=c++17 -O2 -Wall -Wextra -o test_shell_response test_shell_response.cpp
./test_shell_response   # all RESULT lines PASS, exit 0
```
Staged/run at `/mnt/homes/zwingel/shell_oracle17/src` on leto (g++ 11.4):
`fd_all15_nonunit_nonconst_w` maxabs 2.875e-10 (tol 1e-5), coupled 2.49e-9,
large-row40 3.685e-9, invariance 8.9e-16, swirl/dilation exact — overall PASS.

JS probes (ES2020 snippets from the same doc §§2–3, extracted to scratch only
— intentionally not kept in this repo; leto has no node, so they ran on local
WSL node v24.15.0, pure CPU algebra) reproduce the doc's expected results:
Oh ranks 8/7/7, combined 15; Td ranks 6/5/6, combined 11; swirl rows exact;
synthetic FD discrepancies ~1e-10. Geometry probe on pinned
`LoupMD-fasttiers` files (`ramp-init.xyz.gz`, `valid_0.xyz.gz`, read-only):
oxide pass 192/192, R²-residual 0.266175, J²-residual 0.218217,
FD max 4.21e-10; water pass 216/216, R² 0.530930, J² 0.336781,
FD max 1.31e-8 — all matching the doc's §4 table to ~1e-7.

## Scope limits

Checks validate the algebra of the extracted reference (forward features,
seed/pull/unweight reverse, invariance) in double precision on CPU. They say
nothing about trained accuracy, CUDA performance, conservation under FP32
rounding, or MD stability — those remain open per the source doc.
