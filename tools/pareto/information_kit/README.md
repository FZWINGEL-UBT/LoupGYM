# Loup-Information kit — replay receipt

Validated CPU-only reproduction of the user-provided `Loup-Information-Kit.zip`
(design doc: "Which information is worth sending in Loup?", 17 Dec 2026).
Full facts, checksums, versions, and per-file reference-vs-run diffs are in
[`receipt.json`](receipt.json). No kit code, checkpoint, or dataset is stored
in this repo.

- Run location (results, not source): `/mnt/homes/zwingel/loupi_kit17/run-ovRtgC/`
  on leto; extracted kit + inputs under `/mnt/homes/zwingel/loupi_kit17/`.
- Inputs: `water_s23n05w_original.loupt` (s23n05w 4.8 Å), `fresh96637.xyz.gz`
  (fresh-16), `valid_0/20.xyz.gz`, `ramp-init.xyz.gz` — all SHA-256 verified.
- Outcome: replay asserts pass; saved JSONs reproduced to ≤7.1e-9 across
  NumPy/SciPy versions; 82.67° hardcode matches the synthetic-dimer selection.
- Limits: aggregate parity only (not per-coordinate vs the deployed CUDA
  kernel); fresh-16 is a reused correlated development set.
