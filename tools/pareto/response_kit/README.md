# Loup-Response kit — validation receipt

Independent CPU-only reproduction of the user-provided `Loup-Response-Kit.zip`
(14 members; standalone `Loup-Response.md` SHA-256 verified identical to the
archive member). Full inputs, versions, diagnostics, and limitations are in
[`receipt.json`](receipt.json). No zip, kit code, or dataset is stored here.

- Runs (WSL Node v24.15.0): `node verify.mjs` PASS; `node verify.mjs
  /mnt/d/Margraf/LoupMD-fasttiers` PASS (all three coverage structures + both
  walk inputs verified).
- Independence check: diagnostics (97 numerics) and scenarios (550 numerics)
  match saved `results.json` with max abs diff 0.0; hashes map 11/11.
- Limits: geometry-only diagnostic (not an unopened teacher test; no teacher
  runs duplicated); `bridge_core.cuh` illustrative/uncompiled; budget
  scenarios establish no trained accuracy.
