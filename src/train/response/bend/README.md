# Water angular coverage: data only

The new data substantially improves the **magnitude of the restoring torque** on the damaged geometry and angle sweep. It does **not** show unique recovery of the opening angle, improved ordinary validation force accuracy, or qualification for MD. The matched replay control also closes the angle.

## Controlled comparison

Use the unmodified [RQL1 model](../README.md) with lower-only .08 eV continuation, mode 3, 32 hidden units, 3.45 / 4.8 Å, taper .75. Both arms share the original byte-identical 540-frame prefix. Each appends the same 24 ordinary parent frames (three per training trajectory), labeled with the same native OFF24 medium model on the full periodic cells. Replay uses unmodified geometry. Bent changes the angle of 12 waters in each cell: 288 interventions, 115.39°–177.15°. See [teacher and selection provenance](../../../../tools/pareto/response_physics/receipts/bend.json). No failure trace was used as training data.

Pair by seed (42/44), with matching shuffled dose, 110 × 564 = 62,040 native blocked SOAP updates, 240 close at 3/100 weight and the other 324 at ordinary weight. Training-only normalization is recomputed per split; identical RNG initialization does not imply identical initial predictions. EMA selected by lowest F on the same 30 validation cells. No test split used. No new timing: identical compiled executable to the parent trial.

| Arm | Valid F 42 / 44 | Mean valid E / F / S | Train-close F 42 / 44 |
|---|---|---|---|
| Replay | 40.3720 / 41.6397 | .6113 / 41.0059 / .14034 | 71.9525 / 73.0889 |
| Bent | 41.1523 / 41.4748 | .6021 / 41.3135 / .14859 | 72.1862 / 71.3251 |

Units: meV/atom, meV/Å, meV/Å³. Bent minus replay valid F: +.7802, −.1649. The independent [OFF24 comparison](../../../../tools/pareto/response_gram/torque.json) at 13 angles shows **fluid** torque RMSE 669.65 → 66.19 and 1052.33 → 65.29 meV/rad by seed; **monomer** 418.82 → 77.54 and 884.31 → 108.93. This is diagnostic performance on a known failure geometry, not an independent transfer score.

## Seed 42 native gates

Mixed gradients across 26 blocks: max scaled errors 4.06×10⁻⁸ / 4.61×10⁻⁸ (replay / bent). Force FD ≤5.52×10⁻¹⁰, all nine affine ≤2.70×10⁻⁹. Deployed FP32 vs GPU FP64 validation F RMS .002436 / .002423 meV/Å, signed aligned means −.00005072 / −.00004038. On **training** close neither missed teacher-positive closest-pair, closest-inter or all-core repulsions. Isolated dimer switch misses still occur: replay HH 1.0478–1.1160 Å; bent OO at 2.1691 Å, HH 1.0850–1.1656 Å (sampled points).

10 ps NVE from the same two starts as the parent study. Each entry is endpoint / absolute peak / slope, meV/atom and meV/atom/ps. Both runs keep the endpoint below .05; the Maxwell peak exceeds .05 in both arms. Neither arm clears a .01 Maxwell endpoint limit.

| Arm | Saved | Maxwell 7711 |
|---|---|---|
| Replay | −.00644 / .05005 / −.000803 | +.02475 / .06948 / −.000435 |
| Bent | +.00722 / .04066 / −.000474 | +.02746 / .05898 / +.000075 |

From the identical reconstructed `rewind256/forward/start.xyz` (~161°), 512 steps at .5 fs return O5079 to 101.990° (OH .9611/.9488 Å) for replay and 95.639° (1.0085/.9059 Å) for bent. Both had two H inside 1.28 Å at step 512. These endpoints distinguish the two fits from the prior 540-frame fit, **not** a bent-only rescue. They do not measure trajectory fidelity.

[Receipt](receipt.json), [weights](weights.zip), [public metric logs](metrics.tar.gz), [original hashes](archives.sha256). `python3 check_bend.py` checks the portable archive. Full `logs.tar.gz` includes per-site data and remains private. On a restored snapshot with an empty experiment directory, `bash replay.sh` uses the parent `lower` binary and `lower-log` diagnostic build, the staged `loupr_physics17/bend` files, and the same station guards. Do not overwrite finished jobs. No changes to native implementation or parent receipts.
