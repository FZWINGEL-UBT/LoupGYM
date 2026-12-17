# Loup-R · what the collective field restores

**No graph rejection at the scale of water-student errors.** On this train-only product distribution the quadratic field closes every missing 4.8 Å centered wedge by support. The measured contribution from those absent interactions is tiny. This does **not** show that one radial scalar can represent them, that a retrained fit will improve, or that ordinary liquid MD errors have this floor.

## OFF24 result

Square roots of positive estimates of omitted pure pair force MSE (meV/Å per Cartesian component). The force index `i` and unordered inputs `j<k` are distinct. “Wedge” restricts the two parent distances from `i` to <4.8 Å for **every** model. “All” includes that subset; never add them. There are 5,411,007 wedges and 1,083,357,504 distinct `(i,{j,k})` over the eight parents. No denominator change between models.

| local / outer (Å) | sign amplitude (Å) | absent bridge wedges | wedge RMS | all bridge RMS | all bridge + star RMS |
|---|---:|---:|---:|---:|---:|
| 3.10 / 4.80 | .01 | 353,697 | .001169 | .01296 | .01232 |
| 3.45 / 4.80 | .01 | 54,929 | .000275 | .00870 | .00822 |
| 5.15 / 5.50 | .01 | 0 | 0 | .00146 | .00146 |
| 3.10 / 4.80 | .04 | 256,224 | .017222 | .18878 | .17822 |
| **3.45 / 4.80** | **.04** | **34,135** | **.002379** | **.10106** | **.10014** |
| 5.15 / 5.50 | .04 | 0 | 0 | .00191 | .00191 |

Main .04 Å, all triples: bridge MSE .010213, collective .010028. On exactly the newly supported subset the paired estimate is **+.000185 (meV/Å)²**, one-sided 95% lower limit **−.00000625**. The invalid same-background sum is .000491. Of 866 newly supported sampled outputs, 76 had negative products. Retain them. For wide .04 just one newly supported output was sampled (−1.96e−10 weighted MSE); this comparison is unresolved, not evidence for a regression. The main wedge-only estimate uses 38 missing outputs in 17/64 draws. Limits are descriptive Student-t estimates over four replica clusters pairing 300/450 K (df=3), not formal certificates. [Signed results](receipt.json) include leave-one-replica-out and per-temperature means; [draws](draws.csv) retain per-draw signed sums.

## What was counted

For each center `c` include itself and every possible atom in the local ball `L` and outer ball `R`. We conservatively pad both radii by twice the sign amplitude plus 1e−10 Å. Parent reciprocal-plane spacing proves that all eligible periodic images are included; use parent variables, not lifted IDs. Larger padding can only weaken exclusion. For each triple, take the union of **decisions** over all centers, not a union of unrelated energy terms:

| Allowed terms | Triple coverage at some center | Absent wedges / all, main .04 Å |
|---|---|---:|
| local only | three in L | 2,286,346 / 1,076,075,550 |
| local + linear field | two in L, third in R | 407,542 / 1,055,427,984 |
| endpoint bridge, with or without linear | two in L, third in any L reachable by an R bridge | 34,135 / 976,066,311 |
| local + quadratic field | one in L, other two in R | 0 / 1,026,594,603 |
| bridge + quadratic field | either of the preceding two tests | 0 / 969,230,457 |

Thus counting both inputs outside the output's local ball (2,074,048 wedges) drastically overstates missing support. Expanding `k(X_c) h_c²` gives terms on `L_c ∪ {j,k}`, not the short environments of both leaves. A scalar star may still miss angular response. A fixed pair core contributes zero to these distinct-atom contrasts. [Counts](counts.csv) are per parent; the C++ bitset census was checked against independent matrix masks for each sampled pair and the latter against brute-force support enumeration on a seven-site fixture.

## Estimator and replay

Based on user-supplied *Loup-Response* §3 (17 Dec 2026), `missing.mjs`, and [Owen's variance contrasts](https://arxiv.org/abs/1205.1774). One midpoint from each of eight non-close `train_aug.xyz` trajectories; no validation or test. Conditional on seeded unit axes, each atom independently takes one of two opposite displacements. Enumerate `++,+−,−+,−−` for the pair; repeat with a second independent complement including `i`. The signed coefficient in that order is `D = (F₁ − F₂ − F₃ + F₄)/4`. Hence use the two raw contrasts' dot product **divided by 16**, not 4. The exhaustive toy gives pair sum 25, 29 including the triple, versus 33 from double counting.

Each parent has eight with-replacement draws: two uniformly over all input pairs, three each proportional to missing wedge counts for short and main at .01 Å. The same draws, axes and signs serve both scales and all models. For each draw sum `D·D′` over missing outputs, divide by `3N q(j,k)` and average, where `q` is the 2:3:3 mixture mass, not the conditional stratum or unique-inclusion probability. [Design](design.json) pins inputs; [pair plan](pairs.csv) records every mass and stratum.

1. On leto CPU in `/mnt/homes/zwingel/loupr_support17`: `bash run.sh prepare` then `bash run.sh toy`.
2. The [shared teacher job](../response_physics/run.sh) used `boxes.npz` and returned `../loupr_physics17/forces.npz` (native MACE-OFF24 medium, zero skin, no stress; FP64 ABI, **not** a pure FP64 oracle). Reuse it rather than relabel. 1,024 single points plus 32 repeat/translation checks. RMS changes of the signed coefficients were 3.83e−5 to 5.42e−5 meV/Å. Noise is appreciable at .01 Å; no noise correction or precision guarantee.
3. On leto: `bash run.sh score`; [local archive hashes](receipt.sha256) cover sources and numerical outputs, not the large geometry/label arrays.
