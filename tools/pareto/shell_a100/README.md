# A100 Colab SSH timing — shell t0/15 and compact t0/15 (STO 320k whole moving MD)

Date: 2026-12-17 ~12:10–12:15 CET. Native `colab --auth adc ssh` only (transfers via
ProxyCommand scp, ≤16 MB SHA256 parts, remote SHA-256 verified before execution).
Session `shell-a10017-120231-0ad774` (helper-created, unique, the only assignment
globally; stopped after both runs — no taker, no ongoing jobs, 0 active assignments
after stop). GPU: **NVIDIA A100-SXM4-40GB**, driver 580.82.07, SM clock sampled
1410 MHz, util ~99%, power ~292–303 W during legs.

Protocol (both binaries): `compare A B XYZ 10 1500 1 0.25` — same-process
ABBA+BAAB (8 legs), XYZ = STO valid (320 at) ×10³ = 320,000 atoms, dt=1 fs,
skin=0.25 Å, graph on, moving MD with actual rebuilds. Leg walls 3.43–5.05 s (≥3 s ✓).

| Pair (A=t0, B=15-term) | A ns/at legs (mean) | B ns/at legs (mean) | B/A | Drift A (max_abs) | Drift B (max_abs) |
|---|---|---|---|---|---|
| shell (`first-0/15.shl`) | 9.208/9.174/9.174/9.179 (**9.184**) | 10.511/10.510/10.504/10.508 (**10.508**) | 1.144× | +0.00470 (+0.01002) | +0.00238 (+0.00880) |
| compact (`0/15.cmp`) | 7.244/7.144/7.147/7.144 (**7.170**, median 7.146) | 7.894/7.892/7.890/7.894 (**7.892**) | 1.101× | +0.00088 (+0.00820) | +0.00239 (+0.01192) |

Drift in meV/atom over each 1500-step leg. Edges/rebuilds per leg: shell
A 5.070M/163, B 5.014M/162; compact A 5.024M/162, B 5.044M/163 (trajectories diverge
by model — genuine moving MD). Energy (sampled, 1 s `nvidia-smi` power, mean
≈292 W both runs): ≈1.29 kJ per shell-A leg, ≈1.47 kJ per shell-B leg,
≈1.00/1.11 kJ per compact leg (whole-GPU, includes sampler head/tail — estimate only).

Inputs (pre-20/21 binaries, SHA-256 verified locally and remotely before execution):
- shell binary `1314a5f96362ad52f40683e0fb5ae02bb63824ad76ba53b8d94800c5fa22f81a`
  (sm_80+86+89 cubins verified; NEEDED libm/libgomp/libc only, GLIBC ≤2.34, static
  libstdc++/cudart; leto RPATH harmless on VM, system libgomp resolved)
- A `first-0.shl` `83f6fe036810a0083ea5aa56a937af1a81065c91d612333aeffe461c1bc5718f`,
  B `first-15.shl` `7aa4a6f57c20d18818a5603a6a7afa6920616750f816197fe5267b7120a09508`
- compact binary `a88a685562e9166f8d64bbdc6d215ea...` (full hash in receipt),
  A `0.cmp` `b96ee2f3…`, B `15.cmp` `ad218d55…` (backups: NFS shell_compact17, hashes match)
- XYZ `valid.xyz` `b01df402109c60094338e078e10af205e54997821f2f0c286d6f62499804e619` (320 at)

CU: balance 1269.66 before → 1268.86 after stop (meter lag during run; rate showed
9.59/hr while live). Total observed spend ≈0.80 CU including two failed staging
attempts (manifest self-reference bug fixed with fail-fast reassembly; helper in
`.tmp_o_/tc_research/a100_shell_prep/`). No other GPU types used; no other sessions
touched. Accuracy context: shell pilot validation was 66.862 meV/Å (60 ep, not
qualified) — these are timing measurements of the trained pilot artifacts as-is.
