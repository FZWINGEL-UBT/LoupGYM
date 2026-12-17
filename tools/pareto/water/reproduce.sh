#!/usr/bin/env bash
# Stage these files in a NEW subdirectory of /mnt/homes/zwingel/pareto_dec17/water.
# From that directory: bash reproduce.sh fit; bash reproduce.sh qualify.
# `diagnose` runs the separate random-initialization diagnostic, expected to
# return 2 on this run. `refine` has no holdout access. `collect` includes both.
# If a guard exits 75, check GPU availability and resume at that command only.
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/* && $(hostname -s) == murphy ]] || exit 2
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
r=/mnt/homes/zwingel/loupt_screen
function water { bash water.sh "$@" | tee "$1-$2.log"; }
case ${1:-} in
fit)
    bash build.sh sm_89
    sha256sum "$r"/data/water/{train_aug,valid,teacher-test,close_test}.xyz \
        "$r"/out/s{23n05w,32w12w}*/*.loupt "$r"/bin_fmr3/{loupt_f32_sm89,loupt_f64_sm86} \
        "$r"/lib/*.13 series conserve gradient > inputs.sha256
    water fit shell505 s32w12w 32 .0009 1 --outer 5.05
    water fit head16 s32w12w 40 .0014 1 --half
    water fit lean50 s23n05w 60 .0015 1 --lean --outer 5.0
    water fit compact head16 70 .0010 2 --outer 5.15 --inner 3.45
    sha256sum {shell505,head16,lean50,compact}/*.loupt >> inputs.sha256
    water md mdScreen 1536 4 s32w12w compact head16 shell505 lean50 s23n05w
    STRESS=120 MOL=7 water fit compactP compact 88 .0013 3
    for m in compactP s32w12w head16 s23n05w lean50 compact shell505; do water gate val_$m "$m" valid; done
    water md forward 4096 4 s32w12w compactP compactP s32w12w
    water md reverse 4096 4 compactP s32w12w s32w12w compactP;;
qualify)
    # Preselected on validation only. Neither held-out set enters candidate generation.
    for m in compactP s32w12w; do
        water gate test_$m "$m" teacher-test close_test
        water evaluate "$m"
    done
    water md nve 20000 2 s32w12w compactP
    water md leanPair 5120 4 s23n05w lean50 compactP compactP lean50 s23n05w
    water fd fd_valid compactP valid 0
    water fd fd_close compactP close_test 0
    water fd fd_min compactP close_test 6
    water memcheck memcheck_compactP compactP
    water racecheck racecheck_compactP compactP
    water trained grad_trained compactP;;
diagnose)
    water grad grad_compactP compactP;;
refine)
    # No new test predictions after the compactP lock.
    STRESS=200 MOL=3 water fit compactV compactP 72 .0008 5
    water gate val_compactV compactV valid
    STRESS=100 MOL=6 water fit leanV lean50 108 .002 5
    water gate val_leanV leanV valid;;
supplement)
    # Separate historical 790-frame arm: trajectories were seeded at valid[0].
    STRESS=120 MOL=7 water fit-dag compactD compactP 72 .0013 5
    for m in compactD compactP compactV; do water gate extra_$m "$m" valid; done
    water md extraNVE 20000 2 compactP compactV compactD
    water trained grad_extra compactD
    water fd fd_extra compactD valid 1
    water memcheck memcheck_extra compactD
    water racecheck racecheck_extra compactD;;
collect)
    extra=()
    if [[ -d extraNVE ]]; then
        extra+=(extraNVE grad_extra fd_extra memcheck_extra racecheck_extra)
    fi
    if [[ -d grad_v2 ]]; then
        extra+=(grad_v2 fd_v2valid fd_v2close fd_v2min)
    fi
    /mnt/homes/zwingel/environments/loupdft/bin/python receipt.py shell505 head16 lean50 compact compactP compactV leanV \
        compactP.eval s32w12w.eval val_*/ test_*/ mdScreen forward reverse nve leanPair \
        fd_valid fd_close fd_min grad_compactP grad_trained memcheck_compactP racecheck_compactP "${extra[@]}" > results.json;;
*) echo 'Usage: bash reproduce.sh fit|qualify|diagnose|refine|supplement|collect' >&2; exit 2;;
esac
