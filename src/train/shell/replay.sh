#!/usr/bin/env bash
# Run from a fresh staged work directory with the relative trainer tree,
# tools/pareto/shell_oracle/shell_response.cuh and native Loup-T includes.
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/* ]]
export PATH=/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain/bin:$PATH
export LOUPT_INCLUDE=${LOUPT_INCLUDE:-/mnt/homes/zwingel/border17/engine/loupt}
export TMPDIR=$PWD/tmp LD_LIBRARY_PATH=/mnt/homes/zwingel/loupt_screen/lib PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp logs sto
dir=src/train/shell
exp(){ bash "$dir/experiment.sh" "$@"; }
case $1 in
 build)bash "$dir/build.sh" shell-v4 >logs/build-v4 2>&1;;
 pilot)
    exp fit first 60 3.5 .65 15 0 3 5 8 19 16 4 7
    L=4.9 exp fit widen 60 3.5 .65 19
    exp fit longR 60 4.5 .75 19 0
    exp fit relayR 60 5.3 .85 19 0 15
    L=4.9 exp fit both 60 5.3 .85 19
    exp screen first-0 first-15;;
 axial)
    for seed in 42 43 44; do
        SEED=$seed exp fit ax$seed 60 3.5 .65 4 5 7 20 21
        exp dump ax$seed-{4,5,7,20,21}
    done;;
 nominal)exp fit nom 240 3.5 .65 19 0 15;;
 depth)
    exp images both-19 nom-15
    exp check ax42-20 ax42-21 ax42-5 nom-19 first-16
    exp fit nom 240 3.5 .65 4 5
    L=4.9 exp fit best 240 5.3 .85 19 0 15;;
 audit)
    exp frozen ax{42,43,44}-7
    exp check nom-15 best-19 best-15
    exp close nom-15 best-19 best-15
    exp san nom-15 best-19
    exp small nom-15 best-19
    exp nve nom-15 best-19
    exp screen best-0 best-15 best-19
    STEPS=480 exp pair nom-0 nom-15;;
 *)exit 2;;
esac
