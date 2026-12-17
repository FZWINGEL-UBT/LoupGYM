#!/usr/bin/env bash
# NFS cwd: a fresh /mnt/homes/zwingel/loupr17* directory with these scripts.
# Parent snapshots: $home/shell_exp17/src/train/{relay,shell,lrsk},
# $home/shell_water17/{stage,contacts,rational,receipt}.py + rational.json,
# $home/border17/engine/loupt/loupt_host.hpp. The manifest binds the build.
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/loupr17* ]]
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR=$PWD TMP=$PWD TEMP=$PWD
case $1 in
 build)
    bash build.sh response
    bash short.sh short
    source <(sed '/^cp bridge.cuh schedule.cuh/a python3 inner.py "$work"' build.sh) inner
    sha256sum inner.py >> inner.sha256;;
 fit)
    # Run one seed (42/44) per invocation; exposure is identical within each comparison.
    seed=$2
    for shape in s w; do
        if [[ $shape == s ]]; then a=3.45;R=4.8;else a=5.15;R=5.5;fi
        for m in 0 1 2 3 4 5; do
            bash run.sh fit "$shape$m$seed" "$m" "$a" "$R" 35 3 "$seed"
        done
        for m in 2 3 5;do
            bash run.sh fit "l$shape$m$seed" "$m" "$a" "$R" 110 3 "$seed"
        done
    done;;
 inner)
    export SHELL_BIN=$PWD/inner
    for seed in 42 44; do
        bash run.sh fit "is3$seed" 3 3.45 4.8 35 3 "$seed"
        bash run.sh check "check-is3$seed" "is3$seed"
        bash run.sh fit "ils3$seed" 3 3.45 4.8 110 3 "$seed"
    done;;
 reference)
    for tag in s142 s242 s342; do bash run.sh decompose refs"$tag" "$tag";done;;
 check)
    export SHELL_BIN=$PWD/short
    tag=$2
    bash run.sh audit audit-"$tag" "$tag"
    bash run.sh moving motion-"$tag" "$tag"
    bash run.sh ablate "$tag"-ablate "$tag"
    bash <(sed 's/ablate.py/knots.py/' run.sh) ablate "$tag"-knots "$tag"
    bash run.sh nve nve-"$tag" "$tag"
    START_SEED=7711 bash run.sh nve thermal-"$tag" "$tag";;
 sanitize)
    export SHELL_BIN=$PWD/short
    bash run.sh memcheck mem-"$2" "$2"
    bash run.sh racecheck race-"$2" "$2";;
 dispatch)
    export SHELL_BIN=$PWD/short RSP_DISPATCH=1
    bash run.sh pair dispatch-"$2" "$2" "$2" "${3:-576}";;
 compare)
    export SHELL_BIN=$PWD/short
    bash run.sh pair paired-"$2"-"$3" "$3" "$2" "${4:-576}";;
 collect)
    /mnt/homes/zwingel/environments/loupdft/bin/python collect.py > receipt.json;;
 *) exit 2;;
esac
