#!/usr/bin/env bash
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/loupr17* ]]
export VARIANT=$1
case $2 in
 build)
    case $VARIANT in
        event) hook=trace;; early) hook=early;;
        bound|lower) hook=history_variant;;
        *) exit 2;;
    esac
    bin=$VARIANT
    if [[ $hook == history_variant ]];then bin=$VARIANT-log;fi
    source <(sed "/^cp bridge.cuh schedule.cuh/a python3 $hook.py \"\$work\"" build.sh) "$bin"
    sha256sum partition.py trace.py "$hook.py" >> "$bin.sha256"
    if [[ $hook == history_variant ]];then sha256sum bound.py bound_scale "$VARIANT.py" "${VARIANT}_scale" >> "$bin.sha256";fi;;
 trace)
    export SHELL_BIN=$PWD/$VARIANT
    bash <(sed 's/ablate.py/trajectory.py/' run.sh) ablate "$3" ls342;;
 rewind)
    export SHELL_BIN=$PWD/event HORIZON=$3
    bash <(sed 's/ablate.py/rewind.py/' run.sh) ablate rewind"$3" ls342;;
 rescue)
    if [[ $VARIANT == event ]];then model=ls342;export SHELL_BIN=$PWD/event
    else model=${VARIANT}42;export SHELL_BIN=$PWD/$VARIANT-log;fi
    bash <(sed 's/ablate.py/rescue.py/' run.sh) ablate rescue-"$model" "$model";;
 *) exit 2;;
esac
