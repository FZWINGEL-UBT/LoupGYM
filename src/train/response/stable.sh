#!/usr/bin/env bash
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/loupr17* ]]
name=$1;action=$2;seed=${3:-42}
[[ $name == bound || $name == lower ]]
export SHELL_BIN=$PWD/$name
tag=$name$seed
case $action in
 build)
    source <(sed "/^cp bridge.cuh schedule.cuh/a python3 $name.py \"\$work\"" build.sh) "$name"
    sha256sum partition.py bound.py "${name}_scale" >> "$name.sha256"
    if [[ $name == lower ]]; then sha256sum lower.py >> "$name.sha256";fi;;
 fit)
    bash run.sh fit "$tag" 3 3.45 4.8 110 3 "$seed";;
 gate)
    bash run.sh audit audit-"$tag" "$tag"
    bash run.sh moving motion-"$tag" "$tag"
    bash <(sed 's/ablate.py/knots.py/' run.sh) ablate "$tag"-knots "$tag"
    bash <(sed 's/ablate.py/response_event.py/' run.sh) ablate "$tag"-fixed "$tag"
    bash run.sh nve nve-"$tag" "$tag"
    START_SEED=7711 bash run.sh nve thermal-"$tag" "$tag";;
 *) exit 2;;
esac
