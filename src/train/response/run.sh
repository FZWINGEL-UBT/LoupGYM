#!/usr/bin/env bash
# Use the parent guard verbatim (three spaced readings, <90%, 4/13 GiB,
# sanitizer exclusive), including immutable model+binary digests per run.
set -euo pipefail
home=/mnt/homes/zwingel
base=$home/shell_water17
[[ $PWD == "$home"/loupr17* ]]
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export SHELL_BIN=${SHELL_BIN:-$PWD/response} COORDINATED=$(hostname -s)
[[ $COORDINATED == murphy || $COORDINATED == leeloo ]] || exit 75
if [[ $1 == nve && -n ${START_SEED:-} ]]; then export SHELL_THERMAL_SEED=$START_SEED; fi
source <(sed -e 's/shell_water17/loupr17/g' -e 's/sleep 1/sleep .7/' \
    -e 's|"$py" contacts.py|"$py" /mnt/homes/zwingel/shell_water17/contacts.py|' \
    -e '/^    ablate)/,+1c\    decompose) for split in valid train_aug; do run "$split" "$bin" dump "$ck" "data/$split.xyz" "$out/$split.tsv"; done;;\n    train) run train "$bin" score "$ck" data/train_aug.xyz;;\n    check) run check "$bin" check "$ck" data/valid.xyz;;\n    ablate) run ablate "$py" ablate.py "$out" "$ck";;' \
    -e 's|^        run "\$mode" "\$bin" md "\$ck" data/valid.xyz|        echo "thermal_seed=${START_SEED:-saved}" >> "$out/commands"; run "$mode" "$bin" md "$ck" "${START_XYZ:-data/valid.xyz}"|' \
    -e 's/"${5:-100}"/"${5:-3}"/' "$base/run.sh")
