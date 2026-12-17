#!/usr/bin/env bash
# NFS cwd: /mnt/homes/zwingel/loupr17/bend. Reuse unchanged RQL1 and
# parent on-disk station guard, hashing each immutable split independently.
set -euo pipefail
home=/mnt/homes/zwingel
base=$home/shell_water17
[[ $PWD == "$home"/loupr17/bend ]]
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR=$PWD TEMP=$PWD TMP=$PWD
export COORDINATED=$(hostname -s)
[[ $COORDINATED == murphy || $COORDINATED == leeloo ]] || exit 75
py=$home/environments/loupdft/bin/python
if [[ $1 == stage ]]; then
    "$py" stage_bend.py > split.json; exit
fi
if [[ $1 == collect ]]; then
    "$py" collect_bend.py > receipt.json
    "$py" check_bend.py
    tar czf logs.tar.gz --exclude='*.xyz' --exclude='*/shell' --exclude='*/model.shl' --exclude='*/cache' --exclude='*/plans' guards {replay,bent}{42,44} {audit,rescue,nve,thermal}-{replay,bent}42
    sha256sum logs.tar.gz weights.zip receipt.json > archives.sha256; cat archives.sha256; exit
fi
[[ -s split.json ]]
sha256sum --check binary.sha256
op=$1; arm=$2; seed=$3
[[ $arm == replay || $arm == bent ]]
[[ $seed == 42 || $seed == 44 ]]
tag=$arm$seed
export SHELL_BIN=$PWD/lower
if [[ $op == fit ]]; then
    set -- fit "$tag" 3 3.45 4.8 110 3 "$seed"
    split=$arm
else
    split=data
    if [[ $op == rescue ]];then export SHELL_BIN=$PWD/lower-log;fi
    if [[ $op == thermal ]];then export SHELL_THERMAL_SEED=7711;set -- nve "thermal-$tag" "$tag"
    else set -- "$op" "$op-$tag" "$tag";fi
fi
source <(sed -e 's/shell_water17/loupr17/g' -e 's/sleep 1/sleep .7/' \
    -e "s| data \"\$out/model.shl\"| $split \"\$out/model.shl\"|" \
    -e "s| data/| $split/|g" \
    -e 's|"$py" contacts.py|"$py" /mnt/homes/zwingel/shell_water17/contacts.py|' \
    -e '/^    ablate)/,+1c\    rescue) run rescue "$py" rescue_bend.py "$out" "$ck";;' \
    -e '/^    lock)/,/^    bulk|nve)/{ /^    bulk|nve)/!d; }' "$base/run.sh")
