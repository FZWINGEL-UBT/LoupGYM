#!/usr/bin/env bash
# WSL fallback only. Run after staging the NFS sm120 build and data under
# .stage. Verify its SHA before queueing. Never take timing data locally.
set -euo pipefail
cd "$(dirname "$0")/.stage"
tag=$1; action=$2; shift 2
[[ $tag =~ ^[[:alnum:]_-]+$ && ! -e $tag ]]
bin=${ARM_BIN:-arms120}
awk -v bin="$bin" '$2==bin || $2=="data/train_aug.xyz" || $2=="data/valid.xyz" || $2=="data/torque.xyz"' "$bin.sha256" | sha256sum --check
mkdir "$tag"
out=$PWD/$tag
export TMPDIR=$out TEMP=$out TMP=$out LOUP_CACHE_DIR=$out/plans CUDA_CACHE_PATH=$out/cache XDG_CACHE_HOME=$out/cache
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/fzwin/environments/loupdft/bin/python
mkdir "$LOUP_CACHE_DIR" "$CUDA_CACHE_PATH"
sha256sum "$bin" data/{valid,train_aug}.xyz > "$out/input.sha256"
ln -s ../"$bin" "$out/shell"
run(){
    local name=$1;shift
    printf '%q ' "$@" >> "$out/commands";echo >> "$out/commands"
    python3 /mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py run --purpose "ARM1: $tag $name (non-timing)" --wait-minutes 240 --interval-seconds 1 -- "$@" | sed -E 's/ seconds=[^ ]+//g; s/ wall_s=.*//g' | tee "$out/$name.log"
}
if [[ $action == fit ]]; then
    mode=$1;epochs=$2;seed=${3:-42}
    run fit "$out/shell" fit water "$mode" 32 "${4:-5.15}" "${5:-5.5}" .75 "$seed" "$epochs" .003 data "$out/model.shl" 3
    sha256sum "$out/model.shl" > "$out/model.sha256"
    run valid "$out/shell" score "$out/model.shl" data/valid.xyz
    run train_close "$out/shell" score "$out/model.shl" data/train_close.xyz
else
    ck=$PWD/$1/model.shl
    sha256sum "$ck" >> "$out/input.sha256"
    case $action in
        check) run check "$out/shell" check "$ck" data/valid.xyz;;
        probes) run probes "$out/shell" probes "$ck" probes.xyz;;
        audit)
            run check "$out/shell" check "$ck" data/valid.xyz
            run probes "$out/shell" probes "$ck" probes.xyz
            for key in valid invariance dimer train_close; do
                run "$key-dump" "$out/shell" dump "$ck" "data/$key.xyz" "$out/$key.tsv"
            done;;
        motion) export SHELL_MD_CHECK=1; run moving "$out/shell" md "$ck" data/valid.xyz 1 16 .5 .02;;
        nve) run nve "$out/shell" md "$ck" data/valid.xyz 2 20000 .5 .25;;
        torque)
            run torque "$out/shell" dump "$ck" data/torque.xyz "$out/torque.tsv"
            run analysis "$py" ../probes.py "$out" torque "$ck";;
        mask) run ablate "$py" ../probes.py "$out" mask "$ck";;
        *) exit 2;;
    esac
fi
touch "$out/done"
