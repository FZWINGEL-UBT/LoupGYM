#!/usr/bin/env bash
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/loupi_fast17 && $(hostname -s) == murphy ]] || exit 2
export TMPDIR=$PWD/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
r=/mnt/homes/zwingel/loupt_screen
d=$r/data/water
py=/mnt/homes/zwingel/environments/loupdft/bin/python
export LD_LIBRARY_PATH=$r/lib
obj=${OBJ:-obj-sm_89}
[[ -s $obj/hmma ]] || exit 2
mode=$1; out=$2; shift 2
mkdir "$out"
export LOUP_CACHE_DIR=$PWD/$out/cache CUDA_CACHE_PATH=$PWD/$out/cuda
mkdir "$LOUP_CACHE_DIR" "$CUDA_CACHE_PATH"
guard() {
    local u m
    for i in 1 2 3; do
        sleep 1
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
        gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.free,clocks.sm,power.draw,driver_version,name --format=csv,noheader,nounits)
        echo "$gpu"
        IFS=, read -r u m _ <<<"$gpu"
        (( u < 90 && m >= ${MEM:-5500} )) || exit 75
    done
}
ck() { if [[ -s refs/$1.loupt ]]; then echo "refs/$1.loupt"; else echo "$1/$1.loupt"; fi; }
ws() { if [[ -s $1/ws.loupt ]]; then echo "$1/ws.loupt"; else ck "$1"; fi; }
execute() {
    local log=$1; shift
    printf '%q ' "$@" >> "$out/command"; echo >> "$out/command"
    guard | tee -a "$out/guard"
    "$@" > "$out/$log" 2>&1 || { tail -20 "$out/$log"; exit 1; }
}
export LOUPT_WS=1 LOUPT_WS_DG=2 LOUPT_WS_LITE=1
case $mode in
fit)
    unset LOUPT_WS
    parent=$(ck "$1"); epochs=$2; peak=$3; seed=$4
    trainer=$obj/paired
    if [[ -n ${I6_CONSTANT:-} ]]; then
        trainer=obj-sm_89/freeze
        echo "export I6_CONSTANT=$I6_CONSTANT" > "$out/command"
    fi
    sha256sum "$trainer" "$parent" "$d"/{train_aug,valid}.xyz > "$out/inputs"
    execute run.log "$trainer" --train "$d/train_aug.xyz" --valid "$d/valid.xyz" --w-stress "${STRESS:-30}" --w-ei 1 --mol-loss "${MOL:-18}" \
        --weight-decay 1e-4 --bs 4 --soap-every 8 --scale-exclude-regime close --regime-weight close=0.03 \
        --epochs "$epochs" --lr-peak "$peak" --lr-final 2e-5 --seed "$seed" --q16 0 --round16 --print-every 10 \
        --out "$out" --load "$parent" --name "$out"
    grep '^RESULT ' "$out/run.log"
    if grep -qx 'Cm 1' "$out/$out.loupt"; then "$py" rank.py pack "$out/$out.loupt" "$out/ws.loupt"; fi
    sha256sum "$out"/*.loupt;;
calibrate)
    unset LOUPT_WS
    parent=$(ck "$1")
    execute run.log obj-sm_89/pressure "$parent" "$d/train_aug.xyz" "$out/delta"
    "$py" rank.py calibrate "$parent" "$out/$out.loupt" --delta "$out/delta"
    if grep -qx 'Cm 1' "$out/$out.loupt"; then "$py" rank.py pack "$out/$out.loupt" "$out/ws.loupt"; fi
    grep '^tail:' "$out/run.log";;
md|nve|pair)
    steps=$1; shift
    export LOUPT_WS_MD=1 LOUPT_WS_MD_GRAPH=1 LOUPT_WS_MD_DT=.5 LOUPT_WS_MD_TEMP=300 LOUPT_WS_MD_WARM=100 LOUPT_WS_MD_STEPS=$steps
    rep=8,8,8
    if [[ $mode == nve ]]; then rep=2,2,2; export I6_SAMPLE=${SAMPLE:-100}; fi
    if [[ $mode == pair ]]; then
        args=(--pair "$1" "$(ws "$1")" 2 "$2" "$(ws "$2")" 2)
    else
        args=(--name "$1" --load "$(ws "$1")")
    fi
    execute run.log "$obj/paired" "${args[@]}" --train "$d/valid.xyz" --bench "$rep" --bench-steps 0 --q16 0
    grep -E '^I6_WS|^RESULT_WS_MD' "$out/run.log";;
fd)
    unset LOUPT_WS
    execute gradient "$obj/gradient" "$(ck "$1")" "$d/train_aug.xyz"
    grep 'parameter gradients' "$out/gradient"
    execute rotation "$py" rotate.py "$out" "$obj" "$(ck "$1")" "$d/valid.xyz"
    cat "$out/rotation"
    for split in valid close_test; do
        execute "$split" "$obj/conserve" "$(ck "$1")" "$d/$split.xyz" 0
        grep '^FD ' "$out/$split"
    done;;
sanitize)
    export LOUPT_WS_MD=1 LOUPT_WS_MD_GRAPH=1 LOUPT_WS_MD_DT=.5 LOUPT_WS_MD_TEMP=300 LOUPT_WS_MD_WARM=2 LOUPT_WS_MD_STEPS=4
    execute run.log /mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain/bin/compute-sanitizer \
        --tool memcheck --error-exitcode 70 "$obj/paired" --name "$1" --load "$(ws "$1")" \
        --train "$d/valid.xyz" --bench 2,2,2 --bench-steps 0 --q16 0
    grep -E '^I6_WS|ERROR SUMMARY' "$out/run.log";;
score)
    execute metrics "$py" score.py "$out" "$@"
    cat "$out/metrics";;
*) exit 2;;
esac
