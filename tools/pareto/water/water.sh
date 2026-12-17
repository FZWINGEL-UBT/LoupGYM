#!/usr/bin/env bash
# On murphy, in a fresh directory under /mnt/homes/zwingel with these scripts:
# bash water.sh fit NAME SOURCE EPOCHS PEAK SEED [transfer.py options]
# bash water.sh evaluate NAME   # reserved for locked finalists and anchors
set -euo pipefail
case $(hostname -s) in murphy) arch=sm89;; coraline) arch=sm86;; *) exit 2;; esac
[[ $PWD == /mnt/homes/zwingel/* ]] || exit 2
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
r=/mnt/homes/zwingel/loupt_screen
d=$r/data/water
train=$r/bin_fmr3/loupt_f32_$arch
export LOUPT_WS=1 LOUPT_WS_DG=2 LOUPT_WS_LITE=1
export LD_LIBRARY_PATH=$r/lib
py=/mnt/homes/zwingel/environments/loupdft/bin/python
function checkpoint {
    case $1 in
        s23n05w|s32w12w) printf '%s\n' "$r"/out/"$1"*/*.loupt;;
        *) printf '%s/%s/%s.loupt\n' "$PWD" "$1" "$1";;
    esac
}
function guard {
    local u m
    ps -eo user,pcpu,etime,comm --sort=-pcpu | head -n 8 || true
    for i in 1 2 3; do
        # Do not include the previous process's final NVML interval.
        sleep 1
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
        gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.free,clocks.sm,power.draw,driver_version,name --format=csv,noheader,nounits)
        echo "$gpu"
        IFS=, read -r u m _ <<<"$gpu"
        (( u < 90 && m >= 4096 )) || { echo 'GPU busy'; exit 75; }
    done
}
mode=$1; name=$2; shift 2
args=(--train "$d/train_aug.xyz" --valid "$d/valid.xyz" --w-stress "${STRESS:-30}" --w-ei 1 --mol-loss "${MOL:-18}"
      --weight-decay 1e-4 --bs 4 --soap-every 8 --scale-exclude-regime close --regime-weight close=0.03)
case $mode in
    fd|grad|trained|memcheck|racecheck)
        ckpt=$(checkpoint "$1")
        guard
        mkdir "$name"
        export LOUP_CACHE_DIR=$PWD/$name/cache
        mkdir "$LOUP_CACHE_DIR"
        case $mode in
            trained)
                "./gradient${CHECK_SUFFIX:-}" "$ckpt" "$d/train_aug.xyz" > "$name/run.log" 2>&1
                grep '^parameter gradients' "$name/run.log";;
            grad)
                GC_NF=2 "$r/bin_fmr3/loupt_f64_sm86" --train "$d/train_aug.xyz" --load "$ckpt" \
                    --gradcheck --gc-w 1,100,120,1,7 > "$name/run.log" 2>&1
                grep -E '^rotation|^forces:|^virial:|^parameter gradients|^GRADCHECK' "$name/run.log";;
            fd)
                "./conserve${CHECK_SUFFIX:-}" "$ckpt" "$d/$2.xyz" "$3" > "$name/run.log" 2>&1
                grep '^FD ' "$name/run.log";;
            *)
                export LOUPT_WS_MD=1 LOUPT_WS_MD_STEPS=4 LOUPT_WS_MD_WARM=2 LOUPT_WS_MD_DT=.5
                if [[ $mode == memcheck ]]; then export LOUPT_WS_MD_GRAPH=1; else export LOUPT_WS_MD_GRAPH=0; fi
                echo "$1 $ckpt $d/valid.xyz 1,1,1 -" > "$name/plan"
                /mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain/bin/compute-sanitizer \
                    --error-exitcode 3 --tool "$mode" ./series < "$name/plan" > "$name/run.log" 2>&1
                grep 'SUMMARY:' "$name/run.log";;
        esac
        exit 0;;
    md)
        # NAME STEPS REPLICATION MODELS... (in measurement order, e.g. A B B A)
        export LOUPT_WS_MD=1 LOUPT_WS_MD_STEPS=$1 LOUPT_WS_MD_WARM=100
        export LOUPT_WS_MD_DT=0.5 LOUPT_WS_MD_TEMP=300 LOUPT_WS_MD_GRAPH=1
        rep=$2; shift 2
        guard
        mkdir "$name"
        export LOUP_CACHE_DIR=$PWD/$name/cache
        mkdir "$LOUP_CACHE_DIR"
        sha256sum series > "$name/input.sha256"
        for model in "$@"; do
            ckpt=$(checkpoint "$model")
            sha256sum "$ckpt" >> "$name/input.sha256"
            echo "$model $ckpt $d/valid.xyz $rep,$rep,$rep -" >> "$name/plan"
        done
        "$py" timing.py "$name"
        exit 0;;
    gate)
        # NAME MODEL SPLIT... (e.g. valid; include teacher-test and close_test only after selection)
        model=$1; shift
        guard
        mkdir "$name"
        export LOUP_CACHE_DIR=$PWD/$name/cache
        mkdir "$LOUP_CACHE_DIR"
        ckpt=$(checkpoint "$model")
        sha256sum series "$ckpt" > "$name/input.sha256"
        splits=()
        for split in "$@"; do splits+=("$d/$split.xyz"); done
        "$py" gate.py "$name" "$model" "$ckpt" "${splits[@]}" | tee "$name/metrics.jsonl"
        exit 0;;
    fit|fit-dag)
        parent=$(checkpoint "$1"); epochs=$2; peak=$3; seed=$4; shift 4
        if [[ $mode == fit-dag ]]; then
            "$py" dagger.py > dagger.json
            args[1]=$r/dagger_work/wat_train_dag250.xyz
            args+=(--scale-exclude-regime dagger --regime-weight dagger=0.4)
        fi
        [[ -s $parent ]]
        guard
        mkdir "$name"
        if (( $# )); then
            "$py" transfer.py "$parent" "$name/start.loupt" "$@"
            parent=$name/start.loupt
        fi
        args+=(--epochs "$epochs" --lr-peak "$peak" --lr-final 2e-5 --seed "$seed" --q16 0 --round16 --print-every 10)
        out=$name;;
    evaluate)
        parent=$(checkpoint "$name"); out=$name.eval
        guard
        mkdir "$out"
        args+=(--epochs 0 --test "$d/teacher-test.xyz" --extra "close=$d/close_test.xyz");;
    *) exit 2;;
esac
unset LOUPT_WS LOUPT_WS_DG LOUPT_WS_LITE
export LOUP_CACHE_DIR=$PWD/$out/cache
mkdir "$LOUP_CACHE_DIR"
sha256sum "$train" "$parent" > "$out/input.sha256"
cmd=("$train" "${args[@]}" --out "$out" --load "$parent" --name "$name")
printf '%q ' "${cmd[@]}" > "$out/command"
"${cmd[@]}" > "$out/run.log" 2>&1 || { tail -12 "$out/run.log"; exit 1; }
grep '^RESULT ' "$out/run.log"
if [[ $mode == fit* ]]; then sha256sum "$name/$name.loupt"; fi
