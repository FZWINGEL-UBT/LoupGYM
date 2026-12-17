#!/usr/bin/env bash
# Run inside an NFS experiment directory with lift.py. Deployment requires
# sto/{paired,measure.py} and water/{conserve,gradient} compiled for this GPU.
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/* ]]
root=/mnt/homes/zwingel/loupt_screen
d=$root/data/sto
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d .)
train=$root/bin_fmr3_p2/loupt_f32_sm$arch
export TMPDIR=$PWD LD_LIBRARY_PATH=$root/lib PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH=$PWD/cache
mkdir -p "$CUDA_CACHE_PATH"
guard() {
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
    for i in 1 2 3; do
        # The previous application's final NVML interval can outlive its context.
        sleep 1
        line=$(nvidia-smi --query-gpu=utilization.gpu,memory.free,clocks.sm,power.draw --format=csv,noheader,nounits)
        echo "$line"
        IFS=, read -r u m _ <<<"$line"
        (( u < 90 && m >= 4096 )) || return 75
    done
}
case $1 in
    fit|more|melt)
        # MODE TAG INPUT EPOCHS PEAK SEED [--half] [--quad] [--no-tail|--fuse] [--basis N]
        mode=$1; tag=$2; parent=$3; epochs=$4; peak=$5; seed=$6; shift 6
        frames=$d/train.xyz
        if [[ $mode == more ]]; then frames=$d/train_2x.xyz; fi
        if [[ $mode == melt ]]; then frames=$d/train_melt.xyz; fi
        guard
        mkdir "$tag"
        python3 lift.py "$parent" "$tag/init.loupt" "$@"
        sha256sum "$train" "$parent" "$tag/init.loupt" "$frames" "$d/valid.xyz" > "$tag/inputs.sha256"
        cmd=("$train" --train "$frames" --valid "$d/valid.xyz" --load "$tag/init.loupt"
             --name "$tag" --out "$tag" --w-stress 40 --w-ei 1 --weight-decay 0 --bs 4 --soap-every 8
             --epochs "$epochs" --lr-peak "$peak" --lr-final 1e-5 --seed "$seed" --q16 0 --round16 --print-every 20)
        printf '%q ' "${cmd[@]}" > "$tag/command"
        "${cmd[@]}" > "$tag/fit.log" 2>&1 || { tail -15 "$tag/fit.log"; exit 1; }
        grep '^RESULT ' "$tag/fit.log"
        sha256sum "$tag/$tag.loupt";;
    audit)
        # audit TAG GATE_FOLDER MODEL... (cells emitted by measure.py gate)
        tag=$2; gates=$3; shift 3
        guard
        mkdir "$tag"
        for name in "$@"; do
            ck=$name/$name.loupt
            log=$tag/$name.log
            sha256sum gradient.v2 conserve.v2 "$ck" "$d/train.xyz" "$d/valid.xyz" > "$log"
            ./gradient.v2 "$ck" "$d/train.xyz" >> "$log" 2>&1 || { tail -12 "$log"; exit 1; }
            for cell in "$d/valid.xyz" "$gates"/{Sr,Ti}-O.xyz; do
                echo "Frame 0: $cell" >> "$log"
                ./conserve.v2 "$ck" "$cell" 0 >> "$log" 2>&1 || { tail -12 "$log"; exit 1; }
            done
            grep -E '^FD |^parameter gradients' "$log"
        done;;
    water)
        # Reuse the locked plan with the 8^3 supercell. One process, both orders.
        tag=$2; plans=$3
        guard
        mkdir "$tag"
        export LOUP_CACHE_DIR=$PWD/$tag/plans LOUPT_WS=1 LOUPT_WS_DG=2 LOUPT_WS_LITE=1 LOUPT_WS_MD=1
        export LOUPT_WS_MD_GRAPH=1 LOUPT_WS_MD_STEPS=640 LOUPT_WS_MD_WARM=100 LOUPT_WS_MD_TEMP=300 LOUPT_WS_MD_DT=0.5
        mkdir "$LOUP_CACHE_DIR"
        sed 's/4,4,4/8,8,8/g' "$plans"/{forward,reverse}/plan > "$tag/plan"
        sha256sum ./series $(awk '{print $2,$3}' "$tag/plan" | sort -u) > "$tag/inputs.sha256"
        python3 "$plans/timing.py" "$tag";;
    *) exit 2;;
esac
