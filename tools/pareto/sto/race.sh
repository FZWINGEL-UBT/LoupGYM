#!/usr/bin/env bash
# On leeloo or leto, from a fresh directory under /mnt/homes/zwingel:
# Example invocations (one at a time):
# bash race.sh 96 1 d2x d2n d1x d2r d2q d1r d2h d2e d1e c16f c16t d2t c16b c16s
# bash race.sh 384 1 c16f
# bash race.sh 480 1 d1t
# bash race.sh 512 1 c16s
# No --test or --extra data are passed to the trainer.
set -euo pipefail
R=/mnt/homes/zwingel/loupt_screen
D=$R/data/sto
T=$R/bin/loupt_f32_s31n
export TMPDIR=$PWD LD_LIBRARY_PATH=$R/lib CUDA_CACHE_PATH=$PWD/cuda-cache
[[ $PWD == /mnt/homes/zwingel/* && $(hostname -s) =~ ^(leeloo|leto)$ ]]
guard() {
    local use free
    for i in 1 2 3; do
        read -r use free <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits | tr -d ,)"
        echo "GPU: $use% $free MiB free"
        ((use < 90 && free >= 4096)) || return 75
        sleep 0.6
    done
}
train() {
    local model=$1 L=2 C=8 quad=1 n=4 r1=3.6 r2=3.4 r0=4.0 lr=0.01
    local h2=8 short=3.0 nb0=6
    local -a features=()
    case $model in
        d2x) ;;
        d2n) quad=0; n=8 ;; # Uncompressed diagnostic; WS requires rank 4.
        d2r) quad=0; n=12; features=(--rad-rank 4); lr=0.008 ;;
        d2q) n=12; features=(--rad-rank 4); lr=0.008 ;;
        d1r) L=1; n=12; features=(--rad-rank 4 --l1-gram 1); lr=0.008 ;;
        d1x) L=1; r1=3.55; r2=3.35; r0=3.95 ;;
        d2h) quad=0; r1=3.48; r2=3.45; r0=4.12; short=2.8; h2=16 ;;
        d2e) quad=0; r1=3.5; r2=3.48; r0=4.12; short=2.8; h2=16; features=(--l1-eqgate 1 --l2-rv 3 --l2-skip 1) ;;
        d1e) L=1; r1=3.45; r2=3.4; r0=3.9; features=(--l1-eqgate 1 --l2-rv 3 --l2-skip 1) ;;
        d1t) L=1; r1=3.45; r2=3.43; r0=3.87; short=2.8; features=(--tail-rc 3.87 --tail-k 12) ;;
        s22n36) L=1; r1=3.5; r2=3.3 ;;
        c16f) C=16; quad=0; r1=3.4; r2=3.38; r0=3.9; short=2.8; features=(--tail-rc 3.9 --tail-k 12) ;;
        c16b) C=16; quad=0; r1=3.45; r2=3.4; r0=3.75; short=2.8; nb0=4; h2=16 ;;
        c16s) C=16; quad=0; r1=3.42; r2=3.4; r0=3.85; short=2.8; h2=16 ;;
        c16t) C=16; quad=0; r1=3.43; r2=3.4; r0=4.05; short=2.8; h2=16; features=(--tail-rc 4.05 --tail-k 12) ;;
        d2t) quad=0; r1=3.50; r2=3.45; r0=4.2; short=2.8; h2=16; features=(--tail-rc 4.2 --tail-k 12) ;;
        s14n12) C=16; quad=0; r1=3.5; r2=3.3; short=2.8; h2=16; features=(--tail-rc 4 --tail-k 12) ;;
        *) echo "Unknown model: $model" >&2; return 2 ;;
    esac
    local name=${model}_e${epochs}_s${seed}
    local arch=(--lmax "$L" --C "$C" --K2 $((C/2)) --H $((2*C)))
    if ((L==1)); then arch+=(--K3 0); else arch+=(--K3 $((C/2)) --k3-paths 3); fi
    local cmd=("$T" --train "$D/train.xyz" --valid "$D/valid.xyz"
        --w-stress 40 --w-ei 1 --weight-decay 2e-4 --nb "$n" --kappa 6.0 --a0 0.05
        --bs 4 --lr-peak "$lr" --lr-final 5e-5 --soap-every 8 --warp 0.0 --epochs "$epochs" "${features[@]}"
        --print-every 50 --round16 --softnorm 0 --seed "$seed" --q16 0 --basis-r2 1 "${arch[@]}"
        --layer2 V --Cm 4 --Cv 1 --nbv 2 --H2 "$h2" --b2v-terms tl
        --rc "$r0" --rc1 "$r1" --rc2 "$r2" --ron2 -1 --r0 "$r0" --r0-short "$short"
        --l0 "$nb0" --l0-dip 0 --l0-c 1 --l0-cs 0 --l0-dir 1 --l0-quad "$quad" --name "$name" --out "$PWD/$name")
    guard
    mkdir "$name"
    printf '%q ' "${cmd[@]}" > "$name/flags"
    sha256sum "$T" "$D"/{train,valid,teacher-test}.xyz > "$name/hashes"
    echo "Starting $name"
    "${cmd[@]}" > "$name/train.log" 2>&1 || { tail "$name/train.log"; return 1; }
    sha256sum "$name/$name.loupt" >> "$name/hashes"
    grep '^RESULT ' "$name/train.log"
}
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    epochs=$1 seed=$2; shift 2
    for m in "$@"; do
        # Let the utilization sample from our previous process expire.
        sleep 1
        train "$m"
    done
fi
