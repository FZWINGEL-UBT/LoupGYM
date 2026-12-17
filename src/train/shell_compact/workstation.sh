#!/usr/bin/env bash
# Caller coordinates a single available GPU before invoking this wrapper.
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/* && $(hostname -s) == "${COORDINATED:?}" ]] || exit 2
export TZ=Europe/Berlin PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LD_LIBRARY_PATH=/mnt/homes/zwingel/loupt_screen/lib
export TMPDIR=$PWD/tmp TMP=$PWD/tmp TEMP=$PWD/tmp XDG_CACHE_HOME=$PWD/cache CUDA_CACHE_PATH=$PWD/cache
mkdir -p tmp cache
export LOUP_CACHE_DIR=$(mktemp -d "$TMPDIR/plans.XXXXXX")
hostname -s; date
sha256sum "$1"
printf '%q ' "$@"; echo
ps -eo user,pcpu,etime,comm --sort=-pcpu | sed -n '1,15p'
for i in 1 2 3; do
    sleep .7
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
    gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.free,clocks.sm,power.draw,driver_version,name --format=csv,noheader,nounits)
    echo "$gpu"
    IFS=, read -r u m _ <<<"$gpu"
    [[ $u =~ ^[0-9]+$ && $m =~ ^[[:space:]]*[0-9]+$ ]] && ((u<90 && m>=${MIN_MB:-13000})) || exit 75
done
"$@"
nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv
