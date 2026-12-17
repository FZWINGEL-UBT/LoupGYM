#!/usr/bin/env bash
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/loupi_oracle17 ]]
r=/mnt/homes/zwingel
export TMPDIR=$PWD/cache CUDA_CACHE_PATH=$PWD/cache XDG_CACHE_HOME=$PWD/cache LOUP_CACHE_DIR=$PWD/cache PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LD_LIBRARY_PATH=$r/loupt_screen/lib
py=$r/environments/loupdft/bin/python
cp=$r/loupi_kit17/inputs/water_s23n05w_original.loupt
case $1 in
 prepare)
    grep -E 'water_s23n05w_original|water/valid.xyz' inputs.sha256 | sha256sum -c -
    "$py" valid_fields.py prepare;;
 export)
    [[ $(hostname -s) == "${RESERVED_GPU:?requires a reserved GPU host}" ]]
    for k in 1 2 3;do
        sleep 1
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
        line=$(nvidia-smi --query-gpu=utilization.gpu,memory.free,clocks.sm,power.draw --format=csv,noheader,nounits)
        echo "$line"
        IFS=, read -r u m _ <<<"$line"
        (( u < 90 && m >= 8500 )) || exit 75
    done
    ./eval "$cp" validation_only.xyz validation_only validation_only.plan
    "$py" valid_fields.py export
    sha256sum valid_fields.{py,sh} validation_only.plan valid_{dir,outer,pair,outer_jvp,pair_jvp}.npy > valid_fields.sha256;;
 *) exit 2;;
esac
