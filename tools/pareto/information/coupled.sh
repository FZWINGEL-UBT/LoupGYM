#!/usr/bin/env bash
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/loupi_oracle17 ]]
r=/mnt/homes/zwingel
export TMPDIR=$PWD/cache CUDA_CACHE_PATH=$PWD/cache XDG_CACHE_HOME=$PWD/cache LOUP_CACHE_DIR=$PWD/cache PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LD_LIBRARY_PATH=$r/loupt_screen/lib
export PATH=$r/benchmark-loup-20261112/prefix/toolchain/bin:$PATH
py=$r/environments/loupdft/bin/python
cp=$r/loupi_kit17/inputs/water_s23n05w_original.loupt
case $1 in
 build)
    "$py" couple.py
    nvcc -O3 -std=c++17 -arch=sm_86 --split-compile=6 -DLOUPT_F64 -DLOUPT_NO_TC -Ibase/loupt coupled.cu -lcublas -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc -o coupled;;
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
    ./coupled "$cp" ../loupt_screen/data/water/valid.xyz cvalid
    ./coupled "$cp" fd.xyz cfd;;
 analyse)
    "$py" coupled_score.py
    sha256sum couple.py coupled.sh band_vjp.cuh coupled.cu coupled.plan coupled_score.py coupled*.csv coupled_checks.json ../loupi_arms17/{frozen.json,candidate-fields.npz} > coupled.sha256;;
 *) exit 2;;
esac
