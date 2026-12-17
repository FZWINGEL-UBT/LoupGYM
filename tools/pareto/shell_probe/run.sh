#!/usr/bin/env bash
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/shell_probe17 ]]
export TMPDIR=$PWD LOUP_CACHE_DIR=$PWD/cache CUDA_CACHE_PATH=$PWD/cache XDG_CACHE_HOME=$PWD/cache PYTHONDONTWRITEBYTECODE=1
mkdir -p cache
r=/mnt/homes/zwingel
data=$r/loupt_screen/data
sto=$r/pareto_dec17/relay/lift/edge/edge.loupt
water=$r/pareto_dec17/water/compactP/compactP.loupt
export LD_LIBRARY_PATH=$r/loupt_screen/lib
export NVCC=$r/benchmark-loup-20261112/prefix/toolchain/bin/nvcc
export PATH=${NVCC%/*}:$PATH
case $1 in
    buildref)
        sha256sum base/loupt/*.{hpp,cuh,cu} base/lrsk/lrsk_full_soap.cuh reference.cu > native.sha256
        "$NVCC" -O3 -std=c++17 -arch=sm_86 --split-compile=6 -DLOUPT_F64 -DLOUPT_NO_TC -Ibase/loupt reference.cu -lcublas -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc -o reference;;
    dump)
        [[ $(hostname -s) =~ ^(coraline|murphy|leto)$ ]]
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
        for i in 1 2 3; do
            sleep 1
            line=$(nvidia-smi --query-gpu=utilization.gpu,memory.free,clocks.sm,power.draw --format=csv,noheader,nounits)
            echo "$line"
            IFS=, read -r u m _ <<<"$line"
            (( u < 90 && m >= 10000 )) || exit 75
        done
        sha256sum reference "$sto" "$water" "$data"/sto/{train,valid}.xyz "$data"/water/{train_aug,valid}.xyz > targets.sha256
        ./reference "$sto" "$data/sto/train.xyz" sto.train
        ./reference "$sto" "$data/sto/valid.xyz" sto.valid
        ./reference "$water" "$data/water/train_aug.xyz" water.train
        ./reference "$water" "$data/water/valid.xyz" water.valid
        sha256sum {water,sto}.{train,valid} >> targets.sha256;;
    build)
        blas=$r/environments/loupdft/lib/python3.10/site-packages/scipy.libs
        g++ -O3 -march=native -ffp-contract=fast -std=c++17 -fopenmp -Ibase/loupt -Wall -Wextra probe.cpp "$blas"/libscipy_openblas-*.so -Wl,-rpath,"$blas" -o probe;;
    probe)
        [[ $(hostname -s) == leto ]]
        export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16
        ./probe sto "$data/sto/train.xyz" "$data/sto/valid.xyz"
        ./probe water "$data/water/train_aug.xyz" "$data/water/valid.xyz";;
    *) exit 2;;
esac
