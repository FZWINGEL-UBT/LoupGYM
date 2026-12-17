#!/usr/bin/env bash
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/loupi_oracle17 ]]
r=/mnt/homes/zwingel
export TMPDIR=$PWD/cache CUDA_CACHE_PATH=$PWD/cache XDG_CACHE_HOME=$PWD/cache LOUP_CACHE_DIR=$PWD/cache PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p cache
export LD_LIBRARY_PATH=$r/loupt_screen/lib
export PATH=$r/benchmark-loup-20261112/prefix/toolchain/bin:$PATH
py=$r/environments/loupdft/bin/python
cp=$r/loupi_kit17/inputs/water_s23n05w_original.loupt
water=$r/loupt_screen/data/water
guard(){
    [[ $(hostname -s) == "${RESERVED_GPU:-coraline}" ]]
    for k in 1 2 3;do
        sleep 1
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
        line=$(nvidia-smi --query-gpu=utilization.gpu,memory.free,clocks.sm,power.draw --format=csv,noheader,nounits)
        echo "$line"
        IFS=, read -r u m _ <<<"$line"
        (( u < 90 && m >= 8500 )) || exit 75
    done
}
case $1 in
 build)
    "$py" patch.py
    nvcc -O3 -std=c++17 -arch=sm_86 --split-compile=6 -DLOUPT_F64 -DLOUPT_NO_TC -Ibase/loupt eval.cu -lcublas -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc -o eval;;
 prepare)
    gzip -dc ../loupi_kit17/inputs/fresh96637.xyz.gz >fresh.xyz
    sha256sum "$cp" "$water/train_aug.xyz" "$water/valid.xyz" fresh.xyz base/loupt/loupt.cu ../shell_probe17/water.valid > inputs.sha256
    "$py" study.py prepare;;
 scan)
    guard
    ./eval "$cp" "$water/train_aug.xyz" train scan.plan
    "$py" study.py fit;;
 score)
    guard
    ./eval "$cp" "$water/valid.xyz" valid score.plan
    ./eval "$cp" fresh.xyz fresh score.plan
    ./eval "$cp" fd.xyz fd fd.plan;;
 analysis) "$py" study.py "$1";;
 external) "$py" external.py;;
 *) exit 2;;
esac
