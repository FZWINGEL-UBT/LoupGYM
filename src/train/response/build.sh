#!/usr/bin/env bash
set -euo pipefail
home=/mnt/homes/zwingel
base=$home/shell_water17
src=$home/shell_exp17/src/train/shell
[[ $PWD == "$home"/loupr17* ]]
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PATH=$home/benchmark-loup-20261112/prefix/toolchain/bin:$PATH LD_LIBRARY_PATH=$home/loupt_screen/lib
export TMPDIR=$PWD TEMP=$PWD TMP=$PWD CUDA_CACHE_PATH=$PWD/cache XDG_CACHE_HOME=$PWD/cache
py=$home/environments/loupdft/bin/python
if [[ ! -s stage.json ]]; then
    "$py" "$base/stage.py" "$home/loupt_screen/data/water" > stage.json
    "$py" "$base/contacts.py" pairs data/train_close.xyz > train_close.json
    cp "$base/rational.json" .
fi
bin=${1:-response}
work=$PWD/$bin.build
mkdir "$work"
export TMPDIR=$work TEMP=$work TMP=$work
python3 "$src/generate.py" "$work"
python3 "$base/rational.py" "$work" rational.json
python3 train.py "$work" "$src"
cp bridge.cuh schedule.cuh "$work/"
include=$home/border17/engine/loupt
arch=()
for a in ${ARCHS:-89}; do arch+=("-gencode=arch=compute_$a,code=sm_$a"); done
nvcc --version
nvcc -O3 -std=c++17 --default-stream per-thread -t 3 --split-compile=6 "${arch[@]}" \
    -I"$src" -I"$src/../.." -I"$include" -Xcompiler=-fopenmp,-static-libstdc++,-static-libgcc \
    -lineinfo -Xptxas=-v "$work/main.cu" -o "$bin"
sha256sum "$bin" "$work"/*.{cu,cuh} "$src"/*.{cuh,py,sh} "$src/../lrsk/lrsk_full_soap.cuh" \
    "$src/../../gpu_api.hpp" "$src/../../gpu_compat.cuh" "$include/loupt_host.hpp" \
    "$base"/{rational,stage,contacts}.py production.py train.py bridge.cuh schedule.cuh build.sh rational.json data/{train_aug,valid}.xyz > "$bin.sha256"
cuobjdump --dump-resource-usage "$bin" > "$bin.resources"
cuobjdump --dump-sass "$bin" | awk '/Function : /{fn=$3} /LDG|STG|LDL|STL|FFMA/{if(fn ~ /(central|moments|finish|site)/){for(i=1;i<=NF;i++)if($i~/^(LDG|STG|LDL|STL|FFMA)/)n[fn" "$i]++}}END{for(k in n)print k,n[k]}' > "$bin.sass"
