#!/usr/bin/env bash
set -euo pipefail
home=/mnt/homes/zwingel
base=$home/shell_water17
src=$home/shell_exp17/src/train/shell
[[ $PWD == "$home"/loupi_arms17* ]]
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PATH=$home/benchmark-loup-20261112/prefix/toolchain/bin:$PATH LD_LIBRARY_PATH=$home/loupt_screen/lib
export TMPDIR=$PWD TEMP=$PWD TMP=$PWD CUDA_CACHE_PATH=$PWD/cache XDG_CACHE_HOME=$PWD/cache
py=$home/environments/loupdft/bin/python
if [[ ! -s stage.json ]]; then
    "$py" "$base/stage.py" "$home/loupt_screen/data/water" > stage.json
    "$py" "$base/contacts.py" pairs data/train_close.xyz > train_close.json
    cp "$base/rational.json" .
    ln -s "$home/loupi_physics17/dimers_teacher.xyz" data/torque.xyz
fi
bin=${1:-arms}
work=$PWD/$bin.build
mkdir "$work"
export TMPDIR=$work TEMP=$work TMP=$work
python3 "$src/generate.py" "$work"
python3 "$base/rational.py" "$work" rational.json
python3 "$base/radial.py" "$work" "$src"
python3 generate.py "$work" "$src"
if [[ ${REFINE:-0} == 1 ]]; then python3 refine.py "$work"
elif [[ ${REFINE:-0} == 2 ]]; then python3 annulus.py "$work"; fi
include=$home/border17/engine/loupt
arch=()
for a in ${ARCHS:-80 86 89}; do arch+=("-gencode=arch=compute_$a,code=sm_$a"); done
nvcc --version
nvcc -O3 -std=c++17 --default-stream per-thread -t 3 --split-compile=6 "${arch[@]}" \
    -I"$src" -I"$src/../.." -I"$include" -I"$src/../../../tools/pareto/shell_oracle" \
    -Xcompiler=-fopenmp,-static-libstdc++,-static-libgcc -lineinfo -Xptxas=-v "$work/main.cu" -o "$bin"
sha256sum "$bin" "$work"/*.{cu,cuh} "$src"/*.{cuh,py,sh} "$src/../lrsk/lrsk_full_soap.cuh" \
    "$src/../../gpu_api.hpp" "$src/../../gpu_compat.cuh" "$include/loupt_host.hpp" \
    "$src/../../../tools/pareto/shell_oracle/shell_response.cuh" "$base"/{rational,radial,stage,contacts}.py \
    generate.py probe.cuh build.sh rational.json data/{train_aug,valid,torque}.xyz > "$bin.sha256"
if [[ ${REFINE:-0} != 0 ]]; then sha256sum refine.py control.cuh >> "$bin.sha256"; fi
if [[ ${REFINE:-0} == 2 ]]; then sha256sum annulus.py >> "$bin.sha256"; fi
