#!/usr/bin/env bash
# NFS cwd shell_water17; rational.json comes from core.py, not a heldout fit.
set -euo pipefail
home=/mnt/homes/zwingel
[[ $PWD == "$home"/shell_water17 || $PWD == "$home"/shell_water17/* ]]
src=${SHELL_SRC:-$home/shell_exp17/src/train/shell}
# Pin the shared v4 implementation. Reject changes before editing the private copy.
(cd "$src" && printf '%s\n' \
  '0dd9740eb9593738592e7562b3ba0509910c2dace1a4c8dd23663c6e423d0cf7  generate.py' \
  '0fcd335599e926b24c1fbb8e19ea83ee33f0dc6fd0db6b69ff1f255cba62d56d  response.cuh' \
  'bce3a19e10e758a22f4a2f77f7c3e076222fe3c2653feebbb265fed8a55f51cd  schedule.cuh' \
  '05cfc32a94f442b91c500aac817338f96ba9277adc07670d79af5d25793762d9  audit.cuh' \
  'bc690cfda22cae52d38f1275fe48f9267254641233bf98e91b70031a4f3b1da2  diagnostics.cuh' \
  '814c8b8701477837bfe16da1757f38f1a5d3828d2ca01bdd9c313512daad4c9c  lists.cuh' | sha256sum --check)
include=${LOUPT_INCLUDE:-$home/border17/engine/loupt}
export PATH=$home/benchmark-loup-20261112/prefix/toolchain/bin:$PATH LD_LIBRARY_PATH=$home/loupt_screen/lib
out=$PWD/${1:-guard}
work=$out.build
mkdir "$work"
export TMPDIR=$work TEMP=$work TMP=$work CUDA_CACHE_PATH=$work/cache XDG_CACHE_HOME=$work/cache
export PYTHONDONTWRITEBYTECODE=1
python3 "$src/generate.py" "$work"
python3 rational.py "$work" rational.json
if [[ ${RADIAL:-0} == 1 ]]; then python3 radial.py "$work" "$src"; fi
arch=()
for a in ${ARCHS:-86 89}; do arch+=("-gencode=arch=compute_$a,code=sm_$a"); done
nvcc -O3 -std=c++17 --default-stream per-thread -t 2 --split-compile=6 "${arch[@]}" \
    -I"$src" -I"$src/../.." -I"$include" -I"$src/../../../tools/pareto/shell_oracle" \
    -Xcompiler=-fopenmp,-static-libstdc++,-static-libgcc -lineinfo -Xptxas=-v "$work/main.cu" -o "$out"
sha256sum "$out" "$work"/*.{cu,cuh} "$src"/*.{cuh,py,sh} "$src/../lrsk/lrsk_full_soap.cuh" \
    "$src/../../gpu_api.hpp" "$src/../../gpu_compat.cuh" "$include/loupt_host.hpp" \
    "$src/../../../tools/pareto/shell_oracle/shell_response.cuh" rational.py radial.py rational.json > "$out.sha256"
