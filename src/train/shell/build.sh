#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
: "${LOUPT_INCLUDE:=$src/../../../../LoupMD-fasttiers/src/train/loupt}"
: "${NVCC:=nvcc}"
: "${ARCHS:=80 86 89}"
out=${1:-shell}
work=$(realpath -m "$out.build")
mkdir -p "$work"
export TMPDIR=$work
python3 "$src/generate.py" "$work"
arch=()
for a in $ARCHS; do arch+=("-gencode=arch=compute_$a,code=sm_$a"); done
"$NVCC" -O3 -std=c++17 --default-stream per-thread -t 3 --split-compile=6 "${arch[@]}" \
    -I"$src" -I"$src/../.." -I"$LOUPT_INCLUDE" -I"$src/../../../tools/pareto/shell_oracle" \
    -Xcompiler=-fopenmp,-static-libstdc++,-static-libgcc -lineinfo -Xptxas=-v "$work/main.cu" -o "$out"
sha256sum "$out" "$work"/*.{cu,cuh} "$src"/*.{cuh,py,sh} "$src/../lrsk/lrsk_full_soap.cuh" "$src/../../gpu_api.hpp" "$src/../../gpu_compat.cuh" "$LOUPT_INCLUDE/loupt_host.hpp" "$src/../../../tools/pareto/shell_oracle/shell_response.cuh"
