#!/usr/bin/env bash
# Place the LoupMD-fasttiers src/train/{loupt,lrsk/lrsk_full_soap.cuh} snapshot under engine/.
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/* ]]
export TMPDIR=$PWD LOUPT_OBJ_CACHE=$PWD/objects ARCH=sm_89 JOBS=16
export NVCC=/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain/bin/nvcc
export PATH=${NVCC%/*}:$PATH
if [[ ${1:-} == fp64 ]]; then
    bash engine/loupt/build.sh train trained_fd -DLOUPT_F64 -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc
    sha256sum trained_fd > fd.sha256
    exit 0
fi
mkdir -p engine/pair
ln -sf "$PWD"/engine/loupt/{*.cuh,*.hpp,loupt_ws_part.cu,build.sh} engine/pair/
ln -sf "$PWD/paired.cu" engine/pair/loupt.cu
sha256sum engine/loupt/{*.cu,*.cuh,*.hpp,build.sh} engine/lrsk/lrsk_full_soap.cuh paired.cu > build.sha256
bash engine/pair/build.sh ws paired -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc
sha256sum paired >> build.sha256
cuobjdump --dump-resource-usage paired > registers.log
