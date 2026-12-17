#!/usr/bin/env bash
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/* ]] || exit 2
export TMPDIR=$PWD
src=/mnt/homes/zwingel/loupt_screen/src_fmr3/loupt
cuda=/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain
nvcc=$cuda/bin/nvcc
arch=${1:-sm_89}
mkdir -p obj
sha256sum "$src"/*.{cu,cuh,hpp} "$src"/../lrsk/*.cuh series.cpp > obj/source.sha256
"$nvcc" --version
flags=(-ccbin /usr/bin/g++ -O3 -std=c++17 -arch="$arch" --split-compile=2 -DLOUPT_WS_SPLIT -c)
pids=()
for part in {0..6}; do
    "$nvcc" "${flags[@]}" -DLOUPT_WS_PART=$part "$src/loupt_ws_part.cu" -o obj/ws_$part.o > obj/ws_$part.log 2>&1 &
    pids+=("$!")
done
"$nvcc" "${flags[@]}" -DLOUPT_NO_TC -DLOUPT_ENABLE_WS -Dmain=loupt_main "$src/loupt.cu" -o obj/main.o > obj/main.log 2>&1 &
pids+=("$!")
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then grep -m1 -i error obj/*.log; exit 1; fi
"$nvcc" -ccbin /usr/bin/g++ -std=c++17 -arch="$arch" series.cpp obj/main.o obj/ws_*.o -L"$cuda/lib" -lcublas -o series
"$cuda/bin/cuobjdump" --dump-resource-usage series > obj/resources.txt
for check in conserve gradient; do
    "$nvcc" -ccbin /usr/bin/g++ -O3 -std=c++17 -arch="$arch" --split-compile=6 \
        -DLOUPT_F64 -DLOUPT_NO_TC -I"$src" "$check.cu" -L"$cuda/lib" -lcublas -o "$check"
done
sha256sum series conserve gradient
