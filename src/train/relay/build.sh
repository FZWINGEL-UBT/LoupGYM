#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${LOUPT_INCLUDE:=../../../../LoupMD-fasttiers/src/train/loupt}"
: "${NVCC:=nvcc}"
"$NVCC" -O3 -std=c++17 --default-stream per-thread -arch="${ARCH:-sm_89}" -I../.. -I"$LOUPT_INCLUDE" -Xcompiler=-fopenmp,-static-libstdc++,-static-libgcc -lineinfo -Xptxas=-v main.cu -o "${1:-relay}"
