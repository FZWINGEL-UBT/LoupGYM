#!/usr/bin/env bash
# NFS: copy *.py *.cuh features.cpp and the WSL-generated curvature.xyz,
# curvature_teacher.json, directions.npz, edge.bin here. CPU only on leto.
set -euo pipefail
cd /mnt/homes/zwingel/loupi_physics17
mkdir -p tmp cache
export TMPDIR=$PWD/tmp TMP=$PWD/tmp TEMP=$PWD/tmp XDG_CACHE_HOME=$PWD/cache
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=10 PYTHONPATH=../shell_probe17
g++ -fopenmp -O3 -march=native -std=c++17 -I../shell_probe17 -I../shell_probe17/base/loupt features.cpp -o features
../environments/loupdft/bin/python -u condition.py
