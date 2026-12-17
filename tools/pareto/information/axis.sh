#!/usr/bin/env bash
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/loupi_oracle17 && $(hostname -s) == leto ]]
export TMPDIR=$PWD/cache XDG_CACHE_HOME=$PWD/cache PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12
case $1 in
 build)
    g++ -O3 -march=native -ffp-contract=fast -std=c++17 -fopenmp -Ibase/loupt -Wall -Wextra axis.cpp -o axis
    ./axis | tee axes.fd;;
 fit)
    ../environments/loupdft/bin/python axis_fit.py
    sha256sum axis.cpp axis_fit.py axis.sh axes.* train.original valid.original ../shell_probe17/water.{train,valid} ../loupi_physics17/{dimers_teacher.xyz,water.bin,compactP.bin} > axis.sha256;;
 *) exit 2;;
esac
