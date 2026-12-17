#!/usr/bin/env bash
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/loupr_support17 ]]
mkdir -p cache
export TMPDIR=$PWD/cache XDG_CACHE_HOME=$PWD/cache PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/mnt/homes/zwingel/environments/loupdft/bin/python
case $1 in
 prepare)
   g++ -O3 -march=native -std=c++17 -fPIC -shared census.cpp -o cache/census.so
   "$py" prepare.py;;
 toy) "$py" score.py toy;;
 score)
   "$py" score.py score
   sha256sum run.sh census.cpp prepare.py score.py design.json counts.csv pairs.csv draws.csv receipt.json > receipt.sha256;;
 *) exit 2;;
esac
