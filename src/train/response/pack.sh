#!/usr/bin/env bash
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/loupr17* ]]
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR=$PWD TMP=$PWD TEMP=$PWD
bash replay.sh collect
/mnt/homes/zwingel/environments/loupdft/bin/python verify.py
runs=()
for done in */done; do runs+=("${done%/done}");done
tar czf raw-logs.tar.gz --exclude='*.tsv*' --exclude='*.xyz' --exclude='*/shell' --exclude='*/model.shl' --exclude='*/cache' --exclude='*/plans' guards "${runs[@]}" *.compile *.sass *.resources response.sha256 short.sha256 inner.sha256
tar czf source.tar.gz *.py *.cuh *.sh *_scale rational.json stage.json
tar czf witness.tar.gz trace2/{frames.xyz,steps.tsv} rewind*/{forward,reverse}/{frames.xyz,steps.tsv,start.xyz} rescue-*/*/{frames.xyz,steps.tsv}
sha256sum raw-logs.tar.gz source.tar.gz witness.tar.gz receipt.json weights.zip > archives.sha256
cat archives.sha256
