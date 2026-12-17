#!/usr/bin/env bash
# Place these scripts in an empty bend/ on a restored NFS snapshot.
# Parent data, binaries and reconstructed coordinates are read-only inputs.
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/loupr17/bend ]]
for f in train_close.json data lower lower-log rewind256;do ln -s "../$f" "$f";done
bash run.sh stage
for seed in 42 44;do
    for arm in replay bent;do bash run.sh fit "$arm" "$seed";done
done
for arm in replay bent;do
    for job in audit rescue nve thermal;do bash run.sh "$job" "$arm" 42;done
done
bash run.sh collect
