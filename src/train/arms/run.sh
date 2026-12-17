#!/usr/bin/env bash
set -euo pipefail
home=/mnt/homes/zwingel
base=$home/shell_water17
[[ $PWD == "$home"/loupi_arms17* ]]
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export SHELL_BIN=${SHELL_BIN:-$PWD/arms}
# Reuse the SHA-pinned parent runner for graph replay, SOAP, validation,
# contact signs and sanitizer. Preserve the three separated guard readings.
export TMPDIR=$PWD TEMP=$PWD TMP=$PWD CUDA_CACHE_PATH=$PWD/cache XDG_CACHE_HOME=$PWD/cache
[[ $(hostname -s) =~ ^(leto|leeloo|coraline)$ ]] || exit 75
if [[ $(hostname -s) == coraline && ${CORALINE:-0} != 1 ]]; then exit 75; fi
export COORDINATED=$(hostname -s)
if [[ $1 == audit ]]; then
    "$home/environments/loupdft/bin/python" probes.py "$2" fixtures
fi
source <(sed -e 's/shell_water17/loupi_arms17/g' -e 's/leeloo|trillian/leeloo|coraline/' \
    -e 's/leto|murphy/leto/' -e 's/sleep 1/sleep .7/' -e 's|"$py" contacts.py|"$py" /mnt/homes/zwingel/shell_water17/contacts.py|' \
    -e '/^    ablate)/i\    torque) run torque "$bin" dump "$ck" data/torque.xyz "$out/torque.tsv"; run analysis "$py" probes.py "$out" torque "$ck";;' \
    -e '/^        analyze dimer/i\        run probes "$bin" probes "$ck" "$tag.xyz"' \
    -e 's|run ablate "$py" ablate.py "$out" "$ck"|run ablate "$py" probes.py "$out" mask "$ck"|' \
    -e '/^    lock)/,/^    bulk|nve)/{ /^    bulk|nve)/!d; }' "$base/run.sh")
