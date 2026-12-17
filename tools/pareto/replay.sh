#!/usr/bin/env bash
# Run inside the NFS lift directory with the original .loupt anchors. Each fit
# writes a new directory. The tag is also used as the name in the native logs.
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/* ]]
model=$1; tag=$2
case $model in
    sho)      args=(s12b12.loupt 120 .0013 42);;
    sharp)    args=(s12b09.loupt 100 .0012 42);;
    qmax)     args=(s12b09.loupt 100 .0012 42 --quad);;
    sweet)    args=(s14n12.loupt 125 .0014 42);;
    ten)      args=(s14n12.loupt 300 .0025 43);;
    trim)     args=(s14n12.loupt 125 .0014 42 --rc1 3.44);;
    edge|edge43|edge44)
        seed=${model#edge}
        args=(s12b12.loupt 120 .0013 "${seed:-42}" --rc1 3.7);;
    morebase) args=(s22n36.loupt 115 .0013 42);;
    lite)     args=(c16s_e512_s1/c16s_e512_s1.loupt 140 .0013 42);;
    morefast) args=(d1t_e480_s1/d1t_e480_s1.loupt 100 .0012 42);;
    quick|quick42|quick44)
        seed=${model#quick}
        args=(d1t_e480_s1/d1t_e480_s1.loupt 200 .0025 "${seed:-43}");;
    *) echo "Unknown model: $model" >&2; exit 2;;
esac
# Shape changes are deterministic. CUDA training reductions need not be bitwise
# reproducible, so verify the transfer and input hashes before launching it.
if [[ ${VERIFY_ONLY:-0} == 1 ]]; then
    tmp=$(mktemp -p "$PWD" init.XXXXXX)
    trap 'rm -f "$tmp"' EXIT
    python3 lift.py "${args[0]}" "$tmp" "${args[@]:4}"
    cmp "$tmp" "$tag/init.loupt"
    sha256sum --check "$tag/inputs.sha256"
else
    bash lift.sh more "$tag" "${args[@]}"
fi
