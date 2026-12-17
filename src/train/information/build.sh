#!/usr/bin/env bash
# Stage engine/{loupt,lrsk} from LoupMD-fasttiers/src/train and
# pareto/{sto/paired.cu,water/{conserve.cu,gradient.cu,gate.py,transfer.py}} from tools/.
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/* ]] || exit 2
arch=${1:-sm_89}
cuda=/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain
export PATH=$cuda/bin:$PATH TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1
d=obj-$arch
mkdir -p tmp "$d"
python3 generate.py
sha256sum engine/loupt/*.{cu,cuh,hpp} engine/lrsk/*.cuh pareto/sto/paired.cu pareto/water/*.{py,cu} generate.py pressure.cu freeze.py build.sh > "$d/sources"
flags=(-ccbin /usr/bin/g++ -O3 -std=c++17 -arch="$arch" --split-compile=2 -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc -Ibuild/loupt)
link=(-L"$cuda/lib" -lcublas)
compile() {
    local id=$1; shift
    nvcc "${flags[@]}" "$@" > "$d/$id.log" 2>&1 || { tail -25 "$d/$id.log"; return 1; }
}
parallel=()
if [[ ${2:-} == reuse ]]; then
    for n in {0..5}; do [[ -s $d/ws_$n.o ]]; done
else
    for n in {0..5}; do
        compile ws_$n -DLOUPT_WS_SPLIT -DLOUPT_WS_PART=$n -c build/loupt/loupt_ws_part.cu -o "$d/ws_$n.o" & parallel+=("$!")
    done
fi
compile l2 -DLOUPT_WS_SPLIT -DLOUPT_WS_PART=6 -c build/l2.cu -o "$d/l2.o" & parallel+=("$!")
compile pair -DLOUPT_NO_TC -DLOUPT_ENABLE_WS -DLOUPT_WS_SPLIT -c build/pair.cu -o "$d/pair.o" & parallel+=("$!")
if [[ $arch != sm_80 && ${2:-} != reuse ]]; then
    for check in conserve gradient; do
        compile "$check" -DLOUPT_F64 -DLOUPT_NO_TC "pareto/water/$check.cu" "${link[@]}" -o "$d/$check" & parallel+=("$!")
    done
    compile reference -DLOUPT_F64 -DLOUPT_NO_TC build/loupt/loupt.cu "${link[@]}" -o "$d/reference" & parallel+=("$!")
    compile pressure -DLOUPT_F64 -DLOUPT_NO_TC pressure.cu "${link[@]}" -o "$d/pressure" & parallel+=("$!")
    python3 freeze.py
    compile freeze -DLOUPT_NO_TC build/freeze.cu "${link[@]}" -o "$d/freeze" & parallel+=("$!")
fi
failed=0
for pid in "${parallel[@]}"; do wait "$pid" || failed=1; done
(( ! failed )) || exit 1
compile link "$d"/{pair,l2,ws_{0..5}}.o "${link[@]}" -o "$d/paired"
cuobjdump --dump-resource-usage "$d/paired" > "$d/resources"
if [[ ${2:-} != reuse ]]; then
    cuobjdump --dump-sass "$d/paired" | awk '/Function : /{k=$3} /HMMA\./{a[k]++} END{for(k in a) print k,a[k]}' > "$d/hmma"
fi
cuobjdump --dump-sass "$d/l2.o" | awk '/Function : /{k=$3} /LDG/{a[k]++} END{for(k in a) print k,a[k]}' > "$d/ldg"
grep -A1 -E 'k_i6_|k_ws_b2r_(gather|bwd)_f16' "$d/resources"
head -3 "$d/hmma"
sha256sum "$d/paired"
