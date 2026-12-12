#!/usr/bin/env bash
# Inside the CUDA Rocky Linux 8 build image (started by tools/release/build_wheel.sh):
# builds the 6-arch CUDA training libraries, bundles any Stage-1 ROCm/HIP libraries mounted at /hip_libs,
# assembles the manylinux_2_28_x86_64 wheel, and verifies ELF targets, symbol versions, size, and metadata.
set -euo pipefail
set +u; source /opt/rh/gcc-toolset-13/enable; set -u
export PATH=/usr/local/cuda/bin:$PATH
echo "nvcc $(nvcc --version | grep -o 'V[0-9][0-9.]*'), g++ $(g++ -dumpfullversion), glibc $(ldd --version | head -1 | grep -o '[0-9.]*$'), $(python3.11 --version)"

archs=()
if [ -n "${WHEEL_ARCHS:-}" ]; then archs=("WHEEL_ARCHS=$WHEEL_ARCHS"); else unset WHEEL_ARCHS; fi
start=$(date +%s)
make -j"${LOUPGYM_WHEEL_JOBS:-6}" wheel-train-libs "${archs[@]}" > build-lib.log 2>&1 || { tail -40 build-lib.log; exit 1; }
echo "CUDA training libraries built in $(( $(date +%s) - start )) s"

gym=loupgym/_lib
train_libs=(libloupstrain.so libloup_lrsk_full_train_v3.so libloupmd_ft.so)
mkdir -p "$gym"
for name in "${train_libs[@]}"; do
    cp "build/wheel/$name" "$gym/$name"
done

has_hip=0
if [ -f /hip_libs/libloupstrain.so ]; then
    mkdir -p "$gym/hip"
    for name in "${train_libs[@]}"; do
        [ -f "/hip_libs/$name" ] || { echo "missing /hip_libs/$name" >&2; exit 1; }
        cp "/hip_libs/$name" "$gym/hip/$name"
    done
    has_hip=1
fi

python3.11 -m build --wheel --no-isolation --outdir dist . > build-wheel.log 2>&1 || { tail -30 build-wheel.log; exit 1; }
python3.11 -m wheel tags --platform-tag manylinux_2_28_x86_64 --remove dist/*.whl > /dev/null
wheel=$(ls dist/*.whl)
echo "wheel $(basename "$wheel"), $(stat -c %s "$wheel") bytes"

max_bytes=${LOUPGYM_WHEEL_MAX_BYTES:-100000000}
if [ "$(stat -c %s "$wheel")" -gt "$max_bytes" ]; then
    echo "error: wheel exceeds $max_bytes bytes (PyPI per-file limit)" >&2
    exit 1
fi

# Verify all 6 CUDA architectures in every shipped CUDA .so
for so in "${train_libs[@]/#/$gym/}"; do
    for arch in ${WHEEL_ARCHS:-80 86 89 90 100 120}; do
        count=$(cuobjdump -lelf "$so" | grep -c "sm_$arch" || true)
        echo "sm_$arch: $count ELF images in $(basename "$so")"
        [ "$count" -gt 0 ] || { echo "no code for sm_$arch in $so" >&2; exit 1; }
    done
done

# Verify manylinux_2_28 symbol versions (all 6 .so files), AMD fatbin targets, wheel layout, and metadata
hip_args=()
if [ "$has_hip" -eq 1 ]; then
    hip_args=("${train_libs[@]/#/$gym/hip/}")
fi
python3.11 - "$wheel" "$has_hip" "${HIP_ARCH:-gfx90a,gfx942,gfx1100}" "${train_libs[@]/#/$gym/}" "${hip_args[@]}" <<'PY'
import os
import re
import subprocess
import sys
import zipfile

wheel = sys.argv[1]
has_hip = sys.argv[2] == "1"
hip_arches = [a.strip() for a in sys.argv[3].replace(",", " ").split() if a.strip()]
libs = sys.argv[4:]

limits = {"GLIBC": (2, 28), "GLIBCXX": (3, 4, 25), "CXXABI": (1, 3, 11)}
for lib in libs:
    table = subprocess.run(["objdump", "-T", lib], capture_output=True, text=True, check=True).stdout
    worst = {}
    for family, version in re.findall(r"\b(GLIBC|GLIBCXX|CXXABI)_([0-9.]+)", table):
        worst[family] = max(worst.get(family, ()), tuple(int(part) for part in version.split(".")))
    is_hip = "/hip/" in lib.replace("\\", "/")
    tag = "HIP" if is_hip else "CUDA"
    print(f"{os.path.basename(lib)} ({tag}), {os.path.getsize(lib)} bytes:")
    for family, limit in limits.items():
        found = worst.get(family, ())
        print(f"  {family}: needs up to {'.'.join(map(str, found)) or 'nothing'}, manylinux_2_28 allows {'.'.join(map(str, limit))}")
        if found > limit:
            sys.exit(f"{lib} needs {family}_{'.'.join(map(str, found))}")
    pout = subprocess.run(["objdump", "-p", lib], capture_output=True, text=True, check=True).stdout
    needed = re.findall(r"NEEDED\s+(\S+)", pout)
    print("  needs:", " ".join(needed))
    if is_hip:
        runpaths = re.findall(r"(?:RUNPATH|RPATH)\s+(\S+)", pout)
        print("  runpath:", " ".join(runpaths) or "none")
        for rp in runpaths:
            if "/opt/rocm-" in rp:
                sys.exit(f"version-pinned ROCm path leaked into RUNPATH of {lib}: {rp}")
        data = open(lib, "rb").read()
        for arch in hip_arches:
            needle = f"amdgcn-amd-amdhsa--{arch}".encode()
            cnt = data.count(needle)
            print(f"  {arch}: {cnt} fatbin entries")
            if cnt == 0:
                sys.exit(f"no {arch} code object in {lib}")

names = zipfile.ZipFile(wheel).namelist()
must = [
    "loupgym/__init__.py",
    "loupgym/cli/__init__.py",
    "loupgym/_lib/libloupstrain.so",
    "loupgym/_lib/libloup_lrsk_full_train_v3.so",
    "loupgym/_lib/libloupmd_ft.so",
    "loupgym/fasttrain/recipes/fast40.json",
    "loupgym/distill/water_train.sh",
]
if has_hip:
    must += [
        "loupgym/_lib/hip/libloupstrain.so",
        "loupgym/_lib/hip/libloup_lrsk_full_train_v3.so",
        "loupgym/_lib/hip/libloupmd_ft.so",
    ]
missing = [name for name in must if name not in names]
stray = [name for name in names if name.startswith(("tests/", "tools/", "src/", "include/", "docs/"))]
print(f"{len(names)} files in the wheel; missing: {missing or 'none'}; outside the package: {stray or 'none'}")
if missing or stray:
    sys.exit("the wheel's contents are not as planned")

meta = zipfile.ZipFile(wheel).read(next(n for n in names if n.endswith(".dist-info/METADATA"))).decode()
tags = zipfile.ZipFile(wheel).read(next(n for n in names if n.endswith(".dist-info/WHEEL"))).decode()
recipes = sorted(n for n in names if n.startswith("loupgym/fasttrain/recipes/"))
print(f"{len(recipes)} training recipes, {sum(n.startswith('loupgym/') and n.endswith('.py') for n in names)} loupgym modules")
print(" | ".join(line for line in meta.splitlines() if line.startswith(("Name:", "Version:", "Requires-Dist:"))))
print(" | ".join(line for line in tags.splitlines() if line.startswith(("Tag:", "Root-Is-Purelib:"))))
PY

echo "--- twine check --strict"
python3.11 -m twine check --strict "$wheel"
echo "--- auditwheel show (CUDA/ROCm runtime libraries are provided externally, not bundled)"
python3.11 -m auditwheel show "$wheel" 2>&1 | sed -n 1,25p || true
