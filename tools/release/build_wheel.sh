#!/usr/bin/env bash
# The LoupGYM wheel: three native training libraries (libloupstrain.so, libloup_lrsk_full_train_v3.so,
# libloupmd_ft.so) built for 6 NVIDIA CUDA architectures (8.0, 8.6, 8.9, 9.0, 10.0, 12.0) AND 3 AMD ROCm/HIP
# architectures (gfx90a, gfx942, gfx1100) on Rocky Linux 8 (glibc 2.28), tagged py3-none-manylinux_2_28_x86_64.
#
#   tools/release/build_wheel.sh [OUT_DIR]          the wheel lands in OUT_DIR (default: dist/)
#
# The tree that is built is `git archive` of a commit: nothing uncommitted is in the wheel.
#   LOUPGYM_WHEEL_REF        the commit (default HEAD)
#   LOUPGYM_WHEEL_IMAGE      CUDA build image (default loupmd-wheel-build:cuda13.3.0-rocky8)
#   LOUPGYM_WHEEL_HIP_IMAGE  ROCm build image (default loupmd-wheel-build:rocm7.2.4-rocky8)
#   LOUPGYM_WHEEL_ARCHS      CUDA compute capabilities (default: all six)
#   LOUPGYM_WHEEL_HIP_ARCH   ROCm target architectures (default: gfx90a,gfx942,gfx1100)
#   LOUPGYM_WHEEL_SKIP_HIP   set to 1 to skip Stage 1 ROCm build (CUDA-only wheel)
#   LOUPGYM_WHEEL_JOBS       parallel make jobs (default 6)
#   LOUPGYM_WHEEL_MAX_BYTES  maximum wheel size in bytes (default 100000000, PyPI's limit per file)
#   DOCKER                   docker command (default docker)
# Needs docker and git; neither a GPU nor CUDA/ROCm toolkits on the host. Runs in Git Bash on Windows too.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
if command -v cygpath > /dev/null 2>&1; then root=$(cygpath -m "$root"); fi
out=${1:-$root/dist}
ref=${LOUPGYM_WHEEL_REF:-${LOUPMD_WHEEL_REF:-HEAD}}
image=${LOUPGYM_WHEEL_IMAGE:-${LOUPMD_WHEEL_IMAGE:-loupmd-wheel-build:cuda13.3.0-rocky8}}
hip_image=${LOUPGYM_WHEEL_HIP_IMAGE:-${LOUPMD_WHEEL_HIP_IMAGE:-loupmd-wheel-build:rocm7.2.4-rocky8}}
hip_arch=${LOUPGYM_WHEEL_HIP_ARCH:-${LOUPMD_WHEEL_HIP_ARCH:-gfx90a,gfx942,gfx1100}}
skip_hip=${LOUPGYM_WHEEL_SKIP_HIP:-${LOUPMD_WHEEL_SKIP_HIP:-0}}
jobs=${LOUPGYM_WHEEL_JOBS:-${LOUPMD_WHEEL_JOBS:-6}}
max_bytes=${LOUPGYM_WHEEL_MAX_BYTES:-${LOUPMD_WHEEL_MAX_BYTES:-}}
cuda_archs=${LOUPGYM_WHEEL_ARCHS:-${LOUPMD_WHEEL_ARCHS:-}}
docker=${DOCKER:-docker}

export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
native() { if command -v cygpath > /dev/null 2>&1; then cygpath -w "$1"; else printf '%s' "$1"; fi; }

commit=$(git -C "$root" rev-parse --verify "$ref^{commit}")
echo "building the LoupGYM wheel of $commit"

hip_name=loupgym-wheel-hip-$$
cuda_name=loupgym-wheel-cuda-$$
hip_stage=$(mktemp -d "${TMPDIR:-/tmp}/loupgym-hip-libs-XXXXXX")
if command -v cygpath > /dev/null 2>&1; then hip_stage_m=$(cygpath -m "$hip_stage"); else hip_stage_m=$hip_stage; fi
cleanup() {
    "$docker" rm -f "$hip_name" "$cuda_name" > /dev/null 2>&1 || true
    rm -rf "$hip_stage" || true
}
trap cleanup EXIT

# Stage 1: build 3-arch AMD ROCm/HIP training libraries on Rocky Linux 8
hip_mount=()
if [ "$skip_hip" != "1" ]; then
    if ! "$docker" image inspect "$hip_image" > /dev/null 2>&1; then
        echo "building ROCm wheel image $hip_image"
        "$docker" build -q -t "$hip_image" -f "$(native "$here/Dockerfile.wheel-rocm")" "$(native "$here")" > /dev/null
    fi
    echo "--- Stage 1: ROCm/HIP ($hip_arch) in $hip_image"
    git -C "$root" archive --format=tar "$commit" | "$docker" run -i --name "$hip_name" \
        -e LOUPGYM_WHEEL_JOBS="$jobs" -e HIP_ARCH="$hip_arch" "$hip_image" \
        bash -euo pipefail -c '
mkdir -p /work && tar -x -C /work && cd /work
echo "hipcc $(hipcc --version | head -1), glibc $(ldd --version | head -1 | grep -o "[0-9.]*$"), $(python3.11 --version)"
start=$(date +%s)
make -j"${LOUPGYM_WHEEL_JOBS:-6}" GPU=hip HIP_ARCH="${HIP_ARCH:-gfx90a,gfx942,gfx1100}" wheel-hip-train-libs > build-hip.log 2>&1 || { tail -40 build-hip.log; exit 1; }
echo "HIP training libraries built in $(( $(date +%s) - start )) s"
python3.11 - "$HIP_ARCH" build/wheel-hip/libloupstrain.so build/wheel-hip/libloup_lrsk_full_train_v3.so build/wheel-hip/libloupmd_ft.so <<"PY"
import os, re, subprocess, sys
arches = [a.strip() for a in sys.argv[1].replace(",", " ").split() if a.strip()]
limits = {"GLIBC": (2, 28), "GLIBCXX": (3, 4, 25), "CXXABI": (1, 3, 11)}
for lib in sys.argv[2:]:
    table = subprocess.run(["objdump", "-T", lib], capture_output=True, text=True, check=True).stdout
    worst = {}
    for family, version in re.findall(r"\b(GLIBC|GLIBCXX|CXXABI)_([0-9.]+)", table):
        worst[family] = max(worst.get(family, ()), tuple(int(p) for p in version.split(".")))
    data = open(lib, "rb").read()
    print(f"{os.path.basename(lib)} (HIP), {len(data)} bytes:")
    for family, limit in limits.items():
        found = worst.get(family, ())
        found_str = ".".join(map(str, found)) or "none"
        limit_str = ".".join(map(str, limit))
        print(f"  {family}: up to {found_str} (limit {limit_str})")
        if found > limit:
            sys.exit(f"{lib} needs {family}_{found_str}")
    for arch in arches:
        needle = f"amdgcn-amd-amdhsa--{arch}".encode()
        cnt = data.count(needle)
        print(f"  {arch}: {cnt} fatbin entries")
        if cnt == 0:
            sys.exit(f"missing {arch} code object in {lib}")
PY
'
    "$docker" cp "$hip_name:/work/build/wheel-hip/libloupstrain.so" "$(native "$hip_stage_m/libloupstrain.so")"
    "$docker" cp "$hip_name:/work/build/wheel-hip/libloup_lrsk_full_train_v3.so" "$(native "$hip_stage_m/libloup_lrsk_full_train_v3.so")"
    "$docker" cp "$hip_name:/work/build/wheel-hip/libloupmd_ft.so" "$(native "$hip_stage_m/libloupmd_ft.so")"
    hip_mount=(-v "$(native "$hip_stage_m"):/hip_libs:ro")
fi

# Stage 2: build 6-arch CUDA training libraries and assemble dual-backend wheel
if ! "$docker" image inspect "$image" > /dev/null 2>&1; then
    echo "building CUDA wheel image $image"
    "$docker" build -q -t "$image" -f "$(native "$here/Dockerfile.wheel")" "$(native "$here")" > /dev/null
fi
echo "--- Stage 2: CUDA + wheel packaging in $image"
git -C "$root" archive --format=tar "$commit" | "$docker" run -i --name "$cuda_name" \
    "${hip_mount[@]}" \
    -e WHEEL_ARCHS="$cuda_archs" -e HIP_ARCH="$hip_arch" -e LOUPGYM_WHEEL_JOBS="$jobs" \
    -e LOUPGYM_WHEEL_MAX_BYTES="$max_bytes" "$image" \
    bash -euo pipefail -c 'mkdir -p /work && tar -x -C /work && cd /work && bash tools/release/wheel_in_container.sh'

mkdir -p "$out"
"$docker" cp "$cuda_name:/work/dist/." "$(native "$out")"
echo "in $out:"
ls -l "$out" | grep "\.whl$"
