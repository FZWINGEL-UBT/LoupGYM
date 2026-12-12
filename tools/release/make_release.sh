#!/usr/bin/env bash
# Release artifacts of one LoupGYM commit. Never uploads.
#
#   tools/release/make_release.sh [REF]          REF: commit or tag to release (default HEAD)
#
# Writes dist/release-<version>-<commit>/ with:
#   loupgym-<version>-src.tar.gz     `git archive` of the commit
#   loupgym-<version>-*.whl          dual CUDA+ROCm manylinux_2_28 wheel (via build_wheel.sh)
#   SHA256SUMS                       SHA-256 of each artifact
# Runs `twine check --strict` inside the build image. Uploading is always a manual owner step.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
if command -v cygpath > /dev/null 2>&1; then root=$(cygpath -m "$root"); fi
ref=${1:-HEAD}
image=${LOUPGYM_WHEEL_IMAGE:-${LOUPMD_WHEEL_IMAGE:-loupmd-wheel-build:cuda13.3.0-rocky8}}
docker=${DOCKER:-docker}
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
native() { if command -v cygpath > /dev/null 2>&1; then cygpath -w "$1"; else printf '%s' "$1"; fi; }

commit=$(git -C "$root" rev-parse --verify "$ref^{commit}")
version=$(git -C "$root" show "$commit:loupgym/__init__.py" | sed -n 's/^__version__ = "\([^"]*\)".*/\1/p')
[ -n "$version" ] || { echo "no __version__ in loupgym/__init__.py of $commit" >&2; exit 1; }
out=$root/dist/release-$version-${commit:0:12}
if [ -e "$out" ]; then
    echo "$out exists: remove it to build this release again" >&2
    exit 1
fi
if [ "$ref" = HEAD ] && [ -n "$(git -C "$root" status --porcelain --untracked-files=no)" ]; then
    echo "note: the working tree has uncommitted changes; the release is $commit as committed"
fi
echo "release loupgym $version of $commit"
mkdir -p "$out"

git -C "$root" archive --format=tar.gz --prefix="loupgym-$version/" -o "$out/loupgym-$version-src.tar.gz" "$commit"
LOUPGYM_WHEEL_REF=$commit bash "$here/build_wheel.sh" "$out"

wheel=$(cd "$out" && ls loupgym-"$version"-*.whl)
echo "--- twine check --strict $wheel"
"$docker" run --rm -v "$(native "$out"):/dist:ro" "$image" python3.11 -m twine check --strict "/dist/$wheel"

(cd "$out" && sha256sum "loupgym-$version-src.tar.gz" "$wheel" > SHA256SUMS)
echo "--- $out"
ls -l "$out"
cat "$out/SHA256SUMS"
echo "nothing was uploaded"
