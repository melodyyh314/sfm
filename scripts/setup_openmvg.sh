#!/usr/bin/env bash
set -euo pipefail

REVISION=e0162aef9a5ba6ec9f54c39ed49ea47a0e82e1db
URL=https://github.com/openMVG/openMVG.git
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="$ROOT/third_party/openMVG"
BUILD="$ROOT/build/openmvg"

echo "PLAN: obtain OpenMVG at pinned revision $REVISION, initialize its submodules, build Release software with AC-RANSAC enabled, then build the isolated fixed-threshold comparison filter"
mkdir -p "$ROOT/logs"
exec > >(tee -a "$ROOT/logs/openmvg_setup.log") 2>&1
set -x

if [[ -d "$SOURCE/.git" ]]; then
  ACTUAL="$(git -C "$SOURCE" rev-parse HEAD)"
  if [[ "$ACTUAL" != "$REVISION" ]]; then
    echo "BLOCKED: existing source checkout is $ACTUAL; leaving it untouched"
    exit 2
  fi
elif [[ -e "$SOURCE" ]]; then
  echo "BLOCKED: $SOURCE exists but is not a Git checkout; leaving it untouched"
  exit 2
else
  mkdir -p "$(dirname "$SOURCE")"
  git clone "$URL" "$SOURCE"
  git -C "$SOURCE" checkout --detach "$REVISION"
fi

git -C "$SOURCE" submodule sync --recursive
git -C "$SOURCE" submodule update --init --recursive
cmake -S "$SOURCE/src" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DOPENMVG_BUILD_TESTS=OFF -DOpenMVG_BUILD_EXAMPLES=OFF \
  -DOpenMVG_BUILD_SOFTWARES=ON -DOpenMVG_USE_RERUN=OFF
cmake --build "$BUILD" --parallel 2
python3 "$ROOT/scripts/build_fixed_filter.py"
test -x "$BUILD/Linux-x86_64-Release/openMVG_main_SfM"
test -x "$ROOT/build/fixed_filter"
echo "READY: OpenMVG $REVISION; AC-RANSAC is built into the upstream robust-estimation/SfM code"
