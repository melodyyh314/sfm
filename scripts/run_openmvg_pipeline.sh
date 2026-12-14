#!/usr/bin/env bash
set -u
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOG="logs/$(date -u +%Y%m%dT%H%M%SZ)_openmvg_pipeline.log"
exec > >(tee -a "$LOG") 2>&1
echo "PLAN: run OpenMVG incremental SfM on a supplied image directory; preserve all outputs"
if [ "$#" -lt 2 ]; then
  echo "usage: $0 IMAGE_DIR OUTPUT_DIR [SENSOR_DB]"; exit 2
fi
IMG="$1"; OUT="$2"; SENSOR_DB="${3:-third_party/openMVG/src/openMVG/exif/sensor_width_database/sensor_width_camera_database.txt}"
BIN="$(cd build/openmvg && pwd)/Linux-x86_64-Release"
for x in openMVG_main_SfMInit_ImageListing openMVG_main_ComputeFeatures openMVG_main_ComputeMatches openMVG_main_SfM; do
  test -x "$BIN/$x" || { echo "MISSING binary $BIN/$x"; exit 3; }
done
mkdir -p "$OUT/matches" "$OUT/reconstruction"
"$BIN/openMVG_main_SfMInit_ImageListing" -i "$IMG" -o "$OUT/matches" -d "$SENSOR_DB"
"$BIN/openMVG_main_ComputeFeatures" -i "$OUT/matches/sfm_data.json" -o "$OUT/matches" -m SIFT -p ULTRA
"$BIN/openMVG_main_PairGenerator" -i "$OUT/matches/sfm_data.json" -o "$OUT/matches/pairs.bin"
"$BIN/openMVG_main_ComputeMatches" -i "$OUT/matches/sfm_data.json" -p "$OUT/matches/pairs.bin" -o "$OUT/matches/matches.putative.bin"
"$BIN/openMVG_main_GeometricFilter" -i "$OUT/matches/sfm_data.json" -m "$OUT/matches/matches.putative.bin" -g f -o "$OUT/matches/matches.f.bin"
"$BIN/openMVG_main_SfM" -s INCREMENTAL -i "$OUT/matches/sfm_data.json" -m "$OUT/matches" -o "$OUT/reconstruction"
echo "RESULT output=$OUT"
