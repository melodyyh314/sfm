#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 IMAGE_DIR OUTPUT_DIR FOCAL_PX [NORMAL|HIGH|ULTRA|ULTRA_LOW|ULTRA_XLOW|ULTRA_XXLOW|ULTRA_XXXLOW]" >&2
  exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMG="$(realpath "$1")"
OUT="$(realpath -m "$2")"
FOCAL="$3"
PRESET="${4:-NORMAL}"
case "$PRESET" in NORMAL|HIGH|ULTRA|ULTRA_LOW|ULTRA_XLOW|ULTRA_XXLOW|ULTRA_XXXLOW) ;; *) echo "invalid SIFT preset: $PRESET" >&2; exit 2;; esac
BIN="$ROOT/build/openmvg/Linux-x86_64-Release"
mkdir -p "$OUT/matches" "$OUT/reconstruction"
echo "PLAN: image-only AC-SfM; SIFT ratio 0.6, AC fundamental-matrix filtering, incremental SfM; no dataset poses/depth/point-cloud ground truth is used as reconstruction input"
"$BIN/openMVG_main_SfMInit_ImageListing" -i "$IMG" -o "$OUT/matches" -f "$FOCAL" -c 1 -g 1
if [[ "$PRESET" == ULTRA_LOW || "$PRESET" == ULTRA_XLOW || "$PRESET" == ULTRA_XXLOW || "$PRESET" == ULTRA_XXXLOW ]]; then
  "$BIN/openMVG_main_ComputeFeatures" -i "$OUT/matches/sfm_data.json" -o "$OUT/matches" -m SIFT -p ULTRA
  case "$PRESET" in ULTRA_LOW) PEAK=0.005;; ULTRA_XLOW) PEAK=0.0025;; ULTRA_XXLOW) PEAK=0.00125;; ULTRA_XXXLOW) PEAK=0.000625;; esac
  python3 - "$OUT/matches" "$PEAK" <<'PY'
import json, pathlib, sys
folder=pathlib.Path(sys.argv[1]); peak=float(sys.argv[2])
cfg=folder/'image_describer.json'; data=json.loads(cfg.read_text())
data['image_describer']['ptr_wrapper']['data']['params']['peak_threshold']=peak
cfg.write_text(json.dumps(data,indent=2)+'\n')
for pattern in ('*.feat','*.desc'):
    for path in folder.glob(pattern): path.unlink()
PY
  "$BIN/openMVG_main_ComputeFeatures" -i "$OUT/matches/sfm_data.json" -o "$OUT/matches" -m SIFT
else
  "$BIN/openMVG_main_ComputeFeatures" -i "$OUT/matches/sfm_data.json" -o "$OUT/matches" -m SIFT -p "$PRESET"
fi
"$BIN/openMVG_main_PairGenerator" -i "$OUT/matches/sfm_data.json" -o "$OUT/matches/pairs.bin"
"$BIN/openMVG_main_ComputeMatches" -i "$OUT/matches/sfm_data.json" -p "$OUT/matches/pairs.bin" -o "$OUT/matches/matches.putative.bin" -r 0.6
"$ROOT/build/paper_ac/geometric_filter" -i "$OUT/matches/sfm_data.json" -m "$OUT/matches/matches.putative.bin" -g f -o "$OUT/matches/matches.f.bin"
"$ROOT/build/paper_ac/geometric_filter" -i "$OUT/matches/sfm_data.json" -m "$OUT/matches/matches.f.bin" -g h -o "$OUT/matches/matches.h.bin"
ACSFM_H_MATCHES="$OUT/matches/matches.h.bin" "$ROOT/build/paper_ac/sfm" -s INCREMENTAL -i "$OUT/matches/sfm_data.json" -m "$OUT/matches" -o "$OUT/reconstruction" -f NONE -r 0
echo "RESULT output=$OUT"
