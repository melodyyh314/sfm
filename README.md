# Python MVG / AC-SfM

This repository contains the standalone Python multi-view geometry and incremental AC-SfM pipeline extracted from the larger SFM project. The reconstruction is implemented with OpenCV SIFT, NumPy geometry, and SciPy bundle adjustment; it does not require OpenMVG.

## Contents

- `scripts/python_ac_sfm.py` — main reconstruction CLI.
- `scripts/evaluate_python_sfm.py` — Sim(3)-aligned camera pose evaluation against an OpenMVG-style `sfm_data.json`.
- `scripts/python_known_pose_sfm.py` — structure recovery from known camera poses.
- `scripts/python_sfm_web.py` — local web/upload wrapper around the main CLI.
- `tests/` — 54 unit tests using synthetic data.
- `PYTHON_MVG_REPRODUCTION.md` — full tutorial.
- `reports/python_openmvg_progress.md` — implementation and validation notes.
- `reports/evidence/python_*.json` — validation records referenced by the notes.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-reproduction.txt
python3 -m unittest discover -s tests -v
```

Run a reconstruction:

```bash
python3 scripts/python_ac_sfm.py \
  PATH_TO_IMAGES \
  OUTPUT_DIR \
  --focal 2761.82 \
  --fixed-focal
```

See `PYTHON_MVG_REPRODUCTION.md` for intrinsics formats, pair selection, evaluation, and troubleshooting.

## Scope

This is the Python-only reconstruction package. The C++/OpenMVG pipelines, ETH3D/G1 RGB-D rebuilds, dataset downloads, and visualization page builder belong to the full parent project and are intentionally not included here. Section 13 of the tutorial documents those full-project parameters for reference only; its commands are not required to run this Python package.
