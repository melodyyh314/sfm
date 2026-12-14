# Python MVG / C++ OpenMVG / AC-SfM

本仓库包含独立 Python 增量 SfM 程序，以及基于固定版本 C++ OpenMVG 的标准与 AC-SfM 复现流程。Python 管线基于 OpenCV SIFT、NumPy 几何计算和 SciPy Bundle Adjustment，不依赖 OpenMVG。

## 内容

- `scripts/python_ac_sfm.py` — 唯一重建入口。
- `third_party/openMVG/src/` — 固定 revision 的完整 C++ OpenMVG 源码。
- `requirements-reproduction.txt` — 运行依赖。
- `PYTHON_MVG_REPRODUCTION.md` — 使用教程与参数说明。
- `README.md` — 本说明。
- `OPENMVG_REPRODUCTION.md` — C++ OpenMVG 构建、AC-SfM 覆盖层和运行说明。
- `scripts/setup_openmvg.sh`、`scripts/build_paper_ac.py` — 获取固定版本 OpenMVG 并构建 C++ 程序。
- `scripts/run_paper_ac_scene.sh` — 使用 C++ AC-SfM 复现单场景。

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-reproduction.txt
python3 scripts/python_ac_sfm.py --help
```

运行一次重建：

```bash
python3 scripts/python_ac_sfm.py \
  PATH_TO_IMAGES \
  OUTPUT_DIR \
  --focal 2761.82 \
  --fixed-focal
```

输出目录包含 `cloud.ply`、`sfm_data.json` 和 `status.json`。详细参数、内参格式、数据集示例和已知限制见 `PYTHON_MVG_REPRODUCTION.md`。

## C++ OpenMVG

需要运行 C++ 版本时，请按 [OPENMVG_REPRODUCTION.md](OPENMVG_REPRODUCTION.md) 构建固定 revision 的 OpenMVG，再运行图像目录。OpenMVG 源码已固定在 `third_party/openMVG/src`，数据集、已知位姿和结果需自行准备。
