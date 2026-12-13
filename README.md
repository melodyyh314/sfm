# Python MVG / AC-SfM

本仓库只包含可独立运行的 Python 增量 SfM 成果程序及其必需说明。重建基于 OpenCV SIFT、NumPy 几何计算和 SciPy Bundle Adjustment，不依赖 OpenMVG。

## 内容

- `scripts/python_ac_sfm.py` — 唯一重建入口。
- `requirements-reproduction.txt` — 运行依赖。
- `PYTHON_MVG_REPRODUCTION.md` — 使用教程与参数说明。
- `README.md` — 本说明。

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

## 范围

本仓库不包含测试、评估、已知位姿、网页、RGB-D、数据下载、C++/OpenMVG 或可视化构建程序。教程中如提到父项目的场景参数，仅作背景记录，不属于本仓库的运行依赖。
