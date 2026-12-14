# C++ OpenMVG / AC-SfM 复现

本仓库同时保留独立 Python AC-SfM 与基于 C++ OpenMVG 的图像重建流程。两套实现共用输入图像与焦距约定，但算法实现和结果不保证数值一致。此目录提供 OpenMVG 构建入口、固定阈值对照滤波器，以及 ACCV 2012 AC-SfM 方法覆盖层。覆盖层基于现代 OpenMVG 实现，不声称复原未公开的 2012 原始代码或逐值复现论文结果。

## 文件

- `scripts/setup_openmvg.sh` 固定 OpenMVG revision `e0162aef9a5ba6ec9f54c39ed49ea47a0e82e1db`，初始化上游子模块并编译 Release 程序和固定阈值滤波器。
- `scripts/build_paper_ac.py` 从 OpenMVG 构建树提取编译参数，生成 AC-SfM 覆盖源码、补丁和可执行程序 `build/paper_ac/sfm`、`geometric_filter`。
- `scripts/build_fixed_filter.py` 编译用于像素阈值对照的独立几何滤波器。
- `scripts/run_paper_ac_scene.sh` 对单个图像目录运行 SIFT、AC 几何过滤及增量 SfM。
- `scripts/run_openmvg_pipeline.sh` 运行未叠加 AC-SfM 方法改动的标准 OpenMVG 增量流程。
- `scripts/fixed_filter/` 保存固定阈值滤波器的 C++ 头文件；`scripts/manifests/paper_ac_method_overlay.patch` 记录 AC 方法覆盖差异。
- `third_party/openMVG/src/` 为固定 revision 的完整 OpenMVG C++ 源码；`OPENMVG_LICENSE` 为上游许可证。`scripts/setup_openmvg.sh` 也可从官方仓库重新获取该 revision。

## 环境和构建

需要 Linux、Git、CMake、C++ 编译器、Python 3 及 OpenMVG 构建依赖。先安装本仓库 Python 工具依赖，并构建上游程序：

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-reproduction.txt
scripts/setup_openmvg.sh
python3 scripts/build_paper_ac.py
```

`setup_openmvg.sh` 会从网络克隆并构建上游源码，通常需要较多磁盘空间和编译时间。运行日志放在 `logs/`。

## 运行 AC-SfM

准备包含同一场景图像的目录，提供像素焦距初值和 SIFT 档位：

```bash
scripts/run_paper_ac_scene.sh IMAGE_DIR OUTPUT_DIR FOCAL_PX NORMAL
```

例如：

```bash
scripts/run_paper_ac_scene.sh data/Strecha/fountain-P11/images results/fountain_ac 2761.82 NORMAL
```

支持 `NORMAL`、`HIGH`、`ULTRA`、`ULTRA_LOW`、`ULTRA_XLOW`、`ULTRA_XXLOW` 和 `ULTRA_XXXLOW`。输出包括 `matches/` 中的特征、匹配和几何过滤结果，以及 `reconstruction/` 中的 OpenMVG 重建。图像仅用于重建；评估真值不作为 SfM 输入。数据集须单独取得，本仓库不含图像、真值或重建结果。

需要原版 OpenMVG 标准增量重建时：

```bash
scripts/run_openmvg_pipeline.sh IMAGE_DIR OUTPUT_DIR
```

单体 Python 实现的安装和运行方法见 `README.md` 与 `PYTHON_MVG_REPRODUCTION.md`。
