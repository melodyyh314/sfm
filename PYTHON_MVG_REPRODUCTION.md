# 使用 Python MVG 复刻数据集场景

本文说明如何使用本仓库中的 Python 多视图几何（MVG）入口 `scripts/python_ac_sfm.py`，从图像目录和已知相机内参重建稀疏三维点云。实现基于 OpenCV SIFT、NumPy 几何计算、SciPy Bundle Adjustment 和自包含的 AC-RANSAC / 增量 SfM 流程；Python 重建本身不调用 OpenMVG。

本仓库只包含该入口、依赖清单和说明文档。图像数据需要自行准备。文中的“复刻”指复现本 Python 管线的输入约定和重建流程；它与父项目中的 C++ OpenMVG 流程是两套实现，点数、坐标系和注册顺序可以不同。

## 1. 环境

从仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-reproduction.txt
```

依赖包括 Python 3、OpenCV、NumPy、SciPy 和 Pillow。建议限制 BLAS 线程，避免 SIFT 和 BA 在共享机器上占满 CPU：

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
```

先准备图像目录。本仓库不包含原始数据或下载脚本；大体积图像不应提交到 Git。

常见场景的输入目录如下。对每一行，均可使用 `python_ac_sfm.py IMAGE_DIR OUTPUT_DIR ...`，但需要按数据集提供正确内参。

| 数据集 | 当前场景 | 图像目录 | 说明 |
| --- | --- | --- | --- |
| Strecha | Fountain-P11、Herz-Jesu-P8、Herz-Jesu-P25、Castle-P30 | `data/Strecha/<scene>/images` | 有相机真值，可在外部评估；焦距需按相机文件核对 |
| Strecha | Castle-P19 | `data/Strecha/castle-P19/images` | 当前只验证了 16/19 张，属于部分输入 |
| ETH3D high-res | courtyard、courtyard_first12、courtyard_first25、facade、meadow、meadow_exhaustive | `data/ETH3D/high_res_multi_view/<scene>/images/dslr_images_undistorted` | 使用去畸变图像时需配套内参；原始图像目录为 `dslr_images`；`meadow_exhaustive` 复用 meadow 图像 |
| ETH3D low-res two-view | delivery_area_1l | `data/ETH3D/low_res_two_view/scene_delivery_area_1l/images` | 两张图的样例，不是多视图精度基准 |
| DTU | tola001 scan1 七视图 | `data/DTU/tola_scan1_views/scene/images` | 包含 POS/标定和 STL；标准评估还需要 ObsMask |
| Tanks and Temples | train8 派生子集 | `data/TanksAndTemples/inria_train_subset/images` | 8 张派生图像，不是官方完整 Barn 场景 |

父项目另有 G1 RGB-D 度量融合场景，它不是本 Python 管线的输入，参数记录在第 11 节。

## 2. Python 管线做了什么

对一个图像目录，`python_ac_sfm.py` 依次执行：

1. 读取并检查图像；
2. 提取 SIFT 特征和描述子；
3. 按图像对匹配，默认使用 Lowe ratio 0.6；
4. 用 AC 基本矩阵/单应矩阵过滤错误匹配并建立 TrackGraph；
5. 选择初始双视图，三角化路标；
6. 通过 PnP / 重定位增量注册相机；
7. 进行稀疏 Bundle Adjustment、结构清理和再次优化；
8. 输出 OpenMVG 风格的 `sfm_data.json`、PLY 点云和状态统计。

默认是稀疏点云，不包含稠密 MVS。

## 3. 相机内参输入

### 3.1 已知单组针孔内参

如果所有图像来自同一相机，可以直接给焦距：

```bash
python3 scripts/python_ac_sfm.py \
  data/Strecha/fountain-P11/images \
  results/python_fountain_p11 \
  --focal 2761.82 \
  --fixed-focal
```

`--focal` 是像素单位的 `fx=fy`。不提供 `--principal-point` 时，主点默认为每张图像的中心。若主点已知，可以写成：

```bash
--focal 2761.82 --principal-point 1536 1024 --fixed-focal
```

`--fixed-focal` 会在 BA 中固定焦距；省略它则允许 BA 优化焦距。对于数据集复现，建议先固定真实标定值，再单独运行一次允许优化的实验。

### 3.2 从 OpenMVG JSON 读取多组内参

当不同图像的分辨率、焦距或相机模型不同，使用 `--intrinsics-json`。JSON 至少应包含 OpenMVG `SfM_Data` 中的 `views` 和 `intrinsics`，不要求预先提供 `extrinsics` 或 `structure`。该 JSON 可由外部 OpenMVG 工具或父项目生成；本仓库不提供生成脚本。

```bash
python3 scripts/python_ac_sfm.py \
  IMG_DIR \
  OUTPUT_DIR \
  --intrinsics-json /path/to/sfm_data.json \
  --fixed-focal
```

也可以把已有的 `sfm_data.json` 作为内参 JSON，但要确认其中的 `views` 文件名与图像目录完全一致。`--intrinsics-json` 不能和 `--focal` 或 `--principal-point` 同时使用。

当前支持针孔、径向、Brown T2、鱼眼和球面模型；球面模型不能和针孔模型混合在同一次重建中。

## 4. 推荐的通用参数

小规模验证可以使用默认参数：

```bash
python3 scripts/python_ac_sfm.py IMAGE_DIR OUTPUT_DIR \
  --intrinsics-json INTRINSICS_JSON \
  --features 12000 \
  --iterations 2500 \
  --seed-pairs 128 \
  --fixed-focal
```

常用参数含义：

| 参数 | 作用 | 建议 |
| --- | --- | --- |
| `--features` | 每张图像的 SIFT 数量上限 | 12000 起步；大场景可用 30000 或更高 |
| `--iterations` | AC 几何采样次数 | 2500；困难场景可提高 |
| `--seed-pairs` | 用于初始对评分的最强匹配对数量 | 128；`0` 表示全部 |
| `--pair-window` | 只匹配排序后相邻窗口 | 默认 10；`0` 为全连接匹配 |
| `--pair-list` | 指定图像对文件 | 适合已知采集顺序或稀疏连接 |
| `--match-ratio` | 描述子 Lowe ratio | 默认 0.6 |
| `--ba-interval` | 每注册多少台相机做一次 BA | 默认 3；`0` 关闭中间 BA |
| `--ba-max-evaluations` | 每次 BA 最大求值次数 | 默认 150 |
| `--cleanup-error` | BA 后保留观测的最大像素误差 | 默认 4 px |
| `--optimize-principal-point` | 优化每组主点 | 只有主点初值可信时启用 |
| `--optimize-distortion` | 优化畸变参数 | 有可靠畸变初值时启用 |

## 5. 复现 Strecha 场景

Strecha 图像位于外部准备的 `data/Strecha`。以下命令使用相同的针孔焦距作为起点；如果有每组真实标定，优先改用 `--intrinsics-json`。

```bash
F=2761.82

python3 scripts/python_ac_sfm.py \
  data/Strecha/fountain-P11/images \
  results/python_fountain_p11 \
  --focal $F --fixed-focal --features 12000 --iterations 2500

python3 scripts/python_ac_sfm.py \
  data/Strecha/Herz-Jesu-P8/images \
  results/python_herzjesu_p8 \
  --focal $F --fixed-focal --features 12000 --iterations 2500

python3 scripts/python_ac_sfm.py \
  data/Strecha/Herz-Jesu-P25/images \
  results/python_herzjesu_p25 \
  --focal $F --fixed-focal --features 12000 --iterations 2500

python3 scripts/python_ac_sfm.py \
  data/Strecha/castle-P30/images \
  results/python_castle_p30 \
  --focal $F --fixed-focal --features 12000 --iterations 2500

python3 scripts/python_ac_sfm.py \
  data/Strecha/castle-P19/images \
  results/python_castle_p19 \
  --focal $F --fixed-focal --features 12000 --iterations 2500
```

Castle-P19 当前只有部分原图通过下载和完整性检查，结果只能称为部分场景重建。不要把它和完整的 19 图结果比较。

Strecha 数据中的相机标定可从同目录的 `gt/*.camera` 核对；`2761.82` 是父项目 C++ 基线使用的共享焦距，不代表每个场景都应无条件使用该值。建议先核对内参，再运行。

如果场景图像较多、匹配耗时过长，可以先限制相邻窗口：

```bash
--pair-window 5
```

如果相机运动跨度大或图像排序没有采集顺序，改用 `--pair-window 0` 做全连接匹配，但内存和时间开销会明显增加。

## 6. 复现 DTU、Tanks and Temples 和 ETH3D

### DTU tola001

当前 DTU 子集是 7 张图像：

```bash
python3 scripts/python_ac_sfm.py \
  data/DTU/tola_scan1_views/scene/images \
  results/python_dtu_tola001 \
  --focal 2400 \
  --fixed-focal \
  --pair-window 0 \
  --features 12000 \
  --iterations 2500
```

DTU 目录还包含 POS、标定和 STL。上面的命令是纯图像增量 SfM，不使用 POS 位姿。本仓库不包含已知位姿结构恢复程序；如需该类实验，请在父项目或自建流程中完成。

### Tanks and Temples train 子集

`data/TanksAndTemples/inria_train_subset` 是研究项目提供的 8 图派生子集，不是官方完整 Barn 场景，也没有官方真值点云。

```bash
python3 scripts/python_ac_sfm.py \
  data/TanksAndTemples/inria_train_subset/images \
  results/python_tnt_train8 \
  --focal 1470 \
  --fixed-focal \
  --pair-window 0 \
  --features 12000 \
  --iterations 2500
```

该结果用于检查 Python 管线在非 Strecha 图像上的注册和重投影误差，不应写成 Tanks and Temples 官方基准成绩。

### ETH3D

对于已经准备好 OpenMVG 内参 JSON 的场景，通用命令是：

```bash
python3 scripts/python_ac_sfm.py \
  data/ETH3D/high_res_multi_view/courtyard/images \
  results/python_eth3d_courtyard \
  --intrinsics-json PATH_TO_ETH3D_INTRINSICS_JSON \
  --pair-window 0 \
  --features 12000 \
  --iterations 2500
```

`courtyard_first12`、`courtyard_first25`、`facade` 和 `meadow` 可以按同样方式运行。low-res two-view 的 `delivery_area_1l` 只有两张图，适合验证两视图几何；它不是当前仓库中已经完成的多视图精度基准。若没有可靠内参 JSON，可以用 `--focal` 和 `--principal-point`，但结果只能视为近似重建。

父项目当前可视化结果使用了与本 Python 默认参数不同的设置；这些参数记录在第 11 节，只作背景说明，不需要在本仓库执行。

## 7. 输出文件

每次运行的输出目录至少包含：

```text
OUTPUT_DIR/
├── cloud.ply       # 稀疏点云，含 RGB 颜色
├── sfm_data.json   # OpenMVG 风格的视图、内参、外参和结构
└── status.json     # 注册相机、路标、观测、参数和耗时
```

可以快速检查状态：

```bash
python3 - <<'PY'
import json
from pathlib import Path

p = Path('results/python_fountain_p11/status.json')
s = json.loads(p.read_text())
for key in ('registered_cameras', 'landmarks',
            'observations', 'reprojection_rmse_px', 'focal_px'):
    print(f'{key}: {s.get(key)}')
print('unregistered:', s.get('unregistered_images', []))
PY
```

`cloud.ply` 的坐标系由第一组初始化相机和增量 SfM 决定，存在整体旋转、平移和尺度自由度。不能直接把 Python PLY 和 C++ PLY 按 XYZ 数值相减；必须先做相似变换对齐。

## 8. 误差与检查

`status.json` 中的 `reprojection_rmse_px` 是重建内部的像素重投影 RMSE。它反映模型对观测的拟合，不等于三维真值精度。

若需要相机真值评估，须在外部用相机真值做 Sim(3) 对齐后比较注册相机、点云形状和重投影误差。本仓库不提供评估入口，也不把 GT 位姿作为普通增量 SfM 的输入。

## 9. 提高点数和处理困难场景

先确认默认参数能够注册全部或大部分相机，再提高特征数：

```bash
python3 scripts/python_ac_sfm.py \
  data/Strecha/castle-P30/images \
  results/python_castle_p30_high \
  --focal 2761.82 --fixed-focal \
  --features 30000 --iterations 5000 --seed-pairs 256 \
  --pair-window 0
```

如果注册相机数很少，依次检查：

- 图像文件是否能被 Pillow / OpenCV 解码；
- 焦距和主点是否使用原图像像素单位；
- 图像排序是否符合采集顺序；
- 是否需要 `--pair-window 0`；
- `status.json` 中哪些图像位于 `unregistered_images`；
- 是否因纹理不足、运动模糊或重复纹理导致 AC 几何过滤没有通过。

困难场景可以尝试 `--matcher bf` 或 `--matcher flann`。默认 `auto` 会在描述子规模较大时选择 FLANN。

## 10. 已知限制

- 当前 Python 管线输出的是稀疏 SfM 点云，不是完整稠密表面。
- 图像排序、焦距初值、匹配窗口和 SIFT 数量都会影响初始化和最终注册率。
- `--focal` 只表达 `fx=fy`；非方形像素、倾斜参数和错误的像素单位会使结果退化。
- `Castle-P19` 数据不完整，不能据此声称复现 19 图完整场景。
- DTU 当前缺少标准 ObsMask，不能仅用本仓库文件报告标准 DTU completeness / accuracy。
- Tanks and Temples 是 8 图派生子集，没有官方完整场景真值。
- ETH3D 的部分 two-view 样例只能验证两视图流程；当前仓库没有把它们作为完整多视图基准。
- Python 结果与 C++ OpenMVG 结果必须先做相似变换对齐，再比较点云或相机。

## 11. 父项目最新重建参数（仅背景记录）

本节记录父项目可视化页面对应的重建参数，不是本 Python 包的默认参数，也不需要在本仓库执行任何命令。

### 11.1 ETH3D courtyard_first25

焦距 3411 px，SIFT `peak_threshold=0.00125`，`CONTIGUOUS(20)` 配对，`HIGH` 预设。结果为 25/25 相机、71,401 点、重投影 RMSE 2.6446 px、位置误差 0.7185 m、旋转误差 11.8924°。

### 11.2 ETH3D meadow 与 meadow_exhaustive

两个 meadow 场景焦距均为 3407 px，`peak_threshold=0.00125`，`HIGH` 预设。普通 `meadow` 使用 `CONTIGUOUS(20)`，`meadow_exhaustive` 使用 `EXHAUSTIVE`。两者结果均为 15/15 相机、3,112 点、重投影 RMSE 3.2017 px、位置误差 0.3536 m、旋转误差 4.2332°。

`ULTRA` 预设没有增加最终特征数：特征会先按预设提取，覆盖 `peak_threshold` 后又重新提取，最终由峰值阈值决定。`peak_threshold=0.000625` 虽然特征更多，但误差明显变差，因此未采用。

### 11.3 G1 RGB-D 度量融合

G1 场景不是纯视觉 SfM，而是配置驱动的 RGB-D 体素融合。关键参数为：体素 0.03 m、像素步长 2、帧步长 1、深度 0.15–5.0 m、最多 600,000 点；页面显示抽样 300,000 点，输出 806 个相机标记。

### 11.4 显示端离群点过滤

父项目页面打包时按鲁棒距离过滤极端野点，只影响显示点集，不改源 PLY、SfM 结果或评价指标：

```text
阈值 = max(10 m, median_distance + 4 × (p99_distance - median_distance))
```

当前实际剔除：`courtyard_first25` 25 点、`facade` 95 点、`meadow` 4 点、Castle-P30 ULTRA_XXXLOW 3 点。

## 12. 本仓库入口

- 主程序：`scripts/python_ac_sfm.py`
- 依赖清单：`requirements-reproduction.txt`
- 使用教程：本文件 `PYTHON_MVG_REPRODUCTION.md`
- 简要说明：`README.md`
