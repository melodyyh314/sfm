# 使用 Python MVG 复刻仓库数据集场景

本文说明如何使用仓库中的 Python 多视图几何（MVG）实现，从数据集图像和已知相机内参重建稀疏三维点云。入口是 `scripts/python_ac_sfm.py`。它使用 OpenCV SIFT、NumPy 几何计算、SciPy Bundle Adjustment 和自包含的 AC-RANSAC/增量 SfM 流程；Python 重建本身不调用 OpenMVG 的 SfM 可执行程序。

文中的“复刻”指复现当前仓库的 Python 管线和输入约定。它与 `scripts/run_paper_ac_scene.sh` 的 C++ OpenMVG 流程是两套实现，点数、坐标系和注册顺序可以不同。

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

先确认图像已经存在。数据下载和校验脚本见 `scripts/download_strecha_scene.py`、`scripts/download_dtu_subset.py`、`scripts/download_tnt_subset.py` 以及 `scripts/download_eth3d_subset.sh`。大体积原始数据不应提交到 Git。

本仓库当前准备的图像场景如下。对每一行，均可使用后文的 `python_ac_sfm.py IMAGE_DIR OUTPUT_DIR ...` 命令；需要按数据集提供正确内参。

| 数据集 | 当前场景 | 图像目录 | 说明 |
| --- | --- | --- | --- |
| Strecha | Fountain-P11、Herz-Jesu-P8、Herz-Jesu-P25、Castle-P30 | `data/Strecha/<scene>/images` | 有相机真值，可在重建后评估；焦距需按相机文件核对 |
| Strecha | Castle-P19 | `data/Strecha/castle-P19/images` | 当前只验证了 16/19 张，属于部分输入 |
| ETH3D high-res | courtyard、courtyard_first12、courtyard_first25、facade、meadow、meadow_exhaustive | `data/ETH3D/high_res_multi_view/<scene>/images/dslr_images_undistorted` | 使用去畸变图像时需配套内参；原始图像目录为 `dslr_images`；`meadow_exhaustive` 复用 meadow 图像 |
| ModelScope G1 | 01_clean_rgb RGB-D 度量融合 | `data/modelscope_G1_3d/extracted/G1_20261211_clean_dataset/01_clean_rgb` | 由 `configs/datasets/g1_rgbd.json` 驱动，不属于 Python SfM 管线 |
| ETH3D low-res two-view | delivery_area_1l | `data/ETH3D/low_res_two_view/scene_delivery_area_1l/images` | 两张图的样例，不是多视图精度基准 |
| DTU | tola001 scan1 七视图 | `data/DTU/tola_scan1_views/scene/images` | 包含 POS/标定和 STL；标准评估还需要 ObsMask |
| Tanks and Temples | train8 派生子集 | `data/TanksAndTemples/inria_train_subset/images` | 8 张派生图像，不是官方完整 Barn 场景 |

## 2. Python 管线做了什么

对一个图像目录，`python_ac_sfm.py` 依次执行：

1. 读取并检查图像；
2. 提取 SIFT 特征和描述子；
3. 按图像对匹配，默认使用 Lowe ratio 0.6；
4. 用 AC 基本矩阵/单应矩阵过滤错误匹配并建立 TrackGraph；
5. 选择初始双视图，三角化路标；
6. 通过 PnP/重定位增量注册相机；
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

当不同图像的分辨率、焦距或相机模型不同，使用 `--intrinsics-json`。JSON 至少应包含 OpenMVG `SfM_Data` 中的 `views` 和 `intrinsics`，不要求预先提供 `extrinsics` 或 `structure`。例如先用 OpenMVG 只生成图像列表和内参：

```bash
BIN=build/openmvg/Linux-x86_64-Release
IMG=data/Strecha/fountain-P11/images
mkdir -p /tmp/fountain_intrinsics
"$BIN/openMVG_main_SfMInit_ImageListing" \
  -i "$IMG" \
  -o /tmp/fountain_intrinsics \
  -f 2761.82 -c 1 -g 1

python3 scripts/python_ac_sfm.py \
  "$IMG" \
  results/python_fountain_p11_jsonk \
  --intrinsics-json /tmp/fountain_intrinsics/sfm_data.json \
  --fixed-focal
```

也可以把已经存在的 `results/*/matches/sfm_data.json` 作为内参 JSON，但要确认其中的 `views` 文件名与图像目录完全一致。`--intrinsics-json` 不能和 `--focal` 或 `--principal-point` 同时使用。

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

Strecha 图像位于 `data/Strecha`。当前仓库包含 Fountain-P11、Herz-Jesu-P8、Herz-Jesu-P25、Castle-P30，以及图像不完整的 Castle-P19。以下命令使用相同的针孔焦距作为起点；如果有每组真实标定，优先改用 `--intrinsics-json`。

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

Strecha 数据中的相机标定可从同目录的 `gt/*.camera` 核对；`2761.82` 是本仓库 C++ 基线使用的共享焦距，不代表每个场景都应无条件使用该值。建议先核对内参，再运行。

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

DTU 目录还包含 POS、标定和 STL。上面的命令是纯图像增量 SfM，不使用 POS 位姿；如果目的是验证固定已知位姿结构，可使用：

```bash
python3 scripts/python_known_pose_sfm.py \
  data/DTU/tola_scan1_views/scene/images \
  data/DTU/tola_scan1_views/scene/sfm_data.json \
  results/python_dtu_known_pose
```

`python_known_pose_sfm.py` 的第二个参数必须是包含匹配视图、内参和已知外参的 OpenMVG `SfM_Data` JSON。DTU 的 `gt/pos_*.txt` 是 DTU POS 文本格式，不能直接作为该参数；需要先将 POS 和标定转换成 OpenMVG JSON。仓库已有 `scripts/run_dtu_knownposes.sh` 可参考其准备流程。

### Tanks and Temples train 子集

仓库中的 `data/TanksAndTemples/inria_train_subset` 是研究项目提供的 8 图派生子集，不是官方完整 Barn 场景，也没有官方真值点云。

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

仓库同时保存 ETH3D high-res 多视图样例和 low-res two-view 样例。对于已经准备好 OpenMVG 内参 JSON 的场景，通用命令是：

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

当前可视化页面中对应的 C++ OpenMVG 结果使用了与本 Python 管线不同的最新参数：`courtyard_first25` 和两个 `meadow` 场景均把 SIFT `peak_threshold` 降到 `0.00125` 以增加特征，`meadow_exhaustive` 使用 EXHAUSTIVE 配对。详细命令见第 13 节。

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

`cloud.ply` 的坐标系由第一组初始化相机和增量 SfM 决定，存在整体旋转、平移和尺度自由度。不能直接把 Python PLY 和 C++ PLY 按 XYZ 数值相减。仓库的对比页面使用共享相机中心估计 Sim(3) 后再叠加显示：

```text
https://9uh3pncmjr-8000.cnb.run/python_cpp_comparison.html?v=5
```

## 8. 评估和可视化

### 8.1 图像空间误差

`status.json` 中的 `reprojection_rmse_px` 是重建内部的像素重投影 RMSE。它反映模型对观测的拟合，不等于三维真值精度。

### 8.2 与相机真值比较

对于有 Strecha GT 的场景，使用独立评估脚本：

```bash
python3 scripts/evaluate_python_sfm.py \
  results/python_fountain_p11/sfm_data.json \
  data/Strecha/fountain-P11/gt/sfm_data.json \
  --output results/python_fountain_p11/evaluation.json
```

如果 GT 还不是 OpenMVG JSON，先用仓库的 OpenMVG 工具生成 GT 列表，或参考 `scripts/run_known_scene.sh` 中的 `openMVG_main_SfMInit_ImageListingFromKnownPoses` 调用。评估时只在重建完成后使用 GT，不把 GT 位姿作为普通增量 SfM 的输入。

### 8.3 本地查看点云

先构建可视化数据，再启动已有的可视化服务：

```bash
python3 scripts/build_visualization.py
python3 scripts/serve_visualization.py --port 8000
```

然后打开场景浏览器，或直接将生成的 PLY 转换/复制到 `reports/visualization` 中使用。Python/C++ 对比页支持并排、叠加、真实 RGB 和相机视锥开关。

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

- 图像文件是否能被 Pillow/OpenCV 解码；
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
- DTU 当前缺少标准 ObsMask，不能仅用本仓库文件报告标准 DTU completeness/accuracy。
- Tanks and Temples 是 8 图派生子集，没有官方完整场景真值。
- ETH3D 的部分 two-view 样例只能验证两视图流程；当前仓库没有把它们作为完整多视图基准。
- Python 结果与 C++ OpenMVG 结果必须先做相似变换对齐，再比较点云或相机。

## 11. 与 C++ OpenMVG 流程对照

C++ 基线使用：

```bash
scripts/run_paper_ac_scene.sh IMAGE_DIR OUTPUT_DIR FOCAL_PX NORMAL
```

Python 和 C++ 都可以使用相同图像、焦距和 SIFT 思路，但实现细节不同：Python 使用仓库中的 NumPy/OpenCV/SciPy 增量 SfM；C++ 使用编译后的 OpenMVG/OpenMVG AC-SfM 程序。因此应比较以下内容，而不是要求 PLY 字节级一致：

1. 注册相机数；
2. 稀疏路标点数；
3. 重投影 RMSE；
4. GT 相机中心和旋转误差；
5. Sim(3) 对齐后的点云形状和相机布局。

如需重跑当前 Fountain-P11 Python/C++ 对比页，先分别生成两个输出目录，再运行 `scripts/build_visualization.py` 中的 `build_python_cpp_comparison_page()`，或者重新执行项目已有的可视化构建命令。

## 12. 相关入口

- Python 增量 SfM：`scripts/python_ac_sfm.py`
- Python 已知位姿结构恢复：`scripts/python_known_pose_sfm.py`
- Python 上传和网页重建：`scripts/python_sfm_web.py`
- C++ OpenMVG 场景流水线：`scripts/run_paper_ac_scene.sh`
- Fountain 端到端复现：`scripts/reproduce_fountain_p11.sh`
- Python 实现进展和验证记录：`reports/python_openmvg_progress.md`
- 结果与数据集说明：`reports/reproduction_report.md`

## 13. 当前可视化数据的最新重建参数

本节对应的是当前 `reports/visualization/data.json` 中的 15 个场景，不是 Python `python_ac_sfm.py` 的默认参数。Python 管线本身未改动；以下参数用于 C++ OpenMVG 与 RGB-D 重建结果。

### 13.1 ETH3D courtyard_first25

默认 `run_all.sh` 使用 peak=0.0025，只注册 12/25 相机。当前页面使用更低峰值注册全部 25 张图：

```bash
cd /workspace
results/eth3d_high_sfm/run_scene_features.sh \
  data/ETH3D/high_res_multi_view/courtyard_first25/images/dslr_images \
  results/eth3d_high_sfm/courtyard_first25 \
  3411 0.00125 20 HIGH
```

结果：25/25 相机，71,401 点，重投影 RMSE 2.6446 px，位置误差 0.7185 m，旋转误差 11.8924°。

### 13.2 ETH3D meadow 与 meadow_exhaustive

两个 meadow 场景当前都使用 peak=0.00125。ULTRA 预设没有增加最终特征数，peak=0.000625 会使误差明显变差，均不采用。

```bash
cd /workspace

results/eth3d_high_sfm/run_scene_features.sh \
  data/ETH3D/high_res_multi_view/meadow/images/dslr_images \
  results/eth3d_high_sfm/meadow \
  3407 0.00125 20 HIGH

results/eth3d_high_sfm/run_scene_exhaustive_features.sh \
  data/ETH3D/high_res_multi_view/meadow/images/dslr_images \
  results/eth3d_high_sfm/meadow_exhaustive \
  3407 0.00125 20 HIGH
```

结果：两个场景均为 15/15 相机、3,112 点、重投影 RMSE 3.2017 px、位置误差 0.3536 m、旋转误差 4.2332°。

### 13.3 G1 RGB-D 度量融合

G1 场景不是纯视觉 SfM，而是配置驱动的 RGB-D 体素融合：

```bash
cd /workspace
python3 scripts/rebuild_rgbd.py --config configs/datasets/g1_rgbd.json
python3 scripts/build_visualization.py
```

关键参数：体素 0.03 m、像素步长 2、帧步长 1、深度 0.15–5.0 m、最多 600,000 点；页面显示抽样 300,000 点。输出 806 个相机标记。

### 13.4 可视化端离群点过滤

`scripts/build_visualization.py` 在打包页面时按鲁棒距离过滤极端野点，只影响显示点集，不改源 PLY、SfM 结果或评价指标：

```text
阈值 = max(10 m, median_distance + 4 × (p99_distance - median_distance))
```

当前实际剔除：`courtyard_first25` 25 点、`facade` 95 点、`meadow` 4 点、Castle-P30 ULTRA_XXXLOW 3 点。

### 13.5 重建整页

```bash
cd /workspace
python3 scripts/build_visualization.py
scripts/serve_visualization.sh
```

当前页面共 15 个场景，完整逐组复现步骤见 `reports/visualization/REPRODUCTION.md`。
