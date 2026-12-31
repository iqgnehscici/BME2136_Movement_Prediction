# BME 2136 · 伸手前的 ECoG 预测与 β 功率

本目录对应汇报中的运动前预测与神经信号分析。第一页比较双腕匹配前后的分类表现，第二页分析 β 功率的时间变化和跨被试方向一致性。这里只保留产生这两页结果的实验及其核验代码。

## 先跑一遍

**带数据的复现包**已包含配对表、提取后的特征、电极表、无标记脑表面投影和一份结果。进入解压后的 `BME2136_code` 目录，在终端运行以下命令。

```bash
python -m pip install -r requirements.txt
python run.py
python verify.py
```

已安装依赖时可跳过第一行。建议使用 Python 3.11 至 3.13。运行时无需联网。默认读取 `data/`，将表格和 PNG、SVG 图写入 `results/`。可通过 `--out 目录` 指定其他输出位置，核验时传入同一参数。

快速模式重新拟合每一折的分类器，重新做逐样本逐电极的基线校正、脑区和跨被试统计，再重新画图。双腕配对、滤波和短时傅里叶变换已在准备特征时完成。**仅源码包**没有 `data/` 和 `results/`，请使用文末的原始数据命令。

## 对照两页汇报

| 要找的结果 | 代码入口 | 输出 |
| --- | --- | --- |
| 原低运动对照和重新匹配的双腕对照 | `matching.py` 的 `_Day.initial`、`_Day.pool`、`_shortlist`、`_assign` | `pairs_100.csv`、`pairs_0.csv`、`cross_pairs.csv` |
| 双腕、全部 85 通道、中央前回 6 通道、中央后回 5 通道 | `classification.py` 的 `build_features`、`classify` 和 `figures.py` 的 `bars` | `P01_AUROC.csv`、`P01_100ms_bar.png`、`P01_onset_bar.png` |
| P01 左半球电极分布 | `anatomy.py` 的 `p01_channels` 和 `grid.py` 的 `draw_grid` | `channels.csv`、`P01_grid.png` |
| 正样本与对照的 5 个脑区 β 功率曲线 | `beta.py` 的 `extract`、`log_power`、`corrected` 和 `figures.py` 的 `time_courses` | `epoch_selection.csv`、`P01_beta.csv`、`P01_regions_aligned.png` |
| 其他被试中央后回的变化方向 | `anatomy.py` 的 `cross_channels` 和 `beta.py` 的 `analyse` | `cross_channels.csv`、`cross_trials.csv`、`cross_subjects.csv`、`cross_group.csv` |

配对表和电极表位于 `data/`，重新提取时写入输出目录的 `rebuilt/`。其余结果直接在输出目录里。`run.py` 负责串起各步骤，`recordings.py` 读取 NWB，`cached_ranges.py` 只在本地项目缺少整份跨被试 NWB 时读取已有的数据库缓存。`verify.py` 独立核对结果，分析代码不会读取其中的参考数值。

## 第一页 · 两个 500 ms 窗口

现有 `BME_2136_presentation_cg.pptx` 内嵌的柱状图和讲稿中的 0.809 对应**提前 100 ms**。若要和第二页的零点对齐，选 `P01_onset_bar.png`。两者按不同时间窗分别匹配，配对数不同。以下各列为匹配前 → 匹配后 AUROC，随机水平为 0.5。

| 输入区间 | 对数 | 双腕 | 全部 85 通道 | 中央前回 | 中央后回 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [−600, −100) ms | 238 | 0.809 → 0.518 | 0.669 → 0.604 | 0.600 → 0.554 | 0.684 → 0.609 |
| [−500, 0) ms | 245 | 0.824 → 0.533 | 0.708 → 0.640 | 0.637 → 0.559 | 0.701 → 0.610 |

1. **初筛**。P01 使用第 3、4 天记录。先在同小时、同活动标签下用 8 Hz 网格找时间最近的低运动片段。要求双腕各自在 1 秒内的活动半径 ≤ 5 像素、速度第 95 百分位 ≤ 40 像素/秒。331 对经原实验共同队列的信号质量检查保留 329 对。代码中的额外窗口只用于复现原始样本筛选，不进入模型特征。
2. **重新匹配**。重新扫描相应小时的 30 Hz 双腕轨迹，候选可来自原低运动池之外。同一时间折、相同行为标签、左右腕分别处于相同的静止或活动类别后，再按每腕 15 项轨迹描述量筛选并优化平衡。匹配过程不以 ECoG 分类分数挑选负样本。
3. **公平比较**。每个时间窗内，前后两组共用能成功匹配的同一批伸手事件，仅更换负样本。每行的 `td`、`old_td`、`control_td` 分别是伸手、低运动对照、双腕匹配对照的窗口结束时间，单位为相对当天记录起点的秒数。右端点不计入。`h` 是提前量，单位为毫秒。
4. **分类**。双腕分类用 48 项运动特征。ECoG 在每个窗口内单向滤波，分别提取 13–30 Hz 和 70–110 Hz 两个频段的 log RMS。采用 5 个连续时间折，配对不拆分，训练窗和测试窗之间至少间隔 1 秒。每折只用训练集拟合标准化和逻辑回归（C = 0.01），合并折外分数计算 AUROC。
5. **电极分区**。按 MNI 坐标寻找最近的 AAL 标签体素，超过 5 mm 的触点不分区。全部 85 个可用通道中有 60 个网格电极。图中的脑表面是模板，定位是近似的。仅控制双腕运动仍无法排除其他部位的动作或情境差异。

## 第二页 · 从分类到 β 功率

- **样本**。用 [−500, 0) ms 的配对，不再重新匹配。为画时间曲线，分别从伸手和对照参考点前 3.5 秒到后 2 秒取片段。排除片段重叠、清醒标注不完整、额外伸手事件或信号不合格的整对样本。P01 的 245 对去掉 45 对重叠、8 对覆盖不全和 3 对含其他伸手事件，留下 189 对。每对的原因见 `epoch_selection.csv`。
- **时间轴**。500 Hz 采样，500 ms 窗长，50 ms 步长。每窗去均值，乘周期 Hann 窗，补零至 500 点，累加 13 ≤ f < 30 Hz 的功率，取 10 log₁₀。横轴是窗口结束时间，0 ms 只用伸手或对照参考点之前的 250 个采样点。0 到 500 ms 之间的窗口已经包含运动开始后的数据，只用于描述曲线。
- **基线**。对每个样本、每个电极分别减去 [−2.5, −2.0) 和 [−2.0, −1.5) 秒两个窗口的平均 dB 值。先对脑区内电极平均，再对样本平均。这里的 β 功率与第一页的分类特征采用不同的提取方法。
- **P01**。中央前回、中央后回、其余额叶、其余顶叶、颞叶分别有 6、5、15、5、29 个网格电极。中央后回在 0 ms 的伸手组为 −0.634 dB，对照组为 +0.034 dB，差值为 −0.668 dB。这是探索性趋势，不能由此断定分类器依靠该频段或脑区作出判断。
- **其他被试**。P03–P12 各取第 3 天，只分析各自的中央后回网格电极。355 对中保留 285 对。P12 的 3 对因重叠全部排除。其余 9 人中，8 人的平均“伸手减对照”小于 0，P04 的方向相反。未将 P01、P02 计入这 9 人。按人等权的均差为 −1.026 dB，按人重采样 20,000 次的 95% 百分位区间为 [−1.714, −0.384] dB。8/9 是变化方向的计数，不代表 8 人各自显著，也不衡量跨人模型泛化。

## 从原始记录重建

以下命令均在解压后的代码目录运行。重建会写入单独的输出目录。程序对 NWB 和已有数据库只读，缺失数据会报错。

### 原项目仍在旁边

带特征的版本可复用电极分区表和无标记投影，从头重做筛选、匹配、特征提取及后续分析。

```bash
python run.py --project .. --out results_raw
python verify.py --out results_raw
```

**仅源码版**也可以在原项目下运行。额外提供 AAL 图谱和表面模板，就能同时重建电极分区和脑表面。若解压位置不同，将下面的 `..` 替换为原项目根目录。

```bash
python -m pip install -r requirements.txt nibabel
python run.py --project .. --atlas-dir ../premovement/neuro/atlas --mesh ../BME2136_figures/surface_pial_left.mat --out results_raw
python verify.py --out results_raw
```

可选安装 `numba` 加速表面渲染。原项目提供 `ajile12/` 中的 P01 整份 NWB。其余被试优先使用整份 NWB，若不存在则使用 `premovement/dynamics/multi/` 中的 `dandi.json` 和各被试的 `ranges.sqlite`，以及 `BME2136_figures/onset/cross_subject/` 中各被试的 `additional.sqlite`。不导入原项目脚本。

### 在另一台电脑上使用完整 NWB

准备 [AJILE12 / DANDI 000055，版本 0.220127.0436](https://dandiarchive.org/dandiset/000055/0.220127.0436) 中 P01 第 3、4 天以及 P03–P12 第 3 天的 12 份 NWB。文件名形如 `sub-01_ses-3_behavior+ecephys.nwb`，允许直接放在同一目录或各自的 `sub-XX/` 子目录中。另需 [FieldTrip AAL 图谱](https://github.com/fieldtrip/fieldtrip/tree/master/template/atlas/aal) 中的 `ROI_MNI_V4.nii` 和 `ROI_MNI_V4.txt`，以及 [左半球模板](https://github.com/fieldtrip/fieldtrip/blob/master/template/anatomy/surface_pial_left.mat)。将下面的示例路径换成实际位置。

```bash
python -m pip install -r requirements.txt nibabel
python run.py --nwb-dir ./AJILE12 --atlas-dir ./aal --mesh ./surface_pial_left.mat --out results_raw
python verify.py --out results_raw
```

## 缓存文件

| 文件 | 保存内容 |
| --- | --- |
| `classification_100.npz`、`classification_0.npz` | 每对的三种输入依次为伸手、低运动对照、双腕匹配对照。双腕特征 48 维，ECoG 每个通道 2 个频段。另含配对时间、折号和通道索引 |
| `beta.npz` | 每位被试的配对时间、纳入状态、通道号和基线校正前的 β 功率。功率维度依次为样本对、条件、通道、窗口。P01 保留 101 个时间点，其他被试只留两个基线窗和一个目标窗 |
| `left_surface.npz` | 由 FieldTrip Colin27 表面计算的无标记投影。电极点由程序按 P01 坐标重新绘制 |

复现包不含原始 NWB、逐采样点的 ECoG 波形、整日视频轨迹、数据库、旧项目脚本或汇报文档。
