# 月光高度衰减与竖直台阶实验

独立实验脚本，不被 `almanac/` 或正式命令行导入，不更改星历、事件时刻或数据集文件。

在仓库根目录使用既有环境运行：

```powershell
conda run -n almanac python experiments/moonlight_smoothing/plot_moonlight.py
```

默认显式使用本次已验证的 2026 年 UTC+8、40°N、海拔 0 m 数据集，以及
`output/visual-update-20261102/moonlight_inputs_2026.npz` 本地月球显示缓存。
默认数据文件不存在时会报错，不猜测其他年份/地点，也不自动生成数据。
可用 `--run-dir`、`--moon-inputs` 与 `--output-dir` 指定匹配的输入与输出。

图像和 CSV 全部写到忽略版本管理的 `output/moonlight_smoothing/`：

- `height_fade.png`：只画高度权重，不含月相、晨昏抑制和 gamma。
- `height_weights.csv`：同一图中的三个曲线数据。
- `smoothing_comparison.png`：同一 2026 年满月附近区域的七种背景对照。
- `comparison.json`：参数、输入位置及高斯平滑的零值污染统计。
- `variants.npz`：用于局部复查的 RGB 图像，不能当作新星历数据。

原版高度权重是 `3u²-2u³`，`u=clip(h/12.5,0,1)`；25° 对照同时画
三次 smoothstep，以及在端点一、二阶导数都为零的五次 smootherstep：
`6u⁵-15u⁴+10u³`。月落时从高度图右侧向左侧读。

高斯实验只沿日期轴混合相邻行，sigma=0.45 天，端点不跨年卷回。
对照发现它会点亮部分原本为零的日采样，故没有直接用于正式版。
只插值已算出的 RGB 增量能改善过渡斜率，但仍保留非线性截断后的形状。
保形插值方案先将显示行加密到每天 17 行，用 PCHIP 重建月球高度、照亮比例和
太阳抑制输入，再应用选定的高度权重函数；仅添加月光的显示增量，保留太阳底图。
这些中间行只用于图像重建，不作为新的观测时间、事件时刻或星历数据。

本脚本保留全部候选方案便于对照。四种方案比较后，用户曾要求试画 D 方案全图，
随后选择亮度对照的③方案：保留 25° 五次 smootherstep，改为对 gamma 后的月光
RGB 增量做保形插值；早先的高度插值与 12.5° 对照结果保留。

## 单独比较四种方案

```powershell
conda run -n almanac python experiments/moonlight_smoothing/plot_moonlight.py --output-dir output/moonlight_smoothing/final
conda run -n almanac python experiments/moonlight_smoothing/compare_four.py
```

第二个脚本读取第一个脚本的 `final/variants.npz` 与 `comparison.json`，不重复计算星历，
也不改正式参数。可用 `--variants` 和 `--output-dir` 明确指定输入与输出。
默认输出到 `output/moonlight_smoothing/four_way/`：

- `four_way.png`：12.5° 原三次公式、25° 平缓五次公式，以及各自的高度 PCHIP 版本。
- `four_way_edge.png`：同一边缘的四宫格放大，上排无高度插值，下排有高度插值。
- `vertical_profile.png` 和 CSV：同一钟点的绿色通道剖面，统一 10%/90% 阈值。
- `formula_and_display.png`：分开显示原始高度权重及 gamma 后的绿色通道变化。
- `four_way.json`：输入配置、源图尺寸、剖面测量与数据 manifest 校验。

四个面板使用同一裁切范围、输出网格、画布大小、重采样方法和 RGB 标尺，
不独立归一化。“未插值”特指没有对高度做保形插值，仍包含旧流程的颜色图双线性放大。
源图尺寸差异在报告中明确保留，比较的是实际的旧版与新版流程。
剖面用 float64 双线性取样，避免 OpenCV remap 的插值表量化影响斜率测量。

## 插值高度还是亮度

```powershell
conda run -n almanac python experiments/moonlight_smoothing/compare_brightness.py
```

独立对比 D 方案的高度插值、gamma 前的线性强度保形插值、gamma 后的月光 RGB 增量保形插值、
gamma 后 RGB 增量双线性放大。统一使用 25° 五次高度公式、月相三次方、系数 0.60 和
每天 17 显示行。默认输出在 `output/moonlight_smoothing/brightness/`，包含局部四宫格、
上下文图、同一钟点剖面及 JSON；可用 `--output-dir` 指定其他输出位置。
对比只在有额外边界余量的局部区域重建显示，原始日期中心颜色逐值校验；不会改正式代码或参数。

正式背景已按用户选择采用上述③方案。对照输出中的“当前 D”是实验当时的基准说明，
历史图像保留，不代表现在仍使用高度插值。
