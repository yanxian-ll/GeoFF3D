# 实验 3：统一 Footprint Estimation 流程

固定沿用前三个场景：UseGeo D1、UAVFF3D-Real NF01、UAVScenes Town01（stride=3）。
默认运行 GeoFF3D/Pi3X × prior/sequential × 3 场景，共 12 次完整重建。
不自动启动训练，也不复用缺少新计时与协议记录的旧结果。

```bash
conda activate geoff3d
# 查看 12 条命令，不启动模型，不写入汇总
bash benchmarking/bash_scripts/footprint/run_all.sh --dry-run
# 正式运行，完成每个场景后自动汇总
bash benchmarking/bash_scripts/footprint/run_all.sh --cuda-device 0
```

| 模型 | 初始锚定 | 层次对齐 | 网络先验 |
|---|---|---|---|
| GeoFF3D | GA-Sim | GA-Rigid | 带噪平移/旋转、预测 ray/depth |
| Pi3X | Sim(3) | Sim(3) | 带噪 full pose、预测 ray/depth，已修复深度缓存单位 |
| VGGT（可选） | Sim(3) | Rigid | 无网络几何先验，无深度传播 |

GeoFF3D 后端对应实验 1 的 D，Pi3X 对应 A（不是原始 launcher 默认的 rigid）。
同一模型的两种模式固定所有后端、输入噪声、518 分辨率、30/8 chunk budget、
过滤、融合和评价参数，只改变 `footprint_estimation`。
两种模式明确固定 `footprint_axes=xy`，避免 prior 自动选轴与 sequential XY 引入额外变量。

- `prior`：使用参考深度及带噪输入相机生成足迹，属于参考几何辅助分块。
- `sequential`：按时间分块预跑当前模型，用预测点云生成足迹；不输入参考深度。
  预跑仍使用模型支持的输入位姿先验以及预测到输入位姿的外部配准。
- 统一的是估计流程，并非要求不同模型/来源产生完全相同的足迹和分块。
- footprint 预跑使用固定的逐块 torch 种子；正式空间块也保留原有固定种子。
- 不声称不同模型具有完全相同的网络先验接口、传播能力或训练预算。

默认输出：`experiments/benchmarking/footprint/`。

- `results.md` / `results.csv`：逐场景指标、完整成对的三场景宏平均、sequential−prior 差值。
- `<model>_<mode>/<dataset>/<scene>/`：完整推理结果及原有 aligned evaluator 指标。
- `run_state.json`：命令、配置快照、checkpoint 大小/mtime、相关代码指纹、退出码和进程耗时。
- `footprint_time.json`：足迹预处理耗时。sequential 包含预跑模型初始化及加载权重；prior 包含深度 IO。
- `reconstruction_time.json`：从轻量 manifest 加载到最终 RRD/eval 数据导出，包含所有中间 IO、
  footprint、模型加载与重建，不包含后续 GT 指标评价和可选 deferred 导出。

`Wall_s` 额外包含进程启动和 GT 指标评价；不要将其与 `Reconstruction_s` 混为一谈。
原 `processing_time_seconds` 的 kernel 计时定义保持不变，仍不包含 footprint 时间。
结构表报告 chunk 数、平均 core/overlap 视图数、seam 有效/总邻接边数、失败锚定块数。
质量表包括 GT-aligned CD/ATE/F@1/F@5、raw GDE，以及 S3D/Sz。
峰值显存先取足迹预跑和正式重建两阶段的最大值。
宏平均仅在同一模型全部选定模式/三个场景齐全时给出，峰值显存取三个场景最大值。
缺失、失败或两种模式的协议/checkpoint/实现不匹配时显示状态，不以零补齐或直接求平均。

```bash
# 原命令可续跑；输入协议/权重或相关代码变化后不复用旧缓存
bash benchmarking/bash_scripts/footprint/run_all.sh --cuda-device 0
# 强制重跑
bash benchmarking/bash_scripts/footprint/run_all.sh --cuda-device 0 --overwrite
# 只重建汇总，不使用 GPU
bash benchmarking/bash_scripts/footprint/run_all.sh --summary-only
# 加入 VGGT，总共 18 次
bash benchmarking/bash_scripts/footprint/run_all.sh --methods geoff3d pi3x vggt --cuda-device 0
# 只运行 GeoFF3D 的两种来源，共 6 次
bash benchmarking/bash_scripts/footprint/run_all.sh --methods geoff3d --cuda-device 0
```

checkpoint 可用 `GEOFF3D_CHECKPOINT`、`PI3X_CHECKPOINT`、`VGGT_CHECKPOINT` 分别覆盖。
自定义输出使用 `--output-root /path/to/results`。只跑单种来源可用 `--modes sequential`；
此时不生成 prior/sequential 差值，正式成对结果仍应完成两种模式。
失败场景不会阻断其他实验，最终非零退出码提示有缺失/失败项。
参考来自数据集 RGB-D，不等同独立测量的测绘级真值。
