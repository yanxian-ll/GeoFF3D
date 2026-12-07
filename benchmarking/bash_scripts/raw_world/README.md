# 实验 2：完整场景原始世界坐标精度

默认只评估和报告实验 1 的 D 组（GeoFF3D + GA），固定复用以下三个场景的完整输出：
UseGeo D1 (`dataset1`)、UAVFF3D-Real NF01 (`nanfang_ndir2`)、
UAVScenes Town01 (`interval5_AMtown01`，沿用 stride=3)。
不重新加载网络，不需要 GPU，也不重建或覆盖第一实验的输出。

```bash
conda activate geoff3d
bash benchmarking/bash_scripts/raw_world/run_all.sh --dry-run
bash benchmarking/bash_scripts/raw_world/run_all.sh
```

默认输入 `experiments/benchmarking/crossed_metric_depth_enabled/`，
默认输出 `experiments/benchmarking/raw_world/`：

- `results.md`：D 组逐场景 raw 表、同参考数据的 aligned 表、三个场景的宏平均。
- `results.csv`：全部数值和状态。
- `<arm>/<dataset>/<scene>/metrics.json`：原始指标、对齐比较指标、输入文件指纹和协议。

每场景结束自动更新汇总。缺失输入或失败不会以零补齐；完整的相同场景面板齐全后才给宏平均。
再次运行会校验输入大小/mtime 和参数指纹，复用匹配结果；`--overwrite` 可强制重算。
脚本结束非零退出表示存在失败项，详见 Markdown 的备注和终端日志。

```bash
# 只算 raw，不做额外的 aligned 比较（后者本身允许借助 GT）
bash benchmarking/bash_scripts/raw_world/run_all.sh --raw-only
# 修改输出位置；同一输出目录会被本次选定的方法和协议重新汇总
bash benchmarking/bash_scripts/raw_world/run_all.sh --output-root /path/to/raw-results
```

## 指标定义

- Raw ATE：最终导出相机中心与未扰动参考相机直接比较的 RMSE，米。
- Raw rotation：预测与参考相机的旋转角误差均值，度。
- Raw GDE：`angle(R_pred.T @ z, R_ref.T @ z)` 的相机均值，度。
- Raw Accuracy/Completeness：两方向最近邻距离均值，米。
- Raw CD：两个方向距离均值之和，与仓库已有 CD 定义一致。
- Raw F@1/F@5：距离阈值 1/5 米，表中使用 0–1 比例。
- Scale bias：匹配相机对的 `distance_pred/distance_ref` 中位数与 1 的绝对偏差，百分比。
  至多采样 10000 对，过滤参考基线为零的相机对；只是诊断，不把估计尺度作用于输出。
  JSON 同时保留带符号偏差。

## 对齐与数据边界

raw 分支只读取 `eval/pred_cameras.npz`、`gt_cameras.npz`、`pred_points.ply`、
`gt_points.ply`。不读取 `aligned_metrics/`，不拟合 GT Sim(3)、不做 ICP、
不重新居中，不估计或应用坐标变换；保留推理流程使用带噪输入先验的内部锚定。
原始坐标系必须是同一数据集世界坐标系，脚本检查导出坐标声明和完整相机覆盖。

aligned 比较分支单独复用原有 Sim(3)/ICP evaluator，对相同导出的预测与参考点云重算，
使用与 raw 相同的点数预算、阈值、采样种子。这样 raw/aligned 的差别来自评价对齐。
不能直接复用第一实验的 CD 做这项成对比较：第一实验会另从 RGB-D 重新采样参考点云，
这里的已导出参考样本可能不同，因此重算的 aligned 值也可能与第一实验略有差别。

参考来自数据集原始相机和 RGB-D 几何，不等同独立测量的测绘级真值。
这些输出仍继承第一实验使用参考深度构建 footprint 等条件，不能称为无参考深度的部署实验。
本轮只评价最终完整 SLRF 输出；不声称已经补充“分块初始化前/后”的独立对照。
