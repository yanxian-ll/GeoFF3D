# Dense N-view 模型能力评测

独立于 `benchmarking/` 的大场景重建评测，支持当前仓库的 GeoFF3D、Pi3、VGGT
及 Pi3/VGGT 微调权重。默认评测 8、16、24、32 views，支持完整结果断点续跑。

```bash
bash model_benchmarking/bash_scripts/baselines/geoff3d.sh 0
bash model_benchmarking/bash_scripts/baselines/pi3.sh 0
bash model_benchmarking/bash_scripts/baselines/vggt.sh 0
bash model_benchmarking/bash_scripts/baselines/pi3-ft.sh 0
bash model_benchmarking/bash_scripts/baselines/vggt-ft.sh 0
bash model_benchmarking/bash_scripts/baselines/summarize_models.sh
```

第一个参数为 CUDA 设备编号；第二个参数 `--overwrite` 强制重算。
通过 `SETTINGS='1 8 8;1 16 16'` 设置 batch size、视图数、seed，以分号分隔多组。
通过 `NUM_WORKERS`、`EXPERIMENTS_ROOT`、`BENCHMARK_DATASET` 调整工作线程、输出和数据配置。
权重环境变量见各模型脚本。数据路径沿用 `configs/machine/aws.yaml` 和既有环境变量。

GeoFF3D 使用 `world_translation` task（RGB + 世界坐标平移）和 `sim3_yaw` 对齐；
Pi3/VGGT 使用 `images_only` task 和 `sim3` 对齐。可通过 `ALIGNMENT_METHOD` 覆盖。
报告包含姿态、点云、深度、相对几何、射线和尺度指标；指标定义见
`model_benchmarking/uav_dense_n_view/`。输出位于
`experiments/model_benchmarking/dense_<views>_view/<model>/<alignment>/`。

本次同步保留 GeoFF3D 原有模型和依赖，不包含 Next 专属模型的启动器。
