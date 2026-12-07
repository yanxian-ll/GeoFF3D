# 实验 4：GNSS/IMU 噪声、漂移与缺失先验鲁棒性

只运行完整 GeoFF3D（D 组后端：GA-Sim + GA-Rigid）。固定沿用 UseGeo D1、
UAVFF3D-Real NF01、UAVScenes Town01（stride=3）三个场景。
所有条件统一 `footprint_estimation=sequential`、XY 分块、518 分辨率、30/8 chunk budget、
预测 ray/depth 传播、相同过滤/融合/评价流程，不使用参考深度构建分块。

建议先跑 roll/pitch 快速组，再跑完整组。

```bash
conda activate geoff3d
# 快速组：自动包含新 baseline，4 条件 × 3 场景 = 12 次完整重建
bash benchmarking/bash_scripts/prior_robustness/run_all.sh \
  --cases roll_pitch_1deg roll_pitch_3deg roll_pitch_5deg --cuda-device 0

# 完整组：15 条件 × 1 seed × 3 场景 = 45 次完整重建
bash benchmarking/bash_scripts/prior_robustness/run_all.sh --cuda-device 0

# 多种子快速组：4 条件 × 3 seeds × 3 场景 = 36 次
bash benchmarking/bash_scripts/prior_robustness/run_all.sh \
  --cases roll_pitch_1deg roll_pitch_3deg roll_pitch_5deg \
  --seeds 930001 930002 930003 --cuda-device 0
```

加 `--dry-run` 只打印命令并检查路径，不启动模型、不写入结果。
`--overwrite` 强制重新运行；默认按参数、相关实现及权重大小/mtime 指纹跳过完成项。
`--output-root` 改输出目录；`GEOFF3D_CHECKPOINT` 可改权重。
用同样的 `--cases` / `--seeds` 加 `--summary-only` 可仅重新汇总，不使用 GPU。
脚本自动补齐每个条件所需的参考条件，不会拿缺失的基线算改善比例。

## 条件定义

| 条件 | 在独立噪声 baseline 上的变化 |
|---|---|
| baseline | 平移 std=[0.5,0.5,0.8] m；roll/pitch/yaw std=[0,0,1]° |
| clean | 上述随机扰动全部关闭，外部先验保留 |
| roll_pitch_1deg / 3deg / 5deg | roll/pitch std 为 1/3/5°，yaw std 仍为 1° |
| translation_bias | 平移加入固定 [1,1,2] m 偏置 |
| rotation_bias | 世界 XYZ 角加入固定 [2,2,3]° 偏置 |
| correlated_rp3 | 与 roll_pitch_3deg 相同噪声幅度，改为 rho=0.95 的平稳 AR(1) |
| linear_drift | 从 0 线性增加到平移 [2,2,3] m、世界角 [3,3,3]° |
| missing_rotation_25 / 50 / 75 | 全局随机缺失 25/50/75% 旋转测量，平移全部保留 |
| missing_pose_25 / 50 / 75 | 同一批视图缺失 25/50/75% 平移和旋转测量 |

baseline 的随机平移 XY 向量范数最大 2 m，Z 最大 2 m；yaw 最大 3°。
roll/pitch 设置按各自 3×std 截断。截断只作用随机噪声，不截掉故意加入的偏置/漂移。
AR(1) 在所选帧索引上定义，具有截断前单位边际方差；不是按物理秒数定义的 IMU 模型。
线性漂移也以所选序列起点/终点定义。所有误差为合成条件，不声称已由真实机载日志校准。

## 新协议与旧实验的区别

旧函数中的 yaw 会同时旋转相机中心；本实验显式启用 `pose_robustness.enabled=true`，
采用 `R_noisy = Rz(yaw) Ry(pitch) Rx(roll) R_ref`、`t_noisy = t_ref + delta`。
因此旋转噪声不会附带绕世界原点的平移误差。
旧模式默认保持不变，前 1–3 个实验的历史结果不与此 baseline 混用。
本实验的 baseline 必须重新运行，不能直接抄原论文或其他实验的数值。

## 缺失先验的边界

- 保留全部图像和未扰动参考相机，仅隐藏测量，不把缺失先验等同于删帧。
- 每帧可用性存为 `translation_prior_available` / `rotation_prior_available`。
- 网络收到逐视图 `world_translation_mask` / `world_rotation_mask`；缺失平移条件值置零。
- 缺失旋转在推理 metadata 中用单位矩阵占位；不保留隐藏的真实旋转。
- 缺失位置仅由保留的**带噪**平移测量按帧索引线性插值；边界外取最近保留值。
  这些估计值供分块 bookkeeping 使用，不作为网络条件或配准锚点。
- 重心计算、足迹预跑锚定、每块配准、最终全局配准统一排除缺失平移。
- 相同 seed 的缺失位置集合在 25/50/75% 之间嵌套，平移/旋转流、dropout 流互相独立。
- 不额外强制为每个块补回真值锚点。全局保留不足 3 个平移锚点，或足迹预跑某块无法锚定，
  会如实失败；失败计入汇总。网络自己的 inference mask 不会补回隐藏观测。
- `gt_cams` 仅用于参考输出与评价。修改隐藏 GT 不应改变构造的推理先验，已有回归测试覆盖。

## 输出与解释

默认 `experiments/benchmarking/prior_robustness/`：

- `results.md`、`results.csv`：条件、成功/失败数量、逐场景/seed 指标、宏平均及与参考的配对差值。
- `<case>/seed_<seed>/<dataset>/<scene>/`：完整重建输出。
- `prior_robustness.json`：精确参数、可用性 mask、实际缺失比例、误差样例和噪声约定。
- `raw_metrics.json`：不做 GT Sim(3)/ICP 的原始世界坐标评价。
- `run_state.json`：命令、配置、权重/实现指纹、返回码和失败原因。

汇总报告 Raw ATE/CD/GDE/F@5、Aligned ATE/CD/F@5、S3D/Sz，
以及实际保留先验比例、相机尺度偏差、失败锚定块数和运行时间。
原有 aligned evaluator 会重载参考 RGB-D；raw 使用导出的参考样本，
两者是分别报告的协议，不用于宣称严格的 matched-reference ICP 前后差值。

每个 seed 先对三个场景作宏平均，再报告跨 seed 的均值 ± 样本标准差；
只有一个 seed 时标准差为 n/a。任何选定场景/seed 未完成或失败，该条件的相应宏平均显示 pending，
不以幸存场景均值代替；完成数、失败数和原因仍会报告。
`correlated_rp3` 与同幅度的 `roll_pitch_3deg` 配对，而不是与低噪声 baseline 配对。
其余条件与相同 seed、相同场景的新 baseline 配对。只允许声明过的扰动参数改变，
默认配置、权重或实现不匹配时标记不可比较。

参考几何是数据集 RGB-D，并非独立测量的测绘级真值。
