# 实验 1：Predictor × alignment 交叉消融

| 组别 | Predictor | 每块初始化 | 层次对齐 |
|---|---|---|---|
| A | Pi3X finetuned | Sim(3) | Sim(3) |
| B | Pi3X finetuned | 输入方向初始化，再 GA-Sim | GA-Rigid |
| C | GeoFF3D stage 2 | Sim(3) | Sim(3) |
| D | GeoFF3D stage 2 | GA-Sim | GA-Rigid |

场景复用 Table 4：UseGeo D1、UAVFF3D-Real NF01、UAVScenes Town01
（Town01 stride=3）。A 是受控的 full-Sim(3) baseline，和原 Pi3X launcher
默认的 rigid 层次对齐不完全相同，不能直接当作论文已有结果。

```bash
export PATH=/opt/conda/envs/geoff3d/bin:$PATH
bash benchmarking/bash_scripts/crossed/run_all.sh --dry-run
bash benchmarking/bash_scripts/crossed/run_all.sh --cuda-device 0
python benchmarking/bash_scripts/crossed/summarize.py
```

脚本会依次运行全部四组、每组三个场景；每组结束后自动更新 Markdown 和 CSV。
个别场景失败时继续运行其余组，最后以非零退出码提示失败；失败/缺失指标保留 pending。
`--dry-run` 只打印命令，不改写汇总。

输出目录 `experiments/benchmarking/crossed_metric_depth_enabled/`，包含每组每场景的原始结果、
`results.csv` 和 `results.md`。已有完整结果会跳过；重跑用 `--overwrite`。
脚本固定协议参数，避免四组意外使用不同配置。

## 控制变量与解释边界

- 四组使用相同图像、518 分辨率、30/8 chunk budget、足迹树、噪声种子、
  confidence filtering、深度缓存配置、core fusion 和现有 GT 对齐评估。
  enabled 模式将 Pi3X 缓存深度转到位姿锚点尺度；legacy 模式只保证历史开关行为。
- 为获得完全一致且不依赖 predictor 的足迹，统一使用 `footprint_estimation=prior`。
  此模式读取数据集相机和参考深度，只用于分块；网络的 `depth_prior=pred`。
  **必须披露该参考深度辅助分块条件**，不可称为无参考深度的部署实验，
  也不可与 sequential 足迹的旧表直接混合求平均。
- B 使用 `meta['cams']` 中扰动后的相机旋转，绝不读取 `gt_cams` 或 GT 点云。
  对匹配相机计算 `R_input @ R_pred.T`，用 SO(3) chordal mean 得到每块全局旋转，
  同时旋转相机、点图和点云，再执行原有 GA-Sim。旋转初始化和耗时写入 alignment metadata。
  最终全局 gauge 恢复也只用 GA-Sim，避免恢复 full rotation 自由度。
- GeoFF3D 接收 split translation/rotation；Pi3X enabled 接收 full pose。
  B 另在模型外使用同源方向先验进行初始化。两者测量来源一致，
  接口和训练预算仍不同。本实验隔离 backend 与 predictor，不能证明训练预算等价。
- 当前噪声实现沿用仓库：yaw 会同时绕原点旋转相机中心 (`R_noise @ t + delta`)。
  因而它不等价于独立 GNSS 平移噪声；为保持四组一致，本实验不暗中修改噪声生成器。
  正式 rebuttal 需披露该边界，后续修复噪声定义时四组应一并重跑。
- CD、ATE、F1/F5 沿用已有 GT-aligned evaluator。新增汇总 GDE 从最终原始世界坐标
  相机旋转计算：`angle(R_pred.T @ z, R_gt.T @ z)` 的相机均值，单位度，
  不额外做 GT 旋转对齐。此指标应注明 full-scene raw GDE，与 Table 3 的模型消融分开。
- 汇总保留缺失项为 pending；只有三个场景齐全才给出对应宏平均，避免幸存场景偏差。

## 验证

`python -m pytest -q tests/test_crossed_orientation_alignment.py` 验证带任意倾斜的
旋转/尺度/平移恢复、相机/点云/点图一致性、组合变换可复现性和缺失输入报错。

## Pi3X 退化原因及修复（2026-10-25）

进一步检查旧仓库 `/opt/data/private/code/GeoFF3D` 的 `c0a740a` 提交发现：
`bash_scripts/benchmark/uav_dense_n_view_pose_align/pi3x_p_ft.sh` 和
`bash_scripts/benchmark/uav_dense_n_view_prior_robustness/run_pi3x_condition.sh`
显式指定了 `model/task=posed_sfm`（overall_prob=1、cam_prob=1）。
因此“旧评估均未启用网络先验”的说法不正确。后来 SLRF 默认 images_only 是另一条入口，
不能将其默认行为等同于论文所有实验的真实配置。

更具体的错误是 Pi3X 深度缓存单位不匹配：SLRF 在执行输入位姿 Sim(3) 锚定之前，
直接缓存 `preds['pts3d_cam'][...,2]`。Pi3X 原始预测有任意尺度，外部位姿却是米制。
网络条件开启后，下一块收到原始尺度深度和米制位姿，encode 使用深度均值归一化位姿时，
相对平移量会发生数量级错误。GeoFF3D 的原始输出已在锚定尺度，受此问题的影响不同。

既有 A/D1 日志：chunk 0 没有传播深度，anchor scale=626.774、残差=1.996 m；
chunk 1 输入 5 个深度先验后，scale=0.323、残差=40.202 m。
这是与单位错误吻合的观测，不代表修复后完整实验已验证改善。

修复：将缓存写入移到每块位姿锚定之后，对 Pi3X 缓存 `scale * local_z`。
尺度来自带噪输入位姿，不使用 GT。世界旋转和平移不作用于 camera-local z。
GeoFF3D 缓存尺度处理保持原逻辑。

现在默认 `pi3x_prior_mode=enabled`，真正开启网络 pose 条件和可用 ray/depth 条件；
`legacy` 仅保留为历史 SLRF images_only 对照，不应作为完成公平先验实验的最终设置。

```bash
# 修复后的正常实验，自动汇总到 crossed_metric_depth_enabled/results.md
bash benchmarking/bash_scripts/crossed/run_all.sh --cuda-device 0
# 历史 SLRF 开关对照，输出到 crossed_metric_depth_legacy/results.md
PI3X_PRIOR_MODE=legacy bash benchmarking/bash_scripts/crossed/run_all.sh --cuda-device 0
```

旧 crossed/、crossed_legacy/、crossed_enabled/ 结果不会自动复用到新目录。
修复通过深度单位、无效深度掩码、缺失视图和非法尺度测试；完整性能需要重跑确认。
旧 dense-n-view 脚本指向 16v/6d 权重，而当前脚本路径名为 8v/4d；
已用 mmap 读取当前 checkpoint args，确认 num_views=8、训练 cam_prob=0.5、depth_prob=0。
旧脚本的 16v/6d 路径和当前权重不能视作已确认同一文件。

每块 forward 前重置 torch RNG 为 `inference_seed + chunk_id`（本实验为 0），
固定 Pi3X 内部仍在 eval 模式执行的随机先验尺度归一化，确保 A/B 使用相同随机条件。
汇总还会核对四组保存的 chunk/core/overlap 索引完全一致。
