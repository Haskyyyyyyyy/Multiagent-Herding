# 补充实验

这里分别报告分类器泛化、静态场景对照、短预算训练和动态分离实验。各项实验使用不同的样本或任务条件，结果分别统计。

## 查看结果

| 实验 | 规模 | 数据 |
| --- | --- | --- |
| 跨场次行为分类 | 12 场 × 4 种输入 × 3 个种子 | [分数](supplementary/results/cv_seed.csv) · [划分](supplementary/results/cv_split.csv) · [窗口重叠](supplementary/frozen_windows.csv) |
| 固定权重对照 | 39,600 回合 | [配对结果](supplementary/results/compatible_summary.csv) · [历史记录核对](supplementary/results/compatible_reproduction.csv) |
| Drive 示范对照 | 21,600 个评测回合 | [初级课程](supplementary/results/early_summary.csv) · [混合难度](supplementary/results/mixed_summary.csv) · [训练进度](supplementary/results/training_checkpoints.csv) |
| 持续发生分离事件 | 18,480 回合 | [实验设计与结论](repeated_separations/README.md) · [配对差异](repeated_separations/results/paired.csv) |

## 复现命令

在仓库根目录运行。只核验已有记录时，安装 NumPy、pandas 和 SciPy 即可。运行仿真请先按[首页](../README.md)配置 Linux 和 Python 3.12 环境。

```bash
bash experiments/run.sh verify
WORKERS=4 bash experiments/run.sh smoke
WORKERS=4 bash experiments/run.sh paired
WORKERS=4 bash experiments/run.sh dynamic
```

- `verify` 检查场次划分、逐回合结果、分离事件和配对统计，无需 GPU。
- `smoke` 对照 48 个无扰动回合，再运行两个五次分离场景和四个静态对照回合。
- `paired` 让六种策略分别评测 3,000 个场景。原版和原消融合计 6,000 个回合可与历史记录逐项核对。
- `dynamic` 运行重复分离、独立验证和迁移实验，生成逐回合记录、逐事件记录和配对效果图。

各命令可独立运行。仿真结果写入 `runs/` 下的新目录。默认使用 4 个并行进程，运行时请保留 Python 断言。

## 如何解读数据

**分类器。** 每折留出一个完整场次测试，训练、验证、测试场次互不重叠。原平衡子集（`subset`）的平均平衡准确率为 73.10%，全部高置信窗口（`tokens`）为 72.84%。`nogoal` 屏蔽目标代理，`backward` 还将速度改为后向差分。原始窗口分类结果及重叠情况见[训练说明](../training/README.md)。

**静态场景。** `full` 是 V2，`all` 仅改变分类器可见范围，`near` 将离群小组交给最近的机器人，`geom` 根据有无分配目标切换角色，`both` 同时使用两条几何规则。`legacy` 同时改变可见范围和目标选择。汇总表中 `H=0` 表示合并所有机器人数量，`saved` 为正表示 V2 更快。V2 和 `both` 的成功率分别为 92.20% 和 93.17%（配对检验 p = 0.059）。

**短预算训练。** 每组使用 3 个训练种子，比较真实动作、重新标注的真实观测、仿真专家示范和随机初始化。训练 262,144 步时，仿真专家组在两套课程中成功率最高。V2 的 Drive 最终权重训练了 45,790,272 步，短预算结果仅反映早期迁移。

## 完整补充训练

需另外准备 SHOAL 和 Ovis 原始轨迹、Drive 示范样本及外部项目依赖。`TRAJECTORY_ROOT` 下应包含以下文件。

- `trajectory_behavior_analysis/highlevel_real_only_bundle/clustering/balanced_highlevel_labeled_windows.csv`
- `real_imitation_skills/target_conditioned_imitation.py`

同一随机种子在不同 NumPy 版本下可能生成不同轨迹。训练环境使用 PyTorch 2.7.0、CUDA 12.8 和 NumPy 2.5.4，对应 `current`、`fresh` 和 `mixed`。复现历史结果的环境使用 NumPy 1.26.2，对应 `compatible` 和 `early`。

```bash
export TRAJECTORY_ROOT=/absolute/path/to/trajectory-project
export DRIVE_SAMPLES=/absolute/path/to/real_target_conditioned_samples.csv
export PYTHON=/absolute/path/to/training-env/bin/python
export PYTHON_126=/absolute/path/to/evaluation-env/bin/python
GPU=0 WORKERS=4 TRAIN_JOBS=1 bash experiments/run.sh additional
```

`additional` 依次执行窗口核查、跨场次训练、静态对照、短预算训练及结果验证。每个 PPO 任务启动 8 个仿真环境，`TRAIN_JOBS` 控制并行训练任务数。硬件和浮点运算差异可能影响训练结果。
