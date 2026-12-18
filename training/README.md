# 模型训练与数据来源

[主实验](../README.md)直接加载 [V2 权重](../models/ours/)。重新训练分类器和行为策略时，需要另行准备真实轨迹及其预处理结果。

## 模型与输入

| 模型文件 | 用途 |
| --- | --- |
| `assignment_head_v2.pt` | 为每个离群小组选择一台负责收集的机器人 |
| `real_behavior_classifier_v2.pt` | 根据 16 帧观测估计 Collect 概率 |
| `drive_skill_v2.pt` | 驱赶主群，输入中屏蔽离群羊信息 |
| `collect_skill_v2.pt` | 根据指定目标收集离群羊 |

执行时，机器人会保持当前收集动作，直至满足完成条件或达到 90 步上限。具体参数见[策略配置](../configs/router_config.json)。

## 行为分类器

真实示范来自 SHOAL 和 Ovis 的牧羊犬与羊群轨迹。Drive 标签表示驱赶主群，Collect 标签涵盖接近离群羊并引导其归群的过程。预处理会剔除行为不明确的片段。

1. [提取轨迹特征](classifier/collect_drive_analysis.py)，描述牧羊犬、主群、离群小组和目标的相对状态。
2. [生成行为标签](classifier/relabel_highlevel_real.py)，得到 2,482 个高置信窗口，其中 Drive 1,961 个、Collect 521 个。
3. [训练时序分类器](classifier/train_entity_relation_classifier.py)。原始平衡子集每类 521 个窗口。

原始划分中，156 个测试窗口有 151 个与训练窗口在时间上重叠，其中 135 个共享采样帧。评估跨场次泛化时，请查看[按完整场次留出的结果](../experiments/supplementary/results/cv_seed.csv)和[各折划分](../experiments/supplementary/results/cv_split.csv)。

## 分配网络

[训练数据快照](assignment_head/dataset/)保存了合并后的样本。[训练脚本](assignment_head/train_assignment_head.sh)可重新采集仿真样本，按离群小组计算交叉熵损失，并将新结果写入 `training/assignment_head/output/`。原始训练配置和记录见[训练日志](assignment_head/final_training/)。

```bash
bash training/assignment_head/train_assignment_head.sh
```

## 驱赶与收集策略

[行为克隆脚本](skills/run_target_conditioned_bc_stage.py)使用示范初始化策略，随后在[仿真环境中训练 PPO](../src/herding_marl_sb3_skill.py)。短预算对照的训练条件和外部文件见[补充实验](../experiments/README.md)。

仓库提供窗口索引、预测结果和训练记录。原始动物轨迹、外部示范编码器及部分历史绘图脚本依赖的完整训练日志需另行准备。
