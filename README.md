# 多机器人牧群中的动态角色分配

多台机器人协作将羊群引导至目标区域。分配网络先为每个离群小组指定负责的机器人，行为分类器再根据最近 16 帧观测，决定继续驱赶主群（Drive）还是收集离群羊（Collect）。

仓库包含论文 V2 的仿真环境、训练权重和评测数据。真机定位与控制接口未包含在内。

## 快速开始

在 Linux 下使用 Python 3.12，从仓库根目录运行。复现原始轨迹时请使用 NumPy 1.26.2。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r src/requirements-lite.txt torch==2.7.0 gymnasium==1.0.0 numpy==1.26.2 pandas==2.3.0 scipy==1.15.1 matplotlib==3.10.3
bash scripts/evaluate_smoke.sh
```

快速测试让五种方法运行同一场景，结果写入 `evaluation/smoke_test/`。只想核对已有实验数据，可运行 `bash experiments/run.sh verify`。

## 主实验结果

每种方法运行 3,000 个配对场景，涵盖 1–3 台机器人、10–50 只羊和 0–3 个初始离群小组。每种配置重复 50 次，回合上限为 1,000 步。

| 方法 | 成功率 | 平均步数 |
| --- | ---: | ---: |
| **本文方法 V2** | **92.2%** | **482.2** |
| HPG | 80.3% | 607.7 |
| Outmost Push | 79.9% | 599.5 |
| Single Mixed PPO | 51.8% | 783.6 |
| Strombom | 44.0% | 788.0 |

[原始汇总表](evaluation/data/all_baseline_overall_summary_r50.csv) · [论文图表](evaluation/figures/) · [轨迹案例](evaluation/case_study/) · [动态分离实验](experiments/repeated_separations/README.md)

## 复现实验

| 任务 | 命令 |
| --- | --- |
| 主实验中的 V2 与 Outmost Push | `python scripts/run_v2_eval_suite.py --suite main` |
| 模块消融 | `python scripts/run_v2_eval_suite.py --suite ablations` |
| 规模、动力学和参数测试 | `python scripts/run_v2_additional_suite.py --suite all --workers 4` |
| 重绘论文图表 | `python scripts/make_v2_paper_figures.py` |
| 从逐回合记录重建诊断图 | `python scripts/make_v2_paper_figures.py --diagnostics` |

前三条命令默认复用已有结果。加 `--force` 会重新仿真并覆盖对应结果。绘图命令读取已有数据，输出至 `runs/v2_figures/`。

## 代码与数据

- [核心策略](src/herding_classifier_router_eval.py) · [仿真环境](src/herdingenv.py) · [运行参数](configs/router_config.json)
- [V2 权重](models/ours/) · [基线权重](models/baselines/) · [训练与数据来源](training/README.md)
- [逐回合记录](evaluation/results/) · [补充实验与复现步骤](experiments/README.md)
