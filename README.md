# Multiagent Herding

Code, trained models, datasets and evaluation results for dynamic role allocation in multirobot herding (locked v2.0).

## Method

The environment identifies the main flock and outlier groups. A learned assignment head assigns each outlier group to a herder. A real-trajectory behavior classifier processes each herder's assigned scene over 16 frames and predicts the Collect probability. The execution policy selects Drive or target-conditioned Collect, with completion-aware option locking (up to 90 simulation steps). Drive observations mask outlier fields. Sheep movement follows the threat-aware flock dynamics in `src/herdingenv.py`, including cohesion, separation, alignment and herder avoidance.

The active implementation is `ClassifierTopKTargetRouterPolicy` in `src/herding_classifier_router_eval.py`. This release does not use the historical PPO Joint Router. Skill outputs are continuous herder actions consumed by the simulation environment, not Vicon coordinates or TCP commands. Physical-robot integration is not included.

## Models

All proposed-method checkpoints are in `models/ours/`:

| Checkpoint | Purpose |
| --- | --- |
| `assignment_head_v2.pt` | Outlier-group ownership scoring |
| `real_behavior_classifier_v2.pt` | Temporal Drive/Collect classification |
| `drive_skill_v2.pt` | Main-flock driving |
| `collect_skill_v2.pt` | Target-conditioned collection |

Baseline checkpoints are in `models/baselines/`. Runtime settings are documented in `configs/router_config.json`; the evaluation entry points explicitly pass the locked options.

## Run

Use Python 3.12 and PyTorch for the frozen V2 replay. Run these commands from the repository root.

```sh
python -m pip install -r src/requirements-lite.txt numpy==1.26.2
bash scripts/evaluate_smoke.sh
```

The smoke script runs a fixed scenario across the proposed method and baselines and writes `evaluation/smoke_test/`. Bash is required for this entry point. The larger Python entry points are:

```sh
python scripts/run_v2_eval_suite.py --suite main
python scripts/run_v2_eval_suite.py --suite ablations
python scripts/run_v2_additional_suite.py --suite all --workers 4
```

Existing evaluation records are reused by default; `--force` reruns the main/ablation suite. These suites are substantially larger than a smoke test.

## Additional experiments and figures

See [reproduction instructions and results](experiments/README.md) for the held-out classifier evaluation, paired allocation controls, short-budget Drive training and repeated flock separations. The frozen V2 evaluation requires NumPy 1.26.2 to reproduce the historical episode records. Install the [experiment dependencies](experiments/README.md#run-new-simulations) before running these commands.

```bash
bash experiments/run.sh verify
bash experiments/run.sh smoke
python scripts/make_v2_paper_figures.py
```

The first command checks the archived records. The second runs a short simulation check. The plotting command generates updated figures and summary tables in `runs/v2_figures/`. Use `--output PATH` to select another directory. Some historical scripts under `evaluation/provenance_scripts/` and `training/skills/` depend on additional training logs or the original research workspace.

## Data And Results

- `training/`: classifier and assignment training, assignment dataset snapshot, skill-training utilities.
- `evaluation/results/`: episode records, summaries and result plots.
- `evaluation/data/`: derived evaluation and classifier representation data.
- `evaluation/case_specs/`: fixed evaluation cases and seeds.
- `evaluation/case_study/`: recorded trajectories and visualizations.
- `evaluation/figures/`: experimental result visualizations.

The archived matched evaluation uses 1-3 herders, 10-50 sheep, 0-3 initial outlier groups and 50 repeats per condition (3,000 episodes per method). Recorded success: proposed v2 92.2%, HPG 80.3%, Outmost Push 79.9%, Single Mixed PPO 51.8%, Strombom 44.0%. These are supplied experiment results, not a new evaluation of this export.

Original animal trajectories are not included. Re-training the classifier requires external SHOAL/Ovis data and preprocessing outputs. Some historical plotting utilities also require original training logs. See `DATA_PROVENANCE.md`.

## Export Scope

This repository was prepared from the supplied research archive. Manuscripts, bibliography and LaTeX sources are excluded. Experimental graphs remain as result artifacts. Model weights and recorded results are preserved. `EXPORT_MANIFEST.json` records source hashes from the original export. `CHECKSUMS.sha256` covers the current distribution, including the updated plotting tools and the subsequent experiments.

No software or model license is inferred by this export.
