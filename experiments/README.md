# Additional experiments with the locked V2 policies

The two studies use the original V2 simulator. Their episode counts and success rates are separate from the published main grid. The [original V2 entry points](../README.md#run) still use the same policy, model weights and settings.

## Inspect the archived results

| Study | Records | Main files |
| --- | ---: | --- |
| Session-held-out classification | 12 sessions, four inputs, three seeds, 144 fits | [Per-seed scores](supplementary/results/cv_seed.csv), [fold membership](supplementary/results/cv_split.csv), [window overlap](supplementary/frozen_windows.csv) |
| Frozen policy controls | 39,600 episodes across two numerical environments and a new seed set | [Paired results](supplementary/results/compatible_summary.csv), [original replay](supplementary/results/compatible_reproduction.csv) |
| Short-budget Drive training | 21,600 evaluation episodes | [First stage](supplementary/results/early_summary.csv), [mixed difficulty](supplementary/results/mixed_summary.csv) |
| Repeated separations | 11,520 primary episodes, 4,800 confirmation episodes, 2,160 transfer episodes | [Policy definitions](repeated_separations/README.md), [paired effects](repeated_separations/results/paired.csv), [confirmation](repeated_separations/results/confirm_pairs.csv), [transfer](repeated_separations/results/initial_pairs.csv) |

For a read-only check of the tables from the repository root, use Python 3.12 with NumPy, pandas and SciPy. This checks the held-out splits, recorded predictions, matched outcomes, event counts and paired effects. No external trajectories or GPU are needed.

```bash
python -m pip install numpy==1.26.2 pandas==2.3.0 scipy==1.15.1
bash experiments/run.sh verify
```

## Run new simulations

Use Linux, Bash and a fresh Python 3.12 environment. The original CPU evaluation used Python 3.12.8, PyTorch 2.7.0, Gymnasium 1.0.0, NumPy 1.26.2, pandas 2.3.0, SciPy 1.15.1 and Matplotlib 3.10.3. The workers use the multiprocessing fork context. Keep assertions enabled.

```bash
python -m pip install -r src/requirements-lite.txt torch==2.7.0 gymnasium==1.0.0 numpy==1.26.2 pandas==2.3.0 scipy==1.15.1 matplotlib==3.10.3
WORKERS=4 bash experiments/run.sh smoke
```

The smoke check compares 48 unperturbed episodes with the archived reference, then runs two five-wave episodes and four static controls. Choose either longer evaluation independently. Each invocation prints a fresh directory under `runs/` and leaves the archived data untouched.

```bash
WORKERS=4 bash experiments/run.sh paired
WORKERS=4 bash experiments/run.sh dynamic
```

- `paired` scores six frozen policies on 3,000 matched scenarios each. It compares the original model and the historical ablation with 6,000 archived episodes.
- `dynamic` runs the [primary protocol](repeated_separations/plan.md), [diagnostic controls](repeated_separations/supplement.md), [confirmation](repeated_separations/confirmation.md) and [transfer](repeated_separations/initial.md). It regenerates episode and event tables and the paired effects plot. The controls use the same learned low-level skills. The schedules inject position perturbations in simulation. They do not model physical forces.

![Paired effects under repeated separation](repeated_separations/dynamic_effects.png)

Across 1,440 matched primary scenarios with repeated collection enabled, learned ownership and switching achieved 77.43% success against 71.74% for nearest ownership and a presence rule. The paired difference was 5.69 percentage points (95% bootstrap interval 3.06 to 8.40). With the original collection gate, V2 reached 89.17% and its geometric counterpart reached 87.85% (paired p = 0.222). Drive alone reached 89.03%. The measured gain applies to the two re-entry policies. Keep the separate follow-ups and the original static comparison distinct.

## Training and additional controls

The complete `additional` run needs an external trajectory project with SHOAL and Ovis data, the original balanced labels, the target-conditioned encoder and the Drive sample CSV. The repository includes derived window indices and predictions. It excludes the raw trajectories and external encoder. Use absolute paths. The required project files include

- `trajectory_behavior_analysis/highlevel_real_only_bundle/clustering/balanced_highlevel_labeled_windows.csv`
- `real_imitation_skills/target_conditioned_imitation.py`

The training environment used PyTorch 2.7.0 with CUDA 12.8 and NumPy 2.5.4. It needs the classifier and external project's dependencies. Set `PYTHON_126` to a separate interpreter with the frozen evaluation dependencies above. Different NumPy versions can change trajectories even with the same seeds. The two sets of archived results use separate prefixes.

```bash
export TRAJECTORY_ROOT=/absolute/path/to/trajectory-project
export DRIVE_SAMPLES=/absolute/path/to/real_target_conditioned_samples.csv
export PYTHON=/absolute/path/to/training-env/bin/python
export PYTHON_126=/absolute/path/to/evaluation-env/bin/python
GPU=0 WORKERS=4 TRAIN_JOBS=1 bash experiments/run.sh additional
```

This command runs the original window audit, session-held-out fits, paired controls, short-budget training and verification. Each PPO training job uses eight simulation environments. `TRAIN_JOBS` limits concurrent training jobs. The training logs and weights stay in the new run directory. Floating-point and GPU differences may affect training.

### Reading the supplementary tables

- `tokens` uses all 2,482 high-confidence windows. `subset` restricts the evaluation to the original 1,042 balanced windows. `nogoal` masks the goal proxy. `backward` also uses backward velocity differences. Each test session is disjoint from both training and validation. The original random split had 154/156 correct predictions, but 151 test windows overlapped a training window in time and 135 shared sampled frames. Held-out balanced accuracy averaged 73.10% on the subset and 72.84% on all windows.
- `compatible` uses NumPy 1.26.2. `current` and `fresh` use 2.5.4. `full` is V2. `all` changes classifier visibility alone. `near` assigns to the nearest Herder. `geom` switches on group presence. `both` combines nearest ownership with geometric switching. `legacy` changes visibility and target selection together. H = 0 pools all team sizes. Positive saved steps favor V2. On the static grid, V2 reached 92.20% and `both` reached 93.17% (paired p = 0.059).
- `early` and `mixed` compare real actions, relabeled real observations, simulated demonstrations and random initialization across three training seeds. At 262,144 transitions the simulated expert had the highest success under both protocols. The study covers early transfer only. The original V2 Drive checkpoint used 45,790,272 transitions.

The [input hashes](supplementary/results/input_hashes.csv) identify the experiment inputs, including external and intermediate files. The [training hashes](supplementary/results/trained_checksums.csv) identify checkpoints from those runs. The repository-wide [checksums](../CHECKSUMS.sha256) cover the distributed files.
