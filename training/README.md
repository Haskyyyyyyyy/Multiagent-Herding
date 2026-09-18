# Training Code And Provenance

The four checkpoints in `models/ours/` are the frozen artifacts used by the
paper evaluation. The training scripts in this directory document the
available training procedures and data preparation; they are not required for
running the locked evaluation.

## Classifier

`classifier/collect_drive_analysis.py` extracts trajectory descriptors from
the external SHOAL and Ovis data, `classifier/relabel_highlevel_real.py`
creates the high-confidence DRIVE/COLLECT windows, and
`classifier/train_entity_relation_classifier.py` trains the temporal
classifier. The raw trajectory files are not redistributed in this archive.
Their expected organization and the real-data split are described in
`../DATA_PROVENANCE.md` (additional source-specific inputs are needed for training).

## Assignment Head

`assignment_head/dataset/` is the frozen training snapshot used for the
accepted assignment head. The merge and training scripts reproduce the group
cross-entropy training interface. The final metadata and training log are in
`assignment_head/final_training/`.

## Behavior Policies

`skills/run_target_conditioned_bc_stage.py` records the behavior-cloning
initialization used before PPO adaptation. The PPO adaptation itself is part
of the environment training workflow recorded in the model manifest and is
represented by the frozen `drive_skill_v2.pt` and `collect_skill_v2.pt`.
The optional historical curve scripts require the training logs from the
original training workspace; those logs are intentionally excluded from this
public archive.

## Reproducibility Boundary

Re-training requires the external animal trajectories, the corresponding
behavior-window preprocessing outputs, and the exact PyTorch/CPU environment.
The archive therefore makes the locked checkpoints and evaluation records
reproducible, while documenting the additional inputs required for a new
training run.
