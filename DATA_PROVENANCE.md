# Data Provenance

The behavior classifier was trained on labeled windows from external SHOAL and Ovis sheep/dog trajectories. Raw animal trajectories are not included in this repository. The archive supplies preprocessing and training code, derived evaluation data, and the frozen classifier checkpoint.

Collect labels represent dog-driven outlier recovery, including approach and return toward the main flock. Drive labels represent movement of the main flock outside Collect windows. Ambiguous windows were excluded. The archived description reports 2,482 high-confidence windows (1,961 Drive, 521 Collect) and balanced training labels of 521 per class. These are source-reported statistics, not recomputed export results.

The classifier uses 16-frame windows with dog, core, three outlier and goal tokens. Frozen checkpoint loading is sufficient for evaluation. A full training reconstruction additionally requires the original trajectory inputs, preprocessing outputs and matching training environment.

Assignment training inputs and metadata are included under `training/assignment_head/`. Evaluation records and visualizations remain under `evaluation/`. Historical paths inside provenance metadata describe the source environment and are not local execution paths.
