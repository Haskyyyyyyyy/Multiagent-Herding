# Repeated separation evaluation

The fixed plan is in plan.md, and supplement.md documents the two additional controls. This package holds the full case manifest, episode and event records, analysis tables, plotting source, frozen source hashes and the replicable evaluation harness. The original V2 paper, weights and environment have not been changed.

## Reading the tables

- results/overall.csv, cohorts.csv, schedule.csv, cells.csv, herders.csv list raw rates as fractions. steps includes failures at 1,000. multi counts episodes with two or more onsets of a team Collect phase. A new phase starts when any Herder executes Collect immediately after a step with no collecting Herder.
- results/episodes.csv has one row per case and policy. The eight rows per case share the same initial state hash and random stream identifier per wave. results/events.csv records the actual sheep IDs, angles, distances, core size, early terminal cases and outcomes of each scheduled shock. Events that fail to place sheep remain in the primary analysis. No method can access the event times, IDs, or success labels as input.
- results/paired.csv uses positive benefit for the first method. Success, stable recovery and outlier fraction differences are percentage points. Steps saved and recovery time saved are in simulation steps. waves=0 denotes all schedules. A and B are the separate signed effects. The 95% interval resamples matched scenarios within all design cells including cohort. McNemar p uses discordant episode outcomes. Paired random sign flips on the episode metric use 20,000 draws for secondary metrics of the Learn/Both and V2/Rule contrasts. Holm-adjusted p_holm4 only covers four schedules within one contrast and metric, so additional subgroups and metrics remain exploratory.
- results/sensitivity.csv keeps scenarios in which both methods generated all requested groups (valid), or used all nominal distances (exact). The columns are differences in the same favorable direction as paired.csv. Such subsets are secondary, since feasibility can depend on previous actions.
- By-wave averages in by_wave.csv count a 60-step interval immediately after injection. stable requires the last of all displaced IDs to be back in the core for five consecutive frames together. recovery is the first step of such a run, or 61 on timeout. If the final task is achieved the returned flock is treated as recovered, even if fewer than five frames remain. outfrac is the fraction of sheep outside the core averaged over that interval, with zeros after success. Each scenario is weighted equally in the overall averages. The suffix _later averages waves 2 onward within each scenario.
- results/exposure.csv lists realized events. The same ranking of sheep IDs and candidate directions is applied to the current core of each policy. Different trajectories can produce different legal destinations or displaced IDs. Distances of 4.5 and 6 m can increase in 0.5 m increments, up to 2.5 m extra, if the preferred radius is infeasible. A new pair is kept clear of the arena edge, existing sheep and Herders. This is an instantaneous position perturbation with velocity reset. No sheep are added, and no policy history resets. The intervention does not model the natural onset of a separation. Agents continue if they reach the goal before the final wave. The first simultaneous arrival after the last injection terminates the trial.

## Policy codes

| Code | Owner | Behavior decision | Re-entry |
|---|---|---|---|
| V2 | learned | temporal classifier | original one-stage gate |
| Rule | nearest Herder per group | assigned group present | original one-stage gate |
| Learn | learned | temporal classifier | enabled |
| Nearest | nearest | temporal classifier | enabled |
| Threshold | learned | assigned group present | enabled |
| Both | nearest | assigned group present | enabled |
| Persist | nearest | assigned for five consecutive states | enabled |
| Drive | unused | Drive only | no Collect |

The original flag can disable another collection phase after a completed or timed-out option when classifier confidence passes the V2 threshold. The repeat variants turn only this flag off relative to their matched one-stage implementation. Collection locks and all low-level weights stay fixed. Each comparison is between policies at the same setting unless explicitly labeled as a cross-setting diagnostic. The geometric rules use the learned continuous skills.

## Reproduction

See the [experiment commands](../README.md). The no-intervention comparison is in `audit.csv`.

## Independent confirmation and transfer

`confirmation.md` describes a follow-up designed after the main analysis. In `confirm`, each of 480 new seeds is used twice within arm, matching the initial state and ranking across one compact group of four and two separated pairs, with 6 m nominal displacement. The first center is sampled by the same search in both conditions. The second center is separate for two pairs. The group of four forms a square with 0.56 m sides. No matching of exact coordinates is assumed across divergent trajectories.

`initial.md` describes the separate transfer check for 432 original paper scenes with initial groups. The detailed records here retain the original paper case_id. `results/initial_static.csv` matches their historical outcomes with those recorded under continuing intervention. These episodes must not be pooled with the two main cohorts to claim an independent replication. Data tables prefixed confirm_ and initial_ cover the respective follow-ups. In confirm_pairs, the two_minus_one row is the paired interaction in percentage points, not the raw success of any particular policy. Holm adjustment across the two topology-specific tests is given separately. Subsequent case evaluations share the same five arms in both follow-ups.

`usage_differences.csv` uses raw Learn minus Both means rather than the benefit coding of paired.csv. A negative sign means a lower rate or count under learned decisions. `auxiliary_success.csv` covers the exploratory single-swap and five-state controls with Holm adjustment across three comparisons. The archive includes case seeds, episode summaries and intervention records. It excludes raw motion tracks. All runs are simulations.
