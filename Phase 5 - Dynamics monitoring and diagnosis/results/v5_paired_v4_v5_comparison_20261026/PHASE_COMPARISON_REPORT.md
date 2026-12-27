# V2?V5 paired comparison (exploratory)

Run date: 2026-10-26. This report compares six controller routes on shared V5 MuJoCo scenarios: PID, V2 SAC error expert, V2 SAC phase expert, V3b counterfactual arbitration, V4 event-triggered arbitration, and V5 dynamics monitoring/adaptation.

Design: 3 tasks ? 5 shift cases (normal, mass, friction, actuator, combined) ? 3 shared seeds ? 6 controllers = 270 episodes. Shifted-only metrics use 12 episodes per task/controller; normal false-alarm estimates use 3 episodes. Severity: severe. Same task, scenario, seed, shift timing, and runtime physics were used for paired controller comparisons. V2 phase/error experts and V3b/V4/V5 were routed through the same V5 environment/evaluator; core V5 source was not edited.

## Task outcomes

| Task | Controller | Shift success | Mean steps (shifted) | V5 detection | V5 correct diagnosis | Normal false alarms |
|---|---|---:|---:|---:|---:|---:|
| pick_and_place | error | 0.750 (9/12) | 625.4 | ? | ? | 0.000 |
| pick_and_place | phase | 0.917 (11/12) | 548.8 | ? | ? | 0.000 |
| pick_and_place | pid | 0.750 (9/12) | 603.8 | ? | ? | 0.000 |
| pick_and_place | v3b | 0.917 (11/12) | 618.7 | ? | ? | 0.000 |
| pick_and_place | v4 | 0.833 (10/12) | 595.2 | ? | ? | 0.000 |
| pick_and_place | v5 | 0.917 (11/12) | 534.8 | 1.000 | 1.000 | 0.000 |
| push | error | 1.000 (12/12) | 118.0 | ? | ? | 0.000 |
| push | phase | 1.000 (12/12) | 147.0 | ? | ? | 0.000 |
| push | pid | 1.000 (12/12) | 295.9 | ? | ? | 0.000 |
| push | v3b | 1.000 (12/12) | 225.2 | ? | ? | 0.000 |
| push | v4 | 1.000 (12/12) | 243.1 | ? | ? | 0.000 |
| push | v5 | 1.000 (12/12) | 170.6 | 0.917 | 0.917 | 0.000 |
| switch | error | 1.000 (12/12) | 142.2 | ? | ? | 0.000 |
| switch | phase | 1.000 (12/12) | 159.9 | ? | ? | 0.000 |
| switch | pid | 1.000 (12/12) | 170.5 | ? | ? | 0.000 |
| switch | v3b | 1.000 (12/12) | 168.0 | ? | ? | 0.000 |
| switch | v4 | 1.000 (12/12) | 169.7 | ? | ? | 0.000 |
| switch | v5 | 1.000 (12/12) | 167.7 | 1.000 | 1.000 | 0.000 |

## Paired V5 differences on shifted episodes

| Task | Comparator | Success difference (percentage points) | Mean steps: V5 minus comparator |
|---|---|---:|---:|
| pick_and_place | phase | +0.0 | -14.0 |
| pick_and_place | v3b | +0.0 | -83.8 |
| pick_and_place | v4 | +8.3 | -60.3 |
| push | phase | +0.0 | +23.6 |
| push | v3b | +0.0 | -54.6 |
| push | v4 | +0.0 | -72.5 |
| switch | phase | +0.0 | +7.8 |
| switch | v3b | +0.0 | -0.3 |
| switch | v4 | +0.0 | -2.0 |

## Interpretation and limits

V5 detected and correctly diagnosed 11/12 shifted episodes in Push (91.7%) and 12/12 in Pick and Switch (100%); nominal false alarms were 0/3 for each task. On Pick, V5 completed 11/12 shifts versus V4 10/12 and averaged about 60 fewer steps than V4. On Push, all controllers succeeded 12/12; V5 averaged about 73 fewer steps than V4, but the V2 phase expert averaged fewer steps than V5. On Switch, all controllers succeeded 12/12 and step counts were close; V5 provides detection/diagnosis while task performance is similar.

This is useful paired evidence for V5 monitoring and its incremental comparison with V4, not proof that V5 is universally the best phase. Each shift case has only three seeds, and this single severe-shift pilot is too small to support statistical significance or generalization. A stronger final claim needs a preregistered larger seed set and mild/moderate as well as severe shifts, with confidence intervals and matched fixed/adaptive V5 runs.

Raw per-task files are in `pick_and_place/all_controllers_episodes.csv`, `push/all_controllers_episodes.csv`, and `switch/all_controllers_episodes.csv`. Original paired runs are retained in the `benchmark` and `additional_v2_v3b` subfolders.
