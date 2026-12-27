# Five-Method Residual RL Comparison over Shared IK/PID

This report compares five learned bounded residuals on top of one waypoint IK/PID reference controller. It is a Residual RL study and is separate from the prior Pure RL study. The shared IK/PID zero-residual reference and historical Hybrid V5 are reported separately. No Pure RL results enter these tables or winner decisions.

## Protocol and reproducibility

- Frozen protocol: `RESIDUAL_PROTOCOL_FROZEN.json`; run implementation and inputs: `FROZEN_MANIFEST_SHA256.json`.
- Five algorithms, three tasks, and three independent training seeds; 300,000 environment interactions per run (45 runs; 13.5 million interactions).
- Checkpoints at 100k, 200k, and 300k; selected only by 20 shared validation seeds using success, failure-penalized steps, final task error, then earlier checkpoint.
- Final set: 100 shared seeds per selected training-seed checkpoint, disjoint from training, validation, and development. All final runs use disturbance standard deviation 0.008.
- Per-task return is not pooled across tasks. Failure-penalized steps equal steps on success and 600 on failure.
- Inference timing is policy prediction only. Evaluation wall time includes physics and stepping, excludes rendering. Training wall time includes callback/validation overhead as specified in the protocol.
- Bootstrap intervals resample training-seed clusters and paired evaluation-seed indices; episodes are not treated as independent training replicates.

## Interface audit

Zero residual matched the residual-disabled reference on all three tasks for 60 same-seed decisions each: zero maximum qpos and reward differences and matching phases/outcomes. All 15 algorithm-task predict/step smoke checks passed. Nominal development success was 10/10 Push, 10/10 Pick and Place, and 6/10 Switch; the final mild-shift condition was fixed before final results.

## Results

### Pick And Place

| Controller | Success | Return | Final error (m) | Failure-penalized steps | Train steps | Train time (s) | Inference (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPO | 281/300 (0.937; CI95 0.883 to 0.980) | -8.008 [-15.770, -1.001] | 0.0155 | 482.1 | 300000 | 532.2 | 0.4134 |
| SAC | 287/300 (0.957; CI95 0.913 to 0.990) | -24.765 [-31.800, -18.633] | 0.0190 | 470.3 | 300000 | 1621.3 | 0.4969 |
| A2C | 280/300 (0.933; CI95 0.880 to 0.980) | -26.728 [-34.562, -19.393] | 0.0140 | 472.1 | 300000 | 556.5 | 0.4302 |
| DDPG | 285/300 (0.950; CI95 0.897 to 0.990) | -41.403 [-50.150, -33.898] | 0.0177 | 473.6 | 300000 | 1099.1 | 0.3403 |
| TD3 | 283/300 (0.943; CI95 0.897 to 0.980) | -41.161 [-48.965, -33.338] | 0.0169 | 488.2 | 300000 | 1097.3 | 0.3704 |
| IK_PID | 85/100 (0.850; CI95 0.780 to 0.910) | -13.471 [-22.922, -4.903] | 0.0175 | 502.0 | N/A | N/A | N/A |
| V5_Hybrid | 99/100 (0.990; CI95 0.970 to 1.000) | -19.081 [-24.371, -14.194] | 0.0160 | 519.1 | N/A | N/A | 23.0597 |

RL winner assessment: `{"highest_observed_success": "SAC", "clear_winner_under_99.5_percent_pairwise_ci": false, "rule": "highest mean success across training seeds; declare clear only when top-vs-each competitor simultaneous 99.5% paired hierarchical bootstrap CI is above zero"}`. Clear winner means the leading method has a Bonferroni-protected 99.5% paired hierarchical bootstrap success-rate interval above zero versus every other learned residual method. This rule does not include IK/PID or V5.

Paired comparisons against IK/PID and V5 are in `paired_success_differences.csv`; they are exploratory 95% intervals and do not enter the five-way winner rule.

### Push

| Controller | Success | Return | Final error (m) | Failure-penalized steps | Train steps | Train time (s) | Inference (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPO | 300/300 (1.000; CI95 1.000 to 1.000) | 28.913 [27.974, 29.667] | 0.0223 | 248.8 | 300000 | 472.5 | 0.4251 |
| SAC | 300/300 (1.000; CI95 1.000 to 1.000) | 30.824 [30.143, 31.414] | 0.0219 | 152.2 | 300000 | 1477.4 | 0.4892 |
| A2C | 300/300 (1.000; CI95 1.000 to 1.000) | 13.953 [10.541, 17.105] | 0.0225 | 266.9 | 300000 | 492.8 | 0.4186 |
| DDPG | 300/300 (1.000; CI95 1.000 to 1.000) | 25.970 [25.408, 26.559] | 0.0217 | 154.5 | 300000 | 1057.6 | 0.3494 |
| TD3 | 300/300 (1.000; CI95 1.000 to 1.000) | 26.708 [25.558, 27.667] | 0.0219 | 155.7 | 300000 | 1100.7 | 0.3772 |
| IK_PID | 100/100 (1.000; CI95 1.000 to 1.000) | 32.537 [32.098, 32.967] | 0.0235 | 308.9 | N/A | N/A | N/A |
| V5_Hybrid | 100/100 (1.000; CI95 1.000 to 1.000) | 34.644 [34.340, 34.942] | 0.0214 | 123.7 | N/A | N/A | 35.4217 |

RL winner assessment: `{"highest_observed_success": "PPO", "clear_winner_under_99.5_percent_pairwise_ci": false, "rule": "highest mean success across training seeds; declare clear only when top-vs-each competitor simultaneous 99.5% paired hierarchical bootstrap CI is above zero"}`. Clear winner means the leading method has a Bonferroni-protected 99.5% paired hierarchical bootstrap success-rate interval above zero versus every other learned residual method. This rule does not include IK/PID or V5.

Paired comparisons against IK/PID and V5 are in `paired_success_differences.csv`; they are exploratory 95% intervals and do not enter the five-way winner rule.

### Switch

| Controller | Success | Return | Final error (m) | Failure-penalized steps | Train steps | Train time (s) | Inference (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPO | 218/300 (0.727; CI95 0.640 to 0.807) | 20.012 [15.434, 24.114] | 0.0407 | 237.4 | 300000 | 4694.3 | 0.3990 |
| SAC | 278/300 (0.927; CI95 0.870 to 0.977) | 25.328 [21.592, 28.526] | 0.0395 | 131.8 | 300000 | 1520.1 | 0.5159 |
| A2C | 219/300 (0.730; CI95 0.640 to 0.810) | 12.052 [6.597, 17.243] | 0.0413 | 238.0 | 300000 | 462.5 | 0.4209 |
| DDPG | 265/300 (0.883; CI95 0.817 to 0.940) | 18.688 [13.146, 23.645] | 0.0405 | 154.1 | 300000 | 1052.7 | 0.3775 |
| TD3 | 272/300 (0.907; CI95 0.847 to 0.957) | 21.439 [16.267, 25.478] | 0.0395 | 140.4 | 300000 | 1009.3 | 0.3424 |
| IK_PID | 69/100 (0.690; CI95 0.600 to 0.780) | 20.887 [16.375, 25.294] | 0.0427 | 267.3 | N/A | N/A | N/A |
| V5_Hybrid | 100/100 (1.000; CI95 1.000 to 1.000) | 27.646 [26.343, 28.931] | 0.0097 | 166.4 | N/A | N/A | 24.0011 |

RL winner assessment: `{"highest_observed_success": "SAC", "clear_winner_under_99.5_percent_pairwise_ci": false, "rule": "highest mean success across training seeds; declare clear only when top-vs-each competitor simultaneous 99.5% paired hierarchical bootstrap CI is above zero"}`. Clear winner means the leading method has a Bonferroni-protected 99.5% paired hierarchical bootstrap success-rate interval above zero versus every other learned residual method. This rule does not include IK/PID or V5.

Paired comparisons against IK/PID and V5 are in `paired_success_differences.csv`; they are exploratory 95% intervals and do not enter the five-way winner rule.

## Limitations

Only three training seeds were used. The disturbance condition is a fixed mild action perturbation, not a broad domain-randomization study. The final reference V5 route retains its archived implementation and native episode budget; where that horizon differs from the common residual horizon, direct step-cost comparisons are descriptive only. Reward values are task-specific. The V5 reference is not part of the learned-method ranking.

## Artifacts

- `summary_by_task_algorithm.csv`
- `paired_success_differences.csv`
- `winner_assessment.json`
- Task plots: `../images/{task}_learning_curves.png` and `../images/{task}_final_metrics.png`
- Per-run episodes, validation, training curves, selected checkpoints, wall times, and video manifests: `RESIDUAL_RL_FINAL_EPISODES.csv.gz`, `VALIDATION_CHECKPOINT_SELECTION.csv`, and `TRAINING_BUDGETS_AND_TIMES.csv`
- V5 reference episode records and videos: the same consolidated final episode table (filter controller `V5_Hybrid`)


## Repository package note
The original workspace run tree and training checkpoints are not copied into Git. Review-level per-episode records, validation/checkpoint choices, budgets, and curves are supplied as compressed/summary CSVs in this `results/` directory. Publication note: selected model/normalizer binaries, recordings and playback metadata are withheld because redistribution is unresolved. The original local evidence and its provenance are preserved privately.
