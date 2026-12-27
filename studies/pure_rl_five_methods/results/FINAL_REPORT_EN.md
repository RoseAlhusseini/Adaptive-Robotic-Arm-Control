# Pure Reinforcement Learning for Three MuJoCo Robotic-Arm Tasks: A Five-Algorithm Comparison

## Abstract

This study compares PPO, SAC, A2C, DDPG, and TD3 as pure reinforcement-learning controllers for Push, Pick and Place, and Switch tasks in a local MuJoCo robotic-arm simulator. A phase-waypoint inverse-kinematics/PID controller provides a separate reference. Each method/task pair receives three independently seeded 300,000-interaction training runs. Validation selects one of three checkpoints, and the selected policies are evaluated on 100 shared held-out seeds. Results, uncertainty, failures, and per-seed variation are reported by task. No raw reward is compared across tasks. The final evidence supports task-specific conclusions only; the predeclared interval rule determines whether a clear RL winner can be stated.

## Problem and scope

The objective is to compare five model-free continuous-control algorithms under matched environment-interaction budgets on three manipulation/control tasks. The study evaluates whether learned joint-delta policies complete native task success conditions and how their final errors, effort, returns, training cost, and inference latency compare. IK/PID is a reference controller, not a sixth learned method. Residual control, recovery assistance, domain randomization, and hardware experiments are outside this study.

## Technical implementation

The benchmark uses the project's local `task_envs.py` and `pickplace_env.py` implementations with MuJoCo, a physics engine designed for model-based control [8]. Push, Pick and Place, and Switch use curriculum level 2, seven joint-delta controls rescaled from [-1, 1] to each task's native joint-action bounds, 29-dimensional float observations, and a 600-step maximum episode horizon. SB3 VecNormalize normalizes observations (clip 10) using training data; reward normalization is disabled. Native reward functions and native success checks are left unchanged. The IK/PID reference runs through the phase-waypoint controller with residual action, recovery, and injected disturbance disabled.

Task success is the environment's native `is_success` flag. Push succeeds when object displacement along the start-to-target planar direction exceeds 0.020 m. Pick and Place succeeds when the cube lies in the configured target box and is no longer grasped. Switch succeeds when button depression exceeds 0.008 m, the robot contacts the button, the end-effector is within 0.035 m in XY, and its height is below target height +0.020 m. The final task error is Push object-to-target XY distance, Pick and Place cube-to-tray XY distance, and Switch end-effector-to-button 3D distance (meters). Failure-penalized steps equal steps to success, or 600 for a failure.

The fixed native rewards are: Push = -object-target XY error - 0.15 × end-effector-object distance + 3 × projected push progress + 50 on success; Switch = -end-effector-button distance + 8 × button depression + 50 on success. Pick and Place uses stage-gated nonpositive shaping: stage 0 aligns the end effector and gripper for grasping, stage 1 penalizes the remaining lift gap by 5 per meter, stage 2 penalizes cube-to-box XY error by 1.5 per meter, and settled stage 3 has no shaping. It adds one-shot bonuses for reach, pad contacts, grasp, lift, and success (1, 1, 3, 3, 5, 10, and 100 points), and penalties for drops, ungrasped pushing, and squared normalized action (10, 2, and 0.01 weight). The detailed stage-0 terms are specified in the hash-identified `pickplace_env.py` source. No rewards are normalized.

The task reward is the native shaped reward for that task. Returns are presented only within the corresponding task. Policy inference latency times `model.predict` only. Evaluation episode wall time includes simulation and inference without rendering; video render/encoding wall time is recorded separately in each video manifest. Training wall time is the measured `model.learn` call and includes embedded checkpoint validation, callback, and checkpoint I/O overhead at the 100k/200k selection points; it excludes terminal validation, final evaluation, and videos.

## Compared methods

PPO and A2C are on-policy actor-critic methods; SAC is an off-policy entropy-regularized actor-critic; DDPG is an off-policy deterministic actor-critic; and TD3 adds twin critics, delayed actor updates, and target-policy smoothing to deterministic control [1-5]. A2C here is the synchronous advantage actor-critic implementation provided by SB3, related to the asynchronous actor-critic family [3, 6]. All use an MLP with two 256-unit hidden layers, learning rate 3e-4, and gamma 0.99. PPO uses n_steps=1000 per environment, batch size 250, 10 epochs, GAE lambda 0.95, clip range 0.2, and entropy coefficient 0.0. A2C uses n_steps=5, GAE lambda 0.95, and entropy coefficient 0.01. SAC uses a 400,000-transition buffer, 10,000 learning-start steps, batch size 256, one gradient step per four collected environment transitions (one vector step), and tau 0.005. DDPG and TD3 use the same off-policy buffer/training schedule and tau, Gaussian normalized-action noise sigma 0.1; TD3 policy delay is 2. No method receives HPO trials; the fixed, method-specific settings and equal zero-trial tuning budget are recorded in the frozen protocol. The SB3 implementations are used as the algorithm software baseline [6, 7].

## Experimental protocol

The full comparison contains 5 methods × 3 tasks × 3 independent training seeds (11, 22, 33), for 45 training runs. Each run receives exactly 300,000 environment interactions (13.5 million total). Checkpoints at nominal 100,000, 200,000, and 300,000 interactions are considered. The first two are serialized immediately after the corresponding update boundary and appear in SB3 timestep metadata at 100,004 and 200,004; the terminal checkpoint is exactly 300,000. Shared validation seeds 50,000-50,019 select a checkpoint by success count, then lower failure-penalized steps, then lower task error, then earlier checkpoint. Validation comprises 2,700 episodes and does not share seeds with training or final evaluation.

The selected checkpoint for each training run is evaluated deterministically on the same final seeds 90,000-90,099. This gives 4,500 Pure-RL final episodes, plus 300 IK/PID episodes on the same seeds. Validation and final evaluation are kept in separate files. Each run preserves every completed training episode, validation episode, final episode, checkpoint, selected checkpoint, and declared video case. The report does not use unverified Report 1 tables as evidence; see `REPORT1_TABLE_AUDIT.csv` for the source-data audit.

Videos are preselected as final seeds 90,000-90,009 for every selected policy and reference, plus every final failure seed. Files are local MP4s at 50 fps. The video manifests identify fixed-seed versus failure cases. Rendering and encoding cost is not included in inference latency.

## Statistical analysis

Per-policy success is accompanied by a 95% Wilson interval conditional on that selected checkpoint (`final_summary.json`). Study-level means and 95% intervals use a hierarchical bootstrap that resamples the three training-seed clusters and paired final-seed indices (10,000 replicates; analysis RNG seed 2047). The training-seed standard deviation is reported separately. Each episode is not treated as an independent training replicate. Paired success-rate differences use the same held-out seed indices. For the ten pairwise RL comparisons within a task, the predeclared 99.5% intervals correspond to a Bonferroni family-wise 95% rule. The highest observed mean success is called a clear winner only if its paired interval versus every other RL method is above zero; otherwise the task is reported with no clear winner. IK/PID contrasts are exploratory 95% paired intervals and are not used to rank RL methods.

## Results

The following tables use only the full-study final episode files. Success, final task error, failure-penalized steps, return, inference latency, and evaluation episode wall time are summarized with hierarchical 95% intervals. The success column reports successes over all final episodes across three training seeds. Training wall time is the mean ± standard deviation across those seeds, using the same measured `model.learn` interval described above.

### Push

| Method | Final successes | Success rate, 95% hierarchical CI | Final error (m), 95% CI | Failure-penalized steps, 95% CI | Mean return, 95% CI | Inference (ms), 95% CI | Eval episode wall time (s), 95% CI | Training interactions | Training time (s), mean ± SD | Train-seed success SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO | 300/300 | 1.000 [1.000, 1.000] | 0.0253 [0.0193, 0.0299] | 34.7 [22.4, 42.1] | 47.102 [45.466, 48.539] | 0.4291 [0.4174, 0.4459] | 0.044 [0.028, 0.054] | 300000 | 429.4 ± 15.9 | 0.000 |
| SAC | 164/300 | 0.547 [0.230, 0.870] | 0.0733 [0.0351, 0.1215] | 330.2 [149.0, 511.4] | -43.649 [-116.719, 28.896] | 0.5063 [0.4841, 0.5257] | 0.469 [0.199, 0.759] | 300000 | 1547.0 ± 12.1 | 0.330 |
| A2C | 171/300 | 0.570 [0.480, 0.660] | 0.0975 [0.0685, 0.1345] | 356.3 [286.9, 421.6] | -58.576 [-100.772, -33.391] | 0.4488 [0.4388, 0.4626] | 0.526 [0.415, 0.629] | 300000 | 498.4 ± 7.8 | 0.056 |
| DDPG | 105/300 | 0.350 [0.210, 0.500] | 0.0872 [0.0618, 0.1245] | 455.2 [371.9, 535.3] | -71.317 [-110.106, -30.846] | 0.3888 [0.3550, 0.4240] | 0.645 [0.542, 0.732] | 300000 | 1086.2 ± 36.0 | 0.141 |
| TD3 | 157/300 | 0.523 [0.297, 0.720] | 0.0671 [0.0442, 0.1074] | 367.1 [271.5, 494.5] | -29.029 [-77.907, 5.237] | 0.3877 [0.3747, 0.4082] | 0.499 [0.361, 0.679] | 300000 | 1062.1 ± 23.3 | 0.225 |
| IK_PID | 100/100 | 1.000 [1.000, 1.000] | 0.0234 [0.0226, 0.0242] | 314.2 [307.9, 320.8] | 32.267 [31.768, 32.749] | NA [NA, NA] | 0.344 [0.336, 0.354] | — | — | — |

**Clear winner:** PPO under the predeclared paired interval rule.

Sources: `runs/full/pure/push/<method>/seed_<11|22|33>/final_episodes.csv`, per-run `final_summary.json`, `training_metadata.json`, and `training_episodes.csv`; IK/PID source: `runs/full/pure/push/IK_PID/final_episodes.csv`. Per-task learning curves and comparison plots are in `reports/full/`.

### Pick and Place

| Method | Final successes | Success rate, 95% hierarchical CI | Final error (m), 95% CI | Failure-penalized steps, 95% CI | Mean return, 95% CI | Inference (ms), 95% CI | Eval episode wall time (s), 95% CI | Training interactions | Training time (s), mean ± SD | Train-seed success SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO | 0/300 | 0.000 [0.000, 0.000] | 0.2917 [0.2789, 0.3043] | 600.0 [600.0, 600.0] | -199.385 [-354.635, -81.175] | 0.4003 [0.3942, 0.4093] | 0.760 [0.715, 0.816] | 300000 | 405.0 ± 9.4 | 0.000 |
| SAC | 0/300 | 0.000 [0.000, 0.000] | 0.2937 [0.2811, 0.3064] | 600.0 [600.0, 600.0] | -126.049 [-147.447, -106.079] | 0.4936 [0.4684, 0.5333] | 0.756 [0.718, 0.818] | 300000 | 1410.2 ± 23.4 | 0.000 |
| A2C | 0/300 | 0.000 [0.000, 0.000] | 0.2968 [0.2762, 0.3180] | 600.0 [600.0, 600.0] | -511.835 [-580.689, -425.108] | 0.3911 [0.3866, 0.3949] | 0.841 [0.812, 0.869] | 300000 | 468.3 ± 3.9 | 0.000 |
| DDPG | 0/300 | 0.000 [0.000, 0.000] | 0.2941 [0.2797, 0.3087] | 600.0 [600.0, 600.0] | -341.077 [-387.979, -283.210] | 0.3880 [0.3308, 0.4402] | 0.842 [0.718, 0.928] | 300000 | 993.0 ± 34.6 | 0.000 |
| TD3 | 0/300 | 0.000 [0.000, 0.000] | 0.2984 [0.2822, 0.3168] | 600.0 [600.0, 600.0] | -364.544 [-427.868, -295.416] | 0.3724 [0.3621, 0.3850] | 0.767 [0.745, 0.791] | 300000 | 1067.0 ± 44.4 | 0.000 |
| IK_PID | 85/100 | 0.850 [0.780, 0.920] | 0.0181 [0.0141, 0.0228] | 499.0 [486.4, 512.1] | -12.883 [-22.287, -4.405] | NA [NA, NA] | 0.540 [0.524, 0.558] | — | — | — |

**No clear winner:** PPO had the highest observed mean success, but the predeclared interval rule did not separate it from every competitor.

Sources: `runs/full/pure/pick_and_place/<method>/seed_<11|22|33>/final_episodes.csv`, per-run `final_summary.json`, `training_metadata.json`, and `training_episodes.csv`; IK/PID source: `runs/full/pure/pick_and_place/IK_PID/final_episodes.csv`. Per-task learning curves and comparison plots are in `reports/full/`.

### Switch

| Method | Final successes | Success rate, 95% hierarchical CI | Final error (m), 95% CI | Failure-penalized steps, 95% CI | Mean return, 95% CI | Inference (ms), 95% CI | Eval episode wall time (s), 95% CI | Training interactions | Training time (s), mean ± SD | Train-seed success SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO | 300/300 | 1.000 [1.000, 1.000] | 0.0328 [0.0299, 0.0349] | 12.3 [11.8, 12.8] | 47.815 [47.698, 47.922] | 0.4062 [0.3903, 0.4249] | 0.014 [0.013, 0.014] | 300000 | 445.7 ± 19.4 | 0.000 |
| SAC | 300/300 | 1.000 [1.000, 1.000] | 0.0319 [0.0313, 0.0326] | 12.2 [11.8, 12.5] | 47.758 [47.656, 47.861] | 0.5630 [0.5507, 0.5754] | 0.017 [0.016, 0.017] | 300000 | 1494.6 ± 58.1 | 0.000 |
| A2C | 80/300 | 0.267 [0.000, 0.457] | 0.2394 [0.1539, 0.3068] | 454.1 [344.0, 600.0] | -126.957 [-200.244, -62.852] | 0.4148 [0.4090, 0.4201] | 0.589 [0.474, 0.710] | 300000 | 444.1 ± 16.3 | 0.232 |
| DDPG | 74/300 | 0.247 [0.177, 0.320] | 0.2279 [0.1832, 0.2729] | 476.6 [443.7, 510.1] | -95.915 [-123.071, -70.154] | 0.3680 [0.3455, 0.3994] | 0.645 [0.588, 0.702] | 300000 | 1046.6 ± 56.5 | 0.038 |
| TD3 | 265/300 | 0.883 [0.690, 1.000] | 0.0731 [0.0327, 0.1473] | 82.9 [13.2, 197.1] | 21.072 [-25.248, 47.570] | 0.3779 [0.3642, 0.3934] | 0.105 [0.015, 0.261] | 300000 | 1079.8 ± 60.7 | 0.185 |
| IK_PID | 74/100 | 0.740 [0.650, 0.820] | 0.0420 [0.0407, 0.0432] | 242.9 [201.5, 286.9] | 23.836 [19.770, 27.641] | NA [NA, NA] | 0.243 [0.206, 0.280] | — | — | — |

**No clear winner:** PPO had the highest observed mean success, but the predeclared interval rule did not separate it from every competitor.

Sources: `runs/full/pure/switch/<method>/seed_<11|22|33>/final_episodes.csv`, per-run `final_summary.json`, `training_metadata.json`, and `training_episodes.csv`; IK/PID source: `runs/full/pure/switch/IK_PID/final_episodes.csv`. Per-task learning curves and comparison plots are in `reports/full/`.

## Failures and learning behavior

Failures remain in the denominator and in the supplied episode CSVs. A failed episode is never reported as a trained success; selection, final evaluation, and video generation require a saved selected checkpoint produced by a completed training run. `training_episodes.csv` retains completed training success/failure flags and episode returns, while `training_curve.csv` provides rolling learning curves. `paired_success_differences.csv` and `winner_assessment.json` preserve the comparison and the predeclared winner rule. Pilot results are separate in `runs/pilot/PILOT_REPORT_EN.md` and are excluded from every full-study table and interval.

## Limitations

The study uses only three training seeds per method/task, so training-seed variability is estimated with limited precision. The equal zero-trial tuning budget prioritizes fairness and compute control but does not establish that each method is individually optimal. The simulator, native task reward, deterministic selected policy, 600-step horizon, and one IK/PID configuration define a narrow evaluation domain; results do not establish performance on hardware or under untested dynamics. The reference has no injected disturbance, and the learned policies are trained without domain randomization. Resuming from a recovery point restores algorithm buffers and applies the pending update, but MuJoCo environment state and every library RNG state are not serialized; an interrupted training trajectory may therefore differ from an uninterrupted one even though its environment-interaction budget and completed evaluation records remain fixed. Training wall times include the embedded validation/callback overhead specified above. Inference times are hardware- and software-dependent and exclude simulation/rendering by design.

## Reproducibility and artifact map

The frozen protocol is `FULL_PROTOCOL_FROZEN.json`. Package versions, Python/OS details, and SHA-256 hashes of implementation and protocol files are in `runs/full/provenance.json`; each run has its own `protocol.json`, training metadata, checkpoints, and episode CSVs. Aggregate results and plots are in `reports/full/`. The complete study can be resumed with `powershell -ExecutionPolicy Bypass -File five_methods_comparison/run_full_study.ps1`; individual train/eval/baseline and analysis commands are documented in `README.md`. All computation and artifacts remain local, with no paid service or external upload.

A Windows recovery checkpoint rename failure and its recovery-only code revision are documented in `runs/full/EXECUTION_REVISION_LOG.md`. The original implementation/software hash manifest is retained as `runs/full/provenance_prior.json`; per-run protocol files record implementation hash history. The experiment settings, data splits, and analysis plan were unchanged.

## Figures

Figure files: `push_learning_curves.png`, `pick_and_place_learning_curves.png`, `switch_learning_curves.png`; final-metric plots: `push_final_metrics.png`, `pick_and_place_final_metrics.png`, `switch_final_metrics.png`. The plots show one point per algorithm summary and hierarchical uncertainty intervals, not episode-level pseudo-replicates.

## Required source files and numeric provenance

- Protocol and method settings: `FULL_PROTOCOL_FROZEN.json`.
- MuJoCo implementation: `task_envs.py`, `pickplace_env.py`, `hybrid_residual_rl_v2.py`.
- Runner/checkpoint/evaluation implementation: `run_comparison.py`.
- Statistical aggregation/figures: `analyze_results.py`.
- Every aggregate cell traces to episode CSVs and run metadata under `runs/full/`; the aggregate CSV is `reports/full/summary_by_task_algorithm.csv`.
- The supplied Report 1 tables were audited but not treated as verified numeric evidence.

## References

1. Schulman et al. (2017), [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
2. Haarnoja et al. (2018), [Soft Actor-Critic Algorithms and Applications](https://arxiv.org/abs/1812.05905).
3. Mnih et al. (2016), [Asynchronous Methods for Deep Reinforcement Learning](https://arxiv.org/abs/1602.01783) (background for synchronous A2C implementations).
4. Lillicrap et al. (2015), [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971).
5. Fujimoto et al. (2018), [Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html) (TD3).
6. Raffin et al. (2021), [Stable-Baselines3: Reliable Reinforcement Learning Implementations](https://jmlr.org/papers/v22/20-1364.html).
7. Stable-Baselines3, [official documentation](https://stable-baselines3.readthedocs.io/en/v2.5.0/).
8. Todorov, Erez, and Tassa (2012), [MuJoCo: A physics engine for model-based control](https://doi.org/10.1109/IROS.2012.6386109).

## Remaining review items

This report is generated from local experiment artifacts. Before journal submission, the authors should add institutional author affiliations, acknowledgments/funding where applicable, and a target-venue citation style. The project files define the benchmark environment and controller code; task-specific external datasets are not used.


## Repository package note
The original workspace `runs/full/` tree and its checkpoints are not copied into Git. Equivalent review data are included as `PURE_RL_FINAL_EPISODES.csv.gz`, `VALIDATION_CHECKPOINT_SELECTION.csv`, `TRAINING_BUDGETS_AND_TIMES.csv`, and `TRAINING_CURVES.csv.gz`. The 45 selected model/normalizer pairs are in the Pure RL Release asset listed in `README_RELEASE_ASSETS.md`.
