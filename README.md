# Adaptive Robotic Arm Control Using Hybrid Reinforcement Learning

This Capstone develops and evaluates a hybrid controller for a simulated six-joint UR5e arm with a Robotiq 2F-85 gripper in MuJoCo, in five phases, on three tasks (**Push, Pick and Place, Switch**) and with five reinforcement-learning algorithms (**PPO, SAC, A2C, DDPG, TD3**). Every number and figure here comes from saved, verified simulation records. No real-hardware performance is claimed.

![Cross-phase overview of Phases 1-5](figures/F14_cross_phase_overview_p1_p5.png)

> **Algorithm recommendation.** SAC was the best-supported overall reinforcement learning algorithm for the three simulated robotic tasks under the project's evaluation criteria. TD3 was a close alternative, and the observed difference was not statistically significant. This recommendation is specific to the evaluated controllers, tasks and experimental conditions.
>
> The recommended *algorithm* is not the same as the best *controller configuration*: under nominal conditions the strongest configuration was SAC as a bounded residual on IK/PID (Phase 2), and under injected dynamics changes the Phase 5 monitor (V5) matched or improved on V4 for Pick and Place and Switch. SAC achieved the highest equal-task-weighted success rate in the independent Fixed Residual RL study (96.1%), followed by TD3 (95.0%). The difference was not statistically significant. These values come from the independent study, not from the certified Phase 2-4 evaluation (certified Phase 2: SAC 98.6 %, TD3 98.3 %); the selection rule was applied retrospectively.

## Contents

[Five phases](#five-phases) · [Architecture](#architecture) · [Tasks](#tasks) · [Algorithms](#five-reinforcement-learning-algorithms) · [Repository layout](#repository-layout) · [Results and performance plots](#results-and-performance-plots) · [Verified findings](#verified-findings) · [Video demonstrations](#video-demonstrations) · [Installation and reproduction](#installation-inspection-and-reproduction) · [Publication scope](#publication-scope-and-limitations) · [Acknowledgements](#acknowledgements-and-third-party-licences)

## Five phases

| Phase | Purpose and new mechanism | Evidence boundary |
|---|---|---|
| [1 - IK/PID Baseline](Phase%201%20-%20Simulation%20and%20IK%20PID%20baseline/README.md) | Task environments, inverse kinematics, PID and waypoint control. | No standalone frozen original-baseline result table; later reference rows keep their own protocols. |
| [2 - Bounded Residual Reinforcement Learning](Phase%202%20-%20Bounded%20residual%20learning/README.md) | Gated, bounded SAC corrections over IK/PID; Pick grasp recovery. | Historical summary discrepancies and checkpoint-binding gaps are disclosed. |
| [3 - Counterfactual Arbitration](Phase%203%20-%20Counterfactual%20arbitration/README.md) | Same-state candidate rollouts and an outcome ensemble select controllers. | Historical task-specific benchmark evidence; no new runtime reproduction. |
| [4 - Event-Triggered Arbitration](Phase%204%20-%20Event%20triggered%20arbitration/README.md) | Calibrated events and dwell rules limit arbitration calls. | Protocol-specific calibration/efficiency results; no universal gain claimed. |
| [5 - Dynamics Monitoring, Diagnosis and Recovery](Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/README.md) | Task observers, shift diagnosis and scoped recovery/adaptation; five-method production evaluation. | Original production and the descriptive FU-1 follow-up remain separate. |

Historical development used a SAC-based hybrid chain. The independent Pure RL and Fixed Residual RL comparisons and the approved five-method production evaluation are separate experiments, not evidence that every historical stage completed the same five-method protocol.

## Architecture

![Development phases 1-5](figures/R01_phases_1_to_5.png)

Each phase adds one layer to the controller of the previous phase; the layers act on the same 20 ms control step (10 MuJoCo substeps of 2 ms).

1. **IK/PID baseline (Phase 1).** Task waypoints, a Cartesian PID on the pose error and damped-least-squares inverse kinematics produce a joint-setpoint change (at most 0.08 rad per joint per step).
2. **Bounded residual RL (Phase 2).** A learned policy adds a small correction (at most 0.018 rad per joint), gated by the tracking error or the task phase; IK/PID remains in control of the motion.
3. **Counterfactual arbitration, V3b (Phase 3).** At every step an ensemble of five outcome models scores the IK/PID expert and the two residual experts; the controller falls back to IK/PID when the ensemble is uncertain or the predicted gain is small.
4. **Event-triggered arbitration, V4 (Phase 4).** The choice is reconsidered only at events (phase change, recovery, a 30-step periodic refresh, or a calibrated change in task or tracking error), with a minimum dwell of 8 steps.
5. **Dynamics monitoring, diagnosis and recovery, V5 (Phase 5).** Every 5 steps two learned dynamics models are compared with the measured motion; a change confirmed in 3 consecutive checks is diagnosed by a frozen Random Forest (mass, friction, actuator, combined) and triggers a task-specific response.

## Tasks

| Task | Native success condition |
|---|---|
| Push | Projected object progress toward the target exceeds 0.020 m; exact arrival is not required. |
| Pick and Place | The cube is placed inside the target box and released. |
| Switch | Button depression exceeds 0.008 m with the prescribed physical contact and end-effector position checks. |

The research used a six-joint UR5e arm and separately modeled Robotiq gripper in MuJoCo. Robot scene XMLs, meshes and model bundles are not included in this source release, so it is not a self-contained simulator installation. The separately documented replay media has verified third-party asset provenance and bundled license notices; no runtime asset bundle is added by that media release.

## Five reinforcement-learning algorithms

| Algorithm | Approach |
|---|---|
| PPO | On-policy actor-critic with clipped policy updates. |
| A2C | Synchronous advantage actor-critic. |
| SAC | Off-policy entropy-regularized actor-critic. |
| DDPG | Off-policy deterministic actor-critic. |
| TD3 | Twin critics, delayed actor updates and target-policy smoothing. |

In [Pure RL](studies/pure_rl_five_methods/README.md), policies act directly. In [Fixed Residual RL](studies/residual_fixed_comparison/README.md), they add bounded corrections over shared IK/PID. Each comparison has five methods x three tasks x three training seeds, 300,000 interactions per learned run and 100 final evaluation seeds per selected checkpoint. Checkpoint selection uses separate validation data.

## Repository layout

| Folder | Contents |
|---|---|
| `Phase 1 - ...` to `Phase 5 - ...` | Source, configuration and documentation of each development phase |
| [`studies/`](studies) | The independent Pure RL and Fixed Residual RL five-algorithm studies |
| [`comparisons/`](comparisons/README.md) | Matched Phase 1-4 comparisons and the original Phase 5 / FU-1 fault views |
| [`figures/`](figures) | Verified derived performance plots shown below, each with its plotted data in [`figures/data/`](figures/data) |
| [`analysis/`](analysis/README.md) | Read-only scripts and tables that recompute the published results from the saved episode records |
| [`media/`](media/README.md) | MuJoCo replay videos with provenance, checksums and third-party notices |
| [`docs/`](docs) | Verification limits, dependencies, asset status and publication permissions |

## Results and performance plots

Each plot states its sample size and source; axes that do not start at zero are marked in the plot. Plots from different experiments are kept in separate panels and must not be compared across panels.

### Phases 1-4 (certified final evaluation, 100 fixed scenarios per task, 3 training seeds per algorithm)

| | |
|---|---|
| ![Success P1-P4](figures/F01_certified_P1_P4_success.png) **Task success.** The bounded residual (P2) gives the largest gain (Switch up to 99 % vs 69 % for IK/PID); the arbitrators of P3/P4 return Switch towards the IK/PID level. | ![Final error](figures/F10_certified_final_error.png) **Final task error** of P2-P4 with the Phase 1 IK/PID level; errors stay within a few millimetres across phases. |
| ![Steps](figures/F11_p1_p4_completion_steps.png) **Control steps.** Completion steps (successful episodes) and failure-penalized steps (failure = 600). P2 SAC required the fewest control steps (Push 117, Switch 57 vs IK/PID 303 and 102); P4 needed more failure-penalized steps than P3 in all 15 task-algorithm cases. Steps are not execution time. | ![Controller shares](figures/F16_p3_p4_controller_shares.png) **Phase 3 controller-selection shares** (and Phase 4): which expert acted, as a share of control steps; IK/PID acts in most steps. |
| ![Decision frequency](figures/F12_p4_decision_frequency.png) **Phase 4 decision frequency.** V4 reconsiders the expert in 9.5-10.9 % of steps instead of every step (P3); no execution-time measurement supports a runtime gain. | ![Matched Switch](comparisons/figures/MATCHED_switch.png) **Matched comparison** (published supplement; also [Push](comparisons/figures/MATCHED_push.png) and [Pick and Place](comparisons/figures/MATCHED_pick_and_place.png)). |

### Phase 5 (original production, separate cohort)

P5-main (Pick and Place and Switch, disturbance 0.008) and the exploratory P5-push family (disturbance 0.0, configuration chosen after pilot outcomes) are never pooled. 40 of 45 cells completed; five stopped cells remain stopped (SAC Pick and Place has 2 of 3 configurations, A2C Push 1 of 3, TD3 and DDPG Push 2 of 3). Method is confounded with host. Diagnosis metrics do not measure task success.

| | |
|---|---|
| ![V5 vs V4](figures/F04_p5_v5_vs_v4_shift.png) **V4 versus V5** success under injected changes (P5-main), with exact McNemar counts and Holm-adjusted p-values (the registered analysis). | ![By fault type](figures/F08_p5_success_by_fault_type.png) **Success by disturbance type.** The net V5 gain comes from Pick and Place friction (87/140 vs 38/140); V4 succeeded in 12 paired friction cases where V5 failed. |
| ![Detection](figures/F09_p5_detection_rate_delay.png) **Detection rate and delay** (simulated control steps, ideal sensors). | ![Confusion](figures/F07_p5_confusion_matrices.png) **Confusion matrices** of the V5 diagnosis, all algorithms pooled. |
| ![PRF1](figures/F13_p5_precision_recall_f1.png) **Accuracy, precision, recall and F1-score** per class (P5-main accuracy 0.977, P5-push 0.969). | ![Accuracy by method](figures/F05_p5_diagnosis_accuracy.png) **Diagnosis accuracy** by task and algorithm. |

Previously published Phase 5 figures: [task success](<Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/images/original/P5_original_task_success.png>), [fault-specific view](comparisons/figures/P5_ORIGINAL_FAULT_ROBUSTNESS.png), [diagnosis measures](<Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/images/original/P5_original_diagnosis.png>).

### FU-1 follow-up (descriptive only)

FU-1 re-ran the five stopped configurations with a changed protocol on different hosts; it is descriptive (no p-values) and never pooled with the original production.

| | |
|---|---|
| ![FU-1 cells](figures/F06_fu1_followup_cells.png) | ![FU-1 published](<Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/images/fu1/FU1_F3_success_under_shift.png>) |

### Independent studies: Pure RL versus Fixed Residual RL, five algorithms on three tasks

| | |
|---|---|
| ![Pure vs residual](figures/F02_pure_vs_residual_rl.png) **Final success.** Pure RL learned no Pick and Place policy (0/300 for every algorithm); every Fixed Residual algorithm reached 280-287/300. | ![Learning curves](figures/F15_learning_curves_success.png) **Learning curves** (training success rate, mean of 3 seeds; training-time, not held-out evaluation). |

Each study's own figures: [Pure RL](studies/pure_rl_five_methods/images) and [Fixed Residual RL](studies/residual_fixed_comparison/images) (final metrics and return learning curves per task).

### Algorithm selection

![Algorithm selection](figures/F03_algorithm_selection.png)

Equal-task-weighted success of each algorithm in each experiment. SAC ranks first under the primary rule and in six of seven sensitivity checks; the Pure RL study favours PPO. SAC was the best-supported overall reinforcement learning algorithm for the three simulated robotic tasks under the project's evaluation criteria. TD3 was a close alternative, and the observed difference was not statistically significant. This recommendation is specific to the evaluated controllers, tasks and experimental conditions.

## Verified findings

The [matched comparison supplement](comparisons/README.md) gives direct Phase 1-4 comparisons across all five RL methods and three tasks, plus separately labeled original-production and FU-1 fault contrasts. Highest observed matched success is PPO P3 for Pick (291/300) and SAC P2 for Switch (297/300). Push has ten phase/method ties at 300/300; TD3 P2 is the lowest-final-error member and SAC P2 the lowest-effort member. These task-specific leaders are descriptive finite-set results; the overall algorithm recommendation, with its scope, is stated at the top of this README. The conventional IK/PID reference remains separate from the five RL algorithms.

- **Pure RL:** all five methods achieved 0/300 Pick-and-Place successes. PPO achieved 300/300 on Push and is the clear winner under the archived paired familywise rule. PPO and SAC each achieved 300/300 on Switch; no clear Switch winner was supported.
- **Fixed Residual RL:** all five methods achieved 300/300 on Push. Pick success ranged from 280/300 to 287/300. No task supported a clear five-way winner under the archived comparison rule.
- **Original production:** 40 of 45 cells completed, yielding 8,000 four-controller rows. Five stopped cells remain stopped. P5-main (Pick/Switch, disturbance 0.008) and exploratory, pilot-informed P5-push (0.0) remain separate; method is confounded with host. A2C Push has only one completed original cell and is not tested by the registered minimum-cell contrast.
- **FU-1:** five separately selected cells, 1,000 rows, changed preparation budgets and different hosts; descriptive only, never pooled with original production or across its two blocks. SAC Pick V5 success is 36/40 versus V4 34/40; A2C Push V5 is 74/80 versus V4 80/80. Preparation completion does not establish efficacy.

See the [production evidence and seven figures](Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/README.md), [Pure RL report](studies/pure_rl_five_methods/results/FINAL_REPORT_EN.md), [Fixed Residual report](studies/residual_fixed_comparison/results/RESIDUAL_COMPARISON_REPORT_EN.md), and [verification limits](docs/VERIFICATION.md). Returns are task-specific. Diagnosis accuracy/F1 do not measure robotic task success. Severe faults, ideal simulated sensors, cell clustering and method-host confounding limit generalization. Registered p-values/intervals retain their original scope; no new inferential verdict is added.

## Video demonstrations

The repository contains **25 MuJoCo videos**: 15 Phase 1–4 replay recordings and 10 Phase 5 local replays. All are illustrative single episodes, not original benchmark or production footage, and each carries its provenance, checksum and label.

### Phase 1–4 replay recordings

[View the 15 verified MuJoCo replay videos](media/README.md), including the three failed Switch demonstrations. These are newly recorded fixed-seed demonstrations, not original benchmark footage or updated benchmark success-rate evidence. [Provenance and checksums](media/PROVENANCE.csv), [Switch diagnosis](media/diagnostics/README.md), and [third-party notices](media/THIRD_PARTY_NOTICES.md) accompany the clips.

Earlier asset/media status documents describe the initial source-only release. The media clearance applies only to the exact 15 Phase 1–4 recordings (the original 12 and the 3 additional Switch recordings; see the clearance-scope table below); the 10 Phase 5 replays have their own separate clearance (table below). Neither clearance adds a runnable simulator bundle or certify other research runtime dependencies.

The media collection preserves the original 12 seed-5,000,000 recordings, including their three failed Switch examples, and adds three explicitly preselected historical-success Switch replays at seed 5,000,001. Phase 1 matches the recorded historical trajectory digest; Phases 3 and 4 match the historical outcomes and step counts but not the trajectory digests. These additions do not change scientific results or benchmark success rates.

### Phase 5 local replays

> Local replay using the final implementation. Not original production footage.

[Ten Phase 5 replay videos](media/phase_5/README.md): V4 and V5 on the same registered combined-fault episode of Push, Pick and Place and Switch (individually and side by side, synchronized by control step), plus a V5 Pick and Place friction demonstration. On-screen labels show the controller, algorithm, task, fault, injection step and, for V5, detection step, diagnosis and logged adaptation mode. Success, steps, injection, detection and diagnosis match the production records; trajectories are not bit-identical.

![Switch V4 vs V5 replay](media/phase_5/stills/P5_replay_compare_switch_V4_R5_vs_V5_R6_combined_severe_SAC22_after_injection_plus10_step30.png)

### Publication clearance scope of the videos

| Recordings | Count | Clearance status |
|---|---:|---|
| Original Phase 1–4 fixed-seed recordings (evaluation seed 5,000,000; nine successes, three Switch failures) | 12 | Cleared for media-only distribution with the bundled third-party notices ([RIGHTS_CLEARANCE.md](media/RIGHTS_CLEARANCE.md)). |
| Additional preselected Phase 1, 3 and 4 Switch success recordings (evaluation seed 5,000,001) | 3 | Covered by the same clearance, as an explicit addendum for these exact files ([RIGHTS_CLEARANCE.md](media/RIGHTS_CLEARANCE.md)). |
| New Phase 5 local replays (seven episodes and three side-by-side comparisons) | 10 | Cleared by the owner (2026-12-30) for media-only distribution with the bundled third-party notices, after a completed rights review with no third-party barrier ([RIGHTS_REVIEW.md](media/phase_5/RIGHTS_REVIEW.md), [clearance addendum](media/RIGHTS_CLEARANCE.md#phase-5-local-replays-addendum)). This is a separate clearance for these exact files. |

The clearances cover only the exact files listed in the checksum manifests; they are not a blanket release for other footage. The three October 2026 historical V5 demonstrations are not included in this repository.

## Installation, inspection and reproduction

Use Python 3.12 for inspection. These standard-library checks execute no controller or simulation and install nothing:

```powershell
python run_phase.py --phase 1 --check
python run_phase.py --phase 5 --check
```

They currently report withheld scene assets and missing optional scientific packages; a nonzero result is expected. The approved canonical source and gate helper have verified hashes. Full runtime verification has not passed.

For future authorized reproduction, create an isolated environment, review [recorded dependency profiles](docs/PHASE5_DEPENDENCIES.md), and resolve the [withheld assets](docs/ASSET_STATUS.md) first. Illustrative environment setup, not executed or certified during publication preparation:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

requirements.txt contains broad historical minimums, not a verified lock. Installation alone cannot restore scenes, meshes, matching per-cell checkpoints, normalizers, calibrations, ensembles and approved configuration records. No incompatible replacement is supplied. Do not run against original research outputs or label a new run as a byte-identical reproduction without the matching source/protocol/asset identities.

### Recomputed results

[analysis/](analysis/README.md) contains read-only scripts and tables that reproduce the published Phase 1–5, FU-1 (descriptive), Pure RL and Fixed Residual RL numbers from the saved episode records.

## Publication scope and limitations

Owner-controlled, verified figures are included. The separately documented Phase 1–4 replay media retains genuine success and failure examples, provenance, checksums and third-party notices. No binary model or robot runtime asset is distributed. No historical recording is presented as final production footage. Protocol JSONs are explicitly annotated publication views: scientific settings are unchanged, while non-scientific exclusions wording and byte identities differ from the original frozen files. Original evidence remains preserved privately.

[Publication permissions](docs/PUBLICATION_PERMISSIONS.md) document scope. Third-party licenses applicable to the replay media are documented in [media notices](media/THIRD_PARTY_NOTICES.md). No runtime certification or license grant over other unresolved materials is implied.

The derived performance plots in [`figures/`](figures) and the algorithm recommendation were added with the owner's authorization (2026-12-30); they are recomputed from the published episode records and keep the disclosures stated above.

## Acknowledgements and third-party licences

The simulations use the [MuJoCo](https://github.com/google-deepmind/mujoco) physics engine and the UR5e and Robotiq 2F-85 models of [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (UR5e: BSD-3-Clause; Robotiq 2F-85: BSD-2-Clause); learning uses [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and PyTorch. The robot models are not redistributed here; the rendered videos keep the bundled notices: [third-party notices](media/THIRD_PARTY_NOTICES.md), [UR5e licence](media/licenses/universal_robots_ur5e_LICENSE.txt), [Robotiq licence](media/licenses/robotiq_2f85_LICENSE.txt) and [caption font (DejaVu) licence](media/licenses/LICENSE_DEJAVU.txt). No third-party name is used as an endorsement.
