# Adaptive Robotic Arm Control

This Capstone presents five phases of robotic control research and their verified simulation evidence. It covers **Push, Pick and Place, and Switch**, with **PPO, SAC, A2C, DDPG and TD3**. Source, results and figures are retained within their original study scopes. No real-hardware performance or universal best algorithm is claimed.

## Five phases

| Phase | Purpose and new mechanism | Evidence boundary |
|---|---|---|
| [1 - IK/PID Baseline](Phase%201%20-%20Simulation%20and%20IK%20PID%20baseline/README.md) | Task environments, inverse kinematics, PID and waypoint control. | No standalone frozen original-baseline result table; later reference rows keep their own protocols. |
| [2 - Bounded Residual Reinforcement Learning](Phase%202%20-%20Bounded%20residual%20learning/README.md) | Gated, bounded SAC corrections over IK/PID; Pick grasp recovery. | Historical summary discrepancies and checkpoint-binding gaps are disclosed. |
| [3 - Counterfactual Arbitration](Phase%203%20-%20Counterfactual%20arbitration/README.md) | Same-state candidate rollouts and an outcome ensemble select controllers. | Historical task-specific benchmark evidence; no new runtime reproduction. |
| [4 - Event-Triggered Arbitration](Phase%204%20-%20Event%20triggered%20arbitration/README.md) | Calibrated events and dwell rules limit arbitration calls. | Protocol-specific calibration/efficiency results; no universal gain claimed. |
| [5 - Dynamics Monitoring, Diagnosis and Recovery](Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/README.md) | Task observers, shift diagnosis and scoped recovery/adaptation; five-method production evaluation. | Original production and the descriptive FU-1 follow-up remain separate. |

Historical development used a SAC-based hybrid chain. The independent Pure RL and Fixed Residual RL comparisons and the approved five-method production evaluation are separate experiments, not evidence that every historical stage completed the same five-method protocol.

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

## Verified findings

The [matched comparison supplement](comparisons/README.md) gives direct Phase 1-4 comparisons across all five RL methods and three tasks, plus separately labeled original-production and FU-1 fault contrasts. Highest observed matched success is PPO P3 for Pick (291/300) and SAC P2 for Switch (297/300). Push has ten phase/method ties at 300/300; TD3 P2 is the lowest-final-error member and SAC P2 the lowest-effort member. These are descriptive finite-set results, not an overall winner or a new inferential decision. The conventional IK/PID reference remains separate from the five RL algorithms.

- **Pure RL:** all five methods achieved 0/300 Pick-and-Place successes. PPO achieved 300/300 on Push and is the clear winner under the archived paired familywise rule. PPO and SAC each achieved 300/300 on Switch; no clear Switch winner was supported.
- **Fixed Residual RL:** all five methods achieved 300/300 on Push. Pick success ranged from 280/300 to 287/300. No task supported a clear five-way winner under the archived comparison rule.
- **Original production:** 40 of 45 cells completed, yielding 8,000 four-controller rows. Five stopped cells remain stopped. P5-main (Pick/Switch, disturbance 0.008) and exploratory, pilot-informed P5-push (0.0) remain separate; method is confounded with host. A2C Push has only one completed original cell and is not tested by the registered minimum-cell contrast.
- **FU-1:** five separately selected cells, 1,000 rows, changed preparation budgets and different hosts; descriptive only, never pooled with original production or across its two blocks. SAC Pick V5 success is 36/40 versus V4 34/40; A2C Push V5 is 74/80 versus V4 80/80. Preparation completion does not establish efficacy.

See the [production evidence and seven figures](Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/README.md), [Pure RL report](studies/pure_rl_five_methods/results/FINAL_REPORT_EN.md), [Fixed Residual report](studies/residual_fixed_comparison/results/RESIDUAL_COMPARISON_REPORT_EN.md), and [verification limits](docs/VERIFICATION.md). Returns are task-specific. Diagnosis accuracy/F1 do not measure robotic task success. Severe faults, ideal simulated sensors, cell clustering and method-host confounding limit generalization. Registered p-values/intervals retain their original scope; no new inferential verdict is added.

## Figures by phase

All figures below were already published and authorized in this repository; no new analysis is added here. Each figure keeps the scope stated in its own README.

**Phases 1-4 (matched certified evaluation).** Each panel shows task success (%), mean final error (mm) and mean failure-penalized decisions for P2 (bounded residual RL), P3 (counterfactual arbitration) and P4 (event-triggered arbitration) with all five algorithms; the dashed line is the Phase 1 IK/PID reference (100 episodes; 300 per RL bar). Bounded residual learning gave the largest gain (Switch) and the fewest decisions (SAC/TD3 Push and Switch); arbitration in P3/P4 did not keep that gain on Switch and used more decisions. See the [matched comparison supplement](comparisons/README.md).

![Push matched comparison](comparisons/figures/MATCHED_push.png)
![Pick and Place matched comparison](comparisons/figures/MATCHED_pick_and_place.png)
![Switch matched comparison](comparisons/figures/MATCHED_switch.png)

**Phase 5 (original production, separate cohort).** V4 versus V5 task success, success by injected fault type, diagnosis measures and confusion matrices. Net gains concentrate in Pick and Place friction; P5-main (disturbance 0.008) and exploratory P5-push (0.0) are not pooled; method is confounded with host. Diagnosis accuracy/F1 is not task success.

![Original Phase 5 task success](<Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/images/original/P5_original_task_success.png>)
![Original fault-specific V4 versus V5](comparisons/figures/P5_ORIGINAL_FAULT_ROBUSTNESS.png)
![Original diagnosis measures](<Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/images/original/P5_original_diagnosis.png>)
![P5-main confusion matrix](<Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/images/original/P5_P5-main_confusion.png>)
![P5-push confusion matrix](<Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/images/original/P5_P5-push_confusion.png>)

**FU-1 follow-up (descriptive only, never pooled).**

![FU-1 success under shift](<Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/images/fu1/FU1_F3_success_under_shift.png>)
![FU-1 fault-specific view](comparisons/figures/FU1_FAULT_ROBUSTNESS.png)

**Independent studies: Pure RL versus Fixed Residual RL, five algorithms on three tasks.** Final metrics and learning curves of each study (three training seeds, 300,000 interactions per run). Pure RL learned no Pick and Place policy (0/300 for every method), whereas every Fixed Residual method reached 280-287/300.

| Task | Pure RL | Fixed Residual RL |
|---|---|---|
| Push | ![Pure RL Push](studies/pure_rl_five_methods/images/push_final_metrics.png) ![Pure RL Push curves](studies/pure_rl_five_methods/images/push_learning_curves.png) | ![Fixed Residual Push](studies/residual_fixed_comparison/images/push_final_metrics.png) ![Fixed Residual Push curves](studies/residual_fixed_comparison/images/push_learning_curves.png) |
| Pick and Place | ![Pure RL Pick](studies/pure_rl_five_methods/images/pick_and_place_final_metrics.png) ![Pure RL Pick curves](studies/pure_rl_five_methods/images/pick_and_place_learning_curves.png) | ![Fixed Residual Pick](studies/residual_fixed_comparison/images/pick_and_place_final_metrics.png) ![Fixed Residual Pick curves](studies/residual_fixed_comparison/images/pick_and_place_learning_curves.png) |
| Switch | ![Pure RL Switch](studies/pure_rl_five_methods/images/switch_final_metrics.png) ![Pure RL Switch curves](studies/pure_rl_five_methods/images/switch_learning_curves.png) | ![Fixed Residual Switch](studies/residual_fixed_comparison/images/switch_final_metrics.png) ![Fixed Residual Switch curves](studies/residual_fixed_comparison/images/switch_learning_curves.png) |

## Installation and safe inspection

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

## Figures, media and publication scope

Owner-controlled, verified figures are included. The separately documented Phase 1?4 replay media retains genuine success and failure examples, provenance, checksums and third-party notices. No binary model or robot runtime asset is distributed. No historical recording is presented as final production footage. Protocol JSONs are explicitly annotated publication views: scientific settings are unchanged, while non-scientific exclusions wording and byte identities differ from the original frozen files. Original evidence remains preserved privately.

[Publication permissions](docs/PUBLICATION_PERMISSIONS.md) document scope. Third-party licenses applicable to the replay media are documented in [media notices](media/THIRD_PARTY_NOTICES.md). No runtime certification or license grant over other unresolved materials is implied.

## Phase 1?4 replay demonstrations

[View the 15 verified MuJoCo replay videos](media/README.md), including the three failed Switch demonstrations. These are newly recorded fixed-seed demonstrations, not original benchmark footage or updated benchmark success-rate evidence. [Provenance and checksums](media/PROVENANCE.csv), [Switch diagnosis](media/diagnostics/README.md), and [third-party notices](media/THIRD_PARTY_NOTICES.md) accompany the clips.

Earlier asset/media status documents describe the initial source-only release. The new media clearance applies only to these exact 12 recordings and does not add a runnable simulator bundle or certify other research runtime dependencies.

The media collection preserves the original 12 seed-5,000,000 recordings, including their three failed Switch examples, and adds three explicitly preselected historical-success Switch replays at seed 5,000,001. Phase 1 matches the recorded historical trajectory digest; Phases 3 and 4 match the historical outcomes and step counts but not the trajectory digests. These additions do not change scientific results or benchmark success rates.

## Recomputed results

[analysis/](analysis/README.md) contains read-only scripts and tables that reproduce the published Phase 1–5, FU-1 (descriptive), Pure RL and Fixed Residual RL numbers from the saved episode records.
