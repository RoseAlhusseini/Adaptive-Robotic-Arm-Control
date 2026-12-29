# Switch failure diagnosis — existing fixed-seed replay evidence

These calculations use saved transition logs only. No new simulation, controller change, seed selection or step-limit increase was performed. Original clips and scientific results remain unchanged.

| Phase | Steps / cap | First robot contact | Maximum depression (mm) | Maximum while contact (mm) | Final pinch→body distance (mm) | Native outcome |
|---|---:|---:|---:|---:|---:|---|
| 1 | 600 / 600 | 47 | 10.519 | 6.421 | 49.810 | FAILURE |
| 2 | 104 / 600 | 41 | 11.540 | 11.540 | 46.726 | SUCCESS |
| 3 | 600 / 600 | 87 | 10.619 | 5.397 | 49.887 | FAILURE |
| 4 | 600 / 600 | 48 | 10.712 | 9.615 | 50.112 | FAILURE |

Native success requires all four conditions simultaneously: depression >8 mm, robot/button contact, pinch-site horizontal distance to target <35 mm, and pinch-site height below target height +20 mm. The 35 mm threshold is horizontal; it cannot be compared directly with Euclidean reach_dist. Source: finalized task_envs.py _reward() and _button_robot_contact().

**Phases 1 and 3:** maximum depression exceeded 8 mm only when the contact flag was false. At no recorded control step were sufficient depression and contact simultaneous. Both reached PRESS early and remained there for over 550 steps. Their last 100 steps retained contact but mean depression was below 6 mm. This supports inadequate sustained pressing/contact coordination, not delayed arrival at the button.

**Phase 4:** sufficient depression and contact were simultaneous at 315 recorded steps, but native success remained false. Therefore at least one pinch-site XY/height gate failed at those steps. The logs cannot determine which gate or the underlying force/geometry mechanism, because those individual margins and contact geometry IDs were not saved. At the final step depression was also below threshold.

**Arbitration:** Phase 3 chose PID 546/600 steps (91.0%); Phase 4 chose PID 584/600 (97.3%) with 51 rearbitrations. The continuous Phase 2 residual controller succeeded at step 104. These observations are consistent with less sustained residual assistance in Phases 3/4, but do not prove fallback caused failure. Per-decision fallback reasons were not recorded; historical benchmark fallback counts must not be presented as new replay measurements.

**Duration:** the three failures were truncated at 600, but reaching a time cap does not establish duration as the cause. No evidence-based step-budget increase is recommended. Extra time might change a stochastic trajectory, but no success prediction is justified.

**Limits on exact diagnosis:** button_contact accepts any robot-body contact, not specifically a named gripper pad. Frames show the gripper over the button, and the logged pinch-site distances establish proximity, but pad identity/force and exact surface gap are not recoverable. No full qpos/qvel or raw observation vectors were persisted. More specific root-cause claims would require a separately approved telemetry-only diagnostic replay.

**Error metric clarification:** saved new Switch outcome logs use task_dist = 0.020 − depression; this is not the gripper distance. The original matched evaluation used reach_dist for its Switch final-error field. Both quantities retain their explicit names here; they must not be merged into an unlabeled cross-protocol final-error comparison.

![Saved Switch traces](switch_trace_diagnosis.png)

[Trace data](switch_traces.csv) · [Summary](switch_summary.csv)
