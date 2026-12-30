# Phase 5 MuJoCo replay demonstrations

> Local replay using the final implementation. Not original production footage.

Seven pre-registered episodes from the original Phase 5 production benchmark (SAC, training seed 22) were replayed once each on a local machine with the unchanged final implementation, the frozen calibration and diagnoser of each cell, and the production disturbance settings (Push: frozen 0.0, no override; Pick and Place and Switch: 0.008). Cases and seeds were fixed before replaying; their production outcomes were already known. No parameter, seed or model was changed.

| Case | Task | Controller | Injected change (severe) | Applied at step | Detection / diagnosis | Steps | Outcome | Video |
|---|---|---|---|---:|---|---:|---|---|
| R1 | Push | V4 | combined | 20 | — (V4 has no detector) | 163 | SUCCESS | [MP4](P5_replay_R1_push_SAC22_V4_combined_severe_seed5880000_success.mp4) |
| R2 | Push | V5 | combined | 20 | step 23 / combined | 151 | SUCCESS | [MP4](P5_replay_R2_push_SAC22_V5_combined_severe_seed5880000_success.mp4) |
| R3 | Pick and Place | V4 | combined | 292 | — | 468 | SUCCESS | [MP4](P5_replay_R3_pick_and_place_SAC22_V4_combined_severe_seed5880000_success.mp4) |
| R4 | Pick and Place | V5 | combined | 292 | step 295 / combined | 460 | SUCCESS | [MP4](P5_replay_R4_pick_and_place_SAC22_V5_combined_severe_seed5880000_success.mp4) |
| R5 | Switch | V4 | combined | 20 | — | 171 | SUCCESS | [MP4](P5_replay_R5_switch_SAC22_V4_combined_severe_seed5880000_success.mp4) |
| R6 | Switch | V5 | combined | 20 | step 23 / combined | 116 | SUCCESS | [MP4](P5_replay_R6_switch_SAC22_V5_combined_severe_seed5880000_success.mp4) |
| R7 | Pick and Place | V5 | friction | 330 | step 355 / friction | 543 | SUCCESS | [MP4](P5_replay_R7_pick_and_place_SAC22_V5_friction_severe_seed5840000_success.mp4) |

Synchronized V4-versus-V5 comparisons (same registered seed, fault and schedule; both sides at the same decision step): [Push](P5_replay_compare_push_V4_R1_vs_V5_R2_combined_severe_SAC22.mp4) · [Pick and Place](P5_replay_compare_pick_and_place_V4_R3_vs_V5_R4_combined_severe_SAC22.mp4) · [Switch](P5_replay_compare_switch_V4_R5_vs_V5_R6_combined_severe_SAC22.mp4). R7 is a separate friction demonstration; in the production record of that episode V4 failed (V4 was not replayed for it).

![Switch V4 vs V5 after the injected change](stills/P5_replay_compare_switch_V4_R5_vs_V5_R6_combined_severe_SAC22_after_injection_plus10_step30.png)

**Verification.** Success, step count, scheduled and applied fault step, detection step, diagnosis, controller switches and drops equal the production record in all seven cases. Trajectory fingerprints differ in all seven (different machine; floating-point results are not bit-identical across hosts); final errors differ by under 0.000001 mm in R1–R6 and by 0.46 mm in R7 (10.51 vs 10.04 mm). V5 detector-trace text columns equal production; numeric columns differ by at most 0.003. Every MP4 was decoded in full and its frames compared with the recorded frames. Details: [PROVENANCE_P5.csv](PROVENANCE_P5.csv).

**Overlays and playback.** Labels show only recorded values: the injected change and its applied step, and for V5 the detection step, episode diagnosis and the logged adaptation mode and expert (Pick and Place logs every 5 steps). V4 has no per-step log, so no V4 indicators are drawn. Playback is real time for every clip (50 frames per second = one 0.02 s control step per frame); the final frame is held for 2 s, as stated on screen.

**Status.** Illustrative single episodes, not performance evidence. Cleared by the owner (2026-12-30) for media-only distribution with the bundled third-party notices, after the completed [rights review](RIGHTS_REVIEW.md).
