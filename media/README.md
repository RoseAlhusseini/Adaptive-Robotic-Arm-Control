# Phase 1–4 MuJoCo replay demonstrations

> New MuJoCo replay demonstration — not original benchmark footage.

Fifteen genuine MuJoCo replay recordings: the original twelve fixed-seed examples (nine native successes and three failures) plus three additional preselected historical-success Switch replays. The original clips and failure labels are preserved. These are illustrative single episodes, not a new evaluation or aggregate success-rate comparison. Failed Switch clips are retained. All learned-controller clips use one approved SAC training-seed-11 cell, not all five algorithms.

## Original twelve recordings — seed 5,000,000

| Phase | Push | Pick and Place | Switch |
|---|---|---|---|
| [Phase 1 — IK/PID Baseline](phase_1/README.md) | [SUCCESS](phase_1/push_success_seed5000000.mp4) | [SUCCESS](phase_1/pick_and_place_success_seed5000000.mp4) | [FAILURE](phase_1/switch_failure_seed5000000.mp4) |
| [Phase 2 — Bounded Residual Reinforcement Learning](phase_2/README.md) | [SUCCESS](phase_2/push_success_seed5000000.mp4) | [SUCCESS](phase_2/pick_and_place_success_seed5000000.mp4) | [SUCCESS](phase_2/switch_success_seed5000000.mp4) |
| [Phase 3 — Counterfactual Arbitration](phase_3/README.md) | [SUCCESS](phase_3/push_success_seed5000000.mp4) | [SUCCESS](phase_3/pick_and_place_success_seed5000000.mp4) | [FAILURE](phase_3/switch_failure_seed5000000.mp4) |
| [Phase 4 — Event-Triggered Arbitration](phase_4/README.md) | [SUCCESS](phase_4/push_success_seed5000000.mp4) | [SUCCESS](phase_4/pick_and_place_success_seed5000000.mp4) | [FAILURE](phase_4/switch_failure_seed5000000.mp4) |

Each link opens/downloads the actual repository MP4; inline playback is not promised. All files are H.264 MP4, under 1 MB each, and were decoded in full. Rendering is 640×480 plus an 80-pixel caption band. Checksums and configuration identities: [PROVENANCE.csv](PROVENANCE.csv) and [VIDEO_SHA256SUMS](VIDEO_SHA256SUMS).

The fixed evaluation seed is 5,000,000, with a 600-step cap and disturbance standard deviation 0.008. Recovery is requested consistently; the finalized wrapper activates it only for Pick and Place. No scene, controller, checkpoint, normalizer or success threshold was altered.

[Switch diagnosis](diagnostics/README.md) explains why time-limit extension is not currently supported. Contact, depression and geometric success conditions must be distinguished.

Ten trajectory digests were persisted and none exactly matches the original historical trajectory; two Phase 2 digests were lost during final sidecar serialization. Their native outcome records were recovered from saved transition logs without replaying the episodes; video hashes and complete decoding are verified. Unavailable fields are explicit in PROVENANCE.csv. Do not interpret these clips as exact historical reproduction.

Required runtime versions were MuJoCo 3.8.1, NumPy 2.4.6, Torch 2.12.0+cpu and SB3 2.8.0; Python 3.12.1 on Windows. These differ from the historical Linux host. No training or new benchmark calculations occurred.

[Rights clearance](RIGHTS_CLEARANCE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Asset license mapping](ASSET_LICENSE_MAP.csv)


## Three additional preselected Switch success examples

> New replay of a preselected historically successful episode — not original benchmark footage.

The collection now contains 15 videos: the original 12 recordings above plus these three additional examples. The original three failed Switch clips remain unchanged; none was replaced. Both sets keep the original 600-step limit and all controller, physics, checkpoint, normalization and native success criteria.

| Phase | Algorithm | Evaluation seed | Actual / historical steps | Native outcome | Recorded trajectory digest | Video |
|---|---|---:|---:|---|---|---|
| 1 | IK/PID baseline | 5000001 | 109 / 109 | SUCCESS | Matches historical record | [MP4](phase_1/switch_success_seed5000001.mp4) |
| 3 | SAC, training seed 11 | 5000001 | 114 / 114 | SUCCESS | Does not match historical record | [MP4](phase_3/switch_success_seed5000001.mp4) |
| 4 | SAC, training seed 11 | 5000001 | 107 / 107 | SUCCESS | Does not match historical record | [MP4](phase_4/switch_success_seed5000001.mp4) |

These episodes were selected from original native-success records before replay, using the earliest such primary-evaluation seed for each phase. This disclosed post-hoc selection supplies success examples; it does not change scientific results, benchmark success rates or the interpretation of the original failures. A matching digest concerns the recorded actions/observations, not every internal simulator state. All three clips are new footage even where a digest matches.

[Additional provenance and historical comparison](ADDITIONAL_SWITCH_PROVENANCE.csv) · [All 15 video checksums](VIDEO_SHA256SUMS). The original PROVENANCE.csv and its two unavailable Phase 2 trajectory digests remain unchanged.

## Phase 5 local replays

> Local replay using the final implementation. Not original production footage.

Ten further videos from seven pre-registered Phase 5 production episodes (SAC, training seed 22): V4 and V5 on the first combined-fault episode of each task, three synchronized V4-versus-V5 comparisons and one V5 Pick and Place friction demonstration. All discrete outcomes match the production records; trajectories are not bit-identical. See [phase_5/README.md](phase_5/README.md), [provenance](phase_5/PROVENANCE_P5.csv), [checksums](phase_5/VIDEO_SHA256SUMS) and the [rights review](phase_5/RIGHTS_REVIEW.md). These ten files were cleared separately by the owner (2026-12-30) for media-only distribution with the bundled notices; see the [clearance addendum](RIGHTS_CLEARANCE.md#phase-5-local-replays-addendum).
