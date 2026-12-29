# Phase 4 — Event-Triggered Arbitration

New MuJoCo replay demonstrations — not original benchmark footage. Outcomes below are native simulator flags for one fixed-seed episode per task, not benchmark success-rate estimates.

| Task | Actual outcome | Steps | Video |
|---|---|---:|---|
| push | SUCCESS | 253 | [MP4](push_success_seed5000000.mp4) |
| pick and place | SUCCESS | 355 | [MP4](pick_and_place_success_seed5000000.mp4) |
| switch | FAILURE | 600 | [MP4](switch_failure_seed5000000.mp4) |

Seed 5,000,000; cap 600 steps; disturbance standard deviation 0.008. SAC training seed 11; approved fixed policy/normalizer identities. One SAC cell does not represent the five-algorithm study.

[Full provenance and checksums](../PROVENANCE.csv) · [Media overview](../README.md) · [Third-party notices](../THIRD_PARTY_NOTICES.md)


## Additional Switch success example — seed 5,000,001

> New replay of a preselected historically successful episode — not original benchmark footage.

[Additional Switch SUCCESS replay](switch_success_seed5000001.mp4): **107 native controller steps**, matching the historical success flag and step count. The original [seed-5,000,000 failed Switch replay](switch_failure_seed5000000.mp4) remains unchanged and publicly available.

The native outcome and step count match the historical record, but the recorded trajectory digest does not. This is not claimed as exact historical trajectory reproduction.

This episode was explicitly preselected from an originally successful evaluation record; it is an illustrative success example, not a new benchmark or success-rate estimate. The original 600-step cap, controller, checkpoint/normalizer pair, physics and native success conditions are unchanged.

[Additional replay provenance](../ADDITIONAL_SWITCH_PROVENANCE.csv) · [All video SHA-256 checksums](../VIDEO_SHA256SUMS)
