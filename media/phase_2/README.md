# Phase 2 — Bounded Residual Reinforcement Learning

New MuJoCo replay demonstrations — not original benchmark footage. Outcomes below are native simulator flags for one fixed-seed episode per task, not benchmark success-rate estimates.

| Task | Actual outcome | Steps | Video |
|---|---|---:|---|
| push | SUCCESS | 138 | [MP4](push_success_seed5000000.mp4) |
| pick and place | SUCCESS | 351 | [MP4](pick_and_place_success_seed5000000.mp4) |
| switch | SUCCESS | 104 | [MP4](switch_success_seed5000000.mp4) |

Seed 5,000,000; cap 600 steps; disturbance standard deviation 0.008. SAC training seed 11; approved fixed policy/normalizer identities. One SAC cell does not represent the five-algorithm study.

[Full provenance and checksums](../PROVENANCE.csv) · [Media overview](../README.md) · [Third-party notices](../THIRD_PARTY_NOTICES.md)
