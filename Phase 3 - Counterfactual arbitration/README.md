# Phase 3: Counterfactual Arbitration

## Purpose and new mechanism

Compare candidate controllers through same-state counterfactual rollouts and an outcome ensemble. The historical expert policies are SAC; this phase is not a completed five-algorithm benchmark.

## Difference from the previous phase

Extends Phase 2: Bounded Residual Reinforcement Learning.

## Implementation and setup

The preserved source is in code/, results in results/, and media notes in images/ and videos/. Tasks are Push, Pick and Place, and Switch. Installations and experiments were not run during publication preparation. requirements.txt supplies broad historical minimums, not a verified lock. [Environment and asset requirements](../docs/PHASE5_DEPENDENCIES.md) identify the unresolved runtime versions and bundles. The five algorithms PPO, SAC, A2C, DDPG and TD3 appear in the separate fixed-destination comparisons and the approved production evaluation. Historical controller-development records remain separate from that five-method evidence.

## Safe checks and execution instructions

From the staged repository root, this dependency/source check imports no controller or simulator and writes no research output:

```powershell
python run_phase.py --phase 3 --check
```

After matching dependencies and assets are verified and execution is separately authorized, the shared source-path launcher accepts the original controller arguments. Illustrative original CLI syntax:

```powershell
python run_phase.py --phase 3 -- --task push --mode benchmark --episodes 100
```

These are execution instructions, not commands run during this preparation. Use a separate reproduction workspace and output area; never execute against the original research folder or frozen results. For phases requiring learned assets, a valid package installation alone is insufficient. Phase 5 must remain blocked until its finalized code/helper/model identities are reconciled. See [verification](../docs/VERIFICATION.md).

## Results and limitations

Historical counterfactual datasets, benchmark episodes and task-specific summaries are preserved. The full benchmark was not rerun for this preparation; no universal benefit or five-method progression is verified.

## Figures and simulation media

Owner-controlled study figures are included where verified. No simulation recording or video-derived preview is included because public redistribution rights are unresolved. No unrelated clip is presented as production footage. Scene/model assets are withheld, so the source is not advertised as a runnable simulator package.

[Home](../README.md) Â· [Next: Phase 4](../Phase%204%20-%20Event%20triggered%20arbitration/README.md)
