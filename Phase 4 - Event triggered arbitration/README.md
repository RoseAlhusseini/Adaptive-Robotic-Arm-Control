# Phase 4: Event-Triggered Arbitration

## Purpose and new mechanism

Use calibrated events and dwell rules to decide when counterfactual arbitration runs. This introduces selective arbitration over the Phase 3 controller.

## Difference from the previous phase

Extends Phase 3: Counterfactual Arbitration.

## Implementation and setup

The preserved source is in code/, results in results/, and media notes in images/ and videos/. Tasks are Push, Pick and Place, and Switch. Installations and experiments were not run during publication preparation. requirements.txt supplies broad historical minimums, not a verified lock. [Environment and asset requirements](../docs/PHASE5_DEPENDENCIES.md) identify the unresolved runtime versions and bundles. The five algorithms PPO, SAC, A2C, DDPG and TD3 appear in the separate fixed-destination comparisons and the approved production evaluation. Historical controller-development records remain separate from that five-method evidence.

## Safe checks and execution instructions

From the staged repository root, this dependency/source check imports no controller or simulator and writes no research output:

```powershell
python run_phase.py --phase 4 --check
```

After matching dependencies and assets are verified and execution is separately authorized, the shared source-path launcher accepts the original controller arguments. Illustrative original CLI syntax:

```powershell
python run_phase.py --phase 4 -- --task push --mode benchmark --episodes 100
```

These are execution instructions, not commands run during this preparation. Use a separate reproduction workspace and output area; never execute against the original research folder or frozen results. For phases requiring learned assets, a valid package installation alone is insufficient. Phase 5 must remain blocked until its finalized code/helper/model identities are reconciled. See [verification](../docs/VERIFICATION.md).

## Results and limitations

Historical calibration samples and benchmark/efficiency tables are preserved by task. Their protocols differ from other stages. Calibration and full benchmark execution were not rerun here.

## Figures and simulation media

Owner-controlled study figures are included where verified. No simulation recording or video-derived preview is included because public redistribution rights are unresolved. No unrelated clip is presented as production footage. Scene/model assets are withheld, so the source is not advertised as a runnable simulator package.

[Home](../README.md) Â· [Next: Phase 5](../Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/README.md)
