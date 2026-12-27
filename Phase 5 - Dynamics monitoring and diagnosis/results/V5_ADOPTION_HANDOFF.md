# V5 adoption handoff

## Decision

**Scoped adoption is supported for the frozen V5 dynamics-monitoring simulation release. Overall V5 package adoption is not yet cleared.** Keep these decisions separate in the report and presentation.

The reviewed dynamics check passes:

```powershell
.\.venv\Scripts\python.exe -B .\validate_v5_dynamics_runtime.py --check
```

Recorded result: `V5 DYNAMICS CHECK PASSED: 45/45 episodes; task, detection, diagnosis, budgets and asset hashes match.` This checks the frozen evidence and release hashes; it does not prove universal superiority or accept the stale residual-assist package.

## Evidence for the V5 contribution9

- A paired phase pilot used 270 episodes across three tasks, five scenarios, three seeds and six controller routes (PID, V2 error SAC, V2 phase SAC, V3b, V4 and V5). In the tested severe-shift cases, V5 detected 35/36 injected shifts and correctly diagnosed 35/36. The per-task records and methods are in `results/v5_paired_v4_v5_comparison_20261026/`.
- A fresh fixed-versus-adaptive ablation used 150 episodes: three tasks, five scenarios, five seeds, and both V5 variants. Both variants kept the same monitor; the fixed variant disabled controller adaptation.
- On Push, both variants succeeded in 25/25 episodes. Adaptive V5 averaged 165.6 steps versus 243.0 for fixed V5. Across 20 shifted pairs, adaptive V5 used fewer steps in 17, tied in 3, and used no more steps in any pair. The exploratory paired bootstrap interval for the mean step difference was -133.0 to -60.9 steps.
- Pick and Switch success counts were unchanged by adaptation. The fresh Pick nominal set had one false alarm among five seeds. Switch diagnosis was correct in 19/20 fixed and 18/20 adaptive shifted episodes.

Full calculations and limits: `results/v5_adaptation_ablation_20261026/PHASE_COMPARISON_FINAL.md`.

## Claims supported

Use wording such as:
 V5 adds dynamics-shift monitoring and diagnosis to the prior hybrid controller. In paired MuJoCo tests with severe injected shifts, it detected most tested shifts. Adaptive V5 reduced the number of Push control steps relative to fixed V5 while maintaining the same task-success rate. The tested evidence does not establish that V5 is the best controller across every task or shift.

State that these results use ideal simulated force, acceleration and torque observers. Do not describe them as real-robot validation.

## Remaining gates for full package adoption

1. `V5_ADOPTION_STATUS.json` records the broader integration as `NOT_ACCEPTED`: reviewed policy and assist assets have stale source hashes, and the complete three-task integration smoke was not finished. The `run_v5_accepted.py` checker is not present in the current workspace; use the dynamics validator above only for the narrower release check.
2. The separate learned-force refit remains `NOT_ACCEPTED`; it must not be combined with the passing dynamics-baseline result.
3. The new adaptation ablation tested severe shifts only, with five seeds per condition. The Pick false alarm and Switch diagnosis misses remain in the evidence. Broader claims require held-out mild/moderate tests and enough seeds to estimate uncertainty.
4. Issue or update a broader release manifest only after the stale policy assets are reconciled and all three task smoke tests pass against the exact source and weights being delivered.

## Reproduction and evidence safety

The ablation script refuses to overwrite existing episode evidence. Use a new output directory for a rerun:

```powershell
.\.venv\Scripts\python.exe -u -B .\run_v5_adaptation_ablation.py --out .\results\v5_adaptation_ablation_rerun
```

The interrupted exploratory run under `results/v5_comprehensive_comparison_20261026/` is explicitly marked incomplete and is not used in the reported metrics. No V5 controller source, learned model, or reviewed release asset was changed for the comparisons.
