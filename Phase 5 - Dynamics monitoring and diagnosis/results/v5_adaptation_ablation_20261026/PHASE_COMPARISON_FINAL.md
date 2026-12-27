# V5 phase comparison and adaptation evidence

## Study 1: paired phase comparison

270 episodes: 3 tasks ? 5 scenarios (normal, mass, friction, actuator, combined) ? 3 seeds ? 6 controllers. Controllers were PID, the V2 SAC error expert, the V2 SAC phase expert, V3b counterfactual arbitration, V4 event-triggered arbitration, and V5 adaptive. All used the same V5 MuJoCo runtime, shift severity, seed, shift timing, and physical scenario within each paired comparison. The V2/V3b routes were evaluated through the same V5 environment.

| Task | V2 error SAC | V2 phase SAC | V3b | V4 | V5 adaptive |
|---|---:|---:|---:|---:|---:|
| pick_and_place | 9/12; 625 steps | 11/12; 549 | 11/12; 619 | 10/12; 595 | 11/12; 535 |
| push | 12/12; 118 steps | 12/12; 147 | 12/12; 225 | 12/12; 243 | 12/12; 171 |
| switch | 12/12; 142 steps | 12/12; 160 | 12/12; 168 | 12/12; 170 | 12/12; 168 |

V5 detection/correct-diagnosis rates in this severe-shift pilot were 12/12 for Pick, 11/12 for Push, and 12/12 for Switch. No normal false alarm occurred among the 3 pilot seeds per task. This is a small pilot, not a significance test.

## Study 2: fixed versus adaptive V5

150 episodes: 3 tasks ? 5 scenarios ? 5 fresh seeds ? 2 paired controllers. V5 fixed keeps the same monitor and diagnosis but disables adaptive controller intervention. V5 adaptive enables intervention. Every pair has the same seed, shift, severity, and injection step.

| Task | Variant | Success | Mean steps (all scenarios) | Shift detection | Correct diagnosis on shifts | False alarms on normal seeds |
|---|---|---:|---:|---:|---:|---:|
| pick_and_place | v5_fixed | 24/25 | 572.8 | 100% | 100% | 20% |
| pick_and_place | v5_adaptive | 24/25 | 559.4 | 100% | 100% | 20% |
| push | v5_fixed | 25/25 | 243.0 | 100% | 100% | 0% |
| push | v5_adaptive | 25/25 | 165.6 | 100% | 100% | 0% |
| switch | v5_fixed | 25/25 | 173.2 | 100% | 95% | 0% |
| switch | v5_adaptive | 25/25 | 171.4 | 100% | 90% | 0% |

### Paired adaptive-minus-fixed step differences on shifted episodes

Negative numbers mean the adaptive controller used fewer control steps. Intervals are exploratory 95% percentile bootstrap intervals over 20 matched shifted episodes per task (4 fault types x 5 seeds).

| Task | Mean step difference | 95% bootstrap interval | Adaptive fewer / tie / more steps | Success difference |
|---|---:|---:|---:|---:|
| Pick and Place | -16.7 | [-53.1, +11.3] | 14 / 2 / 4 | 0/20 discordant outcomes |
| Push | -96.8 | [-133.0, -60.9] | 17 / 3 / 0 | 0/20 discordant outcomes |
| Switch | -2.3 | [-4.5, -0.4] | 8 / 7 / 5 | 0/20 discordant outcomes |

### What the data supports

- The clearest adaptive-control benefit is on Push: all 20 shifted pairs succeeded in both variants, while adaptive V5 reduced mean completion by about 97 steps; the exploratory paired interval is below zero. This supports an efficiency benefit for the tested severe simulated shifts, not a success-rate improvement.
- Pick and Switch success rates were unchanged by adaptation. Pick showed mixed step changes and its interval includes zero. Switch showed only about two fewer steps on average, a small practical effect.
- V5 detected all 20 injected shifts per task in the ablation. Correct diagnosis was 20/20 for Pick and Push; for Switch it was 19/20 fixed and 18/20 adaptive. Adaptation did not improve diagnosis.
- One of five nominal Pick seeds produced a false alarm in both fixed and adaptive variants. Therefore the fresh-seed evidence does not support a zero-false-alarm generalization claim, despite the previously passing frozen 45/45 release check.
- In the three-seed phase pilot, V5 was not best on every metric: its task success matched V2 phase and V3b on Pick, and V2 phase used fewer steps than V5 on Push and Switch. V5 adds monitoring/diagnosis and shows a strong Push efficiency benefit over fixed V5, but universal phase superiority is not established.

## Limits and release status

These are MuJoCo simulation results with ideal simulated force/acceleration/torque observers. The phase comparison used 3 seeds per scenario; the fixed/adaptive ablation used 5 fresh seeds per scenario at severe intensity. Mild and moderate shifts were not completed in this run. The results do not prove real-robot performance or universal superiority.

The frozen release validator was rerun after these experiments and still reports 45/45. That check verifies its saved release evidence and hashes; it is distinct from the fresh-seed generalization results above. No release asset or controller source was changed.

## Evidence files

- Phase comparison report and episode data: `results/v5_paired_v4_v5_comparison_20261026/`
- Fixed/adaptive raw episodes: `results/v5_adaptation_ablation_20261026/all_episodes.csv`
- Fixed/adaptive per-condition summary: `results/v5_adaptation_ablation_20261026/paired_summary_by_task_shift.csv`
- Task aggregates: `results/v5_adaptation_ablation_20261026/summary_by_task.csv`
- Reproduction command: `.\.venv\Scripts\python.exe -u -B .\run_v5_adaptation_ablation.py`
