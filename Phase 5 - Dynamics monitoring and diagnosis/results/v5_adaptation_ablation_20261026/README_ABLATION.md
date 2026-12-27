# V5 fixed versus adaptive: paired ablation

Fresh severe-shift scenarios: 3 tasks × 5 shift types × 5 seeds × 2 controllers = 150 episodes.
Each fixed/adaptive pair uses the same task, seed, physical shift, severity, and injection step.
Both variants retain the same monitor and diagnosis code; fixed disables only controller adaptation.
See `paired_summary_by_task_shift.csv` and `all_episodes.csv` for the complete measurements.

## Interpretation rule

A V5 adaptation benefit is supported only where matched adaptive episodes improve native task success or prespecified safety outcomes without increasing false alarms. Detection or diagnosis alone supports monitoring, not useful control adaptation.
Five seeds per cell remain exploratory and do not establish statistical significance.
