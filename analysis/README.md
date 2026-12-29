# Reproducible recomputation of published results (Phases 1–5, FU-1, studies)

These scripts recompute the published Phase 1–5, FU-1, Pure RL and Fixed Residual RL results from the saved episode records. They only read their inputs. No model is trained, loaded for control or re-simulated. The raw episode archives are not part of this repository; each script takes the archive location as an argument.

| Script | Reproduces | Output |
|---|---|---|
| `scripts/stage2_run1_recompute.py` | Certified Phase 1–4 final evaluation, run 1: success by task and algorithm, P4−P3 contrasts per training seed | `results/stage2_run1_recomputed/` |
| `scripts/p1to4_studies_recompute.py` | Every saved Phase 2–4 benchmark summary and both five-method study summaries, from their episode files | `results/p1to4_recomputed/` |
| `scripts/p5_recompute.py` | Original Phase 5 production: success, the paired V5-vs-V4 exact McNemar test with Holm correction (as in the approved analysis), detection, false alarms, diagnosis accuracy, macro-F1, confusion matrices | `results/p5_recomputed/` |
| `scripts/fu1_recompute.py` | FU-1 follow-up, **descriptive only**: paired counts and proportions, with no p-values, as in the approved FU-1 analysis. Never pooled with the original production. | `results/p5_recomputed/fu1_recomputed.json` |

`results/Verified_Analysis_Phases1to5_public.xlsx` collects the same tables. Original Phase 5 production and FU-1 stay in separate sheets.
