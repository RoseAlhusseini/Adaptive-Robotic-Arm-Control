# Phase 5: Dynamics Monitoring, Diagnosis and Recovery

## Purpose and mechanism

This phase adds task-specific dynamics observers, shift diagnosis and scoped recovery/adaptation to the event-triggered controller. Production evaluates PPO, SAC, A2C, DDPG and TD3 through the shared controller chain on Push, Pick and Place and Switch. Severe simulated faults and ideal sensors limit the conclusions to the tested setting. Detection or correct diagnosis alone is not proof of useful recovery.

The approved production uses canonical Option C bundle 4533b08d..., the reviewed production r8 wrappers and the signed Stage 3 protocol. The preserved raw V5 source hash is cdb05518...; the matching pick_gate_frozen helper is now included. Source identity is established against production pins, not inferred from a candidate filename. This does not establish a successful runtime check in the publication environment.

## Distinct result sets

| Result set | Coverage and protocol | Interpretation |
|---|---|---|
| [Original production](results/original/README.md) | 40 COMPLETE / 45 planned cells; 8,000 four-controller benchmark rows; five stopped cells retained in coverage. | P5-main (Pick and Switch, disturbance 0.008) and P5-push (0.0, exploratory post-selection configuration) remain separate. |
| [FU-1 follow-up](results/fu1/README.md) | Five selected stopped cells; 1,000 four-controller rows, changed calibration/diagnosis budgets and different hosts. PPO excluded. | Descriptive only; neither pooled with nor treated as comparable to original production. The two follow-up blocks remain separate. |
| Historical October V5 | Existing dated result folders are preserved as historical evidence. | Different source/protocol; not the finalized production. Historical ablation integrity concerns remain quarantined. |

STAGE 1 R2 CERTIFIED (academic route A1; LQ-3 campaign not performed). Method is confounded with host. Original confirmatory interpretation is within method only; no five-method ranking is supported. The registered primary McNemar/Holm outputs do not have a newly added significance threshold or pass/fail verdict. Descriptive episode-level Wilson intervals ignore cell clustering and may be too narrow.

## Verified findings and figures

Pinned reports v6 and v10, saved result JSONs, all 45 completed-cell episode CSVs and seven selected figures were checked without running experimental tools. Original production has 29 completed Pick/Switch cells and 11 completed Push cells. A2C Push has only one completed cell and is not tested by the registered minimum-cell contrast. In FU-1, SAC Pick V5 achieved 36/40 versus V4 34/40 shifted successes; the two A2C Push cells together give V5 74/80 versus V4 80/80. Completing preparation did not ensure improved performance.

See [figure identities and captions](FIGURE_INDEX.csv), [original confusion matrices](results/original/confusion_matrices.csv) and [FU-1 confusion matrices](results/fu1/confusion_matrices.csv). Archived RESTRICTED watermarks refer to the earlier owner hold, superseded for owner-controlled materials by [this authorization](PUBLICATION_AUTHORIZATION.md). Figure bytes and scientific disclosures are unchanged.

## Setup and reproduction

See [reproducibility](REPRODUCIBILITY.md) and [dependencies](../docs/PHASE5_DEPENDENCIES.md). Safe preflight from the staged repository root: `python run_phase.py --phase 5 --check`. It statically checks source/package availability and executes no controller or simulator. The approved source/helper identities are present, but the publication environment still lacks scientific packages and a complete approved redistributable production asset/configuration bundle. Model files are not substituted from another release.

The reviewed r8 per-cell runner and its sibling modules are preserved under code/production_r8/. They require matching external pinned adapters, bundle loader, complete task/cell assets and configuration/approval records. Their original headers may predate production acceptance; code bytes are retained. They are not advertised as a standalone runnable package. No fitting, training, calibration, deserialization or simulation is part of publication preparation.

## Recovery and media limits

The frozen V2 recovery path is enabled only for Pick and Place. D-REC R-a records recoveries in evaluation episodes only, not calibration or diagnosis collection. No recovery success rate or all-mode recovery surveillance is inferred from that tripwire.

No admitted original-production/FU-1 simulation recording exists. Independent-study clips are not relabeled as final production footage. No model redistribution or third-party mesh rights are assumed from owner authorization alone.

[Home](../README.md) Â· [Previous: Phase 4](../Phase%204%20-%20Event%20triggered%20arbitration/README.md)

Scene XMLs, meshes, binary models and videos with unresolved redistribution rights are omitted. No full runtime verification is claimed.
