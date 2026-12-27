# Fixed-destination Residual RL

PPO, SAC, A2C, DDPG and TD3 are compared on Pick and Place, Push and Switch. This is a separate five-method study; it does not establish a completed five-method progression through historical Phases 1-5. Pure RL acts directly; Residual RL adds bounded corrections to shared IK/PID.

See the [archived report](results/RESIDUAL_COMPARISON_REPORT_EN.md), [episode-derived summary](results/summary_by_task_algorithm.csv), [winner assessment](results/winner_assessment.json), and [verification limits](../../docs/VERIFICATION.md). Each learned task/method uses three training seeds, 300,000 interactions per seed and 100 final evaluation seeds per selected policy. Validation and final evaluation are separate. Returns are task-specific. Existing plots in images/ are previously repository-tracked figures; unrelated restricted figures are excluded. The owner has authorized these original study figures.

Current runner code includes local output-path and checkpoint-asset fixes. It is not byte-identical to the originally scored implementation; frozen provenance describes the original run. No training or final evaluation was rerun for this publication candidate.

Binary checkpoints, scene assets and recordings are withheld. The protocol JSON is an explicitly annotated publication view: scientific settings are unchanged, but its bytes/hash differ from the original experimental provenance. Do not relabel a new run as a byte-identical reproduction of the archived experiment.
