# Phase 5 source, dependencies and asset status

The production-approved canonical source and matching pick_gate_frozen.py are now staged with verified hashes. The previously missing helper is resolved by the approved production bundle pin, not by substituting an older release. This establishes source identity only.

## Recorded production dependency profiles

The reviewed r8 dependency reference records NumPy 2.4.6, pandas 3.0.3, SciPy 1.17.1, scikit-learn 1.8.0, MuJoCo 3.8.1, Gymnasium 1.2.3, Stable-Baselines3 2.8.0, PySINDy 2.1.0 and imageio 2.37.3. PyTorch is 2.12.0 on the recorded laptop profile and 2.12.0+cpu on the c-4 profile. These are saved profile values, not installed versions or a newly tested lock. Confirm the finalized Python/OS profile and supporting imageio-ffmpeg, matplotlib, joblib and threadpoolctl versions before reproduction. requirements.txt remains broad historical minimums.

The inspected Python 3.11/3.12 installations lack the scientific packages. Nothing was installed or upgraded. Static preflight remains separate from runtime certification.

## Withheld runtime bundle

For each task pick_and_place, push, switch, a matching reproduction project needs:

| Asset | Expected project-relative path |
|---|---|
| SINDy | results/sindy_pickplace/<task>/sindy_delta_model.pkl |
| Neural ODE | results/neural_ode_pickplace/<task>/neural_ode.pt |
| Dynamics calibration | runs/hybrid_residual_v5_dynamics_shift/<task>/dynamics_monitor_calibration.json |
| Shift diagnoser | runs/hybrid_residual_v5_dynamics_shift/<task>/shift_diagnoser.pkl |
| V3b ensemble | runs/hybrid_residual_v3b_counterfactual/<task>/counterfactual_arbitrator.pt |
| V4 calibration | runs/hybrid_residual_v4_event_triggered/<task>/trigger_calibration.json |

Five-method production additionally needs the cell-specific selected error partner/normalizer, matching phase expert pair, V3b/V4 install identities, full approved loader/adapters and configuration/seed records. The generic paths above do not make one model valid across every cell. The local 99-file source bundle and per-cell assets are locator leads, not a license to redistribute binaries or deserialize models. No model/calibration bundle was copied into staging without those clearances. Do not use the older v5_dynamics_release.json/ff3ea456 manifest to certify cdb05518 source.

See the [Phase 5 reproducibility boundaries](../Phase%205%20-%20Dynamics%20monitoring%20and%20diagnosis/REPRODUCIBILITY.md).

Scene XMLs and meshes are now deliberately omitted because their redistribution rights remain unverified. No substitute robot model is supplied. Source/module discovery alone cannot satisfy the missing-scene/runtime requirement.
