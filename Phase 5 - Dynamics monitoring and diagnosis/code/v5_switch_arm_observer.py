"""Nominal servo output model for the simulated command attenuation fault.

An added ideal torque sensor (actuator_force) is compared with torque predicted
from the requested setpoint and measured pre-integration joint q/qv. Does not
read executed actions, effectiveness, gains, or injected labels/parameters.
"""
import numpy as np
from v5_switch_confirmation import SwitchDynamicsObserver

VERSION = "switch_arm_torque_v1"
ARM_FEATURES = ["arm_sensor_valid_fraction", "arm_torque_residual_rms_nm",
                "arm_torque_error_ratio", "arm_bad_joint_fraction",
                "arm_evidence_seen", "button_evidence_seen"] + [
    f"arm_joint_{j}_torque_residual_nm" for j in range(6)]


def calibrate_arm_observer(records, limits):
    ids = sorted({int(r["episode"]) for r in records})
    if len(ids) < 8 or len(records) < 100:
        raise ValueError("Arm sensor calibration requires >=8 nominal episodes and >=100 substeps.")
    split = max(5, int(.7 * len(ids)))
    train_ids = set(ids[:split])
    coefficients, thresholds, counts, errors = [], [], [], []
    for j in range(6):
        usable = [r for r in records if not r[f"j{j}_saturated"]]
        train = [r for r in usable if r["episode"] in train_ids]
        valid = [r for r in usable if r["episode"] not in train_ids]
        if len(train) < 100 or len(valid) < 30:
            raise ValueError(f"Joint {j}: insufficient unsaturated nominal torque samples.")
        def xy(rows):
            return (np.asarray([[r[f"j{j}_error"], r[f"j{j}_velocity"], 1.] for r in rows]),
                    np.asarray([r[f"j{j}_torque"] for r in rows]))
        x, y = xy(train)
        scale = np.std(x, axis=0); scale[-1] = 1.
        if np.any(scale[:2] < 1e-9) or np.linalg.matrix_rank(x / scale) < 3 or np.linalg.cond(x / scale) > 1e6:
            raise ValueError(f"Joint {j}: insufficient excitation to fit the nominal servo model.")
        coef = np.linalg.lstsq(x / scale, y, rcond=None)[0] / scale
        vx, vy = xy(valid)
        error = np.abs(vy - vx @ coef)
        if not np.all(np.isfinite(coef)) or not np.all(np.isfinite(error)) or coef[0] <= 0:
            raise ValueError(f"Joint {j}: invalid nominal torque fit.")
        coefficients.append(coef.tolist())
        thresholds.append(max(.10, 1.5 * float(np.max(error)) + .02))
        counts.append({"train": len(train), "validation": len(valid)})
        errors.append(float(np.max(error)))
    return {"version": VERSION, "enabled": True, "coefficients": coefficients,
            "torque_thresholds_nm": thresholds, "force_limits_nm": limits,
            "confirm_control_steps": 3, "minimum_valid_substeps": 3,
            "minimum_bad_fraction": .8,
            "train_episodes": sorted(train_ids), "validation_episodes": ids[split:],
            "samples": len(records), "sample_counts": counts,
            "validation_max_errors_nm": errors,
            "feature_library": ["requested_position_minus_measured_position", "joint_velocity", "constant"],
            "command_reference": "owned_requested_setpoint_history_v1",
            "sensor_assumption": "ideal actuator output torque plus joint encoders"}


class SwitchSensorSuite:
    def __init__(self, button_cal=None, arm_cal=None, collect=False, arm_enabled=True, button_enabled=True):
        self.button = SwitchDynamicsObserver(button_cal, collect=collect)
        self.cal = dict(arm_cal or {})
        self.enabled = bool(arm_enabled and self.cal.get("enabled") and self.cal.get("version") == VERSION)
        self.collect = bool(collect)
        self.button_enabled = bool(button_enabled)
        self.records = []
        self.limits = None
        self.reset()

    def reset(self, episode=0):
        self.button.reset(episode)
        self.episode = int(episode)
        self.count = 0
        self.confirmed = False
        self.arm_frame = []
        self.total = 0
        self.status = "not_sampled"

    def attach(self, env):
        if env.task == "switch":
            env.base.switch_sensor_callback = self
        elif env.task == "pick_and_place":
            env.base.arm_sensor_callback = self

    def __call__(self, base, position, velocity):
        if self.button_enabled:
            self.button.capture(base, position, velocity)

    @property
    def status_counts(self):
        return self.button.status_counts

    def before_physics(self, base):
        if base.action_mode != "joint":
            raise ValueError("Arm sensor requires joint action mode.")
        if self.limits is None:
            model = base.model
            self.limits = []
            for j in range(6):
                jid = int(model.actuator_trnid[j, 0])
                if (int(model.actuator_trntype[j]) != 0 or jid < 0
                    or int(model.jnt_qposadr[jid]) != int(base.arm_qpos_adr[j])
                    or not np.allclose(model.actuator_gear[j], [1, 0, 0, 0, 0, 0])):
                    raise ValueError("Arm sensor supports direct unit-gear joint servos only.")
                self.limits.append(model.actuator_forcerange[j].astype(float).tolist()
                                   if model.actuator_forcelimited[j] else None)
        requested = getattr(base, "requested_arm_ctrl", None)
        if requested is None:
            raise RuntimeError("Missing pre-fault arm command telemetry; install the matching V5 file.")
        return (np.asarray(base.data.qpos[base.arm_qpos_adr]).copy(),
                np.asarray(base.data.qvel[base.arm_dof_adr]).copy(),
                np.asarray(requested, dtype=float).copy())

    def after_physics(self, base, state):
        self.total += 1
        q, v, requested = state
        torque = np.asarray(base.data.actuator_force[:6], dtype=float).copy()
        if not all(np.all(np.isfinite(x)) for x in (q, v, requested, torque)):
            self.status = "nonfinite_sensor"
            return
        x = np.column_stack((requested - q, v, np.ones(6)))
        limits = self.cal.get("force_limits_nm", self.limits)
        valid = np.ones(6, dtype=bool)
        for j, limit in enumerate(limits):
            if limit is not None:
                valid[j] = limit[0] + .5 < torque[j] < limit[1] - .5
        if self.collect:
            row = {"episode": self.episode, "time": float(base.data.time)}
            for j in range(6):
                row.update({f"j{j}_error": float(x[j, 0]), f"j{j}_velocity": float(v[j]),
                            f"j{j}_torque": float(torque[j]), f"j{j}_saturated": not bool(valid[j])})
            self.records.append(row)
        predicted = np.sum(x * np.asarray(self.cal["coefficients"]), axis=1) if self.enabled else torque.copy()
        for j, limit in enumerate(limits):
            if limit is not None:predicted[j] = np.clip(predicted[j], *limit)
        residual = torque - predicted
        ratio = np.abs(residual) / np.asarray(self.cal.get("torque_thresholds_nm", [1.] * 6))
        ratio[~valid] = 0.
        # Two channels above bound or one channel strongly above bound.
        bad = bool(np.sum(ratio > 1.) >= 2 or np.max(ratio) >= 2.)
        self.arm_frame.append((residual, ratio, valid, bad))
        self.status = "valid" if valid.any() else "saturated"

    def finish_frame(self):
        result = self.button.finish_frame()
        result.update(dict.fromkeys(ARM_FEATURES, 0.))
        usable = [r for r in self.arm_frame if r[2].any()]
        bad_count = sum(r[3] for r in usable)
        minimum = int(self.cal.get("minimum_valid_substeps", 3))
        # Require repeated evidence within a frame and across control frames.
        bad_fraction = bad_count / max(1, len(usable))
        frame_bad = bool(self.enabled and len(usable) >= minimum and bad_count >= minimum
                         and bad_fraction >= float(self.cal.get("minimum_bad_fraction", .8)))
        self.count = self.count + 1 if frame_bad else 0
        if self.count >= int(self.cal.get("confirm_control_steps", 3)):
            self.confirmed = True
        if usable:
            residual = np.mean([r[0] for r in usable], axis=0)
            ratio = np.max([r[1] for r in usable], axis=0)
            result.update({"arm_sensor_valid_fraction": len(usable) / max(1, self.total),
                           "arm_torque_residual_rms_nm": float(np.sqrt(np.mean(residual ** 2))),
                           "arm_torque_error_ratio": float(np.max(ratio)),
                           "arm_bad_joint_fraction": float(np.mean(ratio > 1.))})
            for j in range(6):result[f"arm_joint_{j}_torque_residual_nm"] = float(residual[j])
        result.update({"arm_observer_enabled": self.enabled,
                       "arm_sensor_status": self.status, "arm_shift_confirmed": self.confirmed,
                       "arm_bad_substep_fraction": bad_fraction,
                       "arm_shift_confirm_count": self.count, "arm_frame_bad": frame_bad,
                       "arm_confirmation_policy": "three_control_frames_with_repeated_torque_evidence_v1"})
        result["arm_evidence_seen"] = float(self.confirmed)
        result["button_evidence_seen"] = float(result.get("switch_shift_confirmed", False))
        self.arm_frame = []; self.total = 0; self.status = "not_sampled"
        return result
