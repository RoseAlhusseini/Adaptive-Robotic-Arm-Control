"""Nominal button force model using ideal simulated tactile/acceleration sensors.

This added sensor branch is separate from the existing SINDy/Neural ODE branch.
No live mass, inertia, damping, friction parameter or scenario label is used.
The callback consumes each physics substep without changing simulation state.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import numpy as np
import mujoco

VERSION = "switch_force_balance_v1"
CONFIRM_SUBSTEPS = 5
FEATURE_COLUMNS = [
    "switch_sensor_valid_fraction", "switch_force_residual_n",
    "switch_force_abs_residual_n", "switch_force_ratio",
    "switch_button_speed_m_s", "switch_button_accel_m_s2",
    "switch_contact_force_n", "switch_model_pred_force_n",
]


def model_fingerprint(cal):
    return hashlib.sha256(json.dumps(cal, sort_keys=True).encode()).hexdigest()


def design(samples):
    # A local linear force-balance library. Coefficients are learned, not read
    # from the simulator. The constant includes gravity and spring preload.
    return np.asarray([[r["acceleration"], r["velocity"], r["position"], 1.0]
                       for r in samples], dtype=np.float64)


def calibrate_switch_observer(records):
    episodes = sorted({int(r["episode"]) for r in records})
    if len(records) < 100 or len(episodes) < 8:
        raise ValueError("Switch sensor calibration needs >=100 valid contact substeps "
                         "from >=8 episodes. Run --mode calibrate --episodes 30.")
    # Whole episodes held out; adjacent physics samples never cross the split.
    split = max(5, int(0.7 * len(episodes)))
    train_ids = set(episodes[:split])
    train = [r for r in records if r["episode"] in train_ids]
    valid = [r for r in records if r["episode"] not in train_ids]
    if len(train) < 60 or len(valid) < 30:
        raise ValueError("Insufficient held-out switch contact data; use more calibration episodes.")
    x, y = design(train), np.asarray([r["force"] for r in train])
    scale = np.std(x, axis=0)
    scale[-1] = 1.0
    if np.any(scale[:3] < 1e-8):
        raise ValueError("Nominal contact data did not excite button acceleration, velocity and position.")
    scaled = x / scale
    if np.linalg.matrix_rank(scaled) < 4 or np.linalg.cond(scaled) > 1e6:
        raise ValueError("Button force model is not identifiable from this calibration data.")
    coef = np.linalg.lstsq(scaled, y, rcond=None)[0] / scale
    error = np.abs(np.asarray([r["force"] for r in valid]) - design(valid) @ coef)
    if not np.all(np.isfinite(coef)) or not np.all(np.isfinite(error)):
        raise ValueError("Invalid switch force model fit.")
    if coef[0] <= 0.0 or coef[2] <= 0.0:
        raise ValueError("Nominal button fit has nonphysical inertia/stiffness; inspect sensor calibration data.")
    # Conservative bound on ALL held-out nominal errors, with force resolution
    # floor. Never lower an existing monitor threshold to force detection.
    threshold = max(0.03, 1.5 * float(np.max(error)) + 0.01)
    return {"version": VERSION, "enabled": True, "coefficients": coef.tolist(),
            "force_threshold_n": threshold, "confirm_substeps": CONFIRM_SUBSTEPS,
            "samples": len(records), "episodes": len(episodes),
            "train_episodes": sorted(train_ids), "validation_episodes": episodes[split:],
            "validation_mae_n": float(np.mean(error)),
            "validation_max_error_n": float(np.max(error)),
            "validation_false_positives": int(np.sum(error > threshold)),
            "sensor_assumption": "ideal tactile contact force and joint acceleration per physics substep",
            "feature_library": ["acceleration", "velocity", "position", "constant"],
            "interval_control_steps": 1}


class SwitchDynamicsObserver:
    def __init__(self, calibration=None, collect=False):
        self.cal = dict(calibration or {})
        self.collect = bool(collect)
        self.enabled = bool(self.cal.get("enabled") and self.cal.get("version") == VERSION)
        self.records = []
        self.status_counts = Counter()
        self.reset()

    def reset(self, episode=0):
        self.episode = int(episode)
        self.count = 0
        self.confirmed = False
        self.frame = []
        self.frame_total = 0
        self.frame_status = "not_sampled"

    def attach(self, env):
        if env.task == "switch":
            env.base.switch_sensor_callback = self.capture

    def capture(self, base, position, velocity):
        """Called immediately after mj_step, with q/qv from before that step.

        Contact forces, contact frames and qacc come from the same last solver
        evaluation; pre-integration q/qv avoids mixing next state coordinates.
        """
        self.frame_total += 1
        model, data = base.model, base.data
        def invalid(reason):
            self.count = 0
            self.frame_status = reason
            self.status_counts[reason] += 1
        try:
            gid = int(base.button_geom_id)
            bid = int(model.geom_bodyid[gid])
            dof, qad = int(base.button_dof_adr), int(base.button_qpos_adr)
            jid = int(model.body_jntadr[bid])
            if (int(model.body_jntnum[bid]) != 1
                or int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_SLIDE)
                or int(model.jnt_dofadr[jid]) != dof
                or int(model.jnt_qposadr[jid]) != qad):
                return invalid("unsupported_button_layout")
            # Near joint stops, constraint force is not measured by tactile
            # sensing. Use interior motion only, excluding static friction.
            lo, hi = np.asarray(model.jnt_range[jid], dtype=float)
            if not (lo + 0.001 < position < hi - 0.0005):
                return invalid("near_joint_limit")
            if abs(velocity) < 0.001:
                return invalid("stationary_button")
            if abs(float(data.qfrc_applied[dof])) > 1e-8 or np.linalg.norm(data.xfrc_applied[bid]) > 1e-8:
                return invalid("unmeasured_external_force")
            if abs(float(data.qfrc_actuator[dof])) > 1e-8:
                return invalid("actuated_button")
            force_world = np.zeros(3)
            robot_contact = False
            for i in range(int(data.ncon)):
                contact = data.contact[i]
                g1, g2 = int(contact.geom1), int(contact.geom2)
                if g1 < 0 or g2 < 0 or int(contact.efc_address) < 0:
                    continue
                b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
                if b1 == bid and b2 != bid:
                    sign, other = -1.0, b2
                elif b2 == bid and b1 != bid:
                    sign, other = 1.0, b1
                else:
                    continue
                wrench = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, wrench)
                if np.linalg.norm(wrench[:3]) < 1e-7:
                    continue
                if other not in base.robot_body_ids:
                    return invalid("non_robot_support")
                robot_contact = True
                force_world += sign * np.asarray(contact.frame).reshape(3, 3).T @ wrench[:3]
            if not robot_contact:
                return invalid("no_force_bearing_contact")
            axis = np.asarray(data.xmat[bid]).reshape(3, 3) @ np.asarray(model.jnt_axis[jid])
            sample = {"episode": self.episode, "time": float(data.time),
                      "position": float(position), "velocity": float(velocity),
                      "acceleration": float(data.qacc[dof]),
                      "force": float(np.dot(force_world, axis))}
            if not all(np.isfinite(v) for v in sample.values()):
                return invalid("nonfinite_sensor")
            if self.collect:
                self.records.append(sample)
            predicted = float(design([sample])[0] @ np.asarray(self.cal["coefficients"])) if self.enabled else 0.0
            residual = sample["force"] - predicted if self.enabled else 0.0
            threshold = float(self.cal.get("force_threshold_n", 1.0))
            bad = self.enabled and abs(residual) > threshold
            self.count = self.count + 1 if bad else 0
            if self.count >= int(self.cal.get("confirm_substeps", CONFIRM_SUBSTEPS)):
                self.confirmed = True
            self.frame.append({**sample, "predicted": predicted, "residual": residual,
                               "ratio": abs(residual) / threshold})
            self.frame_status = "valid"
            self.status_counts["valid"] += 1
        except (AttributeError, ValueError, IndexError, TypeError, RuntimeError) as exc:
            invalid("sensor_adapter_error:" + type(exc).__name__)

    def finish_frame(self):
        rows = self.frame
        result = dict.fromkeys(FEATURE_COLUMNS, 0.0)
        result.update({"switch_sensor_valid": bool(rows),
                       "switch_sensor_status": self.frame_status,
                       "switch_observer_enabled": self.enabled,
                       "switch_force_threshold_n": self.cal.get("force_threshold_n", 0.0),
                       "switch_shift_confirm_count": int(self.count),
                       "switch_shift_confirmed": bool(self.confirmed),
                       "switch_observer_version": VERSION})
        result["switch_sensor_valid_fraction"] = len(rows) / max(1, self.frame_total)
        if rows:
            # Signed mean plus absolute peak preserve changes of direction.
            result.update({"switch_force_residual_n": float(np.mean([r["residual"] for r in rows])),
                           "switch_force_abs_residual_n": max(abs(r["residual"]) for r in rows),
                           "switch_force_ratio": max(r["ratio"] for r in rows),
                           "switch_button_speed_m_s": float(np.mean([r["velocity"] for r in rows])),
                           "switch_button_accel_m_s2": float(np.mean([r["acceleration"] for r in rows])),
                           "switch_contact_force_n": float(np.mean([r["force"] for r in rows])),
                           "switch_model_pred_force_n": float(np.mean([r["predicted"] for r in rows]))})
        self.frame = []
        self.frame_total = 0
        self.frame_status = "not_sampled"
        return result
