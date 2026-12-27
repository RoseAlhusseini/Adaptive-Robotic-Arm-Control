"""
V5 Pick & Place grasp supervisor — environment-native grasp search.

This version follows PickPlaceEnv's own grasp geometry:
- PickPlaceEnv's close window is based on pinch-site XY/Z relative to cube.
- Bilateral grasp success is still determined only by MuJoCo contacts on
  left_pad1/2 and right_pad1/2.
- Contact-pad midpoint is used for XY centering only; its Z coordinate is NOT
  forced onto the cube center because that was the reason the previous version
  stayed in GRASP forever with the gripper open.

No teleport, no equality weld, no object attachment, no success override.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np


@dataclass
class GraspConfig:
    close_delta: float = 20.0
    open_delta: float = -20.0

    # Matches the environment's reach/grasp scale, but tighter than the full
    # reward window so closure starts only near the cube.
    xy_tol_m: float = 0.012
    z_tol_m: float = 0.010
    rot_tol_rad: float = 0.20
    align_confirm_steps: int = 2

    cart_gain: float = 0.75
    rot_gain: float = 0.35
    max_cart_step_m: float = 0.004
    max_rot_step_rad: float = 0.08
    max_joint_delta: float = 0.020
    closing_joint_delta: float = 0.004
    ik_damping: float = 0.05

    # Keep fingers moderately open while aligning. PickPlaceEnv gripper control
    # is an absolute actuator state reached via delta commands.
    alignment_grip_target: float = 90.0
    grip_target_step: float = 20.0

    saturated_ctrl_threshold: float = 250.0
    saturated_no_contact_steps: int = 6
    reopen_target: float = 70.0
    reopen_hold_steps: int = 5

    # Search nearby vertical pinch offsets if a centered close misses contact.
    # The environment itself uses a +/-35 mm grasp discovery window.
    z_search_offsets_m: tuple[float, ...] = (
        0.000,
        0.004,
        -0.004,
        0.008,
        -0.008,
    )

    # Side-grasp geometry: keep the hand slightly ABOVE cube center so the fingers
    # close around the cube instead of scraping the table.
    # not the much higher native pad height seen in the failed runs.
    side_grasp_z_bias_m: float = 0.010
    descend_xy_gate_m: float = 0.015
    touch_close_xy_m: float = 0.018
    touch_close_z_m: float = 0.020

    # Early physical close trigger: when the end-effector reaches roughly the
    # visual distance shown in the viewer, begin closing immediately instead of
    # continuing to descend toward the table.  Contact is still required for a
    # valid grasp.
    proximity_close_xy_m: float = 0.055
    proximity_close_z_m: float = 0.055


def _rotvec_from_matrix(R: np.ndarray) -> np.ndarray:
    cos_t = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(cos_t))
    if theta < 1e-8:
        return np.zeros(3, dtype=np.float64)
    s = float(np.sin(theta))
    if abs(s) < 1e-8:
        return np.zeros(3, dtype=np.float64)
    axis = np.array(
        [
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ],
        dtype=np.float64,
    ) / (2.0 * s)
    return axis * theta


class V5PickPlaceGrasp:
    def __init__(self, config: GraspConfig | None = None):
        self.config = config or GraspConfig()
        self.reset()

    def reset(self) -> None:
        self.state = "idle"
        self.aligned_count = 0
        self.close_started = False
        self.saturated_no_contact = 0
        self.reopen_hold = 0
        self.search_index = 0
        self.local_retry_count = 0
        # Capture the native V2 GRASP geometry on the first GRASP step.
        # We then center the real pads in XY while preserving this native
        # pad-midpoint height relative to the cube.  This avoids forcing the
        # pad midpoint itself onto cube-center Z, which is not generally the
        # correct geometry for these finger geoms.
        self.native_pad_z_offset = None

        self.last_xy = float("nan")
        self.last_z = float("nan")
        self.last_rot_err = float("nan")
        self.last_pad_mid_xy = float("nan")
        self.last_left = False
        self.last_right = False
        self.last_bilateral = False
        self.last_ctrl = float("nan")
        self.last_cube = np.full(3, np.nan, dtype=np.float64)
        self.last_tip = np.full(3, np.nan, dtype=np.float64)
        self.last_left_pad = np.full(3, np.nan, dtype=np.float64)
        self.last_right_pad = np.full(3, np.nan, dtype=np.float64)
        self.last_pad_mid = np.full(3, np.nan, dtype=np.float64)
        self.last_pad_cube_err = np.full(3, np.nan, dtype=np.float64)

    @staticmethod
    def _contact_state(base: Any) -> tuple[bool, bool, bool]:
        try:
            grasping, _pushing, left, right = base._contact_state()
            return bool(grasping), bool(left), bool(right)
        except Exception:
            return False, False, False

    @staticmethod
    def _gripper_ctrl(base: Any) -> float:
        try:
            return float(base.data.ctrl[6])
        except Exception:
            return float("nan")

    @staticmethod
    def _cube(base: Any) -> np.ndarray:
        return np.asarray(base._cube_pos(), dtype=np.float64).copy()

    @staticmethod
    def _contact_pad_geometry(
        base: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        left_ids = [int(x) for x in base.left_pad_ids]
        right_ids = [int(x) for x in base.right_pad_ids]
        left = np.mean(
            np.asarray(base.data.geom_xpos[left_ids], dtype=np.float64), axis=0
        )
        right = np.mean(
            np.asarray(base.data.geom_xpos[right_ids], dtype=np.float64), axis=0
        )
        return left, right, 0.5 * (left + right)

    def _grip_delta_to_target(
        self,
        ctrl: float,
        target: float,
        low: float,
        high: float,
    ) -> float:
        if not np.isfinite(ctrl):
            return 0.0
        delta = float(target - ctrl)
        delta = float(np.clip(
            delta,
            -self.config.grip_target_step,
            self.config.grip_target_step,
        ))
        return float(np.clip(delta, low, high))

    def _servo(
        self,
        base: Any,
        z_offset: float,
        joint_limit: float | None = None,
    ) -> tuple[np.ndarray, bool]:
        cube = self._cube(base)
        tip = np.asarray(
            base.data.site_xpos[base.pinch_site_id], dtype=np.float64
        ).copy()
        left_pad, right_pad, pad_mid = self._contact_pad_geometry(base)

        # Safe side-grasp target.  The failed runs showed the pad midpoint about
        # 4-5 cm ABOVE the cube while the gripper was already closing.  That is
        # why the hand looked like it touched/pushed the cube but L/R contacts
        # stayed false.  Center the REAL pad midpoint around cube side-height.
        #
        # Important safety gate: do not descend while XY is still off-center;
        # this prevents the wrist/fingers from sweeping the cube along the floor.
        if self.native_pad_z_offset is None:
            self.native_pad_z_offset = float(pad_mid[2] - cube[2])

        target_pad = cube.copy()
        target_pad[2] += float(self.config.side_grasp_z_bias_m) + float(z_offset)
        pad_err = target_pad - pad_mid
        xy_err = pad_err[:2]
        z_err = float(pad_err[2])
        xy_norm = float(np.linalg.norm(xy_err))
        if xy_norm > self.config.descend_xy_gate_m and z_err < 0.0:
            z_err = 0.0

        # Preserve the nominal V2 wrist orientation during local grasp search.
        # Do not rotate toward _home_tool_R here; that previously put the two
        # finger pads at very different heights.
        rot_vec = np.zeros(3, dtype=np.float64)
        rot_err = 0.0

        pos_err = np.array([xy_err[0], xy_err[1], z_err], dtype=np.float64)
        pos_corr = self.config.cart_gain * pos_err
        pn = float(np.linalg.norm(pos_corr))
        if pn > self.config.max_cart_step_m:
            pos_corr *= self.config.max_cart_step_m / max(pn, 1e-9)

        rot_corr = self.config.rot_gain * rot_vec
        rn = float(np.linalg.norm(rot_corr))
        if rn > self.config.max_rot_step_rad:
            rot_corr *= self.config.max_rot_step_rad / max(rn, 1e-9)

        jacp = np.zeros((3, base.model.nv), dtype=np.float64)
        jacr = np.zeros((3, base.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(
            base.model, base.data, jacp, jacr, base.pinch_site_id
        )
        J = np.vstack([
            jacp[:, base.arm_dof_adr],
            jacr[:, base.arm_dof_adr],
        ])
        err6 = np.concatenate([pos_corr, rot_corr])
        JJt = J @ J.T + (self.config.ik_damping ** 2) * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, err6)

        lim = self.config.max_joint_delta if joint_limit is None else joint_limit
        dq = np.clip(dq, -lim, lim).astype(np.float32)

        self.last_pad_mid_xy = float(np.linalg.norm(xy_err))
        self.last_xy = self.last_pad_mid_xy
        self.last_z = float(pad_mid[2] - cube[2])
        self.last_rot_err = rot_err
        self.last_cube = cube.copy()
        self.last_tip = tip.copy()
        self.last_left_pad = left_pad.copy()
        self.last_right_pad = right_pad.copy()
        self.last_pad_mid = pad_mid.copy()
        self.last_pad_cube_err = (pad_mid - cube).copy()

        aligned = bool(
            self.last_pad_mid_xy <= self.config.xy_tol_m
            and abs(z_err) <= self.config.z_tol_m
            and rot_err <= self.config.rot_tol_rad
        )
        return dq, aligned

    def apply(
        self,
        phase: str,
        commanded: np.ndarray,
        base: Any,
        action_low: np.ndarray,
        action_high: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        out = np.asarray(commanded, dtype=np.float32).copy()
        phase = str(phase)

        bilateral, left_touch, right_touch = self._contact_state(base)
        ctrl = self._gripper_ctrl(base)

        if phase == "GRASP":
            z_offset = self.config.z_search_offsets_m[self.search_index]
            dq, aligned = self._servo(base, z_offset)

            # A visual "touch" is not enough: success requires the actual
            # left/right pad contacts.  But once either pad touches, or the real
            # pad midpoint is already centered at side-height, close immediately
            # and stop descending so the arm cannot shovel the cube across the table.
            near_side_grasp = bool(
                np.isfinite(self.last_pad_mid_xy)
                and self.last_pad_mid_xy <= self.config.touch_close_xy_m
                and np.isfinite(self.last_z)
                and abs((self.last_z) - (self.config.side_grasp_z_bias_m + z_offset))
                    <= self.config.touch_close_z_m
            )
            # Also close as soon as the gripper reaches the requested nearby
            # distance from the cube.  This prevents the controller from
            # continuing downward and sweeping the cube along the floor.
            proximity_close = bool(
                np.all(np.isfinite(self.last_tip))
                and np.all(np.isfinite(self.last_cube))
                and np.linalg.norm(self.last_tip[:2] - self.last_cube[:2])
                    <= self.config.proximity_close_xy_m
                and abs(float(self.last_tip[2] - self.last_cube[2]))
                    <= self.config.proximity_close_z_m
            )
            touch_trigger = bool(
                left_touch or right_touch or near_side_grasp or proximity_close
            )

            if bilateral:
                # Real physical grasp obtained. Keep pressure; let V5 advance.
                out[:6] = np.clip(
                    out[:6],
                    np.asarray(action_low[:6], dtype=np.float32),
                    np.asarray(action_high[:6], dtype=np.float32),
                )
                out[6] = float(np.clip(
                    self.config.close_delta,
                    float(action_low[6]),
                    float(action_high[6]),
                ))
                self.close_started = True
                self.state = "acquired"
                self.saturated_no_contact = 0

            elif touch_trigger:
                # Immediate close on first real finger contact / valid side-height.
                # Freeze arm motion while closing to prevent downward dragging.
                out[:6] = 0.0
                out[6] = float(np.clip(
                    self.config.close_delta,
                    float(action_low[6]),
                    float(action_high[6]),
                ))
                self.close_started = True
                self.state = "closing_touch"

                if (
                    np.isfinite(ctrl)
                    and ctrl >= self.config.saturated_ctrl_threshold
                    and not left_touch
                    and not right_touch
                ):
                    self.saturated_no_contact += 1
                else:
                    self.saturated_no_contact = 0

                if self.saturated_no_contact >= self.config.saturated_no_contact_steps:
                    self.search_index = (self.search_index + 1) % len(self.config.z_search_offsets_m)
                    self.reopen_hold = self.config.reopen_hold_steps
                    self.saturated_no_contact = 0
                    self.close_started = False
                    self.aligned_count = 0
                    self.local_retry_count += 1
                    self.state = "search_next_z"

            elif self.reopen_hold > 0:
                # Physically reopen before trying the next z-search slice.
                out[:6] = np.clip(
                    dq,
                    np.asarray(action_low[:6], dtype=np.float32),
                    np.asarray(action_high[:6], dtype=np.float32),
                )
                out[6] = self._grip_delta_to_target(
                    ctrl,
                    self.config.reopen_target,
                    float(action_low[6]),
                    float(action_high[6]),
                )
                self.reopen_hold -= 1
                self.close_started = False
                self.aligned_count = 0
                self.state = "reopen_realign"

            elif not self.close_started:
                # Align with fingers partially open instead of fully open.
                out[:6] = np.clip(
                    dq,
                    np.asarray(action_low[:6], dtype=np.float32),
                    np.asarray(action_high[:6], dtype=np.float32),
                )
                out[6] = self._grip_delta_to_target(
                    ctrl,
                    self.config.alignment_grip_target,
                    float(action_low[6]),
                    float(action_high[6]),
                )

                if aligned:
                    self.aligned_count += 1
                else:
                    self.aligned_count = 0

                if self.aligned_count >= self.config.align_confirm_steps:
                    self.close_started = True
                    self.state = "closing"
                    out[6] = float(np.clip(
                        self.config.close_delta,
                        float(action_low[6]),
                        float(action_high[6]),
                    ))
                else:
                    self.state = "aligning"

            else:
                # Once closing starts, freeze arm motion.  Continuing to servo
                # downward while fingers close was dragging the cube on the floor.
                out[:6] = 0.0
                out[6] = float(np.clip(
                    self.config.close_delta,
                    float(action_low[6]),
                    float(action_high[6]),
                ))
                self.state = "closing"

                if (
                    np.isfinite(ctrl)
                    and ctrl >= self.config.saturated_ctrl_threshold
                    and not left_touch
                    and not right_touch
                ):
                    self.saturated_no_contact += 1
                else:
                    self.saturated_no_contact = 0

                if (
                    self.saturated_no_contact
                    >= self.config.saturated_no_contact_steps
                ):
                    # Search another physically plausible pinch height.
                    self.search_index = (
                        self.search_index + 1
                    ) % len(self.config.z_search_offsets_m)
                    self.reopen_hold = self.config.reopen_hold_steps
                    self.saturated_no_contact = 0
                    self.close_started = False
                    self.aligned_count = 0
                    self.local_retry_count += 1
                    self.state = "search_next_z"

        elif phase in ("LIFT", "TRANSPORT"):
            # Preserve arm motion from the V5 controller; only maintain grip.
            out[6] = float(np.clip(
                self.config.close_delta,
                float(action_low[6]),
                float(action_high[6]),
            ))
            self.state = "holding" if bilateral else "holding_wait_contact"

        elif phase == "RELEASE":
            out[6] = float(np.clip(
                self.config.open_delta,
                float(action_low[6]),
                float(action_high[6]),
            ))
            self.state = "releasing"
            self.close_started = False
            self.aligned_count = 0

        else:
            self.state = "idle"
            if phase in ("APPROACH", "PRE_GRASP", "DESCEND", "DONE"):
                self.close_started = False
                self.aligned_count = 0
                self.saturated_no_contact = 0
                self.reopen_hold = 0
                self.search_index = 0
                self.native_pad_z_offset = None

        self.last_left = bool(left_touch)
        self.last_right = bool(right_touch)
        self.last_bilateral = bool(bilateral)
        self.last_ctrl = float(ctrl)

        info = {
            "grasp_supervisor_state": self.state,
            "grasp_supervisor_xy_m": float(self.last_xy),
            "grasp_supervisor_z_m": float(self.last_z),
            "grasp_supervisor_aligned_count": int(self.aligned_count),
            "grasp_supervisor_close_started": bool(self.close_started),
            "grasp_supervisor_left_touch": bool(left_touch),
            "grasp_supervisor_right_touch": bool(right_touch),
            "grasp_supervisor_bilateral": bool(bilateral),
            "grasp_supervisor_ctrl": float(ctrl),
            "grasp_supervisor_rot_err_rad": float(self.last_rot_err),
            "grasp_supervisor_pad_mid_xy_m": float(self.last_pad_mid_xy),
            "grasp_supervisor_search_index": int(self.search_index),
            "grasp_supervisor_search_z_offset_m": float(
                self.config.z_search_offsets_m[self.search_index]
            ),
            "grasp_supervisor_reopen_hold": int(self.reopen_hold),
            "grasp_supervisor_retry_count": int(self.local_retry_count),
            "grasp_supervisor_proximity_close": bool(
                phase == "GRASP"
                and np.all(np.isfinite(self.last_tip))
                and np.all(np.isfinite(self.last_cube))
                and np.linalg.norm(self.last_tip[:2] - self.last_cube[:2])
                    <= self.config.proximity_close_xy_m
                and abs(float(self.last_tip[2] - self.last_cube[2]))
                    <= self.config.proximity_close_z_m
            ),
            "grasp_supervisor_native_pad_z_offset_m": float(self.native_pad_z_offset) if self.native_pad_z_offset is not None else float("nan"),
            "grasp_supervisor_target_pad_z_m": float(self.last_cube[2] + self.config.side_grasp_z_bias_m + self.config.z_search_offsets_m[self.search_index]) if np.isfinite(self.last_cube[2]) else float("nan"),
            "grasp_supervisor_pad_cube_err_x": float(self.last_pad_cube_err[0]),
            "grasp_supervisor_pad_cube_err_y": float(self.last_pad_cube_err[1]),
            "grasp_supervisor_pad_cube_err_z": float(self.last_pad_cube_err[2]),
            "grasp_supervisor_pad_cube_err_m": float(
                np.linalg.norm(self.last_pad_cube_err)
            ),
            "cube_x": float(self.last_cube[0]),
            "cube_y": float(self.last_cube[1]),
            "cube_z": float(self.last_cube[2]),
            "pinch_x": float(self.last_tip[0]),
            "pinch_y": float(self.last_tip[1]),
            "pinch_z": float(self.last_tip[2]),
            "left_pad_x": float(self.last_left_pad[0]),
            "left_pad_y": float(self.last_left_pad[1]),
            "left_pad_z": float(self.last_left_pad[2]),
            "right_pad_x": float(self.last_right_pad[0]),
            "right_pad_y": float(self.last_right_pad[1]),
            "right_pad_z": float(self.last_right_pad[2]),
            "pad_mid_x": float(self.last_pad_mid[0]),
            "pad_mid_y": float(self.last_pad_mid[1]),
            "pad_mid_z": float(self.last_pad_mid[2]),
            "gripper_ctrl_value": float(ctrl),
            "grasp_left_contact": bool(left_touch),
            "grasp_right_contact": bool(right_touch),
            "grasp_contact_like": bool(bilateral),
            "grasp_close_started": bool(self.close_started),
        }
        return out, info
