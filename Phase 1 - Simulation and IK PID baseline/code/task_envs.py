"""Task-aware Gymnasium environments for the ER-4iA-style MuJoCo scenes."""

from __future__ import annotations

import os
from typing import Optional

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from pickplace_env import (
    ARM_ACT_SLICE,
    ARM_DELTA_LIMIT,
    CART_IK_DAMPING,
    CART_IK_POS_GAIN,
    CART_IK_ROT_GAIN,
    GRIP_ACT_IDX,
    GRIP_CTRL_MAX,
    GRIP_CTRL_MIN,
    GRIP_DELTA_LIMIT,
    PickPlaceEnv,
    TCP_DELTA_LIMIT,
    mat_to_rotvec,
)


TASKS = ("push", "pick_and_place", "switch")

XML_BY_TASK = {
    "push": "push.xml",
    "pick_and_place": "pick_and_place.xml",
    "switch": "switch.xml",
}


class ArmTaskEnv(gym.Env):
    """Generic robot task env for push and switch scenes.

    Observation is fixed at 29 values to match PickPlaceEnv:
        arm q/qv (12), gripper q/qv (2), tip xyz (3),
        object xyz (3), target xyz (3), object-tip (3), target-object (3).
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        task: str,
        render_mode: Optional[str] = None,
        max_steps: int = 400,
        action_mode: str = "cartesian",
        curriculum_level: int = 2,
    ):
        super().__init__()
        if task not in ("push", "switch"):
            raise ValueError("ArmTaskEnv supports push and switch")
        if action_mode not in ("joint", "cartesian"):
            raise ValueError("action_mode must be 'joint' or 'cartesian'")

        self.task = task
        self.render_mode = render_mode
        self.max_steps = int(max_steps)
        self.action_mode = action_mode
        self.curriculum_level = int(curriculum_level)
        self._step_count = 0
        self._viewer = None

        xml_path = os.path.join(os.path.dirname(__file__), XML_BY_TASK[task])
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.pinch_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "pinch"
        )
        arm_joint_names = [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ]
        self.arm_qpos_adr = np.array([self.model.joint(n).qposadr[0] for n in arm_joint_names])
        self.arm_dof_adr = np.array([self.model.joint(n).dofadr[0] for n in arm_joint_names])
        self.right_driver_qpos_adr = self.model.joint("right_driver_joint").qposadr[0]
        self.right_driver_dof_adr = self.model.joint("right_driver_joint").dofadr[0]

        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        self._home_tool_R = self._compute_home_tool_R()

        if task == "push":
            self.cube_qpos_adr = self.model.joint("cube_free").qposadr[0]
            self.cube_dof_adr = self.model.joint("cube_free").dofadr[0]
            self.cube_bid = self._body_id("cube")
            self.cube_geom_id = self._geom_id("cube_geom")
        else:
            self.button_qpos_adr = self.model.joint("button_slide").qposadr[0]
            self.button_dof_adr = self.model.joint("button_slide").dofadr[0]
            self.button_bid = self._body_id("button_cap")
            self.button_geom_id = self._geom_id("button_cap_geom")
            robot_root = self._body_id("ur5e_base")
            if robot_root < 0 or self.button_geom_id < 0:
                raise RuntimeError("Missing switch robot/button geometry")
            self.robot_body_ids = set()
            for bid in range(1, self.model.nbody):
                ancestor = bid
                while ancestor > 0 and ancestor != robot_root:
                    ancestor = int(self.model.body_parentid[ancestor])
                if ancestor == robot_root:
                    self.robot_body_ids.add(bid)

        if task == "push":
            self.target_bid = self._body_id("target_pad")
        else:
            self.target_bid = self._body_id("switch_base")
        self.target_mocap_id = int(self.model.body_mocapid[self.target_bid])

        self.left_pad_ids = {self._geom_id("left_pad1"), self._geom_id("left_pad2")}
        self.right_pad_ids = {self._geom_id("right_pad1"), self._geom_id("right_pad2")}

        if self.action_mode == "joint":
            lows = [-ARM_DELTA_LIMIT] * 6 + [-GRIP_DELTA_LIMIT]
            highs = [ARM_DELTA_LIMIT] * 6 + [GRIP_DELTA_LIMIT]
        else:
            lows = [-TCP_DELTA_LIMIT] * 3 + [-GRIP_DELTA_LIMIT]
            highs = [TCP_DELTA_LIMIT] * 3 + [GRIP_DELTA_LIMIT]
        self.action_space = spaces.Box(np.array(lows, dtype=np.float32), np.array(highs, dtype=np.float32))
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(29,), dtype=np.float32)

    def _body_id(self, name: str) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)

    def _geom_id(self, name: str) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)

    def _compute_home_tool_R(self) -> np.ndarray:
        tmp = mujoco.MjData(self.model)
        tmp.qpos[self.arm_qpos_adr] = np.array([0.0, -1.6, 1.6, -1.6, -1.57, 0.0])
        mujoco.mj_forward(self.model, tmp)
        return tmp.site_xmat[self.pinch_site_id].reshape(3, 3).copy()

    def _object_pos(self) -> np.ndarray:
        if self.task == "push":
            return self.data.xpos[self.cube_bid].copy()
        return self.data.xpos[self.button_bid].copy()

    def _target_pos(self) -> np.ndarray:
        if self.task == "switch":
            base = self.data.mocap_pos[self.target_mocap_id].copy()
            return base + np.array([0.0, 0.0, 0.055])
        return self.data.mocap_pos[self.target_mocap_id].copy()

    def _get_obs(self) -> np.ndarray:
        arm_q = self.data.qpos[self.arm_qpos_adr].copy()
        arm_qv = self.data.qvel[self.arm_dof_adr].copy()
        grip_q = np.array([self.data.qpos[self.right_driver_qpos_adr]])
        grip_qv = np.array([self.data.qvel[self.right_driver_dof_adr]])
        tip = self.data.site_xpos[self.pinch_site_id].copy()
        obj = self._object_pos()
        target = self._target_pos()
        return np.concatenate([
            arm_q,
            arm_qv,
            grip_q,
            grip_qv,
            tip,
            obj,
            target,
            obj - tip,
            target - obj,
        ]).astype(np.float32)

    def _sample_xy(self, low, high) -> np.ndarray:
        center = 0.5 * (low + high)
        span = 1.0 if self.curriculum_level >= 2 else 0.45
        half = 0.5 * (high - low) * span
        return self.np_random.uniform(center - half, center + half)

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        ready = np.array([0.0, -1.6, 1.6, -1.6, -1.57, 0.0])
        ready += self.np_random.uniform(-0.04, 0.04, size=6)
        self.data.qpos[self.arm_qpos_adr] = ready
        self.data.ctrl[ARM_ACT_SLICE] = np.clip(
            ready, self.ctrl_low[ARM_ACT_SLICE], self.ctrl_high[ARM_ACT_SLICE]
        )
        self.data.ctrl[GRIP_ACT_IDX] = 0.0

        if self.task == "push":
            cube_xy = self._sample_xy(np.array([0.44, -0.04]), np.array([0.48, -0.02]))
            self.data.qpos[self.cube_qpos_adr:self.cube_qpos_adr + 7] = np.array(
                [cube_xy[0], cube_xy[1], 0.020, 1.0, 0.0, 0.0, 0.0]
            )
            self.data.qvel[self.cube_dof_adr:self.cube_dof_adr + 6] = 0.0
            self._push_start_xy = cube_xy.copy()
            offset = np.array([self.np_random.uniform(0.035, 0.050), 0.0])
            target_xy = np.clip(cube_xy + offset, [0.38, -0.24], [0.60, 0.24])
            self.data.mocap_pos[self.target_mocap_id] = np.array([target_xy[0], target_xy[1], 0.0])
        else:
            switch_xy = self._sample_xy(np.array([0.42, -0.08]), np.array([0.55, 0.12]))
            self.data.mocap_pos[self.target_mocap_id] = np.array([switch_xy[0], switch_xy[1], 0.0])
            self.data.qpos[self.button_qpos_adr] = 0.0
            self.data.qvel[self.button_dof_adr] = 0.0

        self.data.mocap_quat[self.target_mocap_id] = np.array([1.0, 0.0, 0.0, 0.0])
        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        if self.action_mode == "joint":
            self._apply_joint_action(action)
        else:
            self._apply_cartesian_action(action)
        for _ in range(10):
            sensor = getattr(self, "switch_sensor_callback", None) if self.task in ("switch", "push") else None
            sensor_state = None
            if sensor is not None:
                sensor_q = float(self.data.qpos[self.button_qpos_adr]) if self.task == "switch" else 0.
                sensor_v = float(self.data.qvel[self.button_dof_adr]) if self.task == "switch" else 0.
                if hasattr(sensor, "before_physics"):
                    sensor_state = sensor.before_physics(self)
            mujoco.mj_step(self.model, self.data)
            if sensor is not None:
                if self.task == "switch":
                    sensor(self, sensor_q, sensor_v)
                if sensor_state is not None:
                    sensor.after_physics(self, sensor_state)

        reward, info = self._reward()
        self._step_count += 1
        terminated = bool(info["is_success"])
        truncated = self._step_count >= self.max_steps
        obs = self._get_obs()
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    def _apply_joint_action(self, action: np.ndarray):
        self.data.ctrl[ARM_ACT_SLICE] = np.clip(
            self.data.ctrl[ARM_ACT_SLICE] + action[:6],
            self.ctrl_low[ARM_ACT_SLICE],
            self.ctrl_high[ARM_ACT_SLICE],
        )
        self.data.ctrl[GRIP_ACT_IDX] = float(np.clip(
            self.data.ctrl[GRIP_ACT_IDX] + action[6], GRIP_CTRL_MIN, GRIP_CTRL_MAX
        ))

    def _apply_cartesian_action(self, action: np.ndarray):
        cur_R = self.data.site_xmat[self.pinch_site_id].reshape(3, 3).copy()
        err_r = mat_to_rotvec(self._home_tool_R @ cur_R.T)
        err6 = np.concatenate([CART_IK_POS_GAIN * action[:3], CART_IK_ROT_GAIN * err_r])
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.pinch_site_id)
        J = np.vstack([jacp, jacr])[:, self.arm_dof_adr]
        JJt = J @ J.T + (CART_IK_DAMPING ** 2) * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, err6)
        self.data.ctrl[ARM_ACT_SLICE] = np.clip(
            self.data.ctrl[ARM_ACT_SLICE] + np.clip(dq, -ARM_DELTA_LIMIT, ARM_DELTA_LIMIT),
            self.ctrl_low[ARM_ACT_SLICE],
            self.ctrl_high[ARM_ACT_SLICE],
        )
        self.data.ctrl[GRIP_ACT_IDX] = float(np.clip(
            self.data.ctrl[GRIP_ACT_IDX] + action[3], GRIP_CTRL_MIN, GRIP_CTRL_MAX
        ))

    def _contact_grasp(self) -> bool:
        if self.task != "push":
            return False
        left = False
        right = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == self.cube_geom_id:
                other = c.geom2
            elif c.geom2 == self.cube_geom_id:
                other = c.geom1
            else:
                continue
            left = left or other in self.left_pad_ids
            right = right or other in self.right_pad_ids
        return bool(left and right)

    def _button_robot_contact(self) -> bool:
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if int(contact.geom1) == self.button_geom_id:
                other = int(contact.geom2)
            elif int(contact.geom2) == self.button_geom_id:
                other = int(contact.geom1)
            else:
                continue
            if other >= 0 and int(self.model.geom_bodyid[other]) in self.robot_body_ids:
                return True
        return False

    def _reward(self):
        tip = self.data.site_xpos[self.pinch_site_id].copy()
        obj = self._object_pos()
        target = self._target_pos()
        reach = float(np.linalg.norm(tip - obj))

        if self.task == "push":
            dist = float(np.linalg.norm(obj[:2] - target[:2]))
            start_xy = getattr(self, "_push_start_xy", obj[:2])
            goal_vec = target[:2] - start_xy
            goal_norm = max(float(np.linalg.norm(goal_vec)), 1e-6)
            progress = float(np.dot(obj[:2] - start_xy, goal_vec / goal_norm))
            success = bool(progress > 0.020)
            reward = -dist - 0.15 * reach + 3.0 * progress + (50.0 if success else 0.0)
            return reward, {
                "is_success": success,
                "task_dist": dist,
                "reach_dist": reach,
                "push_progress": progress,
            }

        press = -float(self.data.qpos[self.button_qpos_adr])
        tip = self.data.site_xpos[self.pinch_site_id].copy()
        near_button = float(np.linalg.norm(tip[:2] - target[:2])) < 0.035
        button_contact = self._button_robot_contact()
        success = bool(press > 0.008 and button_contact and near_button and tip[2] < target[2] + 0.020)
        reward = -reach + 8.0 * press + (50.0 if success else 0.0)
        return reward, {"is_success": success, "task_dist": 0.020 - press, "reach_dist": reach, "button_press_m": press, "button_contact": button_contact}

    def render(self):
        if self.render_mode == "human":
            import mujoco.viewer as mj_viewer

            if self._viewer is None:
                self._viewer = mj_viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
            return None
        if self.render_mode == "rgb_array":
            if not hasattr(self, "_renderer"):
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        return None

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if hasattr(self, "_renderer"):
            self._renderer.close()


def make_task_env(
    task: str,
    render_mode: Optional[str] = None,
    max_steps: int = 400,
    action_mode: str = "cartesian",
    curriculum_level: int = 2,
):
    if task == "pick_and_place":
        return PickPlaceEnv(
            render_mode=render_mode,
            max_steps=max_steps,
            curriculum_level=curriculum_level,
            action_mode=action_mode,
        )
    return ArmTaskEnv(
        task=task,
        render_mode=render_mode,
        max_steps=max_steps,
        action_mode=action_mode,
        curriculum_level=curriculum_level,
    )
