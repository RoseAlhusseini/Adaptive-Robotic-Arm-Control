"""Trajectory collection helpers for model identification and evaluation."""

from __future__ import annotations

import os
import time

import mujoco
import numpy as np
import pandas as pd

import pid_pickplace as pid
from pickplace_env import ARM_ACT_SLICE, GRIP_ACT_IDX, PickPlaceEnv
from task_envs import TASKS, make_task_env


OBS_COLUMNS = [f"obs_{i}" for i in range(29)]
ACT_COLUMNS_CARTESIAN = [f"act_{i}" for i in range(4)]
NEXT_OBS_COLUMNS = [f"next_obs_{i}" for i in range(29)]


def _make_controller():
    return pid.CartesianPIDController(**pid.PID_GAINS)


def _advance_phase(phase: str, phase_steps: int, tip, target_pos, grip_q: float) -> bool:
    xy_err = float(np.linalg.norm(tip[:2] - target_pos[:2]))
    z_err = float(abs(tip[2] - target_pos[2]))
    pos_err = float(np.linalg.norm(tip - target_pos))

    if phase == "APPROACH":
        return pos_err < pid.POS_TOL
    if phase == "PRE_GRASP":
        return xy_err < 0.008 and z_err < 0.005
    if phase == "DESCEND":
        return z_err < pid.DESCEND_Z_TOL and xy_err < 0.012
    if phase == "GRASP":
        return grip_q > pid.GRIPPER_CLOSED_Q and phase_steps > pid.GRASP_HOLD_STEPS
    if phase == "LIFT":
        return z_err < 0.02
    if phase == "TRANSPORT":
        return xy_err < pid.POS_TOL
    if phase == "RELEASE":
        return grip_q < pid.GRIPPER_OPEN_Q and phase_steps > pid.RELEASE_HOLD_STEPS
    return False


def _task_waypoint(task: str, phase: str, obj: np.ndarray, target: np.ndarray):
    if task == "push":
        delta = target[:2] - obj[:2]
        norm = max(float(np.linalg.norm(delta)), 1e-6)
        direction = delta / norm
        behind = obj[:2] - 0.045 * direction
        through = target[:2] + 0.020 * direction
        if phase == "APPROACH":
            return np.array([behind[0], behind[1], 0.10]), 255.0
        if phase == "DESCEND":
            return np.array([behind[0], behind[1], 0.020]), 255.0
        return np.array([through[0], through[1], 0.020]), 255.0
    if task == "switch":
        if phase == "APPROACH":
            return np.array([target[0], target[1], target[2] + 0.08]), 0.0
        if phase == "DESCEND":
            return np.array([target[0], target[1], target[2] - 0.020]), 0.0
        return np.array([target[0], target[1], target[2] - 0.060]), 0.0
    return pid.waypoint(phase, obj[:2], target[:2])


def _task_phases(task: str):
    if task == "pick_and_place":
        return pid.PHASES
    if task == "push":
        return ["APPROACH", "DESCEND", "PUSH", "DONE"]
    return ["APPROACH", "DESCEND", "PRESS", "DONE"]


def _should_advance_task(task: str, phase: str, phase_steps: int, tip, target_pos, env) -> bool:
    pos_err = float(np.linalg.norm(tip - target_pos))
    xy_err = float(np.linalg.norm(tip[:2] - target_pos[:2]))
    z_err = float(abs(tip[2] - target_pos[2]))
    if task == "pick_and_place":
        grip_q = float(env.data.qpos[env.right_driver_qpos_adr])
        return _advance_phase(phase, phase_steps, tip, target_pos, grip_q)
    if phase == "APPROACH":
        return pos_err < 0.025
    if phase == "DESCEND":
        if task == "switch":
            press = -float(env.data.qpos[env.button_qpos_adr])
            return press > 0.006 or phase_steps > 80
        return xy_err < 0.020 and z_err < 0.015
    if phase == "GRASP":
        return phase_steps > 25
    if phase == "PRESS":
        return False
    if phase == "PUSH":
        return False
    if phase == "HOLD":
        return phase_steps > 120
    return False


def collect_task_reference(
    task: str,
    episodes: int,
    max_steps: int,
    seed_offset: int = 0,
    action_mode: str = "cartesian",
) -> pd.DataFrame:
    """Collect a deterministic IK waypoint reference trajectory for any task."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    pid.RENDER_MODE = "none"
    env = make_task_env(task, render_mode=None, max_steps=max_steps, action_mode=action_mode)
    env.reset(seed=seed_offset)
    target_R = pid.compute_home_R(env)
    controller = _make_controller()
    rows = []

    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed_offset + ep)
            controller.reset()
            if task == "pick_and_place":
                initial_obj = env._cube_pos().copy()
                initial_target = env._box_pos().copy()
            else:
                initial_obj = env._object_pos().copy()
                initial_target = env._target_pos().copy()
            phase_idx = 0
            phase_steps = 0
            done = False
            phases = _task_phases(task)

            for step in range(max_steps):
                phase = phases[phase_idx]
                target_pos, grip_ctrl = _task_waypoint(
                    task, phase, initial_obj, initial_target
                )
                dq, err6 = controller.compute(
                    env.model,
                    env.data,
                    env.pinch_site_id,
                    env.arm_dof_adr,
                    target_pos,
                    target_R,
                )

                if action_mode == "cartesian":
                    tip = env.data.site_xpos[env.pinch_site_id].copy()
                    delta_xyz = np.clip(
                        target_pos - tip,
                        env.action_space.low[:3],
                        env.action_space.high[:3],
                    )
                    delta_grip = np.clip(
                        grip_ctrl - env.data.ctrl[GRIP_ACT_IDX],
                        env.action_space.low[3],
                        env.action_space.high[3],
                    )
                    action = np.array([*delta_xyz, delta_grip], dtype=np.float32)
                else:
                    new_ctrl_arm = env.data.qpos[env.arm_qpos_adr] + dq
                    delta_arm = new_ctrl_arm - env.data.ctrl[ARM_ACT_SLICE]
                    delta_grip = grip_ctrl - env.data.ctrl[GRIP_ACT_IDX]
                    action = np.zeros(7, dtype=np.float32)
                    action[:6] = np.clip(
                        delta_arm, env.action_space.low[:6], env.action_space.high[:6]
                    )
                    action[6] = float(
                        np.clip(delta_grip, env.action_space.low[6], env.action_space.high[6])
                    )

                t0 = time.perf_counter()
                next_obs, reward, terminated, truncated, info = env.step(action)
                inference_ms = (time.perf_counter() - t0) * 1000.0

                tip = env.data.site_xpos[env.pinch_site_id].copy()
                obj = env._cube_pos() if task == "pick_and_place" else env._object_pos()
                row = {
                    "task": task,
                    "episode": ep,
                    "step": step,
                    "phase": phase,
                    "reward": float(reward),
                    "terminated": int(terminated),
                    "truncated": int(truncated),
                    "success": int(info.get("is_success", False)),
                    "target_x": float(target_pos[0]),
                    "target_y": float(target_pos[1]),
                    "target_z": float(target_pos[2]),
                    "tip_x": float(tip[0]),
                    "tip_y": float(tip[1]),
                    "tip_z": float(tip[2]),
                    "object_x": float(obj[0]),
                    "object_y": float(obj[1]),
                    "object_z": float(obj[2]),
                    "cube_x": float(obj[0]),
                    "cube_y": float(obj[1]),
                    "cube_z": float(obj[2]),
                    "pos_err": float(np.linalg.norm(err6[:3])),
                    "rot_err": float(np.linalg.norm(err6[3:])),
                    "inference_ms": inference_ms,
                }
                row.update({f"obs_{i}": float(v) for i, v in enumerate(obs)})
                row.update({f"act_{i}": float(v) for i, v in enumerate(action)})
                row.update({f"next_obs_{i}": float(v) for i, v in enumerate(next_obs)})
                rows.append(row)

                obs = next_obs
                done = bool(terminated or truncated)
                phase_steps += 1
                if _should_advance_task(task, phase, phase_steps, tip, target_pos, env):
                    phase_idx = min(phase_idx + 1, len(phases) - 1)
                    phase_steps = 0
                    controller.on_phase_change()
                if done:
                    break
    finally:
        env.close()

    return pd.DataFrame(rows)


def collect_pid_reference(
    episodes: int,
    max_steps: int,
    seed_offset: int = 0,
    action_mode: str = "cartesian",
) -> pd.DataFrame:
    """Backward-compatible pick-and-place reference collector."""
    return collect_task_reference("pick_and_place", episodes, max_steps, seed_offset, action_mode)


def collect_random_transitions(
    episodes: int,
    max_steps: int,
    seed_offset: int = 0,
    action_mode: str = "cartesian",
    task: str = "pick_and_place",
) -> pd.DataFrame:
    """Collect black-box simulation transitions from random actions."""
    rng = np.random.default_rng(seed_offset)
    env = make_task_env(task, render_mode=None, max_steps=max_steps, action_mode=action_mode)
    rows = []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed_offset + ep)
            for step in range(max_steps):
                action = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
                t0 = time.perf_counter()
                next_obs, reward, terminated, truncated, info = env.step(action)
                inference_ms = (time.perf_counter() - t0) * 1000.0
                row = {
                    "task": task,
                    "episode": ep,
                    "step": step,
                    "phase": "RANDOM",
                    "reward": float(reward),
                    "terminated": int(terminated),
                    "truncated": int(truncated),
                    "success": int(info.get("is_success", False)),
                    "inference_ms": inference_ms,
                }
                row.update({f"obs_{i}": float(v) for i, v in enumerate(obs)})
                row.update({f"act_{i}": float(v) for i, v in enumerate(action)})
                row.update({f"next_obs_{i}": float(v) for i, v in enumerate(next_obs)})
                rows.append(row)
                obs = next_obs
                if terminated or truncated:
                    break
    finally:
        env.close()
    return pd.DataFrame(rows)


def save_dataset(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def load_arrays(df: pd.DataFrame):
    obs_cols = [c for c in df.columns if c.startswith("obs_")]
    act_cols = [c for c in df.columns if c.startswith("act_")]
    next_cols = [f"next_{c}" for c in obs_cols]
    x = df[obs_cols].to_numpy(dtype=np.float64)
    u = df[act_cols].to_numpy(dtype=np.float64)
    y = df[next_cols].to_numpy(dtype=np.float64)
    return x, u, y


def forward_kinematics_tip(q: np.ndarray) -> np.ndarray:
    """Compute TCP xyz from the first six joint angles for IK accuracy checks."""
    model = mujoco.MjModel.from_xml_path("pick_and_place.xml")
    data = mujoco.MjData(model)
    arm_names = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    ]
    qadr = np.array([model.joint(name).qposadr[0] for name in arm_names])
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")
    data.qpos[qadr] = q[:6]
    mujoco.mj_forward(model, data)
    return data.site_xpos[site_id].copy()
