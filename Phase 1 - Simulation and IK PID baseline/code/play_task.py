"""Run a live IK/PID reference controller for any task.

Unlike view_scene.py, this script sends actions to the environment, so the
robot moves.

Examples:
    python play_task.py --task push
    python play_task.py --task pick_and_place
    python play_task.py --task switch
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import pid_pickplace as pid
from pickplace_env import ARM_ACT_SLICE, GRIP_ACT_IDX
from task_envs import TASKS, make_task_env
from trajectory_data import (
    _should_advance_task,
    _task_phases,
    _task_waypoint,
)


def make_action(env, controller, phase, target_pos, grip_ctrl, target_R, action_mode):
    dq, _ = controller.compute(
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
        return np.array([*delta_xyz, delta_grip], dtype=np.float32)

    new_ctrl_arm = env.data.qpos[env.arm_qpos_adr] + dq
    delta_arm = new_ctrl_arm - env.data.ctrl[ARM_ACT_SLICE]
    delta_grip = grip_ctrl - env.data.ctrl[GRIP_ACT_IDX]
    action = np.zeros(7, dtype=np.float32)
    action[:6] = np.clip(delta_arm, env.action_space.low[:6], env.action_space.high[:6])
    action[6] = float(np.clip(delta_grip, env.action_space.low[6], env.action_space.high[6]))
    return action


def run_episode(task: str, seed: int, max_steps: int, action_mode: str, delay: float):
    env = make_task_env(
        task,
        render_mode="human",
        max_steps=max_steps,
        action_mode=action_mode,
        curriculum_level=2,
    )
    controller = pid.CartesianPIDController(**pid.PID_GAINS)

    try:
        env.reset(seed=seed)
        target_R = pid.compute_home_R(env)
        obs, _ = env.reset(seed=seed)
        controller.reset()

        if task == "pick_and_place":
            initial_obj = env._cube_pos().copy()
            initial_target = env._box_pos().copy()
        else:
            initial_obj = env._object_pos().copy()
            initial_target = env._target_pos().copy()

        phases = _task_phases(task)
        phase_idx = 0
        phase_steps = 0

        for step in range(max_steps):
            phase = phases[phase_idx]
            target_pos, grip_ctrl = _task_waypoint(task, phase, initial_obj, initial_target)
            action = make_action(
                env, controller, phase, target_pos, grip_ctrl, target_R, action_mode
            )
            obs, reward, terminated, truncated, info = env.step(action)

            tip = env.data.site_xpos[env.pinch_site_id].copy()
            phase_steps += 1
            if _should_advance_task(task, phase, phase_steps, tip, target_pos, env):
                old_phase = phase
                phase_idx = min(phase_idx + 1, len(phases) - 1)
                phase_steps = 0
                controller.on_phase_change()
                print(f"step {step}: {old_phase} -> {phases[phase_idx]}")

            if terminated or truncated:
                print(
                    f"done: success={info.get('is_success', False)} "
                    f"reward={reward:.3f} steps={step + 1}"
                )
                time.sleep(1.0)
                break

            time.sleep(delay)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, default="push")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--action-mode", choices=["joint", "cartesian"], default="joint")
    parser.add_argument("--delay", type=float, default=0.02)
    args = parser.parse_args()

    run_episode(args.task, args.seed, args.max_steps, args.action_mode, args.delay)


if __name__ == "__main__":
    main()
