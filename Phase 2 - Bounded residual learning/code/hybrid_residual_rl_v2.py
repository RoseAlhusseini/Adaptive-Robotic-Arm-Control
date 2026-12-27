"""Hybrid Residual RL V2 for all robotic-arm tasks.

Main idea
---------
    executed_action = IK/PID_reference_action
                    + disturbance
                    + gate(state, phase) * RL_residual

Supported tasks:
    push
    pick_and_place
    switch

Supported residual gating:
    constant : fixed residual authority
    phase    : residual authority depends on task phase
    error    : residual authority increases with tracking/task error

Pick-and-place can additionally use automatic grasp recovery.

Examples
--------
Train one candidate:
    python hybrid_residual_rl_v2.py --task pick_and_place --gating phase --mode train --timesteps 300000

Train candidate variants manually:
    python hybrid_residual_rl_v2.py --task pick_and_place --gating constant --mode train --timesteps 300000
    python hybrid_residual_rl_v2.py --task pick_and_place --gating phase    --mode train --timesteps 300000
    python hybrid_residual_rl_v2.py --task pick_and_place --gating error    --mode train --timesteps 300000

Evaluate one candidate over several disturbance levels:
    python hybrid_residual_rl_v2.py --task pick_and_place --gating phase --mode eval --episodes 100

Compare all available trained gating variants:
    python hybrid_residual_rl_v2.py --task pick_and_place --mode benchmark --episodes 100

Record video:
    python hybrid_residual_rl_v2.py --task pick_and_place --gating phase --mode video --episodes 1
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import pid_pickplace as pid
from play_task import make_action
from task_envs import TASKS, make_task_env
from trajectory_data import _should_advance_task, _task_phases, _task_waypoint


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RESULTS_ROOT = Path("./results/hybrid_residual_v2")
RUNS_ROOT = Path("./runs/hybrid_residual_v2")

MAX_STEPS = 600
SEED = 0
N_ENVS = 4

ARM_RESIDUAL_LIMIT = 0.018
GRIP_RESIDUAL_LIMIT = 4.0
RESIDUAL_COST = 0.015

TRAIN_DISTURBANCE_STD = 0.006
DEFAULT_EVAL_DISTURBANCES = (0.0, 0.004, 0.008, 0.012)

RECOVERY_LOST_GRASP_STEPS = 6
RECOVERY_PENALTY = 1.0

GATING_MODES = ("constant", "phase", "error")

PHASE_GATES = {
    "pick_and_place": {
        "APPROACH": 0.20,
        "PRE_GRASP": 0.40,
        "DESCEND": 0.85,
        "GRASP": 1.00,
        "LIFT": 0.65,
        "TRANSPORT": 0.40,
        "RELEASE": 0.85,
        "DONE": 0.00,
    },
    "push": {
        "APPROACH": 0.30,
        "DESCEND": 0.80,
        "PUSH": 1.00,
        "DONE": 0.00,
    },
    "switch": {
        "APPROACH": 0.30,
        "DESCEND": 0.75,
        "PRESS": 1.00,
        "DONE": 0.00,
    },
}


def run_dir(task: str, gating: str, recovery: bool) -> Path:
    suffix = "recovery" if (task == "pick_and_place" and recovery) else "norecovery"
    return RUNS_ROOT / task / f"{gating}_{suffix}"


def result_dir(task: str, gating: str, recovery: bool) -> Path:
    suffix = "recovery" if (task == "pick_and_place" and recovery) else "norecovery"
    return RESULTS_ROOT / task / f"{gating}_{suffix}"


def model_candidates(task: str, gating: str, recovery: bool) -> tuple[Path, Path, Path]:
    root = run_dir(task, gating, recovery)
    return (
        root / "best" / "best_model.zip",
        root / "final_model.zip",
        root / "vecnormalize.pkl",
    )


# ---------------------------------------------------------------------------
# Hybrid environment
# ---------------------------------------------------------------------------
class HybridResidualTaskEnv(gym.Env):
    """Task-independent residual controller around the existing IK/PID reference.

    Observation:
        base 29-D observation
        + phase one-hot
        + grasp flag
        + normalized phase progress
        + current gate value

    Action:
        normalized residual action in [-1, 1]^7.

    The base controller remains responsible for the nominal motion. SAC learns
    only bounded corrections.
    """

    def __init__(
        self,
        task: str,
        gating: str = "phase",
        render_mode: str | None = None,
        max_steps: int = MAX_STEPS,
        disturbance_std: float = TRAIN_DISTURBANCE_STD,
        enable_residual: bool = True,
        enable_recovery: bool = True,
    ):
        super().__init__()
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
        if gating not in GATING_MODES:
            raise ValueError(f"unknown gating {gating!r}; expected one of {GATING_MODES}")

        self.task = task
        self.gating = gating
        self.max_steps = int(max_steps)
        self.disturbance_std = float(disturbance_std)
        self.enable_residual = bool(enable_residual)
        self.enable_recovery = bool(enable_recovery and task == "pick_and_place")

        self.base = make_task_env(
            task,
            render_mode=render_mode,
            max_steps=max_steps,
            action_mode="joint",
            curriculum_level=2,
        )

        # All task environments use 7-D joint mode.
        self.action_space = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)

        self.phases = list(_task_phases(task))
        self.phase_to_index = {p: i for i, p in enumerate(self.phases)}
        base_obs_dim = int(np.prod(self.base.observation_space.shape))
        obs_dim = base_obs_dim + len(self.phases) + 3
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self.controller = pid.CartesianPIDController(**pid.PID_GAINS)
        self.target_R = None
        self.phase_idx = 0
        self.phase_steps = 0
        self.lost_grasp_steps = 0
        self.initial_obj = None
        self.initial_target = None
        self._rng = np.random.default_rng(SEED)

        self._prev_grasp = False
        self._episode_steps = 0
        self._recoveries = 0
        self._drops = 0
        self._collisions = 0
        self._residual_norm_sum = 0.0
        self._gate_sum = 0.0

    @property
    def current_phase(self) -> str:
        return self.phases[self.phase_idx]

    def _task_object_target(self) -> tuple[np.ndarray, np.ndarray]:
        if self.task == "pick_and_place":
            return self.base._cube_pos().copy(), self.base._box_pos().copy()
        return self.base._object_pos().copy(), self.base._target_pos().copy()

    def _is_grasping(self, info: dict[str, Any] | None = None) -> bool:
        if self.task != "pick_and_place":
            return False
        if info is not None and "is_grasping" in info:
            return bool(info["is_grasping"])
        grasping, _pushing = self.base._grasp_state()
        return bool(grasping)

    def _tracking_error(self) -> float:
        phase = self.current_phase
        target_pos, _ = _task_waypoint(
            self.task, phase, self.initial_obj, self.initial_target
        )
        tip = self.base.data.site_xpos[self.base.pinch_site_id].copy()
        return float(np.linalg.norm(tip - target_pos))

    def _gate_value(self) -> float:
        if not self.enable_residual:
            return 0.0

        if self.gating == "constant":
            return 0.60

        if self.gating == "phase":
            return float(PHASE_GATES[self.task].get(self.current_phase, 0.50))

        # Error-adaptive gate:
        # small error -> PID dominates
        # large error -> SAC gets more authority, bounded to [0.15, 1.0]
        err = self._tracking_error()
        gate = 0.15 + 0.85 * np.clip(err / 0.06, 0.0, 1.0)
        return float(gate)

    def _features(self, obs: np.ndarray) -> np.ndarray:
        onehot = np.zeros(len(self.phases), dtype=np.float32)
        onehot[self.phase_idx] = 1.0
        grasp = float(self._is_grasping())
        phase_progress = min(self.phase_steps / max(1, pid.PHASE_TIMEOUT), 1.0)
        gate = self._gate_value()
        extra = np.array([grasp, phase_progress, gate], dtype=np.float32)
        return np.concatenate([obs.astype(np.float32), onehot, extra])

    def _reference_action(self) -> tuple[np.ndarray, np.ndarray]:
        phase = self.current_phase
        target_pos, grip_ctrl = _task_waypoint(
            self.task, phase, self.initial_obj, self.initial_target
        )
        action = make_action(
            self.base,
            self.controller,
            phase,
            target_pos,
            grip_ctrl,
            self.target_R,
            "joint",
        )
        return action.astype(np.float32), target_pos

    def _scaled_residual(self, action: np.ndarray) -> tuple[np.ndarray, float]:
        action = np.asarray(action, dtype=np.float32)
        gate = self._gate_value()

        residual = np.zeros(7, dtype=np.float32)
        residual[:6] = gate * ARM_RESIDUAL_LIMIT * action[:6]

        # Gripper residual is useful only for pick-and-place near contact/release.
        if (
            self.task == "pick_and_place"
            and self.current_phase in ("DESCEND", "GRASP", "RELEASE")
        ):
            residual[6] = gate * GRIP_RESIDUAL_LIMIT * action[6]

        return residual, gate

    def reset(self, *, seed: int | None = None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # First reset allows us to measure a consistent downward home orientation.
        self.base.reset(seed=seed)
        self.target_R = pid.compute_home_R(self.base)
        obs, info = self.base.reset(seed=seed)

        self.controller.reset()
        self.phase_idx = 0
        self.phase_steps = 0
        self.lost_grasp_steps = 0
        self.initial_obj, self.initial_target = self._task_object_target()

        self._prev_grasp = False
        self._episode_steps = 0
        self._recoveries = 0
        self._drops = 0
        self._collisions = 0
        self._residual_norm_sum = 0.0
        self._gate_sum = 0.0

        out_info = dict(info)
        out_info.update({"phase": self.current_phase, "gate": self._gate_value()})
        return self._features(obs), out_info

    def _update_phase_and_recovery(
        self, target_pos: np.ndarray, info: dict[str, Any]
    ) -> bool:
        phase = self.current_phase
        tip = self.base.data.site_xpos[self.base.pinch_site_id].copy()
        self.phase_steps += 1

        grasping = self._is_grasping(info)
        recovered = False

        if self.task == "pick_and_place":
            if self._prev_grasp and not grasping and not bool(info.get("in_box", False)):
                self._drops += 1

            if phase in ("LIFT", "TRANSPORT") and not grasping:
                self.lost_grasp_steps += 1
            else:
                self.lost_grasp_steps = 0

            grasp_timeout = (
                phase == "GRASP"
                and self.phase_steps > pid.PHASE_TIMEOUT
                and not grasping
            )
            lost_after_grasp = (
                self.lost_grasp_steps >= RECOVERY_LOST_GRASP_STEPS
            )

            if self.enable_recovery and (grasp_timeout or lost_after_grasp):
                # Re-target the live cube position and retry.
                self.initial_obj = self.base._cube_pos().copy()
                self.phase_idx = self.phase_to_index["PRE_GRASP"]
                self.phase_steps = 0
                self.lost_grasp_steps = 0
                self.controller.on_phase_change()
                self._recoveries += 1
                recovered = True

        if not recovered and _should_advance_task(
            self.task,
            phase,
            self.phase_steps,
            tip,
            target_pos,
            self.base,
        ):
            self.phase_idx = min(self.phase_idx + 1, len(self.phases) - 1)
            self.phase_steps = 0
            self.controller.on_phase_change()

        self._prev_grasp = grasping
        return recovered

    def _final_error(self, info: dict[str, Any]) -> float:
        if self.task == "pick_and_place":
            if "place_dist" in info:
                return float(info["place_dist"])
            obj, target = self._task_object_target()
            return float(np.linalg.norm(obj[:2] - target[:2]))

        if "task_dist" in info:
            return float(info["task_dist"])
        obj, target = self._task_object_target()
        return float(np.linalg.norm(obj - target))

    def step(self, residual_action: np.ndarray):
        ref_action, target_pos = self._reference_action()

        disturbance = np.zeros(7, dtype=np.float32)
        if self.disturbance_std > 0.0:
            disturbance[:6] = self._rng.normal(
                0.0, self.disturbance_std, size=6
            ).astype(np.float32)

        if self.enable_residual:
            residual, gate = self._scaled_residual(residual_action)
        else:
            residual = np.zeros(7, dtype=np.float32)
            gate = 0.0

        executed = np.clip(
            ref_action + disturbance + residual,
            self.base.action_space.low,
            self.base.action_space.high,
        )

        obs, reward, terminated, truncated, info = self.base.step(executed)
        info = dict(info)
        recovered = self._update_phase_and_recovery(target_pos, info)

        if bool(info.get("arm_pushing", False)):
            self._collisions += 1

        # Penalize unnecessary residual authority.
        reward = float(reward)
        if self.enable_residual:
            reward -= RESIDUAL_COST * float(
                np.sum(np.square(np.asarray(residual_action, dtype=np.float32)))
            )
        if recovered:
            reward -= RECOVERY_PENALTY

        self._episode_steps += 1
        residual_norm = float(np.linalg.norm(residual))
        self._residual_norm_sum += residual_norm
        self._gate_sum += gate

        info.update(
            {
                "phase": self.current_phase,
                "gate": float(gate),
                "recovered": recovered,
                "recoveries": self._recoveries,
                "drops": self._drops,
                "collision_steps": self._collisions,
                "reference_action_norm": float(np.linalg.norm(ref_action)),
                "residual_action_norm": residual_norm,
                "final_error_m": self._final_error(info),
                "episode_steps": self._episode_steps,
                "mean_residual_norm": self._residual_norm_sum / max(1, self._episode_steps),
                "mean_gate": self._gate_sum / max(1, self._episode_steps),
            }
        )

        return self._features(obs), reward, terminated, truncated, info

    def render(self):
        return self.base.render()

    def close(self):
        self.base.close()


# ---------------------------------------------------------------------------
# Environment/model utilities
# ---------------------------------------------------------------------------
def make_env(
    task: str,
    gating: str,
    seed: int,
    disturbance_std: float,
    enable_residual: bool = True,
    enable_recovery: bool = True,
):
    def _init():
        env = HybridResidualTaskEnv(
            task=task,
            gating=gating,
            render_mode=None,
            disturbance_std=disturbance_std,
            enable_residual=enable_residual,
            enable_recovery=enable_recovery,
        )
        env.reset(seed=seed)
        return Monitor(env)

    return _init


def checkpoint_info(path: Path) -> dict:
    """Read SB3 metadata without deserializing policy objects."""
    with zipfile.ZipFile(path) as archive:
        data = json.loads(archive.read("data"))
    return {name: int(data.get(name, 0))
            for name in ("num_timesteps", "_n_updates", "learning_starts")}


def paired_normalizer_path(model_path: Path) -> Path:
    model_path = Path(model_path)
    match = re.fullmatch(r"(.+)_(\d+)_steps\.zip", model_path.name)
    if match:
        return model_path.with_name(
            f"{match[1]}_vecnormalize_{match[2]}_steps.pkl")
    # A best policy must have its own snapshot inside best/, never the final
    # training normalizer from the directory above it.
    return model_path.parent / "vecnormalize.pkl"


def resolve_model(task: str, gating: str, recovery: bool, model_arg: str | None) -> tuple[Path, Path]:
    best_path, final_path, vec_path = model_candidates(task, gating, recovery)

    if model_arg:
        model_path = Path(model_arg)
    elif best_path.exists():
        model_path = best_path
    else:
        model_path = final_path

    if not model_path.exists():
        raise FileNotFoundError(
            f"model not found: {model_path}\n"
            f"Train it first with:\n"
            f"python hybrid_residual_rl_v2.py --task {task} --gating {gating} --mode train"
        )
    vec_path = paired_normalizer_path(model_path)
    if checkpoint_info(model_path)["_n_updates"] <= 0:
        raise ValueError(f"Policy has no gradient updates: {model_path}. "
                         "Run select_v2_matched_experts.py to evaluate trained pairs.")
    if not vec_path.is_file():
        raise FileNotFoundError(f"Missing matching normalizer: {vec_path}. "
                                "Run select_v2_matched_experts.py; do not use the final "
                                "normalizer with an older best checkpoint.")
    return model_path, vec_path


class SaveBestNormalizer(BaseCallback):
    def __init__(self, directory: Path):
        super().__init__()
        self.directory = Path(directory)

    def _on_step(self) -> bool:
        normalizer = self.model.get_vec_normalize_env()
        if normalizer is None:
            raise RuntimeError("Expected VecNormalize while saving best policy.")
        self.directory.mkdir(parents=True, exist_ok=True)
        normalizer.save(str(self.directory / "vecnormalize.pkl"))
        (self.directory / "pair_metadata.json").write_text(json.dumps({
            "num_timesteps": int(self.model.num_timesteps),
            "gradient_updates": int(self.model._n_updates),
            "normalization": "snapshot_at_best_policy_selection",
        }, indent=2), encoding="utf-8")
        return True


class TrainedPolicyEvalCallback(EvalCallback):
    def _on_step(self) -> bool:
        # Do not let an untrained 10k-step checkpoint become the best expert.
        if int(getattr(self.model, "_n_updates", 0)) <= 0:
            return True
        return super()._on_step()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(task: str, gating: str, recovery: bool, timesteps: int) -> None:
    root = run_dir(task, gating, recovery)
    root.mkdir(parents=True, exist_ok=True)
    _best, final_path, vec_path = model_candidates(task, gating, recovery)

    train_env = DummyVecEnv(
        [
            make_env(
                task,
                gating,
                SEED + i,
                TRAIN_DISTURBANCE_STD,
                enable_residual=True,
                enable_recovery=recovery,
            )
            for i in range(N_ENVS)
        ]
    )
    train_env = VecNormalize(
        train_env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
    )

    eval_env = DummyVecEnv(
        [
            make_env(
                task,
                gating,
                SEED + 10_000,
                0.008,
                enable_residual=True,
                enable_recovery=recovery,
            )
        ]
    )
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        training=False,
    )

    model = SAC(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        buffer_size=400_000,
        learning_starts=10_000,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        train_freq=1,
        gradient_steps=N_ENVS,
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1,
        tensorboard_log=None,
        seed=SEED,
    )

    callbacks = [
        CheckpointCallback(
            save_freq=max(25_000 // N_ENVS, 1),
            save_path=str(root / "ckpts"),
            name_prefix=f"{task}_{gating}_residual_sac",
            save_vecnormalize=True,
        ),
        TrainedPolicyEvalCallback(
            eval_env,
            best_model_save_path=str(root / "best"),
            log_path=str(root / "eval"),
            eval_freq=max(10_000 // N_ENVS, 1),
            n_eval_episodes=8,
            deterministic=True,
            callback_on_new_best=SaveBestNormalizer(root / "best"),
        ),
    ]

    model.learn(
        total_timesteps=int(timesteps),
        callback=callbacks,
        progress_bar=False,
    )

    train_env.save(str(vec_path))
    model.save(str(final_path))
    train_env.close()
    eval_env.close()

    print(f"saved model: {final_path}")
    print(f"saved normalization: {vec_path}")



# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def wilson_approx_ci(successes: int, n: int) -> tuple[float, float]:
    """Simple 95% normal-approximation CI, clipped to [0, 1]."""
    if n <= 0:
        return float("nan"), float("nan")
    p = successes / n
    se = math.sqrt(max(p * (1.0 - p), 0.0) / n)
    return max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)

def evaluate_raw_baseline(
    task: str,
    gating: str,
    recovery: bool,
    episodes: int,
    disturbance_std: float,
    seed_base: int,
) -> list[dict[str, Any]]:
    env = HybridResidualTaskEnv(
        task=task,
        gating=gating,
        render_mode=None,
        disturbance_std=disturbance_std,
        enable_residual=False,
        enable_recovery=recovery,
    )
    rows: list[dict[str, Any]] = []

    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed_base + ep)
            done = False
            ep_return = 0.0
            inference_ms = []
            last_info: dict[str, Any] = {}

            while not done:
                action = np.zeros(7, dtype=np.float32)
                t0 = time.perf_counter()
                obs, reward, term, trunc, info = env.step(action)
                inference_ms.append((time.perf_counter() - t0) * 1000.0)
                ep_return += float(reward)
                done = bool(term or trunc)
                last_info = info

            rows.append(
                {
                    "task": task,
                    "controller": "IK/PID + recovery" if recovery and task == "pick_and_place" else "IK/PID",
                    "gating": "none",
                    "disturbance_std": disturbance_std,
                    "episode": ep,
                    "seed": seed_base + ep,
                    "success": int(last_info.get("is_success", False)),
                    "return": ep_return,
                    "steps": int(last_info.get("episode_steps", 0)),
                    "final_error_m": float(last_info.get("final_error_m", np.nan)),
                    "recoveries": int(last_info.get("recoveries", 0)),
                    "drops": int(last_info.get("drops", 0)),
                    "collision_steps": int(last_info.get("collision_steps", 0)),
                    "mean_residual_norm": 0.0,
                    "mean_gate": 0.0,
                    "mean_inference_ms": float(np.mean(inference_ms)) if inference_ms else np.nan,
                }
            )
    finally:
        env.close()

    return rows


def evaluate_model(
    task: str,
    gating: str,
    recovery: bool,
    episodes: int,
    disturbance_std: float,
    seed_base: int,
    model_path: Path,
    vec_path: Path,
) -> list[dict[str, Any]]:
    model = SAC.load(str(model_path))

    raw = HybridResidualTaskEnv(
        task=task,
        gating=gating,
        render_mode=None,
        disturbance_std=disturbance_std,
        enable_residual=True,
        enable_recovery=recovery,
    )
    env = DummyVecEnv([lambda: raw])

    if vec_path.exists():
        env = VecNormalize.load(str(vec_path), env)
        env.training = False
        env.norm_reward = False

    rows: list[dict[str, Any]] = []

    try:
        for ep in range(episodes):
            env.seed(seed_base + ep)
            obs = env.reset()
            done = False
            ep_return = 0.0
            inference_ms = []
            last_info: dict[str, Any] = {}

            while not done:
                t0 = time.perf_counter()
                action, _ = model.predict(obs, deterministic=True)
                inference_ms.append((time.perf_counter() - t0) * 1000.0)
                obs, reward, dones, infos = env.step(action)
                done = bool(dones[0])
                ep_return += float(reward[0])
                last_info = infos[0]

            rows.append(
                {
                    "task": task,
                    "controller": f"IK/PID + residual SAC ({gating})"
                    + (" + recovery" if recovery and task == "pick_and_place" else ""),
                    "gating": gating,
                    "disturbance_std": disturbance_std,
                    "episode": ep,
                    "seed": seed_base + ep,
                    "success": int(last_info.get("is_success", False)),
                    "return": ep_return,
                    "steps": int(last_info.get("episode_steps", 0)),
                    "final_error_m": float(last_info.get("final_error_m", np.nan)),
                    "recoveries": int(last_info.get("recoveries", 0)),
                    "drops": int(last_info.get("drops", 0)),
                    "collision_steps": int(last_info.get("collision_steps", 0)),
                    "mean_residual_norm": float(last_info.get("mean_residual_norm", 0.0)),
                    "mean_gate": float(last_info.get("mean_gate", 0.0)),
                    "mean_inference_ms": float(np.mean(inference_ms)) if inference_ms else np.nan,
                }
            )
    finally:
        env.close()

    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    summary_rows = []

    for (task, controller, gating, disturbance), g in df.groupby(
        ["task", "controller", "gating", "disturbance_std"],
        dropna=False,
    ):
        successes = int(g["success"].sum())
        n = len(g)
        lo, hi = wilson_approx_ci(successes, n)

        summary_rows.append(
            {
                "task": task,
                "controller": controller,
                "gating": gating,
                "disturbance_std": disturbance,
                "episodes": n,
                "success_rate": successes / max(1, n),
                "success_ci95_low": lo,
                "success_ci95_high": hi,
                "mean_return": float(g["return"].mean()),
                "std_return": float(g["return"].std(ddof=0)),
                "mean_steps": float(g["steps"].mean()),
                "mean_final_error_m": float(g["final_error_m"].mean()),
                "mean_recoveries": float(g["recoveries"].mean()),
                "mean_drops": float(g["drops"].mean()),
                "mean_collision_steps": float(g["collision_steps"].mean()),
                "mean_residual_norm": float(g["mean_residual_norm"].mean()),
                "mean_gate": float(g["mean_gate"].mean()),
                "mean_inference_ms": float(g["mean_inference_ms"].mean()),
            }
        )

    return pd.DataFrame(summary_rows)


def add_overall_score(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Create a transparent task-controller ranking.

    Primary goal is success. Robust success receives extra weight because the
    competition-oriented contribution is robustness rather than reward hacking.

    The score is only for ranking candidates. Always report raw metrics too.
    """
    if summary_df.empty:
        return summary_df

    out = summary_df.copy()
    max_dist = float(out["disturbance_std"].max())
    out["robust_weight"] = np.where(
        np.isclose(out["disturbance_std"], max_dist), 1.5, 1.0
    )

    grouped = []
    for (task, controller, gating), g in out.groupby(
        ["task", "controller", "gating"],
        dropna=False,
    ):
        w = g["robust_weight"].to_numpy(dtype=float)
        success = g["success_rate"].to_numpy(dtype=float)
        weighted_success = float(np.average(success, weights=w))

        robust_rows = g[np.isclose(g["disturbance_std"], max_dist)]
        robust_success = (
            float(robust_rows["success_rate"].mean())
            if not robust_rows.empty
            else weighted_success
        )

        # Small secondary terms. Success remains dominant.
        error = float(g["mean_final_error_m"].mean())
        steps = float(g["mean_steps"].mean())
        drops = float(g["mean_drops"].mean())

        accuracy_score = 1.0 / (1.0 + 20.0 * max(error, 0.0))
        speed_score = 1.0 / (1.0 + steps / MAX_STEPS)
        safety_score = 1.0 / (1.0 + drops)

        score = (
            0.55 * weighted_success
            + 0.25 * robust_success
            + 0.10 * accuracy_score
            + 0.05 * speed_score
            + 0.05 * safety_score
        )

        grouped.append(
            {
                "task": task,
                "controller": controller,
                "gating": gating,
                "weighted_success": weighted_success,
                "strong_disturbance_success": robust_success,
                "mean_final_error_m": error,
                "mean_steps": steps,
                "mean_drops": drops,
                "overall_score": score,
            }
        )

    return pd.DataFrame(grouped).sort_values(
        ["task", "overall_score"],
        ascending=[True, False],
    )


def evaluate(
    task: str,
    gating: str,
    recovery: bool,
    episodes: int,
    model_arg: str | None,
    disturbances: tuple[float, ...],
) -> None:
    model_path, vec_path = resolve_model(task, gating, recovery, model_arg)
    out_dir = result_dir(task, gating, recovery)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []

    for i, disturbance in enumerate(disturbances):
        seed_base = SEED + 20_000 + i * 10_000
        print(f"\n=== disturbance std={disturbance:.4f} ===")

        rows.extend(
            evaluate_raw_baseline(
                task,
                gating,
                recovery,
                episodes,
                disturbance,
                seed_base,
            )
        )
        rows.extend(
            evaluate_model(
                task,
                gating,
                recovery,
                episodes,
                disturbance,
                seed_base,
                model_path,
                vec_path,
            )
        )

    raw_df = pd.DataFrame(rows)
    summary_df = summarize(raw_df)
    ranking_df = add_overall_score(summary_df)

    raw_path = out_dir / "evaluation_episodes.csv"
    summary_path = out_dir / "evaluation_summary.csv"
    ranking_path = out_dir / "ranking.csv"

    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    ranking_df.to_csv(ranking_path, index=False)

    print("\nEvaluation summary")
    print(
        summary_df[
            [
                "controller",
                "disturbance_std",
                "success_rate",
                "success_ci95_low",
                "success_ci95_high",
                "mean_final_error_m",
                "mean_steps",
                "mean_drops",
                "mean_recoveries",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\nRanking")
    print(
        ranking_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(f"\nraw episodes: {raw_path}")
    print(f"summary:      {summary_path}")
    print(f"ranking:      {ranking_path}")


def benchmark(
    task: str,
    recovery: bool,
    episodes: int,
    disturbances: tuple[float, ...],
) -> None:
    """Compare baseline and every already-trained gating candidate."""
    all_rows: list[dict[str, Any]] = []

    # Baseline only once per disturbance.
    for i, disturbance in enumerate(disturbances):
        seed_base = SEED + 50_000 + i * 10_000
        all_rows.extend(
            evaluate_raw_baseline(
                task,
                "phase",
                recovery,
                episodes,
                disturbance,
                seed_base,
            )
        )

        for gating in GATING_MODES:
            try:
                model_path, vec_path = resolve_model(task, gating, recovery, None)
            except FileNotFoundError:
                print(f"[skip] no trained {gating} model for {task}")
                continue

            all_rows.extend(
                evaluate_model(
                    task,
                    gating,
                    recovery,
                    episodes,
                    disturbance,
                    seed_base,
                    model_path,
                    vec_path,
                )
            )

    if not all_rows:
        print("No evaluation rows were produced.")
        return

    raw_df = pd.DataFrame(all_rows)
    summary_df = summarize(raw_df)
    ranking_df = add_overall_score(summary_df)

    out_dir = RESULTS_ROOT / task / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = out_dir / "benchmark_episodes.csv"
    summary_path = out_dir / "benchmark_summary.csv"
    ranking_path = out_dir / "benchmark_ranking.csv"

    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    ranking_df.to_csv(ranking_path, index=False)

    print("\nBENCHMARK RANKING")
    print(
        ranking_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )
    print(f"\nraw episodes: {raw_path}")
    print(f"summary:      {summary_path}")
    print(f"ranking:      {ranking_path}")


# ---------------------------------------------------------------------------
# Video
# ---------------------------------------------------------------------------
def record_video(
    task: str,
    gating: str,
    recovery: bool,
    episodes: int,
    model_arg: str | None,
    disturbance_std: float,
) -> None:
    import imageio.v2 as imageio

    model_path, vec_path = resolve_model(task, gating, recovery, model_arg)
    model = SAC.load(str(model_path))

    out_dir = result_dir(task, gating, recovery) / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(episodes):
        raw = HybridResidualTaskEnv(
            task=task,
            gating=gating,
            render_mode="rgb_array",
            disturbance_std=disturbance_std,
            enable_residual=True,
            enable_recovery=recovery,
        )
        env = DummyVecEnv([lambda: raw])

        if vec_path.exists():
            env = VecNormalize.load(str(vec_path), env)
            env.training = False
            env.norm_reward = False

        env.seed(SEED + 90_000 + ep)
        obs = env.reset()
        frames = []
        first = raw.render()
        if first is not None:
            frames.append(first)

        done = False
        info: dict[str, Any] = {}

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _reward, dones, infos = env.step(action)
            done = bool(dones[0])
            info = infos[0]

            frame = raw.render()
            if frame is not None:
                frames.append(frame)

        path = out_dir / f"{task}_{gating}_ep{ep}.mp4"
        imageio.mimsave(path, frames, fps=15, macro_block_size=1)
        env.close()

        print(
            f"saved {path} "
            f"success={info.get('is_success', False)} "
            f"final_error={info.get('final_error_m', float('nan')):.4f}"
        )



# ---------------------------------------------------------------------------
# Live MuJoCo viewer
# ---------------------------------------------------------------------------
def live_viewer(
    task: str,
    gating: str,
    recovery: bool,
    model_arg: str | None,
    disturbance_std: float = 0.0,
    episodes: int = 1,
) -> None:
    """Run the trained hybrid controller live in the MuJoCo human viewer."""
    model_path, vec_path = resolve_model(task, gating, recovery, model_arg)
    model = SAC.load(str(model_path))

    print(
        f"Live viewer: task={task}, gating={gating}, "
        f"recovery={bool(recovery and task == 'pick_and_place')}"
    )
    print(f"model: {model_path}")

    for ep in range(max(1, int(episodes))):
        raw = HybridResidualTaskEnv(
            task=task,
            gating=gating,
            render_mode="human",
            disturbance_std=float(disturbance_std),
            enable_residual=True,
            enable_recovery=recovery,
        )
        env = DummyVecEnv([lambda: raw])

        if vec_path.exists():
            env = VecNormalize.load(str(vec_path), env)
            env.training = False
            env.norm_reward = False
            print(f"normalization: {vec_path}")

        env.seed(SEED + 100_000 + ep)
        obs = env.reset()
        done = False
        info: dict[str, Any] = {}
        ep_return = 0.0
        previous_phase = None

        try:
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, dones, infos = env.step(action)

                ep_return += float(reward[0])
                done = bool(dones[0])
                info = infos[0]

                phase = info.get("phase")
                if phase != previous_phase:
                    print(
                        f"episode {ep + 1}: phase={phase}, "
                        f"gate={float(info.get('gate', 0.0)):.3f}"
                    )
                    previous_phase = phase

                time.sleep(0.02)

            print(
                f"episode {ep + 1} done: "
                f"success={info.get('is_success', False)}, "
                f"return={ep_return:.2f}, "
                f"steps={info.get('episode_steps', 0)}, "
                f"final_error={float(info.get('final_error_m', float('nan'))):.4f}, "
                f"recoveries={info.get('recoveries', 0)}, "
                f"drops={info.get('drops', 0)}"
            )
            time.sleep(1.5)
        finally:
            env.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_disturbances(value: str) -> tuple[float, ...]:
    vals = tuple(float(x.strip()) for x in value.split(",") if x.strip())
    if not vals:
        raise argparse.ArgumentTypeError("provide at least one disturbance value")
    if any(v < 0 for v in vals):
        raise argparse.ArgumentTypeError("disturbances must be >= 0")
    return vals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, default="pick_and_place")
    parser.add_argument("--gating", choices=GATING_MODES, default="phase")
    parser.add_argument(
        "--mode",
        choices=["train", "eval", "benchmark", "video", "viewer"],
        default="train",
    )
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--disturbances",
        type=parse_disturbances,
        default=DEFAULT_EVAL_DISTURBANCES,
        help="comma-separated action-noise std values, e.g. 0,0.004,0.008,0.012",
    )
    parser.add_argument(
        "--no-recovery",
        action="store_true",
        help="disable grasp recovery (only relevant to pick_and_place)",
    )
    args = parser.parse_args()

    recovery = not args.no_recovery

    if args.mode == "train":
        train(args.task, args.gating, recovery, args.timesteps)
    elif args.mode == "eval":
        evaluate(
            args.task,
            args.gating,
            recovery,
            args.episodes,
            args.model,
            args.disturbances,
        )
    elif args.mode == "benchmark":
        benchmark(
            args.task,
            recovery,
            args.episodes,
            args.disturbances,
        )
    elif args.mode == "video":
        record_video(
            args.task,
            args.gating,
            recovery,
            args.episodes,
            args.model,
            args.disturbances[-1],
        )
    else:
        live_viewer(
            args.task,
            args.gating,
            recovery,
            args.model,
            disturbance_std=0.0,
            episodes=args.episodes,
        )


if __name__ == "__main__":
    main()
