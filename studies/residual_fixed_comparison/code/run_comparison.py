"""Matched Pure-RL / bounded-residual runner for the five SB3 methods.

All artifacts are isolated under five_methods_comparison/runs/<study>/. The
default full-study role is Pure RL; residual is supported only for diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scientific_package import (REPO, OUTPUTS, install_import_paths, offline_preflight,
                                add_asset_arguments, output_path, resolve_pair, source_path)
install_import_paths()
offline_preflight("residual")

import numpy as np
import pandas as pd
import imageio.v2 as imageio
from gymnasium.wrappers import RescaleAction
from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = REPO
ROOT = OUTPUTS / "residual"
from hybrid_residual_rl_v2 import HybridResidualTaskEnv  # noqa: E402
from task_envs import make_task_env  # noqa: E402

ALGORITHMS = {"PPO": PPO, "SAC": SAC, "A2C": A2C, "DDPG": DDPG, "TD3": TD3}
TASKS = ("push", "pick_and_place", "switch")
TRAIN_STEPS = 300_000
TRAIN_SEEDS = (11, 22, 33)
VALIDATION_SEEDS = tuple(range(50_000, 50_020))
FINAL_SEEDS = tuple(range(90_000, 90_100))
PILOT_VALIDATION_SEEDS = tuple(range(70_000, 70_005))
PILOT_FINAL_SEEDS = tuple(range(80_000, 80_010))
VIDEO_SEEDS = FINAL_SEEDS[:10]
MAX_EPISODE_STEPS = 600
N_ENVS = 4
RECOVERY_CADENCE = 24_000
FULL_CANDIDATES = (100_000, 200_000)
PILOT_STEPS = 24_000


def run_dir(study: str, role: str, task: str, algo: str, seed: int) -> Path:
    return ROOT / "runs" / study / role / task / algo / f"seed_{seed}"


def env_factory(task: str, seed: int, role: str, video_dir: Path | None = None,
                disturbance_std: float = 0.006):
    def build():
        render_mode = "rgb_array" if video_dir is not None else None
        if role == "pure":
            env = make_task_env(task, render_mode=render_mode,
                                max_steps=MAX_EPISODE_STEPS,
                                action_mode="joint", curriculum_level=2)
            env = RescaleAction(env,
                                min_action=np.full(7, -1.0, dtype=np.float32),
                                max_action=np.full(7, 1.0, dtype=np.float32))
        else:
            env = HybridResidualTaskEnv(
                task=task, gating="phase", render_mode=render_mode,
                max_steps=MAX_EPISODE_STEPS, disturbance_std=disturbance_std,
                enable_residual=True,
                enable_recovery=(task == "pick_and_place"),
            )
        if video_dir is not None:
            video_dir.mkdir(parents=True, exist_ok=True)
        return Monitor(env)
    return build


def make_model(algo: str, env, seed: int):
    klass = ALGORITHMS[algo]
    common = dict(policy="MlpPolicy", env=env, learning_rate=3e-4,
                  gamma=0.99, policy_kwargs=dict(net_arch=[256, 256]),
                  seed=seed, verbose=0)
    if algo == "SAC":
        return klass(**common, buffer_size=400_000, learning_starts=10_000,
                     batch_size=256, train_freq=1, gradient_steps=1, tau=0.005)
    if algo in ("DDPG", "TD3"):
        noise = NormalActionNoise(
            mean=np.zeros(env.action_space.shape, dtype=np.float32),
            sigma=0.1 * np.ones(env.action_space.shape, dtype=np.float32),
        )
        extra = {"policy_delay": 2} if algo == "TD3" else {}
        return klass(**common, buffer_size=400_000, learning_starts=10_000,
                     batch_size=256, train_freq=(1, "step"), gradient_steps=1,
                     tau=0.005, action_noise=noise, **extra)
    if algo == "PPO":
        # 1,000 * 4 rollout transitions divides 300,000 exactly.
        return klass(**common, n_steps=1_000, batch_size=250, n_epochs=10,
                     gae_lambda=0.95, clip_range=0.2, ent_coef=0.0)
    return klass(**common, n_steps=5, gae_lambda=0.95, ent_coef=0.01)


def final_task_error(task: str, info: dict):
    key = {"pick_and_place": "place_dist", "push": "task_dist",
           "switch": "reach_dist"}[task]
    value = info.get(key)
    return "" if value is None else float(value)


def score(algo: str, model_path: Path, norm_path: Path, task: str,
          role: str, seeds: tuple[int, ...], split: str, training_seed: int,
          disturbance_std: float = 0.008):
    def build_score_env():
        if role == "pure":
            return env_factory(task, seeds[0], role)()
        env = HybridResidualTaskEnv(
            task=task, gating="phase", max_steps=MAX_EPISODE_STEPS,
            disturbance_std=disturbance_std, enable_residual=True,
            enable_recovery=(task == "pick_and_place"),
        )
        return Monitor(env)
    raw = DummyVecEnv([build_score_env])
    env = VecNormalize.load(str(norm_path), raw)
    env.training = False
    env.norm_reward = False
    model = ALGORITHMS[algo].load(str(model_path), env=env)
    rows = []
    for seed in seeds:
        episode_started = time.perf_counter()
        env.seed(seed)
        obs = env.reset()
        total, steps, info = 0.0, 0, {}
        infer_ms = []
        for _ in range(MAX_EPISODE_STEPS):
            start = time.perf_counter()
            action, _ = model.predict(obs, deterministic=True)
            infer_ms.append((time.perf_counter() - start) * 1000.0)
            obs, rewards, dones, infos = env.step(action)
            total += float(rewards[0])
            steps += 1
            info = infos[0]
            if dones[0]:
                break
        success = bool(info.get("is_success", False))
        rows.append({
            "algorithm": algo, "task": task, "role": role,
            "train_seed": training_seed, "split": split, "eval_seed": seed,
            "success": int(success), "return": total, "steps": steps,
            "final_error_m": final_task_error(task, info),
            "failure_penalized_steps": steps if success else MAX_EPISODE_STEPS,
            "disturbance_std": float(disturbance_std),
            "mean_policy_inference_ms": float(np.mean(infer_ms)),
            "evaluation_episode_wall_clock_seconds": time.perf_counter() - episode_started,
        })
    env.close()
    return rows


def write_rows(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    temporary = path.with_name(path.name + f".tmp_{os.getpid()}")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def video_is_complete(path: Path) -> bool:
    """Reject interrupted/empty encodes before treating a clip as reusable."""
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    try:
        reader = imageio.get_reader(path)
        frame = reader.get_data(0)
        reader.close()
        return frame.ndim == 3 and frame.shape[2] >= 3 and float(frame.std()) > 5.0
    except Exception:
        return False


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp_{os.getpid()}")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def summarize_validation(rows: list[dict]) -> dict:
    return {
        "episodes": len(rows),
        "successes": sum(int(r["success"]) for r in rows),
        "mean_failure_penalized_steps": float(np.mean([r["failure_penalized_steps"] for r in rows])),
        "mean_final_error_m": float(np.mean([r["final_error_m"] for r in rows])),
        "mean_return": float(np.mean([r["return"] for r in rows])),
    }


def checkpoint_paths(directory: Path):
    return directory / "model.zip", directory / "vecnormalize.pkl"


def save_checkpoint(model, directory: Path, *, include_replay: bool,
                    metadata: dict, include_rollout: bool = False):
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.with_name(directory.name + f".staging_{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    model.save(str(staging / "model.zip"))
    vec = model.get_vec_normalize_env()
    if vec is None:
        raise RuntimeError("Expected VecNormalize wrapper for every comparison run")
    vec.save(str(staging / "vecnormalize.pkl"))
    if include_replay and hasattr(model, "save_replay_buffer"):
        model.save_replay_buffer(str(staging / "replay_buffer.pkl"))
    if include_rollout:
        with (staging / "rollout_buffer.pkl").open("wb") as f:
            pickle.dump(model.rollout_buffer, f, protocol=pickle.HIGHEST_PROTOCOL)
    (staging / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (staging / "checkpoint.complete").write_text("complete\n", encoding="ascii")
    if directory.exists():
        shutil.rmtree(staging)
    else:
        last_error = None
        for attempt in range(6):
            try:
                staging.rename(directory)
                last_error = None
                break
            except PermissionError as exc:
                last_error = exc
                time.sleep(0.5 * (attempt + 1))
        if last_error is not None:
            # Windows scanners may briefly hold one of the new files open.
            try:
                shutil.copytree(staging, directory,
                                ignore=shutil.ignore_patterns("checkpoint.complete"))
            except FileExistsError:
                pass
            required = ["model.zip", "vecnormalize.pkl", "metadata.json", "checkpoint.complete"]
            copied_required = [name for name in required if name != "checkpoint.complete"]
            if not all((directory / name).is_file() for name in copied_required):
                raise last_error
            (directory / "checkpoint.complete").write_text("complete\n", encoding="ascii")
            shutil.rmtree(staging, ignore_errors=True)


class TrainingCallback(BaseCallback):
    def __init__(self, run: Path, task: str, algo: str, role: str,
                 training_seed: int, study: str, validation_seeds: tuple[int, ...],
                 candidate_steps: tuple[int, ...], start_time: float,
                 elapsed_before_segment: float = 0.0, total_steps: int = TRAIN_STEPS):
        super().__init__()
        self.run, self.task, self.algo, self.role = run, task, algo, role
        self.training_seed, self.study = training_seed, study
        self.validation_seeds, self.candidate_steps = validation_seeds, candidate_steps
        self.start_time = start_time
        self.elapsed_before_segment = elapsed_before_segment
        self.total_steps = total_steps
        self.curve_rows = []
        curve_path = run / "training_curve.csv"
        if curve_path.is_file():
            with curve_path.open(encoding="utf-8", newline="") as f:
                self.curve_rows = list(csv.DictReader(f))
        self.episode_returns, self.episode_success = [], []
        episode_log = run / "training_episodes.csv"
        self.episode_count = 0
        if episode_log.is_file():
            with episode_log.open(encoding="utf-8", newline="") as f:
                self.episode_count = sum(1 for _ in csv.DictReader(f))

    def _on_step(self):
        steps = int(self.model.num_timesteps)
        for info in self.locals.get("infos", []):
            ep = info.get("episode")
            if ep:
                self.episode_returns.append(float(ep["r"]))
                self.episode_success.append(int(bool(info.get("is_success", False))))
                self.episode_count += 1
                episode_path = self.run / "training_episodes.csv"
                new_file = not episode_path.is_file()
                with episode_path.open("a", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=["algorithm", "task", "role", "training_seed", "episode_id", "environment_steps", "episode_return", "episode_length", "success"])
                    if new_file:
                        writer.writeheader()
                    writer.writerow({"algorithm": self.algo, "task": self.task, "role": self.role,
                                     "training_seed": self.training_seed, "episode_id": self.episode_count,
                                     "environment_steps": steps, "episode_return": float(ep["r"]),
                                     "episode_length": int(ep["l"]),
                                     "success": int(bool(info.get("is_success", False)))})
        if steps and steps % 25_000 < self.training_env.num_envs:
            recent_r, recent_s = self.episode_returns[-100:], self.episode_success[-100:]
            self.curve_rows.append({
                "environment_steps": steps,
                "completed_episodes": len(self.episode_returns),
                "recent_episodes": len(recent_r),
                "recent_mean_return": float(np.mean(recent_r)) if recent_r else "",
                "recent_success_rate": float(np.mean(recent_s)) if recent_s else "",
                "wall_clock_seconds": time.perf_counter() - self.start_time,
            })
            print(f"[{self.study}] {self.task}/{self.algo}/seed_{self.training_seed}: {steps:,} environment steps; recent success={self.curve_rows[-1]['recent_success_rate']}", flush=True)
        # Candidate checkpoints are 100k/200k full-study, 8k/16k pilot.
        for target in self.candidate_steps:
            if steps == target + N_ENVS:
                directory = self.run / "candidates" / f"checkpoint_{target:09d}"
                if not directory.exists():
                    save_checkpoint(self.model, directory, include_replay=False,
                                    metadata={"kind": "selection_candidate",
                                              "trained_steps": target,
                                              "sb3_num_timesteps": steps})
                rows_path = self.run / "validation_selection.csv"
                already = False
                if rows_path.is_file():
                    with rows_path.open(encoding="utf-8", newline="") as f:
                        already = any(int(r["checkpoint_steps"]) == target
                                      for r in csv.DictReader(f))
                if not already:
                    model_path, norm_path = checkpoint_paths(directory)
                    rows = score(self.algo, model_path, norm_path, self.task,
                                 self.role, self.validation_seeds,
                                 "checkpoint_validation", self.training_seed)
                    for row in rows:
                        row["checkpoint_steps"] = target
                    self.append_validation(rows_path, rows)
        return True

    def _on_rollout_end(self):
        # SB3 invokes this after the rollout/replay transition is complete and
        # immediately before its gradient update. Mark that update pending so
        # a resumed process applies it exactly once.
        steps = int(self.model.num_timesteps)
        if steps > 0 and steps < self.total_steps and steps % RECOVERY_CADENCE == 0:
            recovery_root = self.run / "recovery"
            recovery_root.mkdir(parents=True, exist_ok=True)
            # Replay buffers are large. Keep the newest complete checkpoint as
            # the rollback point, then stage the next one; after the new save
            # commits, prune the older point. This bounds peak disk use.
            complete = sorted(
                p for p in recovery_root.glob("checkpoint_*")
                if p.is_dir() and ".staging_" not in p.name
                and (p / "checkpoint.complete").is_file()
            )
            for old in complete[:-1]:
                shutil.rmtree(old)
            directory = self.run / "recovery" / f"checkpoint_{steps:09d}"
            if not directory.exists():
                save_checkpoint(
                    self.model, directory, include_replay=True,
                    include_rollout=(self.algo in ("PPO", "A2C")),
                    metadata={"kind": "resume", "trained_steps": steps,
                              "sb3_num_timesteps": steps, "pending_update": True,
                              "cumulative_training_wall_clock_seconds": self.elapsed_before_segment + time.perf_counter() - self.start_time})
                keep = sorted(
                    p for p in recovery_root.glob("checkpoint_*")
                    if p.is_dir() and (p / "checkpoint.complete").is_file()
                )
                for old in keep[:-1]:
                    shutil.rmtree(old)

    @staticmethod
    def append_validation(path: Path, rows: list[dict]):
        previous = []
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as f:
                previous = list(csv.DictReader(f))
        write_rows(path, previous + rows)

    def _on_training_end(self):
        if self.curve_rows:
            # Resume may observe an existing last point; retain only latest row per step.
            keyed = {int(row["environment_steps"]): row for row in self.curve_rows}
            write_rows(self.run / "training_curve.csv",
                       [keyed[k] for k in sorted(keyed)])


def validation_seed_set(study: str):
    return PILOT_VALIDATION_SEEDS if study == "pilot" else VALIDATION_SEEDS


def final_seed_set(study: str):
    return PILOT_FINAL_SEEDS if study == "pilot" else FINAL_SEEDS


def candidate_steps(study: str, total_steps: int):
    candidates = (8_000, 16_000) if study == "pilot" else FULL_CANDIDATES
    return tuple(s for s in candidates if s < total_steps)


def selection_key(summary: dict, steps: int):
    # Primary: task success; then failure-penalized effort; then final task error;
    # deterministic final tie-break favors the earlier/smaller checkpoint.
    return (summary["successes"], -summary["mean_failure_penalized_steps"],
            -summary["mean_final_error_m"], -steps)


def select_checkpoint(run: Path, candidates: list[dict]):
    best = max(candidates, key=lambda x: selection_key(x["validation"], x["steps"]))
    src = run / "candidates" / f"checkpoint_{best['steps']:09d}"
    shutil.copy2(src / "model.zip", run / "selected_model.zip")
    shutil.copy2(src / "vecnormalize.pkl", run / "selected_vecnormalize.pkl")
    metadata = {**best, "selection_rule": "successes; lower failure-penalized steps; lower final task error; earlier checkpoint"}
    write_json(run / "selection.json", metadata)
    return metadata


def train(args):
    if args.study == "full" and (args.role != "residual" or args.steps != TRAIN_STEPS or args.seed not in TRAIN_SEEDS):
        raise SystemExit("Frozen residual study requires residual role, 300000 steps, and training seeds 11/22/33")
    run = run_dir(args.study, args.role, args.task, args.algorithm, args.seed)
    run.mkdir(parents=True, exist_ok=True)
    steps = args.steps
    val_seeds = validation_seed_set(args.study)
    frozen_protocol = Path(__file__).resolve().parents[1] / "results" / "RESIDUAL_PROTOCOL_FROZEN.json"
    if args.study == "full" and not frozen_protocol.is_file():
        raise RuntimeError("Full study requires FULL_PROTOCOL_FROZEN.json")
    protocol_sha256 = hashlib.sha256(frozen_protocol.read_bytes()).hexdigest() if frozen_protocol.is_file() else None
    plan = {
        "frozen_protocol_sha256": protocol_sha256,
        "implementation_sha256": {
            name: hashlib.sha256(source_path(name, __file__).read_bytes()).hexdigest()
            for name in ("residual_hybrid_comparison_20261204/run_comparison.py", "task_envs.py", "pickplace_env.py", "hybrid_residual_rl_v2.py", "pid_pickplace.py", "trajectory_data.py")
        },
        "study": args.study, "role": args.role, "task": args.task,
        "algorithm": args.algorithm, "training_seed": args.seed,
        "requested_environment_steps": steps, "training_envs": N_ENVS,
        "validation_seeds": list(val_seeds),
        "final_seeds": list(final_seed_set(args.study)),
        "checkpoint_candidates": list(candidate_steps(args.study, steps)) + [steps],
        "checkpoint_selection": "successes; then lower failure-penalized steps; then lower task-specific final error; then earlier checkpoint",
        "normalization": "VecNormalize observations only; norm_reward=False; clip_obs=10",
        "pure_action": "seven joint-delta controls rescaled from [-1,1] to the task joint action bounds",
        "tuning_budget": "0 HPO trials for every algorithm; fixed prospective method-specific settings",
    }
    protocol_path = run / "protocol.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        history = old.get("implementation_sha256_history", [])
        old_implementation = old.get("implementation_sha256", {})
        normalized_old = dict(old)
        normalized_old.pop("implementation_sha256_history", None)
        normalized_old["implementation_sha256"] = plan["implementation_sha256"]
        if normalized_old != plan:
            raise RuntimeError(f"Protocol mismatch for existing run {run}; refusing overwrite")
        if old_implementation != plan["implementation_sha256"]:
            history.append(old_implementation)
            write_json(protocol_path, {**plan, "implementation_sha256_history": history})
    else:
        write_json(protocol_path, plan)

    selected_model = run / "selected_model.zip"
    selected_norm = run / "selected_vecnormalize.pkl"
    if (selected_model.is_file() and selected_norm.is_file() and
            (run / "selection.json").is_file() and (run / "training_metadata.json").is_file()):
        print(f"Already complete; skipping training: {run}")
        return

    raw = DummyVecEnv([env_factory(args.task, args.seed + i, args.role) for i in range(N_ENVS)])
    terminal_dir = run / "candidates" / f"checkpoint_{steps:09d}"
    terminal_model, terminal_norm = checkpoint_paths(terminal_dir)
    terminal_complete = terminal_model.is_file() and terminal_norm.is_file()
    recovery_dirs = sorted(
        p for p in (run / "recovery").glob("checkpoint_*")
        if p.is_dir() and p.name.startswith("checkpoint_")
        and len(p.name.removeprefix("checkpoint_")) == 9
        and p.name.removeprefix("checkpoint_").isdigit()
    ) if (run / "recovery").exists() else []
    recovery = None
    for candidate in reversed(recovery_dirs):
        mp, vp = checkpoint_paths(candidate)
        meta = candidate / "metadata.json"
        replay = candidate / "replay_buffer.pkl"
        rollout = candidate / "rollout_buffer.pkl"
        needs_replay = args.algorithm in ("SAC", "DDPG", "TD3")
        needs_rollout = args.algorithm in ("PPO", "A2C")
        if (mp.is_file() and vp.is_file() and meta.is_file() and
                (not needs_replay or replay.is_file()) and
                (not needs_rollout or rollout.is_file())):
            recovery = candidate
            break
    if terminal_complete:
        # A crash after saving the terminal model must not retrain from an older recovery point.
        env = None
        model = None
        start_steps = steps
        elapsed = 0.0
        terminal_meta = json.loads((terminal_dir / "metadata.json").read_text(encoding="utf-8"))
        actual_steps = int(terminal_meta.get("trained_steps", steps))
        gradient_updates = int(terminal_meta.get("gradient_updates", 0))
        cumulative_elapsed = float(terminal_meta.get("cumulative_training_wall_clock_seconds", 0.0))
    elif recovery is None:
        raw.seed(args.seed)
        env = VecNormalize(raw, norm_obs=True, norm_reward=False, clip_obs=10.0)
        model = make_model(args.algorithm, env, args.seed)
        start_steps = 0
        cumulative_elapsed = 0.0
    else:
        meta = json.loads((recovery / "metadata.json").read_text(encoding="utf-8"))
        env = VecNormalize.load(str(recovery / "vecnormalize.pkl"), raw)
        env.training = True
        env.norm_reward = False
        model = ALGORITHMS[args.algorithm].load(str(recovery / "model.zip"), env=env)
        if args.algorithm in ("SAC", "DDPG", "TD3"):
            model.load_replay_buffer(str(recovery / "replay_buffer.pkl"))
        if args.algorithm in ("PPO", "A2C"):
            with (recovery / "rollout_buffer.pkl").open("rb") as f:
                model.rollout_buffer = pickle.load(f)
        start_steps = int(model.num_timesteps)
        cumulative_elapsed = float(meta.get("cumulative_training_wall_clock_seconds", 0.0))
        print(f"Resuming from {recovery} at {start_steps} environment steps", flush=True)
    if start_steps >= steps and not terminal_complete:
        env.close()
        raise RuntimeError("Recovery checkpoint is already at/over requested budget but selection is incomplete")

    if not terminal_complete:
        if recovery is not None and meta.get("pending_update", False):
            pending_started = time.perf_counter()
            model.set_logger(Logger(folder=None, output_formats=[]))
            if args.algorithm in ("PPO", "A2C"):
                model.train()
            else:
                model.train(gradient_steps=1, batch_size=model.batch_size)
            cumulative_elapsed += time.perf_counter() - pending_started
            print(f"Applied the pending {args.algorithm} update from the recovery checkpoint", flush=True)
        callback = TrainingCallback(run, args.task, args.algorithm, args.role,
                                    args.seed, args.study, val_seeds,
                                    candidate_steps(args.study, steps), time.perf_counter(),
                                    cumulative_elapsed, steps)
        start = time.perf_counter()
        model.learn(total_timesteps=steps - start_steps, callback=callback,
                    reset_num_timesteps=False if start_steps else True,
                    progress_bar=False)
        elapsed = time.perf_counter() - start
        cumulative_elapsed += elapsed
        actual_steps = int(model.num_timesteps)
        gradient_updates = int(model._n_updates)
        save_checkpoint(model, terminal_dir, include_replay=False,
                        metadata={"kind": "terminal_candidate", "trained_steps": actual_steps,
                                  "sb3_num_timesteps": actual_steps,
                                  "gradient_updates": gradient_updates,
                                  "cumulative_training_wall_clock_seconds": cumulative_elapsed})
        env.close()

    validation_path = run / "validation_selection.csv"
    validation_rows = []
    if validation_path.is_file():
        with validation_path.open(encoding="utf-8", newline="") as f:
            validation_rows = list(csv.DictReader(f))
    candidates = []
    steps_to_validate = list(candidate_steps(args.study, steps)) + [steps]
    for candidate_step in steps_to_validate:
        d = run / "candidates" / f"checkpoint_{candidate_step:09d}"
        model_path, norm_path = checkpoint_paths(d)
        found = [r for r in validation_rows if int(r.get("checkpoint_steps", -1)) == candidate_step]
        if not found:
            rows = score(args.algorithm, model_path, norm_path, args.task,
                         args.role, val_seeds, "checkpoint_validation", args.seed)
            for row in rows:
                row["checkpoint_steps"] = candidate_step
            TrainingCallback.append_validation(validation_path, rows)
            found = rows
        # Convert CSV types after reload.
        normalized = [{**r, "success": int(r["success"]), "return": float(r["return"]),
                       "steps": int(r["steps"]), "final_error_m": float(r["final_error_m"]),
                       "failure_penalized_steps": int(r["failure_penalized_steps"])} for r in found]
        candidates.append({"steps": candidate_step,
                           "validation": summarize_validation(normalized),
                           "checkpoint": str(d)})
    selection = select_checkpoint(run, candidates)
    write_json(run / "training_metadata.json", {
        "study": args.study, "role": args.role, "task": args.task,
        "algorithm": args.algorithm, "training_seed": args.seed,
        "requested_environment_steps": steps,
        "actual_environment_steps": actual_steps,
        "gradient_updates": gradient_updates,
        "training_wall_clock_seconds": cumulative_elapsed,
        "training_wall_clock_seconds_this_segment": elapsed,
        "resume_started_at_steps": start_steps,
        "selected_checkpoint_steps": selection["steps"],
        "selected_model": str(selected_model), "selected_normalizer": str(selected_norm),
    })
    # Recovery snapshots are only needed while a run is incomplete.
    shutil.rmtree(run / "recovery", ignore_errors=True)
    print(f"Training and checkpoint selection complete: {run}", flush=True)


def wilson(successes: int, n: int):
    z = 1.96
    p = successes / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [max(0.0, center-half), min(1.0, center+half)]


def evaluate(args):
    run = run_dir(args.study, args.role, args.task, args.algorithm, args.seed)
    pair = resolve_pair(args.role, args.task, args.algorithm, args.seed,
                        model=args.model, normalizer=args.normalizer,
                        checkpoint_root=args.checkpoint_root, archive=args.checkpoint_archive,
                        cache=ROOT / "assets", materialize=True)
    model_path, norm_path = pair["model"], pair["normalizer"]
    output = run / "final_episodes.csv"
    rows = None
    if output.exists():
        existing = pd.read_csv(output)
        expected = final_seed_set(args.study)
        if len(existing) == len(expected) and set(existing.eval_seed.astype(int)) == set(expected):
            if (run / "final_summary.json").is_file():
                print(f"Final evaluation already complete; skipping: {output}")
                return
            rows = existing.to_dict("records")
            for row in rows:
                for key in ("success", "steps", "failure_penalized_steps", "train_seed", "eval_seed"):
                    row[key] = int(row[key])
                for key in ("return", "final_error_m", "mean_policy_inference_ms", "evaluation_episode_wall_clock_seconds"):
                    row[key] = float(row[key])
    if rows is None:
        rows = score(args.algorithm, model_path, norm_path, args.task, args.role,
                     final_seed_set(args.study), "final", args.seed)
        write_rows(output, rows)
    successes = sum(r["success"] for r in rows)
    summary = {
        "algorithm": args.algorithm, "task": args.task, "role": args.role,
        "training_seed": args.seed, "episodes": len(rows), "successes": successes,
        "success_rate": successes / len(rows),
        "wilson_95_ci_conditional_on_checkpoint": wilson(successes, len(rows)),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "mean_final_error_m": float(np.mean([r["final_error_m"] for r in rows])),
        "mean_failure_penalized_steps": float(np.mean([r["failure_penalized_steps"] for r in rows])),
        "mean_policy_inference_ms": float(np.mean([r["mean_policy_inference_ms"] for r in rows])),
        "mean_evaluation_episode_wall_clock_seconds": float(np.mean([r["evaluation_episode_wall_clock_seconds"] for r in rows])),
        "training_metadata": None,
        "selection": {k: str(v) if isinstance(v, Path) else v for k, v in pair.items()},
    }
    write_json(run / "final_summary.json", summary)
    print(f"Final evaluation complete: {successes}/{len(rows)}; {output}", flush=True)


def record_videos(args):
    run = run_dir(args.study, args.role, args.task, args.algorithm, args.seed)
    pair = resolve_pair(args.role, args.task, args.algorithm, args.seed,
                        model=args.model, normalizer=args.normalizer,
                        checkpoint_root=args.checkpoint_root, archive=args.checkpoint_archive,
                        cache=ROOT / "assets", materialize=True)
    model_path, norm_path = pair["model"], pair["normalizer"]
    out_csv = run / "video_cases.csv"
    if out_csv.exists():
        print(f"Videos already complete; skipping: {out_csv}")
        return
    progress_csv = run / "video_cases.progress.csv"
    video_dir = run / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    norm_env = VecNormalize.load(str(norm_path), DummyVecEnv([env_factory(args.task, VIDEO_SEEDS[0], args.role, disturbance_std=0.008)]))
    norm_env.training, norm_env.norm_reward = False, False
    final_data = pd.read_csv(run / "final_episodes.csv")
    fixed_video_seeds = final_seed_set(args.study)[:10]
    failure_seeds = tuple(int(s) for s in final_data.loc[final_data.success == 0, "eval_seed"])
    video_seeds = tuple(dict.fromkeys((*fixed_video_seeds, *failure_seeds)))
    model = ALGORITHMS[args.algorithm].load(str(model_path))
    rows = [row for row in load_rows(progress_csv)
            if video_is_complete(run / row["video_file"])]
    # Older interrupted executions wrote completed MP4s before a batch manifest
    # existed. Recover their case rows from the matching final-evaluation record.
    known_seeds = {int(row["evaluation_seed"]) for row in rows}
    for seed in video_seeds:
        video_file = video_dir / f"seed_{seed}.mp4"
        if seed in known_seeds or not video_is_complete(video_file):
            continue
        evaluated = final_data.loc[final_data.eval_seed.astype(int) == seed].iloc[0]
        rows.append({"algorithm": args.algorithm, "task": args.task, "role": args.role,
                     "training_seed": args.seed, "evaluation_seed": seed,
                     "success": int(evaluated.success), "return": float(evaluated["return"]),
                     "steps": int(evaluated.steps), "final_error_m": float(evaluated.final_error_m),
                     "failure_penalized_steps": int(evaluated.failure_penalized_steps),
                     "mean_policy_inference_ms": float(evaluated.mean_policy_inference_ms),
                     "video_render_and_encoding_wall_clock_seconds": "",
                     "video_file": f"videos/seed_{seed}.mp4",
                     "case_rule": "fixed_seed" if seed in fixed_video_seeds else "every_final_failure"})
        known_seeds.add(seed)
    if rows:
        write_rows(progress_csv, rows)
    completed_seeds = {int(row["evaluation_seed"]) for row in rows}
    for seed in video_seeds:
        if seed in completed_seeds:
            continue
        episode_started = time.perf_counter()
        env = env_factory(args.task, seed, args.role, video_dir, disturbance_std=0.008)()
        obs, info = env.reset(seed=seed)
        total, infer_times = 0.0, []
        video_file = video_dir / f"seed_{seed}.mp4"
        temporary_video = video_dir / f"seed_{seed}.partial.mp4"
        with imageio.get_writer(temporary_video, fps=50, codec="libx264", quality=8) as writer:
            writer.append_data(env.render())
            for step in range(MAX_EPISODE_STEPS):
                norm_obs = norm_env.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :])
                started = time.perf_counter()
                action, _ = model.predict(norm_obs, deterministic=True)
                infer_times.append((time.perf_counter()-started)*1000.0)
                obs, reward, terminated, truncated, info = env.step(np.asarray(action)[0])
                total += float(reward)
                writer.append_data(env.render())
                if terminated or truncated:
                    break
        os.replace(temporary_video, video_file)
        success = bool(info.get("is_success", False))
        rows.append({"algorithm": args.algorithm, "task": args.task, "role": args.role,
                     "training_seed": args.seed, "evaluation_seed": seed,
                     "success": int(success), "return": total, "steps": step+1,
                     "final_error_m": final_task_error(args.task, info),
                     "failure_penalized_steps": step+1 if success else MAX_EPISODE_STEPS,
                     "mean_policy_inference_ms": float(np.mean(infer_times)),
                     "video_render_and_encoding_wall_clock_seconds": time.perf_counter() - episode_started,
                     "video_file": f"videos/seed_{seed}.mp4",
                     "case_rule": "fixed_seed" if seed in fixed_video_seeds else "every_final_failure"})
        # Commit each case so a later restart only repeats an interrupted clip.
        write_rows(progress_csv, rows)
        env.close()
    norm_env.close()
    write_rows(out_csv, rows)
    progress_csv.unlink(missing_ok=True)
    print(f"Recorded {len(rows)} fixed videos; {sum(not r['success'] for r in rows)} failures included", flush=True)


def record_ik_pid_videos(args):
    root = ROOT / "runs" / args.study / "residual" / args.task / "IK_PID"
    out_csv = root / "video_cases.csv"
    if out_csv.exists():
        print(f"IK/PID videos already complete; skipping: {out_csv}")
        return
    progress_csv = root / "video_cases.progress.csv"
    final_data = pd.read_csv(root / "final_episodes.csv")
    fixed_video_seeds = final_seed_set(args.study)[:10]
    failures = tuple(int(s) for s in final_data.loc[final_data.success == 0, "eval_seed"])
    seeds = tuple(dict.fromkeys((*fixed_video_seeds, *failures)))
    video_dir = root / "videos"; video_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for row in load_rows(progress_csv)
            if video_is_complete(root / row["video_file"])]
    known_seeds = {int(row["evaluation_seed"]) for row in rows}
    for seed in seeds:
        video_file = video_dir / f"seed_{seed}.mp4"
        if seed in known_seeds or not video_is_complete(video_file):
            continue
        evaluated = final_data.loc[final_data.eval_seed.astype(int) == seed].iloc[0]
        rows.append({"algorithm": "IK_PID", "task": args.task, "role": "reference",
                     "evaluation_seed": seed, "success": int(evaluated.success),
                     "return": float(evaluated["return"]), "steps": int(evaluated.steps),
                     "final_error_m": float(evaluated.final_error_m),
                     "failure_penalized_steps": int(evaluated.failure_penalized_steps),
                     "video_file": f"videos/seed_{seed}.mp4",
                     "case_rule": "fixed_seed" if seed in fixed_video_seeds else "every_final_failure"})
        known_seeds.add(seed)
    if rows:
        write_rows(progress_csv, rows)
    completed_seeds = {int(row["evaluation_seed"]) for row in rows}
    for seed in seeds:
        if seed in completed_seeds:
            continue
        episode_started = time.perf_counter()
        env = HybridResidualTaskEnv(task=args.task, gating="phase", render_mode="rgb_array",
                                   max_steps=MAX_EPISODE_STEPS, disturbance_std=0.008,
                                   enable_residual=True, enable_recovery=(args.task == "pick_and_place"))
        obs, info = env.reset(seed=seed); total = 0.0
        video_file = video_dir / f"seed_{seed}.mp4"
        temporary_video = video_dir / f"seed_{seed}.partial.mp4"
        with imageio.get_writer(temporary_video, fps=50, codec="libx264", quality=8) as writer:
            writer.append_data(env.render())
            for step in range(MAX_EPISODE_STEPS):
                obs, reward, terminated, truncated, info = env.step(np.zeros(7, dtype=np.float32))
                total += float(reward)
                writer.append_data(env.render())
                if terminated or truncated: break
        os.replace(temporary_video, video_file)
        success = bool(info.get("is_success", False))
        rows.append({"algorithm": "IK_PID", "task": args.task, "role": "reference",
                     "evaluation_seed": seed, "success": int(success), "return": total,
                     "steps": step+1, "final_error_m": final_task_error(args.task, info),
                     "failure_penalized_steps": step+1 if success else MAX_EPISODE_STEPS,
                     "video_file": f"videos/seed_{seed}.mp4",
                     "case_rule": "fixed_seed" if seed in fixed_video_seeds else "every_final_failure"})
        write_rows(progress_csv, rows)
        env.close()
    write_rows(out_csv, rows)
    progress_csv.unlink(missing_ok=True)
    print(f"IK/PID videos recorded: {len(rows)} cases, {sum(not r['success'] for r in rows)} failures", flush=True)


def evaluate_ik_pid(args):
    """Run the phase-waypoint IK/PID reference on the same held-out seeds."""
    root = ROOT / "runs" / args.study / "residual" / args.task / "IK_PID"
    output = root / "final_episodes.csv"
    seeds = final_seed_set(args.study)
    if output.exists():
        existing = pd.read_csv(output)
        if len(existing) == len(seeds) and set(existing.eval_seed.astype(int)) == set(seeds):
            print(f"IK/PID evaluation already complete; skipping: {output}")
            return
    rows = []
    for seed in seeds:
        episode_started = time.perf_counter()
        env = HybridResidualTaskEnv(
            task=args.task, gating="phase", max_steps=MAX_EPISODE_STEPS,
            disturbance_std=0.008, enable_residual=True,
            enable_recovery=(args.task == "pick_and_place"),
        )
        obs, info = env.reset(seed=seed)
        total = 0.0
        for step in range(MAX_EPISODE_STEPS):
            obs, reward, terminated, truncated, info = env.step(np.zeros(7, dtype=np.float32))
            total += float(reward)
            if terminated or truncated:
                break
        success = bool(info.get("is_success", False))
        rows.append({"algorithm": "IK_PID", "task": args.task, "role": "reference",
                     "train_seed": "none", "split": "final", "eval_seed": seed,
                     "success": int(success), "return": total, "steps": step+1,
                     "final_error_m": final_task_error(args.task, info),
                     "failure_penalized_steps": step+1 if success else MAX_EPISODE_STEPS,
                     "mean_policy_inference_ms": "",
                     "evaluation_episode_wall_clock_seconds": time.perf_counter() - episode_started})
        env.close()
    write_rows(output, rows)
    print(f"IK/PID reference complete: {sum(r['success'] for r in rows)}/{len(rows)}; {output}", flush=True)


def smoke(args):
    raw = DummyVecEnv([env_factory(args.task, args.seed + i, args.role) for i in range(N_ENVS)])
    env = VecNormalize(raw, norm_obs=True, norm_reward=False, clip_obs=10.0)
    model = make_model(args.algorithm, env, args.seed)
    env.seed(args.seed)
    obs = env.reset()
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, infos = env.step(action)
    print(json.dumps({"algorithm": args.algorithm, "task": args.task,
                      "role": args.role, "obs_shape": list(obs.shape),
                      "action_shape": list(action.shape), "step_ok": True}))
    env.close()


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "train", "eval", "video", "baseline", "baseline-video"))
    parser.add_argument("--study", choices=("pilot", "full"), default="full")
    parser.add_argument("--role", choices=("pure", "residual"), default="residual")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--algorithm", choices=tuple(ALGORITHMS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    add_asset_arguments(parser)
    args = parser.parse_args()
    ROOT = output_path(args.output_root)
    if (args.model or args.normalizer or args.checkpoint_root) and args.mode not in ("eval", "video"):
        parser.error("selected checkpoint paths require eval or video mode")
    if args.study == "full" and args.role != "residual":
        parser.error("This study is frozen for Residual RL only")
    if args.mode in ("smoke", "train", "eval", "video") and args.algorithm is None:
        parser.error(f"--algorithm is required for {args.mode}")
    if args.mode == "smoke":
        smoke(args)
    elif args.mode == "train":
        train(args)
    elif args.mode == "eval":
        evaluate(args)
    elif args.mode == "video":
        record_videos(args)
    elif args.mode == "baseline-video":
        record_ik_pid_videos(args)
    else:
        evaluate_ik_pid(args)


if __name__ == "__main__":
    main()
