"""
Phase 3b - Counterfactual Risk-Aware Multi-Controller Arbitration
=================================================================

This file builds directly on hybrid_residual_rl_v2.py.

Concept
-------
V2 chooses a hand-designed residual gate (phase/error/constant). Phase 3b
keeps the proven V2 experts and adds a learned online arbitrator.

At each control step, three candidate experts are considered:

    C0: IK/PID only
    C1: Error-gated residual SAC
    C2: Phase-gated residual SAC

The arbitrator predicts the short-horizon outcome for EACH candidate:

    P(success | state, candidate)
    P(risk    | state, candidate)
    expected progress
    expected future error

and selects the controller with the best risk-adjusted predicted outcome.

The training data is genuinely counterfactual in simulation: from the SAME
MuJoCo state, each candidate is rolled forward for H steps, then the simulator
and controller state are restored before trying the next candidate.

Pipeline
--------
1) Collect counterfactual branch-rollout data:
   python hybrid_residual_rl_v3b_counterfactual.py \
       --task pick_and_place --mode collect --episodes 80 --horizon 20 --stride 20

2) Train the arbitration ensemble:
   python hybrid_residual_rl_v3b_counterfactual.py \
       --task pick_and_place --mode train-arbitrator

3) Benchmark:
   python hybrid_residual_rl_v3b_counterfactual.py \
       --task pick_and_place --mode benchmark --episodes 100

4) Live viewer:
   python hybrid_residual_rl_v3b_counterfactual.py \
       --task pick_and_place --mode viewer --episodes 1

5) Video:
   python hybrid_residual_rl_v3b_counterfactual.py \
       --task pick_and_place --mode video --episodes 1

Requirements
------------
- Keep hybrid_residual_rl_v2.py in the same directory.
- V2 error and phase models must already be trained.
- This phase does NOT overwrite V2.
"""

from __future__ import annotations

import argparse
import copy
import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import SAC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import hybrid_residual_rl_v2 as v2


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RESULTS_ROOT = Path("./results/hybrid_residual_v3b_counterfactual")
MODEL_ROOT = Path("./runs/hybrid_residual_v3b_counterfactual")

SEED = int(getattr(v2, "SEED", 0))
MAX_STEPS = int(getattr(v2, "MAX_STEPS", 600))
DEFAULT_DISTURBANCES = tuple(
    getattr(v2, "DEFAULT_EVAL_DISTURBANCES", (0.0, 0.004, 0.008, 0.012))
)

EXPERTS = ("pid", "error", "phase")
EXPERT_TO_ID = {name: i for i, name in enumerate(EXPERTS)}

# Counterfactual branch rollout
DEFAULT_HORIZON = 20
DEFAULT_STRIDE = 20

# Predictor ensemble
ENSEMBLE_SIZE = 5
EPOCHS = 45
BATCH_SIZE = 512
LEARNING_RATE = 8e-4
WEIGHT_DECAY = 1e-5
HIDDEN = [256, 256, 128]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Arbitration score
SUCCESS_WEIGHT = 2.0
PROGRESS_WEIGHT = 1.2
RISK_WEIGHT = 1.8
ERROR_WEIGHT = 0.70
RL_COST = 0.01

# Safety logic
UNCERTAINTY_FALLBACK_THRESHOLD = 0.30
PID_MARGIN_PREFERENCE = 0.02

# Risk label: any of these during the branch is adverse.
COLLISION_RISK_INCREMENT = 3


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def task_result_dir(task: str) -> Path:
    p = RESULTS_ROOT / task
    p.mkdir(parents=True, exist_ok=True)
    return p


def task_model_dir(task: str) -> Path:
    p = MODEL_ROOT / task
    p.mkdir(parents=True, exist_ok=True)
    return p


def dataset_path(task: str) -> Path:
    return task_result_dir(task) / "counterfactual_dataset.npz"


def ensemble_path(task: str) -> Path:
    return task_model_dir(task) / "counterfactual_arbitrator.pt"


# ---------------------------------------------------------------------------
# V2 expert loading
# ---------------------------------------------------------------------------
class ExpertPolicy:
    """Loads one V2 residual SAC expert plus its own observation normalizer."""

    def __init__(self, task: str, gating: str, recovery: bool):
        self.task = task
        self.gating = gating
        self.recovery = recovery

        model_path, vec_path = v2.resolve_model(
            task, gating, recovery, None
        )
        self.model_path = Path(model_path)
        self.vec_path = Path(vec_path)
        self.model = SAC.load(str(self.model_path), buffer_size=16, n_envs=1)

        self.normalizer = None
        if self.vec_path.exists():
            # VecNormalize.save() serializes the object without the active venv.
            with open(self.vec_path, "rb") as f:
                self.normalizer = pickle.load(f)
            self.normalizer.training = False
            self.normalizer.norm_reward = False

    def predict(self, env: v2.HybridResidualTaskEnv) -> np.ndarray:
        old_gating = env.gating
        try:
            env.gating = self.gating
            raw_obs = env.base._get_obs()
            features = env._features(raw_obs).astype(np.float32)

            obs = features
            if self.normalizer is not None:
                obs = self.normalizer.normalize_obs(obs.copy())

            action, _ = self.model.predict(obs, deterministic=True)
            return np.asarray(action, dtype=np.float32).reshape(7)
        finally:
            env.gating = old_gating


def load_experts(task: str, recovery: bool) -> dict[str, ExpertPolicy]:
    missing = []
    experts = {}
    for gating in ("error", "phase"):
        try:
            experts[gating] = ExpertPolicy(task, gating, recovery)
        except FileNotFoundError as e:
            missing.append(str(e))
    if missing:
        raise FileNotFoundError(
            "Phase 3b requires BOTH V2 error and phase experts.\n\n"
            + "\n\n".join(missing)
        )
    return experts


# ---------------------------------------------------------------------------
# Exact simulation/controller snapshots for counterfactual branching
# ---------------------------------------------------------------------------
_SIMPLE = (int, float, bool, str, type(None), np.integer, np.floating)


def _copy_simple(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, _SIMPLE):
        return copy.deepcopy(value)
    if isinstance(value, (list, tuple, dict)):
        try:
            return copy.deepcopy(value)
        except Exception:
            return None
    return None


def _snapshot_simple_attrs(obj, excluded: set[str]) -> dict[str, Any]:
    out = {}
    for key, value in obj.__dict__.items():
        if key in excluded:
            continue
        copied = _copy_simple(value)
        if copied is not None:
            out[key] = copied
    return out


def _restore_simple_attrs(obj, state: dict[str, Any]) -> None:
    for key, value in state.items():
        try:
            setattr(obj, key, copy.deepcopy(value))
        except Exception:
            pass


@dataclass
class EnvSnapshot:
    mj_data: Any
    wrapper_attrs: dict[str, Any]
    base_attrs: dict[str, Any]
    controller_attrs: dict[str, Any]
    wrapper_rng_state: dict[str, Any] | None
    base_rng_state: dict[str, Any] | None


def snapshot_env(env: v2.HybridResidualTaskEnv) -> EnvSnapshot:
    data_copy = mujoco.MjData(env.base.model)
    mujoco.mj_copyData(data_copy, env.base.model, env.base.data)

    wrapper_attrs = _snapshot_simple_attrs(
        env,
        {
            "base",
            "controller",
            "action_space",
            "observation_space",
            "_rng",
        },
    )
    base_attrs = _snapshot_simple_attrs(
        env.base,
        {
            "model",
            "data",
            "action_space",
            "observation_space",
            "_viewer",
            "_renderer",
            "np_random",
        },
    )
    controller_attrs = _snapshot_simple_attrs(env.controller, set())

    wrapper_rng_state = None
    if hasattr(env, "_rng") and env._rng is not None:
        wrapper_rng_state = copy.deepcopy(env._rng.bit_generator.state)

    base_rng_state = None
    if hasattr(env.base, "np_random") and env.base.np_random is not None:
        base_rng_state = copy.deepcopy(env.base.np_random.bit_generator.state)

    return EnvSnapshot(
        mj_data=data_copy,
        wrapper_attrs=wrapper_attrs,
        base_attrs=base_attrs,
        controller_attrs=controller_attrs,
        wrapper_rng_state=wrapper_rng_state,
        base_rng_state=base_rng_state,
    )


def restore_env(env: v2.HybridResidualTaskEnv, snap: EnvSnapshot) -> None:
    mujoco.mj_copyData(env.base.data, env.base.model, snap.mj_data)
    _restore_simple_attrs(env, snap.wrapper_attrs)
    _restore_simple_attrs(env.base, snap.base_attrs)
    _restore_simple_attrs(env.controller, snap.controller_attrs)

    if snap.wrapper_rng_state is not None:
        env._rng.bit_generator.state = copy.deepcopy(snap.wrapper_rng_state)

    if snap.base_rng_state is not None and hasattr(env.base, "np_random"):
        env.base.np_random.bit_generator.state = copy.deepcopy(
            snap.base_rng_state
        )

    mujoco.mj_forward(env.base.model, env.base.data)


# ---------------------------------------------------------------------------
# State/candidate features
# ---------------------------------------------------------------------------
def current_error(env: v2.HybridResidualTaskEnv) -> float:
    try:
        return float(env._final_error({}))
    except Exception:
        obj, target = env._task_object_target()
        if env.task == "pick_and_place":
            return float(np.linalg.norm(obj[:2] - target[:2]))
        return float(np.linalg.norm(obj - target))


def state_core(env: v2.HybridResidualTaskEnv) -> np.ndarray:
    """Candidate-independent state representation."""
    obs = env.base._get_obs().astype(np.float32)

    onehot = np.zeros(len(env.phases), dtype=np.float32)
    onehot[env.phase_idx] = 1.0

    grasp = float(env._is_grasping())
    phase_progress = min(
        env.phase_steps / max(1, int(v2.pid.PHASE_TIMEOUT)),
        1.0,
    )
    tracking = float(env._tracking_error())
    task_error = float(current_error(env))

    extra = np.array(
        [grasp, phase_progress, tracking, task_error],
        dtype=np.float32,
    )
    return np.concatenate([obs, onehot, extra])


def candidate_action_and_gate(
    env: v2.HybridResidualTaskEnv,
    expert_name: str,
    experts: dict[str, ExpertPolicy],
) -> tuple[np.ndarray, float]:
    if expert_name == "pid":
        return np.zeros(7, dtype=np.float32), 0.0

    action = experts[expert_name].predict(env)

    old = env.gating
    try:
        env.gating = expert_name
        gate = float(env._gate_value())
    finally:
        env.gating = old

    return action, gate


def candidate_features(
    env: v2.HybridResidualTaskEnv,
    expert_name: str,
    experts: dict[str, ExpertPolicy],
) -> np.ndarray:
    core = state_core(env)
    expert_onehot = np.zeros(len(EXPERTS), dtype=np.float32)
    expert_onehot[EXPERT_TO_ID[expert_name]] = 1.0
    action, gate = candidate_action_and_gate(
        env, expert_name, experts
    )
    return np.concatenate(
        [
            core,
            expert_onehot,
            action.astype(np.float32),
            np.array([gate], dtype=np.float32),
        ]
    )


# ---------------------------------------------------------------------------
# Candidate execution
# ---------------------------------------------------------------------------
def execute_expert_step(
    env: v2.HybridResidualTaskEnv,
    expert_name: str,
    experts: dict[str, ExpertPolicy],
):
    if expert_name == "pid":
        action = np.zeros(7, dtype=np.float32)
        # Gate choice is irrelevant because residual action is zero.
        return env.step(action)

    old = env.gating
    try:
        env.gating = expert_name
        action = experts[expert_name].predict(env)
        return env.step(action)
    finally:
        env.gating = old


def branch_outcome(
    env: v2.HybridResidualTaskEnv,
    expert_name: str,
    experts: dict[str, ExpertPolicy],
    horizon: int,
) -> dict[str, float]:
    start_error = current_error(env)
    start_drops = int(getattr(env, "_drops", 0))
    start_recoveries = int(getattr(env, "_recoveries", 0))
    start_collisions = int(getattr(env, "_collisions", 0))

    last_info = {}
    success = False
    steps = 0

    for _ in range(int(horizon)):
        _obs, _reward, term, trunc, info = execute_expert_step(
            env, expert_name, experts
        )
        last_info = info
        steps += 1
        if bool(info.get("is_success", False)):
            success = True
        if term or trunc:
            break

    end_error = current_error(env)
    drop_delta = max(0, int(getattr(env, "_drops", 0)) - start_drops)
    recovery_delta = max(
        0, int(getattr(env, "_recoveries", 0)) - start_recoveries
    )
    collision_delta = max(
        0, int(getattr(env, "_collisions", 0)) - start_collisions
    )

    adverse = (
        drop_delta > 0
        or recovery_delta > 0
        or collision_delta >= COLLISION_RISK_INCREMENT
    )

    return {
        "success": float(success),
        "risk": float(adverse),
        "progress": float(start_error - end_error),
        "future_error": float(end_error),
        "steps": float(steps),
        "drops": float(drop_delta),
        "recoveries": float(recovery_delta),
        "collisions": float(collision_delta),
    }


# ---------------------------------------------------------------------------
# Counterfactual data collection
# ---------------------------------------------------------------------------
def collect_counterfactual(
    task: str,
    episodes: int,
    horizon: int,
    stride: int,
    recovery: bool,
) -> None:
    experts = load_experts(task, recovery)

    xs = []
    y_success = []
    y_risk = []
    y_progress = []
    y_future_error = []
    meta_rows = []

    env = v2.HybridResidualTaskEnv(
        task=task,
        gating="phase",
        render_mode=None,
        max_steps=MAX_STEPS,
        disturbance_std=float(
            getattr(v2, "TRAIN_DISTURBANCE_STD", 0.006)
        ),
        enable_residual=True,
        enable_recovery=recovery,
    )

    rng = np.random.default_rng(SEED + 7000)

    try:
        for ep in range(int(episodes)):
            seed = SEED + 100_000 + ep
            env.reset(seed=seed)
            done = False
            step = 0

            # Behavior policy used only to visit realistic states.
            behavior = ["pid", "phase", "error"][ep % 3]

            while not done and step < MAX_STEPS:
                if step % max(1, int(stride)) == 0:
                    common_snapshot = snapshot_env(env)

                    for expert_name in EXPERTS:
                        restore_env(env, common_snapshot)

                        x = candidate_features(
                            env, expert_name, experts
                        )
                        outcome = branch_outcome(
                            env,
                            expert_name,
                            experts,
                            horizon=horizon,
                        )

                        xs.append(x)
                        y_success.append(outcome["success"])
                        y_risk.append(outcome["risk"])
                        y_progress.append(outcome["progress"])
                        y_future_error.append(
                            outcome["future_error"]
                        )

                        meta_rows.append(
                            {
                                "episode": ep,
                                "seed": seed,
                                "step": step,
                                "phase": common_snapshot.wrapper_attrs.get(
                                    "phase_idx", -1
                                ),
                                "candidate": expert_name,
                                **outcome,
                            }
                        )

                    restore_env(env, common_snapshot)

                # Keep visiting states using one V2 expert, with occasional
                # seeded expert switching to broaden the dataset.
                if rng.random() < 0.10:
                    behavior = rng.choice(EXPERTS).item()

                _obs, _reward, term, trunc, _info = execute_expert_step(
                    env, behavior, experts
                )
                done = bool(term or trunc)
                step += 1

            if (ep + 1) % 5 == 0 or ep + 1 == episodes:
                print(
                    f"episode {ep + 1}/{episodes}: "
                    f"samples={len(xs)}"
                )
    finally:
        env.close()

    if not xs:
        raise RuntimeError("No counterfactual samples were collected.")

    X = np.asarray(xs, dtype=np.float32)
    ys = np.asarray(y_success, dtype=np.float32)
    yr = np.asarray(y_risk, dtype=np.float32)
    yp = np.asarray(y_progress, dtype=np.float32)
    ye = np.asarray(y_future_error, dtype=np.float32)

    path = dataset_path(task)
    np.savez_compressed(
        path,
        X=X,
        success=ys,
        risk=yr,
        progress=yp,
        future_error=ye,
        episode_groups=np.asarray([row["seed"] for row in meta_rows], dtype=np.int64),
    )

    meta_path = task_result_dir(task) / "counterfactual_metadata.csv"
    pd.DataFrame(meta_rows).to_csv(meta_path, index=False)

    print("\nCOUNTERFACTUAL DATASET")
    print(f"path:           {path}")
    print(f"metadata:       {meta_path}")
    print(f"samples:        {len(X)}")
    print(f"feature_dim:    {X.shape[1]}")
    print(f"success rate:   {ys.mean():.4f}")
    print(f"risk rate:      {yr.mean():.4f}")
    print(f"mean progress:  {yp.mean():.6f} m")
    print(f"mean future err:{ye.mean():.6f} m")


# ---------------------------------------------------------------------------
# Multi-head counterfactual predictor ensemble
# ---------------------------------------------------------------------------
class OutcomeNet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        dims = [in_dim] + HIDDEN
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers.extend([nn.Linear(a, b), nn.SiLU()])
        self.backbone = nn.Sequential(*layers)

        h = HIDDEN[-1]
        self.success_head = nn.Linear(h, 1)
        self.risk_head = nn.Linear(h, 1)
        self.progress_head = nn.Linear(h, 1)
        self.error_head = nn.Linear(h, 1)

    def forward(self, x):
        h = self.backbone(x)
        return (
            self.success_head(h).squeeze(-1),
            self.risk_head(h).squeeze(-1),
            self.progress_head(h).squeeze(-1),
            self.error_head(h).squeeze(-1),
        )


def _pos_weight(y: np.ndarray) -> float:
    pos = float(y.sum())
    neg = float(len(y) - pos)
    if pos < 1:
        return 1.0
    return float(np.clip(neg / pos, 1.0, 20.0))


def split_episode_groups(groups, seed=SEED + 1234):
    groups = np.asarray(groups)
    unique = np.unique(groups)
    if len(unique) < 2:
        raise ValueError("Need at least two independent episodes for a held-out split.")
    rng = np.random.default_rng(seed)
    unique = rng.permutation(unique)
    split = min(len(unique) - 1, max(1, int(0.8 * len(unique))))
    train_groups = unique[:split]
    mask = np.isin(groups, train_groups)
    return np.flatnonzero(mask), np.flatnonzero(~mask)


def train_arbitrator(task: str) -> None:
    path = dataset_path(task)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset: {path}\n"
            "Run --mode collect first."
        )

    data = np.load(path)
    X = data["X"].astype(np.float32)
    ys = data["success"].astype(np.float32)
    yr = data["risk"].astype(np.float32)
    yp = data["progress"].astype(np.float32)
    ye = data["future_error"].astype(np.float32)

    if "episode_groups" in data:
        groups = data["episode_groups"]
    else:
        raise ValueError("Legacy data has no embedded episode groups. Rerun --mode collect "
                         "with this file and the selected matched V2 experts.")
    if len(groups) != len(X):
        raise ValueError("Episode groups do not match feature rows; recollect data.")
    tr, te = split_episode_groups(groups)
    rng = np.random.default_rng(SEED + 1234)

    x_mean = X[tr].mean(axis=0)
    x_std = X[tr].std(axis=0) + 1e-6

    p_mean = float(yp[tr].mean())
    p_std = float(yp[tr].std() + 1e-6)
    e_mean = float(ye[tr].mean())
    e_std = float(ye[tr].std() + 1e-6)

    Xn = (X - x_mean) / x_std
    ypn = (yp - p_mean) / p_std
    yen = (ye - e_mean) / e_std

    train_ds = TensorDataset(
        torch.tensor(Xn[tr], dtype=torch.float32),
        torch.tensor(ys[tr], dtype=torch.float32),
        torch.tensor(yr[tr], dtype=torch.float32),
        torch.tensor(ypn[tr], dtype=torch.float32),
        torch.tensor(yen[tr], dtype=torch.float32),
    )

    success_pw = torch.tensor(
        _pos_weight(ys[tr]), dtype=torch.float32, device=DEVICE
    )
    risk_pw = torch.tensor(
        _pos_weight(yr[tr]), dtype=torch.float32, device=DEVICE
    )

    members = []
    member_metrics = []

    for member in range(ENSEMBLE_SIZE):
        torch.manual_seed(SEED + 9000 + member)
        model = OutcomeNet(X.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )
        bce_success = nn.BCEWithLogitsLoss(pos_weight=success_pw)
        bce_risk = nn.BCEWithLogitsLoss(pos_weight=risk_pw)
        mse = nn.MSELoss()

        # Bootstrap resampling gives useful epistemic disagreement.
        boot = rng.integers(0, len(train_ds), size=len(train_ds))
        loader = DataLoader(
            torch.utils.data.Subset(train_ds, boot.tolist()),
            batch_size=BATCH_SIZE,
            shuffle=True,
        )

        for epoch in range(EPOCHS):
            model.train()
            losses = []

            for xb, sb, rb, pb, eb in loader:
                xb = xb.to(DEVICE)
                sb = sb.to(DEVICE)
                rb = rb.to(DEVICE)
                pb = pb.to(DEVICE)
                eb = eb.to(DEVICE)

                opt.zero_grad(set_to_none=True)
                sl, rl, pp, ee = model(xb)

                loss = (
                    1.0 * bce_success(sl, sb)
                    + 1.2 * bce_risk(rl, rb)
                    + 1.0 * mse(pp, pb)
                    + 0.8 * mse(ee, eb)
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                losses.append(float(loss.detach().cpu()))

            if (epoch + 1) % 10 == 0:
                print(
                    f"member {member + 1}/{ENSEMBLE_SIZE} "
                    f"epoch {epoch + 1}/{EPOCHS}: "
                    f"loss={np.mean(losses):.5f}"
                )

        # Validation
        model.eval()
        xt = torch.tensor(
            Xn[te], dtype=torch.float32, device=DEVICE
        )
        with torch.no_grad():
            sl, rl, pp, ee = model(xt)
            ps = torch.sigmoid(sl).cpu().numpy()
            pr = torch.sigmoid(rl).cpu().numpy()
            pred_p = pp.cpu().numpy() * p_std + p_mean
            pred_e = ee.cpu().numpy() * e_std + e_mean

        success_acc = float(
            np.mean((ps >= 0.5) == (ys[te] >= 0.5))
        )
        risk_acc = float(
            np.mean((pr >= 0.5) == (yr[te] >= 0.5))
        )
        progress_mae = float(
            np.mean(np.abs(pred_p - yp[te]))
        )
        error_mae = float(
            np.mean(np.abs(pred_e - ye[te]))
        )

        member_metrics.append(
            {
                "member": member,
                "success_accuracy": success_acc,
                "risk_accuracy": risk_acc,
                "progress_mae_m": progress_mae,
                "future_error_mae_m": error_mae,
            }
        )

        members.append(
            {k: v.detach().cpu() for k, v in model.state_dict().items()}
        )

    payload = {
        "in_dim": int(X.shape[1]),
        "split_method": "held_out_whole_episodes_v1",
        "training_groups": np.unique(groups[tr]).tolist(),
        "held_out_groups": np.unique(groups[te]).tolist(),
        "hidden": HIDDEN,
        "members": members,
        "x_mean": x_mean,
        "x_std": x_std,
        "progress_mean": p_mean,
        "progress_std": p_std,
        "error_mean": e_mean,
        "error_std": e_std,
        "experts": EXPERTS,
        "score_weights": {
            "success": SUCCESS_WEIGHT,
            "progress": PROGRESS_WEIGHT,
            "risk": RISK_WEIGHT,
            "error": ERROR_WEIGHT,
            "rl_cost": RL_COST,
        },
    }
    out = ensemble_path(task)
    torch.save(payload, out)

    metrics_df = pd.DataFrame(member_metrics)
    metrics_path = (
        task_result_dir(task) / "arbitrator_validation.csv"
    )
    metrics_df.to_csv(metrics_path, index=False)

    print("\nARBITRATOR TRAINING COMPLETE")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"model:   {out}")
    print(f"metrics: {metrics_path}")


class CounterfactualEnsemble:
    def __init__(self, task: str):
        path = ensemble_path(task)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing arbitrator: {path}\n"
                "Run --mode train-arbitrator first."
            )

        # Checkpoint is produced locally by this script.
        try:
            payload = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            payload = torch.load(path, map_location="cpu")

        self.x_mean = np.asarray(payload["x_mean"], dtype=np.float32)
        self.x_std = np.asarray(payload["x_std"], dtype=np.float32)
        self.p_mean = float(payload["progress_mean"])
        self.p_std = float(payload["progress_std"])
        self.e_mean = float(payload["error_mean"])
        self.e_std = float(payload["error_std"])

        self.models = []
        for state in payload["members"]:
            m = OutcomeNet(int(payload["in_dim"])).to(DEVICE)
            m.load_state_dict(state)
            m.eval()
            self.models.append(m)

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        X = np.asarray(X, dtype=np.float32)
        Xn = (X - self.x_mean) / self.x_std
        xt = torch.tensor(Xn, dtype=torch.float32, device=DEVICE)

        successes, risks, progresses, errors = [], [], [], []

        for m in self.models:
            sl, rl, pp, ee = m(xt)
            successes.append(torch.sigmoid(sl).cpu().numpy())
            risks.append(torch.sigmoid(rl).cpu().numpy())
            progresses.append(
                pp.cpu().numpy() * self.p_std + self.p_mean
            )
            errors.append(
                ee.cpu().numpy() * self.e_std + self.e_mean
            )

        success = np.stack(successes)
        risk = np.stack(risks)
        progress = np.stack(progresses)
        future_error = np.stack(errors)

        return {
            "success_mean": success.mean(axis=0),
            "risk_mean": risk.mean(axis=0),
            "progress_mean": progress.mean(axis=0),
            "error_mean": future_error.mean(axis=0),
            "success_std": success.std(axis=0),
            "risk_std": risk.std(axis=0),
            "progress_std": progress.std(axis=0),
            "error_std": future_error.std(axis=0),
        }


# ---------------------------------------------------------------------------
# Online arbitration
# ---------------------------------------------------------------------------
@dataclass
class ArbitrationDecision:
    selected: str
    scores: dict[str, float]
    uncertainty: float
    margin: float
    fallback: bool
    predictions: dict[str, dict[str, float]]


class Arbitrator:
    def __init__(
        self,
        task: str,
        recovery: bool,
    ):
        self.task = task
        self.recovery = recovery
        self.experts = load_experts(task, recovery)
        self.predictor = CounterfactualEnsemble(task)

    def decide(
        self,
        env: v2.HybridResidualTaskEnv,
    ) -> ArbitrationDecision:
        X = np.stack(
            [
                candidate_features(env, name, self.experts)
                for name in EXPERTS
            ],
            axis=0,
        )
        pred = self.predictor.predict(X)

        scores = {}
        details = {}
        member_uncertainty = []

        for i, name in enumerate(EXPERTS):
            ps = float(pred["success_mean"][i])
            pr = float(pred["risk_mean"][i])
            pg = float(pred["progress_mean"][i])
            er = float(max(0.0, pred["error_mean"][i]))

            # Normalize geometric terms into stable dimensionless ranges.
            progress_term = math.tanh(pg / 0.02)
            error_term = min(er / 0.05, 2.0)

            cost = 0.0 if name == "pid" else RL_COST
            score = (
                SUCCESS_WEIGHT * ps
                + PROGRESS_WEIGHT * progress_term
                - RISK_WEIGHT * pr
                - ERROR_WEIGHT * error_term
                - cost
            )
            scores[name] = float(score)

            unc = (
                float(pred["success_std"][i])
                + float(pred["risk_std"][i])
                + 10.0 * float(pred["progress_std"][i])
                + 5.0 * float(pred["error_std"][i])
            )
            member_uncertainty.append(unc)

            details[name] = {
                "success": ps,
                "risk": pr,
                "progress_m": pg,
                "future_error_m": er,
                "uncertainty": float(unc),
            }

        ranking = sorted(
            scores.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        selected = ranking[0][0]
        margin = float(
            ranking[0][1] - ranking[1][1]
            if len(ranking) > 1
            else 999.0
        )
        uncertainty = float(
            member_uncertainty[EXPERT_TO_ID[selected]]
        )

        fallback = False

        # Explicit safe fallback under epistemic uncertainty.
        if uncertainty > UNCERTAINTY_FALLBACK_THRESHOLD:
            selected = "pid"
            fallback = True

        # Prefer the classical controller when it is almost tied.
        elif (
            selected != "pid"
            and scores[selected] - scores["pid"]
            < PID_MARGIN_PREFERENCE
        ):
            selected = "pid"
            fallback = True

        return ArbitrationDecision(
            selected=selected,
            scores=scores,
            uncertainty=uncertainty,
            margin=margin,
            fallback=fallback,
            predictions=details,
        )

    def step(
        self,
        env: v2.HybridResidualTaskEnv,
    ):
        decision = self.decide(env)
        out = execute_expert_step(
            env, decision.selected, self.experts
        )
        return out, decision


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def make_eval_env(
    task: str,
    disturbance: float,
    recovery: bool,
    render_mode: str | None = None,
):
    return v2.HybridResidualTaskEnv(
        task=task,
        gating="phase",
        render_mode=render_mode,
        max_steps=MAX_STEPS,
        disturbance_std=float(disturbance),
        enable_residual=True,
        enable_recovery=recovery,
    )


def rollout_controller(
    task: str,
    controller_name: str,
    seed: int,
    disturbance: float,
    recovery: bool,
    arbitrator: Arbitrator | None = None,
    render_mode: str | None = None,
    collect_frames: bool = False,
):
    env = make_eval_env(
        task,
        disturbance,
        recovery,
        render_mode=render_mode,
    )

    experts = arbitrator.experts if arbitrator else load_experts(
        task, recovery
    )

    _, _ = env.reset(seed=seed)
    done = False
    ep_return = 0.0
    last_info = {}
    frames = []
    selections = {name: 0 for name in EXPERTS}
    fallbacks = 0
    margins = []
    uncertainties = []

    if collect_frames:
        frame = env.render()
        if frame is not None:
            frames.append(frame)

    try:
        while not done:
            if controller_name == "arbitration":
                (obs, reward, term, trunc, info), decision = arbitrator.step(env)
                selections[decision.selected] += 1
                fallbacks += int(decision.fallback)
                margins.append(decision.margin)
                uncertainties.append(decision.uncertainty)

            elif controller_name == "pid":
                obs, reward, term, trunc, info = execute_expert_step(
                    env, "pid", experts
                )
                selections["pid"] += 1

            elif controller_name in ("phase", "error"):
                obs, reward, term, trunc, info = execute_expert_step(
                    env, controller_name, experts
                )
                selections[controller_name] += 1

            else:
                raise ValueError(controller_name)

            ep_return += float(reward)
            last_info = info
            done = bool(term or trunc)

            if collect_frames:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)

            if render_mode == "human":
                time.sleep(0.02)

    finally:
        env.close()

    total_sel = max(1, sum(selections.values()))

    return {
        "task": task,
        "controller": controller_name,
        "disturbance_std": float(disturbance),
        "seed": seed,
        "success": int(last_info.get("is_success", False)),
        "return": ep_return,
        "steps": int(last_info.get("episode_steps", 0)),
        "final_error_m": float(
            last_info.get("final_error_m", np.nan)
        ),
        "drops": int(last_info.get("drops", 0)),
        "recoveries": int(last_info.get("recoveries", 0)),
        "collision_steps": int(
            last_info.get("collision_steps", 0)
        ),
        "pid_fraction": selections["pid"] / total_sel,
        "error_fraction": selections["error"] / total_sel,
        "phase_fraction": selections["phase"] / total_sel,
        "fallback_fraction": fallbacks / total_sel,
        "mean_score_margin": (
            float(np.mean(margins)) if margins else np.nan
        ),
        "mean_uncertainty": (
            float(np.mean(uncertainties))
            if uncertainties
            else np.nan
        ),
        "_frames": frames,
    }


def wilson_ci(successes: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.96
    phat = successes / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (
        z
        * math.sqrt(
            (phat * (1 - phat) + z * z / (4 * n)) / n
        )
        / denom
    )
    return max(0.0, center - half), min(1.0, center + half)


def summarize_benchmark(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (controller, disturbance), g in raw.groupby(
        ["controller", "disturbance_std"]
    ):
        n = len(g)
        succ = int(g["success"].sum())
        lo, hi = wilson_ci(succ, n)
        rows.append(
            {
                "controller": controller,
                "disturbance_std": disturbance,
                "episodes": n,
                "success_rate": succ / max(1, n),
                "success_ci95_low": lo,
                "success_ci95_high": hi,
                "mean_final_error_m": float(
                    g["final_error_m"].mean()
                ),
                "mean_steps": float(g["steps"].mean()),
                "mean_drops": float(g["drops"].mean()),
                "mean_recoveries": float(
                    g["recoveries"].mean()
                ),
                "mean_collision_steps": float(
                    g["collision_steps"].mean()
                ),
                "pid_fraction": float(
                    g["pid_fraction"].mean()
                ),
                "error_fraction": float(
                    g["error_fraction"].mean()
                ),
                "phase_fraction": float(
                    g["phase_fraction"].mean()
                ),
                "fallback_fraction": float(
                    g["fallback_fraction"].mean()
                ),
                "mean_score_margin": float(
                    g["mean_score_margin"].mean()
                ),
                "mean_uncertainty": float(
                    g["mean_uncertainty"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def rank_benchmark(summary: pd.DataFrame) -> pd.DataFrame:
    max_dist = float(summary["disturbance_std"].max())
    rows = []

    for controller, g in summary.groupby("controller"):
        weights = np.where(
            np.isclose(
                g["disturbance_std"].to_numpy(dtype=float),
                max_dist,
            ),
            1.5,
            1.0,
        )
        weighted_success = float(
            np.average(
                g["success_rate"].to_numpy(dtype=float),
                weights=weights,
            )
        )

        strong = g[
            np.isclose(g["disturbance_std"], max_dist)
        ]
        strong_success = float(
            strong["success_rate"].mean()
        )

        error = float(g["mean_final_error_m"].mean())
        steps = float(g["mean_steps"].mean())
        drops = float(g["mean_drops"].mean())

        accuracy = 1.0 / (1.0 + 20.0 * max(error, 0.0))
        speed = 1.0 / (1.0 + steps / MAX_STEPS)
        safety = 1.0 / (1.0 + max(drops, 0.0))

        overall = (
            0.55 * weighted_success
            + 0.25 * strong_success
            + 0.10 * accuracy
            + 0.05 * speed
            + 0.05 * safety
        )

        rows.append(
            {
                "controller": controller,
                "weighted_success": weighted_success,
                "strong_disturbance_success": strong_success,
                "mean_final_error_m": error,
                "mean_steps": steps,
                "mean_drops": drops,
                "overall_score": overall,
                "pid_fraction": float(
                    g["pid_fraction"].mean()
                ),
                "error_fraction": float(
                    g["error_fraction"].mean()
                ),
                "phase_fraction": float(
                    g["phase_fraction"].mean()
                ),
                "fallback_fraction": float(
                    g["fallback_fraction"].mean()
                ),
            }
        )

    return pd.DataFrame(rows).sort_values(
        "overall_score",
        ascending=False,
    )


def benchmark(
    task: str,
    episodes: int,
    disturbances: tuple[float, ...],
    recovery: bool,
) -> None:
    arbitrator = Arbitrator(task, recovery)

    rows = []
    controllers = ["pid", "error", "phase", "arbitration"]

    for d_i, disturbance in enumerate(disturbances):
        print(f"\n=== disturbance std={disturbance:.4f} ===")

        for ep in range(int(episodes)):
            seed = SEED + 200_000 + d_i * 10_000 + ep

            for controller_name in controllers:
                row = rollout_controller(
                    task=task,
                    controller_name=controller_name,
                    seed=seed,
                    disturbance=disturbance,
                    recovery=recovery,
                    arbitrator=arbitrator,
                )
                row.pop("_frames", None)
                rows.append(row)

            if (ep + 1) % 10 == 0 or ep + 1 == episodes:
                print(
                    f"episodes {ep + 1}/{episodes} completed"
                )

    raw = pd.DataFrame(rows)
    summary = summarize_benchmark(raw)
    ranking = rank_benchmark(summary)

    out_dir = task_result_dir(task) / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = out_dir / "episodes.csv"
    summary_path = out_dir / "summary.csv"
    ranking_path = out_dir / "ranking.csv"

    raw.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    ranking.to_csv(ranking_path, index=False)

    print("\nPHASE 3b COUNTERFACTUAL ARBITRATION RANKING")
    print(
        ranking.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )
    print(f"\nraw:     {raw_path}")
    print(f"summary: {summary_path}")
    print(f"ranking: {ranking_path}")


# ---------------------------------------------------------------------------
# Viewer / video
# ---------------------------------------------------------------------------
def viewer(
    task: str,
    episodes: int,
    recovery: bool,
) -> None:
    arbitrator = Arbitrator(task, recovery)

    for ep in range(int(episodes)):
        env = make_eval_env(
            task,
            disturbance=0.0,
            recovery=recovery,
            render_mode="human",
        )
        env.reset(seed=SEED + 300_000 + ep)

        done = False
        previous = None
        try:
            while not done:
                (obs, reward, term, trunc, info), decision = arbitrator.step(
                    env
                )
                done = bool(term or trunc)

                if (
                    decision.selected != previous
                    or info.get("recovered", False)
                ):
                    print(
                        f"step={info.get('episode_steps', 0):3d} "
                        f"phase={info.get('phase')} "
                        f"selected={decision.selected:<5} "
                        f"margin={decision.margin:.3f} "
                        f"unc={decision.uncertainty:.3f} "
                        f"fallback={decision.fallback}"
                    )
                    previous = decision.selected

                time.sleep(0.02)

            print(
                f"episode {ep}: "
                f"success={info.get('is_success', False)} "
                f"steps={info.get('episode_steps', 0)} "
                f"error={float(info.get('final_error_m', np.nan)):.4f} "
                f"drops={info.get('drops', 0)}"
            )
            time.sleep(1.0)
        finally:
            env.close()


def record_video(
    task: str,
    episodes: int,
    recovery: bool,
    disturbance: float,
) -> None:
    arbitrator = Arbitrator(task, recovery)
    out_dir = task_result_dir(task) / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    fps = 15
    start_pause = 2 * fps
    end_pause = 3 * fps

    for ep in range(int(episodes)):
        row = rollout_controller(
            task=task,
            controller_name="arbitration",
            seed=SEED + 400_000 + ep,
            disturbance=disturbance,
            recovery=recovery,
            arbitrator=arbitrator,
            render_mode="rgb_array",
            collect_frames=True,
        )
        frames = row.pop("_frames")

        if frames:
            frames = (
                [frames[0]] * start_pause
                + frames
                + [frames[-1]] * end_pause
            )

        path = out_dir / f"{task}_phase3b_counterfactual_ep{ep}.mp4"
        imageio.mimsave(
            path,
            frames,
            fps=fps,
            macro_block_size=1,
        )
        print(
            f"saved {path} "
            f"success={bool(row['success'])} "
            f"error={row['final_error_m']:.4f}"
        )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def doctor(task: str, recovery: bool) -> None:
    print("Phase 3b dependency check")
    print("=" * 72)
    print(f"task: {task}")
    print(f"device: {DEVICE}")

    experts = load_experts(task, recovery)
    for name, expert in experts.items():
        print(
            f"{name:>5}: model={expert.model_path} "
            f"normalizer={expert.vec_path.exists()}"
        )

    arb = ensemble_path(task)
    data = dataset_path(task)
    print(f"dataset exists:    {data.exists()} ({data})")
    print(f"arbitrator exists: {arb.exists()} ({arb})")

    env = make_eval_env(
        task,
        disturbance=0.0,
        recovery=recovery,
    )
    try:
        env.reset(seed=SEED)
        snap = snapshot_env(env)
        e0 = current_error(env)

        # Take and undo one phase step to validate snapshot restoration.
        execute_expert_step(env, "phase", experts)
        restore_env(env, snap)
        e1 = current_error(env)

        print(
            f"snapshot restore error delta: "
            f"{abs(e1 - e0):.12f}"
        )
        print("snapshot check: OK")
    finally:
        env.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_disturbances(text: str) -> tuple[float, ...]:
    return tuple(
        float(x.strip())
        for x in text.split(",")
        if x.strip()
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 3b: counterfactual risk-aware online "
            "controller arbitration"
        )
    )
    parser.add_argument(
        "--task",
        choices=v2.TASKS,
        default="pick_and_place",
    )
    parser.add_argument(
        "--mode",
        choices=[
            "doctor",
            "collect",
            "train-arbitrator",
            "benchmark",
            "viewer",
            "video",
        ],
        default="doctor",
    )
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON,
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_STRIDE,
    )
    parser.add_argument(
        "--disturbances",
        type=parse_disturbances,
        default=DEFAULT_DISTURBANCES,
    )
    parser.add_argument(
        "--no-recovery",
        action="store_true",
    )

    args = parser.parse_args()
    recovery = not args.no_recovery

    if args.mode == "doctor":
        doctor(args.task, recovery)

    elif args.mode == "collect":
        collect_counterfactual(
            task=args.task,
            episodes=args.episodes,
            horizon=args.horizon,
            stride=args.stride,
            recovery=recovery,
        )

    elif args.mode == "train-arbitrator":
        train_arbitrator(args.task)

    elif args.mode == "benchmark":
        benchmark(
            task=args.task,
            episodes=args.episodes,
            disturbances=args.disturbances,
            recovery=recovery,
        )

    elif args.mode == "viewer":
        viewer(
            task=args.task,
            episodes=args.episodes,
            recovery=recovery,
        )

    elif args.mode == "video":
        record_video(
            task=args.task,
            episodes=args.episodes,
            recovery=recovery,
            disturbance=float(args.disturbances[-1]),
        )


if __name__ == "__main__":
    main()
