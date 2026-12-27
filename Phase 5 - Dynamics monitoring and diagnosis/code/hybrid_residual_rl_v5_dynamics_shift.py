"""
V5 - Self-Diagnosing Dynamics-Shift-Aware Hybrid Residual Control
=================================================================

Builds on the existing project instead of replacing it:

    V2  : IK/PID + bounded residual SAC
    V3b : counterfactual controller arbitration
    V4  : event-triggered counterfactual arbitration
    V5  : heterogeneous dynamics-consistency monitoring + selective adaptation

Core research question
----------------------
Can disagreement between two DIFFERENT learned dynamics models (SINDy and a
Neural ODE), together with their shared mismatch to the real robot transition,
separate ordinary model uncertainty from a genuine physical dynamics shift?

At each step:

    (s_t, a_t)
       |-----------------> SINDy --------> s_hat_sindy(t+1)
       |-----------------> Neural ODE ---> s_hat_node(t+1)
       |-----------------> MuJoCo --------> s_actual(t+1)

The monitor computes:

    model_disagreement = distance(s_hat_sindy, s_hat_node)
    reality_mismatch   = average distance(predictions, actual)

Interpretation:

    both SINDy and Neural ODE have high persistent error vs reality
        -> likely physical dynamics shift
        -> model disagreement no longer suppresses shift detection

    high disagreement without both models being wrong
        -> epistemic/model uncertainty

Control response:

    NORMAL:
        use V4 event-triggered arbitration

    MODEL_UNCERTAINTY:
        use PID safe fallback

    DYNAMICS_SHIFT:
        temporarily bypass event throttling and run V3b arbitration every step;
        if PID is selected but a residual expert is nearly as good, prefer the
        best residual expert to provide adaptive correction authority.

Synthetic shift scenarios available in simulation:
    normal
    mass
    friction
    actuator
    combined

Files expected from the existing project
----------------------------------------
V5 reuses models produced by:

    python sindy_pickplace.py
    python neural_ode_pickplace.py

Expected paths per task:
    results/sindy_pickplace/<task>/sindy_delta_model.pkl
    results/neural_ode_pickplace/<task>/neural_ode.pt

It also reuses V3b/V4 models and calibration.

Recommended workflow
--------------------
1) Dependency check:
    python hybrid_residual_rl_v5_dynamics_shift.py --task pick_and_place --mode doctor

2) Calibrate nominal consistency thresholds:
    python hybrid_residual_rl_v5_dynamics_shift.py --task pick_and_place --mode calibrate --episodes 30

3) Collect labeled synthetic shift signatures:
    python hybrid_residual_rl_v5_dynamics_shift.py --task pick_and_place --mode collect-diagnosis --episodes 25

4) Train shift diagnoser:
    python hybrid_residual_rl_v5_dynamics_shift.py --task pick_and_place --mode train-diagnoser

5) Benchmark V4 vs V5 under unseen online shifts:
    python hybrid_residual_rl_v5_dynamics_shift.py --task pick_and_place --mode benchmark --episodes 100

6) Viewer:
    python hybrid_residual_rl_v5_dynamics_shift.py --task pick_and_place --mode viewer --shift combined --episodes 1

7) Video:
    python hybrid_residual_rl_v5_dynamics_shift.py --task pick_and_place --mode video --shift combined --episodes 1

Extra observable in this revision
---------------------------------
An optional ideal virtual force/acceleration observer identifies payload load
changes after grasp. This changes the sensor assumption and is separate from
SINDy/Neural ODE detection. Use --no-payload-observer for the original hypothesis.
The load observer estimates mass from contact forces and acceleration; it never
reads the injected mass or shift labels. Recalibrate to collect sensor baselines.

Important
---------
This script is an experimental research extension. Do not delete V2/V3/V4;
they remain the comparison baselines.
"""

# Requires the accompanying pick_and_place.xml collision-mask repair.
# Recalibrate/retrain nominal learned dynamics before research comparisons.
from __future__ import annotations

from pick_gate_frozen import adaptation_allowed as _pick_adaptation_allowed

# V5_HOME_THEN_V2_RECOVERY = True

import argparse
import hashlib
import copy
import json
import math
import pickle
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
from v5_push_mass_observer import PushMassObserver, calibrate_push_mass
from v5_push_fault_sensors import PushSensorSuite, calibrate_push_friction
from v5_prediction_residual_baseline import PredictionResidualBaseline
PREDICTION_RESIDUAL_BASELINE_ENABLED = False
GENERIC_MODEL_DETECTOR = "union"
PUSH_FRICTION_OBSERVER_ENABLED = True
TRACE_PUSH_FRICTION = False
VIEWER_EPISODE_INDEX = None
PUSH_MASS_OBSERVER_ENABLED = True
from v5_push_object_monitor import (FEATURES as PUSH_OBJECT_FEATURES, object_features as push_object_features, robot_cube_contact, calibrate_object, PushObjectMonitor)
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn

import hybrid_residual_rl_v4_event_triggered as v4
from v5_pickplace_grasp import V5PickPlaceGrasp
from v5_switch_dynamics_observer import (calibrate_switch_observer,
    FEATURE_COLUMNS as SWITCH_FEATURE_COLUMNS, model_fingerprint as switch_model_fingerprint,
    VERSION as SWITCH_OBSERVER_VERSION)

from v5_switch_arm_observer import SwitchSensorSuite, calibrate_arm_observer, ARM_FEATURES

PUSH_MASS_FEATURES = [
    "push_mass_sensor_valid", "push_mass_sample_kg", "push_mass_estimate_kg",
    "push_mass_observer_enabled", "push_mass_shift_confirmed",
    "push_mass_confirm_count", "push_mass_relative_error",
    "push_total_contact_force_z_n", "push_cube_acceleration_z_m_s2",
]
PUSH_FRICTION_FEATURES = [
    "push_friction_sensor_valid", "push_floor_force_ratio",
    "push_floor_normal_force_n", "push_floor_tangent_force_n",
    "push_floor_slip_m_s", "push_friction_plateau_estimate",
    "push_friction_confirm_count", "push_friction_plateau_count",
    "push_friction_shift_confirmed", "push_friction_frame_bad",
]
PICK_PAYLOAD_FEATURES = [
    "payload_sensor_valid", "payload_mass_sample_kg", "payload_mass_estimate_kg",
    "payload_contact_force_z_n", "payload_acceleration_z_m_s2",
]

SWITCH_OBSERVER_ENABLED = True
ARM_OBSERVER_ENABLED = True

def update_requested_arm_command(base, commanded):
    previous = getattr(base, "requested_arm_ctrl", None)
    if previous is None:
        # Known initial setpoint after reset. Subsequent references use only
        # the controller's own requested command history, never actual output.
        previous = np.asarray(base.data.ctrl[:6], dtype=float).copy()
    base.requested_arm_ctrl = np.clip(
        previous + np.asarray(commanded[:6], dtype=float),
        base.ctrl_low[:6], base.ctrl_high[:6]).copy()

def sensor_calibration_fingerprint(button, arm):
    return switch_model_fingerprint({"button": button, "arm": arm})


def switch_confirmation_fingerprint():
    return hashlib.sha256(Path(__file__).resolve().with_name(
        "v5_switch_confirmation.py").read_bytes()).hexdigest()

def push_sensor_fingerprint(calibration: "DynamicsCalibration") -> str:
    return sensor_calibration_fingerprint(
        {"push_mass": calibration.push_mass_calibration,
         "push_friction": calibration.push_friction_calibration},
        calibration.arm_observer_calibration,
    )

def push_dynamics_fingerprint():
    digest = hashlib.sha256(b"push_scaled_sindy_monitor_v1")
    for path in (sindy_model_path("push"), node_model_path("push"),
                 Path(__file__).resolve().with_name("scaled_delta_sindy.py")):
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def detection_sources(model=False, payload=False, button=False, arm=False, pick_friction=False):
    return "+".join(name for name, active in (
        ("models", model), ("payload_force", payload), ("switch_force", button),
        ("arm_torque", arm), ("pick_contact_slip", pick_friction)) if active) or "none"


def diagnosis_columns(task):
    if task == "switch":
        extra = SWITCH_FEATURE_COLUMNS + ARM_FEATURES
    elif task == "push":
        extra = (PUSH_OBJECT_FEATURES + ARM_FEATURES + PUSH_MASS_FEATURES
                 + PUSH_FRICTION_FEATURES)
    elif task == "pick_and_place":
        extra = ARM_FEATURES + PICK_PAYLOAD_FEATURES + PICK_FRICTION_FEATURES
    else:
        extra = []
    return SIGNATURE_COLUMNS + extra



# ---------------------------------------------------------------------------
# Project aliases
# ---------------------------------------------------------------------------
v3b = v4.v3b
v2 = v3b.v2

SEED = int(v4.SEED)
MAX_STEPS = int(v4.MAX_STEPS)
# Pick & Place reaches GRASP late in the existing phase schedule.
# A 600-step horizon can end before LIFT/TRANSPORT/RELEASE even after
# a valid grasp. Use the same longer horizon for every controller in
# this V5 script so benchmark fairness is preserved.
PICK_PLACE_MAX_STEPS = max(MAX_STEPS, 900)

# Explicit recovery budget: after a failed grasp, restart the nominal
# PRE_GRASP -> DESCEND -> GRASP path from the cube's live position and
# guarantee enough simulator horizon to finish LIFT/TRANSPORT/RELEASE.
REACQUIRE_MAX_ATTEMPTS = 3
REACQUIRE_EXTENSION_STEPS = 450
REACQUIRE_MIN_REMAINING_STEPS = 400
REACQUIRE_ABSOLUTE_MAX_STEPS = 1200
DEFAULT_DISTURBANCES = tuple(v4.DEFAULT_DISTURBANCES)

RESULTS_ROOT = Path("./results/hybrid_residual_v5_dynamics_shift")
RUNS_ROOT = Path("./runs/hybrid_residual_v5_dynamics_shift")

SINDY_ROOT = Path("./results/sindy_pickplace")
NODE_ROOT = Path("./results/neural_ode_pickplace")

SHIFT_TYPES = ("normal", "mass", "friction", "actuator", "combined")

# Physical-shift profiles.
SHIFT_PROFILES = {
    "mild": {
        "mass": 1.20,
        "friction": 0.80,
        "pick_friction": 0.80,
        "actuator": 0.90,
        "combined_mass": 1.15,
        "combined_friction": 0.85,
        "combined_actuator": 0.92,
    },
    "moderate": {
        "mass": 1.40,
        "friction": 0.60,
        "pick_friction": 0.60,
        "actuator": 0.80,
        "combined_mass": 1.28,
        "combined_friction": 0.70,
        "combined_actuator": 0.85,
    },
    "severe": {
        "mass": 1.70,
        "friction": 0.40,
        # Grasp contacts in this task remained static at 40% friction, making
        # the fault physically unobservable. Severe pick friction now crosses
        # the calibrated contact demand and tests actual slip detection.
        "pick_friction": 0.10,
        "actuator": 0.68,
        "combined_mass": 1.45,
        "combined_friction": 0.55,
        "combined_actuator": 0.78,
    },
}
SHIFT_SEVERITIES = tuple(SHIFT_PROFILES.keys())
DEFAULT_SHIFT_SEVERITY = "moderate"

# Online detection logic.
MONITOR_EVERY_N_STEPS = 5
DETECTION_CONFIRM_CHECKS = 3
MODEL_LIFT_SETTLE_CHECKS = 5  # 25 control steps: let the new grasp/load settle.
UNCERTAINTY_CONFIRM_CHECKS = 2
EMA_ALPHA = 0.35
DETECTOR_CALIBRATION_SCHEMA = 3
DETECTOR_PHASE_MIN_SAMPLES = 40
SHIFT_ATTENTION_STEPS = 45
SHIFT_RESIDUAL_OVERRIDE_MARGIN = 0.12
# Bounded servo-target velocity/acceleration after independently diagnosed slip.
PICK_SLIP_JOINT_STEP_RAD = 0.008
PICK_SLIP_JOINT_STEP_CHANGE_RAD = 0.001

# Existing working normalized-residual / strong-single-model shift evidence.
# These keep the detector behavior used in the current V5 experiments.
SHIFT_SINGLE_MODEL_RATIO = 2.0
SHIFT_DISAGREEMENT_RATIO = 1.15
SHIFT_TASK_ERROR_FLOOR_M = 0.025
SHIFT_TRACKING_ERROR_FLOOR = 0.035

# Post-shift diagnosis and control adaptation.
DIAGNOSIS_LOCK_CONF = 0.70
DIAGNOSIS_OVERRIDE_CONF = 0.97
DIAGNOSIS_OVERRIDE_CONFIRM_CHECKS = 3
CONTROLLER_HOLD_STEPS = 12

# Mass/combined shifts affect payload dynamics, not free-space robot kinematics.
# Before a real grasp exists, keep the proven V2/PID manipulation trajectory
# untouched; adaptation starts only once contact/grasp changes the dynamics.
MASS_PRECONTACT_USE_NOMINAL = True
MASS_LIFT_ARM_SCALE = 1.10
MASS_TRANSPORT_ARM_SCALE = 1.08
CONTROLLER_EMERGENCY_ERROR_M = 0.100
RECOVERY_GRACE_STEPS = 30

# Grasp-acquisition-aware post-shift control. These thresholds do not force
# phase advancement; they only decide when to stop perturbing a nearly-converged
# nominal motion with residual arbitration.
PRE_GRASP_PID_SETTLE_ERROR_M = 0.020
DESCEND_PID_SETTLE_ERROR_M = 0.018
GRASP_ACQUIRE_PID_ERROR_M = 0.050

# Grasp confirmation: require several consecutive positive grasp observations
# before allowing GRASP -> LIFT. This prevents the generic phase rule from
# entering LIFT with an unsecured cube.
GRASP_CONFIRM_STEPS = 3

# PickPlaceEnv gripper actuator target is accumulated in [0, 255].
# Higher actuator target corresponds to the closed grasp used in the
# successful nominal run. Drive toward the target with bounded delta
# commands; MuJoCo contact still determines whether the cube is grasped.
PHYSICAL_GRIP_CLOSED_TARGET = 255.0
PHYSICAL_GRIP_DELTA_MAX = 20.0
V5_KEEP_GRIPPER_OPEN_UNTIL_GRASP = True
GRASP_CLOSE_XY_M = 0.012
GRASP_CLOSE_Z_M = 0.035
GRASP_COMMIT_STEPS = 120
GRASP_COMMIT_XY_M = 0.012
GRASP_COMMIT_Z_M = 0.035
GRASP_CONFIRM_MIN_PHASE_STEPS = 3

# Shift-aware grasp acquisition.  Keep the nominal gripper command, but
# recenter the arm over the live cube in XY while GRASP is active.  If a real
# grasp is not acquired within this window, retry from PRE_GRASP instead of
# spending the rest of the episode waiting in GRASP.
SHIFT_GRASP_RETRY_STEPS = 240

# 3D grasp-pose alignment.
# Before closing the fingers, align the pinch site with the live cube center.
# This changes only the arm target; it never moves or attaches the cube.
GRASP_MICROCENTER_GAIN = 0.45
GRASP_MICROCENTER_MAX_M = 0.006
GRASP_MICROCENTER_DEADBAND_M = 0.0015

GRASP_Z_CENTER_GAIN = 0.45
GRASP_Z_MAX_CORRECTION_M = 0.006
GRASP_Z_DEADBAND_M = 0.0015

# Do not close until the pinch point is geometrically centered enough.
GRASP_CLOSE_XY_TOL_M = 0.012
GRASP_CLOSE_Z_TOL_M = 0.012
GRASP_HOLD_EXIT_XY_TOL_M = 0.010
GRASP_HOLD_EXIT_Z_TOL_M = 0.010

# Persistent physical gripper hold during a real grasp attempt. In the current
# environment the nominal GRASP close command is negative (e.g. -20), but the
# reference can return to 0 on later GRASP steps. Store the real close command
# observed from the existing reference controller and keep applying it until
# release/retry. This does not attach or teleport the cube.
GRASP_CLOSE_CAPTURE_EPS = 1.0
GRASP_HOLD_COMMAND = 20.0
GRASP_RELEASE_COMMAND = -20.0
GRASP_ARM_FREEZE_AFTER_CLOSE = True
FAILED_GRASP_RECOVERY_SETTLE_STEPS = 18
FAILED_GRASP_RECOVERY_ARM_DELTA_MAX = 0.015

# Shift-aware phase progression. These are NOT success shortcuts. They only
# allow PRE_GRASP/DESCEND to advance after the arm has spent enough time close
# to the intended waypoint, using separate lateral/vertical safety tolerances.
PRE_GRASP_RELAXED_MIN_STEPS = 70
PRE_GRASP_RELAXED_XY_M = 0.018
PRE_GRASP_RELAXED_Z_M = 0.025
DESCEND_RELAXED_MIN_STEPS = 45
DESCEND_RELAXED_XY_M = 0.012
DESCEND_RELAXED_Z_M = 0.018
LIVE_RETARGET_ALPHA = 0.45
LIVE_RETARGET_MIN_DRIFT_M = 0.002

# Fast, bounded post-failure re-centering.  This is a controller recovery
# mode only: it updates the waypoint to the live cube position and temporarily
# prefers the existing V3b error residual expert.  It never moves the cube.
FAST_RECENTER_STEPS = 35
FAST_RECENTER_ARM_SCALE = 1.35
FAST_RECENTER_SETTLE_ERROR_M = 0.012

# After a failed pre-contact attempt, once the live cube is physically centered
# under the tool during DESCEND, advance promptly to the ORIGINAL V2 GRASP phase
# instead of spending another long timeout cycle in DESCEND.
# This does not fake a grasp or success; MuJoCo contact is still required.
FAST_GRASP_ENTRY_MIN_DESCEND_STEPS = 8
FAST_GRASP_ENTRY_XY_M = 0.006
FAST_GRASP_ENTRY_Z_M = 0.012
MASS_PRECONTACT_USE_PID = False

# Progress-aware pre-contact adaptation. A detected shift must not leave the
# controller parked in PRE_GRASP for most of the episode. If tracking error
# stops improving, temporarily prefer the bounded error-residual expert.
PRECONTACT_PROGRESS_EPS_M = 0.0025
PREGRASP_STALL_STEPS = 30
DESCEND_STALL_STEPS = 20
PREGRASP_FORCE_PROGRESS_AFTER_STEPS = 90
DESCEND_FORCE_PROGRESS_AFTER_STEPS = 60
PREGRASP_STALL_ARM_SCALE = 1.30
DESCEND_STALL_ARM_SCALE = 1.25

# Phase-specific bounded residual authority. 1.0 means the original V2 limit.
PHASE_ARM_AUTHORITY = {
    "APPROACH": 1.05,
    "PRE_GRASP": 1.15,
    "DESCEND": 1.25,
    "GRASP": 1.00,
    "LIFT": 1.10,
    "TRANSPORT": 1.20,
    "RELEASE": 1.00,
    "DONE": 1.00,
}
PHASE_GRIP_AUTHORITY = {
    "APPROACH": 1.00,
    "PRE_GRASP": 1.00,
    "DESCEND": 1.00,
    "GRASP": 0.00,
    "LIFT": 0.00,
    "TRANSPORT": 1.00,
    "RELEASE": 1.00,
    "DONE": 1.00,
}
STABLE_TRACKING_ERROR_M = 0.020
STABLE_TASK_ERROR_M = 0.030

# Diagnostic vector normalization constants.
JOINT_SCALE_RAD = 0.05
CART_SCALE_M = 0.01
EPS = 1e-8

# Nominal calibration quantiles.
REALITY_QUANTILE = 0.995
DISAGREEMENT_QUANTILE = 0.95

# Classifier configuration.
RF_TREES = 350
RF_MAX_DEPTH = 16


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def result_dir(task: str) -> Path:
    p = RESULTS_ROOT / task
    p.mkdir(parents=True, exist_ok=True)
    return p


def run_dir(task: str) -> Path:
    p = RUNS_ROOT / task
    p.mkdir(parents=True, exist_ok=True)
    return p


def calibration_path(task: str) -> Path:
    return run_dir(task) / "dynamics_monitor_calibration.json"


def diagnosis_dataset_path(task: str) -> Path:
    return result_dir(task) / "shift_diagnosis_dataset.csv"


def diagnoser_path(task: str) -> Path:
    return run_dir(task) / "shift_diagnoser.pkl"


def sindy_model_path(task: str) -> Path:
    return SINDY_ROOT / task / "sindy_delta_model.pkl"


def node_model_path(task: str) -> Path:
    return NODE_ROOT / task / "neural_ode.pt"


# ---------------------------------------------------------------------------
# Neural ODE architecture - kept local so V5 can load an existing checkpoint
# without importing the training script.
# ---------------------------------------------------------------------------
class NeuralODEDynamics(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: list[int]):
        super().__init__()
        dims = [obs_dim + act_dim] + list(hidden_dims) + [obs_dim]
        layers = []
        for din, dout in zip(dims[:-2], dims[1:-1]):
            layers.extend([nn.Linear(din, dout), nn.SiLU()])
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def derivative(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, u], dim=-1))

    def forward(self, x: torch.Tensor, u: torch.Tensor, dt: float = 1.0):
        k1 = self.derivative(x, u)
        k2 = self.derivative(x + 0.5 * dt * k1, u)
        k3 = self.derivative(x + 0.5 * dt * k2, u)
        k4 = self.derivative(x + dt * k3, u)
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# ---------------------------------------------------------------------------
# Heterogeneous learned dynamics ensemble
# ---------------------------------------------------------------------------
class HeterogeneousDynamicsModels:
    """Loads one sparse SINDy model and one nonlinear Neural ODE model."""

    def __init__(self, task: str):
        self.task = task

        sp = sindy_model_path(task)
        npth = node_model_path(task)

        if not sp.exists():
            raise FileNotFoundError(
                f"Missing SINDy model: {sp}\n"
                "Run: python sindy_pickplace.py"
            )
        if not npth.exists():
            raise FileNotFoundError(
                f"Missing Neural ODE model: {npth}\n"
                "Run: python neural_ode_pickplace.py"
            )

        with open(sp, "rb") as f:
            payload = pickle.load(f)
        self.sindy = payload["model"] if isinstance(payload, dict) else payload

        try:
            ckpt = torch.load(npth, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(npth, map_location="cpu")

        self.x_mean = np.asarray(ckpt["x_mean"], dtype=np.float32)
        self.x_std = np.asarray(ckpt["x_std"], dtype=np.float32)
        self.u_mean = np.asarray(ckpt["u_mean"], dtype=np.float32)
        self.u_std = np.asarray(ckpt["u_std"], dtype=np.float32)

        obs_dim = int(self.x_mean.shape[-1])
        act_dim = int(self.u_mean.shape[-1])
        hidden = list(ckpt["hidden_dims"])

        self.node = NeuralODEDynamics(obs_dim, act_dim, hidden)
        self.node.load_state_dict(ckpt["model_state_dict"])
        self.node.eval()

        self.obs_dim = obs_dim
        self.act_dim = act_dim

    def predict_sindy(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64).reshape(1, -1)
        action = np.asarray(action, dtype=np.float64).reshape(1, -1)
        features = np.hstack([obs, action])
        pred = np.asarray(self.sindy.predict(features))
        dx = pred[:, : obs.shape[1]]
        return (obs + dx)[0].astype(np.float32)

    @torch.no_grad()
    def predict_node(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        action = np.asarray(action, dtype=np.float32).reshape(1, -1)

        xn = (obs - self.x_mean) / self.x_std
        un = (action - self.u_mean) / self.u_std

        xt = torch.tensor(xn, dtype=torch.float32)
        ut = torch.tensor(un, dtype=torch.float32)
        pred_n = self.node(xt, ut).cpu().numpy()
        return (pred_n * self.x_std + self.x_mean)[0].astype(np.float32)

    def predict(self, obs: np.ndarray, action: np.ndarray):
        if obs.shape[-1] != self.obs_dim:
            raise ValueError(
                f"Dynamics model expects {self.obs_dim}-D observation, got {obs.shape[-1]}"
            )
        if action.shape[-1] != self.act_dim:
            raise ValueError(
                f"Dynamics model expects {self.act_dim}-D action, got {action.shape[-1]}"
            )
        return self.predict_sindy(obs, action), self.predict_node(obs, action)


# ---------------------------------------------------------------------------
# Dynamics shift environment
# ---------------------------------------------------------------------------
# Physical pad-midpoint acquisition (incremental joint-position actions).
PAD_ALIGN_GAIN = 0.45
PAD_ALIGN_CART_STEP_M = 0.004
PAD_ALIGN_JOINT_STEP_RAD = 0.025
PAD_ALIGN_DAMPING = 0.025
PAD_ALIGN_ROT_WEIGHT = 0.10
PAD_ALIGN_XY_TOL_M = 0.008
PAD_ALIGN_Z_TOL_M = 0.008
PAD_ALIGN_REOPEN_TOL_M = 0.020
PAD_ALIGN_SETTLE_STEPS = 8
PAD_ALIGN_SIDE_Z_BIAS_M = 0.008
PAD_ALIGN_FLOOR_CLEARANCE_M = 0.002
PAD_ALIGN_DESCEND_XY_GATE_M = 0.015
PAD_ALIGN_MAX_ROT_STEP_RAD = 0.05

class DynamicsShiftEnv(v2.HybridResidualTaskEnv):
    """V2 environment with online physical-shift injection and V5 adaptation hooks.

    The hooks are deliberately conservative: they never teleport the object,
    overwrite success, or alter benchmark labels. They only bound residual
    authority, stabilize the gripper command during mass/combined GRASP/LIFT,
    and provide a short grace window before the original recovery reset wins.
    """

    def __init__(
        self,
        task: str,
        gating: str = "phase",
        render_mode: str | None = None,
        max_steps: int = MAX_STEPS,
        disturbance_std: float = 0.0,
        enable_residual: bool = True,
        enable_recovery: bool = True,
        shift_type: str = "normal",
        shift_step: int = 200,
        shift_severity: str = DEFAULT_SHIFT_SEVERITY,
    ):
        if shift_type not in SHIFT_TYPES:
            raise ValueError(f"Unknown shift {shift_type!r}; expected {SHIFT_TYPES}")
        if shift_severity not in SHIFT_SEVERITIES:
            raise ValueError(
                f"Unknown severity {shift_severity!r}; expected {SHIFT_SEVERITIES}"
            )

        super().__init__(
            task=task,
            gating=gating,
            render_mode=render_mode,
            max_steps=max_steps,
            disturbance_std=disturbance_std,
            enable_residual=enable_residual,
            enable_recovery=enable_recovery,
        )

        # Clean architecture: V2 provides the nominal task path; the dedicated
        # V5 grasp supervisor is the only final authority during manipulation.
        self.v5_grasp = (
            V5PickPlaceGrasp() if task == "pick_and_place" else None
        )
        self.v5_grasp_diag = {}
        self.grasp_supervisor_apply_count = 0

        # After a failed V5 grasp attempt, fall back to the exact original
        # V2/PID phase sequence using the cube's live position.  This mode is
        # kept until a real bilateral grasp is confirmed.
        self.nominal_reacquire_active = False
        self.nominal_reacquire_count = 0
        self.nominal_reacquire_horizon_extensions = 0
        self.nominal_reacquire_last_cube = np.full(3, np.nan, dtype=np.float64)

        # Hard rescue path requested for V5: after the first failed grasp, hand
        # manipulation back to the proven V2 controller/phase machine. V5
        # detection/diagnosis keeps running in the outer rollout, but V5 grasp
        # search and residual manipulation are bypassed until the episode ends.
        self.v2_rescue_active = False
        self.v2_rescue_activations = 0
        # Dedicated OPEN stage for hard V2 rescue.  The rescue is not allowed
        # to move through PRE_GRASP/DESCEND until the physical gripper actuator
        # has actually returned close to its open target.
        self.v2_rescue_opening = False
        self.v2_rescue_open_steps = 0
        self.v2_rescue_open_settle_remaining = 0
        # Safe retreat stage before reopening the fingers.  After a failed grasp,
        # first lift the TCP vertically away from the table/cube, then freeze the
        # arm and open the gripper fully, and only then restart PRE_GRASP.
        self.v2_rescue_retreat_active = False
        self.v2_rescue_retreat_steps = 0
        self.v2_rescue_retreat_target = np.full(3, np.nan, dtype=np.float64)

        self.switch_reference_diag = {}
        self.shift_type = shift_type
        self.shift_step = int(shift_step)
        self.shift_severity = str(shift_severity)
        self.shift_applied = False
        self.shift_applied_at = None
        self.actuator_effectiveness = 1.0

        # V5 post-shift adaptation state. Defaults preserve the original V2/V4
        # behavior exactly until the V5 controller confirms a shift.
        self.shift_adaptation_active = False
        self.shift_diagnosis = "none"
        self.arm_authority_scale = 1.0
        self.grip_authority_scale = 1.0
        self.recovery_grace_remaining = 0
        self.recovery_grace_activations = 0
        self.relaxed_phase_advances = 0

        # Pick-and-place acquisition state. This distinguishes "never grasped"
        # from "grasped and then dropped", which is essential for honest recovery.
        self.ever_grasped = False
        self.first_grasp_step = None
        self.first_lift_step = None
        self.grasp_confirm_count = 0
        self.grasp_confirmed = False
        self.failed_grasp_attempts = 0
        self.grasp_microcenter_count = 0
        self.grasp_vertical_align_count = 0
        self.grasp_alignment_ready = False
        self.grasp_alignment_ready_count = 0
        self.grasp_close_started = False
        self.pad_align_ready_steps = 0
        self.pad_align_closing = False
        self.last_tip_cube_xy_m = float("nan")
        self.last_tip_cube_z_m = float("nan")
        self.last_reference_grip = float("nan")
        self.last_executed_grip = float("nan")
        self.last_grasp_contact_like = False
        self.last_grasp_left_contact = False
        self.last_grasp_right_contact = False
        self.last_grasp_contact_pairs = tuple()
        self.grasp_close_hold = None
        self.latched_grasp_close_command = None
        self.grasp_close_hold_activations = 0
        self.post_transition_grip_captures = 0
        self.failed_grasp_recovery_settle_remaining = 0
        self.live_retarget_count = 0
        self.fast_recenter_remaining = 0
        self.fast_recenter_activations = 0
        self.fast_grasp_entry_advances = 0
        self.grasp_commit_active = False
        self.grasp_commit_remaining = 0
        self.grasp_commit_activations = 0
        self.last_live_retarget_distance_m = 0.0

        self.last_executed_action = np.zeros(7, dtype=np.float32)
        self.last_commanded_action = np.zeros(7, dtype=np.float32)
        self.last_reference_action = np.zeros(7, dtype=np.float32)
        self.last_residual_action = np.zeros(7, dtype=np.float32)

        self._baseline_body_mass = self.base.model.body_mass.copy()
        self._baseline_body_inertia = self.base.model.body_inertia.copy()
        self._baseline_geom_friction = self.base.model.geom_friction.copy()
        self._baseline_dof_frictionloss = self.base.model.dof_frictionloss.copy()

    def _restore_physics(self):
        self.base.model.body_mass[:] = self._baseline_body_mass
        self.base.model.body_inertia[:] = self._baseline_body_inertia
        self.base.model.geom_friction[:] = self._baseline_geom_friction
        self.base.model.dof_frictionloss[:] = self._baseline_dof_frictionloss
        self.actuator_effectiveness = 1.0
        const_data = mujoco.MjData(self.base.model)
        mujoco.mj_setConst(self.base.model, const_data)
        mujoco.mj_forward(self.base.model, self.base.data)

    def _payload_body_ids(self) -> list[int]:
        """Return ONLY the simulated payload/cube body ids.

        Never use the robot pinch-site body as a payload fallback.  Prefer the
        exact cube geom/body exposed by PickPlaceEnv, then fall back to a
        conservative name search in the MuJoCo model.
        """
        ids: list[int] = []
        if self.task in ("push", "switch"):
            name = "cube" if self.task == "push" else "button_cap"
            bid = int(mujoco.mj_name2id(self.base.model, mujoco.mjtObj.mjOBJ_BODY, name))
            if bid <= 0 or float(self.base.model.body_mass[bid]) <= 0:
                raise RuntimeError(f"Cannot inject {self.task} mass shift: missing/massless {name}")
            return [bid]

        for attr in ("cube_bid", "object_bid"):
            if hasattr(self.base, attr):
                try:
                    bid = int(getattr(self.base, attr))
                    if bid > 0:
                        ids.append(bid)
                except Exception:
                    pass

        if hasattr(self.base, "cube_geom_id"):
            try:
                gid = int(self.base.cube_geom_id)
                bid = int(self.base.model.geom_bodyid[gid])
                if bid > 0:
                    ids.append(bid)
            except Exception:
                pass

        # Conservative fallback by MuJoCo names.  This intentionally excludes
        # gripper/end-effector bodies even when no explicit cube_bid exists.
        if not ids:
            for bid in range(1, int(self.base.model.nbody)):
                try:
                    name = mujoco.mj_id2name(
                        self.base.model, mujoco.mjtObj.mjOBJ_BODY, bid
                    ) or ""
                except Exception:
                    name = ""
                lname = name.lower()
                if any(tok in lname for tok in ("cube", "object", "payload")):
                    ids.append(bid)

        if not ids:
            for gid in range(int(self.base.model.ngeom)):
                try:
                    gname = mujoco.mj_id2name(
                        self.base.model, mujoco.mjtObj.mjOBJ_GEOM, gid
                    ) or ""
                except Exception:
                    gname = ""
                if any(tok in gname.lower() for tok in ("cube", "object", "payload")):
                    bid = int(self.base.model.geom_bodyid[gid])
                    if bid > 0:
                        ids.append(bid)

        ids = sorted(set(ids))
        if self.task == "pick_and_place" and not ids:
            raise RuntimeError(
                "Could not resolve cube/payload body for mass shift. "
                "Refusing to use pinch_site body as a fallback."
            )
        return ids

    def _apply_mass_shift(self, scale: float):
        for bid in self._payload_body_ids():
            old_mass = float(self._baseline_body_mass[bid])
            new_mass = old_mass * float(scale)
            try:
                body_name = mujoco.mj_id2name(
                    self.base.model, mujoco.mjtObj.mjOBJ_BODY, bid
                ) or f"body_{bid}"
            except Exception:
                body_name = f"body_{bid}"
            print(
                f"MASS_SHIFT_BODY id={bid} name={body_name} "
                f"old_mass={old_mass:.6f} new_mass={new_mass:.6f}"
            )
            self.base.model.body_mass[bid] = new_mass
            self.base.model.body_inertia[bid] = (
                self._baseline_body_inertia[bid] * float(scale)
            )
        const_data = mujoco.MjData(self.base.model)
        mujoco.mj_setConst(self.base.model, const_data)
        mujoco.mj_forward(self.base.model, self.base.data)

    def _apply_friction_shift(self, scale: float):
        if self.task == "push":
            gid = int(self.base.cube_geom_id)
            if gid < 0:
                raise RuntimeError("Missing cube_geom for push friction shift")
            self.base.model.geom_friction[gid, 0] = self._baseline_geom_friction[gid, 0] * scale
            print(f"FRICTION_SHIFT task=push cube_sliding_mu={self.base.model.geom_friction[gid, 0]:.6f}")
        elif self.task == "switch":
            # A guided button's relevant resistance is axial dry friction.
            # Original loss is zero: scaling it would silently do nothing.
            # Severity maps the legacy reduction factor into added resistance.
            dof = int(self.base.button_dof_adr)
            added_force = 0.25 * (1.0 / float(scale) - 1.0)
            self.base.model.dof_frictionloss[dof] = self._baseline_dof_frictionloss[dof] + added_force
            print(f"FRICTION_SHIFT task=switch button_frictionloss_N={self.base.model.dof_frictionloss[dof]:.6f}")
        else:
            self.base.model.geom_friction[:, 0] = self._baseline_geom_friction[:, 0] * scale
        mujoco.mj_forward(self.base.model, self.base.data)

    def _apply_shift(self):
        if self.shift_applied or self.shift_type == "normal":
            return

        profile = SHIFT_PROFILES[self.shift_severity]
        if self.shift_type == "mass":
            self._apply_mass_shift(float(profile["mass"]))
        elif self.shift_type == "friction":
            friction_scale = profile["pick_friction"] if self.task == "pick_and_place" else profile["friction"]
            self._apply_friction_shift(float(friction_scale))
        elif self.shift_type == "actuator":
            self.actuator_effectiveness = float(profile["actuator"])
        elif self.shift_type == "combined":
            self._apply_mass_shift(float(profile["combined_mass"]))
            self._apply_friction_shift(float(profile["combined_friction"]))
            self.actuator_effectiveness = float(profile["combined_actuator"])

        self.shift_applied = True
        self.shift_applied_at = int(self._episode_steps)

    def reset(self, *, seed: int | None = None, options=None):
        if self.task in ("switch", "push", "pick_and_place"):
            self.base.requested_arm_ctrl = None
        self._restore_physics()
        self.switch_reference_diag = {}
        self.shift_applied = False
        self.shift_applied_at = None
        self.shift_adaptation_active = False
        self.shift_diagnosis = "none"
        self.arm_authority_scale = 1.0
        self.grip_authority_scale = 1.0
        self.recovery_grace_remaining = 0
        self.recovery_grace_activations = 0
        self.relaxed_phase_advances = 0
        self.ever_grasped = False
        self.first_grasp_step = None
        self.first_lift_step = None
        self.grasp_confirm_count = 0
        self.grasp_confirmed = False
        self.failed_grasp_attempts = 0
        self.grasp_microcenter_count = 0
        self.grasp_vertical_align_count = 0
        self.grasp_alignment_ready = False
        self.grasp_alignment_ready_count = 0
        self.grasp_close_started = False
        self.pad_align_ready_steps = 0
        self.pad_align_closing = False
        self.last_tip_cube_xy_m = float("nan")
        self.last_tip_cube_z_m = float("nan")
        self.last_reference_grip = float("nan")
        self.last_executed_grip = float("nan")
        self.last_grasp_contact_like = False
        self.last_grasp_left_contact = False
        self.last_grasp_right_contact = False
        self.last_grasp_contact_pairs = tuple()
        self.grasp_close_hold = None
        self.latched_grasp_close_command = None
        self.grasp_close_hold_activations = 0
        self.post_transition_grip_captures = 0
        self.failed_grasp_recovery_settle_remaining = 0
        self.live_retarget_count = 0
        self.last_live_retarget_distance_m = 0.0
        self.last_executed_action = np.zeros(7, dtype=np.float32)
        self.last_commanded_action = np.zeros(7, dtype=np.float32)
        self.last_reference_action = np.zeros(7, dtype=np.float32)
        self.last_residual_action = np.zeros(7, dtype=np.float32)
        self.fast_recenter_remaining = 0
        self.fast_recenter_activations = 0
        self.fast_grasp_entry_advances = 0
        self.grasp_commit_active = False
        self.grasp_commit_remaining = 0
        self.grasp_commit_activations = 0
        self.v5_grasp_diag = {}
        self.nominal_reacquire_active = False
        self.nominal_reacquire_count = 0
        self.v2_rescue_active = False
        self.v2_rescue_activations = 0
        self.v2_rescue_opening = False
        self.v2_rescue_open_steps = 0
        self.v2_rescue_open_settle_remaining = 0
        # Safe retreat stage before reopening the fingers.  After a failed grasp,
        # first lift the TCP vertically away from the table/cube, then freeze the
        # arm and open the gripper fully, and only then restart PRE_GRASP.
        self.v2_rescue_retreat_active = False
        self.v2_rescue_retreat_steps = 0
        self.v2_rescue_retreat_target = np.full(3, np.nan, dtype=np.float64)
        self.grasp_supervisor_apply_count = 0
        if self.v5_grasp is not None:
            self.v5_grasp.reset()
        return super().reset(seed=seed, options=options)

    def _direct_grasp_contacts(self) -> tuple[bool, bool, bool, tuple[str, ...]]:
        """Detect bilateral finger/object contact directly from MuJoCo.

        This is used as a physics-grounded fallback for PickPlaceEnv grasp
        reporting. It does not attach the object or modify the simulation.
        """
        if self.task != "pick_and_place":
            return False, False, False, tuple()

        model = self.base.model
        data = self.base.data

        def _name(obj_type, idx: int) -> str:
            try:
                value = mujoco.mj_id2name(model, obj_type, int(idx))
                return value or ""
            except Exception:
                return ""

        # Prefer the exact PickPlaceEnv contact IDs when available.
        if all(
            hasattr(self.base, attr)
            for attr in ("cube_geom_id", "left_pad_ids", "right_pad_ids")
        ):
            object_geom_ids = {int(self.base.cube_geom_id)}
            left_ids = {int(x) for x in self.base.left_pad_ids}
            right_ids = {int(x) for x in self.base.right_pad_ids}
        else:
            object_geom_ids = set()
            left_ids = set()
            right_ids = set()

        # Identify the payload/object geoms from the environment's known body
        # ids first when exact ids are unavailable.
        object_body_ids = set()
        for attr in ("cube_bid", "object_bid"):
            if hasattr(self.base, attr):
                try:
                    bid = int(getattr(self.base, attr))
                    if bid >= 0:
                        object_body_ids.add(bid)
                except Exception:
                    pass

        if not object_geom_ids:
            object_geom_ids = set()
        for gid in range(int(model.ngeom)):
            gname = _name(mujoco.mjtObj.mjOBJ_GEOM, gid).lower()
            body_id = int(model.geom_bodyid[gid])
            if body_id in object_body_ids or any(
                token in gname for token in ("cube", "object", "payload")
            ):
                object_geom_ids.add(gid)

        # Identify left/right gripper contact geoms from both geom and owning
        # body names. This supports names such as left_pad1, left_finger_pad, etc.
        if not left_ids:
            left_ids = set()
        if not right_ids:
            right_ids = set()
        for gid in range(int(model.ngeom)):
            gname = _name(mujoco.mjtObj.mjOBJ_GEOM, gid).lower()
            bid = int(model.geom_bodyid[gid])
            bname = _name(mujoco.mjtObj.mjOBJ_BODY, bid).lower()
            label = f"{gname} {bname}"
            fingerish = any(t in label for t in ("pad", "finger", "jaw", "gripper"))
            if fingerish and "left" in label:
                left_ids.add(gid)
            if fingerish and "right" in label:
                right_ids.add(gid)

        left = False
        right = False
        pairs = []
        for i in range(int(data.ncon)):
            c = data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            if g1 in object_geom_ids:
                other = g2
                obj = g1
            elif g2 in object_geom_ids:
                other = g1
                obj = g2
            else:
                continue

            oname = _name(mujoco.mjtObj.mjOBJ_GEOM, obj)
            fname = _name(mujoco.mjtObj.mjOBJ_GEOM, other)
            if other in left_ids:
                left = True
            if other in right_ids:
                right = True
            pairs.append(f"{oname}<->{fname}")

        return bool(left and right), bool(left), bool(right), tuple(pairs)

    def _is_grasping(self, info: dict[str, Any] | None = None) -> bool:
        """Physics-grounded grasp test, backward-compatible with V2.

        V2 calls self._is_grasping() with no argument while building features,
        and other V5 paths may call self._is_grasping(info). Support both.

        A grasp is accepted when either:
        - the inherited V2/PickPlaceEnv grasp detector reports a grasp, or
        - direct bilateral MuJoCo finger/object contact is present.

        This never attaches or moves the cube.
        """
        inherited = False
        try:
            inherited = bool(super()._is_grasping(info))
        except Exception:
            if info is not None:
                inherited = bool(info.get("is_grasping", False))
            else:
                try:
                    grasping, _pushing = self.base._grasp_state()
                    inherited = bool(grasping)
                except Exception:
                    inherited = False

        direct, left, right, pairs = self._direct_grasp_contacts()
        self.last_grasp_left_contact = bool(left)
        self.last_grasp_right_contact = bool(right)
        self.last_grasp_contact_pairs = tuple(pairs)
        return bool(inherited or direct)

    def set_post_shift_adaptation(
        self,
        active: bool,
        diagnosis: str,
        arm_scale: float,
        grip_scale: float,
    ) -> None:
        self.shift_adaptation_active = bool(active)
        self.shift_diagnosis = str(diagnosis)
        self.arm_authority_scale = float(np.clip(arm_scale, 1.0, 1.50))
        self.grip_authority_scale = float(np.clip(grip_scale, 0.0, 1.00))

    def start_recovery_grace(self, steps: int = RECOVERY_GRACE_STEPS) -> None:
        if self.task != "pick_and_place":
            return
        # Grace is for retention/recovery after a real grasp, not for initial
        # acquisition. This prevents GRASP from being treated as if the cube
        # were already secured.
        if not self.ever_grasped:
            return
        if self.current_phase not in ("GRASP", "LIFT"):
            return
        self.recovery_grace_remaining = max(
            int(self.recovery_grace_remaining), int(steps)
        )

    def _refresh_live_pick_target(self, force: bool = False) -> None:
        """Retarget the pre-grasp plan to the cube's live MuJoCo position.

        A mass/combined shift can make residual corrections nudge the cube before
        a secure grasp is formed.  The original V2 reference keeps using the
        episode-start object position until recovery, so the arm can converge to
        a stale waypoint beside the cube.  This updates only the controller's
        waypoint reference; it never moves the cube or changes success metrics.
        """
        if self.task != "pick_and_place":
            return
        if not self.shift_adaptation_active or self.ever_grasped:
            return
        if self.current_phase not in ("PRE_GRASP", "DESCEND", "GRASP"):
            return

        try:
            live = np.asarray(self.base._cube_pos(), dtype=np.float64).copy()
            old = np.asarray(self.initial_obj, dtype=np.float64).copy()
        except Exception:
            return

        drift = float(np.linalg.norm(live[:2] - old[:2]))
        self.last_live_retarget_distance_m = drift
        if drift < LIVE_RETARGET_MIN_DRIFT_M and not force:
            return

        # Smooth x/y to avoid chasing contact jitter.  Keep live z because the
        # approach/descend waypoint is defined relative to the current cube top.
        updated = old.copy()
        alpha = 1.0 if force else LIVE_RETARGET_ALPHA
        updated[:2] = (
            (1.0 - alpha) * old[:2]
            + alpha * live[:2]
        )
        updated[2] = live[2]
        self.initial_obj = updated.astype(np.float64)
        self.live_retarget_count += 1

    def _switch_geometry_target(self):
        """Centre the actual press sphere before approaching the cap.

        The scene's sphere and pinch site share their origin. Joint q is an
        observable cap displacement; no scenario/mass parameter is read here.
        """
        model, data = self.base.model, self.base.data
        cap_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "button_cap_geom"))
        tip_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "switch_press_tip_geom"))
        if cap_gid < 0 or tip_gid < 0:
            raise RuntimeError("Switch reference requires cap and press-sphere geometry")
        if (int(model.geom_bodyid[tip_gid]) != int(model.site_bodyid[self.base.pinch_site_id])
                or np.linalg.norm(model.geom_pos[tip_gid] - model.site_pos[self.base.pinch_site_id]) > 1e-8):
            raise RuntimeError("Switch press sphere must be centred on the pinch site")
        cap = np.asarray(data.geom_xpos[cap_gid], dtype=np.float64)
        tip = np.asarray(data.site_xpos[self.base.pinch_site_id], dtype=np.float64)
        displacement = float(data.qpos[self.base.button_qpos_adr])
        # Cylinder half-height plus sphere radius: the TCP is the sphere centre,
        # not the sphere's contact point. Account for the cap's measured travel.
        rest_contact_z = float(cap[2] + model.geom_size[cap_gid, 1]
                               - displacement + model.geom_size[tip_gid, 0])
        xy_error = float(np.linalg.norm(tip[:2] - cap[:2]))
        target = np.array([cap[0], cap[1], rest_contact_z], dtype=np.float64)
        phase = self.current_phase
        align_only = False
        if phase == "APPROACH":
            target[2] += 0.080
        elif phase == "DESCEND":
            align_only = xy_error > 0.008 + 1e-9
            target[2] += 0.020 if align_only else 0.003
        elif phase == "PRESS":
            align_only = xy_error > 0.008 + 1e-9
            # Recover alignment above the unpressed cap; do not push down while
            # displaced sideways. Once centred request 16 mm of bounded travel.
            target[2] += 0.020 if align_only else -0.016
        return target, align_only, xy_error

    def _tracking_error(self):
        if self.task != "switch":
            return super()._tracking_error()
        target, _, _ = self._switch_geometry_target()
        tip = self.base.data.site_xpos[self.base.pinch_site_id]
        return float(np.linalg.norm(np.asarray(tip) - target))

    def _reference_action(self):
        if self.task != "switch":
            return super()._reference_action()
        target, align_only, xy_error = self._switch_geometry_target()
        action = v2.make_action(self.base, self.controller, self.current_phase,
                                target, 0.0, self.target_R, "joint")
        # Diagnostic only: the geometry target is recalculated from current
        # measurements; it does not alter body state or success reporting.
        self.switch_reference_diag = {
            "switch_reference_version": "geometry_v1",
            "switch_alignment_only": bool(align_only),
            "switch_xy_error_m": xy_error,
            "switch_target_x_m": float(target[0]),
            "switch_target_y_m": float(target[1]),
            "switch_target_z_m": float(target[2]),
        }
        return np.asarray(action, dtype=np.float32), target

    def _pad_midpoint_grasp_action(self, commanded):
        """Align physical pad centers using MuJoCo, with no assumed PID API.

        PickPlaceEnv's first six actions increment joint-position ctrl targets.
        The seventh increments the physical gripper target in [0, 255].
        This method changes actions only; physics and success stay untouched.
        """
        base = self.base
        model, data = base.model, base.data
        low, high = base.action_space.low, base.action_space.high
        action = np.zeros_like(commanded, dtype=np.float32)
        diag = {"grasp_supervisor_state": "pad_align_error"}
        try:
            left_ids = np.asarray(list(base.left_pad_ids), dtype=int)
            right_ids = np.asarray(list(base.right_pad_ids), dtype=int)
            if not left_ids.size or not right_ids.size:
                raise ValueError("Physical left/right pad IDs must be nonempty")
            if np.any(np.r_[left_ids, right_ids] < 0) or np.any(
                np.r_[left_ids, right_ids] >= model.ngeom
            ):
                raise ValueError("Invalid physical pad geom IDs")
            left = np.mean(data.geom_xpos[left_ids], axis=0)
            right = np.mean(data.geom_xpos[right_ids], axis=0)
            mid = 0.5 * (left + right)
            cube = np.asarray(base._cube_pos(), dtype=np.float64).copy()
            pinch = np.asarray(data.site_xpos[base.pinch_site_id], dtype=np.float64)
            target_pad = cube.copy()
            target_pad[2] += PAD_ALIGN_SIDE_Z_BIAS_M
            # The two pad boxes span 37.5 mm in their local Z direction.
            # Keep their actual lowest corners above the floor; the pinch
            # marker is allowed below floor because it is not a collision geom.
            lowest_pad = min(
                float(data.geom_xpos[gid, 2] - np.dot(
                    np.abs(data.geom_xmat[gid].reshape(3, 3)[2]),
                    model.geom_size[gid]
                )) for gid in np.r_[left_ids, right_ids]
            )
            target_pad[2] = max(
                float(target_pad[2]),
                float(mid[2] + PAD_ALIGN_FLOOR_CLEARANCE_M - lowest_pad),
            )
            error = target_pad - mid
            if not np.all(np.isfinite(np.r_[error, mid, pinch])):
                raise ValueError("Nonfinite grasp geometry")

            bilateral, left_contact, right_contact, _ = self._direct_grasp_contacts()
            for label, position in (("cube", cube), ("pinch", pinch),
                                    ("left_pad", left), ("right_pad", right),
                                    ("pad_mid", mid)):
                for axis, value in zip("xyz", position):
                    diag[f"{label}_{axis}"] = float(value)
            diag.update({
                "grasp_supervisor_pad_cube_err_m": float(np.linalg.norm(cube - mid)),
                "pad_alignment_target_z_m": float(target_pad[2]),
                "pad_alignment_target_error_m": float(np.linalg.norm(error)),
                "pad_alignment_lowest_pad_z_m": float(lowest_pad),
                "grasp_supervisor_bilateral": bool(bilateral),
                "grasp_supervisor_left_contact": bool(left_contact),
                "grasp_supervisor_right_contact": bool(right_contact),
            })

            # Reset at each fresh GRASP entry, including retries.
            if self.phase_steps == 0:
                self.pad_align_ready_steps = 0
                self.pad_align_closing = False

            if bilateral:
                # Let the existing three-step contact confirmation trigger LIFT.
                self.pad_align_closing = True
                action[6] = PHYSICAL_GRIP_DELTA_MAX
                diag["grasp_supervisor_state"] = "pad_contact_hold"
                return np.clip(action, low, high), diag

            # Build the exact midpoint Jacobian, weighting each finger equally
            # even if the fingers have different numbers of pad geoms.
            jac_mid = np.zeros((3, model.nv), dtype=np.float64)
            for ids in (left_ids, right_ids):
                for gid in ids:
                    jp = np.zeros((3, model.nv), dtype=np.float64)
                    jr = np.zeros_like(jp)
                    mujoco.mj_jacGeom(model, data, jp, jr, int(gid))
                    jac_mid += jp / (2.0 * len(ids))
            jp = np.zeros_like(jac_mid)
            jac_rot = np.zeros_like(jac_mid)
            mujoco.mj_jacSite(model, data, jp, jac_rot, int(base.pinch_site_id))

            # Resolve actuator -> joint -> dof rather than assuming qpos[:6].
            joints = np.asarray(model.actuator_trnid[:6, 0], dtype=int)
            if len(joints) != 6 or len(set(joints.tolist())) != 6:
                raise ValueError("Expected six independent arm joint actuators")
            for actuator, joint in enumerate(joints):
                if (int(model.actuator_trntype[actuator]) != int(mujoco.mjtTrn.mjTRN_JOINT)
                        or joint < 0 or joint >= model.njnt
                        or int(model.jnt_type[joint]) not in
                        (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
                        or not np.isclose(model.actuator_gear[actuator, 0], 1.0)):
                    raise ValueError("Pad alignment requires unit-gear scalar joint actuators")
            dofs = np.asarray(model.jnt_dofadr[joints], dtype=int)
            qaddrs = np.asarray(model.jnt_qposadr[joints], dtype=int)

            # Restore the known nominal wrist orientation while translating
            # the real pads. Damping bounds corrections near singular poses.
            displacement = np.clip(PAD_ALIGN_GAIN * error,
                                   -PAD_ALIGN_CART_STEP_M, PAD_ALIGN_CART_STEP_M)
            if np.linalg.norm(error[:2]) > PAD_ALIGN_DESCEND_XY_GATE_M:
                displacement[2] = max(0.0, displacement[2])
            current_R = data.site_xmat[base.pinch_site_id].reshape(3, 3)
            target_R = np.asarray(base._home_tool_R, dtype=np.float64)
            rotation_error = np.asarray(v2.pid.mat_to_rotvec(target_R @ current_R.T))
            rotation_step = np.clip(0.35 * rotation_error,
                                    -PAD_ALIGN_MAX_ROT_STEP_RAD, PAD_ALIGN_MAX_ROT_STEP_RAD)
            jac = np.vstack((jac_mid[:, dofs], PAD_ALIGN_ROT_WEIGHT * jac_rot[:, dofs]))
            desired = np.r_[displacement, PAD_ALIGN_ROT_WEIGHT * rotation_step]
            dq = jac.T @ np.linalg.solve(
                jac @ jac.T + PAD_ALIGN_DAMPING ** 2 * np.eye(6), desired
            )
            dq = np.clip(dq, -PAD_ALIGN_JOINT_STEP_RAD, PAD_ALIGN_JOINT_STEP_RAD)
            # Actions increment ctrl, as defined by PickPlaceEnv. Keeping the
            # accumulated ctrl-qpos offset is essential under gravity/payload.
            # Resetting ctrl toward qpos each step cancels load compensation.
            joint_targets = np.asarray(data.ctrl[:6], dtype=np.float64) + dq
            for i, joint in enumerate(joints):
                if model.jnt_limited[joint]:
                    joint_targets[i] = np.clip(joint_targets[i], *model.jnt_range[joint])
                if model.actuator_ctrllimited[i]:
                    joint_targets[i] = np.clip(joint_targets[i], *model.actuator_ctrlrange[i])
            # Apply the bounded increment to the existing actuator targets.
            action[:6] = np.clip(joint_targets - data.ctrl[:6],
                                 -PAD_ALIGN_JOINT_STEP_RAD, PAD_ALIGN_JOINT_STEP_RAD)
            if not np.all(np.isfinite(action)):
                raise ValueError("Nonfinite pad alignment action")

            xy_error = float(np.linalg.norm(error[:2]))
            z_error = abs(float(error[2]))
            aligned = (xy_error <= PAD_ALIGN_XY_TOL_M
                       and z_error <= PAD_ALIGN_Z_TOL_M
                       and np.linalg.norm(rotation_error) <= 0.15)
            if self.pad_align_closing and (
                xy_error > PAD_ALIGN_REOPEN_TOL_M or z_error > PAD_ALIGN_REOPEN_TOL_M
            ):
                self.pad_align_closing = False
                self.pad_align_ready_steps = 0
            if not self.pad_align_closing:
                # Require a physically open command target and several aligned
                # simulation steps before issuing CLOSE. Never close on timeout.
                if aligned and float(data.ctrl[6]) <= 5.0:
                    self.pad_align_ready_steps += 1
                else:
                    self.pad_align_ready_steps = 0
                if self.pad_align_ready_steps >= PAD_ALIGN_SETTLE_STEPS:
                    self.pad_align_closing = True
            action[6] = (PHYSICAL_GRIP_DELTA_MAX if self.pad_align_closing
                         else -PHYSICAL_GRIP_DELTA_MAX)
            diag["grasp_supervisor_state"] = (
                "pad_closing" if self.pad_align_closing else "pad_align_open"
            )
            diag["pad_alignment_ready_steps"] = int(self.pad_align_ready_steps)
            if self._episode_steps % 10 == 0:
                print(f"PAD_ALIGN xy={xy_error:.4f} z={z_error:.4f} "
                      f"mid=({mid[0]:.3f},{mid[1]:.3f},{mid[2]:.3f}) "
                      f"state={diag['grasp_supervisor_state']} grip={action[6]:.1f}")
        except (AttributeError, IndexError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            # Visible failure: keep the arm still and open the fingers. Do not
            # silently fall back to the known-failing pinch-centered close.
            action[:] = 0.0
            action[6] = -PHYSICAL_GRIP_DELTA_MAX
            self.pad_align_ready_steps = 0
            self.pad_align_closing = False
            diag["grasp_supervisor_state"] = "pad_align_error"
            diag["pad_alignment_error"] = str(exc)
            if self._episode_steps % 10 == 0:
                print(f"PAD_ALIGN ERROR: {exc}")
        return np.clip(action, low, high), diag

    def _scaled_residual(self, action: np.ndarray) -> tuple[np.ndarray, float]:
        action = np.asarray(action, dtype=np.float32)
        gate = self._gate_value()

        arm_scale = self.arm_authority_scale if self.shift_adaptation_active else 1.0
        grip_scale = self.grip_authority_scale if self.shift_adaptation_active else 1.0

        residual = np.zeros(7, dtype=np.float32)
        residual[:6] = gate * v2.ARM_RESIDUAL_LIMIT * arm_scale * action[:6]

        # Preserve the original gripper-residual phases. During diagnosed
        # mass/combined GRASP/LIFT, grip_scale is zero and the nominal gripper
        # command is used in step() below.
        if (
            self.task == "pick_and_place"
            and self.current_phase in ("DESCEND", "GRASP", "LIFT", "RELEASE")
        ):
            residual[6] = (
                gate * v2.GRIP_RESIDUAL_LIMIT * grip_scale * action[6]
            )

        return residual, gate

    def _ensure_reacquire_horizon(self) -> None:
        """Keep a bounded amount of simulation time after a valid grasp retry.

        PickPlaceEnv truncates using ``base.max_steps``.  A retry that starts near
        the original 900-step horizon otherwise gets killed before the nominal
        PRE_GRASP -> DESCEND -> GRASP -> LIFT -> TRANSPORT -> RELEASE sequence
        has time to finish.  We extend only when a real reacquire is active.
        """
        if self.task != "pick_and_place" or not (
            self.nominal_reacquire_active or self.v2_rescue_active
        ):
            return
        try:
            now = int(getattr(self.base, "_step_count", self._episode_steps))
            current_max = int(getattr(self.base, "max_steps", PICK_PLACE_MAX_STEPS))
            required = min(
                now + REACQUIRE_MIN_REMAINING_STEPS,
                REACQUIRE_ABSOLUTE_MAX_STEPS,
            )
            if current_max < required:
                self.base.max_steps = min(
                    REACQUIRE_ABSOLUTE_MAX_STEPS,
                    max(current_max + REACQUIRE_EXTENSION_STEPS, required),
                )
                self.nominal_reacquire_horizon_extensions += 1
        except Exception:
            pass

    def _update_phase_and_recovery(
        self, target_pos: np.ndarray, info: dict[str, Any]
    ) -> bool:
        """V2 phase machine with contact-honest manipulation transitions."""
        if self.task == "switch":
            phase = self.current_phase
            self.phase_steps += 1
            target, align_only, xy_error = self._switch_geometry_target()
            tip = self.base.data.site_xpos[self.base.pinch_site_id]
            z_error = float(abs(tip[2] - target[2]))
            advance = (phase == "APPROACH" and xy_error <= 0.008 + 1e-9
                       and z_error < 0.020)
            advance = advance or (phase == "DESCEND" and not align_only
                                   and xy_error <= 0.008 + 1e-9 and z_error < 0.004)
            if advance:
                self.phase_idx = min(self.phase_idx + 1, len(self.phases) - 1)
                self.phase_steps = 0
                self.controller.on_phase_change()
            return False
        if self.task != "pick_and_place":
            return super()._update_phase_and_recovery(target_pos, info)

        # During the dedicated rescue RETREAT/OPEN stages, freeze the task phase
        # machine.  Recovery is: RETREAT_UP -> OPEN -> PRE_GRASP.
        if self.v2_rescue_active and (self.v2_rescue_retreat_active or self.v2_rescue_opening):
            info["v2_rescue_active"] = True
            info["v2_rescue_retreat_active"] = bool(self.v2_rescue_retreat_active)
            info["v2_rescue_opening"] = bool(self.v2_rescue_opening)
            return False

        # HARD V2 rescue uses the original V2 arm reference, but phase advancement
        # is contact-honest. The stock V2 waypoint rule can leave GRASP simply
        # because the TCP reached its waypoint; after a failed V5 attempt that can
        # produce LIFT with grasped=0. During rescue, GRASP -> LIFT is therefore
        # allowed ONLY after a real MuJoCo grasp is observed.
        if self.v2_rescue_active:
            phase = self.current_phase
            tip = self.base.data.site_xpos[self.base.pinch_site_id].copy()
            self.phase_steps += 1
            try:
                grasping_now = bool(self._is_grasping(info))
            except Exception:
                grasping_now = bool(info.get("is_grasping", False))

            info["v2_rescue_active"] = True
            info["v2_rescue_grasping"] = bool(grasping_now)

            if grasping_now:
                self.grasp_confirm_count += 1
                if not self.ever_grasped:
                    self.ever_grasped = True
                    self.first_grasp_step = int(self._episode_steps + 1)
            else:
                self.grasp_confirm_count = 0

            # Never lift an empty gripper.
            if phase == "GRASP":
                if self.grasp_confirm_count >= GRASP_CONFIRM_STEPS:
                    self.grasp_confirmed = True
                    self.phase_idx = self.phase_to_index["LIFT"]
                    self.phase_steps = 0
                    self.lost_grasp_steps = 0
                    self.controller.on_phase_change()
                    if self.first_lift_step is None:
                        self.first_lift_step = int(self._episode_steps + 1)
                    print(
                        f"V2_RESCUE GRASP CONFIRMED step={self._episode_steps + 1} "
                        f"grip_ctrl={float(self.base.data.ctrl[6]):.1f}"
                    )
                    self._prev_grasp = True
                    return False

                # If closure timed out without contact, reopen fully and retry
                # around the cube's live position instead of entering LIFT.
                if self.phase_steps > int(v2.pid.PHASE_TIMEOUT):
                    self.failed_grasp_attempts += 1
                    self.initial_obj = self.base._cube_pos().copy()
                    self.phase_idx = self.phase_to_index["PRE_GRASP"]
                    self.phase_steps = 0
                    self.lost_grasp_steps = 0
                    self.grasp_confirm_count = 0
                    self.grasp_confirmed = False
                    self.v2_rescue_retreat_active = True
                    self.v2_rescue_retreat_steps = 0
                    try:
                        tip_now = np.asarray(
                            self.base.data.site_xpos[self.base.pinch_site_id],
                            dtype=np.float64,
                        ).copy()
                        self.v2_rescue_retreat_target = tip_now.copy()
                        self.v2_rescue_retreat_target[2] += 0.10
                    except Exception:
                        self.v2_rescue_retreat_target = np.full(3, np.nan, dtype=np.float64)
                    self.v2_rescue_opening = False
                    self.v2_rescue_open_steps = 0
                    self.v2_rescue_open_settle_remaining = 10
                    self.controller.on_phase_change()
                    print(
                        f"V2_RESCUE GRASP MISS -> REOPEN step={self._episode_steps + 1}"
                    )
                    self._prev_grasp = False
                    return True

                self._prev_grasp = bool(grasping_now)
                return False

            if phase in ("LIFT", "TRANSPORT"):
                if not grasping_now:
                    self.lost_grasp_steps += 1
                else:
                    self.lost_grasp_steps = 0
                if self.lost_grasp_steps >= int(v2.RECOVERY_LOST_GRASP_STEPS):
                    self.initial_obj = self.base._cube_pos().copy()
                    self.phase_idx = self.phase_to_index["PRE_GRASP"]
                    self.phase_steps = 0
                    self.lost_grasp_steps = 0
                    self.grasp_confirm_count = 0
                    self.grasp_confirmed = False
                    self.ever_grasped = False
                    self.v2_rescue_retreat_active = True
                    self.v2_rescue_retreat_steps = 0
                    try:
                        tip_now = np.asarray(
                            self.base.data.site_xpos[self.base.pinch_site_id],
                            dtype=np.float64,
                        ).copy()
                        self.v2_rescue_retreat_target = tip_now.copy()
                        self.v2_rescue_retreat_target[2] += 0.10
                    except Exception:
                        self.v2_rescue_retreat_target = np.full(3, np.nan, dtype=np.float64)
                    self.v2_rescue_opening = False
                    self.v2_rescue_open_steps = 0
                    self.v2_rescue_open_settle_remaining = 10
                    self.controller.on_phase_change()
                    print(
                        f"V2_RESCUE LOST CUBE -> REOPEN step={self._episode_steps + 1}"
                    )
                    self._prev_grasp = False
                    return True

            advance = False

            # PRE_GRASP and DESCEND use the ORIGINAL V2 phase rules.
            # Rescue first restores the arm to the known-good V2 ready pose,
            # so the original V2 IK/PID path is valid again.
            if phase in ("PRE_GRASP", "DESCEND"):
                advance = v2._should_advance_task(
                    self.task,
                    phase,
                    self.phase_steps,
                    tip,
                    target_pos,
                    self.base,
                )
                if advance:
                    next_phase = "DESCEND" if phase == "PRE_GRASP" else "GRASP"
                    self.phase_idx = self.phase_to_index[next_phase]
                    self.phase_steps = 0
                    try:
                        self.controller.on_phase_change()
                    except Exception:
                        pass
                    print(
                        f"V5_HOME_V2 ADVANCE {phase}->{next_phase} "
                        f"step={self._episode_steps + 1}"
                    )

            elif phase == "RELEASE":
                advance = bool(info.get("is_success", False)) or bool(
                    info.get("in_box", False) and not grasping_now
                )
                if advance:
                    self.phase_idx = min(self.phase_idx + 1, len(self.phases) - 1)
                    self.phase_steps = 0
                    self.controller.on_phase_change()

            elif phase in ("LIFT", "TRANSPORT"):
                advance = bool(grasping_now) and v2._should_advance_task(
                    self.task, phase, self.phase_steps, tip, target_pos, self.base
                )
                if advance:
                    self.phase_idx = min(self.phase_idx + 1, len(self.phases) - 1)
                    self.phase_steps = 0
                    self.controller.on_phase_change()

            else:
                advance = v2._should_advance_task(
                    self.task, phase, self.phase_steps, tip, target_pos, self.base
                )
                if advance:
                    self.phase_idx = min(self.phase_idx + 1, len(self.phases) - 1)
                    self.phase_steps = 0
                    self.controller.on_phase_change()

            self._prev_grasp = bool(grasping_now)
            return False

        phase_before = self.current_phase
        tip = self.base.data.site_xpos[self.base.pinch_site_id].copy()
        self.phase_steps += 1

        try:
            grasping_now = bool(self._is_grasping(info))
        except Exception:
            grasping_now = bool(info.get("is_grasping", False))

        if grasping_now and not self.ever_grasped:
            self.ever_grasped = True
            self.first_grasp_step = int(self._episode_steps + 1)
            self.nominal_reacquire_active = False

        if self._prev_grasp and not grasping_now and not bool(info.get("in_box", False)):
            self._drops += 1

        if phase_before == "GRASP":
            self.grasp_confirm_count = (
                self.grasp_confirm_count + 1 if grasping_now else 0
            )
            if self.grasp_confirm_count >= GRASP_CONFIRM_STEPS:
                self.grasp_confirmed = True
                self.phase_idx = self.phase_to_index["LIFT"]
                self.phase_steps = 0
                self.lost_grasp_steps = 0
                self.controller.on_phase_change()
                if self.first_lift_step is None:
                    self.first_lift_step = int(self._episode_steps + 1)
                self._prev_grasp = grasping_now
                return False

            if (
                self.enable_recovery
                and self.phase_steps > SHIFT_GRASP_RETRY_STEPS
                and not grasping_now
            ):
                if self.nominal_reacquire_count >= REACQUIRE_MAX_ATTEMPTS:
                    # Bounded retries: do not create an endless PRE_GRASP loop.
                    self._prev_grasp = grasping_now
                    return False

                live_cube = self.base._cube_pos().copy()
                self.initial_obj = live_cube
                self.nominal_reacquire_last_cube = np.asarray(
                    live_cube, dtype=np.float64
                ).copy()
                self.phase_idx = self.phase_to_index["PRE_GRASP"]
                self.phase_steps = 0
                self.lost_grasp_steps = 0
                self.grasp_confirm_count = 0
                self.grasp_confirmed = False
                self.controller.on_phase_change()
                if self.v5_grasp is not None:
                    self.v5_grasp.reset()

                # HARD FALLBACK: from this point, execute the original V2
                # Pick&Place controller and its original phase machine.
                self.v2_rescue_active = True
                self.v2_rescue_activations += 1
                # First retreat vertically to a safe height with the gripper state
                # unchanged.  Only after the retreat completes do we freeze the arm
                # and physically reopen the fingers.
                self.v2_rescue_retreat_active = True
                self.v2_rescue_retreat_steps = 0
                try:
                    tip_now = np.asarray(
                        self.base.data.site_xpos[self.base.pinch_site_id],
                        dtype=np.float64,
                    ).copy()
                    retreat_target = tip_now.copy()
                    retreat_target[2] += 0.10
                    self.v2_rescue_retreat_target = retreat_target
                except Exception:
                    self.v2_rescue_retreat_target = np.full(3, np.nan, dtype=np.float64)
                self.v2_rescue_opening = False
                self.v2_rescue_open_steps = 0
                self.v2_rescue_open_settle_remaining = 10
                self.v2_rescue_fast_stage = "idle"
                self.v2_rescue_fast_steps = 0
                print(
                    f"HARD_V2_RESCUE START step={self._episode_steps + 1} "
                    f"cube=({live_cube[0]:.3f},{live_cube[1]:.3f},{live_cube[2]:.3f}) "
                    "controller=v2_approach_pad_grasp residual=OFF"
                )
                self.nominal_reacquire_active = True
                self.nominal_reacquire_count += 1
                self._ensure_reacquire_horizon()
                self._recoveries += 1
                self.failed_grasp_attempts += 1
                info["v2_rescue_started"] = True
                info["v2_rescue_cube_x"] = float(live_cube[0])
                info["v2_rescue_cube_y"] = float(live_cube[1])
                info["v2_rescue_cube_z"] = float(live_cube[2])
                self._prev_grasp = grasping_now
                return True

            self._prev_grasp = grasping_now
            return False

        if phase_before in ("LIFT", "TRANSPORT") and not grasping_now:
            self.lost_grasp_steps += 1
        else:
            self.lost_grasp_steps = 0

        grace_active = bool(
            self.shift_adaptation_active
            and self.ever_grasped
            and phase_before == "LIFT"
            and self.recovery_grace_remaining > 0
            and not grasping_now
        )
        if grace_active:
            self.recovery_grace_remaining -= 1
            info["recovery_grace_active"] = True

        recovered = False
        lost_after_grasp = (
            self.lost_grasp_steps >= v2.RECOVERY_LOST_GRASP_STEPS
        )
        if self.enable_recovery and lost_after_grasp and not grace_active:
            self.initial_obj = self.base._cube_pos().copy()
            self.phase_idx = self.phase_to_index["PRE_GRASP"]
            self.phase_steps = 0
            self.lost_grasp_steps = 0
            self.grasp_confirm_count = 0
            self.grasp_confirmed = False
            self.controller.on_phase_change()
            if self.v5_grasp is not None:
                self.v5_grasp.reset()
            self._recoveries += 1
            recovered = True

        advance = False
        if not recovered:
            if phase_before in ("LIFT", "TRANSPORT"):
                # Never carry an empty gripper forward. The nominal waypoint
                # rule only checks tip position; V5 also requires the cube to
                # still be physically held by both pads.
                advance = bool(grasping_now) and v2._should_advance_task(
                    self.task,
                    phase_before,
                    self.phase_steps,
                    tip,
                    target_pos,
                    self.base,
                )
            elif phase_before == "RELEASE":
                in_box = bool(info.get("in_box", False))
                released_success = bool(
                    info.get("is_success", False)
                    or (in_box and not grasping_now)
                )
                if released_success:
                    advance = True
                elif (
                    self.enable_recovery
                    and not grasping_now
                    and self.phase_steps > v2.pid.RELEASE_HOLD_STEPS
                ):
                    # The cube was let go outside the tray. Return to the
                    # nominal pre-grasp path using the cube's live position.
                    self.initial_obj = self.base._cube_pos().copy()
                    self.phase_idx = self.phase_to_index["PRE_GRASP"]
                    self.phase_steps = 0
                    self.lost_grasp_steps = 0
                    self.grasp_confirm_count = 0
                    self.grasp_confirmed = False
                    self.controller.on_phase_change()
                    if self.v5_grasp is not None:
                        self.v5_grasp.reset()
                    self._recoveries += 1
                    recovered = True
                else:
                    advance = False
            else:
                advance = v2._should_advance_task(
                    self.task,
                    phase_before,
                    self.phase_steps,
                    tip,
                    target_pos,
                    self.base,
                )

        if not recovered and advance:
            self.phase_idx = min(self.phase_idx + 1, len(self.phases) - 1)
            self.phase_steps = 0
            self.controller.on_phase_change()

        if self.current_phase == "LIFT" and self.first_lift_step is None:
            self.first_lift_step = int(self._episode_steps + 1)

        self._prev_grasp = grasping_now
        return recovered

    def step(self, residual_action: np.ndarray):
        """Clean V5 execution path.

        Order of authority:
          1. original V2 reference trajectory,
          2. bounded residual adaptation,
          3. physical pad-midpoint alignment during GRASP,
          4. V5PickPlaceGrasp for the remaining nominal manipulation phases.

        No legacy fast-recenter / commit-grasp / microcenter / vertical-align
        controller is active in this method.
        """
        pick_contact_fault = (
            self.task == "pick_and_place"
            and self.shift_type in ("mass", "friction", "combined")
        )
        contact_ready = True
        if pick_contact_fault and not self.shift_applied and self._episode_steps >= self.shift_step:
            # Inject load/contact-dependent faults only during a loaded lift.
            # The scheduled step is a lower bound, not a promise to inject
            # before the fault can produce a measurable physical effect.
            bilateral, _, _, _ = self._direct_grasp_contacts()
            contact_ready = bool(bilateral and self.current_phase == "LIFT")
        if (
            not self.shift_applied
            and self.shift_type != "normal"
            and self._episode_steps >= self.shift_step
            and contact_ready
        ):
            self._apply_shift()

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

        if self.task == "switch" and self.current_phase in ("DESCEND", "PRESS"):
            _, align_only, _ = self._switch_geometry_target()
            if align_only:
                residual[:] = 0.0
                disturbance[:] = 0.0
                gate = 0.0

        # Before the first real grasp under mass/combined shift, preserve the
        # proven nominal arm path.  Detection/diagnosis continue to run, but no
        # learned residual or injected disturbance perturbs acquisition.
        pregrasp_observe_only = bool(
            self.task == "pick_and_place"
            and self.shift_applied
            and self.shift_diagnosis in ("mass", "combined")
            and not self.ever_grasped
            and self.current_phase in ("APPROACH", "PRE_GRASP", "DESCEND", "GRASP")
        )
        if pregrasp_observe_only:
            residual[:] = 0.0
            disturbance[:] = 0.0
            gate = 0.0

        commanded = np.clip(
            ref_action + disturbance + residual,
            self.base.action_space.low,
            self.base.action_space.high,
        )

        # V2 approach recovery after a failed grasp: no residual or disturbance.
        # The physical pad aligner still owns GRASP acquisition.  Before V2 is allowed to approach again, execute
        # an explicit OPEN stage and hold the arm still until the physical
        # accumulated gripper actuator is actually near zero.
        if self.task == "pick_and_place" and self.v2_rescue_active:
            residual[:] = 0.0
            disturbance[:] = 0.0
            gate = 0.0

            if self.v2_rescue_retreat_active and not self.ever_grasped:
                # HOME_THEN_OPEN:
                # Failed grasp can leave the wrist/gripper in a bad orientation.
                # Return only the arm actuators to the exact known-good V2 ready
                # pose. The cube and target box are NOT reset.
                ready = np.array(
                    [0.0, -1.6, 1.6, -1.6, -1.57, 0.0],
                    dtype=np.float64,
                )
                try:
                    ctrl_now = np.asarray(self.base.data.ctrl[:6], dtype=np.float64)
                    err = ready - ctrl_now
                    commanded[:] = 0.0
                    commanded[:6] = np.clip(
                        err,
                        self.base.action_space.low[:6],
                        self.base.action_space.high[:6],
                    )
                    commanded[6] = 0.0
                    pos_err = float(np.linalg.norm(err))
                except Exception:
                    commanded[:] = 0.0
                    pos_err = float("inf")

                self.v2_rescue_retreat_steps += 1
                home_done = bool(
                    (np.isfinite(pos_err) and pos_err <= 0.06)
                    or self.v2_rescue_retreat_steps >= 90
                )

                if home_done:
                    self.v2_rescue_retreat_active = False
                    self.v2_rescue_retreat_steps = 0
                    self.v2_rescue_opening = True
                    self.v2_rescue_open_steps = 0
                    self.v2_rescue_open_settle_remaining = 12
                    commanded[:] = 0.0
                    try:
                        self.controller.reset()
                        self.controller.on_phase_change()
                    except Exception:
                        pass
                    print(
                        f"V2_RESCUE HOME COMPLETE step={self._episode_steps + 1} "
                        f"joint_err={pos_err:.4f} -> OPEN"
                    )
                elif self._episode_steps % 5 == 0:
                    print(
                        f"V2_RESCUE HOME phase={self.current_phase} "
                        f"joint_err={pos_err:.4f} "
                        f"steps={self.v2_rescue_retreat_steps}"
                    )

            elif self.v2_rescue_opening and not self.ever_grasped:
                # Freeze the arm while reopening.  Negative action opens the
                # incremental [0,255] gripper controller used by PickPlaceEnv.
                commanded[:] = 0.0
                try:
                    ctrl_now = float(self.base.data.ctrl[6])
                except Exception:
                    ctrl_now = PHYSICAL_GRIP_CLOSED_TARGET

                open_eps = 5.0
                # Keep issuing OPEN even after ctrl reaches zero.  The actuator
                # target can hit zero long before the physical finger links have
                # finished moving, which was exactly what the terminal trace showed.
                commanded[6] = float(np.clip(
                    -PHYSICAL_GRIP_DELTA_MAX,
                    self.base.action_space.low[6],
                    self.base.action_space.high[6],
                ))
                self.v2_rescue_open_steps += 1

                if ctrl_now <= open_eps:
                    if self.v2_rescue_open_settle_remaining > 0:
                        self.v2_rescue_open_settle_remaining -= 1
                    else:
                        # Only now release the arm to PRE_GRASP.
                        self.v2_rescue_opening = False
                        self.v2_rescue_open_steps = 0
                        self.initial_obj = self.base._cube_pos().copy()
                        self.phase_idx = self.phase_to_index["PRE_GRASP"]
                        self.phase_steps = 0
                        self.lost_grasp_steps = 0
                        self.grasp_confirm_count = 0
                        self.grasp_confirmed = False
                        self.v2_rescue_fast_stage = "v2_exact"
                        self.v2_rescue_fast_steps = 0
                        try:
                            self.controller.reset()
                            self.controller.on_phase_change()
                        except Exception:
                            pass
                        commanded[6] = 0.0
                        print(
                            f"V5B_V2EXACT OPEN COMPLETE step={self._episode_steps + 1} "
                            f"grip_ctrl={ctrl_now:.1f} -> ORIGINAL_V2_PRE_GRASP"
                        )

                if self._episode_steps % 5 == 0:
                    try:
                        left_ids = [int(x) for x in self.base.left_pad_ids]
                        right_ids = [int(x) for x in self.base.right_pad_ids]
                        lpad = np.mean(self.base.data.geom_xpos[left_ids], axis=0)
                        rpad = np.mean(self.base.data.geom_xpos[right_ids], axis=0)
                        pad_gap = float(np.linalg.norm(np.asarray(lpad) - np.asarray(rpad)))
                    except Exception:
                        pad_gap = float("nan")
                    print(
                        f"V2_RESCUE OPENING phase={self.current_phase} "
                        f"grip_ctrl={ctrl_now:.1f} grip_cmd={float(commanded[6]):.1f} "
                        f"settle={self.v2_rescue_open_settle_remaining} "
                        f"pad_gap={pad_gap:.4f} open_steps={self.v2_rescue_open_steps}"
                    )
            else:
                # Original V2 approach after HOME + OPEN. Physical pad
                # alignment below owns GRASP in both normal and rescue modes.
                if self.current_phase == "PRE_GRASP" and self.phase_steps == 0:
                    try:
                        self.initial_obj = self.base._cube_pos().copy()
                    except Exception:
                        pass

                phase = self.current_phase
                ref_action, target_pos = v2.HybridResidualTaskEnv._reference_action(self)
                commanded = np.clip(
                    ref_action,
                    self.base.action_space.low,
                    self.base.action_space.high,
                ).astype(np.float32)

                # Keep fingers open during approach, close only in GRASP.
                if phase in ("PRE_GRASP", "DESCEND"):
                    commanded[6] = float(np.clip(
                        -PHYSICAL_GRIP_DELTA_MAX,
                        self.base.action_space.low[6],
                        self.base.action_space.high[6],
                    ))
                elif phase in ("GRASP", "LIFT", "TRANSPORT"):
                    commanded[6] = float(np.clip(
                        PHYSICAL_GRIP_DELTA_MAX,
                        self.base.action_space.low[6],
                        self.base.action_space.high[6],
                    ))
                elif phase == "RELEASE":
                    commanded[6] = float(np.clip(
                        -PHYSICAL_GRIP_DELTA_MAX,
                        self.base.action_space.low[6],
                        self.base.action_space.high[6],
                    ))

                if self._episode_steps % 10 == 0:
                    try:
                        cube_dbg = np.asarray(self.base._cube_pos(), dtype=np.float64)
                        tip_dbg = np.asarray(
                            self.base.data.site_xpos[self.base.pinch_site_id],
                            dtype=np.float64,
                        )
                        print(
                            f"V5_HOME_V2 phase={phase} "
                            f"xy={np.linalg.norm(tip_dbg[:2]-cube_dbg[:2]):.4f} "
                            f"z={tip_dbg[2]-cube_dbg[2]:.4f} "
                            f"gctrl={float(self.base.data.ctrl[6]):.1f} "
                            f"gcmd={float(commanded[6]):.1f}"
                        )
                    except Exception:
                        pass

        # Recovery fallback: replay the proven original V2/PID ARM path from the
        # cube's live position.  During PRE_GRASP/DESCEND we also make sure the
        # incremental gripper actuator is physically reopened; a zero reference
        # command would otherwise leave it saturated closed from the failed attempt.
        # When the nominal path reaches GRASP, the dedicated grasp supervisor is
        # re-enabled as the sole final authority for the actual close/contact search.
        if (
            self.task == "pick_and_place"
            and self.nominal_reacquire_active
            and not self.v2_rescue_active
            and not self.ever_grasped
            and self.current_phase in ("PRE_GRASP", "DESCEND", "GRASP")
        ):
            commanded = np.clip(
                ref_action,
                self.base.action_space.low,
                self.base.action_space.high,
            )
            residual[:] = 0.0
            disturbance[:] = 0.0
            gate = 0.0

            # PickPlaceEnv uses incremental action[6] with an accumulated ctrl
            # in [0,255].  Explicitly reopen before the retry so the fingers can
            # approach around the cube instead of arriving already fully closed.
            if self.current_phase in ("PRE_GRASP", "DESCEND"):
                # HARD OPEN-UNTIL-GRASP RULE for nominal reacquire too.
                # 0.0 means "hold current actuator target" in this incremental
                # gripper interface; therefore always send a negative command
                # during approach so the gripper stays physically open.
                commanded[6] = float(np.clip(
                    -PHYSICAL_GRIP_DELTA_MAX,
                    self.base.action_space.low[6],
                    self.base.action_space.high[6],
                ))

        # Keep the existing supervisor outside GRASP. The integrated physical
        # pad aligner below handles acquisition, including rescue attempts.
        self.v5_grasp_diag = {}
        use_v5_grasp_supervisor = bool(
            self.v5_grasp is not None
            and not self.v2_rescue_active
            and self.current_phase != "GRASP"
            and (
                not self.nominal_reacquire_active
                or self.ever_grasped
                or self.current_phase == "GRASP"
                or self.current_phase in ("LIFT", "TRANSPORT", "RELEASE")
            )
        )
        if use_v5_grasp_supervisor:
            commanded, self.v5_grasp_diag = self.v5_grasp.apply(
                phase=self.current_phase,
                commanded=commanded,
                base=self.base,
                action_low=self.base.action_space.low,
                action_high=self.base.action_space.high,
            )
            self.grasp_supervisor_apply_count += 1
            self.v5_grasp_diag["grasp_supervisor_apply_count"] = int(
                self.grasp_supervisor_apply_count
            )

        # A single acquisition authority: pad midpoint, not pinch_site.
        # The existing contact-confirmation phase updater still owns LIFT.
        if (
            self.task == "pick_and_place"
            and self.current_phase == "GRASP"
            and not self.v2_rescue_retreat_active
            and not self.v2_rescue_opening
        ):
            residual[:] = 0.0
            disturbance[:] = 0.0
            gate = 0.0
            commanded, self.v5_grasp_diag = self._pad_midpoint_grasp_action(commanded)
            self.grasp_supervisor_apply_count += 1
            self.v5_grasp_diag["grasp_supervisor_apply_count"] = int(
                self.grasp_supervisor_apply_count
            )

        # If a nominal reacquire is active, guarantee enough remaining horizon
        # before stepping the simulator.  This prevents a valid retry from being
        # truncated at the original 900-step boundary.
        self._ensure_reacquire_horizon()

        if (self.task == "pick_and_place" and self.shift_adaptation_active
                and self.shift_diagnosis == "friction"
                and self.current_phase in ("LIFT", "TRANSPORT")):
            # Removing SAC alone does not bound the PID target's acceleration.
            # Limit both target increments and changes of increment after slip
            # while keeping the existing physical gripper hold and waypoints.
            limit = PICK_SLIP_JOINT_STEP_RAD
            previous = np.clip(self.last_commanded_action[:6], -limit, limit)
            desired = np.clip(commanded[:6], -limit, limit)
            commanded[:6] = previous + np.clip(desired - previous,
                -PICK_SLIP_JOINT_STEP_CHANGE_RAD, PICK_SLIP_JOINT_STEP_CHANGE_RAD)
            self.v5_grasp_diag["friction_motion_limited"] = True

        if self.task in ("switch", "push", "pick_and_place"):
            update_requested_arm_command(self.base, commanded)

        executed = commanded.copy()
        executed[:6] *= float(self.actuator_effectiveness)

        self.last_reference_action = ref_action.astype(np.float32).copy()
        self.last_residual_action = residual.astype(np.float32).copy()
        self.last_executed_action = executed.astype(np.float32).copy()
        self.last_commanded_action = commanded.astype(np.float32).copy()
        self.last_reference_grip = float(ref_action[6])
        self.last_executed_grip = float(executed[6])

        obs, reward, terminated, truncated, info = self.base.step(executed)
        info = dict(info)
        if self.task == "switch":
            info.update(getattr(self, "switch_reference_diag", {}))
        if self.v5_grasp_diag:
            info.update(self.v5_grasp_diag)

        # Always use the V5 wrapper's phase updater.  During v2_rescue_active
        # that updater already reuses the original V2 waypoint/advance rules, but
        # adds the critical contact-honest GRASP guard (never LIFT with grasped=0)
        # and bounded reopen/retry behavior.
        recovered = self._update_phase_and_recovery(target_pos, info)

        # A recovery may start on the exact step where PickPlaceEnv reports
        # truncation.  If we just opened a valid bounded reacquire window, keep
        # the rollout alive; the base horizon has already been extended above.
        if (
            truncated
            and (self.nominal_reacquire_active or self.v2_rescue_active)
            and self.nominal_reacquire_count <= REACQUIRE_MAX_ATTEMPTS
            and int(getattr(self.base, "_step_count", self._episode_steps))
                < REACQUIRE_ABSOLUTE_MAX_STEPS
        ):
            self._ensure_reacquire_horizon()
            if int(getattr(self.base, "_step_count", self._episode_steps)) < int(getattr(self.base, "max_steps", REACQUIRE_ABSOLUTE_MAX_STEPS)):
                truncated = False
                info["reacquire_prevented_truncation"] = True

        if bool(info.get("arm_pushing", False)):
            self._collisions += 1

        reward = float(reward)
        if self.enable_residual:
            reward -= v2.RESIDUAL_COST * float(
                np.sum(np.square(np.asarray(residual_action, dtype=np.float32)))
            )
        if recovered:
            reward -= v2.RECOVERY_PENALTY

        self._episode_steps += 1
        residual_norm = float(np.linalg.norm(residual))
        self._residual_norm_sum += residual_norm
        self._gate_sum += gate

        try:
            cube = np.asarray(self.base._cube_pos(), dtype=np.float64)
            tip = np.asarray(
                self.base.data.site_xpos[self.base.pinch_site_id],
                dtype=np.float64,
            )
            self.last_tip_cube_xy_m = float(np.linalg.norm(tip[:2] - cube[:2]))
            self.last_tip_cube_z_m = float(tip[2] - cube[2])
            self.last_grasp_contact_like = bool(self._is_grasping(info))
        except Exception:
            pass

        # Keep supervisor diagnostics visible; do NOT overwrite
        # grasp_supervisor_state after merging self.v5_grasp_diag.
        info.update(
            {
                "phase": self.current_phase,
                "gate": float(gate),
                "recovered": bool(recovered),
                "recoveries": int(self._recoveries),
                "drops": int(self._drops),
                "collision_steps": int(self._collisions),
                "reference_action_norm": float(np.linalg.norm(ref_action)),
                "residual_action_norm": residual_norm,
                "final_error_m": self._final_error(info),
                "episode_steps": int(self._episode_steps),
                "mean_residual_norm": self._residual_norm_sum / max(1, self._episode_steps),
                "mean_gate": self._gate_sum / max(1, self._episode_steps),
                "shift_type": self.shift_type,
                "shift_applied": bool(self.shift_applied),
                "shift_applied_at": self.shift_applied_at,
                "actuator_effectiveness": float(self.actuator_effectiveness),
                "shift_adaptation_active": bool(self.shift_adaptation_active),
                "shift_diagnosis": str(self.shift_diagnosis),
                "recovery_grace_remaining": int(self.recovery_grace_remaining),
                "grasp_confirmed": bool(self.grasp_confirmed),
                "failed_grasp_attempts": int(self.failed_grasp_attempts),
                "reference_grip": float(self.last_reference_grip),
                "executed_grip": float(self.last_executed_grip),
                "actual_gripper_ctrl": float(self.base.data.ctrl[6]),
                "gripper_ctrl_value": float(self.base.data.ctrl[6]),
                "ever_grasped": bool(self.ever_grasped),
                "first_grasp_step": self.first_grasp_step,
                "first_lift_step": self.first_lift_step,
                "grasp_confirm_count": int(self.grasp_confirm_count),
                "grasp_left_contact": bool(self.last_grasp_left_contact),
                "grasp_right_contact": bool(self.last_grasp_right_contact),
                "grasp_contact_like": bool(self.last_grasp_contact_like),
                "tip_cube_xy_m": float(self.last_tip_cube_xy_m),
                "tip_cube_z_m": float(self.last_tip_cube_z_m),
                "grasp_supervisor_apply_count": int(self.grasp_supervisor_apply_count),
                "nominal_reacquire_active": bool(self.nominal_reacquire_active),
                "v2_rescue_active": bool(self.v2_rescue_active),
                "v2_rescue_activations": int(self.v2_rescue_activations),
                "nominal_reacquire_count": int(self.nominal_reacquire_count),
                "nominal_reacquire_horizon_extensions": int(
                    self.nominal_reacquire_horizon_extensions
                ),
                "nominal_reacquire_cube_x": float(self.nominal_reacquire_last_cube[0]),
                "nominal_reacquire_cube_y": float(self.nominal_reacquire_last_cube[1]),
                "nominal_reacquire_cube_z": float(self.nominal_reacquire_last_cube[2]),
                "base_max_steps": int(getattr(self.base, "max_steps", -1)),
            }
        )

        return self._features(obs), reward, terminated, truncated, info

# ---------------------------------------------------------------------------
# Dynamics consistency features
# ---------------------------------------------------------------------------
def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def diagnostic_signature(
    obs_t: np.ndarray,
    action_t: np.ndarray,
    obs_next: np.ndarray,
    pred_sindy: np.ndarray,
    pred_node: np.ndarray,
    tracking_error: float,
    task_error: float,
    gate: float,
) -> dict[str, float]:
    # Observation layout in this project:
    # arm q/qv (12), grip q/qv (2), tip xyz (3), object xyz (3), ...
    q = slice(0, 6)
    qv = slice(6, 12)
    cart = slice(14, 20)

    s_q = rmse(pred_sindy[q], obs_next[q])
    n_q = rmse(pred_node[q], obs_next[q])
    d_q = rmse(pred_sindy[q], pred_node[q])
    s_velocity = rmse(pred_sindy[qv], obs_next[qv])
    n_velocity = rmse(pred_node[qv], obs_next[qv])
    d_velocity = rmse(pred_sindy[qv], pred_node[qv])

    s_cart = rmse(pred_sindy[cart], obs_next[cart])
    n_cart = rmse(pred_node[cart], obs_next[cart])
    d_cart = rmse(pred_sindy[cart], pred_node[cart])

    sindy_reality = 0.4 * (s_q / JOINT_SCALE_RAD) + 0.6 * (
        s_cart / CART_SCALE_M
    )
    node_reality = 0.4 * (n_q / JOINT_SCALE_RAD) + 0.6 * (
        n_cart / CART_SCALE_M
    )
    reality = 0.5 * (sindy_reality + node_reality)
    disagreement = 0.4 * (d_q / JOINT_SCALE_RAD) + 0.6 * (
        d_cart / CART_SCALE_M
    )

    consensus_ratio = reality / (disagreement + 0.10)

    return {
        "sindy_velocity_error_rad_s": s_velocity,
        "node_velocity_error_rad_s": n_velocity,
        "velocity_disagreement_rad_s": d_velocity,
        "sindy_joint_error": s_q,
        "node_joint_error": n_q,
        "joint_disagreement": d_q,
        "sindy_cart_error_m": s_cart,
        "node_cart_error_m": n_cart,
        "cart_disagreement_m": d_cart,
        "sindy_reality_mismatch": float(sindy_reality),
        "node_reality_mismatch": float(node_reality),
        "reality_mismatch": float(reality),
        "model_disagreement": float(disagreement),
        "consensus_ratio": float(consensus_ratio),
        "action_norm": float(np.linalg.norm(action_t)),
        "tracking_error": float(tracking_error),
        "task_error": float(task_error),
        "gate": float(gate),
    }


SIGNATURE_COLUMNS = [
    "sindy_velocity_error_rad_s",
    "node_velocity_error_rad_s",
    "velocity_disagreement_rad_s",
    "sindy_joint_error",
    "node_joint_error",
    "joint_disagreement",
    "sindy_cart_error_m",
    "node_cart_error_m",
    "cart_disagreement_m",
    "sindy_reality_mismatch",
    "node_reality_mismatch",
    "reality_mismatch",
    "model_disagreement",
    "consensus_ratio",
    "action_norm",
    "tracking_error",
    "task_error",
    "gate",
]


# ---------------------------------------------------------------------------
# Nominal detector calibration
# ---------------------------------------------------------------------------
def scene_fingerprint(task: str = "pick_and_place") -> str:
    filenames = {"pick_and_place": "pick_and_place.xml", "push": "push.xml", "switch": "switch.xml"}
    scene = Path(__file__).resolve().with_name(filenames[task])
    if not scene.exists():
        raise FileNotFoundError(f"Missing task scene: {scene}")
    # Preserve the validated pick-and-place fingerprint contract.
    if task == "pick_and_place":
        return hashlib.sha256(scene.read_bytes()).hexdigest()
    digest = hashlib.sha256(task.encode() + scene.read_bytes())
    if task == "switch":
        digest.update(b"switch_reference_geometry_v1")
        # Fingerprint the unchanged measurement/model implementation. The
        # separate confirmation policy does not alter calibrated features.
        digest.update(scene.with_name("v5_switch_dynamics_observer.py").read_bytes())
        digest.update(scene.with_name("v5_switch_arm_observer.py").read_bytes())
    for name in ("task_envs.py", "trajectory_data.py"):
        content = scene.with_name(name).read_bytes()
        if name == "task_envs.py":
            # The push extension only adds passive measurement callbacks. Restore
            # the exact previous hook before hashing; all physical code stays hashed.
            content = content.replace(PUSH_ENV_BEFORE_HOOK.encode(), SWITCH_ENV_BEFORE_HOOK.encode())
            content = content.replace(PUSH_ENV_AFTER_HOOK.encode(), SWITCH_ENV_AFTER_HOOK.encode())
        if task == "push" and name == "task_envs.py":
            content = content.replace(SWITCH_ENV_BEFORE_HOOK.encode(), b"").replace(SWITCH_ENV_AFTER_HOOK.encode(), b"")
        digest.update(content)
    return digest.hexdigest()


SWITCH_ENV_BEFORE_HOOK = '            sensor = getattr(self, "switch_sensor_callback", None) if self.task == "switch" else None\n            sensor_state = None\n            if sensor is not None:\n                sensor_q = float(self.data.qpos[self.button_qpos_adr])\n                sensor_v = float(self.data.qvel[self.button_dof_adr])\n                if hasattr(sensor, "before_physics"):\n                    sensor_state = sensor.before_physics(self)\n'
SWITCH_ENV_AFTER_HOOK = '            if sensor is not None:\n                sensor(self, sensor_q, sensor_v)\n                if sensor_state is not None:\n                    sensor.after_physics(self, sensor_state)\n'

PUSH_ENV_BEFORE_HOOK = '            sensor = getattr(self, "switch_sensor_callback", None) if self.task in ("switch", "push") else None\n            sensor_state = None\n            if sensor is not None:\n                sensor_q = float(self.data.qpos[self.button_qpos_adr]) if self.task == "switch" else 0.\n                sensor_v = float(self.data.qvel[self.button_dof_adr]) if self.task == "switch" else 0.\n                if hasattr(sensor, "before_physics"):\n                    sensor_state = sensor.before_physics(self)\n'
PUSH_ENV_AFTER_HOOK = '            if sensor is not None:\n                if self.task == "switch":\n                    sensor(self, sensor_q, sensor_v)\n                if sensor_state is not None:\n                    sensor.after_physics(self, sensor_state)\n'

SHIFT_STEP_OVERRIDE = None


def scenario_shift_step(task: str, scheduled: int) -> int:
    if SHIFT_STEP_OVERRIDE is not None:
        return int(SHIFT_STEP_OVERRIDE)
    # Pick faults must be injected during bilateral grasp/lift contact so their
    # physical effects are observable by the contact and payload monitors.
    if task == "pick_and_place":
        return 260 + (int(scheduled) % 16)
    # Short contact tasks may finish before the old pick-and-place schedule.
    return int(scheduled) if task == "pick_and_place" else 20


def payload_observer_enabled(task: str) -> bool:
    return bool(PAYLOAD_OBSERVER_ENABLED and task == "pick_and_place")


def nominal_monitor_samples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use exactly the online sample interval, phase resets, and EMA."""
    result = []
    previous_key = None
    ema = {}
    keys = ("sindy_reality_mismatch", "node_reality_mismatch", "model_disagreement",
            "sindy_velocity_error_rad_s", "node_velocity_error_rad_s", "velocity_disagreement_rad_s")
    for row in rows:
        if int(row["step"]) % MONITOR_EVERY_N_STEPS:
            continue
        key = (int(row["episode"]), str(row["phase"]))
        if key != previous_key:
            ema = {}
            previous_key = key
        sample = dict(row)
        for name in keys:
            value = float(row[name])
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"Invalid nominal detector sample: {name}={value}")
            ema[name] = value if name not in ema else (1.0 - EMA_ALPHA) * ema[name] + EMA_ALPHA * value
            sample[name] = float(ema[name])
        result.append(sample)
    return result


# Added observable: ideal virtual tactile forces and payload accelerometer.
# This is an extra sensor branch, not a learned-model detection improvement.
PAYLOAD_OBSERVER_ENABLED = True
PAYLOAD_MASS_WINDOW = 5
PAYLOAD_MIN_CALIBRATION_SAMPLES = 30


def payload_mass_from_measurements(force_world, acceleration_world, gravity_world):
    """Newton's law F_contact = m * (a - g), for a free COM-centred cube."""
    force = np.asarray(force_world, dtype=np.float64)
    excitation = np.asarray(acceleration_world, dtype=np.float64) - np.asarray(gravity_world, dtype=np.float64)
    if not np.all(np.isfinite(force)) or not np.all(np.isfinite(excitation)):
        return None
    norm = float(np.linalg.norm(excitation))
    gravity_norm = float(np.linalg.norm(gravity_world))
    if gravity_norm < 1.0 or norm < 0.5 * gravity_norm or norm > 3.0 * gravity_norm:
        return None
    mass = float(np.dot(force, excitation) / np.dot(excitation, excitation))
    if mass <= 0.0 or not np.isfinite(mass):
        return None
    # Reject unaccounted forces, sensor/frame errors and collisions.
    residual = float(np.linalg.norm(force - mass * excitation) / max(np.linalg.norm(force), EPS))
    if residual > 0.10:
        return None
    return mass


class PayloadForceObserver:
    """Read-only simulated sensor adapter. Never accesses live body_mass/inertia.

    Only supports the project's unactuated free-joint cube with COM at its body
    origin. qacc's translational components represent an ideal accelerometer;
    mj_contactForce represents ideal tactile force sensing. Both come from the
    same last solver evaluation. No mj_forward/step or extra MjModel is created.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.samples = deque(maxlen=PAYLOAD_MASS_WINDOW)
        self.previous_step = None

    def sample(self, env, step):
        result = {"payload_sensor_valid": False, "payload_mass_sample_kg": float("nan"),
                  "payload_mass_estimate_kg": float("nan"),
                  "payload_contact_force_z_n": float("nan"),
                  "payload_acceleration_z_m_s2": float("nan"),
                  "payload_sensor_status": "not_holding"}
        if int(step) % MONITOR_EVERY_N_STEPS:
            return result
        if self.previous_step is not None and int(step) <= self.previous_step:
            self.reset()
        self.previous_step = int(step)
        def invalid(reason):
            self.samples.clear()
            result["payload_sensor_status"] = reason
            return result
        if env.task != "pick_and_place" or str(env.current_phase) not in ("LIFT", "TRANSPORT"):
            return invalid("not_holding")
        model, data = env.base.model, env.base.data
        try:
            bid = int(env.base.cube_bid)
            dof = int(env.base.cube_dof_adr)
            jid = int(model.body_jntadr[bid])
            if (int(model.body_jntnum[bid]) != 1 or int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_FREE)
                or int(model.jnt_dofadr[jid]) != dof or int(model.body_parentid[bid]) != 0
                or np.linalg.norm(model.body_ipos[bid]) > 1e-8
                or np.linalg.norm(model.dof_armature[dof:dof+6]) > 1e-8):
                return invalid("unsupported_payload_layout")
            # Passive forces or direct external disturbances violate this sensor equation.
            for field_name in ("qfrc_passive", "qfrc_applied", "qfrc_actuator"):
                if np.linalg.norm(getattr(data, field_name)[dof:dof+6]) > 1e-7:
                    return invalid("unmeasured_joint_force")
            if np.linalg.norm(data.xfrc_applied[bid]) > 1e-7:
                return invalid("unmeasured_external_force")
            left_ids = {int(x) for x in env.base.left_pad_ids}
            right_ids = {int(x) for x in env.base.right_pad_ids}
            # Include additional finger collision geoms, identified geometrically,
            # in addition to explicit pad IDs; require force-bearing both sides.
            for gid in range(int(model.ngeom)):
                body = int(model.geom_bodyid[gid])
                label = ((mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "") + " " +
                         (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or "")).lower()
                if any(token in label for token in ("finger", "pad", "jaw", "gripper")):
                    if "left" in label: left_ids.add(gid)
                    if "right" in label: right_ids.add(gid)
            force = np.zeros(3, dtype=np.float64)
            sides = set()
            for i in range(int(data.ncon)):
                contact = data.contact[i]
                g1, g2 = int(contact.geom1), int(contact.geom2)
                if g1 < 0 or g2 < 0 or int(contact.efc_address) < 0:
                    continue
                b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
                if b1 == bid and b2 != bid:
                    sign, other = -1.0, g2
                elif b2 == bid and b1 != bid:
                    sign, other = 1.0, g1
                else:
                    continue
                local = np.zeros(6, dtype=np.float64)
                mujoco.mj_contactForce(model, data, i, local)
                if np.linalg.norm(local[:3]) <= 1e-7:
                    continue
                # A floor/tray/other-body force makes load acquisition invalid.
                if other not in left_ids | right_ids:
                    return invalid("external_support_contact")
                force += sign * np.asarray(contact.frame).reshape(3, 3).T @ local[:3]
                if other in left_ids: sides.add("left")
                if other in right_ids: sides.add("right")
            if len(sides) != 2:
                return invalid("no_force_bearing_bilateral_grasp")
            acceleration = np.asarray(data.qacc[dof:dof+3], dtype=np.float64)
            mass = payload_mass_from_measurements(force, acceleration, model.opt.gravity)
            if mass is None:
                return invalid("inconsistent_force_acceleration")
            result.update({"payload_mass_sample_kg": mass,
                           "payload_contact_force_z_n": float(force[2]),
                           "payload_acceleration_z_m_s2": float(acceleration[2])})
            self.samples.append(mass)
            if len(self.samples) < PAYLOAD_MASS_WINDOW:
                result["payload_sensor_status"] = "warming_up"
                return result
            estimate = float(np.median(self.samples))
            if max(abs(value - estimate) for value in self.samples) > 0.10 * estimate:
                return invalid("unstable_measurements")
            result.update({"payload_sensor_valid": True, "payload_mass_estimate_kg": estimate,
                           "payload_sensor_status": "valid"})
            return result
        except (AttributeError, IndexError, ValueError, TypeError, RuntimeError) as exc:
            return invalid(f"sensor_adapter_error:{type(exc).__name__}")


PICK_FRICTION_VERSION = "pick_bilateral_contact_slip_v1"
PICK_FRICTION_FEATURES = [
    "pick_contact_sensor_valid", "pick_bilateral_contact",
    "pick_contact_slip_speed_m_s", "pick_contact_friction_utilization",
    "pick_friction_frame_bad", "pick_friction_shift_confirm_count",
    "pick_friction_shift_confirmed",
]


class PickContactFrictionObserver:
    """Infer loss of grasp friction from measured bilateral contact slip.

    Reads contact force, contact frame, and rigid-body velocities only. It does
    not inspect geom_friction or the injected shift label/scale.
    """
    def __init__(self, calibration=None, collect=False):
        self.cal = dict(calibration or {})
        self.collect = bool(collect)
        self.enabled = bool(self.cal.get("enabled") and self.cal.get("version") == PICK_FRICTION_VERSION)
        self.records = []
        self.reset()

    def reset(self, episode=0):
        self.episode = int(episode)
        self.count = 0
        self.confirmed = False

    @staticmethod
    def _body_point_velocity(model, data, body_id, point):
        velocity = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY,
                                 int(body_id), velocity, 0)
        return velocity[3:] + np.cross(velocity[:3], np.asarray(point) - data.xipos[int(body_id)])

    def sample(self, env, step, phase=None):
        result = dict.fromkeys(PICK_FRICTION_FEATURES, 0.0)
        result.update({"pick_contact_sensor_valid": False, "pick_bilateral_contact": False,
                       "pick_contact_slip_speed_m_s": 0.0,
                       "pick_contact_friction_utilization": 0.0,
                       "pick_friction_sensor_status": "not_sampled"})
        result["pick_friction_shift_confirmed"] = bool(self.confirmed)
        result["pick_friction_shift_confirm_count"] = int(self.count)
        if env.task != "pick_and_place" or int(step) % MONITOR_EVERY_N_STEPS:
            return result
        if str(phase or env.current_phase) not in ("GRASP", "LIFT", "TRANSPORT"):
            self.count = 0
            result["pick_friction_shift_confirm_count"] = 0
            result["pick_friction_sensor_status"] = "outside_loaded_grasp_phase"
            return result
        model, data, base = env.base.model, env.base.data, env.base
        cube = int(base.cube_bid)
        cube_geom = int(base.cube_geom_id)
        left, right = {int(x) for x in base.left_pad_ids}, {int(x) for x in base.right_pad_ids}
        side_force = {"left": 0.0, "right": 0.0}
        slips, utilizations = [], []
        for i in range(int(data.ncon)):
            contact = data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if int(contact.efc_address) < 0 or cube_geom not in (g1, g2):
                continue
            other = g2 if g1 == cube_geom else g1
            side = "left" if other in left else "right" if other in right else None
            if side is None:
                continue
            local = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(model, data, i, local)
            normal = abs(float(local[0]))
            if normal < 0.25:
                continue
            if g1 == cube_geom:
                cube_sign = 1.0
                other_body = int(model.geom_bodyid[g2])
            else:
                cube_sign = -1.0
                other_body = int(model.geom_bodyid[g1])
            cube_body = int(model.geom_bodyid[cube_geom])
            frame = np.asarray(contact.frame, dtype=np.float64).reshape(3, 3)
            cube_velocity = self._body_point_velocity(model, data, cube_body, contact.pos)
            other_velocity = self._body_point_velocity(model, data, other_body, contact.pos)
            relative_local = frame @ (cube_sign * (cube_velocity - other_velocity))
            slip = float(np.linalg.norm(relative_local[1:]))
            tangent = float(np.linalg.norm(local[1:3]))
            side_force[side] += normal
            slips.append(slip)
            utilizations.append(tangent / max(normal, EPS))
        bilateral = side_force["left"] >= 0.25 and side_force["right"] >= 0.25
        if bilateral and slips:
            slip = float(max(slips))
            utilization = float(max(utilizations))
            result.update({"pick_contact_sensor_valid": True, "pick_bilateral_contact": True,
                           "pick_contact_slip_speed_m_s": slip,
                           "pick_contact_friction_utilization": utilization,
                           "pick_friction_sensor_status": "bilateral_contact"})
            if self.collect:
                self.records.append({"episode": self.episode, "step": int(step),
                    "phase": str(phase or env.current_phase), "slip_speed_m_s": slip,
                    "friction_utilization": utilization})
            threshold = float(self.cal.get("slip_speed_threshold_m_s", float("inf")))
            bad = bool(self.enabled and slip > threshold)
            self.count = self.count + 1 if bad else 0
            # A large single contact transient is still only one observation.
            # Require the calibrated number of consecutive valid samples;
            # preserve the latched alarm only after that confirmation.
            self.confirmed = (self.confirmed
                              or self.count >= int(self.cal.get("confirm_checks", 3)))
            result.update({"pick_friction_frame_bad": bool(bad),
                           "pick_friction_shift_confirm_count": int(self.count),
                           "pick_friction_shift_confirmed": bool(self.confirmed)})
        else:
            self.count = 0
            result["pick_friction_shift_confirm_count"] = 0
            result["pick_friction_sensor_status"] = "no_force_bearing_bilateral_contact"
        return result


def calibrate_pick_friction_observer(records):
    valid = [r for r in records if np.isfinite(float(r.get("slip_speed_m_s", float("nan"))))
             and np.isfinite(float(r.get("friction_utilization", float("nan"))))]
    episodes = sorted({int(r["episode"]) for r in valid})
    if len(valid) < 30 or len(episodes) < 5:
        return {"version": PICK_FRICTION_VERSION, "enabled": False,
                "samples": len(valid), "episodes": len(episodes),
                "reason": "insufficient nominal bilateral contact-slip samples"}
    slip = np.asarray([float(r["slip_speed_m_s"]) for r in valid], dtype=np.float64)
    threshold = max(0.005, 1.5 * float(np.quantile(slip, 0.99)) + 0.002)
    return {"version": PICK_FRICTION_VERSION, "enabled": True,
            "samples": len(valid), "episodes": len(episodes),
            "slip_speed_threshold_m_s": threshold, "confirm_checks": 3,
            "calibration_quantile": 0.99,
            "sensor_assumption": "ideal bilateral pad contact force plus joint/object velocity"}


def calibrate_payload_observer(samples):
    valid = [row for row in samples if row.get("payload_sensor_valid", False)
             and np.isfinite(row.get("payload_mass_estimate_kg", float("nan")))
             and row["payload_mass_estimate_kg"] > 0]
    episodes = {int(row["episode"]) for row in valid}
    if len(valid) < PAYLOAD_MIN_CALIBRATION_SAMPLES or len(episodes) < 5:
        return {"version": 1, "enabled": False, "samples": len(valid), "episodes": len(episodes),
                "reason": "insufficient valid nominal sensor data (need 30 samples and 5 episodes)"}
    masses = np.asarray([row["payload_mass_estimate_kg"] for row in valid])
    reference = float(np.median(masses))
    nominal_relative_error = np.abs(masses / reference - 1.0)
    threshold = max(0.12, 1.5 * float(np.quantile(nominal_relative_error, REALITY_QUANTILE)) + 0.02)
    return {"version": 1, "enabled": True, "samples": len(valid), "episodes": len(episodes),
            "reference_mass_kg": reference, "relative_error_threshold": threshold,
            "window_samples": PAYLOAD_MASS_WINDOW, "confirm_checks": DETECTION_CONFIRM_CHECKS,
            "sensor_assumption": "ideal simulated tactile force plus payload acceleration"}


@dataclass
class DynamicsCalibration:
    sindy_reality_threshold: float
    node_reality_threshold: float
    disagreement_threshold: float
    phase_thresholds: dict[str, dict[str, float]] = field(default_factory=dict)
    schema_version: int = 1
    scene_sha256: str = ""
    sindy_velocity_threshold: float | None = None
    node_velocity_threshold: float | None = None
    velocity_disagreement_threshold: float | None = None
    payload_observer_calibration: dict[str, Any] = field(default_factory=dict)
    pick_friction_observer_calibration: dict[str, Any] = field(default_factory=dict)
    switch_observer_calibration: dict[str, Any] = field(default_factory=dict)
    arm_observer_calibration: dict[str, Any] = field(default_factory=dict)
    push_object_calibration: dict[str, Any] = field(default_factory=dict)
    push_mass_calibration: dict[str, Any] = field(default_factory=dict)
    push_friction_calibration: dict[str, Any] = field(default_factory=dict)

    def velocity_thresholds_for(self, phase: str | None):
        values = self.phase_thresholds.get(str(phase), {})
        names = ("sindy_velocity_threshold", "node_velocity_threshold", "velocity_disagreement_threshold")
        thresholds = tuple(values.get(name, getattr(self, name)) for name in names)
        if self.schema_version != DETECTOR_CALIBRATION_SCHEMA or any(
            value is None or not np.isfinite(float(value)) or float(value) <= 0.0
            for value in thresholds
        ):
            return None, None, None, "disabled"
        scope = str(phase) if all(name in values for name in names) else "global"
        return *(float(value) for value in thresholds), scope


    def thresholds_for(self, phase: str | None) -> tuple[float, float, float, str]:
        values = self.phase_thresholds.get(str(phase), {})
        scope = str(phase) if values else "global"
        return (
            float(values.get("sindy_reality_threshold", self.sindy_reality_threshold)),
            float(values.get("node_reality_threshold", self.node_reality_threshold)),
            float(values.get("disagreement_threshold", self.disagreement_threshold)),
            scope,
        )

    @classmethod
    def load(cls, task: str):
        p = calibration_path(task)
        if not p.exists():
            raise FileNotFoundError(
                f"Missing V5 calibration: {p}\nRun --mode calibrate first."
            )
        d = json.loads(p.read_text(encoding="utf-8"))
        old_reality = float(d.get("reality_threshold", 1.0))
        return cls(
            sindy_reality_threshold=float(
                d.get("sindy_reality_threshold", old_reality)
            ),
            node_reality_threshold=float(
                d.get("node_reality_threshold", old_reality)
            ),
            disagreement_threshold=float(d["disagreement_threshold"]),
            phase_thresholds=dict(d.get("phase_thresholds", {})),
            schema_version=int(d.get("schema_version", 1)),
            scene_sha256=str(d.get("scene_sha256", "")),
            sindy_velocity_threshold=d.get("sindy_velocity_threshold"),
            node_velocity_threshold=d.get("node_velocity_threshold"),
            velocity_disagreement_threshold=d.get("velocity_disagreement_threshold"),
            payload_observer_calibration=dict(d.get("payload_observer_calibration", {})),
            pick_friction_observer_calibration=dict(d.get("pick_friction_observer_calibration", {})),
            switch_observer_calibration=dict(d.get("switch_observer_calibration", {})),
            arm_observer_calibration=dict(d.get("arm_observer_calibration", {})),
            push_object_calibration=dict(d.get("push_object_calibration", {})),
            push_mass_calibration=dict(d.get("push_mass_calibration", {})),
            push_friction_calibration=dict(d.get("push_friction_calibration", {})),
        )

    def save(self, task: str, metadata: dict[str, Any]):
        payload = {
            "sindy_reality_threshold": self.sindy_reality_threshold,
            "node_reality_threshold": self.node_reality_threshold,
            "disagreement_threshold": self.disagreement_threshold,
            "phase_thresholds": self.phase_thresholds,
            "schema_version": self.schema_version,
            "scene_sha256": self.scene_sha256,
            "sindy_velocity_threshold": self.sindy_velocity_threshold,
            "node_velocity_threshold": self.node_velocity_threshold,
            "velocity_disagreement_threshold": self.velocity_disagreement_threshold,
            "payload_observer_calibration": self.payload_observer_calibration,
            "pick_friction_observer_calibration": self.pick_friction_observer_calibration,
            "switch_observer_calibration": self.switch_observer_calibration,
            "arm_observer_calibration": self.arm_observer_calibration,
            "push_object_calibration": self.push_object_calibration,
            "push_mass_calibration": self.push_mass_calibration,
            "push_friction_calibration": self.push_friction_calibration,
            **metadata,
        }
        p = calibration_path(task)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p


class DynamicsMonitor:
    NORMAL = "normal"
    UNCERTAIN = "model_uncertainty"
    SHIFT = "dynamics_shift"

    def __init__(self, task: str, models: HeterogeneousDynamicsModels):
        self.task = task
        self.models = models
        self.cal = DynamicsCalibration.load(task)
        self.prediction_residual_baseline = (PredictionResidualBaseline.load(Path(__file__).resolve().parent, task)
            if globals().get("PREDICTION_RESIDUAL_BASELINE_ENABLED", False) else None)
        self.push_object_monitor = PushObjectMonitor(self.cal.push_object_calibration if task == "push" else {})
        self.push_object_detected_at = None
        self.push_mass_detected_at = None
        self.push_friction_detected_at = None
        self.pick_friction_detected_at = None
        if task == "push" and PUSH_MASS_OBSERVER_ENABLED and not self.cal.push_mass_calibration.get("enabled", False):
            raise RuntimeError("Push mass observer needs nominal calibration; run --task push --mode calibrate --episodes 30.")
        if task == "push" and self.cal.push_object_calibration.get("dynamics_sha256") != push_dynamics_fingerprint():
            raise RuntimeError("Push dynamics changed; run --task push --mode calibrate --episodes 30 before evaluation.")
        if task == "push" and not self.push_object_monitor.enabled:
            raise RuntimeError("Push object monitor needs nominal calibration; run --task push --mode calibrate --episodes 30.")
        self.last_phase = None
        self.phase_monitor_checks = 0
        self.payload_count = 0
        self.payload_cal = dict(self.cal.payload_observer_calibration)
        self.pick_friction_cal = dict(self.cal.pick_friction_observer_calibration)
        if task == "pick_and_place" and not self.pick_friction_cal.get("enabled", False):
            print("PICK FRICTION OBSERVER: disabled until nominal bilateral-slip calibration is collected; run --mode calibrate.")
        if payload_observer_enabled(task) and not self.payload_cal.get("enabled", False):
            print("PAYLOAD OBSERVER: disabled until nominal sensor calibration is collected; run --mode calibrate.")
        if self.cal.schema_version != DETECTOR_CALIBRATION_SCHEMA:
            print("DETECTOR: legacy calibration; velocity detection DISABLED until --mode calibrate is rerun.")
        if self.cal.scene_sha256 and self.cal.scene_sha256 != scene_fingerprint(task):
            if task in ("push", "switch"):
                raise RuntimeError("Task scene/environment differs from calibration; rerun --mode calibrate.")
            print("DETECTOR: scene differs from calibration; run --mode calibrate again.")
            self.payload_cal["enabled"] = False
        self.shift_count = 0
        self.uncertain_count = 0
        self.state = self.NORMAL
        self.detected_at = None
        self.payload_detected_at = self.model_detected_at = None
        self.switch_detected_at = None
        self.arm_detected_at = None
        self.last_signature = None
        self.ema_sindy = None
        self.ema_node = None
        self.ema_disagreement = None
        self.ema_sindy_velocity = self.ema_node_velocity = self.ema_velocity_disagreement = None

    def reset(self):
        if self.prediction_residual_baseline is not None: self.prediction_residual_baseline.reset()
        self.push_object_monitor.reset()
        self.push_object_detected_at = None
        self.push_mass_detected_at = None
        self.push_friction_detected_at = None
        self.pick_friction_detected_at = None
        self.last_phase = None
        self.phase_monitor_checks = 0
        self.payload_count = 0
        self.shift_count = 0
        self.uncertain_count = 0
        self.state = self.NORMAL
        self.detected_at = None
        self.payload_detected_at = self.model_detected_at = None
        self.switch_detected_at = None
        self.arm_detected_at = None
        self.last_signature = None
        self.ema_sindy = None
        self.ema_node = None
        self.ema_disagreement = None
        self.ema_sindy_velocity = self.ema_node_velocity = self.ema_velocity_disagreement = None

    def _ema(self, previous, current):
        if previous is None:
            return float(current)
        return float((1.0 - EMA_ALPHA) * previous + EMA_ALPHA * current)

    def update(
        self,
        obs_t: np.ndarray,
        action_t: np.ndarray,
        obs_next: np.ndarray,
        tracking_error: float,
        task_error: float,
        gate: float,
        step: int,
        phase: str | None = None,
        payload_sample: dict[str, Any] | None = None,
        switch_sample: dict[str, Any] | None = None,
        push_contact: bool = False,
        push_mass_sample: dict[str, Any] | None = None,
        pick_friction_sample: dict[str, Any] | None = None,
        control_dt: float = 0.02,
    ):
        mass_sensor = dict(push_mass_sample or {})
        push_mass_shift = bool(self.task == "push" and PUSH_MASS_OBSERVER_ENABLED
            and self.cal.push_mass_calibration.get("enabled", False)
            and self.cal.push_mass_calibration.get("version") == "push_total_contact_mass_v1"
            and mass_sensor.get("push_mass_observer_enabled", False)
            and mass_sensor.get("push_mass_shift_confirmed", False))
        if push_mass_shift:
            if self.push_mass_detected_at is None:
                self.push_mass_detected_at = int(step)
            if self.detected_at is None:
                self.detected_at = int(step)
        switch_sensor = dict(switch_sample or {})
        switch_shift = bool(self.task == "switch" and SWITCH_OBSERVER_ENABLED
                            and self.cal.switch_observer_calibration.get("enabled", False)
                            and switch_sensor.get("switch_observer_enabled", False)
                            and switch_sensor.get("switch_shift_confirmed", False))
        arm_shift = bool(self.task in ("pick_and_place", "switch", "push") and ARM_OBSERVER_ENABLED
                         and self.cal.arm_observer_calibration.get("enabled", False)
                         and switch_sensor.get("arm_observer_enabled", False)
                         and switch_sensor.get("arm_shift_confirmed", False))
        push_friction_shift = bool(self.task == "push" and PUSH_FRICTION_OBSERVER_ENABLED
            and self.cal.push_friction_calibration.get("enabled", False)
            and self.cal.push_friction_calibration.get("version") == "push_floor_sliding_resistance_v3"
            and switch_sensor.get("push_friction_observer_enabled", False)
            and switch_sensor.get("push_friction_shift_confirmed", False))
        pick_friction_sensor = dict(pick_friction_sample or {})
        pick_friction_shift = bool(self.task == "pick_and_place"
            and self.pick_friction_cal.get("enabled", False)
            and pick_friction_sensor.get("pick_contact_sensor_valid", False)
            and pick_friction_sensor.get("pick_friction_shift_confirmed", False))
        if pick_friction_shift:
            if self.pick_friction_detected_at is None:
                self.pick_friction_detected_at = int(step)
            if self.detected_at is None:
                self.detected_at = int(step)
        if push_friction_shift:
            if self.push_friction_detected_at is None: self.push_friction_detected_at = int(step)
            if self.detected_at is None: self.detected_at = int(step)
        if arm_shift:
            if self.arm_detected_at is None:
                self.arm_detected_at = int(step)
            if self.detected_at is None:
                self.detected_at = int(step)
        if switch_shift:
            if self.switch_detected_at is None:
                self.switch_detected_at = int(step)
            if self.detected_at is None:
                self.detected_at = int(step)
        if step % MONITOR_EVERY_N_STEPS != 0:
            if self.task not in ("switch", "push", "pick_and_place"):
                return self.state, self.last_signature
            sig = dict(self.last_signature or {})
            if not sig:
                ps, pn = self.models.predict(obs_t, action_t)
                sig = diagnostic_signature(obs_t, action_t, obs_next, ps, pn,
                                           tracking_error, task_error, gate)
            sig.update(mass_sensor)
            sig["push_mass_shift_evidence"] = push_mass_shift
            sig.update(switch_sensor)
            sig["switch_dynamics_shift_evidence"] = switch_shift
            sig["arm_dynamics_shift_evidence"] = arm_shift
            sig["push_friction_shift_evidence"] = push_friction_shift
            sig.update(pick_friction_sensor)
            sig["pick_friction_shift_evidence"] = pick_friction_shift
            if switch_shift or arm_shift or push_mass_shift or push_friction_shift or pick_friction_shift:
                self.state = self.SHIFT
                sig["detection_source"] = detection_sources(self.model_detected_at is not None, button=switch_shift, arm=arm_shift)
                if push_mass_shift:
                    sig["detection_source"] = ("push_total_force" if sig["detection_source"] == "none"
                                               else sig["detection_source"] + "+push_total_force")
                if push_friction_shift:
                    sig["detection_source"] = ("push_floor_friction" if sig["detection_source"] == "none"
                                               else sig["detection_source"] + "+push_floor_friction")
                if pick_friction_shift:
                    sig["detection_source"] = ("pick_contact_slip" if sig["detection_source"] == "none"
                                               else sig["detection_source"] + "+pick_contact_slip")
                sig["shift_evidence"] = True
            sig["monitor_state"] = self.state
            self.last_signature = sig
            return self.state, sig

        if phase != self.last_phase:
            self.last_phase = phase
            self.phase_monitor_checks = 0
            self.ema_sindy = self.ema_node = self.ema_disagreement = None
            self.ema_sindy_velocity = self.ema_node_velocity = self.ema_velocity_disagreement = None
            self.shift_count = self.uncertain_count = self.payload_count = 0
            self.state = self.NORMAL
        self.phase_monitor_checks += 1
        model_settling = bool(phase == "LIFT" and self.phase_monitor_checks <= MODEL_LIFT_SETTLE_CHECKS)
        thresholds = self.cal.thresholds_for(phase)
        sindy_threshold, node_threshold, disagreement_threshold, scope = thresholds
        ps, pn = self.models.predict(obs_t, action_t)
        sig = diagnostic_signature(
            obs_t, action_t, obs_next, ps, pn,
            tracking_error, task_error, gate,
        )

        push_object_shift = False
        if self.task == "push":
            sig.update(push_object_features(obs_t, obs_next, ps, pn, push_contact, control_dt))
            sig.update(self.push_object_monitor.update(sig, int(step), phase))
            push_object_shift = bool(sig["push_object_shift_evidence"])

        self.ema_sindy = self._ema(
            self.ema_sindy, sig["sindy_reality_mismatch"]
        )
        self.ema_node = self._ema(
            self.ema_node, sig["node_reality_mismatch"]
        )
        self.ema_disagreement = self._ema(
            self.ema_disagreement, sig["model_disagreement"]
        )

        self.ema_sindy_velocity = self._ema(self.ema_sindy_velocity, sig["sindy_velocity_error_rad_s"])
        self.ema_node_velocity = self._ema(self.ema_node_velocity, sig["node_velocity_error_rad_s"])
        self.ema_velocity_disagreement = self._ema(self.ema_velocity_disagreement, sig["velocity_disagreement_rad_s"])
        vs_threshold, vn_threshold, vd_threshold, velocity_scope = self.cal.velocity_thresholds_for(phase)
        velocity_enabled = vs_threshold is not None
        vs_ratio = self.ema_sindy_velocity / vs_threshold if velocity_enabled else float("nan")
        vn_ratio = self.ema_node_velocity / vn_threshold if velocity_enabled else float("nan")
        vd_ratio = self.ema_velocity_disagreement / vd_threshold if velocity_enabled else float("nan")
        # EMA can remain high after a single transient has recovered. Requiring
        # concurrent current errors prevents alternating model excursions from
        # turning the EMA tail into several purportedly independent bad checks.
        velocity_current_both_bad = bool(velocity_enabled
            and sig["sindy_velocity_error_rad_s"] > vs_threshold
            and sig["node_velocity_error_rad_s"] > vn_threshold)
        velocity_both_bad = bool(velocity_current_both_bad and vs_ratio > 1.0 and vn_ratio > 1.0)
        velocity_disagreement_bad = bool(velocity_enabled and vd_ratio > 1.0)
        sig.update({
            "ema_sindy_velocity": float(self.ema_sindy_velocity),
            "ema_node_velocity": float(self.ema_node_velocity),
            "ema_velocity_disagreement": float(self.ema_velocity_disagreement),
            "sindy_velocity_ratio": float(vs_ratio),
            "node_velocity_ratio": float(vn_ratio),
            "velocity_disagreement_ratio": float(vd_ratio),
            "sindy_velocity_threshold": vs_threshold,
            "node_velocity_threshold": vn_threshold,
            "velocity_disagreement_threshold": vd_threshold,
            "velocity_threshold_scope": velocity_scope,
            "velocity_detection_enabled": bool(velocity_enabled),
            "velocity_both_models_bad": velocity_both_bad,
            "velocity_current_both_models_bad": velocity_current_both_bad,
        })
        sig["ema_sindy_reality"] = float(self.ema_sindy)
        sig["ema_node_reality"] = float(self.ema_node)
        sig["ema_model_disagreement"] = float(self.ema_disagreement)

        sindy_ratio = self.ema_sindy / max(
            sindy_threshold, EPS
        )
        node_ratio = self.ema_node / max(
            node_threshold, EPS
        )
        disagreement_ratio = self.ema_disagreement / max(
            disagreement_threshold, EPS
        )

        sig["sindy_residual_ratio"] = float(sindy_ratio)
        sig["node_residual_ratio"] = float(node_ratio)
        sig["disagreement_ratio"] = float(disagreement_ratio)

        sindy_bad = sindy_ratio > 1.0
        node_bad = node_ratio > 1.0
        disagreement_bad = disagreement_ratio > 1.0

        both_bad = sindy_bad and node_bad
        physically_relevant_error = (
            float(task_error) >= SHIFT_TASK_ERROR_FLOOR_M
            or float(tracking_error) >= SHIFT_TRACKING_ERROR_FLOOR
        )
        strong_single_model_shift = (
            max(sindy_ratio, node_ratio) >= SHIFT_SINGLE_MODEL_RATIO
            and disagreement_ratio >= SHIFT_DISAGREEMENT_RATIO
            and physically_relevant_error
        )
        # Either position evidence or independent, persistent BOTH-model
        # velocity mismatch. Disagreement alone still cannot trigger a shift.
        raw_model_evidence = both_bad or strong_single_model_shift or velocity_both_bad
        learned_models_shift = bool(raw_model_evidence and not model_settling)
        sensor = dict(payload_sample or {})
        payload_enabled = bool(payload_observer_enabled(self.task) and self.payload_cal.get("enabled", False)
                               and self.payload_cal.get("version") == 1)
        estimate = sensor.get("payload_mass_estimate_kg", float("nan"))
        reference = self.payload_cal.get("reference_mass_kg", float("nan"))
        limit = self.payload_cal.get("relative_error_threshold", float("nan"))
        payload_valid = bool(payload_enabled and sensor.get("payload_sensor_valid", False)
                             and phase in ("LIFT", "TRANSPORT")
                             and np.isfinite(estimate) and estimate > 0
                             and np.isfinite(reference) and reference > 0
                             and np.isfinite(limit) and limit > 0)
        relative_error = abs(float(estimate) / float(reference) - 1.0) if payload_valid else float("nan")
        payload_bad = bool(payload_valid and relative_error > limit)
        # Independent consecutive confirmation; cannot add isolated sensor
        # spikes to the learned-model counter or confirm on invalid data.
        self.payload_count = self.payload_count + 1 if payload_bad else 0
        payload_shift = self.payload_count >= DETECTION_CONFIRM_CHECKS
        sig.update(sensor)
        sig.update({"payload_observer_enabled": payload_enabled,
                    "payload_reference_mass_kg": reference,
                    "payload_relative_error": relative_error,
                    "payload_relative_threshold": limit,
                    "payload_error_ratio": relative_error / limit if payload_valid else float("nan"),
                    "payload_confirm_count": self.payload_count,
                    "payload_mass_shift_evidence": bool(payload_shift),
                    "learned_models_shift_evidence": bool(learned_models_shift),
                    "raw_model_shift_evidence": bool(raw_model_evidence),
                    "model_settling": model_settling,
                    "phase_monitor_checks": self.phase_monitor_checks,
                    "model_lift_settle_checks": MODEL_LIFT_SETTLE_CHECKS,
                    "confirmation_policy": "consecutive_concurrent_with_lift_settling_v2"})
        sig.update(mass_sensor)
        sig["push_mass_shift_evidence"] = push_mass_shift
        sig.update(switch_sensor)
        sig.update(pick_friction_sensor)
        sig["switch_dynamics_shift_evidence"] = switch_shift
        sig["arm_dynamics_shift_evidence"] = arm_shift
        sig["push_friction_shift_evidence"] = push_friction_shift
        sig["pick_friction_shift_evidence"] = pick_friction_shift
        baseline_confirmed = False
        if self.prediction_residual_baseline is not None:
            baseline_features = dict(sig, phase_monitor_checks=self.phase_monitor_checks)
            sig.update(self.prediction_residual_baseline.update(baseline_features, int(step), str(phase)))
            baseline_confirmed = bool(sig["prediction_residual_confirmed"])
        generic_mode = globals().get("GENERIC_MODEL_DETECTOR", "union")
        if generic_mode not in ("union", "legacy", "conditional"):
            raise ValueError("Unknown generic model detector")
        if generic_mode == "conditional" and self.prediction_residual_baseline is None:
            raise RuntimeError("Conditional detector requires the prediction residual baseline")
        generic_evidence = ((learned_models_shift and generic_mode != "conditional")
                            or (baseline_confirmed and generic_mode != "legacy"))
        likely_shift = generic_evidence or payload_shift or switch_shift or arm_shift or push_object_shift or push_mass_shift or push_friction_shift or pick_friction_shift
        likely_uncertainty = (disagreement_bad or velocity_disagreement_bad) and not (raw_model_evidence or payload_shift or switch_shift or arm_shift or push_object_shift or push_mass_shift or push_friction_shift or pick_friction_shift)

        self.shift_count = (
            self.shift_count + 1 if learned_models_shift
            else 0
        )
        self.uncertain_count = (
            self.uncertain_count + 1 if likely_uncertainty
            else max(0, self.uncertain_count - 1)
        )

        legacy_confirmed = self.shift_count >= DETECTION_CONFIRM_CHECKS
        model_confirmed = ((legacy_confirmed and generic_mode != "conditional")
                           or (baseline_confirmed and generic_mode != "legacy"))
        sig["generic_model_detector"] = generic_mode
        sig["legacy_model_confirmed"] = bool(legacy_confirmed)
        sig["conditional_model_confirmed"] = bool(baseline_confirmed)
        active_legacy = legacy_confirmed and generic_mode != "conditional"
        active_conditional = baseline_confirmed and generic_mode != "legacy"
        sig["generic_model_confirmation_source"] = ("both" if active_legacy and active_conditional
            else "legacy" if active_legacy else "conditional" if active_conditional else "none")
        sig["detection_source"] = ("models+payload_force" if model_confirmed and payload_shift else
                                   "payload_force" if payload_shift else "models" if model_confirmed else "none")
        if model_confirmed and self.model_detected_at is None:
            self.model_detected_at = int(step)
            self.model_detection_source = sig["generic_model_confirmation_source"]
        if payload_shift and self.payload_detected_at is None:
            self.payload_detected_at = int(step)
        sig["detection_source"] = detection_sources(model_confirmed, payload_shift, switch_shift, arm_shift, pick_friction_shift)
        if push_object_shift:
            if self.push_object_detected_at is None:
                self.push_object_detected_at = int(step)
            if self.model_detected_at is None:
                self.model_detected_at = int(step)
            sig["detection_source"] = ("push_object_models" if sig["detection_source"] == "none"
                                        else sig["detection_source"] + "+push_object_models")
        if push_mass_shift:
            sig["detection_source"] = ("push_total_force" if sig["detection_source"] == "none"
                                       else sig["detection_source"] + "+push_total_force")
        if push_friction_shift:
            sig["detection_source"] = ("push_floor_friction" if sig["detection_source"] == "none"
                                       else sig["detection_source"] + "+push_floor_friction")
        if model_confirmed or payload_shift or switch_shift or arm_shift or push_object_shift or push_mass_shift or push_friction_shift or pick_friction_shift:
            self.state = self.SHIFT
            if self.detected_at is None:
                self.detected_at = int(step)
        elif self.uncertain_count >= UNCERTAINTY_CONFIRM_CHECKS:
            self.state = self.UNCERTAIN
        else:
            self.state = self.NORMAL

        sig.update({
            "monitor_phase": str(phase),
            "threshold_scope": scope,
            "sindy_threshold": float(sindy_threshold),
            "node_threshold": float(node_threshold),
            "disagreement_threshold": float(disagreement_threshold),
            "sindy_above_threshold": bool(sindy_bad),
            "node_above_threshold": bool(node_bad),
            "both_models_bad": bool(both_bad),
            "strong_single_model_shift": bool(strong_single_model_shift),
            "physically_relevant_error": bool(physically_relevant_error),
            "shift_evidence": bool(likely_shift),
            "shift_confirm_count": int(self.shift_count),
            "uncertainty_confirm_count": int(self.uncertain_count),
            "shift_confirm_required": DETECTION_CONFIRM_CHECKS,
            "monitor_state": self.state,
        })
        self.last_signature = sig
        return self.state, sig


# ---------------------------------------------------------------------------
# Diagnoser
# ---------------------------------------------------------------------------
class ShiftDiagnoser:
    def __init__(self, task: str):
        p = diagnoser_path(task)
        if not p.exists():
            self.model = None
            self.classes_ = np.array([], dtype=object)
            self.signature_columns = list(diagnosis_columns(task))
            return
        with open(p, "rb") as f:
            payload = pickle.load(f)
        if task in ("pick_and_place", "switch") and payload.get("diagnosis_dataset_schema", 1) < 2:
            raise RuntimeError(f"{task} diagnoser predates cadence/reset/severity fixes. "
                "Run --mode collect-diagnosis --episodes 6, then --mode train-diagnoser.")
        self.model = payload["model"]
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1
        self.classes_ = np.asarray(payload["classes"], dtype=object)
        self.signature_columns = list(
            payload.get("signature_columns", diagnosis_columns(task))
        )

        if task == "push" and (self.signature_columns != diagnosis_columns(task)
                               or payload.get("push_dynamics_sha256") != push_dynamics_fingerprint()
                               or payload.get("push_sensor_model_sha256") != push_sensor_fingerprint(DynamicsCalibration.load(task))):
            raise RuntimeError("Push diagnoser is stale; run --mode collect-diagnosis then --mode train-diagnoser.")
        if task == "switch":
            current = DynamicsCalibration.load(task)
            if (self.signature_columns != diagnosis_columns(task)
                or payload.get("switch_model_sha256") != sensor_calibration_fingerprint(current.switch_observer_calibration, current.arm_observer_calibration)
                or payload.get("switch_confirmation_sha256") != switch_confirmation_fingerprint()):
                raise RuntimeError("Switch diagnoser is stale. Run --mode collect-diagnosis then --mode train-diagnoser.")
        if task == "pick_and_place":
            current = DynamicsCalibration.load(task)
            pick_sensor_hash = sensor_calibration_fingerprint(
                {"pick_friction": current.pick_friction_observer_calibration}, {})
            if not set(self.signature_columns).issubset(diagnosis_columns(task)):
                raise RuntimeError("Pick diagnoser is stale. Run pick_and_place --mode collect-diagnosis then --mode train-diagnoser.")
            if self.signature_columns == diagnosis_columns(task) and (
                payload.get("arm_model_sha256") != sensor_calibration_fingerprint({}, current.arm_observer_calibration)
                or payload.get("pick_friction_model_sha256") != pick_sensor_hash
                or payload.get("pick_payload_model_sha256") != sensor_calibration_fingerprint(
                    {"payload": current.payload_observer_calibration}, {})):
                raise RuntimeError("Pick diagnoser sensor baselines changed. Run pick_and_place --mode collect-diagnosis then --mode train-diagnoser.")
            if self.signature_columns != diagnosis_columns(task):
                print("PICK DIAGNOSER: using its compatible legacy feature subset; retrain to include new contact sensors.")

    def predict(self, signature: dict[str, float]):
        if self.model is None:
            return "unknown", 0.0
        # Training replaces unavailable sensor readings with zero. Live
        # signatures can omit task-specific sensor keys before that observer
        # has produced its first sample (for example, pick payload readings
        # before LIFT), so apply the same representation at inference time.
        values = []
        for column in self.signature_columns:
            value = signature.get(column, 0.0)
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = 0.0
            values.append(value if np.isfinite(value) else 0.0)
        x = np.asarray([values], dtype=np.float64)
        label = str(self.model.predict(x)[0])
        if hasattr(self.model, "predict_proba"):
            p = self.model.predict_proba(x)[0]
            conf = float(np.max(p))
        else:
            conf = 1.0
        return label, conf


# ---------------------------------------------------------------------------
# Helpers for V4/V3b experts on the custom environment
# ---------------------------------------------------------------------------
def make_shift_env(
    task: str,
    shift_type: str,
    shift_step: int,
    recovery: bool,
    disturbance: float = 0.0,
    render_mode: str | None = None,
    shift_severity: str = DEFAULT_SHIFT_SEVERITY,
):
    return DynamicsShiftEnv(
        task=task,
        gating="phase",
        render_mode=render_mode,
        max_steps=(PICK_PLACE_MAX_STEPS if task == "pick_and_place" else MAX_STEPS),
        disturbance_std=disturbance,
        enable_residual=True,
        enable_recovery=recovery,
        shift_type=shift_type,
        shift_step=shift_step,
        shift_severity=shift_severity,
    )


def action_for_dynamics(env) -> np.ndarray:
    # The predictor receives the controller's own request. Supplying the
    # fault-scaled simulator action would reveal hidden actuator effectiveness
    # and mask the very prediction error that should reveal that fault.
    return np.asarray(env.last_commanded_action, dtype=np.float32).copy()


def raw_obs(env: DynamicsShiftEnv) -> np.ndarray:
    return env.base._get_obs().astype(np.float32).copy()


def current_tracking_error(env) -> float:
    try:
        return float(env._tracking_error())
    except Exception:
        return 0.0


def current_task_error(env) -> float:
    try:
        return float(v3b.current_error(env))
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Calibrate monitor on NORMAL physics only
# ---------------------------------------------------------------------------
def calibrate(task: str, episodes: int, recovery: bool):
    if int(episodes) < 1:
        raise ValueError("Calibration episodes must be positive")
    # Compile assets once and before loading the policies/dynamics models.
    # close() only closes the viewer; recreating envs held the preceding model
    # alive while compiling the next one, doubling scene memory at that point.
    print("CALIBRATION: loading one MuJoCo scene", flush=True)
    env = make_shift_env(
        task,
        shift_type="normal",
        shift_step=MAX_STEPS + 1,
        recovery=recovery,
        disturbance=0.0,
    )
    rows = []
    try:
        print("CALIBRATION: loading dynamics models and controller", flush=True)
        models = HeterogeneousDynamicsModels(task)
        controller = v4.EventArbitrator(task, recovery)
        payload_observer = PayloadForceObserver()
        pick_friction_observer = PickContactFrictionObserver(collect=True)
        push_mass_observer = PushMassObserver(enabled=(task == "push"))
        switch_observer = (PushSensorSuite(collect=True) if task == "push" else
                           SwitchSensorSuite(collect=True, arm_enabled=True,
                               button_enabled=(task == "switch")))
        switch_observer.attach(env)
        for ep in range(int(episodes)):
            print(f"calibration episode {ep + 1}/{episodes}: reset", flush=True)
            env.reset(seed=SEED + 900_000 + ep)
            controller.reset(env)
            payload_observer.reset()
            pick_friction_observer.reset(ep)
            push_mass_observer.reset()
            switch_observer.reset(ep)
            info = {}
            done = False
            while not done:
                before = raw_obs(env)
                out, choice = controller.step(env, info)
                _features, reward, term, trunc, info = out
                after = raw_obs(env)
                action = action_for_dynamics(env)
                step = int(info.get("episode_steps", env._episode_steps))
                sig = {}
                # Only cadence-aligned predictions enter nominal_monitor_samples.
                # Read physical sensors every frame, but avoid computing and
                # discarding four expensive model predictions out of five.
                if task == "push" or step % MONITOR_EVERY_N_STEPS == 0:
                    ps, pn = models.predict(before, action)
                    sig = diagnostic_signature(before, action, after, ps, pn,
                        current_tracking_error(env), current_task_error(env),
                        float(info.get("gate", 0.0)))
                if task == "push":
                    sig.update(push_object_features(before, after, ps, pn,
                        robot_cube_contact(env.base), float(env.base.model.opt.timestep) * 10))
                sig.update(payload_observer.sample(env, int(info.get("episode_steps", env._episode_steps))))
                if task == "push":
                    sig.update(push_mass_observer.sample(env, int(info.get("episode_steps", env._episode_steps))))
                if task in ("pick_and_place", "switch", "push"):
                    sig.update(switch_observer.finish_frame())
                if task == "pick_and_place":
                    sig.update(pick_friction_observer.sample(
                        env, int(info.get("episode_steps", env._episode_steps)), str(env.current_phase)))
                rows.append({"episode": ep, "step": int(info.get("episode_steps", env._episode_steps)),
                             "phase": str(env.current_phase), **sig})
                done = bool(term or trunc)
            print(f"calibration episodes {ep + 1}/{episodes} completed", flush=True)
    finally:
        env.close()

    switch_cal = {}
    arm_cal = {}
    if task == "switch":
        sensor_path = result_dir(task) / "nominal_switch_sensor_substeps.csv"
        pd.DataFrame(switch_observer.button.records).to_csv(sensor_path, index=False)
        switch_cal = calibrate_switch_observer(switch_observer.button.records)
    if task in ("pick_and_place", "switch", "push"):
        arm_path = result_dir(task) / "nominal_arm_torque_substeps.csv"
        pd.DataFrame(switch_observer.records).to_csv(arm_path, index=False)
        arm_cal = calibrate_arm_observer(switch_observer.records, switch_observer.limits)
        print("ARM TORQUE MODEL:", json.dumps(arm_cal), flush=True)
        print("ARM SENSOR SAMPLES:", arm_path, flush=True)
    if task == "switch":
        print("SWITCH FORCE MODEL:", json.dumps(switch_cal), flush=True)
        print("SWITCH SENSOR STATUS:", dict(switch_observer.status_counts), flush=True)
        print("SWITCH SENSOR SAMPLES:", sensor_path, flush=True)
    friction_cal = {}
    if task == "push":
        friction_path = result_dir(task) / "nominal_push_friction_substeps.csv"
        pd.DataFrame(switch_observer.friction.records).to_csv(friction_path, index=False)
        friction_cal = calibrate_push_friction(switch_observer.friction.records)
        print("PUSH FRICTION SENSOR CALIBRATION:", json.dumps(friction_cal), flush=True)
    pick_friction_cal = {}
    if task == "pick_and_place":
        friction_path = result_dir(task) / "nominal_pick_friction_contact_samples.csv"
        pd.DataFrame(pick_friction_observer.records).to_csv(friction_path, index=False)
        pick_friction_cal = calibrate_pick_friction_observer(pick_friction_observer.records)
        print("PICK CONTACT FRICTION CALIBRATION:", json.dumps(pick_friction_cal), flush=True)
    samples = nominal_monitor_samples(rows)
    if not samples:
        raise ValueError("Calibration produced no valid monitor samples")
    sample_df = pd.DataFrame(samples)
    def thresholds(frame):
        # Whole nominal excursions can exceed a pointwise 99.5th percentile
        # for several consecutive EMA samples. Bound the observed nominal
        # envelope with margin, rather than treating its upper tail as faults.
        def bound(column):
            return max(EPS, 1.10 * float(frame[column].max()))
        return {
            "sindy_reality_threshold": bound("sindy_reality_mismatch"),
            "node_reality_threshold": bound("node_reality_mismatch"),
            "disagreement_threshold": bound("model_disagreement"),
            "sindy_velocity_threshold": bound("sindy_velocity_error_rad_s"),
            "node_velocity_threshold": bound("node_velocity_error_rad_s"),
            "velocity_disagreement_threshold": bound("velocity_disagreement_rad_s"),
        }
    phase_thresholds = {
        str(phase): thresholds(frame)
        for phase, frame in sample_df.groupby("phase")
        if len(frame) >= DETECTOR_PHASE_MIN_SAMPLES
    }
    cal = DynamicsCalibration(
        **thresholds(sample_df),
        payload_observer_calibration=calibrate_payload_observer(samples),
        pick_friction_observer_calibration=pick_friction_cal,
        switch_observer_calibration=switch_cal,
        arm_observer_calibration=arm_cal,
        push_object_calibration=({**calibrate_object(rows, MONITOR_EVERY_N_STEPS, EMA_ALPHA),
                                  "dynamics_sha256": push_dynamics_fingerprint()} if task == "push" else {}),
        push_mass_calibration=(calibrate_push_mass(rows) if task == "push" else {}),
        push_friction_calibration=friction_cal,
        phase_thresholds=phase_thresholds,
        schema_version=DETECTOR_CALIBRATION_SCHEMA,
        scene_sha256=scene_fingerprint(task),
    )

    sample_path = result_dir(task) / "nominal_dynamics_signatures.csv"
    pd.DataFrame(rows).to_csv(sample_path, index=False)
    sample_df.to_csv(result_dir(task) / "nominal_monitor_ema_samples.csv", index=False)
    p = cal.save(
        task,
        {
            "episodes": int(episodes),
            "threshold_policy": "nominal_ema_max_with_10_percent_margin_v1",
            "reality_quantile": REALITY_QUANTILE,
            "disagreement_quantile": DISAGREEMENT_QUANTILE,
            "samples": len(rows),
            "monitor_samples": len(samples),
            "ema_alpha": EMA_ALPHA,
            "monitor_interval": MONITOR_EVERY_N_STEPS,
            "phase_sample_counts": {str(k): int(len(g)) for k, g in sample_df.groupby("phase")},
        },
    )

    if task == "push":
        print("PUSH OBJECT CALIBRATION:", json.dumps(cal.push_object_calibration))
        print("PUSH MASS SENSOR CALIBRATION:", json.dumps(cal.push_mass_calibration))
    print("\nV5 DYNAMICS CALIBRATION")
    print(f"SINDy reality threshold: {cal.sindy_reality_threshold:.6f}")
    print(f"NODE reality threshold:  {cal.node_reality_threshold:.6f}")
    print(f"disagreement threshold:  {cal.disagreement_threshold:.6f}")
    print(f"monitor interval:        every {MONITOR_EVERY_N_STEPS} steps")
    print(f"phase thresholds:        {sorted(phase_thresholds)}")
    print(f"matched EMA samples:     {len(samples)}")
    print(f"SINDy velocity threshold: {cal.sindy_velocity_threshold:.6f} rad/s")
    print(f"NODE velocity threshold:  {cal.node_velocity_threshold:.6f} rad/s")
    print(f"Payload sensor calibration: {json.dumps(cal.payload_observer_calibration)}")
    if task == "pick_and_place":
        print(f"Pick contact friction calibration: {json.dumps(cal.pick_friction_observer_calibration)}")
    print(f"Payload sensor status counts: {pd.DataFrame(rows)['payload_sensor_status'].value_counts().to_dict()}")
    print(f"samples: {sample_path}")
    print(f"config:  {p}")


# ---------------------------------------------------------------------------
# Collect labeled shift signatures for diagnosis
# ---------------------------------------------------------------------------
def collect_diagnosis(task: str, episodes: int, recovery: bool):
    push_model_hash = push_dynamics_fingerprint() if task == "push" else ""
    if episodes < 1:
        raise ValueError("Diagnosis collection requires positive episodes")
    env = make_shift_env(task, "normal", scenario_shift_step(task, 120), recovery)
    rows = []
    try:
        models = HeterogeneousDynamicsModels(task)
        controller = v4.EventArbitrator(task, recovery)
        task_cal = DynamicsCalibration.load(task)
        switch_cal = task_cal.switch_observer_calibration if task == "switch" else {}
        switch_policy_hash = switch_confirmation_fingerprint() if task == "switch" else ""
        if task == "switch" and not switch_cal.get("enabled"):
            raise RuntimeError("Run switch --mode calibrate first to fit the nominal button force model.")
        arm_cal = task_cal.arm_observer_calibration
        if task in ("pick_and_place", "switch") and not arm_cal.get("enabled"):
            raise RuntimeError(f"Run {task} --mode calibrate first to fit the nominal arm torque model.")
        if task == "push":
            switch_observer = PushSensorSuite(
                task_cal.push_friction_calibration, arm_cal,
                arm_enabled=ARM_OBSERVER_ENABLED,
                friction_enabled=PUSH_FRICTION_OBSERVER_ENABLED,
            )
        else:
            switch_observer = SwitchSensorSuite(switch_cal, arm_cal,
                arm_enabled=ARM_OBSERVER_ENABLED,
                button_enabled=(task == "switch"))
        push_mass_observer = PushMassObserver(
            task_cal.push_mass_calibration,
            enabled=(task == "push" and PUSH_MASS_OBSERVER_ENABLED),
        )
        payload_observer = PayloadForceObserver()
        push_sensor_hash = push_sensor_fingerprint(task_cal) if task == "push" else ""
        pick_friction_cal = task_cal.pick_friction_observer_calibration if task == "pick_and_place" else {}
        pick_friction_observer = PickContactFrictionObserver(pick_friction_cal)
        switch_observer.attach(env)
        for shift_type in SHIFT_TYPES:
            for ep in range(int(episodes)):
                env.shift_type = shift_type
                env.shift_severity = SHIFT_SEVERITIES[ep % len(SHIFT_SEVERITIES)]
                env.shift_step = scenario_shift_step(task, 120 + ((ep * 17) % 100))
                env.reset(seed=SEED + 1_000_000 + 10_000 * SHIFT_TYPES.index(shift_type) + ep)
                controller.reset(env)
                switch_observer.reset(ep)
                pick_friction_observer.reset(ep)
                push_mass_observer.reset()
                payload_observer.reset()
                payload_sample = {}
                model_signature = {}
                info = {}
                done = False
                while not done:
                    before = raw_obs(env)
                    out, _choice = controller.step(env, info)
                    _features, reward, term, trunc, info = out
                    after = raw_obs(env)
                    action = action_for_dynamics(env)
                    step = int(info.get("episode_steps", 0))
                    if task == "push" or not model_signature or step % MONITOR_EVERY_N_STEPS == 0:
                        ps, pn = models.predict(before, action)
                        model_signature = diagnostic_signature(before, action, after, ps, pn,
                            current_tracking_error(env), current_task_error(env),
                            float(info.get("gate", 0.0)))
                    sig = dict(model_signature)
                    if task == "push":
                        sig.update(push_object_features(before, after, ps, pn,
                            robot_cube_contact(env.base), float(env.base.model.opt.timestep) * 10))
                    if task in ("pick_and_place", "switch", "push"):
                        sig.update(switch_observer.finish_frame())
                    step = int(info.get("episode_steps", 0))
                    if task == "push":
                        sig.update(push_mass_observer.sample(env, step))
                    if task == "pick_and_place" and payload_observer_enabled(task):
                        if step % MONITOR_EVERY_N_STEPS == 0:
                            payload_sample = payload_observer.sample(env, step)
                        # The online monitor retains its last payload sample
                        # between model checks; training uses the same cadence.
                        sig.update(payload_sample)
                    if task == "pick_and_place":
                        sig.update(pick_friction_observer.sample(env, step,
                                                                str(env.current_phase)))
                    active_label = "normal"
                    if env.shift_applied and step >= int(env.shift_applied_at) + 3:
                        active_label = shift_type
                        # An unloaded button gives no evidence for its mass or
                        # friction: do not label unobservable approach rows as
                        # button shifts. Labels never enter the online observer.
                        if (task == "switch" and shift_type in ("mass", "friction", "combined")
                            and not sig.get("switch_sensor_valid", False)
                            and not sig.get("switch_shift_confirmed", False)):
                            # Before button excitation only the actuator
                            # component of a combined fault is observable.
                            active_label = "actuator" if shift_type == "combined" and sig.get("arm_frame_bad", False) else "normal"
                    observable = True
                    if task == "pick_and_place":
                        payload_valid = bool(sig.get("payload_sensor_valid", False))
                        slip_valid = bool(sig.get("pick_contact_sensor_valid", False)
                                          and sig.get("pick_friction_shift_confirmed", False))
                        arm_confirmed = bool(sig.get("arm_shift_confirmed", False))
                        if active_label == "mass":
                            observable = payload_valid
                        elif active_label == "friction":
                            observable = slip_valid
                        elif active_label == "actuator":
                            observable = arm_confirmed
                        elif active_label == "combined":
                            observable = arm_confirmed and (payload_valid or slip_valid)
                    elif task == "switch" and active_label in ("mass", "friction", "combined"):
                        observable = bool(sig.get("switch_sensor_valid", False))
                    rows.append({"episode": ep, "shift_scenario": shift_type, "step": step,
                                 "diagnosis_dataset_schema": 2,
                                 "diagnosis_observable": observable,
                                 "shift_severity": env.shift_severity,
                                 "shift_step": env.shift_step, "shift_applied": bool(env.shift_applied),
                                 "switch_model_sha256": sensor_calibration_fingerprint(switch_cal, arm_cal) if task == "switch" else "",
                                 "switch_confirmation_sha256": switch_policy_hash,
                                 "arm_model_sha256": sensor_calibration_fingerprint({}, arm_cal) if task == "pick_and_place" else "",
                                 "pick_friction_model_sha256": sensor_calibration_fingerprint(
                                     {"pick_friction": pick_friction_cal}, {}) if task == "pick_and_place" else "",
                                 "pick_payload_model_sha256": sensor_calibration_fingerprint(
                                     {"payload": task_cal.payload_observer_calibration}, {}) if task == "pick_and_place" else "",
                                 "push_dynamics_sha256": push_model_hash,
                                 "push_sensor_model_sha256": push_sensor_hash,
                                 "label": active_label, **sig})
                    done = bool(term or trunc)
                print(f"diagnosis {shift_type}: episode {ep + 1}/{episodes}", flush=True)
    finally:
        env.close()
    df = pd.DataFrame(rows)
    p = diagnosis_dataset_path(task)
    df.to_csv(p, index=False)
    missing = set(SHIFT_TYPES) - set(df["label"])
    print(df["label"].value_counts().to_string())
    print(f"saved: {p}")
    if missing:
        raise RuntimeError(f"No labeled transitions for {sorted(missing)}. Injection may occur after task completion; retry with an earlier --shift-step.")


# ---------------------------------------------------------------------------
# Train diagnosis classifier
# ---------------------------------------------------------------------------
def train_diagnoser(task: str):
    p = diagnosis_dataset_path(task)
    if not p.exists():
        raise FileNotFoundError(
            f"Missing diagnosis data: {p}\nRun --mode collect-diagnosis first."
        )

    df = pd.read_csv(p)
    if "diagnosis_observable" in df:
        total = len(df)
        df = df.loc[df["diagnosis_observable"].astype(str).str.lower().eq("true")].copy()
        print(f"Diagnosis uses {len(df)}/{total} rows with an observable target; "
              "unexcited fault frames are excluded, not relabeled as normal.")
    columns = diagnosis_columns(task)
    if not set(columns).issubset(df.columns):
        raise RuntimeError("Diagnosis dataset is stale; rerun --mode collect-diagnosis.")
    if task == "switch":
        cal = DynamicsCalibration.load(task)
        expected = sensor_calibration_fingerprint(cal.switch_observer_calibration, cal.arm_observer_calibration)
        if "switch_model_sha256" not in df or set(df["switch_model_sha256"].astype(str)) != {expected}:
            raise RuntimeError("Diagnosis data uses a different button baseline; rerun --mode collect-diagnosis.")
        if ("switch_confirmation_sha256" not in df
            or set(df["switch_confirmation_sha256"].astype(str)) != {switch_confirmation_fingerprint()}):
            raise RuntimeError("Switch confirmation policy changed; rerun --mode collect-diagnosis --episodes 6.")
    if task == "pick_and_place":
        cal = DynamicsCalibration.load(task)
        expected = sensor_calibration_fingerprint({}, cal.arm_observer_calibration)
        if "arm_model_sha256" not in df or set(df["arm_model_sha256"].astype(str)) != {expected}:
            raise RuntimeError("Pick diagnosis data uses a different arm torque baseline; rerun --mode collect-diagnosis.")
        expected_friction = sensor_calibration_fingerprint({"pick_friction": cal.pick_friction_observer_calibration}, {})
        if "pick_friction_model_sha256" not in df or set(df["pick_friction_model_sha256"].astype(str)) != {expected_friction}:
            raise RuntimeError("Pick diagnosis data uses a different contact-slip baseline; rerun --mode collect-diagnosis.")
        expected_payload = sensor_calibration_fingerprint({"payload": cal.payload_observer_calibration}, {})
        if "pick_payload_model_sha256" not in df or set(df["pick_payload_model_sha256"].astype(str)) != {expected_payload}:
            raise RuntimeError("Pick diagnosis data uses a different payload baseline; rerun --mode collect-diagnosis.")
    if task == "push":
        expected = push_dynamics_fingerprint()
        if "push_dynamics_sha256" not in df or set(df["push_dynamics_sha256"].astype(str)) != {expected}:
            raise RuntimeError("Push diagnosis data uses different dynamics; rerun --mode collect-diagnosis.")
        expected_sensor = push_sensor_fingerprint(DynamicsCalibration.load(task))
        if "push_sensor_model_sha256" not in df or set(df["push_sensor_model_sha256"].astype(str)) != {expected_sensor}:
            raise RuntimeError("Push diagnosis data uses different sensor baselines; rerun --mode collect-diagnosis.")
    feature_frame = df[columns].replace({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).fillna(0.0)
    X = feature_frame.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(X)):
        raise ValueError("Diagnosis data contains invalid numeric features; inspect the collection logs.")
    y = df["label"].astype(str).to_numpy()

    # Episode/scenario aware split to reduce leakage from adjacent timesteps.
    groups = (
        df["shift_scenario"].astype(str)
        + "_"
        + df["episode"].astype(str)
    ).to_numpy()
    unique = np.unique(groups)
    rng = np.random.default_rng(SEED + 4444)
    rng.shuffle(unique)
    n_train = max(1, int(0.8 * len(unique)))
    train_groups = set(unique[:n_train])
    if task in ("switch", "pick_and_place", "push"):
        train_groups = set()
        strata = (["shift_scenario", "shift_severity"]
                  if "diagnosis_dataset_schema" in df else ["shift_scenario"])
        for scenario, frame in df.groupby(strata):
            scenario_groups = np.unique(frame["shift_scenario"].astype(str) + "_" + frame["episode"].astype(str))
            if len(scenario_groups) < 2:
                raise ValueError(f"{task} diagnosis training needs two episodes per scenario/severity; collect with --episodes 6 or more.")
            rng.shuffle(scenario_groups)
            count = min(len(scenario_groups) - 1, max(1, int(0.8 * len(scenario_groups))))
            train_groups.update(scenario_groups[:count])
    train_mask = np.array([g in train_groups for g in groups])
    test_mask = ~train_mask
    if task in ("switch", "pick_and_place", "push") and (set(y[train_mask]) != set(SHIFT_TYPES) or set(y[test_mask]) != set(SHIFT_TYPES)):
        raise ValueError(f"A {task} shift class is missing from the episode-held-out train/test split. Collect more diagnosis episodes.")

    model = RandomForestClassifier(
        n_estimators=RF_TREES,
        max_depth=RF_MAX_DEPTH,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(X[train_mask], y[train_mask])

    pred = model.predict(X[test_mask])
    acc = accuracy_score(y[test_mask], pred)
    report = classification_report(
        y[test_mask], pred, zero_division=0, output_dict=True
    )
    cm = confusion_matrix(y[test_mask], pred, labels=model.classes_)

    payload = {
        "model": model,
        "classes": model.classes_.tolist(),
        "signature_columns": columns,
        "diagnosis_dataset_schema": int(df["diagnosis_dataset_schema"].min()) if "diagnosis_dataset_schema" in df else 1,
        "training_scene_sha256": scene_fingerprint(task),
        "dataset_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "training_groups": sorted(set(groups[train_mask])),
        "held_out_groups": sorted(set(groups[test_mask])),
        "held_out_metrics": report,
        "evaluation_scope": "observable target frames; end-to-end coverage is measured by runtime validation",
        "push_dynamics_sha256": push_dynamics_fingerprint() if task == "push" else None,
        "push_sensor_model_sha256": push_sensor_fingerprint(DynamicsCalibration.load(task)) if task == "push" else None,
        "switch_model_sha256": sensor_calibration_fingerprint(DynamicsCalibration.load(task).switch_observer_calibration, DynamicsCalibration.load(task).arm_observer_calibration) if task == "switch" else None,
        "switch_confirmation_sha256": switch_confirmation_fingerprint() if task == "switch" else None,
        "arm_model_sha256": sensor_calibration_fingerprint({}, DynamicsCalibration.load(task).arm_observer_calibration) if task == "pick_and_place" else None,
        "pick_friction_model_sha256": sensor_calibration_fingerprint(
            {"pick_friction": DynamicsCalibration.load(task).pick_friction_observer_calibration}, {}) if task == "pick_and_place" else None,
        "pick_payload_model_sha256": sensor_calibration_fingerprint(
            {"payload": DynamicsCalibration.load(task).payload_observer_calibration}, {}) if task == "pick_and_place" else None,
    }
    out = diagnoser_path(task)
    with open(out, "wb") as f:
        pickle.dump(payload, f)

    metrics = pd.DataFrame(report).T.reset_index().rename(columns={"index": "class"})
    metrics.insert(0, "accuracy_overall", float(acc))
    metrics_path = result_dir(task) / "diagnoser_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    validation_manifest = {key: value for key, value in payload.items() if key != "model"}
    (result_dir(task) / "diagnoser_validation.json").write_text(
        json.dumps(validation_manifest, indent=2), encoding="utf-8")

    cm_df = pd.DataFrame(cm, index=model.classes_, columns=model.classes_)
    cm_path = result_dir(task) / "diagnoser_confusion_matrix.csv"
    cm_df.to_csv(cm_path)

    print("\nSHIFT DIAGNOSER")
    print(f"accuracy: {acc:.4f}")
    print(metrics.to_string(index=False))
    print("\nconfusion matrix")
    print(cm_df.to_string())
    print(f"model:   {out}")
    print(f"metrics: {metrics_path}")


# ---------------------------------------------------------------------------
# V5 controller
# ---------------------------------------------------------------------------
class V5Controller:
    """V4 nominally, phase-specific selective adaptation after a detected shift."""

    def __init__(self, task: str, recovery: bool, models: HeterogeneousDynamicsModels):
        self.task = task
        self.recovery = recovery
        self.fixed_control = V5_FIXED_CONTROL
        self.adaptation_enabled = bool(V5_ADAPTATION_ENABLED and not self.fixed_control)
        self.v4 = v4.EventArbitrator(task, recovery)
        self.monitor = DynamicsMonitor(task, models)
        self.payload_observer = PayloadForceObserver()
        self.pick_friction_observer = PickContactFrictionObserver(
            self.monitor.cal.pick_friction_observer_calibration)
        self.push_mass_observer = PushMassObserver(self.monitor.cal.push_mass_calibration,
                                                  enabled=(task == "push" and PUSH_MASS_OBSERVER_ENABLED))
        self.switch_observer = SwitchSensorSuite(self.monitor.cal.switch_observer_calibration,
            self.monitor.cal.arm_observer_calibration, arm_enabled=ARM_OBSERVER_ENABLED,
            button_enabled=SWITCH_OBSERVER_ENABLED)
        if task == "push":
            self.switch_observer = PushSensorSuite(self.monitor.cal.push_friction_calibration,
                self.monitor.cal.arm_observer_calibration, arm_enabled=ARM_OBSERVER_ENABLED,
                friction_enabled=PUSH_FRICTION_OBSERVER_ENABLED)
            if PUSH_FRICTION_OBSERVER_ENABLED and not self.switch_observer.friction.enabled:
                raise RuntimeError("Push friction observer needs nominal calibration; run --task push --mode calibrate --episodes 30.")
        if task in ("switch", "push", "pick_and_place") and ARM_OBSERVER_ENABLED and not self.switch_observer.enabled:
            raise RuntimeError("Arm torque observer needs nominal calibration; run --mode calibrate.")
        if task == "switch" and SWITCH_OBSERVER_ENABLED and not self.switch_observer.button.enabled:
            raise RuntimeError("Switch force observer needs nominal calibration; run --mode calibrate.")
        self.diagnoser = ShiftDiagnoser(task)

        self.attention_remaining = 0
        self.last_info = {}
        self.last_signature = None
        self.last_diagnosis = "normal"
        self.last_diagnosis_conf = 0.0
        self.last_state = DynamicsMonitor.NORMAL

        self.locked_diagnosis = None
        self.locked_diagnosis_conf = 0.0
        self.locked_diagnosis_source = "none"
        self.pick_fault_components = set()
        self._switch_refinement_count = 0
        self._switch_refinement_step = None
        self._override_candidate = None
        self._override_count = 0

        self.held_controller = None
        self.hold_steps_remaining = 0
        self.controller_switches_after_shift = 0
        self.shift_seen = False
        self.last_adaptation_mode = "nominal"
        self.last_control_phase = None
        self.phase_best_tracking_error = float("inf")
        self.phase_stagnant_steps = 0
        self.precontact_stall_interventions = 0
        self.relaxed_phase_advances = 0

    @property
    def experts(self):
        return self.v4.base.experts

    def reset(self, env):
        self.v4.reset(env)
        self.monitor.reset()
        self.payload_observer.reset()
        self.pick_friction_observer.reset()
        self.push_mass_observer.reset()
        self.switch_observer.reset()
        if self.task == "push": self.switch_observer.friction.trace_enabled = TRACE_PUSH_FRICTION
        if self.task in ("switch", "push", "pick_and_place") and (SWITCH_OBSERVER_ENABLED or ARM_OBSERVER_ENABLED or PUSH_FRICTION_OBSERVER_ENABLED):
            self.switch_observer.attach(env)
        self.attention_remaining = 0
        self.last_info = {}
        self.last_signature = None
        self.last_diagnosis = "normal"
        self.last_diagnosis_conf = 0.0
        self.last_state = DynamicsMonitor.NORMAL
        self.locked_diagnosis = None
        self.locked_diagnosis_conf = 0.0
        self.locked_diagnosis_source = "none"
        self.pick_fault_components = set()
        self._switch_refinement_count = 0
        self._switch_refinement_step = None
        self._override_candidate = None
        self._override_count = 0
        self.held_controller = None
        self.hold_steps_remaining = 0
        self.controller_switches_after_shift = 0
        self.shift_seen = False
        self.last_adaptation_mode = "nominal"
        self.last_control_phase = None
        self.phase_best_tracking_error = float("inf")
        self.phase_stagnant_steps = 0
        self.precontact_stall_interventions = 0
        self.relaxed_phase_advances = 0
        env.set_post_shift_adaptation(False, "none", 1.0, 1.0)
        env.recovery_grace_remaining = 0
        env.recovery_grace_activations = 0

    def _update_diagnosis_lock(self, diagnosis: str, conf: float) -> None:
        if diagnosis in ("normal", "model_uncertainty", "unknown"):
            return

        if self.locked_diagnosis is None:
            if conf >= DIAGNOSIS_LOCK_CONF:
                self.locked_diagnosis = diagnosis
                self.locked_diagnosis_conf = float(conf)
            return

        if diagnosis == self.locked_diagnosis:
            self.locked_diagnosis_conf = max(
                float(self.locked_diagnosis_conf), float(conf)
            )
            self._override_candidate = None
            self._override_count = 0
            return

        # Only a very strong, persistent contradictory diagnosis can replace
        # the lock. This prevents mass -> actuator -> combined display chatter.
        if conf >= DIAGNOSIS_OVERRIDE_CONF:
            if self._override_candidate == diagnosis:
                self._override_count += 1
            else:
                self._override_candidate = diagnosis
                self._override_count = 1
            if self._override_count >= DIAGNOSIS_OVERRIDE_CONFIRM_CHECKS:
                self.locked_diagnosis = diagnosis
                self.locked_diagnosis_conf = float(conf)
                self._override_candidate = None
                self._override_count = 0
        else:
            self._override_candidate = None
            self._override_count = 0

    def _resolve_push_sensor_diagnosis(self, sig: dict[str, Any]) -> bool:
        if self.task != "push": return False
        components = []
        if PUSH_MASS_OBSERVER_ENABLED and sig.get("push_mass_shift_evidence", False): components.append("mass")
        if PUSH_FRICTION_OBSERVER_ENABLED and sig.get("push_friction_shift_evidence", False): components.append("friction")
        if ARM_OBSERVER_ENABLED and sig.get("arm_dynamics_shift_evidence", False): components.append("actuator")
        if not components: return False
        self.locked_diagnosis = components[0] if len(components) == 1 else "combined"
        self.locked_diagnosis_conf = 0.0
        self.locked_diagnosis_source = ({"mass":"push_total_force_rule", "friction":"push_floor_friction_rule",
            "actuator":"push_arm_torque_rule"}[components[0]] if len(components) == 1 else "push_multi_sensor_rule")
        sig["observed_fault_components"] = "+".join(components)
        self._override_candidate = None; self._override_count = 0
        return True

    def _resolve_switch_sensor_diagnosis(self, sig: dict[str, Any]) -> bool:
        """Refine a partial diagnosis after two independent confirmed alarms.

        This identifies simultaneous arm and button abnormalities. It does not
        infer the injected scenario or classify the button's mass/friction cause.
        Confirmation is supplied by the existing nominal sensor observers.
        """
        if self.task != "switch":
            return False
        both_confirmed = (
            bool(sig.get("arm_observer_enabled", False))
            and bool(sig.get("switch_observer_enabled", False))
            and bool(sig.get("arm_shift_confirmed", False))
            and bool(sig.get("switch_shift_confirmed", False))
            and bool(sig.get("arm_dynamics_shift_evidence", False))
            and bool(sig.get("switch_dynamics_shift_evidence", False))
        )
        if not both_confirmed:
            # Expanding a measured actuator diagnosis to combined retains the
            # known component; it is not a contradictory class replacement.
            # Let RF refine that partial diagnosis on two strong, valid button
            # frames within 40 ms, using its ordinary acceptance confidence.
            # The 0.97 class-replacement gate otherwise freezes actuator-only
            # even when RF repeatedly identifies the additional button fault.
            if (self.locked_diagnosis == "combined"
                and self.locked_diagnosis_source == "trained_classifier_refinement"):
                return True
            step = int(self.last_info.get("episode_steps", 0))
            previous = self._switch_refinement_step
            if previous is not None and (step < previous or step - previous > 2):
                self._switch_refinement_count = 0
                self._switch_refinement_step = None
            valid_refinement = bool(
                sig.get("switch_sensor_valid", False)
                and sig.get("switch_observer_enabled", False)
                and sig.get("arm_observer_enabled", False)
                and sig.get("arm_dynamics_shift_evidence", False)
                and float(sig.get("switch_force_ratio", 0.0)) >= 4.0
                and sig.get("classifier_diagnosis") == "combined"
                and float(sig.get("classifier_confidence", 0.0)) >= DIAGNOSIS_LOCK_CONF
                and self.locked_diagnosis in (None, "actuator"))
            if valid_refinement:
                if self._switch_refinement_step != step:
                    self._switch_refinement_count += 1
                    self._switch_refinement_step = step
            elif sig.get("switch_sensor_valid", False):
                self._switch_refinement_count = 0
                self._switch_refinement_step = None
            if self._switch_refinement_count >= 2:
                self.locked_diagnosis = "combined"
                self.locked_diagnosis_conf = float(sig["classifier_confidence"])
                self.locked_diagnosis_source = "trained_classifier_refinement"
                self._override_candidate = None
                self._override_count = 0
                return True
            return False
        self.locked_diagnosis = "combined"
        # A sensor rule has no calibrated classifier probability.
        self.locked_diagnosis_conf = 0.0
        self.locked_diagnosis_source = "arm_button_sensor_rule"
        self._override_candidate = None
        self._override_count = 0
        return True

    def _resolve_pick_sensor_diagnosis(self, sig: dict[str, Any]) -> bool:
        if self.task != "pick_and_place":
            return False
        components = []
        if bool(sig.get("payload_mass_shift_evidence", False)):
            components.append("mass")
        if (ARM_OBSERVER_ENABLED and bool(sig.get("arm_observer_enabled", False))
                and bool(sig.get("arm_dynamics_shift_evidence", False))):
            components.append("actuator")
        if bool(sig.get("pick_friction_shift_evidence", False)):
            components.append("friction")
        # Only independent sensor confirmations enter this set. A provisional
        # RF class is not a second measured component. Retain confirmed
        # components across brief gaps and allow later evidence to refine a
        # partial diagnosis into a combined one.
        self.pick_fault_components.update(components)
        components = sorted(self.pick_fault_components)
        if not components:
            return False
        self.locked_diagnosis = components[0] if len(components) == 1 else "combined"
        self.locked_diagnosis_conf = 0.0
        self.locked_diagnosis_source = ({("actuator",): "pick_arm_torque_rule",
            ("friction",): "pick_contact_slip_rule", ("mass",): "payload_force_rule"}.get(
                tuple(components), "pick_multi_sensor_rule"))
        sig["observed_fault_components"] = "+".join(components)
        self._override_candidate = None
        self._override_count = 0
        return True

    def _best_residual_from_v3b(self, env):
        d = self.v4.base.decide(env)
        scores = d.scores
        residual_names = ["error", "phase"]
        best_residual = max(residual_names, key=lambda n: scores[n])

        selected = d.selected
        if selected == "pid":
            gap = scores["pid"] - scores[best_residual]
            if gap <= SHIFT_RESIDUAL_OVERRIDE_MARGIN:
                selected = best_residual
        return selected, d

    def _phase_authority(self, env) -> tuple[float, float, str]:
        phase = env.current_phase
        if self.task in ("push", "switch"):
            arm = {"APPROACH": 1.05, "DESCEND": 1.05, "PUSH": 1.15, "PRESS": 1.05}.get(phase, 1.0)
            return arm, 0.0, f"{self.task}_{phase.lower()}_adapt"
        arm = float(PHASE_ARM_AUTHORITY.get(phase, 1.15))
        grip = float(PHASE_GRIP_AUTHORITY.get(phase, 1.0))

        # Once tracking is stable, move the arm authority halfway back toward
        # nominal instead of leaving elevated authority indefinitely.
        if (
            current_tracking_error(env) <= STABLE_TRACKING_ERROR_M
            and current_task_error(env) <= STABLE_TASK_ERROR_M
        ):
            arm = 1.0 + 0.5 * (arm - 1.0)

        if phase in ("GRASP", "LIFT"):
            mode = "grasp_stabilize" if phase == "GRASP" else "lift_stabilize"
        elif phase == "TRANSPORT":
            mode = "transport_adapt"
        elif phase == "DESCEND":
            mode = "descend_adapt"
        elif phase == "RELEASE":
            mode = "release_nominal"
        else:
            mode = "adaptive_arbitration"
        return arm, grip, mode

    def _apply_hysteresis(self, desired: str, env) -> str:
        if not self.shift_seen:
            self.held_controller = desired
            return desired

        emergency = (
            current_task_error(env) >= CONTROLLER_EMERGENCY_ERROR_M
            or current_tracking_error(env) >= CONTROLLER_EMERGENCY_ERROR_M
        )

        if self.held_controller is None:
            self.held_controller = desired
            self.hold_steps_remaining = CONTROLLER_HOLD_STEPS
            return desired

        if desired == self.held_controller:
            self.hold_steps_remaining = max(0, self.hold_steps_remaining - 1)
            return self.held_controller

        if self.hold_steps_remaining > 0 and not emergency:
            self.hold_steps_remaining -= 1
            return self.held_controller

        previous = self.held_controller
        self.held_controller = desired
        self.hold_steps_remaining = CONTROLLER_HOLD_STEPS
        if previous != desired:
            self.controller_switches_after_shift += 1
        return desired

    def select_before_step(self, env):
        if getattr(self, "fixed_control", False):
            # Measurement experiment: the detector never changes control,
            # including its uncertainty fallback before a confirmed shift.
            env.set_post_shift_adaptation(False, "none", 1.0, 1.0)
            choice = self.v4.decide(env, self.last_info)
            self.last_adaptation_mode = f"fixed_v4:{choice.reason}"
            return choice.selected, self.last_adaptation_mode, choice.base_decision

        # Before a confirmed shift, preserve the original V4/uncertainty behavior.
        if self.last_state == DynamicsMonitor.UNCERTAIN and not self.shift_seen:
            self.last_adaptation_mode = "model_uncertainty"
            return "pid", "model_uncertainty", None

        if self.shift_seen and not getattr(self, "adaptation_enabled", True):
            # Detect and diagnose as usual, but retain the nominal V4 control
            # path after confirmation. No V5 scaling, grace or hysteresis.
            env.set_post_shift_adaptation(False, "none", 1.0, 1.0)
            choice = self.v4.decide(env, self.last_info)
            self.last_adaptation_mode = f"adaptation_off:v4:{choice.reason}"
            return choice.selected, self.last_adaptation_mode, choice.base_decision

        if not self.shift_seen:
            choice = self.v4.decide(env, self.last_info)
            self.last_adaptation_mode = f"v4:{choice.reason}"
            return choice.selected, self.last_adaptation_mode, choice.base_decision

        if self.task in ("pick_and_place", "switch") and not _pick_adaptation_allowed(self):
            env.set_post_shift_adaptation(False, "none", 1.0, 1.0)
            self.held_controller = None
            self.hold_steps_remaining = 0
            self.attention_remaining = 0
            choice = self.v4.decide(env, self.last_info)
            self.last_adaptation_mode = f"diagnosis_observe_only:v4:{choice.reason}"
            return choice.selected, self.last_adaptation_mode, choice.base_decision

        phase = env.current_phase

        # Never carry a held controller from one manipulation phase into the next.
        # This is a major source of slow PRE_GRASP -> DESCEND -> GRASP transitions.
        if phase != self.last_control_phase:
            self.held_controller = None
            self.hold_steps_remaining = 0
            self.last_control_phase = phase
            self.phase_best_tracking_error = float("inf")
            self.phase_stagnant_steps = 0

        arm_scale, grip_scale, adapt_mode = self._phase_authority(env)
        diagnosis = self.locked_diagnosis or self.last_diagnosis

        tracking = current_tracking_error(env)

        # Track real progress inside the current manipulation phase. Small
        # oscillations do not count as progress; this lets V5 detect that it is
        # stuck in PRE_GRASP/DESCEND without forcing a phase transition.
        if tracking + PRECONTACT_PROGRESS_EPS_M < self.phase_best_tracking_error:
            self.phase_best_tracking_error = float(tracking)
            self.phase_stagnant_steps = 0
        else:
            self.phase_stagnant_steps += 1

        grasping = False
        if self.task == "pick_and_place":
            try:
                grasping = bool(env._is_grasping(self.last_info))
            except Exception:
                grasping = bool(self.last_info.get("is_grasping", False))

        decision = None

        # MASS/COMBINED BEFORE FIRST REAL GRASP:
        # Continue the exact same V4/V2 control path used in a normal episode.
        # Detection and diagnosis remain active and visible, but they do not
        # change controller selection, residual authority, waypoints, gripper
        # commands, or phase progression before bilateral grasp.
        if (
            self.task == "pick_and_place"
            and diagnosis in ("mass", "combined")
            and not env.ever_grasped
            and phase in ("APPROACH", "PRE_GRASP", "DESCEND", "GRASP")
        ):
            # True observe-only mode: do not let post-detection arbitration
            # switch to error/phase before the first real grasp.
            env.set_post_shift_adaptation(False, diagnosis, 1.0, 1.0)
            self.held_controller = "pid"
            self.hold_steps_remaining = 0
            adapt_mode = f"{diagnosis}_observe_only_pregrasp"
            self.last_adaptation_mode = adapt_mode
            return "pid", adapt_mode, None

        if phase in ("APPROACH", "PRE_GRASP"):
            # Use nominal PID only once the waypoint is already nearly reached.
            # Otherwise retain bounded residual correction. In particular, a
            # mass diagnosis must NOT disable pre-contact correction: the recent
            # failure mode showed PRE_GRASP consuming almost the full episode.
            if tracking <= PRE_GRASP_PID_SETTLE_ERROR_M:
                desired = "pid"
                arm_scale = 1.0
                grip_scale = 1.0
                adapt_mode = "pregrasp_settle_pid"
            elif (
                phase == "PRE_GRASP"
                and (
                    self.phase_stagnant_steps >= PREGRASP_STALL_STEPS
                    or int(env.phase_steps) >= PREGRASP_FORCE_PROGRESS_AFTER_STEPS
                )
            ):
                desired = "error"
                arm_scale = max(arm_scale, PREGRASP_STALL_ARM_SCALE)
                grip_scale = 1.0
                adapt_mode = "pregrasp_progress_recovery"
                self.precontact_stall_interventions += 1
                # Do not let an old hysteresis hold block the progress action.
                self.held_controller = None
                self.hold_steps_remaining = 0
                self.phase_stagnant_steps = 0
            else:
                desired, decision = self._best_residual_from_v3b(env)
                # For a mass shift, prefer the error expert when V3b would fall
                # back to PID while the waypoint is still materially far away.
                if diagnosis == "mass" and desired == "pid":
                    desired = "error"
                adapt_mode = "pregrasp_adapt"

        elif phase == "DESCEND":
            if tracking <= DESCEND_PID_SETTLE_ERROR_M:
                desired = "pid"
                arm_scale = 1.0
                grip_scale = 1.0
                adapt_mode = "descend_settle_pid"
            elif (
                self.phase_stagnant_steps >= DESCEND_STALL_STEPS
                or int(env.phase_steps) >= DESCEND_FORCE_PROGRESS_AFTER_STEPS
            ):
                desired = "error"
                arm_scale = max(arm_scale, DESCEND_STALL_ARM_SCALE)
                adapt_mode = "descend_progress_recovery"
                self.precontact_stall_interventions += 1
                self.held_controller = None
                self.hold_steps_remaining = 0
                self.phase_stagnant_steps = 0
            else:
                desired = "error"
                adapt_mode = "descend_adapt"

        elif phase in ("PUSH", "PRESS") and self.task in ("push", "switch"):
            grip_scale = 0.0
            # Contact phases use their task's trained experts. A stalled residual
            # returns to nominal PID; no forced success or object repositioning.
            if self.phase_stagnant_steps >= 30:
                desired = "pid"
                arm_scale = 1.0
                adapt_mode = f"{self.task}_stalled_pid_fallback"
                self.held_controller = None
                self.hold_steps_remaining = 0
            else:
                desired, decision = self._best_residual_from_v3b(env)
                arm_scale = min(arm_scale, 1.15 if phase == "PUSH" else 1.05)
                adapt_mode = f"{self.task}_contact_adapt"

        elif phase == "GRASP":
            if not grasping:
                # Acquisition is not recovery. Keep the arm conservative and let
                # the nominal gripper close without residual gripper interference.
                desired = "pid"
                arm_scale = 1.0
                grip_scale = 0.0
                adapt_mode = "grasp_acquire"
            else:
                desired = "phase"
                arm_scale = min(arm_scale, 1.05)
                grip_scale = 0.0
                adapt_mode = "grasp_hold"
                env.start_recovery_grace(RECOVERY_GRACE_STEPS)

        elif phase == "LIFT":
            grip_scale = 0.0
            if grasping:
                if diagnosis == "friction":
                    # Smooth the held-object trajectory after measured pad slip.
                    # The nominal gripper hold remains active; only the learned
                    # residual is removed while the cube is being stabilized.
                    desired = "pid"
                    arm_scale = 1.0
                    adapt_mode = "friction_lift_pid_stabilize"
                elif diagnosis in ("mass", "combined"):
                    desired = "phase"
                    arm_scale = min(max(1.0, arm_scale), MASS_LIFT_ARM_SCALE)
                    adapt_mode = f"{diagnosis}_lift_compensate"
                else:
                    desired = "phase"
                    arm_scale = min(arm_scale, 1.10)
                    adapt_mode = "lift_stabilize"
                env.start_recovery_grace(RECOVERY_GRACE_STEPS)
            else:
                # If a previously acquired grasp is momentarily lost, avoid
                # aggressive arm residuals while the grace logic decides whether
                # a genuine recovery reset is required.
                desired = "pid"
                arm_scale = 1.0
                adapt_mode = "lift_recover_hold"

        elif phase == "TRANSPORT":
            if diagnosis == "friction":
                desired = "pid"
                arm_scale = 1.0
                grip_scale = 0.0
                adapt_mode = "friction_transport_pid_stabilize"
            elif diagnosis in ("mass", "combined"):
                desired, decision = self._best_residual_from_v3b(env)
                arm_scale = min(max(1.0, arm_scale), MASS_TRANSPORT_ARM_SCALE)
                grip_scale = 0.0
                adapt_mode = f"{diagnosis}_transport_compensate"
            else:
                desired, decision = self._best_residual_from_v3b(env)
                adapt_mode = "transport_adapt"

        elif phase == "RELEASE":
            choice = self.v4.decide(env, self.last_info)
            desired = choice.selected
            decision = choice.base_decision
            arm_scale = 1.0
            grip_scale = 1.0
            adapt_mode = "release_nominal"

        else:
            choice = self.v4.decide(env, self.last_info)
            desired = choice.selected
            decision = choice.base_decision

        env.set_post_shift_adaptation(True, diagnosis, arm_scale, grip_scale)
        self.last_adaptation_mode = adapt_mode

        selected = self._apply_hysteresis(desired, env)
        return selected, adapt_mode, decision

    def observe_transition(
        self,
        env,
        before: np.ndarray,
        action: np.ndarray,
        after: np.ndarray,
        info: dict[str, Any],
    ):
        state, sig = self.monitor.update(
            before,
            action,
            after,
            current_tracking_error(env),
            current_task_error(env),
            float(info.get("gate", 0.0)),
            int(info.get("episode_steps", 0)),
            phase=str(env.current_phase),
            payload_sample=(self.payload_observer.sample(env, int(info.get("episode_steps", 0)))
                            if payload_observer_enabled(self.task) else None),
            pick_friction_sample=(self.pick_friction_observer.sample(
                env, int(info.get("episode_steps", 0)), str(env.current_phase))
                if self.task == "pick_and_place" else None),
            switch_sample=(self.switch_observer.finish_frame() if self.task in ("switch", "push", "pick_and_place") else None),
            push_contact=(robot_cube_contact(env.base) if self.task == "push" else False),
            push_mass_sample=(self.push_mass_observer.sample(env, int(info.get("episode_steps", 0)))
                              if self.task == "push" else None),
            control_dt=(float(env.base.model.opt.timestep) * 10 if self.task == "push" else 0.02),
        )

        self.last_state = state
        self.last_signature = sig
        self.last_info = dict(info)

        if state == DynamicsMonitor.SHIFT:
            first_shift = not self.shift_seen
            self.shift_seen = True

            if sig is not None:
                diagnosis, conf = self.diagnoser.predict(sig)
                sig["classifier_diagnosis"] = diagnosis
                sig["classifier_confidence"] = float(conf)
                if self._resolve_push_sensor_diagnosis(sig):
                    pass
                elif self._resolve_pick_sensor_diagnosis(sig):
                    pass
                elif self.task == "push" and sig.get("push_mass_shift_evidence", False):
                    # Identifies the observed mass component. Other concurrent
                    # faults are not ruled out and are not invented by this rule.
                    self.locked_diagnosis = "mass"
                    self.locked_diagnosis_conf = 0.0
                    self.locked_diagnosis_source = "push_total_force_rule"
                    self._override_candidate = None
                    self._override_count = 0
                elif self._resolve_switch_sensor_diagnosis(sig):
                    pass
                elif sig.get("payload_mass_shift_evidence", False) and self.locked_diagnosis is None:
                    # Deterministic load identification, not RF classification.
                    # No probability is invented for a sensor rule. A mass
                    # change does not rule out simultaneous friction/actuator changes.
                    self.locked_diagnosis = "mass"
                    self.locked_diagnosis_conf = 0.0
                    self.locked_diagnosis_source = "payload_force_rule"
                else:
                    old_lock = (self.locked_diagnosis, self.locked_diagnosis_conf)
                    self._update_diagnosis_lock(diagnosis, conf)
                    if (self.locked_diagnosis, self.locked_diagnosis_conf) != old_lock:
                        self.locked_diagnosis_source = "trained_classifier"
                sig["diagnosis_source"] = (self.locked_diagnosis_source if self.locked_diagnosis is not None
                                           else "trained_classifier")
                if self.locked_diagnosis is not None:
                    self.last_diagnosis = self.locked_diagnosis
                    self.last_diagnosis_conf = self.locked_diagnosis_conf
                else:
                    self.last_diagnosis = diagnosis
                    self.last_diagnosis_conf = float(conf)

            if not getattr(self, "adaptation_enabled", True):
                env.set_post_shift_adaptation(False, "none", 1.0, 1.0)
                return state, sig

            if self.task in ("pick_and_place", "switch") and not _pick_adaptation_allowed(self):
                env.set_post_shift_adaptation(False, "none", 1.0, 1.0)
                self.attention_remaining = 0
                return state, sig

            self.attention_remaining = max(
                self.attention_remaining,
                SHIFT_ATTENTION_STEPS,
            )

            # Recovery grace is only meaningful after an actual grasp exists.
            # Initial GRASP acquisition must remain visible and must not be
            # artificially protected as if the cube were already secured.
            if env.ever_grasped and env.current_phase in ("GRASP", "LIFT"):
                env.start_recovery_grace(RECOVERY_GRACE_STEPS)

            diagnosis_now = self.locked_diagnosis or self.last_diagnosis
            if (
                self.task == "pick_and_place"
                and diagnosis_now in ("mass", "combined")
                and not env.ever_grasped
            ):
                # Observe-only before grasp: keep detection/diagnosis locked, but
                # leave the task controller exactly on its normal V2/V4 path.
                env.set_post_shift_adaptation(
                    False, diagnosis_now, 1.0, 1.0
                )
            else:
                arm_scale, grip_scale, _ = self._phase_authority(env)
                env.set_post_shift_adaptation(
                    True, diagnosis_now, arm_scale, grip_scale
                )

        elif state == DynamicsMonitor.UNCERTAIN:
            if self.shift_seen and self.locked_diagnosis is not None:
                # Once a real shift is confirmed, do not discard the stable
                # diagnosis because one later monitor sample is uncertain.
                self.last_diagnosis = self.locked_diagnosis
                self.last_diagnosis_conf = self.locked_diagnosis_conf
            else:
                self.last_diagnosis = "model_uncertainty"
                self.last_diagnosis_conf = 0.0
                env.set_post_shift_adaptation(False, "none", 1.0, 1.0)

        else:
            if self.shift_seen and self.locked_diagnosis is not None:
                self.last_diagnosis = self.locked_diagnosis
                self.last_diagnosis_conf = self.locked_diagnosis_conf
            else:
                self.last_diagnosis = "normal"
                self.last_diagnosis_conf = 0.0
                env.set_post_shift_adaptation(False, "none", 1.0, 1.0)

        return state, sig


# ---------------------------------------------------------------------------
# Unified rollout
# ---------------------------------------------------------------------------
POST_SUCCESS_OBSERVE_STEPS = 0
V5_ADAPTATION_ENABLED = True
V5_FIXED_CONTROL = False


def observe_switch_after_success(env, controller, steps: int):
    """Diagnostic physics continuation; hold the last applied servo setpoints.

    Never call Gym step after termination. Do not add rewards, task steps,
    controller decisions or model-based detections. Keep online diagnosis intact.
    """
    fields = {
        "post_success_observation_steps": 0,
        "post_success_observation_seconds": 0.0,
        "diagnosis_at_success": controller.locked_diagnosis or controller.last_diagnosis,
        "post_success_diagnosis": controller.locked_diagnosis or controller.last_diagnosis,
        "post_success_diagnosis_source": controller.locked_diagnosis_source,
        "post_success_button_confirmed": False,
    }
    rows = []
    if steps <= 0 or env.task != "switch":
        return fields, rows
    base = env.base
    sensor = controller.switch_observer
    saved = (controller.locked_diagnosis, controller.locked_diagnosis_conf,
             controller.locked_diagnosis_source, controller._override_candidate,
             controller._override_count)
    start = float(base.data.time)
    try:
        for frame in range(int(steps)):
            for _ in range(10):
                q = float(base.data.qpos[base.button_qpos_adr])
                v = float(base.data.qvel[base.button_dof_adr])
                arm_state = sensor.before_physics(base)
                mujoco.mj_step(base.model, base.data)
                sensor(base, q, v)
                if arm_state is not None:
                    sensor.after_physics(base, arm_state)
            sig = sensor.finish_frame()
            sig["arm_dynamics_shift_evidence"] = bool(
                ARM_OBSERVER_ENABLED and sig.get("arm_observer_enabled", False)
                and sig.get("arm_shift_confirmed", False))
            sig["switch_dynamics_shift_evidence"] = bool(
                SWITCH_OBSERVER_ENABLED and sig.get("switch_observer_enabled", False)
                and sig.get("switch_shift_confirmed", False))
            controller._resolve_switch_sensor_diagnosis(sig)
            fields.update({
                "post_success_observation_steps": frame + 1,
                "post_success_observation_seconds": float(base.data.time) - start,
                "post_success_diagnosis": controller.locked_diagnosis or controller.last_diagnosis,
                "post_success_diagnosis_source": controller.locked_diagnosis_source,
                "post_success_button_confirmed": bool(sig["switch_dynamics_shift_evidence"]),
            })
            rows.append({"observation_frame": frame + 1,
                         "seconds_after_success": float(base.data.time) - start,
                         "post_success_observation": True,
                         "diagnosis": fields["post_success_diagnosis"],
                         "diagnosis_source": fields["post_success_diagnosis_source"], **sig})
            if base.render_mode == "human":
                base.render()
            if sig["switch_dynamics_shift_evidence"]:
                break
    finally:
        (controller.locked_diagnosis, controller.locked_diagnosis_conf,
         controller.locked_diagnosis_source, controller._override_candidate,
         controller._override_count) = saved
    return fields, rows



def observe_push_after_success(env, controller, steps: int):
    """Opt-in passive friction observation, separate from task/online metrics.

    Hold final applied servo commands and advance only existing physics. No Gym
    step, controller decision, adaptation, model prediction or reward is added.
    Continued sliding is required; lack of excitation remains inconclusive.
    """
    sensor = controller.switch_observer
    initial = dict(controller.last_signature or {})
    confirmed = bool(PUSH_FRICTION_OBSERVER_ENABLED and sensor.friction.enabled
                     and sensor.friction.confirmed)
    fields = {
        "post_success_observation_steps": 0,
        "post_success_observation_seconds": 0.0,
        "diagnosis_at_success": controller.locked_diagnosis or controller.last_diagnosis,
        "post_success_diagnosis": controller.locked_diagnosis or controller.last_diagnosis,
        "post_success_diagnosis_source": controller.locked_diagnosis_source,
        "post_success_friction_confirmed": confirmed,
        "post_success_friction_new_confirmation": False,
        "post_success_friction_confirmation_seconds": float("nan"),
        "post_success_observation_status": "not_started",
    }
    rows = []
    if steps <= 0 or env.task != "push":
        return fields, rows
    if not PUSH_FRICTION_OBSERVER_ENABLED or not sensor.friction.enabled:
        fields["post_success_observation_status"] = "observer_disabled"
        return fields, rows
    if confirmed:
        fields["post_success_observation_status"] = "already_confirmed_at_success"
        return fields, rows
    base = env.base
    saved = (controller.locked_diagnosis, controller.locked_diagnosis_conf,
             controller.locked_diagnosis_source, controller._override_candidate,
             controller._override_count)
    start = float(base.data.time)
    try:
        for frame in range(int(steps)):
            for _ in range(10):
                state = sensor.before_physics(base)
                mujoco.mj_step(base.model, base.data)
                sensor.after_physics(base, state)
                # Raw trace task counters remain unchanged. Mark diagnostic
                # rows explicitly so they cannot be mistaken for online data.
                if sensor.friction.trace_enabled and sensor.friction.trace_rows:
                    sensor.friction.trace_rows[-1].update(
                        post_success_observation=True, observation_frame=frame + 1)
            sig = sensor.finish_frame()
            sig["arm_dynamics_shift_evidence"] = bool(
                ARM_OBSERVER_ENABLED and sig.get("arm_observer_enabled", False)
                and sig.get("arm_shift_confirmed", False))
            sig["push_friction_shift_evidence"] = bool(
                PUSH_FRICTION_OBSERVER_ENABLED and sig.get("push_friction_observer_enabled", False)
                and sig.get("push_friction_shift_confirmed", False))
            # Existing mass evidence remains a pre-success measurement; do not
            # manufacture new mass/model observations during this continuation.
            sig["push_mass_shift_evidence"] = bool(initial.get("push_mass_shift_evidence", False))
            controller._resolve_push_sensor_diagnosis(sig)
            elapsed = float(base.data.time) - start
            newly_confirmed = bool(sig["push_friction_shift_evidence"])
            fields.update({
                "post_success_observation_steps": frame + 1,
                "post_success_observation_seconds": elapsed,
                "post_success_diagnosis": controller.locked_diagnosis or controller.last_diagnosis,
                "post_success_diagnosis_source": controller.locked_diagnosis_source,
                "post_success_friction_confirmed": newly_confirmed,
                "post_success_friction_new_confirmation": newly_confirmed,
                "post_success_friction_confirmation_seconds": elapsed if newly_confirmed else float("nan"),
                "post_success_observation_status": "confirmed_after_success" if newly_confirmed else "budget_exhausted_without_confirmation",
            })
            rows.append({"observation_frame": frame + 1,
                         "seconds_after_success": elapsed,
                         "post_success_observation": True,
                         "diagnosis": fields["post_success_diagnosis"],
                         "diagnosis_source": fields["post_success_diagnosis_source"], **sig})
            if base.render_mode == "human": base.render()
            if newly_confirmed: break
    finally:
        (controller.locked_diagnosis, controller.locked_diagnosis_conf,
         controller.locked_diagnosis_source, controller._override_candidate,
         controller._override_count) = saved
    return fields, rows


def rollout(
    task: str,
    controller_name: str,
    shift_type: str,
    seed: int,
    recovery: bool,
    shift_step: int,
    disturbance: float = 0.0,
    render_mode: str | None = None,
    collect_frames: bool = False,
    shift_severity: str = DEFAULT_SHIFT_SEVERITY,
):
    models = HeterogeneousDynamicsModels(task)
    env = make_shift_env(
        task,
        shift_type=shift_type,
        shift_step=shift_step,
        recovery=recovery,
        disturbance=disturbance,
        render_mode=render_mode,
        shift_severity=shift_severity,
    )

    v4_controller = v4.EventArbitrator(task, recovery)
    v5_controller = V5Controller(task, recovery, models)
    experts = v5_controller.experts

    env.reset(seed=seed)
    task_start_time = float(env.base.data.time)
    trajectory_hasher = hashlib.sha256()
    v4_controller.reset(env)
    v5_controller.reset(env)

    done = False
    info = {}
    ret = 0.0
    frames = []
    selections = {"pid": 0, "error": 0, "phase": 0}
    mode_counts = {}
    monitor_counts = {
        DynamicsMonitor.NORMAL: 0,
        DynamicsMonitor.UNCERTAIN: 0,
        DynamicsMonitor.SHIFT: 0,
    }
    diagnosis_counts = {}
    detection_step = None
    detector_rows = []
    inference_times = []
    post_success_fields = {}
    post_success_rows = []

    drops_at_detection = None
    recoveries_at_detection = None
    post_shift_steps = 0
    adaptation_active_steps = 0
    recovery_needed_after_shift = False
    recovered_after_shift_step = None
    first_grasp_step = None
    first_lift_step = None
    ever_grasped = False

    if collect_frames:
        f = env.render()
        if f is not None:
            frames.append(f)

    try:
        while not done:
            before = raw_obs(env)
            t0 = time.perf_counter()

            if controller_name == "pid":
                selected = "pid"
                mode = "pid"
            elif controller_name == "error":
                selected = "error"
                mode = "error"
            elif controller_name == "v4":
                c = v4_controller.decide(env, info)
                selected = c.selected
                mode = "v4"
            elif controller_name == "v5":
                selected, mode, _ = v5_controller.select_before_step(env)
            else:
                raise ValueError(controller_name)

            out = v3b.execute_expert_step(env, selected, experts)
            _features, reward, term, trunc, info = out
            after = raw_obs(env)
            # Physical-state and applied-servo digest verifies matched paths
            # across detector configurations without hashing detector outputs.
            for measured in (before, after, env.base.data.ctrl):
                trajectory_hasher.update(np.asarray(measured, dtype="<f8").tobytes())

            if controller_name == "v5":
                state, sig = v5_controller.observe_transition(
                    env,
                    before,
                    action_for_dynamics(env),
                    after,
                    info,
                )
                if sig is not None and (task in ("push", "switch") or int(info.get("episode_steps", 0)) % MONITOR_EVERY_N_STEPS == 0):
                    detector_rows.append({"step": int(info.get("episode_steps", 0)), **sig,
                                          **({k: info.get(k) for k in (
                                              "button_press_m", "button_contact",
                                              "switch_reference_version", "switch_alignment_only",
                                              "switch_xy_error_m", "switch_target_z_m")}
                                             if task == "switch" else {}),
                                          "task": task, "seed": int(seed),
                                          "shift_scenario": shift_type, "shift_severity": shift_severity,
                                          "shift_applied": bool(env.shift_applied),
                                          "shift_applied_at": env.shift_applied_at,
                                          "controller_selected": selected,
                                          "adaptation_mode": mode,
                                          "is_success": bool(info.get("is_success", False))})
                monitor_counts[state] += 1
                diagnosis_counts[v5_controller.last_diagnosis] = (
                    diagnosis_counts.get(v5_controller.last_diagnosis, 0) + 1
                )
                if detection_step is None and state == DynamicsMonitor.SHIFT:
                    detection_step = int(info.get("episode_steps", 0))
                    drops_at_detection = int(info.get("drops", 0))
                    recoveries_at_detection = int(info.get("recoveries", 0))

                if detection_step is not None:
                    post_shift_steps += 1
                    adaptation_active_steps += int(
                        bool(info.get("shift_adaptation_active", False))
                    )

                    current_drops = int(info.get("drops", 0))
                    current_recoveries = int(info.get("recoveries", 0))
                    if (
                        drops_at_detection is not None
                        and current_drops > drops_at_detection
                    ) or (
                        recoveries_at_detection is not None
                        and current_recoveries > recoveries_at_detection
                    ):
                        recovery_needed_after_shift = True

                    if (
                        recovery_needed_after_shift
                        and recovered_after_shift_step is None
                        and task == "pick_and_place"
                    ):
                        grasping = False
                        try:
                            grasping = bool(env._is_grasping(info))
                        except Exception:
                            grasping = bool(info.get("is_grasping", False))
                        if grasping and env.current_phase in (
                            "LIFT", "TRANSPORT", "RELEASE", "DONE"
                        ):
                            recovered_after_shift_step = int(
                                info.get("episode_steps", 0)
                            )

            if task == "pick_and_place":
                ever_grasped = ever_grasped or bool(info.get("ever_grasped", False))
                if first_grasp_step is None and info.get("first_grasp_step") is not None:
                    first_grasp_step = int(info.get("first_grasp_step"))
                if first_lift_step is None and info.get("first_lift_step") is not None:
                    first_lift_step = int(info.get("first_lift_step"))

            inference_times.append((time.perf_counter() - t0) * 1000.0)

            selections[selected] += 1
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
            ret += float(reward)
            done = bool(term or trunc)

            if collect_frames:
                f = env.render()
                if f is not None:
                    frames.append(f)

            if render_mode == "human":
                if (
                    controller_name == "v5"
                    and int(info.get("episode_steps", 0)) % 10 == 0
                ):
                    evidence = v5_controller.last_signature or {}
                    print(
                        f"DETECT_EVIDENCE phase={evidence.get('monitor_phase', '-')} "
                        f"scope={evidence.get('threshold_scope', '-')} "
                        f"source={evidence.get('detection_source', 'none')} "
                        f"settling={int(bool(evidence.get('model_settling', False)))} "
                        f"mass_est={float(evidence.get('payload_mass_estimate_kg', float('nan'))):.3f}kg "
                        f"loadR={float(evidence.get('payload_error_ratio', float('nan'))):.3f} "
                        f"load_count={int(evidence.get('payload_confirm_count', 0))}/{DETECTION_CONFIRM_CHECKS} "
                        f"sensor={evidence.get('payload_sensor_status', 'disabled')} "
                        f"S={float(evidence.get('sindy_residual_ratio', float('nan'))):.3f} "
                        f"N={float(evidence.get('node_residual_ratio', float('nan'))):.3f} "
                        f"D={float(evidence.get('disagreement_ratio', float('nan'))):.3f} "
                        f"VS={float(evidence.get('sindy_velocity_ratio', float('nan'))):.3f} "
                        f"VN={float(evidence.get('node_velocity_ratio', float('nan'))):.3f} "
                        f"VD={float(evidence.get('velocity_disagreement_ratio', float('nan'))):.3f} "
                        f"vboth={int(bool(evidence.get('velocity_both_models_bad', False)))} "
                        f"vscope={evidence.get('velocity_threshold_scope', '-')} "
                        f"push_mass={float(evidence.get('push_mass_estimate_kg', float('nan'))):.3f}kg "
                        f"push_mass_count={int(evidence.get('push_mass_confirm_count', 0))}/3 "
                        f"floor_ratio={float(evidence.get('push_floor_force_ratio', float('nan'))):.3f} "
                        f"friction_count={int(evidence.get('push_friction_confirm_count', 0))}/3 "
                        f"friction_sensor={evidence.get('push_friction_sensor_status', 'disabled')} "
                        f"objS={float(evidence.get('push_sindy_object_ratio', 0.0)):.3f} "
                        f"objN={float(evidence.get('push_node_object_ratio', 0.0)):.3f} "
                        f"obj_count={int(evidence.get('push_object_confirm_count', 0))}/3 "
                        f"push_contact={int(bool(evidence.get('push_contact_valid', False)))} "
                        f"buttonR={float(evidence.get('switch_force_ratio', 0.0)):.3f} "
                        f"button_count={int(evidence.get('switch_shift_confirm_count', 0))}/5 "
                        f"button_sensor={evidence.get('switch_sensor_status', 'disabled')} "
                        f"armR={float(evidence.get('arm_torque_error_ratio', 0.0)):.3f} "
                        f"arm_count={int(evidence.get('arm_shift_confirm_count', 0))}/3 "
                        f"both={int(bool(evidence.get('both_models_bad', False)))} "
                        f"single={int(bool(evidence.get('strong_single_model_shift', False)))} "
                        f"count={int(evidence.get('shift_confirm_count', 0))}/{DETECTION_CONFIRM_CHECKS}"
                    )
                    print(
                        f"step={int(info.get('episode_steps', 0)):3d} "
                        f"phase={info.get('phase')} ctrl={selected:<5} "
                        f"monitor={v5_controller.last_state:<17} "
                        f"diag={v5_controller.last_diagnosis:<12} "
                        f"conf={v5_controller.last_diagnosis_conf:.2f} "
                        f"locked={v5_controller.locked_diagnosis or '-':<9} "
                        f"adapt={v5_controller.last_adaptation_mode:<28} "
                        f"grace={int(info.get('recovery_grace_remaining', 0))} "
                        f"grasped={int(bool(info.get('ever_grasped', False)))} "
                        f"gconf={int(info.get('grasp_confirm_count', 0))}/{GRASP_CONFIRM_STEPS} "
                        f"failed_grasps={int(info.get('failed_grasp_attempts', 0))} "
                        f"xy={float(info.get('tip_cube_xy_m', float('nan'))):.3f} "
                        f"z={float(info.get('tip_cube_z_m', float('nan'))):.3f} "
                        f"gref={float(info.get('reference_grip', float('nan'))):.2f} "
                        f"gexec={float(info.get('executed_grip', float('nan'))):.2f} "
                        f"gctrl={float(info.get('gripper_ctrl_value', float('nan'))):.1f} "
                        f"contact={int(bool(info.get('grasp_contact_like', False)))} "
                        f"L={int(bool(info.get('grasp_left_contact', False)))} "
                        f"R={int(bool(info.get('grasp_right_contact', False)))} "
                        f"bilat={int(bool(info.get('grasp_supervisor_bilateral', False)))} "
                        f"state={info.get('grasp_supervisor_state', '-'):<14} "
                        f"GS_APPLY={int(info.get('grasp_supervisor_apply_count', 0))} "
                        f"retry={int(info.get('grasp_supervisor_retry_count', 0))} "
                        f"cube=({float(info.get('cube_x', float('nan'))):.3f},"
                        f"{float(info.get('cube_y', float('nan'))):.3f},"
                        f"{float(info.get('cube_z', float('nan'))):.3f}) "
                        f"pinch=({float(info.get('pinch_x', float('nan'))):.3f},"
                        f"{float(info.get('pinch_y', float('nan'))):.3f},"
                        f"{float(info.get('pinch_z', float('nan'))):.3f}) "
                        f"Lpad=({float(info.get('left_pad_x', float('nan'))):.3f},"
                        f"{float(info.get('left_pad_y', float('nan'))):.3f},"
                        f"{float(info.get('left_pad_z', float('nan'))):.3f}) "
                        f"Rpad=({float(info.get('right_pad_x', float('nan'))):.3f},"
                        f"{float(info.get('right_pad_y', float('nan'))):.3f},"
                        f"{float(info.get('right_pad_z', float('nan'))):.3f}) "
                        f"mid=({float(info.get('pad_mid_x', float('nan'))):.3f},"
                        f"{float(info.get('pad_mid_y', float('nan'))):.3f},"
                        f"{float(info.get('pad_mid_z', float('nan'))):.3f}) "
                        f"perr={float(info.get('grasp_supervisor_pad_cube_err_m', float('nan'))):.4f} "
                        f"switches={v5_controller.controller_switches_after_shift}"
                    )
                time.sleep(0.02)

        task_simulation_seconds = float(env.base.data.time) - task_start_time
        if (task in ("switch", "push") and controller_name == "v5"
            and bool(info.get("is_success", False)) and POST_SUCCESS_OBSERVE_STEPS > 0):
            observe_after_success = (observe_switch_after_success if task == "switch"
                                     else observe_push_after_success)
            post_success_fields, post_success_rows = observe_after_success(
                env, v5_controller, POST_SUCCESS_OBSERVE_STEPS)
            if render_mode == "human":
                print("POST-SUCCESS OBSERVATION:", post_success_fields)

    finally:
        env.close()

    post_success_trace_path = ""
    if post_success_rows:
        traces = result_dir(task) / "post_success_traces"
        traces.mkdir(parents=True, exist_ok=True)
        tail_path = traces / f"{controller_name}_{shift_type}_{shift_severity}_seed{seed}_post_success.csv"
        pd.DataFrame(post_success_rows).to_csv(tail_path, index=False)
        post_success_trace_path = str(tail_path)
        if render_mode == "human":
            print(f"POST-SUCCESS TRACE: {tail_path}")
    detector_trace_path = ""
    if detector_rows:
        traces = result_dir(task) / "detector_traces"
        traces.mkdir(parents=True, exist_ok=True)
        sensor_suffix = "payload_force_settling_v1" if payload_observer_enabled(task) else "models_only_settling_v1"
        trace = traces / f"{controller_name}_{shift_type}_{shift_severity}_seed{seed}_{sensor_suffix}.csv"
        pd.DataFrame(detector_rows).to_csv(trace, index=False)
        detector_trace_path = str(trace)
        if render_mode == "human":
            print(f"DETECTOR TRACE: {trace}")
    friction_substep_trace_path = ""
    if task == "push" and TRACE_PUSH_FRICTION:
        sensor_rows = v5_controller.switch_observer.friction.trace_rows
        if sensor_rows:
            traces = result_dir(task) / "friction_substep_traces"
            traces.mkdir(parents=True, exist_ok=True)
            trace = traces / f"{controller_name}_{shift_type}_{shift_severity}_seed{seed}_friction_substeps.csv"
            # Labels are export metadata only; the sensor never receives them.
            exported = [{**record, "task":task, "seed":seed, "shift_scenario":shift_type}
                        for record in sensor_rows]
            pd.DataFrame(exported).to_csv(trace,index=False)
            friction_substep_trace_path = str(trace)
            if render_mode == "human": print(f"FRICTION SUBSTEP TRACE: {trace}")
    n = max(1, sum(selections.values()))
    actual_shift_step = int(env.shift_applied_at) if env.shift_applied else None

    if actual_shift_step is None:
        detection_delay = np.nan
        false_alarm = int(detection_step is not None)
    else:
        false_alarm = int(
            detection_step is not None and detection_step < actual_shift_step
        )
        detection_delay = (
            float(detection_step - actual_shift_step)
            if detection_step is not None and detection_step >= actual_shift_step
            else np.nan
        )

    if v5_controller.locked_diagnosis is not None:
        dominant_diag = v5_controller.locked_diagnosis
        diagnosis_confidence = float(v5_controller.locked_diagnosis_conf)
    else:
        dominant_diag = "none"
        diagnosis_confidence = 0.0
        if diagnosis_counts:
            non_normal = {
                k: v for k, v in diagnosis_counts.items()
                if k not in ("normal", "model_uncertainty", "unknown")
            }
            if non_normal:
                dominant_diag = max(non_normal, key=non_normal.get)
                diagnosis_confidence = float(v5_controller.last_diagnosis_conf)

    final_drops = int(info.get("drops", 0))
    post_shift_drop_count = (
        max(0, final_drops - int(drops_at_detection))
        if drops_at_detection is not None
        else 0
    )
    time_to_recover_after_shift = (
        float(recovered_after_shift_step - detection_step)
        if recovered_after_shift_step is not None and detection_step is not None
        else np.nan
    )
    adaptation_active_fraction = (
        adaptation_active_steps / max(1, post_shift_steps)
        if detection_step is not None
        else 0.0
    )

    return {
        **post_success_fields,
        "post_success_trace_path": post_success_trace_path,
        "friction_substep_trace_path": friction_substep_trace_path,
        "task": task,
        "controller": controller_name,
        "v5_adaptation_enabled": bool(controller_name == "v5" and v5_controller.adaptation_enabled),
        "task_simulation_seconds": task_simulation_seconds,
        "prediction_residual_baseline_enabled": bool(v5_controller.monitor.prediction_residual_baseline is not None),
        "fixed_nominal_control": bool(v5_controller.fixed_control),
        "trajectory_sha256": trajectory_hasher.hexdigest(),
        "shift_type": shift_type,
        "shift_severity": shift_severity,
        "seed": int(seed),
        "shift_step": actual_shift_step,
        "scheduled_shift_step": int(shift_step),
        "shift_applied": bool(env.shift_applied),
        "push_mass_detector_confirmed": bool(v5_controller.monitor.push_mass_detected_at is not None),
        "push_mass_detection_step": v5_controller.monitor.push_mass_detected_at,
        "push_friction_detector_confirmed": bool(v5_controller.monitor.push_friction_detected_at is not None),
        "push_friction_detection_step": v5_controller.monitor.push_friction_detected_at,
        "observed_fault_components": (v5_controller.last_signature or {}).get("observed_fault_components", ""),
        "push_friction_observer_enabled": bool(task == "push" and PUSH_FRICTION_OBSERVER_ENABLED),
        "push_mass_observer_enabled": bool(task == "push" and PUSH_MASS_OBSERVER_ENABLED),
        "push_object_detector_confirmed": bool(v5_controller.monitor.push_object_detected_at is not None),
        "push_object_detection_step": v5_controller.monitor.push_object_detected_at,
        "success": int(info.get("is_success", False)),
        "return": float(ret),
        "steps": int(info.get("episode_steps", n)),
        "final_error_m": float(info.get("final_error_m", np.nan)),
        "drops": final_drops,
        "recoveries": int(info.get("recoveries", 0)),
        "pid_fraction": selections["pid"] / n,
        "error_fraction": selections["error"] / n,
        "phase_fraction": selections["phase"] / n,
        "rl_intervention_rate": (selections["error"] + selections["phase"]) / n,
        "detected_shift": int(detection_step is not None),
        "payload_observer_enabled": payload_observer_enabled(task),
        "payload_detector_confirmed": int(v5_controller.monitor.payload_detected_at is not None),
        "payload_detection_step": v5_controller.monitor.payload_detected_at,
        "pick_friction_observer_enabled": bool(task == "pick_and_place" and v5_controller.pick_friction_observer.enabled),
        "pick_friction_detector_confirmed": bool(v5_controller.monitor.pick_friction_detected_at is not None),
        "pick_friction_detection_step": v5_controller.monitor.pick_friction_detected_at,
        "switch_observer_enabled": bool(task == "switch" and SWITCH_OBSERVER_ENABLED),
        "switch_detector_confirmed": int(v5_controller.monitor.switch_detected_at is not None),
        "switch_detection_step": v5_controller.monitor.switch_detected_at,
        "arm_observer_enabled": bool(task in ("switch", "push", "pick_and_place") and ARM_OBSERVER_ENABLED),
        "arm_detector_confirmed": int(v5_controller.monitor.arm_detected_at is not None),
        "arm_detection_step": v5_controller.monitor.arm_detected_at,
        "model_detector_confirmed": int(v5_controller.monitor.model_detected_at is not None),
        "model_detection_step": v5_controller.monitor.model_detected_at,
        "generic_model_detector": globals().get("GENERIC_MODEL_DETECTOR", "union"),
        "model_detection_source": (getattr(v5_controller.monitor, "model_detection_source", "unknown")
                                   if v5_controller.monitor.model_detected_at is not None else "none"),
        "detector_trace_path": detector_trace_path,
        "detection_step": detection_step,
        "detection_delay_steps": detection_delay,
        "false_alarm": false_alarm,
        "dominant_diagnosis": dominant_diag,
        "diagnosis_confidence": diagnosis_confidence,
        "diagnosis_source": ("none" if dominant_diag == "none" else
                             v5_controller.locked_diagnosis_source if v5_controller.locked_diagnosis is not None
                             else "trained_classifier"),
        "diagnosis_correct": int(dominant_diag == shift_type)
        if shift_type != "normal"
        else int(dominant_diag == "none"),
        "recovery_grace_activations": int(env.recovery_grace_activations),
        "controller_switches_after_shift": int(
            v5_controller.controller_switches_after_shift
        ),
        "post_shift_drop_count": int(post_shift_drop_count),
        "time_to_recover_after_shift": time_to_recover_after_shift,
        "shift_adaptation_active_fraction": float(adaptation_active_fraction),
        "ever_grasped": int(ever_grasped),
        "first_grasp_step": first_grasp_step,
        "first_lift_step": first_lift_step,
        "grasp_confirmed": int(bool(info.get("grasp_confirmed", False))),
        "failed_grasp_attempts": int(info.get("failed_grasp_attempts", 0)),
        "grasp_microcenter_count": int(info.get("grasp_microcenter_count", 0)),
        "grasp_vertical_align_count": int(info.get("grasp_vertical_align_count", 0)),
        "grasp_alignment_ready_count": int(info.get("grasp_alignment_ready_count", 0)),
        "tip_cube_xy_m": float(info.get("tip_cube_xy_m", float("nan"))),
        "tip_cube_z_m": float(info.get("tip_cube_z_m", float("nan"))),
        "reference_grip": float(info.get("reference_grip", float("nan"))),
        "executed_grip": float(info.get("executed_grip", float("nan"))),
        "grip_hold_active": bool(info.get("grip_hold_active", False)),
        "explicit_grip_hold": bool(info.get("explicit_grip_hold", False)),
        "grip_hold_value": float(info.get("grip_hold_value", float("nan"))),
        "latched_grip_close": float(info.get("latched_grip_close", float("nan"))),
        "grip_hold_activations": int(info.get("grip_hold_activations", 0)),
        "grasp_contact_like": bool(info.get("grasp_contact_like", False)),
        "live_retarget_count": int(info.get("live_retarget_count", 0)),
        "monitor_normal_fraction": monitor_counts[DynamicsMonitor.NORMAL] / n,
        "monitor_uncertain_fraction": monitor_counts[DynamicsMonitor.UNCERTAIN] / n,
        "monitor_shift_fraction": monitor_counts[DynamicsMonitor.SHIFT] / n,
        "mean_inference_ms": float(np.mean(inference_times))
        if inference_times
        else np.nan,
        "mode_counts": json.dumps(mode_counts, sort_keys=True),
        "_frames": frames,
    }


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def summarize_benchmark(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (controller, shift_type), g in raw.groupby(["controller", "shift_type"]):
        detected = g["detected_shift"].astype(float)
        delays = g["detection_delay_steps"].dropna()
        rows.append(
            {
                "controller": controller,
                "shift_type": shift_type,
                "episodes": len(g),
                "success_rate": float(g["success"].mean()),
                "mean_final_error_m": float(g["final_error_m"].mean()),
                "mean_steps": float(g["steps"].mean()),
                "mean_drops": float(g["drops"].mean()),
                "rl_intervention_rate": float(g["rl_intervention_rate"].mean()),
                "detection_rate": float(detected.mean()),
                "mean_detection_delay_steps": float(delays.mean()) if len(delays) else np.nan,
                "false_alarm_rate": float(g["false_alarm"].mean()),
                "diagnosis_accuracy": float(g["diagnosis_correct"].mean()),
                "mean_diagnosis_confidence": float(g["diagnosis_confidence"].mean()),
                "mean_recovery_grace_activations": float(g["recovery_grace_activations"].mean()),
                "mean_controller_switches_after_shift": float(g["controller_switches_after_shift"].mean()),
                "mean_post_shift_drop_count": float(g["post_shift_drop_count"].mean()),
                "mean_time_to_recover_after_shift": float(g["time_to_recover_after_shift"].dropna().mean()) if g["time_to_recover_after_shift"].notna().any() else np.nan,
                "shift_adaptation_active_fraction": float(g["shift_adaptation_active_fraction"].mean()),
                "grasp_acquisition_rate": float(g["ever_grasped"].mean()) if "ever_grasped" in g else np.nan,
                "mean_first_grasp_step": float(g["first_grasp_step"].dropna().mean()) if "first_grasp_step" in g and g["first_grasp_step"].notna().any() else np.nan,
                "mean_first_lift_step": float(g["first_lift_step"].dropna().mean()) if "first_lift_step" in g and g["first_lift_step"].notna().any() else np.nan,
                "mean_inference_ms": float(g["mean_inference_ms"].mean()),
            }
        )
    return pd.DataFrame(rows)


def benchmark(
    task: str,
    episodes: int,
    recovery: bool,
    shift_severity: str = DEFAULT_SHIFT_SEVERITY,
):
    rows = []
    controllers = ("pid", "error", "v4", "v5")

    for s_idx, shift_type in enumerate(SHIFT_TYPES):
        print(f"\n=== shift={shift_type} ===")
        for ep in range(int(episodes)):
            # Change shift timing across episodes so the detector cannot exploit
            # one fixed time index.
            shift_step = scenario_shift_step(task, 130 + ((ep * 23 + s_idx * 11) % 120))
            seed = SEED + 1_200_000 + s_idx * 20_000 + ep

            for controller in controllers:
                row = rollout(
                    task=task,
                    controller_name=controller,
                    shift_type=shift_type,
                    seed=seed,
                    recovery=recovery,
                    shift_step=shift_step,
                    disturbance=0.0,
                    shift_severity=shift_severity,
                )
                row.pop("_frames", None)
                rows.append(row)

            if (ep + 1) % 10 == 0 or ep + 1 == episodes:
                print(f"episodes {ep + 1}/{episodes}")

    raw = pd.DataFrame(rows)
    summary = summarize_benchmark(raw)

    # Cross-shift aggregate. Normal physics is reported separately from shifts.
    shifted = summary[summary["shift_type"] != "normal"].copy()
    aggregate_rows = []
    for controller, g in shifted.groupby("controller"):
        aggregate_rows.append(
            {
                "controller": controller,
                "shifted_success": float(g["success_rate"].mean()),
                "shifted_final_error_m": float(g["mean_final_error_m"].mean()),
                "shifted_drops": float(g["mean_drops"].mean()),
                "rl_intervention_rate": float(g["rl_intervention_rate"].mean()),
                "detection_rate": float(g["detection_rate"].mean()),
                "mean_detection_delay_steps": float(g["mean_detection_delay_steps"].mean()),
                "false_alarm_rate": float(g["false_alarm_rate"].mean()),
                "diagnosis_accuracy": float(g["diagnosis_accuracy"].mean()),
                "mean_diagnosis_confidence": float(g["mean_diagnosis_confidence"].mean()),
                "mean_recovery_grace_activations": float(g["mean_recovery_grace_activations"].mean()),
                "mean_controller_switches_after_shift": float(g["mean_controller_switches_after_shift"].mean()),
                "mean_post_shift_drop_count": float(g["mean_post_shift_drop_count"].mean()),
                "mean_time_to_recover_after_shift": float(g["mean_time_to_recover_after_shift"].dropna().mean()) if g["mean_time_to_recover_after_shift"].notna().any() else np.nan,
                "shift_adaptation_active_fraction": float(g["shift_adaptation_active_fraction"].mean()),
                "mean_inference_ms": float(g["mean_inference_ms"].mean()),
            }
        )
    aggregate = pd.DataFrame(aggregate_rows).sort_values(
        "shifted_success", ascending=False
    )

    out = result_dir(task) / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "episodes.csv"
    summary_path = out / "summary_by_shift.csv"
    aggregate_path = out / "aggregate_shifted.csv"
    raw.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    aggregate.to_csv(aggregate_path, index=False)

    print("\nV5 BENCHMARK BY SHIFT")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nV5 AGGREGATE OVER PHYSICAL SHIFTS")
    print(aggregate.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nraw:       {raw_path}")
    print(f"summary:   {summary_path}")
    print(f"aggregate: {aggregate_path}")


# ---------------------------------------------------------------------------
# Viewer/video
# ---------------------------------------------------------------------------
def viewer(
    task: str,
    shift: str,
    episodes: int,
    recovery: bool,
    shift_severity: str = DEFAULT_SHIFT_SEVERITY,
):
    viewer_rows = []
    summary_dir = result_dir(task) / "viewer_results"
    summary_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    summary_path = summary_dir / f"v5_{shift}_{shift_severity}_{stamp}.csv"
    indices = [VIEWER_EPISODE_INDEX] if VIEWER_EPISODE_INDEX is not None else range(int(episodes))
    for ep in indices:
        row = rollout(
            task=task,
            controller_name="v5",
            shift_type=shift,
            seed=SEED + 1_400_000 + ep,
            recovery=recovery,
            shift_step=scenario_shift_step(task, 180),
            disturbance=0.0,
            render_mode="human",
            shift_severity=shift_severity,
        )
        # This uses the completed rollout result, including success that occurs
        # between monitor samples. It does not fabricate a detector measurement.
        viewer_rows.append({"episode": ep, **row})
        temporary_path = summary_path.with_suffix(".tmp")
        pd.DataFrame(viewer_rows).to_csv(temporary_path, index=False)
        temporary_path.replace(summary_path)
        print(f"EPISODE RESULTS: {summary_path}")
        print(
            f"episode {ep}: "
            f"success={bool(row['success'])} "
            f"detected={bool(row['detected_shift'])} "
            f"model_detected={bool(row['model_detector_confirmed'])} "
            f"payload_detected={bool(row['payload_detector_confirmed'])} "
            f"switch_detected={bool(row['switch_detector_confirmed'])} "
            f"arm_detected={bool(row['arm_detector_confirmed'])} "
            f"push_mass_detected={bool(row['push_mass_detector_confirmed'])} "
            f"push_friction_detected={bool(row['push_friction_detector_confirmed'])} "
            f"post_success_friction_confirmed={bool(row.get('post_success_friction_confirmed', False))} "
            f"detection_delay={row['detection_delay_steps']} "
            f"diagnosis={row['dominant_diagnosis']} "
            f"diagnosis_source={row['diagnosis_source']} "
            f"diagnosis_confidence={row['diagnosis_confidence']:.2f} "
            f"drops={row['drops']} "
            f"recoveries={row['recoveries']} "
            f"controller_switches_after_shift={row['controller_switches_after_shift']} "
            f"recovery_grace_activations={row['recovery_grace_activations']} "
            f"precontact_stall_interventions={row.get('precontact_stall_interventions', 0)} "
            f"relaxed_phase_advances={row.get('relaxed_phase_advances', 0)} "
            f"grasp_confirmed={row.get('grasp_confirmed', 0)} "
            f"failed_grasp_attempts={row.get('failed_grasp_attempts', 0)} "
            f"grasp_microcenter_count={row.get('grasp_microcenter_count', 0)} "
            f"grasp_vertical_align_count={row.get('grasp_vertical_align_count', 0)} "
            f"grasp_alignment_ready_count={row.get('grasp_alignment_ready_count', 0)} "
            f"tip_cube_xy_m={row.get('tip_cube_xy_m', float('nan')):.4f} "
            f"reference_grip={row.get('reference_grip', float('nan')):.2f} "
            f"executed_grip={row.get('executed_grip', float('nan')):.2f} "
            f"grip_hold_value={row.get('grip_hold_value', float('nan')):.2f} "
            f"latched_grip_close={row.get('latched_grip_close', float('nan')):.2f} "
            f"grip_hold_activations={row.get('grip_hold_activations', 0)}"
        )


def video(
    task: str,
    shift: str,
    episodes: int,
    recovery: bool,
    shift_severity: str = DEFAULT_SHIFT_SEVERITY,
):
    out = result_dir(task) / "videos"
    out.mkdir(parents=True, exist_ok=True)
    fps = 15

    for ep in range(int(episodes)):
        row = rollout(
            task=task,
            controller_name="v5",
            shift_type=shift,
            seed=SEED + 1_500_000 + ep,
            recovery=recovery,
            shift_step=scenario_shift_step(task, 180),
            disturbance=0.0,
            render_mode="rgb_array",
            collect_frames=True,
            shift_severity=shift_severity,
        )
        frames = row.pop("_frames")
        if frames:
            frames = [frames[0]] * (2 * fps) + frames + [frames[-1]] * (3 * fps)
        p = out / f"{task}_v5_{shift}_ep{ep}.mp4"
        imageio.mimsave(p, frames, fps=fps, macro_block_size=1)
        print(
            f"saved {p} success={bool(row['success'])} "
            f"detected={bool(row['detected_shift'])} "
            f"model_detected={bool(row['model_detector_confirmed'])} "
            f"payload_detected={bool(row['payload_detector_confirmed'])} "
            f"switch_detected={bool(row['switch_detector_confirmed'])} "
            f"arm_detected={bool(row['arm_detector_confirmed'])} "
            f"push_mass_detected={bool(row['push_mass_detector_confirmed'])} "
            f"push_friction_detected={bool(row['push_friction_detector_confirmed'])} "
            f"diag={row['dominant_diagnosis']}"
        )


# ---------------------------------------------------------------------------
# Doctor
# ---------------------------------------------------------------------------
def doctor(task: str, recovery: bool):
    print("V5 dependency check")
    print("=" * 72)
    print(f"task: {task}")

    print(f"SINDy:      {sindy_model_path(task)}  exists={sindy_model_path(task).exists()}")
    print(f"Neural ODE: {node_model_path(task)}  exists={node_model_path(task).exists()}")
    print(f"V5 calibration: {calibration_path(task)}  exists={calibration_path(task).exists()}")
    print(f"Diagnoser:      {diagnoser_path(task)}  exists={diagnoser_path(task).exists()}")

    # Verify V3b/V4 dependencies too.
    v3b.doctor(task, recovery)

    if sindy_model_path(task).exists() and node_model_path(task).exists():
        models = HeterogeneousDynamicsModels(task)
        # Presence and tensor shapes alone do not establish usable runtime
        # dependencies. Exercise the same stale-calibration/model checks as
        # V5Controller before advertising doctor success.
        DynamicsMonitor(task, models)
        diagnoser = ShiftDiagnoser(task)
        if diagnoser.model is None:
            raise RuntimeError(f"Missing {task} diagnoser; collect diagnosis data and train it first.")
        print("runtime calibration/diagnoser compatibility: OK")
        env = make_shift_env(
            task,
            shift_type="normal",
            shift_step=MAX_STEPS + 1,
            recovery=recovery,
        )
        try:
            env.reset(seed=SEED)
            o = raw_obs(env)
            a = np.zeros(7, dtype=np.float32)
            ps, pn = models.predict(o, a)
            print(f"dynamics smoke test: SINDy={ps.shape}, NODE={pn.shape} -> OK")
        finally:
            env.close()
    else:
        print("\nBefore V5, generate missing dynamics models:")
        print("  python sindy_pickplace.py")
        print("  python neural_ode_pickplace.py")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    global PAYLOAD_OBSERVER_ENABLED, SHIFT_STEP_OVERRIDE, SWITCH_OBSERVER_ENABLED, ARM_OBSERVER_ENABLED, POST_SUCCESS_OBSERVE_STEPS, PUSH_MASS_OBSERVER_ENABLED
    global TRACE_PUSH_FRICTION, VIEWER_EPISODE_INDEX, V5_ADAPTATION_ENABLED, PREDICTION_RESIDUAL_BASELINE_ENABLED
    parser = argparse.ArgumentParser(
        description="V5 dynamics-shift-aware hybrid residual control"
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
            "calibrate",
            "collect-diagnosis",
            "train-diagnoser",
            "benchmark",
            "viewer",
            "video",
        ],
        default="doctor",
    )
    parser.add_argument("--prediction-residual-baseline", action="store_true",
                        help="Experimental nominal-only conditional prediction-error detector; prepare its model first.")
    parser.add_argument("--no-v5-adaptation", action="store_true",
                        help="Keep V5 detection/diagnosis active, retain nominal V4 control after detection.")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--episode-index", type=int, default=None,
                        help="Viewer only: rerun one original episode index (requires --episodes 1).")
    parser.add_argument("--trace-push-friction", action="store_true",
                        help="Push viewer only: export every existing physics substep with sensor/window rejection reasons.")
    parser.add_argument("--shift", choices=SHIFT_TYPES, default="combined")
    parser.add_argument(
        "--severity",
        choices=SHIFT_SEVERITIES,
        default=DEFAULT_SHIFT_SEVERITY,
        help="Physical-shift severity for benchmark/viewer/video.",
    )
    parser.add_argument("--shift-step", type=int, default=None,
                        help="Injection before this control step: default 20 for push/switch; existing schedule for pick-and-place. 0 injects before first action.")
    parser.add_argument("--no-recovery", action="store_true")
    parser.add_argument("--no-payload-observer", action="store_true",
                        help="Ablation: use only learned position/velocity evidence; disable virtual load sensors.")
    parser.add_argument("--no-switch-observer", action="store_true",
                        help="Ablation: disable extra virtual button tactile/acceleration sensors.")
    parser.add_argument("--no-arm-observer", action="store_true",
                        help="Ablation: disable additional actuator output torque sensor detection.")
    parser.add_argument("--post-success-observe-steps", type=int, default=0,
                        help="Opt-in switch/push V5 diagnostic frames after success, holding final setpoints; excluded from task metrics (0..100).")
    parser.add_argument("--no-push-friction-observer", action="store_true",
                        help="Disable the extra ideal push floor sliding-resistance sensor.")
    parser.add_argument("--no-push-mass-observer", action="store_true",
                        help="Ablation: disable extra ideal total-contact-force and cube acceleration sensors for push.")
    args = parser.parse_args()
    V5_ADAPTATION_ENABLED = not args.no_v5_adaptation
    PREDICTION_RESIDUAL_BASELINE_ENABLED = args.prediction_residual_baseline
    if args.prediction_residual_baseline and args.task not in ("push", "switch"):
        parser.error("Experimental residual baseline is available for push/switch only")
    if args.episode_index is not None and (args.episode_index < 0 or args.mode != "viewer" or args.episodes != 1):
        parser.error("--episode-index requires --mode viewer --episodes 1 and a nonnegative index")
    if args.trace_push_friction and (args.task != "push" or args.mode != "viewer"):
        parser.error("--trace-push-friction is available for push viewer only")
    TRACE_PUSH_FRICTION = args.trace_push_friction
    VIEWER_EPISODE_INDEX = args.episode_index
    if not 0 <= args.post_success_observe_steps <= 100:
        parser.error("--post-success-observe-steps must be between 0 and 100")
    if args.post_success_observe_steps and (args.task not in ("switch", "push") or args.mode not in ("viewer", "video")):
        parser.error("Post-success observation is available for switch/push viewer/video only")
    POST_SUCCESS_OBSERVE_STEPS = args.post_success_observe_steps

    if args.shift_step is not None and args.shift_step < 0:
        parser.error("--shift-step must be nonnegative")
    SHIFT_STEP_OVERRIDE = args.shift_step
    PUSH_MASS_OBSERVER_ENABLED = not args.no_push_mass_observer
    global PUSH_FRICTION_OBSERVER_ENABLED
    PUSH_FRICTION_OBSERVER_ENABLED = not args.no_push_friction_observer
    PAYLOAD_OBSERVER_ENABLED = not args.no_payload_observer
    SWITCH_OBSERVER_ENABLED = not args.no_switch_observer
    ARM_OBSERVER_ENABLED = not args.no_arm_observer
    print(f"V5 payload force observer: {'ENABLED (extra ideal simulated sensors)' if payload_observer_enabled(args.task) else 'DISABLED'}")
    if args.task == "switch":
        print("V5 button force observer:", "ENABLED (extra ideal simulated sensors)" if SWITCH_OBSERVER_ENABLED else "DISABLED")
        print("V5 arm torque observer:", "ENABLED (extra ideal simulated sensors)" if ARM_OBSERVER_ENABLED else "DISABLED")
    if args.task == "push":
        print("V5 push total-force mass observer:", "ENABLED (extra ideal simulated sensors)" if PUSH_MASS_OBSERVER_ENABLED else "DISABLED")
        print("V5 push floor sliding-resistance observer:", "ENABLED (extra ideal simulated sensors)" if PUSH_FRICTION_OBSERVER_ENABLED else "DISABLED")
        print("V5 push arm torque observer:", "ENABLED (extra ideal simulated sensors)" if ARM_OBSERVER_ENABLED else "DISABLED")
    recovery = not args.no_recovery

    if args.mode == "doctor":
        doctor(args.task, recovery)
    elif args.mode == "calibrate":
        calibrate(args.task, args.episodes, recovery)
    elif args.mode == "collect-diagnosis":
        collect_diagnosis(args.task, args.episodes, recovery)
    elif args.mode == "train-diagnoser":
        train_diagnoser(args.task)
    elif args.mode == "benchmark":
        benchmark(
            args.task, args.episodes, recovery,
            shift_severity=args.severity,
        )
    elif args.mode == "viewer":
        viewer(
            args.task, args.shift, args.episodes, recovery,
            shift_severity=args.severity,
        )
    elif args.mode == "video":
        video(
            args.task, args.shift, args.episodes, recovery,
            shift_severity=args.severity,
        )


if __name__ == "__main__":
    main()
