"""Train a Neural ODE one-step dynamics model for pick-and-place behavior.

The model learns continuous observation dynamics conditioned on action:

    d obs / dt = f_theta(obs, action)

and predicts obs[t + 1] with RK4 integration. This can be used as a learned
replacement model for the hand-tuned outer controller in analysis or planning.

Run:
    python neural_ode_pickplace.py
"""

from __future__ import annotations

import os
import argparse
import hashlib
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from task_envs import TASKS
from trajectory_data import collect_task_reference, load_arrays, save_dataset


# ============================================================
# CONFIG
# ============================================================
RESULTS_DIR = "./results/neural_ode_pickplace"
STANDARD_DIR = "./results/standard_model"
TASK_LIST = list(TASKS)
EPISODES = 20
MAX_STEPS = 600
SEED_OFFSET = 0
TRAIN_FRACTION = 0.8
BATCH_SIZE = 256
EPOCHS = 120
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
HIDDEN_DIMS = [256, 256, 128]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ACTION_MODE = "joint"
# ============================================================


TIP_SLICE = slice(14, 17)
CUBE_SLICE = slice(17, 20)


class NeuralODEDynamics(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: list[int]):
        super().__init__()
        dims = [obs_dim + act_dim] + hidden_dims + [obs_dim]
        layers = []
        for din, dout in zip(dims[:-2], dims[1:-1]):
            layers.extend([nn.Linear(din, dout), nn.SiLU()])
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def derivative(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, u], dim=-1))

    def forward(self, x: torch.Tensor, u: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
        k1 = self.derivative(x, u)
        k2 = self.derivative(x + 0.5 * dt * k1, u)
        k3 = self.derivative(x + 0.5 * dt * k2, u)
        k4 = self.derivative(x + dt * k3, u)
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def get_reference(task: str) -> pd.DataFrame:
    path = os.path.join(STANDARD_DIR, task, "reference_trajectory.csv")
    stamp = Path(path + ".scene_sha256")
    scene_hash = None
    if task in ("push", "switch"):
        base = Path(__file__).resolve().parent
        digest = hashlib.sha256(task.encode())
        for name in (task + ".xml", "task_envs.py", "trajectory_data.py"):
            digest.update((base / name).read_bytes())
        scene_hash = digest.hexdigest()
    if os.path.exists(path) and (scene_hash is None or (stamp.exists() and stamp.read_text().strip() == scene_hash)):
        return pd.read_csv(path)
    df = collect_task_reference(task, EPISODES, MAX_STEPS, SEED_OFFSET, action_mode=ACTION_MODE)
    save_dataset(df, path)
    if scene_hash is not None:
        stamp.write_text(scene_hash)
    return df


def split_by_episode(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    episodes = sorted(df["episode"].unique())
    n_train = max(1, int(len(episodes) * TRAIN_FRACTION))
    train_eps = set(episodes[:n_train])
    train_df = df[df["episode"].isin(train_eps)].reset_index(drop=True)
    test_df = df[~df["episode"].isin(train_eps)].reset_index(drop=True)
    if test_df.empty:
        test_df = train_df.copy()
    return train_df, test_df


def standardize(train: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True) + 1e-6
    return (value - mean) / std, mean, std


def make_loader(x, u, y, x_mean, x_std, u_mean, u_std):
    xn = (x - x_mean) / x_std
    un = (u - u_mean) / u_std
    yn = (y - x_mean) / x_std
    ds = TensorDataset(
        torch.tensor(xn, dtype=torch.float32),
        torch.tensor(un, dtype=torch.float32),
        torch.tensor(yn, dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)


@torch.no_grad()
def predict(model, x, u, x_mean, x_std, u_mean, u_std):
    model.eval()
    xn = torch.tensor((x - x_mean) / x_std, dtype=torch.float32, device=DEVICE)
    un = torch.tensor((u - u_mean) / u_std, dtype=torch.float32, device=DEVICE)
    pred_n = []
    for i in range(0, len(xn), 2048):
        pred_n.append(model(xn[i:i + 2048], un[i:i + 2048]).cpu().numpy())
    pred_n = np.vstack(pred_n)
    return pred_n * x_std + x_mean


def evaluate(model, df, label, x_mean, x_std, u_mean, u_std):
    x, u, y = load_arrays(df)
    t0 = time.perf_counter()
    pred = predict(model, x, u, x_mean, x_std, u_mean, u_std)
    inference_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(x))
    return {
        "split": label,
        "samples": len(x),
        "obs_rmse": rmse(y, pred),
        "obs_mae": mae(y, pred),
        "tip_rmse_m": rmse(y[:, TIP_SLICE], pred[:, TIP_SLICE]),
        "tip_mae_m": mae(y[:, TIP_SLICE], pred[:, TIP_SLICE]),
        "cube_rmse_m": rmse(y[:, CUBE_SLICE], pred[:, CUBE_SLICE]),
        "mean_inference_ms": inference_ms,
    }


def plot_prediction(model, df, x_mean, x_std, u_mean, u_std, out_dir):
    ep = df["episode"].iloc[0]
    ep_df = df[df["episode"] == ep].reset_index(drop=True)
    x, u, y = load_arrays(ep_df)
    pred = predict(model, x, u, x_mean, x_std, u_mean, u_std)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    steps = ep_df["step"].to_numpy()
    for i, name in enumerate(["x", "y", "z"]):
        axes[0].plot(steps, y[:, TIP_SLICE.start + i], label=f"ref tip {name}")
        axes[0].plot(steps, pred[:, TIP_SLICE.start + i], "--", label=f"NODE tip {name}")
    axes[0].set_ylabel("TCP position (m)")
    axes[0].set_title("Neural ODE one-step TCP prediction")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=3)

    err = np.linalg.norm(y[:, TIP_SLICE] - pred[:, TIP_SLICE], axis=1)
    axes[1].plot(steps, err, color="C3")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("TCP error (m)")
    axes[1].set_title("One-step prediction error")
    axes[1].grid(alpha=0.3)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "neural_ode_prediction.png")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def run_task(task: str) -> pd.DataFrame:
    torch.manual_seed(0)
    np.random.seed(0)
    task_dir = os.path.join(RESULTS_DIR, task)
    os.makedirs(task_dir, exist_ok=True)

    df = get_reference(task)
    train_df, test_df = split_by_episode(df)
    x_train, u_train, y_train = load_arrays(train_df)

    _, x_mean, x_std = standardize(x_train, x_train)
    _, u_mean, u_std = standardize(u_train, u_train)
    loader = make_loader(x_train, u_train, y_train, x_mean, x_std, u_mean, u_std)

    model = NeuralODEDynamics(x_train.shape[1], u_train.shape[1], HIDDEN_DIMS).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()

    t0 = time.perf_counter()
    losses = []
    for epoch in range(EPOCHS):
        model.train()
        epoch_losses = []
        for xb, ub, yb in loader:
            xb = xb.to(DEVICE)
            ub = ub.to(DEVICE)
            yb = yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            pred = model(xb, ub)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            epoch_losses.append(float(loss.detach().cpu()))
        losses.append(float(np.mean(epoch_losses)))
        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1:03d}/{EPOCHS}  loss={losses[-1]:.6f}")
    train_time_s = time.perf_counter() - t0

    metrics = [
        evaluate(model, train_df, "train", x_mean, x_std, u_mean, u_std),
        evaluate(model, test_df, "test", x_mean, x_std, u_mean, u_std),
    ]
    for row in metrics:
        row["train_time_s"] = train_time_s
    metrics_df = pd.DataFrame(metrics)
    metrics_df.insert(0, "task", task)
    metrics_csv = os.path.join(task_dir, "neural_ode_metrics.csv")
    model_path = os.path.join(task_dir, "neural_ode.pt")
    metrics_df.to_csv(metrics_csv, index=False)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "hidden_dims": HIDDEN_DIMS,
            "x_mean": x_mean,
            "x_std": x_std,
            "u_mean": u_mean,
            "u_std": u_std,
            "metrics": metrics,
        },
        model_path,
    )
    plot_path = plot_prediction(
        model, test_df, x_mean, x_std, u_mean, u_std, os.path.join(task_dir, "plots")
    )

    print(f"\nNeural ODE identification metrics: {task}")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nmodel:   {model_path}")
    print(f"metrics: {metrics_csv}")
    print(f"plot:    {plot_path}")
    return metrics_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_metrics = []
    for task in args.tasks:
        all_metrics.append(run_task(task))
    combined = pd.concat(all_metrics, ignore_index=True)
    combined_path = os.path.join(RESULTS_DIR, "neural_ode_metrics_all_tasks.csv")
    combined.to_csv(combined_path, index=False)
    print(f"\ncombined Neural ODE metrics: {combined_path}")


if __name__ == "__main__":
    main()
