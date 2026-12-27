"""Aggregate completed independent runs into report-ready comparison plots."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=("pick_and_place", "push", "switch"), required=True)
    p.add_argument("--role", choices=("pure", "residual"), default="pure")
    args = p.parse_args()
    runs = ROOT / "runs" / args.role / args.task
    out = ROOT / "plots"
    out.mkdir(exist_ok=True)
    curve_frames, eval_frames = [], []
    for path in runs.glob("*/*/training_curve.csv"):
        frame = pd.read_csv(path); frame["algorithm"] = path.parts[-3]; frame["train_seed"] = path.parts[-2].replace("seed_", "")
        curve_frames.append(frame)
    for path in runs.glob("*/*/final_episodes.csv"):
        frame = pd.read_csv(path); eval_frames.append(frame)
    if curve_frames:
        curves = pd.concat(curve_frames, ignore_index=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for algo, group in curves.groupby("algorithm"):
            mean = group.groupby("environment_steps")["recent_mean_return"].mean()
            axes[0].plot(mean.index, mean.values, label=algo)
            success = group.groupby("environment_steps")["recent_success_rate"].mean()
            axes[1].plot(success.index, success.values, label=algo)
        axes[0].set(title="Training return", xlabel="Environment steps", ylabel="Recent mean episode return")
        axes[1].set(title="Training success", xlabel="Environment steps", ylabel="Recent episode success rate")
        for ax in axes: ax.legend(); ax.grid(alpha=.25)
        fig.tight_layout(); fig.savefig(out / f"{args.role}_{args.task}_learning_curves.png", dpi=180); plt.close(fig)
    if eval_frames:
        data = pd.concat(eval_frames, ignore_index=True)
        metrics = [("success", "Success rate", "Proportion"),
                   ("final_error_m", "Final task error", "m"),
                   ("failure_penalized_steps", "Failure-penalized steps", "Steps")]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, (column, title, ylabel) in zip(axes, metrics):
            groups = [group[column].dropna().to_numpy() for _, group in data.groupby("algorithm")]
            labels = [name for name, _ in data.groupby("algorithm")]
            ax.boxplot(groups, labels=labels); ax.set(title=title, ylabel=ylabel); ax.grid(axis="y", alpha=.25)
        fig.tight_layout(); fig.savefig(out / f"{args.role}_{args.task}_final_comparison.png", dpi=180); plt.close(fig)
    if not curve_frames and not eval_frames:
        raise SystemExit(f"No completed training/evaluation outputs under {runs}")
    print(f"Plots written under {out}")


if __name__ == "__main__":
    main()
