"""Aggregate the frozen full study with training-seed-clustered intervals."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
ALGORITHMS = ("PPO", "SAC", "A2C", "DDPG", "TD3")
TASKS = ("push", "pick_and_place", "switch")
TRAIN_SEEDS = (11, 22, 33)
FINAL_SEEDS = np.arange(90_000, 90_100)
BOOTSTRAPS = 10_000
RNG_SEED = 2047


def load_task(task: str):
    frames = []
    for algo in ALGORITHMS:
        for train_seed in TRAIN_SEEDS:
            path = ROOT / "runs" / "full" / "residual" / task / algo / f"seed_{train_seed}" / "final_episodes.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Required final data missing: {path}")
            run = path.parent
            for required in (run / "selected_model.zip", run / "selected_vecnormalize.pkl",
                             run / "selection.json", run / "training_metadata.json",
                             run / "validation_selection.csv", run / "training_episodes.csv"):
                if not required.is_file():
                    raise FileNotFoundError(f"Run is incomplete; required artifact missing: {required}")
            meta = json.loads((run / "training_metadata.json").read_text(encoding="utf-8"))
            if meta.get("actual_environment_steps") != 300_000:
                raise ValueError(f"Wrong completed training budget in {run}: {meta.get('actual_environment_steps')}")
            validation = pd.read_csv(run / "validation_selection.csv")
            if len(validation) != 60 or set(validation.checkpoint_steps.astype(int)) != {100_000, 200_000, 300_000}:
                raise ValueError(f"Expected 60 complete validation episodes over three checkpoints: {run}")
            frame = pd.read_csv(path)
            if len(frame) != len(FINAL_SEEDS) or set(frame.eval_seed.astype(int)) != set(FINAL_SEEDS):
                raise ValueError(f"Wrong final episode set in {path}")
            if frame.eval_seed.duplicated().any() or set(frame.algorithm) != {algo} or set(frame.task) != {task} or set(frame.train_seed.astype(int)) != {train_seed} or set(frame.split) != {"final"}:
                raise ValueError(f"Misidentified or duplicated final rows in {path}")
            frames.append(frame)
    bp = ROOT / "runs" / "full" / "residual" / task / "IK_PID" / "final_episodes.csv"
    if not bp.is_file():
        raise FileNotFoundError(f"IK/PID final reference missing: {bp}")
    baseline = pd.read_csv(bp)
    if len(baseline) != len(FINAL_SEEDS) or set(baseline.eval_seed.astype(int)) != set(FINAL_SEEDS):
        raise ValueError(f"Wrong IK/PID seed set: {bp}")
    if baseline.eval_seed.duplicated().any() or set(baseline.algorithm) != {"IK_PID"} or set(baseline.task) != {task}:
        raise ValueError(f"Misidentified or duplicated IK/PID rows in {bp}")
    vp = ROOT / "runs" / "full" / "residual" / "V5_Hybrid" / task / "final_episodes.csv"
    if not vp.is_file():
        raise FileNotFoundError(f"V5 independent reference missing: {vp}")
    v5 = pd.read_csv(vp)
    if len(v5) != len(FINAL_SEEDS) or set(v5.eval_seed.astype(int)) != set(FINAL_SEEDS):
        raise ValueError(f"Wrong V5 reference seed set: {vp}")
    if v5.eval_seed.duplicated().any() or set(v5.algorithm) != {"V5_Hybrid"} or set(v5.task) != {task}:
        raise ValueError(f"Misidentified or duplicated V5 reference rows: {vp}")
    return pd.concat(frames, ignore_index=True), baseline, v5


def _blocks(data: pd.DataFrame, metric: str):
    result = {}
    for seed, group in data.groupby("train_seed"):
        result[int(seed)] = group.set_index("eval_seed").loc[FINAL_SEEDS, metric].to_numpy(dtype=float)
    return result


def hierarchical_ci(data: pd.DataFrame, metric: str, rng: np.random.Generator,
                    reps: int = BOOTSTRAPS, alpha: float = 0.05):
    blocks = _blocks(data, metric)
    seeds = np.array(sorted(blocks))
    point = float(np.mean([np.mean(blocks[s]) for s in seeds]))
    samples = np.empty(reps)
    for b in range(reps):
        selected_train = rng.choice(seeds, size=len(seeds), replace=True)
        eval_idx = rng.integers(0, len(FINAL_SEEDS), size=len(FINAL_SEEDS))
        samples[b] = np.mean([np.mean(blocks[s][eval_idx]) for s in selected_train])
    lo, hi = np.quantile(samples, [alpha/2, 1-alpha/2])
    return point, float(lo), float(hi), float(np.std([np.mean(blocks[s]) for s in seeds], ddof=1))


def paired_difference_ci(a: pd.DataFrame, b: pd.DataFrame, metric: str,
                         rng: np.random.Generator, alpha: float):
    a_blocks = _blocks(a, metric)
    b_blocks = _blocks(b, metric) if "train_seed" in b and b.train_seed.nunique() > 1 else None
    baseline = None if b_blocks else b.set_index("eval_seed").loc[FINAL_SEEDS, metric].to_numpy(dtype=float)
    a_seeds = np.array(sorted(a_blocks))
    b_seeds = np.array(sorted(b_blocks)) if b_blocks else None
    point_a = np.mean([np.mean(a_blocks[s]) for s in a_seeds])
    point_b = np.mean([np.mean(b_blocks[s]) for s in b_seeds]) if b_blocks else float(np.mean(baseline))
    point = float(point_a-point_b)
    vals = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        eval_idx = rng.integers(0, len(FINAL_SEEDS), size=len(FINAL_SEEDS))
        a_sel = rng.choice(a_seeds, size=len(a_seeds), replace=True)
        av = np.mean([np.mean(a_blocks[s][eval_idx]) for s in a_sel])
        if b_blocks:
            b_sel = rng.choice(b_seeds, size=len(b_seeds), replace=True)
            bv = np.mean([np.mean(b_blocks[s][eval_idx]) for s in b_sel])
        else:
            bv = float(np.mean(baseline[eval_idx]))
        vals[i] = av-bv
    lo, hi = np.quantile(vals, [alpha/2, 1-alpha/2])
    return point, float(lo), float(hi)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("residual",), default="residual")
    args = parser.parse_args()
    rng = np.random.default_rng(RNG_SEED)
    out = ROOT / "reports" / "full"
    out.mkdir(parents=True, exist_ok=True)
    summary_rows, pair_rows, winners = [], [], {}
    for task in TASKS:
        data, baseline, v5 = load_task(task)
        metric_specs = {
            "success": "Success rate",
            "return": "Mean return (within task only)",
            "final_error_m": "Final task error (m)",
            "failure_penalized_steps": "Failure-penalized steps",
            "mean_policy_inference_ms": "Policy inference (ms)",
            "evaluation_episode_wall_clock_seconds": "Evaluation episode wall time (s; physics + inference, no rendering)",
        }
        task_summaries = {}
        for algo in ALGORITHMS:
            d = data[data.algorithm == algo]
            rates = d.groupby("train_seed").success.mean()
            record = {"task": task, "algorithm": algo,
                      "n_training_seeds": int(d.train_seed.nunique()),
                      "n_final_episodes": int(len(d)),
                      "successes_total": int(d.success.sum()),
                      "success_rate_seed_mean": float(rates.mean()),
                      "success_rate_seed_sd": float(rates.std(ddof=1))}
            for metric in metric_specs:
                point, lo, hi, train_sd = hierarchical_ci(d, metric, rng)
                record[f"{metric}_mean"] = point
                record[f"{metric}_ci95_low"] = lo
                record[f"{metric}_ci95_high"] = hi
                record[f"{metric}_training_seed_sd"] = train_sd
            metas = []
            for seed in TRAIN_SEEDS:
                run = ROOT / "runs" / "full" / "residual" / task / algo / f"seed_{seed}"
                metas.append(json.loads((run / "training_metadata.json").read_text(encoding="utf-8")))
            record["mean_training_steps"] = float(np.mean([m["actual_environment_steps"] for m in metas]))
            record["mean_training_wall_clock_seconds"] = float(np.mean([m["training_wall_clock_seconds"] for m in metas]))
            record["training_wall_clock_seed_sd_seconds"] = float(np.std([m["training_wall_clock_seconds"] for m in metas], ddof=1))
            summary_rows.append(record)
            task_summaries[algo] = record

        # 99.5% paired bootstrap intervals Bonferroni across the 10 RL pairs.
        for i, a_name in enumerate(ALGORITHMS):
            for b_name in ALGORITHMS[i+1:]:
                a = data[data.algorithm == a_name]
                b = data[data.algorithm == b_name]
                diff, lo, hi = paired_difference_ci(a, b, "success", rng, alpha=0.005)
                pair_rows.append({"task": task, "method_a": a_name, "method_b": b_name,
                                  "success_rate_difference": diff,
                                  "simultaneous_ci99_5_low": lo,
                                  "simultaneous_ci99_5_high": hi})
        ranked = sorted(ALGORITHMS, key=lambda x: task_summaries[x]["success_mean"], reverse=True)
        top = ranked[0]
        top_clear = True
        for other in ranked[1:]:
            a = data[data.algorithm == top]
            b = data[data.algorithm == other]
            diff, lo, hi = paired_difference_ci(a, b, "success", rng, alpha=0.005)
            if lo <= 0:
                top_clear = False
        winners[task] = {"highest_observed_success": top,
                         "clear_winner_under_99.5_percent_pairwise_ci": bool(top_clear),
                         "rule": "highest mean success across training seeds; declare clear only when top-vs-each competitor simultaneous 99.5% paired hierarchical bootstrap CI is above zero"}

        base_record = {"task": task, "algorithm": "IK_PID", "n_training_seeds": 0,
                       "n_final_episodes": int(len(baseline)),
                       "successes_total": int(baseline.success.sum()),
                       "success_rate_seed_mean": float(baseline.success.mean()),
                       "success_rate_seed_sd": np.nan}
        for metric in metric_specs:
            if metric == "mean_policy_inference_ms":
                base_record[f"{metric}_mean"] = np.nan
                base_record[f"{metric}_ci95_low"] = np.nan
                base_record[f"{metric}_ci95_high"] = np.nan
                base_record[f"{metric}_training_seed_sd"] = np.nan
                continue
            vals = baseline[metric].to_numpy(dtype=float)
            # Paired seed bootstrap for the fixed reference policy.
            boot = np.array([np.mean(vals[rng.integers(0, len(vals), len(vals))]) for _ in range(BOOTSTRAPS)])
            base_record[f"{metric}_mean"] = float(np.mean(vals))
            base_record[f"{metric}_ci95_low"], base_record[f"{metric}_ci95_high"] = map(float, np.quantile(boot, [.025,.975]))
            base_record[f"{metric}_training_seed_sd"] = np.nan
        summary_rows.append(base_record)
        for algo in ALGORITHMS:
            a = data[data.algorithm == algo]
            diff, lo, hi = paired_difference_ci(a, baseline, "success", rng, alpha=0.05)
            pair_rows.append({"task": task, "method_a": algo, "method_b": "IK_PID",
                              "success_rate_difference": diff,
                              "paired_ci95_low": lo,
                              "paired_ci95_high": hi,
                              "note": "95% exploratory paired interval; not multiplicity adjusted"})

        v5_record = {"task": task, "algorithm": "V5_Hybrid", "n_training_seeds": 0,
                     "n_final_episodes": int(len(v5)), "successes_total": int(v5.success.sum()),
                     "success_rate_seed_mean": float(v5.success.mean()), "success_rate_seed_sd": np.nan}
        for metric in metric_specs:
            vals = v5[metric].to_numpy(dtype=float)
            if metric == "mean_policy_inference_ms":
                v5_record.update({f"{metric}_mean": float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan,
                                  f"{metric}_ci95_low": np.nan, f"{metric}_ci95_high": np.nan,
                                  f"{metric}_training_seed_sd": np.nan})
            else:
                boot = np.array([np.mean(vals[rng.integers(0, len(vals), len(vals))]) for _ in range(BOOTSTRAPS)])
                v5_record.update({f"{metric}_mean": float(np.mean(vals)),
                                  f"{metric}_ci95_low": float(np.quantile(boot,.025)),
                                  f"{metric}_ci95_high": float(np.quantile(boot,.975)),
                                  f"{metric}_training_seed_sd": np.nan})
        summary_rows.append(v5_record)
        for algo in ALGORITHMS:
            a = data[data.algorithm == algo]
            diff, lo, hi = paired_difference_ci(a, v5, "success", rng, alpha=0.05)
            pair_rows.append({"task": task, "method_a": algo, "method_b": "V5_Hybrid",
                              "success_rate_difference": diff, "paired_ci95_low": lo,
                              "paired_ci95_high": hi,
                              "note": "95% exploratory paired interval; independent reference, excluded from RL winner rule"})

        # Per-task plots; returns are never pooled across tasks.
        task_runs = ROOT / "runs" / "full" / "residual" / task
        curve_frames = []
        for algo in ALGORITHMS:
            for seed in TRAIN_SEEDS:
                p = task_runs / algo / f"seed_{seed}" / "training_curve.csv"
                frame = pd.read_csv(p)
                frame["algorithm"], frame["train_seed"] = algo, seed
                curve_frames.append(frame)
        curves = pd.concat(curve_frames, ignore_index=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for algo in ALGORITHMS:
            group = curves[curves.algorithm == algo]
            for _, seed_group in group.groupby("train_seed"):
                axes[0].plot(seed_group.environment_steps, seed_group.recent_mean_return,
                             alpha=.18, linewidth=.8)
                axes[1].plot(seed_group.environment_steps, seed_group.recent_success_rate,
                             alpha=.18, linewidth=.8)
            means = group.groupby("environment_steps").mean(numeric_only=True)
            axes[0].plot(means.index, means.recent_mean_return, label=algo, linewidth=2)
            axes[1].plot(means.index, means.recent_success_rate, label=algo, linewidth=2)
        axes[0].set(title=f"{task}: training return", xlabel="Environment steps", ylabel="Recent mean episode return")
        axes[1].set(title=f"{task}: training success", xlabel="Environment steps", ylabel="Recent episode success")
        for ax in axes: ax.grid(alpha=.25); ax.legend()
        fig.tight_layout(); fig.savefig(out / f"{task}_learning_curves.png", dpi=180); plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        plot_specs = (("success", "Success rate", "Probability"),
                      ("final_error_m", "Final task error", "m"),
                      ("failure_penalized_steps", "Failure-penalized steps", "Steps"))
        labels = list(ALGORITHMS) + ["IK/PID", "V5 Hybrid"]
        for ax, (metric, title, ylabel) in zip(axes, plot_specs):
            means, lows, highs = [], [], []
            for algo in ALGORITHMS:
                rec = task_summaries[algo]
                means.append(rec[f"{metric}_mean"])
                lows.append(rec[f"{metric}_mean"] - rec[f"{metric}_ci95_low"])
                highs.append(rec[f"{metric}_ci95_high"] - rec[f"{metric}_mean"])
            means.append(base_record[f"{metric}_mean"])
            lows.append(base_record[f"{metric}_mean"] - base_record[f"{metric}_ci95_low"])
            highs.append(base_record[f"{metric}_ci95_high"] - base_record[f"{metric}_mean"])
            means.append(v5_record[f"{metric}_mean"])
            lows.append(v5_record[f"{metric}_mean"] - v5_record[f"{metric}_ci95_low"])
            highs.append(v5_record[f"{metric}_ci95_high"] - v5_record[f"{metric}_mean"])
            positions = np.arange(len(labels))
            ax.errorbar(positions, means, yerr=np.array([lows, highs]), fmt="o", capsize=4)
            ax.set_xticks(positions, labels, rotation=30, ha="right")
            ax.set_title(f"{task}: {title}"); ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=.25)
        fig.tight_layout(); fig.savefig(out / f"{task}_final_metrics.png", dpi=180); plt.close(fig)

    pd.DataFrame(summary_rows).to_csv(out / "summary_by_task_algorithm.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(out / "paired_success_differences.csv", index=False)
    (out / "winner_assessment.json").write_text(json.dumps(winners, indent=2), encoding="utf-8")
    print(f"Analysis outputs written to {out}")


if __name__ == "__main__":
    main()
