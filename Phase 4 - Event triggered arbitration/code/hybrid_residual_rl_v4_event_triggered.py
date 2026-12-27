"""
V4 - Event-Triggered Counterfactual Arbitration
Builds on hybrid_residual_rl_v3b_counterfactual_tuned.py.

Modes:
  doctor
  calibrate
  benchmark
  viewer
  video

Typical use:
  python hybrid_residual_rl_v4_event_triggered.py --task pick_and_place --mode doctor
  python hybrid_residual_rl_v4_event_triggered.py --task pick_and_place --mode calibrate --episodes 40
  python hybrid_residual_rl_v4_event_triggered.py --task pick_and_place --mode benchmark --episodes 100
"""

from __future__ import annotations
import argparse, json, time
from dataclasses import dataclass
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import pandas as pd
import hybrid_residual_rl_v3b_counterfactual_tuned as v3b

RESULTS_ROOT = Path("./results/hybrid_residual_v4_event_triggered")
RUNS_ROOT = Path("./runs/hybrid_residual_v4_event_triggered")
SEED = int(v3b.SEED)
MAX_STEPS = int(v3b.MAX_STEPS)
DEFAULT_DISTURBANCES = tuple(v3b.DEFAULT_DISTURBANCES)

MIN_DWELL_STEPS = 8
MAX_DWELL_STEPS = 40
FORCED_REFRESH_STEPS = 30

DEFAULT_ERROR_DELTA = 0.004
DEFAULT_TRACKING_DELTA = 0.004
DEFAULT_UNCERTAINTY = 0.24
DEFAULT_MARGIN = 0.035

def rdir(task):
    p = RESULTS_ROOT / task
    p.mkdir(parents=True, exist_ok=True)
    return p

def mdir(task):
    p = RUNS_ROOT / task
    p.mkdir(parents=True, exist_ok=True)
    return p

def cpath(task):
    return mdir(task) / "trigger_calibration.json"

def task_error(env):
    try:
        return float(v3b.current_error(env))
    except Exception:
        return 0.0

def tracking_error(env):
    try:
        return float(env._tracking_error())
    except Exception:
        return 0.0

@dataclass
class Calibration:
    error_delta: float = DEFAULT_ERROR_DELTA
    tracking_delta: float = DEFAULT_TRACKING_DELTA
    uncertainty: float = DEFAULT_UNCERTAINTY
    margin: float = DEFAULT_MARGIN

    @classmethod
    def load(cls, task):
        p = cpath(task)
        if not p.exists():
            return cls()
        d = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            float(d["error_delta"]),
            float(d["tracking_delta"]),
            float(d["uncertainty"]),
            float(d["margin"]),
        )

    def save(self, task, episodes):
        p = cpath(task)
        p.write_text(json.dumps({
            "error_delta": self.error_delta,
            "tracking_delta": self.tracking_delta,
            "uncertainty": self.uncertainty,
            "margin": self.margin,
            "episodes": int(episodes),
        }, indent=2), encoding="utf-8")
        return p

def calibrate(task, episodes, recovery):
    arb = v3b.Arbitrator(task, recovery)
    env = v3b.make_eval_env(task, 0.008, recovery, render_mode=None)
    ed, td, uu, mm, rows = [], [], [], [], []
    try:
        for ep in range(episodes):
            env.reset(seed=SEED + 500000 + ep)
            done = False
            while not done:
                d = arb.decide(env)
                e, t = task_error(env), tracking_error(env)
                _, _, term, trunc, _ = v3b.execute_expert_step(
                    env, d.selected, arb.experts
                )
                # Measure one physical transition, including the terminal step.
                # Reading both errors before stepping compared the same state
                # twice and collapsed the calibrated deltas to their floor.
                next_e, next_t = task_error(env), tracking_error(env)
                error_delta = abs(next_e-e)
                tracking_delta = abs(next_t-t)
                ed.append(error_delta)
                td.append(tracking_delta)
                uu.append(float(d.uncertainty))
                mm.append(float(d.margin))
                rows.append({
                    "episode": ep,
                    "error_delta": error_delta,
                    "tracking_delta": tracking_delta,
                    "uncertainty": float(d.uncertainty),
                    "margin": float(d.margin),
                    "selected": d.selected,
                    "fallback": int(d.fallback),
                })
                done = bool(term or trunc)
            if (ep+1) % 5 == 0 or ep+1 == episodes:
                print(f"calibration {ep+1}/{episodes}")
    finally:
        env.close()

    cal = Calibration(
        error_delta=max(1e-4, float(np.quantile(ed, 0.80))) if ed else DEFAULT_ERROR_DELTA,
        tracking_delta=max(1e-4, float(np.quantile(td, 0.80))) if td else DEFAULT_TRACKING_DELTA,
        uncertainty=max(1e-4, float(np.quantile(uu, 0.90))) if uu else DEFAULT_UNCERTAINTY,
        margin=max(1e-4, float(np.quantile(mm, 0.20))) if mm else DEFAULT_MARGIN,
    )
    pd.DataFrame(rows).to_csv(rdir(task)/"calibration_samples.csv", index=False)
    p = cal.save(task, episodes)
    print("\nV4 calibration")
    print(cal)
    print("saved:", p)

@dataclass
class EventChoice:
    selected: str
    triggered: bool
    reason: str
    base_decision: object | None = None
    calibrated_fallback: bool = False

class EventArbitrator:
    def __init__(self, task, recovery):
        self.base = v3b.Arbitrator(task, recovery)
        self.cal = Calibration.load(task)
        self.current = "pid"
        self.steps_since = 999
        self.last_phase = None
        self.last_error = None
        self.last_tracking = None

    @property
    def experts(self):
        return self.base.experts

    def reset(self, env):
        self.current = "pid"
        self.steps_since = 999
        self.last_phase = int(getattr(env, "phase_idx", -1))
        self.last_error = task_error(env)
        self.last_tracking = tracking_error(env)

    def event_reason(self, env, info=None):
        phase = int(getattr(env, "phase_idx", -1))
        e = task_error(env)
        t = tracking_error(env)

        if self.last_phase is not None and phase != self.last_phase:
            return "phase_change"
        if info and bool(info.get("recovered", False)):
            return "recovery"
        if self.steps_since >= FORCED_REFRESH_STEPS:
            return "periodic"
        if self.last_error is not None and abs(e-self.last_error) >= self.cal.error_delta:
            return "task_error"
        if self.last_tracking is not None and abs(t-self.last_tracking) >= self.cal.tracking_delta:
            return "tracking_error"
        if self.steps_since >= MAX_DWELL_STEPS:
            return "max_dwell"
        return None

    def decide(self, env, info=None):
        reason = self.event_reason(env, info)
        bypass = reason in {"phase_change", "recovery"}
        if reason and self.steps_since < MIN_DWELL_STEPS and not bypass:
            reason = None

        if reason is None:
            self.steps_since += 1
            return EventChoice(self.current, False, "hold")

        d = self.base.decide(env)
        selected = d.selected
        fallback = False

        if d.uncertainty > self.cal.uncertainty or d.margin < self.cal.margin:
            selected = "pid"
            fallback = True

        self.current = selected
        self.steps_since = 0
        self.last_phase = int(getattr(env, "phase_idx", -1))
        self.last_error = task_error(env)
        self.last_tracking = tracking_error(env)
        return EventChoice(selected, True, reason, d, fallback)

    def step(self, env, info=None):
        c = self.decide(env, info)
        out = v3b.execute_expert_step(env, c.selected, self.base.experts)
        return out, c

def rollout(task, controller, seed, disturbance, recovery, render_mode=None, frames=False):
    env = v3b.make_eval_env(task, disturbance, recovery, render_mode=render_mode)
    v4 = EventArbitrator(task, recovery)
    env.reset(seed=seed)
    v4.reset(env)

    done = False
    info = {}
    ret = 0.0
    selections = {"pid":0, "error":0, "phase":0}
    arb_calls = switches = calibrated_fallbacks = 0
    previous = None
    images = []

    if frames:
        f = env.render()
        if f is not None:
            images.append(f)

    try:
        while not done:
            if controller == "v4":
                out, choice = v4.step(env, info)
                selected = choice.selected
                arb_calls += int(choice.triggered)
                calibrated_fallbacks += int(choice.calibrated_fallback)
            elif controller == "v3b":
                d = v4.base.decide(env)
                selected = d.selected
                arb_calls += 1
                out = v3b.execute_expert_step(env, selected, v4.base.experts)
            else:
                selected = controller
                out = v3b.execute_expert_step(env, selected, v4.base.experts)

            _, reward, term, trunc, info = out
            ret += float(reward)
            done = bool(term or trunc)
            selections[selected] += 1
            if previous is not None and previous != selected:
                switches += 1
            previous = selected

            if frames:
                f = env.render()
                if f is not None:
                    images.append(f)
            if render_mode == "human":
                time.sleep(0.02)
    finally:
        env.close()

    n = max(1, sum(selections.values()))
    rl = selections["error"] + selections["phase"]
    return {
        "task": task,
        "controller": controller,
        "disturbance_std": float(disturbance),
        "seed": int(seed),
        "success": int(info.get("is_success", False)),
        "return": ret,
        "steps": int(info.get("episode_steps", n)),
        "final_error_m": float(info.get("final_error_m", np.nan)),
        "drops": int(info.get("drops", 0)),
        "recoveries": int(info.get("recoveries", 0)),
        "pid_fraction": selections["pid"]/n,
        "error_fraction": selections["error"]/n,
        "phase_fraction": selections["phase"]/n,
        "rl_intervention_rate": rl/n,
        "arbitration_calls": arb_calls,
        "arbitration_call_rate": arb_calls/n,
        "controller_switches": switches,
        "switch_rate": switches/n,
        "calibrated_fallbacks": calibrated_fallbacks,
        "_frames": images,
    }

def summarize(raw):
    rows = []
    for (c,d), g in raw.groupby(["controller","disturbance_std"]):
        n = len(g)
        succ = int(g["success"].sum())
        lo, hi = v3b.wilson_ci(succ, n)
        rows.append({
            "controller": c,
            "disturbance_std": d,
            "episodes": n,
            "success_rate": succ/max(1,n),
            "success_ci95_low": lo,
            "success_ci95_high": hi,
            "mean_final_error_m": float(g["final_error_m"].mean()),
            "mean_steps": float(g["steps"].mean()),
            "mean_drops": float(g["drops"].mean()),
            "pid_fraction": float(g["pid_fraction"].mean()),
            "error_fraction": float(g["error_fraction"].mean()),
            "phase_fraction": float(g["phase_fraction"].mean()),
            "rl_intervention_rate": float(g["rl_intervention_rate"].mean()),
            "arbitration_call_rate": float(g["arbitration_call_rate"].mean()),
            "mean_controller_switches": float(g["controller_switches"].mean()),
        })
    return pd.DataFrame(rows)

def ranking(summary):
    max_dist = float(summary["disturbance_std"].max())
    rows = []
    for c,g in summary.groupby("controller"):
        w = np.where(np.isclose(g["disturbance_std"].to_numpy(float), max_dist),1.5,1.0)
        ws = float(np.average(g["success_rate"].to_numpy(float),weights=w))
        strong = float(g[np.isclose(g["disturbance_std"],max_dist)]["success_rate"].mean())
        err = float(g["mean_final_error_m"].mean())
        steps = float(g["mean_steps"].mean())
        drops = float(g["mean_drops"].mean())
        acc = 1/(1+20*max(err,0))
        speed = 1/(1+steps/MAX_STEPS)
        safety = 1/(1+max(drops,0))
        score = 0.55*ws + 0.25*strong + 0.10*acc + 0.05*speed + 0.05*safety
        rows.append({
            "controller":c,
            "weighted_success":ws,
            "strong_disturbance_success":strong,
            "mean_final_error_m":err,
            "mean_steps":steps,
            "mean_drops":drops,
            "overall_score":score,
            "rl_intervention_rate":float(g["rl_intervention_rate"].mean()),
            "arbitration_call_rate":float(g["arbitration_call_rate"].mean()),
            "mean_controller_switches":float(g["mean_controller_switches"].mean()),
        })
    return pd.DataFrame(rows).sort_values("overall_score",ascending=False)

def benchmark(task, episodes, disturbances, recovery, seed_base=None):
    rows=[]
    for di,d in enumerate(disturbances):
        print(f"\n=== disturbance std={d:.4f} ===")
        for ep in range(episodes):
            seed = (SEED + 600000 if seed_base is None else int(seed_base)) + di*10000 + ep
            for c in ("pid","error","phase","v3b","v4"):
                row = rollout(task,c,seed,d,recovery)
                row.pop("_frames",None)
                rows.append(row)
            if (ep+1)%10==0 or ep+1==episodes:
                print(f"episodes {ep+1}/{episodes} completed")

    raw = pd.DataFrame(rows)
    summ = summarize(raw)
    rank = ranking(summ)

    out = rdir(task)/"benchmark"
    out.mkdir(parents=True,exist_ok=True)
    raw.to_csv(out/"episodes.csv",index=False)
    summ.to_csv(out/"summary.csv",index=False)
    rank.to_csv(out/"ranking.csv",index=False)

    best = max(float(rank["weighted_success"].max()),1e-9)
    eff = rank.copy()
    eff["success_retention"] = eff["weighted_success"]/best
    eff["selectivity_score"] = (
        eff["success_retention"]
        * (1-np.clip(eff["rl_intervention_rate"],0,1))
        * (1-np.clip(eff["arbitration_call_rate"],0,1))
    )
    eff.to_csv(out/"efficiency.csv",index=False)

    print("\nV4 PERFORMANCE")
    print(rank.to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    print("\nV4 SELECTIVITY")
    print(eff[[
        "controller","success_retention","rl_intervention_rate",
        "arbitration_call_rate","mean_controller_switches","selectivity_score"
    ]].to_string(index=False,float_format=lambda x:f"{x:.4f}"))

def viewer(task, episodes, recovery):
    for ep in range(episodes):
        env = v3b.make_eval_env(task,0.0,recovery,render_mode="human")
        arb = EventArbitrator(task,recovery)
        env.reset(seed=SEED+700000+ep)
        arb.reset(env)
        done=False
        info={}
        try:
            while not done:
                out,c = arb.step(env,info)
                _,_,term,trunc,info = out
                done=bool(term or trunc)
                if c.triggered:
                    print(f"step={info.get('episode_steps',0):3d} phase={info.get('phase')} controller={c.selected:<5} trigger={c.reason}")
                time.sleep(0.02)
        finally:
            env.close()

def video(task, episodes, recovery, disturbance):
    out = rdir(task)/"videos"
    out.mkdir(parents=True,exist_ok=True)
    fps=15
    for ep in range(episodes):
        row=rollout(task,"v4",SEED+800000+ep,disturbance,recovery,"rgb_array",True)
        frames=row.pop("_frames")
        if frames:
            frames=[frames[0]]*(2*fps)+frames+[frames[-1]]*(3*fps)
        p=out/f"{task}_v4_event_triggered_ep{ep}.mp4"
        imageio.mimsave(p,frames,fps=fps,macro_block_size=1)
        print(f"saved {p} success={bool(row['success'])} RL={row['rl_intervention_rate']:.3f} arb={row['arbitration_call_rate']:.3f}")

def doctor(task,recovery):
    print("V4 dependency check")
    v3b.doctor(task,recovery)
    print("calibration:", Calibration.load(task))
    print("calibration file:", cpath(task))
    print("V4 check: OK")

def parse_disturbances(s):
    return tuple(float(x.strip()) for x in s.split(",") if x.strip())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--task",choices=v3b.v2.TASKS,default="pick_and_place")
    p.add_argument("--mode",choices=["doctor","calibrate","benchmark","viewer","video"],default="doctor")
    p.add_argument("--episodes",type=int,default=40)
    p.add_argument("--seed-base",type=int,default=None,
                   help="Fresh paired benchmark seeds; leave out to reproduce historical seeds")
    p.add_argument("--disturbances",type=parse_disturbances,default=DEFAULT_DISTURBANCES)
    p.add_argument("--no-recovery",action="store_true")
    a=p.parse_args()
    recovery=not a.no_recovery
    if a.mode=="doctor": doctor(a.task,recovery)
    elif a.mode=="calibrate": calibrate(a.task,a.episodes,recovery)
    elif a.mode=="benchmark": benchmark(a.task,a.episodes,a.disturbances,recovery,a.seed_base)
    elif a.mode=="viewer": viewer(a.task,a.episodes,recovery)
    else: video(a.task,a.episodes,recovery,float(a.disturbances[-1]))

if __name__=="__main__":
    main()
