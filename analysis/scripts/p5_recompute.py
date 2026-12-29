"""Independent recomputation of Phase 5 (original production, ledger 489-494) from raw episode rows.

Reads the five verified production pulls (read-only) and writes per-cell, per-controller and per-method
summaries plus V5-vs-V4 paired McNemar counts. Exact binomial McNemar and Holm (m=5) as in the signed plan.
Usage: python -I -B p5_recompute.py <Robotic-Arm-P5-runs dir> <out dir>
"""
import csv, json, math, sys, statistics as st
from pathlib import Path
from collections import defaultdict

RUNS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
METHODS = ["PPO", "SAC", "A2C", "TD3", "DDPG"]
CELL = {f"C-0{i}": (t, s) for i, (t, s) in enumerate(
    [("push", 11), ("switch", 11), ("pick_and_place", 11), ("push", 22), ("switch", 22), ("pick_and_place", 22),
     ("push", 33), ("switch", 33), ("pick_and_place", 33)], start=1)}


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


rows_all = []
cells_found = defaultdict(dict)
for m in METHODS:
    pull = RUNS / f"PROD_{m}_PULL_20261222"
    for ep in sorted(pull.rglob("benchmark/episodes.csv")):
        cid = next(p for p in ep.parts if p.startswith("C-0"))
        task, seed = CELL[cid]
        rows = list(csv.DictReader(open(ep, newline="", encoding="utf-8")))
        cells_found[m][cid] = len(rows)
        for r in rows:
            r["_method"], r["_cell"], r["_task"], r["_tseed"] = m, cid, task, seed
            rows_all.append(r)

# cell completion
comp = {m: {cid: cells_found[m].get(cid, 0) for cid in CELL} for m in METHODS}
json.dump(comp, open(OUT / "p5_cell_rowcounts.json", "w"), indent=1)

# per method x task x controller x condition summaries
grp = defaultdict(list)
for r in rows_all:
    cond = "normal" if r["shift_type"] == "normal" else "shift"
    grp[(r["_method"], r["_task"], r["controller"], cond)].append(r)
with open(OUT / "p5_summary_by_method_task_controller.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["method", "task", "controller", "condition", "episodes", "successes", "success_rate",
                "mean_return", "sd_return", "mean_final_error_m", "median_final_error_m", "mean_steps"])
    for (m, t, c, cond), rs in sorted(grp.items()):
        s = sum(int(r["success"]) for r in rs)
        ret = [v for v in (fnum(r["return"]) for r in rs) if v is not None]
        fe = [v for v in (fnum(r["final_error_m"]) for r in rs) if v is not None]
        stp = [v for v in (fnum(r["steps"]) for r in rs) if v is not None]
        w.writerow([m, t, c, cond, len(rs), s, round(s / len(rs), 4),
                    round(st.mean(ret), 3) if ret else "", round(st.pstdev(ret), 3) if len(ret) > 1 else "",
                    round(st.mean(fe), 5) if fe else "", round(st.median(fe), 5) if fe else "",
                    round(st.mean(stp), 1) if stp else ""])

# V5 vs V4 paired (P5-main = pick + switch; P5-push separately)
def paired(task_filter):
    res = {}
    for m in METHODS:
        idx = defaultdict(dict)
        for r in rows_all:
            if r["_method"] != m or r["_task"] not in task_filter or r["controller"] not in ("v4", "v5"):
                continue
            idx[(r["_cell"], r["shift_type"], r["seed"])][r["controller"]] = int(r["success"])
        b = c = n = v5 = v4 = nn = 0
        for (cid, stype, sd), d in idx.items():
            if "v4" in d and "v5" in d:
                if stype == "normal":
                    nn += 1
                    continue
                n += 1; v5 += d["v5"]; v4 += d["v4"]
                b += d["v5"] and not d["v4"]; c += d["v4"] and not d["v5"]
        res[m] = dict(shift_pairs=n, v5_success=v5, v4_success=v4, b=b, c=c, normal_pairs=nn,
                      mcnemar_p=mcnemar_exact(b, c))
    adj = holm([res[m]["mcnemar_p"] for m in METHODS])
    for m, a in zip(METHODS, adj):
        res[m]["holm_p_m5"] = a
    return res

json.dump({"P5_main_pick_switch": paired({"pick_and_place", "switch"}),
           "P5_push": paired({"push"})}, open(OUT / "p5_v5_vs_v4_paired.json", "w"), indent=1)

# V5 detection / diagnosis (eligible = v5 rows)
LABELS = ["normal", "mass", "friction", "actuator", "combined"]
diag = {}
for m in METHODS:
    for scope in ("pick_and_place", "switch", "push"):
        rs = [r for r in rows_all if r["_method"] == m and r["_task"] == scope and r["controller"] == "v5"]
        if not rs:
            continue
        inj = [r for r in rs if r["shift_type"] != "normal"]
        nor = [r for r in rs if r["shift_type"] == "normal"]
        det = sum(1 for r in inj if fnum(r["detection_step"]) is not None)
        fa = sum(1 for r in nor if r["false_alarm"] in ("1", "True", "true"))
        delays = [v for v in (fnum(r["detection_delay_steps"]) for r in inj) if v is not None]
        cm = {a: {b_: 0 for b_ in LABELS + ["other"]} for a in LABELS}
        for r in rs:
            pred = r["dominant_diagnosis"] or "none"
            pred = "normal" if pred in ("none", "", "normal") else pred
            cm[r["shift_type"]][pred if pred in LABELS else "other"] += 1
        acc = sum(cm[a][a] for a in LABELS) / len(rs)
        f1s = []
        for a in LABELS:
            tp = cm[a][a]; fp = sum(cm[x][a] for x in LABELS if x != a); fn = sum(cm[a].values()) - tp
            p = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
            f1s.append(2 * p * rc / (p + rc) if p + rc else 0.0)
        diag[f"{m}|{scope}"] = dict(injected=len(inj), detected=det, false_alarms=fa, normal=len(nor),
                                    delay_median=st.median(delays) if delays else None,
                                    delay_mean=round(st.mean(delays), 1) if delays else None,
                                    accuracy=round(acc, 4), macro_f1=round(st.mean(f1s), 4), confusion=cm)
json.dump(diag, open(OUT / "p5_v5_detection_diagnosis.json", "w"), indent=1)
print("rows", len(rows_all), "cells", sum(1 for m in comp for c in comp[m] if comp[m][c]))
