"""Recompute the certified Phase 1-4 final evaluation (run 1, ledger 416-420) from raw episode JSONL. Read-only.
Usage: python -I -B stage2_run1_recompute.py <extracted run1 results dir> <out dir>"""
import json, sys, csv, statistics as st
from pathlib import Path
from collections import defaultdict
R, OUT = Path(sys.argv[1]) / "final_evaluation_stage2", Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
M = ["PPO", "SAC", "A2C", "TD3", "DDPG"]; T = ["pick_and_place", "push", "switch"]
E = defaultdict(dict)   # (method, task, phase) -> {(seed, eval_seed): row}
for f in R.rglob("episodes_P*.jsonl"):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r.get("stratum", "primary") != "primary": continue
        if r["phase"] == "P1": E[("IKPID", f.parent.name, "P1")][(0, r["eval_seed"])] = r
        else:
            m, t, s = r["cell"]; E[(m, t, r["phase"])][(s, r["eval_seed"])] = r
rows = []
p1 = {t: st.mean(x["native_success"] for x in E[("IKPID", t, "P1")].values()) for t in T}
for t in T:
    for m in M:
        d = {"task": t, "method": m, "P1": round(100 * p1[t], 1)}
        for ph in ("P2", "P3", "P4"):
            ep = E[(m, t, ph)]; d[ph] = round(100 * st.mean(x["native_success"] for x in ep.values()), 1); d[ph + "_n"] = len(ep)
            d[ph + "_fpsteps"] = round(st.mean(x["failure_penalized_steps"] for x in ep.values()), 1)
            d[ph + "_final_error"] = round(st.mean(x["final_error"] for x in ep.values()), 4)
        per = []
        for s in (11, 22, 33):
            per.append(sum(E[(m, t, "P4")][(s, k)]["native_success"] - E[(m, t, "P3")][(s, k)]["native_success"] for (ss, k) in E[(m, t, "P4")] if ss == s))
        d["D_P4_P3_pp"] = round(sum(per) / 3, 1); d["D_per_seed"] = "/".join(f"{v:+d}" if v else "0" for v in per)
        rows.append(d)
with open(OUT / "stage2_run1_table14_recomputed.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(open(OUT / "stage2_run1_table14_recomputed.csv").read())
