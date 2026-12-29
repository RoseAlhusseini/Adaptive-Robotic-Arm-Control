"""Independent recomputation of FU-1 (ledger 502-514) from raw episode rows. Read-only.
FU-1 is DESCRIPTIVE ONLY (approved FU-1 analysis): no McNemar/Holm p-value is computed or written; paired counts b/c are descriptive.
Usage: python -I -B fu1_recompute.py <fu1_pulls dir> <out json>"""
import csv, json, sys, math, statistics as st
from pathlib import Path
from collections import defaultdict
CELLS = {("a1-p5-fu-a2c", "C-01"): ("A2C", "push", 22), ("a1-p5-fu-a2c", "C-02"): ("A2C", "push", 33),
         ("a1-p5-fu-td3", "C-01"): ("TD3", "push", 33), ("a1-p5-fu-ddpg", "C-01"): ("DDPG", "push", 22),
         ("a1-p5-fu-sac", "C-01"): ("SAC", "pick_and_place", 11)}
out = {}
for ep in sorted(Path(sys.argv[1]).rglob("benchmark/episodes.csv")):
    host = next(p for p in ep.parts if p.startswith("a1-p5-fu-") and "pull" not in p)
    cid = next(p for p in ep.parts if p.startswith("C-0"))
    m, t, s = CELLS[(host, cid)]
    rows = list(csv.DictReader(open(ep, newline="", encoding="utf-8")))
    sr = defaultdict(lambda: [0, 0]); pair = defaultdict(dict)
    for r in rows:
        cond = "normal" if r["shift_type"] == "normal" else "shift"
        sr[(r["controller"], cond)][0] += int(r["success"]); sr[(r["controller"], cond)][1] += 1
        if r["controller"] in ("v4", "v5"):
            pair[(r["shift_type"], r["seed"])][r["controller"]] = int(r["success"])
    b = sum(1 for (st_, _), d in pair.items() if st_ != "normal" and d.get("v5") and not d.get("v4"))
    c = sum(1 for (st_, _), d in pair.items() if st_ != "normal" and d.get("v4") and not d.get("v5"))
    v5 = [r for r in rows if r["controller"] == "v5"]
    inj = [r for r in v5 if r["shift_type"] != "normal"]
    det = sum(1 for r in inj if r["detection_step"] not in ("", "None", "nan"))
    fa = sum(1 for r in v5 if r["shift_type"] == "normal" and r["false_alarm"] in ("1", "True", "true"))
    corr = sum(1 for r in v5 if ((r["dominant_diagnosis"] or "none") in ("none", "normal", "")) == (r["shift_type"] == "normal")
               and ((r["shift_type"] == "normal") or r["dominant_diagnosis"] == r["shift_type"]))
    out[f"{m}|{t}|{s}"] = dict(rows=len(rows), success={f"{k[0]}|{k[1]}": f"{v[0]}/{v[1]}" for k, v in sorted(sr.items())},
                               v5_vs_v4_b=b, v5_vs_v4_c=c, injected=len(inj), detected=det,
                               false_alarms=fa, diag_accuracy=round(corr / len(v5), 4))
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=0)[:3000])
