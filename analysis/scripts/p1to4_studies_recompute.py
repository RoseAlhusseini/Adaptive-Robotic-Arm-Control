"""Recompute P2-P4 and Pure RL / Fixed Residual summaries from saved episode rows; compare with saved summaries. Read-only.
Usage: python -I -B p1to4_studies_recompute.py <candidate dir> <FINAL_PUBLICATION_FILES.csv> <out dir>"""
import csv, gzip, io, json, sys, hashlib, statistics as st
from pathlib import Path
from collections import defaultdict
C, MAN, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
def rd(p):
    raw = p.read_bytes(); raw = gzip.decompress(raw) if p.suffix == ".gz" else raw
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
man = {}
for r in csv.DictReader(open(MAN, encoding="utf-8-sig")):
    k = {kk.lower(): v for kk, v in r.items()}
    path = k.get("path") or k.get("target_path") or k.get("publication_path") or list(r.values())[0]
    h = next((v for kk, v in k.items() if "sha256" in kk and v), None)
    man[path.replace("\\", "/")] = h
jobs = []
for ph, pat, key in [("P2", "Phase 2*/results/*/*/benchmark/benchmark_episodes.csv", ["controller", "gating", "disturbance_std"]),
                     ("P3", "Phase 3*/results/*/*/benchmark/episodes.csv", ["controller", "disturbance_std"]),
                     ("P4", "Phase 4*/results/*/*/benchmark/episodes.csv", ["controller", "disturbance_std"])]:
    for ep in sorted(C.glob(pat)):
        sm = ep.with_name("benchmark_summary.csv" if ph == "P2" else "summary.csv")
        jobs.append((ph, ep, sm, key, ep.parent.parent.name))
for s in ("pure_rl_five_methods/results/PURE_RL_FINAL_EPISODES.csv.gz", "residual_fixed_comparison/results/RESIDUAL_RL_FINAL_EPISODES.csv.gz"):
    ep = C / "studies" / s; jobs.append((s.split("/")[0], ep, ep.with_name("summary_by_task_algorithm.csv"), ["task", "algorithm"], "all"))
report, table = [], []
for ph, ep, sm, key, task in jobs:
    rows = rd(ep)
    if "split" in rows[0]: rows = [r for r in rows if r["split"] == "final"]
    g = defaultdict(list)
    for r in rows: g[tuple(r[k] for k in key)].append(r)
    mism = 0; nchk = 0
    for s in rd(sm):
        kk = tuple(s[k] for k in key)
        if ph in ("P3", "P4") and "task" in rows[0]: pass
        e = g.get(kk)
        if e is None: mism += 1; report.append(f"{ph} {task} missing group {kk}"); continue
        n = len(e); suc = sum(int(float(r["success"])) for r in e)
        fe = st.mean(float(r["final_error_m"]) for r in e)
        if "successes_total" in s:
            per = defaultdict(list)
            for r in e: per[r["train_seed"]].append(int(float(r["success"])))
            seedmean = st.mean(sum(v) / len(v) for v in per.values())
            checks = [(int(s["n_final_episodes"]), n), (int(s["successes_total"]), suc), (float(s["success_rate_seed_mean"]), seedmean), (float(s["final_error_m_mean"]), None)]
        else:
            checks = [(int(s["episodes"]), n), (float(s["success_rate"]), suc / n), (float(s["mean_final_error_m"]), fe)]
        for a, b in checks:
            if b is None: continue
            nchk += 1
            if abs(a - b) > 1e-9: mism += 1; report.append(f"{ph} {task} {kk}: saved {a} vs recomputed {b}")
        table.append(dict(phase=ph, task=task, group="|".join(kk), episodes=n, successes=suc, success_rate=round(suc / n, 4), mean_final_error_m=round(fe, 5)))
    rel = ep.relative_to(C).as_posix()
    hh = hashlib.sha256(ep.read_bytes()).hexdigest(); mh = man.get(rel)
    report.append(f"{ph} {task} {rel}: rows={len(rows)} groups={len(g)} checks={nchk} mismatches={mism} manifest_hash={'MATCH' if mh == hh else ('ABSENT' if mh is None else 'DIFF')}")
with open(OUT / "p1to4_studies_recomputed_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
open(OUT / "p1to4_studies_verification.txt", "w", encoding="utf-8").write("\n".join(report) + "\n")
print("\n".join(report))
