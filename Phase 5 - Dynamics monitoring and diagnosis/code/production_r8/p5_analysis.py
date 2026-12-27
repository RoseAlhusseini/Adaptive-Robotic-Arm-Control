"""Phase 5 analysis from per-cell V5 ``benchmark`` episodes (spec 06 §5; P5 prep item 5). Stdlib only.

PRE-REGISTERED DEFINITIONS (proposed for the Stage 3 amendment; nothing here is signed):
* Unit of measurement: one episode (never a frame or a monitor check).
* Primary system: rows with controller == "v5". Rows of pid / error / v4 carry the V5 monitor running
  passively; their detection/diagnosis numbers are reported separately as "passive monitor" and never pooled.
* Reference label (ground truth) of an episode:
    - shift_type == "normal"                       -> true class "normal" (expected diagnosis "none");
    - shift_type != "normal" and shift_applied     -> true class = shift_type (injected by design, confirmed
                                                      by the environment's own shift_applied flag);
    - shift_type != "normal" and not shift_applied -> NOT_INJECTED: excluded from detection, delay and
                                                      diagnosis denominators and reported as a count.
  Labels come from the design (the injected scenario), never from the monitor or the diagnoser.
* Detection (P5 definition): detection_step is not None and detection_step >= shift_step (injection step).
  A detection before injection is a false alarm, not a detection.
* Time to detection: detection_step - shift_step, in control steps, over detected episodes; undetected
  episodes are reported as censored, never imputed.
* False alarms, two separate rates: (a) normal episodes with any detection; (b) injected episodes with a
  detection before the injection step.
* Diagnosis: the episode-level ``dominant_diagnosis`` against the true class ("none" for normal).
  Precision / recall / F1 for a class are reported only when that class has support > 0 (recall) and was
  predicted at least once (precision); macro-F1 only when all five classes have support. Otherwise None.
* Success under shift (primary contrast V5 vs V4): intention-to-shift, i.e. all episodes of the four shift
  types, paired by (cell, shift_type, seed); not conditioned on shift_applied (which depends on the controller).
  Exact two-sided McNemar on discordant pairs, Holm across the five methods.
* No-shift cost: V5 - V4 success on normal, paired bootstrap CI (10,000 replicates, RNG 2047), non-inferiority
  margin 5 percentage points.
* Missing or failed cells are listed, never imputed.
The bullets above describe the pilot (single-cell) analysis. The production analysis (r8 / M9, below) follows
Stage 3 drafts 6-8: its no-shift non-inferiority uses a cell-level (cluster) bootstrap, not the episode-level paired
bootstrap described above.
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

CLASSES = ("normal", "mass", "friction", "actuator", "combined")
PRED = {"normal": "none"}
CONTROLLERS = ("pid", "error", "v4", "v5")
METHODS = ("PPO", "SAC", "A2C", "TD3", "DDPG")
TASKS = ("pick_and_place", "push", "switch")
TRAIN_SEEDS = (11, 22, 33)
REQUIRED = ("task", "controller", "shift_type", "shift_severity", "seed", "shift_applied", "shift_step",
            "detection_step", "dominant_diagnosis", "success", "steps", "final_error_m")


class AnalysisRefused(RuntimeError):
    pass


def _bool(x: Any) -> bool:
    s = str(x).strip().lower()
    if s in ("true", "1", "1.0"):
        return True
    if s in ("false", "0", "0.0", ""):
        return False
    raise AnalysisRefused(f"not a boolean: {x!r}")


def _opt_int(x: Any) -> int | None:
    s = str(x).strip()
    if s in ("", "nan", "None", "none"):
        return None
    return int(float(s))


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def load_cell_rows(path: Path, cell: Mapping[str, Any], *, severity: str, seed_range: tuple[int, int]) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise AnalysisRefused(f"{path}: missing columns {missing}")
        for r in reader:
            if r["task"] != cell["task"]:
                raise AnalysisRefused(f"{path}: row task {r['task']} != cell task {cell['task']}")
            if r["controller"] not in CONTROLLERS or r["shift_type"] not in CLASSES:
                raise AnalysisRefused(f"{path}: unexpected controller/shift {r['controller']}/{r['shift_type']}")
            if r["shift_severity"] != severity:
                raise AnalysisRefused(f"{path}: severity {r['shift_severity']} != pre-registered {severity}")
            seed = int(r["seed"])
            if not seed_range[0] <= seed <= seed_range[1]:
                raise AnalysisRefused(f"{path}: seed {seed} outside the evaluation range {seed_range}")
            rows.append({"method": cell["method"], "task": cell["task"], "train_seed": int(cell["train_seed"]),
                         "controller": r["controller"], "shift_type": r["shift_type"], "seed": seed,
                         "shift_applied": _bool(r["shift_applied"]), "shift_step": _opt_int(r["shift_step"]),
                         "detection_step": _opt_int(r["detection_step"]),
                         "diagnosis": r["dominant_diagnosis"].strip(), "success": int(_bool(r["success"])),
                         "steps": int(float(r["steps"])), "final_error_m": float(r["final_error_m"] or "nan")})
    return rows


def label(row: Mapping[str, Any]) -> str:
    if row["shift_type"] == "normal":
        return "normal"
    if not row["shift_applied"] or row["shift_step"] is None:
        return "NOT_INJECTED"
    return row["shift_type"]


def detection_metrics(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    injected = [r for r in rows if label(r) not in ("normal", "NOT_INJECTED")]
    normal = [r for r in rows if label(r) == "normal"]
    detected = [r for r in injected if r["detection_step"] is not None and r["detection_step"] >= r["shift_step"]]
    early = [r for r in injected if r["detection_step"] is not None and r["detection_step"] < r["shift_step"]]
    fa_normal = [r for r in normal if r["detection_step"] is not None]
    delays = sorted(r["detection_step"] - r["shift_step"] for r in detected)
    return {
        "injected": len(injected), "not_injected": sum(label(r) == "NOT_INJECTED" for r in rows),
        "detected": len(detected), "detection_rate": len(detected) / len(injected) if injected else None,
        "detection_rate_wilson95": wilson(len(detected), len(injected)),
        "censored_undetected": len(injected) - len(detected) - len(early),
        "delay_steps_median": (delays[len(delays) // 2] if len(delays) % 2 else
                               (delays[len(delays) // 2 - 1] + delays[len(delays) // 2]) / 2) if delays else None,
        "delay_steps_mean": sum(delays) / len(delays) if delays else None,
        "false_alarm_normal": len(fa_normal), "normal": len(normal),
        "false_alarm_normal_rate": len(fa_normal) / len(normal) if normal else None,
        "false_alarm_normal_wilson95": wilson(len(fa_normal), len(normal)),
        "false_alarm_before_injection": len(early),
        "false_alarm_before_injection_rate": len(early) / len(injected) if injected else None,
    }


def diagnosis_metrics(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    eligible = [r for r in rows if label(r) != "NOT_INJECTED"]
    columns = [PRED.get(c, c) for c in CLASSES] + ["other"]
    matrix = {c: Counter() for c in CLASSES}
    for r in eligible:
        pred = r["diagnosis"] if r["diagnosis"] in columns else "other"
        matrix[label(r)][pred] += 1
    per = {}
    for c in CLASSES:
        target = PRED.get(c, c)
        support = sum(matrix[c].values())
        tp = matrix[c][target]
        predicted = sum(matrix[t][target] for t in CLASSES)
        recall = tp / support if support else None
        precision = tp / predicted if predicted else None
        f1 = (2 * precision * recall / (precision + recall) if precision is not None and recall is not None
              and precision + recall > 0 else (0.0 if precision is not None and recall is not None else None))
        per[c] = {"support": support, "predicted": predicted, "tp": tp, "precision": precision, "recall": recall,
                  "f1": f1, "recall_wilson95": wilson(tp, support)}
    all_support = all(per[c]["support"] > 0 for c in CLASSES)
    macro = (sum((per[c]["f1"] or 0.0) for c in CLASSES) / len(CLASSES)) if all_support else None
    correct = sum(per[c]["tp"] for c in CLASSES)
    return {"unit": "episode", "eligible": len(eligible), "columns": columns,
            "confusion": {c: [matrix[c][k] for k in columns] for c in CLASSES}, "per_class": per,
            "accuracy": correct / len(eligible) if eligible else None,
            "accuracy_wilson95": wilson(correct, len(eligible)),
            "macro_f1": macro, "macro_f1_note": None if all_support else "not computed: a class has no support"}


def m1_gross_miscalibration(rows: Iterable[Mapping[str, Any]], *, task: str = "pick_and_place",
                            expected_normal: int = 4, threshold: int = 3) -> dict[str, Any]:
    """PA-1.6 M1 (pilot only): v5 false alarms on the no-shift Pick episodes of the pilot cell.
    STOP (no production proposal; owner decision) when >= 3 of the 4 raise an alarm. A pass is NOT evidence of
    acceptable monitoring; counts are DEVELOPMENT_ONLY."""
    normal = [r for r in rows if r["controller"] == "v5" and r["task"] == task and r["shift_type"] == "normal"]
    if len(normal) != expected_normal:
        return {"verdict": "NOT_EVALUABLE", "normal_episodes": len(normal), "expected": expected_normal}
    alarms = sum(1 for r in normal if r["detection_step"] is not None)
    return {"verdict": "STOP" if alarms >= threshold else "NO_STOP", "false_alarms": alarms,
            "normal_episodes": len(normal), "threshold": threshold, "label": "DEVELOPMENT_ONLY",
            "note": "passing M1 is not evidence of acceptable monitoring"}


def paired(rows: list[Mapping[str, Any]], a: str, b: str, shift_filter) -> list[tuple[int, int]]:
    index = {}
    for r in rows:
        if shift_filter(r["shift_type"]):
            key = (r["method"], r["task"], r["train_seed"], r["shift_type"], r["seed"], r["controller"])
            if key in index:
                raise AnalysisRefused(f"duplicate episode {key}")
            index[key] = r["success"]
    pairs = []
    for key, va in index.items():
        if key[-1] == a:
            kb = key[:-1] + (b,)
            if kb not in index:
                raise AnalysisRefused(f"unpaired episode {key}")
            pairs.append((va, index[kb]))
    for key in index:   # r8 review MAJOR-1: an unpaired b episode is refused, never dropped silently
        if key[-1] == b and key[:-1] + (a,) not in index:
            raise AnalysisRefused(f"unpaired episode {key} (no {a} partner)")
    return pairs


def bootstrap_diff(pairs: list[tuple[int, int]], reps: int = 10_000, seed: int = 2047) -> tuple[float, float] | None:
    if not pairs:
        return None
    rng = random.Random(seed)
    n = len(pairs)
    diffs = []
    for _ in range(reps):
        s = 0
        for _ in range(n):
            x, y = pairs[rng.randrange(n)]
            s += x - y
        diffs.append(s / n)
    diffs.sort()
    return (diffs[int(0.025 * reps)], diffs[int(0.975 * reps) - 1])


def analyse(cells: list[Mapping[str, Any]], rows: list[Mapping[str, Any]], *, margin: float = 0.05) -> dict[str, Any]:
    expected = {(m, t, s) for m in METHODS for t in TASKS for s in TRAIN_SEEDS}
    present = {(c["method"], c["task"], int(c["train_seed"])) for c in cells if c.get("status") == "COMPLETE"}
    report: dict[str, Any] = {"missing_or_failed_cells": sorted(expected - present), "n_cells_complete": len(present)}
    rows = [r for r in rows if (r["method"], r["task"], r["train_seed"]) in present]
    by_ctrl = defaultdict(list)
    for r in rows:
        by_ctrl[r["controller"]].append(r)
    report["primary_v5"] = {
        "per_method_task": {f"{m}/{t}": {"detection": detection_metrics(x for x in by_ctrl["v5"] if x["method"] == m and x["task"] == t),
                                          "diagnosis": diagnosis_metrics(x for x in by_ctrl["v5"] if x["method"] == m and x["task"] == t)}
                            for m in METHODS for t in TASKS},
    }
    report["passive_monitor"] = {c: detection_metrics(by_ctrl[c]) for c in ("pid", "error", "v4")}
    pvals, contrasts = {}, {}
    for m in METHODS:
        mrows = [r for r in rows if r["method"] == m]
        pairs = paired(mrows, "v5", "v4", lambda s: s != "normal")
        b = sum(1 for x, y in pairs if x == 1 and y == 0)
        c = sum(1 for x, y in pairs if x == 0 and y == 1)
        pvals[m] = mcnemar_exact(b, c)
        normal_pairs = paired(mrows, "v5", "v4", lambda s: s == "normal")
        ci = bootstrap_diff(normal_pairs)
        contrasts[m] = {"shift_pairs": len(pairs), "v5_only_success": b, "v4_only_success": c,
                        "mcnemar_p": pvals[m],
                        "v5_success_under_shift": sum(x for x, _ in pairs) / len(pairs) if pairs else None,
                        "v4_success_under_shift": sum(y for _, y in pairs) / len(pairs) if pairs else None,
                        "normal_pairs": len(normal_pairs),
                        "normal_diff_v5_minus_v4": (sum(x - y for x, y in normal_pairs) / len(normal_pairs)) if normal_pairs else None,
                        "normal_diff_ci95": ci,
                        "non_inferior_on_normal": (ci[0] >= -margin) if ci else None}
    for m, p in holm(pvals).items():
        contrasts[m]["mcnemar_p_holm"] = p
    report["primary_contrast_v5_vs_v4"] = contrasts
    return report


# =====================================================================================================================
# r8 / M9: production analysis (Stage 3 drafts 6-8; draft 6 S3-4, S3-6.1-6.6, S3-8.3, S3-10; r8 interface contract §3, §7, §8).
# Everything below reads only cells listed in a production manifest. The functions above (wilson, mcnemar_exact, holm,
# paired, bootstrap_diff, detection_metrics, diagnosis_metrics, label) are reused unchanged. ``analyse`` and
# ``load_cell_rows`` above are the earlier development helpers: the production path never calls them.
# =====================================================================================================================
import hashlib
import re
import sys as _sys
import types as _types

HERE = Path(__file__).resolve().parent


def _tool(name: str):
    """Load a sibling tool from its source bytes only (no cached .pyc), as p5_cell_runner does."""
    p = HERE / f"{name}.py"
    mod = _types.ModuleType(f"p5tool_{name}")
    mod.__file__ = str(p)
    _sys.modules[mod.__name__] = mod
    exec(compile(p.read_bytes(), str(p), "exec"), mod.__dict__)
    return mod


seed_plan = _tool("p5_seed_plan")
if tuple(seed_plan.SHIFT_TYPES) != CLASSES:
    raise AnalysisRefused("shift-type order differs from the seed plan")

SEVERITY = "severe"
BENCHMARK_EPISODES = 10
# Contract §8: the exact production benchmark seed set (pilot / smoke sub-ranges are not in it).
_SEQ = seed_plan.seeds_for("benchmark", "production", BENCHMARK_EPISODES)
PRODUCTION_BENCHMARK_SEEDS = frozenset(_SEQ)
PLANNED_SEEDS_BY_SHIFT = {s: tuple(_SEQ[i * BENCHMARK_EPISODES:(i + 1) * BENCHMARK_EPISODES])
                          for i, s in enumerate(CLASSES)}
FULL_GRID = frozenset((c, s, seed) for c in CONTROLLERS for s in CLASSES for seed in PLANNED_SEEDS_BY_SHIFT[s])
BOOTSTRAP_REPS, BOOTSTRAP_SEED, NONINFERIORITY_MARGIN = 10_000, 2047, 0.05
MINCELLS = 2                                   # D-MINCELLS: at least 2 of the 3 cells per task in the family
FAMILIES = {
    "P5-main": {"tasks": ("pick_and_place", "switch"), "disturbance": 0.008, "confirmatory": True},
    "P5-push": {"tasks": ("push",), "disturbance": 0.0, "confirmatory": False},
}
TASK_FAMILY = {t: f for f, spec in FAMILIES.items() for t in spec["tasks"]}
PUSH_EXCLUDED_CELL = ("SAC", "push", 11)
MODES = ("calibrate", "collect-diagnosis", "benchmark")
MANIFEST_KEYS = ("host_name", "cell_dir", "method", "task", "train_seed", "seed_profile")
OBSERVER_COLUMNS = ("push_mass_detection_step", "push_friction_detection_step", "arm_detection_step",
                    "payload_detection_step", "pick_friction_detection_step", "switch_detection_step")
PROD_COLUMNS = ("task", "shift_severity", "steps", "final_error_m",       # also read by the reused row fields
                "controller", "shift_type", "seed", "shift_step", "shift_applied", "success", "detected_shift",
                "detection_step", "false_alarm", "dominant_diagnosis", "diagnosis_correct", "recoveries",
                "model_detector_confirmed", "model_detection_step", "model_detection_source") + OBSERVER_COLUMNS
# Read when present (the frozen V5 writes it; it is not in the contract §8 list): a push-object confirmation step.
OPTIONAL_OBSERVER_COLUMNS = ("push_object_detection_step",)
PUSH_REQUIRED_COLUMNS = ("push_object_detection_step",)     # required for push cells (detecting source, v2)
# Only a real generic confirmation sets model_detection_source (frozen V5 lines 3231-3233); a model_detection_step
# filled by the push-object detector (lines 3237-3241) carries "unknown" or "none" (lines 5114-5117).
GENERIC_MODEL_SOURCES = ("legacy", "conditional", "both")

# S3-10 labels (draft 4 text; draft 6 adds the R-a phrase to P5-main).
LABEL_COMMON = ("Five-method P5 (Stage 3), V5 canonical Option C (bundle 4533b08d...), severe, episode-level diagnosis, "
                "ideal simulated sensors")
LABEL_MAIN = (LABEL_COMMON + ", disturbance 0.008, c-4 within-host; method confounded with host; confirmatory within "
              "method only; D-REC R-a: recoveries observed in evaluation episodes only")
LABEL_PUSH = (LABEL_COMMON + ", disturbance 0.0 (all modes), exploratory, configuration chosen after pilot outcomes "
              "(see disclosure), not comparable with P5-main, c-4 within-host; method confounded with host")
LABEL_EXPLORATORY = "exploratory"
LABEL_BETWEEN = "method confounded with host (one c-4 host per method)"
# Owner decision (draft 7): the signed A1 text, verbatim (A1_OWNER_APPROVAL_RECORD.md:53; A1 v2-6), on every section.
A1_LABEL = "STAGE 1 R2 CERTIFIED (academic route A1; LQ-3 campaign not performed)"
PUSH_DISCLOSURE = (   # S3-6.3, verbatim
    "0.008 failed the frozen calibration rule (hosts 5, 6; 12 and 30 episodes).",
    "PC-1 gave 4/4 detections before injection and 1/1 false alarm.",
    "PC-2 (0.0 in all modes) was chosen after PC-1, using v5 detection outcomes (DC-2 to DC-4) on SAC × push × 11, "
    "a cell of this family.",
    "Friction detection in that pilot came at step 268 of 272.",
)
R_A_LIMIT = (         # S3-8.3, limit stated in the report
    "The frozen code disables recovery for switch and push in every mode (hybrid_residual_rl_v2.py:175: recovery is "
    "enabled only for pick_and_place). R-a, and the earlier rule, therefore cannot fire for these tasks. "
    "STOPPED_RECOVERY and the sensitivity analysis (S3-6.5) are expected to be empty, and the check is kept only as a "
    "tripwire.",
    "The frozen code records recoveries only in the benchmark rows.",
    "R-a therefore detects recoveries in evaluation only. It does not detect recoveries during calibration or "
    "diagnosis collection, and it is not equivalent to monitoring all modes.",
    "A cell whose calibration or collection used recoveries is not identified by R-a.",
)
POOLING = "none: no pooling across P5-main and P5-push, nor with the pilot, the historical V5 or the Stage 2 P4 rows"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise AnalysisRefused(f"cannot read {path}: {e}") from None


def expected_cells() -> list[tuple[str, str, int]]:
    return [(m, t, s) for m in METHODS for t in TASKS for s in TRAIN_SEEDS]


def check_manifest(entries: Any) -> list[dict]:
    """Contract §8 input: refuse anything but a list of production cells; refuse unlisted cell folders."""
    if not isinstance(entries, list) or not entries:
        raise AnalysisRefused("the production manifest must be a non-empty JSON list")
    out, seen, dirs, root_host = [], set(), set(), {}
    for e in entries:
        if not isinstance(e, dict) or any(k not in e for k in MANIFEST_KEYS):
            raise AnalysisRefused(f"manifest entry lacks {MANIFEST_KEYS}: {e!r}")
        if e["seed_profile"] != "production":
            raise AnalysisRefused(f"seed_profile {e['seed_profile']!r} is not 'production' (smoke and pilot refused)")
        if e["method"] not in METHODS or e["task"] not in TASKS or e["train_seed"] not in TRAIN_SEEDS:
            raise AnalysisRefused(f"manifest cell outside the 45 cells: {e!r}")
        key = (e["method"], e["task"], int(e["train_seed"]))
        d = Path(e["cell_dir"]).resolve()
        if not d.is_dir() or d.parent.name != "cells" or not re.fullmatch(r"C-\d\d", d.name):
            raise AnalysisRefused(f"cell_dir is not <run root>/cells/C-kk: {d}")
        if key in seen or d in dirs:
            raise AnalysisRefused(f"cell listed twice: {key} {d}")
        root = d.parent.parent
        if root_host.setdefault(root, e["host_name"]) != e["host_name"]:
            raise AnalysisRefused(f"run root {root} listed under two host names")
        seen.add(key)
        dirs.add(d)
        out.append({**e, "key": key, "cell_dir": d, "run_root": root})
    for root in root_host:
        for child in (root / "cells").iterdir():
            if child.resolve() not in dirs:
                raise AnalysisRefused(f"folder not listed in the production manifest: {child}")
    return out


def load_production_rows(path: Path, key: tuple[str, str, int]) -> list[dict]:
    method, task, train_seed = key
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in PROD_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise AnalysisRefused(f"{path}: missing columns {missing}")
        if task == "push" and any(c not in reader.fieldnames for c in PUSH_REQUIRED_COLUMNS):
            raise AnalysisRefused(f"{path}: push cell without {PUSH_REQUIRED_COLUMNS} (detecting source, v2)")
        observer_cols = OBSERVER_COLUMNS + tuple(c for c in OPTIONAL_OBSERVER_COLUMNS if c in reader.fieldnames)
        for r in reader:
            if r["task"] != task:
                raise AnalysisRefused(f"{path}: row task {r['task']} != cell task {task}")
            if r["controller"] not in CONTROLLERS or r["shift_type"] not in CLASSES:
                raise AnalysisRefused(f"{path}: unexpected controller/shift {r['controller']}/{r['shift_type']}")
            if r["shift_severity"] != SEVERITY:
                raise AnalysisRefused(f"{path}: severity {r['shift_severity']} != pre-registered {SEVERITY}")
            seed = int(r["seed"])
            if seed not in PRODUCTION_BENCHMARK_SEEDS:
                raise AnalysisRefused(f"{path}: seed {seed} is not in the exact production benchmark seed set")
            if seed not in PLANNED_SEEDS_BY_SHIFT[r["shift_type"]]:
                raise AnalysisRefused(f"{path}: seed {seed} is not in the {r['shift_type']} block")
            rows.append({"method": method, "task": task, "train_seed": train_seed, "controller": r["controller"],
                         "shift_type": r["shift_type"], "seed": seed, "shift_applied": _bool(r["shift_applied"]),
                         "shift_step": _opt_int(r["shift_step"]), "detection_step": _opt_int(r["detection_step"]),
                         "diagnosis": r["dominant_diagnosis"].strip(), "success": int(_bool(r["success"])),
                         "steps": int(float(r["steps"])), "final_error_m": float(r["final_error_m"] or "nan"),
                         "recoveries": int(float(r["recoveries"])),
                         "model_detector_confirmed": _bool(r["model_detector_confirmed"]),
                         "model_detection_step": _opt_int(r["model_detection_step"]),
                         "model_detection_source": r["model_detection_source"].strip(),
                         "observers": {c: _opt_int(r[c]) for c in observer_cols}})
    return rows


LOOP_CELL_STATUS = ("COMPLETE", "STOPPED", "STOPPED_RECOVERY", "MISSING")
LOOP_SCOPES = ("OK", "CELL_STOP", "HOST_STOP", "NOT_STARTED")


def _loop_entry(run_root: Path, cell_name: str, host_name: str, key: tuple[str, str, int]) -> dict:
    """HOST_LOOP_RECORD.json, keys fixed by contract §10 C9: {"host_name", "loop_start_utc", "t_deadline_epoch",
    "host_status", "cells": [{"cell", "method", "task", "train_seed", "start_utc", "end_utc", "exit_code",
    "wrapper_status", "scope", "reason", "status"}]}. Every cell of the host is listed (never started: scope
    NOT_STARTED, status MISSING), so a listed cell without an entry is refused."""
    rec = _read_json(run_root / "HOST_LOOP_RECORD.json")
    if not isinstance(rec, dict) or not isinstance(rec.get("cells"), list):
        raise AnalysisRefused(f"{run_root}/HOST_LOOP_RECORD.json has no 'cells' list")
    if rec.get("host_name") != host_name or rec.get("host_status") not in ("COMPLETE", "HOST_STOP"):
        raise AnalysisRefused(f"{run_root}/HOST_LOOP_RECORD.json: host_name {rec.get('host_name')!r} / host_status "
                              f"{rec.get('host_status')!r} do not match the manifest host {host_name!r}")
    hits = [c for c in rec["cells"] if isinstance(c, dict) and c.get("cell") == cell_name]
    if len(hits) != 1:
        raise AnalysisRefused(f"{cell_name} appears {len(hits)} times in HOST_LOOP_RECORD.json (exactly 1 required)")
    e = hits[0]
    if (e.get("method"), e.get("task"), e.get("train_seed")) != key:
        raise AnalysisRefused(f"{cell_name}: HOST_LOOP_RECORD cell {e.get('method')}/{e.get('task')}/"
                              f"{e.get('train_seed')} != manifest {key}")
    if e.get("status") not in LOOP_CELL_STATUS or e.get("scope") not in LOOP_SCOPES:
        raise AnalysisRefused(f"{cell_name}: HOST_LOOP_RECORD status/scope {e.get('status')!r}/{e.get('scope')!r}")
    if (e["scope"] == "NOT_STARTED") != (e["status"] == "MISSING"):
        raise AnalysisRefused(f"{cell_name}: scope NOT_STARTED and status MISSING must go together")
    if e["status"] in ("COMPLETE", "STOPPED_RECOVERY") and e.get("exit_code") != 0:
        raise AnalysisRefused(f"{cell_name}: status {e['status']} with exit code {e.get('exit_code')!r}")
    if e["status"] == "COMPLETE" and e["scope"] != "OK":
        raise AnalysisRefused(f"{cell_name}: status COMPLETE with scope {e['scope']}")
    if e["status"] == "STOPPED" and e.get("exit_code") == 0 and e["scope"] == "OK":
        raise AnalysisRefused(f"{cell_name}: status STOPPED with exit code 0 and scope OK")
    return e


def collect_cell(entry: Mapping[str, Any]) -> tuple[dict, list[dict]]:
    """Status of one listed cell (COMPLETE, STOPPED_RECOVERY, STOPPED, MISSING) and its benchmark rows.
    ``cell_dir`` is <run root>/cells/C-kk; its outputs are in cells/C-kk/cell and RECOVERY_TRIPWIRE.json in
    cells/C-kk (contract §3, §7, §10 C3, C9). The loop's status is cross-checked with the tripwire and the rows."""
    key, d = entry["key"], entry["cell_dir"]
    base = {"cell": list(key), "host_name": entry["host_name"], "cell_dir": d.name}
    loop = _loop_entry(entry["run_root"], d.name, entry["host_name"], key)
    if loop["status"] in ("MISSING", "STOPPED"):
        return {**base, "status": loop["status"], "exit_code": loop.get("exit_code"), "scope": loop["scope"],
                "reason": f"{loop.get('wrapper_status')}: {loop.get('reason')}"}, []
    out_dir = d / "cell"                      # contract §10 C3: the p5_root of the cell
    summary = _read_json(out_dir / "CELL_SUMMARY.json")
    if summary.get("status") != "COMPLETE":
        raise AnalysisRefused(f"{d}: exit 0 but CELL_SUMMARY status {summary.get('status')!r}")
    if summary.get("seed_profile") != "production":
        raise AnalysisRefused(f"{d}: CELL_SUMMARY seed_profile {summary.get('seed_profile')!r} is not 'production'")
    c = summary.get("cell") or {}
    if (c.get("method"), c.get("task"), c.get("train_seed")) != key:
        raise AnalysisRefused(f"{d}: CELL_SUMMARY cell {c} != manifest {key}")
    family_value = FAMILIES[TASK_FAMILY[key[1]]]["disturbance"]
    dbm = summary.get("disturbance_by_mode") or {}
    for mode in MODES:
        v = dbm.get(mode) or {}
        if v.get("value") != family_value or not int(v.get("environments") or 0) > 0:
            raise AnalysisRefused(f"{d}: disturbance {mode}={v} differs from the family value {family_value} "
                                  "(mixed disturbance within a family)")
    found = [p for p in out_dir.rglob("episodes.csv") if p.parent.name == "benchmark"]
    if len(found) != 1:
        raise AnalysisRefused(f"{d}: expected exactly one benchmark/episodes.csv, found {len(found)}")
    if _sha256(found[0]) != summary.get("episodes_csv_sha256"):
        raise AnalysisRefused(f"{found[0]}: SHA-256 differs from CELL_SUMMARY")
    rows = load_production_rows(found[0], key)
    got = [(r["controller"], r["shift_type"], r["seed"]) for r in rows]
    if len(got) != len(FULL_GRID) or set(got) != FULL_GRID:     # r8 review MAJOR-1: no silent reduction
        raise AnalysisRefused(f"{found[0]}: benchmark rows are not exactly controllers x planned (shift, seed) "
                              f"({len(got)} rows, {len(set(got))} distinct, {len(FULL_GRID)} planned)")
    tripwire = "NONE_OBSERVED"
    if key[1] in ("switch", "push"):
        trip = _read_json(d / "RECOVERY_TRIPWIRE.json")
        observed = sum(r["recoveries"] for r in rows)
        if trip.get("task") != key[1] or trip.get("status") not in ("NONE_OBSERVED", "RECOVERY_OBSERVED") \
                or trip.get("recoveries_total") != observed \
                or (trip.get("status") == "RECOVERY_OBSERVED") != (observed > 0):
            raise AnalysisRefused(f"{d}: RECOVERY_TRIPWIRE.json {trip} inconsistent with benchmark rows "
                                  f"(recoveries {observed})")
        tripwire = trip["status"]
    if (loop["status"] == "STOPPED_RECOVERY") != (tripwire == "RECOVERY_OBSERVED"):
        raise AnalysisRefused(f"{d}: HOST_LOOP_RECORD status {loop['status']} but tripwire {tripwire}")
    out = {**base, "status": loop["status"], "exit_code": 0, "scope": loop["scope"]}
    if loop["status"] == "STOPPED_RECOVERY":
        out["reason"] = "R-a: recoveries > 0 in benchmark rows (kept for the S3-6.5 sensitivity analysis only)"
    return out, rows


def cluster_bootstrap_diff(cell_pairs: list[list[tuple[int, int]]], reps: int = BOOTSTRAP_REPS,
                           seed: int = BOOTSTRAP_SEED) -> tuple[float, float] | None:
    """Owner decision (draft 8): no-shift cost CI resampled at the CELL level. ``cell_pairs`` holds each included
    cell's normal (v5, v4) pairs, in the sorted order of the cell ids. Each replicate draws len(cell_pairs) cells with
    replacement, pools their pairs and takes the mean v5 - v4 success difference. Generator: Python's
    ``random.Random(seed)`` (the same deterministic generator as ``bootstrap_diff``), one ``randrange`` per draw.
    Percentile 95% CI with the same indices as ``bootstrap_diff``."""
    if not cell_pairs:
        return None
    stats = [(sum(x - y for x, y in c), len(c)) for c in cell_pairs]
    if any(n == 0 for _, n in stats):
        raise AnalysisRefused("a resampled cell has no normal pairs")
    rng = random.Random(seed)
    k = len(stats)
    diffs = []
    for _ in range(reps):
        s = n = 0
        for _ in range(k):
            a, b = stats[rng.randrange(k)]
            s += a
            n += b
        diffs.append(s / n)
    diffs.sort()
    return (diffs[int(0.025 * reps)], diffs[int(0.975 * reps) - 1])


NONINF_SHOWN = "non_inferiority_shown"
NONINF_NOT_SHOWN = "non_inferiority_not_shown"
NONINF_NOT_TESTED = "not_tested (D-MINCELLS not met)"
FEW_CELLS = 3


def no_shift_verdict(ci: tuple[float, float] | None, tested: bool, margin: float) -> str:
    """Owner instruction: exactly three verdicts. A lower bound below -margin means only that non-inferiority was
    not shown; nothing in the output states that v5 was shown to be worse."""
    if not tested or ci is None:
        return NONINF_NOT_TESTED
    return NONINF_SHOWN if ci[0] >= -margin else NONINF_NOT_SHOWN


def bootstrap_limitation_note(cells: int) -> str:
    return (f"cell-level bootstrap over {cells} cell(s): with very few cells the interval is unreliable; the "
            "software tests on synthetic data do not establish the statistical coverage of this interval")


def check_cell_complete(key: tuple, rows: list[Mapping[str, Any]]) -> None:
    """Owner decision (draft 7, item 2): any planned episode that did not run, or any extra or duplicate episode, is
    refused; nothing is imputed and nothing is dropped silently."""
    got = [(r["controller"], r["shift_type"], r["seed"]) for r in rows]
    if len(got) != len(FULL_GRID) or set(got) != FULL_GRID:
        raise AnalysisRefused(f"cell {key}: benchmark episodes are not exactly the planned grid "
                              f"({len(got)} rows, {len(set(got))} distinct, {len(FULL_GRID)} planned)")


def sensitivity_shift_pairs(rows: list[Mapping[str, Any]]) -> tuple[list[tuple[int, int]], dict[str, int]]:
    """S3-6.5 as decided by the owner for draft 7, for one STOPPED_RECOVERY cell: every v5 shifted benchmark episode
    with recoveries > 0 counts as a failure; everything else (v4, normal, v5 without recoveries) as observed.
    Pairing is exactly as in the primary analysis (unpaired or duplicate episodes are refused)."""
    n = Counter()
    adjusted = []
    for r in rows:
        if r["controller"] == "v5" and r["shift_type"] != "normal" and r["recoveries"] > 0:
            n["v5_recoveries_counted_as_failure"] += 1
            r = {**r, "success": 0}
        adjusted.append(r)
    return paired(adjusted, "v5", "v4", lambda s: s != "normal"), dict(n)


MODEL_DETECTOR = "model_detection_step"


def first_detectors(r: Mapping[str, Any]) -> list[str]:
    """Detecting source (owner decision, draft 7; DETECTING_SOURCE_DEFINITION_VERIFIED_v2.md): the detector(s) whose
    first confirmation step equals the episode's detection_step (the step the monitor first entered SHIFT). The
    generic model detector is credited only when model_detection_source is legacy, conditional or both. Ties are
    all listed; an empty list means the alarm is unattributed."""
    d = r["detection_step"]
    if d is None:
        return []
    order = (MODEL_DETECTOR,) + OBSERVER_COLUMNS + OPTIONAL_OBSERVER_COLUMNS
    model = r["model_detection_step"] if r["model_detection_source"] in GENERIC_MODEL_SOURCES else None
    steps = {**r["observers"], MODEL_DETECTOR: model}
    return [k for k in order if k in steps and steps[k] is not None and steps[k] == d]


def _source(first: list[str]) -> str:
    model, phys = MODEL_DETECTOR in first, any(k != MODEL_DETECTOR for k in first)
    return ("model_and_physical_same_step" if model and phys else "model" if model else
            "physical" if phys else "unattributed")


def detecting_source(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Per episode with a detection: the detector(s) that confirmed the alarm, grouped by the episode's role (P5
    detection definition). ``first_detector`` counts every detector in that set; ``simultaneous_first`` counts
    episodes with more than one; ``source["unattributed"]`` counts alarms no detector step matches."""
    out: dict[str, Any] = {}
    for r in rows:
        if r["detection_step"] is None:
            continue
        lab = label(r)
        grp = ("false_alarm_normal" if lab == "normal" else "not_injected" if lab == "NOT_INJECTED" else
               "detected_after_injection" if r["detection_step"] >= r["shift_step"] else "detected_before_injection")
        g = out.setdefault(grp, {"episodes": 0, "source": Counter(), "first_detector": Counter(),
                                 "simultaneous_first": 0, "model_detection_source": Counter()})
        first = first_detectors(r)
        g["episodes"] += 1
        g["source"][_source(first)] += 1
        g["first_detector"].update(first)
        g["simultaneous_first"] += len(first) > 1
        if MODEL_DETECTOR in first:
            g["model_detection_source"][r["model_detection_source"]] += 1
    return {k: {kk: (dict(vv) if isinstance(vv, Counter) else vv) for kk, vv in v.items()} for k, v in out.items()}


def family_report(family: str, statuses: Mapping[tuple, Mapping[str, Any]], rows_by_cell: Mapping[tuple, list],
                  hosts: Mapping[tuple, str], *, sensitivity: bool, exclude: tuple = (),
                  reps: int = BOOTSTRAP_REPS, margin: float = NONINFERIORITY_MARGIN) -> dict[str, Any]:
    spec = FAMILIES[family]
    tasks = spec["tasks"]
    cells_in = [k for k in expected_cells() if k[1] in tasks and k not in exclude]
    kept = ("COMPLETE", "STOPPED_RECOVERY") if sensitivity else ("COMPLETE",)
    used = [k for k in cells_in if statuses[k]["status"] in kept]
    for k in used:
        check_cell_complete(k, rows_by_cell[k])
    recovery_cells = [k for k in cells_in if statuses[k]["status"] == "STOPPED_RECOVERY"]
    methods, pvals, between = {}, {}, []
    for m in METHODS:
        mcells = [k for k in used if k[0] == m]
        counts = {t: sum(1 for k in mcells if k[1] == t) for t in tasks}
        listed = {t: sum(1 for k in cells_in if k[0] == m and k[1] == t) for t in tasks}
        # D-MINCELLS: >= 2 of 3 per task; owner decision (draft 7): with a cell excluded (SAC x push x 11), every
        # remaining cell of that method and task must have completed.
        required = {t: MINCELLS if listed[t] == len(TRAIN_SEEDS) else listed[t] for t in tasks}
        tested = all(listed[t] > 0 and counts[t] >= required[t] for t in tasks)
        shift_pairs, normal_pairs, adjust = [], [], Counter()
        normal_by_cell = []                   # cell-level bootstrap, cells in sorted id order
        for k in mcells:
            if statuses[k]["status"] == "STOPPED_RECOVERY":
                p, n = sensitivity_shift_pairs(rows_by_cell[k])
                shift_pairs += p
                adjust.update(n)
            else:
                shift_pairs += paired(rows_by_cell[k], "v5", "v4", lambda s: s != "normal")
        for k in sorted(mcells):
            cp = paired(rows_by_cell[k], "v5", "v4", lambda s: s == "normal")
            normal_by_cell.append(cp)
            normal_pairs += cp
        b = sum(1 for x, y in shift_pairs if x == 1 and y == 0)
        c = sum(1 for x, y in shift_pairs if x == 0 and y == 1)
        ci = cluster_bootstrap_diff(normal_by_cell, reps=reps, seed=BOOTSTRAP_SEED)
        contrast = {"shift_pairs": len(shift_pairs), "normal_pairs": len(normal_pairs),
                    "v5_only_success": b, "v4_only_success": c, "mcnemar_b": b, "mcnemar_c": c,
                    "v5_success_under_shift": sum(x for x, _ in shift_pairs) / len(shift_pairs) if shift_pairs else None,
                    "v4_success_under_shift": sum(y for _, y in shift_pairs) / len(shift_pairs) if shift_pairs else None,
                    "tested": tested, "mcnemar_p": None, "mcnemar_p_holm": None,
                    "p_value_label": ("confirmatory" if spec["confirmatory"] else LABEL_EXPLORATORY) if tested else None,
                    "descriptive_only": None if tested else
                    f"descriptive only (D-MINCELLS): completed cells per task {counts}, required {required}; "
                    "not tested (enters Holm with p = 1)"}
        if sensitivity:
            contrast["sensitivity_adjustments"] = dict(adjust)
        pvals[m] = 1.0                         # owner decision (draft 7): an untested method enters Holm with p = 1
        if tested:
            contrast["mcnemar_p"] = pvals[m] = mcnemar_exact(b, c)
        v5rows = [r for k in mcells for r in rows_by_cell[k] if r["controller"] == "v5"]
        det, dia = detection_metrics(v5rows), diagnosis_metrics(v5rows)
        methods[m] = {
            "cells_completed_per_task": counts, "cells_in_family_per_task": listed,
            "cells_used": [list(k) for k in mcells], "primary_contrast_v5_vs_v4": contrast,
            "no_shift_cost": {"normal_pairs": len(normal_pairs),
                              "normal_diff_v5_minus_v4": (sum(x - y for x, y in normal_pairs) / len(normal_pairs))
                              if normal_pairs else None,
                              "normal_diff_ci95": ci, "margin": margin,
                              "bootstrap": {"unit": "cell", "cells_resampled": len(normal_by_cell), "reps": reps,
                                            "rng": f"Python random.Random({BOOTSTRAP_SEED})",
                                            "ci": "percentile 95%"},
                              "verdict": no_shift_verdict(ci, tested, margin),
                              "few_cells": len(normal_by_cell) <= FEW_CELLS,
                              "limitation_note": bootstrap_limitation_note(len(normal_by_cell))},
            "secondary_v5": {"detection": det, "diagnosis": dia, "detecting_source": detecting_source(v5rows),
                             "by_task": {t: {"detection": detection_metrics(r for r in v5rows if r["task"] == t),
                                             "diagnosis": diagnosis_metrics(r for r in v5rows if r["task"] == t)}
                                         for t in tasks}},
        }
        between.append({"method": m, "host_names": sorted({hosts[k] for k in mcells}), "cells_used": len(mcells),
                        "v5_success_under_shift": contrast["v5_success_under_shift"],
                        "v4_success_under_shift": contrast["v4_success_under_shift"],
                        "v5_detection_rate": det["detection_rate"],
                        "v5_false_alarm_normal_rate": det["false_alarm_normal_rate"],
                        "v5_diagnosis_accuracy": dia["accuracy"]})
    for m, p in holm(pvals).items():          # always the pre-specified family of 5 methods, per family/variant
        if methods[m]["primary_contrast_v5_vs_v4"]["tested"]:
            methods[m]["primary_contrast_v5_vs_v4"]["mcnemar_p_holm"] = p
    return {"a1_label": A1_LABEL, "family": family, "label": LABEL_MAIN if family == "P5-main" else LABEL_PUSH,
            "confirmatory": spec["confirmatory"], "disturbance": spec["disturbance"], "tasks": list(tasks),
            "version": "sensitivity_D_REC (S3-6.5)" if sensitivity else "primary",
            "excluded_cells": [list(k) for k in exclude],
            "n_cells_included": len(used), "cells_included": [list(k) for k in used],
            "n_stopped_recovery_cells": len(recovery_cells),
            "stopped_recovery_cells": [list(k) for k in recovery_cells],
            "stopped_recovery_handling": ("kept; v5 shifted episodes with recoveries > 0 count as failures"
                                          if sensitivity else "excluded"),
            "holm_m": len(pvals), "holm_note": "Holm over the 5 pre-specified methods; untested methods enter with p = 1", "methods": methods,
            "between_methods_descriptive": {"label": LABEL_BETWEEN, "a1_label": A1_LABEL, "table": between,
                                            "note": "descriptive only: no test, no ranking"}}


def analyse_production(statuses: Mapping[tuple, Mapping[str, Any]], rows_by_cell: Mapping[tuple, list],
                       hosts: Mapping[tuple, str], *, reps: int = BOOTSTRAP_REPS) -> dict[str, Any]:
    def both(family, exclude=()):
        return {v: family_report(family, statuses, rows_by_cell, hosts, sensitivity=(v != "primary"),
                                 exclude=exclude, reps=reps) for v in ("primary", "sensitivity_D_REC")}
    stopped_rec = [list(k) for k in expected_cells() if statuses[k]["status"] == "STOPPED_RECOVERY"]
    return {
        "schema": "p5_production_analysis_v1", "unit": "episode", "pooling": POOLING,
        "a1_label": A1_LABEL,
        "labels": {"A1": A1_LABEL, "P5-main": LABEL_MAIN, "P5-push": LABEL_PUSH, "between_methods": LABEL_BETWEEN},
        "cells": [statuses[k] for k in expected_cells()],
        "stopped_or_missing_cells": [statuses[k] for k in expected_cells() if statuses[k]["status"] != "COMPLETE"],
        "P5-main": both("P5-main"),
        "P5-push": {"label": LABEL_PUSH, "a1_label": A1_LABEL, "disclosure": list(PUSH_DISCLOSURE), "all_cells": both("P5-push"),
                    "excluding_SAC_push_11": both("P5-push", (PUSH_EXCLUDED_CELL,))},
        "D_REC_R_a": {"a1_label": A1_LABEL, "limit": list(R_A_LIMIT), "stopped_recovery_cells": stopped_rec,
                      "note": "expected empty; when empty the sensitivity version equals the primary version"},
    }


def check_loop_cells_listed(entries: list[Mapping[str, Any]]) -> None:
    """Review MINOR-D: every HOST_LOOP_RECORD cell that is not MISSING must be a folder listed in the manifest."""
    listed: dict[Path, set[str]] = {}
    for e in entries:
        listed.setdefault(e["run_root"], set()).add(e["cell_dir"].name)
    for root, names in listed.items():
        rec = _read_json(root / "HOST_LOOP_RECORD.json")
        for c in (rec.get("cells") if isinstance(rec, dict) and isinstance(rec.get("cells"), list) else []):
            if isinstance(c, dict) and c.get("status") != "MISSING" and c.get("cell") not in names:
                raise AnalysisRefused(f"{root}/HOST_LOOP_RECORD.json: cell {c.get('cell')!r} with status "
                                      f"{c.get('status')!r} is not listed in the production manifest")


def collect_production(manifest: Any) -> tuple[dict, dict, dict]:
    entries = check_manifest(manifest)
    check_loop_cells_listed(entries)
    statuses, rows_by_cell, hosts = {}, {}, {}
    for e in entries:
        statuses[e["key"]], rows_by_cell[e["key"]] = collect_cell(e)
        hosts[e["key"]] = e["host_name"]
    for k in expected_cells():
        if k not in statuses:
            statuses[k] = {"cell": list(k), "host_name": None, "cell_dir": None, "status": "MISSING",
                           "reason": "not listed in the production manifest"}
            rows_by_cell[k] = []
    return statuses, rows_by_cell, hosts


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - CLI wrapper
    import argparse
    ap = argparse.ArgumentParser(description="P5 production analysis (Stage 3 drafts 6-8, S3-6) over a production manifest")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"REFUSED: output {a.out} exists; it is never overwritten")
        return 2
    try:
        statuses, rows_by_cell, hosts = collect_production(_read_json(a.manifest))
        report = analyse_production(statuses, rows_by_cell, hosts)
    except AnalysisRefused as e:
        print(f"REFUSED: {e}")
        return 2
    with open(a.out, "x", encoding="utf-8") as f:   # never overwrite
        json.dump(report, f, indent=1)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
