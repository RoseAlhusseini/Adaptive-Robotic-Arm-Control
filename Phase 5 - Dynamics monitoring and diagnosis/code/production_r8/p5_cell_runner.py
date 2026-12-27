"""Phase 5 per-cell recalibration + evaluation runner (spec 06 §4; P5 prep item 6). CANDIDATE, NOT APPROVED.

Commands
  plan          validate a cell config, compute the seed plan and ceilings, list every BLOCKED item. No imports
                of the bundle, no simulation.
  verify-inputs hash the pinned inputs (bundle, Stage 2 V3b ensemble, V4 thresholds, policies). No unpickling.
  run           refused unless: a signed Stage 3 amendment hash, a G-R1 record with an allowed verdict, a dated
                approval record hash, and every P1-P4 input are pinned and verified, AND the flag
                --approved-p5-cell-execution is given. Never exercised against the real bundle in preparation.

Order inside ``run`` (frozen code paths only; spec 06 §4.3):
  calibrate (v5.SEED override) -> collect-diagnosis (override) -> train-diagnoser (v5.SEED == 0)
  -> freeze manifest of calibration/dataset/diagnoser -> benchmark at the pre-registered severity (override).
Guards: seed sidecar equals the plan per mode; evaluation seeds disjoint from calibration/diagnosis seeds;
calibration schema 3 with the task's observers enabled; RF train/test hold all 5 classes (the frozen code
refuses otherwise; that refusal is not caught); the Stage 2 cell tree is byte-identical before and after;
nothing is written outside the fresh P5 root; outputs are never overwritten (fresh root, exclusive files).
Stop rule: the first exception, guard failure or ceiling breach stops the cell; no retry is written.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

HERE = Path(__file__).resolve().parent


def _tool(name: str):
    """r3c (R5): load a sibling tool from its source bytes only; a cached .pyc is never consulted or executed."""
    import types
    p = HERE / f"{name}.py"
    mod = types.ModuleType(f"p5tool_{name}")
    mod.__file__ = str(p)
    sys.modules[mod.__name__] = mod
    exec(compile(p.read_bytes(), str(p), "exec"), mod.__dict__)
    return mod


seed_plan = _tool("p5_seed_plan")
roots = _tool("p5_roots")
wiring = _tool("p5_wiring")
threads = _tool("p5_threads")

# Code-review gates (owner instruction 2026-12-19: the pilot approval must not enable production).
# Each is set to True only in a reviewed, re-hashed copy whose SHA-256 the matching approval cites.
PILOT_WIRING_REVIEWED = False        # permits kind == "pilot" only
PRODUCTION_SMOKE_REVIEWED = False    # r8: permits kind == "production" with seed_profile "smoke" only (smoke copy)
PRODUCTION_WIRING_REVIEWED = True   # permits kind == "production"; separate, later approval


def review_gate(cfg: Mapping[str, Any]) -> None:
    """r8 (contract §1.3, review 2 blockers 2 and 3): keyed on kind and seed_profile; a copy carries exactly one flag."""
    if sum(bool(f) for f in (PILOT_WIRING_REVIEWED, PRODUCTION_SMOKE_REVIEWED, PRODUCTION_WIRING_REVIEWED)) > 1:
        raise CellRefused("more than one review flag is True: a reviewed copy carries exactly one flag")
    kind = cfg.get("kind")
    if kind == "pilot":
        if not PILOT_WIRING_REVIEWED:
            raise CellRefused("pilot wiring not yet code-reviewed (PILOT_WIRING_REVIEWED is False)")
    elif kind == "production":
        profile = cfg.get("seed_profile")
        if profile == "smoke":
            if not PRODUCTION_SMOKE_REVIEWED:
                raise CellRefused("production smoke not yet code-reviewed (PRODUCTION_SMOKE_REVIEWED is False)")
        elif profile == "production":
            if not PRODUCTION_WIRING_REVIEWED:
                raise CellRefused("production wiring not yet code-reviewed (PRODUCTION_WIRING_REVIEWED is False)")
        else:
            raise CellRefused(f"production config with unknown seed_profile {profile!r}")
    else:
        raise CellRefused(f"unknown run kind {kind!r}")

PENDING = "PENDING"
FILL_AT_HOST = "FILL_AT_HOST"   # r8 (contract §2): a template slot the host fill step writes; treated as PENDING
TASK_HORIZON = {"pick_and_place": 900, "push": 600, "switch": 600}
REQUIRED_OBSERVERS = {  # historical canonical calibrations (bundle runs/, read as JSON) have these enabled
    "pick_and_place": ("payload_observer_calibration", "pick_friction_observer_calibration", "arm_observer_calibration"),
    "push": ("arm_observer_calibration", "push_object_calibration", "push_mass_calibration", "push_friction_calibration"),
    "switch": ("switch_observer_calibration", "arm_observer_calibration"),
}
CALIBRATION_SCHEMA = 3
ALLOWED_SEVERITY = ("severe", "moderate")
# E-2 smoke profile (PA-1.2 v6): the smallest run that exercises every mode with the frozen code's coded minimums
# (tools/p5_frozen_minimums.py): calibrate 8 = arm observer needs >= 8 nominal episodes
# (check at v5_switch_arm_observer.py:19-20; P-0 attempt 2 stopped on calibrate 1); collect 6 per type = 2 episodes per
# (scenario, severity) stratum x 3 severities (hybrid_residual_rl_v5_dynamics_shift.py:3791); benchmark >= 1.
SMOKE_EPISODES = {"calibrate": 8, "collect-diagnosis": 6, "benchmark": 1}
OWNER_OPTION = "B_override_0.008"
TRANSPARENCY_OPTIONS = ("A_frozen_0.0", "T_override_0.0")
MODES = ("calibrate", "collect-diagnosis", "train-diagnoser", "benchmark")
PHASE_MODULES = ("hybrid_residual_rl_v2", "hybrid_residual_rl_v3b_counterfactual_tuned",
                 "hybrid_residual_rl_v4_event_triggered", "hybrid_residual_rl_v5_dynamics_shift", "pick_gate_frozen")


class CellRefused(RuntimeError):
    pass


class CalibrationRefused(CellRefused):
    """r8 (contract §4, review 2 blocker 1): check_calibration only; exit 4 CELL_REFUSED (cell-level, not host-level)."""


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_fingerprint(root: Path) -> str:
    rows = []
    for p in sorted(Path(root).rglob("*")):
        rel = p.relative_to(root).as_posix()
        rows.append((rel, sha256_file(p) if p.is_file() else "DIR"))
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def write_exclusive(path: Path, text: str) -> None:
    """Create a new file; refuse if it exists (outputs are never overwritten)."""
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


def _pending_paths(obj: Any, prefix: str = "") -> list[str]:
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += _pending_paths(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += _pending_paths(v, f"{prefix}[{i}]")
    elif obj == PENDING or obj == FILL_AT_HOST:
        out.append(prefix)
    return out


def relevant_pending(cfg: Mapping[str, Any]) -> list[str]:
    """PENDING fields that matter for this run: the non-applicable authorisation record and, on the laptop, the
    host gate are ignored; everything else counts."""
    skip = {"stage3_amendment"} if cfg.get("kind") == "pilot" else {"pilot_amendment"}
    if cfg.get("host") == "laptop":
        skip.add("gr1_host")
    return [p for p in _pending_paths(cfg) if p.split(".")[0].split("[")[0] not in skip]


def plan(cfg: Mapping[str, Any]) -> dict[str, Any]:
    cell = cfg["cell"]
    if cell["method"] not in ("PPO", "SAC", "A2C", "TD3", "DDPG") or cell["task"] not in TASK_HORIZON \
            or int(cell["train_seed"]) not in (11, 22, 33):
        raise CellRefused(f"unknown cell {cell}")
    kind = cfg["kind"]
    if cfg["severity"] not in ALLOWED_SEVERITY:
        raise CellRefused(f"severity {cfg['severity']} not pre-registered")
    if cfg["disturbance_option"] not in (*wiring.DISTURBANCE_OPTIONS, PENDING):
        raise CellRefused(f"unknown disturbance option {cfg['disturbance_option']!r}")
    if cfg["disturbance_option"] in wiring.CALIBRATE_FROZEN_OPTIONS and (cell["task"] != "push" or kind != "pilot"
                                                                         or cfg.get("profile", "standard") != "standard"):
        raise CellRefused("amendment PC-1 (calibrate at the frozen 0.0) applies to the standard pilot push probe only")
    if cfg["disturbance_option"] in wiring.ALL_FROZEN_OPTIONS and (cell["task"] != "push" or kind != "pilot"
                                                                     or cfg.get("profile", "standard") != "standard"):
        raise CellRefused("amendment PC-2 (frozen 0.0 in all modes) applies to the standard pilot push probe only")
    profile = cfg.get("profile", "standard")
    eps = cfg["episodes"]
    if profile not in ("standard", "smoke"):
        raise CellRefused(f"unknown profile {profile!r}")
    if profile == "smoke":
        if kind != "pilot" or dict(eps) != SMOKE_EPISODES:
            raise CellRefused(f"smoke profile requires kind 'pilot' and episodes {SMOKE_EPISODES}")
    elif cfg["disturbance_option"] in TRANSPARENCY_OPTIONS:
        raise CellRefused("options A and T are only for the P-0 transparency check (smoke profile); "
                          f"the owner's decision is {OWNER_OPTION}")
    if kind == "production" and cfg["disturbance_option"] != wiring.TASK_OPTION_PRODUCTION[cell["task"]]:
        raise CellRefused(f"production {cell['task']} requires disturbance option "
                          f"{wiring.TASK_OPTION_PRODUCTION[cell['task']]!r} (D-DIST), got {cfg['disturbance_option']!r}")
    if cfg["disturbance_option"] in wiring.PRODUCTION_FROZEN_OPTIONS and kind != "production":
        raise CellRefused("the production push option applies to production configs only")
    skind = seed_plan.seed_kind(cfg)                    # r8 (contract §1.1): the seed sub-range of this config
    seeds = {m: seed_plan.seeds_for(m, skind, int(eps[m])) for m in ("calibrate", "collect-diagnosis", "benchmark")}
    seed_plan.check_no_leakage(seeds["calibrate"] + seeds["collect-diagnosis"], seeds["benchmark"])
    h = TASK_HORIZON[cell["task"]]
    episodes_total = len(seeds["calibrate"]) + len(seeds["collect-diagnosis"]) + 4 * len(seeds["benchmark"])
    ceiling = episodes_total * h
    if ceiling > int(cfg["ceilings"]["env_steps"]):
        raise CellRefused(f"planned step ceiling {ceiling} exceeds the configured ceiling {cfg['ceilings']['env_steps']}")
    blocked = relevant_pending(cfg)
    extra = {"seed_profile": cfg["seed_profile"]} if kind == "production" else {}
    return {"cell": cell, "disturbance_option": cfg["disturbance_option"], "kind": kind, **extra, "severity": cfg["severity"], "episodes_total": episodes_total,
            "env_step_ceiling": ceiling, "seed_ranges": {m: [min(s), max(s), len(s)] for m, s in seeds.items()},
            "blocked_pending": blocked, "runnable": not blocked}


def frozen_code_dir_of(cfg: Mapping[str, Any]) -> Path:
    """r3: the frozen adapter directory is an explicit config value, checked against its pins (no default path)."""
    try:
        return wiring.check_frozen_code_dir(cfg.get("frozen_code_dir"))
    except wiring.WiringRefused as exc:
        raise CellRefused(str(exc)) from exc


def verify_inputs(cfg: Mapping[str, Any]) -> dict[str, str]:
    blocked = _pending_paths(cfg["inputs"])
    if blocked:
        raise CellRefused(f"inputs still PENDING: {blocked}")
    checked = {}
    for name, ref in cfg["inputs"].items():
        p = Path(ref.get("path") or ref.get("archive_path"))
        if not p.is_file() or sha256_file(p) != (ref.get("sha256") or ref.get("archive_sha256")):
            raise CellRefused(f"input {name} missing or differs from its pin: {p}")
        checked[name] = ref.get("sha256") or ref.get("archive_sha256")
    checked["frozen_code_dir"] = frozen_code_dir_of(cfg).as_posix()
    return checked


def _check_record(path: str, sha: str, allowed_status: tuple[str, ...], field: str) -> dict:
    p = Path(path)
    if not p.is_file() or sha256_file(p) != sha:
        raise CellRefused(f"record missing or differs from its pin: {p}")
    rec = json.loads(p.read_text(encoding="utf-8"))
    if rec.get(field) not in allowed_status:
        raise CellRefused(f"record {p} has {field}={rec.get(field)!r}, need one of {allowed_status}")
    return rec


SESSION_PRODUCED = "SESSION_PRODUCED"   # a G-R1 record written earlier in the same P-0 / c-4 session


def _gate_record(ref: Mapping[str, Any], allowed: tuple[str, ...], *, session_ok: bool) -> dict:
    """A pinned record, or (inside a session only) a record produced earlier in that session: it must exist and carry
    an allowed verdict; its hash is captured by the session manifest, and the session order enforces T1/T3."""
    if ref.get("sha256") == SESSION_PRODUCED:
        if not session_ok:
            raise CellRefused("a session-produced G-R1 record is accepted only for pilot runs inside a session")
        p = Path(ref["record_path"])
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CellRefused(f"session-produced G-R1 record missing or unreadable: {p}") from exc
        if rec.get("verdict") not in allowed:
            raise CellRefused(f"session-produced G-R1 record has verdict {rec.get('verdict')!r}")
        return rec
    return _check_record(ref["record_path"], ref["sha256"], allowed, "verdict")


def _malformed_is_refusal(fn: Callable[..., None]) -> Callable[..., None]:
    """r8 (review of parts 1-4, MINOR 1): a malformed config or record is a refusal (exit 2, host-level), not an error."""
    import functools

    @functools.wraps(fn)
    def checked(*a, **k):
        try:
            return fn(*a, **k)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise CellRefused(f"malformed config or record: {type(exc).__name__}: {exc}") from exc
    return checked


@_malformed_is_refusal
def preconditions(cfg: Mapping[str, Any], approved_flag: bool) -> None:
    if not approved_flag:
        raise CellRefused("run requires --approved-p5-cell-execution (dated owner approval)")
    plan(cfg)                                           # r8 (contract §2, review 2 blocker 3): run applies the plan() checks
    blocked = relevant_pending(cfg)
    if blocked:
        raise CellRefused(f"run refused, PENDING: {blocked}")
    # Pilot runs need the signed pilot-only amendment; production cells need the signed Stage 3 amendment.
    auth = "pilot_amendment" if cfg["kind"] == "pilot" else "stage3_amendment"
    auth_rec = _check_record(cfg[auth]["record_path"], cfg[auth]["sha256"], ("SIGNED",), "status")
    # Historical gate on the laptop: bit-exact, always required.
    session_ok = cfg["kind"] == "pilot"
    _gate_record(cfg["gr1_laptop"], ("PASS_BIT_EXACT",), session_ok=session_ok and cfg.get("host") == "laptop")
    if cfg["host"] not in ("laptop", "c-4"):
        raise CellRefused(f"unknown host {cfg['host']!r}")
    if cfg["kind"] == "production" and (cfg["host"] != "c-4" or cfg.get("within_host") is None):
        # r8 (D-HOST, contract §2): production runs only on c-4 under the within-host protocol, so the binding below applies
        raise CellRefused("production runs only on c-4 under the within-host protocol (within_host required)")
    if cfg["host"] == "c-4":
        host = cfg["gr1_host"]
        rec = _gate_record(host, ("PASS_BIT_EXACT", "NOT_REPLICATED"), session_ok=session_ok)
        within = cfg.get("within_host")
        if (within is None) != ("within_host_gate" not in host):
            raise CellRefused("within-host protocol fields are incomplete (within_host and gr1_host.within_host_gate go together)")
        if within is None and rec.get("stop_on_mismatch") is False:
            # r4c (B2): a full-replay G-R1 record exists only in the within-host protocol; its cells always need the protocol fields
            raise CellRefused("a full-replay G-R1 record is accepted only with the within-host protocol fields")
        if rec["verdict"] == "NOT_REPLICATED" and within is None:
            # NOT_REPLICATED stays NOT_REPLICATED; PA-1-D: continuing on c-4 only as the separately signed new experiment.
            raise CellRefused("G-R1-host NOT_REPLICATED: continuing on c-4 only under the signed within-host protocol")
        if within is not None:
            # r4b (F1, F2, F7): under the within-host protocol ALL of these hold whatever WH-1A's historical verdict is
            # (the historical verdict is recorded as is and never re-read).
            proto = within.get("protocol_sha256")
            if not isinstance(proto, str) or not wiring.HEX64.match(proto):
                raise CellRefused("within_host.protocol_sha256 missing or malformed")
            dec = host.get("not_replicated_decision")
            if not dec:
                raise CellRefused("within-host protocol: no signed continuation decision")
            d = _check_record(dec["record_path"], dec["sha256"], ("SIGNED",), "status")
            if d.get("decision") != "CONTINUE_ON_C4_AS_NEW_EXPERIMENT":
                raise CellRefused(f"prior decision does not allow continuing on c-4: {d.get('decision')!r}")
            if d.get("protocol_sha256") != proto:
                raise CellRefused("the signed decision names another protocol text")
            if cfg["kind"] == "production" and proto != auth_rec.get("document_sha256_signed"):
                # r8 (contract §2 and §10 C5, review 2 blocker 6): the protocol is the signed Stage 3 text named by the
                # pinned (and verified above) Stage 3 record
                raise CellRefused("within_host.protocol_sha256 differs from the signed Stage 3 text "
                                  "(stage3_amendment record document_sha256_signed)")
            gate = host["within_host_gate"]
            g = _gate_record(gate, ("DETERMINISTIC_18",), session_ok=session_ok)
            if g.get("schema") != "p5_within_host_gate_v1":
                raise CellRefused("within-host gate record has an unexpected schema")
            run_a = Path(host["record_path"]).parent
            if Path(g.get("runs", {}).get("A", "")).resolve() != run_a.resolve():
                raise CellRefused("within-host gate record does not refer to this session's WH-1A run")
            if (g.get("run_A") or {}).get("produced_sha256") != rec.get("produced_sha256"):
                raise CellRefused("within-host gate record does not match WH-1A's produced file")
    _check_record(cfg["approval"]["record_path"], cfg["approval"]["sha256"], ("APPROVED",), "status")
    frozen_code_dir_of(cfg)
    for name in PHASE_MODULES:
        if name in sys.modules:
            raise CellRefused(f"{name} already imported; run one cell per fresh process")


def check_calibration(path: Path, task: str) -> None:
    cal = json.loads(Path(path).read_text(encoding="utf-8"))
    if cal.get("schema_version") != CALIBRATION_SCHEMA:
        raise CalibrationRefused(f"calibration schema {cal.get('schema_version')} != {CALIBRATION_SCHEMA}")
    off = [k for k in REQUIRED_OBSERVERS[task] if not (isinstance(cal.get(k), dict) and cal[k].get("enabled") is True)]
    if off:
        raise CalibrationRefused(f"observers not enabled after calibration: {off}")


def execute_cell(cfg: Mapping[str, Any], modules: Mapping[str, Any], bind: Callable[[Mapping[str, Any]], None],
                 *, stage2_cell_root: Path, p5_root: Path, disturbance: float | None = None,
                 calibrate_frozen: bool = False, all_frozen: bool = False) -> dict[str, Any]:
    """Run the four frozen modes for one cell. ``modules``/``bind`` come from the loader in production and from
    stubs in tests. ``bind`` must perform bind_cell + root overrides + ensemble/threshold hash checks."""
    v5 = modules["hybrid_residual_rl_v5_dynamics_shift"]
    task, kind, eps, sev = cfg["cell"]["task"], cfg["kind"], cfg["episodes"], cfg["severity"]
    prod = kind == "production"
    rec_ok = bool(cfg["recovery"])
    p5_root = Path(p5_root).resolve()
    if p5_root.exists():
        raise CellRefused(f"P5 root already exists (never overwrite): {p5_root}")
    p5_root.mkdir(parents=True)
    cwd_before = sorted(os.listdir(os.getcwd()))
    s2_before = tree_fingerprint(stage2_cell_root)
    bind(modules)
    roots.assert_cwd_independent(modules)
    if int(v5.SEED) != 0:
        raise CellRefused("v5.SEED must be 0 after loading")
    timing, sidecars = {}, {}
    if calibrate_frozen and (disturbance != 0.008 or task != "push" or kind != "pilot"
                             or cfg.get("profile", "standard") != "standard"):
        raise CellRefused("PC-1 (calibrate at the frozen 0.0) applies only to the standard pilot push probe with 0.008 "
                          "for collect-diagnosis and benchmark")
    if all_frozen and (disturbance is not None or calibrate_frozen or task != "push" or kind != "pilot"
                       or cfg.get("profile", "standard") != "standard"):
        raise CellRefused("PC-2 (frozen 0.0 in all modes) applies only to the standard pilot push probe, with no override")
    skind = seed_plan.seed_kind(cfg)                    # r8 (contract §1.1): every seed call below uses this kind
    expected = None
    if cfg.get("disturbance_option") in wiring.PRODUCTION_FROZEN_OPTIONS and not prod:     # contract v1.1 C2
        raise CellRefused("the production push option applies to production configs only")
    if prod:                                           # r8 (D-DIST, contract §2/§6): the task's production option only
        option = wiring.TASK_OPTION_PRODUCTION[task]
        if (cfg["disturbance_option"] != option or disturbance != wiring.DISTURBANCE_OPTIONS[option]
                or calibrate_frozen or all_frozen):
            raise CellRefused(f"production {task} runs only with option {option!r} and its value, without PC-1/PC-2")
        expected = 0.0 if disturbance is None else float(disturbance)
    override = wiring.DisturbanceOverride(v5, disturbance) if disturbance is not None else None
    if override is not None and not calibrate_frozen:
        override.install()
    calibration_envs: list[float] = []
    pc2_envs: dict[str, list[float]] = {"calibrate": [], "collect-diagnosis": [], "benchmark": []}
    pc2_mode = ["calibrate"]
    pc2_inner = v5.make_shift_env
    if all_frozen or prod:                                      # r7 PC-2 / r8 production: observe (never change) every env
        def pc2_observing(*a, **k):
            env = pc2_inner(*a, **k)
            pc2_envs[pc2_mode[0]].append(float(getattr(env, "disturbance_std", float("nan"))))
            if prod and pc2_envs[pc2_mode[0]][-1] != expected:   # r8: refuse at build time, before any frozen check
                raise CellRefused(f"production: {pc2_mode[0]} environment at {pc2_envs[pc2_mode[0]][-1]}, not {expected}")
            return env
        v5.make_shift_env = pc2_observing

    def _prod_mode_check(mode: str) -> None:
        envs = pc2_envs[mode]
        if not envs or any(d != expected for d in envs):
            raise CellRefused(f"production: {mode} environments not all at {expected}: {sorted(set(envs))}")
    rec = seed_plan.ResetRecorder(v5)
    rec.install()
    try:
        for mode, call in (("calibrate", lambda: v5.calibrate(task, int(eps["calibrate"]), rec_ok)),
                           ("collect-diagnosis", lambda: v5.collect_diagnosis(task, int(eps["collect-diagnosis"]), rec_ok))):
            rec.seeds = []
            pc2_mode[0] = mode
            t0 = time.perf_counter()
            if calibrate_frozen and mode == "calibrate":       # r6 PC-1: observe (never change) the calibration envs
                inner = v5.make_shift_env

                def observing(*a, **k):
                    env = inner(*a, **k)
                    calibration_envs.append(float(getattr(env, "disturbance_std", float("nan"))))
                    return env
                v5.make_shift_env = observing
                try:
                    with seed_plan.seed_override(v5, mode, skind):
                        call()
                finally:
                    v5.make_shift_env = inner
                if not calibration_envs or any(d != 0.0 for d in calibration_envs):
                    raise CellRefused(f"PC-1: calibration environments not at the frozen 0.0: {calibration_envs}")
                rec.uninstall()                                 # the override wraps the frozen signature first
                override.install()
                rec.install()
            else:
                with seed_plan.seed_override(v5, mode, skind):
                    call()
            timing[mode] = time.perf_counter() - t0
            if prod:                                    # r8: before the sidecar and calibration checks
                _prod_mode_check(mode)
            seed_plan.check_sidecar(rec.seeds, mode, skind, int(eps[mode]))
            sidecars[mode] = list(rec.seeds)
            if mode == "calibrate":
                check_calibration(Path(v5.calibration_path(task)), task)
        if int(v5.SEED) != 0:
            raise CellRefused("train-diagnoser requires v5.SEED == 0")
        rec.seeds = []
        t0 = time.perf_counter()
        v5.train_diagnoser(task)
        timing["train-diagnoser"] = time.perf_counter() - t0
        if rec.seeds:
            raise CellRefused("train-diagnoser reset an environment")
        frozen = {name: sha256_file(Path(p)) for name, p in (
            ("calibration", v5.calibration_path(task)), ("diagnosis_dataset", v5.diagnosis_dataset_path(task)),
            ("diagnoser", v5.diagnoser_path(task)))}
        write_exclusive(p5_root / "FREEZE_BEFORE_EVALUATION.json", json.dumps(frozen, indent=1))
        rec.seeds = []
        pc2_mode[0] = "benchmark"
        t0 = time.perf_counter()
        with seed_plan.seed_override(v5, "benchmark", skind):
            v5.benchmark(task, int(eps["benchmark"]), rec_ok, shift_severity=sev)
        timing["benchmark"] = time.perf_counter() - t0
        if prod:
            _prod_mode_check("benchmark")
        seed_plan.check_sidecar(rec.seeds, "benchmark", skind, int(eps["benchmark"]))
        sidecars["benchmark"] = list(rec.seeds)
        seed_plan.check_no_leakage(sidecars["calibrate"] + sidecars["collect-diagnosis"], sidecars["benchmark"])
        for name, p in (("calibration", v5.calibration_path(task)), ("diagnosis_dataset", v5.diagnosis_dataset_path(task)),
                        ("diagnoser", v5.diagnoser_path(task))):
            if sha256_file(Path(p)) != frozen[name]:
                raise CellRefused(f"{name} changed after freezing")
    finally:
        rec.uninstall()
        if all_frozen or prod:
            v5.make_shift_env = pc2_inner
        if override is not None:
            override.uninstall()
        v5.SEED = 0
    if all_frozen and (any(not envs for envs in pc2_envs.values())
                       or any(d != 0.0 for envs in pc2_envs.values() for d in envs)):
        raise CellRefused(f"PC-2: environments not all at the frozen 0.0 in every mode: "
                          f"{ {m: sorted(set(v)) for m, v in pc2_envs.items()} }")
    if prod and (any(not envs for envs in pc2_envs.values())
                 or any(d != expected for envs in pc2_envs.values() for d in envs)):
        # r8 (contract §6): per-mode disturbance observer for every task; off-value or empty mode -> REFUSED (exit 2)
        raise CellRefused(f"production: environments not all at {expected} in every mode: "
                          f"{ {m: sorted(set(v)) for m, v in pc2_envs.items()} }")
    if override is not None and (not override.calls or any(c["applied"] != disturbance for c in override.calls)):
        raise CellRefused("disturbance override was not applied to every environment")
    if tree_fingerprint(stage2_cell_root) != s2_before:
        raise CellRefused("the Stage 2 cell tree changed during the P5 run")
    if sorted(os.listdir(os.getcwd())) != cwd_before:
        raise CellRefused("files were created in the working directory")
    episodes = Path(v5.result_dir(task)) / "benchmark" / "episodes.csv"
    if not episodes.is_file() or not str(episodes.resolve()).startswith(str(p5_root)):
        raise CellRefused("benchmark episodes not written under the P5 root")
    summary = {"cell": dict(cfg["cell"]), "kind": kind, "status": "COMPLETE", "frozen_before_evaluation": frozen,
               "timing_seconds": timing, "seed_sidecar_sha256": hashlib.sha256(json.dumps(sidecars).encode()).hexdigest(),
               "episodes_csv": episodes.as_posix(), "episodes_csv_sha256": sha256_file(episodes),
               "disturbance_applied": ({"calibrate": "frozen 0.0 (PC-1)", "collect-diagnosis": disturbance, "benchmark": disturbance}
                                       if calibrate_frozen else
                                       {"calibrate": "frozen 0.0 (PC-2)", "collect-diagnosis": "frozen 0.0 (PC-2)", "benchmark": "frozen 0.0 (PC-2)"}
                                       if all_frozen else disturbance if disturbance is not None else "frozen (0.0 as coded)"),
               "environments_at_frozen_0.0_by_mode": {m: len(v) for m, v in pc2_envs.items()} if all_frozen else None,
               "calibration_environments_at_frozen_0.0": len(calibration_envs) if calibrate_frozen else None,
               "environments_built_under_override": len(override.calls) if override is not None else 0}
    if prod:                                            # r8 (contract §6): CELL_SUMMARY additions
        summary.update(seed_profile=cfg["seed_profile"], disturbance_option=cfg["disturbance_option"],
                       disturbance_by_mode={m: {"value": expected, "environments": len(v)} for m, v in pc2_envs.items()})
    write_exclusive(p5_root / "SEED_SIDECAR.json", json.dumps(sidecars))
    write_exclusive(p5_root / "CELL_SUMMARY.json", json.dumps(summary, indent=1))
    return summary


EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_ERROR = 0, 1, 2, 3     # r3c (R4)
EXIT_CELL_REFUSED = 4                                           # r8 (contract §4): check_calibration, cell-level


def main(argv: list[str] | None = None) -> int:
    """Exit 0 done, 2 REFUSED (printed; host-level), 3 ERROR (printed with the traceback; cell-level),
    4 CELL_REFUSED (r8: check_calibration only; printed; cell-level)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("plan", "verify-inputs", "run"))
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--approved-p5-cell-execution", action="store_true")
    a = ap.parse_args(argv)
    try:
        cfg = json.loads(a.config.read_text(encoding="utf-8"))
        if a.command == "plan":
            print(json.dumps(plan(cfg), indent=1))
            return 0
        if a.command == "verify-inputs":
            print(json.dumps(verify_inputs(cfg), indent=1))
            return 0
        wiring.check_interpreter()                          # r3c (R5): python -I -B only
        preconditions(cfg, a.approved_p5_cell_execution)
        review_gate(cfg)
        mode = threads.required_mode(cfg["host"])          # PA-1.3: c-4 -> one thread, laptop -> R1 defaults
        threads.pin_before_imports(mode)                    # before any native import
        bundle = Path(cfg["bundle_dir"])
        modules, _hashes, cca, artifact_ref = wiring.production_load(bundle, frozen_code_dir_of(cfg))
        import torch
        thread_record = threads.pin_torch(torch, mode)
        texts = {n: (bundle / "project" / f"{n}.py").read_text(encoding="utf-8-sig") for n in roots.CHAIN_ROOTS}
        summary = execute_cell(cfg, modules,
                               lambda m: wiring.wire(cfg, m, cca, artifact_ref, bundle_dir=bundle, sources=texts),
                               stage2_cell_root=Path(cfg["stage2_cell_root"]), p5_root=Path(cfg["p5_root"]),
                               disturbance=wiring.DISTURBANCE_OPTIONS[cfg["disturbance_option"]],
                               calibrate_frozen=cfg["disturbance_option"] in wiring.CALIBRATE_FROZEN_OPTIONS,
                               all_frozen=cfg["disturbance_option"] in wiring.ALL_FROZEN_OPTIONS)
        summary["threads"] = thread_record
        print(json.dumps(summary, indent=1))
        return 0
    except CalibrationRefused as exc:                       # r8 (contract §4): before the general refusal handler
        print(f"CELL_REFUSED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_CELL_REFUSED
    except (CellRefused, seed_plan.SeedRefused, wiring.WiringRefused, threads.ThreadsRefused) as exc:   # r3b (F6), r3c (R4)
        print(f"REFUSED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except Exception as exc:                                 # noqa: BLE001 - r3c (R4): an error is not a refusal
        import traceback
        traceback.print_exc()
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
