"""Production wiring for one P5 cell (P5 prep round 2, item 3). CANDIDATE; exercised only with stubs here.

Order (one fresh process per cell):
  1. ``production_load``: verify and import the Option C chain through ``phase_module_loader_p5`` (real imports;
     never called in preparation), plus the frozen ``controller_chain_adapter`` / ``policy_expert_adapter``.
  2. ``build_refs``: the cell's error partner (files) and phase expert (archive members) as frozen ``ArtifactRef``s.
     The frozen ``ArtifactRef.read_pair`` *skips* a hash check when the hash field is empty, so this layer refuses
     any empty or malformed SHA-256.
  3. ``wire``: frozen ``bind_cell`` with the Stage 2 cell root (so V3b ``MODEL_ROOT`` / V4 ``RUNS_ROOT`` point at the
     installed, verified ensemble and thresholds, exactly as the Stage 2 runner does), then the Option C root plan
     (V5 outputs to a fresh P5 root, SINDy/NODE to the pinned bundle results, scratch for unused result roots),
     then checks that V3b/V4 would load exactly the pinned files and that the expert loader is bound.
  4. ``DisturbanceOverride`` (only if the owner selects option B): an in-memory wrapper on ``v5.make_shift_env``
     that sets the ``disturbance`` argument for every environment the frozen modes build. Option A installs nothing.
No frozen file is edited; all substitutions are in-memory, as in the frozen adapters and the paper harness.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

HERE = Path(__file__).resolve().parent
HEX64 = re.compile(r"^[0-9a-f]{64}$")
V2, V3B, V4, V5 = ("hybrid_residual_rl_v2", "hybrid_residual_rl_v3b_counterfactual_tuned",
                   "hybrid_residual_rl_v4_event_triggered", "hybrid_residual_rl_v5_dynamics_shift")
# B is the owner's choice (2026-12-19). A (no override) and T (override at 0.0) exist only for the P-0
# transparency check and are refused outside the smoke profile by the runner.
DISTURBANCE_OPTIONS = {"A_frozen_0.0": None, "B_override_0.008": 0.008, "T_override_0.0": 0.0,
                       "PC1_calibrate_frozen_0.0_else_0.008": 0.008,
                       "PC2_frozen_0.0_all_modes": None,
                       "P5_PROD_push_frozen_0.0_all_modes": None}
# r7 (amendment PC-2, push probe only): no override in any mode (calibrate, collect-diagnosis, benchmark all at the
# frozen 0.0); every environment is observed and must be at 0.0.
ALL_FROZEN_OPTIONS = ("PC2_frozen_0.0_all_modes",)
# r6 (amendment PC-1, push probe only): no override while calibrating (the frozen calibrate() builds its env at 0.0);
# the 0.008 override for collect-diagnosis and benchmark.
CALIBRATE_FROZEN_OPTIONS = ("PC1_calibrate_frozen_0.0_else_0.008",)
# r8 (Stage 3 draft 6, D-DIST; contract §1.2): production push runs at the frozen 0.0 in every mode (no override).
# Production only; PC-1, PC-2, A and T stay pilot-only and unchanged.
PRODUCTION_FROZEN_OPTIONS = ("P5_PROD_push_frozen_0.0_all_modes",)
TASK_OPTION_PRODUCTION = {"pick_and_place": "B_override_0.008", "switch": "B_override_0.008",
                          "push": "P5_PROD_push_frozen_0.0_all_modes"}


def _tool(name: str):
    """r3c (R5): load a sibling tool from its source bytes only; a cached .pyc is never consulted or executed."""
    import types
    p = HERE / f"{name}.py"
    mod = types.ModuleType(f"p5tool_{name}")
    mod.__file__ = str(p)
    sys.modules[mod.__name__] = mod
    exec(compile(p.read_bytes(), str(p), "exec"), mod.__dict__)
    return mod


roots = _tool("p5_roots")


class WiringRefused(RuntimeError):
    pass

# Frozen adapter code (repository commit 7b00f804, unchanged). The directory is never defaulted: every caller passes it
# explicitly (laptop C:/a1/vc/benchmarks/cross_phase/rebuild/code, c-4 /srv/a1/repo/benchmarks/cross_phase/rebuild/code)
# and both files must match these pins before anything is imported from it (r3 fix after pilot host 3, 2026-12-20).
FROZEN_CODE_PINS = {"controller_chain_adapter.py": "bb44d363457e3668fd51f352c815eac4b97bdde1253ea52a6d95b3218be49916",
                    "policy_expert_adapter.py": "4eb06e6cf401307ec7173780990c1346f47d9ba4b5a39bcbb6afd899ed6edc14"}
# r3b (F8): the frozen bundle loader is hash-checked and executed from the very bytes that were checked.
LOADER_FILE = "phase_module_loader_p5.py"
LOADER_SHA256 = "e5900d9403e982127adc3cb941beb647f0bb8e1f7e8235a49aaf006e9b846937"
BYTECODE_SUFFIXES = (".pyc", ".pyo")


def check_no_bytecode(root: Any, what: str) -> None:
    """r3c (R5): BEFORE anything is imported from ``root``: refuse if it holds any __pycache__ directory or compiled
    file (.pyc/.pyo) at any depth, because a valid cached file would run instead of the hashed source.
    Nothing is deleted: the owner decides what to do with unexpected files."""
    r = Path(root)
    if not r.is_dir():
        raise WiringRefused(f"{what}: directory missing: {r}")
    found = sorted(p.relative_to(r).as_posix() for p in r.rglob("*")
                   if p.name == "__pycache__" or p.suffix in BYTECODE_SUFFIXES)
    if found:
        raise WiringRefused(f"{what}: compiled bytecode present (not executed, not deleted): {found[:5]}")


def check_interpreter(flags: Any = None, pycache_prefix: Any = "sys") -> None:
    """r3c (R5): production entry points run only as ``python -I -B`` and with no bytecode cache prefix."""
    flags = sys.flags if flags is None else flags
    prefix = getattr(sys, "pycache_prefix", None) if pycache_prefix == "sys" else pycache_prefix
    if not flags.isolated or not flags.dont_write_bytecode or prefix is not None:
        raise WiringRefused(f"interpreter must run as python -I -B without a pycache prefix (isolated={flags.isolated}, "
                            f"dont_write_bytecode={flags.dont_write_bytecode}, pycache_prefix={prefix!r})")


def verify_loaded_from_source(root: Any, modules: Mapping[str, Any] | None = None) -> list[str]:
    """r3c (R5): after loading, every module whose file lies under ``root`` came from a .py file and has no compiled
    file on disk (``spec.cached``). Returns the names checked."""
    modules = dict(sys.modules if modules is None else modules)
    r = Path(root).resolve()
    checked = []
    for name, mod in sorted(modules.items(), key=lambda kv: kv[0]):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        if r != p and r not in p.parents:
            continue
        if p.suffix != ".py":
            raise WiringRefused(f"{name} was loaded from {p.name}, not from its .py source")
        spec = getattr(mod, "__spec__", None)
        cached = getattr(spec, "cached", None) if spec is not None else None
        if cached and Path(cached).exists():
            raise WiringRefused(f"{name}: compiled bytecode {cached} exists and may have been executed")
        checked.append(name)
    return checked


def check_frozen_code_dir(frozen_code_dir: Any) -> Path:
    """An explicit, absolute, existing directory holding exactly the pinned adapter files; otherwise WiringRefused."""
    if frozen_code_dir in (None, "", "PENDING"):
        raise WiringRefused("frozen_code_dir must be given explicitly (no default path)")
    d = Path(frozen_code_dir)
    if not d.is_absolute():
        raise WiringRefused(f"frozen_code_dir must be absolute: {d}")
    if not d.is_dir():
        raise WiringRefused(f"frozen_code_dir does not exist: {d}")
    for name, pin in FROZEN_CODE_PINS.items():
        f = d / name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != pin:
            raise WiringRefused(f"frozen code file missing or differs from its pin: {f}")
    # r3b (F2): -B stops writing bytecode but an existing .pyc would still be executed instead of the hashed source
    cache = d / "__pycache__"
    if cache.exists():
        stale = sorted(p.name for p in cache.iterdir() if p.name.split(".")[0] in {n[:-3] for n in FROZEN_CODE_PINS})
        if stale:
            raise WiringRefused(f"compiled bytecode present for the frozen adapters (would run instead of the hashed source): {stale}")
    return d


ADAPTER_MODULES = ("controller_chain_adapter", "policy_expert_adapter")


def verify_imported_adapters(frozen_code_dir: Any, modules: Mapping[str, Any] | None = None) -> dict[str, dict[str, str]]:
    """r3b (F2, F5): after import, BOTH adapters must be loaded, from source (.py, SourceFileLoader) in frozen_code_dir,
    with no compiled bytecode file in use, and the source file re-hashed now must still equal its pin."""
    import importlib.machinery as _mach
    modules = sys.modules if modules is None else modules
    d = check_frozen_code_dir(frozen_code_dir).resolve()
    out = {}
    for name in ADAPTER_MODULES:
        mod = modules.get(name)
        if mod is None:
            raise WiringRefused(f"{name} was not imported")
        f = getattr(mod, "__file__", None)
        spec = getattr(mod, "__spec__", None)
        if not f or Path(f).resolve().parent != d:
            raise WiringRefused(f"{name} was imported from {f}, not from {d}")
        if spec is None or not isinstance(spec.loader, _mach.SourceFileLoader) or not str(spec.origin).endswith(".py"):
            raise WiringRefused(f"{name} was not loaded from its .py source by a source loader")
        if spec.cached and Path(spec.cached).exists():
            raise WiringRefused(f"{name}: compiled bytecode {spec.cached} exists and may have been executed")
        digest = hashlib.sha256(Path(f).read_bytes()).hexdigest()
        if digest != FROZEN_CODE_PINS[f"{name}.py"]:
            raise WiringRefused(f"{name}: source changed after import (hash {digest})")
        out[name] = {"file": Path(f).resolve().as_posix(), "sha256": digest}
    return out


def load_bundle_loader(bundle_dir: Path, expected_sha256: str = LOADER_SHA256):
    """r3b (F8): read the frozen loader once, check its hash, then execute exactly those bytes (no re-read)."""
    import types
    p = Path(bundle_dir) / LOADER_FILE
    data = p.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise WiringRefused(f"{LOADER_FILE} differs from its pin ({digest})")
    mod = types.ModuleType("phase_module_loader_p5")
    mod.__file__ = str(p)
    sys.modules["phase_module_loader_p5"] = mod
    exec(compile(data, str(p), "exec"), mod.__dict__)
    return mod


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hex(value: Any, what: str) -> str:
    if not isinstance(value, str) or not HEX64.match(value):
        raise WiringRefused(f"{what}: SHA-256 missing or malformed ({value!r}); empty hashes disable frozen checks")
    return value


def build_refs(cfg: Mapping[str, Any], artifact_ref: Callable[..., Any]) -> dict[str, Any]:
    inp = cfg["inputs"]
    em, en, ph = inp["error_partner_model"], inp["error_partner_normalizer"], inp["phase_expert"]
    for name, ref in (("error model", em), ("error normalizer", en)):
        if not Path(ref["path"]).is_file() or sha256_file(Path(ref["path"])) != _hex(ref["sha256"], name):
            raise WiringRefused(f"{name} missing or differs from its pin")
    archive = Path(ph["archive_path"])
    if not archive.is_file() or sha256_file(archive) != _hex(ph["archive_sha256"], "phase archive"):
        raise WiringRefused("phase-expert archive missing or differs from its pin")
    if not ph.get("model_member") or not ph.get("normalizer_member"):
        raise WiringRefused("phase-expert archive members missing")
    return {
        "error": artifact_ref(model_path=Path(em["path"]).resolve(), normalizer_path=Path(en["path"]).resolve(),
                              model_sha256=_hex(em["sha256"], "error model"),
                              normalizer_sha256=_hex(en["sha256"], "error normalizer")),
        "phase": artifact_ref(archive_path=archive.resolve(), model_member=ph["model_member"],
                              normalizer_member=ph["normalizer_member"],
                              model_sha256=_hex(ph["model_sha256"], "phase model member"),
                              normalizer_sha256=_hex(ph["normalizer_sha256"], "phase normalizer member")),
    }


def make_resolver(task: str, refs: Mapping[str, Any]) -> Callable[[str, str], Any]:
    def resolver(requested_task: str, gate: str):
        if requested_task != task or gate not in refs:
            raise WiringRefused(f"resolver bound to {task}; refused {requested_task}/{gate}")
        return refs[gate]
    return resolver


def bundle_asset_pins(bundle_dir: Path) -> dict[tuple[str, str], dict[str, str]]:
    man = json.loads((Path(bundle_dir) / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
    pins: dict[tuple[str, str], dict[str, str]] = {(V5, "SINDY_ROOT"): {}, (V5, "NODE_ROOT"): {}}
    for e in man["files"]:
        for attr, prefix in (("SINDY_ROOT", "results/sindy_pickplace/"), ("NODE_ROOT", "results/neural_ode_pickplace/")):
            if e["path"].startswith(prefix):
                pins[(V5, attr)][e["path"][len(prefix):]] = e["sha256"]
    if any(len(v) != 3 for v in pins.values()):
        raise WiringRefused(f"bundle must pin exactly 3 SINDy and 3 NODE models: {pins}")
    return pins


def wire(cfg: Mapping[str, Any], modules: Mapping[str, Any], cca: Any, artifact_ref: Callable[..., Any], *,
         bundle_dir: Path, sources: Mapping[str, str] | None = None) -> dict[str, Any]:
    cell = cfg["cell"]
    task, algorithm = cell["task"], cell["method"]
    stage2_root, p5_root = Path(cfg["stage2_cell_root"]).resolve(), Path(cfg["p5_root"]).resolve()
    refs = build_refs(cfg, artifact_ref)
    pm = cca.PhaseModules(v2=modules[V2], v3b=modules[V3B], v4=modules[V4], v5=modules[V5])
    cca.bind_cell(pm, algorithm=algorithm, pair_resolver=make_resolver(task, refs), output_root=stage2_root)
    if getattr(modules[V3B], "CROSS_PHASE_POLICY_BINDING", None) != algorithm:
        raise WiringRefused("V3b expert loader is not bound to this cell's method")
    plan = roots.option_c_plan(stage2_root, p5_root, Path(bundle_dir) / "project")
    bound = roots.bind_roots(modules, plan, bundle_asset_pins(bundle_dir), sources=sources)
    checks = {}
    for name, path_fn, ref in ((f"v3b_ensemble", lambda: modules[V3B].ensemble_path(task), cfg["inputs"]["v3b_ensemble"]),
                               ("v4_thresholds", lambda: modules[V4].cpath(task), cfg["inputs"]["v4_thresholds"])):
        actual = Path(path_fn()).resolve()
        if actual != Path(ref["path"]).resolve():
            raise WiringRefused(f"{name}: frozen code would load {actual}, pinned {ref['path']}")
        if sha256_file(actual) != _hex(ref["sha256"], name):
            raise WiringRefused(f"{name}: bytes differ from the pin")
        if stage2_root not in actual.parents:
            raise WiringRefused(f"{name}: not inside the Stage 2 cell root")
        checks[name] = ref["sha256"]
    return {"bound_roots": bound, "verified": checks, "algorithm": algorithm, "refs": refs}


class DisturbanceOverride:
    """Option B only: force ``disturbance`` on every ``v5.make_shift_env`` call (calibrate, collect, rollout)."""

    def __init__(self, v5: Any, value: float):
        if not isinstance(value, float) or value < 0.0:
            raise WiringRefused(f"disturbance must be a non-negative float, got {value!r}")
        self.v5, self.value, self.calls, self._orig, self._wrapper = v5, value, [], None, None

    def install(self) -> None:
        if self._orig is not None:
            raise WiringRefused("override already installed")
        orig = self.v5.make_shift_env
        sig = inspect.signature(orig)
        if "disturbance" not in sig.parameters:
            raise WiringRefused("make_shift_env has no 'disturbance' parameter")
        override = self

        def make(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            requested = bound.arguments.get("disturbance", sig.parameters["disturbance"].default)
            bound.arguments["disturbance"] = override.value
            override.calls.append({"requested": float(requested), "applied": override.value})
            env = orig(*bound.args, **bound.kwargs)
            if float(getattr(env, "disturbance_std", override.value)) != override.value:
                raise WiringRefused("environment disturbance differs from the override")
            return env
        self._orig, self._wrapper = orig, make
        self.v5.make_shift_env = make

    def uninstall(self) -> None:
        if self._orig is None:
            return
        if self.v5.make_shift_env is not self._wrapper:
            raise WiringRefused("make_shift_env was re-wrapped after the override; uninstall in reverse order")
        self.v5.make_shift_env, self._orig, self._wrapper = self._orig, None, None


def production_load(bundle_dir: Path, frozen_code_dir: Path, *, expected_loader_sha256: str = LOADER_SHA256):
    """Real imports: verifies the frozen-code dir, executes the hash-checked bundle loader, then verifies that both
    adapters really came from the pinned sources. Only the tests pass expected_loader_sha256 (stub loader)."""
    frozen_code_dir = check_frozen_code_dir(frozen_code_dir)
    check_no_bytecode(bundle_dir, "bundle")      # r3c (R5): before the loader or any bundle module runs
    loader = load_bundle_loader(bundle_dir, expected_loader_sha256)
    try:
        pm, hashes = loader.load_phase_modules_p5(bundle_dir, frozen_code_dir=frozen_code_dir)
    except getattr(loader, "BundleRefused", WiringRefused) as exc:     # r3c (R4): a bundle refusal is a refusal
        raise WiringRefused(f"bundle refused: {exc}") from exc
    import controller_chain_adapter as cca      # frozen, from frozen_code_dir (added to sys.path by the loader)
    import policy_expert_adapter as pea
    verify_imported_adapters(frozen_code_dir)
    verify_loaded_from_source(bundle_dir)       # r3c (R5): every bundle module came from its .py source
    ArtifactRef = pea.ArtifactRef
    modules = {V2: pm.v2, V3B: pm.v3b, V4: pm.v4, V5: pm.v5}
    return modules, hashes, cca, ArtifactRef
