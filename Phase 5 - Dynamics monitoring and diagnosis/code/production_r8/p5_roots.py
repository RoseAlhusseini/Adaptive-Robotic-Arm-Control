"""Working-directory-independent roots for the Option C V5 chain (spec 06 §1.3, §2.3 F2; P5 prep item 4).

The frozen sources define their roots relative to the current directory (for example
``SINDY_ROOT = Path("./results/sindy_pickplace")``). The model-path functions read those module globals at
call time, so setting the globals to absolute paths after import is sufficient: no frozen file is edited.

This module provides:
* ``scan_relative_roots(source)``: a static (``ast``) scan of a source text for module-level constants whose
  value is a relative path (``Path("./...")`` or ``"./..."``). Nothing is imported or executed.
* ``bind_roots(modules, plan, asset_pins)``: set every planned attribute to an absolute, resolved path;
  refuse when a relative root found by the scan is not covered, when a planned path is relative, or when a
  read-only asset root contains anything other than the pinned files with their SHA-256.
* ``assert_cwd_independent(modules)``: every root attribute of every module is absolute.

It never imports MuJoCo, torch, pickle-loads, or reads model contents beyond hashing bytes.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path, PurePath
from typing import Any, Mapping

ROOT_SUFFIXES = ("_ROOT", "_DIR")

# Option C chain: every cwd-relative root found in the pinned sources (verified by tests/test_p5_roots.py
# against the real bundle text). RESULTS_DIR/STANDARD_DIR belong to the fitting scripts
# sindy_pickplace.py / neural_ode_pickplace.py, which the V5 runtime never imports.
CHAIN_ROOTS = {
    "hybrid_residual_rl_v2": ("RESULTS_ROOT", "RUNS_ROOT"),
    "hybrid_residual_rl_v3b_counterfactual_tuned": ("RESULTS_ROOT", "MODEL_ROOT"),
    "hybrid_residual_rl_v4_event_triggered": ("RESULTS_ROOT", "RUNS_ROOT"),
    "hybrid_residual_rl_v5_dynamics_shift": ("RESULTS_ROOT", "RUNS_ROOT", "SINDY_ROOT", "NODE_ROOT"),
}
READ_ONLY_ATTRS = {("hybrid_residual_rl_v5_dynamics_shift", "SINDY_ROOT"),
                   ("hybrid_residual_rl_v5_dynamics_shift", "NODE_ROOT")}


class RootsRefused(RuntimeError):
    pass


def _is_relative_literal(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        s = node.value
    elif (isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "Path"
          and len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
        s = node.args[0].value
    else:
        return None
    return s if not PurePath(s).is_absolute() and (s.startswith(".") or "/" in s) else None


def scan_relative_roots(source: str) -> dict[str, str]:
    """Module-level NAME = <relative path literal> where NAME ends in _ROOT or _DIR."""
    found: dict[str, str] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.endswith(ROOT_SUFFIXES):
                lit = _is_relative_literal(node.value)
                if lit is not None:
                    found[name] = lit
    return found


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_asset_root(root: Path, pins: Mapping[str, str]) -> None:
    if not root.is_dir():
        raise RootsRefused(f"read-only asset root missing: {root}")
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    if present != set(pins):
        raise RootsRefused(f"asset root {root} files differ from pins: extra={sorted(present - set(pins))[:5]} "
                           f"missing={sorted(set(pins) - present)[:5]}")
    for rel, digest in pins.items():
        if sha256_file(root / rel) != digest:
            raise RootsRefused(f"asset hash differs: {root / rel}")


def bind_roots(modules: Mapping[str, Any], plan: Mapping[str, Mapping[str, Path]],
               asset_pins: Mapping[tuple[str, str], Mapping[str, str]], *,
               sources: Mapping[str, str] | None = None) -> dict[str, dict[str, str]]:
    """Bind roots; return {module: {attr: absolute path}}. ``sources`` (name -> text) enables the coverage check."""
    if sources is not None:
        for name, text in sources.items():
            missing = set(scan_relative_roots(text)) - set(plan.get(name, {}))
            if missing:
                raise RootsRefused(f"{name}: relative roots not bound by the plan: {sorted(missing)}")
    bound: dict[str, dict[str, str]] = {}
    for name, attrs in plan.items():
        if name not in modules:
            raise RootsRefused(f"module not loaded: {name}")
        mod = modules[name]
        for attr, target in attrs.items():
            if not hasattr(mod, attr):
                raise RootsRefused(f"{name} has no attribute {attr}")
            target = Path(target)
            if not target.is_absolute():
                raise RootsRefused(f"{name}.{attr}: planned path is relative: {target}")
            target = target.resolve()
            if (name, attr) in READ_ONLY_ATTRS:
                pins = asset_pins.get((name, attr))
                if pins is None:
                    raise RootsRefused(f"{name}.{attr} is a read-only asset root and needs pins")
                _check_asset_root(target, pins)
            setattr(mod, attr, target)
            bound.setdefault(name, {})[attr] = target.as_posix()
    assert_cwd_independent(modules, plan)
    return bound


def assert_cwd_independent(modules: Mapping[str, Any], plan: Mapping[str, Mapping[str, Path]] | None = None) -> None:
    names = plan.keys() if plan is not None else modules.keys()
    for name in names:
        mod = modules[name]
        for attr in CHAIN_ROOTS.get(name, ()) + tuple((plan or {}).get(name, {}).keys()):
            value = getattr(mod, attr, None)
            if value is None:
                continue
            if not Path(value).is_absolute():
                raise RootsRefused(f"{name}.{attr} is still relative: {value}")


def option_c_plan(cell_root: Path, p5_root: Path, bundle_project: Path) -> dict[str, dict[str, Path]]:
    """Proposed binding for one P5 cell.

    * V3b/V4 roots: the cell's Stage 2 root (installed, hash-verified ensemble and thresholds are read there,
      as in the Stage 2 runner); the runner fingerprints that tree before and after and refuses any change.
    * V5 RUNS/RESULTS: a fresh, P5-only root (calibration, diagnoser and benchmark outputs).
    * SINDy/NODE: the bundle's pinned, policy-independent per-task models (spec 06 §3.1), read-only.
    * V2 roots: a scratch directory inside the P5 root (the V5 path loads experts through the bound V3b
      loader; any V2 write therefore lands in the P5 tree and is detected).
    """
    cell_root, p5_root, bundle_project = (Path(x).resolve() for x in (cell_root, p5_root, bundle_project))
    return {
        "hybrid_residual_rl_v2": {"RESULTS_ROOT": p5_root / "v2_scratch" / "results",
                                   "RUNS_ROOT": p5_root / "v2_scratch" / "runs"},
        "hybrid_residual_rl_v3b_counterfactual_tuned": {"RESULTS_ROOT": p5_root / "v3b_scratch" / "results",
                                                         "MODEL_ROOT": cell_root / "v3b" / "runs"},
        "hybrid_residual_rl_v4_event_triggered": {"RESULTS_ROOT": p5_root / "v4_scratch" / "results",
                                                   "RUNS_ROOT": cell_root / "v4" / "runs"},
        "hybrid_residual_rl_v5_dynamics_shift": {"RESULTS_ROOT": p5_root / "v5" / "results",
                                                  "RUNS_ROOT": p5_root / "v5" / "runs",
                                                  "SINDY_ROOT": bundle_project / "results" / "sindy_pickplace",
                                                  "NODE_ROOT": bundle_project / "results" / "neural_ode_pickplace"},
    }
