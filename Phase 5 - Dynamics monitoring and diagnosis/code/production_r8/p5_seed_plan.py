"""Phase 5 seed plan and seed guards (spec 06 §4.2 / §4.4; P5 prep item 5). PROPOSAL ONLY.

The frozen V5 code derives every reset seed from its module global ``SEED`` (0 by default):
  calibrate          env.reset(seed=SEED + 900_000 + ep)
  collect-diagnosis  env.reset(seed=SEED + 1_000_000 + 10_000 * SHIFT_TYPES.index(shift_type) + ep)
  train-diagnoser    rng = default_rng(SEED + 4444); RandomForestClassifier(random_state=SEED)
  benchmark          seed = SEED + 1_200_000 + s_idx * 20_000 + ep
The wrapper sets ``v5.SEED`` per mode so the seeds fall inside the blocks that the frozen registry
*reserves* for V5 (5.6M / 5.7M / 5.8M). Those blocks are ``seeds_assigned: false`` until a signed Stage 3
amendment assigns them: this tool never marks anything as assigned and writes nothing to the registry.

``verify_formulas(source)`` checks statically that the frozen source still contains exactly these
formulas and uses ``SEED`` nowhere else that the P5 modes reach.
"""
from __future__ import annotations

import contextlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

SHIFT_TYPES = ("normal", "mass", "friction", "actuator", "combined")   # frozen order ([V5]:259)
SEVERITIES = ("mild", "moderate", "severe")                            # frozen order (SHIFT_PROFILES keys)

# Proposed overrides (spec 06 §4.2). Production and pilot use disjoint sub-ranges of the same blocks.
OVERRIDES = {
    "calibrate": {"production": 4_700_000, "pilot": 4_709_900},
    "collect-diagnosis": {"production": 4_700_000, "pilot": 4_709_000},
    "train-diagnoser": {"production": 0, "pilot": 0},                 # historical value, never overridden
    "benchmark": {"production": 4_600_000, "pilot": 4_619_000},
}
BLOCK_ROLE = {"calibrate": "v5_monitor_calibration", "collect-diagnosis": "v5_diagnosis",
              "benchmark": "v5_evaluation"}
# Episode ceilings that keep production and pilot sub-ranges disjoint inside each block.
MAX_EPISODES = {"calibrate": {"production": 9_900, "pilot": 99},
                "collect-diagnosis": {"production": 9_000, "pilot": 999},
                "benchmark": {"production": 19_000, "pilot": 999}}

EXPECTED_FORMULAS = {
    "calibrate": "env.reset(seed=SEED + 900_000 + ep)",
    "collect-diagnosis": "env.reset(seed=SEED + 1_000_000 + 10_000 * SHIFT_TYPES.index(shift_type) + ep)",
    "train-diagnoser-rng": "rng = np.random.default_rng(SEED + 4444)",
    "train-diagnoser-rf": "random_state=SEED,",
    "benchmark": "seed = SEED + 1_200_000 + s_idx * 20_000 + ep",
}
# SEED uses outside P5 modes (viewer / video / doctor). The runner never calls these under an override.
OTHER_SEED_USES = ("seed=SEED + 1_400_000 + ep,", "seed=SEED + 1_500_000 + ep,", "env.reset(seed=SEED)")


class SeedRefused(RuntimeError):
    pass


def verify_formulas(source: str) -> dict[str, int]:
    lines = [ln.strip() for ln in source.splitlines()]
    counts = {k: sum(1 for ln in lines if ln == v) for k, v in EXPECTED_FORMULAS.items()}
    if any(c != 1 for c in counts.values()):
        raise SeedRefused(f"frozen seed formulas differ from the plan: {counts}")
    uses = [ln for ln in lines if re.search(r"\bSEED\b", ln) and not ln.startswith("#")]
    known = set(EXPECTED_FORMULAS.values()) | set(OTHER_SEED_USES) | {"SEED = int(v4.SEED)"}
    unknown = [ln for ln in uses if ln not in known]
    if unknown:
        raise SeedRefused(f"unplanned SEED uses in the frozen source: {unknown}")
    return counts


SEED_PROFILES = ("production", "smoke")     # r8 (contract §1.1): production configs only


def seed_kind(cfg: Any) -> str:
    """r8 (contract §1.1, review 2 blocker 3): the seed sub-range a config draws from, passed by callers as ``kind``.
    pilot (no seed_profile) -> "pilot"; production/production -> "production"; production/smoke -> "pilot" (the pilot
    sub-ranges). Anything else, including a production config without seed_profile, is refused."""
    if not isinstance(cfg, Mapping):
        raise SeedRefused("config must be a mapping")
    kind = cfg.get("kind")
    if kind == "pilot":
        if "seed_profile" in cfg:
            raise SeedRefused("a pilot config carries no seed_profile")
        return "pilot"
    if kind == "production":
        if "seed_profile" not in cfg:
            raise SeedRefused("production config without seed_profile")
        profile = cfg["seed_profile"]
        if profile == "production":
            return "production"
        if profile == "smoke":
            return "pilot"
        raise SeedRefused(f"unknown seed_profile {profile!r}")
    raise SeedRefused(f"unknown kind {kind!r}")


def seeds_for(mode: str, kind: str, episodes: int) -> list[int]:
    """Exact reset-seed sequence the frozen code will produce for one cell (common to all 45 cells)."""
    if kind not in ("production", "pilot"):
        raise SeedRefused(f"unknown kind {kind}")
    if mode == "train-diagnoser":
        return []
    if not 1 <= episodes <= MAX_EPISODES[mode][kind]:
        raise SeedRefused(f"{mode}/{kind}: episodes {episodes} outside 1..{MAX_EPISODES[mode][kind]}")
    base = OVERRIDES[mode][kind]
    if mode == "calibrate":
        return [base + 900_000 + ep for ep in range(episodes)]
    if mode == "collect-diagnosis":
        return [base + 1_000_000 + 10_000 * s + ep for s in range(len(SHIFT_TYPES)) for ep in range(episodes)]
    if mode == "benchmark":
        return [base + 1_200_000 + s * 20_000 + ep for s in range(len(SHIFT_TYPES)) for ep in range(episodes)]
    raise SeedRefused(f"unknown mode {mode}")


def registry_ranges(registry: dict[str, Any]) -> dict[str, list[tuple[int, int]]]:
    """Every seed range per role in the frozen registry (assigned and reserved), read-only."""
    out: dict[str, list[tuple[int, int]]] = {}
    for role, v in registry["roles"].items():
        rng: list[tuple[int, int]] = []
        a = v.get("assigned", {})
        if "first" in a:
            rng.append((a["first"], a["last"]))
        for s in a.get("seeds", []):
            rng.append((s, s))
        for r in v.get("reserved", []):
            rng.append((r["first"], r["last"]))
        if "first" in v and "last" in v:
            rng.append((v["first"], v["last"]))
        out[role] = rng
    return out


def _inside(seed: int, ranges: Iterable[tuple[int, int]]) -> bool:
    return any(a <= seed <= b for a, b in ranges)


def audit_plan(registry: dict[str, Any], episodes: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Check block membership, role exclusivity, production/pilot disjointness, and registry state."""
    ranges = registry_ranges(registry)
    sets: dict[tuple[str, str], set[int]] = {}
    problems: list[str] = []
    for mode in ("calibrate", "collect-diagnosis", "benchmark"):
        role = BLOCK_ROLE[mode]
        reg = registry["roles"][role]
        if reg.get("seeds_assigned") is not False or reg.get("use") != "RESERVED_STAGE3_OUT_OF_SCOPE":
            problems.append(f"{role}: registry state changed ({reg.get('use')}, assigned={reg.get('seeds_assigned')})")
        for kind in ("production", "pilot"):
            s = set(seeds_for(mode, kind, episodes[mode][kind]))
            sets[(mode, kind)] = s
            outside = [x for x in s if not _inside(x, [(reg["first"], reg["last"])])]
            if outside:
                problems.append(f"{mode}/{kind}: {len(outside)} seeds outside {role}")
            for other, rr in ranges.items():
                if other != role and any(_inside(x, rr) for x in s):
                    problems.append(f"{mode}/{kind}: seeds inside another role {other}")
    keys = list(sets)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if sets[a] & sets[b]:
                problems.append(f"overlap {a} / {b}: {len(sets[a] & sets[b])}")
    return {"pass": not problems, "problems": problems,
            "counts": {f"{m}/{k}": len(v) for (m, k), v in sets.items()},
            "ranges": {f"{m}/{k}": [min(v), max(v)] for (m, k), v in sets.items() if v}}


@contextlib.contextmanager
def seed_override(v5: Any, mode: str, kind: str) -> Iterator[int]:
    """Set v5.SEED for one mode, then restore 0. Refuses when SEED is not 0 on entry."""
    if int(getattr(v5, "SEED")) != 0:
        raise SeedRefused(f"v5.SEED must be 0 before {mode}; found {v5.SEED}")
    value = OVERRIDES[mode][kind]
    v5.SEED = value
    try:
        yield value
    finally:
        v5.SEED = 0
    if int(v5.SEED) != 0:
        raise SeedRefused("v5.SEED not restored")


class ResetRecorder:
    """Wrap ``v5.make_shift_env`` in memory so every ``env.reset(seed=...)`` is recorded (sidecar)."""

    def __init__(self, v5: Any):
        self.v5, self.seeds, self._orig = v5, [], None

    def install(self) -> None:
        if self._orig is not None:
            raise SeedRefused("recorder already installed")
        self._orig = orig = self.v5.make_shift_env
        recorder = self

        def make(*args, **kwargs):
            env = orig(*args, **kwargs)
            reset = env.reset

            def recorded(*a, **kw):
                if "seed" not in kw or kw["seed"] is None:
                    raise SeedRefused("reset without an explicit seed")
                recorder.seeds.append(int(kw["seed"]))
                return reset(*a, **kw)
            env.reset = recorded
            return env
        self.v5.make_shift_env = make

    def uninstall(self) -> None:
        if self._orig is not None:
            self.v5.make_shift_env, self._orig = self._orig, None


def check_sidecar(observed: list[int], mode: str, kind: str, episodes: int, *, benchmark_controllers: int = 4) -> None:
    """The recorded sequence must equal the planned one exactly (benchmark: each seed once per controller)."""
    planned = seeds_for(mode, kind, episodes)
    if mode == "benchmark":
        planned = [s for s in planned for _ in range(benchmark_controllers)]
    if observed != planned:
        first = next((i for i, (a, b) in enumerate(zip(observed, planned)) if a != b), min(len(observed), len(planned)))
        raise SeedRefused(f"{mode}/{kind}: seed sequence differs from plan at index {first} "
                          f"(observed {len(observed)}, planned {len(planned)})")


def check_no_leakage(training_seeds: Iterable[int], evaluation_seeds: Iterable[int]) -> None:
    common = set(training_seeds) & set(evaluation_seeds)
    if common:
        raise SeedRefused(f"evaluation seeds appear in calibration/diagnosis data: {sorted(common)[:5]}")


def load_registry(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
