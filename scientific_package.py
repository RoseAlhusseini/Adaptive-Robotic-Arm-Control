"""Repository-local delivery paths and verified selected assets (stdlib only).

Relative CLI paths are relative to this repository, never the process CWD.
This module never imports a simulator or unpickles a checkpoint.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

REPO = Path(__file__).resolve().parent
PHASE1 = REPO / "Phase 1 - Simulation and IK PID baseline" / "code"
PHASE2 = REPO / "Phase 2 - Bounded residual learning" / "code"
OUTPUTS = REPO / "outputs" / "scientific_delivery"
METHODS = ("PPO", "SAC", "A2C", "DDPG", "TD3")
TASKS = ("pick_and_place", "push", "switch")
SEEDS = (11, 22, 33)


def repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO / path).resolve()


def output_path(value: str | Path) -> Path:
    path = repo_path(value)
    # All delivery writes are isolated. Historical folders and external paths
    # cannot become output/cache directories through a CLI typo or a symlink.
    if OUTPUTS.resolve() not in path.parents:
        raise ValueError(f"output must be a subdirectory of {OUTPUTS}: {path}")
    return path


def install_import_paths() -> None:
    for path in reversed((REPO, PHASE1, PHASE2)):
        text = str(path)
        if text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_path(role: str) -> Path:
    if role not in ("pure", "residual"):
        raise ValueError(f"unknown checkpoint role: {role}")
    name = "pure_rl_selected_checkpoints.zip" if role == "pure" else "residual_selected_checkpoints.zip"
    return REPO / "release-assets" / name


def members(role: str, task: str, algorithm: str, seed: int) -> tuple[str, str]:
    if role not in ("pure", "residual") or task not in TASKS or algorithm not in METHODS or seed not in SEEDS:
        raise ValueError("selected checkpoints require a known role/task/method and training seed 11, 22 or 33")
    stem = f"{role}/{task}/{algorithm}/seed_{seed}"
    return f"{stem}/selected_model.zip", f"{stem}/selected_vecnormalize.pkl"


@lru_cache(maxsize=4)
def _verified_index(path: Path, size: int, mtime_ns: int) -> dict[str, str]:
    manifest = json.loads((REPO / "release-assets/CHECKPOINT_ASSETS_MANIFEST.json").read_text(encoding="utf-8"))
    expected = next(x for x in manifest if x["asset"] == path.name)
    if sha256(path) != expected["sha256"] or size != expected["bytes"]:
        raise ValueError(f"release archive hash/size mismatch: {path}")
    with zipfile.ZipFile(path) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("duplicate archive members")
        index = {}
        for line in archive.read("SHA256SUMS.txt").decode("utf-8-sig").splitlines():
            digest, name = line.split(maxsplit=1)
            name = name.lstrip(" *")
            if name in index or len(digest) != 64:
                raise ValueError("invalid archive checksum index")
            index[name] = digest
    return index


def pair_bytes(role: str, task: str, algorithm: str, seed: int, archive=None):
    path = repo_path(archive) if archive else archive_path(role)
    stat = path.stat()  # missing archives fail before outputs or runtime imports
    index = _verified_index(path, stat.st_size, stat.st_mtime_ns)
    names = members(role, task, algorithm, seed)
    with zipfile.ZipFile(path) as bundle:
        data = tuple(bundle.read(name) for name in names)
    for name, content in zip(names, data):
        if hashlib.sha256(content).hexdigest() != index[name]:
            raise ValueError(f"checkpoint member hash mismatch: {name}")
    return path, names, data, tuple(index[name] for name in names)


def resolve_pair(role, task, algorithm, seed, *, model=None, normalizer=None,
                 checkpoint_root=None, archive=None, cache=None, materialize=False):
    """Check identity against the verified release; optionally prepare new copies.

    Neither missing explicit files nor a mismatched pair falls back to another
    policy. Existing cache files must match; they are never overwritten.
    """
    if bool(model) != bool(normalizer):
        raise ValueError("--model and --normalizer must be supplied together")
    if model and checkpoint_root:
        raise ValueError("explicit files and --checkpoint-root are mutually exclusive")
    path, names, data, hashes = pair_bytes(role, task, algorithm, seed, archive)
    if model:
        paths = (repo_path(model), repo_path(normalizer))
    elif checkpoint_root:
        paths = tuple(repo_path(checkpoint_root) / name for name in names)
    elif materialize:
        root = output_path(cache or OUTPUTS / "assets")
        paths = tuple(root / name for name in names)
        for target, content in zip(paths, data):
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with target.open("xb") as stream:
                    stream.write(content)
            except FileExistsError:
                pass
    else:
        paths = (None, None)
    for target, digest in zip(paths, hashes):
        if target is not None and (not target.is_file() or sha256(target) != digest):
            raise ValueError(f"missing or mismatched selected checkpoint file: {target}")
    with zipfile.ZipFile(io.BytesIO(data[0])) as model_zip:
        metadata = json.loads(model_zip.read("data"))
    return {"model": paths[0], "normalizer": paths[1], "archive": str(path),
            "model_member": names[0], "normalizer_member": names[1],
            "model_sha256": hashes[0], "normalizer_sha256": hashes[1],
            "model_internal_timesteps": int(metadata["num_timesteps"])}


def add_asset_arguments(parser, *, role="residual", single=True):
    parser.add_argument("--checkpoint-archive", type=Path, default=archive_path(role))
    parser.add_argument("--checkpoint-root", type=Path, help="Root containing residual/ or pure/ archive members")
    if single:
        parser.add_argument("--model", type=Path, help="Explicit selected policy; requires --normalizer")
        parser.add_argument("--normalizer", type=Path, help="Explicit matching selected normalizer")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / role)
    parser.add_argument("--check-paths", action="store_true", help="Verify paths/hashes offline; no simulator imports or writes")


def source_path(name: str, runner: str | Path) -> Path:
    """Map original workspace provenance names onto packaged sources."""
    if name.endswith("/run_comparison.py"):
        return Path(runner).resolve()
    return (PHASE2 if name == "hybrid_residual_rl_v2.py" else PHASE1) / name


def offline_preflight(kind: str):
    """Allow packaged CLI preflight before optional scientific dependencies load."""
    if "--check-paths" not in sys.argv:
        return
    parser = argparse.ArgumentParser()
    role = "pure" if kind == "pure" else "residual"
    add_asset_arguments(parser, role=role, single=kind not in ("phase1",))
    if kind in ("phase1", "v2"):
        parser.set_defaults(output_root=OUTPUTS / kind)
    parser.add_argument("--task", choices=TASKS, default="push")
    parser.add_argument("--algorithm", choices=METHODS, default="SAC" if kind == "v2" else "PPO")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--checkpoint-seed", type=int, default=11)
    parser.add_argument("--role", choices=("pure", "residual"), default=role)
    parser.add_argument("--gating", choices=("constant", "error", "phase"), default="phase")
    parser.add_argument("--no-recovery", action="store_true")
    args, _ = parser.parse_known_args()
    if args.role != role:
        parser.error(f"this delivery runner uses {role} selected checkpoints")
    if kind == "v2" and args.algorithm != "SAC":
        parser.error("historical V2 runner loads SAC policies only")
    if kind == "v2" and (args.gating != "phase" or (args.task == "pick_and_place" and args.no_recovery)):
        parser.error("release policies require phase gating and Pick-and-Place recovery ON")
    result = {"repository": str(REPO), "output_root": str(output_path(args.output_root)),
              "physics_interactions": 0, "writes": False}
    if kind != "phase1":
        result["pair"] = resolve_pair(role, args.task, args.algorithm,
            args.checkpoint_seed if kind == "v2" else args.seed,
            model=args.model, normalizer=args.normalizer,
            checkpoint_root=args.checkpoint_root, archive=args.checkpoint_archive)
    else:
        for scene in ("push.xml", "switch.xml", "pick_and_place.xml"):
            if not (PHASE1 / scene).is_file():
                raise FileNotFoundError(scene)
    print(json.dumps(result, indent=2, default=str))
    raise SystemExit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare verified release copies only; no simulation")
    parser.add_argument("--prepare-checkpoints", choices=("pure", "residual"), required=True)
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "assets")
    args = parser.parse_args()
    for task in TASKS:
        for method in METHODS:
            for seed in SEEDS:
                resolve_pair(args.prepare_checkpoints, task, method, seed,
                             cache=args.output_root, materialize=True)
    print(json.dumps({"prepared_pairs": 45, "root": str(output_path(args.output_root)), "physics_interactions": 0}))
