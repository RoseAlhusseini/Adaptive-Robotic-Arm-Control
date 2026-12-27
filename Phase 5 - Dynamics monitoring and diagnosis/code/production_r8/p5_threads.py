"""E-3: thread pinning for c-4 processes (PA-1.3). No scientific import happens here.

Two modes, chosen per host and recorded:
  "inherit"  laptop G-R1: keep R1's defaults (nothing set), only record what the process sees.
  "one"      c-4 (H-1 and every P5 process): OMP/MKL/OpenBLAS/NumExpr/VECLIB = 1 *before* numpy or torch is
             imported, then torch.set_num_threads(1) and torch.set_num_interop_threads(1) right after torch
             is imported. Native BLAS pools read the environment only at import, so pinning in a process that
             already imported numpy/torch is refused; use ``child_env`` for a fresh subprocess instead.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Mapping

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS")
MODES = ("inherit", "one")
NATIVE = ("numpy", "torch", "scipy", "sklearn", "mujoco")


class ThreadsRefused(RuntimeError):
    pass


def required_mode(host: str) -> str:
    if host == "c-4":
        return "one"
    if host == "laptop":
        return "inherit"
    raise ThreadsRefused(f"unknown host {host!r}")


def child_env(mode: str, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment for a fresh subprocess."""
    if mode not in MODES:
        raise ThreadsRefused(f"unknown thread mode {mode!r}")
    env = dict(os.environ if base is None else base)
    if mode == "one":
        env.update({k: "1" for k in THREAD_VARS})
    return env


def pin_before_imports(mode: str) -> dict[str, Any]:
    """In-process pinning; must run before any native numerical library is imported."""
    if mode not in MODES:
        raise ThreadsRefused(f"unknown thread mode {mode!r}")
    if mode == "one":
        loaded = [m for m in NATIVE if m in sys.modules]
        if loaded:
            raise ThreadsRefused(f"native libraries already imported ({loaded}); pin in a fresh process")
        os.environ.update({k: "1" for k in THREAD_VARS})
    return {"mode": mode, "env": {k: os.environ.get(k) for k in THREAD_VARS}}


def pin_torch(torch: Any, mode: str) -> dict[str, Any]:
    """Call right after torch is imported (before any parallel work)."""
    if mode == "one":
        if any(os.environ.get(k) != "1" for k in THREAD_VARS):
            raise ThreadsRefused("environment not pinned before import")
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:  # already initialised: record, then verify below
            pass
        if int(torch.get_num_threads()) != 1:
            raise ThreadsRefused(f"torch reports {torch.get_num_threads()} threads after pinning")
    return {"mode": mode, "torch_num_threads": int(torch.get_num_threads()),
            "torch_num_interop_threads": int(torch.get_num_interop_threads()),
            "env": {k: os.environ.get(k) for k in THREAD_VARS}}
