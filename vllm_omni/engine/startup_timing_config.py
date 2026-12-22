# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Small adapters for the upstream vLLM startup timing collector.

This module deliberately does not collect or aggregate timings. The collector
and its JSON schema live in vLLM PR #74339; Omni only gives each stage launch
an isolated, attributable output directory before the engine is constructed.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

VLLM_STARTUP_TIMING_DIR = "VLLM_STARTUP_TIMING_DIR"
_MISSING = object()
_STARTUP_TIMING_SCOPE_LOCK = RLock()


def get_startup_timing_root() -> str | None:
    """Return the timing root configured by the caller, without mutating env."""
    return os.environ.get(VLLM_STARTUP_TIMING_DIR) or None


def build_startup_timing_dir(
    root: str | os.PathLike[str] | None,
    *,
    stage_id: int | None,
    replica_id: int,
    launch_id: str | None,
) -> str | None:
    """Build a process-local report directory with stable Omni attribution."""
    if not root:
        return None

    path = Path(root)
    if stage_id is not None:
        path /= f"stage-{int(stage_id)}"
    path /= f"replica-{int(replica_id)}"
    if launch_id:
        path /= f"launch-{launch_id}"
    return str(path)


def configure_process_startup_timing(report_dir: str | os.PathLike[str] | None) -> None:
    """Enable upstream startup timing in the current child process.

    The environment write is intentionally performed only in the spawned
    process. When timing is requested, fail clearly if the vLLM runtime does
    not contain the API introduced by vLLM #74339.
    """
    if report_dir is None:
        return

    os.environ[VLLM_STARTUP_TIMING_DIR] = str(report_dir)
    _validate_startup_timing()


def _validate_startup_timing() -> None:
    try:
        from vllm.tracing import startup_timing
    except ImportError as exc:
        raise RuntimeError(
            "Omni startup timing requires a vLLM build containing startup_timing "
            "from vLLM #74339; install the pinned Omni dev build/backport before "
            "setting VLLM_STARTUP_TIMING_DIR."
        ) from exc

    missing = [name for name in ("start", "phase", "dump") if not callable(getattr(startup_timing, name, None))]
    if missing:
        raise RuntimeError(
            "Omni startup timing requires vLLM #74339; the loaded vLLM "
            f"startup_timing module is missing: {', '.join(missing)}"
        )


@contextmanager
def scoped_process_startup_timing(report_dir: str | os.PathLike[str] | None) -> Iterator[None]:
    """Temporarily expose an attributed report directory to the collector.

    Inline diffusion runs in the frontend process, while the upstream
    collector reads its output directory from both ``os.environ`` and the
    possibly cached ``vllm.envs`` module. Keep that state scoped to engine
    construction and the post-warmup dump, then restore it before the
    frontend handles requests. The lock protects the collector's process-local
    state if two inline stages are initialized concurrently.
    """
    if report_dir is None:
        yield
        return

    import vllm.envs as vllm_envs

    report_dir = str(report_dir)
    with _STARTUP_TIMING_SCOPE_LOCK:
        previous_env = os.environ.get(VLLM_STARTUP_TIMING_DIR, _MISSING)
        previous_module_value = vllm_envs.__dict__.get(VLLM_STARTUP_TIMING_DIR, _MISSING)
        os.environ[VLLM_STARTUP_TIMING_DIR] = report_dir
        # vLLM may have cached the lazy environment lookup. An explicit,
        # process-local module value makes the upstream collector see this
        # launch without disabling or mutating the global env cache.
        vllm_envs.__dict__[VLLM_STARTUP_TIMING_DIR] = report_dir
        try:
            _validate_startup_timing()
            yield
        finally:
            if previous_env is _MISSING:
                os.environ.pop(VLLM_STARTUP_TIMING_DIR, None)
            else:
                os.environ[VLLM_STARTUP_TIMING_DIR] = str(previous_env)
            if previous_module_value is _MISSING:
                vllm_envs.__dict__.pop(VLLM_STARTUP_TIMING_DIR, None)
            else:
                vllm_envs.__dict__[VLLM_STARTUP_TIMING_DIR] = previous_module_value
