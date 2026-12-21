# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

pytestmark = [pytest.mark.cpu, pytest.mark.diffusion, pytest.mark.core_model]


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        stage_id=3,
        diffusion_model_runner_cls=None,
        diffusion_load_format="default",
        engine_backend=None,
        weight_backend=None,
    )


def _patch_worker_construction(mocker):
    mocker.patch.object(DiffusionWorker, "init_device")
    mocker.patch.object(DiffusionWorker, "load_model")
    mocker.patch.object(DiffusionWorker, "_create_profiler", return_value=None)
    mocker.patch.object(DiffusionWorker, "init_lora_manager")
    mocker.patch(
        "vllm_omni.diffusion.diffusion_engine.DiffusionEngine.resolve_model_runner_class",
        return_value=lambda **kwargs: SimpleNamespace(**kwargs),
    )


def test_diffusion_worker_timing_lifecycle_uses_worker_rank(monkeypatch, mocker, tmp_path):
    _patch_worker_construction(mocker)
    monkeypatch.setenv("VLLM_STARTUP_TIMING_DIR", str(tmp_path))
    start = mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.startup_timing.start")
    dump = mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.startup_timing.dump")

    worker = DiffusionWorker(local_rank=0, rank=3, od_config=_config())
    worker.dump_startup_timing()

    start.assert_called_once_with(3)
    dump.assert_called_once_with()


def test_diffusion_worker_timing_disabled_does_not_start_collector(monkeypatch, mocker):
    _patch_worker_construction(mocker)
    monkeypatch.delenv("VLLM_STARTUP_TIMING_DIR", raising=False)
    start = mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.startup_timing.start")
    dump = mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.startup_timing.dump")

    worker = DiffusionWorker(local_rank=0, rank=0, od_config=_config())
    worker.dump_startup_timing()

    start.assert_not_called()
    dump.assert_not_called()
