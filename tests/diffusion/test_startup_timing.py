# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
import threading
import time
from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.inline_stage_diffusion_client import InlineStageDiffusionClient
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.engine.startup_timing_config import scoped_process_startup_timing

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


def _inline_metadata() -> SimpleNamespace:
    return SimpleNamespace(
        stage_id=7,
        replica_id=2,
        final_output=True,
        final_output_type="image",
        model_stage=None,
        default_sampling_params=SimpleNamespace(),
        requires_multimodal_data=False,
        custom_process_input_func=None,
        engine_input_source=[],
    )


class _InlineExecutor:
    def __init__(self) -> None:
        self.rpc_calls: list[tuple[str, int | None, bool]] = []

    def register_failure_callback(self, callback) -> None:
        self.callback = callback

    def collective_rpc(self, method, *, unique_reply_rank=None, exec_all_ranks=False, **kwargs):
        self.rpc_calls.append((method, unique_reply_rank, exec_all_ranks))


class _InlineEngine:
    def __init__(self) -> None:
        self.executor = _InlineExecutor()

    def close(self) -> None:
        pass


def test_inline_timing_is_attributed_and_restores_frontend_state(monkeypatch, mocker, tmp_path):
    import vllm.envs as vllm_envs

    monkeypatch.setenv("VLLM_STARTUP_TIMING_DIR", str(tmp_path))
    missing = object()
    previous_cached_value = vllm_envs.__dict__.get("VLLM_STARTUP_TIMING_DIR", missing)
    engines = [_InlineEngine(), _InlineEngine()]
    observed: list[tuple[str, str]] = []

    def make_engine(_config):
        import vllm.envs as vllm_envs

        observed.append((os.environ["VLLM_STARTUP_TIMING_DIR"], vllm_envs.VLLM_STARTUP_TIMING_DIR))
        return engines[len(observed) - 1]

    mocker.patch.object(InlineStageDiffusionClient, "_enrich_config")
    mocker.patch.object(DiffusionEngine, "make_engine", side_effect=make_engine)
    clients = [
        InlineStageDiffusionClient("tiny", SimpleNamespace(max_num_seqs=1), _inline_metadata()),
        InlineStageDiffusionClient("tiny", SimpleNamespace(max_num_seqs=1), _inline_metadata()),
    ]

    assert len(observed) == 2
    assert all("/stage-7/replica-2/launch-" in env for env, _ in observed)
    assert all(env == cached_env for env, cached_env in observed)
    assert observed[0][0] != observed[1][0]
    assert all(engine.executor.rpc_calls == [("dump_startup_timing", 0, True)] for engine in engines)
    assert os.environ["VLLM_STARTUP_TIMING_DIR"] == str(tmp_path)
    assert vllm_envs.__dict__.get("VLLM_STARTUP_TIMING_DIR", missing) is previous_cached_value
    for client in clients:
        client.shutdown()


def test_inline_timing_scope_restores_state_on_exception(monkeypatch, tmp_path):
    import vllm.envs as vllm_envs

    monkeypatch.delenv("VLLM_STARTUP_TIMING_DIR", raising=False)
    missing = object()
    previous_cached_value = vllm_envs.__dict__.get("VLLM_STARTUP_TIMING_DIR", missing)

    with pytest.raises(RuntimeError, match="startup failure"):
        with scoped_process_startup_timing(tmp_path / "stage-9"):
            raise RuntimeError("startup failure")

    assert "VLLM_STARTUP_TIMING_DIR" not in os.environ
    assert vllm_envs.__dict__.get("VLLM_STARTUP_TIMING_DIR", missing) is previous_cached_value


def test_inline_timing_scopes_are_serialized_and_isolated(monkeypatch, tmp_path):
    import vllm.envs as vllm_envs

    monkeypatch.delenv("VLLM_STARTUP_TIMING_DIR", raising=False)
    observations: list[tuple[str, str]] = []
    barrier = threading.Barrier(2)

    def launch(report_dir: str) -> None:
        barrier.wait()
        with scoped_process_startup_timing(report_dir):
            import vllm.envs as current_envs

            observations.append((os.environ["VLLM_STARTUP_TIMING_DIR"], current_envs.VLLM_STARTUP_TIMING_DIR))
            time.sleep(0.02)

    threads = [
        threading.Thread(target=launch, args=(str(tmp_path / "launch-a"),)),
        threading.Thread(target=launch, args=(str(tmp_path / "launch-b"),)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)
        assert not thread.is_alive()

    assert sorted(observations) == sorted(
        [
            (str(tmp_path / "launch-a"), str(tmp_path / "launch-a")),
            (str(tmp_path / "launch-b"), str(tmp_path / "launch-b")),
        ]
    )
    assert "VLLM_STARTUP_TIMING_DIR" not in os.environ
    assert "VLLM_STARTUP_TIMING_DIR" not in vllm_envs.__dict__


def test_inline_timing_disabled_does_not_dump(monkeypatch, mocker):
    monkeypatch.delenv("VLLM_STARTUP_TIMING_DIR", raising=False)
    engine = _InlineEngine()
    mocker.patch.object(InlineStageDiffusionClient, "_enrich_config")
    mocker.patch.object(DiffusionEngine, "make_engine", return_value=engine)

    client = InlineStageDiffusionClient("tiny", SimpleNamespace(max_num_seqs=1), _inline_metadata())

    assert engine.executor.rpc_calls == []
    client.shutdown()
