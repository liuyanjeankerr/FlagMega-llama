import os
import subprocess
import sys

import pytest

from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.evaluator import (
    CheckpointWeightResolver,
    TorchEvaluator,
    create_paged_attention_state,
)
from flagmega.errors import RuntimeContractError
from flagmega.importer import import_qwen3_model
from flagmega.options import CompileOptions
from flagmega.runtime import load as load_runtime
from flagmega.serving import TextGenerationEngine
from flagmega.serving.backend import ArtifactBackend

from .helpers import full_checkpoint_wmma


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    os.environ.get("FLAGMEGA_RUN_CPU_INTEGRATION") != "1",
    reason="Set FLAGMEGA_RUN_CPU_INTEGRATION=1 to build and run the CPU model tests",
)


@pytest.fixture(scope="module")
def cpu_model(tmp_path_factory):
    checkpoint = full_checkpoint_wmma(num_hidden_layers=2)
    imported = import_qwen3_model(
        checkpoint, execution_phase="decode", num_tokens=1,
        block_size=2, num_blocks=3,
    )
    compiled = Compiler(
        CompileOptions(target="cpu-aarch64", codegen_backend="cpp")
    ).compile(imported).module
    artifact = write_artifact(
        compiled,
        tmp_path_factory.mktemp("cpu-qwen3") / "two-layer",
        target="cpu-aarch64",
        checkpoint=checkpoint,
        emit_executable=True,
        codegen_backend="cpp",
    )
    return checkpoint, imported, artifact


@pytest.fixture(scope="module", params=(1, 4))
def cpu_worker_model(request, tmp_path_factory):
    checkpoint = full_checkpoint_wmma(num_hidden_layers=2)
    imported = import_qwen3_model(
        checkpoint, execution_phase="decode", num_tokens=1,
        block_size=2, num_blocks=3,
    )
    workers = request.param
    compiled = Compiler(CompileOptions(
        target="cpu-aarch64", codegen_backend="cpp",
        execution_policy="cpu-worker/v1", worker_count=workers,
    )).compile(imported).module
    artifact = write_artifact(
        compiled,
        tmp_path_factory.mktemp("cpu-qwen3-worker") / f"two-layer-{workers}",
        target="cpu-aarch64", checkpoint=checkpoint,
        emit_executable=True, codegen_backend="cpp",
    )
    return workers, checkpoint, imported, artifact


def _poison_scratch(runtime):
    for name in ("workspace", "block_local_data"):
        if name in runtime._pool_values:
            runtime._pool_values[name].fill_(0xA5)


def _decode_and_compare(
    runtime, evaluator, imported, state, reference_state, token,
    logits, next_token, *, prepare_count=1,
):
    _poison_scratch(runtime)
    logits.fill_(torch.nan)
    next_token.fill_(-1)
    input_ids = torch.tensor([token], dtype=torch.int32)
    expected_logits, expected_token, _ = evaluator.run(
        imported,
        {"input_ids": input_ids, "paged_attention_kv_cache": reference_state},
    )
    for _ in range(prepare_count):
        runtime.prepare(input_ids, state, logits=logits, next_token=next_token)
    runtime.run_into(logits, next_token, input_ids, state)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(expected_logits).all()
    torch.testing.assert_close(logits, expected_logits, atol=0.15, rtol=0.04)
    assert next_token.item() == expected_token.item()
    assert torch.isfinite(state.kv_caches.float()).all()
    assert torch.isfinite(reference_state.kv_caches.float()).all()
    torch.testing.assert_close(
        state.kv_caches, reference_state.kv_caches, atol=1 / 64, rtol=0.04
    )
    assert state.sequence_length == reference_state.sequence_length
    assert torch.equal(state.query_start_loc, reference_state.query_start_loc)
    assert torch.equal(state.seq_lens, reference_state.seq_lens)
    assert torch.equal(state.slot_mapping, reference_state.slot_mapping)


def _assert_generation_matches_evaluator(
    checkpoint, imported, backend, prompt, result,
):
    reference_state = create_paged_attention_state(
        backend.model.state_config, device="cpu"
    )
    evaluator = TorchEvaluator(CheckpointWeightResolver(checkpoint, device="cpu"))
    expected = []
    consumed = (*prompt, *result.token_ids[:-1])
    for index, token in enumerate(consumed):
        input_ids = torch.tensor([token], dtype=torch.int32)
        _, next_token, _ = evaluator.run(
            imported,
            {"input_ids": input_ids, "paged_attention_kv_cache": reference_state},
        )
        if index >= len(prompt) - 1:
            expected.append(next_token.item())
    assert result.token_ids == tuple(expected)
    assert reference_state.sequence_length == backend.length
    return consumed


def test_cpu_two_layer_decode_matches_evaluator(cpu_model):
    checkpoint, imported, artifact = cpu_model
    runtime = load_runtime(artifact, device="cpu")
    try:
        state = runtime.create_state()
        reference_state = create_paged_attention_state(runtime.state_config, device="cpu")
        evaluator = TorchEvaluator(CheckpointWeightResolver(checkpoint, device="cpu"))
        logits, next_token = runtime.create_outputs()
        for token, prepare_count in zip((3, 5), (2, 0), strict=True):
            _decode_and_compare(
                runtime, evaluator, imported, state, reference_state, token,
                logits, next_token, prepare_count=prepare_count,
            )
        assert runtime.prepare_count == 2
    finally:
        runtime.close()


def test_cpu_worker_two_layer_decode_matches_evaluator(cpu_worker_model):
    workers, checkpoint, imported, artifact = cpu_worker_model
    runtime = load_runtime(artifact, device="cpu")
    try:
        state = runtime.create_state()
        reference_state = create_paged_attention_state(runtime.state_config, device="cpu")
        evaluator = TorchEvaluator(CheckpointWeightResolver(checkpoint, device="cpu"))
        logits, next_token = runtime.create_outputs()
        for token in (3, 5):
            _decode_and_compare(
                runtime, evaluator, imported, state, reference_state, token,
                logits, next_token,
            )
    finally:
        runtime.close()


def test_cpu_worker_serving_threads_configure_the_real_team(cpu_worker_model):
    workers, checkpoint, imported, artifact = cpu_worker_model
    selected = max(1, workers // 2)
    backend = ArtifactBackend.load(
        artifact, device="cpu", cuda_graph=False, warmups=0, worker_count=selected,
    )
    try:
        library = backend.model._library_handle
        assert library.worker_count == workers
        assert library.selected_worker_count == selected
        info = backend.info()
        assert info["execution_policy"] == "cpu-worker/v1"
        assert info["artifact_worker_count"] == workers
        assert info["runtime_worker_count"] == selected
        result = TextGenerationEngine(backend).generate((3, 5), max_new_tokens=2)
        _assert_generation_matches_evaluator(
            checkpoint, imported, backend, (3, 5), result,
        )
    finally:
        backend.close()


def test_cpu_worker_two_layer_crosses_permuted_pages(cpu_worker_model):
    _, checkpoint, imported, artifact = cpu_worker_model
    runtime = load_runtime(artifact, device="cpu")
    try:
        state = runtime.create_state()
        reference_state = create_paged_attention_state(runtime.state_config, device="cpu")
        page_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
        state.block_table.copy_(page_table)
        reference_state.block_table.copy_(page_table)
        evaluator = TorchEvaluator(CheckpointWeightResolver(checkpoint, device="cpu"))
        logits, next_token = runtime.create_outputs()
        for token in (3, 5, 7, 11, 13, 17):
            _decode_and_compare(
                runtime, evaluator, imported, state, reference_state, token,
                logits, next_token,
            )
        assert state.sequence_length == runtime.state_config.max_sequence_length == 6
    finally:
        runtime.close()


def test_cpu_worker_two_layer_rejects_reduced_team(cpu_worker_model):
    workers, _, _, artifact = cpu_worker_model
    if workers == 1:
        pytest.skip("The four-worker artifact exercises team reduction")
    program = r'''
import torch
from flagmega.errors import RuntimeContractError
from flagmega.runtime import load
import sys
runtime = load(sys.argv[1], device="cpu")
state = runtime.create_state()
input_ids = torch.tensor([3], dtype=torch.int32)
logits, next_token = runtime.create_outputs()
logits.fill_(torch.nan)
next_token.fill_(-1)
runtime.prepare(input_ids, state, logits=logits, next_token=next_token)
try:
    runtime.run_into(logits, next_token, input_ids, state)
except RuntimeContractError as error:
    assert "error -2" in str(error), str(error)
    assert state.sequence_length == 0
    assert torch.isnan(logits).all()
    assert next_token.item() == -1
else:
    raise AssertionError("A reduced worker team entered the model")
finally:
    runtime.close()
'''
    subprocess.run(
        [sys.executable, "-c", program, str(artifact)], check=True,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"}, timeout=60,
    )


def test_cpu_two_layer_crosses_permuted_pages_and_rejects_overflow(cpu_model):
    checkpoint, imported, artifact = cpu_model
    runtime = load_runtime(artifact, device="cpu")
    try:
        state = runtime.create_state()
        reference_state = create_paged_attention_state(runtime.state_config, device="cpu")
        page_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
        state.block_table.copy_(page_table)
        reference_state.block_table.copy_(page_table)
        evaluator = TorchEvaluator(CheckpointWeightResolver(checkpoint, device="cpu"))
        logits, next_token = runtime.create_outputs()
        for token in (3, 5, 7, 11, 13, 17):
            _decode_and_compare(
                runtime, evaluator, imported, state, reference_state, token,
                logits, next_token,
            )
        assert state.sequence_length == runtime.state_config.max_sequence_length == 6
        kv_before = state.kv_caches.clone()
        logits_before = logits.clone()
        token_before = next_token.clone()
        overflow = torch.tensor([19], dtype=torch.int32)
        with pytest.raises(RuntimeContractError, match="capacity"):
            runtime.prepare(overflow, state, logits=logits, next_token=next_token)
        with pytest.raises(RuntimeContractError, match="capacity"):
            runtime.run_into(logits, next_token, overflow, state)
        assert state.sequence_length == 6
        assert torch.equal(state.kv_caches, kv_before)
        assert torch.equal(logits, logits_before)
        assert torch.equal(next_token, token_before)

        state.seq_lens.fill_(2)
        state.block_table.copy_(torch.tensor([[2, 2, 1]], dtype=torch.int32))
        with pytest.raises(RuntimeContractError, match="must not alias"):
            runtime.prepare(overflow, state, logits=logits, next_token=next_token)
        assert state.sequence_length == 2
        assert torch.equal(state.kv_caches, kv_before)
    finally:
        runtime.close()



def test_cpu_launch_rejects_reduced_openmp_team(cpu_model):
    _, _, artifact = cpu_model
    program = r'''
import torch
from flagmega.errors import RuntimeContractError
from flagmega.runtime import load
import sys
runtime = load(sys.argv[1], device="cpu")
state = runtime.create_state()
input_ids = torch.tensor([3], dtype=torch.int32)
logits, next_token = runtime.create_outputs()
runtime.prepare(input_ids, state, logits=logits, next_token=next_token)
try:
    runtime.run_into(logits, next_token, input_ids, state)
except RuntimeContractError as error:
    assert "error -2" in str(error), str(error)
    assert state.sequence_length == 0
else:
    raise AssertionError("A reduced OpenMP team entered the kernel")
finally:
    runtime.close()
'''
    environment = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    subprocess.run(
        [sys.executable, "-c", program, str(artifact)],
        check=True,
        env=environment,
        timeout=60,
    )


def test_cpu_generation_feeds_back_tokens_and_resets(cpu_model):
    _assert_generation_feeds_back_tokens_and_resets(*cpu_model)


def test_cpu_worker_generation_feeds_back_tokens_and_resets(cpu_worker_model):
    _, checkpoint, imported, artifact = cpu_worker_model
    _assert_generation_feeds_back_tokens_and_resets(checkpoint, imported, artifact)


def _assert_generation_feeds_back_tokens_and_resets(checkpoint, imported, artifact):
    backend = ArtifactBackend.load(
        artifact, device="cpu", cuda_graph=False, warmups=0
    )
    prompt = (3, 5, 7)
    try:
        engine = TextGenerationEngine(backend)
        first = None
        for current_prompt, max_new_tokens in (
            (prompt, 3),
            ((3, 5, 11), 2),
            ((13,), 2),
        ):
            _poison_scratch(backend.model)
            backend.logits.fill_(torch.nan)
            backend.token.fill_(-1)
            result = engine.generate(current_prompt, max_new_tokens=max_new_tokens)
            consumed = _assert_generation_matches_evaluator(
                checkpoint, imported, backend, current_prompt, result,
            )
            assert engine.cached_tokens == consumed
            assert backend.length == len(consumed)
            assert backend.state.sequence_length == backend.length
            if first is None:
                first = result

        engine.reset()
        assert engine.cached_tokens == ()
        assert backend.length == backend.state.sequence_length == 0
        assert not backend.state.kv_caches.any()
        repeated = engine.generate(prompt, max_new_tokens=3)
        assert repeated.token_ids == first.token_ids
        engine.reset()
        different_prompt = (17, 19)
        different = engine.generate(different_prompt, max_new_tokens=2)
        _assert_generation_matches_evaluator(
            checkpoint, imported, backend, different_prompt, different,
        )
        engine.reset()
        with pytest.raises(ValueError, match="capacity"):
            engine.generate((3, 5, 7, 11), max_new_tokens=3)
        assert engine.cached_tokens == ()
        assert backend.length == backend.state.sequence_length == 0

        stopping = TextGenerationEngine(
            backend, eos_token_ids=first.token_ids[:1]
        )
        stopped = stopping.generate(prompt, max_new_tokens=3)
        assert stopped.finish_reason == "eos"
        assert stopped.token_ids == first.token_ids[:1]
        _assert_generation_matches_evaluator(
            checkpoint, imported, backend, prompt, stopped,
        )
        stopping.reset()
        ignored = stopping.generate(prompt, max_new_tokens=3, ignore_eos=True)
        assert ignored.finish_reason == "length"
        assert ignored.token_ids == first.token_ids
        _assert_generation_matches_evaluator(
            checkpoint, imported, backend, prompt, ignored,
        )
        stopping.reset()
        assert backend.length == backend.state.sequence_length == 0
    finally:
        backend.close()
