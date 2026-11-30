"""Chunked prefill on the CPU target: compiled M>1 entry and its serving use."""

import os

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
from .test_cpu_full_model_runtime import (
    _assert_generation_matches_evaluator,
    _poison_scratch,
)


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    os.environ.get("FLAGMEGA_RUN_CPU_INTEGRATION") != "1",
    reason="Set FLAGMEGA_RUN_CPU_INTEGRATION=1 to build and run the CPU model tests",
)

PAGES = {"block_size": 2, "num_blocks": 8}
POLICIES = {
    "emulated": {"execution_policy": "emulated-grid/v1"},
    "worker-1": {"execution_policy": "cpu-worker/v1", "worker_count": 1},
    "worker-4": {"execution_policy": "cpu-worker/v1", "worker_count": 4},
}


def _emit(checkpoint, phase, tokens, policy, root):
    imported = import_qwen3_model(
        checkpoint, execution_phase=phase, num_tokens=tokens, **PAGES
    )
    compiled = Compiler(
        CompileOptions(target="cpu-aarch64", codegen_backend="cpp", **POLICIES[policy])
    ).compile(imported).module
    artifact = write_artifact(
        compiled, root / f"{phase}-{tokens}-{policy}", target="cpu-aarch64",
        checkpoint=checkpoint, emit_executable=True, codegen_backend="cpp",
    )
    return imported, artifact


@pytest.fixture(scope="module", params=[("emulated", 3), ("worker-1", 3), ("worker-4", 3), ("emulated", 5)])
def chunk_model(request, tmp_path_factory):
    policy, tokens = request.param
    checkpoint = full_checkpoint_wmma(num_hidden_layers=2)
    root = tmp_path_factory.mktemp("cpu-qwen3-prefill")
    imported, artifact = _emit(checkpoint, "prefill", tokens, policy, root)
    decode_imported, decode_artifact = _emit(checkpoint, "decode", 1, policy, root)
    return policy, tokens, checkpoint, imported, artifact, decode_imported, decode_artifact


def _permute_pages(state):
    state.block_table.copy_(torch.tensor([[1, 0, 3, 2, 5, 4, 7, 6]], dtype=torch.int32))


def test_cpu_prefill_chunk_matches_evaluator(chunk_model):
    _, tokens, checkpoint, imported, artifact, _, _ = chunk_model
    runtime = load_runtime(artifact, device="cpu")
    try:
        assert runtime.result_kind == "logits_state"
        assert runtime.num_tokens == tokens
        assert runtime.state_config.max_sequence_length == 16
        state = runtime.create_state()
        reference = create_paged_attention_state(runtime.state_config, device="cpu")
        _permute_pages(state)
        _permute_pages(reference)
        evaluator = TorchEvaluator(CheckpointWeightResolver(checkpoint, device="cpu"))
        logits = runtime.create_outputs()
        for index, first in enumerate((3, 11, 29)):
            _poison_scratch(runtime)
            logits.fill_(torch.nan)
            input_ids = torch.tensor(
                range(first, first + tokens), dtype=torch.int32)
            expected = evaluator.run(
                imported,
                {"input_ids": input_ids, "paged_attention_kv_cache": reference},
            )[0]
            if index == 0:
                runtime.prepare(input_ids, state, logits=logits)
            runtime.run_into(logits, input_ids, state)
            assert torch.isfinite(logits).all() and torch.isfinite(expected).all()
            torch.testing.assert_close(logits, expected, atol=0.15, rtol=0.04)
            assert state.sequence_length == reference.sequence_length == tokens * (index + 1)
            torch.testing.assert_close(
                state.kv_caches, reference.kv_caches, atol=1 / 64, rtol=0.04
            )
            assert torch.equal(state.query_start_loc, reference.query_start_loc)
            assert torch.equal(state.seq_lens, reference.seq_lens)
            assert torch.equal(state.slot_mapping, reference.slot_mapping)

        state.seq_lens.fill_(runtime.state_config.max_sequence_length - tokens + 1)
        cache_before, logits_before = state.kv_caches.clone(), logits.clone()
        overflow = torch.tensor(range(tokens), dtype=torch.int32)
        with pytest.raises(RuntimeContractError, match="capacity"):
            runtime.run_into(logits, overflow, state)
        assert state.sequence_length == 16 - tokens + 1
        assert torch.equal(state.kv_caches, cache_before)
        assert torch.equal(logits, logits_before)
    finally:
        runtime.close()


def test_cpu_chunk_prefill_serving_matches_token_scan(chunk_model):
    policy, tokens, checkpoint, _, artifact, decode_imported, decode_artifact = chunk_model
    workers = POLICIES[policy].get("worker_count")
    backend = ArtifactBackend.load(
        artifact=decode_artifact, device="cpu", cuda_graph=False, warmups=0,
        worker_count=workers, prefill_artifact=artifact,
    )
    try:
        assert backend.info()["prefill"] == "compiled_chunk_scan"
        assert backend.info()["prefill_chunk_tokens"] == tokens
        engine = TextGenerationEngine(backend)
        two_chunks = tuple(range(3, 3 + 2 * tokens))
        with_tail = tuple(range(5, 5 + tokens + 2))
        first = None
        for prompt in ((3,), (11, 13), two_chunks, with_tail):
            _poison_scratch(backend.model)
            _poison_scratch(backend.prefill_model)
            result = engine.generate(prompt, max_new_tokens=3)
            consumed = _assert_generation_matches_evaluator(
                checkpoint, decode_imported, backend, prompt, result
            )
            assert engine.cached_tokens == consumed
            if prompt == two_chunks:
                first = result
            engine.reset()

        engine.generate(two_chunks, max_new_tokens=3)
        longer = engine.generate((*two_chunks, 17, 19), max_new_tokens=3)
        _assert_generation_matches_evaluator(
            checkpoint, decode_imported, backend, (*two_chunks, 17, 19), longer
        )
        engine.reset()
        assert engine.generate(two_chunks, max_new_tokens=3).token_ids == first.token_ids
        engine.reset()
        with pytest.raises(ValueError, match="capacity"):
            engine.generate(tuple(range(15)), max_new_tokens=3)
        assert engine.cached_tokens == () and backend.length == 0
    finally:
        backend.close()
