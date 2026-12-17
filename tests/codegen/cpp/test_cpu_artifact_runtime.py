# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import concurrent.futures
import ctypes
from dataclasses import replace
import json
import os
import platform
import subprocess
import sys

import pytest

from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.codegen.cpp import describe_cpp_package, toolchain_available
from flagmega.codegen.cpp.build import default_cpu_worker_count
from flagmega.codegen.cpp.renderer import _describe_cpp_entry
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError, CodegenError, RuntimeContractError
from flagmega.evaluator import (
    DictWeightResolver,
    PagedAttentionStateConfig,
    TorchEvaluator,
    create_paged_attention_state,
)
from flagmega.importer import MemoryCheckpoint, TensorInfo
from flagmega.options import CompileOptions
from flagmega.passes.tir.bufferize import NttBufferizationPolicy
from flagmega.passes.tir.fuse_distributed_ops import fuse_distributed_ops
from flagmega.passes.rewriter import DataflowPass
from flagmega.rules.neutral import decompose_rms_norm_rule
from flagmega.runtime import load
from flagmega.selection import override_plan
from flagmega.targets.cpu_aarch64 import CpuAarch64Target
from tests.passes.test_fuse_qkv_statistics import qkv_statistics_graph


torch = pytest.importorskip("torch")
TARGET = "cpu-aarch64"
pytestmark = pytest.mark.skipif(
    platform.machine().lower() not in {"arm64", "aarch64"}
    or not toolchain_available(TARGET),
    reason="An AArch64 CPU C++ toolchain is required",
)


def _compile(module, *, block_local=True, execution_policy="emulated-grid/v1", worker_count=None):
    # The emulated grid is the reference the worker policy is compared against.
    compiler = Compiler(CompileOptions(
        target=TARGET,
        codegen_backend="cpp",
        execution_policy=execution_policy,
        worker_count=worker_count,
    ))
    if not block_local:
        target = CpuAarch64Target()
        options = replace(target.machine.bufferization_options(), block_local=None)
        compiler.target = CpuAarch64Target(
            bufferization_policy=NttBufferizationPolicy(options),
            execution_policy=execution_policy or "emulated-grid/v1",
            worker_count=worker_count,
        )
    return compiler.compile(module).module


def _write(module, path, checkpoint=None):
    return write_artifact(
        module,
        path,
        target=TARGET,
        checkpoint=checkpoint,
        emit_executable=True,
        codegen_backend="cpp",
    )


def _add_module():
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            kind = fm.tensor_type("bfloat16", (3, 17))
            lhs = self.input("lhs", kind, id="lhs")
            rhs = self.input("rhs", kind, id="rhs")
            output = fm.F.math.add(lhs, rhs, name="output")
            self.function("main", (lhs, rhs), (output,))

    return Graph().build()


def test_cpu_diagnostic_pools_use_binding_names_and_sizes():
    from flagmega.codegen.cpp.renderer import _cpu_diagnostic_pools

    descriptor = {
        "signature_arguments": (
            "value",
            "block_local_data",
            "rdata",
            "output",
            "workspace",
        ),
        "runtime_binding": {
            "pools": (
                {"name": "block_local_data", "nbytes": 96},
                {"name": "rdata", "nbytes": 128},
                {"name": "workspace", "nbytes": 64},
            )
        },
    }
    assert _cpu_diagnostic_pools(descriptor) == {
        "block_local_data": {"argument_index": 1, "nbytes": 96},
        "workspace": {"argument_index": 4, "nbytes": 64},
    }
    assert _cpu_diagnostic_pools(describe_cpp_package(_compile(_add_module()))) == {}


def test_cpu_add_artifact_reloads_and_rejects_a_reduced_team(tmp_path):
    artifact = _write(_compile(_add_module()), tmp_path / "add")
    manifest = json.loads((artifact / "artifact.json").read_text("utf-8"))
    codegen = manifest["codegen"]
    assert codegen["cpu_execution"] == {
        "schema": "flagmega.cpu-execution/v1",
        "execution_policy": "emulated-grid/v1",
        "worker_count": 0,
        "target_architecture": "aarch64",
        "required_isa": [],
        "arch_flag": "-march=armv8-a",
        "compiler_family": "clang" if "clang" in codegen["build_provenance"]["compiler"]["version"].lower() else "gcc",
        "fp_contract": "off",
        "bf16_dot": "neon-fmla",
    }
    assert "-ffp-contract=off" in codegen["build_provenance"]["argv"]
    assert "-DFTT_CPU_DOT_RNO" not in codegen["build_provenance"]["argv"]
    assert "-march=armv8-a" in codegen["build_provenance"]["argv"]
    assert len(codegen["codegen_content_sha256"]) == 64
    signature = codegen["runtime_binding"]["signature"]
    library = ctypes.CDLL(str(artifact / "libflagmega_generated.so"))
    library.flagmega_argument_count.restype = ctypes.c_int
    library.flagmega_abi_version.restype = ctypes.c_int
    library.flagmega_execution_policy.restype = ctypes.c_char_p
    library.flagmega_worker_count.restype = ctypes.c_int
    assert library.flagmega_argument_count() == len(signature)
    assert library.flagmega_abi_version() == 1
    assert library.flagmega_execution_policy() == b"emulated-grid/v1"
    assert library.flagmega_worker_count() == 0

    runtime = load(artifact, device="cpu")
    try:
        lhs = torch.randn((3, 17), dtype=torch.bfloat16)
        rhs = torch.randn((3, 17), dtype=torch.bfloat16)
        for _ in range(3):
            output = torch.full((3, 17), torch.nan, dtype=torch.bfloat16)
            runtime.prepare(lhs, rhs, output=output)
            runtime.run_into(output, lhs, rhs)
            assert torch.equal(output, lhs + rhs)
            lhs = lhs.float().mul(-0.5).bfloat16()
    finally:
        runtime.close()

    program = r'''
import os
import sys
import torch
from flagmega.errors import RuntimeContractError
from flagmega.runtime import load
runtime = load(sys.argv[1], device="cpu")
lhs = torch.ones((3, 17), dtype=torch.bfloat16)
rhs = torch.full((3, 17), 2, dtype=torch.bfloat16)
runtime.prepare(lhs, rhs)
try:
    if os.environ.get("OMP_THREAD_LIMIT") == "1":
        try:
            runtime.run(lhs, rhs)
        except RuntimeContractError as error:
            assert "error -2" in str(error), str(error)
        else:
            raise AssertionError("A reduced OpenMP team entered the kernel")
    else:
        assert torch.equal(runtime.run(lhs, rhs), lhs + rhs)
finally:
    runtime.close()
'''
    subprocess.run(
        [sys.executable, "-c", program, str(artifact)],
        check=True,
        env=os.environ.copy(),
        timeout=30,
    )
    subprocess.run(
        [sys.executable, "-c", program, str(artifact)],
        check=True,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        timeout=30,
    )


def test_cpu_reference_dot_model_selects_the_round_to_odd_build(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGMEGA_CPU_DOT_MODEL", "rno")
    artifact = _write(_compile(_add_module()), tmp_path / "rno-add")
    codegen = json.loads((artifact / "artifact.json").read_text("utf-8"))["codegen"]
    assert codegen["cpu_execution"]["bf16_dot"] == "neon-rno"
    assert codegen["cpu_execution"]["required_isa"] == []
    assert "-DFTT_CPU_DOT_RNO" in codegen["build_provenance"]["argv"]


def test_cpu_sve_artifact_contract_and_content_hash(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGMEGA_CPU_ARCH_FLAG", "-march=armv9.2-a+sve2+bf16")
    artifact = _write(_compile(_add_module()), tmp_path / "sve-add")
    manifest_path = artifact / "artifact.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    contract = manifest["codegen"]["cpu_execution"]
    assert contract["required_isa"] == ["sve2", "svebf16"]
    assert contract["arch_flag"] == "-march=armv9.2-a+sve2+bf16"
    assert contract["bf16_dot"] in ("neon-fmla", "sve-bfdot")

    runtime = load(artifact, device="cpu")
    try:
        lhs = torch.ones((3, 17), dtype=torch.bfloat16)
        rhs = torch.full((3, 17), 2, dtype=torch.bfloat16)
        runtime.prepare(lhs, rhs)
        assert torch.equal(runtime.run(lhs, rhs), lhs + rhs)
    finally:
        runtime.close()

    manifest["codegen"]["cpu_execution"]["required_isa"] = []
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    from flagmega.artifacts import load_artifact

    with pytest.raises(ArtifactError, match="content hash"):
        load_artifact(artifact)

    manifest["codegen"]["cpu_execution"]["required_isa"] = ["sve2", "svebf16"]
    del manifest["codegen"]["codegen_content_sha256"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactError, match="requires a codegen content hash"):
        load_artifact(artifact)


def test_cpu_add_artifact_serializes_concurrent_shared_library_launches(tmp_path):
    artifact = _write(_compile(_add_module()), tmp_path / "concurrent-add")

    def execute(worker):
        runtime = load(artifact, device="cpu")
        try:
            lhs = torch.full((3, 17), worker + 1, dtype=torch.bfloat16)
            rhs = torch.full((3, 17), worker + 2, dtype=torch.bfloat16)
            output = torch.full((3, 17), torch.nan, dtype=torch.bfloat16)
            for _ in range(3):
                runtime.prepare(lhs, rhs, output=output)
                runtime.run_into(output, lhs, rhs)
                assert torch.equal(output, lhs + rhs)
                lhs = output.clone()
        finally:
            runtime.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(execute, range(4)))


def _weighted_module():
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            kind = fm.tensor_type("bfloat16", (2, 9))
            value = self.input("value", kind, id="value")
            weight = self.weight(
                "weight", kind, source="memory", key="weight", id="weight"
            )
            output = fm.F.math.mul(value, weight, name="output")
            self.function("main", (value,), (output,))

    return Graph().build()


def _checkpoint(weight):
    return MemoryCheckpoint(
        {},
        {
            "weight": TensorInfo(
                "weight", fm.DType.BFLOAT16, tuple(weight.shape), "memory"
            )
        },
        {"weight": weight},
    )


def test_cpu_rdata_weight_survives_reload_and_tamper_is_rejected(tmp_path):
    weight = torch.randn((2, 9), dtype=torch.bfloat16)
    checkpoint = _checkpoint(weight)
    artifact = _write(
        _compile(_weighted_module()), tmp_path / "weighted", checkpoint=checkpoint
    )
    runtime = load(artifact, device="cpu")
    try:
        assert tuple(runtime._pool_values) == ("rdata",)
        value = torch.randn((2, 9), dtype=torch.bfloat16)
        runtime.prepare(value)
        assert torch.equal(runtime.run(value), value * weight)
        manifest = runtime.manifest
        assert [
            item["name"] for item in manifest["codegen"]["runtime_binding"]["arguments"]
        ] == ["value", "output"]
    finally:
        runtime.close()

    reloaded = load(artifact, device="cpu")
    try:
        value = torch.randn((2, 9), dtype=torch.bfloat16)
        reloaded.prepare(value)
        assert torch.equal(reloaded.run(value), value * weight)
    finally:
        reloaded.close()

    image = artifact / "assets" / "rdata.bin"
    original = image.read_bytes()
    image.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ArtifactError):
        load(artifact, device="cpu")


def _rms_modules(shape):
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            value = self.input(
                "value", fm.tensor_type("bfloat16", shape), id="value"
            )
            weight = self.weight(
                "weight",
                fm.tensor_type("bfloat16", (shape[-1],)),
                source="memory",
                key="weight",
                id="weight",
            )
            output = fm.F.nn.rms_norm(
                value,
                weight,
                epsilon=1e-6,
                weight_bias=0.0,
                name="output",
            )
            self.function("main", (value,), (output,))

    original = Graph().build()
    decomposed = DataflowPass(
        "Decompose", (decompose_rms_norm_rule(),)
    ).run(original)
    explicit = replace(
        decomposed,
        nodes=tuple(
            replace(node, attrs={**node.attrs, "math_mode": "accurate"})
            if node.op == "nn.norm_apply"
            else node
            for node in decomposed.nodes
        ),
    )
    return original, explicit


@pytest.mark.parametrize("stats_storage", ["block_local_data", "workspace"])
@pytest.mark.parametrize("shape", [(2, 128), (2, 130), (3, 17)])
def test_cpu_rms_norm_uses_reduce_runtime_pool_and_rdata(tmp_path, shape, stats_storage):
    original, explicit = _rms_modules(shape)
    compiled = _compile(explicit, block_local=stats_storage == "block_local_data")
    descriptor = describe_cpp_package(compiled)
    norm_calls = [
        (call["family"], call["variant"])
        for call in descriptor["render_calls"]
        if call["family"] in {"norm_stats", "norm_apply"}
    ]
    assert norm_calls == [("norm_stats", "local"), ("norm_apply", "local")]

    plan = fm.verify_buffer_plan(compiled)
    weight_buffers = [
        buffer
        for buffer in plan.buffers
        if buffer.storage == "rdata"
        and compiled.node_map[buffer.source_node or buffer.id].attrs.get("name") == "weight"
    ]
    assert len(weight_buffers) == 1
    assert weight_buffers[0].storage == "rdata"
    stats_buffer = plan.buffer_map["output.decomposed.stats"]
    assert stats_buffer.dtype == fm.DType.FLOAT32
    assert stats_buffer.storage == stats_storage
    stats_pool = next(
        pool
        for pool in descriptor["runtime_binding"]["pools"]
        if pool["storage"] == stats_buffer.storage
    )
    assert stats_pool["nbytes"] > 0

    weight = torch.linspace(
        0.5, 1.5, steps=shape[-1], dtype=torch.float32
    ).bfloat16()
    artifact = _write(compiled, tmp_path / "rms", checkpoint=_checkpoint(weight))
    evaluator = TorchEvaluator(DictWeightResolver({"weight": weight}))
    runtime = load(artifact, device="cpu")
    try:
        base = torch.linspace(
            -2.0,
            2.0,
            steps=shape[0] * shape[1],
            dtype=torch.float32,
        ).reshape(shape).bfloat16()
        for scale in (1.0, 2.0, 0.25):
            value = base.float().mul(scale).bfloat16()
            output = torch.full(shape, torch.nan, dtype=torch.bfloat16)
            runtime._pool_values[stats_pool["name"]].fill_(0xA5)
            runtime.prepare(value, output=output)
            runtime.run_into(output, value)
            expected = evaluator.run(original, {"value": value})[0]
            torch.testing.assert_close(output, expected, atol=0.02, rtol=0.02)
            stats = runtime.diagnostic_memory_pools()[stats_buffer.storage][
                "output.decomposed.stats"
            ]
            expected_stats = value.float().square().sum(dim=-1)
            torch.testing.assert_close(
                stats.float().reshape(-1)[: shape[0]],
                expected_stats,
                atol=2e-4,
                rtol=2e-5,
            )
    finally:
        runtime.close()

    runtime = load(artifact, device="cpu")
    try:
        value = torch.randn(shape, dtype=torch.bfloat16)
        expected = evaluator.run(original, {"value": value})[0]
        runtime.prepare(value)
        torch.testing.assert_close(
            runtime.run(value), expected, atol=0.02, rtol=0.02
        )
    finally:
        runtime.close()


def test_cpu_worker_elementwise_add_matches_one_worker_and_emulation(tmp_path):
    compiled = {
        policy: _compile(
            _add_module(),
            execution_policy="cpu-worker/v1" if workers is not None else None,
            worker_count=workers,
        )
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, module in compiled.items():
        descriptor = describe_cpp_package(module)
        assert [(call["family"], call["variant"]) for call in descriptor["render_calls"]] == [
            ("elementwise", "add")
        ]
        if policy.startswith("worker"):
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )
    artifacts = {
        policy: _write(module, tmp_path / f"add-{policy}")
        for policy, module in compiled.items()
    }
    results = {}
    for policy, artifact in artifacts.items():
        runtime = load(artifact, device="cpu")
        outputs = []
        try:
            for scale in (1.0, -0.5, 2.0):
                lhs = torch.linspace(-2, 2, steps=51).reshape(3, 17).mul(scale).bfloat16()
                rhs = torch.linspace(1, -1, steps=51).reshape(3, 17).mul(scale).bfloat16()
                output = torch.full((3, 17), torch.nan, dtype=torch.bfloat16)
                runtime.prepare(lhs, rhs, output=output)
                runtime.run_into(output, lhs, rhs)
                expected = (lhs.float() + rhs.float()).bfloat16()
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                outputs.append(output.clone())
        finally:
            runtime.close()
        results[policy] = outputs
    for actual, expected in zip(results["worker-1"], results["worker-4"], strict=True):
        assert torch.equal(actual, expected)
    for actual, expected in zip(results["worker-4"], results["emulated"], strict=True):
        assert torch.equal(actual, expected)


def _slice_module():
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            kind = fm.tensor_type("bfloat16", (4, 8))
            value = self.input("value", kind, id="value")
            output = fm.F.tensors.slice(value, starts=(3, ), ends=(4, ), axes=(0, ), name="output")
            self.function("main", (value, ), (output, ))

    return Graph().build()


def test_cpu_worker_slice_matches_emulation(tmp_path):
    compiled = {
        policy: _compile(
            _slice_module(),
            execution_policy="cpu-worker/v1" if workers is not None else None,
            worker_count=workers,
        )
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, module in compiled.items():
        descriptor = describe_cpp_package(module)
        assert [(call["family"], call["variant"]) for call in descriptor["render_calls"]] == [
            ("slice", "local")
        ]
        if policy.startswith("worker"):
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )
    artifacts = {
        policy: _write(module, tmp_path / f"slice-{policy}")
        for policy, module in compiled.items()
    }
    results = {}
    for policy, artifact in artifacts.items():
        runtime = load(artifact, device="cpu")
        outputs = []
        try:
            for scale in (1.0, -0.5, 2.0):
                value = torch.linspace(-2, 2, steps=32).reshape(4, 8).mul(scale).bfloat16()
                output = torch.full((1, 8), torch.nan, dtype=torch.bfloat16)
                runtime.prepare(value, output=output)
                runtime.run_into(output, value)
                expected = value[3:4].contiguous()
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                outputs.append(output.clone())
        finally:
            runtime.close()
        results[policy] = outputs
    for actual, expected in zip(results["worker-1"], results["worker-4"], strict=True):
        assert torch.equal(actual, expected)
    for actual, expected in zip(results["worker-4"], results["emulated"], strict=True):
        assert torch.equal(actual, expected)


def test_cpu_worker_runtime_count_is_bounded_and_preserves_results(tmp_path):
    worker = _write(
        _compile(_add_module(), execution_policy="cpu-worker/v1", worker_count=4),
        tmp_path / "add-runtime-workers",
    )
    emulated = _write(_compile(_add_module()), tmp_path / "add-runtime-emulated")
    for invalid in (0, 5, True, 2.0):
        with pytest.raises(ArtifactError, match="between 1 and the Artifact maximum 4"):
            load(worker, device="cpu", worker_count=invalid)
    with pytest.raises(ArtifactError, match="requires a loaded cpu-worker/v1 Artifact"):
        load(emulated, device="cpu", worker_count=1)

    results = {}
    for selected in (None, 2):
        runtime = load(worker, device="cpu", worker_count=selected)
        try:
            library = runtime._cpp_library()
            assert library.worker_count == 4
            assert library.selected_worker_count == (4 if selected is None else selected)
            lhs = torch.linspace(-2, 2, steps=51).reshape(3, 17).bfloat16()
            rhs = torch.linspace(1, -1, steps=51).reshape(3, 17).bfloat16()
            output = torch.full((3, 17), torch.nan, dtype=torch.bfloat16)
            runtime.prepare(lhs, rhs, output=output)
            runtime.run_into(output, lhs, rhs)
            torch.testing.assert_close(
                output, (lhs.float() + rhs.float()).bfloat16(), rtol=0, atol=0
            )
            results[selected] = output.clone()
        finally:
            runtime.close()
    assert torch.equal(results[None], results[2])


def test_cpu_worker_configuration_is_explicit_and_bounded():
    with pytest.raises(ValueError, match="positive integer"):
        CompileOptions(worker_count=0)
    with pytest.raises(ValueError, match="between 1 and 1024"):
        CpuAarch64Target(execution_policy="cpu-worker/v1", worker_count=1025)
    with pytest.raises(ValueError, match="requires execution_policy"):
        CpuAarch64Target(execution_policy="emulated-grid/v1", worker_count=4)
    default = CpuAarch64Target()
    assert default.execution_policy == "cpu-worker/v1"
    assert default.worker_count == default_cpu_worker_count()
    assert CpuAarch64Target(worker_count=4).worker_count == 4
    assert not default.machine.capability.supports_fp8
    assert CpuAarch64Target(
        execution_policy="emulated-grid/v1"
    ).machine.capability.supports_fp8


def test_cpu_worker_rms_norm_one_and_four_workers_match_and_reload(tmp_path):
    shape = (3, 17)
    original, explicit = _rms_modules(shape)
    compiled = {
        workers: _compile(
            explicit, execution_policy="cpu-worker/v1", worker_count=workers
        )
        for workers in (1, 4)
    }
    assert compiled[1].semantic_hash != compiled[4].semantic_hash
    descriptors = {
        workers: describe_cpp_package(module)
        for workers, module in compiled.items()
    }
    for descriptor in descriptors.values():
        assert descriptor["entry_template"] == "entrypoints/cpu_worker_call_graph.cpp.jinja"
        assert all(
            "/platforms/cpu_worker/" in template
            for template in descriptor["kernel_templates"]
        )
    weight = torch.linspace(
        0.5, 1.5, steps=shape[-1], dtype=torch.float32
    ).bfloat16()
    checkpoint = _checkpoint(weight)
    artifacts = {
        workers: _write(
            compiled[workers], tmp_path / f"rms-worker-{workers}",
            checkpoint=checkpoint,
        )
        for workers in (1, 4)
    }
    evaluator = TorchEvaluator(DictWeightResolver({"weight": weight}))
    base = torch.linspace(
        -2.0, 2.0, steps=shape[0] * shape[1], dtype=torch.float32
    ).reshape(shape).bfloat16()
    results = {}
    for workers, artifact in artifacts.items():
        manifest = json.loads((artifact / "artifact.json").read_text("utf-8"))
        codegen = manifest["codegen"]
        assert codegen["cpu_execution"]["execution_policy"] == "cpu-worker/v1"
        assert codegen["cpu_execution"]["worker_count"] == workers
        source = (artifact / codegen["source"]).read_text("utf-8")
        assert f"static int ftt_selected_workers = {workers};" in source
        assert "#pragma omp parallel num_threads(ftt_requested_workers)" in source
        assert source.count("#pragma omp parallel") == 1
        assert "set_cpu_thread(" not in source
        library = ctypes.CDLL(str(artifact / codegen["library"]))
        library.flagmega_execution_policy.restype = ctypes.c_char_p
        library.flagmega_worker_count.restype = ctypes.c_int
        assert library.flagmega_execution_policy() == b"cpu-worker/v1"
        assert library.flagmega_worker_count() == workers

        outputs = []
        statistics = []
        runtime = load(artifact, device="cpu")
        try:
            stats_pool = next(
                pool for pool in codegen["runtime_binding"]["pools"]
                if pool["name"] == "block_local_data"
            )
            for scale in (1.0, 2.0, 0.25):
                value = base.float().mul(scale).bfloat16()
                output = torch.full(shape, torch.nan, dtype=torch.bfloat16)
                runtime._pool_values[stats_pool["name"]].fill_(0xA5)
                runtime.prepare(value, output=output)
                runtime.run_into(output, value)
                expected = evaluator.run(original, {"value": value})[0]
                torch.testing.assert_close(output, expected, atol=0.02, rtol=0.02)
                stats = runtime.diagnostic_memory_pools()["block_local_data"][
                    "output.decomposed.stats"
                ].float().reshape(-1)[: shape[0]].clone()
                torch.testing.assert_close(
                    stats, value.float().square().sum(dim=-1),
                    atol=2e-4, rtol=2e-5,
                )
                outputs.append(output.clone())
                statistics.append(stats)
        finally:
            runtime.close()
        results[workers] = (outputs, statistics)

    for workers in (1, 4):
        assert all(
            torch.equal(actual, expected)
            for actual, expected in zip(results[1][0], results[workers][0], strict=True)
        )
        assert all(
            torch.equal(actual, expected)
            for actual, expected in zip(results[1][1], results[workers][1], strict=True)
        )

    from flagmega.runtime.cpp_module import _CppPackageLibrary
    manifest = json.loads((artifacts[1] / "artifact.json").read_text("utf-8"))
    contract = dict(manifest["codegen"]["cpu_execution"], worker_count=4)
    with pytest.raises(ArtifactError, match="declares execution policy"):
        _CppPackageLibrary(
            artifacts[1] / manifest["codegen"]["library"],
            expected_arguments=len(manifest["codegen"]["runtime_binding"]["signature"]),
            execution_contract=contract,
        )

    program = r'''
import os
import sys
import torch
from flagmega.errors import RuntimeContractError
from flagmega.runtime import load
runtime = load(sys.argv[1], device="cpu")
value = torch.linspace(-2.0, 2.0, steps=51, dtype=torch.float32).reshape(3, 17).bfloat16()
runtime.prepare(value)
try:
    if os.environ.get("OMP_THREAD_LIMIT") == "1":
        try:
            runtime.run(value)
        except RuntimeContractError as error:
            assert "error -2" in str(error), str(error)
        else:
            raise AssertionError("A reduced worker team entered the kernel")
    else:
        assert torch.isfinite(runtime.run(value).float()).all()
finally:
    runtime.close()
'''
    subprocess.run(
        [sys.executable, "-c", program, str(artifacts[4])],
        check=True, env=os.environ.copy(), timeout=30,
    )
    subprocess.run(
        [sys.executable, "-c", program, str(artifacts[4])],
        check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}, timeout=30,
    )

    manifest_path = artifacts[1] / "artifact.json"
    manifest["metadata"]["worker_count"] = 4
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactError, match="metadata worker_count"):
        load(artifacts[1], device="cpu")


@pytest.mark.skipif(
    platform.system() != "Linux",
    reason="The exact reduction contract is specific to ARM Linux PyTorch",
)
@pytest.mark.parametrize(
    "execution_policy,worker_count", [(None, None), ("cpu-worker/v1", 1)]
)
def test_cpu_rms_norm_2048_matches_pytorch_reduction_exactly(
        tmp_path, execution_policy, worker_count):
    shape = (2, 2048)
    original, explicit = _rms_modules(shape)
    compiled = _compile(
        explicit, execution_policy=execution_policy, worker_count=worker_count
    )
    generator = torch.Generator().manual_seed(8)
    value = torch.randn(
        shape, generator=generator, dtype=torch.float32
    ).bfloat16()
    weight = torch.randn(
        shape[-1], generator=generator, dtype=torch.float32
    ).bfloat16()
    artifact = _write(
        compiled, tmp_path / f"rms-2048-{worker_count or 'emulated'}",
        checkpoint=_checkpoint(weight),
    )
    runtime = load(artifact, device="cpu")
    try:
        output = torch.full(shape, torch.nan, dtype=torch.bfloat16)
        runtime.prepare(value, output=output)
        runtime.run_into(output, value)
        stats = runtime.diagnostic_memory_pools()["block_local_data"][
            "output.decomposed.stats"
        ].float().reshape(-1)[: shape[0]]
    finally:
        runtime.close()
    expected_stats = value.float().square().sum(dim=-1)
    expected = TorchEvaluator(DictWeightResolver({"weight": weight})).run(
        original, {"value": value}
    )[0]
    assert torch.equal(stats, expected_stats)
    assert torch.equal(output, expected)


@pytest.mark.parametrize("head_dim", [24, 128, 136])
def test_cpu_inline_qkv_rms_matches_evaluator_emulation_and_worker_counts(tmp_path, head_dim):
    source, config = qkv_statistics_graph(
        head_dim=head_dim, use_mean=False, heads_tuple=(4, 2, 2), mesh_shape=(1, 1),
    )
    fused_source = fuse_distributed_ops(source)
    compiled = {
        workers: _compile(
            fused_source,
            execution_policy="cpu-worker/v1" if workers is not None else None,
            worker_count=workers,
        )
        for workers in (None, 1, 4)
    }
    for module in compiled.values():
        calls = describe_cpp_package(module)["render_calls"]
        fused = [call for call in calls if call["family"] == "gather_reduce_qkv_rope_with_cache"]
        assert len(fused) == 1
        assert "stats" not in fused[0]["q"] and "stats" not in fused[0]["k"]
        assert fused[0]["q"]["normalization_size"] == head_dim
        assert fused[0]["k"]["normalization_size"] == head_dim
    artifacts = {
        workers: _write(
            module, tmp_path / f"qkv-{head_dim}-worker-{workers or 'emulated'}"
        )
        for workers, module in compiled.items()
    }

    generator = torch.Generator().manual_seed(9100 + head_dim)
    partials = tuple(
        torch.randn((1, heads, head_dim), generator=generator).bfloat16()
        for heads in (4, 2, 2)
    )
    values = {
        "partials": partials,
        "scale": torch.linspace(0.5, 1.5, steps=head_dim).bfloat16(),
        "bias": torch.zeros(head_dim, dtype=torch.bfloat16),
        "cos": torch.ones((1, 1, head_dim), dtype=torch.float32),
        "sin": torch.zeros((1, 1, head_dim), dtype=torch.float32),
    }
    evaluator = TorchEvaluator(DictWeightResolver({}))
    results = {}
    for workers, artifact in artifacts.items():
        module = compiled[workers]
        runtime = load(artifact, device="cpu")
        state = create_paged_attention_state(config, device="cpu")
        state.block_table.copy_(torch.tensor([[1, 0]], dtype=torch.int32))
        query = torch.full((1, 4, head_dim), torch.nan, dtype=torch.bfloat16)
        try:
            for name, pool in runtime._pool_values.items():
                if name in {"workspace", "block_local_data"}:
                    pool.fill_(0xA5)
            bound = {}
            for node_id, buffers in runtime.buffer_plan.function_map[module.entry].parameters:
                node = module.node_map[node_id]
                if node_id == "partials":
                    bound.update(zip(buffers, partials, strict=True))
                elif isinstance(node.type, fm.RefType):
                    bound.update(
                        (buffer, getattr(state, field))
                        for buffer, (field, _) in zip(buffers, node.type.fields, strict=True)
                    )
                else:
                    assert len(buffers) == 1
                    bound[buffers[0]] = values[node.attrs["name"]]
            for argument in runtime.external_arguments:
                if argument["role"] == "result":
                    bound[argument["buffer"]] = query
            arguments = [bound[argument["buffer"]] for argument in runtime.external_arguments]
            runtime.prepare(*arguments)
            runtime.run_into(*arguments)
        finally:
            runtime.close()

        expected_state = create_paged_attention_state(config, device="cpu")
        expected_state.block_table.copy_(torch.tensor([[1, 0]], dtype=torch.int32))
        logical_partials = tuple(
            value.reshape(1, -1, 8) for value in partials
        )
        expected = evaluator.run(
            source, {**values, "partials": logical_partials, "state": expected_state},
        )[0][0]
        torch.testing.assert_close(query, expected.reshape(query.shape), atol=0, rtol=0)
        torch.testing.assert_close(state.kv_caches, expected_state.kv_caches, atol=0, rtol=0)
        assert state.sequence_length == expected_state.sequence_length == 1
        assert state.slot_mapping.item() == expected_state.slot_mapping.item() == 0
        results[workers] = (query.clone(), state.kv_caches.clone())
    assert torch.equal(results[1][0], results[4][0])
    assert torch.equal(results[1][1], results[4][1])
    assert torch.equal(results[None][0], results[1][0])
    assert torch.equal(results[None][1], results[1][1])


def _reusable_rms_modules(shape):
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            tensor = fm.tensor_type("bfloat16", shape)
            weight_type = fm.tensor_type("bfloat16", (shape[-1],))
            worker_value = self.input("worker_value", tensor, id="worker_value")
            worker_weight = self.input("worker_weight", weight_type, id="worker_weight")
            worker_output = fm.F.nn.rms_norm(
                worker_value, worker_weight, epsilon=1e-6,
                weight_bias=0.0, name="worker_output",
            )
            self.function(
                "worker", (worker_value, worker_weight), (worker_output,),
                attrs={"calling_convention": "device", "noinline": True, "reusable": True},
            )
            value = self.input("value", tensor, id="value")
            first_weight = self.weight(
                "first_weight", weight_type, source="memory", key="first_weight",
                id="first_weight",
            )
            second_weight = self.weight(
                "second_weight", weight_type, source="memory", key="second_weight",
                id="second_weight",
            )
            first = fm.F.builtin.call(
                value, first_weight, callee="worker", result_type=tensor, name="first",
            )
            output = fm.F.builtin.call(
                value, second_weight, callee="worker", result_type=tensor, name="output",
            )
            self.function("main", (value,), (first, output))

    original = Graph().build()
    decomposed = DataflowPass(
        "Decompose", (decompose_rms_norm_rule(),)
    ).run(original)
    explicit = replace(
        decomposed,
        nodes=tuple(
            replace(node, attrs={**node.attrs, "math_mode": "accurate"})
            if node.op == "nn.norm_apply" else node
            for node in decomposed.nodes
        ),
    )
    return original, explicit


def test_cpu_worker_reusable_function_binds_frames_and_joins_each_kernel(tmp_path):
    shape = (3, 17)
    original, explicit = _reusable_rms_modules(shape)
    compiled = {
        policy: _compile(
            explicit,
            execution_policy="cpu-worker/v1" if policy else None,
            worker_count=policy,
        )
        for policy in (None, 1, 4)
    }
    descriptors = {
        policy: describe_cpp_package(module) for policy, module in compiled.items()
    }
    worker = descriptors[4]
    definition, = worker["device_functions"]
    calls = [event for event in worker["entry_events"] if event["kind"] == "function_call"]
    assert [event["callee"] for event in calls] == ["worker", "worker"]
    assert calls[0]["arguments"] != calls[1]["arguments"]
    assert {"worker_value", "worker_weight"}.issubset(definition["signature_arguments"])
    assert [
        event["kind"] for event in worker["entry_events"] if event["kind"] != "barrier"
    ] == [
        "tir.kernel_call", "function_call", "function_call",
    ]
    assert [event["kind"] for event in definition["schedule"]["consumer_events"]] == [
        "tir.kernel_call",
    ]

    first_weight = torch.linspace(
        0.5, 1.5, steps=shape[-1], dtype=torch.float32
    ).bfloat16()
    second_weight = torch.linspace(
        1.25, 0.75, steps=shape[-1], dtype=torch.float32
    ).bfloat16()
    weights = {"first_weight": first_weight, "second_weight": second_weight}
    checkpoint = MemoryCheckpoint(
        {},
        {
            name: TensorInfo(name, fm.DType.BFLOAT16, tuple(value.shape), "memory")
            for name, value in weights.items()
        },
        weights,
    )
    artifacts = {
        policy: _write(
            module, tmp_path / f"reusable-rms-{policy or 'emulated'}",
            checkpoint=checkpoint,
        )
        for policy, module in compiled.items()
    }
    source = (artifacts[4] / "generated_kernels.cpp").read_text("utf-8")
    assert source.count("#pragma omp parallel") == 1
    assert "static int ftt_selected_workers = 4;" in source
    assert "_flagmega_function_worker(" in source
    assert "set_cpu_thread(" not in source

    evaluator = TorchEvaluator(DictWeightResolver(weights))
    base = torch.linspace(
        -2.0, 2.0, steps=shape[0] * shape[1], dtype=torch.float32
    ).reshape(shape).bfloat16()
    results = {}
    for policy, artifact in artifacts.items():
        runtime = load(artifact, device="cpu")
        try:
            round_outputs = []
            for scale in (1.0, 2.0, 0.25):
                value = base.float().mul(scale).bfloat16()
                outputs = tuple(torch.full(shape, torch.nan, dtype=torch.bfloat16) for _ in range(2))
                for name, pool in runtime._pool_values.items():
                    if name != "rdata":
                        pool.fill_(0xA5)
                runtime.prepare(value, *outputs)
                runtime.run_into(value, *outputs)
                expected = evaluator.run(original, {"value": value})
                for actual, reference in zip(outputs, expected, strict=True):
                    torch.testing.assert_close(actual, reference, atol=0.04, rtol=0.02)
                    assert torch.isfinite(actual.float()).all()
                round_outputs.append(tuple(item.clone() for item in outputs))
            results[policy] = round_outputs
        finally:
            runtime.close()
    for policy in (None, 4):
        for actual_round, expected_round in zip(results[1], results[policy], strict=True):
            assert all(
                torch.equal(actual, expected)
                for actual, expected in zip(actual_round, expected_round, strict=True)
            )

    program = r'''
import sys
import torch
from flagmega.errors import RuntimeContractError
from flagmega.runtime import load
runtime = load(sys.argv[1], device="cpu")
value = torch.linspace(-2.0, 2.0, steps=51, dtype=torch.float32).reshape(3, 17).bfloat16()
outputs = tuple(torch.full((3, 17), torch.nan, dtype=torch.bfloat16) for _ in range(2))
runtime.prepare(value, *outputs)
try:
    try:
        runtime.run_into(value, *outputs)
    except RuntimeContractError as error:
        assert "error -2" in str(error), str(error)
        assert all(torch.isnan(output.float()).all() for output in outputs)
    else:
        raise AssertionError("A reduced reusable worker team entered the kernel")
finally:
    runtime.close()
'''
    subprocess.run(
        [sys.executable, "-c", program, str(artifacts[4])],
        check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}, timeout=30,
    )


def _packed_gemv(k, n, workers=None, implementation=None):
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            value = self.input(
                "value", fm.tensor_type("bfloat16", (1, k)), id="value"
            )
            weight = self.weight(
                "weight", fm.tensor_type("bfloat16", (n, k)),
                source="memory", key="weight", id="weight",
            )
            projection = fm.F.math.matmul(
                value, weight, transpose_b=True, name="projection"
            )
            self.function("main", (value,), (projection,))

    compiler = Compiler(CompileOptions(
        target=TARGET,
        codegen_backend="cpp",
        execution_policy="cpu-worker/v1" if workers is not None else None,
        worker_count=workers,
    ))
    proposed = compiler.compile(Graph().build(), stop_after="propose-tir").module
    point = next(
        point for point in proposed.selection_points
        if point.id == "tir.projection.vectorized.compute"
    )
    implementation = implementation or "tir.dense_matmul.packed_k_major_gemv"
    assert implementation in {candidate.id for candidate in point.candidates}
    selected = compiler.run_stage(
        proposed, "lower-tir",
        plan=override_plan(proposed, ((point.id, implementation),)),
    ).module
    return compiler.compile(selected).module


@pytest.mark.parametrize("k,n,implementation", [
    (32, 16, "tir.dense_matmul.packed_k_major_gemv"),
    (528, 24, "tir.dense_matmul.packed_k_major_gemv_tn16_bk128"),
])
def test_cpu_worker_packed_gemv_uses_packed_weights_and_matches(
    tmp_path, k, n, implementation
):
    compiled = {
        policy: _packed_gemv(k, n, workers, implementation)
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    descriptors = {
        policy: describe_cpp_package(module) for policy, module in compiled.items()
    }
    for policy, descriptor in descriptors.items():
        calls = [
            (call["family"], call["variant"])
            for call in descriptor["render_calls"]
        ]
        assert calls == [("dense_matmul", "packed_k_major_gemv")]
        assert not descriptor["distributed_entry"]
        assert descriptor["entry_events"]
        assert all(
            event["kind"] == "tir.kernel_call"
            for event in descriptor["entry_events"]
        )
        if policy.startswith("worker"):
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )

    weight = torch.linspace(
        -1.0, 1.0, steps=n * k, dtype=torch.float32
    ).reshape(n, k).bfloat16()
    checkpoint = _checkpoint(weight)
    artifacts = {
        policy: _write(
            module, tmp_path / f"gemv-{k}-{n}-{policy}", checkpoint=checkpoint
        )
        for policy, module in compiled.items()
    }
    results = {}
    for policy, artifact in artifacts.items():
        outputs = []
        runtime = load(artifact, device="cpu")
        try:
            for scale in (1.0, 0.25, -2.0):
                value = torch.linspace(
                    -1.5, 1.5, steps=k, dtype=torch.float32
                ).reshape(1, k).mul(scale).bfloat16()
                output = torch.full((1, n), torch.nan, dtype=torch.bfloat16)
                runtime.prepare(value, output=output)
                runtime.run_into(output, value)
                expected = (value.float() @ weight.float().T).bfloat16()
                torch.testing.assert_close(output, expected, atol=0.02, rtol=0.02)
                outputs.append(output.clone())
        finally:
            runtime.close()
        results[policy] = outputs

    for actual, expected in zip(
        results["worker-1"], results["worker-4"], strict=True
    ):
        assert torch.equal(actual, expected)
    for actual, expected in zip(
        results["emulated"], results["worker-1"], strict=True
    ):
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    program = r'''
import os
import sys
import torch
from flagmega.errors import RuntimeContractError
from flagmega.runtime import load
k = int(sys.argv[2])
runtime = load(sys.argv[1], device="cpu")
value = torch.linspace(-1.5, 1.5, steps=k, dtype=torch.float32).reshape(1, k).bfloat16()
runtime.prepare(value)
try:
    if os.environ.get("OMP_THREAD_LIMIT") == "1":
        try:
            runtime.run(value)
        except RuntimeContractError as error:
            assert "error -2" in str(error), str(error)
        else:
            raise AssertionError("A reduced worker team entered the kernel")
    else:
        assert torch.isfinite(runtime.run(value).float()).all()
finally:
    runtime.close()
'''
    artifact = artifacts["worker-4"]
    subprocess.run(
        [sys.executable, "-c", program, str(artifact), str(k)],
        check=True, env=os.environ.copy(), timeout=30,
    )
    subprocess.run(
        [sys.executable, "-c", program, str(artifact), str(k)],
        check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}, timeout=30,
    )


def _packed_glu(workers=None):
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            value = self.input(
                "value", fm.tensor_type("bfloat16", (1, 32)), id="value"
            )
            gate = self.weight(
                "gate", fm.tensor_type("bfloat16", (64, 32)),
                source="memory", key="gate", id="gate",
            )
            up = self.weight(
                "up", fm.tensor_type("bfloat16", (64, 32)),
                source="memory", key="up", id="up",
            )
            output = fm.F.nn.dense_matmul_glu(
                value, gate, up, activation="silu", round_activation=True,
                name="glu",
            )
            self.function("main", (value,), (output,))

    compiler = Compiler(CompileOptions(
        target=TARGET,
        codegen_backend="cpp",
        execution_policy="cpu-worker/v1" if workers is not None else None,
        worker_count=workers,
    ))
    proposed = compiler.compile(Graph().build(), stop_after="propose-tir").module
    implementation = "tir.dense_matmul_glu.packed_k_major_gemv_tn16"
    point = next(
        point for point in proposed.selection_points
        if implementation in {candidate.id for candidate in point.candidates}
    )
    selected = compiler.run_stage(
        proposed, "lower-tir",
        plan=override_plan(proposed, ((point.id, implementation),)),
    ).module
    return compiler.compile(selected).module


def test_cpu_worker_packed_glu_preserves_rounding_and_matches(tmp_path):
    compiled = {
        policy: _packed_glu(workers)
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, module in compiled.items():
        descriptor = describe_cpp_package(module)
        assert [(call["family"], call["variant"]) for call in descriptor["render_calls"]] == [
            ("dense_matmul_glu", "packed_k_major_gemv")
        ]
        if policy.startswith("worker"):
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )
    gate = torch.linspace(-1, 1, steps=2048).reshape(64, 32).bfloat16()
    up = torch.linspace(1, -1, steps=2048).reshape(64, 32).bfloat16()
    checkpoint = MemoryCheckpoint(
        {},
        {
            name: TensorInfo(name, fm.DType.BFLOAT16, (64, 32), "memory")
            for name in ("gate", "up")
        },
        {"gate": gate, "up": up},
    )
    artifacts = {
        policy: _write(
            module, tmp_path / f"glu-{policy}", checkpoint=checkpoint
        )
        for policy, module in compiled.items()
    }
    results = {}
    for policy, artifact in artifacts.items():
        runtime = load(artifact, device="cpu")
        outputs = []
        try:
            for scale in (1.0, 0.25, -2.0):
                value = torch.linspace(-1.5, 1.5, steps=32).reshape(1, 32).mul(scale).bfloat16()
                output = torch.full((1, 64), torch.nan, dtype=torch.bfloat16)
                for name, pool in runtime._pool_values.items():
                    if name != "rdata":
                        pool.fill_(0xA5)
                runtime.prepare(value, output=output)
                runtime.run_into(output, value)
                gate_value = (value.float() @ gate.float().T).bfloat16().float()
                up_value = (value.float() @ up.float().T).bfloat16().float()
                activated = (gate_value * torch.sigmoid(gate_value)).bfloat16().float()
                expected = (activated * up_value).bfloat16()
                torch.testing.assert_close(output, expected, atol=0.02, rtol=0.02)
                outputs.append(output.clone())
        finally:
            runtime.close()
        results[policy] = outputs
    for actual, expected in zip(results["worker-1"], results["worker-4"], strict=True):
        assert torch.equal(actual, expected)
    for actual, expected in zip(results["emulated"], results["worker-1"], strict=True):
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


def _qkv(workers=None):
    class Graph(fm.Module):
        def forward(self):
            value = self.input(
                "value", fm.tensor_type("bfloat16", (1, 64)), id="value"
            )
            weights = [
                self.weight(
                    name, fm.tensor_type("bfloat16", (64, size)),
                    source="memory", key=name, id=name,
                )
                for name, size in (("q", 64), ("k", 32), ("v", 32))
            ]
            none = fm.F.builtin.none()
            qkv = fm.F.nn.qkv_parallel_linear(
                value, *weights, *(none,) * 9,
                num_heads=2, num_kv_heads=1,
                output_data_type="bfloat16", name="qkv",
            )
            self.function(
                "main", (value,), tuple(fm.F.tensors.get_items(qkv, 0, 1, 2))
            )

    from flagmega.passes.auto_distributed import solve_search_graph
    from flagmega.passes.auto_distributed.auto_distributed import AutoDistributedPass
    from flagmega.passes.auto_distributed.materializer import (
        distribution_selection_state,
    )

    compiler = Compiler(CompileOptions(
        target=TARGET,
        codegen_backend="cpp",
        execution_policy="cpu-worker/v1" if workers is not None else None,
        worker_count=workers,
    ))
    distribution = compiler.compile(
        Graph(dialect="nn", stage="decomposed", entry="main").build(),
        stop_after="propose-distribution",
    ).module
    point = next(
        (point for point in distribution.selection_points
         if point.id == "distribution.qkv.packed_projection"),
        None,
    )
    if point is None:
        return compiler.compile(distribution).module
    candidate = next(
        candidate for candidate in point.candidates
        if candidate.parameters["reason"] == "broadcast-replicated"
    )
    graph = AutoDistributedPass._build_graph(distribution, compiler.target)
    result = solve_search_graph(
        graph, fixed_selections={"qkv.packed_projection": candidate.id}
    )
    _, records = distribution_selection_state(
        result, policy=compiler.target.distribution_policy.identity
    )
    distributed = compiler.run_stage(
        distribution, "auto-distributed",
        plan=override_plan(
            distribution,
            tuple((record.point_id, record.candidate_id) for record in records),
        ),
    ).module
    return compiler.compile(distributed).module


def test_cpu_worker_packed_qkv_matches_and_reloads(tmp_path):
    compiled = {
        policy: _qkv(workers)
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, module in compiled.items():
        descriptor = describe_cpp_package(module)
        assert [
            (call["family"], call["variant"])
            for call in descriptor["render_calls"]
        ] == [("qkv_parallel_linear", "packed_fused_gemv")]
        assert not descriptor["distributed_entry"]
        assert all(
            event["kind"] == "tir.kernel_call"
            for event in descriptor["entry_events"]
        )
        if policy.startswith("worker"):
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )

    generator = torch.Generator().manual_seed(917)
    weights = {
        name: (torch.randint(-3, 4, (64, size), generator=generator).float() / 8).bfloat16()
        for name, size in (("q", 64), ("k", 32), ("v", 32))
    }
    checkpoint = MemoryCheckpoint(
        {},
        {
            name: TensorInfo(
                name, fm.DType.BFLOAT16, tuple(value.shape), "memory"
            )
            for name, value in weights.items()
        },
        weights,
    )
    artifacts = {
        policy: _write(
            module, tmp_path / f"qkv-{policy}", checkpoint=checkpoint
        )
        for policy, module in compiled.items()
    }
    results = {}
    values = [
        torch.randint(-3, 4, (1, 64), generator=generator).float()
        .mul(scale / 8).bfloat16()
        for scale in (1.0, 0.25, -2.0)
    ]
    for policy, artifact in artifacts.items():
        policy_outputs = []
        runtime = load(artifact, device="cpu")
        try:
            for value in values:
                outputs = tuple(
                    torch.full((1, size), torch.nan, dtype=torch.bfloat16)
                    for size in (64, 32, 32)
                )
                runtime.prepare(value, *outputs)
                runtime.run_into(value, *outputs)
                for output, weight in zip(outputs, weights.values(), strict=True):
                    expected = (value.float() @ weight.float()).bfloat16()
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)
                policy_outputs.append(tuple(output.clone() for output in outputs))
        finally:
            runtime.close()
        results[policy] = policy_outputs

    for step, (one, four) in enumerate(zip(
        results["worker-1"], results["worker-4"], strict=True
    )):
        for actual, expected in zip(one, four, strict=True):
            assert torch.equal(actual, expected), (step, actual, expected)
    for one, emulated in zip(results["worker-1"], results["emulated"], strict=True):
        for actual, expected in zip(one, emulated, strict=True):
            assert torch.equal(actual, expected)

    program = r'''
import os
import sys
import torch
from flagmega.errors import RuntimeContractError
from flagmega.runtime import load
runtime = load(sys.argv[1], device="cpu")
value = torch.full((1, 64), 0.125, dtype=torch.bfloat16)
outputs = tuple(torch.empty((1, size), dtype=torch.bfloat16) for size in (64, 32, 32))
runtime.prepare(value, *outputs)
try:
    if os.environ.get("OMP_THREAD_LIMIT") == "1":
        try:
            runtime.run_into(value, *outputs)
        except RuntimeContractError as error:
            assert "error -2" in str(error), str(error)
        else:
            raise AssertionError("A reduced worker team entered the kernel")
    else:
        runtime.run_into(value, *outputs)
        assert all(torch.isfinite(output.float()).all() for output in outputs)
finally:
    runtime.close()
'''
    artifact = artifacts["worker-4"]
    subprocess.run(
        [sys.executable, "-c", program, str(artifact)],
        check=True, env=os.environ.copy(), timeout=30,
    )
    subprocess.run(
        [sys.executable, "-c", program, str(artifact)],
        check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}, timeout=30,
    )


def _rotary(tokens, head_dim=32, theta=10000.0, attention_scaling=1.2):
    config = PagedAttentionStateConfig(1, 2, 32)

    class Graph(fm.Module):
        def __init__(self):
            super().__init__(
                dialect="distributed", stage="frozen_constants", entry="main",
                metadata={"auto_distribution": {"placement": fm.Placement((1, 1), "yx", "bb").to_data()}},
            )

        def forward(self):
            reference = self.input(
                "reference", fm.tensor_type("bfloat16", (tokens, 17)), id="reference"
            )
            state = self.input("state", config.ref_type, id="state")
            pair = fm.F.nn.rotary_embedding(
                reference, state, head_dim=head_dim, theta=theta,
                attention_scaling=attention_scaling, name="rotary",
            )
            self.function("main", (reference, state), (pair,))

    return config, Graph().build()


@pytest.mark.parametrize(
    "tokens,past,head_dim,theta,attention_scaling",
    [(1, 3, 32, 10000.0, 1.2), (3, 13, 32, 10000.0, 1.2), (1, 1, 128, 1000000.0, 1.0)],
)
def test_cpu_worker_rotary_decode_matches_reference_and_emulation(
    tmp_path, tokens, past, head_dim, theta, attention_scaling,
):
    config, module = _rotary(tokens, head_dim, theta, attention_scaling)
    compiled = {
        policy: _compile(
            module,
            execution_policy="cpu-worker/v1" if workers else None,
            worker_count=workers,
        )
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, artifact_module in compiled.items():
        descriptor = describe_cpp_package(artifact_module)
        assert [
            (call["family"], call["variant"])
            for call in descriptor["render_calls"]
        ] == [("rotary_embedding", "decode")]
        assert not descriptor["distributed_entry"]
        if policy.startswith("worker"):
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )

    results = {}
    for policy, artifact_module in compiled.items():
        artifact = _write(artifact_module, tmp_path / f"rotary-{tokens}-{policy}")
        runtime = load(artifact, device="cpu")
        try:
            state = create_paged_attention_state(config, device="cpu")
            state.seq_lens.fill_(past)
            reference = torch.zeros((tokens, 17), dtype=torch.bfloat16)
            outputs = tuple(
                torch.full((tokens, 1, head_dim), torch.nan, dtype=torch.float32)
                for _ in range(2)
            )
            buffers = {}
            binding = runtime.buffer_plan.function_map[artifact_module.entry]
            for value, names in binding.parameters:
                if isinstance(artifact_module.node_map[value].type, fm.RefType):
                    buffers.update(zip(names, (
                        state.kv_caches, state.query_start_loc, state.seq_lens,
                        state.slot_mapping, state.block_table,
                    ), strict=True))
                else:
                    for name in names:
                        buffers[name] = reference
            for _, names in binding.outputs:
                buffers.update(zip(names, outputs, strict=True))
            arguments = [buffers[str(arg["buffer"])] for arg in runtime.external_arguments]
            runtime.prepare(*arguments)
            runtime.run_into(*arguments)
            angles = torch.outer(
                torch.arange(past, past + tokens).float(),
                theta ** (-torch.arange(0, head_dim, 2).float() / head_dim),
            )
            angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
            expected_pair = (
                angles.cos() * attention_scaling,
                angles.sin() * attention_scaling,
            )
            for actual, expected in zip(outputs, expected_pair, strict=True):
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
            if head_dim == 128:
                assert outputs[1][0, 0, 36] == expected_pair[1][0, 0, 36]
            assert state.sequence_length == past
            results[policy] = tuple(output.clone() for output in outputs)
        finally:
            runtime.close()

    for policy in ("worker-4", "emulated"):
        for actual, expected in zip(results["worker-1"], results[policy], strict=True):
            assert torch.equal(actual, expected)


def _two_layer_qkv_rope():
    config = PagedAttentionStateConfig(
        2, 1, 32, block_size=2, num_blocks=3, lanes=8,
    )

    mesh = fm.Placement((1, 1), "yx", "bb")
    broad = fm.SBP.broadcast()

    class Graph(fm.Module):
        def __init__(self):
            super().__init__(
                dialect="high_level", stage="distributed", entry="main",
                metadata={"auto_distribution": {"placement": mesh.to_data()}},
            )

        def forward(self):
            q = self.input("q", fm.tensor_type("bfloat16", (1, 2, 32)))
            k = self.input("k", fm.tensor_type("bfloat16", (1, 1, 32)))
            v = self.input("v", k.type)
            scale = self.input("scale", fm.tensor_type("bfloat16", (32,)))
            bias = self.input("bias", scale.type)
            cos = self.input("cos", fm.tensor_type("float32", (1, 1, 16)))
            sin = self.input("sin", cos.type)
            state = self.input("state", config.ref_type)
            inputs = (q, k, v, scale, bias, cos, sin, state)

            def broadcast(value):
                return fm.F.distributed.boxing(value, fm.DistributedType(
                    value.type, (broad,) * value.type.rank, mesh,
                ))

            q, k, v, scale, bias, cos, sin = tuple(
                broadcast(value) for value in (q, k, v, scale, bias, cos, sin)
            )
            outputs = []
            for layer in range(2):
                result = fm.F.nn.qkv_rope_with_cache(
                    fm.F.builtin.tuple(q, k, v), scale, scale, bias, bias,
                    cos, sin, state,
                    fm.F.builtin.scalar_const(fm.tensor_type("int32", ()), layer),
                    fm.F.builtin.scalar_const(fm.tensor_type("bool", ()), layer == 1),
                    fm.F.nn.norm_stats(q, axis=-1, use_mean=False),
                    fm.F.nn.norm_stats(k, axis=-1, use_mean=False),
                    q_axis=-1, q_epsilon=1e-6, q_use_mean=False,
                    q_round_before_scale=True,
                    k_axis=-1, k_epsilon=1e-6, k_use_mean=False,
                    k_round_before_scale=True, rotary_dim=16,
                    qkv_layout=("seq", "head", "dim"),
                    attention_layout=("seq", "head", "dim"),
                    name=f"qkv_{layer}",
                )
                query = fm.F.tensors.get_item(result, 0)
                outputs.append(fm.F.distributed.boxing(
                    query, query.type.tensor, name=f"query_{layer}",
                ))
            self.function("main", inputs, tuple(outputs))

    return Graph().build(), config


def test_cpu_worker_fused_qkv_rope_cache_two_calls_publish_once(tmp_path):
    module, config = _two_layer_qkv_rope()
    compiled = {
        policy: _compile(
            module,
            execution_policy="cpu-worker/v1" if workers else None,
            worker_count=workers,
        )
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, artifact_module in compiled.items():
        descriptor = describe_cpp_package(artifact_module)
        assert {
            (call["family"], call["variant"])
            for call in descriptor["render_calls"]
        } <= {
            ("norm_stats", "local"), ("qkv_rope_with_cache", "decode"),
            ("distributed_boxing", "tensor_load"), ("distributed_boxing", "tensor_store"),
        }
        assert ("qkv_rope_with_cache", "decode") in {
            (call["family"], call["variant"])
            for call in descriptor["render_calls"]
        }
        assert sum(
            event["kind"] == "tir.kernel_call"
            and event["family"] == "qkv_rope_with_cache"
            for event in descriptor["entry_events"]
        ) == 2
        if policy.startswith("worker"):
            assert tuple(descriptor["grid"]) == (1, 1, 1)
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )

    generator = torch.Generator().manual_seed(177)
    values = {
        name: (torch.randint(-3, 4, shape, generator=generator).float() / 8).bfloat16()
        for name, shape in (("q", (1, 2, 32)), ("k", (1, 1, 32)), ("v", (1, 1, 32)))
    }
    values["scale"] = (torch.randint(1, 5, (32,), generator=generator).float() / 8).bfloat16()
    values["bias"] = (torch.randint(-2, 3, (32,), generator=generator).float() / 16).bfloat16()
    values["cos"] = torch.full((1, 1, 16), 0.75)
    values["sin"] = torch.full((1, 1, 16), 0.625)
    results = {}
    for policy, artifact_module in compiled.items():
        artifact = _write(artifact_module, tmp_path / f"qkv-rope-{policy}")
        runtime = load(artifact, device="cpu")
        reference_state = create_paged_attention_state(config, device="cpu")
        evaluator = TorchEvaluator(DictWeightResolver({}))
        try:
            state = create_paged_attention_state(config, device="cpu")
            page_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
            state.block_table.copy_(page_table)
            reference_state.block_table.copy_(page_table)
            state.kv_caches.copy_(torch.linspace(-1, 1, state.kv_caches.numel()).reshape_as(state.kv_caches).bfloat16())
            reference_state.kv_caches.copy_(state.kv_caches)
            policy_results = []
            for _ in range(4):
                outputs = tuple(
                    torch.full((1, 2, 32), torch.nan, dtype=torch.bfloat16)
                    for _ in range(2)
                )
                expected_outputs = evaluator.run(
                    module, {**values, "state": reference_state},
                )
                buffers = {}
                binding = runtime.buffer_plan.function_map[artifact_module.entry]
                for value, names in binding.parameters:
                    node = artifact_module.node_map[value]
                    if isinstance(node.type, fm.RefType):
                        buffers.update((buffer, getattr(state, field)) for buffer, (field, _) in zip(
                            names, node.type.fields, strict=True,
                        ))
                    else:
                        assert len(names) == 1
                        buffers[names[0]] = values[node.attrs["name"]]
                for (_, names), output in zip(binding.outputs, outputs, strict=True):
                    assert len(names) == 1
                    buffers[names[0]] = output
                arguments = [buffers[str(arg["buffer"])] for arg in runtime.external_arguments]
                runtime.prepare(*arguments)
                runtime.run_into(*arguments)
                for actual, expected in zip(outputs, expected_outputs, strict=True):
                    torch.testing.assert_close(actual, expected.reshape_as(actual), rtol=0, atol=0)
                torch.testing.assert_close(state.kv_caches, reference_state.kv_caches, rtol=0, atol=0)
                assert state.sequence_length == reference_state.sequence_length
                assert torch.equal(state.slot_mapping, reference_state.slot_mapping)
                policy_results.append(tuple(output.clone() for output in outputs))
            assert state.sequence_length == 4
            results[policy] = policy_results
        finally:
            runtime.close()

    for policy in ("worker-4", "emulated"):
        for one_step, other_step in zip(results["worker-1"], results[policy], strict=True):
            for actual, expected in zip(one_step, other_step, strict=True):
                assert torch.equal(actual, expected)


def _projected_qkv_rope():
    config = PagedAttentionStateConfig(
        1, 1, 32, block_size=2, num_blocks=3, lanes=8,
    )

    class Graph(fm.Module):
        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", (1, 64)))
            weights = [
                self.weight(
                    name, fm.tensor_type("bfloat16", (64, size)),
                    source="memory", key=name, id=name,
                )
                for name, size in (
                    ("q_weight", 64), ("k_weight", 32), ("v_weight", 32),
                )
            ]
            scale = self.input("scale", fm.tensor_type("bfloat16", (32,)))
            bias = self.input("bias", scale.type)
            cos = self.input("cos", fm.tensor_type("float32", (1, 1, 16)))
            sin = self.input("sin", cos.type)
            state = self.input("state", config.ref_type)
            none = fm.F.builtin.none()
            projected = fm.F.nn.qkv_parallel_linear(
                value, *weights, *(none,) * 9,
                num_heads=2, num_kv_heads=1,
                output_data_type="bfloat16", name="qkv",
            )
            q, k, v = (
                fm.F.tensors.reshape(
                    fm.F.tensors.get_item(projected, index), shape,
                    name=f"{role}_view",
                )
                for index, (role, shape) in enumerate((
                    ("q", (1, 2, 32)), ("k", (1, 1, 32)), ("v", (1, 1, 32)),
                ))
            )
            result = fm.F.nn.qkv_rope_with_cache(
                fm.F.builtin.tuple(q, k, v), scale, scale, bias, bias,
                cos, sin, state,
                fm.F.builtin.scalar_const(fm.tensor_type("int32", ()), 0),
                fm.F.builtin.scalar_const(fm.tensor_type("bool", ()), True),
                fm.F.nn.norm_stats(q, axis=-1, use_mean=False),
                fm.F.nn.norm_stats(k, axis=-1, use_mean=False),
                q_axis=-1, q_epsilon=1e-6, q_use_mean=False,
                q_round_before_scale=True,
                k_axis=-1, k_epsilon=1e-6, k_use_mean=False,
                k_round_before_scale=True, rotary_dim=16,
                qkv_layout=("seq", "head", "dim"),
                attention_layout=("seq", "head", "dim"),
                name="apply",
            )
            self.function(
                "main", (value, scale, bias, cos, sin, state),
                (fm.F.tensors.get_item(result, 0, name="query"),),
            )

    return Graph(dialect="high_level", stage="imported", entry="main").build(), config


def test_cpu_worker_projected_qkv_inline_stats_and_cache_match(tmp_path):
    module, config = _projected_qkv_rope()
    compiled = {
        policy: _compile(
            module,
            execution_policy="cpu-worker/v1" if workers else None,
            worker_count=workers,
        )
        for policy, workers in (("worker-1", 1), ("worker-4", 4), ("emulated", None))
    }
    for policy, artifact_module in compiled.items():
        descriptor = describe_cpp_package(artifact_module)
        families = {
            (call["family"], call["variant"])
            for call in descriptor["render_calls"]
        }
        assert ("qkv_parallel_linear", "packed_fused_gemv") in families
        if policy.startswith("worker"):
            assert ("gather_reduce_qkv_rope_with_cache", "decode") in families
            assert ("qkv_rope_with_cache", "decode") not in families
            assert ("norm_stats", "local") not in families
            assert tuple(descriptor["grid"]) == (1, 1, 1)
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )

    generator = torch.Generator().manual_seed(613)
    weights = {
        name: (torch.randint(-3, 4, (64, size), generator=generator).float() / 8).bfloat16()
        for name, size in (
            ("q_weight", 64), ("k_weight", 32), ("v_weight", 32),
        )
    }
    checkpoint = MemoryCheckpoint(
        {},
        {
            name: TensorInfo(
                name, fm.DType.BFLOAT16, tuple(value.shape), "memory"
            )
            for name, value in weights.items()
        },
        weights,
    )
    values = {
        "value": (torch.randint(-3, 4, (1, 64), generator=generator).float() / 8).bfloat16(),
        "scale": (torch.randint(1, 5, (32,), generator=generator).float() / 8).bfloat16(),
        "bias": (torch.randint(-2, 3, (32,), generator=generator).float() / 16).bfloat16(),
        "cos": torch.full((1, 1, 16), 0.75),
        "sin": torch.full((1, 1, 16), 0.625),
    }
    results = {}
    for policy, artifact_module in compiled.items():
        artifact = _write(
            artifact_module, tmp_path / f"projected-qkv-rope-{policy}",
            checkpoint=checkpoint,
        )
        runtime = load(artifact, device="cpu")
        reference_state = create_paged_attention_state(config, device="cpu")
        evaluator = TorchEvaluator(DictWeightResolver(weights))
        try:
            state = create_paged_attention_state(config, device="cpu")
            page_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
            state.block_table.copy_(page_table)
            reference_state.block_table.copy_(page_table)
            initial_cache = torch.linspace(
                -1, 1, state.kv_caches.numel()
            ).reshape_as(state.kv_caches).bfloat16()
            state.kv_caches.copy_(initial_cache)
            reference_state.kv_caches.copy_(initial_cache)
            policy_results = []
            for _ in range(4):
                output = torch.full((1, 2, 32), torch.nan, dtype=torch.bfloat16)
                expected = evaluator.run(
                    module,
                    {**values, **weights, "state": reference_state},
                )[0]
                buffers = {}
                binding = runtime.buffer_plan.function_map[artifact_module.entry]
                for value, names in binding.parameters:
                    node = artifact_module.node_map[value]
                    if isinstance(node.type, fm.RefType):
                        buffers.update((buffer, getattr(state, field)) for buffer, (field, _) in zip(
                            names, node.type.fields, strict=True,
                        ))
                    else:
                        assert len(names) == 1
                        buffers[names[0]] = values[node.attrs["name"]]
                for _, names in binding.outputs:
                    assert len(names) == 1
                    buffers[names[0]] = output
                arguments = [buffers[str(arg["buffer"])] for arg in runtime.external_arguments]
                runtime.prepare(*arguments)
                runtime.run_into(*arguments)
                torch.testing.assert_close(
                    output, expected.reshape_as(output), rtol=0, atol=0,
                    msg=f"{policy} inline QKV mismatch",
                )
                torch.testing.assert_close(
                    state.kv_caches, reference_state.kv_caches, rtol=0, atol=0
                )
                assert state.sequence_length == reference_state.sequence_length
                assert torch.equal(state.slot_mapping, reference_state.slot_mapping)
                policy_results.append(output.clone())
            assert state.sequence_length == 4
            results[policy] = policy_results
        finally:
            runtime.close()

    for policy in ("worker-4", "emulated"):
        for actual, expected in zip(results["worker-1"], results[policy], strict=True):
            assert torch.equal(actual, expected)


def _paged_attention(*, probability_rounding="normalized", num_blocks=3, softmax_block_size=64):
    config = PagedAttentionStateConfig(
        1, 1, 16, block_size=2, num_blocks=num_blocks, lanes=8,
    )

    class Graph(fm.Module):
        def __init__(self):
            super().__init__(
                dialect="high_level", stage="imported", entry="main",
                metadata={"auto_distribution": {"placement": fm.Placement((1, 1), "yx", "bb").to_data()}},
            )

        def forward(self):
            query = self.input("query", fm.tensor_type("bfloat16", (1, 2, 16)))
            state = self.input("state", config.ref_type)
            result = fm.F.nn.paged_attention(
                query, state, fm.F.builtin.scalar_const(fm.tensor_type("int32", ()), 0),
                scale=0.25, layout=("seq", "head", "dim"), hidden_size=32,
                probability_rounding=probability_rounding,
                softmax_block_size=softmax_block_size, name="attention",
            )
            self.function("main", (query, state), (result,))

    return Graph().build(), config


@pytest.mark.parametrize("probability_rounding", ("normalized", "online_bf16"))
def test_cpu_worker_paged_attention_partial_and_combine_match(
    tmp_path, probability_rounding,
):
    module, config = _paged_attention(
        probability_rounding=probability_rounding, softmax_block_size=16,
    )
    compiled = {
        policy: _compile(
            module,
            execution_policy="cpu-worker/v1" if workers else None,
            worker_count=workers,
        )
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, artifact_module in compiled.items():
        descriptor = describe_cpp_package(artifact_module)
        families = {(call["family"], call["variant"]) for call in descriptor["render_calls"]}
        assert ("paged_attention_partial", "decode_t16") in families
        assert ("paged_attention_combine", "decode") in families
        if policy.startswith("worker"):
            assert tuple(descriptor["grid"]) == (1, 1, 1)
            assert descriptor["distributed_entry"]
            assert [event["kind"] for event in descriptor["entry_events"]] == [
                "tir.kernel_call", "barrier", "tir.kernel_call",
            ]
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )

    generator = torch.Generator().manual_seed(319)
    query = (torch.randint(-3, 4, (1, 2, 16), generator=generator).float() / 8).bfloat16()
    cache = (torch.randint(-3, 4, (3, 1, 2, 2, 1, 2, 8), generator=generator).float() / 8).bfloat16()
    results = {}
    for policy, artifact_module in compiled.items():
        artifact = _write(artifact_module, tmp_path / f"attention-{policy}")
        runtime = load(artifact, device="cpu")
        evaluator = TorchEvaluator(DictWeightResolver({}))
        try:
            state = create_paged_attention_state(config, device="cpu")
            reference_state = create_paged_attention_state(config, device="cpu")
            page_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
            state.block_table.copy_(page_table)
            reference_state.block_table.copy_(page_table)
            state.kv_caches.copy_(cache)
            reference_state.kv_caches.copy_(cache)
            policy_results = []
            for context in (1, 2, 3, 5):
                state.seq_lens.fill_(context)
                reference_state.seq_lens.fill_(context)
                state.slot_mapping.fill_(context - 1)
                reference_state.slot_mapping.fill_(context - 1)
                output = torch.full((1, 2, 16), torch.nan, dtype=torch.bfloat16)
                expected = evaluator.run(module, {"query": query, "state": reference_state})[0]
                buffers = {}
                binding = runtime.buffer_plan.function_map[artifact_module.entry]
                for value, names in binding.parameters:
                    node = artifact_module.node_map[value]
                    if isinstance(node.type, fm.RefType):
                        buffers.update((buffer, getattr(state, field)) for buffer, (field, _) in zip(
                            names, node.type.fields, strict=True,
                        ))
                    else:
                        assert len(names) == 1
                        buffers[names[0]] = query
                for _, names in binding.outputs:
                    assert len(names) == 1
                    buffers[names[0]] = output
                arguments = [buffers[str(arg["buffer"])] for arg in runtime.external_arguments]
                runtime.prepare(*arguments)
                runtime.run_into(*arguments)
                torch.testing.assert_close(
                    output,
                    expected.reshape_as(output),
                    rtol=1 / 128,
                    atol=1 / 256,
                    msg=f"{policy} attention mismatch at context {context}",
                )
                assert state.sequence_length == context
                assert state.slot_mapping.item() == context - 1
                assert torch.equal(state.kv_caches, cache)
                policy_results.append(output.clone())
            results[policy] = policy_results
        finally:
            runtime.close()

    for actual, expected in zip(results["worker-1"], results["worker-4"], strict=True):
        assert torch.equal(actual, expected)
    for actual, expected in zip(results["worker-1"], results["emulated"], strict=True):
        if probability_rounding == "normalized":
            assert torch.equal(actual, expected)
        else:
            torch.testing.assert_close(actual, expected, rtol=1 / 128, atol=1 / 256)


def test_cpu_emulated_paged_attention_normalized_probability_rounding(tmp_path):
    module, config = _paged_attention()
    artifact_module = _compile(module)
    runtime = load(_write(artifact_module, tmp_path / "attention-normalized-emulated"), device="cpu")
    evaluator = TorchEvaluator(DictWeightResolver({}))
    query = torch.zeros((1, 2, 16), dtype=torch.bfloat16)
    cache = torch.zeros((3, 1, 2, 2, 1, 2, 8), dtype=torch.bfloat16)
    page_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
    values = torch.tensor([-2.5, 2.25, -6.0], dtype=torch.bfloat16)
    for token, value in enumerate(values):
        physical_block = int(page_table[0, token // 2])
        cache[physical_block, 0, 1, token % 2, 0, 0, 0] = value
    state = create_paged_attention_state(config, device="cpu")
    reference_state = create_paged_attention_state(config, device="cpu")
    for value in (state, reference_state):
        value.block_table.copy_(page_table)
        value.kv_caches.copy_(cache)
        value.seq_lens.fill_(3)
        value.slot_mapping.fill_(2)
    try:
        output = torch.full((1, 2, 16), torch.nan, dtype=torch.bfloat16)
        expected = evaluator.run(module, {"query": query, "state": reference_state})[0]
        buffers = {}
        binding = runtime.buffer_plan.function_map[artifact_module.entry]
        for value, names in binding.parameters:
            node = artifact_module.node_map[value]
            if isinstance(node.type, fm.RefType):
                buffers.update((buffer, getattr(state, field)) for buffer, (field, _) in zip(
                    names, node.type.fields, strict=True,
                ))
            else:
                buffers[names[0]] = query
        for _, names in binding.outputs:
            buffers[names[0]] = output
        arguments = [buffers[str(arg["buffer"])] for arg in runtime.external_arguments]
        runtime.prepare(*arguments)
        runtime.run_into(*arguments)
        assert expected[0, 0, 0].item() == -2.09375
        assert torch.equal(output, expected.reshape_as(output))
    finally:
        runtime.close()


@pytest.mark.parametrize("probability_rounding", ("normalized", "online_bf16"))
def test_cpu_paged_attention_rounding_crosses_token_tiles(
    tmp_path, probability_rounding,
):
    module, config = _paged_attention(
        probability_rounding=probability_rounding, num_blocks=12,
    )
    compiled = {
        workers: _compile(
            module,
            execution_policy="cpu-worker/v1" if workers is not None else None,
            worker_count=workers,
        )
        for workers in ((None, 1, 4) if probability_rounding == "normalized" else (1, 4))
    }
    generator = torch.Generator().manual_seed(719)
    query = (torch.randn((1, 2, 16), generator=generator) / 4).bfloat16()
    cache = torch.randn(
        (12, 1, 2, 2, 1, 2, 8), generator=generator,
    ).bfloat16()
    page_table = torch.randperm(12, generator=generator).to(torch.int32).reshape(1, -1)
    results = {}
    for workers, artifact_module in compiled.items():
        runtime = load(_write(artifact_module, tmp_path / f"attention-long-{workers}"), device="cpu")
        evaluator = TorchEvaluator(DictWeightResolver({}))
        try:
            state = create_paged_attention_state(config, device="cpu")
            reference_state = create_paged_attention_state(config, device="cpu")
            state.block_table.copy_(page_table)
            reference_state.block_table.copy_(page_table)
            state.kv_caches.copy_(cache)
            reference_state.kv_caches.copy_(cache)
            worker_results = []
            for context in (15, 16, 17, 24):
                state.seq_lens.fill_(context)
                reference_state.seq_lens.fill_(context)
                state.slot_mapping.fill_(context - 1)
                reference_state.slot_mapping.fill_(context - 1)
                output = torch.full((1, 2, 16), torch.nan, dtype=torch.bfloat16)
                expected = evaluator.run(module, {"query": query, "state": reference_state})[0]
                buffers = {}
                binding = runtime.buffer_plan.function_map[artifact_module.entry]
                for value, names in binding.parameters:
                    node = artifact_module.node_map[value]
                    if isinstance(node.type, fm.RefType):
                        buffers.update((buffer, getattr(state, field)) for buffer, (field, _) in zip(
                            names, node.type.fields, strict=True,
                        ))
                    else:
                        buffers[names[0]] = query
                for _, names in binding.outputs:
                    buffers[names[0]] = output
                arguments = [buffers[str(arg["buffer"])] for arg in runtime.external_arguments]
                runtime.prepare(*arguments)
                runtime.run_into(*arguments)
                torch.testing.assert_close(
                    output, expected.reshape_as(output), rtol=1 / 128, atol=1 / 256,
                    msg=f"{probability_rounding} worker={workers} context={context}",
                )
                worker_results.append(output.clone())
            results[workers] = worker_results
        finally:
            runtime.close()
    for actual, expected in zip(results[1], results[4], strict=True):
        assert torch.equal(actual, expected)


def test_cpu_worker_rejects_sharded_normalized_paged_attention():
    module, _ = _paged_attention()
    compiled = _compile(module, execution_policy="cpu-worker/v1", worker_count=1)
    descriptor = describe_cpp_package(compiled)
    for call in descriptor["render_calls"]:
        if call["family"] == "paged_attention_partial":
            call["context_shards"] = 2
    with pytest.raises(
        CodegenError, match="normalized paged attention requires one context shard",
    ):
        _describe_cpp_entry(compiled, descriptor)
