# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render and build one C++ package inside an artifact directory.

This is the C++ counterpart of ``render_triton_package``: the single entry
``artifacts/module.py`` calls when the artifact's codegen backend is ``cpp``.
It emits the source, compiles it, and returns the manifest's codegen
descriptor -- including the library's own hash, so a stale or hand-edited
library is rejected at load time the same way a stale generated source is.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from flagmega.codegen.cpp.build import (
    CPU_BF16_DOTS,
    CPU_COMPILER_FAMILIES,
    CPU_EXECUTION_POLICY,
    CPU_GENERIC_DOTS,
    CPU_NUMERICS_FLAGS,
    CPU_SVE_DOTS,
    CPU_WORKER_EXECUTION_POLICY,
    build_cpp_package,
    cpu_execution_contract,
    resolve_toolchain,
    validate_cpp_max_registers,
    validate_cpu_execution_policy,
    validate_weight_quantization_contract,
)
from flagmega.codegen.cpp.renderer import render_cpp_source_package

if TYPE_CHECKING:
    from flagmega.diagnostics import Dumper
    from flagmega.ir import IRModule


LIBRARY_NAME = "libflagmega_generated.so"


def cpp_runtime_metadata(package: Mapping[str, object]) -> dict[str, object]:
    """Keep runtime/provenance facts without duplicating source render contexts.

    ``programs`` and ``native_program_contexts`` are consumed only during C++
    source rendering and diagnostic annotation. The typed ``cpp_programs``
    manifest carries the runtime entries, invocations, signatures and resources;
    it is independently verified against the artifact's authoritative TIR.
    Full contexts remain available from ``render_cpp_source_package`` and its
    CODEGEN dump, and can be reconstructed from that TIR by the normal renderer.
    """
    return {key: value for key, value in package.items()
            if key not in {"programs", "native_program_contexts"}}


def _codegen_content_sha256(codegen: Mapping[str, object]) -> str:
    stable = {
        key: value for key, value in codegen.items()
        if key != "codegen_content_sha256"
    }
    provenance = codegen.get("build_provenance")
    if isinstance(provenance, Mapping):
        stable["build_provenance"] = {
            key: value for key, value in provenance.items()
            if key not in {
                "started_UTC", "completed_UTC", "stdout", "stderr",
                "actual_exit_code",
            }
        }
    encoded = json.dumps(
        stable, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_cpp_codegen_content(codegen: Mapping[str, object], *, target: str) -> None:
    declared_hash = codegen.get("codegen_content_sha256")
    if declared_hash is not None and declared_hash != _codegen_content_sha256(codegen):
        raise ValueError("C++ codegen content hash does not match its descriptor and build contract.")
    if target != "cpu-aarch64":
        return
    if not isinstance(declared_hash, str) or len(declared_hash) != 64:
        raise ValueError("CPU Artifact requires a codegen content hash; rebuild it with the current backend.")
    contract = codegen.get("cpu_execution")
    if not isinstance(contract, Mapping):
        raise ValueError("CPU Artifact is missing its execution and ISA contract; rebuild it with the current backend.")
    if contract.get("schema") != "flagmega.cpu-execution/v1":
        raise ValueError("Unsupported CPU Artifact execution contract schema.")
    policy = contract.get("execution_policy")
    if policy not in {CPU_EXECUTION_POLICY, CPU_WORKER_EXECUTION_POLICY}:
        raise ValueError(f"Unsupported CPU Artifact execution policy {policy!r}.")
    try:
        _, worker_count = validate_cpu_execution_policy(
            policy, contract.get("worker_count")
        )
    except ValueError as error:
        raise ValueError(f"Invalid CPU Artifact worker contract: {error}") from error
    if contract.get("worker_count") not in (None, worker_count):
        raise ValueError("CPU Artifact worker_count is inconsistent with its execution policy.")
    if policy == CPU_WORKER_EXECUTION_POLICY and contract.get("worker_count") != worker_count:
        raise ValueError("CPU worker Artifact requires an explicit worker_count.")
    if contract.get("target_architecture") != "aarch64":
        raise ValueError("CPU Artifact target architecture must be aarch64.")
    quantization = validate_weight_quantization_contract(
        contract.get("weight_quantization"), policy
    )
    if quantization != contract.get("weight_quantization"):
        raise ValueError(
            "CPU Artifact weight quantization is inconsistent with its execution policy."
        )
    required_isa = contract.get("required_isa")
    if required_isa not in ([], ["sve2", "svebf16"]):
        raise ValueError("CPU Artifact declares an unsupported ISA requirement set.")
    # The compiler family and the contraction flag are part of the numerical
    # contract: a rebuilt Artifact that changes either one has to be treated as
    # a new kernel, not a reload of the validated one.
    if contract.get("compiler_family") not in CPU_COMPILER_FAMILIES:
        raise ValueError("CPU Artifact does not name a clang or gcc compiler family; rebuild it with the current backend.")
    if contract.get("fp_contract") != "off":
        raise ValueError("CPU Artifact was built with floating-point contraction; rebuild it with the current backend.")
    bf16_dot = contract.get("bf16_dot")
    if bf16_dot not in CPU_BF16_DOTS:
        raise ValueError("CPU Artifact declares an unsupported BF16 dot path.")
    # The dot path names the code in the library, so it has to agree with the
    # ISA the library was compiled for.
    if bf16_dot not in (CPU_SVE_DOTS if required_isa else CPU_GENERIC_DOTS):
        raise ValueError(
            "CPU Artifact declares SVE2/BF16 but not an SVE dot path."
            if required_isa else
            "CPU Artifact declares an SVE dot path but portable ARM64."
        )
    provenance = codegen.get("build_provenance")
    argv = provenance.get("argv") if isinstance(provenance, Mapping) else None
    if not isinstance(argv, list) or not argv or any(not isinstance(value, str) for value in argv):
        raise ValueError("CPU Artifact requires the complete C++ compiler command.")
    if any(flag not in argv for flag in CPU_NUMERICS_FLAGS):
        raise ValueError("CPU Artifact was not compiled without floating-point contraction; rebuild it with the current backend.")
    compiler = provenance.get("compiler") if isinstance(provenance, Mapping) else None
    version = str(compiler.get("version", "")) if isinstance(compiler, Mapping) else ""
    family = contract.get("compiler_family")
    if (family == "clang") != ("clang" in version.lower()):
        raise ValueError("CPU Artifact compiler family does not match its build provenance.")


def render_cpp_package_artifact(
    module: IRModule,
    output_dir: str | Path,
    *,
    target: str,
    cpp_max_registers: int | None = None,
    cpp_operator_profile: str | None = None,
    dumper: Dumper | None = None,
) -> dict[str, object]:
    validate_cpp_max_registers(cpp_max_registers, target=target)
    if cpp_operator_profile is not None:
        from .operator_profile import validate_option
        validate_option(cpp_operator_profile, target=target)
    destination = Path(output_dir)
    package = (render_cpp_source_package(module, destination, dumper=dumper)
               if cpp_operator_profile is None else render_cpp_source_package(
                   module, destination, dumper=dumper, cpp_operator_profile=cpp_operator_profile))
    provenance: dict[str, object] = {}
    library = build_cpp_package(
        destination / str(package["source"]),
        destination / LIBRARY_NAME,
        target=target,
        max_registers_per_thread=cpp_max_registers,
        build_provenance=provenance,
    )
    descriptor = {
        **cpp_runtime_metadata(package),
        "library": library.name,
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "build_options": {"max_registers_per_thread": cpp_max_registers},
        "build_provenance": provenance,
    }
    if target == "cpu-aarch64":
        descriptor["cpu_execution"] = cpu_execution_contract(resolve_toolchain(target), module)
    return {
        **descriptor,
        "codegen_content_sha256": _codegen_content_sha256(descriptor),
    }


__all__ = [
    "LIBRARY_NAME",
    "cpp_runtime_metadata",
    "render_cpp_package_artifact",
    "verify_cpp_codegen_content",
]
