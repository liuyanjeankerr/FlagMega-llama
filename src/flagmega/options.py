# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Immutable compiler options."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from flagmega.diagnostics.dump import DumpFlags
from flagmega.ir import Placement
from flagmega.weight_quantization import validate_weight_quantization


def parse_placement(value: str) -> Placement:
    """Parse the stable CLI placement spelling ``name=AxB/levels``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("placement must be a non-empty string")
    text = value.strip()
    try:
        name, rest = text.split("=", 1)
        dimensions, levels = rest.split("/", 1)
        hierarchy = tuple(int(item) for item in dimensions.lower().split("x"))
    except (ValueError, TypeError) as error:
        raise ValueError(
            "placement must use the form name=AxB[/...] / levels, "
            "for example cyx=4x8x16/cbb"
        ) from error
    if not name or not hierarchy or not levels:
        raise ValueError(
            "placement must use the form name=AxB[/...] / levels, "
            "for example cyx=4x8x16/cbb"
        )
    try:
        return Placement(hierarchy, name, levels)
    except Exception as error:
        raise ValueError(f"invalid placement {value!r}: {error}") from error


@dataclass(frozen=True)
class CompileOptions:
    target: str = "nvidia-sm90"
    # None selects the target's default graph backend; "ftt" or "ntt" selects
    # that backend's variant of the same target explicitly.
    target_backend: str | None = None
    emit_every_stage: bool = False
    require_review: bool = False
    work_dir: Path | None = None
    policy: str | None = None
    dump_flags: DumpFlags = DumpFlags.NONE
    # None preserves the target default, or the allocator in an existing plan.
    bufferize_opt_level: str | None = None
    placement: Placement | None = None
    # None preserves existing backend-independent compile/checkpoint APIs.
    # Executable CLI paths bind their actual backend before TIR proposals.
    codegen_backend: str | None = None
    require_adapter_free: bool = False

    # Source planning is opt-in and does not imply executable runtime support.
    heterogeneous_protocol: str | None = None

    # Shape-bucket specialization selected from a module's imported
    # ``shape_bucket`` declaration. None keeps the declaration's own selection
    # (or its largest bucket); the applied bindings are recorded in the
    # artifact's ``shape_bucket_binding`` metadata.
    shape_bucket_segment: int | None = None
    execution_policy: str | None = None
    worker_count: int | None = None
    weight_quantization: str | None = None

    def __post_init__(self) -> None:
        if self.heterogeneous_protocol is not None and (not isinstance(self.heterogeneous_protocol, str) or not self.heterogeneous_protocol.strip()):
            raise ValueError("heterogeneous_protocol must be a non-empty protocol name.")
        if self.target_backend not in (None, "ftt", "ntt"):
            raise ValueError("target_backend must be 'ftt' or 'ntt'.")
        validate_weight_quantization(self.weight_quantization)
        if self.codegen_backend not in (None, "cpp", "triton"):
            raise ValueError("codegen_backend must be 'cpp' or 'triton'.")
        if self.bufferize_opt_level not in (None, "fast", "optimized"):
            raise ValueError("bufferize_opt_level must be 'fast' or 'optimized'.")
        if (self.shape_bucket_segment is not None
                and (isinstance(self.shape_bucket_segment, bool)
                     or not isinstance(self.shape_bucket_segment, int)
                     or self.shape_bucket_segment < 0)):
            raise ValueError("shape_bucket_segment must be a non-negative integer.")
        if self.execution_policy is not None and (
            not isinstance(self.execution_policy, str) or not self.execution_policy.strip()
        ):
            raise ValueError("execution_policy must be a non-empty string.")
        if self.worker_count is not None and (
            type(self.worker_count) is not int or self.worker_count <= 0
        ):
            raise ValueError("worker_count must be a positive integer.")

    @property
    def effective_dump_flags(self) -> DumpFlags:
        """Keep ``emit_every_stage`` as a compatibility alias for Compile."""

        flags = DumpFlags(self.dump_flags)
        if self.emit_every_stage:
            flags |= DumpFlags.COMPILE
        return flags


@dataclass(frozen=True)
class RunOptions:
    device: str = "cuda:0"
