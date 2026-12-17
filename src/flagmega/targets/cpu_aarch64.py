"""CPU (aarch64 host) physical target for FlagMega.

The C++ (FTT) backend's CPU route: the same graph, packing, distribution and
TIR selection pipeline as the device targets, emitting one C++ source that a
plain host toolchain builds into a shared library.  Machine geometry mirrors
the Iluvatar target the FTT templates were tuned against, because the packed
kernel templates derive their tile structure from `warp_size`; the block
itself is emulated by an OpenMP team at launch (see `arch/cpu/` in the FTT
headers and the `platform == "cpu"` branch of the call-graph entry template).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.codegen.cpp.build import (
    CPU_EXECUTION_POLICY,
    CPU_WORKER_EXECUTION_POLICY,
    DEFAULT_CPU_EXECUTION_POLICY,
    default_cpu_worker_count,
    validate_cpu_execution_policy,
)
from flagmega.ir import Placement
from flagmega.weight_quantization import (
    INT8_WEIGHT_QUANTIZATION,
    validate_weight_quantization,
)
from flagmega.targets.iluvatar_bi_v150 import IluvatarBiV150Machine
from flagmega.targets.ntt_options import NttTargetOptions
from flagmega.targets.pyntt import PyNttTarget


def cpu_triton_implementation_model():
    """The COREX catalog, which this emulation mirrors.

    The CPU route deliberately mirrors the Iluvatar machine end to end --
    geometry, features and implementation catalog -- because the packed FTT
    templates were written for that machine shape; the launch shim and the
    `arch/cpu` primitive layer realize the same contract on a host.
    """
    from dataclasses import replace

    from flagmega.targets.iluvatar_bi_v150 import (
        corex_triton_implementation_model,
    )
    model = corex_triton_implementation_model()
    # This template walks the token rows in an M loop (Triton and both C++
    # variants), so a prefill batch keeps it as a candidate.
    row_loop = "tir.dense_matmul.packed_k_major_gemv_norm_stats"
    # Native GGUF weights decode integer blocks and never read an fp8
    # activation, so the SIMT kernels also serve cpu-worker/v1, which has no
    # fp8 feature.
    native_ids = ("tir.block_fp8.simt", "tir.matmul_glu.simt")
    implementations = tuple(
        replace(implementation, contract={**implementation.contract, "supports_local_row_loop": True})
        if implementation.id == row_loop else implementation
        for implementation in model.implementations
    )
    native = tuple(
        replace(implementation, id=f"{implementation.id}_native", requires=(),
                contract={**implementation.contract, "native_weight_encoding": True})
        for implementation in implementations if implementation.id in native_ids
    )
    preferences = {
        family: (
            *(f"{candidate}_native" for candidate in candidates if candidate in native_ids),
            *candidates,
        )
        for family, candidates in model.preferences.items()
    }
    return replace(
        model, implementations=(*implementations, *native), preferences=preferences
    )


@dataclass(frozen=True)
class CpuAarch64Capability:
    """A single cache-coherent host process seen as one emulated device.

    The feature flags mirror the Iluvatar target exactly so the pipeline
    selects the same kernels the device route does; the primitives those
    paths need are provided (or safely stubbed) by `arch/cpu` headers, and
    the launch shim realizes the geometry with an OpenMP team.
    """

    compute_capability: tuple[int, int] = (7, 1)
    warp_size: int = 64
    max_threads_per_block: int = 4096
    max_threads_per_sm: int = 8192
    max_registers_per_sm: int = 262144
    max_shared_memory_bytes: int = 131072
    supports_fp8_mma: bool = False
    supports_fp8: bool = True
    supports_async_copy: bool = True
    supports_flat_sme_count_wait: bool = True
    supports_cooperative_grid: bool = True
    supports_tma: bool = True
    supports_warp_specialize: bool = True
    supports_grid_sync: bool = True
    supports_mma_v3: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "compute_capability", tuple(self.compute_capability))
        if self.compute_capability != (7, 1):
            raise IRSchemaError("CpuAarch64Capability requires compute capability (7, 1).")
        for name in ("warp_size", "max_threads_per_block", "max_threads_per_sm",
                     "max_registers_per_sm", "max_shared_memory_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise IRSchemaError(f"CpuAarch64Capability {name} must be positive.")
        if self.max_threads_per_block > self.max_threads_per_sm:
            raise IRSchemaError("CpuAarch64Capability max_threads_per_block cannot exceed max_threads_per_sm.")
        for name in ("supports_fp8_mma", "supports_fp8", "supports_async_copy",
                     "supports_flat_sme_count_wait", "supports_cooperative_grid",
                     "supports_tma", "supports_warp_specialize",
                     "supports_grid_sync", "supports_mma_v3"):
            if type(getattr(self, name)) is not bool:
                raise IRSchemaError(f"CpuAarch64Capability {name} must be bool.")

    @property
    def package_profile(self) -> str:
        return "cpu_aarch64"

    @property
    def features(self) -> frozenset[str]:
        values = {"fp8"} if self.supports_fp8 else set()
        for enabled, name in (
            (self.supports_fp8_mma, "fp8_mma"),
            (self.supports_async_copy, "async_copy"),
            (self.supports_cooperative_grid, "cooperative_grid"),
            (self.supports_tma, "tma"),
            (self.supports_warp_specialize, "warp_specialize"),
            (self.supports_grid_sync, "grid_sync"),
            (self.supports_mma_v3, "mma_v3"),
        ):
            if enabled:
                values.add(name)
        return frozenset(values)

    def missing(self, requirements: Iterable[object]) -> tuple[str, ...]:
        return tuple(sorted({str(value) for value in requirements} - self.features))

    def supports(self, requirements: Iterable[object]) -> bool:
        return not self.missing(requirements)

    def to_data(self) -> dict[str, object]:
        return {
            "schema": "flagmega.cpu-aarch64-capability/v1",
            "compute_capability": list(self.compute_capability),
            "warp_size": self.warp_size,
            "max_threads_per_block": self.max_threads_per_block,
            "max_threads_per_sm": self.max_threads_per_sm,
            "max_registers_per_sm": self.max_registers_per_sm,
            "max_shared_memory_bytes": self.max_shared_memory_bytes,
            "supports_fp8_mma": self.supports_fp8_mma,
            "supports_fp8": self.supports_fp8,
            "supports_async_copy": self.supports_async_copy,
            "supports_flat_sme_count_wait": self.supports_flat_sme_count_wait,
            "supports_cooperative_grid": self.supports_cooperative_grid,
            "supports_tma": self.supports_tma,
            "supports_warp_specialize": self.supports_warp_specialize,
            "supports_grid_sync": self.supports_grid_sync,
            "supports_mma_v3": self.supports_mma_v3,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "CpuAarch64Capability":
        if data.get("schema") != "flagmega.cpu-aarch64-capability/v1":
            raise IRSchemaError(f"Unsupported CPU capability schema {data.get('schema')!r}.")
        return cls(
            compute_capability=tuple(data["compute_capability"]),
            warp_size=data["warp_size"],
            max_threads_per_block=data["max_threads_per_block"],
            max_threads_per_sm=data["max_threads_per_sm"],
            max_registers_per_sm=data["max_registers_per_sm"],
            max_shared_memory_bytes=data["max_shared_memory_bytes"],
            supports_fp8_mma=data["supports_fp8_mma"],
            supports_fp8=data["supports_fp8"],
            supports_async_copy=data["supports_async_copy"],
            supports_flat_sme_count_wait=data["supports_flat_sme_count_wait"],
            supports_cooperative_grid=data["supports_cooperative_grid"],
            supports_tma=data["supports_tma"],
            supports_warp_specialize=data["supports_warp_specialize"],
            supports_grid_sync=data["supports_grid_sync"],
            supports_mma_v3=data["supports_mma_v3"],
        )


class CpuAarch64Machine(IluvatarBiV150Machine):
    """One emulated device: a cache-coherent host process.

    Reuses the Iluvatar machine's launch/package/verify services (they are
    geometry-driven, and the geometry matches); only the platform identity,
    capability type and implementation catalog differ.
    """

    name = "cpu-aarch64"
    policy_version = "cpu-aarch64-machine/v1"
    codegen_platform = "cpu"
    codegen_architecture = "cpu"

    def __init__(self, capability: CpuAarch64Capability | None = None, *,
                 implementation_model=None):
        self.capability = capability or CpuAarch64Capability()
        self._implementation_model = implementation_model

    def triton_implementation_model(self, supplied=None):
        return supplied or self._implementation_model or cpu_triton_implementation_model()

    def default_ntt_options(self) -> NttTargetOptions:
        # A single block keeps the full reduction extent available to the CPU
        # fused-down implementation; split-K BF16 partials have different
        # rounding semantics. The same distribution is used by both execution
        # policies. Emulation still maps its logical warp to block_threads.
        return NttTargetOptions(
            placements=(Placement((1, 1), "yx", "bb"),),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )

    def bufferization_options(self):
        # The CPU mirrors the SM90 memory contract, but block_local_data is host
        # heap workspace here, not a fixed 64MB GPU shared-memory pool. Qwen4's
        # per-stream hc_norm gamma and scalar scales broadcast at runtime into
        # workspace (so decode and prefill share one rdata image); at prefill-512
        # that live workspace exceeds the inherited 64MB cap. The cap is only a
        # planner bound -- the runtime still allocates the plan's actual peak --
        # so give the CPU pool headroom within host memory.
        from dataclasses import replace
        options = super().bufferization_options()
        spaces = tuple(
            replace(space, maximum_bytes=1024 * 1024 * 1024)
            if space.name == "block_local_data" else space
            for space in options.memory_spaces
        )
        return replace(options, memory_spaces=spaces)


class CpuAarch64Target(PyNttTarget):
    """FlagMega PyNTT target selecting portable kernels for a host C++ build.

    The default policy is `cpu-worker/v1` with one worker per host core.
    `emulated-grid/v1` keeps the emulated CTA and stays as the test oracle.
    """

    name = "cpu-aarch64"
    policy_version = "pyntt-cpu-aarch64/v1"
    default_execution_policy = DEFAULT_CPU_EXECUTION_POLICY
    # Post-boundary PackToBitcast: the C++ templates read a final-axis pack of
    # a scalar tensor as the same bytes, so it stays a view.
    post_boundary_pack_to_bitcast = True

    def __init__(self, capability: CpuAarch64Capability | None = None, *,
                 options: NttTargetOptions | None = None, triton_implementation_model=None,
                 execution_policy: str | None = None,
                 worker_count: int | None = None,
                 weight_quantization: str | None = None, **kwargs):
        validate_weight_quantization(weight_quantization)
        if weight_quantization == INT8_WEIGHT_QUANTIZATION and (
            execution_policy not in (None, CPU_WORKER_EXECUTION_POLICY)
        ):
            raise ValueError("int8 weights require the cpu-worker/v1 execution policy.")
        execution_policy = execution_policy or self.default_execution_policy
        self.execution_policy, self.worker_count = self._resolve_policy(
            execution_policy, worker_count
        )
        self.weight_quantization = (
            INT8_WEIGHT_QUANTIZATION if weight_quantization == INT8_WEIGHT_QUANTIZATION else None
        )
        if capability is None and self.execution_policy == CPU_WORKER_EXECUTION_POLICY:
            # The worker primitives have no fp8 path; the emulated grid keeps
            # the stubbed device feature.
            capability = CpuAarch64Capability(supports_fp8=False)
        machine = CpuAarch64Machine(capability, implementation_model=triton_implementation_model)
        if options is None:
            # One block, so the whole reduction extent reaches one kernel under
            # either policy.
            options = machine.default_ntt_options()
        super().__init__(machine, target_name=self.name, policy_version=self.policy_version,
                         options=options,
                         triton_implementation_model=triton_implementation_model, **kwargs)

    @staticmethod
    def _resolve_policy(policy: str, worker_count: int | None) -> tuple[str, int]:
        if policy == CPU_WORKER_EXECUTION_POLICY and worker_count is None:
            worker_count = default_cpu_worker_count()
        return validate_cpu_execution_policy(policy, worker_count)

    def with_execution_policy(self, policy: str, *, worker_count: int | None = None):
        execution_policy, resolved_worker_count = self._resolve_policy(policy, worker_count)
        return type(self)(
            options=self.options,
            vectorization_policy=self.vectorization_policy,
            selection_policy=self.selection_policy,
            bufferization_policy=self.bufferization_policy,
            packing_policy=self.packing_policy,
            tir_selection_policy=self.tir_selection_policy,
            tir_lowering_policy=self.tir_lowering_policy,
            microkernel_selection_policy=self.microkernel_selection_policy,
            triton_implementation_model=self.triton_implementation_model,
            execution_policy=execution_policy,
            worker_count=resolved_worker_count,
            weight_quantization=self.weight_quantization,
        )

    def with_weight_quantization(self, quantization: str):
        validate_weight_quantization(quantization)
        return type(self)(
            options=self.options,
            vectorization_policy=self.vectorization_policy,
            selection_policy=self.selection_policy,
            bufferization_policy=self.bufferization_policy,
            packing_policy=self.packing_policy,
            tir_selection_policy=self.tir_selection_policy,
            tir_lowering_policy=self.tir_lowering_policy,
            microkernel_selection_policy=self.microkernel_selection_policy,
            triton_implementation_model=self.triton_implementation_model,
            execution_policy=self.execution_policy,
            worker_count=self.worker_count,
            weight_quantization=quantization,
        )

    def execution_metadata(self) -> dict[str, object]:
        return {
            "execution_policy": self.execution_policy,
            "worker_count": self.worker_count,
            # Only an int8 target records the mode, so BF16 metadata is unchanged.
            **({"weight_quantization": INT8_WEIGHT_QUANTIZATION} if self.weight_quantization else {}),
        }

    def verify(self, module) -> None:
        super().verify(module)
        if "target" not in module.metadata:
            return
        if self.weight_quantization and (
            getattr(self, "codegen_backend", "cpp") != "cpp"
            or self.execution_policy != CPU_WORKER_EXECUTION_POLICY
        ):
            raise IRVerificationError(
                "int8 weights require the C++ cpu-worker/v1 route.", stage=module.stage
            )
        if "target" not in module.metadata:
            return
        for key, expected in self.execution_metadata().items():
            if module.metadata.get(key) != expected:
                raise IRVerificationError(
                    f"CPU TIR {key} must be {expected!r} for the active target.",
                    stage=module.stage,
                )


__all__ = ["CpuAarch64Capability", "CpuAarch64Machine", "CpuAarch64Target",
           "cpu_triton_implementation_model"]
