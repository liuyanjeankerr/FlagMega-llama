# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile a generated C++ package into a loadable shared library.

A Triton package needs no build step: the runtime JIT-compiles the generated
Python at prepare time. A C++ package does, and the compiler is the backend
vendor's, so the toolchain facts live per architecture here rather than in the
renderer.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import os
import shutil
import subprocess

from flagmega.errors import CodegenError
from flagmega.weight_quantization import INT8_WEIGHT_QUANTIZATION


FTT_INCLUDE_DIR = Path(__file__).parent / "ftt" / "include"


def validate_weight_quantization_contract(
    quantization: object, policy: str
) -> str | None:
    """Return the declared weight quantization, checked against the policy."""

    if quantization in (None, "bf16"):
        return None
    if quantization != INT8_WEIGHT_QUANTIZATION:
        raise ValueError(f"Unsupported weight quantization {quantization!r}.")
    if policy != CPU_WORKER_EXECUTION_POLICY:
        raise ValueError("int8 weights require the cpu-worker/v1 execution policy.")
    return INT8_WEIGHT_QUANTIZATION


def validate_cpp_max_registers(
    value: int | None, *, target: str, codegen_backend: str = "cpp",
    emit_executable: bool = True,
) -> None:
    """Reject unsupported resource requests before compilation or output writes."""
    if value is None:
        return
    if type(value) is not int or not 1 <= value <= 255:
        raise CodegenError("cpp_max_registers must be an integer between 1 and 255.")
    if (codegen_backend != "cpp" or not emit_executable
            or str(target) not in {"nvidia-sm89", "nvidia-sm90", "nvidia-sm120"}):
        raise CodegenError(
            "cpp_max_registers requires an executable NVIDIA C++ artifact."
        )


@dataclass(frozen=True)
class CppToolchain:
    """One backend's device-C++ compiler invocation."""

    name: str
    compiler: Path
    # Flags that select the device target. Separate from the generic flags so
    # a second architecture only supplies these.
    target_flags: tuple[str, ...]
    link_flags: tuple[str, ...]
    # Preprocessor definition that selects the FTT arch headers.
    arch_define: str
    host_flags: tuple[str, ...] = ("-fPIC",)

    def command(
        self, source: Path, output: Path, *, max_registers_per_thread: int | None = None,
    ) -> tuple[str, ...]:
        validate_cpp_max_registers(max_registers_per_thread, target=self.name)
        resource_flags = (() if max_registers_per_thread is None else
                          (f"--maxrregcount={max_registers_per_thread}",))
        return (
            str(self.compiler),
            *self.target_flags,
            "-std=c++20",
            "-O3",
            *resource_flags,
            *self.host_flags,
            "-shared",
            f"-D{self.arch_define}",
            f"-I{FTT_INCLUDE_DIR}",
            str(source),
            "-o",
            str(output),
            *self.link_flags,
        )


def _corex_root() -> Path:
    """Resolve the COREX installation the device compiler lives in."""

    override = os.environ.get("COREX_HOME")
    if override:
        return Path(override)
    return Path("/usr/local/corex")


def iluvatar_bi_v150_toolchain() -> CppToolchain:
    root = _corex_root()
    return CppToolchain(
        name="iluvatar-bi-v150",
        compiler=root / "bin" / "clang++",
        # `-x ivcore` selects COREX's device-C++ driver mode; ivcore11 is the
        # BI-V150's device architecture. Extra load latency lets the vendor
        # scheduler move packed BF16 loads ahead of dependent dot instructions,
        # including its pass after register allocation. Measured together on
        # the full decode package; neither flag changes arithmetic ordering.
        target_flags=("-x", "ivcore", "--cuda-gpu-arch=ivcore11",
                      "-mllvm", "-iluvatar-extra-load-latency=80",
                      "-mllvm", "-iluvatar-extra-latency-post-ra=40"),
        link_flags=(f"-L{root / 'lib64'}", "-lcudart"),
        arch_define="FTT_ARCH_ILUVATAR",
    )


CPU_EXECUTION_POLICY = "emulated-grid/v1"
CPU_WORKER_EXECUTION_POLICY = "cpu-worker/v1"
CPU_MAX_WORKER_COUNT = 1024
CPU_GENERIC_ARCH_FLAG = "-march=armv8-a"
CPU_SVE_ARCH_FLAG = "-march=armv9.2-a+sve2+bf16"
# The kernels write every rounding step themselves (2Sum, round-to-odd, the
# serial k chain) and the lane dot calls its FMA/BFDOT intrinsics directly, so
# a contracted expression changes the result, not just its speed.  Both
# compiler families accept this spelling.
CPU_NUMERICS_FLAGS = ("-ffp-contract=off",)
CPU_COMPILER_FAMILIES = ("clang", "gcc")
# Which BF16 dot a build uses.  "hardware" sums each row with k in the vector
# lanes and is accepted by the Artifact's tolerance gate; "rno" reproduces the
# oneDNN BF16 matmul bit for bit with the software round-to-odd model and is
# the reference for A/B.
CPU_HARDWARE_DOT = "hardware"
CPU_REFERENCE_DOT = "rno"
CPU_DOT_MODELS = (CPU_HARDWARE_DOT, CPU_REFERENCE_DOT)
CPU_NEON_RNO_DOT = "neon-rno"
CPU_SCALAR_RNO_DOT = "scalar"
CPU_SVE_RNO_DOT = "sve-bfdot-rno"
CPU_NEON_LANE_DOT = "neon-fmla"
CPU_SVE_LANE_DOT = "sve-bfdot"
CPU_BF16_DOTS = (
    CPU_NEON_RNO_DOT,
    CPU_SCALAR_RNO_DOT,
    CPU_SVE_RNO_DOT,
    CPU_NEON_LANE_DOT,
    CPU_SVE_LANE_DOT,
)
CPU_GENERIC_DOTS = (CPU_NEON_RNO_DOT, CPU_NEON_LANE_DOT)
# An SVE2/BF16 build without the SVE dot runs the NEON lane dot.
CPU_SVE_DOTS = (CPU_SCALAR_RNO_DOT, CPU_SVE_RNO_DOT, CPU_NEON_LANE_DOT, CPU_SVE_LANE_DOT)


# A host core count is the worker default: the GEMV kernels hand out row groups
# dynamically, so a big.LITTLE host is not held back by its little cores.
DEFAULT_CPU_EXECUTION_POLICY = CPU_WORKER_EXECUTION_POLICY


def default_cpu_worker_count() -> int:
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    return max(1, min(count, CPU_MAX_WORKER_COUNT))


def validate_cpu_execution_policy(
    policy: str, worker_count: int | None
) -> tuple[str, int]:
    if policy not in {CPU_EXECUTION_POLICY, CPU_WORKER_EXECUTION_POLICY}:
        raise ValueError(f"Unsupported CPU execution policy {policy!r}.")
    if policy == CPU_EXECUTION_POLICY:
        if worker_count not in (None, 0):
            raise ValueError("worker_count requires execution_policy='cpu-worker/v1'.")
        return policy, 0
    if worker_count is None:
        worker_count = 1
    if type(worker_count) is not int or not 1 <= worker_count <= CPU_MAX_WORKER_COUNT:
        raise ValueError(
            f"worker_count must be an integer between 1 and {CPU_MAX_WORKER_COUNT}."
        )
    return policy, worker_count


def validate_cpu_dot_model(model: object) -> str:
    if model not in CPU_DOT_MODELS:
        raise ValueError(
            "FLAGMEGA_CPU_DOT_MODEL must be one of "
            f"{', '.join(CPU_DOT_MODELS)}, got {model!r}."
        )
    return model


def cpu_aarch64_toolchain() -> CppToolchain:
    """A plain host C++ compiler dressed as the CPU target's device toolchain.

    Portable ARM64 is the default. SVE2/BF16 must be requested explicitly with
    ``FLAGMEGA_CPU_ARCH_FLAG`` so an Artifact's ISA contract never depends
    implicitly on the build host.
    """
    override = os.environ.get("FLAGMEGA_CPU_CXX")
    if override:
        compiler = Path(override)
    else:
        compiler = None
        for name in ("clang++", "g++", "c++"):
            found = shutil.which(name)
            if found:
                compiler = Path(found)
                break
        if compiler is None:
            compiler = Path("clang++")
    arch_flag = os.environ.get("FLAGMEGA_CPU_ARCH_FLAG", CPU_GENERIC_ARCH_FLAG)
    flags = [arch_flag, "-fopenmp", *CPU_NUMERICS_FLAGS]
    if os.environ.get("FLAGMEGA_CPU_SVE_DOT", "0") != "1":
        flags.append("-DFTT_CPU_NO_SVE_DOT")
    if os.environ.get("FLAGMEGA_CPU_INT8_ACTIVATIONS", "0") == "1":
        flags.append("-DFTT_CPU_INT8_ACTIVATIONS")
    if validate_cpu_dot_model(os.environ.get("FLAGMEGA_CPU_DOT_MODEL", CPU_HARDWARE_DOT)) \
            == CPU_REFERENCE_DOT:
        flags.append("-DFTT_CPU_DOT_RNO")
    return CppToolchain(
        name="cpu-aarch64",
        compiler=compiler,
        target_flags=tuple(flags),
        link_flags=(),
        arch_define="FTT_ARCH_CPU",
    )


def cpu_compiler_family(compiler: Path) -> str:
    """Name the compiler family whose codegen rules the Artifact's numerics."""
    version = subprocess.run(
        [str(compiler), "--version"], capture_output=True, text=True, check=False,
    )
    if version.returncode != 0:
        raise CodegenError(
            f"Cannot identify C++ compiler {compiler}: {version.stderr.strip()}"
        )
    text = version.stdout
    if "clang" in text.lower():
        return "clang"
    if "free software foundation" in text.lower() or "g++" in text.lower():
        return "gcc"
    raise CodegenError(
        f"C++ compiler {compiler} is neither clang nor gcc; its floating-point "
        "codegen is not part of the CPU numerical contract."
    )


def cpu_execution_contract(toolchain: CppToolchain, module=None) -> dict[str, object]:
    if any(flag not in toolchain.target_flags for flag in CPU_NUMERICS_FLAGS):
        raise CodegenError(
            "CPU Artifacts must be built without floating-point contraction "
            f"({', '.join(CPU_NUMERICS_FLAGS)})."
        )
    arch_flags = tuple(
        flag for flag in toolchain.target_flags
        if flag.startswith("-march=") or flag.startswith("-mcpu=")
    )
    if len(arch_flags) != 1 or arch_flags[0] not in {
        CPU_GENERIC_ARCH_FLAG,
        CPU_SVE_ARCH_FLAG,
    }:
        raise CodegenError(
            "CPU Artifacts require either portable -march=armv8-a or explicit "
            "-march=armv9.2-a+sve2+bf16; native and unclassified ISA builds are "
            "not admissible."
        )
    probe = subprocess.run(
        [str(toolchain.compiler), *toolchain.target_flags,
         "-dM", "-E", "-x", "c++", "/dev/null"],
        capture_output=True, text=True, check=False,
    )
    if probe.returncode != 0:
        raise CodegenError(
            f"Cannot identify the CPU Artifact ISA contract: {probe.stderr.strip()}"
        )
    sve_bf16 = (
        "__ARM_FEATURE_SVEBF16" in probe.stdout
        or "__ARM_FEATURE_SVE_BF16" in probe.stdout
    )
    if arch_flags[0] == CPU_SVE_ARCH_FLAG and (
        "__ARM_FEATURE_SVE2" not in probe.stdout or not sve_bf16
    ):
        raise CodegenError("The explicit CPU SVE2/BF16 build did not expose the required compiler features.")
    required_isa = [] if arch_flags[0] == CPU_GENERIC_ARCH_FLAG else ["sve2", "svebf16"]
    sve_dot = (
        arch_flags[0] == CPU_SVE_ARCH_FLAG
        and "__ARM_FEATURE_SVE" in probe.stdout
        and "-DFTT_CPU_NO_SVE_DOT" not in toolchain.target_flags
    )
    rno = "-DFTT_CPU_DOT_RNO" in toolchain.target_flags
    if sve_dot:
        bf16_dot = CPU_SVE_RNO_DOT if rno else CPU_SVE_LANE_DOT
    elif arch_flags[0] == CPU_SVE_ARCH_FLAG:
        bf16_dot = CPU_SCALAR_RNO_DOT if rno else CPU_NEON_LANE_DOT
    else:
        bf16_dot = CPU_NEON_RNO_DOT if rno else CPU_NEON_LANE_DOT
    metadata = getattr(module, "metadata", {})
    policy, worker_count = validate_cpu_execution_policy(
        metadata.get("execution_policy", CPU_EXECUTION_POLICY),
        metadata.get("worker_count"),
    )
    quantization = validate_weight_quantization_contract(
        metadata.get("weight_quantization"), policy
    )
    # Native GGUF weights may consume int8 activations (the llama.cpp numerics).
    int8_activations = "-DFTT_CPU_INT8_ACTIVATIONS" in toolchain.target_flags
    return {
        "schema": "flagmega.cpu-execution/v1",
        "execution_policy": policy,
        "worker_count": worker_count,
        **({"weight_quantization": quantization} if quantization else {}),
        **({"activation_quantization": "dynamic_int8"} if int8_activations else {}),
        "target_architecture": "aarch64",
        "required_isa": required_isa,
        "arch_flag": arch_flags[0],
        "compiler_family": cpu_compiler_family(toolchain.compiler),
        "fp_contract": "off",
        "bf16_dot": bf16_dot,
    }


_TOOLCHAINS = {
    "iluvatar-bi-v150": iluvatar_bi_v150_toolchain,
    "cpu-aarch64": cpu_aarch64_toolchain,
}


def nvidia_toolchain(target: str) -> CppToolchain:
    """NVCC's driver syntax differs from the COREX clang driver."""
    root = Path(os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda")
    compiler = root / "bin" / "nvcc"
    if not compiler.is_file() and not (os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")):
        found = shutil.which("nvcc")
        if found:
            compiler = Path(found)
    return CppToolchain(
        name=target,
        compiler=compiler,
        target_flags=("-x", "cu", f"-arch=sm_{target.removeprefix('nvidia-sm')}"),
        link_flags=(),  # NVCC supplies cudart and its installation's library path.
        arch_define="FTT_ARCH_NVIDIA",
        host_flags=("-Xcompiler", "-fPIC"),
    )


for _target in ("nvidia-sm89", "nvidia-sm90", "nvidia-sm120"):
    _TOOLCHAINS[_target] = lambda target=_target: nvidia_toolchain(target)


def resolve_toolchain(target: str) -> CppToolchain:
    try:
        factory = _TOOLCHAINS[str(target)]
    except KeyError as error:
        raise CodegenError(
            f"The C++ backend has no device toolchain for target {target!r}; "
            f"known targets: {sorted(_TOOLCHAINS)}."
        ) from error
    toolchain = factory()
    if not toolchain.compiler.is_file():
        raise CodegenError(
            f"C++ backend device compiler {toolchain.compiler} is missing. Set "
            "CUDA_HOME/CUDA_PATH for NVIDIA or COREX_HOME for Iluvatar if "
            "the toolchain is installed elsewhere."
        )
    return toolchain


def build_cpp_package(
    source: str | Path,
    output: str | Path,
    *,
    target: str,
    max_registers_per_thread: int | None = None,
    build_provenance: dict[str, object] | None = None,
) -> Path:
    """Compile one generated source into a shared library and return its path."""

    validate_cpp_max_registers(max_registers_per_thread, target=target)
    toolchain = resolve_toolchain(target)
    source_path = Path(source).resolve()
    output_path = Path(output).resolve()
    if not source_path.is_file():
        raise CodegenError(f"Generated C++ source {source_path} is missing.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = toolchain.command(
        source_path, output_path, max_registers_per_thread=max_registers_per_thread)
    if build_provenance is not None:
        version = subprocess.run(
            [str(toolchain.compiler), "--version"], capture_output=True, text=True, check=False)
        if version.returncode != 0:
            raise CodegenError(f"Cannot identify C++ compiler {toolchain.compiler}: {version.stderr.strip()}")
        build_provenance.update(
            argv=list(command), compiler={
                "path": str(toolchain.compiler), "realpath": str(toolchain.compiler.resolve()),
                "sha256": hashlib.sha256(toolchain.compiler.read_bytes()).hexdigest(),
                "version": version.stdout.strip(),
            }, started_UTC=datetime.now(timezone.utc).isoformat())
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    if build_provenance is not None:
        build_provenance.update(
            actual_exit_code=result.returncode,
            stdout=result.stdout, stderr=result.stderr,
            completed_UTC=datetime.now(timezone.utc).isoformat())
    if result.returncode != 0:
        raise CodegenError(
            f"Building the generated C++ package failed ({toolchain.name}, exit "
            f"{result.returncode}).\nCommand: {' '.join(command)}\n"
            f"{result.stderr.strip()}"
        )
    if not output_path.is_file():
        raise CodegenError(
            f"The C++ package build reported success but produced no "
            f"{output_path}."
        )
    return output_path


def toolchain_available(target: str) -> bool:
    factory = _TOOLCHAINS.get(str(target))
    if factory is None:
        return False
    compiler = factory().compiler
    return compiler.is_file()


__all__ = [
    "CppToolchain",
    "CPU_BF16_DOTS",
    "CPU_COMPILER_FAMILIES",
    "CPU_DOT_MODELS",
    "CPU_EXECUTION_POLICY",
    "CPU_GENERIC_ARCH_FLAG",
    "CPU_GENERIC_DOTS",
    "CPU_HARDWARE_DOT",
    "CPU_NEON_LANE_DOT",
    "CPU_NEON_RNO_DOT",
    "CPU_NUMERICS_FLAGS",
    "CPU_REFERENCE_DOT",
    "CPU_SCALAR_RNO_DOT",
    "CPU_SVE_ARCH_FLAG",
    "CPU_SVE_DOTS",
    "CPU_SVE_LANE_DOT",
    "CPU_SVE_RNO_DOT",
    "DEFAULT_CPU_EXECUTION_POLICY",
    "FTT_INCLUDE_DIR",
    "build_cpp_package",
    "cpu_compiler_family",
    "cpu_execution_contract",
    "default_cpu_worker_count",
    "resolve_toolchain",
    "toolchain_available",
    "validate_cpu_execution_policy",
    "validate_cpp_max_registers",
    "validate_weight_quantization_contract",
]
