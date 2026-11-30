# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega target registry."""

from flagmega.targets.base import (
    TARGET_BACKENDS,
    Target,
    get_target,
    register_target,
    register_target_variant,
    target_backend_of,
    target_names,
)
from flagmega.targets.cpu_aarch64 import (
    CpuAarch64Capability,
    CpuAarch64Machine,
    CpuAarch64Target,
)
from flagmega.targets.nvidia_sm90 import NvidiaSm90Target, NvidiaSm90TargetNtt, Sm90Capability
from flagmega.targets.nvidia_sm120 import NvidiaSm120Target, NvidiaSm120TargetFtt, NvidiaSm120Machine, Sm120Capability
from flagmega.targets.ntt import NttTarget
from flagmega.targets.ntt_options import NttTargetOptions, PyNttTargetOptions
from flagmega.targets.pyntt import PyNttTarget
from flagmega.targets.ftt import FttTarget
from flagmega.targets.ftt_options import FttTargetOptions, PyFttTargetOptions
from flagmega.targets.pyftt import PyFttTarget
from flagmega.targets.machine import FttTargetMachine, NttTargetMachine
from flagmega.targets.nvidia.machine import NvidiaSm90Machine
from flagmega.targets.iluvatar_bi_v150 import (
    IluvatarBiV150Capability,
    IluvatarBiV150Machine,
    IluvatarBiV150Target,
    IluvatarBiV150TargetNtt,
)
from flagmega.targets.nvidia_sm89 import NvidiaSm89Target
from flagmega.targets.amd_gfx1100 import AmdGfx1100Target, AmdGfx1100TargetNtt
from flagmega.targets.amd_gfx1201 import AmdGfx1201Target, AmdGfx1201TargetNtt

register_target(NvidiaSm90Target())
register_target(NvidiaSm120Target())
register_target(IluvatarBiV150Target())
register_target(NvidiaSm89Target())
register_target(AmdGfx1100Target())
register_target(AmdGfx1201Target())
register_target(CpuAarch64Target())

# The other graph backend of each target, selected explicitly with
# CompileOptions.target_backend / --target-backend. The defaults above stay
# unchanged: FTT on AMD, Iluvatar and SM90, NTT on SM120.
register_target_variant("nvidia-sm90", "ntt", NvidiaSm90TargetNtt)
register_target_variant("nvidia-sm120", "ftt", NvidiaSm120TargetFtt)
register_target_variant("iluvatar-bi-v150", "ntt", IluvatarBiV150TargetNtt)
register_target_variant("amd-gfx1100", "ntt", AmdGfx1100TargetNtt)
register_target_variant("amd-gfx1201", "ntt", AmdGfx1201TargetNtt)

__all__ = [
    "AmdGfx1100Target",
    "AmdGfx1201Target",
    "CpuAarch64Capability",
    "CpuAarch64Machine",
    "CpuAarch64Target",
    "IluvatarBiV150Capability",
    "IluvatarBiV150Machine",
    "IluvatarBiV150Target",
    "FttTargetOptions",
    "PyFttTargetOptions",
    "FttTargetMachine",
    "FttTarget",
    "NttTarget",
    "NttTargetMachine",
    "NttTargetOptions",
    "PyNttTargetOptions",
    "PyNttTarget",
    "NvidiaSm120TargetFtt",
    "PyFttTarget",
    "NvidiaSm90Target",
    "NvidiaSm90Machine",
    "NvidiaSm120Target",
    "NvidiaSm120Machine",
    "Sm120Capability",
    "Sm90Capability",
    "TARGET_BACKENDS",
    "Target",
    "get_target",
    "register_target",
    "register_target_variant",
    "target_backend_of",
    "target_names",
]
