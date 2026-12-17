# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU block_local_data is host heap workspace, not the inherited 64MB GPU pool.

The cpu-aarch64 machine mirrors the SM90 memory contract, but its block_local_data
pool is heap-allocated host workspace. Qwen4 broadcasts its per-stream hc_norm gamma
and scalar scales at runtime into workspace (so decode and prefill share one rdata
image); at prefill-512 that live workspace exceeds the inherited 64MB SM90 cap. The
CPU pool must therefore offer more headroom than the GPU contract it mirrors.
"""
from flagmega.targets.cpu_aarch64 import CpuAarch64Machine

_SM90_BLOCK_LOCAL_CAP = 64 * 1024 * 1024


def test_cpu_block_local_workspace_exceeds_inherited_gpu_cap():
    options = CpuAarch64Machine().bufferization_options()
    space = options.memory_space_map["block_local_data"]
    assert space.maximum_bytes > _SM90_BLOCK_LOCAL_CAP
    assert options.block_local == "block_local_data"