/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../compiler_defs.h"

// CPU (aarch64 host) machine constants and element types.
//
// Mirrors NTT's `arch/<name>/arch_types.h` role: this is the only place that
// states machine shape, so kernels and the generic layers stay arch-neutral.
//
// The CPU execution model emulates one CUDA-style grid launch with a single
// OpenMP team: the host shim runs `omp parallel` with
// grid_blocks * block_threads threads, `thread_id()` is the thread's position
// inside its emulated block and `block_id()` its block, both derived from the
// OpenMP thread number.  The machine geometry mirrors the Iluvatar target the
// FTT templates were tuned against (64-lane warps), because the packed-layout
// kernels derive their tile structure from `warp_size`; changing it here
// would invalidate those derivations rather than merely slow them down.

namespace ftt {
namespace arch {

struct cpu_aarch64 {
    static constexpr const char *name = "cpu-aarch64";

    // Same lane geometry the packed templates assume (see the note above).
    static constexpr int warp_size = 64;

    // Every emulated block is resident for the whole launch; the grid is
    // bounded by the shim against CPU_MAX_TEAM_THREADS.
    static constexpr int sm_count = 1;
    static constexpr int shared_memory_bytes = 128 * 1024;
    static constexpr bool has_flat_sme_count_wait = false;
    // A host process is cache-coherent across the whole emulated device.
    static constexpr bool has_inter_sm_l1_coherence = true;
    static constexpr bool has_hardware_mbarrier = false;
    static constexpr bool has_hardware_named_barrier = false;
};

using current = cpu_aarch64;

// The widest OpenMP team the emulated grid needs: grid blocks times the
// block's thread count.  The largest launch the current placement family
// produces is 16 blocks of 1024 threads, so 16384 covers it while keeping the
// fixed-size rendezvous and scratch tables below (2 x 16384 floats, 256 warp
// and block slots) small.  The shim rejects a launch wider than this so those
// tables cannot be overrun.
constexpr int CPU_MAX_TEAM_THREADS = 16384;

// Most emulated blocks a team can carry (block_threads is a whole number of
// 64-lane warps, so 16384 threads span at most 256 blocks).
constexpr int CPU_MAX_EMULATED_BLOCKS =
    CPU_MAX_TEAM_THREADS / cpu_aarch64::warp_size;

} // namespace arch

// `load_run` in the generic primitive layer reinterprets packed bf16 runs as
// 16-byte `float4` transactions; CUDA provides the type, a plain host
// toolchain does not.
struct alignas(16) float4 {
    float x, y, z, w;
};

// Host-side bf16 storage: same struct form the other arches use for their
// host pass.  All arithmetic goes through `to_float`/`to_bfloat16`, which
// widen/round the bits directly.
struct bfloat16_t {
    unsigned short bits;
};

using float32_t = float;
using int32_t_ = int;

} // namespace ftt
