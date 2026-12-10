/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "arch_types.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <time.h>
#include <type_traits>

#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

// CPU (aarch64 host) lane/warp/CTA/grid primitives.
//
// Same role as `arch/<name>/primitive_ops.h`: wrap the platform builtins so
// generic code never names them directly.  The execution model here emulates
// one CUDA-style grid launch with a single OpenMP team: the generated host
// shim runs `omp parallel num_threads(grid_blocks * block_threads)`, and
// `set_cpu_thread` derives each emulated thread's (block, thread) identity
// from its OpenMP thread number.
//
// The primitives split by the scope the GPU original guarantees:
//
//   * CTA scope (`cta_sync`) is a per-block ticket barrier.  CUDA's
//     `__syncthreads` already requires every thread of the block to arrive,
//     so the emulation relies on exactly that contract; the OpenMP team
//     spans the whole grid, so a team-wide `omp barrier` would be the wrong
//     rendezvous whenever the grid has more than one block.
//
//   * Grid scope (`grid_barrier`) mirrors the Iluvatar software counter
//     protocol on the module's `_ftt_grid_barrier_counters` array: only
//     block thread 0 touches the counter, so axis-group subsets that do not
//     span the whole grid still rendezvous correctly.  The shim keeps every
//     emulated block resident for the whole launch, which is the residency
//     assumption the protocol needs.
//
//   * Warp scope (`shuffle`, `lane_group_reduce_sum`, `warp_reduce_*`) is a
//     software exchange plus a round-double-buffered scratch array, indexed
//     by the thread's linear position in the team.  `lane_group_reduce_sum`
//     is scoped to exactly the `Width` lanes of the masked group -- the
//     hardware original is a masked shuffle that does not require lanes
//     outside the group to reach the site, and the gemv templates rely on
//     that (a `for (item = thread; item < K; item += threads)` loop whose
//     trip count is not a multiple of the block only enters some lanes).
//     Full-warp forms (`shuffle`, `warp_reduce_*`, `warp_sync`) rendezvous
//     all 64 lanes of the warp, matching their full-mask hardware contract.
//     In both cases the scratch parity flips per exchange so a fast lane's
//     next write cannot corrupt a slow lane's in-flight read.

namespace ftt {
namespace arch {

// The emulated launch context: the thread's linear position in the OpenMP
// team plus the block geometry the shim launched with.  Block-local
// identities are derived once here, inside the parallel region.
inline thread_local int cpu_linear = 0;
inline thread_local int cpu_block_id = 0;
inline thread_local int cpu_thread_id = 0;
inline thread_local int cpu_block_threads = 0;

namespace cpu_detail {
inline void reset_thread_diagnostics();
}

inline void set_cpu_thread(int block_threads) {
#if defined(_OPENMP)
    cpu_linear = omp_get_thread_num();
#else
    cpu_linear = 0;
#endif
    cpu_block_threads = block_threads;
    cpu_block_id = block_threads > 0 ? cpu_linear / block_threads : 0;
    cpu_thread_id = block_threads > 0 ? cpu_linear % block_threads : cpu_linear;
    cpu_detail::reset_thread_diagnostics();
}

// Launch tracing helpers: `FTT_CPU_TRACE=1` prints one line per launch from
// the host shim so slow or stuck kernels are visible without a debugger.
inline bool cpu_trace_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("FTT_CPU_TRACE");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

// Stuck-barrier watchdog.  A wait longer than this reports one diagnostic
// line per rendezvous (from the designated reporter thread), which identifies
// a barrier that can never complete instead of leaving 16k parked threads and
// no clue.
#ifndef FTT_CPU_BARRIER_STUCK_SECONDS
#define FTT_CPU_BARRIER_STUCK_SECONDS 10.0
#endif
constexpr double CPU_BARRIER_STUCK_SECONDS = FTT_CPU_BARRIER_STUCK_SECONDS;

inline std::chrono::steady_clock::time_point cpu_trace_clock() {
    return std::chrono::steady_clock::now();
}

inline double cpu_trace_seconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
        .count();
}

FTT_DEVICE_INLINE int thread_id() {
#if defined(_OPENMP)
    if (cpu_block_threads > 0) {
        return cpu_thread_id;
    }
    return omp_get_thread_num();
#else
    return 0;
#endif
}

FTT_DEVICE_INLINE int lane_id() {
    return thread_id() % cpu_aarch64::warp_size;
}

FTT_DEVICE_INLINE int warp_id() {
    return thread_id() / cpu_aarch64::warp_size;
}

FTT_DEVICE_INLINE int block_id() { return cpu_block_id; }

// GPU shared memory is per-CTA. The function-local `__shared__` arrays in the
// generated kernels are inter-thread within one block (lane 0 of each warp
// writes a slot, the block's thread 0 reads the slots after a barrier), so the
// CPU emulation gives each block its own storage. The (T, N) instantiation is
// the identity the barrier-separated schedule already relies on for the SME
// arena: two sites with the same signature reuse a slot only across the
// barriers their schedule emits between them.
template <class T, int N>
struct cpu_shared_pool {
    static inline T storage[CPU_MAX_EMULATED_BLOCKS][N] = {};
};

template <class T, int N>
FTT_DEVICE_INLINE T *cpu_shared() {
    return cpu_shared_pool<T, N>::storage[cpu_block_id];
}

namespace cpu_detail {

inline std::mutex launch_mutex;
inline std::atomic<int> launch_status{0};

inline void abort_launch(int status) {
    int expected = 0;
    launch_status.compare_exchange_strong(expected, status, std::memory_order_acq_rel);
}

inline bool launch_failed() {
    return launch_status.load(std::memory_order_acquire) != 0;
}

inline bool validate_launch_team(int requested, int actual, int linear) {
    if (requested <= 0 || actual != requested || linear < 0 || linear >= requested) {
        abort_launch(-2);
        return false;
    }
    return true;
}

// Monotonic-ticket rendezvous state: `arrivals` only ever increments, a
// barrier round is `arrivals / participants`, and the ticket that completes a
// round is `ticket % participants == participants - 1`.  Resetting the
// counter after a flip (the classic sense-reversing form) opens a window
// where woken fast threads already fetch_add into the next round before the
// reset lands and their arrivals are wiped: the next round then never sees
// its last ticket and the whole warp/CTA deadlocks with arrivals stuck at
// exactly the fast-group size.  The monotonic counter closes that window;
// the round number also replaces the phase word as the scratch parity.
struct exchange_state {
    std::atomic<unsigned> arrivals{0};
    // Published waiter count for `cta_sync`'s gated wake (see `gate_wakes`).
    std::atomic<unsigned> waiters{0};
};

// Lane-group rendezvous counters, one array per group width.  A GPU warp
// primitive with a lane-group mask exchanges only within the `Width` lanes of
// the group -- the rest of the warp is free to be elsewhere (the gemv
// templates stride work so only some lanes enter a reduce at all).  So the
// emulation must rendezvous exactly the group, not the whole warp: pooling
// all widths into one warp-wide barrier deadlocks whenever a template guards
// a reduce by a loop trip count that not every lane takes.  The width keys
// the pool so two group widths cannot share a counter; within one width the
// group id is the team-linear position divided by the width, and the group's
// own members are exactly the lanes that index that counter.
template <int Width>
struct group_exchange_pool {
    static inline std::atomic<unsigned> arrivals[CPU_MAX_TEAM_THREADS / Width] = {};
    // Published waiter count per group for the gated wake (see `gate_wakes`).
    static inline std::atomic<unsigned> waiters[CPU_MAX_TEAM_THREADS / Width] = {};
};

// Exchange scratch, pooled per group width.  A width's double-buffer parity
// comes from its own arrivals counter, so widths sharing one scratch array
// drift into opposite parities and one primitive's arrival-slot write can
// land in a buffer another width's reader is still consuming.  Separate
// storage per width makes each primitive's round/parity pairing closed.
template <int Width>
struct group_scratch_pool {
    // Eight slots per lane so a vector exchange (see `group_arrive_v`) can
    // carry up to that many values in one round; the scalar form uses slot
    // `linear`, the vector form `linear * V + i`.
    static inline float slots[2][CPU_MAX_TEAM_THREADS * 8];
};

inline std::atomic<unsigned> grid_completions[CPU_MAX_TEAM_THREADS] = {};

template <int Width>
inline void reset_group_exchanges() {
    for (int index = 0; index < CPU_MAX_TEAM_THREADS / Width; ++index) {
        group_exchange_pool<Width>::arrivals[index].store(0, std::memory_order_relaxed);
        group_exchange_pool<Width>::waiters[index].store(0, std::memory_order_relaxed);
    }
}

// One barrier per emulated block for `cta_sync`; indexed by the block id.
// Exchange scratch is pooled per lane-group width (see `group_scratch_pool`).
inline exchange_state block_state[CPU_MAX_EMULATED_BLOCKS];

// Parked SME staging copies, one queue per emulated warp.  A copy is issued
// by a single lane while the other lanes are still consuming the slots it
// targets, so issuing it as an immediate memcpy races with those reads; the
// queue defers the actual copy into `sme_wait_pending`, which brackets it
// with two warp rendezvous: the first proves every lane's prior reads are
// done, the second that the copy has landed before any lane reads the slots.
struct sme_pending_copy {
    void *destination;
    const unsigned char *source;
};
inline sme_pending_copy sme_pending[CPU_MAX_TEAM_THREADS / 64][8];
inline int sme_pending_count[CPU_MAX_TEAM_THREADS / 64] = {};

inline void park_sme_copy(void *destination, const unsigned char *source) {
    const int warp = cpu_linear / 64;
    if (sme_pending_count[warp] < 8) {
        // The template issuers are serialized with themselves (one issuer per
        // warp per batch), so the plain store is ordered by the issuer's own
        // rendezvous arrival, not by a concurrent writer.
        sme_pending[warp][sme_pending_count[warp]++] =
            sme_pending_copy{destination, source};
    }
}

inline void run_parked_sme_copies() {
    const int warp = cpu_linear / 64;
    if (cpu_linear % 64 == 0) {
        for (int index = 0; index < sme_pending_count[warp]; ++index) {
            __builtin_memcpy(sme_pending[warp][index].destination,
                             sme_pending[warp][index].source, 1024);
        }
        // The reset is ordered against the next park by the second rendezvous
        // of the wait that called here: the issuer only parks again after it
        // returns from that rendezvous.
        sme_pending_count[warp] = 0;
    }
}

// Backoff state for the spin waits below.  A team may hold thousands more
// threads than the host has cores; a bare sched_yield there is a convoy -- the
// runnable spinners reschedule each other and starve the last arrival the
// barrier is waiting for.  So the wait yields a few times and then sleeps in
// growing microsecond steps.  `spin_reset` is called when a wait completes so
// the next rendezvous starts with cheap spins again.
inline thread_local unsigned cpu_spin_rounds = 0;

inline void spin_reset() { cpu_spin_rounds = 0; }

// Forensics for divergent-barrier diagnosis: every warp/CTA primitive entry
// bumps `cpu_prim_seq`, so a thread blocked in a rendezvous can report how
// many primitives it executed.  Two groups of threads blocked with different
// sequences is the signature of a branch that splits the block's warp
// participation, which the GPU originals require to stay uniform.
inline thread_local unsigned cpu_prim_seq = 0;
inline thread_local bool cpu_stuck_reported = false;

inline void reset_thread_diagnostics() {
    cpu_prim_seq = 0;
    cpu_stuck_reported = false;
}

inline void spin_relax() {
    ++cpu_spin_rounds;
    if (cpu_spin_rounds < 8) {
#if defined(__aarch64__)
        __asm__ volatile("yield");
#else
        std::this_thread::yield();
#endif
        return;
    }
    const unsigned level = cpu_spin_rounds - 8;
    const unsigned microseconds = level < 10u ? (1u << level) : 1024u;
    std::this_thread::sleep_for(std::chrono::microseconds(microseconds));
}

inline std::chrono::steady_clock::time_point clock_now() {
    return std::chrono::steady_clock::now();
}

// Barrier-mix statistics, gated by FTT_BARRIER_STATS=1: counts and total
// wait time per rendezvous class, so a slow launch shows which primitive
// (group exchange, CTA sync, grid sync) the time disappears into.  The
// counters are relaxed atomics touched only while waiting, so the disabled
// path costs one cached load per wait.
// Tag 0 = group (warp / lane-group), 1 = cta_sync, 2 = grid_barrier.
inline std::atomic<unsigned long long> barrier_stat_counts[3]{};
inline std::atomic<unsigned long long> barrier_stat_parks[3]{};
inline std::atomic<unsigned long long> barrier_stat_wakes[3]{};
inline std::atomic<unsigned long long> barrier_stat_ns[3]{};
inline std::atomic<unsigned long long> barrier_stat_park_woken[3]{};
inline std::atomic<unsigned long long> barrier_stat_park_timeout[3]{};
inline std::atomic<unsigned long long> barrier_stat_park_eagain[3]{};
// Group-rendezvous attribution by lane-group width: index is log2(Width).
// Rounds counts completions (one per round); waits counts wait episodes.
inline std::atomic<unsigned long long> barrier_stat_w_rounds[8]{};
inline std::atomic<unsigned long long> barrier_stat_w_waits[8]{};
inline std::atomic<unsigned long long> barrier_stat_w_ns[8]{};

inline bool barrier_stats_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("FTT_BARRIER_STATS");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

inline void barrier_stat_wait(int tag, std::chrono::steady_clock::time_point start) {
    if (!barrier_stats_enabled()) {
        return;
    }
    const unsigned long long ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count();
    barrier_stat_ns[tag].fetch_add(ns, std::memory_order_relaxed);
    barrier_stat_counts[tag].fetch_add(1, std::memory_order_relaxed);
}

inline void barrier_stat_park(int tag) {
    if (barrier_stats_enabled()) {
        barrier_stat_parks[tag].fetch_add(1, std::memory_order_relaxed);
    }
}

inline void barrier_stat_wake(int tag) {
    if (barrier_stats_enabled()) {
        barrier_stat_wakes[tag].fetch_add(1, std::memory_order_relaxed);
    }
}

inline void barrier_stats_report() {
    if (!barrier_stats_enabled()) {
        return;
    }
    const char *names[3] = {"group", "cta", "grid"};
    for (int tag = 0; tag < 3; ++tag) {
        const unsigned long long waits = barrier_stat_counts[tag].load();
        const unsigned long long parks = barrier_stat_parks[tag].load();
        const unsigned long long wakes = barrier_stat_wakes[tag].load();
        const unsigned long long woken =
            barrier_stat_park_woken[tag].load();
        const unsigned long long timedout =
            barrier_stat_park_timeout[tag].load();
        const unsigned long long eagain =
            barrier_stat_park_eagain[tag].load();
        const unsigned long long ns = barrier_stat_ns[tag].load();
        std::fprintf(stderr,
                     "[ftt-stats] %s: waits=%llu parks=%llu (woken=%llu "
                     "timeout=%llu eagain=%llu) wakes=%llu wait_ns=%llu "
                     "(%.3fs, %.1fus/wait avg)\n",
                     names[tag], waits, parks, woken, timedout, eagain, wakes,
                     ns, ns / 1e9,
                     waits ? double(ns) / double(waits) / 1e3 : 0.0);
    }
    for (int w = 0; w < 8; ++w) {
        const unsigned long long wrounds = barrier_stat_w_rounds[w].load();
        const unsigned long long wwaits = barrier_stat_w_waits[w].load();
        if (wrounds != 0 || wwaits != 0) {
            const unsigned long long wns = barrier_stat_w_ns[w].load();
            std::fprintf(stderr,
                         "[ftt-stats] group width=%d: rounds=%llu "
                         "waits=%llu wait_ns=%llu (%.3fs, %.1fus/wait avg)\n",
                         1 << w, wrounds, wwaits, wns, wns / 1e9,
                         wwaits ? double(wns) / double(wwaits) / 1e3 : 0.0);
        }
    }
}

// Totals print once at process exit (the runtime keeps the generated .so
// loaded for the interpreter's lifetime), covering every launch.
struct BarrierStatsReporter {
    ~BarrierStatsReporter() { barrier_stats_report(); }
};
inline BarrierStatsReporter barrier_stats_reporter{};

inline double clock_seconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
        .count();
}

// Park-path tuning.  Rounds of a lane-group or CTA rendezvous usually
// complete within microseconds of the last arrival; under heavy thread
// oversubscription a futex park costs a full sleep/wake reschedule while the
// machine still has idle cores, so a short bounded userspace spin before the
// first park of a wait removes most of those syscalls.  One spin phase per
// wait episode: if the round did not finish within the budget, the straggler
// is scheduler-latency-bound and further spinning would burn cores.
inline int park_spin_us() {
    static const int budget = [] {
        const char *value = std::getenv("FTT_CPU_PARK_SPIN_US");
        return (value != nullptr && value[0] != '\0')
            ? std::atoi(value)
            : 0;
    }();
    return budget;
}

// The round-completing thread wakes the counter word unconditionally by
// default; with a published waiter count it can skip the syscall when every
// waiter is still running (arrived, checked, not yet parked).  The pairing
// is Dekker-style: the waiter publishes itself before its first predicate
// check and the completer checks after its ticket flip, so one side always
// observes the other and no completion can strand a parked waiter.
inline bool gate_wakes() {
    static const bool enabled = [] {
        const char *value = std::getenv("FTT_CPU_GATE_WAKE");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

inline void cpu_pause() {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}


#if defined(__linux__)
// Park the calling thread on `word` until its value leaves `expected` (or the
// 100ms timeout returns; the callers recheck their predicate in a loop, so a
// timeout is only a lost-wakeup safety net, not a correctness dependency).
inline void futex_wait_timed(void *word, unsigned expected) {
    timespec timeout{0, 100 * 1000 * 1000};
    syscall(SYS_futex, static_cast<int *>(word), 0 /*FUTEX_WAIT*/,
            static_cast<int>(expected), &timeout, nullptr, 0);
}

inline void futex_wake_all(void *word) {
    syscall(SYS_futex, static_cast<int *>(word), 1 /*FUTEX_WAKE*/, 0x7fffffff);
}
#endif

inline void park_word(void *word, unsigned expected, int tag = 0) {
    barrier_stat_park(tag);
#if defined(__linux__)
    // Timeout is only a lost-wakeup safety net (callers recheck their
    // predicate), so it is tunable: a shorter one bounds the damage of a
    // missed wake at the cost of periodic recheck syscalls.
    static const long long timeout_ms = [] {
        const char *value = std::getenv("FTT_CPU_FUTEX_TIMEOUT_MS");
        return (value != nullptr && value[0] != '\0')
            ? std::atoll(value)
            : 100;
    }();
    timespec timeout{0, timeout_ms * 1000 * 1000};
    const long rc =
        syscall(SYS_futex, static_cast<int *>(word), 0 /*FUTEX_WAIT*/,
                static_cast<int>(expected), &timeout, nullptr, 0);
    if (barrier_stats_enabled()) {
        if (rc == 0) {
            barrier_stat_park_woken[tag].fetch_add(1, std::memory_order_relaxed);
        } else if (rc == -110 /*ETIMEDOUT*/) {
            barrier_stat_park_timeout[tag].fetch_add(1, std::memory_order_relaxed);
        } else if (rc == -11 /*EAGAIN*/) {
            barrier_stat_park_eagain[tag].fetch_add(1, std::memory_order_relaxed);
        }
    }
#else
    spin_relax();
#endif
}

inline void wake_word(void *word, int tag = 0) {
    barrier_stat_wake(tag);
#if defined(__linux__)
    futex_wake_all(word);
#else
#endif
}

// Deferred index stores.  Some generated kernels advance cross-CTA metadata
// (sequence lengths, slot mappings) at the tail of a kernel that every CTA
// reads at entry, with no barrier between: on the device that is safe only
// under fair CTA scheduling (the single writer needs a whole kernel's work to
// outrun the readers' first instructions).  Host OpenMP has no such fairness,
// so the CPU path parks those stores here instead of executing them, and the
// grid barrier publishes the parked batch at its completion point: every CTA's
// entry read happens before it reaches the barrier, and every later consumer
// runs behind it.  The stores keep device order (oldest batch first) because
// one owner writes each field.
struct deferred_index_store {
    std::atomic<void *> target{nullptr};
    std::atomic<int> kind{0}; // 0 empty, 1 int, 2 long long
    long long value;
};

inline deferred_index_store deferred_stores[64];
inline std::atomic<int> deferred_count{0};

template <class T>
inline void push_deferred_index_store(T *target, long long value) {
    int slot = deferred_count.fetch_add(1, std::memory_order_acq_rel);
    if (slot >= 64) {
        abort_launch(-5);
        return;
    }
    deferred_stores[slot].value = value;
    deferred_stores[slot].kind.store(
        std::is_same<T, int>::value ? 1 : 2, std::memory_order_release);
    deferred_stores[slot].target.store(target, std::memory_order_release);
}

inline void flush_deferred_stores() {
    const int count = deferred_count.load(std::memory_order_acquire);
    for (int slot = 0; slot < count && slot < 64; ++slot) {
        void *target = deferred_stores[slot].target.load(
            std::memory_order_acquire);
        if (target == nullptr) {
            continue;
        }
        const int kind = deferred_stores[slot].kind.load(
            std::memory_order_acquire);
        if (kind == 1) {
            *static_cast<int *>(target) =
                static_cast<int>(deferred_stores[slot].value);
        } else if (kind == 2) {
            *static_cast<long long *>(target) = deferred_stores[slot].value;
        }
        deferred_stores[slot].target.store(nullptr, std::memory_order_release);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    deferred_count.store(0, std::memory_order_release);
}

// Optional workspace snapshots at grid-barrier completion points, for
// numerically localizing which stage of a launch first diverges.  Enabled by
// FTT_SNAPSHOT_DIR: the shim publishes the workspace window once, and every
// barrier completion writes one numbered binary snapshot of it.
inline unsigned char *snapshot_base = nullptr;
inline unsigned char *snapshot_limit = nullptr;
inline unsigned char *snapshot_base2 = nullptr;
inline unsigned char *snapshot_limit2 = nullptr;
// One sequence per barrier width: full-grid and subgroup completions share a
// single counter otherwise, and the interleaving of a subgroup completion
// between two full-grid ones drifts between runs, misaligning run-to-run
// comparisons by file number.
inline std::atomic<int> snapshot_seqs[33]{};

inline bool snapshot_enabled() {
    static const bool enabled = [] {
        const char *dir = std::getenv("FTT_SNAPSHOT_DIR");
        return dir != nullptr && dir[0] != '\0';
    }();
    return enabled;
}

inline void snapshot_write(int seq, const char *suffix, int group,
                           const unsigned char *base,
                           const unsigned char *limit) {
    if (base == nullptr || limit == nullptr) {
        return;
    }
    char path[512];
    const char *dir = std::getenv("FTT_SNAPSHOT_DIR");
    std::snprintf(path, sizeof(path), "%s/snap_%03d%s_g%d.bin", dir, seq,
                  suffix, group);
    std::FILE *file = std::fopen(path, "wb");
    if (file == nullptr) {
        return;
    }
    std::fwrite(base, 1, static_cast<size_t>(limit - base), file);
    std::fclose(file);
}

inline void snapshot_workspace(int group) {
    if (!snapshot_enabled()) {
        return;
    }
    // Read the sequence number once: two loads straddle other completers'
    // increments and would interleave the _bl twin with the wrong round.
    const int seq =
        (group > 0 && group < 33)
            ? snapshot_seqs[group].fetch_add(1)
            : 0;
    const size_t workspace_bytes =
        snapshot_base && snapshot_limit
            ? static_cast<size_t>(snapshot_limit - snapshot_base)
            : 0;
    const size_t block_local_bytes =
        snapshot_base2 && snapshot_limit2
            ? static_cast<size_t>(snapshot_limit2 - snapshot_base2)
            : 0;
    std::fprintf(stderr,
                 "[fmS] snap_%03d g%d blk=%d workspace=%p/%zu block_local=%p/%zu\n",
                 seq, group, cpu_block_id, (void *)snapshot_base, workspace_bytes,
                 (void *)snapshot_base2, block_local_bytes);
    snapshot_write(seq, "", group, snapshot_base, snapshot_limit);
    snapshot_write(seq, "_bl", group, snapshot_base2, snapshot_limit2);
}

#if defined(_OPENMP)
// Rendezvous of the worker team's event list. libomp's barrier costs about
// 1.5 us on eight A720 cores, this sense-reversing flag about 0.9. Every
// generated loop is `nowait`, so it never interleaves with a libomp barrier.
inline std::atomic<int> team_arrivals{0};
inline std::atomic<unsigned> team_generation{0};

inline void team_barrier() {
    const int threads = omp_get_num_threads();
    const unsigned generation = team_generation.load(std::memory_order_acquire);
    if (team_arrivals.fetch_add(1, std::memory_order_acq_rel) + 1 == threads) {
        team_arrivals.store(0, std::memory_order_relaxed);
        team_generation.store(generation + 1, std::memory_order_release);
    } else {
        // A thread that aborted inside an event never arrives; the launch
        // status releases its peers, and `prepare_launch` resets the count.
        while (team_generation.load(std::memory_order_acquire) == generation
               && !launch_failed()) {
            cpu_pause();
        }
    }
}
#endif

inline void prepare_launch() {
    launch_status.store(0, std::memory_order_release);
#if defined(_OPENMP)
    team_arrivals.store(0, std::memory_order_relaxed);
#endif
    reset_group_exchanges<1>();
    reset_group_exchanges<2>();
    reset_group_exchanges<4>();
    reset_group_exchanges<8>();
    reset_group_exchanges<16>();
    reset_group_exchanges<32>();
    reset_group_exchanges<64>();
    for (exchange_state &state : block_state) {
        state.arrivals.store(0, std::memory_order_relaxed);
        state.waiters.store(0, std::memory_order_relaxed);
    }
    for (std::atomic<unsigned> &completion : grid_completions) {
        completion.store(0, std::memory_order_relaxed);
    }
    for (int &count : sme_pending_count) {
        count = 0;
    }
    deferred_count.store(0, std::memory_order_relaxed);
    for (deferred_index_store &store : deferred_stores) {
        store.target.store(nullptr, std::memory_order_relaxed);
        store.kind.store(0, std::memory_order_relaxed);
        store.value = 0;
    }
    for (std::atomic<int> &sequence : snapshot_seqs) {
        sequence.store(0, std::memory_order_relaxed);
    }
}

// Ticket + wake-or-wait half of a lane-group rendezvous, shared by the
// scalar and vector exchange forms.  The caller has written its scratch
// slots and fenced them before calling.
template <int Width>
inline void group_exchange_rendezvous() {
    if (launch_failed()) {
        return;
    }
    const int linear = cpu_linear;
    std::atomic<unsigned> &arrivals =
        group_exchange_pool<Width>::arrivals[linear / Width];
    const bool gating = gate_wakes();
    const unsigned ticket = arrivals.fetch_add(
        1, gating ? std::memory_order_seq_cst : std::memory_order_acq_rel);
    if (ticket % static_cast<unsigned>(Width)
        == static_cast<unsigned>(Width) - 1u) {
        // Only the round-completing ticket wakes; the waiters park on the
        // counter word itself, so one wake releases the whole group.  With
        // gating on, the wake is skipped when no waiter has published
        // itself yet.
        if (!gating
            || group_exchange_pool<Width>::waiters[linear / Width].load(
                   std::memory_order_seq_cst)
                != 0u) {
            wake_word(&arrivals);
        }
        if (barrier_stats_enabled()) {
            barrier_stat_w_rounds[__builtin_ctz(
                static_cast<unsigned>(Width))]
                .fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        if (barrier_stats_enabled()) {
            barrier_stat_w_waits[__builtin_ctz(
                static_cast<unsigned>(Width))]
                .fetch_add(1, std::memory_order_relaxed);
        }
        const unsigned round =
            ticket / static_cast<unsigned>(Width);
        const unsigned target = (round + 1u) * static_cast<unsigned>(Width);
        std::atomic<unsigned> &waiters =
            group_exchange_pool<Width>::waiters[linear / Width];
        const std::memory_order check =
            gating ? std::memory_order_seq_cst : std::memory_order_acquire;
        auto ftt_wait_start = clock_now();
        // Publish before the first predicate check: paired with the
        // completer's post-flip check this guarantees one side sees the
        // other, so a parked waiter is never left for the futex timeout.
        if (gating) {
            waiters.fetch_add(1, std::memory_order_seq_cst);
        }
        bool spun = false;
        while (arrivals.load(check) < target && !launch_failed()) {
            if (!spun) {
                spun = true;
                if (park_spin_us() > 0) {
                    const auto deadline =
                        ftt_wait_start
                        + std::chrono::microseconds(park_spin_us());
                    while (arrivals.load(std::memory_order_acquire) < target) {
                        if (clock_now() >= deadline) {
                            break;
                        }
                        cpu_pause();
                    }
                    continue;
                }
            }
            park_word(&arrivals, arrivals.load(check), 0);
            if (clock_seconds(ftt_wait_start) > CPU_BARRIER_STUCK_SECONDS) {
                if (!cpu_stuck_reported) {
                    cpu_stuck_reported = true;
                    std::fprintf(stderr,
                                 "[ftt-cpu] STUCK group thread=%d width=%d "
                                 "seq=%u arrivals=%u round=%u\n",
                                 linear, Width, cpu_prim_seq,
                                 arrivals.load(std::memory_order_acquire),
                                 round);
                }
                abort_launch(-3);
                wake_word(&arrivals);
                break;
            }
        }
        if (gating) {
            waiters.fetch_sub(1, std::memory_order_seq_cst);
        }
        barrier_stat_wait(0, ftt_wait_start);
        if (barrier_stats_enabled()) {
            barrier_stat_w_ns[__builtin_ctz(
                static_cast<unsigned>(Width))]
                .fetch_add(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        clock_now() - ftt_wait_start)
                        .count(),
                    std::memory_order_relaxed);
        }
    }
    spin_reset();
}

// Round this lane is entering, derived from the monotonic counter before the
// arrival.  A round can only complete with this lane's own arrival, so the
// loaded round can never run ahead of the lane's true round: every earlier
// round required this lane, and the lane arrives exactly once per round.
template <int Width>
inline unsigned group_arrive(float value) {
    const int linear = cpu_linear;
    std::atomic<unsigned> &arrivals =
        group_exchange_pool<Width>::arrivals[linear / Width];
    ++cpu_prim_seq;
    const unsigned round =
        arrivals.load(std::memory_order_acquire) / static_cast<unsigned>(Width);
    group_scratch_pool<Width>::slots[round & 1u][linear] = value;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    group_exchange_rendezvous<Width>();
    return round;
}

// Vector exchange: one rendezvous carries V values per lane, laid out as
// [linear * V + i].  Each of the V lanes-wide sums is elementwise over the
// same fixed member order as the scalar form, so a V-batched caller gets
// bitwise-identical sums to V scalar rounds while paying one rendezvous.
template <int Width, int V>
inline unsigned group_arrive_v(const float *values) {
    const int linear = cpu_linear;
    std::atomic<unsigned> &arrivals =
        group_exchange_pool<Width>::arrivals[linear / Width];
    ++cpu_prim_seq;
    const unsigned round =
        arrivals.load(std::memory_order_acquire) / static_cast<unsigned>(Width);
    float *const slots =
        group_scratch_pool<Width>::slots[round & 1u] + linear * V;
    FTT_UNROLL
    for (int i = 0; i < V; ++i) {
        slots[i] = values[i];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    group_exchange_rendezvous<Width>();
    return round;
}

inline unsigned warp_arrive(float value) {
    return group_arrive<cpu_aarch64::warp_size>(value);
}

} // namespace cpu_detail

// Whole-block rendezvous with a full memory fence.  A host process is
// cache-coherent, so the fence half is free.  Requires every thread of the
// emulated block to arrive, exactly as `__syncthreads` does.  Same
// monotonic-ticket protocol as `warp_arrive`: the counter never resets, the
// round-completing ticket wakes the waiters parked on the counter word.
FTT_DEVICE_INLINE void cta_sync() {
    if (cpu_block_threads <= 1 || cpu_detail::launch_failed()) {
        return;
    }
    cpu_detail::exchange_state &state =
        cpu_detail::block_state[cpu_block_id];
    const unsigned participants = static_cast<unsigned>(cpu_block_threads);
    ++cpu_detail::cpu_prim_seq;
    const unsigned round =
        state.arrivals.load(std::memory_order_acquire) / participants;
    const bool gating = cpu_detail::gate_wakes();
    const unsigned ticket = state.arrivals.fetch_add(
        1, gating ? std::memory_order_seq_cst : std::memory_order_acq_rel);
    if (ticket % participants == participants - 1u) {
        if (!gating
            || state.waiters.load(std::memory_order_seq_cst) != 0u) {
            cpu_detail::wake_word(&state.arrivals, 1);
        }
    } else {
        const unsigned target = (round + 1u) * participants;
        const std::memory_order check =
            gating ? std::memory_order_seq_cst : std::memory_order_acquire;
        auto ftt_wait_start = cpu_detail::clock_now();
        // Same publish/check pairing as the group rendezvous above.
        if (gating) {
            state.waiters.fetch_add(1, std::memory_order_seq_cst);
        }
        bool spun = false;
        while (state.arrivals.load(check) < target && !cpu_detail::launch_failed()) {
            if (!spun) {
                spun = true;
                if (cpu_detail::park_spin_us() > 0) {
                    const auto deadline =
                        ftt_wait_start
                        + std::chrono::microseconds(
                            cpu_detail::park_spin_us());
                    while (state.arrivals.load(std::memory_order_acquire)
                           < target) {
                        if (cpu_detail::clock_now() >= deadline) {
                            break;
                        }
                        cpu_detail::cpu_pause();
                    }
                    continue;
                }
            }
            cpu_detail::park_word(
                &state.arrivals, state.arrivals.load(check), 1);
            if (cpu_detail::clock_seconds(ftt_wait_start)
                > CPU_BARRIER_STUCK_SECONDS) {
                if (!cpu_detail::cpu_stuck_reported) {
                    cpu_detail::cpu_stuck_reported = true;
                    std::fprintf(stderr,
                                 "[ftt-cpu] STUCK cta thread=%d seq=%u "
                                 "arrivals=%u expected=%u round=%u\n",
                                 cpu_thread_id, cpu_detail::cpu_prim_seq,
                                 state.arrivals.load(std::memory_order_acquire),
                                 participants, round);
                }
                cpu_detail::abort_launch(-3);
                cpu_detail::wake_word(&state.arrivals, 1);
                break;
            }
        }
        if (gating) {
            state.waiters.fetch_sub(1, std::memory_order_seq_cst);
        }
        cpu_detail::barrier_stat_wait(1, ftt_wait_start);
    }
    cpu_detail::spin_reset();
}

// The ALU-form CTA rendezvous: same emulation, the fence distinction does
// not exist on a coherent host.
FTT_DEVICE_INLINE void cta_sync_alu() { cta_sync(); }

// Warp-scope convergence.  Emulated as the per-warp rendezvous below; a
// single warp clears it without the rest of the block.
FTT_DEVICE_INLINE void warp_sync();

FTT_DEVICE_INLINE void release_fence() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

FTT_DEVICE_INLINE void warp_sync() {
    (void)cpu_detail::warp_arrive(0.0f);
}

// Read one lane's exchanged value.  `src_lane` is the absolute lane index
// within this thread's warp, matching `__shfl_sync`'s source-lane operand.
// The warp occupies a contiguous linear range of the team, so the source
// slot is the warp's linear base plus the lane.
FTT_DEVICE_INLINE float shuffle(float value, int src_lane) {
    const int linear = cpu_linear;
    const unsigned phase = cpu_detail::warp_arrive(value);
    const int warp_base = linear - linear % cpu_aarch64::warp_size;
    const float *slots =
        cpu_detail::group_scratch_pool<cpu_aarch64::warp_size>::slots[phase & 1u];
    return slots[warp_base + src_lane];
}

// Sum across a contiguous group of `Width` lanes within one warp; every lane
// in the group receives the group's total.  `Width` must be a power of two
// no larger than the warp, so an aligned group never spans two warps.  The
// rendezvous is scoped to exactly the `Width` group lanes, matching the
// masked-shuffle contract of the hardware original: lanes outside the group
// are not required to reach this site.
template <int Width>
FTT_DEVICE_INLINE float lane_group_reduce_sum(float value) {
    static_assert(Width > 0 && (Width & (Width - 1)) == 0,
                  "Lane-group width must be a power of two.");
    static_assert(Width <= cpu_aarch64::warp_size,
                  "A lane group cannot span more than one warp.");
    if constexpr (Width == 1) {
        return value;
    } else {
        const int linear = cpu_linear;
        const unsigned round = cpu_detail::group_arrive<Width>(value);
        // block_threads is a whole number of warps, so a lane group aligned
        // in the block's warp is aligned in the team too.
        const int group_base = linear - linear % Width;
        const float *slots = cpu_detail::group_scratch_pool<Width>::slots[round & 1u];
        float sum = 0.0f;
        for (int index = 0; index < Width; ++index)
            sum += slots[group_base + index];
        return sum;
    }
}

FTT_DEVICE_INLINE float warp_reduce_sum(float value) {
    return lane_group_reduce_sum<cpu_aarch64::warp_size>(value);
}

// Vector form of `lane_group_reduce_sum`: one rendezvous carries `V` values
// per lane and every lane receives all `V` group totals in place.  The i-th
// sum folds the same `Width` member slots in the same order as `V` scalar
// rounds would, so batching outputs through this primitive is
// bitwise-identical to the scalar walk.  `V` must not exceed the scratch
// pool's per-lane slot count (8).
template <int Width, int V>
FTT_DEVICE_INLINE void lane_group_reduce_sum_v(float (&values)[V]) {
    static_assert(Width > 0 && (Width & (Width - 1)) == 0,
                  "Lane-group width must be a power of two.");
    static_assert(Width <= cpu_aarch64::warp_size,
                  "A lane group cannot span more than one warp.");
    static_assert(V > 0 && V <= 8,
                  "Vector exchange carries at most 8 values per lane.");
    if constexpr (Width == 1) {
        return;
    } else {
        const int linear = cpu_linear;
        const unsigned round = cpu_detail::group_arrive_v<Width, V>(values);
        const int group_base = linear - linear % Width;
        const float *slots =
            cpu_detail::group_scratch_pool<Width>::slots[round & 1u];
        FTT_UNROLL
        for (int i = 0; i < V; ++i) {
            float sum = 0.0f;
            FTT_UNROLL
            for (int member = 0; member < Width; ++member)
                sum += slots[(group_base + member) * V + i];
            values[i] = sum;
        }
    }
}

// Host-only replacement for the metadata tail stores in
// qkv_rope_with_cache / update_paged_attention_kv_cache: the store is parked
// and published at the next grid barrier's completion (see cpu_detail above).
template <class T>
FTT_DEVICE_INLINE void cpu_deferred_store_index(T *target, int index,
                                                long long value) {
    cpu_detail::push_deferred_index_store(target + index, value);
}

FTT_DEVICE_INLINE float warp_reduce_max(float value) {
    const int linear = cpu_linear;
    const unsigned phase = cpu_detail::warp_arrive(value);
    const int group_base = linear - linear % cpu_aarch64::warp_size;
    const float *slots =
        cpu_detail::group_scratch_pool<cpu_aarch64::warp_size>::slots[phase & 1u];
    float result = slots[group_base];
    for (int index = 1; index < cpu_aarch64::warp_size; ++index) {
        const float other = slots[group_base + index];
        result = result > other ? result : other;
    }
    return result;
}

// Position of this CTA along one axis of the launch's logical block mesh.
// Same row-major decomposition of the block index as the device arches.
template <int Axis, class... Extents>
FTT_DEVICE_INLINE dim_t mesh_shard_id(Extents... extents) {
    constexpr int rank = sizeof...(Extents);
    static_assert(Axis >= 0 && Axis < rank, "Mesh axis is outside the mesh rank.");
    const dim_t sizes[rank] = {static_cast<dim_t>(extents)...};
    dim_t stride = 1;
    for (int axis = Axis + 1; axis < rank; ++axis)
        stride *= sizes[axis];
    return (static_cast<dim_t>(block_id()) / stride) % sizes[Axis];
}

// Completion is published only after deferred writes are visible to every participant.
FTT_DEVICE_INLINE void grid_barrier(unsigned int *counter, int blocks,
                                    unsigned int completion_slot = 0) {
    static_assert(std::atomic_ref<unsigned int>::is_always_lock_free);
    if (blocks <= 0 || completion_slot >= CPU_MAX_TEAM_THREADS
        || cpu_detail::launch_failed()) {
        if (blocks <= 0 || completion_slot >= CPU_MAX_TEAM_THREADS) {
            cpu_detail::abort_launch(-2);
        }
        return;
    }
    cta_sync();
    if (cpu_detail::launch_failed()) {
        return;
    }
    if (thread_id() == 0) {
        std::atomic_ref<unsigned int> arrivals(*counter);
        std::atomic<unsigned int> &completion =
            cpu_detail::grid_completions[completion_slot];
        release_fence();
        const unsigned int ticket = arrivals.fetch_add(1, std::memory_order_acq_rel);
        const unsigned int generation = ticket / static_cast<unsigned int>(blocks);
        if (ticket % static_cast<unsigned int>(blocks)
            == static_cast<unsigned int>(blocks) - 1u) {
            cpu_detail::flush_deferred_stores();
            cpu_detail::snapshot_workspace(blocks);
            release_fence();
            completion.store(generation + 1u, std::memory_order_release);
            cpu_detail::wake_word(counter, 2);
        }
        const auto ftt_grid_wait_start = cpu_detail::clock_now();
        while (completion.load(std::memory_order_acquire) <= generation
               && !cpu_detail::launch_failed()) {
            cpu_detail::park_word(counter, arrivals.load(std::memory_order_relaxed), 2);
            if (cpu_detail::clock_seconds(ftt_grid_wait_start)
                > CPU_BARRIER_STUCK_SECONDS) {
                std::fprintf(stderr,
                             "[ftt-cpu] STUCK grid_barrier block=%d "
                             "arrivals=%u blocks=%d generation=%u\\n",
                             cpu_block_id, arrivals.load(std::memory_order_relaxed),
                             blocks, generation);
                cpu_detail::abort_launch(-3);
                cpu_detail::wake_word(counter, 2);
                break;
            }
        }
        cpu_detail::barrier_stat_wait(2, ftt_grid_wait_start);
        cpu_detail::spin_reset();
    }
    cta_sync();
}

// Two multiply-accumulates from a pair of packed bf16 pairs, fp32 products
// and fp32 accumulator, matching the device instruction's precision
// contract: `acc + a[0]*b[0] + a[1]*b[1]` with each product widened to fp32
// before the multiply.
FTT_DEVICE_INLINE float bf16_pair_dot(unsigned int lhs, unsigned int rhs,
                                      float accumulator) {
    const auto widen = [](unsigned int word, int half) {
        const unsigned int bits = half ? (word & 0xffff0000u) : (word << 16);
        float value;
        __builtin_memcpy(&value, &bits, sizeof(value));
        return value;
    };
    return accumulator + widen(lhs, 0) * widen(rhs, 0)
           + widen(lhs, 1) * widen(rhs, 1);
}

// SME staging.  The capability advertises `supports_flat_sme_count_wait`, so
// the renderer selects the SME-prefetch template paths (packed gemv stages
// its K-group weight tiles through the arena) and these entry points are
// load-bearing, not stubs.  The device original is a flat 1 KB block load
// from `base + byte offset`; the staged region is contiguous in the packed
// weight layout (a 32N x 16K tile is 512 consecutive bf16 elements), so a
// plain memcpy is the faithful emulation.  The descriptor keeps the
// two-word shape of the device struct.
struct sme_source {
    int word[4];
};

FTT_DEVICE_INLINE void sme_copy_tile(void *destination, const void *source,
                                     int source_row_stride_bytes,
                                     int source_byte_offset = 0) {
    (void)source_row_stride_bytes;
    __builtin_memcpy(destination,
                     static_cast<const unsigned char *>(source) + source_byte_offset,
                     16 * 16 * 2);
}

FTT_DEVICE_INLINE void sme_copy_block(void *destination, const void *source,
                                      int source_row_stride_bytes,
                                      int source_byte_offset = 0) {
    (void)source_row_stride_bytes;
    __builtin_memcpy(destination,
                     static_cast<const unsigned char *>(source) + source_byte_offset,
                     1024);
}

FTT_DEVICE_INLINE sme_source sme_source_for(const void *base,
                                            int source_row_stride_bytes) {
    (void)source_row_stride_bytes;
    sme_source source{};
    const unsigned long long address =
        reinterpret_cast<unsigned long long>(base);
    source.word[0] = static_cast<int>(address & 0xffffffffu);
    source.word[1] = static_cast<int>(address >> 32);
    return source;
}

FTT_DEVICE_INLINE void sme_copy_block_from(void *destination,
                                           const sme_source &source,
                                           long long source_byte_offset) {
    const unsigned long long address =
        static_cast<unsigned long long>(static_cast<unsigned int>(source.word[0]))
        | (static_cast<unsigned long long>(static_cast<unsigned int>(source.word[1]))
           << 32);
    // Park the 1 KB copy instead of running it here: the issue site may be
    // reached while other lanes are still reading the destination slots (the
    // template emits the copies at the head of a tile loop whose previous
    // iteration reads the same slots).  The wait that follows executes the
    // copy between two warp rendezvous, restoring the device's
    // issue-then-wait ordering.
    cpu_detail::park_sme_copy(
        destination,
        reinterpret_cast<const unsigned char *>(address) + source_byte_offset);
}

// Recover the base pointer a `sme_source` descriptor was built from.  The
// CPU direct-read SME path (see kernels/_sme_batches.cpp.jinja) reads each
// lane's 16-byte slice straight from the weight instead of staging it, so
// it needs the pointer back rather than a copy.
FTT_DEVICE_INLINE const void *sme_source_ptr(const sme_source &source) {
    return reinterpret_cast<const void *>(
        static_cast<unsigned long long>(static_cast<unsigned int>(source.word[0]))
        | (static_cast<unsigned long long>(static_cast<unsigned int>(source.word[1]))
           << 32));
}

template <long long GroupStride>
FTT_DEVICE_INLINE void sme_copy_group_from(void *destination,
                                           const sme_source &source,
                                           long long group) {
    sme_copy_block_from(destination, source, group * GroupStride * 2LL);
}

// The SME wait points are the device's warp-synchronous ordering: a warp
// consumes the tile its own lane 0 staged, so the wait that publishes the
// staging must be warp-wide.  The device FIFOs are per-lane and empty for
// non-issuing lanes, so the templates call these from every lane of the
// warp (the issuer guard covers only the copies); the emulation turns each
// wait into the warp rendezvous that publishes the synchronous memcpy above
// to the whole warp.
FTT_DEVICE_INLINE void sme_drain() { cpu_detail::warp_arrive(0.0f); }
FTT_DEVICE_INLINE void sme_read_drain() { cpu_detail::warp_arrive(0.0f); }
FTT_DEVICE_INLINE void sme_wait() { cta_sync(); }

template <unsigned int Pending> FTT_DEVICE_INLINE void sme_wait_pending() {
    static_assert(Pending <= 63, "The G2S pending count has six bits.");
    // First rendezvous: every lane has finished the reads that precede this
    // wait, so the parked copies cannot land on slots still being consumed.
    cpu_detail::warp_arrive(0.0f);
    cpu_detail::run_parked_sme_copies();
    // Second rendezvous: the copies have landed and are visible before any
    // lane leaves the wait to read the staged slots.
    cpu_detail::warp_arrive(0.0f);
}

FTT_DEVICE_INLINE unsigned long long global_timer64() {
    return static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
}

} // namespace arch
} // namespace ftt

// The templates write CUDA's reduced-accuracy trig intrinsics directly; a
// host build substitutes the standard library forms, which clang lowers to
// the same NEON-adjacent calls.
inline float __cosf(float value) { return std::cos(value); }
inline float __sinf(float value) { return std::sin(value); }
