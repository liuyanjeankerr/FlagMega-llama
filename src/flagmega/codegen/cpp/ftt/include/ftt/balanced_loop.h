/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <atomic>
#include <cstdlib>

// Static head + shared tail partition for worker loops whose iterations cost
// the same on cores that do not run at the same clock.
//
// The Orion O6N's eight A720 cores are binned at 2.6/2.6/2.3/2.3/2.2/2.2/2.5/
// 2.5 GHz. Under `schedule(static)` every event ends when the 2.2 GHz pair
// finishes: board measurement (2026-12-14, Qwen4 decode, ms_min of 128 steps)
// was 76.5/75.6 ms native and 75.8/76.7 ms with every core capped at 2.2 GHz,
// i.e. the faster six cores bought nothing, while a 1.8 GHz cap cost +7 ms.
//
// `schedule(dynamic)` would balance, but its queue serialises every worker's
// first claim at the start of each event, which stalls the memory stream
// (see `static_loop` in entrypoints/_common.cpp.jinja). Here each worker
// first streams its own contiguous share of the head, exactly like a static
// partition; only the tail (FTT_CPU_BALANCE_TAIL percent of the iterations,
// default 0 = plain static split) is claimed in chunks from one shared word,
// so the claims happen late and staggered, by whichever cores finish first.
//
// Which worker runs an iteration never changes what the iteration computes,
// so callers whose iterations write disjoint outputs get bitwise the static
// loop's results. Iterations must not carry per-worker state across each
// other (no per-thread partial reductions).
//
// The shared word packs (epoch << 32 | next). Every worker of the team enters
// every execution of the site and bumps its thread-local epoch, so the first
// claimer of an execution sees a stale epoch and restarts the tail; nothing
// has to reset the word between events. Consecutive executions of one site
// are always separated by a team barrier (every kernel call is), so an epoch
// newer than the caller's cannot be observed.
namespace ftt::balanced {

// Internal linkage: each generated library (and each test library loaded next
// to another) reads its own environment once, instead of sharing one cached
// value through a vague-linkage symbol across dlopen'ed objects.
static inline int tail_percent() {
    static const int percent = [] {
        const char *value = std::getenv("FTT_CPU_BALANCE_TAIL");
        if (value == nullptr || value[0] == '\0') return 0;
        const int parsed = std::atoi(value);
        return parsed < 0 ? 0 : (parsed > 90 ? 90 : parsed);
    }();
    return percent;
}

class cursor {
public:
    // `site_percent` >= 0 replaces the environment's share for this site, but
    // only while balancing is enabled at all (FTT_CPU_BALANCE_TAIL > 0): a
    // site that runs after uneven per-worker work (the MoE shared expert after
    // the slot-local experts) is a pure absorber and wants its whole range in
    // the tail, while FTT_CPU_BALANCE_TAIL=0 keeps every site a static split.
    cursor(long long capacity, long long thread, long long threads,
           std::atomic<unsigned long long> &word, unsigned &epoch_slot,
           int site_percent = -1)
        : word_(word), capacity_(capacity), epoch_(++epoch_slot) {
        const int global = tail_percent();
        const int percent = global == 0 ? 0
            : (site_percent < 0 ? global : (site_percent > 100 ? 100 : site_percent));
        const long long tail = capacity * percent / 100;
        const long long head = capacity - tail;
        begin_ = threads > 0 ? head * thread / threads : 0;
        end_ = threads > 0 ? head * (thread + 1) / threads : head;
        tail_begin_ = head;
        const long long chunk = threads > 0 ? tail / (4 * threads) : tail;
        chunk_ = chunk > 0 ? chunk : 1;
    }

    long long first() { return begin_ < end_ ? begin_ : refill(); }

    long long next(long long index) {
        ++index;
        return index < end_ ? index : refill();
    }

private:
    long long refill() {
        if (tail_begin_ >= capacity_) return capacity_;
        unsigned long long seen = word_.load(std::memory_order_relaxed);
        for (;;) {
            const unsigned seen_epoch = static_cast<unsigned>(seen >> 32);
            if (seen_epoch != epoch_ && static_cast<int>(seen_epoch - epoch_) > 0) {
                // A newer execution of this site is running: the barrier
                // contract above is broken. Fail loudly rather than skip rows.
                std::abort();
            }
            const long long claim = seen_epoch == epoch_
                ? static_cast<long long>(seen & 0xffffffffull)
                : tail_begin_;
            if (claim >= capacity_) return capacity_;
            const unsigned long long want =
                (static_cast<unsigned long long>(epoch_) << 32)
                | static_cast<unsigned long long>(claim + chunk_);
            if (word_.compare_exchange_weak(seen, want, std::memory_order_relaxed,
                                            std::memory_order_relaxed)) {
                end_ = claim + chunk_ < capacity_ ? claim + chunk_ : capacity_;
                return claim;
            }
        }
    }

    std::atomic<unsigned long long> &word_;
    long long capacity_;
    long long begin_ = 0;
    long long end_ = 0;
    long long tail_begin_ = 0;
    long long chunk_ = 1;
    unsigned epoch_;
};

}  // namespace ftt::balanced
