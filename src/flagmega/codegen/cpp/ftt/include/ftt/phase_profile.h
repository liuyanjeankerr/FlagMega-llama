// Phase-level wall-clock attribution for CPU kernels.  A kernel registers one
// Series per symbol; the entrypoint's profile dump walks the registry and
// prints each bucket.  Buckets are accumulated by worker 0 between marks that
// follow the kernel's team barriers, so each bucket is thread-0 wall time and
// includes the barrier wait.
#ifndef FTT_PHASE_PROFILE_H
#define FTT_PHASE_PROFILE_H

#include <atomic>
#include <cstdlib>

namespace ftt::phase_profile {

struct Series {
    const char *symbol;
    const char *const *phase_names;
    double *seconds;
    int phase_count;
    Series *next;
};

inline std::atomic<Series *> registry_head{nullptr};

// Lock-free prepend: kernels' first calls may overlap (adjacent events without
// a barrier run concurrently).
inline void register_series(Series *series) {
    Series *head = registry_head.load(std::memory_order_relaxed);
    do {
        series->next = head;
    } while (!registry_head.compare_exchange_weak(head, series, std::memory_order_release,
                                                  std::memory_order_relaxed));
}

inline bool enabled() {
    static const bool value = [] {
        const char *flag = std::getenv("FTT_CPU_SITE_PROFILE");
        return flag != nullptr && flag[0] != '\0' && flag[0] != '0';
    }();
    return value;
}

}  // namespace ftt::phase_profile

#endif
