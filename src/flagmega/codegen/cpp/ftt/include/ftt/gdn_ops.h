/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "ftt.h"

// Vector helpers for the GDN recurrent kernel. The NEON forms reproduce the
// scalar rounding sequences bitwise: widening bf16 is a shift, narrowing is
// the pure integer RNE add of `to_bfloat16`, and every multiply and add
// stays a separately rounded lane op (no fused chains). What changes versus
// the old per-element scalar loops is only the summation order -- four
// lanes accumulated independently and folded pairwise at the end -- which
// the bf16 state stores absorb. `FTT_GDN_SCALAR_ONLY` forces the reference
// forms, one lane at a time, so bit-exactness tests can pin the NEON paths.
#if defined(__ARM_NEON) && !defined(FTT_DEVICE_PASS) && !defined(FTT_GDN_SCALAR_ONLY)
#define FTT_GDN_NEON 1
#include <arm_neon.h>
#endif

namespace ftt {
namespace gdn {

#if defined(FTT_GDN_NEON)

FTT_DEVICE_INLINE float32x4_t widen4(const float *values) { return vld1q_f32(values); }

// bf16 is the top half of fp32, so widening is a zero-extend shift; the bit
// pattern is already the fp32 pattern.
FTT_DEVICE_INLINE float32x4_t widen4(const bfloat16_t *values) {
    return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(&values->bits), 16));
}

FTT_DEVICE_INLINE void store4(float *values, float32x4_t v) { vst1q_f32(values, v); }

// Bitwise `to_bfloat16` per lane: round-to-nearest-even on the discarded low
// half, as a pure integer add.
FTT_DEVICE_INLINE void store4(bfloat16_t *values, float32x4_t v) {
    const uint32x4_t bits = vreinterpretq_u32_f32(v);
    const uint32x4_t rounded = vaddq_u32(
        bits, vaddq_u32(vdupq_n_u32(0x7fffu), vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1u))));
    vst1_u16(&values->bits, vshrn_n_u32(rounded, 16));
}

FTT_DEVICE_INLINE float32x4_t bf16_roundtrip(float32x4_t v) {
    const uint32x4_t bits = vreinterpretq_u32_f32(v);
    const uint32x4_t rounded = vaddq_u32(
        bits, vaddq_u32(vdupq_n_u32(0x7fffu), vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1u))));
    return vreinterpretq_f32_u32(vshll_n_u16(vshrn_n_u32(rounded, 16), 16));
}

FTT_DEVICE_INLINE float sum4(float32x4_t v) { return vaddvq_f32(v); }

#else

FTT_DEVICE_INLINE float widen_one(const float *values, int lane) { return values[lane]; }
FTT_DEVICE_INLINE float widen_one(const bfloat16_t *values, int lane) { return to_float(values[lane]); }

FTT_DEVICE_INLINE void store_one(float *values, int lane, float v) { values[lane] = v; }
FTT_DEVICE_INLINE void store_one(bfloat16_t *values, int lane, float v) {
    values[lane] = to_bfloat16(v);
}

FTT_DEVICE_INLINE float roundtrip_one(float v) { return to_float(to_bfloat16(v)); }

// The fold order must match `vaddvq_f32`: pairwise, then the halves.
FTT_DEVICE_INLINE float fold4(const float acc[4]) { return (acc[0] + acc[1]) + (acc[2] + acc[3]); }

#endif

// Sum of squares over one row. Four lanes accumulate independently.
template <class T> FTT_DEVICE_INLINE float sum_squares(const T *values, long long n) {
#if defined(FTT_GDN_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    long long k = 0;
    for (; k + 4 <= n; k += 4) {
        const float32x4_t lane = widen4(values + k);
        acc = vaddq_f32(acc, vmulq_f32(lane, lane));
    }
    float tail = 0.0f;
    for (; k < n; ++k) {
        const float value = to_float(values[k]);
        tail += value * value;
    }
    return sum4(acc) + tail;
#else
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    long long k = 0;
    for (; k + 4 <= n; k += 4)
        for (int lane = 0; lane < 4; ++lane) {
            const float value = widen_one(values + k, lane);
            acc[lane] += value * value;
        }
    float tail = 0.0f;
    for (; k < n; ++k) {
        const float value = to_float(values[k]);
        tail += value * value;
    }
    return fold4(acc) + tail;
#endif
}

// One GDN recall pass: sum over k of (state[k] * decay) * (key[k] * key_scale).
// The old scalar loop divided each key element by the head norm; pre-scaling
// with the reciprocal trades that division for one multiply, which is part
// of the rewrite's declared numerics budget.
template <bool RoundKey, class TState, class TKey>
FTT_DEVICE_INLINE float recalled_dot(const TState *state, const TKey *key, long long n,
                                     float decay, float key_scale) {
#if defined(FTT_GDN_NEON)
    const float32x4_t vdecay = vdupq_n_f32(decay);
    const float32x4_t vscale = vdupq_n_f32(key_scale);
    float32x4_t acc = vdupq_n_f32(0.0f);
    long long k = 0;
    for (; k + 4 <= n; k += 4) {
        const float32x4_t lane_key = RoundKey ? bf16_roundtrip(vmulq_f32(widen4(key + k), vscale))
                                              : vmulq_f32(widen4(key + k), vscale);
        acc = vaddq_f32(acc, vmulq_f32(vmulq_f32(widen4(state + k), vdecay), lane_key));
    }
    float tail = 0.0f;
    for (; k < n; ++k) {
        float lane_key = to_float(key[k]) * key_scale;
        if (RoundKey) lane_key = to_float(to_bfloat16(lane_key));
        tail += (to_float(state[k]) * decay) * lane_key;
    }
    return sum4(acc) + tail;
#else
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    long long k = 0;
    for (; k + 4 <= n; k += 4)
        for (int lane = 0; lane < 4; ++lane) {
            float lane_key = widen_one(key + k, lane) * key_scale;
            if (RoundKey) lane_key = roundtrip_one(lane_key);
            acc[lane] += (widen_one(state + k, lane) * decay) * lane_key;
        }
    float tail = 0.0f;
    for (; k < n; ++k) {
        float lane_key = to_float(key[k]) * key_scale;
        if (RoundKey) lane_key = to_float(to_bfloat16(lane_key));
        tail += (to_float(state[k]) * decay) * lane_key;
    }
    return fold4(acc) + tail;
#endif
}

// One GDN core update pass: per element, updated = state*decay + key*delta
// stored back (rounding exactly as `store_as` does), and the partial core
// sum of updated * query. Every multiply and add is separately rounded, so
// each lane matches the scalar expression.
template <bool RoundKey, bool RoundQuery, class TState, class TKey, class TQuery>
FTT_DEVICE_INLINE float update_core(TState *state, const TKey *key, const TQuery *query,
                                    long long n, float decay, float key_scale, float delta,
                                    float query_scale_inv, float query_scale) {
#if defined(FTT_GDN_NEON)
    const float32x4_t vdecay = vdupq_n_f32(decay);
    const float32x4_t vdelta = vdupq_n_f32(delta);
    const float32x4_t vkey_scale = vdupq_n_f32(key_scale);
    const float32x4_t vquery_scale_inv = vdupq_n_f32(query_scale_inv);
    const float32x4_t vquery_scale = vdupq_n_f32(query_scale);
    float32x4_t acc = vdupq_n_f32(0.0f);
    long long k = 0;
    for (; k + 4 <= n; k += 4) {
        const float32x4_t lane_key = RoundKey ? bf16_roundtrip(vmulq_f32(widen4(key + k), vkey_scale))
                                              : vmulq_f32(widen4(key + k), vkey_scale);
        const float32x4_t updated = vaddq_f32(vmulq_f32(widen4(state + k), vdecay),
                                              vmulq_f32(lane_key, vdelta));
        store4(state + k, updated);
        const float32x4_t lane_query = RoundQuery
            ? vmulq_f32(bf16_roundtrip(vmulq_f32(widen4(query + k), vquery_scale_inv)), vquery_scale)
            : vmulq_f32(vmulq_f32(widen4(query + k), vquery_scale_inv), vquery_scale);
        acc = vaddq_f32(acc, vmulq_f32(updated, lane_query));
    }
    float tail = 0.0f;
    for (; k < n; ++k) {
        float lane_key = to_float(key[k]) * key_scale;
        if (RoundKey) lane_key = to_float(to_bfloat16(lane_key));
        const float updated = to_float(state[k]) * decay + lane_key * delta;
        state[k] = store_as(state, updated);
        const float lane_query = RoundQuery
            ? to_float(to_bfloat16(to_float(query[k]) * query_scale_inv)) * query_scale
            : to_float(query[k]) * query_scale_inv * query_scale;
        tail += updated * lane_query;
    }
    return sum4(acc) + tail;
#else
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    long long k = 0;
    for (; k + 4 <= n; k += 4)
        for (int lane = 0; lane < 4; ++lane) {
            float lane_key = widen_one(key + k, lane) * key_scale;
            if (RoundKey) lane_key = roundtrip_one(lane_key);
            const float updated = widen_one(state + k, lane) * decay + lane_key * delta;
            store_one(state, static_cast<int>(k + lane), updated);
            float lane_query = RoundQuery
                ? roundtrip_one(widen_one(query + k, lane) * query_scale_inv) * query_scale
                : widen_one(query + k, lane) * query_scale_inv * query_scale;
            acc[lane] += updated * lane_query;
        }
    float tail = 0.0f;
    for (; k < n; ++k) {
        float lane_key = to_float(key[k]) * key_scale;
        if (RoundKey) lane_key = to_float(to_bfloat16(lane_key));
        const float updated = to_float(state[k]) * decay + lane_key * delta;
        store_one(state, static_cast<int>(k), updated);
        float lane_query = RoundQuery
            ? to_float(to_bfloat16(to_float(query[k]) * query_scale_inv)) * query_scale
            : to_float(query[k]) * query_scale_inv * query_scale;
        tail += updated * lane_query;
    }
    return fold4(acc) + tail;
#endif
}

// Plain fp32 dot over two rows of arbitrary element type (the b/a head-gate
// projections). Eight lanes in two independent chains, pairwise fold.
template <class TA, class TB> FTT_DEVICE_INLINE float dot(const TA *a, const TB *b, long long n) {
#if defined(FTT_GDN_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    long long k = 0;
    for (; k + 8 <= n; k += 8) {
        acc0 = vaddq_f32(acc0, vmulq_f32(widen4(a + k), widen4(b + k)));
        acc1 = vaddq_f32(acc1, vmulq_f32(widen4(a + k + 4), widen4(b + k + 4)));
    }
    float tail = 0.0f;
    for (; k < n; ++k)
        tail += to_float(a[k]) * to_float(b[k]);
    return (sum4(acc0) + sum4(acc1)) + tail;
#else
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    long long k = 0;
    for (; k + 8 <= n; k += 8)
        for (int lane = 0; lane < 8; ++lane)
            acc[lane] += widen_one(a + k, lane) * widen_one(b + k, lane);
    float tail = 0.0f;
    for (; k < n; ++k)
        tail += to_float(a[k]) * to_float(b[k]);
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + tail;
#endif
}

// Prefill forms over a token's scaled key and query, computed once per token and head instead of once per state
// row: kk[k] = key[k] * key_scale (bf16-rounded when RoundKey) and qq[k] = (query[k] * query_scale_inv, rounded when
// RoundQuery) * query_scale, exactly the lane values recalled_dot / update_core form. R state rows at once so their
// accumulator chains overlap; per row the operations and their order are recalled_dot's and update_core's, so the
// results are bit-identical to them.
template <bool RoundKey, class TKey>
FTT_DEVICE_INLINE void scaled_key(const TKey *key, long long n, float key_scale, float *kk) {
    for (long long k = 0; k < n; ++k) {
        float lane_key = to_float(key[k]) * key_scale;
        if (RoundKey) lane_key = to_float(to_bfloat16(lane_key));
        kk[k] = lane_key;
    }
}

template <bool RoundQuery, class TQuery>
FTT_DEVICE_INLINE void scaled_query(const TQuery *query, long long n, float query_scale_inv, float query_scale,
                                    float *qq) {
    for (long long k = 0; k < n; ++k)
        qq[k] = RoundQuery ? to_float(to_bfloat16(to_float(query[k]) * query_scale_inv)) * query_scale
                           : to_float(query[k]) * query_scale_inv * query_scale;
}

template <int R>
FTT_DEVICE_INLINE void recalled_rows(const float *const *state, const float *kk, long long n, float decay, float *out) {
#if defined(FTT_GDN_NEON)
    const float32x4_t vdecay = vdupq_n_f32(decay);
    float32x4_t acc[R];
    for (int r = 0; r < R; ++r) acc[r] = vdupq_n_f32(0.0f);
    long long k = 0;
    for (; k + 4 <= n; k += 4) {
        const float32x4_t lane_key = vld1q_f32(kk + k);
        for (int r = 0; r < R; ++r)
            acc[r] = vaddq_f32(acc[r], vmulq_f32(vmulq_f32(vld1q_f32(state[r] + k), vdecay), lane_key));
    }
    for (int r = 0; r < R; ++r) {
        float tail = 0.0f;
        for (long long j = k; j < n; ++j) tail += (state[r][j] * decay) * kk[j];
        out[r] = sum4(acc[r]) + tail;
    }
#else
    for (int r = 0; r < R; ++r) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        long long k = 0;
        for (; k + 4 <= n; k += 4)
            for (int lane = 0; lane < 4; ++lane) acc[lane] += (state[r][k + lane] * decay) * kk[k + lane];
        float tail = 0.0f;
        for (; k < n; ++k) tail += (state[r][k] * decay) * kk[k];
        out[r] = fold4(acc) + tail;
    }
#endif
}

template <int R>
FTT_DEVICE_INLINE void update_rows(float *const *state, const float *kk, const float *qq, long long n, float decay,
                                   const float *delta, float *out) {
#if defined(FTT_GDN_NEON)
    const float32x4_t vdecay = vdupq_n_f32(decay);
    float32x4_t vdelta[R], acc[R];
    for (int r = 0; r < R; ++r) {
        vdelta[r] = vdupq_n_f32(delta[r]);
        acc[r] = vdupq_n_f32(0.0f);
    }
    long long k = 0;
    for (; k + 4 <= n; k += 4) {
        const float32x4_t lane_key = vld1q_f32(kk + k);
        const float32x4_t lane_query = vld1q_f32(qq + k);
        for (int r = 0; r < R; ++r) {
            const float32x4_t updated = vaddq_f32(vmulq_f32(vld1q_f32(state[r] + k), vdecay), vmulq_f32(lane_key, vdelta[r]));
            vst1q_f32(state[r] + k, updated);
            acc[r] = vaddq_f32(acc[r], vmulq_f32(updated, lane_query));
        }
    }
    for (int r = 0; r < R; ++r) {
        float tail = 0.0f;
        for (long long j = k; j < n; ++j) {
            const float updated = state[r][j] * decay + kk[j] * delta[r];
            state[r][j] = updated;
            tail += updated * qq[j];
        }
        out[r] = sum4(acc[r]) + tail;
    }
#else
    for (int r = 0; r < R; ++r) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        long long k = 0;
        for (; k + 4 <= n; k += 4)
            for (int lane = 0; lane < 4; ++lane) {
                const float updated = state[r][k + lane] * decay + kk[k + lane] * delta[r];
                state[r][k + lane] = updated;
                acc[lane] += updated * qq[k + lane];
            }
        float tail = 0.0f;
        for (; k < n; ++k) {
            const float updated = state[r][k] * decay + kk[k] * delta[r];
            state[r][k] = updated;
            tail += updated * qq[k];
        }
        out[r] = fold4(acc) + tail;
    }
#endif
}

} // namespace gdn
} // namespace ftt
