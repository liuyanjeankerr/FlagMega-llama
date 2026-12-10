/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Inner loop of the cpu-worker packed k-major GEMV kernels.
//
// Default: the lane dot.  One row at a time, k along the vector lanes (fp32
// FMLA on armv8-a, BFDOT on an SVE2/BF16 build), lanes summed at the end.
// Every product is still exact; only the addition order differs from the
// scalar model, so the result passes the Artifact's tolerance gate but is not
// bit for bit equal to the oneDNN BF16 matmul.
//
// -DFTT_CPU_DOT_RNO makes the scalar model (`cpu_bf16_dot_pair_rno`) the
// contract again: every k pair is multiply, round-to-odd pair add,
// round-to-odd accumulate, in ascending k.  The vector paths keep that serial
// chain per row and put the *rows* in the lanes instead: lane i is row
// `row + i`, one step is one k pair, so every lane adds the same values in the
// same order as the scalar model.
//
//   * NEON reproduces the model bit for bit (exact fp32 products, 2Sum, odd
//     rounding, denormal flushes) on the default armv8-a build.
//   * SVE BF16 hands the pair to `BFDOT`.  Hardware rounds a subnormal pair
//     sum where the model flushes it, so that path is only equal while no
//     product falls below the bf16 normal range.
//
// Both need four rows at a stride of one k run and one contiguous k run,
// checked against the kernel's own offset expression per k group.  Groups
// that do not match, and every tail, take the scalar path.

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(FTT_CPU_SVE_DOT)
#include <arm_sve.h>
#endif

namespace ftt {
namespace cpu_detail {

#if defined(FTT_CPU_DOT_RNO)

namespace packed_dot_neon {

FTT_DEVICE_INLINE uint32x4_t flush(uint32x4_t value) {
    const uint32x4_t denormal =
        vceqq_u32(vandq_u32(value, vdupq_n_u32(0x7f800000u)), vdupq_n_u32(0u));
    return vandq_u32(value, vorrq_u32(vdupq_n_u32(0x80000000u), vmvnq_u32(denormal)));
}

// `cpu_bf16_add_rno` for flushed finite inputs.
FTT_DEVICE_INLINE uint32x4_t add_rno(uint32x4_t left, uint32x4_t right) {
    const float32x4_t a = vreinterpretq_f32_u32(left);
    const float32x4_t b = vreinterpretq_f32_u32(right);
    const float32x4_t sum = vaddq_f32(a, b);
    // 2Sum: `error` is exact for every finite `sum`, subnormals included.
    const float32x4_t virtual_b = vsubq_f32(sum, a);
    const float32x4_t error = vaddq_f32(vsubq_f32(a, vsubq_f32(sum, virtual_b)),
                                        vsubq_f32(b, virtual_b));
    const uint32x4_t sum_bits = vreinterpretq_u32_f32(sum);
    const uint32x4_t error_bits = vreinterpretq_u32_f32(error);
    const uint32x4_t magnitude = vbicq_u32(sum_bits, vdupq_n_u32(0x80000000u));
    const uint32x4_t nonfinite = vcgeq_u32(magnitude, vdupq_n_u32(0x7f800000u));
    const uint32x4_t inexact = vmvnq_u32(vceqq_u32(vbicq_u32(error_bits, vdupq_n_u32(0x80000000u)),
                                                  vdupq_n_u32(0u)));
    // The exact value lies beyond `sum` (away from zero) unless the error
    // pulls it back, so this is the truncation of the exact value.
    const uint32x4_t back = vandq_u32(inexact, vtstq_u32(veorq_u32(error_bits, sum_bits),
                                                         vdupq_n_u32(0x80000000u)));
    const uint32x4_t away_from_zero = vorrq_u32(vshrq_n_u32(sum_bits, 31), vdupq_n_u32(1u));
    const uint32x4_t truncated = vsubq_u32(sum_bits, vandq_u32(back, away_from_zero));
    // Round-to-odd of a non-representable value is its truncation with the
    // least significant bit set; `truncated | 1` is also right when the
    // truncation is already odd-adjacent from below.
    const uint32x4_t rounded = vbslq_u32(inexact, vorrq_u32(truncated, vdupq_n_u32(1u)),
                                         truncated);
    const uint32x4_t flush_result = vcltq_u32(vbicq_u32(rounded, vdupq_n_u32(0x80000000u)),
                                              vdupq_n_u32(0x00800000u));
    const uint32x4_t flushed = vbslq_u32(flush_result, vandq_u32(sum_bits, vdupq_n_u32(0x80000000u)),
                                         rounded);
    const uint32x4_t finite = vbslq_u32(nonfinite, sum_bits, flushed);
    const uint32x4_t nan = vcgtq_u32(magnitude, vdupq_n_u32(0x7f800000u));
    return vbslq_u32(nan, vdupq_n_u32(0x7fc00000u), finite);
}

FTT_DEVICE_INLINE uint32x4_t multiply(uint32x4_t left, uint32x4_t right) {
    return flush(vreinterpretq_u32_f32(vmulq_f32(vreinterpretq_f32_u32(left),
                                                vreinterpretq_f32_u32(right))));
}

FTT_DEVICE_INLINE uint16x8_t flush_bf16(uint16x8_t value) {
    const uint16x8_t denormal = vceqq_u16(vandq_u16(value, vdupq_n_u16(0x7f80u)),
                                          vdupq_n_u16(0u));
    return vbslq_u16(denormal, vandq_u16(value, vdupq_n_u16(0x8000u)), value);
}

FTT_DEVICE_INLINE unsigned int flush_pair(unsigned int word) {
    if ((word & 0x00007f80u) == 0u) {
        word &= 0xffff7fffu;
    }
    if ((word & 0x7f800000u) == 0u) {
        word &= 0x7fffffffu;
    }
    return word;
}

// One k run of four rows -> per pair, lanes [row0 pair, row1 pair, row2 pair, row3 pair].
FTT_DEVICE_INLINE void interleave(const uint32x4_t (&rows)[4], uint32x4_t (&pairs)[4]) {
    // A64 TRN and ZIP both interleave (TRN even/odd lanes, ZIP low/high
    // halves), so rows 0/2 and 1/3 pair up first and the two pairs merge second.
    const uint32x4_t even02 = vtrn1q_u32(rows[0], rows[2]);
    const uint32x4_t even13 = vtrn1q_u32(rows[1], rows[3]);
    const uint32x4_t odd02 = vtrn2q_u32(rows[0], rows[2]);
    const uint32x4_t odd13 = vtrn2q_u32(rows[1], rows[3]);
    pairs[0] = vzip1q_u32(even02, even13);
    pairs[1] = vzip1q_u32(odd02, odd13);
    pairs[2] = vzip2q_u32(even02, even13);
    pairs[3] = vzip2q_u32(odd02, odd13);
}

FTT_DEVICE_INLINE uint32x4_t load_run(const bfloat16_t *row) {
    return vreinterpretq_u32_u16(flush_bf16(
        vld1q_u16(reinterpret_cast<const unsigned short *>(row))));
}

} // namespace packed_dot_neon

#else

// The default lane dot.  `load_source` widens (NEON) or copies (SVE) a block
// of the activation once for four rows; `accumulate` walks one weight run of
// one row with k in the lanes, over two accumulators so that consecutive
// steps do not wait on each other.
namespace packed_dot_lanes {

constexpr dim_t block = 64;

#if defined(FTT_CPU_SVE_DOT)
using Accumulator = svfloat32_t;
using Source = bfloat16_t;
// Every k length is legal: the predicated loads fill a short run with zeros.
constexpr dim_t granule = 1;
#elif defined(__ARM_NEON)
using Accumulator = float32x4_t;
using Source = float;
constexpr dim_t granule = 8;
#else
// No vector unit (a scalar reference build): four fused lanes in the NEON
// lane order, so the sums are the ones the NEON form computes.
struct Accumulator {
    float lane[4];
};
using Source = float;
constexpr dim_t granule = 8;

// bf16 is the top half of fp32: the same 16-bit shift as vshll_n_u16(_, 16).
FTT_DEVICE_INLINE float widen_bits(unsigned short bits) {
    const unsigned int word = static_cast<unsigned int>(bits) << 16;
    float value;
    __builtin_memcpy(&value, &word, sizeof(value));
    return value;
}

FTT_DEVICE_INLINE void fma_lanes(Accumulator &sum, const unsigned short *weight, const float *source) {
    for (int lane = 0; lane < 4; ++lane) {
        sum.lane[lane] = __builtin_fmaf(widen_bits(weight[lane]), source[lane], sum.lane[lane]);
    }
}
#endif

FTT_DEVICE_INLINE Accumulator zero() {
#if defined(FTT_CPU_SVE_DOT)
    return svdup_f32(0.0f);
#elif defined(__ARM_NEON)
    return vdupq_n_f32(0.0f);
#else
    return Accumulator{{0.0f, 0.0f, 0.0f, 0.0f}};
#endif
}

#if defined(FTT_CPU_SVE_DOT)
FTT_DEVICE_INLINE const __bf16 *bf16_ptr(const void *address) {
    return reinterpret_cast<const __bf16 *>(address);
}
#endif

// `source` holds `count` contiguous active elements.  bf16 is the top half of
// fp32, so widening is a 16-bit shift.
FTT_DEVICE_INLINE void load_source(Source *scratch, const bfloat16_t *source, dim_t count) {
#if defined(FTT_CPU_SVE_DOT)
    for (dim_t k = 0; k < count; k += svcnth()) {
        const svbool_t active = svwhilelt_b16(static_cast<unsigned long long>(k),
                                             static_cast<unsigned long long>(count));
        svst1_bf16(active, reinterpret_cast<__bf16 *>(scratch + k),
                   svld1_bf16(active, bf16_ptr(source + k)));
    }
#elif defined(__ARM_NEON)
    const unsigned short *packed = reinterpret_cast<const unsigned short *>(source);
    for (dim_t k = 0; k < count; k += 8) {
        const uint16x8_t words = vld1q_u16(packed + k);
        vst1q_f32(scratch + k, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(words), 16)));
        vst1q_f32(scratch + k + 4, vreinterpretq_f32_u32(vshll_high_n_u16(words, 16)));
    }
#else
    const unsigned short *packed = reinterpret_cast<const unsigned short *>(source);
    for (dim_t k = 0; k < count; k += 8) {  // whole 8-element runs, as the NEON form
        for (int lane = 0; lane < 8; ++lane) {
            scratch[k + lane] = widen_bits(packed[k + lane]);
        }
    }
#endif
}

// One element, for an activation whose address is not one affine run.
FTT_DEVICE_INLINE void store_source(Source *scratch, dim_t k, bfloat16_t value) {
#if defined(FTT_CPU_SVE_DOT)
    scratch[k] = value;
#else
    scratch[k] = to_float(value);
#endif
}

FTT_DEVICE_INLINE void accumulate(Accumulator &even, Accumulator &odd, const bfloat16_t *weight,
                                 const Source *source, dim_t count) {
#if defined(FTT_CPU_SVE_DOT)
    const dim_t lanes = svcnth();
    dim_t k = 0;
    for (; k + 2 * lanes <= count; k += 2 * lanes) {
        even = svbfdot_f32_m(svptrue_b32(), even, svld1_bf16(svptrue_b16(), bf16_ptr(weight + k)),
                             svld1_bf16(svptrue_b16(), bf16_ptr(source + k)));
        odd = svbfdot_f32_m(svptrue_b32(), odd, svld1_bf16(svptrue_b16(), bf16_ptr(weight + k + lanes)),
                            svld1_bf16(svptrue_b16(), bf16_ptr(source + k + lanes)));
    }
    if (k < count) {
        const svbool_t active = svwhilelt_b16(static_cast<unsigned long long>(k),
                                             static_cast<unsigned long long>(count));
        even = svbfdot_f32_m(svptrue_b32(), even, svld1_bf16(active, bf16_ptr(weight + k)),
                            svld1_bf16(active, bf16_ptr(source + k)));
    }
#elif defined(__ARM_NEON)
    const unsigned short *packed = reinterpret_cast<const unsigned short *>(weight);
    dim_t k = 0;
    for (; k + 16 <= count; k += 16) {
        const uint16x8_t first = vld1q_u16(packed + k);
        const uint16x8_t second = vld1q_u16(packed + k + 8);
        even = vfmaq_f32(even, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(first), 16)),
                         vld1q_f32(source + k));
        odd = vfmaq_f32(odd, vreinterpretq_f32_u32(vshll_high_n_u16(first, 16)),
                        vld1q_f32(source + k + 4));
        odd = vfmaq_f32(odd, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(second), 16)),
                        vld1q_f32(source + k + 8));
        even = vfmaq_f32(even, vreinterpretq_f32_u32(vshll_high_n_u16(second, 16)),
                         vld1q_f32(source + k + 12));
    }
    if (k < count) {
        const uint16x8_t words = vld1q_u16(packed + k);
        even = vfmaq_f32(even, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(words), 16)),
                         vld1q_f32(source + k));
        odd = vfmaq_f32(odd, vreinterpretq_f32_u32(vshll_high_n_u16(words, 16)),
                        vld1q_f32(source + k + 4));
    }
#else
    const unsigned short *packed = reinterpret_cast<const unsigned short *>(weight);
    dim_t k = 0;
    for (; k + 16 <= count; k += 16) {
        fma_lanes(even, packed + k, source + k);
        fma_lanes(odd, packed + k + 4, source + k + 4);
        fma_lanes(odd, packed + k + 8, source + k + 8);
        fma_lanes(even, packed + k + 12, source + k + 12);
    }
    if (k < count) {
        fma_lanes(even, packed + k, source + k);
        fma_lanes(odd, packed + k + 4, source + k + 4);
    }
#endif
}

FTT_DEVICE_INLINE float reduce(Accumulator even, Accumulator odd) {
#if defined(FTT_CPU_SVE_DOT)
    return svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), even, odd));
#elif defined(__ARM_NEON)
    return vaddvq_f32(vaddq_f32(even, odd));
#else
    // FADDP order of vaddvq_f32: (l0 + l1) + (l2 + l3).
    float sum[4];
    for (int lane = 0; lane < 4; ++lane) {
        sum[lane] = even.lane[lane] + odd.lane[lane];
    }
    return (sum[0] + sum[1]) + (sum[2] + sum[3]);
#endif
}

} // namespace packed_dot_lanes

#endif

template <class TWeightAt, class TSourceAt, class TSourceActive>
class PackedDot {
  public:
    PackedDot(const bfloat16_t *weight, const bfloat16_t *source, TWeightAt weight_at,
              TSourceAt source_at, TSourceActive source_active, bool source_active_redundant)
        : weight_(weight), source_(source), weight_at_(weight_at), source_at_(source_at),
          source_active_(source_active), source_active_redundant_(source_active_redundant) {}

    // Rows `row` .. `row + count - 1` (count <= 4); bit i of `active` selects
    // the rows whose sum is written to `sums[i]`.
    FTT_DEVICE_INLINE void run(dim_t row, int count, unsigned active, dim_t k_capacity,
                               dim_t lane, float *sums) const {
        for (int index = 0; index < 4; ++index) {
            sums[index] = 0.0f;
        }
        if (active == 0u) {
            return;
        }
        if (count != 4 || !vectorized() || (lane & 1LL) != 0LL) {
            scalar_group(row, active, 0, k_capacity, sums);
            return;
        }
#if defined(FTT_CPU_DOT_RNO)
        for (dim_t base = 0; base < k_capacity; base += lane) {
            const dim_t end = base + lane <= k_capacity ? base + lane : k_capacity;
            if (!regular(row, base, lane, end)) {
                scalar_group(row, active, base, end, sums);
            } else if (lane == 16) {
                vector_group<16>(row, base, lane, sums);
            } else {
                vector_group<0>(row, base, lane, sums);
            }
        }
#else
        lane_rows(row, active, k_capacity, lane, sums);
#endif
        // Only overflowing inputs reach this with an undefined value.
        for (int index = 0; index < 4; ++index) {
            if (((active >> index) & 1u) && !finite(sums[index])) {
                sums[index] = 0.0f;
                scalar_pairs(row + index, 0, k_capacity, sums[index]);
            }
        }
    }

  private:
    static FTT_DEVICE_INLINE bool finite(float value) {
        return value - value == 0.0f;
    }

    FTT_DEVICE_INLINE void scalar_pairs(dim_t row, dim_t begin, dim_t end,
                                        float &accumulator) const {
        for (dim_t k = begin; k < end; k += 2) {
            float products[2];
            int pair_count = 0;
            for (dim_t element = k; element < k + 2 && element < end; ++element) {
                if (!source_active_redundant_ && !source_active_(element)) {
                    continue;
                }
                products[pair_count++] = cpu_bf16_mul_rno(
                    to_float(weight_[weight_at_(row, element)]),
                    to_float(source_[source_at_(element)]));
            }
            if (pair_count == 2) {
                accumulator = cpu_bf16_dot_pair_rno(accumulator, products[0], products[1]);
            } else if (pair_count == 1) {
                accumulator = cpu_bf16_add_rno(accumulator, products[0]);
            }
        }
    }

    FTT_DEVICE_INLINE void scalar_group(dim_t row, unsigned active, dim_t begin, dim_t end,
                                        float *sums) const {
        for (int index = 0; index < 4; ++index) {
            if ((active >> index) & 1u) {
                scalar_pairs(row + index, begin, end, sums[index]);
            }
        }
    }

    FTT_DEVICE_INLINE bool regular(dim_t row, dim_t base, dim_t lane, dim_t end) const {
        if (base + lane != end) {
            return false;
        }
        if (!source_active_redundant_) {
            for (dim_t k = base; k < end; ++k) {
                if (!source_active_(k)) {
                    return false;
                }
            }
        }
        const dim_t source = source_at_(base);
        if (source_at_(base + 1) != source + 1
            || source_at_(base + lane - 1) != source + lane - 1) {
            return false;
        }
        const dim_t weight = weight_at_(row, base);
        for (dim_t index = 1; index < 4; ++index) {
            if (weight_at_(row + index, base) != weight + index * lane) {
                return false;
            }
        }
        return true;
    }

    static FTT_DEVICE_INLINE bool vectorized() {
#if defined(__ARM_NEON) || defined(FTT_CPU_SVE_DOT)
        return true;
#else
        return false;
#endif
    }

#if defined(FTT_CPU_DOT_RNO)

    // `Lane` 0 keeps the runtime loop; 16 unrolls the one k run per group step.
    template <dim_t Lane>
    FTT_DEVICE_INLINE void vector_group(dim_t row, dim_t base, dim_t lane, float *sums) const {
        const bfloat16_t *rows[4];
        for (int index = 0; index < 4; ++index) {
            rows[index] = weight_ + weight_at_(row + index, base);
        }
        const bfloat16_t *source = source_ + source_at_(base);
#if defined(FTT_CPU_SVE_DOT)
        group_sve<Lane>(rows, source, lane, sums);
#elif defined(__ARM_NEON)
        group_neon<Lane>(rows, source, lane, sums);
#else
        (void)rows;
        (void)source;
        (void)lane;
#endif
    }

#if defined(__ARM_NEON) && !defined(FTT_CPU_SVE_DOT)
    template <dim_t Lane>
    FTT_DEVICE_INLINE void group_neon(const bfloat16_t *const (&rows)[4],
                                      const bfloat16_t *source, dim_t lane,
                                      float *sums) const {
        using namespace packed_dot_neon;
        uint32x4_t acc = vld1q_u32(reinterpret_cast<const unsigned int *>(sums));
        const unsigned int *pairs = reinterpret_cast<const unsigned int *>(source);
        const uint32x4_t high_mask = vdupq_n_u32(0xffff0000u);
        for (dim_t offset = 0; offset < lane; offset += 16) {
            uint32x4_t first[4];
            uint32x4_t second[4];
            for (int index = 0; index < 4; ++index) {
                first[index] = load_run(rows[index] + offset);
                second[index] = load_run(rows[index] + offset + 8);
            }
            uint32x4_t low[4];
            uint32x4_t high[4];
            interleave(first, low);
            interleave(second, high);
            const dim_t pair_base = offset >> 1;
            // Ascending k: the first k run holds pairs 0..3, the second 4..7.
            for (int step = 0; step < 8; ++step) {
                const uint32x4_t words = step < 4 ? low[step] : high[step - 4];
                const unsigned int x = flush_pair(pairs[static_cast<size_t>(pair_base + step)]);
                const uint32x4_t product0 = multiply(vshlq_n_u32(words, 16),
                                                      vdupq_n_u32(x << 16));
                const uint32x4_t product1 = multiply(vandq_u32(words, high_mask),
                                                      vdupq_n_u32(x & 0xffff0000u));
                acc = add_rno(acc, add_rno(product0, product1));
            }
        }
        vst1q_u32(reinterpret_cast<unsigned int *>(sums), acc);
    }
#endif

#if defined(FTT_CPU_SVE_DOT)
    template <dim_t Lane>
    FTT_DEVICE_INLINE void group_sve(const bfloat16_t *const (&rows)[4],
                                     const bfloat16_t *source, dim_t lane,
                                     float *sums) const {
        const svbool_t four = svwhilelt_b32_u64(0ull, 4ull);
        const svbool_t eight = svptrue_b16();
        const svuint16_t exponent = svdup_n_u16(0x7f80u);
        const svuint16_t sign = svdup_n_u16(0x8000u);
        svfloat32_t acc = svld1_f32(four, sums);
        const unsigned int *pairs = reinterpret_cast<const unsigned int *>(source);
        const unsigned long long origin = reinterpret_cast<unsigned long long>(rows[0]);
        const unsigned long long row_stride =
            static_cast<unsigned long long>(rows[1] - rows[0]) * 2ull;
        for (dim_t k = 0; k < lane; k += 2) {
            // Lane i gathers the k pair of row i.
            const svint64_t offsets =
                svindex_s64(static_cast<long long>(k) * 2ll, static_cast<long long>(row_stride));
            const svuint32_t words = svld1uw_gather_s64offset_u64base(four, origin, offsets);
            const svuint16_t halves = svreinterpret_u16_u32(words);
            const svbool_t denormal = svcmpne_u16(eight, svand_u16_z(eight, halves, exponent),
                                                  svdup_n_u16(0u));
            const svbfloat16_t weights = svreinterpret_bf16_u32(svreinterpret_u32_u16(
                svsel_u16(denormal, svand_u16_z(eight, halves, sign), halves)));
            unsigned int pair = 0;
            __builtin_memcpy(&pair, pairs + static_cast<size_t>(k >> 1), sizeof(pair));
            if ((pair & 0x00007f80u) == 0u) {
                pair &= 0xffff7fffu;
            }
            if ((pair & 0x7f800000u) == 0u) {
                pair &= 0x7fffffffu;
            }
            const svbfloat16_t activation = svreinterpret_bf16_u32(svdup_n_u32(pair));
            acc = svbfdot_f32_m(four, acc, weights, activation);
        }
        svst1_f32(four, sums, acc);
    }
#endif

#else

    // Four rows over `k_capacity` in blocks of `packed_dot_lanes::block`.  The
    // leading whole k runs that line up with their weight run take the lane
    // dot; what is left of the block takes the scalar model.
    FTT_DEVICE_INLINE void lane_rows(dim_t row, unsigned active, dim_t k_capacity, dim_t lane,
                                    float *sums) const {
        using namespace packed_dot_lanes;
        Accumulator even[4];
        Accumulator odd[4];
        float rest[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        alignas(16) Source scratch[block];
        const bool whole = lane % granule == 0;
        for (int index = 0; index < 4; ++index) {
            even[index] = zero();
            odd[index] = zero();
        }
        for (dim_t base = 0; base < k_capacity; base += block) {
            const dim_t end = base + block <= k_capacity ? base + block : k_capacity;
            const dim_t source_begin = source_at_(base);
            dim_t run = base;
            for (; run < end; run += lane) {
                const dim_t run_end = run + lane <= k_capacity ? run + lane : k_capacity;
                if (!whole || !regular(row, run, lane, run_end)) {
                    break;
                }
            }
            if (run > base) {
                const dim_t count = run - base;
                bool contiguous = source_active_redundant_;
                for (dim_t r = base; contiguous && r < run; r += lane) {
                    contiguous = source_at_(r) == source_begin + (r - base);
                }
                if (contiguous) {
                    load_source(scratch, source_ + source_begin, count);
                } else {
                    // `regular` has already seen every element active.
                    for (dim_t k = 0; k < count; ++k) {
                        store_source(scratch, k, source_[source_at_(base + k)]);
                    }
                }
                // Every run keeps its own weight address; only the activation
                // block is contiguous.
                for (int index = 0; index < 4; ++index) {
                    if (!((active >> index) & 1u)) {
                        continue;
                    }
                    for (dim_t r = base; r < run; r += lane) {
                        accumulate(even[index], odd[index],
                                   weight_ + weight_at_(row + index, r), scratch + (r - base), lane);
                    }
                }
            }
            if (run < end) {
                float tail[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                scalar_group(row, active, run, end, tail);
                for (int index = 0; index < 4; ++index) {
                    if ((active >> index) & 1u) {
                        rest[index] += tail[index];
                    }
                }
            }
        }
        for (int index = 0; index < 4; ++index) {
            if ((active >> index) & 1u) {
                sums[index] = reduce(even[index], odd[index]) + rest[index];
            }
        }
    }

#endif

    const bfloat16_t *weight_;
    const bfloat16_t *source_;
    TWeightAt weight_at_;
    TSourceAt source_at_;
    TSourceActive source_active_;
    bool source_active_redundant_;
};

template <class TWeightAt, class TSourceAt, class TSourceActive>
PackedDot(const bfloat16_t *, const bfloat16_t *, TWeightAt, TSourceAt,
          TSourceActive, bool) -> PackedDot<TWeightAt, TSourceAt, TSourceActive>;

} // namespace cpu_detail
} // namespace ftt
