/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Inner loop of the cpu-worker packed k-major GEMV kernels over int8 weights.
//
// An int8 artifact keeps the k_major_n8_k16 slot addressing: the renderer's
// slot expression is unchanged and only the bytes behind it differ. Each
// 128-scalar tile is 128 int8 bytes in the tile's own order, so slot `s`
// reads byte `s`, and four rows of one k run are 64 contiguous bytes. The FP32
// row scales sit at a byte offset the renderer passes in.
//
// The numerical contract is deliberately plain fp32, because every product
// is exact: a bf16 activation has 8 significand bits and an int8 weight 7, so
// `x * q` needs at most 15 of fp32's 24. Per k run of 16 the 16 products are
// summed by one fixed tree, the run sums are added in ascending k, and the
// row total is scaled once at the end. The NEON path evaluates the same tree
// in its lane order, so it equals the scalar path bit for bit. Rounding to
// bf16 happens where every other kernel rounds: at the store.

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace ftt {
namespace cpu_detail {

template <class TWeightAt, class TSourceAt, class TSourceActive, class TScaleRow>
class PackedDotInt8 {
  public:
    PackedDotInt8(const unsigned char *weight, const bfloat16_t *source,
                  dim_t scale_bytes, TWeightAt weight_at, TSourceAt source_at,
                  TSourceActive source_active, bool source_active_redundant,
                  TScaleRow scale_row)
        : weight_(reinterpret_cast<const signed char *>(weight)), source_(source),
          scales_(reinterpret_cast<const float *>(weight + scale_bytes)),
          weight_at_(weight_at), source_at_(source_at), source_active_(source_active),
          source_active_redundant_(source_active_redundant), scale_row_(scale_row) {}

    // Rows `row` .. `row + count - 1` (count <= 4); bit i of `active` selects
    // the rows whose sum is written to `sums[i]`. `lane` is the k run.
    FTT_DEVICE_INLINE void run(dim_t row, int count, unsigned active, dim_t k_capacity,
                               dim_t lane, float *sums) const {
        for (int index = 0; index < 4; ++index) {
            sums[index] = 0.0f;
        }
        if (active == 0u) {
            return;
        }
        // Both paths walk k one 16-wide run at a time (scalar_run holds one run)
        // and add the run sums in ascending k.
        const bool vector = count == 4 && vectorized() && lane == 16;
        for (dim_t base = 0; base < k_capacity; base += kRun) {
            const dim_t end = base + kRun <= k_capacity ? base + kRun : k_capacity;
            if (!vector || !regular(row, base, end)) {
                scalar_runs(row, active, base, end, sums);
            } else {
                accumulate(row, base, sums);
            }
        }
        // `accumulate` sums all four rows; a row outside `active` reads zero.
        for (int index = 0; index < 4; ++index) {
            sums[index] = ((active >> index) & 1u) ? sums[index] * scales_[scale_row_(row + index)] : 0.0f;
        }
    }

  private:
    static constexpr dim_t kRun = 16;

    // `reduce` is the one summation order: both paths use it.
    static FTT_DEVICE_INLINE float reduce(const float (&p)[kRun]) {
        float a[4];
        float b[4];
        float c[4];
        for (int j = 0; j < 4; ++j) {
            a[j] = p[j] + p[j + 4];
            b[j] = p[j + 8] + p[j + 12];
            c[j] = a[j] + b[j];
        }
        return (c[0] + c[2]) + (c[1] + c[3]);
    }

    FTT_DEVICE_INLINE dim_t byte_at(dim_t row, dim_t k) const {
        return weight_at_(row, k);
    }

    FTT_DEVICE_INLINE float scalar_run(dim_t row, dim_t begin, dim_t end) const {
        float p[kRun] = {};
        for (dim_t k = begin; k < end; ++k) {
            if (!source_active_redundant_ && !source_active_(k)) {
                continue;
            }
            p[k - begin] = to_float(source_[source_at_(k)]) *
                           static_cast<float>(weight_[byte_at(row, k)]);
        }
        return reduce(p);
    }

    FTT_DEVICE_INLINE void scalar_runs(dim_t row, unsigned active, dim_t begin, dim_t end,
                                       float *sums) const {
        for (int index = 0; index < 4; ++index) {
            if ((active >> index) & 1u) {
                sums[index] += scalar_run(row + index, begin, end);
            }
        }
    }

    // A whole k run, every source element active, the source run contiguous
    // and the four rows' 16-byte runs contiguous.
    FTT_DEVICE_INLINE bool regular(dim_t row, dim_t base, dim_t end) const {
        if (base + kRun != end) {
            return false;
        }
        if (!source_active_redundant_) {
            for (dim_t k = base; k < end; ++k) {
                if (!source_active_(k)) {
                    return false;
                }
            }
        }
        if (source_at_(base + kRun - 1) != source_at_(base) + kRun - 1) {
            return false;
        }
        const dim_t first = byte_at(row, base);
        for (dim_t index = 1; index < 4; ++index) {
            if (byte_at(row + index, base) != first + index * kRun) {
                return false;
            }
        }
        return true;
    }

    static FTT_DEVICE_INLINE bool vectorized() {
#if defined(__ARM_NEON)
        return true;
#else
        return false;
#endif
    }

#if defined(__ARM_NEON)
    static FTT_DEVICE_INLINE float32x4_t widen(uint16x4_t halves) {
        return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(halves), 16));
    }

    // Row `Row` lands in lane `Row`. `products` covers k [4 Row, 4 Row + 4), so
    // the vertical adds below are exactly `reduce`.
    template <int Row>
    static FTT_DEVICE_INLINE float32x4_t one_row(const signed char *bytes,
                                                 const float32x4_t (&x)[4]) {
        const int8x16_t packed = vld1q_s8(bytes);
        const int16x8_t low = vmovl_s8(vget_low_s8(packed));
        const int16x8_t high = vmovl_high_s8(packed);
        const float32x4_t products[4] = {
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(low))), x[0]),
            vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(low)), x[1]),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(high))), x[2]),
            vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(high)), x[3]),
        };
        const float32x4_t c = vaddq_f32(vaddq_f32(products[0], products[1]),
                                       vaddq_f32(products[2], products[3]));
        const float32x2_t d = vadd_f32(vget_low_f32(c), vget_high_f32(c));
        return vsetq_lane_f32(vget_lane_f32(d, 0) + vget_lane_f32(d, 1),
                              vdupq_n_f32(0.0f), Row);
    }

    FTT_DEVICE_INLINE void accumulate(dim_t row, dim_t base, float *sums) const {
        const unsigned short *source =
            reinterpret_cast<const unsigned short *>(source_ + source_at_(base));
        const uint16x8_t first = vld1q_u16(source);
        const uint16x8_t second = vld1q_u16(source + 8);
        const float32x4_t x[4] = {widen(vget_low_u16(first)), widen(vget_high_u16(first)),
                                   widen(vget_low_u16(second)), widen(vget_high_u16(second))};
        const signed char *bytes[4];
        for (dim_t index = 0; index < 4; ++index) {
            bytes[index] = weight_ + byte_at(row + index, base);
        }
        const float32x4_t runs = vaddq_f32(
            vaddq_f32(one_row<0>(bytes[0], x), one_row<1>(bytes[1], x)),
            vaddq_f32(one_row<2>(bytes[2], x), one_row<3>(bytes[3], x)));
        vst1q_f32(sums, vaddq_f32(vld1q_f32(sums), runs));
    }
#else
    FTT_DEVICE_INLINE void accumulate(dim_t, dim_t, float *) const {}
#endif

    const signed char *weight_;
    const bfloat16_t *source_;
    const float *scales_;
    TWeightAt weight_at_;
    TSourceAt source_at_;
    TSourceActive source_active_;
    bool source_active_redundant_;
    TScaleRow scale_row_;
};

} // namespace cpu_detail
} // namespace ftt
