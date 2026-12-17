/* Copyright 2025- FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "vector_ops.h"
#include "compiler_defs.h"
#include <type_traits>

#if defined(FTT_ARCH_CPU) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(FTT_ARCH_CPU) && defined(__ARM_FEATURE_SVE) \
    && (defined(__ARM_FEATURE_SVEBF16) || defined(__ARM_FEATURE_SVE_BF16)) \
    && !defined(FTT_CPU_NO_SVE_DOT)
// The two spellings: clang <= 16 writes `__ARM_FEATURE_SVE_BF16`, the ACLE
// form later compilers and GCC use is `__ARM_FEATURE_SVEBF16`.
#include <arm_sve.h>
#define FTT_CPU_SVE_DOT 1
#endif

// Arch-neutral scalar math and dtype conversion.
//
// Arch-specific overrides belong in `arch/<name>/primitive_ops.h`; this header
// holds the forms every arch can share.  Conversions are explicit because the
// Qwen3 decode path stores bf16 and accumulates in fp32, and silent promotion
// is how reduction-order bugs get introduced.

namespace ftt {

FTT_DEVICE_INLINE float to_float(float value) { return value; }

// Integer and narrow-float loads reach generated kernels as indices, masks and
// quantized payloads. A template rather than one overload per type: the
// generated code names the destination type nowhere, it relies on the loaded
// pointer's own element type.
template <class T> FTT_DEVICE_INLINE float to_float(T value) {
    return static_cast<float>(value);
}

FTT_DEVICE_INLINE float to_float(bfloat16_t value) {
#if defined(FTT_ARCH_NVIDIA)
    return __bfloat162float(value);
#elif defined(FTT_DEVICE_PASS)
    return static_cast<float>(value);
#else
    // Host path: widen the stored bits.  bf16 is the top 16 bits of fp32.
    unsigned int bits = static_cast<unsigned int>(value.bits) << 16;
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

FTT_DEVICE_INLINE bfloat16_t to_bfloat16(float value) {
#if defined(FTT_ARCH_NVIDIA)
    return __float2bfloat16_rn(value);
#elif defined(FTT_DEVICE_PASS)
    return static_cast<bfloat16_t>(value);
#else
    unsigned int bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    // Round-to-nearest-even on the discarded low half.
    const unsigned int rounded =
        bits + 0x7fffu + ((bits >> 16) & 1u);
    return bfloat16_t{static_cast<unsigned short>(rounded >> 16)};
#endif
}

FTT_DEVICE_INLINE float rsqrt(float value) {
#if defined(FTT_DEVICE_PASS)
    return __frsqrt_rn(value);
#else
    return 1.0f / __builtin_sqrtf(value);
#endif
}

FTT_DEVICE_INLINE float silu(float value) {
#if defined(FTT_DEVICE_PASS)
    return value / (1.0f + __expf(-value));
#else
    return value / (1.0f + __builtin_expf(-value));
#endif
}

// Store-side conversion.  Generated kernels compute in fp32 and store into a
// buffer whose element type the buffer plan fixed; `store_as` lets the
// generated line name the destination through the pointer it already has
// rather than repeating the dtype.
//
//     destination[offset] = ftt::store_as(destination, value);
//
// The bf16 specialization goes through `to_bfloat16` so the rounding stays
// round-to-nearest-even rather than whatever a C++ narrowing cast would do.
template <class T> FTT_DEVICE_INLINE T store_as(const T *, float value) {
    return static_cast<T>(value);
}

FTT_DEVICE_INLINE bfloat16_t store_as(const bfloat16_t *, float value) {
    return to_bfloat16(value);
}

// Integer counterpart of `store_as`: narrow an index/length computed in
// `dim_t` to the destination buffer's own integer type, named through the
// pointer.
//
//     destination[offset] = ftt::store_index(destination, value);
//
// `decltype(destination[0])` would be the obvious spelling, but subscripting
// yields a *reference* type, so a `static_cast` to it binds a reference
// instead of converting. Going through the pointer's element type avoids that.
template <class T, class TValue>
FTT_DEVICE_INLINE T store_index(const T *, TValue value) {
    return static_cast<T>(value);
}

FTT_DEVICE_INLINE float sigmoid(float value) {
#if defined(FTT_DEVICE_PASS)
    return 1.0f / (1.0f + __expf(-value));
#else
    return 1.0f / (1.0f + __builtin_expf(-value));
#endif
}

FTT_DEVICE_INLINE float exp(float value) {
#if defined(FTT_DEVICE_PASS)
    return __expf(value);
#else
    return __builtin_expf(value);
#endif
}

FTT_DEVICE_INLINE float log(float value) {
#if defined(FTT_DEVICE_PASS)
    return __logf(value);
#else
    return __builtin_logf(value);
#endif
}

FTT_DEVICE_INLINE float fast_rotary_inverse_frequency(float theta, float exponent) {
    // The CPU evaluator's scalar-base power is not the exp/log expansion.
#if defined(FTT_ARCH_CPU)
    return __builtin_powf(theta, -exponent);
#else
    return exp(-exponent * log(theta));
#endif
}

FTT_DEVICE_INLINE float cpu_bf16_flush_denormal(float value) {
    unsigned int bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0u) {
        bits &= 0x80000000u;
        __builtin_memcpy(&value, &bits, sizeof(value));
    }
    return value;
}

FTT_DEVICE_INLINE float cpu_bf16_from_bits(unsigned int bits) {
    float value;
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}

FTT_DEVICE_INLINE float cpu_bf16_round_to_odd(double sum, double error) {
    constexpr double max_float = 0x1.fffffep+127;
    constexpr double overflow = 0x1p+128;
    constexpr double min_normal = 0x1p-126;
    if (sum >= overflow || sum <= -overflow) {
        if (sum == overflow && error < 0.0) {
            return cpu_bf16_from_bits(0x7f7fffffu);
        }
        if (sum == -overflow && error > 0.0) {
            return cpu_bf16_from_bits(0xff7fffffu);
        }
        return cpu_bf16_from_bits(sum < 0.0 ? 0xff800000u : 0x7f800000u);
    }
    if (sum > max_float) {
        return cpu_bf16_from_bits(0x7f7fffffu);
    }
    if (sum < -max_float) {
        return cpu_bf16_from_bits(0xff7fffffu);
    }
    if ((sum > -min_normal && sum < min_normal)
        || (sum == min_normal && error < 0.0)
        || (sum == -min_normal && error > 0.0)) {
        const bool negative = sum != 0.0 ? sum < 0.0 : error < 0.0;
        return cpu_bf16_from_bits(negative ? 0x80000000u : 0u);
    }
    float nearest = static_cast<float>(sum);
    const double delta = (sum - static_cast<double>(nearest)) + error;
    if (delta != 0.0) {
        unsigned int bits;
        __builtin_memcpy(&bits, &nearest, sizeof(bits));
        if ((bits & 1u) == 0u) {
            const bool increment = (delta > 0.0) != ((bits >> 31) != 0u);
            bits += increment ? 1u : -1u;
            __builtin_memcpy(&nearest, &bits, sizeof(nearest));
        }
    }
    return nearest;
}

FTT_DEVICE_INLINE float cpu_bf16_add_rno(float left, float right) {
    left = cpu_bf16_flush_denormal(left);
    right = cpu_bf16_flush_denormal(right);
    unsigned int left_bits;
    unsigned int right_bits;
    __builtin_memcpy(&left_bits, &left, sizeof(left_bits));
    __builtin_memcpy(&right_bits, &right, sizeof(right_bits));
    const bool left_nan = (left_bits & 0x7f800000u) == 0x7f800000u
        && (left_bits & 0x007fffffu) != 0u;
    const bool right_nan = (right_bits & 0x7f800000u) == 0x7f800000u
        && (right_bits & 0x007fffffu) != 0u;
    if (left_nan || right_nan) {
        return cpu_bf16_from_bits(0x7fc00000u);
    }
    const bool left_inf = (left_bits & 0x7fffffffu) == 0x7f800000u;
    const bool right_inf = (right_bits & 0x7fffffffu) == 0x7f800000u;
    if (left_inf || right_inf) {
        if (left_inf && right_inf && ((left_bits ^ right_bits) & 0x80000000u)) {
            return cpu_bf16_from_bits(0x7fc00000u);
        }
        return left_inf ? left : right;
    }
    const bool left_zero = (left_bits & 0x7fffffffu) == 0u;
    const bool right_zero = (right_bits & 0x7fffffffu) == 0u;
    if (left_zero && right_zero) {
        return cpu_bf16_from_bits((left_bits & right_bits) & 0x80000000u);
    }
    const double left_double = static_cast<double>(left);
    const double right_double = static_cast<double>(right);
    const double sum = left_double + right_double;
    const double right_virtual = sum - left_double;
    const double error = (left_double - (sum - right_virtual))
        + (right_double - right_virtual);
    if (sum == 0.0 && error == 0.0) {
        return 0.0f;
    }
    return cpu_bf16_round_to_odd(sum, error);
}

FTT_DEVICE_INLINE float cpu_bf16_mul_rno(float left, float right) {
    left = cpu_bf16_flush_denormal(left);
    right = cpu_bf16_flush_denormal(right);
    unsigned int left_bits;
    unsigned int right_bits;
    __builtin_memcpy(&left_bits, &left, sizeof(left_bits));
    __builtin_memcpy(&right_bits, &right, sizeof(right_bits));
    const bool left_nan = (left_bits & 0x7f800000u) == 0x7f800000u
        && (left_bits & 0x007fffffu) != 0u;
    const bool right_nan = (right_bits & 0x7f800000u) == 0x7f800000u
        && (right_bits & 0x007fffffu) != 0u;
    if (left_nan || right_nan) {
        return cpu_bf16_from_bits(0x7fc00000u);
    }
    const unsigned int sign = (left_bits ^ right_bits) & 0x80000000u;
    const bool left_inf = (left_bits & 0x7fffffffu) == 0x7f800000u;
    const bool right_inf = (right_bits & 0x7fffffffu) == 0x7f800000u;
    const bool left_zero = (left_bits & 0x7fffffffu) == 0u;
    const bool right_zero = (right_bits & 0x7fffffffu) == 0u;
    if ((left_inf && right_zero) || (right_inf && left_zero)) {
        return cpu_bf16_from_bits(0x7fc00000u);
    }
    if (left_inf || right_inf) {
        return cpu_bf16_from_bits(sign | 0x7f800000u);
    }
    if (left_zero || right_zero) {
        return cpu_bf16_from_bits(sign);
    }
    return cpu_bf16_round_to_odd(left * static_cast<double>(right), 0.0);
}

FTT_DEVICE_INLINE float cpu_bf16_dot_pair_rno(float accumulator,
                                               float product0, float product1) {
    // With FPCR.EBF=0, BFDOT rounds the pair sum before the accumulator add.
    const float pair = cpu_bf16_add_rno(product0, product1);
    return cpu_bf16_add_rno(accumulator, pair);
}

FTT_DEVICE_INLINE float sqrt(float value) { return __builtin_sqrtf(value); }

// Match ARM PyTorch's FP32 cascade sum, including its vector and scalar tails.
// clang 14 ranks the deduced template above the `const T *` overload for a
// non-const pointer argument, so pointers are excluded here.
template <class TValueAt,
          class = std::enable_if_t<!std::is_pointer_v<TValueAt>>>
FTT_DEVICE_INLINE float cpu_cascade_sum_squares(long long size,
                                                TValueAt value_at) {
    if (size < 4) {
        float sum = 0.0f;
        for (long long index = 0; index < size; ++index) {
            const float value = value_at(index);
            const volatile float product = value * value;
            sum += product;
        }
        return sum;
    }

    constexpr int rows = 8;
    constexpr int lanes = 4;
    constexpr int levels = 4;
    float partials[levels][rows][lanes] = {};
    const long long vector_count = size / lanes;
    const long long group_count = vector_count / rows;
    int ceil_log2 = 0;
    while ((1LL << ceil_log2) < group_count) {
        ++ceil_log2;
    }
    const int level_power = ceil_log2 / levels > 4 ? ceil_log2 / levels : 4;
    const long long level_step = 1LL << level_power;
    const long long level_mask = level_step - 1;
    long long group = 0;
    for (; group + level_step <= group_count;) {
        for (long long step = 0; step < level_step; ++step, ++group) {
            for (int row = 0; row < rows; ++row) {
                for (int lane = 0; lane < lanes; ++lane) {
                    const float value = value_at((group * rows + row) * lanes + lane);
                    const volatile float product = value * value;
                    partials[0][row][lane] += product;
                }
            }
        }
        for (int level = 1; level < levels; ++level) {
            for (int row = 0; row < rows; ++row) {
                for (int lane = 0; lane < lanes; ++lane) {
                    partials[level][row][lane] += partials[level - 1][row][lane];
                    partials[level - 1][row][lane] = 0.0f;
                }
            }
            const long long mask = level_mask << (level * level_power);
            if ((group & mask) != 0) {
                break;
            }
        }
    }
    for (; group < group_count; ++group) {
        for (int row = 0; row < rows; ++row) {
            for (int lane = 0; lane < lanes; ++lane) {
                const float value = value_at((group * rows + row) * lanes + lane);
                const volatile float product = value * value;
                partials[0][row][lane] += product;
            }
        }
    }
    for (int level = 1; level < levels; ++level) {
        for (int row = 0; row < rows; ++row) {
            for (int lane = 0; lane < lanes; ++lane) {
                partials[0][row][lane] += partials[level][row][lane];
            }
        }
    }

    long long vector = group_count * rows;
    for (; vector + 2 <= vector_count; vector += 2) {
        for (int row = 0; row < 2; ++row) {
            for (int lane = 0; lane < lanes; ++lane) {
                const float value = value_at((vector + row) * lanes + lane);
                const volatile float product = value * value;
                partials[0][row][lane] += product;
            }
        }
    }
    for (int row = 2; row < rows; row += 2) {
        for (int lane = 0; lane < lanes; ++lane) {
            partials[0][0][lane] += partials[0][row][lane];
            partials[0][1][lane] += partials[0][row + 1][lane];
        }
    }

    float sum = 0.0f;
    for (long long index = vector * lanes; index < size; ++index) {
        const float value = value_at(index);
        const volatile float product = value * value;
        sum += product;
    }
    for (int row = 0; row < 2; ++row) {
        for (int lane = 0; lane < lanes; ++lane) {
            sum += partials[0][row][lane];
        }
    }
    return sum;
}

// Row-parallel, bit-identical form of the cascade above for team execution.
// The eight cascade rows are independent chains of adds, so each team thread
// accumulates its rows with the same per-lane operations in the same order;
// cpu_cascade_fold_squares then reproduces the serial fold over the 32
// partials. Only one kernel is active per launch, so one shared scratch is
// safe.
inline float cascade_row_scratch[8][4] = {};

template <class TValueAt,
          class = std::enable_if_t<!std::is_pointer_v<TValueAt>>>
FTT_DEVICE_INLINE void cpu_cascade_row_partials(long long size,
                                                TValueAt value_at,
                                                int row) {
    if (size < 4) {
        return;
    }
    constexpr int rows = 8;
    constexpr int lanes = 4;
    constexpr int levels = 4;
    float partials[levels][lanes] = {};
    const long long vector_count = size / lanes;
    const long long group_count = vector_count / rows;
    int ceil_log2 = 0;
    while ((1LL << ceil_log2) < group_count) {
        ++ceil_log2;
    }
    const int level_power = ceil_log2 / levels > 4 ? ceil_log2 / levels : 4;
    const long long level_step = 1LL << level_power;
    const long long level_mask = level_step - 1;
    long long group = 0;
    for (; group + level_step <= group_count;) {
        for (long long step = 0; step < level_step; ++step, ++group) {
            for (int lane = 0; lane < lanes; ++lane) {
                const float value =
                    value_at((group * rows + row) * lanes + lane);
                const volatile float product = value * value;
                partials[0][lane] += product;
            }
        }
        for (int level = 1; level < levels; ++level) {
            for (int lane = 0; lane < lanes; ++lane) {
                partials[level][lane] += partials[level - 1][lane];
                partials[level - 1][lane] = 0.0f;
            }
            const long long mask = level_mask << (level * level_power);
            if ((group & mask) != 0) {
                break;
            }
        }
    }
    for (; group < group_count; ++group) {
        for (int lane = 0; lane < lanes; ++lane) {
            const float value = value_at((group * rows + row) * lanes + lane);
            const volatile float product = value * value;
            partials[0][lane] += product;
        }
    }
    for (int level = 1; level < levels; ++level) {
        for (int lane = 0; lane < lanes; ++lane) {
            partials[0][lane] += partials[level][lane];
        }
    }

    long long vector = group_count * rows;
    if (row < 2) {
        for (; vector + 2 <= vector_count; vector += 2) {
            for (int lane = 0; lane < lanes; ++lane) {
                const float value = value_at((vector + row) * lanes + lane);
                const volatile float product = value * value;
                partials[0][lane] += product;
            }
        }
    }
    for (int lane = 0; lane < lanes; ++lane) {
        cascade_row_scratch[row][lane] = partials[0][lane];
    }
}

// Requires cascade_row_scratch to be filled by cpu_cascade_row_partials for
// every row of the team; every caller computes the same bit-identical sum.
template <class TValueAt,
          class = std::enable_if_t<!std::is_pointer_v<TValueAt>>>
FTT_DEVICE_INLINE float cpu_cascade_fold_squares(long long size,
                                                 TValueAt value_at) {
    if (size < 4) {
        float sum = 0.0f;
        for (long long index = 0; index < size; ++index) {
            const float value = value_at(index);
            const volatile float product = value * value;
            sum += product;
        }
        return sum;
    }
    constexpr int rows = 8;
    constexpr int lanes = 4;
    float partial_zero[lanes];
    float partial_one[lanes];
    for (int lane = 0; lane < lanes; ++lane) {
        partial_zero[lane] = cascade_row_scratch[0][lane];
        partial_one[lane] = cascade_row_scratch[1][lane];
    }
    for (int row = 2; row < rows; row += 2) {
        for (int lane = 0; lane < lanes; ++lane) {
            partial_zero[lane] += cascade_row_scratch[row][lane];
            partial_one[lane] += cascade_row_scratch[row + 1][lane];
        }
    }

    const long long vector_count = size / lanes;
    const long long group_count = vector_count / rows;
    long long vector = group_count * rows;
    for (; vector + 2 <= vector_count; vector += 2) {
    }
    float sum = 0.0f;
    for (long long index = vector * lanes; index < size; ++index) {
        const float value = value_at(index);
        const volatile float product = value * value;
        sum += product;
    }
    for (int lane = 0; lane < lanes; ++lane) {
        sum += partial_zero[lane];
    }
    for (int lane = 0; lane < lanes; ++lane) {
        sum += partial_one[lane];
    }
    return sum;
}

#if defined(FTT_ARCH_CPU)
// The same cascade over one contiguous bf16 row. Under NEON each of the 32
// accumulators is a lane of eight vectors, so every lane still adds the same
// values in the same order and the result is bit-identical to the generic
// form.
#if defined(__ARM_NEON)
FTT_DEVICE_INLINE float cpu_cascade_sum_squares(long long size,
                                                const bfloat16_t *values) {
    if (size < 4) {
        float sum = 0.0f;
        for (long long index = 0; index < size; ++index) {
            const float value = to_float(values[index]);
            const volatile float product = value * value;
            sum += product;
        }
        return sum;
    }

    constexpr int rows = 8;
    constexpr int lanes = 4;
    constexpr int levels = 4;
    const float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t partials[levels][rows];
    for (int level = 0; level < levels; ++level) {
        for (int row = 0; row < rows; ++row) {
            partials[level][row] = zero;
        }
    }
    const long long vector_count = size / lanes;
    const long long group_count = vector_count / rows;
    int ceil_log2 = 0;
    while ((1LL << ceil_log2) < group_count) {
        ++ceil_log2;
    }
    const int level_power = ceil_log2 / levels > 4 ? ceil_log2 / levels : 4;
    const long long level_step = 1LL << level_power;
    const long long level_mask = level_step - 1;
    const auto square_at = [&](long long vector) {
        const uint32x4_t bits = vshll_n_u16(
            vld1_u16(reinterpret_cast<const unsigned short *>(values + vector * lanes)), 16);
        const float32x4_t value = vreinterpretq_f32_u32(bits);
        return vmulq_f32(value, value);
    };
    const auto square_row = [&](int row, long long vector) {
        partials[0][row] = vaddq_f32(partials[0][row], square_at(vector));
    };
    long long group = 0;
    for (; group + level_step <= group_count;) {
        for (long long step = 0; step < level_step; ++step, ++group) {
            for (int row = 0; row < rows; ++row) {
                square_row(row, group * rows + row);
            }
        }
        for (int level = 1; level < levels; ++level) {
            for (int row = 0; row < rows; ++row) {
                partials[level][row] = vaddq_f32(partials[level][row], partials[level - 1][row]);
                partials[level - 1][row] = zero;
            }
            const long long mask = level_mask << (level * level_power);
            if ((group & mask) != 0) {
                break;
            }
        }
    }
    for (; group < group_count; ++group) {
        for (int row = 0; row < rows; ++row) {
            square_row(row, group * rows + row);
        }
    }
    for (int level = 1; level < levels; ++level) {
        for (int row = 0; row < rows; ++row) {
            partials[0][row] = vaddq_f32(partials[0][row], partials[level][row]);
        }
    }

    long long vector = group_count * rows;
    for (; vector + 2 <= vector_count; vector += 2) {
        square_row(0, vector);
        square_row(1, vector + 1);
    }
    for (int row = 2; row < rows; row += 2) {
        partials[0][0] = vaddq_f32(partials[0][0], partials[0][row]);
        partials[0][1] = vaddq_f32(partials[0][1], partials[0][row + 1]);
    }

    float sum = 0.0f;
    for (long long index = vector * lanes; index < size; ++index) {
        const float value = to_float(values[index]);
        const volatile float product = value * value;
        sum += product;
    }
    float first[2][lanes];
    vst1q_f32(first[0], partials[0][0]);
    vst1q_f32(first[1], partials[0][1]);
    for (int row = 0; row < 2; ++row) {
        for (int lane = 0; lane < lanes; ++lane) {
            sum += first[row][lane];
        }
    }
    return sum;
}
// NEON pointer form of the row-parallel cascade; bit-identical to the
// template forms above.
FTT_DEVICE_INLINE void cpu_cascade_row_partials(long long size,
                                                const bfloat16_t *values,
                                                int row) {
    if (size < 4) {
        return;
    }
    constexpr int rows = 8;
    constexpr int lanes = 4;
    constexpr int levels = 4;
    const float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t partials[levels];
    for (int level = 0; level < levels; ++level) {
        partials[level] = zero;
    }
    const long long vector_count = size / lanes;
    const long long group_count = vector_count / rows;
    int ceil_log2 = 0;
    while ((1LL << ceil_log2) < group_count) {
        ++ceil_log2;
    }
    const int level_power = ceil_log2 / levels > 4 ? ceil_log2 / levels : 4;
    const long long level_step = 1LL << level_power;
    const long long level_mask = level_step - 1;
    const auto square_at = [&](long long vector) {
        const uint32x4_t bits = vshll_n_u16(
            vld1_u16(reinterpret_cast<const unsigned short *>(values + vector * lanes)), 16);
        const float32x4_t value = vreinterpretq_f32_u32(bits);
        return vmulq_f32(value, value);
    };
    long long group = 0;
    for (; group + level_step <= group_count;) {
        for (long long step = 0; step < level_step; ++step, ++group) {
            partials[0] = vaddq_f32(partials[0], square_at(group * rows + row));
        }
        for (int level = 1; level < levels; ++level) {
            partials[level] = vaddq_f32(partials[level], partials[level - 1]);
            partials[level - 1] = zero;
            const long long mask = level_mask << (level * level_power);
            if ((group & mask) != 0) {
                break;
            }
        }
    }
    for (; group < group_count; ++group) {
        partials[0] = vaddq_f32(partials[0], square_at(group * rows + row));
    }
    for (int level = 1; level < levels; ++level) {
        partials[0] = vaddq_f32(partials[0], partials[level]);
    }

    long long vector = group_count * rows;
    if (row < 2) {
        for (; vector + 2 <= vector_count; vector += 2) {
            partials[0] = vaddq_f32(
                partials[0], square_at(row == 0 ? vector : vector + 1));
        }
    }
    vst1q_f32(cascade_row_scratch[row], partials[0]);
}

// Requires cascade_row_scratch to be filled by cpu_cascade_row_partials for
// every row of the team; every caller computes the same bit-identical sum.
FTT_DEVICE_INLINE float cpu_cascade_fold_squares(long long size,
                                                 const bfloat16_t *values) {
    if (size < 4) {
        float sum = 0.0f;
        for (long long index = 0; index < size; ++index) {
            const float value = to_float(values[index]);
            const volatile float product = value * value;
            sum += product;
        }
        return sum;
    }
    constexpr int rows = 8;
    constexpr int lanes = 4;
    float32x4_t partial_zero = vld1q_f32(cascade_row_scratch[0]);
    float32x4_t partial_one = vld1q_f32(cascade_row_scratch[1]);
    for (int row = 2; row < rows; row += 2) {
        partial_zero = vaddq_f32(partial_zero, vld1q_f32(cascade_row_scratch[row]));
        partial_one = vaddq_f32(partial_one, vld1q_f32(cascade_row_scratch[row + 1]));
    }

    const long long vector_count = size / lanes;
    const long long group_count = vector_count / rows;
    long long vector = group_count * rows;
    for (; vector + 2 <= vector_count; vector += 2) {
    }
    float sum = 0.0f;
    for (long long index = vector * lanes; index < size; ++index) {
        const float value = to_float(values[index]);
        const volatile float product = value * value;
        sum += product;
    }
    float first[2][lanes];
    vst1q_f32(first[0], partial_zero);
    vst1q_f32(first[1], partial_one);
    for (int row = 0; row < 2; ++row) {
        for (int lane = 0; lane < lanes; ++lane) {
            sum += first[row][lane];
        }
    }
    return sum;
}
#else
FTT_DEVICE_INLINE float cpu_cascade_sum_squares(long long size,
                                                const bfloat16_t *values) {
    return cpu_cascade_sum_squares(size, [&](long long index) {
        return to_float(values[index]);
    });
}
#endif
#endif

// The index/predicate algebra the generated kernels inherit from the shared
// TIR renderers reaches these through `codegen/cpp/expressions.py`.  They are
// templates so an index expression keeps its own integer type rather than
// silently widening or narrowing through a fixed signature.
template <class T, detail::enable_if_t<!is_fixed_dim_v<T> && !is_vector_v<T>, int> = 0> FTT_DEVICE_INLINE T max(T left, T right) {
    return left < right ? right : left;
}

template <class T, detail::enable_if_t<!is_fixed_dim_v<T> && !is_vector_v<T>, int> = 0> FTT_DEVICE_INLINE T min(T left, T right) {
    return right < left ? right : left;
}

template <class T, detail::enable_if_t<!is_vector_v<T>, int> = 0> FTT_DEVICE_INLINE T abs(T value) {
    return value < T(0) ? static_cast<T>(-value) : value;
}

// Ceiling division over non-negative operands, matching `tl.cdiv`.
template <class T> FTT_DEVICE_INLINE T cdiv(T value, T divisor) {
    return (value + divisor - T(1)) / divisor;
}

FTT_DEVICE_INLINE long long llrint(float value) {
    return static_cast<long long>(__builtin_rintf(value));
}

// Wide load of a contiguous run of elements.
//
// A packed GEMV weight stores `Count` consecutive K values for one N. Loading
// them one at a time issues `Count` narrow loads; loading them as a single
// 16-byte transaction is measurably faster on BI-V150 (340 vs 248 GB/s on a
// pure streaming probe, 41% vs 30% of the 819 GB/s peak).
//
// `run_t` is deliberately not a vector type with arithmetic: generated kernels
// convert each element to fp32 and accumulate in a scalar, matching the
// Triton path's rounding. This only widens the *load*.
//
// The pointer must be 16-byte aligned, which the buffer plan guarantees for
// these packed weights (their alignment_bytes is 128 or more). An unaligned
// pointer would fault, so callers that cannot prove alignment must use the
// element-at-a-time path.
// Indexing must not go through memory. An `operator[]` that reinterprets the
// raw storage as `const T *` forces the compiler to give the vector an
// address, and inside a large kernel that becomes a real spill-and-reload:
// the wide load is still issued, then immediately re-read two bytes at a
// time, so the SASS ends up with *more* narrow loads than the scalar version
// (measured: 1829 -> 2655 `ml_lsa_load_ushort` on the Qwen3 package).
//
// Extracting from the 32-bit words with shifts keeps everything in registers.
// This is bf16-specific, which is why `at()` is specialized rather than
// generic: bf16 is the top half of an fp32, so widening is a shift, not a
// conversion.
template <int Count> struct bf16_run_t {
    static_assert(Count % 8 == 0,
                  "A wide bf16 run must be a whole number of 16-byte loads.");
    static constexpr int words = Count / 2;
    unsigned int word[words];

    FTT_DEVICE_INLINE float at(int index) const {
        const unsigned int packed = word[index >> 1];
        const unsigned int bits =
            (index & 1) ? (packed & 0xffff0000u) : (packed << 16);
        float value;
        __builtin_memcpy(&value, &bits, sizeof(value));
        return value;
    }
};

// Fused two-element dot step over a packed bf16 pair.
//
// `at()` hands back one element at a time as a scalar float, which forces the
// compiler to emit a bf16->fp32 convert per element and then a separate FMA:
// the Qwen3 megakernel showed 7653 `ml_cvt_f32_bf16` beside 6802
// `ml_fma_f32` and **zero** `ml_dot2_add_f32_bf16`. The device has a packed
// form that does two multiply-accumulates straight from bf16 pairs, which
// halves the instruction count for the same arithmetic -- and that matters
// here because this consumer is bound by issue slots, not flops.
//
// Precision is preserved exactly: the products and the accumulation happen in
// fp32, verified bit-exact against unpack-then-fp32-FMA over 256 assorted
// bf16 patterns including denormals and negatives. That contract is
// load-bearing -- an earlier attempt to form products in bf16 broke a test
// asserting rtol=0, atol=0.
//
// `word` is a packed pair already, so this is a reinterpret, not a shuffle.
template <int Count>
FTT_DEVICE_INLINE float dot2_step(const bf16_run_t<Count> &lhs,
                                  const bf16_run_t<Count> &rhs,
                                  int pair,
                                  float accumulator) {
#if defined(FTT_DEVICE_PASS) && defined(FTT_ARCH_ILUVATAR)
    return ftt::arch::bf16_pair_dot(lhs.word[pair], rhs.word[pair],
                                    accumulator);
#else
    const int index = pair * 2;
    return accumulator + lhs.at(index) * rhs.at(index)
           + lhs.at(index + 1) * rhs.at(index + 1);
#endif
}

// Whole-run dot: `accumulator + sum_i lhs[i] * rhs[i]` over all Count
// elements, products widened to fp32, accumulation in fp32.
//
// On an SVE-BF16 host each hardware vector of the run becomes one BFDOT into
// a zeroed fp32 vector accumulator, folded horizontally once per call.  The
// pair products stay exact (they are the same two bf16 widened multiplies);
// only the addition order moves -- pair sums form first and the lane order is
// a tree rather than the strictly serial chain -- so the result differs from
// the pair walk at fp32-ulp level, orders of magnitude below the bf16
// reference tolerance the end-to-end checks gate on.  Compile with
// -DFTT_CPU_NO_SVE_DOT (build.py: FLAGMEGA_CPU_SVE_DOT=0) for the
// bit-identical serial form.
//
// The fallback is exactly the ascending `dot2_step` walk the call sites used
// to spell inline, so every non-SVE build -- including the device compilers
// -- keeps today's bit-identical codegen.
template <int Count>
FTT_DEVICE_INLINE float dot_run(const bf16_run_t<Count> &lhs,
                                const bf16_run_t<Count> &rhs,
                                float accumulator) {
#if defined(FTT_CPU_SVE_DOT)
    svfloat32_t vector_accumulator = svdup_f32(0.0f);
    const __bf16 *lhs_elements =
        reinterpret_cast<const __bf16 *>(lhs.word);
    const __bf16 *rhs_elements =
        reinterpret_cast<const __bf16 *>(rhs.word);
    const int lanes = static_cast<int>(svcnth());
    for (int base = 0; base < Count; base += lanes) {
        const svbool_t active =
            svwhilelt_b16(static_cast<uint64_t>(base),
                          static_cast<uint64_t>(Count));
        vector_accumulator = svbfdot_f32(
            vector_accumulator,
            svld1_bf16(active, lhs_elements + base),
            svld1_bf16(active, rhs_elements + base));
    }
    return accumulator
           + svaddv_f32(svptrue_b32(), vector_accumulator);
#else
    float value = accumulator;
    FTT_UNROLL
    for (int pair = 0; pair < Count / 2; ++pair)
        value = dot2_step(lhs, rhs, pair, value);
    return value;
#endif
}

// Load `Count` contiguous bf16 as 16-byte transactions.
//
// This is the second half of the physical-order story. Walking the payload in
// physical order makes adjacent *threads* read adjacent bytes, which fixes
// coalescing; giving each thread a contiguous *chunk* is what lets the
// hardware issue wide loads instead of one 2-byte load per element. Measured
// over an identical 1.07 GB span: 1 element per thread per step reaches
// 95.9 GB/s, 8 elements per thread (one 16-byte load) reaches 376.1 GB/s --
// 3.9x, and the only difference is the load width.
//
// The pointer must be 16-byte aligned. The packed weights are (their run bases
// are multiples of 32 bytes), but a caller that cannot prove it must use the
// element-at-a-time path instead; an unaligned wide load faults.
template <int Count>
FTT_DEVICE_INLINE bf16_run_t<Count> load_run(const bfloat16_t *source) {
    bf16_run_t<Count> value;
    FTT_UNROLL
    for (int i = 0; i < Count / 8; ++i) {
        float4 wide = reinterpret_cast<const float4 *>(source)[i];
        __builtin_memcpy(&value.word[i * 4], &wide, sizeof(wide));
    }
    return value;
}

// One adjacent bf16 pair as a single 4-byte transaction.
//
// `dot2_step` reads `bf16_run_t::word`, and a run is a whole number of 16-byte
// loads (`Count % 8 == 0`), so it cannot express a lone pair. A walk that
// gives each thread two adjacent elements rather than eight needs this: the
// pair is already packed in memory, so the load is the whole conversion, and
// the result feeds `arch::bf16_pair_dot` directly for one instruction per two
// multiply-accumulates instead of two converts and two FMAs.
//
// The pointer must be 4-byte aligned, which an even element index gives.
//
// This is a pointer cast rather than a `__builtin_memcpy` of four bytes, which
// is not a stylistic choice: memcpy here compiles to *two* `ml_lsa_load_ushort`
// plus packing moves rather than one `ml_lsa_load_dword` on this target,
// verified on an isolated kernel holding both forms. Emitting the pair as two
// 2-byte loads defeats the entire point, and it is invisible in the generated
// C++ -- only the device assembly shows it.
FTT_DEVICE_INLINE unsigned int load_pair(const bfloat16_t *source) {
    return *reinterpret_cast<const unsigned int *>(source);
}

// Two multiply-accumulates from a pair of packed bf16 pairs.
//
// The same arithmetic and the same rounding as `dot2_step`, for callers
// holding bare packed words rather than a `bf16_run_t`.
FTT_DEVICE_INLINE float pair_dot_step(unsigned int lhs, unsigned int rhs,
                                      float accumulator) {
#if defined(FTT_DEVICE_PASS) && defined(FTT_ARCH_ILUVATAR)
    return ftt::arch::bf16_pair_dot(lhs, rhs, accumulator);
#else
    bf16_run_t<8> l{}, r{};
    l.word[0] = lhs;
    r.word[0] = rhs;
    return accumulator + l.at(0) * r.at(0) + l.at(1) * r.at(1);
#endif
}

// Same run, loaded as 4-byte transactions instead of one 16-byte transaction.
//
// Load *width* and loads *in flight* are separate knobs on this device and
// pull in opposite directions: a 128-bit load is capped near one instruction
// per cycle per MP (~46% of the 819 GB/s per-die peak) while 32-bit loads
// reach ~82%, because four of them issue in the same window. One `load_run`
// is a single in-flight transaction where this is four, at four times the
// issue slots.
//
// Measured on the Qwen3 decode package: **exactly neutral**, 10.380 vs
// 10.378 ms/token. The width advantage is real on a streaming probe but does
// not reach this kernel, whose grid-barrier megakernel is pinned to 16 CTAs
// (1 per MP) -- the regime where the vendor's own analysis has 128-bit loads
// ahead. Kept because it costs nothing and the ordering inverts with
// occupancy, so a higher-occupancy caller may want it; selected by
// `FLAGMEGA_CPP_NARROW_LOADS`, off by default.
//
// Alignment requirement is 4 bytes rather than 16, so this also covers runs
// whose base the buffer plan only aligns to a payload boundary.
template <int Count>
FTT_DEVICE_INLINE bf16_run_t<Count> load_run_narrow(const bfloat16_t *source) {
    bf16_run_t<Count> value;
    const unsigned int *words =
        reinterpret_cast<const unsigned int *>(source);
    FTT_UNROLL
    for (int i = 0; i < Count / 2; ++i) {
        value.word[i] = words[i];
    }
    return value;
}

// Argmax reduction step, matching `torch.argmax` exactly.
//
// Three rules, all of which the generated kernels depend on:
//   * NaN precedes every numeric value.
//   * A tie -- including two NaNs and two equal infinities -- selects the
//     lower *logical* index, not the lower owner id. A distributed argmax
//     merges partials in owner order, so breaking ties by arrival order would
//     make the result depend on the mesh layout.
//   * `best` is updated in place so a caller can fold a sequence of
//     candidates without naming an accumulator type.
// `TCandidate` is separate from `TIndex` so a candidate index of a different
// integer width (an `int` partial read beside a `dim_t` accumulator) converts
// at the call rather than failing to deduce.
template <class TIndex, class TCandidate>
FTT_DEVICE_INLINE void argmax_combine(float &best, TIndex &best_index,
                                      float value, TCandidate candidate) {
    const TIndex index = static_cast<TIndex>(candidate);
    const bool best_nan = best != best;
    const bool value_nan = value != value;
    const bool tied = (best == value) || (best_nan && value_nan);
    const bool keep_best = (best_nan && !value_nan)
                           || (!value_nan && best > value)
                           || (tied && best_index < index);
    if (!keep_best) {
        best = value;
        best_index = index;
    }
}

} // namespace ftt
