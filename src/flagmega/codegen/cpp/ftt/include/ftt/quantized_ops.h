/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "ftt.h"
#include <cstdlib>
#include <cstring>
#include <type_traits>

// Q4_0/Q4_1/Q6_K rows decode in NEON vectors on an ARM host. Every weight
// and product rounds exactly as the scalar loop does (multiply, then add);
// only the summation order changes, so the formats under the ordered
// bit-exact contract (IQ4_XS, Q4_K) stay scalar.
#if defined(__ARM_NEON) && !defined(FTT_DEVICE_PASS)
#define FTT_QUANTIZED_NEON 1
#include <arm_neon.h>
#endif

// An opt-in CPU build quantizes each activation row to int8 in 32-element
// blocks (the GGML q8_0 scheme) and accumulates exact int32 products. It is
// the llama.cpp numerics, not the fp32 reference.
#if defined(FTT_CPU_INT8_ACTIVATIONS) && defined(FTT_QUANTIZED_NEON)
#define FTT_QUANTIZED_INT8 1
#include <vector>
#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

// The artifact's rdata lives in a 19 GiB file mapping, so a 2 MiB page stride
// never forms and every 4 KiB page costs a TLB walk that the hardware
// prefetcher cannot trigger ahead of use. Board measurement (2026-12-01,
// O6N): the same MoE access pattern streams at ~41 GB/s from anonymous THP
// memory but only ~25 GB/s from a file mapping; one prefetch issued ~8 KiB
// ahead recovers the full 41 GB/s. The walks are issued every 1 KiB of row
// progress, far ahead of the 4 KiB boundaries; PRFM faults are ignored by
// the architecture, so overshooting a row end is safe.
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(FTT_DEVICE_PASS)
#define FTT_CPU_PREFETCH 1
#ifndef FTT_CPU_PREFETCH_BYTES
#define FTT_CPU_PREFETCH_BYTES 8192
#endif
#define FTT_PF(addr) __builtin_prefetch((addr), 0, 1)
#else
#define FTT_PF(addr) ((void)0)
#endif

// Native GGML super-blocks remain bytes in the checkpoint and runtime ABI.
// Read little-endian fields explicitly: rows are only two-byte aligned and
// this implementation also serves host-side numerical regression tests.
namespace ftt {
namespace quantized {

enum class encoding { iq4_xs, q4_k, q4_0, q4_1, q5_0, q6_k, q8_0 };

FTT_DEVICE_INLINE unsigned int load_u16(const unsigned char *p) {
    return static_cast<unsigned int>(p[0]) |
           (static_cast<unsigned int>(p[1]) << 8);
}

FTT_DEVICE_INLINE float load_f16(const unsigned char *p) {
    const unsigned int half = load_u16(p);
    const unsigned int sign = (half & 0x8000u) << 16;
    unsigned int exponent = (half >> 10) & 31u;
    unsigned int mantissa = half & 1023u;
    unsigned int bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 113;
            while ((mantissa & 1024u) == 0) {
                mantissa <<= 1;
                --exponent;
            }
            bits = sign | (exponent << 23) | ((mantissa & 1023u) << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float value;
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}

template <encoding Format> FTT_DEVICE_INLINE constexpr int block_bytes() {
    return Format == encoding::iq4_xs ? 136 : Format == encoding::q4_k ? 144
         : Format == encoding::q4_0 ? 18 : Format == encoding::q4_1 ? 20
         : Format == encoding::q5_0 ? 22 : Format == encoding::q8_0 ? 34 : 210;
}

template <encoding Format> FTT_DEVICE_INLINE constexpr int block_elements() {
    return Format == encoding::q4_0 || Format == encoding::q4_1 || Format == encoding::q5_0
               || Format == encoding::q8_0 ? 32 : 256;
}

#if defined(FTT_QUANTIZED_NEON)
// Q5_0 packs the top bit of every 32-wide element group into four qh bytes:
// element 8*j+i takes bit i of qh[j]. Lane i of the result is that bit as 0/1
// (pair 0 serves elements 0..15, pair 1 elements 16..31).
FTT_DEVICE_INLINE uint8x16_t q5_high_bits(const unsigned char *qh, int pair) {
    static const int8x16_t shifts = {0, -1, -2, -3, -4, -5, -6, -7,
                                     0, -1, -2, -3, -4, -5, -6, -7};
    const uint8x16_t bytes = vcombine_u8(vdup_n_u8(qh[2 * pair]), vdup_n_u8(qh[2 * pair + 1]));
    return vandq_u8(vshlq_u8(bytes, shifts), vdupq_n_u8(1));
}
#endif

// GGML packs features 0..15 of a 32-wide group in the low nibbles, 16..31 in the high.
FTT_DEVICE_INLINE unsigned int nibble(const unsigned char *payload, int lane) {
    return lane < 16 ? (static_cast<unsigned int>(payload[lane]) & 15)
                     : (static_cast<unsigned int>(payload[lane - 16]) >> 4);
}

// Feature is relative to the selected complete packed row, never a byte
// offset into an unquantized view of that row.
template <encoding Format>
FTT_DEVICE_INLINE float decode(const unsigned char *row, dim_t feature) {
    const unsigned char *block = row + (feature / block_elements<Format>()) * block_bytes<Format>();
    const int group = static_cast<int>((feature % block_elements<Format>()) / 32);
    const int lane = static_cast<int>(feature % 32);
    const float d = load_f16(block);
    if constexpr (Format == encoding::q6_k) {
        // ql: 64 low nibbles then 64 high per 128-wide half; qh holds the top two bits.
        const int half = static_cast<int>((feature % 256) / 128);
        const int rest = static_cast<int>(feature % 128);
        const int sub = rest / 32;
        const int inner = rest % 32;
        const int low = (block[half * 64 + (sub % 2) * 32 + inner] >> (4 * (sub / 2))) & 15;
        const int high = (block[128 + half * 32 + inner] >> (2 * sub)) & 3;
        const int scale = static_cast<signed char>(block[192 + half * 8 + sub * 2 + inner / 16]);
        return load_f16(block + 208) * static_cast<float>(scale)
             * static_cast<float>((low | (high << 4)) - 32);
    } else if constexpr (Format == encoding::q4_0) {
        return d * static_cast<float>(static_cast<int>(nibble(block + 2, lane)) - 8);
    } else if constexpr (Format == encoding::q4_1) {
        return d * static_cast<float>(nibble(block + 4, lane)) + load_f16(block + 2);
    } else if constexpr (Format == encoding::q5_0) {
        // d (2) | qh[4] (one top bit per element) | qs[16] (low nibbles).
        const unsigned char *qh = block + 2;
        const unsigned char *payload = block + 6;
        const unsigned int high = (qh[lane / 8] >> (lane % 8)) & 1u;
        return d * static_cast<float>(static_cast<int>(nibble(payload, lane) | (high << 4)) - 16);
    } else if constexpr (Format == encoding::q8_0) {
        return d * static_cast<float>(static_cast<signed char>(block[2 + lane]));
    } else if constexpr (Format == encoding::iq4_xs) {
        const unsigned int low = (block[4 + group / 2] >> (4 * (group % 2))) & 15;
        const unsigned int high = (load_u16(block + 2) >> (2 * group)) & 3;
        const int scale = static_cast<int>(low | (high << 4)) - 32;
        const unsigned int packed = block[8 + group * 16 + lane % 16];
        const unsigned int code = (packed >> (4 * (lane / 16))) & 15;
        constexpr signed char values[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
            1, 13, 25, 38, 53, 69, 89, 113,
        };
        return (d * static_cast<float>(scale)) * static_cast<float>(values[code]);
    } else {
        const unsigned char *scales = block + 4;
        const unsigned int a = scales[group % 4];
        const unsigned int b = scales[4 + group % 4];
        const unsigned int c = scales[8 + group % 4];
        const unsigned int scale = group < 4 ? (a & 63) : ((c & 15) | ((a >> 2) & 48));
        const unsigned int minimum = group < 4 ? (b & 63) : ((c >> 4) | ((b >> 2) & 48));
        const unsigned int packed = block[16 + (group / 2) * 32 + lane];
        const unsigned int code = (packed >> (4 * (group % 2))) & 15;
        return (d * static_cast<float>(scale)) * static_cast<float>(code)
             - load_f16(block + 2) * static_cast<float>(minimum);
    }
}

// Decode one packed 32-element block into `out`: out[i] is exactly
// decode<Format>(row, feature + i). The q4_0 vector path widens the same
// nibble-minus-8 ints to fp32 and multiplies by the same d, so every element
// converts and rounds exactly like the scalar decode. Other formats (and
// non-NEON builds) keep the scalar element loop.
template <encoding Format>
FTT_DEVICE_INLINE void decode_block(const unsigned char *row, dim_t feature, float *out) {
#if defined(FTT_QUANTIZED_NEON)
    if constexpr (Format == encoding::q4_0) {
        const unsigned char *block = row + (feature / 32) * block_bytes<Format>();
        const float d = load_f16(block);
        const uint8x16_t packed = vld1q_u8(block + 2);
        const int8x16_t low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15))), vdupq_n_s8(8));
        const int8x16_t high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), vdupq_n_s8(8));
        const float32x4_t d4 = vdupq_n_f32(d);
        const int16x8_t l16 = vmovl_s8(vget_low_s8(low));
        const int16x8_t h16 = vmovl_s8(vget_high_s8(low));
        const int16x8_t l16b = vmovl_s8(vget_low_s8(high));
        const int16x8_t h16b = vmovl_s8(vget_high_s8(high));
        vst1q_f32(out + 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l16))), d4));
        vst1q_f32(out + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l16))), d4));
        vst1q_f32(out + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h16))), d4));
        vst1q_f32(out + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h16))), d4));
        vst1q_f32(out + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l16b))), d4));
        vst1q_f32(out + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l16b))), d4));
        vst1q_f32(out + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h16b))), d4));
        vst1q_f32(out + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h16b))), d4));
        return;
    }
#endif
    for (int i = 0; i < 32; ++i)
        out[i] = decode<Format>(row, feature + static_cast<dim_t>(i));
}

namespace detail {

// Assemble bytes without imposing alignment on the packed row. Named words
// keep the low/high nibble cache in registers rather than an indexed array.
FTT_DEVICE_INLINE unsigned int load_u32(const unsigned char *p) {
    return load_u16(p) | (load_u16(p + 2) << 16);
}

// Construct once inside the valid complete256-block prefix guard. Offsets used
// below are multiples of four and each span stays inside that complete prefix;
// row/block strides136 preserve the base alignment. This does not upgrade the
// public alignment-one UINT8 ABI or infer allocation bounds from address space.
class iq4_row_reader {
    const unsigned char *row_;
#if defined(FTT_ARCH_NVIDIA) && defined(FTT_DEVICE_PASS)
    unsigned long long global_address_ = 0;
    bool global_words_;
#endif
public:
    FTT_DEVICE_INLINE explicit iq4_row_reader(const unsigned char *row) : row_(row)
#if defined(FTT_ARCH_NVIDIA) && defined(FTT_DEVICE_PASS)
        , global_words_(arch::try_aligned_global_u32_address(row, global_address_))
#endif
    {}

    FTT_DEVICE_INLINE bool uses_global_words() const {
#if defined(FTT_ARCH_NVIDIA) && defined(FTT_DEVICE_PASS)
        return global_words_;
#else
        return false;
#endif
    }

    FTT_DEVICE_INLINE unsigned int word(dim_t byte_offset) const {
#if defined(FTT_ARCH_NVIDIA) && defined(FTT_DEVICE_PASS)
        if (global_words_)
            return arch::load_global_u32(global_address_ + static_cast<size_type>(byte_offset));
#endif
        return load_u32(row_ + byte_offset);
    }
};

FTT_DEVICE_INLINE int iq4_value(unsigned int code) {
    const unsigned int word = code < 8
        ? (code < 4 ? 0xbfad9881u : 0xf6eaddcfu)
        : (code < 12 ? 0x26190d01u : 0x71594535u);
    const unsigned int value = (word >> (8 * (code & 3))) & 255;
    return static_cast<int>(value) - static_cast<int>((value & 128) << 1);
}

#if defined(FTT_ARCH_NVIDIA)
template <int Nibble>
FTT_DEVICE_INLINE unsigned int iq4_lut4(unsigned int packed) {
    static_assert(Nibble == 0 || Nibble == 4, "IQ4 has low and high nibble passes.");
    const unsigned int q = (packed >> Nibble) & 0x0f0f0f0fu;
    // Compact the four code nibbles, then clear every PRMT sign-selector bit.
    const unsigned int pairs = (q | (q >> 4)) & 0x00ff00ffu;
    const unsigned int selector = (pairs | (pairs >> 8)) & 0x7777u;
    const unsigned int high = (q >> 3) & 0x01010101u;
    const unsigned int mask = high * 255u;
    const unsigned int lo = arch::byte_permute_default(0xbfad9881u, 0xf6eaddcfu, selector);
    const unsigned int hi = arch::byte_permute_default(0x26190d01u, 0x71594535u, selector);
    return (lo & ~mask) | (hi & mask);
}

template <int Nibble, class T>
FTT_DEVICE_INLINE float iq4_nibble_dot_grouped(const T *source, unsigned int word0,
                                             unsigned int word1, unsigned int word2,
                                             unsigned int word3, float factor,
                                             float accumulator) {
    // One decoded quad dies after four ascending scalar updates. All low quads
    // are called before any high quad; no source vector load or extra accumulator.
    FTT_NO_UNROLL
    for (int quad = 0; quad < 4; ++quad) {
        const unsigned int packed = quad < 2
            ? (quad == 0 ? word0 : word1) : (quad == 2 ? word2 : word3);
        const unsigned int levels = iq4_lut4<Nibble>(packed);
        const T *values = source + quad * 4;
        float weight = factor * static_cast<float>(arch::signed_byte_extract<0>(levels));
        accumulator += weight * to_float(values[0]);
        weight = factor * static_cast<float>(arch::signed_byte_extract<1>(levels));
        accumulator += weight * to_float(values[1]);
        weight = factor * static_cast<float>(arch::signed_byte_extract<2>(levels));
        accumulator += weight * to_float(values[2]);
        weight = factor * static_cast<float>(arch::signed_byte_extract<3>(levels));
        accumulator += weight * to_float(values[3]);
    }
    return accumulator;
}
#endif

template <int Nibble, class T>
FTT_DEVICE_INLINE float iq4_nibble_dot(const T *source, unsigned int word0,
                                     unsigned int word1, unsigned int word2,
                                     unsigned int word3, float factor,
                                     float accumulator) {
#if defined(FTT_ARCH_NVIDIA) && defined(FTT_DEVICE_PASS)
    return iq4_nibble_dot_grouped<Nibble>(source, word0, word1, word2, word3, factor, accumulator);
#else
    // Explicit register selection avoids an indexed local cache. Do not
    // unroll the recurrence: it is reused by every native dot call body.
    FTT_NO_UNROLL
    for (int lane = 0; lane < 16; ++lane) {
        const unsigned int packed = lane < 8
            ? (lane < 4 ? word0 : word1) : (lane < 12 ? word2 : word3);
        const unsigned int code = (packed >> (8 * (lane & 3) + Nibble)) & 15;
        const float weight = factor * static_cast<float>(iq4_value(code));
        accumulator += weight * to_float(source[lane]);
    }
    return accumulator;
#endif
}

} // namespace detail

#if defined(FTT_QUANTIZED_NEON)
namespace detail {

template <class T> struct neon_source {
    static constexpr bool supported = false;
};

template <> struct neon_source<float> {
    static constexpr bool supported = true;
    static FTT_DEVICE_INLINE float32x4x4_t load(const float *source) {
        return vld1q_f32_x4(source);
    }
};

template <> struct neon_source<bfloat16_t> {
    static constexpr bool supported = true;
    // bf16 is the top half of fp32.
    static FTT_DEVICE_INLINE float32x4_t widen(uint16x4_t halves) {
        return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(halves), 16));
    }
    static FTT_DEVICE_INLINE float32x4x4_t load(const bfloat16_t *source) {
        const uint16x8x2_t halves = vld1q_u16_x2(
            reinterpret_cast<const unsigned short *>(source));
        return {widen(vget_low_u16(halves.val[0])), widen(vget_high_u16(halves.val[0])),
                widen(vget_low_u16(halves.val[1])), widen(vget_high_u16(halves.val[1]))};
    }
};

// `codes` holds 16 signed levels; `scale * level + bias` is each weight.
template <bool Add>
FTT_DEVICE_INLINE float32x4_t neon_accumulate(float32x4_t sum, int8x16_t codes,
                                              const float32x4x4_t &values,
                                              float scale, float bias) {
    const int16x8_t halves[2] = {vmovl_s8(vget_low_s8(codes)), vmovl_high_s8(codes)};
    for (int quarter = 0; quarter < 4; ++quarter) {
        const int32x4_t narrow = quarter & 1 ? vmovl_high_s16(halves[quarter >> 1])
                                              : vmovl_s16(vget_low_s16(halves[quarter >> 1]));
        float32x4_t weight = vmulq_n_f32(vcvtq_f32_s32(narrow), scale);
        if constexpr (Add) {
            weight = vaddq_f32(weight, vdupq_n_f32(bias));
        }
        sum = vaddq_f32(sum, vmulq_f32(weight, values.val[quarter]));
    }
    return sum;
}

FTT_DEVICE_INLINE float neon_finish(float32x4_t sum) {
    return vaddvq_f32(sum);
}

// Exact int32 sum of 16 int8 products per lane group.
FTT_DEVICE_INLINE int32x4_t neon_widen_dot(int32x4_t sum, int8x16_t codes, int8x16_t values) {
    const int16x8_t low_codes = vmovl_s8(vget_low_s8(codes));
    const int16x8_t low_values = vmovl_s8(vget_low_s8(values));
    const int16x8_t high_codes = vmovl_high_s8(codes);
    const int16x8_t high_values = vmovl_high_s8(values);
    sum = vmlal_s16(sum, vget_low_s16(low_codes), vget_low_s16(low_values));
    sum = vmlal_high_s16(sum, low_codes, low_values);
    sum = vmlal_s16(sum, vget_low_s16(high_codes), vget_low_s16(high_values));
    return vmlal_high_s16(sum, high_codes, high_values);
}

} // namespace detail
#endif

template <encoding Format, class T>
FTT_DEVICE_INLINE float dot(const T *source, const unsigned char *row, dim_t k) {
    float accumulator = 0.0f;
    dim_t feature = 0;
    if constexpr (Format == encoding::iq4_xs) {
        // k<=0 must touch neither pointer. A complete prefix also avoids
        // signed overflow in the block bound/increment and any tail preload.
        const dim_t complete = k > 0 ? k - k % 256 : 0;
        if (complete > 0) {
        const detail::iq4_row_reader reader(row);
        FTT_NO_UNROLL
        for (; feature < complete; feature += 256) {
            const dim_t block_offset = (feature / 256) * 136;
            const unsigned char *block = row + block_offset;
            const float d = load_f16(block);
            const unsigned int high = load_u16(block + 2);
            const unsigned int low = reader.word(block_offset + 4);
            FTT_NO_UNROLL
            for (int group = 0; group < 8; ++group) {
                const unsigned int scale_bits = ((low >> (4 * group)) & 15)
                    | (((high >> (2 * group)) & 3) << 4);
                const int scale = static_cast<int>(scale_bits) - 32;
                const float factor = d * static_cast<float>(scale);
                const dim_t payload = block_offset + 8 + group * 16;
                const unsigned int word0 = reader.word(payload);
                const unsigned int word1 = reader.word(payload + 4);
                const unsigned int word2 = reader.word(payload + 8);
                const unsigned int word3 = reader.word(payload + 12);
                const T *values = source + feature + group * 32;
                // GGML stores low features0..15 then high features16..31.
                // Reuse every payload byte without interleaving those halves
                // or moving the factor into the activation product.
                accumulator = detail::iq4_nibble_dot<0>(values, word0, word1, word2, word3, factor, accumulator);
                accumulator = detail::iq4_nibble_dot<4>(values + 16, word0, word1, word2, word3, factor, accumulator);
            }
            }
        }
    }
    if constexpr (Format == encoding::q4_0 || Format == encoding::q4_1) {
        const dim_t complete = k > 0 ? k - k % 32 : 0;
        if (complete > 0) {
            constexpr int header = Format == encoding::q4_0 ? 2 : 4;
#if defined(FTT_QUANTIZED_NEON)
            if constexpr (detail::neon_source<T>::supported) {
                constexpr bool Add = Format == encoding::q4_1;
                // GGML packs features 0..15 in the low nibbles, 16..31 in the high.
                const int8x16_t offset = vdupq_n_s8(Add ? 0 : 8);
                float32x4_t sum = vdupq_n_f32(0.0f);
                for (; feature < complete; feature += 32) {
                    const unsigned char *block = row + (feature / 32) * block_bytes<Format>();
                    const uint8x16_t packed = vld1q_u8(block + header);
                    const int8x16_t low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15))), offset);
                    const int8x16_t high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset);
                    const float32x4x4_t first = detail::neon_source<T>::load(source + feature);
                    const float32x4x4_t second = detail::neon_source<T>::load(source + feature + 16);
                    const float d = load_f16(block);
                    const float bias = Add ? load_f16(block + 2) : 0.0f;
                    sum = detail::neon_accumulate<Add>(sum, low, first, d, bias);
                    sum = detail::neon_accumulate<Add>(sum, high, second, d, bias);
                }
                accumulator += detail::neon_finish(sum);
            } else
#endif
            {
            FTT_NO_UNROLL
            for (; feature < complete; feature += 32) {
                const unsigned char *block = row + (feature / 32) * block_bytes<Format>();
                const float d = load_f16(block);
                const unsigned char *payload = block + header;
                for (int lane = 0; lane < 32; ++lane) {
                    const unsigned int code = nibble(payload, lane);
                    if constexpr (Format == encoding::q4_0) {
                        accumulator += (d * static_cast<float>(static_cast<int>(code) - 8))
                                     * to_float(source[feature + lane]);
                    } else {
                        accumulator += (d * static_cast<float>(code) + load_f16(block + 2))
                                     * to_float(source[feature + lane]);
                    }
                }
            }
            }
        }
    }
    if constexpr (Format == encoding::q5_0 || Format == encoding::q8_0) {
#if defined(FTT_QUANTIZED_NEON)
        if constexpr (detail::neon_source<T>::supported) {
            const dim_t complete = k > 0 ? k - k % 32 : 0;
            float32x4_t sum = vdupq_n_f32(0.0f);
            for (; feature < complete; feature += 32) {
                const unsigned char *block = row + (feature / 32) * block_bytes<Format>();
                const float d = load_f16(block);
                const float32x4x4_t first = detail::neon_source<T>::load(source + feature);
                const float32x4x4_t second = detail::neon_source<T>::load(source + feature + 16);
                if constexpr (Format == encoding::q8_0) {
                    const int8x16_t codes_low = vld1q_s8(reinterpret_cast<const signed char *>(block + 2));
                    const int8x16_t codes_high = vld1q_s8(reinterpret_cast<const signed char *>(block + 18));
                    sum = detail::neon_accumulate<false>(sum, codes_low, first, d, 0.0f);
                    sum = detail::neon_accumulate<false>(sum, codes_high, second, d, 0.0f);
                } else {
                    const uint8x16_t high_low = q5_high_bits(block + 2, 0);
                    const uint8x16_t high_high = q5_high_bits(block + 2, 1);
                    const uint8x16_t packed = vld1q_u8(block + 6);
                    const int8x16_t codes_low = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(
                        vandq_u8(packed, vdupq_n_u8(15)), vshlq_n_u8(high_low, 4))), vdupq_n_s8(16));
                    const int8x16_t codes_high = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(
                        vshrq_n_u8(packed, 4), vshlq_n_u8(high_high, 4))), vdupq_n_s8(16));
                    sum = detail::neon_accumulate<false>(sum, codes_low, first, d, 0.0f);
                    sum = detail::neon_accumulate<false>(sum, codes_high, second, d, 0.0f);
                }
            }
            accumulator += detail::neon_finish(sum);
        }
#endif
    }
    if constexpr (Format == encoding::q6_k) {
        const dim_t complete = k > 0 ? k - k % 256 : 0;
        if (complete > 0) {
#if defined(FTT_QUANTIZED_NEON)
            if constexpr (detail::neon_source<T>::supported) {
                float32x4_t sum = vdupq_n_f32(0.0f);
                for (; feature < complete; feature += 256) {
                    const unsigned char *block = row + (feature / 256) * 210;
                    const float d = load_f16(block + 208);
                    for (int half = 0; half < 2; ++half) {
                        for (int sub = 0; sub < 4; ++sub) {
                            const int low_shift = -4 * (sub / 2);
                            const int high_shift = -2 * sub;
                            for (int part = 0; part < 2; ++part) {
                                // ql: 64 low nibbles then 64 high per 128-wide half;
                                // qh holds the top two bits.
                                const uint8x16_t low = vandq_u8(vshlq_u8(vld1q_u8(
                                    block + half * 64 + (sub % 2) * 32 + part * 16),
                                    vdupq_n_s8(low_shift)), vdupq_n_u8(15));
                                const uint8x16_t high = vandq_u8(vshlq_u8(vld1q_u8(
                                    block + 128 + half * 32 + part * 16),
                                    vdupq_n_s8(high_shift)), vdupq_n_u8(3));
                                const int8x16_t codes = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(
                                    low, vshlq_u8(high, vdupq_n_s8(4)))), vdupq_n_s8(32));
                                const float factor = d * static_cast<float>(static_cast<signed char>(
                                    block[192 + half * 8 + sub * 2 + part]));
                                const float32x4x4_t values = detail::neon_source<T>::load(
                                    source + feature + half * 128 + sub * 32 + part * 16);
                                sum = detail::neon_accumulate<false>(sum, codes, values, factor, 0.0f);
                            }
                        }
                    }
                }
                accumulator += detail::neon_finish(sum);
            } else
#endif
            {
            FTT_NO_UNROLL
            for (; feature < complete; feature += 256) {
                const unsigned char *block = row + (feature / 256) * 210;
                const float d = load_f16(block + 208);
                for (int half = 0; half < 2; ++half) {
                    for (int sub = 0; sub < 4; ++sub) {
                        const int shift = 4 * (sub / 2);
                        const unsigned char *low = block + half * 64 + (sub % 2) * 32;
                        const unsigned char *high = block + 128 + half * 32;
                        for (int part = 0; part < 2; ++part) {
                            const float factor = d * static_cast<float>(static_cast<signed char>(
                                block[192 + half * 8 + sub * 2 + part]));
                            const T *values = source + feature + half * 128 + sub * 32 + part * 16;
                            for (int i = 0; i < 16; ++i) {
                                const int code = ((low[part * 16 + i] >> shift) & 15)
                                               | (((high[part * 16 + i] >> (2 * sub)) & 3) << 4);
                                accumulator += (factor * static_cast<float>(code - 32)) * to_float(values[i]);
                            }
                        }
                    }
                }
            }
            }
        }
    }
    // Q4 and the IQ4 partial block retain the exact scalar access/arithmetic
    // path. Full reductions stay FP32, with the target's original contraction.
    FTT_NO_UNROLL
    for (; feature < k; ++feature)
        accumulator += decode<Format>(row, feature) * to_float(source[feature]);
    return accumulator;
}

// A source row as a kernel hands it to many weight rows: the fp32 values, or
// their int8 form once `prepare` quantized them (values is then non-null;
// block_sums then holds each 32-element block's exact int8 sum, and
// corrections Q6_K's per-lane offsets).
template <class T>
struct prepared_source {
    const T *source;
    const signed char *values;
    const float *scales;
    const int32_t *block_sums;
    const int32_t *corrections;
};

#if defined(FTT_QUANTIZED_INT8)
namespace detail {

// q8_0: one scale and one signed byte per element in every 32-element block.
// The quantization of one row into caller storage (k values, k / 32 scales and sums, k / 4 corrections).
template <class T>
FTT_DEVICE_INLINE void quantize_into(const T *source, dim_t k, signed char *values_out, float *scales_out,
                                     int32_t *sums_out, int32_t *corrections_out) {
    for (dim_t block = 0; block < k / 32; ++block) {
        const float32x4x4_t first = neon_source<T>::load(source + block * 32);
        const float32x4x4_t second = neon_source<T>::load(source + block * 32 + 16);
        float32x4_t magnitude = vabsq_f32(first.val[0]);
        for (int quarter = 1; quarter < 4; ++quarter)
            magnitude = vmaxq_f32(magnitude, vabsq_f32(first.val[quarter]));
        for (int quarter = 0; quarter < 4; ++quarter)
            magnitude = vmaxq_f32(magnitude, vabsq_f32(second.val[quarter]));
        const float largest = vmaxvq_f32(magnitude);
        const float inverse = largest > 0.0f ? 127.0f / largest : 0.0f;
        scales_out[block] = largest / 127.0f;
        sums_out[block] = 0;
        const int32x4_t narrow[4][2] = {
            {vcvtnq_s32_f32(vmulq_n_f32(first.val[0], inverse)), vcvtnq_s32_f32(vmulq_n_f32(first.val[1], inverse))},
            {vcvtnq_s32_f32(vmulq_n_f32(first.val[2], inverse)), vcvtnq_s32_f32(vmulq_n_f32(first.val[3], inverse))},
            {vcvtnq_s32_f32(vmulq_n_f32(second.val[0], inverse)), vcvtnq_s32_f32(vmulq_n_f32(second.val[1], inverse))},
            {vcvtnq_s32_f32(vmulq_n_f32(second.val[2], inverse)), vcvtnq_s32_f32(vmulq_n_f32(second.val[3], inverse))},
        };
        // narrow[quarter][half] is elements quarter * 8 + half * 4, so the
        // correction lands at its element group's index.
        for (int quarter = 0; quarter < 4; ++quarter) {
            for (int half = 0; half < 2; ++half)
                corrections_out[block * 8 + quarter * 2 + half] = -32 * vaddvq_s32(narrow[quarter][half]);
            sums_out[block] += vaddvq_s32(narrow[quarter][0]) + vaddvq_s32(narrow[quarter][1]);
        }
        for (int half = 0; half < 2; ++half) {
            const int8x16_t bytes = vcombine_s8(
                vqmovn_s16(vcombine_s16(vqmovn_s32(narrow[2 * half][0]), vqmovn_s32(narrow[2 * half][1]))),
                vqmovn_s16(vcombine_s16(vqmovn_s32(narrow[2 * half + 1][0]), vqmovn_s32(narrow[2 * half + 1][1]))));
            vst1q_s8(values_out + block * 32 + half * 16, bytes);
        }
    }
}

template <class T>
FTT_DEVICE_INLINE prepared_source<T> quantize_row(const T *source, dim_t k) {
    thread_local std::vector<signed char> values;
    thread_local std::vector<float> scales;
    thread_local std::vector<int32_t> block_sums;
    // Q6_K only: -32 times each 4-lane activation sum, one entry per lane.
    thread_local std::vector<int32_t> corrections;
    values.resize(static_cast<size_t>(k));
    scales.resize(static_cast<size_t>(k / 32));
    block_sums.resize(static_cast<size_t>(k / 32));
    corrections.resize(static_cast<size_t>(k / 4));
    quantize_into(source, k, values.data(), scales.data(), block_sums.data(), corrections.data());
    return {source, values.data(), scales.data(), block_sums.data(), corrections.data()};
}

// Row `slot` of a multi-row call (prefill): its own storage, so `rows` prepared activations coexist; each row is
// quantized exactly as quantize_row quantizes it (a prefill row computes what the decode step of its token does).
template <int Pool, class T>
FTT_DEVICE_INLINE prepared_source<T> quantize_row_slot(const T *source, dim_t k, dim_t slot, dim_t rows) {
    thread_local std::vector<signed char> values;
    thread_local std::vector<float> scales;
    thread_local std::vector<int32_t> block_sums;
    thread_local std::vector<int32_t> corrections;
    if (values.size() < static_cast<size_t>(rows * k)) {
        values.resize(static_cast<size_t>(rows * k));
        scales.resize(static_cast<size_t>(rows * (k / 32)));
        block_sums.resize(static_cast<size_t>(rows * (k / 32)));
        corrections.resize(static_cast<size_t>(rows * (k / 4)));
    }
    signed char *v = values.data() + slot * k;
    float *s = scales.data() + slot * (k / 32);
    int32_t *b = block_sums.data() + slot * (k / 32);
    int32_t *c = corrections.data() + slot * (k / 4);
    quantize_into(source, k, v, s, b, c);
    return {source, v, s, b, c};
}

FTT_DEVICE_INLINE bool sdot_available() {
#if defined(__ARM_FEATURE_DOTPROD)
    return true;
#elif defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#elif defined(__APPLE__)
    uint32_t value = 0;
    size_t size = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_DotProd", &value, &size, nullptr, 0) == 0
        && value != 0;
#else
    return false;
#endif
}

// The int8 product functions are compiled for the dotprod extension: clang and
// gcc only accept the SDOT encoding, and only inline it, inside a function
// carrying the target attribute, so the whole always-inline chain carries it.
// The non-SDOT instance calls no dotprod intrinsic and LLVM/GCC emit none on
// their own, so it still runs on a plain armv8-a host; the dispatcher calls the
// SDOT instance only on a host that advertises the feature. SDOT keeps the lane
// grouping of neon_widen_dot and is exact in int32: both give bit-identical
// sums.
#if defined(__clang__)
#define FTT_TARGET_DOTPROD __attribute__((target("dotprod")))
#elif defined(__GNUC__)
// GCC emits the attribute as `.arch`; GNU as (2.40) takes dotprod only on an
// armv8.2-a base, so "+dotprod" on the armv8-a default is refused there.
#define FTT_TARGET_DOTPROD __attribute__((target("arch=armv8.2-a+dotprod")))
#else
#define FTT_TARGET_DOTPROD
#endif

FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE int32x4_t neon_sdot(int32x4_t sum, int8x16_t codes, int8x16_t values) {
    __asm__("sdot %0.4s, %1.16b, %2.16b" : "+w"(sum) : "w"(codes), "w"(values));
    return sum;
}

template <bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE int32x4_t neon_product(int32x4_t sum, int8x16_t codes, int8x16_t values) {
    if constexpr (Sdot) return neon_sdot(sum, codes, values);
    else return neon_widen_dot(sum, codes, values);
}

// The 16 codes of one Q6_K part: element i takes its low nibble from ql[i]
// and its high two bits from qh[i], shifted down by 2*Sub. The codes stay
// unsigned (0..63); the signed product follows from the per-lane correction
// (-32 times each lane's activation sum), which the dot product takes as its
// initial accumulator. `high_bytes` is the part's 16 qh bytes, shared by the
// four Sub.
template <int Sub, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE int32x4_t q6_part(const unsigned char *low, uint8x16_t high_bytes,
                                    const signed char *values, const int32_t *correction) {
    const uint8x16_t low_bytes = vld1q_u8(low);
    // Sub selects the ql offset (Sub % 2), the ql nibble (Sub / 2) and the
    // 2-bit qh field at bits 2*Sub; the field is isolated before it moves up
    // to bits 4-5 so its neighbours cannot leak into the code.
    const uint8x16_t low_shifted = vshrq_n_u8(low_bytes, 4);
    const uint8x16_t high_shifted = vshrq_n_u8(high_bytes, 2);
    uint8x16_t code_bytes;
    if constexpr (Sub == 0)
        code_bytes = vsliq_n_u8(vandq_u8(low_bytes, vdupq_n_u8(15)), vandq_u8(high_bytes, vdupq_n_u8(3)), 4);
    else if constexpr (Sub == 1)
        code_bytes = vsliq_n_u8(vandq_u8(low_bytes, vdupq_n_u8(15)), vandq_u8(high_shifted, vdupq_n_u8(3)), 4);
    else if constexpr (Sub == 2)
        code_bytes = vsliq_n_u8(low_shifted, vandq_u8(vshrq_n_u8(high_shifted, 2), vdupq_n_u8(3)), 4);
    else
        code_bytes = vsliq_n_u8(low_shifted, vshrq_n_u8(high_bytes, 6), 4);
    const int8x16_t codes = vreinterpretq_s8_u8(code_bytes);
    const int8x16_t x = vld1q_s8(values);
    const int32x4_t correction_vector = vld1q_s32(correction);
    int32x4_t products = neon_product<Sdot>(Sdot ? correction_vector : vdupq_n_s32(0), codes, x);
    if constexpr (!Sdot)
        products = vaddq_s32(products, correction_vector);
    return products;
}

// One 32-element group's products times its sign byte. The two parts share d
// and the activation scale, and their sign bytes are exact small integers,
// so the parts combine in int32: Part 0 starts the sum, Part 1 adds to it.
template <int Sub, int Part, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE void q6_signed(const unsigned char *block, int half, const signed char *values,
                                  uint8x16_t high_bytes, const int32_t *corrections,
                                  int32x4_t &combined) {
    const int32x4_t group = q6_part<Sub, Sdot>(block + half * 64 + (Sub % 2) * 32 + Part * 16, high_bytes,
                                               values + Sub * 32 + Part * 16, corrections + Sub * 8 + Part * 4);
    const signed char sign = reinterpret_cast<const signed char *>(block + 192 + half * 8)[Sub * 2 + Part];
    if constexpr (Part == 0)
        combined = vmulq_n_s32(group, sign);
    else
        combined = vmlaq_n_s32(combined, group, sign);
}

// One half (128 elements) of a superblock: `combined[Sub]` accumulates the
// four groups across the two calls (Part 0, then Part 1).
template <int Part, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE void q6_half(const unsigned char *block, int half, const signed char *values,
                               const int32_t *corrections, int32x4_t (&combined)[4]) {
    const uint8x16_t high_bytes = vld1q_u8(block + 128 + half * 32 + Part * 16);
    q6_signed<0, Part, Sdot>(block, half, values, high_bytes, corrections, combined[0]);
    q6_signed<1, Part, Sdot>(block, half, values, high_bytes, corrections, combined[1]);
    q6_signed<2, Part, Sdot>(block, half, values, high_bytes, corrections, combined[2]);
    q6_signed<3, Part, Sdot>(block, half, values, high_bytes, corrections, combined[3]);
}

// One Q4 block's contribution, folded into the per-lane accumulator. The two
// halves share d and the activation scale, so one float scale serves both.
// d and the bias convert with the vector fp16 instruction: it is exact for
// every input load_f16 accepts, including subnormals.
template <encoding Format, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE float32x4_t q4_accumulate(float32x4_t sums, const unsigned char *block,
                                            const signed char *values, const float *scales,
                                            const int32_t *block_sums) {
    constexpr bool Add = Format == encoding::q4_1;
    constexpr int header = Format == encoding::q4_0 ? 2 : 4;
    const int8x16_t offset = vdupq_n_s8(Add ? 0 : 8);
    const uint8x16_t packed = vld1q_u8(block + header);
    const int8x16_t low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15))), offset);
    const int8x16_t high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset);
    const int8x16_t first = vld1q_s8(values);
    const int8x16_t second = vld1q_s8(values + 16);
    const float scale = scales[0];
    int32x4_t products = neon_product<Sdot>(vdupq_n_s32(0), low, first);
    products = neon_product<Sdot>(products, high, second);
    // Only d: the vector conversion of a plain load would also convert the
    // payload halfwords behind it into the other lanes.
    const float32x4_t weight = vmulq_n_f32(vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block))), scale);
    float32x4_t value = vcvtq_f32_s32(products);
    if constexpr (Add) {
        // The bias sums the activations only, so it is shared by every weight
        // row and was computed once by quantize_row. Q4_1 adds it after the
        // weight scale, so it must not be scaled by d, and it is a block
        // total, so it enters one lane only.
        sums = vfmaq_f32(sums, value, weight);
        const float32x4_t bias = vmulq_n_f32(vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block + 2))), scale);
        value = vcvtq_f32_s32(vsetq_lane_s32(block_sums[0], vdupq_n_s32(0), 0));
        return vfmaq_f32(sums, value, bias);
    }
    return vfmaq_f32(sums, value, weight);
}

// Q5_0/Q8_0's decoded levels are signed int8 (-16..15 / -128..127) with one
// fp32 scale per 32-element block, so the SDOT products combine exactly like
// Q4_0's: int32 dot, then d * activation scale.
template <encoding Format, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE float32x4_t q5_q8_accumulate(float32x4_t sums, const unsigned char *block,
                                               const signed char *values, const float *scales) {
    int8x16_t codes_low;
    int8x16_t codes_high;
    if constexpr (Format == encoding::q8_0) {
        codes_low = vld1q_s8(reinterpret_cast<const signed char *>(block + 2));
        codes_high = vld1q_s8(reinterpret_cast<const signed char *>(block + 18));
    } else {
        const uint8x16_t high_low = q5_high_bits(block + 2, 0);
        const uint8x16_t high_high = q5_high_bits(block + 2, 1);
        const uint8x16_t packed = vld1q_u8(block + 6);
        codes_low = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(
            vandq_u8(packed, vdupq_n_u8(15)), vshlq_n_u8(high_low, 4))), vdupq_n_s8(16));
        codes_high = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(
            vshrq_n_u8(packed, 4), vshlq_n_u8(high_high, 4))), vdupq_n_s8(16));
    }
    const int8x16_t first = vld1q_s8(values);
    const int8x16_t second = vld1q_s8(values + 16);
    int32x4_t products = neon_product<Sdot>(vdupq_n_s32(0), codes_low, first);
    products = neon_product<Sdot>(products, codes_high, second);
    const float32x4_t weight = vmulq_n_f32(
        vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block))), scales[0]);
    return vfmaq_f32(sums, vcvtq_f32_s32(products), weight);
}

// Exact int32 products per block, one fp32 scale per block. The k tail (only
// reachable for Q6_K) falls back to the scalar decode times the int8 value.
template <encoding Format, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE float dot_int8_products(const signed char *values, const float *scales,
                                          const int32_t *block_sums, const int32_t *corrections,
                                          const unsigned char *row, dim_t k) {
    dim_t feature = 0;
    // Every block ends in a scalar float chain (horizontal add, convert, two
    // multiplies, one add) whose latency, not its instruction count, bounds the
    // kernel. Independent per-lane accumulators break that chain; they are
    // reduced once at the end.
    float32x4_t sums[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
    int slot = 0;
    if constexpr (Format == encoding::q4_0 || Format == encoding::q4_1) {
        for (; feature + 64 <= k; feature += 64) {
            const unsigned char *block = row + (feature / 32) * block_bytes<Format>();
            sums[0] = q4_accumulate<Format, Sdot>(sums[0], block, values + feature,
                                                  scales + feature / 32, block_sums + feature / 32);
            sums[1] = q4_accumulate<Format, Sdot>(sums[1], block + block_bytes<Format>(), values + feature + 32,
                                                  scales + feature / 32 + 1, block_sums + feature / 32 + 1);
        }
        for (; feature < k; feature += 32) {
            const unsigned char *block = row + (feature / 32) * block_bytes<Format>();
            sums[0] = q4_accumulate<Format, Sdot>(sums[0], block, values + feature,
                                                  scales + feature / 32, block_sums + feature / 32);
        }
    } else if constexpr (Format == encoding::q5_0 || Format == encoding::q8_0) {
        for (; feature + 64 <= k; feature += 64) {
            for (int part = 0; part < 2; ++part, slot ^= 1)
                sums[slot] = q5_q8_accumulate<Format, Sdot>(sums[slot], row + (feature / 32) * block_bytes<Format>()
                                                                + part * block_bytes<Format>(),
                                                            values + feature + part * 32,
                                                            scales + feature / 32 + part);
        }
        for (; feature < k; feature += 32, slot ^= 1) {
            sums[slot] = q5_q8_accumulate<Format, Sdot>(sums[slot], row + (feature / 32) * block_bytes<Format>(),
                                                        values + feature, scales + feature / 32);
        }
    } else {
        static_assert(Format == encoding::q6_k, "int8 activations serve Q4_0, Q4_1 and Q6_K");
        for (; feature + 256 <= k; feature += 256) {
            const unsigned char *block = row + (feature / 256) * 210;
            const float32x4_t d = vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block + 208)));
            for (int half = 0; half < 2; ++half) {
                int32x4_t combined[4];
                const signed char *half_values = values + feature + half * 128;
                const int32_t *half_corrections = corrections + feature / 4 + half * 32;
                q6_half<0, Sdot>(block, half, half_values, half_corrections, combined);
                q6_half<1, Sdot>(block, half, half_values, half_corrections, combined);
                const float *block_scales = scales + feature / 32 + half * 4;
                for (int sub = 0; sub < 4; ++sub, slot ^= 1)
                    sums[slot] = vfmaq_f32(sums[slot], vcvtq_f32_s32(combined[sub]),
                                           vmulq_n_f32(d, block_scales[sub]));
            }
        }
    }
    float accumulator = vaddvq_f32(sums[0]) + vaddvq_f32(sums[1]);
    for (; feature < k; ++feature)
        accumulator += decode<Format>(row, feature)
                     * (scales[feature / 32] * static_cast<float>(values[feature]));
    return accumulator;
}

template <encoding Format>
FTT_TARGET_DOTPROD
float dot_int8_sdot(const signed char *values, const float *scales, const int32_t *block_sums,
                    const int32_t *corrections, const unsigned char *row, dim_t k) {
    return dot_int8_products<Format, true>(values, scales, block_sums, corrections, row, k);
}

template <encoding Format>
FTT_TARGET_DOTPROD
inline float dot_int8(const signed char *values, const float *scales, const int32_t *block_sums,
                       const int32_t *corrections, const unsigned char *row, dim_t k) {
    static const bool sdot = sdot_available();
    return sdot ? dot_int8_sdot<Format>(values, scales, block_sums, corrections, row, k)
                : dot_int8_products<Format, false>(values, scales, block_sums, corrections, row, k);
}

// dot() against R consecutive same-stride weight rows at once, e.g. the 4-row
// groups of the multi-row MoE kernels. The rows interleave inside the block
// loop, so R independent per-lane accumulator chains overlap where one row's
// serial chain exposed the block's latency, and every activation load serves
// R rows. Per row the block order, the two per-lane fp32 accumulators and the
// final horizontal reduce are exactly dot_int8_products's, so each row's
// result is bit-identical to calling dot() on that row alone.
template <encoding Format, int R, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE void dot_rows_products(const signed char *values, const float *scales,
                                         const int32_t *block_sums, const unsigned char *rows,
                                         dim_t row_stride, dim_t k, float *out) {
    float32x4_t sums[R][2];
    for (int r = 0; r < R; ++r) {
        sums[r][0] = vdupq_n_f32(0.0f);
        sums[r][1] = vdupq_n_f32(0.0f);
    }
    dim_t feature = 0;
    for (; feature + 64 <= k; feature += 64) {
        for (int r = 0; r < R; ++r) {
            const unsigned char *block = rows + r * row_stride + (feature / 32) * block_bytes<Format>();
            sums[r][0] = q4_accumulate<Format, Sdot>(sums[r][0], block, values + feature,
                                                     scales + feature / 32, block_sums + feature / 32);
            sums[r][1] = q4_accumulate<Format, Sdot>(sums[r][1], block + block_bytes<Format>(),
                                                     values + feature + 32, scales + feature / 32 + 1,
                                                     block_sums + feature / 32 + 1);
        }
    }
    for (; feature < k; feature += 32) {
        for (int r = 0; r < R; ++r) {
            const unsigned char *block = rows + r * row_stride + (feature / 32) * block_bytes<Format>();
            sums[r][0] = q4_accumulate<Format, Sdot>(sums[r][0], block, values + feature,
                                                     scales + feature / 32, block_sums + feature / 32);
        }
    }
    for (int r = 0; r < R; ++r)
        out[r] = vaddvq_f32(sums[r][0]) + vaddvq_f32(sums[r][1]);
}

template <encoding Format, int R>
FTT_TARGET_DOTPROD
void dot_rows_sdot(const signed char *values, const float *scales, const int32_t *block_sums,
                   const unsigned char *rows, dim_t row_stride, dim_t k, float *out) {
    dot_rows_products<Format, R, true>(values, scales, block_sums, rows, row_stride, k, out);
}

// dot() against R same-stride Q6_K weight rows at once, the Q6_K counterpart of
// dot_rows_products: the rows interleave inside the superblock loop, so R
// independent chains overlap where one row's serial chain exposed the
// superblock's latency, and every activation load serves R rows. Per row the
// superblock order, the two per-lane fp32 accumulators and the final reduce are
// exactly dot_int8_products's (sub's parity picks the lane, which is what the
// sequential slot alternation resolves to: eight accumulations per superblock
// keep the parity in step), so each row's result is bit-identical to dot() on
// that row alone.
template <int R, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE void dot_rows_q6(const signed char *values, const float *scales,
                                   const int32_t *block_sums, const int32_t *corrections,
                                   const unsigned char *rows, dim_t row_stride, dim_t k, float *out) {
    float32x4_t sums[R][2];
    for (int r = 0; r < R; ++r)
        sums[r][0] = sums[r][1] = vdupq_n_f32(0.0f);
    dim_t feature = 0;
    for (; feature + 256 <= k; feature += 256) {
        for (int r = 0; r < R; ++r) {
            const unsigned char *block = rows + r * row_stride + (feature / 256) * 210;
            const float32x4_t d = vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block + 208)));
            for (int half = 0; half < 2; ++half) {
                int32x4_t combined[4];
                const signed char *half_values = values + feature + half * 128;
                const int32_t *half_corrections = corrections + feature / 4 + half * 32;
                q6_half<0, Sdot>(block, half, half_values, half_corrections, combined);
                q6_half<1, Sdot>(block, half, half_values, half_corrections, combined);
                const float *block_scales = scales + feature / 32 + half * 4;
                for (int sub = 0; sub < 4; ++sub)
                    sums[r][sub & 1] = vfmaq_f32(sums[r][sub & 1], vcvtq_f32_s32(combined[sub]),
                                                 vmulq_n_f32(d, block_scales[sub]));
            }
        }
    }
    for (int r = 0; r < R; ++r) {
        float accumulator = vaddvq_f32(sums[r][0]) + vaddvq_f32(sums[r][1]);
        for (dim_t tail = feature; tail < k; ++tail)
            accumulator += decode<encoding::q6_k>(rows + r * row_stride, tail)
                         * (scales[tail / 32] * static_cast<float>(values[tail]));
        out[r] = accumulator;
    }
}

template <encoding Format, int R>
FTT_TARGET_DOTPROD
inline void dot_rows_int8(const signed char *values, const float *scales, const int32_t *block_sums,
                          const int32_t *corrections, const unsigned char *rows, dim_t row_stride,
                          dim_t k, float *out) {
    if constexpr (Format == encoding::q4_0 || Format == encoding::q4_1) {
        static const bool sdot = sdot_available();
        if (sdot)
            dot_rows_sdot<Format, R>(values, scales, block_sums, rows, row_stride, k, out);
        else
            dot_rows_products<Format, R, false>(values, scales, block_sums, rows, row_stride, k, out);
    } else if constexpr (Format == encoding::q6_k) {
        static const bool sdot = sdot_available();
        if (sdot)
            dot_rows_q6<R, true>(values, scales, block_sums, corrections, rows, row_stride, k, out);
        else
            dot_rows_q6<R, false>(values, scales, block_sums, corrections, rows, row_stride, k, out);
    } else {
        for (int r = 0; r < R; ++r)
            out[r] = dot_int8<Format>(values, scales, block_sums, corrections,
                                      rows + r * row_stride, k);
    }
}

// R weight rows (one stride) against NT prepared activations (prefill token rows): each weight block is decoded
// once and applied to every activation. Per (row, activation) the block order, the int32 products, the scale
// multiply, the two per-lane fp32 accumulators (block b into sums[b % 2]) and the final reduce are exactly
// dot_int8_products's, so every result is bit-identical to dot() of that pair alone.
template <encoding Format, int R, int NT, bool Sdot>
FTT_TARGET_DOTPROD
FTT_DEVICE_INLINE void dot_tile_products(const signed char *const *values, const float *const *scales,
                                         const int32_t *const *block_sums, const unsigned char *rows,
                                         dim_t row_stride, dim_t k, float *out) {
    static_assert(Format == encoding::q4_0 || Format == encoding::q4_1 || Format == encoding::q5_0
                  || Format == encoding::q8_0, "dot_tile serves the 32-element int8 block formats");
    float32x4_t sums[R][NT][2];
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < NT; ++t)
            sums[r][t][0] = sums[r][t][1] = vdupq_n_f32(0.0f);
    const dim_t blocks = k / 32;
    for (dim_t b = 0; b < blocks; ++b) {
        int8x16_t codes_low[R], codes_high[R];
        float32x4_t d[R];
        float32x4_t m[R];
        for (int r = 0; r < R; ++r) {
            const unsigned char *block = rows + r * row_stride + b * block_bytes<Format>();
            if constexpr (Format == encoding::q4_0 || Format == encoding::q4_1) {
                constexpr int header = Format == encoding::q4_0 ? 2 : 4;
                const int8x16_t offset = vdupq_n_s8(Format == encoding::q4_1 ? 0 : 8);
                const uint8x16_t packed = vld1q_u8(block + header);
                codes_low[r] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15))), offset);
                codes_high[r] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset);
                if constexpr (Format == encoding::q4_1)
                    m[r] = vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block + 2)));
            } else if constexpr (Format == encoding::q8_0) {
                codes_low[r] = vld1q_s8(reinterpret_cast<const signed char *>(block + 2));
                codes_high[r] = vld1q_s8(reinterpret_cast<const signed char *>(block + 18));
            } else {
                const uint8x16_t high_low = q5_high_bits(block + 2, 0);
                const uint8x16_t high_high = q5_high_bits(block + 2, 1);
                const uint8x16_t packed = vld1q_u8(block + 6);
                codes_low[r] = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(
                    vandq_u8(packed, vdupq_n_u8(15)), vshlq_n_u8(high_low, 4))), vdupq_n_s8(16));
                codes_high[r] = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(
                    vshrq_n_u8(packed, 4), vshlq_n_u8(high_high, 4))), vdupq_n_s8(16));
            }
            d[r] = vcvt_f32_f16(vld1_dup_f16(reinterpret_cast<const __fp16 *>(block)));
        }
        const int slot = static_cast<int>(b & 1);
        for (int t = 0; t < NT; ++t) {
            const int8x16_t first = vld1q_s8(values[t] + b * 32);
            const int8x16_t second = vld1q_s8(values[t] + b * 32 + 16);
            const float scale = scales[t][b];
            for (int r = 0; r < R; ++r) {
                int32x4_t products = neon_product<Sdot>(vdupq_n_s32(0), codes_low[r], first);
                products = neon_product<Sdot>(products, codes_high[r], second);
                const float32x4_t weight = vmulq_n_f32(d[r], scale);
                sums[r][t][slot] = vfmaq_f32(sums[r][t][slot], vcvtq_f32_s32(products), weight);
                if constexpr (Format == encoding::q4_1) {
                    const float32x4_t bias = vmulq_n_f32(m[r], scale);
                    const float32x4_t value = vcvtq_f32_s32(vsetq_lane_s32(block_sums[t][b], vdupq_n_s32(0), 0));
                    sums[r][t][slot] = vfmaq_f32(sums[r][t][slot], value, bias);
                }
            }
        }
    }
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < NT; ++t)
            out[r * NT + t] = vaddvq_f32(sums[r][t][0]) + vaddvq_f32(sums[r][t][1]);
}

template <encoding Format, int R, int NT>
FTT_TARGET_DOTPROD
void dot_tile_sdot(const signed char *const *values, const float *const *scales, const int32_t *const *block_sums,
                   const unsigned char *rows, dim_t row_stride, dim_t k, float *out) {
    dot_tile_products<Format, R, NT, true>(values, scales, block_sums, rows, row_stride, k, out);
}

// ---- relaxed prefill tile (FTT_PREFILL_RELAXED=1): i8mm, not bit-identical to dot() ----
//
// 4 weight rows x 4 token activations per call. Per 32-element block the int32 total of each (row, token) pair comes
// from four SMMLA (2x2 pairs, 8 elements each); one float conversion and one fma then serve four pairs. dot() keeps
// four per-lane partial sums in float instead, so the results differ in the last bits (summation order only).
#if defined(__clang__)
#define FTT_TARGET_I8MM __attribute__((target("i8mm")))
#elif defined(__GNUC__)
#define FTT_TARGET_I8MM __attribute__((target("+i8mm")))
#else
#define FTT_TARGET_I8MM
#endif

FTT_DEVICE_INLINE bool i8mm_available() {
#if defined(__linux__) && defined(__aarch64__)
    return (getauxval(AT_HWCAP2) & (1UL << 13)) != 0;  // HWCAP2_I8MM
#elif defined(__APPLE__)
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &value, &size, nullptr, 0) == 0 && value != 0;
#else
    return false;
#endif
}

FTT_TARGET_I8MM
FTT_DEVICE_INLINE int32x4_t neon_smmla(int32x4_t acc, int8x16_t a, int8x16_t b) {
    __asm__("smmla %0.4s, %1.16b, %2.16b" : "+w"(acc) : "w"(a), "w"(b));
    return acc;
}

// One block's 16 codes per half (elements 0-15 and 16-31) of a Q4_0 / Q8_0 row.
template <encoding Format>
FTT_DEVICE_INLINE void block_codes(const unsigned char *block, int8x16_t &low, int8x16_t &high) {
    if constexpr (Format == encoding::q4_0) {
        const uint8x16_t packed = vld1q_u8(block + 2);
        low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15))), vdupq_n_s8(8));
        high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), vdupq_n_s8(8));
    } else {
        low = vld1q_s8(reinterpret_cast<const signed char *>(block + 2));
        high = vld1q_s8(reinterpret_cast<const signed char *>(block + 18));
    }
}

template <encoding Format>
FTT_TARGET_I8MM
void mmla_tile_4x4(const unsigned char *rows, dim_t row_stride, const signed char *const *values,
                   const float *const *scales, dim_t k, float *out) {
    // acc[rp][tp]: rows 2rp, 2rp+1 x tokens 2tp, 2tp+1 as [r0t0, r0t1, r1t0, r1t1]
    float32x4_t acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = vdupq_n_f32(0.0f);
    const dim_t blocks = k / 32;
    for (dim_t b = 0; b < blocks; ++b) {
        int8x16_t w[2][4];  // per row pair: the four 8-element groups, 2 rows x 8 bytes each
        float d[4];
        for (int rp = 0; rp < 2; ++rp) {
            int8x16_t low0, high0, low1, high1;
            const unsigned char *b0 = rows + (2 * rp) * row_stride + b * block_bytes<Format>();
            const unsigned char *b1 = b0 + row_stride;
            block_codes<Format>(b0, low0, high0);
            block_codes<Format>(b1, low1, high1);
            w[rp][0] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(low0), vreinterpretq_s64_s8(low1)));
            w[rp][1] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(low0), vreinterpretq_s64_s8(low1)));
            w[rp][2] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(high0), vreinterpretq_s64_s8(high1)));
            w[rp][3] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(high0), vreinterpretq_s64_s8(high1)));
            d[2 * rp] = static_cast<float>(*reinterpret_cast<const __fp16 *>(b0));
            d[2 * rp + 1] = static_cast<float>(*reinterpret_cast<const __fp16 *>(b1));
        }
        for (int tp = 0; tp < 2; ++tp) {
            const signed char *v0 = values[2 * tp] + b * 32;
            const signed char *v1 = values[2 * tp + 1] + b * 32;
            const int8x16_t first0 = vld1q_s8(v0), second0 = vld1q_s8(v0 + 16);
            const int8x16_t first1 = vld1q_s8(v1), second1 = vld1q_s8(v1 + 16);
            int8x16_t x[4];
            x[0] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(first0), vreinterpretq_s64_s8(first1)));
            x[1] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(first0), vreinterpretq_s64_s8(first1)));
            x[2] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(second0), vreinterpretq_s64_s8(second1)));
            x[3] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(second0), vreinterpretq_s64_s8(second1)));
            const float s0 = scales[2 * tp][b], s1 = scales[2 * tp + 1][b];
            for (int rp = 0; rp < 2; ++rp) {
                int32x4_t sum = vdupq_n_s32(0);
                for (int g = 0; g < 4; ++g)
                    sum = neon_smmla(sum, w[rp][g], x[g]);
                const float32x4_t scale = {d[2 * rp] * s0, d[2 * rp] * s1, d[2 * rp + 1] * s0, d[2 * rp + 1] * s1};
                acc[rp][tp] = vfmaq_f32(acc[rp][tp], vcvtq_f32_s32(sum), scale);
            }
        }
    }
    for (int rp = 0; rp < 2; ++rp)
        for (int tp = 0; tp < 2; ++tp) {
            out[(2 * rp) * 4 + 2 * tp] = vgetq_lane_f32(acc[rp][tp], 0);
            out[(2 * rp) * 4 + 2 * tp + 1] = vgetq_lane_f32(acc[rp][tp], 1);
            out[(2 * rp + 1) * 4 + 2 * tp] = vgetq_lane_f32(acc[rp][tp], 2);
            out[(2 * rp + 1) * 4 + 2 * tp + 1] = vgetq_lane_f32(acc[rp][tp], 3);
        }
}

// ---- relaxed tile v2: activations interleaved per token pair once, 4 weight rows x up to 8 tokens ----
// Per token pair and 32-element block: the four SMMLA operands (8 elements of each token side by side, 64 bytes) and
// the scales as [s0, s1, s0, s1]. Same products, sums and fma order as mmla_tile_4x4: results are bit-identical to
// it; only the operand preparation moves out of the row loop.
struct relaxed_pairs {
    const signed char *codes = nullptr;  // [pair][block][64]
    const float *scales = nullptr;       // [pair][block][4]
    dim_t blocks = 0;
    int pairs = 0;
    const float *scaled_sums = nullptr;  // [pair][block][4]: s * (block sum of the int8 values), the Q4_1 min term
};

// The pair layout of nt prepared token rows into caller storage: codes [pairs][k / 32][64], scales [pairs][k / 32][4].
FTT_DEVICE_INLINE relaxed_pairs fill_pairs(const signed char *const *values, const float *const *scales, int nt, dim_t k,
                                          signed char *codes, float *pair_scales,
                                          const int32_t *const *sums = nullptr, float *scaled_sums = nullptr) {
    const dim_t blocks = k / 32;
    const int pairs = (nt + 1) / 2;
    for (int pr = 0; pr < pairs; ++pr) {
        const int t0 = 2 * pr, t1 = 2 * pr + 1 < nt ? 2 * pr + 1 : 2 * pr;  // an odd tail pairs the last token with itself
        for (dim_t b = 0; b < blocks; ++b) {
            const signed char *v0 = values[t0] + b * 32, *v1 = values[t1] + b * 32;
            const int8x16_t first0 = vld1q_s8(v0), second0 = vld1q_s8(v0 + 16);
            const int8x16_t first1 = vld1q_s8(v1), second1 = vld1q_s8(v1 + 16);
            signed char *dst = codes + (pr * blocks + b) * 64;
            vst1q_s8(dst, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(first0), vreinterpretq_s64_s8(first1))));
            vst1q_s8(dst + 16, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(first0), vreinterpretq_s64_s8(first1))));
            vst1q_s8(dst + 32, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(second0), vreinterpretq_s64_s8(second1))));
            vst1q_s8(dst + 48, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(second0), vreinterpretq_s64_s8(second1))));
            float *sc = pair_scales + (pr * blocks + b) * 4;
            sc[0] = scales[t0][b];
            sc[1] = scales[t1][b];
            sc[2] = scales[t0][b];
            sc[3] = scales[t1][b];
            if (scaled_sums != nullptr) {
                float *ss = scaled_sums + (pr * blocks + b) * 4;
                ss[0] = ss[2] = scales[t0][b] * static_cast<float>(sums[t0][b]);
                ss[1] = ss[3] = scales[t1][b] * static_cast<float>(sums[t1][b]);
            }
        }
    }
    return {codes, pair_scales, blocks, pairs, scaled_sums};
}

template <int Pool>
FTT_DEVICE_INLINE relaxed_pairs build_pairs(const signed char *const *values, const float *const *scales, int nt, dim_t k) {
    thread_local std::vector<signed char> codes;
    thread_local std::vector<float> pair_scales;
    const dim_t blocks = k / 32;
    const int pairs = (nt + 1) / 2;
    if (codes.size() < static_cast<size_t>(pairs * blocks * 64)) {
        codes.resize(static_cast<size_t>(pairs * blocks * 64));
        pair_scales.resize(static_cast<size_t>(pairs * blocks * 4));
    }
    return fill_pairs(values, scales, nt, k, codes.data(), pair_scales.data());
}

template <int Pool>
FTT_DEVICE_INLINE relaxed_pairs build_pairs_with_sums(const signed char *const *values, const float *const *scales,
                                                      const int32_t *const *sums, int nt, dim_t k) {
    thread_local std::vector<signed char> codes;
    thread_local std::vector<float> pair_scales;
    thread_local std::vector<float> scaled_sums;
    const dim_t blocks = k / 32;
    const int pairs = (nt + 1) / 2;
    if (codes.size() < static_cast<size_t>(pairs * blocks * 64)) {
        codes.resize(static_cast<size_t>(pairs * blocks * 64));
        pair_scales.resize(static_cast<size_t>(pairs * blocks * 4));
        scaled_sums.resize(static_cast<size_t>(pairs * blocks * 4));
    }
    return fill_pairs(values, scales, nt, k, codes.data(), pair_scales.data(), sums, scaled_sums.data());
}

// out[r * 8 + t] for 4 rows and the 2 * np tokens of pairs [p0, p0 + np), np <= 4.
template <encoding Format, int NP>
FTT_TARGET_I8MM
void mmla_rows4_pairs(const unsigned char *rows, dim_t row_stride, const relaxed_pairs &pairs, int p0, dim_t k,
                      float *out) {
    float32x4_t acc[2][NP];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < NP; ++j)
            acc[i][j] = vdupq_n_f32(0.0f);
    const dim_t blocks = k / 32;
    for (dim_t b = 0; b < blocks; ++b) {
        int8x16_t w[2][4];
        float32x4_t dvec[2];
        for (int rp = 0; rp < 2; ++rp) {
            int8x16_t low0, high0, low1, high1;
            const unsigned char *b0 = rows + (2 * rp) * row_stride + b * block_bytes<Format>();
            const unsigned char *b1 = b0 + row_stride;
            block_codes<Format>(b0, low0, high0);
            block_codes<Format>(b1, low1, high1);
            w[rp][0] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(low0), vreinterpretq_s64_s8(low1)));
            w[rp][1] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(low0), vreinterpretq_s64_s8(low1)));
            w[rp][2] = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(high0), vreinterpretq_s64_s8(high1)));
            w[rp][3] = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(high0), vreinterpretq_s64_s8(high1)));
            const float d0 = static_cast<float>(*reinterpret_cast<const __fp16 *>(b0));
            const float d1 = static_cast<float>(*reinterpret_cast<const __fp16 *>(b1));
            dvec[rp] = (float32x4_t){d0, d0, d1, d1};
        }
        for (int j = 0; j < NP; ++j) {
            const signed char *x = pairs.codes + ((p0 + j) * pairs.blocks + b) * 64;
            const int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
            const float32x4_t svec = vld1q_f32(pairs.scales + ((p0 + j) * pairs.blocks + b) * 4);
            for (int rp = 0; rp < 2; ++rp) {
                int32x4_t sum = neon_smmla(vdupq_n_s32(0), w[rp][0], x0);
                sum = neon_smmla(sum, w[rp][1], x1);
                sum = neon_smmla(sum, w[rp][2], x2);
                sum = neon_smmla(sum, w[rp][3], x3);
                acc[rp][j] = vfmaq_f32(acc[rp][j], vcvtq_f32_s32(sum), vmulq_f32(dvec[rp], svec));
            }
        }
    }
    for (int rp = 0; rp < 2; ++rp)
        for (int j = 0; j < NP; ++j) {
            out[(2 * rp) * 8 + 2 * j] = vgetq_lane_f32(acc[rp][j], 0);
            out[(2 * rp) * 8 + 2 * j + 1] = vgetq_lane_f32(acc[rp][j], 1);
            out[(2 * rp + 1) * 8 + 2 * j] = vgetq_lane_f32(acc[rp][j], 2);
            out[(2 * rp + 1) * 8 + 2 * j + 1] = vgetq_lane_f32(acc[rp][j], 3);
        }
}

// ---- relaxed tile v3: 8 weight rows decoded once into the SMMLA operand layout, then 8 rows x 4 tokens per pass ----
// v2 decodes a row group's blocks again for every 4 token pairs; v3 decodes them once per call (codes as the four
// row-pair-interleaved SMMLA operands, scales as [d0, d0, d1, d1]) and runs a 4 row pair x 2 token pair register
// tile. Per (row, token) the block int32 totals and the block-ordered fma are mmla_rows4_pairs's: bit-identical to v2.
struct predecoded_rows8 {
    const signed char *codes = nullptr;  // [block][row pair][4][16]
    const float *scales = nullptr;       // [block][row pair][4]: d (Q6_K: the first 16 elements' d * scale)
    const float *scales_high = nullptr;  // Q6_K: [block][row pair][4], the second 16 elements' d * scale
    const float *mins = nullptr;         // Q4_1: [block][row pair][4], m
    dim_t blocks = 0;
};

template <encoding Format>
constexpr bool predecode_supported() {
    return Format == encoding::q4_0 || Format == encoding::q8_0 || Format == encoding::q4_1
        || Format == encoding::q5_0 || Format == encoding::q6_k;
}

// One 32-element block of a row as signed int8 codes (elements 0-15, 16-31), its scale(s) and min. The values are
// d * code (+ m for Q4_1); Q6_K's two 16-element halves have their own d * scale.
template <encoding Format>
FTT_DEVICE_INLINE void decode_block_int8(const unsigned char *row, dim_t b, int8x16_t &low, int8x16_t &high, float &d,
                                         float &d_high, float &m) {
    d_high = 0.0f;
    m = 0.0f;
    if constexpr (Format == encoding::q6_k) {
        const unsigned char *super = row + (b / 8) * 210;
        const int bb = static_cast<int>(b % 8), half = bb / 4, sub = bb % 4;
        const unsigned char *ql = super + half * 64 + (sub % 2) * 32;
        uint8x16_t l0 = vld1q_u8(ql), l1 = vld1q_u8(ql + 16);
        if (sub / 2) {
            l0 = vshrq_n_u8(l0, 4);
            l1 = vshrq_n_u8(l1, 4);
        }
        l0 = vandq_u8(l0, vdupq_n_u8(15));
        l1 = vandq_u8(l1, vdupq_n_u8(15));
        const int8x16_t shift = vdupq_n_s8(static_cast<signed char>(-2 * sub));
        const unsigned char *qh = super + 128 + half * 32;
        const uint8x16_t h0 = vandq_u8(vshlq_u8(vld1q_u8(qh), shift), vdupq_n_u8(3));
        const uint8x16_t h1 = vandq_u8(vshlq_u8(vld1q_u8(qh + 16), shift), vdupq_n_u8(3));
        low = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l0, vshlq_n_u8(h0, 4))), vdupq_n_s8(32));
        high = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l1, vshlq_n_u8(h1, 4))), vdupq_n_s8(32));
        const float dd = static_cast<float>(*reinterpret_cast<const __fp16 *>(super + 208));
        d = dd * static_cast<float>(static_cast<signed char>(super[192 + 2 * bb]));
        d_high = dd * static_cast<float>(static_cast<signed char>(super[192 + 2 * bb + 1]));
    } else {
        const unsigned char *block = row + b * block_bytes<Format>();
        d = static_cast<float>(*reinterpret_cast<const __fp16 *>(block));
        if constexpr (Format == encoding::q4_0 || Format == encoding::q8_0) {
            block_codes<Format>(block, low, high);
        } else if constexpr (Format == encoding::q4_1) {
            const uint8x16_t packed = vld1q_u8(block + 4);
            low = vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15)));
            high = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
            m = static_cast<float>(*reinterpret_cast<const __fp16 *>(block + 2));
        } else {  // q5_0
            const uint8x16_t packed = vld1q_u8(block + 6);
            low = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(vandq_u8(packed, vdupq_n_u8(15)),
                                                        vshlq_n_u8(q5_high_bits(block + 2, 0), 4))), vdupq_n_s8(16));
            high = vsubq_s8(vreinterpretq_s8_u8(vaddq_u8(vshrq_n_u8(packed, 4),
                                                         vshlq_n_u8(q5_high_bits(block + 2, 1), 4))), vdupq_n_s8(16));
        }
    }
}

template <encoding Format>
FTT_DEVICE_INLINE predecoded_rows8 predecode_rows8(const unsigned char *rows, dim_t row_stride, dim_t k) {
    thread_local std::vector<signed char> codes;
    thread_local std::vector<float> scales;
    const dim_t blocks = k / 32;
    constexpr bool split = Format == encoding::q6_k, with_min = Format == encoding::q4_1;
    const size_t per = static_cast<size_t>(blocks * 4 * 4);
    if (codes.size() < static_cast<size_t>(blocks * 4 * 64)) codes.resize(static_cast<size_t>(blocks * 4 * 64));
    if (scales.size() < 3 * per) scales.resize(3 * per);
    float *sc_low = scales.data(), *sc_high = scales.data() + per, *sc_min = scales.data() + 2 * per;
    for (dim_t b = 0; b < blocks; ++b) {
        for (int rp = 0; rp < 4; ++rp) {
            int8x16_t low0, high0, low1, high1;
            float d0, d0h, m0, d1, d1h, m1;
            decode_block_int8<Format>(rows + (2 * rp) * row_stride, b, low0, high0, d0, d0h, m0);
            decode_block_int8<Format>(rows + (2 * rp + 1) * row_stride, b, low1, high1, d1, d1h, m1);
            signed char *dst = codes.data() + (b * 4 + rp) * 64;
            vst1q_s8(dst, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(low0), vreinterpretq_s64_s8(low1))));
            vst1q_s8(dst + 16, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(low0), vreinterpretq_s64_s8(low1))));
            vst1q_s8(dst + 32, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(high0), vreinterpretq_s64_s8(high1))));
            vst1q_s8(dst + 48, vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(high0), vreinterpretq_s64_s8(high1))));
            const dim_t at = (b * 4 + rp) * 4;
            sc_low[at] = sc_low[at + 1] = d0;
            sc_low[at + 2] = sc_low[at + 3] = d1;
            if constexpr (split) {
                sc_high[at] = sc_high[at + 1] = d0h;
                sc_high[at + 2] = sc_high[at + 3] = d1h;
            }
            if constexpr (with_min) {
                sc_min[at] = sc_min[at + 1] = m0;
                sc_min[at + 2] = sc_min[at + 3] = m1;
            }
        }
    }
    return {codes.data(), sc_low, split ? sc_high : nullptr, with_min ? sc_min : nullptr, blocks};
}

// out tile[(rp * 2 + j) * 4 + lane] = [r0t0, r0t1, r1t0, r1t1] of row pair rp and token pair p0 + j, NP <= 2. Split:
// the two 16-element halves of a block are scaled separately (Q6_K). Min: + m * s * (block sum) per block (Q4_1).
template <int NP, bool Split, bool Min>
FTT_TARGET_I8MM
inline void mmla_pre8_pairs(const predecoded_rows8 &w, const relaxed_pairs &pairs, int p0, float *tile) {
    float32x4_t acc[4][NP];
    for (int rp = 0; rp < 4; ++rp)
        for (int j = 0; j < NP; ++j)
            acc[rp][j] = vdupq_n_f32(0.0f);
    const dim_t blocks = w.blocks;
    for (dim_t b = 0; b < blocks; ++b) {
        const signed char *wb = w.codes + b * 4 * 64;
        const signed char *xb[NP];
        for (int j = 0; j < NP; ++j)
            xb[j] = pairs.codes + ((p0 + j) * pairs.blocks + b) * 64;
        int32x4_t sum[4][NP];
        int32x4_t sum_high[Split ? 4 : 1][Split ? NP : 1];
        for (int rp = 0; rp < 4; ++rp)
            for (int j = 0; j < NP; ++j) {
                sum[rp][j] = vdupq_n_s32(0);
                if constexpr (Split) sum_high[rp][j] = vdupq_n_s32(0);
            }
        for (int g = 0; g < 4; ++g) {
            int8x16_t x[NP];
            for (int j = 0; j < NP; ++j)
                x[j] = vld1q_s8(xb[j] + g * 16);
            for (int rp = 0; rp < 4; ++rp) {
                const int8x16_t wv = vld1q_s8(wb + rp * 64 + g * 16);
                for (int j = 0; j < NP; ++j) {
                    if constexpr (Split) {
                        if (g < 2) sum[rp][j] = neon_smmla(sum[rp][j], wv, x[j]);
                        else sum_high[rp][j] = neon_smmla(sum_high[rp][j], wv, x[j]);
                    } else {
                        sum[rp][j] = neon_smmla(sum[rp][j], wv, x[j]);
                    }
                }
            }
        }
        for (int j = 0; j < NP; ++j) {
            const float32x4_t svec = vld1q_f32(pairs.scales + ((p0 + j) * pairs.blocks + b) * 4);
            for (int rp = 0; rp < 4; ++rp) {
                const dim_t at = (b * 4 + rp) * 4;
                acc[rp][j] = vfmaq_f32(acc[rp][j], vcvtq_f32_s32(sum[rp][j]), vmulq_f32(vld1q_f32(w.scales + at), svec));
                if constexpr (Split)
                    acc[rp][j] = vfmaq_f32(acc[rp][j], vcvtq_f32_s32(sum_high[rp][j]),
                                           vmulq_f32(vld1q_f32(w.scales_high + at), svec));
                if constexpr (Min)
                    acc[rp][j] = vfmaq_f32(acc[rp][j], vld1q_f32(w.mins + at),
                                           vld1q_f32(pairs.scaled_sums + ((p0 + j) * pairs.blocks + b) * 4));
            }
        }
    }
    for (int rp = 0; rp < 4; ++rp)
        for (int j = 0; j < NP; ++j)
            vst1q_f32(tile + (rp * 2 + j) * 4, acc[rp][j]);
}

// ---- BF16 prefill GEMM (FTT_PREFILL_RELAXED=2): weights dequantized once per call, no per-block epilogue ----
// The Hexagon v73 W8A16 form on an i8mm/bf16 CPU: a group of 8 weight rows is dequantized to bf16(q * d) once per
// call into a row-pair interleaved tile, the call's token rows are packed once into token-pair interleaved bf16, and
// BFMMLA (2x2 outputs over 4 k per instruction, f32 accumulation) runs the plain GEMM.
#if defined(__clang__)
#define FTT_TARGET_BF16 __attribute__((target("bf16")))
#elif defined(__GNUC__)
#define FTT_TARGET_BF16 __attribute__((target("+bf16")))
#else
#define FTT_TARGET_BF16
#endif

FTT_DEVICE_INLINE bool bf16_available() {
#if defined(__linux__) && defined(__aarch64__)
    return (getauxval(AT_HWCAP2) & (1UL << 14)) != 0;  // HWCAP2_BF16
#elif defined(__APPLE__)
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_BF16", &value, &size, nullptr, 0) == 0 && value != 0;
#else
    return false;
#endif
}

// round-to-nearest-even f32 -> bf16 bits, scalar
FTT_DEVICE_INLINE uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return static_cast<uint16_t>((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// 4 f32 -> 4 bf16 bits (RNE; dequantized weights are finite)
FTT_DEVICE_INLINE uint16x4_t bf16_bits4(float32x4_t v) {
    uint32x4_t u = vreinterpretq_u32_f32(v);
    const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
    u = vaddq_u32(u, vaddq_u32(vdupq_n_u32(0x7fffu), lsb));
    return vmovn_u32(vshrq_n_u32(u, 16));
}

// one 32-element block of a Q4_0 / Q8_0 row as f32 q * d, 8 vectors in element order
template <encoding Format>
FTT_DEVICE_INLINE void dequant_block(const unsigned char *block, float32x4_t *out) {
    const float d = static_cast<float>(*reinterpret_cast<const __fp16 *>(block));
    int8x16_t low, high;
    block_codes<Format>(block, low, high);
    const int16x8_t parts[4] = {vmovl_s8(vget_low_s8(low)), vmovl_s8(vget_high_s8(low)),
                                vmovl_s8(vget_low_s8(high)), vmovl_s8(vget_high_s8(high))};
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(parts[i]))), d);
        out[2 * i + 1] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(parts[i]))), d);
    }
}

// 8 weight rows -> tile[rp][k / 4][8] bf16: [row 2rp k..k+3 | row 2rp+1 k..k+3]
template <encoding Format>
FTT_DEVICE_INLINE void dequant_rows8(const unsigned char *rows, dim_t row_stride, dim_t k, uint16_t *tile) {
    const dim_t blocks = k / 32;
    for (int rp = 0; rp < 4; ++rp) {
        uint16_t *dst = tile + rp * (k / 4) * 8;
        for (dim_t b = 0; b < blocks; ++b) {
            float32x4_t r0[8], r1[8];
            dequant_block<Format>(rows + (2 * rp) * row_stride + b * block_bytes<Format>(), r0);
            dequant_block<Format>(rows + (2 * rp + 1) * row_stride + b * block_bytes<Format>(), r1);
            for (int g = 0; g < 8; ++g)
                vst1q_u16(dst + (b * 8 + g) * 8, vcombine_u16(bf16_bits4(r0[g]), bf16_bits4(r1[g])));
        }
    }
}

// token rows [m][k] (bf16 or f32) -> packed[mp][k / 4][8]: [token 2mp k..k+3 | token 2mp+1 k..k+3]; an odd tail
// pairs the last token with itself
template <class T>
FTT_DEVICE_INLINE void pack_tokens_bf16(const T *source, dim_t source_stride, dim_t m, dim_t k, uint16_t *packed) {
    for (dim_t mp = 0; mp < (m + 1) / 2; ++mp) {
        const T *t0 = source + (2 * mp) * source_stride;
        const T *t1 = source + (2 * mp + 1 < m ? 2 * mp + 1 : 2 * mp) * source_stride;
        uint16_t *dst = packed + mp * (k / 4) * 8;
        for (dim_t j = 0; j < k / 4; ++j)
            for (int i = 0; i < 4; ++i) {
                if constexpr (std::is_same_v<std::remove_cv_t<T>, float>) {
                    dst[j * 8 + i] = bf16_bits(t0[j * 4 + i]);
                    dst[j * 8 + 4 + i] = bf16_bits(t1[j * 4 + i]);
                } else {
                    static_assert(sizeof(T) == 2, "bf16 token rows");
                    std::memcpy(dst + j * 8 + i, t0 + j * 4 + i, 2);
                    std::memcpy(dst + j * 8 + 4 + i, t1 + j * 4 + i, 2);
                }
            }
    }
}

FTT_TARGET_BF16
FTT_DEVICE_INLINE float32x4_t neon_bfmmla(float32x4_t acc, uint16x8_t a, uint16x8_t b) {
    __asm__("bfmmla %0.4s, %1.8h, %2.8h" : "+w"(acc) : "w"(a), "w"(b));
    return acc;
}

// 8 tile rows x the 4 tokens of pairs mp0, mp0 + 1; acc_out[(rp * 2 + tp) * 4 ..] = [r0t0, r0t1, r1t0, r1t1]
FTT_TARGET_BF16
inline void bf16_kernel_8x4(const uint16_t *tile, const uint16_t *packed, dim_t mp0, dim_t k, float *acc_out) {
    float32x4_t acc[4][2];
    for (int i = 0; i < 4; ++i)
        acc[i][0] = acc[i][1] = vdupq_n_f32(0.0f);
    const dim_t steps = k / 4;
    const uint16_t *x0 = packed + mp0 * steps * 8;
    const uint16_t *x1 = x0 + steps * 8;
    for (dim_t j = 0; j < steps; ++j) {
        const uint16x8_t b0 = vld1q_u16(x0 + j * 8), b1 = vld1q_u16(x1 + j * 8);
        for (int rp = 0; rp < 4; ++rp) {
            const uint16x8_t a = vld1q_u16(tile + (rp * steps + j) * 8);
            acc[rp][0] = neon_bfmmla(acc[rp][0], a, b0);
            acc[rp][1] = neon_bfmmla(acc[rp][1], a, b1);
        }
    }
    for (int rp = 0; rp < 4; ++rp)
        for (int tp = 0; tp < 2; ++tp)
            vst1q_f32(acc_out + (rp * 2 + tp) * 4, acc[rp][tp]);
}

} // namespace detail
#endif

#if defined(FTT_QUANTIZED_INT8)
struct detail_relaxed_pairs {
    detail::relaxed_pairs pairs;
    int count = 0;
};
#else
struct detail_relaxed_pairs {
    struct { const signed char *codes = nullptr; int pairs = 0; } pairs;
    int count = 0;
};
#endif

// Quantizes once per kernel so every weight row of the call shares it. The
// ordered formats and a k that is not a multiple of 32 keep the fp32 path.
template <encoding Format, class T>
FTT_DEVICE_INLINE prepared_source<T> prepare(const T *source, dim_t k) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr ((Format == encoding::q4_0 || Format == encoding::q4_1 || Format == encoding::q5_0
                   || Format == encoding::q8_0 || Format == encoding::q6_k)
                  && detail::neon_source<T>::supported) {
        if (k > 0 && k % 32 == 0)
            return detail::quantize_row(source, k);
    }
#endif
    return {source, nullptr, nullptr, nullptr, nullptr};
}

// prepare() for row `slot` of a `rows`-row call: every slot keeps its own quantized copy. Pool selects separate
// storage, so prepared rows of different lengths (or of different uses in one kernel) never share it.
template <encoding Format, int Pool = 0, class T>
FTT_DEVICE_INLINE prepared_source<T> prepare_slot(const T *source, dim_t k, dim_t slot, dim_t rows) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr ((Format == encoding::q4_0 || Format == encoding::q4_1 || Format == encoding::q5_0
                   || Format == encoding::q8_0 || Format == encoding::q6_k)
                  && detail::neon_source<T>::supported) {
        if (k > 0 && k % 32 == 0)
            return detail::quantize_row_slot<Pool>(source, k, slot, rows);
    }
#endif
    (void)slot;
    (void)rows;
    return {source, nullptr, nullptr, nullptr, nullptr};
}

template <encoding Format, class T>
FTT_DEVICE_INLINE float dot(const prepared_source<T> &prepared, const unsigned char *row, dim_t k) {
#if defined(FTT_QUANTIZED_INT8)
    if (prepared.values)
        return detail::dot_int8<Format>(prepared.values, prepared.scales, prepared.block_sums,
                                        prepared.corrections, row, k);
#endif
    return dot<Format>(prepared.source, row, k);
}

// dot() against R consecutive weight rows sharing one stride (a 4-row group of
// the multi-row MoE kernels): every row's result equals
// dot(prepared, rows + r * row_stride, k) bit for bit, the rows merely
// interleave so their chains overlap. Formats outside the fast multi-row path
// and a non-quantized activation fall back to the per-row forms.
template <encoding Format, int R = 4, class T>
FTT_DEVICE_INLINE void dot_rows(const prepared_source<T> &prepared, const unsigned char *rows,
                                dim_t row_stride, dim_t k, float *out) {
#if defined(FTT_QUANTIZED_INT8)
    if (prepared.values) {
        detail::dot_rows_int8<Format, R>(prepared.values, prepared.scales, prepared.block_sums,
                                         prepared.corrections, rows, row_stride, k, out);
        return;
    }
#endif
    for (int r = 0; r < R; ++r)
        out[r] = dot<Format>(prepared.source, rows + r * row_stride, k);
}

// The router phase: R fp32 weight rows against one activation, 16 elements per
// step. The activation load serves all R rows and the rows' vfma chains
// overlap; per row the accumulate order and the final horizontal reduce match
// the single-row router loop this replaces, so a row's logit is unchanged.
template <int R = 4, class T>
FTT_DEVICE_INLINE void dot_rows_f32(const float *rows, dim_t row_stride, dim_t k, const T *source,
                                    float *out) {
#if defined(FTT_QUANTIZED_NEON)
    if constexpr (detail::neon_source<T>::supported) {
        float32x4_t sums[R];
        for (int r = 0; r < R; ++r)
            sums[r] = vdupq_n_f32(0.0f);
        dim_t feature = 0;
        for (; feature + 16 <= k; feature += 16) {
            const float32x4x4_t value = detail::neon_source<T>::load(source + feature);
            for (int r = 0; r < R; ++r) {
                const float *row = rows + r * row_stride + feature;
                sums[r] = vfmaq_f32(sums[r], value.val[0], vld1q_f32(row));
                sums[r] = vfmaq_f32(sums[r], value.val[1], vld1q_f32(row + 4));
                sums[r] = vfmaq_f32(sums[r], value.val[2], vld1q_f32(row + 8));
                sums[r] = vfmaq_f32(sums[r], value.val[3], vld1q_f32(row + 12));
            }
        }
        for (int r = 0; r < R; ++r)
            out[r] = vaddvq_f32(sums[r]);
        for (; feature < k; ++feature)
            for (int r = 0; r < R; ++r)
                out[r] += to_float(source[feature]) * rows[r * row_stride + feature];
        return;
    }
#endif
    for (int r = 0; r < R; ++r)
        out[r] = 0.0f;
    for (dim_t feature = 0; feature < k; ++feature) {
        const float value = to_float(source[feature]);
        for (int r = 0; r < R; ++r)
            out[r] += value * rows[r * row_stride + feature];
    }
}

// out[r * nt + t] = dot(*prepared[t], rows + r * row_stride, k) for nt <= 8 token rows, bit for bit, every weight
// block decoded once for all of them (prefill). Formats without the tile path, or an activation that was not
// quantized, take the per-pair dot().
template <encoding Format, int R, int NT, class T>
FTT_DEVICE_INLINE void dot_tile_fixed(const prepared_source<T> *const *prepared, const unsigned char *rows,
                                      dim_t row_stride, dim_t k, float *out) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (Format == encoding::q4_0 || Format == encoding::q4_1 || Format == encoding::q5_0
                  || Format == encoding::q8_0) {
        bool quantized = k % 32 == 0;
        for (int t = 0; t < NT; ++t)
            quantized = quantized && prepared[t]->values != nullptr;
        static const bool sdot = detail::sdot_available();
        if (quantized && sdot) {
            const signed char *values[NT];
            const float *scales[NT];
            const int32_t *block_sums[NT];
            for (int t = 0; t < NT; ++t) {
                values[t] = prepared[t]->values;
                scales[t] = prepared[t]->scales;
                block_sums[t] = prepared[t]->block_sums;
            }
            detail::dot_tile_sdot<Format, R, NT>(values, scales, block_sums, rows, row_stride, k, out);
            return;
        }
    }
#endif
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < NT; ++t)
            out[r * NT + t] = dot<Format>(*prepared[t], rows + r * row_stride, k);
}

template <encoding Format, int R, class T>
FTT_DEVICE_INLINE void dot_tile(const prepared_source<T> *const *prepared, int nt, const unsigned char *rows,
                                dim_t row_stride, dim_t k, float *out) {
    switch (nt) {
    case 1: dot_tile_fixed<Format, R, 1>(prepared, rows, row_stride, k, out); return;
    case 2: dot_tile_fixed<Format, R, 2>(prepared, rows, row_stride, k, out); return;
    case 3: dot_tile_fixed<Format, R, 3>(prepared, rows, row_stride, k, out); return;
    case 4: dot_tile_fixed<Format, R, 4>(prepared, rows, row_stride, k, out); return;
    case 5: dot_tile_fixed<Format, R, 5>(prepared, rows, row_stride, k, out); return;
    case 6: dot_tile_fixed<Format, R, 6>(prepared, rows, row_stride, k, out); return;
    case 7: dot_tile_fixed<Format, R, 7>(prepared, rows, row_stride, k, out); return;
    default: dot_tile_fixed<Format, R, 8>(prepared, rows, row_stride, k, out); return;
    }
}

// Relaxed prefill products (FTT_PREFILL_RELAXED=1 at run time): out[r * 4 + t] for 4 weight rows (one stride) and
// nt <= 4 token activations; i8mm per-block int32 totals, so results differ from dot() in the last bits. Falls back
// to the exact dot_tile when the format, the activations or the CPU do not allow it.
// FTT_PREFILL_RELAXED: unset/0 exact (bit-identical to decode), 1 i8mm tiles, 2 the dense projections as BF16
// GEMM over weights dequantized per 8-row group (BFMMLA) and the MoE as 1.
FTT_DEVICE_INLINE int prefill_mode() {
    static const int mode = [] {
        const char *value = std::getenv("FTT_PREFILL_RELAXED");
#if defined(FTT_QUANTIZED_INT8)
        if (value == nullptr || !detail::i8mm_available()) return 0;
        if (value[0] == '2' && detail::bf16_available()) return 2;
        return value[0] == '1' || value[0] == '2' ? 1 : 0;
#else
        (void)value;
        return 0;
#endif
    }();
    return mode;
}

FTT_DEVICE_INLINE bool prefill_relaxed() { return prefill_mode() >= 1; }
FTT_DEVICE_INLINE bool prefill_bf16() { return prefill_mode() == 2; }

template <encoding Format, class T>
FTT_DEVICE_INLINE void dot_tile_4rows(const prepared_source<T> *const *prepared, int nt, const unsigned char *rows,
                                      dim_t row_stride, dim_t k, float *out) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (Format == encoding::q4_0 || Format == encoding::q8_0) {
        bool quantized = prefill_relaxed() && k % 32 == 0 && nt >= 1 && nt <= 4;
        for (int t = 0; t < nt && quantized; ++t)
            quantized = prepared[t]->values != nullptr;
        if (quantized) {
            const signed char *values[4];
            const float *scales[4];
            for (int t = 0; t < 4; ++t) {
                const int src = t < nt ? t : nt - 1;  // padding tokens repeat the last one; their results are dropped
                values[t] = prepared[src]->values;
                scales[t] = prepared[src]->scales;
            }
            float tile[16];
            detail::mmla_tile_4x4<Format>(rows, row_stride, values, scales, k, tile);
            for (int r = 0; r < 4; ++r)
                for (int t = 0; t < nt; ++t)
                    out[r * 4 + t] = tile[r * 4 + t];
            return;
        }
    }
#endif
    for (int r = 0; r < 4; ++r) {
        float row_out[8];
        dot_tile<Format, 1>(prepared, nt, rows + r * row_stride, 0, k, row_out);
        for (int t = 0; t < nt; ++t)
            out[r * 4 + t] = row_out[t];
    }
}

// Relaxed v2 front end: the prepared tokens of one call (or of one expert) interleaved per pair, then 4 weight rows
// against all of them. Caller: relaxed_tokens<Format, Pool>(prepared, nt, k) once, relaxed_rows4(...) per row group.
template <encoding Format, int Pool, class T>
FTT_DEVICE_INLINE detail_relaxed_pairs relaxed_tokens(const prepared_source<T> *const *prepared, int nt, dim_t k) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (detail::predecode_supported<Format>()) {
        bool ok = prefill_relaxed() && k % (Format == encoding::q6_k ? 256 : 32) == 0 && nt >= 1 && nt <= 512;
        for (int t = 0; t < nt && ok; ++t)
            ok = prepared[t]->values != nullptr;
        if (ok) {
            thread_local std::vector<const signed char *> values;
            thread_local std::vector<const float *> scales;
            thread_local std::vector<const int32_t *> sums;
            values.resize(static_cast<size_t>(nt));
            scales.resize(static_cast<size_t>(nt));
            sums.resize(static_cast<size_t>(nt));
            for (int t = 0; t < nt; ++t) {
                values[static_cast<size_t>(t)] = prepared[t]->values;
                scales[static_cast<size_t>(t)] = prepared[t]->scales;
                sums[static_cast<size_t>(t)] = prepared[t]->block_sums;
            }
            if constexpr (Format == encoding::q4_1)
                return {detail::build_pairs_with_sums<Pool>(values.data(), scales.data(), sums.data(), nt, k), nt};
            else
                return {detail::build_pairs<Pool>(values.data(), scales.data(), nt, k), nt};
        }
    }
#endif
    (void)prepared;
    (void)k;
    return {{}, nt};
}

// relaxed_tokens into caller storage (codes: ceil(nt / 2) * k bytes x 2, scales: ceil(nt / 2) * k / 8 floats), e.g. one
// shared set per expert that every worker reads. An empty set (exact fallback) when relaxed_tokens would give one.
template <encoding Format, class T>
FTT_DEVICE_INLINE detail_relaxed_pairs relaxed_tokens_into(const prepared_source<T> *const *prepared, int nt, dim_t k,
                                                           signed char *codes, float *scales) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (detail::predecode_supported<Format>() && Format != encoding::q4_1) {
        bool ok = prefill_relaxed() && k % (Format == encoding::q6_k ? 256 : 32) == 0 && nt >= 1;
        for (int t = 0; t < nt && ok; ++t)
            ok = prepared[t]->values != nullptr;
        if (ok) {
            const signed char *values[512];
            const float *row_scales[512];
            if (nt > 512) return {{}, nt};
            for (int t = 0; t < nt; ++t) {
                values[t] = prepared[t]->values;
                row_scales[t] = prepared[t]->scales;
            }
            return {detail::fill_pairs(values, row_scales, nt, k, codes, scales), nt};
        }
    }
#endif
    (void)prepared; (void)k; (void)codes; (void)scales;
    return {{}, nt};
}

// out[r * stride_out + t] for 4 weight rows (one stride) and every token of `tokens` (out row stride = stride_out).
// Without a relaxed pair set (format, CPU or FTT_PREFILL_RELAXED) it takes the exact dot_tile.
template <encoding Format, class T>
FTT_DEVICE_INLINE void relaxed_rows4(const detail_relaxed_pairs &tokens, const prepared_source<T> *const *prepared,
                                     const unsigned char *rows, dim_t row_stride, dim_t k, float *out, int stride_out) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (Format == encoding::q4_0 || Format == encoding::q8_0) {
        if (tokens.pairs.codes != nullptr) {
            float tile[32];
            for (int p0 = 0; p0 < tokens.pairs.pairs; p0 += 4) {
                const int np = tokens.pairs.pairs - p0 < 4 ? tokens.pairs.pairs - p0 : 4;
                switch (np) {
                case 1: detail::mmla_rows4_pairs<Format, 1>(rows, row_stride, tokens.pairs, p0, k, tile); break;
                case 2: detail::mmla_rows4_pairs<Format, 2>(rows, row_stride, tokens.pairs, p0, k, tile); break;
                case 3: detail::mmla_rows4_pairs<Format, 3>(rows, row_stride, tokens.pairs, p0, k, tile); break;
                default: detail::mmla_rows4_pairs<Format, 4>(rows, row_stride, tokens.pairs, p0, k, tile); break;
                }
                const int t_end = 2 * (p0 + np) < tokens.count ? 2 * (p0 + np) : tokens.count;
                for (int r = 0; r < 4; ++r)
                    for (int t = 2 * p0; t < t_end; ++t)
                        out[r * stride_out + t] = tile[r * 8 + (t - 2 * p0)];
            }
            return;
        }
    }
#endif
    for (int r = 0; r < 4; ++r)
        for (int t0 = 0; t0 < tokens.count; t0 += 8) {
            const int nt = tokens.count - t0 < 8 ? tokens.count - t0 : 8;
            float row_out[8];
            dot_tile<Format, 1>(prepared + t0, nt, rows + r * row_stride, 0, k, row_out);
            for (int t = 0; t < nt; ++t)
                out[r * stride_out + t0 + t] = row_out[t];
        }
}

// v3 front end: 8 weight rows (one stride) decoded once, then every token of `tokens`; the same values as two
// relaxed_rows4 calls. Without a relaxed pair set it falls back to relaxed_rows4 (the exact dot_tile).
template <encoding Format, class T>
FTT_DEVICE_INLINE void relaxed_rows8(const detail_relaxed_pairs &tokens, const prepared_source<T> *const *prepared,
                                     const unsigned char *rows, dim_t row_stride, dim_t k, float *out, int stride_out) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (detail::predecode_supported<Format>()) {
        constexpr bool split = Format == encoding::q6_k, with_min = Format == encoding::q4_1;
        if (tokens.pairs.codes != nullptr && (!with_min || tokens.pairs.scaled_sums != nullptr)) {
            const detail::predecoded_rows8 w = detail::predecode_rows8<Format>(rows, row_stride, k);
            float tile[32];
            for (int p0 = 0; p0 < tokens.pairs.pairs; p0 += 2) {
                const bool two = tokens.pairs.pairs - p0 >= 2;
                if (two)
                    detail::mmla_pre8_pairs<2, split, with_min>(w, tokens.pairs, p0, tile);
                else
                    detail::mmla_pre8_pairs<1, split, with_min>(w, tokens.pairs, p0, tile);
                const int np = two ? 2 : 1;
                for (int rp = 0; rp < 4; ++rp)
                    for (int j = 0; j < np; ++j)
                        for (int lane = 0; lane < 4; ++lane) {
                            const int t = 2 * (p0 + j) + (lane & 1);
                            if (t < tokens.count)
                                out[(2 * rp + (lane >> 1)) * stride_out + t] = tile[(rp * 2 + j) * 4 + lane];
                        }
            }
            return;
        }
    }
#endif
    relaxed_rows4<Format>(tokens, prepared, rows, row_stride, k, out, stride_out);
    relaxed_rows4<Format>(tokens, prepared, rows + 4 * row_stride, row_stride, k, out + 4 * stride_out, stride_out);
}

// BF16 prefill GEMM front end (FTT_PREFILL_RELAXED=2): bf16_pack_tokens once per call, then bf16_rows8 per group of 8
// weight rows (one stride): out[r * out_stride + t] for t < m. False when the format has no BF16 path.
template <class T>
FTT_DEVICE_INLINE const uint16_t *bf16_pack_tokens(const T *source, dim_t source_stride, dim_t m, dim_t k) {
#if defined(FTT_QUANTIZED_INT8)
    thread_local std::vector<uint16_t> packed;
    const dim_t pairs = (m + 1) / 2;
    const size_t need = static_cast<size_t>((pairs + 2) * (k / 4) * 8);
    if (packed.size() < need) packed.resize(need);
    detail::pack_tokens_bf16(source, source_stride, m, k, packed.data());
    // zero pairs past the end: the 4-token kernel reads one pair beyond an odd pair count
    std::memset(packed.data() + pairs * (k / 4) * 8, 0, static_cast<size_t>(2 * (k / 4) * 8) * 2);
    return packed.data();
#else
    (void)source; (void)source_stride; (void)m; (void)k;
    return nullptr;
#endif
}

template <encoding Format>
FTT_DEVICE_INLINE bool bf16_rows8(const unsigned char *rows, dim_t row_stride, const uint16_t *packed, dim_t m, dim_t k,
                                  float *out, dim_t out_stride) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (Format == encoding::q4_0 || Format == encoding::q8_0) {
        if (packed == nullptr || k % 32) return false;
        thread_local std::vector<uint16_t> tile;
        if (tile.size() < static_cast<size_t>(4 * (k / 4) * 8)) tile.resize(static_cast<size_t>(4 * (k / 4) * 8));
        detail::dequant_rows8<Format>(rows, row_stride, k, tile.data());
        const dim_t pairs = (m + 1) / 2;
        float acc[32];
        for (dim_t mp0 = 0; mp0 < pairs; mp0 += 2) {
            detail::bf16_kernel_8x4(tile.data(), packed, mp0, k, acc);
            for (int rp = 0; rp < 4; ++rp)
                for (int tp = 0; tp < 2; ++tp) {
                    const float *v = acc + (rp * 2 + tp) * 4;
                    const dim_t t0 = 2 * (mp0 + tp);
                    if (t0 < m) {
                        out[(2 * rp) * out_stride + t0] = v[0];
                        out[(2 * rp + 1) * out_stride + t0] = v[2];
                    }
                    if (t0 + 1 < m) {
                        out[(2 * rp) * out_stride + t0 + 1] = v[1];
                        out[(2 * rp + 1) * out_stride + t0 + 1] = v[3];
                    }
                }
        }
        return true;
    }
#endif
    (void)rows; (void)row_stride; (void)packed; (void)m; (void)k; (void)out; (void)out_stride;
    return false;
}

// Stream prefetch for the weight-row loops the kernels render: the artifact's
// rdata is a file mapping (no huge pages), so the first touch of every 4 KiB
// page pays a TLB walk that a weight stream must overlap with compute. The
// weight templates issue this a few KiB ahead of the row being computed; a
// row call itself is far too short to hide the walk, so the prefetch has to
// be issued from the row-group loop, not from inside dot().
//
// The distance is tunable at run time (FTT_PF_BYTES): the board measurement
// (2026-12-01) recovered the full ~41 GB/s anonymous rate only from ~8 KiB
// ahead, and the 4 KiB the call sites used for leaves DRAM latency and the
// page walk exposed at the measured ~25-41 GB/s file-mapping rates. Larger
// distances cover several row groups of the same expert stream.
FTT_DEVICE_INLINE void prefetch_bytes(const void *address) { FTT_PF(address); }

FTT_DEVICE_INLINE long prefetch_distance() {
    static const long distance = [] {
        const char *value = std::getenv("FTT_PF_BYTES");
        long bytes = value != nullptr ? std::atol(value) : FTT_CPU_PREFETCH_BYTES;
        return bytes > 0 ? bytes : 0;
    }();
    return distance;
}

} // namespace quantized
} // namespace ftt
