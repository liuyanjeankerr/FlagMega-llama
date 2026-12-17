# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ctypes
import platform
import subprocess

import numpy as np
import pytest

from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR, cpu_aarch64_toolchain, toolchain_available

TARGET = "cpu-aarch64"
pytestmark = pytest.mark.skipif(
    platform.machine().lower() not in {"arm64", "aarch64"} or not toolchain_available(TARGET),
    reason="An AArch64 CPU C++ toolchain is required",
)

# A `k_major_n8_k16` weight of 16 rows: two n-groups, `KG` k groups. The buffer
# holds int8 tiles then the FP32 scales, as the rdata encoder writes them.
PROGRAM = r"""
#include "ftt/ftt.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using ftt::dim_t;

static unsigned int rng_state;
static unsigned int rnd() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}

static float random_source(int mode) {
    switch (mode) {
        case 0: {  // activation-like magnitudes
            return (float)((int)(rnd() % 20001) - 10000) / 4000.0f;
        }
        case 1: {  // around and below the bf16 normal range
            int exponent = (int)(rnd() % 300) - 150;
            float value = std::ldexp(1.0f + (float)(rnd() % 128) / 128.0f, exponent);
            return (rnd() & 1) ? -value : value;
        }
        case 2: {  // large
            return std::ldexp((float)(rnd() % 256) / 128.0f, (int)(rnd() % 20));
        }
        default: {  // exactly representable small integers: products and sums are exact
            return (float)((int)(rnd() % 33) - 16);
        }
    }
}

static ftt::bfloat16_t to_bf16(float value) {
    ftt::bfloat16_t b;
    __builtin_memcpy(&b, &value, 0);
    return ftt::store_as(&b, value);
}

struct Case {
    dim_t k_groups, n_groups;
    // The whole readonly buffer: int8 tiles, then the FP32 scales.
    std::vector<unsigned char> storage;
    std::vector<unsigned short> source;
    dim_t scalar_count() const { return k_groups * n_groups * 128; }
    const float *scale(dim_t row) const {
        return reinterpret_cast<const float *>(storage.data() + scalar_count()) + row;
    }
    dim_t at(dim_t row, dim_t k) const {
        return (k / 16) * (n_groups * 128) + (row / 8) * 128 + (row % 8) * 16 + k % 16;
    }
};

static Case make_case(dim_t k_groups, dim_t n_groups, dim_t k, int mode) {
    Case c;
    c.k_groups = k_groups;
    c.n_groups = n_groups;
    c.storage.assign((size_t)(k_groups * n_groups * 128 + 8 * n_groups * 4), 0);
    c.source.assign((size_t)(k_groups * 48 + 1), 0);
    for (dim_t row = 0; row < 8 * n_groups; ++row) {
        const int amplitude = 1 + (int)(rnd() % 127);
        for (dim_t g = 0; g < k_groups; ++g) {
            for (dim_t j = 0; j < 16; ++j) {
                c.storage[(size_t)c.at(row, g * 16 + j)] =
                    (unsigned char)((int)(rnd() % (2 * amplitude + 1)) - amplitude);
            }
        }
        float scale = std::ldexp(1.0f + (float)(rnd() % 128) / 128.0f, (int)(rnd() % 16) - 8);
        if (row % 7 == 3) {
            scale = 0.0f;
        }
        *reinterpret_cast<float *>(c.storage.data() + c.scalar_count() + (size_t)row * sizeof(float)) =
            scale;
    }
    for (auto &value : c.source) {
        float raw = random_source(mode);
        unsigned short bits;
        ftt::bfloat16_t b = to_bf16(raw);
        __builtin_memcpy(&bits, &b, 2);
        value = bits;
    }
    (void)k;
    return c;
}

// The sums of four rows for every mask, in bit patterns.
static std::vector<unsigned int> evaluate(const Case &c, dim_t k, int stride, int active_mode) {
    auto at = [&](dim_t row, dim_t kk) { return c.at(row, kk); };
    auto src = [&](dim_t kk) { return kk * stride; };
    auto active = [&](dim_t kk) {
        return active_mode == 0 || (kk % (dim_t)(active_mode + 1)) != 0;
    };
    std::vector<unsigned int> results;
    for (dim_t row = 0; row + 4 <= 8 * c.n_groups; row += 4) {
        ftt::cpu_detail::PackedDotInt8 dot(
            c.storage.data(),
            reinterpret_cast<const ftt::bfloat16_t *>(c.source.data()),
            c.scalar_count(), at, src, active, active_mode < 0,
            [](dim_t r) { return r; });
        for (int count = 1; count <= 4; ++count) {
            for (unsigned mask = 1u; mask < 16u; ++mask) {
                float sums[4];
                dot.run(row, count, mask, k, 16, sums);
                for (int i = 0; i < 4; ++i) {
                    unsigned int bits = 0;
                    __builtin_memcpy(&bits, &sums[i], 4);
                    results.push_back(bits);
                }
            }
        }
    }
    return results;
}

extern "C" int flagmega_int8_dot_check(unsigned int seed, int mode, int stride,
                                        int active_mode, int expect_neon) {
    rng_state = seed ? seed : 1u;
    const dim_t k_groups[] = {1, 2, 8, 65};
    const dim_t tails[] = {0, 1, 7, 15};
    long long checked = 0;
    for (dim_t groups : k_groups) {
        for (dim_t tail : tails) {
            for (dim_t n_groups = 1; n_groups <= 3; ++n_groups) {
                const dim_t k = groups * 16 - tail;
                const Case c = make_case(groups, n_groups, k, mode);
                const auto got = evaluate(c, k, stride, active_mode);
                // Independent reference: a double sum over the active k.
                std::vector<double> reference((size_t)(8 * n_groups), 0.0);
                std::vector<double> magnitude((size_t)(8 * n_groups), 0.0);
                std::vector<double> unscaled((size_t)(8 * n_groups), 0.0);
                for (dim_t row = 0; row < (dim_t)reference.size(); ++row) {
                    for (dim_t kk = 0; kk < k; ++kk) {
                        if (active_mode > 0 && (kk % (dim_t)(active_mode + 1)) == 0) continue;
                        float x;
                        unsigned short bits = c.source[(size_t)(kk * stride)];
                        ftt::bfloat16_t b;
                        __builtin_memcpy(&b, &bits, 2);
                        x = ftt::to_float(b);
                        const double term =
                            (double)x * (double)(signed char)c.storage[(size_t)c.at(row, kk)];
                        reference[(size_t)row] += term;
                        magnitude[(size_t)row] += std::abs(term);
                    }
                    const float scale = *c.scale(row);
                    unscaled[(size_t)row] = magnitude[(size_t)row];
                    reference[(size_t)row] *= scale;
                    magnitude[(size_t)row] *= std::abs(scale);
                }
                size_t index = 0;
                for (dim_t row = 0; row + 4 <= (dim_t)reference.size(); row += 4) {
                    for (int count = 1; count <= 4; ++count) {
                        for (unsigned mask = 1u; mask < 16u; ++mask) {
                            for (int i = 0; i < 4; ++i) {
                                const unsigned int bits = got[index++];
                                float value;
                                __builtin_memcpy(&value, &bits, 4);
                                // As the kernels call it: `count` only gates the vector path.
                                const bool active_row = ((mask >> i) & 1u) != 0;
                                const size_t r = (size_t)(row + i);
                                const double expected = active_row ? reference[r] : 0.0;
                                ++checked;
                                if (bits == 0x80000000u && !active_row) continue;
                                if (value == 0.0f && expected == 0.0) continue;
                                // fp32 overflows where the exact run sums or the scaled row
                                // sum pass FLT_MAX; the double reference does not.
                                if (std::isinf(value) && std::max(unscaled[r], magnitude[r]) > 3.4028234663852886e38) continue;
                                if (std::abs((double)value - expected) >
                                    1e-6 * magnitude[r] + 1e-30) {
                                    std::printf("wrong mode=%d stride=%d active=%d k=%lld row=%zu "
                                                "count=%d mask=%u got=%a want=%a\n",
                                                mode, stride, active_mode, (long long)k, r, count, mask,
                                                (double)value, expected);
                                    return 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#if defined(__ARM_NEON)
    const bool neon = true;
#else
    const bool neon = false;
#endif
    if (neon != (expect_neon != 0)) {
        std::printf("unexpected NEON availability\n");
        return 2;
    }
    return checked > 0 ? 0 : 3;
}
"""


def _build(tmp_path, name, *extra):
    toolchain = cpu_aarch64_toolchain()
    source = tmp_path / f"{name}.cpp"
    library = tmp_path / f"lib{name}.so"
    source.write_text(PROGRAM, encoding="utf-8")
    subprocess.run(
        [str(toolchain.compiler), "-std=c++20", "-O2", f"-I{FTT_INCLUDE_DIR}",
         f"-D{toolchain.arch_define}", *toolchain.target_flags, "-fPIC", "-shared", *extra,
         str(source), "-o", str(library)],
        capture_output=True, text=True, check=True, timeout=300,
    )
    return ctypes.CDLL(str(library)).flagmega_int8_dot_check


@pytest.mark.parametrize("mode", range(4))
@pytest.mark.parametrize("stride,active_mode", [(1, 0), (1, 2), (1, 3), (2, 0), (3, 5)])
def test_cpu_packed_int8_dot_neon_matches_the_scalar_path_and_a_double_sum(
    tmp_path, mode, stride, active_mode
):
    args = (0x9E3779B9, mode, stride, active_mode)
    vector = _build(tmp_path, "int8_neon")
    scalar = _build(tmp_path, "int8_scalar", "-U__ARM_NEON")
    assert vector(*args, 1) == 0
    # With NEON undefined every group takes the scalar path.
    assert scalar(*args, 0) == 0


def test_encode_packed_weight_int8_matches_its_logical_rows():
    import torch

    from flagmega.weight_quantization import (
        encode_packed_weight_int8,
        quantize_rows,
    )

    generator = torch.Generator().manual_seed(5)
    k_groups, n_groups = 5, 3
    weights = torch.randn((8 * n_groups, 16 * k_groups), generator=generator).bfloat16()
    zero = 8 * n_groups - 1
    weights[zero] = 0
    packed = np.zeros((k_groups * n_groups * 128,), dtype="<u2")
    for k_group in range(k_groups):
        for n_group in range(n_groups):
            for row in range(8):
                for k in range(16):
                    slot = k_group * (n_groups * 128) + n_group * 128 + row * 16 + k
                    value = weights[n_group * 8 + row, k_group * 16 + k]
                    packed[slot] = value.view(torch.int16).item() & 0xFFFF
    data, scales = encode_packed_weight_int8(packed.tobytes(), k_groups, n_groups)
    quantized, expected_scales = quantize_rows(weights.float().numpy())
    tiles = np.frombuffer(data, dtype=np.int8).reshape(k_groups, n_groups, 8, 16)
    decoded = tiles.transpose(1, 2, 0, 3).reshape(8 * n_groups, 16 * k_groups)
    assert np.array_equal(decoded, quantized)
    assert np.array_equal(np.frombuffer(scales, dtype="<f4"), expected_scales)
    # The zero row keeps a unit scale and exact zeros.
    assert expected_scales[zero] == 1.0 and not decoded[zero].any()
    # Symmetric per-row rounding is off by at most half a step, max|row| / 254,
    # and rounding the restored value to bf16 adds at most half a bf16 ulp.
    restored = torch.from_numpy(decoded.astype(np.float32) * expected_scales[:, None]).bfloat16()
    error = (restored.float() - weights.float()).abs()
    half_step = weights.float().abs().amax(dim=-1, keepdim=True) / 254
    assert (error <= half_step + restored.float().abs() * 2.0**-8).all()
