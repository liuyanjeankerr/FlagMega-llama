# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ctypes
import platform
import subprocess

import pytest

from flagmega.codegen.cpp.build import FTT_INCLUDE_DIR, cpu_aarch64_toolchain, toolchain_available

TARGET = "cpu-aarch64"
pytestmark = pytest.mark.skipif(
    platform.machine().lower() not in {"arm64", "aarch64"} or not toolchain_available(TARGET),
    reason="An AArch64 CPU C++ toolchain is required",
)

# `reference` is the software scalar model: ascending k pairs,
# `add_rno(acc, add_rno(p0, p1))`, subnormal products and pair sums flushed
# where the model flushes them.  The -DFTT_CPU_DOT_RNO build has to reproduce
# it bit for bit.  The default build only shares its products; every addition
# may round elsewhere, so a finite result has to sit inside a fraction of the
# sum of the model's own products, and a non-finite one has to be the model's
# (the kernel hands non-finite results back to the scalar model).
PROGRAM = r"""
#include "ftt/ftt.h"
#include <cmath>
#include <cstdio>
#include <vector>

using ftt::dim_t;

static unsigned int rng_state = 12345u;
static unsigned int rnd() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}

static unsigned short random_bf16(int mode) {
    unsigned short bits = 0;
    switch (mode) {
        case 0: {  // ordinary weight-like magnitudes
            float value = (float)((int)(rnd() % 20001) - 10000) / 4000.0f;
            ftt::bfloat16_t b = ftt::store_as(&b, value);
            __builtin_memcpy(&bits, &b, 2);
            break;
        }
        case 1: {  // every bit pattern, including inf/nan
            bits = (unsigned short)(rnd() & 0xffff);
            break;
        }
        case 2: {  // around and below the bf16 normal range
            int exponent = (int)(rnd() % 300) - 150;
            unsigned short frac = (unsigned short)(rnd() & 0x7f);
            bits = exponent >= -126 ? (unsigned short)(((exponent + 127) << 7) | frac) : frac;
            bits |= (unsigned short)((rnd() & 1) << 15);
            break;
        }
        default: {  // large, where pair sums overflow
            int exponent = 60 + (int)(rnd() % 60);
            bits = (unsigned short)(((exponent + 127) << 7) | (unsigned short)(rnd() & 0x7f));
            bits |= (unsigned short)((rnd() & 1) << 15);
            break;
        }
    }
    return bits;
}

static bool finite(float value) {
    return value - value == 0.0f;
}

struct Layout {
    dim_t k_lane, n_lane, k_group_stride, n_group_stride;
    dim_t at(dim_t row, dim_t k) const {
        return (k / k_lane) * k_group_stride + (row / n_lane) * n_group_stride
             + (row % n_lane) * k_lane + k % k_lane;
    }
};

static float reference(const std::vector<unsigned short> &w, const std::vector<unsigned short> &x,
                       const Layout &layout, dim_t row, dim_t k) {
    float acc = 0.0f;
    for (dim_t base = 0; base < k; base += 2) {
        float products[2];
        int count = 0;
        for (dim_t e = base; e < base + 2 && e < k; ++e) {
            ftt::bfloat16_t weight, source;
            __builtin_memcpy(&weight, &w[layout.at(row, e)], 2);
            __builtin_memcpy(&source, &x[e], 2);
            products[count++] = ftt::cpu_bf16_mul_rno(ftt::to_float(weight), ftt::to_float(source));
        }
        acc = count == 2 ? ftt::cpu_bf16_dot_pair_rno(acc, products[0], products[1])
                         : ftt::cpu_bf16_add_rno(acc, products[0]);
    }
    return acc;
}

// Sum of the model's products, plus one flushed product per element for the
// subnormal products the lane dot keeps.  `extreme` marks inputs whose sums
// can overflow in one order and not in another.
struct Bounds {
    double products;
    bool extreme;
};

static Bounds bounds(const std::vector<unsigned short> &w, const std::vector<unsigned short> &x,
                     const Layout &layout, dim_t row, dim_t k) {
    Bounds b{0.0, false};
    for (dim_t e = 0; e < k; ++e) {
        ftt::bfloat16_t weight, source;
        __builtin_memcpy(&weight, &w[layout.at(row, e)], 2);
        __builtin_memcpy(&source, &x[e], 2);
        const float lhs = ftt::to_float(weight);
        const float rhs = ftt::to_float(source);
        if (std::abs((double)lhs * (double)rhs) > 1e30) {
            b.extreme = true;
        }
        b.products += std::abs((double)ftt::cpu_bf16_mul_rno(lhs, rhs));
    }
    b.products += (double)k * std::ldexp(1.0, -126);
    return b;
}

static int check(bool exact) {
    const dim_t Ks[] = {16, 17, 32, 64, 1024};
    long long checked = 0, mismatches = 0;
    for (int mode = 0; mode < 4; ++mode) {
        for (dim_t k : Ks) {
            const Layout layout{16, 8, 16 * 8, 16};
            std::vector<unsigned short> w(static_cast<size_t>(layout.at(15, k - 1)) + 1);
            std::vector<unsigned short> x(static_cast<size_t>(k));
            for (auto &value : w) value = random_bf16(mode);
            for (auto &value : x) value = random_bf16(mode);
            auto at = [&](dim_t row, dim_t kk) { return layout.at(row, kk); };
            auto src = [&](dim_t kk) { return kk; };
            auto active = [&](dim_t) { return true; };
            ftt::cpu_detail::PackedDot dot(
                reinterpret_cast<const ftt::bfloat16_t *>(w.data()),
                reinterpret_cast<const ftt::bfloat16_t *>(x.data()), at, src, active, true);
            for (dim_t row = 0; row + 4 <= 16; row += 4) {
                for (unsigned mask = 1u; mask < 16u; ++mask) {
                    float sums[4];
                    dot.run(row, 4, mask, k, layout.k_lane, sums);
                    for (int i = 0; i < 4; ++i) {
                        if (!((mask >> i) & 1u)) continue;
                        const float got = sums[i];
                        const float expected = reference(w, x, layout, row + i, k);
                        unsigned int got_bits, want_bits;
                        __builtin_memcpy(&got_bits, &got, 4);
                        __builtin_memcpy(&want_bits, &expected, 4);
                        ++checked;
                        bool wrong = got_bits != want_bits;
                        if (wrong && !exact && finite(got)) {
                            const Bounds b = bounds(w, x, layout, row + i, k);
                            wrong = !finite(expected) ? !b.extreme
                                                       : !(std::abs((double)got - (double)expected)
                                                           <= 1e-3 * b.products);
                        }
                        if (wrong && mismatches++ < 3) {
                            std::printf("mismatch mode=%d k=%lld row=%lld got=%08x want=%08x\n",
                                        mode, (long long)k, (long long)(row + i), got_bits, want_bits);
                        }
                    }
                }
            }
        }
    }
    return mismatches == 0 && checked > 0 ? 0 : 1;
}

extern "C" int flagmega_packed_dot_check_exact() {
    return check(true);
}

extern "C" int flagmega_packed_dot_check_lanes() {
    return check(false);
}
"""


def _library(tmp_path, name, *extra_flags):
    toolchain = cpu_aarch64_toolchain()
    source = tmp_path / f"{name}.cpp"
    library = tmp_path / f"lib{name}.so"
    source.write_text(PROGRAM, encoding="utf-8")
    subprocess.run(
        [str(toolchain.compiler), "-std=c++20", "-O2", f"-I{FTT_INCLUDE_DIR}",
         f"-D{toolchain.arch_define}", *toolchain.target_flags, *extra_flags, "-fPIC", "-shared",
         str(source), "-o", str(library)],
        capture_output=True, text=True, check=True, timeout=300,
    )
    # Loaded exactly like an Artifact's generated package.
    return ctypes.CDLL(str(library))


def test_cpu_packed_dot_rno_build_matches_the_scalar_model(tmp_path):
    library = _library(tmp_path, "packed_dot_rno", "-DFTT_CPU_DOT_RNO")
    check = library.flagmega_packed_dot_check_exact
    check.restype = ctypes.c_int
    assert check() == 0


def test_cpu_packed_dot_default_build_keeps_the_products(tmp_path):
    library = _library(tmp_path, "packed_dot_lanes")
    library.flagmega_packed_dot_check_lanes.restype = ctypes.c_int
    assert library.flagmega_packed_dot_check_lanes() == 0
