import os
from pathlib import Path
import shutil
import subprocess

import pytest

from flagmega.codegen.cpp.build import resolve_toolchain


SOURCE = r'''
#include <atomic>
#include <cassert>
#include <chrono>
#include <thread>
#include <vector>
#include "ftt/arch/cpu/primitive_ops.h"

int main() {
    using namespace ftt::arch;
    cpu_detail::prepare_launch();
    assert(!cpu_detail::validate_launch_team(4, 2, 0));
    assert(cpu_detail::launch_status.load() == -2);
    cpu_detail::prepare_launch();
    assert(cpu_detail::launch_status.load() == 0);

    unsigned int counter = 0;
    int sequence = 17;
    std::atomic<int> errors{0};
#pragma omp parallel num_threads(4)
    {
        set_cpu_thread(2);
        if (sequence != 17) {
            errors.fetch_add(1);
        }
        if (block_id() == 0 && thread_id() == 0) {
            cpu_deferred_store_index(&sequence, 0, 23);
        }
        grid_barrier(&counter, 2);
        if (sequence != 23) {
            errors.fetch_add(1);
        }
        if (block_id() == 0 && thread_id() == 0) {
            cpu_deferred_store_index(&sequence, 0, 29);
        }
        grid_barrier(&counter, 2);
        if (sequence != 29) {
            errors.fetch_add(1);
        }
    }
    assert(errors.load() == 0);
    assert(sequence == 29);
    assert(!cpu_detail::launch_failed());
    assert(counter == 4);

    for (int index = 0; index < 65; ++index) {
        cpu_detail::push_deferred_index_store(&sequence, index);
    }
    assert(cpu_detail::launch_status.load() == -5);
    cpu_detail::prepare_launch();
    assert(cpu_detail::launch_status.load() == 0);
    assert(cpu_detail::deferred_count.load() == 0);

    counter = 0;
    set_cpu_thread(1);
    grid_barrier(&counter, 2);
    assert(cpu_detail::launch_status.load() == -3);
    cpu_detail::prepare_launch();
    assert(cpu_detail::launch_status.load() == 0);
    assert(cpu_detail::grid_completions[0].load() == 0);
    assert(cpu_detail::deferred_count.load() == 0);

    std::atomic<int> active{0};
    std::atomic<int> maximum{0};
    std::atomic<int> launches{0};
    std::vector<std::thread> threads;
    for (int index = 0; index < 8; ++index) {
        threads.emplace_back([&] {
            std::lock_guard<std::mutex> guard(cpu_detail::launch_mutex);
            cpu_detail::prepare_launch();
            const int current = active.fetch_add(1) + 1;
            int observed = maximum.load();
            while (observed < current
                   && !maximum.compare_exchange_weak(observed, current)) {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            launches.fetch_add(1);
            active.fetch_sub(1);
        });
    }
    for (auto &thread : threads) {
        thread.join();
    }
    assert(launches.load() == 8);
    assert(maximum.load() == 1);
    return 0;
}
'''


REDUCE_SOURCE = r'''
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstring>
#include "ftt/arch/cpu/primitive_ops.h"
#include "ftt/primitive_ops.h"

#if defined(FTT_TEST_REQUIRE_SVE_DOT) && !defined(FTT_CPU_SVE_DOT)
#error "This test requires the SVE-BF16 dot implementation"
#endif

using namespace ftt;
using namespace ftt::arch;

float input_value(int lane, int component) {
    return (lane - 31) * 0.25f + component * 0.03125f;
}

template <int Width>
bool check_scalar(int lane) {
    const float actual = lane_group_reduce_sum<Width>(input_value(lane, 0));
    float expected = 0.0f;
    const int base = lane - lane % Width;
    for (int member = 0; member < Width; ++member) {
        expected += input_value(base + member, 0);
    }
    return std::memcmp(&actual, &expected, sizeof(float)) == 0;
}

template <int Width, int V>
bool check_vector(int lane) {
    float values[V];
    for (int component = 0; component < V; ++component) {
        values[component] = input_value(lane, component);
    }
    lane_group_reduce_sum_v<Width, V>(values);
    const int base = lane - lane % Width;
    for (int component = 0; component < V; ++component) {
        float expected = 0.0f;
        for (int member = 0; member < Width; ++member) {
            expected += input_value(base + member, component);
        }
        if (std::memcmp(&values[component], &expected, sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

template <int Count>
bool check_dot() {
    bf16_run_t<Count> lhs{}, rhs{};
    for (int index = 0; index < Count; ++index) {
        const ftt::bfloat16_t left = to_bfloat16((index - Count / 3) * 0.0625f);
        const ftt::bfloat16_t right = to_bfloat16((index % 11 - 5) * 0.125f);
        lhs.word[index / 2] |= static_cast<unsigned int>(left.bits) << ((index % 2) * 16);
        rhs.word[index / 2] |= static_cast<unsigned int>(right.bits) << ((index % 2) * 16);
    }
    float expected = 0.125f;
    for (int pair = 0; pair < Count / 2; ++pair) {
        expected = dot2_step(lhs, rhs, pair, expected);
    }
    const float actual = dot_run(lhs, rhs, 0.125f);
    return std::abs(actual - expected) <= 2e-5f * (1.0f + std::abs(expected));
}

int main() {
    std::atomic<int> errors{0};
    cpu_detail::prepare_launch();
#pragma omp parallel num_threads(64)
    {
        set_cpu_thread(64);
        const int lane = cpu_linear;
        if (!check_scalar<1>(lane) || !check_scalar<2>(lane)
            || !check_scalar<4>(lane) || !check_scalar<8>(lane)
            || !check_scalar<16>(lane) || !check_scalar<32>(lane)
            || !check_scalar<64>(lane)
            || !check_vector<1, 8>(lane) || !check_vector<2, 3>(lane)
            || !check_vector<4, 8>(lane) || !check_vector<8, 1>(lane)
            || !check_vector<16, 3>(lane) || !check_vector<32, 8>(lane)
            || !check_vector<64, 8>(lane)) {
            errors.fetch_add(1);
        }
    }
    assert(errors.load() == 0);
    assert(check_dot<8>());
    assert(check_dot<24>());
    assert(check_dot<72>());
    alignas(16) unsigned char source[2048] = {};
    const auto descriptor = sme_source_for(source, 128);
    assert(sme_source_ptr(descriptor) == source);
    return 0;
}
'''


def test_cpu_launch_primitives_and_recovery(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("A C++20 compiler is required")
    source = tmp_path / "cpu_launch_test.cpp"
    binary = tmp_path / "cpu_launch_test"
    source.write_text(SOURCE)
    include = (
        Path(__file__).parents[4]
        / "triton/flagmega/codegen/cpp/ftt/include"
    )
    command = [
        compiler,
        "-std=c++20",
        "-O1",
        "-pthread",
        "-DFTT_ARCH_CPU",
        "-DFTT_CPU_BARRIER_STUCK_SECONDS=0.5",
        f"-I{include}",
    ]
    if os.uname().sysname == "Darwin":
        libomp = Path("/opt/homebrew/opt/libomp")
        if not libomp.is_dir():
            pytest.skip("libomp is required for the native CPU launch test")
        command.extend(["-Xpreprocessor", "-fopenmp", f"-I{libomp / 'include'}"])
    else:
        command.append("-fopenmp")
    command.extend([str(source), "-o", str(binary)])
    if os.uname().sysname == "Darwin":
        command.extend([f"-L{libomp / 'lib'}", "-lomp"])
    subprocess.run(command, check=True, capture_output=True, text=True)
    subprocess.run([str(binary)], check=True, timeout=20)


@pytest.mark.parametrize("sve_dot", [False, True], ids=["serial", "sve"])
def test_cpu_lane_reductions_and_dot_runs(tmp_path, sve_dot):
    toolchain = resolve_toolchain("cpu-aarch64")
    compiler = str(toolchain.compiler)
    architecture_flags = tuple(
        flag for flag in toolchain.target_flags
        if flag != "-fopenmp" and not flag.startswith("-D")
    )
    if sve_dot:
        architecture_flags = (
            "-march=armv9.2-a+sve2+bf16",
            *(flag for flag in architecture_flags if not flag.startswith("-march=")),
        )
    source = tmp_path / "cpu_reduce_test.cpp"
    binary = tmp_path / ("cpu_reduce_sve" if sve_dot else "cpu_reduce_serial")
    if sve_dot:
        from flagmega.runtime.module import _cpu_host_isa

        host_isa = _cpu_host_isa()
        if host_isa is None or not {"sve2", "svebf16"}.issubset(host_isa):
            pytest.skip("The host CPU does not provide SVE2 and SVE-BF16")
        probe = subprocess.run(
            [compiler, *architecture_flags, "-dM", "-E", "-x", "c++", "/dev/null"],
            check=False, capture_output=True, text=True,
        )
        if probe.returncode != 0 or not (
            "__ARM_FEATURE_SVEBF16" in probe.stdout
            or "__ARM_FEATURE_SVE_BF16" in probe.stdout
        ):
            pytest.skip("SVE-BF16 is not available in the native compiler target")
    source.write_text(REDUCE_SOURCE)
    include = (
        Path(__file__).parents[4]
        / "triton/flagmega/codegen/cpp/ftt/include"
    )
    command = [
        compiler,
        *architecture_flags,
        "-std=c++20",
        "-O2",
        "-pthread",
        "-DFTT_ARCH_CPU",
        f"-I{include}",
    ]
    if not sve_dot:
        command.append("-DFTT_CPU_NO_SVE_DOT")
    else:
        command.append("-DFTT_TEST_REQUIRE_SVE_DOT")
    if os.uname().sysname == "Darwin":
        libomp = Path("/opt/homebrew/opt/libomp")
        if not libomp.is_dir():
            pytest.skip("libomp is required for the native CPU reduce test")
        command.extend(["-Xpreprocessor", "-fopenmp", f"-I{libomp / 'include'}"])
    else:
        command.append("-fopenmp")
    command.extend([str(source), "-o", str(binary)])
    if os.uname().sysname == "Darwin":
        command.extend([f"-L{libomp / 'lib'}", "-lomp"])
    subprocess.run(command, check=True, capture_output=True, text=True)
    subprocess.run([str(binary)], check=True, timeout=20)
