// Dense prefill projection micro-benchmark: N Q4_0 weight rows x M token rows, K features, 8 OpenMP workers.
//   v2: relaxed_rows4 (4 rows, weights decoded per 4 token pairs)   v3: relaxed_rows8 (8 rows decoded once)
// Prints GMAC/s per kernel and the largest |v3 - v2| (the two are specified to be bit-identical).
//   clang++ -std=c++20 -O3 -march=armv8-a -fopenmp -ffp-contract=off -DFTT_ARCH_CPU -DFTT_CPU_INT8_ACTIVATIONS \
//           -DFTT_CPU_NO_SVE_DOT -I src/flagmega/codegen/cpp/ftt/include dense_bench.cpp -o dense_bench
//   FTT_PREFILL_RELAXED=1 ./dense_bench [N] [M] [K] [reps] [q4_0|q8_0|q4_1|q5_0|q6_k]
// For formats without a v2 tile (Q4_1, Q5_0, Q6_K) the v2 column is the exact dot_tile: max|v3-v2| is then the
// relaxed error, not 0.
#include <ftt/ftt.h>
#include <ftt/quantized_ops.h>
#include <omp.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <cstring>
#include <vector>

namespace q = ftt::quantized;
using ftt::dim_t;

template <q::encoding F>
int bench(int argc, char **argv) {
    const dim_t N = argc > 1 ? std::atoll(argv[1]) : 8192;
    const int M = argc > 2 ? std::atoi(argv[2]) : 128;
    const dim_t K = argc > 3 ? std::atoll(argv[3]) : 2048;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 5;
    const dim_t unit = F == q::encoding::q6_k ? 256 : 32, unit_bytes = F == q::encoding::q6_k ? 210 : q::block_bytes<F>();
    const dim_t row_bytes = K / unit * unit_bytes;
    std::mt19937 rng(7);
    std::vector<unsigned char> weights(static_cast<size_t>(N * row_bytes));
    for (auto &byte : weights) byte = static_cast<unsigned char>(rng());
    auto put_half = [&](unsigned char *at, float value) { const __fp16 h = static_cast<__fp16>(value); std::memcpy(at, &h, 2); };
    for (dim_t r = 0; r < N; ++r)
        for (dim_t b = 0; b < K / unit; ++b) {
            unsigned char *block = weights.data() + r * row_bytes + b * unit_bytes;
            const float d = std::ldexp(1.0f + (rng() % 64) / 64.0f, -6);
            if (F == q::encoding::q6_k) put_half(block + 208, d * 0.05f);
            else put_half(block, d);
            if (F == q::encoding::q4_1) put_half(block + 2, -8.0f * d);
        }
    std::vector<float> x(static_cast<size_t>(M * K));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (auto &v : x) v = normal(rng);
    std::vector<float> out2(static_cast<size_t>(N * M)), out3(static_cast<size_t>(N * M));

    auto run = [&](bool v3, std::vector<float> &out) {
        double best = 1e30;
        for (int rep = 0; rep < reps; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(8)
            {
                using prep_t = decltype(q::prepare_slot<F>(x.data(), K, 0, 1));
                std::vector<prep_t> prep(static_cast<size_t>(M));
                std::vector<const prep_t *> all(static_cast<size_t>(M));
                for (int t = 0; t < M; ++t) {
                    prep[static_cast<size_t>(t)] = q::prepare_slot<F>(x.data() + t * K, K, t, M);
                    all[static_cast<size_t>(t)] = &prep[static_cast<size_t>(t)];
                }
                const auto pairs = q::relaxed_tokens<F, 4>(all.data(), M, K);
                const dim_t group = v3 ? 8 : 4;
#pragma omp for schedule(static)
                for (dim_t g = 0; g < N / group; ++g) {
                    const unsigned char *rows = weights.data() + g * group * row_bytes;
                    float *o = out.data() + g * group * M;
                    if (v3)
                        q::relaxed_rows8<F>(pairs, all.data(), rows, row_bytes, K, o, M);
                    else
                        q::relaxed_rows4<F>(pairs, all.data(), rows, row_bytes, K, o, M);
                }
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            best = s < best ? s : best;
        }
        return best;
    };
    const double s2 = run(false, out2), s3 = run(true, out3);
    double worst = 0.0, scale = 0.0;
    for (size_t i = 0; i < out2.size(); ++i) {
        worst = std::fmax(worst, std::fabs(double(out2[i]) - out3[i]));
        scale = std::fmax(scale, std::fabs(double(out2[i])));
    }
    const double macs = double(N) * M * K;
    std::printf("N=%lld M=%d K=%lld  v2 %.2f ms %.0f GMAC/s  v3 %.2f ms %.0f GMAC/s  max|v3-v2| %g (max|v2| %g)  (weights %.1f MB)\n",
                (long long)N, M, (long long)K, s2 * 1e3, macs / s2 / 1e9, s3 * 1e3, macs / s3 / 1e9, worst, scale,
                N * row_bytes / 1e6);
    return 0;
}

int main(int argc, char **argv) {
    const std::string format = argc > 5 ? argv[5] : "q4_0";
    std::printf("%s ", format.c_str());
    if (format == "q8_0") return bench<q::encoding::q8_0>(argc, argv);
    if (format == "q4_1") return bench<q::encoding::q4_1>(argc, argv);
    if (format == "q5_0") return bench<q::encoding::q5_0>(argc, argv);
    if (format == "q6_k") return bench<q::encoding::q6_k>(argc, argv);
    return bench<q::encoding::q4_0>(argc, argv);
}
