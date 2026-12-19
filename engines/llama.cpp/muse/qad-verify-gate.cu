#include "common.cuh"
#include "mmvq-wmma.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(42);

    double worst = 0;
    for (int M : {128, 2064})
        for (int K : {4096, 6656, 19968}) {
            for (int N : {4, 6, 8, 12, 16}) {
                const int B = K / 256, Y = K / 32;
                std::vector<block_q4_K> weights(M * B);
                std::vector<block_q8_1> acts(N * Y);
                for (auto &b : weights) {
                    const float d = (1 + rng() % 8) / 256.f, m = (1 + rng() % 8) / 256.f;
                    const uint16_t dm[2] = {ggml_fp32_to_fp16(d), ggml_fp32_to_fp16(m)};
                    std::memcpy(&b.dm, dm, sizeof(dm));
                    const int min = 1 + 2 * (rng() % 16);
                    for (int j = 0; j < 4; ++j) {
                        b.scales[j] = 1;
                        b.scales[4 + j] = min | ((min >> 4) << 6);
                        b.scales[8 + j] = 1 | ((min & 15) << 4);
                    }
                    for (auto &q : b.qs)
                        q = rng() % 256;
                }
                for (auto &b : acts) {
                    const uint16_t ds[2] = {ggml_fp32_to_fp16((1 + rng() % 8) / 256.f), 0};
                    std::memcpy(&b.ds, ds, sizeof(ds));
                    for (auto &q : b.qs)
                        q = int(rng() % 255) - 127;
                }
                block_q4_K *dw = nullptr;
                block_q8_1 *dy = nullptr;
                float *dout = nullptr;
                CUDA_CHECK(hipMalloc(&dw, weights.size() * sizeof(weights[0])));
                CUDA_CHECK(hipMalloc(&dy, acts.size() * sizeof(acts[0])));
                CUDA_CHECK(hipMalloc(&dout, M * N * sizeof(float)));
                CUDA_CHECK(hipMemcpy(dw, weights.data(), weights.size() * sizeof(weights[0]), hipMemcpyHostToDevice));
                CUDA_CHECK(hipMemcpy(dy, acts.data(), acts.size() * sizeof(acts[0]), hipMemcpyHostToDevice));
                if (!ggml_cuda_mmvq_wmma(GGML_TYPE_Q4_K, dw, dy, dout, K, M, B, N, Y, M, nullptr))
                    return 2;
                std::vector<float> output(M * N);
                CUDA_CHECK(hipMemcpy(output.data(), dout, output.size() * sizeof(float), hipMemcpyDeviceToHost));
                double error = 0, norm = 0;
                for (int t = 0; t < N; ++t)
                    for (int row = 0; row < M; row += std::max(1, M / 128)) {
                        double expected = 0;
                        for (int b = 0; b < B; ++b) {
                            const auto &wb = weights[row * B + b];
                            uint16_t dm[2];
                            std::memcpy(dm, &wb.dm, sizeof(dm));
                            const double d = ggml_fp16_to_fp32(dm[0]),
                                         m = ggml_fp16_to_fp32(dm[1]) * (wb.scales[4] & 63);
                            for (int g = 0; g < 8; ++g) {
                                const auto &ab = acts[t * Y + b * 8 + g];
                                uint16_t ds[2];
                                std::memcpy(ds, &ab.ds, sizeof(ds));
                                const double a = ggml_fp16_to_fp32(ds[0]);
                                for (int j = 0; j < 32; ++j) {
                                    const int q = (wb.qs[32 * (g / 2) + j] >> (4 * (g % 2))) & 15;
                                    expected += (d * q - m) * a * ab.qs[j];
                                }
                            }
                        }
                        const double diff = output[t * M + row] - expected;
                        error += diff * diff;
                        norm += expected * expected;
                    }
                const double relative = std::sqrt(error / norm);
                std::printf("M=%d K=%d N=%d relative RMS %.9g\n", M, K, N, relative);
                worst = std::max(worst, relative);
                CUDA_CHECK(hipFree(dw));
                CUDA_CHECK(hipFree(dy));
                CUDA_CHECK(hipFree(dout));
                if (!std::isfinite(relative) || relative > 2e-6)
                    return 3;
            }
        }
    std::printf("PASS worst relative RMS %.9g\n", worst);
}
