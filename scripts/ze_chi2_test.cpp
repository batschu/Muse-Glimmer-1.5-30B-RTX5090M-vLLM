// Standalone Pearson chi-square exactness test for Stanford ZE Gumbel-Max target sampling in Basalt.
// Verifies that ze_gumbel=1 draws from the exact filtered probability distribution (top_k=20/64, top_p=0.95, T=0.6/1.0).
#include "basalt/kernels/sampler.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <algorithm>

using namespace basalt::kernels;

int main() {
    const int V = 131072;
    const int N_DRAWS = 65536;
    const int BATCH = 64;
    std::mt19937 rng(20261224);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    for (auto [top_k, temp] : std::vector<std::pair<int, float>>{{20, 0.6f}, {64, 1.0f}}) {
        std::vector<float> h_logits(V);
        for (int i = 0; i < V; ++i) h_logits[i] = dist(rng);
        // Make top ~15 tokens have distinct realistic log-odds
        for (int i = 0; i < 16; ++i) h_logits[i * 1000] = 6.0f - 0.35f * i;

        // Compute exact reference distribution after top_k -> top_p=0.95 -> temperature
        std::vector<std::pair<float, int>> srt(V);
        for (int i = 0; i < V; ++i) srt[i] = {h_logits[i], i};
        std::partial_sort(srt.begin(), srt.begin() + top_k, srt.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        double mx = srt[0].first, z1 = 0.0;
        std::vector<double> p1(top_k);
        for (int i = 0; i < top_k; ++i) { p1[i] = std::exp((double) srt[i].first - mx); z1 += p1[i]; }
        double cum = 0.0;
        int n_keep = top_k;
        for (int i = 0; i < top_k; ++i) {
            cum += p1[i] / z1;
            if (cum >= 0.95) { n_keep = i + 1; break; }
        }
        double z2 = 0.0;
        std::vector<double> p_ref(n_keep);
        for (int i = 0; i < n_keep; ++i) {
            p_ref[i] = std::exp(((double) srt[i].first - mx) / (double) temp);
            z2 += p_ref[i];
        }
        for (int i = 0; i < n_keep; ++i) p_ref[i] /= z2;

        // Replicate logits BATCH times on GPU
        std::vector<float> h_batch((size_t) BATCH * V);
        for (int b = 0; b < BATCH; ++b) std::copy(h_logits.begin(), h_logits.end(), h_batch.begin() + (size_t) b * V);
        float* d_logits = nullptr;
        int* d_out = nullptr;
        cudaMalloc(&d_logits, h_batch.size() * sizeof(float));
        cudaMalloc(&d_out, BATCH * sizeof(int));
        cudaMemcpy(d_logits, h_batch.data(), h_batch.size() * sizeof(float), cudaMemcpyHostToDevice);

        std::vector<int> counts(n_keep, 0);
        int out_of_support = 0;
        std::vector<int> h_out(BATCH);
        for (int step = 0; step < N_DRAWS; step += BATCH) {
            SamplerParams sp;
            sp.temperature = temp;
            sp.top_k = top_k;
            sp.top_p = 0.95f;
            sp.seed = 0xCAFEBABE12345678ULL;
            sp.counter = (uint64_t) step;
            sp.ze_gumbel = 1;
            sp.ze_pos = (uint64_t) step;
            sample_tokens(d_logits, BATCH, V, nullptr, 0, sp, d_out, nullptr);
            cudaMemcpy(h_out.data(), d_out, BATCH * sizeof(int), cudaMemcpyDeviceToHost);
            for (int b = 0; b < BATCH; ++b) {
                int idx = -1;
                for (int i = 0; i < n_keep; ++i) if (srt[i].second == h_out[b]) { idx = i; break; }
                if (idx >= 0) counts[idx]++;
                else out_of_support++;
            }
        }
        cudaFree(d_logits);
        cudaFree(d_out);

        // Compute Pearson chi-square statistic (merging tiny tail bins with expected < 5)
        double chi2 = 0.0, exp_tail = 0.0, obs_tail = 0.0;
        int df = -1;
        double max_tv = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            double e = N_DRAWS * p_ref[i];
            max_tv += 0.5 * std::abs((double) counts[i] / N_DRAWS - p_ref[i]);
            if (e >= 5.0) {
                double d = (double) counts[i] - e;
                chi2 += d * d / e;
                df++;
            } else {
                exp_tail += e;
                obs_tail += counts[i];
            }
        }
        if (exp_tail >= 5.0) {
            double d = obs_tail - exp_tail;
            chi2 += d * d / exp_tail;
            df++;
        }
        const double z_score = (chi2 - df) / std::sqrt(2.0 * std::max(1, df));
        std::printf("ZE chi2 exactness (top_k=%d T=%.1f n_keep=%d N=%d): out_of_support=%d TV=%.5f chi2=%.2f df=%d z=%.2f -> %s\n",
                    top_k, temp, n_keep, N_DRAWS, out_of_support, max_tv, chi2, df, z_score,
                    (out_of_support == 0 && std::abs(z_score) < 3.5) ? "EXACT PASS" : "FAIL");
        if (out_of_support != 0 || std::abs(z_score) >= 3.5) return 1;
    }
    return 0;
}
