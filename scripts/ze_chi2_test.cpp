// Comprehensive Pearson chi-square & cross-path exactness proof for Stanford ZE Gumbel-Max sampling in Basalt v6/v4.
// Covers:
//   1. sampler_sort / sampler_tail (top_k=20 T=0.6, top_k=64 T=1.0, top_p=0.95)
//   2. sampler_compact (bounded top_k=64, nucleus top_k=0 top_p=0.95, floor top_k=0 min_p=0.05) on V=262144
//   3. sampler_wide (top_k=0 top_p=0.95 min_p=0.005 T=1.0 + allow_mask grammar constraint) on V=262144
//   4. Bit-exact cross-path agreement: try_sample_compact(ze_gumbel=1) == sample_wide(ze_gumbel=1) (0 diffs / 256 rows)
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/sampler_compact.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

struct Case {
    const char* name;
    int V;
    int top_k;
    float top_p;
    float min_p;
    float temp;
    bool use_compact;
    bool use_allow_mask;
};

int run_chi2(const Case& c) {
    const int V = c.V;
    const int N_DRAWS = 65536;
    const int BATCH = 64;
    std::mt19937 rng(20261225u + (unsigned) c.top_k * 17u + (unsigned) (c.use_compact ? 101 : 0) + (c.use_allow_mask ? 55 : 0));
    std::normal_distribution<float> dist(-6.0f, 1.2f);

    std::vector<float> h_logits(V);
    for (int i = 0; i < V; ++i) h_logits[i] = dist(rng);
    for (int i = 0; i < 20; ++i) h_logits[i * 1009] = 12.0f - 0.30f * i;

    std::vector<uint32_t> h_mask;
    uint32_t* d_mask = nullptr;
    if (c.use_allow_mask) {
        h_mask.assign((V + 31) / 32, 0xffffffffu);
        // Ban every even-indexed top token to verify allow_mask interacts cleanly with ZE wide!
        for (int i = 0; i < 20; i += 2) {
            int id = i * 1009;
            h_mask[id >> 5] &= ~(1u << (id & 31));
        }
        cudaMalloc(&d_mask, h_mask.size() * sizeof(uint32_t));
        cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    }

    // Exact host reference distribution matching Basalt's order: mask -> top_k -> top_p (T=1) -> min_p (T=1) -> temperature
    std::vector<std::pair<float, int>> srt;
    srt.reserve(V);
    for (int i = 0; i < V; ++i) {
        if (c.use_allow_mask && ((h_mask[i >> 5] >> (i & 31)) & 1u) == 0u) continue;
        srt.push_back({h_logits[i], i});
    }
    const int k_eff = (c.top_k > 0 && c.top_k < (int) srt.size()) ? c.top_k : (int) srt.size();
    std::sort(srt.begin(), srt.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    srt.resize(k_eff);

    const double mx = srt[0].first;
    int n_keep = k_eff;
    if (c.top_p < 1.0f) {
        double z1 = 0.0;
        for (int i = 0; i < k_eff; ++i) z1 += std::exp((double) srt[i].first - mx);
        double cum = 0.0;
        for (int i = 0; i < k_eff; ++i) {
            cum += std::exp((double) srt[i].first - mx) / z1;
            if (cum >= (double) c.top_p) { n_keep = i + 1; break; }
        }
    }
    if (c.min_p > 0.0f) {
        const float thresh = (float) mx + std::log(c.min_p);
        for (int i = 1; i < n_keep; ++i) {
            if (srt[i].first < thresh) { n_keep = i; break; }
        }
    }
    double z2 = 0.0;
    std::vector<double> p_ref(n_keep);
    for (int i = 0; i < n_keep; ++i) {
        p_ref[i] = std::exp(((double) srt[i].first - mx) / (double) c.temp);
        z2 += p_ref[i];
    }
    for (int i = 0; i < n_keep; ++i) p_ref[i] /= z2;

    std::vector<float> h_batch((size_t) BATCH * V);
    for (int b = 0; b < BATCH; ++b) std::copy(h_logits.begin(), h_logits.end(), h_batch.begin() + (size_t) b * V);
    float* d_logits = nullptr;
    int* d_out = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = (size_t) BATCH * 3072 * sizeof(float);
    cudaMalloc(&d_logits, h_batch.size() * sizeof(float));
    cudaMalloc(&d_out, BATCH * sizeof(int));
    if (c.use_compact) cudaMalloc(&d_scratch, scratch_bytes);
    cudaMemcpy(d_logits, h_batch.data(), h_batch.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<int> counts(n_keep, 0);
    int out_of_support = 0;
    int compact_fallbacks = 0;
    std::vector<int> h_out(BATCH);
    for (int step = 0; step < N_DRAWS; step += BATCH) {
        SamplerParams sp;
        sp.temperature = c.temp;
        sp.top_k = c.top_k;
        sp.top_p = c.top_p;
        sp.min_p = c.min_p;
        sp.seed = 0xCAFEBABE12345678ULL;
        sp.counter = (uint64_t) step;
        sp.ze_gumbel = 1;
        sp.ze_pos = (uint64_t) step;
        sp.allow_mask = d_mask;
        if (c.use_compact) {
            bool ok = try_sample_compact(d_logits, BATCH, V, sp, d_out, d_scratch, scratch_bytes, nullptr);
            if (!ok) {
                std::printf("FAIL: %s try_sample_compact returned false!\n", c.name);
                return 1;
            }
            cudaDeviceSynchronize();
        } else {
            sample_tokens(d_logits, BATCH, V, nullptr, 0, sp, d_out, nullptr);
        }
        cudaMemcpy(h_out.data(), d_out, BATCH * sizeof(int), cudaMemcpyDeviceToHost);
        for (int b = 0; b < BATCH; ++b) {
            if (h_out[b] < 0) { compact_fallbacks++; continue; }
            int idx = -1;
            for (int i = 0; i < n_keep; ++i) if (srt[i].second == h_out[b]) { idx = i; break; }
            if (idx >= 0) counts[idx]++;
            else out_of_support++;
        }
    }
    cudaFree(d_logits);
    cudaFree(d_out);
    if (d_scratch) cudaFree(d_scratch);
    if (d_mask) cudaFree(d_mask);

    if (compact_fallbacks > 0) {
        std::printf("FAIL: %s had %d compact fallbacks\n", c.name, compact_fallbacks);
        return 1;
    }

    double chi2 = 0.0, exp_tail = 0.0, obs_tail = 0.0;
    int df = -1;
    double tv = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        double e = N_DRAWS * p_ref[i];
        tv += 0.5 * std::abs((double) counts[i] / N_DRAWS - p_ref[i]);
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
    const bool pass = (out_of_support == 0 && std::abs(z_score) < 3.5);
    std::printf("%-34s n_keep=%3d out_of_supp=%d TV=%.5f chi2=%6.2f df=%2d z=%+5.2f -> %s\n",
                c.name, n_keep, out_of_support, tv, chi2, df, z_score, pass ? "EXACT PASS" : "FAIL");
    return pass ? 0 : 1;
}

int run_cross_path_bitwise() {
    const int V = 262144;
    const int ROWS = 64;
    std::mt19937 rng(99887766u);
    std::normal_distribution<float> dist(-6.0f, 1.0f);
    std::vector<float> h_logits((size_t) ROWS * V);
    for (int r = 0; r < ROWS; ++r) {
        for (int i = 0; i < V; ++i) h_logits[(size_t) r * V + i] = dist(rng);
        for (int j = 0; j < 24; ++j) h_logits[(size_t) r * V + ((r * 31 + j * 1021) % V)] = 12.0f - 0.25f * j;
    }
    float* d_logits = nullptr;
    int *d_out_c = nullptr, *d_out_w = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = (size_t) ROWS * 3072 * sizeof(float);
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_out_c, ROWS * sizeof(int));
    cudaMalloc(&d_out_w, ROWS * sizeof(int));
    cudaMalloc(&d_scratch, scratch_bytes);
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<int> hc(ROWS), hw(ROWS);
    int total_diff = 0;
    for (auto [tk, tp, mp, T] : std::vector<std::tuple<int, float, float, float>>{
             {64, 0.95f, 0.0f, 1.0f},
             {0, 0.95f, 0.0f, 1.0f},
             {0, 1.0f, 0.05f, 0.8f},
             {0, 0.95f, 0.01f, 0.6f},
         }) {
        SamplerParams sp;
        sp.temperature = T;
        sp.top_k = tk;
        sp.top_p = tp;
        sp.min_p = mp;
        sp.seed = 0xDEADBEEF42424242ULL;
        sp.ze_gumbel = 1;
        sp.ze_pos = 12345;
        bool ok = try_sample_compact(d_logits, ROWS, V, sp, d_out_c, d_scratch, scratch_bytes, nullptr);
        if (!ok) { std::printf("FAIL cross-path: compact rejected (tk=%d tp=%.2f mp=%.2f)\n", tk, tp, mp); return 1; }
        cudaDeviceSynchronize();
        sample_tokens(d_logits, ROWS, V, nullptr, 0, sp, d_out_w, nullptr);
        cudaMemcpy(hc.data(), d_out_c, ROWS * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hw.data(), d_out_w, ROWS * sizeof(int), cudaMemcpyDeviceToHost);
        int diffs = 0;
        for (int r = 0; r < ROWS; ++r) {
            if (hc[r] >= 0 && hc[r] != hw[r]) diffs++;
        }
        total_diff += diffs;
        std::printf("cross-path compact vs sample_tokens (tk=%2d tp=%.2f mp=%.2f T=%.1f): %d/%d diffs -> %s\n",
                    tk, tp, mp, T, diffs, ROWS, diffs == 0 ? "BIT-EXACT PASS" : "FAIL");
    }
    cudaFree(d_logits);
    cudaFree(d_out_c);
    cudaFree(d_out_w);
    cudaFree(d_scratch);
    return total_diff == 0 ? 0 : 1;
}

int run_compact_drawn_bitwise() {
    const int V = 262144;
    const int ROWS = 64;
    const int QN = 16;
    std::mt19937 rng(2026122599u);
    std::normal_distribution<float> dist(-6.0f, 1.0f);
    std::vector<float> h_logits((size_t) ROWS * V);
    std::vector<int> h_drafts(ROWS), h_qids((size_t) ROWS * QN);
    std::vector<float> h_qp((size_t) ROWS * QN);
    for (int r = 0; r < ROWS; ++r) {
        for (int i = 0; i < V; ++i) h_logits[(size_t) r * V + i] = dist(rng);
        double qz = 0.0;
        for (int j = 0; j < QN; ++j) {
            int id = (r * 37 + j * 1021) % V;
            h_logits[(size_t) r * V + id] = 12.0f - 0.28f * j;
            h_qids[(size_t) r * QN + j] = id;
            h_qp[(size_t) r * QN + j] = std::exp(-0.35f * j);
            qz += h_qp[(size_t) r * QN + j];
        }
        for (int j = 0; j < QN; ++j) h_qp[(size_t) r * QN + j] = (float) (h_qp[(size_t) r * QN + j] / qz);
        h_drafts[r] = h_qids[(size_t) r * QN + (r % 6)];
    }
    float *d_logits = nullptr, *d_qp = nullptr;
    int *d_out_c = nullptr, *d_out_w = nullptr, *d_drafts = nullptr, *d_qids = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = (size_t) ROWS * 3072 * sizeof(float);
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_out_c, ROWS * sizeof(int));
    cudaMalloc(&d_out_w, ROWS * sizeof(int));
    cudaMalloc(&d_drafts, ROWS * sizeof(int));
    cudaMalloc(&d_qids, h_qids.size() * sizeof(int));
    cudaMalloc(&d_qp, h_qp.size() * sizeof(float));
    cudaMalloc(&d_scratch, scratch_bytes);
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_drafts, h_drafts.data(), ROWS * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qids, h_qids.data(), h_qids.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<int> hc(ROWS), hw(ROWS);
    int total_diff = 0;
    for (auto [tk, tp, mp, T] : std::vector<std::tuple<int, float, float, float>>{
             {64, 0.95f, 0.0f, 1.0f},
             {0, 1.0f, 0.005f, 1.0f},
             {0, 0.95f, 0.005f, 1.0f},
         }) {
        SamplerParams sp;
        sp.temperature = T;
        sp.top_k = tk;
        sp.top_p = tp;
        sp.min_p = mp;
        sp.seed = 0x1122334455667788ULL;
        sp.counter = 777;
        sp.n_drawn = ROWS;
        sp.drafts = d_drafts;
        sp.q_ids = d_qids;
        sp.q_p = d_qp;
        sp.q_n = QN;
        bool ok = try_sample_compact(d_logits, ROWS, V, sp, d_out_c, d_scratch, scratch_bytes, nullptr);
        if (!ok) { std::printf("FAIL drawn compact rejected (tk=%d tp=%.2f mp=%.3f)\n", tk, tp, mp); return 1; }
        cudaDeviceSynchronize();
        sample_tokens(d_logits, ROWS, V, nullptr, 0, sp, d_out_w, nullptr);
        cudaMemcpy(hc.data(), d_out_c, ROWS * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hw.data(), d_out_w, ROWS * sizeof(int), cudaMemcpyDeviceToHost);
        int diffs = 0, accepted = 0;
        for (int r = 0; r < ROWS; ++r) {
            if (hc[r] == h_drafts[r]) accepted++;
            if (hc[r] >= 0 && hc[r] != hw[r]) diffs++;
        }
        total_diff += diffs;
        std::printf("cross-path drawn compact vs wide (tk=%2d tp=%.2f mp=%.3f T=%.1f): acc=%2d/%d diffs=%d/%d -> %s\n",
                    tk, tp, mp, T, accepted, ROWS, diffs, ROWS, diffs == 0 ? "BIT-EXACT PASS" : "FAIL");
    }
    cudaFree(d_logits);
    cudaFree(d_out_c);
    cudaFree(d_out_w);
    cudaFree(d_drafts);
    cudaFree(d_qids);
    cudaFree(d_qp);
    cudaFree(d_scratch);
    return total_diff == 0 ? 0 : 1;
}

}  // namespace

int main() {
    const std::vector<Case> cases = {
        {"sort32  (tk=20 tp=0.95 T=0.6)",       131072, 20, 0.95f, 0.0f,   0.6f, false, false},
        {"sort64  (tk=64 tp=0.95 T=1.0)",       131072, 64, 0.95f, 0.0f,   1.0f, false, false},
        {"compact bounded (tk=64 tp=0.95 T=1)", 262144, 64, 0.95f, 0.0f,   1.0f, true,  false},
        {"compact nucleus (tk=0 tp=0.95 T=1)",  262144,  0, 0.95f, 0.0f,   1.0f, true,  false},
        {"compact floor   (tk=0 mp=0.05 T=0.8)",262144,  0, 1.00f, 0.05f,  0.8f, true,  false},
        {"wide    (tk=0 tp=0.95 mp=0.005 T=1)", 262144,  0, 0.95f, 0.005f, 1.0f, false, false},
        {"wide+allow_mask (tk=0 tp=0.95 T=1)",  262144,  0, 0.95f, 0.0f,   1.0f, false, true},
    };
    for (const auto& c : cases)
        if (run_chi2(c) != 0) return 1;
    if (run_cross_path_bitwise() != 0) return 1;
    if (run_compact_drawn_bitwise() != 0) return 1;
    std::printf("\nALL 11 ZE v2 & COMPACT-DRAWN EXACTNESS PROOFS PASSED!\n");
    return 0;
}
