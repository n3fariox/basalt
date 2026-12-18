// src/models/qwen4exp/prefill/pf_prof.hpp - --exp pf_prof=1: the prompt read's GPU time by stage.
//
// pf_mark(name, stream) stamps the GPU clock on the stream; the time since the previous mark is the named stage's.
// Every stage runs on the chunk's main stream, so the marks cover its timeline (gaps included: a stage that waited for
// the host is charged with the wait).  pf_report() prints the totals at the end of a read and starts again.
#pragma once

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace basalt::prefill {

// The marks are stamp kernels (the GPU's clock into a buffer), not timed events: HIP under Windows ran a read with
// timed events about three times slower.
struct PfProf {
    static constexpr int kCap = 8192;
    bool on = basalt::core::exp_flag("pf_prof", 0) != 0;
    unsigned long long* buf = nullptr;
    std::vector<const char*> names;
    cudaStream_t last_stream = nullptr;
    unsigned long long prev = 0;   // the last stamp of the previous flush
    std::map<std::string, double> ms;
    void flush() {
        if (names.empty() || buf == nullptr) return;
        cudaStreamSynchronize(last_stream);
        std::vector<unsigned long long> t(names.size());
        cudaMemcpy(t.data(), buf, t.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < t.size(); ++i) {
            const unsigned long long p0 = i == 0 ? prev : t[i - 1];
            if (p0 != 0 && t[i] >= p0) ms[names[i]] += (double) (t[i] - p0) * 1e-6;
        }
        prev = t.back();
        names.clear();
    }
};

inline PfProf& pf_prof() {
    static PfProf p;
    return p;
}

inline void pf_mark(const char* name, cudaStream_t s) {
    PfProf& p = pf_prof();
    if (!p.on) return;
    if (p.buf == nullptr && cudaMalloc((void**) &p.buf, PfProf::kCap * sizeof(unsigned long long)) != cudaSuccess) {
        (void) cudaGetLastError();
        p.on = false;
        return;
    }
    if ((int) p.names.size() >= PfProf::kCap) p.flush();
    basalt::kernels::gpu_stamp(p.buf, (int) p.names.size(), s);
    p.names.push_back(name);
    p.last_stream = s;
}

// the start of a read: no stage is charged with the time before it
inline void pf_begin(cudaStream_t s) {
    PfProf& p = pf_prof();
    if (!p.on) return;
    p.flush();
    p.prev = 0;
    pf_mark("(before)", s);
    p.flush();
    p.ms.clear();
}

inline void pf_report(long long tokens) {
    PfProf& p = pf_prof();
    if (!p.on) return;
    p.flush();
    double total = 0;
    for (auto& kv : p.ms) total += kv.second;
    std::string out;
    char b[160];
    for (auto& kv : p.ms) {
        std::snprintf(b, sizeof b, " %s %.1f (%.0f%%)", kv.first.c_str(), kv.second, total > 0 ? 100.0 * kv.second / total : 0.0);
        out += b;
    }
    basalt::log::info("basalt prefill", "GPU stages (ms) over %lld tokens, %.1f ms:%s", tokens, total, out.c_str());
    p.ms.clear();
}

}  // namespace basalt::prefill
