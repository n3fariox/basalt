#include "basalt/core/diag.hpp"
#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/system.hpp"
#include <algorithm>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::publish_route(int64_t layer) {
    if (!route_snapshot.counts) return true;
    const size_t stride = (size_t) g.n_expert, offset = (size_t) layer * stride;
    if (cudaMemcpyAsync(route_snapshot.counts + offset, m.hist + offset, stride * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        err = "prefill: could not read routing counts";
        return false;
    }
    if (cudaEventRecord(route_snapshot.ready[(size_t) layer], cs) != cudaSuccess) {
        cudaStreamSynchronize(cs);  // the copy still owns the host row until it finishes
        err = "prefill: could not record routing readiness";
        return false;
    }
    route_snapshot.recorded.store(layer, std::memory_order_release);
    return true;
}

bool Prefill::Run::Chunk::start_stream() {
    // Measured on a Windows 11 WDDM box (RTX 5060 Ti 16 GB on PCIe 3.0, CUDA 13.3): every per-layer
    // host readback of the routing counts costs ~32 ms regardless of the stream it rides on - D2H alone
    // with no events (6808 ms), events removed or not, on the compute stream or a side stream waiting
    // only the routing mark (6827 ms). 48 layers = ~1.5 s per chunk: prefill 5131 ms -> 6816 ms, and
    // the copies the snapshot saves cannot repay that. The same driver model batches submissions
    // wherever the platform layer reports that device memory pages out to system memory (Windows
    // and WSL2), so a readback in the middle of a working queue serializes it there and the
    // snapshot stays off until a cheaper host view of routing exists; elsewhere the flag is false
    // and the snapshot path runs unchanged.
    const bool readbacks_stall = basalt::platform::gpu_memory_pages();
    if (stream_all && first_stage && single_chunk && LB == 0 && LE == g.n_layers && !ppc && m.hist_on
        && !readbacks_stall) {
        const size_t bytes = (size_t) g.n_layers * g.n_expert * sizeof(uint32_t);
        route_snapshot.stream = cs;
        uint32_t* counts = nullptr;
        if (cudaMallocHost((void**) &counts, bytes) == cudaSuccess) {
            route_snapshot.ready.resize((size_t) g.n_layers, nullptr);
            bool ready = true;
            for (cudaEvent_t& event : route_snapshot.ready) {
                if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
                    ready = false;
                    break;
                }
            }
            // A missing hint leaves the original streaming path available.
            if (ready) route_snapshot.counts = counts;
            else cudaFreeHost(counts);
        }
    }
    if (stream_all) {
        seq_start.assign((size_t) g.n_layers + 1, 0);
        std::vector<Stager::Job> js;
        for (int64_t l = LB; l < LE; ++l) {
            seq_start[(size_t) l] = seq.size();
            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                if (ppc && ppc->peer && ppc->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                int job = -1;
                const uint8_t* b = nullptr;
                if (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)) {   // no host copy: from the peer
                    seq.push_back({(int32_t) l, e, nullptr, -1, m.ring_peer->slot_ptr(l, e)});
                    continue;
                }
                if (const uint8_t* rp = remote_blob(l, e)) {   // no pinned host copy: from the other card's cache
                    seq.push_back({(int32_t) l, e, nullptr, -1, rp});
                    continue;
                }
                {
                    b = m.src->blob(l, e);
                    if (!b) { err = "prefill: expert source has no blob"; return false; }
                    if (!m.src->pinned(l, e)) {
                        job = (int) js.size();
                        js.push_back(make_job(*m.src, l, e, b, (size_t) lay0.blob_size(l, e)));
                    }
                }
                seq.push_back({(int32_t) l, e, b, job, nullptr});
            }
        }
        for (int64_t l = LE; l <= g.n_layers; ++l) {
            seq_start[(size_t) l] = seq.size();
        }
        m.stager->start(std::move(js));
    }
    chunk_stager_done.st = stream_all ? m.stager.get() : nullptr;
    peer_async = remote_device >= 0 && m.peer_stage.setup(remote_device, (size_t) MAXBLOB());
    if (threaded_issue) {
        issuer = std::thread([this] {
            const core::OnDevice od(m.device);
            PinnedCopyDecision pinned_copy;
            // The copies go out in groups with one event each: an event record on the copy queue costs ~95 us of
            // link time on HIP under Windows (2 MB copies: 11 GB/s with one per copy, 26 GB/s with one per 32), and
            // a stream's copies land in order, so the group's event covers each of its slots (copied_of).  The
            // group closes at kCopyGroup copies and before anything that can wait on the consumer or the stager,
            // so an entry the consumer waits for is always published.
            static const int kCopyGroup = std::max(1, (int) basalt::core::exp_flag("copy_group", 16));
            size_t g0 = 0;   // the open group's first entry
            int last_used = -1;   // the release event the copy stream last waited for
            int64_t n_waits = 0, n_groups = 0, n_skip = 0;
            const auto close_group = [&](size_t end) {
                if (end <= g0) return;
                const int tail = (int) ((end - 1) % (size_t) m.ring);
                cudaEventRecord(m.copied[tail], m.copy);
                ++n_groups;
                for (size_t i = g0; i < end; ++i) m.copied_of[i % (size_t) m.ring] = tail;
                (void) cudaStreamQuery(m.copy);   // the queued copies and their event reach the engine
                g0 = end;
                a_issued.store(end, std::memory_order_release);
            };
            // --exp pf_prof=2: the copy engine's span (timed events at the ends), the bytes and the issuer's waits
            static const bool prof = basalt::core::exp_flag("pf_prof", 0) >= 2;
            cudaEvent_t pe0 = nullptr, pe1 = nullptr;
            double blocked_ms = 0, bytes_all = 0;
            const auto t_issue0 = Clock::now();
            if (prof && cudaEventCreate(&pe0) == cudaSuccess && cudaEventCreate(&pe1) == cudaSuccess)
                cudaEventRecord(pe0, m.copy);
            for (size_t idx = 0; idx < seq.size(); ++idx) {
                if (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                    close_group(idx);
                    const auto tb = Clock::now();
                    struct Acc { double& ms; Clock::time_point t; ~Acc() { ms += ms_since(t); } } acc{blocked_ms, tb};
                    (void) cudaStreamQuery(m.copy);
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                }
                const StreamEntry& en = seq[idx];
                const int sl = (int) (idx % (size_t) m.ring);
                const auto th = Clock::now();
                const bool skip = pinned_copy.skip(en, route_snapshot.counts != nullptr, m.stage_live[sl],
                    [&] { return cudaEventQuery(m.used[m.used_of[sl]]) == cudaSuccess; },
                    [&] { return route_snapshot.recorded.load(std::memory_order_acquire); },
                    [&](int32_t layer) -> const uint32_t* {
                        if (cudaEventQuery(route_snapshot.ready[(size_t) layer]) != cudaSuccess) return nullptr;
                        return route_snapshot.counts + (size_t) layer * g.n_expert;
                    });
                const size_t bytes = (size_t) lay0.blob_size(en.l, en.e);
                // the slot's release: a consumed group gives its slots back under one event (used_of), and a
                // cross-queue wait costs the copy engine about what a record does - one wait per event, not per slot
                // (consecutive slots that share used_of were released by the same record)
                static const bool lean = basalt::core::exp_flag("stream_lean", 1) != 0;
                if (m.stage_live[sl] && (m.used_of[sl] != last_used || !lean)) {
                    cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                    last_used = m.used_of[sl];
                    ++n_waits;
                }
                if (!skip) {
                    if (en.pdev != nullptr) {
                        if (peer_async) m.peer_stage.copy(m.stage_dev[sl], en.pdev, bytes, m.copy);
                        else cudaMemcpyPeerAsync(m.stage_dev[sl], m.device, en.pdev, remote_device, bytes, m.copy);
                        ++iss_dma;
                    } else if (en.job < 0) {
                        cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                        ++iss_dma;
                    } else {
                        close_group(idx);   // the stager may wait
                        const uint8_t* hb = m.stager->wait(en.job);
                        cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                        m.stager->issued_one(en.job, m.copy);
                    }
                }
                // (a skipped copy keeps its place in the group: the ring dependency stays)
                m.stage_live[sl] = true;
                iss_ms += ms_since(th);
                if (!skip) ++iss_streamed;
                if (!skip) bytes_all += (double) bytes;
                else ++n_skip;
                if (idx + 1 - g0 >= (size_t) kCopyGroup || idx + 1 == seq.size() || en.job >= 0) close_group(idx + 1);
            }
            close_group(seq.size());
            if (pe1 != nullptr) {
                cudaEventRecord(pe1, m.copy);
                cudaEventSynchronize(pe1);
                float span = 0;
                cudaEventElapsedTime(&span, pe0, pe1);
                basalt::log::info("basalt prefill", "expert copies: %.2f GB in %.1f ms on the copy stream (%.1f GB/s); "
                                  "issuer %.1f ms, %.1f of them waiting for ring slots (%d slots); %zu entries, %lld skipped, %lld waits, "
                                  "%lld events", bytes_all / 1e9, span,
                                  span > 0 ? bytes_all / span / 1e6 : 0.0, ms_since(t_issue0), blocked_ms, m.ring, seq.size(),
                                  (long long) n_skip, (long long) n_waits, (long long) n_groups);
            }
            if (pe0) cudaEventDestroy(pe0);
            if (pe1) cudaEventDestroy(pe1);
        });
    }
    return true;
}

}  // namespace basalt::prefill
