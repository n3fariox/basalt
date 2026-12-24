// src/models/qwen4exp/kernels/router_plan.cu - the router's product, the expert pick and dec_moe_route's plan and ring in one
// launch (DecRouterArgs in dec_moe.hpp).  Every block computes its rows of the product and a share of the FFN input's
// publication, then counts itself in; the last block to arrive picks the experts, plans and rings.  No block waits for another.
#include "dec_moe_prelude.cuh"
#include "../../../kernels/cuda/mmvf_pair.cuh"
#include "native_router_row.cuh"

#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int kRouterPairs = 5;   // input pairs a thread: 2560 values

// The plan of at most 32 entries by one warp: dm_group's groups and places (one token's picks are distinct, so each is a
// group of its own).  Returns the entries for the CPU pool; every lane of the warp calls it.
__device__ __forceinline__ int router_plan_few(const DmRouteArgs& a, const int32_t* ids, int KT, int n, int lane, int& n_vram) {
    constexpr unsigned all = 0xffffffffu;
    const int32_t e = lane < n ? ids[lane] : -1;
    const int32_t slot = e >= 0 && e < a.n_expert ? a.res0[e] : -1;
    const bool hit = slot >= 0;
    const unsigned hits = __ballot_sync(all, hit), before = (1u << lane) - 1u;
    unsigned same = 1u << lane;
    int start = __popc(hits & before), first = lane;
    if (a.n_tok > 1) {
        same = hits;
#pragma unroll
        for (int bit = 0; bit < 10; ++bit) {
            const unsigned set = __ballot_sync(all, (e >> bit) & 1);
            same &= (e >> bit) & 1 ? set : ~set;
        }
        first = hit ? __ffs(same) - 1 : 32;
        start = 0;   // the entries of the experts whose first entry comes earlier
        for (int i = 0; i < n; ++i) start += __shfl_sync(all, first, i) < first ? 1 : 0;
    }
    const unsigned firsts = __ballot_sync(all, hit && first == lane);
    n_vram = __popc(hits);
    DmPlan* plan = a.plan;
    if (lane < n) {
        plan->kind[lane] = hit ? 0 : -1;
        a.ring_m->ids[lane] = e;
        a.ring_m->kind[lane] = hit ? 0 : -1;
        if (hit) {
            const int at = start + __popc(same & before);
            plan->dst[at] = lane;
            plan->tok[at] = lane / KT;
            if (first == lane) {
                const int gi = __popc(firsts & before);
                plan->start[gi] = start;
                plan->ptr[gi] = (unsigned long long) (a.cache_base + (a.slot_off ? (size_t) a.slot_off[slot] : (size_t) slot * (size_t) a.blob));
            }
        }
    }
    if (lane == 0) {
        plan->start[__popc(firsts)] = n_vram;
        plan->counts[0] = __popc(firsts);
        plan->counts[1] = n_vram;
        plan->counts[2] = 0;
        plan->counts[3] = n - n_vram;
    }
    return n - n_vram;
}

// the ring's header, then the bells once everything the block wrote is out
__device__ __forceinline__ void router_ring(const DmRouteArgs& a, int n_vram, int n_cpu) {
    DmRing* r = a.ring_m;
    r->n_tok = a.n_tok;
    r->layer = a.layer;
    r->n_vram = n_vram;
    r->n_peer = 0;
    r->n_cpu = n_cpu;
    __threadfence_system();
    if (a.stats != nullptr) a.stats[0] = dm_clock();
    doorbell_store_release(a.peer_seq_m, a.ring | (uint32_t) a.n_tok << 16 | (a.rows ? 1u << 29 : 0u));
    *(volatile uint32_t*) a.host_seq_m = a.ring;
}

template <int NT, int R, int REG, int KT, bool NORM>
__global__ void __launch_bounds__(kDmThreads) router_plan_kernel(DecRouterArgs p) {
    const DmRouteArgs& a = p.route;
    const int tid = threadIdx.x, n = a.n_tok * KT;
    const long long nv = (long long) a.n_tok * a.n_embd;
    const unsigned grid = gridDim.x * gridDim.y;
    // the FFN input for the CPU pool (it reads the rows only of layers with entries there) and its q8_1 rows
    for (long long c = (long long) blockIdx.y * gridDim.x + blockIdx.x; c * kDmThreads < nv; c += grid) {
        const long long i = c * kDmThreads + tid;
        const float xi = a.x[i];
        a.x_m[i] = xi;
        q8_1_store(xi, (block_q8_1*) a.xq, i);
        if (a.rows) {
            __syncthreads();
            if (tid < 18) ((uint4*) ((block_q8_1*) a.xq_m + c * 8))[tid] = ((const uint4*) ((const block_q8_1*) a.xq + c * 8))[tid];
        }
    }
    mmvf_inflight_block<kDmThreads, kRouterPairs, NT, R>(a.x, a.n_embd, p.w_router, p.logits, REG * 32, REG * 32, p.w_gate, p.gate, 1,
                                                         1, REG * 32 / R, a.n_tok);
    __threadfence();   // this block's rows are out before it arrives
    __syncthreads();
    __shared__ int32_t s_last;
    if (tid == 0) s_last = atomicAdd(a.ctr, 1u) + 1u == grid;
    __syncthreads();
    if (!s_last) return;
    __threadfence();   // the other blocks' rows, in every warp's cache
    if (tid == 0) *a.ctr = 0u;
    for (int t = tid >> 5; t < a.n_tok; t += kDmThreads / 32)
        route_row<REG, KT, NORM>(p.logits + (size_t) t * (REG * 32), p.ids + (size_t) t * KT, p.weights + (size_t) t * KT, tid & 31);
    if (p.gate_value && tid < a.n_tok) p.gate[tid] = __fdividef(1.0f, 1.0f + __expf(-p.gate[tid]));   // sigmoid_scale_rows_kernel's
    __syncthreads();

    if (n <= 32) {   // one warp plans and rings
        if (tid >= 32) return;
        int n_vram = 0;
        const int n_cpu = router_plan_few(a, p.ids, KT, n, tid, n_vram);
        __threadfence();   // each lane's writes, before lane 0 rings
        __syncwarp();
        if (tid == 0) router_ring(a, n_vram, n_cpu);
        return;
    }

    // dm_route_kernel's block 0 with one GPU (kinds 0 and -1)
    __shared__ int32_t s_ids[kDmCap], s_kind[kDmCap], s_first[kDmCap], s_cnt[kDmCap], s_gstart[kDmCap];
    __shared__ int32_t s_gidx[kDmCap], s_pos[kDmCap];
    __shared__ int32_t s_ng, s_ne, s_ncpu;
    if (tid == 0) s_ncpu = 0;
    if (tid < n) s_ids[tid] = p.ids[tid];
    __syncthreads();
    if (tid < n) {
        const int32_t e = s_ids[tid];
        bool ok = e >= 0 && e < a.n_expert;
        for (int j = tid - tid % KT; ok && j < tid; ++j) ok = s_ids[j] != e;
        s_kind[tid] = ok && a.res0[e] >= 0 ? 0 : -1;
        if (s_kind[tid] < 0) atomicAdd(&s_ncpu, 1);
    }
    __syncthreads();
    DmPlan* plan = a.plan;
    dm_group(s_ids, s_kind, n, 0, tid, s_first, s_cnt, s_gstart, s_gidx, s_pos, plan->start, &s_ng, &s_ne);
    if (tid < n) {
        const int32_t kd = s_kind[tid];
        plan->kind[tid] = kd;
        a.ring_m->ids[tid] = s_ids[tid];
        a.ring_m->kind[tid] = kd;
        if (kd == 0) {
            plan->dst[s_pos[tid]] = tid;
            plan->tok[s_pos[tid]] = tid / KT;
            if (s_first[tid]) {
                const int32_t slot = a.res0[s_ids[tid]];
                plan->ptr[s_gidx[tid]] = (unsigned long long) (a.cache_base + (a.slot_off ? (size_t) a.slot_off[slot]
                                                                                          : (size_t) slot * (size_t) a.blob));
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        plan->counts[0] = s_ng;
        plan->counts[1] = s_ne;
        plan->counts[2] = 0;
        plan->counts[3] = s_ncpu;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) router_ring(a, s_ne, s_ncpu);
}

using RouterPlanFn = void (*)(DecRouterArgs);
template <int NT, int R>
RouterPlanFn router_plan_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? router_plan_kernel<NT, R, 16, 10, true> : router_plan_kernel<NT, R, 16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? router_plan_kernel<NT, R, 8, 8, true> : router_plan_kernel<NT, R, 8, 8, false>;
    return nullptr;
}

}  // namespace

bool dec_router_plan_ok(const DmRouteArgs& a) {
    return a.n_tok >= 1 && a.n_tok * a.k <= kDmCap && a.n_embd == 2 * kDmThreads * kRouterPairs &&
           router_plan_fn<1, 4>(a.n_expert, a.k, true) != nullptr && a.res1 == nullptr && a.n_x == 0 && a.peer_cap == 0 && !a.xh &&
           a.mode == 0 && a.sh_gw == nullptr && a.xq != nullptr && a.x_m != nullptr && (!a.rows || a.xq_m != nullptr);
}

void dec_router_plan(const DecRouterArgs& p, void* stream) {
    const DmRouteArgs& a = p.route;
    if (!dec_router_plan_ok(a) || !stream || !p.w_router || !p.w_gate || !p.logits || !p.gate || !p.ids || !p.weights)
        throw std::invalid_argument("dec_router_plan: arguments the one-launch router does not cover");
    // tokens and weight rows a block: mmvf_xs's for 2560 inputs
    const int nt = a.n_tok == 1 ? 1 : a.n_tok <= 4 ? 2 : 4, r = a.n_tok <= 4 ? 4 : 2;
    const RouterPlanFn fn = nt == 1   ? router_plan_fn<1, 4>(a.n_expert, a.k, p.norm)
                            : nt == 2 ? router_plan_fn<2, 4>(a.n_expert, a.k, p.norm)
                                      : router_plan_fn<4, 2>(a.n_expert, a.k, p.norm);
    const dim3 grid((unsigned) (a.n_expert / r + 1), (unsigned) (a.n_tok + nt - 1) / nt);
    fn<<<grid, kDmThreads, 0, (cudaStream_t) stream>>>(p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("dec_router_plan launch: ") + cudaGetErrorString(e));
}

}  // namespace basalt::kernels
