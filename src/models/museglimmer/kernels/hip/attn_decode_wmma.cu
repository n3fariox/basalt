// src/models/museglimmer/kernels/hip/attn_decode_wmma.cu - the decode attention's chunks (attn_split.cuh; attn_mma.cu's
// arithmetic) on RDNA4's WMMA: fp16 keys, values and probabilities, the queries as two fp16 terms, fp32 sums, a base-2
// online softmax over a fixed grid of 32-key tiles.
//
// Scores are K . Q^T, so a lane gets its query row's scores for 8 keys (attn_wmma.cuh): its piece of the probabilities as
// the B of V^T . P^T, which gives it 8 output dims of the same row. Nothing is shuffled but a row's max and sum between its
// two lanes.
//
// A wave takes one window row's query heads of one key/value head over one chunk of its keys. Up to 8 rows of a
// conversation share a block and each tile, staged in shared memory (keys; values transposed). A tree's rows hold their own
// ancestors at the window's positions: from its first position on, each wave reads its tiles itself, as a block of one row
// (a batch's) does throughout. Either way the same fp16 values meet in the same places, so a row's bits
// do not depend on its block.
#include "models/museglimmer/kernels/attn_split.cuh"
#include "models/museglimmer/kernels/hip/attn_wmma.cuh"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

using namespace attn_wmma;

constexpr int KS = HD / 16, kPieces8 = HD / 8;   // 16-dim steps; 8-value pieces of a key
constexpr int kKeys = 32, NK = kKeys / 16;       // keys a tile

struct DecArgs {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    LayerShape sh;
    float* out = nullptr;            // the scratch (attn_split.cuh)
    const int32_t* tree = nullptr;
};

// `Segs`: KvSegs, or a lone conversation's SegKv
__device__ __forceinline__ const SegKv& cache_of(const SegKv& c, int) { return c; }
__device__ __forceinline__ const SegKv& cache_of(const KvSegs& s, int r) {
    return s.c[s.at.n > 0 ? basalt::kernels::seg_of(s.at, r) : 0];
}

template <KvType KF, int RG, bool kTree, class Segs>
__global__ void __launch_bounds__(RG * 32) attn_decode_wmma_kernel(DecArgs a, Segs kv, int rows) {
    constexpr int kBlock = RG * 32;
    constexpr bool kOwn = RG == 1 || kTree;   // waves that read tiles themselves
    constexpr int kP = kKeys * kPieces8 / kBlock;   // pieces of a shared tile's keys (and values) a thread reads
    typedef _Float16 VTile[HD][16];                 // [dim][key % 16]
    // shared tiles: keys [32][16 pieces], then values [2][dim][16]; a wave's own: values [dim][16] of 16 keys
    constexpr int kBytes = 16 * std::max(RG > 1 ? 2 * kKeys * kPieces8 : 0, kOwn ? RG * 16 * kPieces8 : 0);
    __shared__ __attribute__((aligned(16))) uint8_t sm[kBytes];
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, rg = tid >> 5, r = lane & 15, hk = lane >> 4;
    const int r0 = (int) (blockIdx.y / sh.n_kv) * RG, h = blockIdx.y % sh.n_kv, ch = blockIdx.x;
    // the block's keys (the union of its rows') and this wave's
    int kmin = INT_MAX, kmax = -1, lo = 0, hi = -1;
    for (int j = 0; j < RG && r0 + j < rows; ++j) {
        const int pos = a.pos[r0 + j];
        const Split sp = split_of(pos, W);
        if (ch >= sp.chunks) continue;
        int l, u;
        chunk_keys(sp, pos, ch, l, u);
        kmin = min(kmin, l), kmax = max(kmax, u);
        if (j == rg) lo = l, hi = u;
    }
    if (kmax < 0) return;
    const bool work = hi >= 0;
    const int row = work ? r0 + rg : r0;
    const SegKv c = cache_of(kv, row);
    const int64_t cb = kv_cell_bytes(KF, sh.n_kv, HD), kcs = c.cs ? c.cs : cb, vcs = c.vcs ? c.vcs : cb;
    const int cap = (int) (c.cap < (1ll << 30) ? c.cap : (1ll << 30));
    const uint8_t *ck = static_cast<const uint8_t*>(c.k), *cv = static_cast<const uint8_t*>(c.v);
    const int32_t* tt = kTree ? a.tree + (size_t) row * kTreeSlots : nullptr;
    const int own0 = !kOwn ? INT_MAX : RG == 1 ? 0 : tt[0] / kKeys;   // the first tile a wave reads itself
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;

    uint4 kq[kP], vq[kP];   // the next shared tile (keys outside the block's: zeros)
    const auto load = [&](int tile) {
#pragma unroll
        for (int i = 0; i < kP; ++i) {
            const int x = tid + i * kBlock, key = tile * kKeys + x / kPieces8, p = x % kPieces8;
            if (key < kmin || key > kmax) {
                kq[i] = vq[i] = uint4{0, 0, 0, 0};
                continue;
            }
            const int cell = key % cap;
            kq[i] = kv_piece<KF>(ck + cell * kcs, sh.n_kv, h, p);
            vq[i] = kv_piece<KF>(cv + cell * vcs, sh.n_kv, h, p);
        }
    };
    uint4* const ks = reinterpret_cast<uint4*>(sm);                        // [key][piece]
    VTile* const vs = reinterpret_cast<VTile*>(sm + 16 * kKeys * kPieces8);   // [key / 16]
    const auto store = [&] {
#pragma unroll
        for (int i = 0; i < kP; ++i) {
            const int x = tid + i * kBlock, key = x / kPieces8, p = x % kPieces8;
            ks[key * kPieces8 + p] = kq[i];
            const hf8 v = __builtin_bit_cast(hf8, vq[i]);
#pragma unroll
            for (int j = 0; j < 8; ++j) vs[key >> 4][p * 8 + j][key & 15] = v[j];
        }
    };
    const auto own_cell = [&](int key) { return (int) (tree_cell(tt, key) % cap); };

    // this lane's query row, 8 dims a 16-dim step, as two fp16 terms: the rounding and what it leaves
    const bool ok = work && r < G;
    const int head = h * G + (r < G ? r : 0);
    const float* q = a.q + ((size_t) row * sh.n_head + head) * HD + hk * 8;
    uint4 qf[KS], ql[KS];
#pragma unroll
    for (int s = 0; s < KS; ++s) {
        const float4 x0 = *reinterpret_cast<const float4*>(q + s * 16), x1 = *reinterpret_cast<const float4*>(q + s * 16 + 4);
        const float v[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float rest[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) rest[i] = v[i] - (float) (_Float16) v[i];
        qf[s] = to_h8(v), ql[s] = to_h8(rest);
    }
    ff8 o[KS];   // dims s * 16 + hk * 8 .. + 7
#pragma unroll
    for (int s = 0; s < KS; ++s) o[s] = ff8{0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, l = 0.f;
    if (RG > 1 && t0 < own0) load(t0);
    for (int tile = t0; tile <= t1; ++tile) {
        const bool own = kOwn && tile >= own0;
        if (!own) {
            __syncthreads();
            store();
            __syncthreads();
            if (tile < t1 && tile + 1 < own0) load(tile + 1);
        } else if (RG > 1 && tile == max(own0, t0)) {
            __syncthreads();   // the shared tiles are read: their memory is the waves' own now
        }
        if (!work || tile < lo / kKeys || tile > hi / kKeys) continue;   // another row's tile
        // the row's scores for the tile's keys
        float v[NK][8], mx = -INFINITY;
#pragma unroll
        for (int kb = 0; kb < NK; ++kb) {
            ff8 s = {0, 0, 0, 0, 0, 0, 0, 0};
            uint4 kf[KS];
            if (own) {
                const int key = tile * kKeys + kb * 16 + r;
                const bool in = key >= lo && key <= hi;
                const uint8_t* cell = ck + (in ? own_cell(key) : 0) * kcs;
#pragma unroll
                for (int d = 0; d < KS; ++d) kf[d] = in ? kv_piece<KF>(cell, sh.n_kv, h, d * 2 + hk) : uint4{0, 0, 0, 0};
            } else {
#pragma unroll
                for (int d = 0; d < KS; ++d) kf[d] = ks[(kb * 16 + r) * kPieces8 + d * 2 + hk];
            }
#pragma unroll
            for (int d = 0; d < KS; ++d) {
                s = mma(kf[d], qf[d], s);
                s = mma(kf[d], ql[d], s);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = tile * kKeys + kb * 16 + hk * 8 + j;
                v[kb][j] = key < lo || key > hi ? -INFINITY : s[j] * kLog2e;
                mx = fmaxf(mx, v[kb][j]);
            }
        }
        // the online softmax
        mx = fmaxf(mx, __shfl_xor(mx, 16));
        const float mn = fmaxf(m, mx), corr = mn == -INFINITY ? 1.f : exp2f(m - mn);
        float sum = 0.f;
        uint4 p[NK];
#pragma unroll
        for (int kb = 0; kb < NK; ++kb) {
            float e[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                e[j] = v[kb][j] == -INFINITY ? 0.f : exp2f(v[kb][j] - mn);
                sum += e[j];
            }
            p[kb] = to_h8(e);
        }
        l = l * corr + sum;
        m = mn;
        if (__ballot(corr != 1.f))   // a row's maximum moved
#pragma unroll
            for (int d = 0; d < KS; ++d) o[d] *= corr;
#pragma unroll
        for (int kb = 0; kb < NK; ++kb) {
            const VTile* vt = &vs[kb];
            if (own) {   // 16 keys' values into the wave's own tile
                VTile* const w = reinterpret_cast<VTile*>(sm) + rg;
                uint4 vp[16 * kPieces8 / 32];
#pragma unroll
                for (int i = 0; i < 16 * kPieces8 / 32; ++i) {
                    const int x = lane + i * 32, key = tile * kKeys + kb * 16 + x / kPieces8;
                    const bool in = key >= lo && key <= hi;
                    vp[i] = in ? kv_piece<KF>(cv + own_cell(key) * vcs, sh.n_kv, h, x % kPieces8) : uint4{0, 0, 0, 0};
                }
                __atomic_signal_fence(__ATOMIC_SEQ_CST);   // a wave's shared memory accesses stay in order
#pragma unroll
                for (int i = 0; i < 16 * kPieces8 / 32; ++i) {
                    const int x = lane + i * 32;
                    const hf8 e = __builtin_bit_cast(hf8, vp[i]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) (*w)[(x % kPieces8) * 8 + j][x / kPieces8] = e[j];
                }
                __atomic_signal_fence(__ATOMIC_SEQ_CST);
                vt = w;
            }
#pragma unroll
            for (int d = 0; d < KS; ++d) o[d] = mma(*reinterpret_cast<const uint4*>(&(*vt)[d * 16 + r][hk * 8]), p[kb], o[d]);
        }
    }
    const float L = l + __shfl_xor(l, 16);
    if (!ok) return;
    // the chunk's unnormalized output, its max (natural log units) and sum
    const size_t at = ((size_t) row * sh.n_head + head) * kMaxChunks + ch;
    float* out = a.out + at * HD + hk * 8;
    if (hk == 0) *reinterpret_cast<float2*>(a.out + part_ml(rows, sh.n_head) + 2 * at) = make_float2(m * 0.6931471805599453f, L);
#pragma unroll
    for (int d = 0; d < KS; ++d) {
        *reinterpret_cast<float4*>(out + d * 16) = make_float4(o[d][0], o[d][1], o[d][2], o[d][3]);
        *reinterpret_cast<float4*>(out + d * 16 + 4) = make_float4(o[d][4], o[d][5], o[d][6], o[d][7]);
    }
}

template <KvType KF>
void launch(const Attn& d, const DecArgs& a, int rows, int64_t chunks, cudaStream_t st) {
    const auto grid = [&](int rg) { return dim3((unsigned) chunks, (unsigned) ((rows + rg - 1) / rg * d.sh.n_kv)); };
    if (d.kv.at.n > 0) {   // a batch's rows, each its own conversation's
        if (d.tree) attn_decode_wmma_kernel<KF, 1, true, KvSegs><<<grid(1), 32, 0, st>>>(a, d.kv, rows);
        else attn_decode_wmma_kernel<KF, 1, false, KvSegs><<<grid(1), 32, 0, st>>>(a, d.kv, rows);
        return;
    }
    const SegKv& c = d.kv.c[0];   // (the launch's arguments stay short)
    if (d.tree) {
        if (rows > 1) attn_decode_wmma_kernel<KF, 8, true, SegKv><<<grid(8), 256, 0, st>>>(a, c, rows);
        else attn_decode_wmma_kernel<KF, 1, true, SegKv><<<grid(1), 32, 0, st>>>(a, c, rows);
    } else if (rows > 4) {
        attn_decode_wmma_kernel<KF, 8, false, SegKv><<<grid(8), 256, 0, st>>>(a, c, rows);
    } else {   // (a lone row too: the block's other waves load its tiles a tile ahead)
        attn_decode_wmma_kernel<KF, 4, false, SegKv><<<grid(4), 128, 0, st>>>(a, c, rows);
    }
}

}  // namespace

void attn_chunks(const Attn& d, int rows, cudaStream_t st) {
    const LayerShape& sh = d.sh;
    const int G = sh.n_kv > 0 ? sh.n_head / sh.n_kv : 0;
    if (sh.hd != HD || G < 1 || sh.n_head % sh.n_kv || G > kMaxGroup) throw std::invalid_argument("museglimmer attention: unsupported shape");
    DecArgs a;
    a.q = d.q, a.pos = d.pos, a.sh = sh, a.out = d.scratch, a.tree = d.tree;
    const int64_t chunks = chunk_bound(sh.window > 0 && d.max_keys > sh.window ? sh.window : d.max_keys);
    switch (d.kv_type) {
        case KvType::F16: launch<KvType::F16>(d, a, rows, chunks, st); break;
        case KvType::F8: launch<KvType::F8>(d, a, rows, chunks, st); break;
        case KvType::I8: launch<KvType::I8>(d, a, rows, chunks, st); break;
        case KvType::N4: launch<KvType::N4>(d, a, rows, chunks, st); break;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_chunks: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
