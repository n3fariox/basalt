// src/models/museglimmer/kernels/hip/attn_prompt_wmma.cu - a prompt chunk's attention (kernels.hpp attn_prompt) on RDNA4's
// WMMA (gfx12): attn_prompt.cu's arithmetic (fp16 queries, keys, values and probabilities, fp32 sums, a base-2 online
// softmax over a fixed grid of key tiles) with the products turned so that no fragment needs a shuffle.
//
// gfx12: lane l holds row l % 16 of A and column l % 16 of B at inner index (l / 16) * 8 .. + 7, and of the result column
// l % 16 at rows (l / 16) * 8 .. + 7. Scores are K . Q^T: a lane gets its query row's scores for 8 keys, which are its
// piece of the probabilities as the B of V^T . P^T; that gives it 8 output dims of the same query row. A row's softmax
// takes two lanes.
//
// A block takes the query heads of one key/value head over a run of positions, 16 (position, head) rows a wave; its waves
// share each tile's fragments of keys (rows of dims) and values (transposed: a dim's keys side by side) in shared memory,
// two tiles in turn: one is used while the next is stored. Every block reads the same keys, so with room in the caller's
// planes (stage_k, stage_v) the chunk's keys and values are first converted once to fp16 fragments there; else each block
// converts its own, to the same bits.
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/kernels/hip/attn_wmma.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

using namespace attn_wmma;

constexpr int KS = HD / 16;
constexpr int kKeys = 32, NK = kKeys / 16;   // keys a tile
constexpr int kWaves = 8, kBlock = 32 * kWaves;
constexpr int kPieces = kKeys * (HD / 8) / kBlock;   // 8-value pieces of a tile's keys (and of its values) a thread reads
constexpr int kFrags = NK * KS;                      // a tile's fragments of keys (and of values)
static_assert(kFrags == kPieces * kWaves);

/// A tile's fragments [keys / 16][dims / 16][lane], 8 values a lane: a lane's piece of its key, or 8 keys of its dim.
/// The lanes' pieces lie side by side: in other orders shared memory takes twice the cycles.
struct Tile {
    uint4 k[kFrags][32], v[kFrags][32];
};

/// Piece c (dims c * 8 .. + 7) of a tile's key `key`, of the keys and of the values, into the tile.
__device__ __forceinline__ void put_piece(Tile& t, int key, int c, uint4 k, uint4 v) {
    const int kb = key >> 4, f = kb * KS + (c >> 1);
    t.k[f][(c & 1) * 16 + (key & 15)] = k;
    const hf8 h = __builtin_bit_cast(hf8, v);
    _Float16* o = reinterpret_cast<_Float16*>(t.v[f]) + (((key >> 3) & 1) * 16 + (c & 1) * 8) * 8 + (key & 7);
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j * 8] = h[j];
}

struct Cells {   // the cache's cells of the keys kmin .. kmax
    const uint8_t *k, *v;
    int64_t kcs, vcs;
    int cap, n_kv, kmin, kmax;
};
/// Thread tid's piece i of a tile: the key in the tile and its piece; reads it converted, zeros outside kmin .. kmax.
template <KvType KF>
__device__ __forceinline__ void read_piece(const Cells& s, int h, int tile, int x, uint4& k, uint4& v) {
    const int key = tile * kKeys + x / (HD / 8), c = x % (HD / 8);
    if (key < s.kmin || key > s.kmax) {
        k = v = uint4{0, 0, 0, 0};
        return;
    }
    const int cell = key % s.cap;
    k = kv_piece<KF>(s.k + cell * s.kcs, s.n_kv, h, c);
    v = kv_piece<KF>(s.v + cell * s.vcs, s.n_kv, h, c);
}
Cells cells_of(const AttnPrompt& a, int kmin, int kmax, KvType kf) {
    const int64_t cb = kv_cell_bytes(kf, a.sh.n_kv, HD);
    Cells s;
    s.k = static_cast<const uint8_t*>(a.kv.k), s.v = static_cast<const uint8_t*>(a.kv.v);
    s.kcs = a.kv.cs ? a.kv.cs : cb, s.vcs = a.kv.vcs ? a.kv.vcs : cb;
    s.cap = (int) (a.kv.cap < (1ll << 30) ? a.kv.cap : (1ll << 30));
    s.n_kv = a.sh.n_kv, s.kmin = kmin, s.kmax = kmax;
    return s;
}

/// The planes: [n_kv][tiles from t0][kFrags][32], a tile's keys and its values.
struct Planes {
    uint4 *k = nullptr, *v = nullptr;
    int t0 = 0, tiles = 0;
};
template <KvType KF>
__global__ void __launch_bounds__(kBlock) attn_stage_kernel(Cells s, Planes p) {
    __shared__ __attribute__((aligned(16))) Tile t;
    const int tid = threadIdx.x, h = blockIdx.x;
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
        const int x = tid + i * kBlock;
        uint4 k, v;
        read_piece<KF>(s, h, p.t0 + (int) blockIdx.y, x, k, v);
        put_piece(t, x / (HD / 8), x % (HD / 8), k, v);
    }
    __syncthreads();
    const size_t at = ((size_t) h * p.tiles + blockIdx.y) * kFrags * 32;
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
        const int x = tid + i * kBlock;
        p.k[at + x] = t.k[x >> 5][x & 31];
        p.v[at + x] = t.v[x >> 5][x & 31];
    }
}

template <KvType KF, bool STAGED>
__global__ void __launch_bounds__(kBlock) attn_prompt_wmma_kernel(AttnPrompt a, Cells cells, Planes planes, int rows) {
    __shared__ __attribute__((aligned(16))) Tile ts[2];
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, r = lane & 15, hk = lane >> 4;
    const int h = blockIdx.x, per = 16 * kWaves / G, first = blockIdx.y * per, last = min(first + per, rows) - 1;
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    cells.kmin = kmin, cells.kmax = kmax;
    uint4 kq[kPieces], vq[kPieces];   // a thread's pieces of the tile after the next
    const auto load = [&](int tile) {
        const size_t at = ((size_t) h * planes.tiles + (tile - planes.t0)) * kFrags * 32 + tid;
#pragma unroll
        for (int i = 0; i < kPieces; ++i) {
            if constexpr (STAGED) kq[i] = planes.k[at + i * kBlock], vq[i] = planes.v[at + i * kBlock];
            else read_piece<KF>(cells, h, tile, tid + i * kBlock, kq[i], vq[i]);
        }
        if constexpr (STAGED)
            if (tile == t0 || tile == t1)   // zeros for the values of keys outside the block's, as read_piece gives
#pragma unroll
                for (int i = 0; i < kPieces; ++i) {
                    const int key = tile * kKeys + (wave + i * kWaves) / KS * 16 + hk * 8;
                    hf8 v = __builtin_bit_cast(hf8, vq[i]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = key + j < kmin || key + j > kmax ? (_Float16) 0 : v[j];
                    vq[i] = __builtin_bit_cast(uint4, v);
                }
    };
    const auto store = [&](Tile& t) {
#pragma unroll
        for (int i = 0; i < kPieces; ++i) {
            const int x = tid + i * kBlock;
            if constexpr (STAGED) t.k[wave + i * kWaves][lane] = kq[i], t.v[wave + i * kWaves][lane] = vq[i];
            else put_piece(t, x / (HD / 8), x % (HD / 8), kq[i], vq[i]);
        }
    };
    // this lane's row: a position's heads side by side
    const int rr = wave * 16 + r, row = first + rr / G, head = h * G + rr % G;
    const bool ok = row <= last;
    const int rs = ok ? row : last, pos = (int) a.pos0 + rs, lo = W > 0 ? pos - W + 1 : 0;
    const bool work = first + wave * 16 / G <= last;   // any row in this wave
    const float* q = a.q + ((size_t) rs * sh.n_head + head) * HD + hk * 8;
    uint4 qf[KS];
#pragma unroll
    for (int s = 0; s < KS; ++s) {
        const float4 q0 = *reinterpret_cast<const float4*>(q + s * 16), q1 = *reinterpret_cast<const float4*>(q + s * 16 + 4);
        qf[s] = to_h8({q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w});
    }
    ff8 o[KS];   // dims s * 16 + hk * 8 .. + 7
#pragma unroll
    for (int s = 0; s < KS; ++s) o[s] = ff8{0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, l = 0.f;
    load(t0);
    store(ts[t0 & 1]);
    if (t0 < t1) load(t0 + 1);
    for (int tile = t0; tile <= t1; ++tile) {
        __syncthreads();   // this tile is stored, the one before it no longer read
        const Tile& t = ts[tile & 1];
        if (tile < t1) {
            store(ts[(tile + 1) & 1]);
            if (tile + 1 < t1) load(tile + 2);
        }
        if (!work) continue;
        float v[NK][8], mx = -INFINITY;
#pragma unroll
        for (int kb = 0; kb < NK; ++kb) {
            ff8 s = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int d = 0; d < KS; ++d) s = mma(t.k[kb * KS + d][lane], qf[d], s);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = tile * kKeys + kb * 16 + hk * 8 + j;
                v[kb][j] = key < lo || key > pos ? -INFINITY : s[j] * kLog2e;
                mx = fmaxf(mx, v[kb][j]);
            }
        }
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
        for (int kb = 0; kb < NK; ++kb)
#pragma unroll
            for (int d = 0; d < KS; ++d) o[d] = mma(t.v[kb * KS + d][lane], p[kb], o[d]);
    }
    if (!work) return;
    const float inv = 1.f / (l + __shfl_xor(l, 16));
    if (!ok) return;
    float* out = a.out + ((size_t) row * sh.n_head + head) * HD + hk * 8;
    const float* gt = a.gate + (size_t) row * a.ld_gate + (size_t) head * HD + hk * 8;
#pragma unroll
    for (int d = 0; d < KS; ++d)
#pragma unroll
        for (int j = 0; j < 8; ++j) out[d * 16 + j] = o[d][j] * inv * (1.0f / (1.0f + expf(-gt[d * 16 + j])));
}

template <KvType KF>
void launch(const AttnPrompt& a, int rows, int G, cudaStream_t st) {
    const int kmax = (int) a.pos0 + rows - 1, kmin = a.sh.window > 0 ? std::max(0, (int) a.pos0 - a.sh.window + 1) : 0;
    const Cells cells = cells_of(a, kmin, kmax, KF);
    Planes p;
    p.t0 = kmin / kKeys, p.tiles = kmax / kKeys - p.t0 + 1;
    p.k = static_cast<uint4*>(a.stage_k), p.v = static_cast<uint4*>(a.stage_v);
    const int per = 16 * kWaves / G;
    const dim3 grid((unsigned) a.sh.n_kv, (unsigned) ((rows + per - 1) / per));
    if (p.k && p.v && a.stage_bytes >= (size_t) a.sh.n_kv * p.tiles * kFrags * 32 * sizeof(uint4)) {
        attn_stage_kernel<KF><<<dim3((unsigned) a.sh.n_kv, (unsigned) p.tiles), kBlock, 0, st>>>(cells, p);
        attn_prompt_wmma_kernel<KvType::F16, true><<<grid, kBlock, 0, st>>>(a, cells, p, rows);
    } else {
        attn_prompt_wmma_kernel<KF, false><<<grid, kBlock, 0, st>>>(a, cells, p, rows);
    }
}

}  // namespace

void attn_prompt(const AttnPrompt& a, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = a.sh.n_kv > 0 ? a.sh.n_head / a.sh.n_kv : 0;
    if (a.sh.hd != HD || G < 1 || a.sh.n_head % a.sh.n_kv || G > kMaxGroup || 16 % G)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported shape");
    const cudaStream_t st = (cudaStream_t) stream;
    switch (a.kv_type) {
        case KvType::F16: launch<KvType::F16>(a, rows, G, st); break;
        case KvType::F8: launch<KvType::F8>(a, rows, G, st); break;
        case KvType::I8: launch<KvType::I8>(a, rows, G, st); break;
        case KvType::N4: launch<KvType::N4>(a, rows, G, st); break;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
