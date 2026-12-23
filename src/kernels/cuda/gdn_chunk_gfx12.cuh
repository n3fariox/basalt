// src/kernels/cuda/gdn_chunk_gfx12.cuh - the prompt GDN's chunk recurrence on RDNA4 (gfx12) WMMA, included by
// gdn_prompt.cu inside its namespace (QkChunk, Control, vector_index, fragment_index, conv_silu, ld1, CK, S).
//
// Block (value head, NW * 16 value columns), wave w owning 16 of the columns and all 128 key rows of the state as eight
// 16 x 16 FP32 WMMA accumulators.  gfx12's accumulator layout (lane l: column l % 16, rows (l / 16) * 8 + i) is its B
// operand's (column l % 16, k = (l / 16) * 8 + i), so the state tiles go to K S and Q S as B (rounded to BF16, as the
// CUDA kernel does) and Delta diag(suffix) to the state update with no transposes.  The 16 x 16 solve and mqk products
// run in FP32 on the lanes (the CUDA kernel's are TF32).  The chunk's q, k, k^T, control and conv inputs are loaded
// into registers during the chunk before and land in a second LDS buffer: one block barrier a chunk.
#pragma once

namespace gfx12 {
typedef short s8v __attribute__((ext_vector_type(8)));
typedef float f8v __attribute__((ext_vector_type(8)));

constexpr int QS = S + 8;    // q / k row stride (halves): rows 16 bytes apart in the banks
constexpr int KTS = CK + 8;  // k^T row stride (halves)

template <int NW> struct alignas(16) Buf {
    __nv_bfloat16 q[CK * QS];
    __nv_bfloat16 k[CK * QS];
    __nv_bfloat16 kt[S * KTS];
    float solve[CK * CK], mqk[CK * CK];   // row-major
    float prefix[CK], suffix[CK];
    float val[(CK + 3) * NW * 16];        // the conv inputs of rows -3 .. 15, [row][column]
};

__device__ __forceinline__ unsigned short bf_bits(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

template <class In, int HK, int HV, int NW> struct Loader {
    static constexpr int NT = NW * 32, C = conv_channels<HK, HV>();
    static constexpr int EL = 16 / (int) sizeof(In), VPR = NW * 16 / EL;   // values a piece, pieces a row
    static constexpr int QKP = 2 * CK * (S / 8), CTP = 2 * 64 + 8, VP = (CK + 3) * VPR;
    static constexpr int NQK = (QKP + NT - 1) / NT, NCT = (CTP + NT - 1) / NT, NV = (VP + NT - 1) / NT;
    uint4 qk[NQK], ct[NCT], v[NV];

    __device__ void load(const QkChunk* qkc, const Control* ctl, const In* vsrc, int chunk, int T, int tid) {
#pragma unroll
        for (int i = 0; i < NQK; ++i) {
            const int p = tid + i * NT;
            if (p < QKP) {
                const int which = p / (CK * 16), row = (p / 16) % CK, cg = p % 16;
                const __nv_bfloat16* src = which ? qkc->k : qkc->q;
                qk[i] = *reinterpret_cast<const uint4*>(src + vector_index(row, cg * 8));
            }
        }
#pragma unroll
        for (int i = 0; i < NCT; ++i) {
            const int p = tid + i * NT;
            if (p < CTP) ct[i] = reinterpret_cast<const uint4*>(ctl)[p];   // solve, mqk, prefix, suffix in order
        }
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int p = tid + i * NT;
            const int t = chunk * CK + p / VPR - 3;
            if (p < VP && t >= 0 && t < T)
                v[i] = *reinterpret_cast<const uint4*>(vsrc + (int64_t) t * C + (p % VPR) * EL);
        }
    }
    __device__ void store(Buf<NW>& b, const float* hist, int ch0, int chunk, int T, int tid) const {
#pragma unroll
        for (int i = 0; i < NQK; ++i) {
            const int p = tid + i * NT;
            if (p < QKP) {
                const int which = p / (CK * 16), row = (p / 16) % CK, cg = p % 16;
                *reinterpret_cast<uint4*>((which ? b.k : b.q) + row * QS + cg * 8) = qk[i];
                if (which) {
                    const unsigned w[4] = {qk[i].x, qk[i].y, qk[i].z, qk[i].w};
                    unsigned short* kt = reinterpret_cast<unsigned short*>(b.kt);
#pragma unroll
                    for (int j = 0; j < 8; ++j) kt[(cg * 8 + j) * KTS + row] = (unsigned short) (w[j / 2] >> (16 * (j & 1)));
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NCT; ++i) {
            const int p = tid + i * NT;
            if (p < 128) {   // a fragment word: (row, col), (row + 8, col), (row, col + 1), (row + 8, col + 1)
                const int q = p % 64, row = (q % 32) / 4, col = (q / 32) * 8 + (q % 4) * 2;
                float* m = p < 64 ? b.solve : b.mqk;
                m[row * CK + col] = __uint_as_float(ct[i].x);
                m[(row + 8) * CK + col] = __uint_as_float(ct[i].y);
                m[row * CK + col + 1] = __uint_as_float(ct[i].z);
                m[(row + 8) * CK + col + 1] = __uint_as_float(ct[i].w);
            } else if (p < CTP) {
                reinterpret_cast<uint4*>(b.prefix)[p - 128] = ct[i];   // prefix and suffix are adjacent
            }
        }
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int p = tid + i * NT;
            if (p < VP) {
                const int r = p / VPR, c = (p % VPR) * EL, t = chunk * CK + r - 3;
                float* d = b.val + r * NW * 16 + c;
                if (t >= 0 && t < T) {
                    const In* e = reinterpret_cast<const In*>(&v[i]);
#pragma unroll
                    for (int j = 0; j < EL; ++j) d[j] = ld1(e + j);
                } else {
#pragma unroll
                    for (int j = 0; j < EL; ++j) d[j] = t < 0 ? hist[(ch0 + c + j) * 3 + t + 3] : 0.0f;
                }
            }
        }
    }
};

template <class In, int HK, int HV, int NW>
__global__ void __launch_bounds__(NW * 32) gdn_chunk_gfx12_kernel(float* __restrict__ state, const float* __restrict__ hist,
                                                                  const In* __restrict__ qkv, const float* __restrict__ conv_w,
                                                                  const QkChunk* __restrict__ qk, const Control* __restrict__ ctl,
                                                                  __nv_bfloat16* __restrict__ y, int T) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int C = conv_channels<HK, HV>(), NB = S / (NW * 16);
    __shared__ Buf<NW> buf[2];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int head = blockIdx.x / NB, vstart = (blockIdx.x % NB) * NW * 16;
    const int chunks = (T + CK - 1) / CK;
    const int n = lane & 15, half = lane >> 4;       // column, and rows half * 8 .. + 7 of the accumulators
    const int col = wave * 16 + n;                   // the lane's column in the block
    const int ch0 = 2 * HK * S + head * S + vstart;  // the block's first value channel
    const QkChunk* qkc = qk + (int64_t) (head % HK) * chunks;
    const Control* ctc = ctl + (int64_t) head * chunks;
    const In* vsrc = qkv + ch0;
    const size_t rs = (size_t) HV * S;
    const float scale = rsqrtf((float) S);
    f8v st[S / 16];
#pragma unroll
    for (int m = 0; m < S / 16; ++m)
#pragma unroll
        for (int i = 0; i < 8; ++i) st[m][i] = state[(size_t) (m * 16 + half * 8 + i) * rs + head * S + vstart + col];
    float w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = conv_w[(ch0 + col) * 4 + i];

    Loader<In, HK, HV, NW> ld;
    ld.load(qkc, ctc, vsrc, 0, T, tid);
    ld.store(buf[0], hist, ch0, 0, T, tid);
    __syncthreads();
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const Buf<NW>& b = buf[chunk & 1];
        if (chunk + 1 < chunks) ld.load(qkc + chunk + 1, ctc + chunk + 1, vsrc, chunk + 1, T, tid);
        // pred = K S, hq = Q S
        f8v pred = {}, hq = {};
#pragma unroll
        for (int m = 0; m < S / 16; ++m) {
            s8v bs;
#pragma unroll
            for (int i = 0; i < 8; ++i) bs[i] = (short) bf_bits(st[m][i]);
            const s8v ak = *reinterpret_cast<const s8v*>(b.k + n * QS + m * 16 + half * 8);
            const s8v aq = *reinterpret_cast<const s8v*>(b.q + n * QS + m * 16 + half * 8);
            pred = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ak, bs, pred);
            hq = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aq, bs, hq);
        }
        // the values' conv, and the residual R = V - diag(prefix) K S
        float r[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = half * 8 + i;
            const float* x = b.val + row * NW * 16 + col;
            const float v = chunk * CK + row < T ? conv_silu<In>(x[0], x[NW * 16], x[2 * NW * 16], x[3 * NW * 16], w) : 0.0f;
            r[i] = v - b.prefix[row] * pred[i];
        }
        // Delta = solve R, out = diag(prefix) Q S + mqk Delta: the column's other 8 rows from lane l ^ 16 (kept apart
        // from the lane's own: an array indexed by the lane's half would live in scratch)
        float ro[8], d[8], dn[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) ro[i] = __shfl_xor(r[i], 16, 32);
        const int own = half * 8, oth = (half ^ 1) * 8;
        const auto row_x = [&](const float* m, const float (&mine)[8], const float (&other)[8], float acc) {
            const float4 a0 = *reinterpret_cast<const float4*>(m + own), a1 = *reinterpret_cast<const float4*>(m + own + 4);
            const float4 b0 = *reinterpret_cast<const float4*>(m + oth), b1 = *reinterpret_cast<const float4*>(m + oth + 4);
            acc = fmaf(a0.x, mine[0], acc); acc = fmaf(a0.y, mine[1], acc); acc = fmaf(a0.z, mine[2], acc); acc = fmaf(a0.w, mine[3], acc);
            acc = fmaf(a1.x, mine[4], acc); acc = fmaf(a1.y, mine[5], acc); acc = fmaf(a1.z, mine[6], acc); acc = fmaf(a1.w, mine[7], acc);
            acc = fmaf(b0.x, other[0], acc); acc = fmaf(b0.y, other[1], acc); acc = fmaf(b0.z, other[2], acc); acc = fmaf(b0.w, other[3], acc);
            acc = fmaf(b1.x, other[4], acc); acc = fmaf(b1.y, other[5], acc); acc = fmaf(b1.z, other[6], acc); acc = fmaf(b1.w, other[7], acc);
            return acc;
        };
#pragma unroll
        for (int i = 0; i < 8; ++i) d[i] = row_x(b.solve + (half * 8 + i) * CK, r, ro, 0.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) dn[i] = __shfl_xor(d[i], 16, 32);
        const int t0 = chunk * CK + half * 8;
        __nv_bfloat16* yo = y + ((int64_t) t0 * HV + head) * S + vstart + col;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = half * 8 + i;
            const float s = row_x(b.mqk + row * CK, d, dn, b.prefix[row] * hq[i]);
            if (t0 + i < T) yo[(int64_t) i * HV * S] = __float2bfloat16_rn(s * scale);
        }
        // S = decay S + K^T diag(suffix) Delta
        s8v bd;
#pragma unroll
        for (int i = 0; i < 8; ++i) bd[i] = (short) bf_bits(d[i] * b.suffix[half * 8 + i]);
        const float decay = b.prefix[CK - 1];
#pragma unroll
        for (int m = 0; m < S / 16; ++m) {
            const s8v a = *reinterpret_cast<const s8v*>(b.kt + (m * 16 + n) * KTS + half * 8);
            st[m] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bd, st[m] * decay);
        }
        if (chunk + 1 < chunks) ld.store(buf[(chunk + 1) & 1], hist, ch0, chunk + 1, T, tid);
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < S / 16; ++m)
#pragma unroll
        for (int i = 0; i < 8; ++i) state[(size_t) (m * 16 + half * 8 + i) * rs + head * S + vstart + col] = st[m][i];
#endif
}

template <class In, int HK, int HV, int NW>
void launch(float* state, const float* hist, const In* qkv, const float* conv_w, const QkChunk* qk, const Control* ctl,
            __nv_bfloat16* y, int T, cudaStream_t s) {
    gdn_chunk_gfx12_kernel<In, HK, HV, NW><<<HV * (S / (NW * 16)), NW * 32, 0, s>>>(state, hist, qkv, conv_w, qk, ctl, y, T);
}
}  // namespace gfx12
