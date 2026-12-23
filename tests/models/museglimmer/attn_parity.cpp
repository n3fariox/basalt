// tests/models/museglimmer/attn_parity.cpp - prompt and decode attention against a CPU reference in double over the same
// queries and fp16 or int8 keys and values: 32 query heads over 2 key/value heads of 128, a sliding-window layer (window 2048, its ring
// of 4128 cells) and a global one, rows that start past the window, the output times sigmoid of the gate. Exits 77
// without a GPU. Cases follow PierpaoloPernici's community port.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

double fp16(float x) { return (double) __half2float(__float2half_rn(x)); }

// One layer: `rows` positions from pos0 over keys [max(0, p - window + 1), p] (window 0: [0, p]), a cache of `cap` cells.
void run(const char* name, int window, int64_t cap, int64_t pos0, int rows, double q_std,
         mg::KvType type = mg::KvType::F16, bool decode = false) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    const int64_t keys = pos0 + rows;
    std::mt19937 rng(1234 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * q_std);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    const int64_t cell_bytes = mg::kv_cell_bytes(type, KV, HD);
    // Leave different amounts of padding between K and V cells to catch a copy using the other plane's stride.
    const int64_t ks = cell_bytes + (decode ? 16 : 0), vs = cell_bytes + (decode ? 32 : 0);
    // Keep the values actually stored in the cache for the double reference.
    auto pack = [&](std::vector<float>& x, int64_t stride) {
        std::vector<uint8_t> cache((size_t) (cap * stride));
        for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p) {
            auto* cell = cache.data() + (p % cap) * stride;
            for (int i = 0; i < KV * HD; ++i) {
                float& value = x[(size_t) (p * KV * HD + i)];
                if (type == mg::KvType::F16) {
                    const __half v = __float2half_rn(value);
                    std::memcpy(cell + i * 2, &v, 2);
                } else {
                    const int group = i / mg::kKvGroup;
                    const float scale = (4 + group) / 128.f;
                    const __half sc = __float2half_rn(scale);
                    if (i % mg::kKvGroup == 0) std::memcpy(cell + KV * HD + group * 2, &sc, 2);
                    const int code = std::clamp((int) std::round(value / scale), -127, 127);
                    cell[i] = (uint8_t) code;
                    value = (float) code * scale;
                }
            }
        }
        return cache;
    };
    const auto kc = pack(kf, ks), vc = pack(vf, vs);
    float *dq, *dg, *dout;
    void *dk, *dv;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    ck(cudaMalloc(&dk, kc.size()));
    ck(cudaMalloc(&dv, vc.size()));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, kc.data(), kc.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, vc.data(), vc.size(), cudaMemcpyHostToDevice));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap;
    a.kv_type = type, a.kv.cs = ks, a.kv.vcs = vs;
    auto attend = [&](int n, float* dst) {
        const size_t count = (size_t) n * H * HD;
        if (!decode) {
            mg::attn_prompt(a, n, nullptr);
            ck(cudaMemcpy(dst, dout, count * sizeof(float), cudaMemcpyDeviceToHost));
            return;
        }
        std::vector<int32_t> pos(n);
        for (int r = 0; r < n; ++r) pos[r] = (int32_t) (a.pos0 + r);
        int32_t* dp;
        float* scratch;
        ck(cudaMalloc(&dp, n * sizeof(int32_t)));
        ck(cudaMemcpy(dp, pos.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
        ck(cudaMalloc(&scratch, mg::attn_scratch_floats(n, H, HD) * sizeof(float)));
        mg::Attn d;
        d.q = a.q, d.pos = dp, d.gate = a.gate, d.ld_gate = a.ld_gate, d.sh = a.sh;
        d.kv.c[0] = a.kv, d.kv_type = type, d.max_keys = keys;
        d.scratch = scratch, d.act = dout;
        mg::attn_decode(d, n, nullptr);
        std::vector<uint16_t> bits(count);
        ck(cudaMemcpy(bits.data(), dout, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        std::transform(bits.begin(), bits.end(), dst, basalt::kernels::f32_from_bf16);
        ck(cudaFree(scratch));
        ck(cudaFree(dp));
    };
    std::vector<float> out(q.size()), again(q.size());
    attend(rows, out.data());
    attend(rows, again.data());
    // Check every seventh row and the last. The prompt rounds its queries to fp16.
    // Decode keeps the residual as a second term, so compare against the full query.
    double max_err = 0, sum_sq = 0, ref_sq = 0;
    double max_relative = 0, worst_ref = 0, worst_out = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; r = r + 7 < rows || r == rows - 1 ? r + 7 : rows - 1) {
        const int64_t p = pos0 + r, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            const float* qr = &q[((size_t) r * H + h) * HD];
            s.assign((size_t) (p - lo + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = lo; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < HD; ++i)
                    d += (decode ? (double) qr[i] : fp16(qr[i])) * fp16(kf[(size_t) ((j * KV + kh) * HD + i)]);
                s[(size_t) (j - lo)] = d;
                mx = std::max(mx, d);
            }
            double l = 0;
            for (double& x : s) l += (x = std::exp(x - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * fp16(vf[(size_t) ((j * KV + kh) * HD + i)]);
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                if (decode && o != 0.0 && e / std::fabs(o) > max_relative) {
                    max_relative = e / std::fabs(o);
                    worst_ref = o;
                    worst_out = out[at];
                }
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("%s: max abs error %.3g, relative rms %.3g\n", name, max_err, rel);
    if (decode)
        std::printf("max relative error %.3g at reference %.6g, output %.6g\n", max_relative, worst_ref, worst_out);
    check(rel < 2e-3 && max_err < 2e-2, name);
    check(std::equal(out.begin(), out.end(), again.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits on a second call");
    // Recompute the last position alone with the same prefix and ring contents.
    const size_t at = (size_t) (rows - 1) * H * HD;
    a.q = dq + at, a.gate = dg + at, a.pos0 += rows - 1;
    attend(1, again.data());
    check(std::memcmp(again.data(), out.data() + at, H * HD * 4) == 0, "the same bits alone and at the end of a batch");
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
}

// A tree window (kernels.hpp kTreeSlots): 16 nodes over a common past, node t's key and value in the cell of w0 + t. Each
// row must have the bits of a lone row whose cache holds the row's ancestors at their own positions.
void run_tree(const char* name, int window, int64_t cap, int64_t w0, mg::KvType type) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, N = 16;
    std::mt19937 rng(91 + (unsigned) w0 + (unsigned) window);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int64_t cb = mg::kv_cell_bytes(type, KV, HD);
    std::vector<float> q((size_t) N * H * HD), gate(q.size());
    for (float& x : q) x = nd(rng) * 0.2f;
    for (float& x : gate) x = nd(rng);
    const auto cache = [&] {   // every cell its own values
        std::vector<uint8_t> c((size_t) (cap * cb));
        for (int64_t i = 0; i < cap; ++i)
            for (int j = 0; j < KV * HD; ++j) {
                uint8_t* cell = c.data() + i * cb;
                if (type == mg::KvType::F16) {
                    const __half v = __float2half_rn(nd(rng));
                    std::memcpy(cell + j * 2, &v, 2);
                } else {
                    const __half sc = __float2half_rn(0.03f);
                    cell[j] = (uint8_t) (int8_t) std::clamp((int) (nd(rng) * 33.f), -127, 127);
                    if (j % mg::kKvGroup == 0) std::memcpy(cell + KV * HD + j / mg::kKvGroup * 2, &sc, 2);
                }
            }
        return c;
    };
    const std::vector<uint8_t> k0 = cache(), v0 = cache();
    int par[N] = {-1}, dep[N] = {0};
    for (int t = 1; t < N; ++t) par[t] = (int) (rng() % (unsigned) t), dep[t] = dep[par[t]] + 1;
    std::vector<int32_t> tab((size_t) N * mg::kTreeSlots, 0), pos(N);
    for (int t = 0; t < N; ++t) {
        pos[(size_t) t] = (int32_t) (w0 + dep[t]);
        int32_t* row = &tab[(size_t) t * mg::kTreeSlots];
        row[0] = (int32_t) w0;
        for (int u = t; u >= 0; u = par[u]) row[1 + dep[u]] = (int32_t) (w0 + u);
    }
    float *dq, *dg, *scr;
    uint8_t *dk, *dv;
    int32_t *dp, *dt;
    uint16_t* act;
    ck(cudaMalloc(&dq, q.size() * 4)), ck(cudaMalloc(&dg, q.size() * 4)), ck(cudaMalloc(&act, q.size() * 2));
    ck(cudaMalloc(&dk, k0.size())), ck(cudaMalloc(&dv, v0.size()));
    ck(cudaMalloc(&dp, N * 4)), ck(cudaMalloc(&dt, tab.size() * 4));
    ck(cudaMalloc(&scr, mg::attn_scratch_floats(N, H, HD) * 4));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dp, pos.data(), N * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dt, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice));
    const auto call = [&](int r0, int n, const int32_t* tree, std::vector<uint16_t>& out) {
        mg::Attn a;
        a.q = dq + (size_t) r0 * H * HD, a.pos = dp + r0, a.gate = dg + (size_t) r0 * H * HD, a.ld_gate = H * HD;
        a.sh.n_head = H, a.sh.n_kv = KV, a.sh.window = window, a.kv_type = type;
        a.kv.c[0].k = dk, a.kv.c[0].v = dv, a.kv.c[0].cap = cap;
        a.max_keys = window ? window : 16384, a.scratch = scr, a.act = act, a.tree = tree;
        mg::attn_decode(a, n, nullptr);
        out.resize((size_t) n * H * HD);
        ck(cudaMemcpy(out.data(), act, out.size() * 2, cudaMemcpyDeviceToHost));
    };
    ck(cudaMemcpy(dk, k0.data(), k0.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, v0.data(), v0.size(), cudaMemcpyHostToDevice));
    std::vector<uint16_t> tree, plain, one;
    call(0, N, dt, tree);
    call(0, N, nullptr, plain);   // the table must matter
    int bad = 0;
    for (int t = 0; t < N; ++t) {
        std::vector<uint8_t> k = k0, v = v0;
        for (int u = t; u >= 0; u = par[u]) {
            const int64_t to = (w0 + dep[u]) % cap * cb, from = (w0 + u) % cap * cb;
            std::memcpy(&k[(size_t) to], &k0[(size_t) from], (size_t) cb);
            std::memcpy(&v[(size_t) to], &v0[(size_t) from], (size_t) cb);
        }
        ck(cudaMemcpy(dk, k.data(), k.size(), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dv, v.data(), v.size(), cudaMemcpyHostToDevice));
        call(t, 1, nullptr, one);
        bad += std::memcmp(one.data(), &tree[(size_t) t * H * HD], one.size() * 2) != 0;
    }
    std::printf("%s: %d of %d tree rows differ from their paths' rows\n", name, bad, N);
    check(bad == 0, name);
    check(tree != plain, "the key table changes the rows");
    for (void* x : {(void*) dq, (void*) dg, (void*) act, (void*) dk, (void*) dv, (void*) dp, (void*) dt, (void*) scr}) cudaFree(x);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    run("sliding window 2048, ring of 4128, rows 3000..3299", 2048, 4128, 3000, 300, 0.25);
    run("global, rows 2048..2347 over every key", 0, 2048 + 300, 2048, 300, 0.25);
    run("global, sharp scores, rows 0..199", 0, 200, 0, 200, 0.6);
    run("int8, global, both sides of a tile boundary", 0, 128, 29, 68, 0.25, mg::KvType::I8);
    run("int8, sliding window, ring wrap", 2048, 4128, 4093, 99, 0.25, mg::KvType::I8);
    run("int8 decode, unequal cell strides", 0, 128, 29, 16, 0.25, mg::KvType::I8, true);
    run("int8 decode, one and two tiles in the same group", 0, 1088, 1017, 63, 0.25, mg::KvType::I8, true);
    run("int8 decode, unequal strides across ring wrap", 2048, 4128, 4120, 16, 0.25, mg::KvType::I8, true);
    run_tree("tree, sliding window across a ring wrap, fp16", 2048, 2112, 4216, mg::KvType::F16);
    run_tree("tree, sliding window, int8", 2048, 4128, 3001, mg::KvType::I8);
    run_tree("tree, global, nodes across a chunk's end, int8", 0, 1100, 1015, mg::KvType::I8);
    run_tree("tree, global, from the first position, fp16", 0, 64, 0, mg::KvType::F16);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
