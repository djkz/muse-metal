// Muse-Glimmer-1.5-30B fused Metal 4 kernels (V2: erisinky zero-spill register-direct M<=16 GEMM + LM head + zero-barrier half4 SDPA).
// Architecture: 52 dense layers (39 SWA-2048 + 13 Global NoPE at il % 4 == 3),
// E=6656, FF=19968, NH=32, NKV=2, HD=128, QK-norm, sigmoid(attn_gate), sandwich post-norm (eps=1e-8),
// unweighted embedding RMSNorm (eps=1e-5), output_multiplier * tanh(x / 20) * 20 softcap.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define E      6656u
#define FF     19968u
#define NH     32u
#define NKV    2u
#define HD     128u
#define SWA    2048u
#define SPLITS 32u

struct block_q4_K { half d; half dmin; uchar scales[12]; uchar qs[128]; };
struct block_q8_0 { half d; char qs[32]; };
struct block_q5_0 { half d; uchar qh[4]; uchar qs[16]; };

inline float bf16f(ushort u) { return as_type<float>(uint(u) << 16); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float tg_sum(float v, threadgroup float * sh, ushort sg, ushort lane, ushort nsg) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = lane < nsg ? sh[lane] : 0.0f;
    return simd_sum(r);
}

inline void scale_min_k4(int j, device const uchar * q, thread float & sc, thread float & m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// ---- M=1 fast SIMD row dot products (NR=4 rows per simdgroup) ----

template <int NR>
inline void dot_q8_0(device const uchar * const * w, int nb, device const float * x, ushort lane, thread float * sumf) {
    for (int ib = lane; ib < nb; ib += 32) {
        device const float4 * xp = (device const float4 *) (x + ib * 32);
        float4 xv[8];
        for (int i = 0; i < 8; i++) xv[i] = xp[i];
        for (short row = 0; row < NR; ++row) {
            device const block_q8_0 * b = (device const block_q8_0 *) w[row] + ib;
            device const packed_char4 * q = (device const packed_char4 *) b->qs;
            float s = 0.0f;
            for (int i = 0; i < 8; i++) s += dot(xv[i], float4(char4(q[i])));
            sumf[row] += s * float(b->d);
        }
    }
}

template <int NR>
inline void dot_q5_0(device const uchar * const * w, int nb, device const float * x, ushort lane, thread float * sumf) {
    for (int ib = lane; ib < nb; ib += 32) {
        device const float * xp = x + ib * 32;
        float xl[16], xh[16];
        for (int j = 0; j < 16; j++) { xl[j] = xp[j]; xh[j] = xp[j + 16]; }
        for (short row = 0; row < NR; ++row) {
            device const block_q5_0 * b = (device const block_q5_0 *) w[row] + ib;
            const uint qh = uint(b->qh[0]) | (uint(b->qh[1]) << 8) | (uint(b->qh[2]) << 16) | (uint(b->qh[3]) << 24);
            float s = 0.0f;
            for (int j = 0; j < 16; j++) {
                const uchar qb = b->qs[j];
                const int v0 = int((qb & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16;
                const int v1 = int((qb >> 4)    | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                s += xl[j] * float(v0) + xh[j] * float(v1);
            }
            sumf[row] += s * float(b->d);
        }
    }
}

template <int NR>
inline void dot_q4k(device const uchar * const * w, int nb, device const float * x, ushort lane, thread float * sumf) {
    const short ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
    float yl[16], yh[16];
    for (int ib = ix; ib < nb; ib += 4) {
        device const float * y4 = x + ib * 256 + 64 * iq + 8 * ir;
        float4 sumy = 0.0f;
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }
        for (short row = 0; row < NR; ++row) {
            device const block_q4_K * b = (device const block_q4_K *) w[row] + ib;
            device const ushort * sc = (device const ushort *) b->scales + iq;
            device const ushort * q1 = (device const ushort *) b->qs + 16 * iq + 4 * ir;
            device const ushort * q2 = q1 + 32;
            ushort sc16[4];
            thread const uchar * sc8 = (thread const uchar *) sc16;
            sc16[0] = sc[0] & 0x3f3f;
            sc16[1] = sc[2] & 0x3f3f;
            sc16[2] = ((sc[4] >> 0) & 0x0f0f) | ((sc[0] & 0xc0c0) >> 2);
            sc16[3] = ((sc[4] >> 4) & 0x0f0f) | ((sc[2] & 0xc0c0) >> 2);
            float4 acc1 = 0.0f, acc2 = 0.0f;
            for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * (q2[i] & 0xF000);
            }
            sumf[row] += float(b->d) * ((acc1[0] + 1.f / 256.f * acc1[1]) * sc8[0] +
                                        (acc1[2] + 1.f / 256.f * acc1[3]) * sc8[1] * 1.f / 16.f +
                                        (acc2[0] + 1.f / 256.f * acc2[1]) * sc8[4] +
                                        (acc2[2] + 1.f / 256.f * acc2[3]) * sc8[5] * 1.f / 16.f) -
                         float(b->dmin) * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
    }
}

template <int NR>
inline void dot_bf16(device const uchar * const * w, int K, device const float * x, ushort lane, thread float * sumf) {
    for (int i = lane * 8; i < K; i += 256) {
        const float4 xa = *(device const float4 *) (x + i), xb = *(device const float4 *) (x + i + 4);
        for (short row = 0; row < NR; ++row) {
            const ushort4 a = *(device const ushort4 *) (w[row] + 2 * i);
            const ushort4 b = *(device const ushort4 *) (w[row] + 2 * i + 8);
            sumf[row] += dot(xa, float4(bf16f(a.x), bf16f(a.y), bf16f(a.z), bf16f(a.w))) +
                         dot(xb, float4(bf16f(b.x), bf16f(b.y), bf16f(b.z), bf16f(b.w)));
        }
    }
}

// ============================================================================================================
// Apple M5 Max Metal 4 Neural Accelerator (mpp::tensor_ops::matmul2d) Batched GEMM
// Tile: NRA=32 rows x NRB=16 tokens x BK=128 cols, TG=128 (4 simdgroups), ONLY 8 KiB shmem (zero sb, zero sc!)
// 4 contiguous threads/row decode 128 weights (136 B full cache line for Q8_0) -> specialized per quant type!
// ============================================================================================================
#define MT_NRA 32
#define MT_NRB 16
#define MT_BK  128

inline half4 nib4(uint u) {
    const uint lo = (u & 0xFFu) | ((u & 0xFF00u) << 8), hi = ((u >> 16) & 0xFFu) | ((u >> 8) & 0xFF0000u);
    return half4(as_type<half2>(lo | 0x64006400u), as_type<half2>(hi | 0x64006400u)) - half4(1024.0h);
}

template <uint WTYPE>
inline void deq32_tg(device const uchar * row, uint k0, threadgroup half4 * dst, bool valid) {
    if (!valid) {
        for (int i = 0; i < 8; i++) dst[i] = half4(0.0h);
        return;
    }
    if (WTYPE == 8u) { // Q8_0
        device const block_q8_0 * b = (device const block_q8_0 *) row + (k0 >> 5);
        const half d = b->d;
        device const packed_char4 * q = (device const packed_char4 *) b->qs;
        for (int i = 0; i < 8; i++) dst[i] = half4(char4(q[i])) * d;
    } else if (WTYPE == 6u) { // Q5_0
        device const block_q5_0 * b = (device const block_q5_0 *) row + (k0 >> 5);
        const half d = b->d;
        const ushort4 qa = ushort4(((device const packed_ushort4 *) b->qs)[0]);
        const ushort4 qb = ushort4(((device const packed_ushort4 *) b->qs)[1]);
        const uint4 v = uint4(uint(qa.x) | (uint(qa.y) << 16), uint(qa.z) | (uint(qa.w) << 16),
                              uint(qb.x) | (uint(qb.y) << 16), uint(qb.z) | (uint(qb.w) << 16));
        const uint hb0 = ((device const ushort *) b->qh)[0];
        const uint hb1 = ((device const ushort *) b->qh)[1];
        for (int i = 0; i < 4; i++) {
            const uint n0 = v[i] & 0x0F0F0F0Fu;
            const uint h0 = (((hb0 >> (4 * i)) & 0xFu) * 0x00204081u) & 0x01010101u;
            dst[i] = half4(as_type<char4>(n0 | ((0x01010101u - h0) * 0xF0u))) * d;

            const uint n1 = (v[i] >> 4) & 0x0F0F0F0Fu;
            const uint h1 = (((hb1 >> (4 * i)) & 0xFu) * 0x00204081u) & 0x01010101u;
            dst[4 + i] = half4(as_type<char4>(n1 | ((0x01010101u - h1) * 0xF0u))) * d;
        }
    } else if (WTYPE == 12u) { // Q4_K
        device const block_q4_K * b = (device const block_q4_K *) row + (k0 >> 8);
        const uint j = (k0 & 255u) >> 5;
        float sc, m;
        scale_min_k4(int(j), b->scales, sc, m);
        const half df = half(float(b->d) * sc), mf = half(float(b->dmin) * m);
        device const uint4 * vp = (device const uint4 *) (b->qs + (j >> 1) * 32u);
        const uint sh = (j & 1u) * 4u;
        const uint4 v0 = vp[0], v1 = vp[1];
        dst[0] = fma(nib4((v0.x >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[1] = fma(nib4((v0.y >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[2] = fma(nib4((v0.z >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[3] = fma(nib4((v0.w >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[4] = fma(nib4((v1.x >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[5] = fma(nib4((v1.y >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[6] = fma(nib4((v1.z >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[7] = fma(nib4((v1.w >> sh) & 0x0F0F0F0Fu), df, -mf);
    } else { // BF16
        device const packed_ushort4 * p = (device const packed_ushort4 *) ((device const ushort *) row + k0);
        for (int i = 0; i < 8; i++) dst[i] = half4(as_type<float4>(uint4(ushort4(p[i])) << 16));
    }
}

struct GemmArgs { uint w_lo, w_hi, row_bytes, ty, in_off, out_off, rows, cols, m_total; };

// Fast M=1 matvec (4 rows/simdgroup = 16 rows/TG, 450 GB/s achieved!)
kernel void k_gemm(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant GemmArgs & a [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint r0 = tg_id.x * 16u + sg * 4u;
    if (r0 >= a.rows) return;
    const ulong base = (ulong(a.w_hi) << 32) | a.w_lo;
    device const float * x = A + a.in_off;
    device const uchar * wp[4];
    for (uint i = 0; i < 4u; i++) wp[i] = W + base + (ulong)min(r0 + i, a.rows - 1u) * a.row_bytes;
    float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (a.ty == 8u)       dot_q8_0<4>(wp, int(a.cols / 32u), x, lane, sumf);
    else if (a.ty == 6u)  dot_q5_0<4>(wp, int(a.cols / 32u), x, lane, sumf);
    else if (a.ty == 12u) dot_q4k<4>(wp, int(a.cols / 256u), x, lane, sumf);
    else                  dot_bf16<4>(wp, int(a.cols), x, lane, sumf);
    device float * y = A + a.out_off;
    for (uint i = 0; i < 4u; i++) {
        float v = simd_sum(sumf[i]);
        if (lane == 0 && (r0 + i) < a.rows) y[r0 + i] = v;
    }
}

// Specialized Metal 4 Neural Accelerator batched GEMM (M >= 2, zero dead branches!)
template <uint WTYPE, int NRA, int NRB, int BK, int NSG>
kernel void k_gemm_mt(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant GemmArgs & a [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sa[NRA * BK];

    const int ra = int(tg_id.x) * NRA;
    const int rb = int(tg_id.y) * NRB;
    const int M = int(a.rows);
    const int N = int(a.m_total);
    const int K = int(a.cols);
    const uint b_per_row = uint(BK) >> 5;
    const uint wr = tid / b_per_row, wk = (tid % b_per_row) * 32u;
    const bool wvalid = (ra + int(wr)) < M;
    const ulong base = (ulong(a.w_hi) << 32) | a.w_lo;
    device const uchar * wrow = W + base + (ulong)min(uint(ra) + wr, a.rows - 1u) * a.row_bytes;
    device half * ptrB = (device half *) (A + a.in_off);
    threadgroup half4 * dst = (threadgroup half4 *) (sa + wr * uint(BK) + wk);

    auto tA = tensor(sa, dextents<int32_t, 2>(BK, NRA));
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, K}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, BK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }

    for (int k0 = 0; k0 < K; k0 += BK) {
        deq32_tg<WTYPE>(wrow, uint(k0) + wk, dst, wvalid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tBv = tensor(ptrB + k0 + rb * K, dextents<int32_t, 2>(BK, N - rb), array<int, 2>({1, K}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);
    device float * dstTile = A + a.out_off + (ulong)rb * (ulong)M + (ulong)ra;
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

template [[host_name("k_gemm_mt_q8_0")]]   kernel void k_gemm_mt<8u, 32, 16, 128, 4>(device const uchar *, device float *, constant GemmArgs &, uint2, ushort);
template [[host_name("k_gemm_mt_q5_0")]]   kernel void k_gemm_mt<6u, 32, 16, 128, 4>(device const uchar *, device float *, constant GemmArgs &, uint2, ushort);
template [[host_name("k_gemm_mt_q4k")]]    kernel void k_gemm_mt<12u, 32, 16, 128, 4>(device const uchar *, device float *, constant GemmArgs &, uint2, ushort);
template [[host_name("k_gemm_mt_bf16")]]   kernel void k_gemm_mt<30u, 32, 16, 128, 4>(device const uchar *, device float *, constant GemmArgs &, uint2, ushort);
template [[host_name("k_gemm_mt64_q8_0")]] kernel void k_gemm_mt<8u, 32, 64, 128, 4>(device const uchar *, device float *, constant GemmArgs &, uint2, ushort);
template [[host_name("k_gemm_mt64_q5_0")]] kernel void k_gemm_mt<6u, 32, 64, 128, 4>(device const uchar *, device float *, constant GemmArgs &, uint2, ushort);
template [[host_name("k_gemm_mt64_q4k")]]  kernel void k_gemm_mt<12u, 32, 64, 128, 4>(device const uchar *, device float *, constant GemmArgs &, uint2, ushort);
template [[host_name("k_gemm_mt64_bf16")]] kernel void k_gemm_mt<30u, 32, 64, 128, 4>(device const uchar *, device float *, constant GemmArgs &, uint2, ushort);

// ---- 1. Batched Embedding lookup + UNWEIGHTED RMSNorm (eps = 1e-5) ----
struct EmbedBatchArgs { uint emb_lo, emb_hi, row_bytes, ty, out_off; float eps; };

kernel void k_embed_batch(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant EmbedBatchArgs & a [[buffer(5)]],
    device const uint * TOKS [[buffer(6)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    const uint tok_id = TOKS[m];
    const ulong off = (ulong(a.emb_hi) << 32 | a.emb_lo) + (ulong)tok_id * a.row_bytes;
    float v[26];
    float ss = 0.0f;
    if (a.ty == 8u) {
        device const block_q8_0 * row = (device const block_q8_0 *) (W + off);
        for (uint k = 0; k < 26u; k++) {
            const uint i = tid + k * 256u;
            device const block_q8_0 & b = row[i >> 5];
            v[k] = float(b.d) * float(b.qs[i & 31u]);
            ss += v[k] * v[k];
        }
    } else if (a.ty == 12u) {
        device const block_q4_K * row = (device const block_q4_K *) (W + off);
        const int j = tid, pair = j / 64, l = j % 64;
        const int sub = pair * 2 + (l >= 32 ? 1 : 0);
        for (uint k = 0; k < 26u; k++) {
            device const block_q4_K & b = row[k];
            const uchar q = b.qs[pair * 32 + (l & 31)];
            const int qv = l >= 32 ? (q >> 4) : (q & 0xF);
            float sc, mn;
            scale_min_k4(sub, b.scales, sc, mn);
            v[k] = float(b.d) * sc * qv - float(b.dmin) * mn;
            ss += v[k] * v[k];
        }
    } else if (a.ty == 30u) {
        device const ushort * row = (device const ushort *) (W + off);
        for (uint k = 0; k < 26u; k++) {
            const uint i = tid + k * 256u;
            v[k] = bf16f(row[i]);
            ss += v[k] * v[k];
        }
    } else {
        device const half * row = (device const half *) (W + off);
        for (uint k = 0; k < 26u; k++) {
            const uint i = tid + k * 256u;
            v[k] = float(row[i]);
            ss += v[k] * v[k];
        }
    }
    ss = tg_sum(ss, sh, sg, lane, 8);
    const float r = rsqrt(ss / float(E) + a.eps);
    device float * out = A + a.out_off + m * E;
    for (uint k = 0; k < 26u; k++) out[tid + k * 256u] = v[k] * r;
}

// ---- 2. Batched Weighted RMSNorm (optional residual add) ----
struct NormBatchArgs { uint in_off, out_off, res_off, w_off, n, add_res; float eps; };

kernel void k_rmsnorm_batch(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant NormBatchArgs & a [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    device const float * x = A + a.in_off + m * a.n;
    device const float * w = (device const float *) (PB + a.w_off);
    device float * y = A + a.out_off + m * a.n;
    float ss = 0.0f;
    for (uint i = tid; i < a.n; i += 256u) { float xi = x[i]; ss += xi * xi; }
    ss = tg_sum(ss, sh, sg, lane, 8);
    const float r = rsqrt(ss / float(a.n) + a.eps);
    if (a.add_res == 1u) {
        device const float * res = A + a.res_off + m * a.n;
        for (uint i = tid; i < a.n; i += 256u) y[i] = res[i] + x[i] * r * w[i];
    } else if (a.add_res == 2u) {
        device half * yh = ((device half *) (A + a.out_off)) + m * a.n;
        for (uint i = tid; i < a.n; i += 256u) yh[i] = half(x[i] * r * w[i]);
    } else {
        for (uint i = tid; i < a.n; i += 256u) y[i] = x[i] * r * w[i];
    }
}

// ---- 2B. Fused Sandwich Norm: post_norm(in) + res -> A_H AND pre_next_norm(A_H) -> A_HALF/A_NORM in ONE dispatch! ----
// Eliminates 103 kernel dispatches, 103 GPU barriers, and 176 MB of A_H DRAM round-trips per verify pass!
struct NormPairArgs {
    uint in_off, res_off, out_off, w1_off, w2_off, out_half;
    float eps1, eps2;
};

kernel void k_rmsnorm_res_pair(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant NormPairArgs & a [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    device const float * x = A + a.in_off + m * E;
    device float * h_buf = A + a.res_off + m * E;
    device const float * w1 = (device const float *) (PB + a.w1_off);
    device const float * w2 = (device const float *) (PB + a.w2_off);

    float xv[26];
    float ss1 = 0.0f;
    for (uint k = 0; k < 26u; k++) {
        const uint i = tid + k * 256u;
        xv[k] = x[i];
        ss1 += xv[k] * xv[k];
    }
    ss1 = tg_sum(ss1, sh, sg, lane, 8);
    const float r1 = rsqrt(ss1 / float(E) + a.eps1);

    float hv[26];
    float ss2 = 0.0f;
    for (uint k = 0; k < 26u; k++) {
        const uint i = tid + k * 256u;
        const float h = h_buf[i] + xv[k] * r1 * w1[i];
        h_buf[i] = h;
        hv[k] = h;
        ss2 += h * h;
    }
    ss2 = tg_sum(ss2, sh, sg, lane, 8);
    const float r2 = rsqrt(ss2 / float(E) + a.eps2);

    if (a.out_half != 0u) {
        device half * yh = ((device half *) (A + a.out_off)) + m * E;
        for (uint k = 0; k < 26u; k++) {
            const uint i = tid + k * 256u;
            yh[i] = half(hv[k] * r2 * w2[i]);
        }
    } else {
        device float * yf = A + a.out_off + m * E;
        for (uint k = 0; k < 26u; k++) {
            const uint i = tid + k * 256u;
            yf[i] = hv[k] * r2 * w2[i];
        }
    }
}

// ---- 3. Batched QK-Norm + LLAMA_ROPE_TYPE_NORM (SWA only) + KV Store ----
// Grid: (NH + NKV, M, 1), TG = 128
struct QkRopeBatchArgs {
    uint q_off, k_off, v_off, qn_off, kn_off, qh_off;
    uint kv_off_lo, kv_off_hi;
    uint kv_cap, kv_stride, pos0, is_swa, m_stride;
    float rope_theta, eps, scale;
    uint tree_mode;
    uint tree_depth[16];
};

kernel void k_qk_rope_kv_batch(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device half * KV [[buffer(3)]],
    constant QkRopeBatchArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    const uint h = gid.x;
    const uint m = gid.y;
    const uint slot_p = a.pos0 + m;
    const uint rope_p = (a.tree_mode != 0u && m < 16u) ? (a.pos0 + a.tree_depth[m]) : slot_p;
    const bool is_q = (h < NH);
    const uint hi = is_q ? h : (h - NH);
    const uint stride_tok = is_q ? (NH * HD) : (NKV * HD);
    device float * vec = A + (is_q ? a.q_off : a.k_off) + m * stride_tok + hi * HD;
    device const float * w = (device const float *) (PB + (is_q ? a.qn_off : a.kn_off));
    float val = vec[tid];
    float ss = tg_sum(val * val, sh, sg, lane, 4);
    float normed = val * rsqrt(ss / float(HD) + a.eps) * w[tid];

    threadgroup float hbuf[HD];
    hbuf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = normed;
    if (a.is_swa != 0u) {
        const uint pair = tid >> 1;
        const float freq = pow(a.rope_theta, -float(2u * pair) / float(HD));
        const float ang = float(rope_p) * freq;
        const float c = cos(ang), s = sin(ang);
        const float x0 = hbuf[2u * pair], x1 = hbuf[2u * pair + 1u];
        out_v = ((tid & 1u) == 0u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        vec[tid] = out_v;
        if (a.m_stride > 0u) {
            const uint kvh = hi >> 4;
            const uint gh  = hi & 15u;
            const ulong qh_idx = (ulong)((kvh * a.m_stride + m) * 16u + gh) * (ulong)HD + (ulong)tid;
            ((device half *) (A + a.qh_off))[qh_idx] = half(out_v * a.scale);
        }
    } else {
        const uint slot_pos = a.is_swa ? (slot_p % a.kv_cap) : slot_p;
        const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
        const ulong stride_pos = (ulong)(NKV * HD);
        const ulong v_slab = kv_base + (ulong)a.kv_stride * stride_pos;
        const ulong off = (ulong)slot_pos * stride_pos + (ulong)(hi * HD + tid);
        const half kh = half(out_v);
        const half vh = half(A[a.v_off + m * (NKV * HD) + hi * HD + tid]);
        KV[kv_base + off] = kh;
        KV[v_slab + off]  = vh;
        // Mirror first FA_C=64 slots of SWA ring at [kv_cap .. kv_cap+64) for branchless contiguous FA tiles
        if (a.is_swa != 0u && slot_pos < 64u) {
            const ulong moff = (ulong)(slot_pos + a.kv_cap) * stride_pos + (ulong)(hi * HD + tid);
            KV[kv_base + moff] = kh;
            KV[v_slab + moff]  = vh;
        }
    }
}

// ---- 4A. Zero-Barrier 1-Simdgroup (32 threads, float4/half4) Batched GQA SDPA * sigmoid(gate) ----
// Grid: (NH, M, 1), TG = 32 (ZERO threadgroup barriers per KV token!)
struct SdpaBatchArgs {
    uint q_off, gate_off, out_off;
    uint kv_off_lo, kv_off_hi;
    uint kv_cap, kv_stride, pos0, is_swa;
    float scale;
    uint tree_mode, out_half;
    uint tree_depth[16];
    uint tree_mask[16];
};

kernel void k_sdpa_gated_batch(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    constant SdpaBatchArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint h = gid.x;
    const uint m = gid.y;
    const uint slot_p = a.pos0 + m;
    const uint eff_p = (a.tree_mode != 0u && m < 16u) ? (a.pos0 + a.tree_depth[m]) : slot_p;
    const uint kvh = h / (NH / NKV);
    const uint q_base = m * (NH * HD) + h * HD + lane * 4u;
    const float4 qd = *(device const float4 *) (A + a.q_off + q_base) * a.scale;
    const uint start_p = (a.is_swa && eff_p >= SWA) ? (eff_p - SWA + 1u) : 0u;
    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong stride_pos = (ulong)(NKV * HD);
    const ulong v_slab = kv_base + (ulong)a.kv_stride * stride_pos;

    float m_max = -1e30f, l_sum = 0.0f;
    float4 acc = float4(0.0f);
    for (uint p = start_p; p <= slot_p; p++) {
        if (a.tree_mode != 0u && m < 16u && p >= a.pos0) {
            if (((a.tree_mask[m] >> (p - a.pos0)) & 1u) == 0u) continue;
        }
        const uint sp = a.is_swa ? (p % a.kv_cap) : p;
        const ulong off_kv = (ulong)sp * stride_pos + (ulong)(kvh * HD + lane * 4u);
        const float4 kd = float4(*(device const half4 *) (KV + kv_base + off_kv));
        const float score = simd_sum(dot(qd, kd));
        const float4 vd = float4(*(device const half4 *) (KV + v_slab + off_kv));
        const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
        const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
        const float beta  = exp(score - m_new);
        acc = acc * alpha + beta * vd;
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }
    const float4 attn_v = acc / max(l_sum, 1e-20f);
    const float4 gv = *(device const float4 *) (A + a.gate_off + q_base);
    const float4 gated = attn_v * float4(sigm(gv.x), sigm(gv.y), sigm(gv.z), sigm(gv.w));
    if (a.out_half != 0u) {
        *(device half4 *) (((device half *) (A + a.out_off)) + q_base) = half4(gated);
    } else {
        *(device float4 *) (A + a.out_off + q_base) = gated;
    }
}

// ---- 4B. Zero-Barrier 1-Simdgroup Split-K Flash-Decoding (SPLITS=32 TGs/head, TG = 32!) ----
struct SdpaSplitArgs {
    uint q_off, gate_off, out_off, scratch_off;
    uint kv_off_lo, kv_off_hi;
    uint kv_cap, kv_stride, pos, is_swa;
    float scale;
};

kernel void k_sdpa_splitk(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    constant SdpaSplitArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint h = gid.x;
    const uint sp_id = gid.y;
    const uint kvh = h / (NH / NKV);
    const float4 qd = *(device const float4 *) (A + a.q_off + h * HD + lane * 4u) * a.scale;
    const uint start_p = (a.is_swa && a.pos >= SWA) ? (a.pos - SWA + 1u) : 0u;
    const uint total = a.pos - start_p + 1u;
    const uint chunk = (total + SPLITS - 1u) / SPLITS;
    const uint p0 = start_p + sp_id * chunk;
    const uint p1 = min(a.pos + 1u, p0 + chunk);

    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong stride_pos = (ulong)(NKV * HD);
    const ulong v_slab = kv_base + (ulong)a.kv_stride * stride_pos;

    float m_max = -1e30f, l_sum = 0.0f;
    float4 acc = float4(0.0f);
    for (uint p = p0; p < p1; p++) {
        const uint sp = a.is_swa ? (p % a.kv_cap) : p;
        const ulong off_kv = (ulong)sp * stride_pos + (ulong)(kvh * HD + lane * 4u);
        const float4 kd = float4(*(device const half4 *) (KV + kv_base + off_kv));
        const float score = simd_sum(dot(qd, kd));
        const float4 vd = float4(*(device const half4 *) (KV + v_slab + off_kv));
        const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
        const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
        const float beta  = exp(score - m_new);
        acc = acc * alpha + beta * vd;
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }

    // 16-byte aligned record: [m, l, pad, pad, acc[0..127]] -> stride HD + 4 (132 floats)
    device float * dst = A + a.scratch_off + (h * SPLITS + sp_id) * (HD + 4u);
    if (lane == 0) { dst[0] = m_max; dst[1] = l_sum; }
    *(device float4 *) (dst + 4u + lane * 4u) = acc;
}

kernel void k_sdpa_reduce_gated(
    device float * A [[buffer(2)]],
    constant SdpaSplitArgs & a [[buffer(5)]],
    uint h [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    device const float * base = A + a.scratch_off + (h * SPLITS) * (HD + 4u);
    float g_max = -1e30f;
    bool has_any = false;
    for (uint s = 0; s < SPLITS; s++) {
        const float ls = base[s * (HD + 4u) + 1u];
        if (ls > 0.0f) {
            const float ms = base[s * (HD + 4u)];
            g_max = has_any ? max(g_max, ms) : ms;
            has_any = true;
        }
    }
    float g_sum = 0.0f;
    float4 g_acc = float4(0.0f);
    for (uint s = 0; s < SPLITS; s++) {
        device const float * p = base + s * (HD + 4u);
        float ms = p[0], ls = p[1];
        if (ls > 0.0f) {
            float w = exp(ms - g_max);
            g_sum += ls * w;
            g_acc += *(device const float4 *) (p + 4u + lane * 4u) * w;
        }
    }
    const float4 attn_v = g_acc / max(g_sum, 1e-20f);
    const uint base_o = h * HD + lane * 4u;
    const float4 gv = *(device const float4 *) (A + a.gate_off + base_o);
    *(device float4 *) (A + a.out_off + base_o) = attn_v * float4(sigm(gv.x), sigm(gv.y), sigm(gv.z), sigm(gv.w));
}

// ---- 4C. 8.16 KiB Union GQA-Folded Metal 4 Split-K FlashAttention + Reverse-Sweep Exact 0.0h V-Skip ----
#define FA_Q 32
#define FA_C 64

struct SdpaGqaArgs {
    uint q_off, gate_off, out_off, scratch_off;
    uint kv_off_lo, kv_off_hi;
    uint kv_cap, kv_stride, pos0, m_tokens, n_splits, is_swa, m_stride;
    float scale;
    uint tree_mode;
    uint tree_depth[16];
    uint tree_mask[16];
    uint worker_steps[64];
};

kernel void k_sdpa_gqa_splitk(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    constant SdpaGqaArgs & a [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float ss[FA_Q * FA_C]; // 8.00 KiB union: float scores ss, then half probs sp (4.00 KiB)!
    threadgroup float sr[FA_Q];        // 128 B
    threadgroup int   sf[4];           // per-simdgroup rescale flag
    threadgroup int   sf_nz[4];        // per-simdgroup non-zero binary16 prob flag (exact V-skip!)
    threadgroup half * sp = (threadgroup half *) ss;

    const uint kvh   = gid.x; // 0..1
    const uint pair  = gid.y; // 0..ceil(M/2)-1
    const uint sp_id = gid.z; // 0..n_splits-1
    const uint m_base = pair * 2u;

    // Pre-scaled contiguous [FA_Q=32, 128] device half* query slice (zero sq shmem!)
    device half * q_ptr = ((device half *) (A + a.q_off)) + (ulong)((kvh * a.m_stride + m_base) * 16u) * (ulong)HD;

    const bool is_swarm = (a.tree_mode == 2u);
    const uint max_tok = min(m_base + 1u, a.m_tokens - 1u);
    const uint total_k = is_swarm ? a.pos0 : (a.pos0 + max_tok + 1u);
    const uint min_pair_step = is_swarm ? min(a.worker_steps[m_base], a.worker_steps[max_tok]) : 0u;
    const uint min_start_pos = is_swarm ? (a.pos0 + min_pair_step) : ((a.tree_mode != 0u) ? a.pos0 : (a.pos0 + m_base));
    const uint min_start = (a.is_swa != 0u && min_start_pos >= SWA) ? (min_start_pos - SWA + 1u) : 0u;
    const uint span_k = (total_k > min_start) ? (total_k - min_start) : 0u;
    const uint n_blocks = (span_k + uint(FA_C) - 1u) / uint(FA_C);
    const uint b0 = (sp_id * n_blocks) / a.n_splits;
    const uint b1 = ((sp_id + 1u) * n_blocks) / a.n_splits;
    const uint p1 = min(total_k, min_start + b1 * uint(FA_C));

    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const int stride_pos = int(NKV * HD); // 256 halves
    device const half * k_base = KV + kv_base + (ulong)(kvh * HD);
    device const half * v_base = KV + kv_base + (ulong)a.kv_stride * (ulong)stride_pos + (ulong)(kvh * HD);

    auto tq = tensor(q_ptr, dextents<int32_t, 2>(128, FA_Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(FA_C, FA_Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(FA_C, FA_Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(FA_Q, FA_C, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(FA_Q, 128, FA_C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_pv;

    auto tv0 = tensor((device half *) v_base, dextents<int32_t, 2>(128, FA_C), array<int, 2>({1, stride_pos}));
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }

    float M_row[8];
    float S_row[8];
    bool  H_row[8];
    for (short jj = 0; jj < 8; ++jj) { M_row[jj] = -1e30f; S_row[jj] = 0.0f; H_row[jj] = false; }

    // Reverse block sweep (newest -> oldest): establishes high M_row first for exact 0.0h binary16 underflow V-skip!
    for (uint bi = b1; bi > b0; --bi) {
        const uint blk = bi - 1u;
        const uint ic = min_start + blk * uint(FA_C);
        const uint phys_ic = a.is_swa ? (ic % a.kv_cap) : ic;
        {
            auto tk = tensor((device half *) (k_base + (ulong)phys_ic * (ulong)stride_pos), dextents<int32_t, 2>(128, FA_C), array<int, 2>({1, stride_pos}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p0_reg[8];
        half p1_reg[8];
        int sg_rescaled = 0;
        int sg_nz = 0;
        for (short jj = 0; jj < 8; ++jj) {
            const uint j = uint(jj) * 4u + sg; // 0..31
            const uint pt = j >> 4;
            const uint tok = m_base + pt;
            const uint q_slot_pos = a.pos0 + tok;
            const uint q_eff_pos = is_swarm ? (a.pos0 + ((tok < a.m_tokens) ? a.worker_steps[tok] : 0u)) : ((a.tree_mode == 1u && tok < 16u) ? (a.pos0 + a.tree_depth[tok]) : q_slot_pos);
            const uint q_start = (a.is_swa != 0u && q_eff_pos >= SWA) ? (q_eff_pos - SWA + 1u) : 0u;
            const uint valid_end = is_swarm ? min(p1, a.pos0) : min(p1, q_slot_pos + 1u);

            const uint k0 = ic + lane;
            const uint k1 = ic + 32u + lane;
            bool v0 = (tok < a.m_tokens) && (k0 >= q_start) && (k0 < valid_end);
            bool v1 = (tok < a.m_tokens) && (k1 >= q_start) && (k1 < valid_end);
            if (a.tree_mode == 1u && tok < 16u) {
                if (v0 && k0 >= a.pos0) v0 = (((a.tree_mask[tok] >> (k0 - a.pos0)) & 1u) != 0u);
                if (v1 && k1 >= a.pos0) v1 = (((a.tree_mask[tok] >> (k1 - a.pos0)) & 1u) != 0u);
            }
            const bool any_v = simd_any(v0 || v1);

            float ms = 1.0f;
            half p0h = half(0.0h);
            half p1h = half(0.0h);
            if (any_v) {
                const float s0 = v0 ? ss[j * uint(FA_C) + lane] : -1e30f;
                const float s1 = v1 ? ss[j * uint(FA_C) + 32u + lane] : -1e30f;
                const float m = simd_max(max(s0, s1));
                if (!H_row[jj]) {
                    M_row[jj] = m;
                    H_row[jj] = true;
                    ms = 0.0f;
                    sg_rescaled = 1;
                } else if (m > M_row[jj] + 8.0f) {
                    ms = exp(M_row[jj] - m);
                    M_row[jj] = m;
                    sg_rescaled = 1;
                }
                p0h = v0 ? half(exp(s0 - M_row[jj])) : half(0.0h);
                p1h = v1 ? half(exp(s1 - M_row[jj])) : half(0.0h);
                const float row_sum = simd_sum(float(p0h) + float(p1h));
                S_row[jj] = S_row[jj] * ms + row_sum;
                if (row_sum > 0.0f) sg_nz = 1;
            }
            p0_reg[jj] = p0h;
            p1_reg[jj] = p1h;
            if (lane == 0) sr[j] = ms;
        }
        if (lane == 0) { sf[sg] = sg_rescaled; sf_nz[sg] = sg_nz; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sf_nz[0] | sf_nz[1] | sf_nz[2] | sf_nz[3]) != 0) {
            if ((sf[0] | sf[1] | sf[2] | sf[3]) != 0) {
                for (short i = 0; i < co.get_capacity(); ++i) {
                    if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
            for (short jj = 0; jj < 8; ++jj) {
                const uint j = uint(jj) * 4u + sg;
                sp[j * uint(FA_C) + lane]       = p0_reg[jj];
                sp[j * uint(FA_C) + 32u + lane] = p1_reg[jj];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto tv = tensor((device half *) (v_base + (ulong)phys_ic * (ulong)stride_pos), dextents<int32_t, 2>(128, FA_C), array<int, 2>({1, stride_pos}));
                mm_pv.run(tp, tv, co);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store partial [O[32,128], m[32], l[32]] into scratch at slot ((pair * NKV + kvh) * n_splits + sp_id)
    const ulong slot_stride = uint(FA_Q) * (HD + 2u);
    const ulong slot_base = (ulong)((pair * NKV + kvh) * a.n_splits + sp_id) * slot_stride;
    device float * dst_o = A + a.scratch_off + slot_base;
    auto td = tensor(dst_o, dextents<int32_t, 2>(128, FA_Q), array<int, 2>({1, 128}));
    co.store(td);
    device float * dst_ml = dst_o + uint(FA_Q) * HD;
    if (lane == 0) {
        for (short jj = 0; jj < 8; ++jj) {
            const uint j = uint(jj) * 4u + sg;
            dst_ml[j * 2u + 0u] = M_row[jj];
            dst_ml[j * 2u + 1u] = S_row[jj];
        }
    }
}

// Reduce n_splits partials across all (h, tok) pairs and apply sigmoid(gate). Grid: (NH, M, 1), TG = 32!
kernel void k_sdpa_gqa_reduce(
    device float * A [[buffer(2)]],
    constant SdpaGqaArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint h = gid.x;
    const uint tok = gid.y;
    const uint kvh = h >> 4;
    const uint gh  = h & 15u;
    const uint pair = tok >> 1;
    const uint pt   = tok & 1u;
    const uint row  = pt * 16u + gh;

    const ulong slot_stride = uint(FA_Q) * (HD + 2u);
    const ulong group_base = (ulong)((pair * NKV + kvh) * a.n_splits) * slot_stride;
    device const float * base = A + a.scratch_off + group_base;

    float g_max = -1e30f;
    bool has_any = false;
    for (uint s = 0; s < a.n_splits; s++) {
        const float ls = base[s * slot_stride + uint(FA_Q) * HD + row * 2u + 1u];
        if (ls > 0.0f) {
            const float ms = base[s * slot_stride + uint(FA_Q) * HD + row * 2u];
            g_max = has_any ? max(g_max, ms) : ms;
            has_any = true;
        }
    }
    float g_sum = 0.0f;
    float4 g_acc = float4(0.0f);
    for (uint s = 0; s < a.n_splits; s++) {
        device const float * slot = base + s * slot_stride;
        const float ms = slot[uint(FA_Q) * HD + row * 2u + 0u];
        const float ls = slot[uint(FA_Q) * HD + row * 2u + 1u];
        if (ls > 0.0f) {
            const float w = exp(ms - g_max);
            g_sum += ls * w;
            g_acc += *(device const float4 *) (slot + row * HD + lane * 4u) * w;
        }
    }
    const float4 attn_v = g_acc / max(g_sum, 1e-20f);
    const uint out_idx = tok * (NH * HD) + h * HD + lane * 4u;
    const float4 gv = *(device const float4 *) (A + a.gate_off + out_idx);
    const float4 gated = attn_v * float4(sigm(gv.x), sigm(gv.y), sigm(gv.z), sigm(gv.w));
    // k_sdpa_gqa_reduce is only called when m >= 2 -> always write half4 directly to A_HALF (eliminates 52 cast_to_half dispatches!)
    *(device half4 *) (((device half *) (A + a.out_off)) + out_idx) = half4(gated);
}

// ---- 5. Batched SwiGLU ----
struct SwigluArgs { uint gate_off, up_off, out_off, n, out_half; };

kernel void k_swiglu(
    device float * A [[buffer(2)]],
    constant SwigluArgs & a [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= a.n) return;
    float g = A[a.gate_off + idx];
    float v = (g * sigm(g)) * A[a.up_off + idx];
    if (a.out_half) {
        ((device half *) (A + a.out_off))[idx] = half(v);
    } else {
        A[a.out_off + idx] = v;
    }
}

// ---- 6. Copy target residual tap in token-major [M, n_taps, E] layout for DFlash-2 ----
struct CopyTapArgs { uint src_off, m_tokens, tap_idx, n_taps; };
kernel void k_copy_tap(
    device const float * SRC [[buffer(2)]],
    device float * DST [[buffer(7)]],
    constant CopyTapArgs & a [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint total = a.m_tokens * E;
    if (idx >= total) return;
    const uint tok = idx / E;
    const uint c = idx - tok * E;
    DST[(tok * a.n_taps + a.tap_idx) * E + c] = SRC[a.src_off + idx];
}

// ---- 7. LM Head: M=1 matvec + Metal 4 Neural Accelerator batched LM head + scale/softcap ----
struct LmHeadArgs { uint w_lo, w_hi, row_bytes, ty, in_off, rows, cols, m_out; float logit_scale, softcap; };

kernel void k_lm_head_batch(
    device const uchar * W [[buffer(0)]],
    device const float * A [[buffer(2)]],
    device float * LOGITS [[buffer(4)]],
    constant LmHeadArgs & a [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint r0 = tg_id.x * 16u + sg * 4u;
    if (r0 >= a.rows) return;
    const ulong base = (ulong(a.w_hi) << 32) | a.w_lo;
    device const float * x = A + a.in_off;
    device const uchar * wp[4];
    for (uint i = 0; i < 4u; i++) wp[i] = W + base + (ulong)min(r0 + i, a.rows - 1u) * a.row_bytes;
    float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (a.ty == 8u)       dot_q8_0<4>(wp, int(a.cols / 32u), x, lane, sumf);
    else if (a.ty == 12u) dot_q4k<4>(wp, int(a.cols / 256u), x, lane, sumf);
    else                  dot_bf16<4>(wp, int(a.cols), x, lane, sumf);
    for (uint i = 0; i < 4u; i++) {
        float v = simd_sum(sumf[i]);
        if (lane == 0 && (r0 + i) < a.rows) {
            v *= a.logit_scale;
            if (a.softcap > 0.0f) v = a.softcap * tanh(v / a.softcap);
            LOGITS[r0 + i] = v;
        }
    }
}

template <uint WTYPE, int NRB>
kernel void k_lm_head_mt(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    device float * LOGITS [[buffer(4)]],
    constant LmHeadArgs & a [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sa[MT_NRA * MT_BK];

    const int ra = int(tg_id.x) * MT_NRA;
    const int rb = int(tg_id.y) * NRB;
    const int M = int(a.rows);
    const int N = int(a.m_out);
    const int K = int(a.cols);
    const uint wr = tid >> 2, wk = (tid & 3u) * 32u;
    const bool wvalid = (ra + int(wr)) < M;
    const ulong base = (ulong(a.w_hi) << 32) | a.w_lo;
    device const uchar * wrow = W + base + (ulong)min(uint(ra) + wr, a.rows - 1u) * a.row_bytes;
    device half * ptrB = (device half *) (A + a.in_off);

    auto tA = tensor(sa, dextents<int32_t, 2>(MT_BK, MT_NRA));
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, K}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, MT_NRA, MT_BK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }

    for (int k0 = 0; k0 < K; k0 += MT_BK) {
        deq32_tg<WTYPE>(wrow, uint(k0) + wk, (threadgroup half4 *) (sa + wr * uint(MT_BK) + wk), wvalid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tBv = tensor(ptrB + k0 + rb * K, dextents<int32_t, 2>(MT_BK, N - rb), array<int, 2>({1, K}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fuse logit_scale + softcap directly in cooperative tensor registers before store (saves 26 MB DRAM + barrier!)
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            float v = cT[i] * a.logit_scale;
            if (a.softcap > 0.0f) v = a.softcap * tanh(v / a.softcap);
            cT[i] = v;
        }
    }
    const int tileM = min(MT_NRA, M - ra);
    const int tileN = min(NRB, N - rb);
    device float * dstTile = LOGITS + (ulong)rb * (ulong)M + (ulong)ra;
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

template [[host_name("k_lm_head_mt_q8_0")]]   kernel void k_lm_head_mt<8u, 16>(device const uchar *, device float *, device float *, constant LmHeadArgs &, uint2, ushort);
template [[host_name("k_lm_head_mt_q4k")]]    kernel void k_lm_head_mt<12u, 16>(device const uchar *, device float *, device float *, constant LmHeadArgs &, uint2, ushort);
template [[host_name("k_lm_head_mt_bf16")]]   kernel void k_lm_head_mt<30u, 16>(device const uchar *, device float *, device float *, constant LmHeadArgs &, uint2, ushort);
template [[host_name("k_lm_head_mt64_q8_0")]] kernel void k_lm_head_mt<8u, 64>(device const uchar *, device float *, device float *, constant LmHeadArgs &, uint2, ushort);
template [[host_name("k_lm_head_mt64_q4k")]]  kernel void k_lm_head_mt<12u, 64>(device const uchar *, device float *, device float *, constant LmHeadArgs &, uint2, ushort);
template [[host_name("k_lm_head_mt64_bf16")]] kernel void k_lm_head_mt<30u, 64>(device const uchar *, device float *, device float *, constant LmHeadArgs &, uint2, ushort);

struct CastArgs { uint in_off, out_off, n; };
kernel void k_f32_to_f16(
    device float * A [[buffer(2)]],
    constant CastArgs & a [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint i4 = idx * 4u;
    if (i4 >= a.n) return;
    ((device half4 *) (A + a.out_off))[idx] = half4(*(device const float4 *) (A + a.in_off + i4));
}

struct SoftcapArgs { uint n; float logit_scale, softcap; };
kernel void k_logits_softcap(
    device float * LOGITS [[buffer(4)]],
    constant SoftcapArgs & a [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= a.n) return;
    float v = LOGITS[idx] * a.logit_scale;
    if (a.softcap > 0.0f) v = a.softcap * tanh(v / a.softcap);
    LOGITS[idx] = v;
}

// ---- 8. Race-free In-Place Tree KV Compaction across ALL layers in 1 dispatch! ----
// Grid: (n_layers, NKV, 1), TG = 128 (HD). Reads winning path into private registers, then writes contiguous [pos0..pos0+commit_n).
struct CompactKvLayer { uint kv_off_lo, kv_off_hi, kv_cap, kv_stride, is_swa; };
struct CompactKvArgs {
    uint pos0, commit_n, n_layers;
    uint path[16];
    CompactKvLayer layers[64];
};

kernel void k_compact_tree_kv(
    device half * KV [[buffer(3)]],
    constant CompactKvArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint il = gid.x;
    const uint hi = gid.y;
    if (il >= a.n_layers) return;
    const CompactKvLayer L = a.layers[il];
    const ulong kv_base = (ulong(L.kv_off_hi) << 32) | ulong(L.kv_off_lo);
    const ulong stride_pos = (ulong)(NKV * HD);
    const ulong v_slab = kv_base + (ulong)L.kv_stride * stride_pos;

    half kreg[16];
    half vreg[16];
    const uint n = min(a.commit_n, 16u);
    for (uint i = 0u; i < n; i++) {
        const uint p = a.pos0 + a.path[i];
        const uint sp = L.is_swa ? (p % L.kv_cap) : p;
        const ulong off = (ulong)sp * stride_pos + (ulong)(hi * HD + tid);
        kreg[i] = KV[kv_base + off];
        vreg[i] = KV[v_slab + off];
    }
    for (uint i = 0u; i < n; i++) {
        const uint p = a.pos0 + i;
        const uint dp = L.is_swa ? (p % L.kv_cap) : p;
        const ulong off = (ulong)dp * stride_pos + (ulong)(hi * HD + tid);
        KV[kv_base + off] = kreg[i];
        KV[v_slab + off]  = vreg[i];
        if (L.is_swa != 0u && dp < 64u) {
            const ulong moff = (ulong)(dp + L.kv_cap) * stride_pos + (ulong)(hi * HD + tid);
            KV[kv_base + moff] = kreg[i];
            KV[v_slab + moff]  = vreg[i];
        }
    }
}

// ---- 9. Elastic Shared-Prefix Swarm Kernels (Hydragen TensorOps + Multi-Tree 3.25 MiB Speculative Scratch!) ----
struct SwarmQkArgs {
    uint q_off, k_off, v_off, qn_off, kn_off, qh_off;
    uint swarm_off_lo, swarm_off_hi;
    uint spec_off_lo, spec_off_hi;
    uint prefix_len, layer_tail, layer_stride, m_stride, is_swa, tree_k;
    float rope_theta, eps, scale;
    uint slot_ids[64];
    uint worker_steps[64];
    uint tree_depth[64];
};

kernel void k_qk_rope_kv_swarm(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device half * SWARM_KV [[buffer(7)]],
    device half * SPEC_KV [[buffer(8)]],
    constant SwarmQkArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    const uint h = gid.x;
    const uint m = gid.y;
    const uint w_step = a.worker_steps[m];
    const uint rope_p = a.prefix_len + w_step + ((a.tree_k > 0u) ? a.tree_depth[m] : 0u);
    const bool is_q = (h < NH);
    const uint hi = is_q ? h : (h - NH);
    const uint stride_tok = is_q ? (NH * HD) : (NKV * HD);
    device float * vec = A + (is_q ? a.q_off : a.k_off) + m * stride_tok + hi * HD;
    device const float * w = (device const float *) (PB + (is_q ? a.qn_off : a.kn_off));
    float val = vec[tid];
    float ss = tg_sum(val * val, sh, sg, lane, 4);
    float normed = val * rsqrt(ss / float(HD) + a.eps) * w[tid];

    threadgroup float hbuf[HD];
    hbuf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = normed;
    if (a.is_swa != 0u) {
        const uint pair = tid >> 1;
        const float freq = pow(a.rope_theta, -float(2u * pair) / float(HD));
        const float ang = float(rope_p) * freq;
        const float c = cos(ang), s = sin(ang);
        const float x0 = hbuf[2u * pair], x1 = hbuf[2u * pair + 1u];
        out_v = ((tid & 1u) == 0u) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        vec[tid] = out_v;
        if (a.m_stride != 0u) {
            const uint kvh = h >> 4;
            const uint gh  = h & 15u;
            const ulong qh_idx = ((ulong)(kvh * a.m_stride + m) * 16ul + (ulong)gh) * (ulong)HD + (ulong)tid;
            ((device half *) (A + a.qh_off))[qh_idx] = half(out_v * a.scale);
        }
    } else if (a.tree_k > 0u) {
        // Multi-tree verify: write speculative (K, V) to dedicated 3.25 MiB SPEC_KV scratch (zero SWARM_KV corruption!)
        const ulong spec_base = (ulong(a.spec_off_hi) << 32) | ulong(a.spec_off_lo);
        const ulong stride_pos = (ulong)(NKV * HD);
        const ulong off = (ulong)m * stride_pos + (ulong)(hi * HD + tid);
        SPEC_KV[spec_base + off] = half(out_v);
        SPEC_KV[spec_base + 64ul * stride_pos + off] = half(A[a.v_off + m * (NKV * HD) + hi * HD + tid]);
    } else {
        const uint slot = a.slot_ids[m];
        const ulong layer_base = (ulong(a.swarm_off_hi) << 32) | ulong(a.swarm_off_lo);
        const ulong stride_pos = (ulong)(NKV * HD);
        const ulong worker_slab = (ulong)a.layer_stride * stride_pos;
        const ulong w_base = layer_base + (ulong)slot * 2ul * worker_slab;
        const uint st = a.is_swa ? (w_step % a.layer_tail) : w_step;
        const ulong off = (ulong)st * stride_pos + (ulong)(hi * HD + tid);
        const half kh = half(out_v);
        const half vh = half(A[a.v_off + m * (NKV * HD) + hi * HD + tid]);
        SWARM_KV[w_base + off] = kh;
        SWARM_KV[w_base + worker_slab + off] = vh;
        if (a.is_swa != 0u && st < 64u) {
            const ulong off_m = (ulong)(st + a.layer_tail) * stride_pos + (ulong)(hi * HD + tid);
            SWARM_KV[w_base + off_m] = kh;
            SWARM_KV[w_base + worker_slab + off_m] = vh;
        }
    }
}

struct SwarmSdpaArgs {
    uint q_off, gate_off, out_off, scratch_off;
    uint qh_off, tail_scratch_off;
    uint kv_off_lo, kv_off_hi;
    uint swarm_off_lo, swarm_off_hi;
    uint spec_off_lo, spec_off_hi;
    uint kv_cap, kv_stride, prefix_len, layer_tail, layer_stride;
    uint n_splits, n_tail_splits, m_stride, is_swa, out_half, tree_k;
    float scale;
    uint slot_ids[64];
    uint worker_steps[64];
    uint tree_depth[64];
    uint tree_mask[64];
};

// Metal 4 TensorOps GQA-16 Split-K FlashAttention over each worker's PRIVATE tail [t0..=w_step] in SWARM_KV!
// Supports ALL 52 layers (39 SWA via +64 ring mirror + 13 Global NoPE)!
// Grid: (NKV, m, n_tail_splits), TG = 128 (4 simdgroups).
kernel void k_sdpa_swarm_tail_splitk(
    device float * A [[buffer(2)]],
    device const half * SWARM_KV [[buffer(7)]],
    constant SwarmSdpaArgs & a [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    constexpr int FA_QT = 16;
    threadgroup float ss[FA_QT * FA_C];
    threadgroup half  sp[FA_QT * FA_C];
    threadgroup float sr[FA_QT];
    threadgroup int   sf[4];
    threadgroup int   sf_nz[4];

    const uint kvh   = gid.x;
    const uint w_idx = gid.y;
    const uint sp_id = gid.z;

    const uint slot     = a.slot_ids[w_idx];
    const uint w_step   = a.worker_steps[w_idx];
    const uint cur_pos  = a.prefix_len + w_step + ((a.tree_k > 0u) ? a.tree_depth[w_idx] : 0u);
    const uint start_p  = (a.is_swa != 0u && cur_pos >= SWA) ? (cur_pos - SWA + 1u) : 0u;
    const uint t0       = (start_p > a.prefix_len) ? (start_p - a.prefix_len) : 0u;
    const uint tail_len = (a.tree_k > 0u) ? w_step : (w_step + 1u);
    const uint span_t   = (tail_len > t0) ? (tail_len - t0) : 0u;
    const uint n_blocks = (span_t + uint(FA_C) - 1u) / uint(FA_C);
    const uint b0       = (n_blocks * sp_id) / a.n_tail_splits;
    const uint b1       = (n_blocks * (sp_id + 1u)) / a.n_tail_splits;

    const ulong slot_stride = uint(FA_QT) * (HD + 2u);
    const ulong slot_base   = (ulong)((w_idx * NKV + kvh) * a.n_tail_splits + sp_id) * slot_stride;
    device float * dst_o    = A + a.tail_scratch_off + slot_base;
    device float * dst_ml   = dst_o + uint(FA_QT) * HD;

    if (b0 >= b1) {
        if (lane == 0) {
            for (short jj = 0; jj < 4; ++jj) {
                const uint j = uint(jj) * 4u + sg;
                dst_ml[j * 2u + 0u] = -1e30f;
                dst_ml[j * 2u + 1u] = 0.0f;
            }
        }
        return;
    }

    device half * q_ptr = ((device half *) (A + a.qh_off))
        + (ulong)(kvh * a.m_stride + w_idx) * uint(FA_QT) * HD;

    const ulong layer_base  = (ulong(a.swarm_off_hi) << 32) | ulong(a.swarm_off_lo);
    const int stride_pos    = int(NKV * HD);
    const ulong worker_slab = (ulong)a.layer_stride * (ulong)stride_pos;
    const ulong w_base      = layer_base + (ulong)slot * 2ul * worker_slab;
    device const half * k_base = SWARM_KV + w_base + (ulong)(kvh * HD);
    device const half * v_base = SWARM_KV + w_base + worker_slab + (ulong)(kvh * HD);

    auto tq = tensor(q_ptr, dextents<int32_t, 2>(128, FA_QT));
    auto ts = tensor(ss, dextents<int32_t, 2>(FA_C, FA_QT));
    auto tp = tensor(sp, dextents<int32_t, 2>(FA_C, FA_QT));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(FA_QT, FA_C, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(FA_QT, 128, FA_C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_pv;

    auto tv0 = tensor((device half *) v_base, dextents<int32_t, 2>(128, FA_C), array<int, 2>({1, stride_pos}));
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }

    float M_row[4];
    float S_row[4];
    bool  H_row[4];
    for (short jj = 0; jj < 4; ++jj) { M_row[jj] = -1e30f; S_row[jj] = 0.0f; H_row[jj] = false; }

    for (uint bi = b1; bi > b0; --bi) {
        const uint ic = t0 + (bi - 1u) * uint(FA_C);
        const uint phys_ic = (a.is_swa != 0u) ? (ic % a.layer_tail) : ic;
        {
            auto tk = tensor((device half *) (k_base + (ulong)phys_ic * (ulong)stride_pos), dextents<int32_t, 2>(128, FA_C), array<int, 2>({1, stride_pos}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p0_reg[4];
        half p1_reg[4];
        int sg_rescaled = 0;
        int sg_nz = 0;
        const bool v0 = (ic + lane) < tail_len;
        const bool v1 = (ic + 32u + lane) < tail_len;
        for (short jj = 0; jj < 4; ++jj) {
            const uint j = uint(jj) * 4u + sg;
            const float s0 = v0 ? ss[j * uint(FA_C) + lane] : -1e30f;
            const float s1 = v1 ? ss[j * uint(FA_C) + 32u + lane] : -1e30f;
            const float m = simd_max(max(s0, s1));
            float ms = 1.0f;
            if (!H_row[jj]) {
                M_row[jj] = m;
                H_row[jj] = true;
                ms = 0.0f;
                sg_rescaled = 1;
            } else if (m > M_row[jj] + 8.0f) {
                ms = exp(M_row[jj] - m);
                M_row[jj] = m;
                sg_rescaled = 1;
            }
            const half p0h = v0 ? half(exp(s0 - M_row[jj])) : half(0.0h);
            const half p1h = v1 ? half(exp(s1 - M_row[jj])) : half(0.0h);
            const float row_sum = simd_sum(float(p0h) + float(p1h));
            S_row[jj] = S_row[jj] * ms + row_sum;
            if (row_sum > 0.0f) sg_nz = 1;
            p0_reg[jj] = p0h;
            p1_reg[jj] = p1h;
            if (lane == 0) sr[j] = ms;
        }
        if (lane == 0) { sf[sg] = sg_rescaled; sf_nz[sg] = sg_nz; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sf_nz[0] | sf_nz[1] | sf_nz[2] | sf_nz[3]) != 0) {
            if ((sf[0] | sf[1] | sf[2] | sf[3]) != 0) {
                for (short i = 0; i < co.get_capacity(); ++i) {
                    if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
            for (short jj = 0; jj < 4; ++jj) {
                const uint j = uint(jj) * 4u + sg;
                sp[j * uint(FA_C) + lane]       = p0_reg[jj];
                sp[j * uint(FA_C) + 32u + lane] = p1_reg[jj];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto tv = tensor((device half *) (v_base + (ulong)phys_ic * (ulong)stride_pos), dextents<int32_t, 2>(128, FA_C), array<int, 2>({1, stride_pos}));
                mm_pv.run(tp, tv, co);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    auto td = tensor(dst_o, dextents<int32_t, 2>(128, FA_QT), array<int, 2>({1, 128}));
    co.store(td);
    if (lane == 0) {
        for (short jj = 0; jj < 4; ++jj) {
            const uint j = uint(jj) * 4u + sg;
            dst_ml[j * 2u + 0u] = M_row[jj];
            dst_ml[j * 2u + 1u] = S_row[jj];
        }
    }
}

// Fallback serial SDPA for short prefix (<256 tok) + short tail (<256 tok).
kernel void k_sdpa_swarm(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    device const half * SWARM_KV [[buffer(7)]],
    device const half * SPEC_KV [[buffer(8)]],
    constant SwarmSdpaArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint h = gid.x;
    const uint m = gid.y;
    const uint w_step = a.worker_steps[m];
    const uint cur_pos = a.prefix_len + w_step + ((a.tree_k > 0u) ? a.tree_depth[m] : 0u);
    const uint kvh = h >> 4;
    const uint q_base = m * (NH * HD) + h * HD + lane * 4u;
    const float4 qd = *(device const float4 *) (A + a.q_off + q_base) * a.scale;
    const uint start_p = (a.is_swa && cur_pos >= SWA) ? (cur_pos - SWA + 1u) : 0u;

    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong stride_pos = (ulong)(NKV * HD);
    const ulong v_slab = kv_base + (ulong)a.kv_stride * stride_pos;

    float m_max = -1e30f, l_sum = 0.0f;
    float4 acc = float4(0.0f);

    for (uint p = start_p; p < a.prefix_len; p++) {
        const uint sp = a.is_swa ? (p % a.kv_cap) : p;
        const ulong off_kv = (ulong)sp * stride_pos + (ulong)(kvh * HD + lane * 4u);
        const float4 kd = float4(*(device const half4 *) (KV + kv_base + off_kv));
        const float score = simd_sum(dot(qd, kd));
        const float4 vd = float4(*(device const half4 *) (KV + v_slab + off_kv));
        const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
        const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
        const float beta  = exp(score - m_new);
        acc = acc * alpha + beta * vd;
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }

    const uint slot = a.slot_ids[m];
    const ulong layer_base = (ulong(a.swarm_off_hi) << 32) | ulong(a.swarm_off_lo);
    const ulong worker_slab = (ulong)a.layer_stride * stride_pos;
    const ulong w_base = layer_base + (ulong)slot * 2ul * worker_slab;
    const uint t0 = (start_p > a.prefix_len) ? (start_p - a.prefix_len) : 0u;
    const uint t_end = (a.tree_k > 0u) ? w_step : (w_step + 1u);
    for (uint t = t0; t < t_end; t++) {
        const uint st = a.is_swa ? (t % a.layer_tail) : t;
        const ulong off_kv = (ulong)st * stride_pos + (ulong)(kvh * HD + lane * 4u);
        const float4 kd = float4(*(device const half4 *) (SWARM_KV + w_base + off_kv));
        const float score = simd_sum(dot(qd, kd));
        const float4 vd = float4(*(device const half4 *) (SWARM_KV + w_base + worker_slab + off_kv));
        const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
        const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
        const float beta  = exp(score - m_new);
        acc = acc * alpha + beta * vd;
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }

    if (a.tree_k > 0u) {
        const uint blk_base = (m / a.tree_k) * a.tree_k;
        const uint tmask = a.tree_mask[m];
        const ulong spec_base = (ulong(a.spec_off_hi) << 32) | ulong(a.spec_off_lo);
        const ulong spec_v_slab = spec_base + 64ul * stride_pos;
        for (uint j = 0u; j < a.tree_k; j++) {
            if ((tmask & (1u << j)) == 0u) continue;
            const ulong soff = (ulong)(blk_base + j) * stride_pos + (ulong)(kvh * HD + lane * 4u);
            const float4 kd = float4(*(device const half4 *) (SPEC_KV + spec_base + soff));
            const float score = simd_sum(dot(qd, kd));
            const float4 vd = float4(*(device const half4 *) (SPEC_KV + spec_v_slab + soff));
            const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
            const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
            const float beta  = exp(score - m_new);
            acc = acc * alpha + beta * vd;
            l_sum = l_sum * alpha + beta;
            m_max = m_new;
        }
    }

    const float4 attn_v = acc / max(l_sum, 1e-20f);
    const float4 gv = *(device const float4 *) (A + a.gate_off + q_base);
    const float4 gated = attn_v * float4(sigm(gv.x), sigm(gv.y), sigm(gv.z), sigm(gv.w));
    if (a.out_half != 0u) {
        *(device half4 *) (((device half *) (A + a.out_off)) + q_base) = half4(gated);
    } else {
        *(device float4 *) (A + a.out_off + q_base) = gated;
    }
}

// Unified Hydragen + Private-Tail Split-K LSE merge:
// Reduces shared-prefix partials (`n_splits`), private-tail partials (`n_tail_splits`),
// and online-merges any unsplit prefix or tail span, then applies sigmoid(gate).
// Grid: (NH, m, 1), TG = 32.
kernel void k_sdpa_swarm_reduce(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    device const half * SWARM_KV [[buffer(7)]],
    device const half * SPEC_KV [[buffer(8)]],
    constant SwarmSdpaArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint h = gid.x;
    const uint m = gid.y;
    const uint w_step = a.worker_steps[m];
    const uint kvh  = h >> 4;
    const uint gh   = h & 15u;
    const uint pair = m >> 1;
    const uint pt   = m & 1u;
    const uint row  = pt * 16u + gh;

    const ulong p_stride = uint(FA_Q) * (HD + 2u);
    const ulong p_base   = (ulong)((pair * NKV + kvh) * a.n_splits) * p_stride;
    device const float * p_ptr = A + a.scratch_off + p_base;

    constexpr uint FA_QT = 16u;
    const ulong t_stride = FA_QT * (HD + 2u);
    const ulong t_base   = (ulong)((m * NKV + kvh) * a.n_tail_splits) * t_stride;
    device const float * t_ptr = A + a.tail_scratch_off + t_base;

    float g_max = -1e30f;
    bool has_any = false;
    for (uint s = 0; s < a.n_splits; s++) {
        const float ls = p_ptr[s * p_stride + uint(FA_Q) * HD + row * 2u + 1u];
        if (ls > 0.0f) {
            const float ms = p_ptr[s * p_stride + uint(FA_Q) * HD + row * 2u];
            g_max = has_any ? max(g_max, ms) : ms;
            has_any = true;
        }
    }
    for (uint s = 0; s < a.n_tail_splits; s++) {
        const float ls = t_ptr[s * t_stride + FA_QT * HD + gh * 2u + 1u];
        if (ls > 0.0f) {
            const float ms = t_ptr[s * t_stride + FA_QT * HD + gh * 2u];
            g_max = has_any ? max(g_max, ms) : ms;
            has_any = true;
        }
    }

    float g_sum = 0.0f;
    float4 g_acc = float4(0.0f);
    for (uint s = 0; s < a.n_splits; s++) {
        device const float * sp_slot = p_ptr + s * p_stride;
        const float ms = sp_slot[uint(FA_Q) * HD + row * 2u + 0u];
        const float ls = sp_slot[uint(FA_Q) * HD + row * 2u + 1u];
        if (ls > 0.0f) {
            const float w = exp(ms - g_max);
            g_sum += ls * w;
            g_acc += *(device const float4 *) (sp_slot + row * HD + lane * 4u) * w;
        }
    }
    for (uint s = 0; s < a.n_tail_splits; s++) {
        device const float * sp_slot = t_ptr + s * t_stride;
        const float ms = sp_slot[FA_QT * HD + gh * 2u + 0u];
        const float ls = sp_slot[FA_QT * HD + gh * 2u + 1u];
        if (ls > 0.0f) {
            const float w = exp(ms - g_max);
            g_sum += ls * w;
            g_acc += *(device const float4 *) (sp_slot + gh * HD + lane * 4u) * w;
        }
    }

    const uint q_base = m * (NH * HD) + h * HD + lane * 4u;
    const uint cur_pos = a.prefix_len + w_step + ((a.tree_k > 0u) ? a.tree_depth[m] : 0u);
    const uint start_p = (a.is_swa && cur_pos >= SWA) ? (cur_pos - SWA + 1u) : 0u;
    const ulong stride_pos = (ulong)(NKV * HD);

    // Online LSE merge for short unsplit shared prefix (when n_splits == 0 && prefix_len > start_p)
    if (a.n_splits == 0u && a.prefix_len > start_p) {
        const float4 qd = *(device const float4 *) (A + a.q_off + q_base) * a.scale;
        const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
        const ulong v_slab = kv_base + (ulong)a.kv_stride * stride_pos;
        for (uint p = start_p; p < a.prefix_len; p++) {
            const uint sp = a.is_swa ? (p % a.kv_cap) : p;
            const ulong off_kv = (ulong)sp * stride_pos + (ulong)(kvh * HD + lane * 4u);
            const float4 kd = float4(*(device const half4 *) (KV + kv_base + off_kv));
            const float score = simd_sum(dot(qd, kd));
            const float4 vd = float4(*(device const half4 *) (KV + v_slab + off_kv));
            const float m_new = (g_sum > 0.0f) ? max(g_max, score) : score;
            const float alpha = (g_sum > 0.0f) ? exp(g_max - m_new) : 0.0f;
            const float beta  = exp(score - m_new);
            g_acc = g_acc * alpha + beta * vd;
            g_sum = g_sum * alpha + beta;
            g_max = m_new;
        }
    }

    // Online LSE merge for short or SWA unsplit private suffix (when n_tail_splits == 0)
    if (a.n_tail_splits == 0u) {
        const float4 qd = *(device const float4 *) (A + a.q_off + q_base) * a.scale;
        const uint t0 = (start_p > a.prefix_len) ? (start_p - a.prefix_len) : 0u;
        const uint t_end = (a.tree_k > 0u) ? w_step : (w_step + 1u);
        const uint slot = a.slot_ids[m];
        const ulong layer_base = (ulong(a.swarm_off_hi) << 32) | ulong(a.swarm_off_lo);
        const ulong worker_slab = (ulong)a.layer_stride * stride_pos;
        const ulong w_base = layer_base + (ulong)slot * 2ul * worker_slab;

        for (uint t = t0; t < t_end; t++) {
            const uint st = a.is_swa ? (t % a.layer_tail) : t;
            const ulong off_kv = (ulong)st * stride_pos + (ulong)(kvh * HD + lane * 4u);
            const float4 kd = float4(*(device const half4 *) (SWARM_KV + w_base + off_kv));
            const float score = simd_sum(dot(qd, kd));
            const float4 vd = float4(*(device const half4 *) (SWARM_KV + w_base + worker_slab + off_kv));
            const float m_new = (g_sum > 0.0f) ? max(g_max, score) : score;
            const float alpha = (g_sum > 0.0f) ? exp(g_max - m_new) : 0.0f;
            const float beta  = exp(score - m_new);
            g_acc = g_acc * alpha + beta * vd;
            g_sum = g_sum * alpha + beta;
            g_max = m_new;
        }
    }

    // Online LSE merge for worker-local speculative tree ancestors in 3.25 MiB SPEC_KV scratch
    if (a.tree_k > 0u) {
        const float4 qd = *(device const float4 *) (A + a.q_off + q_base) * a.scale;
        const uint blk_base = (m / a.tree_k) * a.tree_k;
        const uint tmask = a.tree_mask[m];
        const ulong spec_base = (ulong(a.spec_off_hi) << 32) | ulong(a.spec_off_lo);
        const ulong spec_v_slab = spec_base + 64ul * stride_pos;
        for (uint j = 0u; j < a.tree_k; j++) {
            if ((tmask & (1u << j)) == 0u) continue;
            const ulong soff = (ulong)(blk_base + j) * stride_pos + (ulong)(kvh * HD + lane * 4u);
            const float4 kd = float4(*(device const half4 *) (SPEC_KV + spec_base + soff));
            const float score = simd_sum(dot(qd, kd));
            const float4 vd = float4(*(device const half4 *) (SPEC_KV + spec_v_slab + soff));
            const float m_new = (g_sum > 0.0f) ? max(g_max, score) : score;
            const float alpha = (g_sum > 0.0f) ? exp(g_max - m_new) : 0.0f;
            const float beta  = exp(score - m_new);
            g_acc = g_acc * alpha + beta * vd;
            g_sum = g_sum * alpha + beta;
            g_max = m_new;
        }
    }

    const float4 attn_v = g_acc / max(g_sum, 1e-20f);
    const float4 gv = *(device const float4 *) (A + a.gate_off + q_base);
    const float4 gated = attn_v * float4(sigm(gv.x), sigm(gv.y), sigm(gv.z), sigm(gv.w));
    if (a.out_half != 0u) {
        *(device half4 *) (((device half *) (A + a.out_off)) + q_base) = half4(gated);
    } else {
        *(device float4 *) (A + a.out_off + q_base) = gated;
    }
}

// ---- 10. Ragged Multi-Worker Speculative Tree KV Commit (SPEC_KV -> SWARM_KV across all 52 layers in 1 dispatch!) ----
struct CommitSwarmLayer { uint swarm_off_lo, swarm_off_hi, layer_tail, layer_stride, is_swa; };
struct CommitSwarmArgs {
    uint n_commit, n_layers;
    uint src_rows[64];
    uint dst_slots[64];
    uint dst_steps[64];
    CommitSwarmLayer layers[64];
};

kernel void k_commit_swarm_tree_kv(
    device half * SWARM_KV [[buffer(7)]],
    device const half * SPEC_KV [[buffer(8)]],
    constant CommitSwarmArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint il = gid.x;
    const uint hi = gid.y;
    if (il >= a.n_layers) return;
    const CommitSwarmLayer L = a.layers[il];
    const ulong stride_pos = (ulong)(NKV * HD);
    const ulong spec_base = (ulong)il * 2ul * 64ul * stride_pos;
    const ulong spec_v_slab = spec_base + 64ul * stride_pos;
    const ulong layer_base = (ulong(L.swarm_off_hi) << 32) | ulong(L.swarm_off_lo);
    const ulong worker_slab = (ulong)L.layer_stride * stride_pos;

    for (uint c = 0u; c < a.n_commit; c++) {
        const uint src_m = a.src_rows[c];
        const uint slot = a.dst_slots[c];
        const uint step = a.dst_steps[c];
        const ulong soff = (ulong)src_m * stride_pos + (ulong)(hi * HD + tid);
        const half kh = SPEC_KV[spec_base + soff];
        const half vh = SPEC_KV[spec_v_slab + soff];

        const ulong w_base = layer_base + (ulong)slot * 2ul * worker_slab;
        const uint st = (L.is_swa != 0u) ? (step % L.layer_tail) : step;
        const ulong doff = (ulong)st * stride_pos + (ulong)(hi * HD + tid);
        SWARM_KV[w_base + doff] = kh;
        SWARM_KV[w_base + worker_slab + doff] = vh;
        if (L.is_swa != 0u && st < 64u) {
            const ulong moff = (ulong)(st + L.layer_tail) * stride_pos + (ulong)(hi * HD + tid);
            SWARM_KV[w_base + moff] = kh;
            SWARM_KV[w_base + worker_slab + moff] = vh;
        }
    }
}
