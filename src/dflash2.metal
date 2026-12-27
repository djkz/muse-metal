// Shared metadata-driven DFlash-2 Metal 4 kernels (V2: zero-spill register-direct M<=16 GEMM + LM head + zero-barrier half4 SDPA).
// Works for BOTH Muse-Glimmer-1.5 (B=16, causal=false) AND Qwen4-35B-A3B (B=8, causal=true).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct block_q4_K { half d; half dmin; uchar scales[12]; uchar qs[128]; };
struct block_q8_0 { half d; char qs[32]; };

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

// ---- 1. Raw Embedding Lookup from Target W buffer (NO RMSNorm!) ----
struct DfEmbedArgs { uint emb_lo, emb_hi, row_bytes, ty, out_off, e; };

kernel void k_df_embed(
    device const uchar * TW [[buffer(7)]],
    device float * A [[buffer(2)]],
    constant DfEmbedArgs & a [[buffer(5)]],
    device const uint * TOKS [[buffer(6)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint tok_id = TOKS[m];
    const ulong off = (ulong(a.emb_hi) << 32 | a.emb_lo) + (ulong)tok_id * a.row_bytes;
    device float * out = A + a.out_off + m * a.e;
    if (a.ty == 8u) {
        device const block_q8_0 * row = (device const block_q8_0 *) (TW + off);
        for (uint i = tid; i < a.e; i += 256u) {
            device const block_q8_0 & b = row[i >> 5];
            out[i] = float(b.d) * float(b.qs[i & 31u]);
        }
    } else if (a.ty == 12u) {
        device const block_q4_K * row = (device const block_q4_K *) (TW + off);
        const int j = tid, pair = j / 64, l = j % 64;
        const int sub = pair * 2 + (l >= 32 ? 1 : 0);
        const uint nb = a.e / 256u;
        for (uint k = 0; k < nb; k++) {
            device const block_q4_K & b = row[k];
            const uchar q = b.qs[pair * 32 + (l & 31)];
            const int qv = l >= 32 ? (q >> 4) : (q & 0xF);
            float sc, mn;
            scale_min_k4(sub, b.scales, sc, mn);
            out[tid + k * 256u] = float(b.d) * sc * qv - float(b.dmin) * mn;
        }
    } else if (a.ty == 30u) {
        device const ushort * row = (device const ushort *) (TW + off);
        for (uint i = tid; i < a.e; i += 256u) out[i] = bf16f(row[i]);
    } else {
        device const half * row = (device const half *) (TW + off);
        for (uint i = tid; i < a.e; i += 256u) out[i] = float(row[i]);
    }
}

// ---- 2. Batched RMSNorm (optional fused half copy, direct half output, or packed pred-row gather!) ----
struct DfNormArgs { uint in_off, out_off, half_off, w_off, n, out_mode, src_stride, dst_per_w; float eps; };
// out_mode: 0 = float to out_off only; 1 = half to out_off only; 2 = float to out_off AND half to half_off
// If src_stride > 0: reads row `(m / dst_per_w) * src_stride + 1 + (m % dst_per_w)` (packs B*(K-1) prediction rows!)

kernel void k_df_rmsnorm(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant DfNormArgs & a [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    const uint src_row = (a.src_stride > 0u)
        ? ((m / a.dst_per_w) * a.src_stride + 1u + (m % a.dst_per_w))
        : m;
    device const float * x = A + a.in_off + src_row * a.n;
    device const float * w = (device const float *) (PB + a.w_off);
    float ss = 0.0f;
    for (uint i = tid; i < a.n; i += 256u) { float xi = x[i]; ss += xi * xi; }
    ss = tg_sum(ss, sh, sg, lane, 8);
    const float r = rsqrt(ss / float(a.n) + a.eps);
    if (a.out_mode == 1u) {
        device half * yh = ((device half *) (A + a.out_off)) + m * a.n;
        for (uint i = tid; i < a.n; i += 256u) yh[i] = half(x[i] * r * w[i]);
    } else if (a.out_mode == 2u) {
        device float * y = A + a.out_off + m * a.n;
        device half * yh = ((device half *) (A + a.half_off)) + m * a.n;
        for (uint i = tid; i < a.n; i += 256u) {
            const float v = x[i] * r * w[i];
            y[i] = v;
            yh[i] = half(v);
        }
    } else {
        device float * y = A + a.out_off + m * a.n;
        for (uint i = tid; i < a.n; i += 256u) y[i] = x[i] * r * w[i];
    }
}

// ---- 3. Apple M5 Max Metal 4 Neural Accelerator (mpp::tensor_ops::matmul2d) Batched GEMM ----
#define MT_NRA 32
#define MT_NRB 16
#define MT_BK  128

inline half4 nib4(uint u) {
    const uint lo = (u & 0xFFu) | ((u & 0xFF00u) << 8), hi = ((u >> 16) & 0xFFu) | ((u >> 8) & 0xFF0000u);
    return half4(as_type<half2>(lo | 0x64006400u), as_type<half2>(hi | 0x64006400u)) - half4(1024.0h);
}

template <uint WTYPE>
inline void df_deq32_tg(device const uchar * row, uint k0, threadgroup half4 * dst, bool valid) {
    if (!valid) {
        for (int i = 0; i < 8; i++) dst[i] = half4(0.0h);
        return;
    }
    if (WTYPE == 8u) {
        device const block_q8_0 * b = (device const block_q8_0 *) row + (k0 >> 5);
        const half d = b->d;
        device const packed_char4 * q = (device const packed_char4 *) b->qs;
        for (int i = 0; i < 8; i++) dst[i] = half4(char4(q[i])) * d;
    } else if (WTYPE == 12u) {
        device const block_q4_K * b = (device const block_q4_K *) row + (k0 >> 8);
        const uint j = (k0 & 255u) >> 5;
        float sc, m;
        scale_min_k4(int(j), b->scales, sc, m);
        const float df = float(b->d) * sc, mf = float(b->dmin) * m;
        device const uint4 * vp = (device const uint4 *) (b->qs + (j >> 1) * 32u);
        const uint sh = (j & 1u) * 4u;
        const uint4 v0 = vp[0], v1 = vp[1];
        dst[0] = half4(fma(float4(nib4((v0.x >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[1] = half4(fma(float4(nib4((v0.y >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[2] = half4(fma(float4(nib4((v0.z >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[3] = half4(fma(float4(nib4((v0.w >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[4] = half4(fma(float4(nib4((v1.x >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[5] = half4(fma(float4(nib4((v1.y >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[6] = half4(fma(float4(nib4((v1.z >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[7] = half4(fma(float4(nib4((v1.w >> sh) & 0x0F0F0F0Fu)), df, -mf));
    } else {
        device const packed_ushort4 * p = (device const packed_ushort4 *) ((device const ushort *) row + k0);
        for (int i = 0; i < 8; i++) dst[i] = half4(as_type<float4>(uint4(ushort4(p[i])) << 16));
    }
}

struct DfGemmArgs { uint w_lo, w_hi, row_bytes, ty, in_off, out_off, rows, cols, m_total; };

template <uint WTYPE, typename XScalar, int NRB>
inline void df_mt_core(
    device const uchar * W,
    device XScalar * XBUF,
    device float * YBUF,
    threadgroup half * sa,
    ulong wbase, uint row_bytes, uint rows, uint cols, uint m_total,
    uint2 tg_id, ushort tid
) {
    const int ra = int(tg_id.x) * MT_NRA;
    const int rb = int(tg_id.y) * NRB;
    const int M = int(rows);
    const int N = int(m_total);
    const int K = int(cols);
    const uint wr = tid >> 2, wk = (tid & 3u) * 32u;
    const bool wvalid = (ra + int(wr)) < M;
    device const uchar * wrow = W + wbase + (ulong)min(uint(ra) + wr, rows - 1u) * row_bytes;

    auto tA = tensor(sa, dextents<int32_t, 2>(MT_BK, MT_NRA));
    auto tB = tensor(XBUF, dextents<int32_t, 2>(K, N), array<int, 2>({1, K}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, MT_NRA, MT_BK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }

    for (int k0 = 0; k0 < K; k0 += MT_BK) {
        df_deq32_tg<WTYPE>(wrow, uint(k0) + wk, (threadgroup half4 *) (sa + wr * uint(MT_BK) + wk), wvalid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tBv = tensor(XBUF + k0 + rb * K, dextents<int32_t, 2>(MT_BK, N - rb), array<int, 2>({1, K}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int tileM = min(MT_NRA, M - ra);
    const int tileN = min(NRB, N - rb);
    device float * dstTile = YBUF + (ulong)rb * (ulong)M + (ulong)ra;
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

template <uint WTYPE, int NRB>
kernel void k_df_gemm_mt(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant DfGemmArgs & a [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sa[MT_NRA * MT_BK];
    const ulong base = (ulong(a.w_hi) << 32) | a.w_lo;
    df_mt_core<WTYPE, half, NRB>(W, (device half *) (A + a.in_off), A + a.out_off, sa, base, a.row_bytes, a.rows, a.cols, a.m_total, tg_id, tid);
}

template <uint WTYPE, int NRB>
kernel void k_df_gemm_tap_mt(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    device float * TAP [[buffer(8)]],
    constant DfGemmArgs & a [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sa[MT_NRA * MT_BK];
    const ulong base = (ulong(a.w_hi) << 32) | a.w_lo;
    df_mt_core<WTYPE, float, NRB>(W, TAP + a.in_off, A + a.out_off, sa, base, a.row_bytes, a.rows, a.cols, a.m_total, tg_id, tid);
}

template [[host_name("k_df_gemm_q8_0")]]       kernel void k_df_gemm_mt<8u, 16>(device const uchar *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_q4k")]]        kernel void k_df_gemm_mt<12u, 16>(device const uchar *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_bf16")]]       kernel void k_df_gemm_mt<30u, 16>(device const uchar *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm64_q8_0")]]     kernel void k_df_gemm_mt<8u, 64>(device const uchar *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm64_q4k")]]      kernel void k_df_gemm_mt<12u, 64>(device const uchar *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm64_bf16")]]     kernel void k_df_gemm_mt<30u, 64>(device const uchar *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_tap_q8_0")]]   kernel void k_df_gemm_tap_mt<8u, 16>(device const uchar *, device float *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_tap_q4k")]]    kernel void k_df_gemm_tap_mt<12u, 16>(device const uchar *, device float *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_tap_bf16")]]   kernel void k_df_gemm_tap_mt<30u, 16>(device const uchar *, device float *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_tap64_q8_0")]] kernel void k_df_gemm_tap_mt<8u, 64>(device const uchar *, device float *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_tap64_q4k")]]  kernel void k_df_gemm_tap_mt<12u, 64>(device const uchar *, device float *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_tap64_bf16")]] kernel void k_df_gemm_tap_mt<30u, 64>(device const uchar *, device float *, device float *, constant DfGemmArgs &, uint2, ushort);

// ---- 4. DFlash-2 Dynamic Depthwise Conv (worker-isolated via block_len so worker w never reads worker w-1!) ----
struct DfConvArgs { uint in_off, dyn_off, out_off, res_off, base_off, e, m_tokens, group_size, kernel_sz, side, add_res, block_len; };

kernel void k_df_conv(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant DfConvArgs & a [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint total = a.m_tokens * a.e;
    if (idx >= total) return;
    const uint t = idx / a.e;
    const uint c = idx - t * a.e;
    const uint local_t = (a.block_len > 0u) ? (t % a.block_len) : t;
    const uint n_groups = a.e / a.group_size;
    const uint g = c / a.group_size;
    const uint dyn_stride = 2u * a.kernel_sz * n_groups;
    device const float * base = (device const float *) (PB + a.base_off);
    device const float * dyn = A + a.dyn_off + t * dyn_stride;
    device const float * x = A + a.in_off;

    float sum = 0.0f;
    for (uint tap = 0; tap < a.kernel_sz; tap++) {
        if (local_t >= tap) {
            const float dc = dyn[(a.side * a.kernel_sz + tap) * n_groups + g];
            const float bc = base[(a.side * a.kernel_sz + tap) * a.e + c];
            sum += (dc + bc) * x[(t - tap) * a.e + c];
        }
    }
    if (a.add_res == 1u) {
        A[a.out_off + idx] = A[a.res_off + idx] + sum;
    } else if (a.add_res == 2u) {
        ((device half *) (A + a.out_off))[idx] = half(sum);
    } else {
        A[a.out_off + idx] = sum;
    }
}

// ---- 5A. Inject K-Norm + NeoX RoPE + Store (K, V) to Draft SWA KV Ring ----
struct DfInjectKvArgs {
    uint k_off, v_off, kn_off, kv_off_lo, kv_off_hi;
    uint kv_cap, pos0, nkv, hd;
    float rope_theta, eps;
};

kernel void k_df_inject_kv(
    device const uchar * PB [[buffer(1)]],
    device const float * A [[buffer(2)]],
    device half * KV [[buffer(3)]],
    constant DfInjectKvArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    threadgroup float hbuf[128];
    const uint hi = gid.x;
    const uint m = gid.y;
    const uint pos = a.pos0 + m;
    const uint stride_tok = a.nkv * a.hd;
    device const float * k_in = A + a.k_off + m * stride_tok + hi * a.hd;
    device const float * w = (device const float *) (PB + a.kn_off);

    const float val = k_in[tid];
    const float ss = tg_sum(val * val, sh, sg, lane, a.hd / 32u);
    hbuf[tid] = val * rsqrt(ss / float(a.hd) + a.eps) * w[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_d = a.hd >> 1;
    const uint i = (tid < half_d) ? tid : (tid - half_d);
    const float freq = pow(a.rope_theta, -float(2u * i) / float(a.hd));
    const float ang = float(pos) * freq;
    const float c = cos(ang), s = sin(ang);
    const float x0 = hbuf[i], x1 = hbuf[i + half_d];
    const float k_rot = (tid < half_d) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);

    const uint slot_pos = pos % a.kv_cap;
    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong k_idx = kv_base + (ulong)slot_pos * stride_tok + (ulong)(hi * a.hd + tid);
    const ulong v_idx = kv_base + (ulong)a.kv_cap * stride_tok + (ulong)slot_pos * stride_tok + (ulong)(hi * a.hd + tid);
    KV[k_idx] = half(k_rot);
    KV[v_idx] = half(A[a.v_off + m * stride_tok + hi * a.hd + tid]);
}

// ---- 5B. Draft Block QK-Norm + NeoX RoPE in-place in A ----
struct DfQkRopeArgs {
    uint q_off, k_off, qn_off, kn_off;
    uint pos0, nh, nkv, hd;
    float rope_theta, eps;
};

kernel void k_df_qk_rope(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant DfQkRopeArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    threadgroup float hbuf[128];
    const uint h = gid.x;
    const uint m = gid.y;
    const uint pos = a.pos0 + m;
    const bool is_q = (h < a.nh);
    const uint hi = is_q ? h : (h - a.nh);
    const uint stride_tok = (is_q ? a.nh : a.nkv) * a.hd;
    device float * vec = A + (is_q ? a.q_off : a.k_off) + m * stride_tok + hi * a.hd;
    device const float * w = (device const float *) (PB + (is_q ? a.qn_off : a.kn_off));

    const float val = vec[tid];
    const float ss = tg_sum(val * val, sh, sg, lane, a.hd / 32u);
    hbuf[tid] = val * rsqrt(ss / float(a.hd) + a.eps) * w[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_d = a.hd >> 1;
    const uint i = (tid < half_d) ? tid : (tid - half_d);
    const float freq = pow(a.rope_theta, -float(2u * i) / float(a.hd));
    const float ang = float(pos) * freq;
    const float c = cos(ang), s = sin(ang);
    const float x0 = hbuf[i], x1 = hbuf[i + half_d];
    vec[tid] = (tid < half_d) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
}

// ---- 6. GQA+2-Token Shared Split-K Draft Block SDPA (8x KV reuse + 8-way Split-K + direct half4 output!) ----
constant uint DF_SPLITS = 8u;

struct DfSdpaArgs {
    uint q_off, k_off, v_off, out_off, scratch_off;
    uint kv_off_lo, kv_off_hi, kv_cap, swa, pos0, b_len, nh, nkv, hd, causal, min_valid_pos;
    float scale;
};

// Fast unsplit path for short prefix (pos0 < 64), writes half4 directly to A.half_buf!
kernel void k_df_sdpa(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    constant DfSdpaArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint h = gid.x;
    const uint t = gid.y;
    const uint pos = a.pos0 + t;
    const uint kvh = h / (a.nh / a.nkv);
    const uint q_base = t * (a.nh * 128u) + h * 128u + lane * 4u;
    const float4 qd = *(device const float4 *) (A + a.q_off + q_base) * a.scale;

    const uint start_p = max((pos >= a.swa) ? (pos - a.swa + 1u) : 0u, a.min_valid_pos);
    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong stride_pos = (ulong)(a.nkv * 128u);
    const ulong v_slab = kv_base + (ulong)a.kv_cap * stride_pos;

    float m_max = -1e30f, l_sum = 0.0f;
    float4 acc = float4(0.0f);

    for (uint p = start_p; p < a.pos0; p++) {
        const uint sp = p % a.kv_cap;
        const ulong off_kv = (ulong)sp * stride_pos + (ulong)(kvh * 128u + lane * 4u);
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

    const uint j_end = a.causal ? (t + 1u) : a.b_len;
    for (uint j = 0; j < j_end; j++) {
        const uint off_blk = j * (a.nkv * 128u) + kvh * 128u + lane * 4u;
        const float4 kd = *(device const float4 *) (A + a.k_off + off_blk);
        const float score = simd_sum(dot(qd, kd));
        const float4 vd = *(device const float4 *) (A + a.v_off + off_blk);
        const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
        const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
        const float beta  = exp(score - m_new);
        acc = acc * alpha + beta * vd;
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }

    *(device half4 *) (((device half *) (A + a.out_off)) + q_base) = half4(acc / max(l_sum, 1e-20f));
}

// Grid: (nkv, ceil(B/2), DF_SPLITS), TG = 2 * gqa * 32 (e.g. 2 * 4 * 32 = 256 threads for Muse -> 8x KV reuse, 2 KiB shmem!)
kernel void k_df_sdpa_splitk(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    constant DfSdpaArgs & a [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sk[4u * 128u];
    threadgroup half sv[4u * 128u];
    const uint gqa = a.nh / a.nkv;
    const uint kvh = gid.x;
    const uint pair = gid.y;
    const uint sp  = gid.z;
    const uint pt  = uint(sg) / gqa;         // 0 or 1
    const uint gh  = uint(sg) - pt * gqa;    // 0..gqa-1
    const uint t   = pair * 2u + pt;
    const uint h   = kvh * gqa + gh;
    const bool t_valid = (t < a.b_len);

    float4 qd = float4(0.0f);
    if (t_valid) {
        const uint q_base = t * (a.nh * 128u) + h * 128u + lane * 4u;
        qd = *(device const float4 *) (A + a.q_off + q_base) * a.scale;
    }

    const uint pair_pos0 = a.pos0 + pair * 2u;
    const uint min_start = max((pair_pos0 >= a.swa) ? (pair_pos0 - a.swa + 1u) : 0u, a.min_valid_pos);
    const uint start_p_t = max(((a.pos0 + t) >= a.swa) ? (a.pos0 + t - a.swa + 1u) : 0u, a.min_valid_pos);
    const uint hist_len = (a.pos0 > min_start) ? (a.pos0 - min_start) : 0u;
    const uint p0 = min_start + (sp * hist_len) / DF_SPLITS;
    const uint p1 = min_start + ((sp + 1u) * hist_len) / DF_SPLITS;

    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong stride_pos = (ulong)(a.nkv * 128u);
    const ulong v_slab = kv_base + (ulong)a.kv_cap * stride_pos;

    float m_max = -1e30f, l_sum = 0.0f;
    float4 acc = float4(0.0f);

    const uint tg_sz = 2u * gqa * 32u;
    for (uint p = p0; p < p1; p += 4u) {
        const uint cnt = min(4u, p1 - p);
        const uint total_h4 = cnt * 32u;
        for (uint idx = uint(tid); idx < total_h4; idx += tg_sz) {
            const uint c = idx >> 5;
            const uint e4 = (idx & 31u) * 4u;
            const uint slot_p = (p + c) % a.kv_cap;
            const ulong off_kv = (ulong)slot_p * stride_pos + (ulong)(kvh * 128u + e4);
            *(threadgroup half4 *) (sk + c * 128u + e4) = *(device const half4 *) (KV + kv_base + off_kv);
            *(threadgroup half4 *) (sv + c * 128u + e4) = *(device const half4 *) (KV + v_slab + off_kv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t_valid) {
            for (uint c = 0; c < cnt; c++) {
                if (p + c < start_p_t) continue;
                const float4 kd = float4(*(threadgroup const half4 *) (sk + c * 128u + lane * 4u));
                const float score = simd_sum(dot(qd, kd));
                const float4 vd = float4(*(threadgroup const half4 *) (sv + c * 128u + lane * 4u));
                const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
                const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
                const float beta  = exp(score - m_new);
                acc = acc * alpha + beta * vd;
                l_sum = l_sum * alpha + beta;
                m_max = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t_valid && sp == DF_SPLITS - 1u) {
        const uint j_end = a.causal ? (t + 1u) : a.b_len;
        for (uint j = 0; j < j_end; j++) {
            const uint off_blk = j * (a.nkv * 128u) + kvh * 128u + lane * 4u;
            const float4 kd = *(device const float4 *) (A + a.k_off + off_blk);
            const float score = simd_sum(dot(qd, kd));
            const float4 vd = *(device const float4 *) (A + a.v_off + off_blk);
            const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
            const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
            const float beta  = exp(score - m_new);
            acc = acc * alpha + beta * vd;
            l_sum = l_sum * alpha + beta;
            m_max = m_new;
        }
    }

    if (t_valid) {
        const ulong rec = (ulong(t * a.nh + h) * DF_SPLITS + sp) * 132u;
        device float * dst = A + a.scratch_off + rec;
        if (lane == 0) { dst[0] = m_max; dst[1] = l_sum; }
        *(device float4 *) (dst + 4u + lane * 4u) = acc;
    }
}

// Grid: (nh, B, 1), TG = 32 -> writes half4 directly to A.half_buf!
kernel void k_df_sdpa_reduce(
    device float * A [[buffer(2)]],
    constant DfSdpaArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint h = gid.x;
    const uint t = gid.y;
    device const float * base = A + a.scratch_off + ulong(t * a.nh + h) * DF_SPLITS * 132u;

    float g_max = -1e30f;
    bool has_any = false;
    for (uint s = 0; s < DF_SPLITS; s++) {
        const float ls = base[s * 132u + 1u];
        if (ls > 0.0f) {
            const float ms = base[s * 132u];
            g_max = has_any ? max(g_max, ms) : ms;
            has_any = true;
        }
    }
    float g_sum = 0.0f;
    float4 g_acc = float4(0.0f);
    for (uint s = 0; s < DF_SPLITS; s++) {
        device const float * p = base + s * 132u;
        const float ms = p[0], ls = p[1];
        if (ls > 0.0f) {
            const float w = exp(ms - g_max);
            g_sum += ls * w;
            g_acc += *(device const float4 *) (p + 4u + lane * 4u) * w;
        }
    }
    const uint q_base = t * (a.nh * 128u) + h * 128u + lane * 4u;
    *(device half4 *) (((device half *) (A + a.out_off)) + q_base) = half4(g_acc / max(g_sum, 1e-20f));
}

// ---- 7. SwiGLU (writes half directly to A.half_buf for ffn_down!) ----
struct DfSwigluArgs { uint gate_off, up_off, out_off, n; };
kernel void k_df_swiglu(device float * A [[buffer(2)]], constant DfSwigluArgs & a [[buffer(5)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= a.n) return;
    float g = A[a.gate_off + idx];
    ((device half *) (A + a.out_off))[idx] = half((g * sigm(g)) * A[a.up_off + idx]);
}

// ---- 8. Metal 4 Neural Accelerator Shared Target LM Head (native FP16xFP16!) ----
struct DfLmHeadArgs { uint w_lo, w_hi, row_bytes, ty, in_off, rows, cols, m_out; float logit_scale, softcap; };

template <uint WTYPE, int NRB>
kernel void k_df_lm_head_mt(
    device const uchar * TW [[buffer(7)]],
    device float * A [[buffer(2)]],
    device float * LOGITS [[buffer(4)]],
    constant DfLmHeadArgs & a [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sa[MT_NRA * MT_BK];
    const ulong base = (ulong(a.w_hi) << 32) | a.w_lo;
    df_mt_core<WTYPE, half, NRB>(TW, (device half *) (A + a.in_off), LOGITS, sa, base, a.row_bytes, a.rows, a.cols, a.m_out, tg_id, tid);
}

template [[host_name("k_df_lm_head_q8_0")]]   kernel void k_df_lm_head_mt<8u, 16>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint2, ushort);
template [[host_name("k_df_lm_head_q4k")]]    kernel void k_df_lm_head_mt<12u, 16>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint2, ushort);
template [[host_name("k_df_lm_head_bf16")]]   kernel void k_df_lm_head_mt<30u, 16>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint2, ushort);
template [[host_name("k_df_lm_head64_q8_0")]] kernel void k_df_lm_head_mt<8u, 64>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint2, ushort);
template [[host_name("k_df_lm_head64_q4k")]]  kernel void k_df_lm_head_mt<12u, 64>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint2, ushort);
template [[host_name("k_df_lm_head64_bf16")]] kernel void k_df_lm_head_mt<30u, 64>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint2, ushort);

struct DfSoftcapArgs { uint n; float logit_scale, softcap; };
kernel void k_df_softcap(device float * LOGITS [[buffer(4)]], constant DfSoftcapArgs & a [[buffer(5)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= a.n) return;
    float v = LOGITS[idx];
    if (a.logit_scale != 0.0f) v *= a.logit_scale;
    if (a.softcap > 0.0f) v = a.softcap * tanh(v / a.softcap);
    LOGITS[idx] = v;
}

// ---- 9. Fast 1-Pass Strided Top-K (K <= 16) per row of LOGITS (16x fewer DRAM reads!) ----
struct TopKArgs { uint n_vocab, k; };

kernel void k_df_topk(
    device const float * LOGITS [[buffer(4)]],
    device uint * OUT_IDS [[buffer(9)]],
    device float * OUT_VALS [[buffer(10)]],
    constant TopKArgs & a [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float cand_v[1024];
    threadgroup uint  cand_i[1024];
    threadgroup float sh_v[8];
    threadgroup uint  sh_i[8];

    device const float * src = LOGITS + row * a.n_vocab;
    float lv0 = -1e30f, lv1 = -1e30f, lv2 = -1e30f, lv3 = -1e30f;
    uint  li0 = 0u,     li1 = 0u,     li2 = 0u,     li3 = 0u;

    for (uint i = tid; i < a.n_vocab; i += 256u) {
        const float v = src[i];
        if (v > lv3) {
            if (v > lv0) {
                lv3 = lv2; li3 = li2; lv2 = lv1; li2 = li1; lv1 = lv0; li1 = li0; lv0 = v; li0 = i;
            } else if (v > lv1) {
                lv3 = lv2; li3 = li2; lv2 = lv1; li2 = li1; lv1 = v; li1 = i;
            } else if (v > lv2) {
                lv3 = lv2; li3 = li2; lv2 = v; li2 = i;
            } else {
                lv3 = v; li3 = i;
            }
        }
    }
    const uint base = uint(tid) * 4u;
    cand_v[base + 0u] = lv0; cand_i[base + 0u] = li0;
    cand_v[base + 1u] = lv1; cand_i[base + 1u] = li1;
    cand_v[base + 2u] = lv2; cand_i[base + 2u] = li2;
    cand_v[base + 3u] = lv3; cand_i[base + 3u] = li3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint sel = 0; sel < a.k; sel++) {
        float bv = -1e30f;
        uint  bi = 0xFFFFFFFFu;
        uint  bs = 0u;
        for (uint j = 0; j < 4u; j++) {
            const uint s = base + j;
            const float v = cand_v[s];
            const uint id = cand_i[s];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bs = s; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(bv, off);
            const uint  oi = simd_shuffle_down(bi, off);
            const uint  os = simd_shuffle_down(bs, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
        }
        if (lane == 0) { sh_v[sg] = bv; sh_i[sg] = bs; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float gv = -1e30f; uint gs = 0u; uint gi = 0xFFFFFFFFu;
            for (uint s = 0; s < 8u; s++) {
                const uint slot = sh_i[s];
                const float v = sh_v[s];
                const uint id = cand_i[slot];
                if (v > gv || (v == gv && id < gi)) { gv = v; gs = slot; gi = id; }
            }
            cand_v[gs] = -1e30f;
            OUT_IDS[row * a.k + sel] = gi;
            OUT_VALS[row * a.k + sel] = gv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- 10. Multi-Worker Batched DFlash-2 Kernels (B <= 8 workers, worker-isolated rings & blocks!) ----

struct DfInjectBatchArgs {
    uint k_off, v_off, kn_off, kv_off_lo, kv_off_hi;
    uint worker_stride_lo, worker_stride_hi;
    uint kv_cap, nkv, hd;
    float rope_theta, eps;
    uint row_slots[64];
    uint row_pos[64];
};

kernel void k_df_inject_kv_batch(
    device const uchar * PB [[buffer(1)]],
    device const float * A [[buffer(2)]],
    device half * KV [[buffer(3)]],
    constant DfInjectBatchArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    threadgroup float hbuf[128];
    const uint hi = gid.x;
    const uint m = gid.y;
    const uint pos = a.row_pos[m];
    const uint slot = a.row_slots[m];
    const uint stride_tok = a.nkv * a.hd;
    device const float * k_in = A + a.k_off + m * stride_tok + hi * a.hd;
    device const float * w = (device const float *) (PB + a.kn_off);

    const float val = k_in[tid];
    const float ss = tg_sum(val * val, sh, sg, lane, a.hd / 32u);
    hbuf[tid] = val * rsqrt(ss / float(a.hd) + a.eps) * w[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_d = a.hd >> 1;
    const uint i = (tid < half_d) ? tid : (tid - half_d);
    const float freq = pow(a.rope_theta, -float(2u * i) / float(a.hd));
    const float ang = float(pos) * freq;
    const float c = cos(ang), s = sin(ang);
    const float x0 = hbuf[i], x1 = hbuf[i + half_d];
    const float k_rot = (tid < half_d) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);

    const uint slot_pos = pos % a.kv_cap;
    const ulong worker_stride = (ulong(a.worker_stride_hi) << 32) | ulong(a.worker_stride_lo);
    const ulong kv_base = (ulong)slot * worker_stride + ((ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo));
    const ulong k_idx = kv_base + (ulong)slot_pos * stride_tok + (ulong)(hi * a.hd + tid);
    const ulong v_idx = kv_base + (ulong)a.kv_cap * stride_tok + (ulong)slot_pos * stride_tok + (ulong)(hi * a.hd + tid);
    KV[k_idx] = half(k_rot);
    KV[v_idx] = half(A[a.v_off + m * stride_tok + hi * a.hd + tid]);
}

struct DfQkRopeBatchArgs {
    uint q_off, k_off, qn_off, kn_off;
    uint b_len, nh, nkv, hd;
    float rope_theta, eps;
    uint worker_pos0[8];
};

kernel void k_df_qk_rope_batch(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant DfQkRopeBatchArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    threadgroup float hbuf[128];
    const uint h = gid.x;
    const uint m = gid.y;
    const uint w_idx = m / a.b_len;
    const uint local_t = m - w_idx * a.b_len;
    const uint pos = a.worker_pos0[w_idx] + local_t;
    const bool is_q = (h < a.nh);
    const uint hi = is_q ? h : (h - a.nh);
    const uint stride_tok = (is_q ? a.nh : a.nkv) * a.hd;
    device float * vec = A + (is_q ? a.q_off : a.k_off) + m * stride_tok + hi * a.hd;
    device const float * w = (device const float *) (PB + (is_q ? a.qn_off : a.kn_off));

    const float val = vec[tid];
    const float ss = tg_sum(val * val, sh, sg, lane, a.hd / 32u);
    hbuf[tid] = val * rsqrt(ss / float(a.hd) + a.eps) * w[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_d = a.hd >> 1;
    const uint i = (tid < half_d) ? tid : (tid - half_d);
    const float freq = pow(a.rope_theta, -float(2u * i) / float(a.hd));
    const float ang = float(pos) * freq;
    const float c = cos(ang), s = sin(ang);
    const float x0 = hbuf[i], x1 = hbuf[i + half_d];
    vec[tid] = (tid < half_d) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
}

struct DfSdpaBatchArgs {
    uint q_off, k_off, v_off, out_off, scratch_off;
    uint kv_off_lo, kv_off_hi;
    uint worker_stride_lo, worker_stride_hi;
    uint kv_cap, swa, b_len, n_workers, nh, nkv, hd, causal;
    float scale;
    uint worker_slots[8];
    uint worker_pos0[8];
    uint worker_min_valid[8];
};

// Grid: (nkv, n_workers * (b_len / 2), DF_SPLITS), TG = 2 * gqa * 32
kernel void k_df_sdpa_splitk_batch(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    constant DfSdpaBatchArgs & a [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sk[4u * 128u];
    threadgroup half sv[4u * 128u];
    const uint gqa = a.nh / a.nkv;
    const uint kvh = gid.x;
    const uint pairs_per_w = (a.b_len + 1u) >> 1;
    const uint w_idx = gid.y / pairs_per_w;
    const uint local_pair = gid.y - w_idx * pairs_per_w;
    const uint sp = gid.z;
    const uint pt = uint(sg) / gqa;
    const uint gh = uint(sg) - pt * gqa;
    const uint local_t = local_pair * 2u + pt;
    const uint m_row = w_idx * a.b_len + local_t;
    const uint h = kvh * gqa + gh;
    const bool t_valid = (w_idx < a.n_workers) && (local_t < a.b_len);

    float4 qd = float4(0.0f);
    if (t_valid) {
        const uint q_base = m_row * (a.nh * 128u) + h * 128u + lane * 4u;
        qd = *(device const float4 *) (A + a.q_off + q_base) * a.scale;
    }

    const uint w_pos0 = a.worker_pos0[w_idx];
    const uint w_min_valid = a.worker_min_valid[w_idx];
    const uint w_slot = a.worker_slots[w_idx];
    const uint pair_pos0 = w_pos0 + local_pair * 2u;
    const uint min_start = max((pair_pos0 >= a.swa) ? (pair_pos0 - a.swa + 1u) : 0u, w_min_valid);
    const uint start_p_t = max(((w_pos0 + local_t) >= a.swa) ? (w_pos0 + local_t - a.swa + 1u) : 0u, w_min_valid);
    const uint hist_len = (w_pos0 > min_start) ? (w_pos0 - min_start) : 0u;
    const uint p0 = min_start + (sp * hist_len) / DF_SPLITS;
    const uint p1 = min_start + ((sp + 1u) * hist_len) / DF_SPLITS;

    const ulong worker_stride = (ulong(a.worker_stride_hi) << 32) | ulong(a.worker_stride_lo);
    const ulong kv_base = (ulong)w_slot * worker_stride + ((ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo));
    const ulong stride_pos = (ulong)(a.nkv * 128u);
    const ulong v_slab = kv_base + (ulong)a.kv_cap * stride_pos;

    float m_max = -1e30f, l_sum = 0.0f;
    float4 acc = float4(0.0f);

    const uint tg_sz = 2u * gqa * 32u;
    for (uint p = p0; p < p1; p += 4u) {
        const uint cnt = min(4u, p1 - p);
        const uint total_h4 = cnt * 32u;
        for (uint idx = uint(tid); idx < total_h4; idx += tg_sz) {
            const uint c = idx >> 5;
            const uint e4 = (idx & 31u) * 4u;
            const uint slot_p = (p + c) % a.kv_cap;
            const ulong off_kv = (ulong)slot_p * stride_pos + (ulong)(kvh * 128u + e4);
            *(threadgroup half4 *) (sk + c * 128u + e4) = *(device const half4 *) (KV + kv_base + off_kv);
            *(threadgroup half4 *) (sv + c * 128u + e4) = *(device const half4 *) (KV + v_slab + off_kv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t_valid) {
            for (uint c = 0; c < cnt; c++) {
                if (p + c < start_p_t) continue;
                const float4 kd = float4(*(threadgroup const half4 *) (sk + c * 128u + lane * 4u));
                const float score = simd_sum(dot(qd, kd));
                const float4 vd = float4(*(threadgroup const half4 *) (sv + c * 128u + lane * 4u));
                const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
                const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
                const float beta  = exp(score - m_new);
                acc = acc * alpha + beta * vd;
                l_sum = l_sum * alpha + beta;
                m_max = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t_valid && sp == DF_SPLITS - 1u) {
        const uint j_end = a.causal ? (local_t + 1u) : a.b_len;
        const uint blk_base = w_idx * a.b_len;
        for (uint j = 0; j < j_end; j++) {
            const uint off_blk = (blk_base + j) * (a.nkv * 128u) + kvh * 128u + lane * 4u;
            const float4 kd = *(device const float4 *) (A + a.k_off + off_blk);
            const float score = simd_sum(dot(qd, kd));
            const float4 vd = *(device const float4 *) (A + a.v_off + off_blk);
            const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
            const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
            const float beta  = exp(score - m_new);
            acc = acc * alpha + beta * vd;
            l_sum = l_sum * alpha + beta;
            m_max = m_new;
        }
    }

    if (t_valid) {
        const ulong rec = (ulong(m_row * a.nh + h) * DF_SPLITS + sp) * 132u;
        device float * dst = A + a.scratch_off + rec;
        if (lane == 0) { dst[0] = m_max; dst[1] = l_sum; }
        *(device float4 *) (dst + 4u + lane * 4u) = acc;
    }
}

// Grid: (nh, n_workers * b_len, 1), TG = 32 -> writes half4 directly to A.half_buf!
kernel void k_df_sdpa_reduce_batch(
    device float * A [[buffer(2)]],
    constant DfSdpaBatchArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint h = gid.x;
    const uint m_row = gid.y;
    device const float * base = A + a.scratch_off + ulong(m_row * a.nh + h) * DF_SPLITS * 132u;

    float g_max = -1e30f;
    bool has_any = false;
    for (uint s = 0; s < DF_SPLITS; s++) {
        const float ls = base[s * 132u + 1u];
        if (ls > 0.0f) {
            const float ms = base[s * 132u];
            g_max = has_any ? max(g_max, ms) : ms;
            has_any = true;
        }
    }
    float g_sum = 0.0f;
    float4 g_acc = float4(0.0f);
    for (uint s = 0; s < DF_SPLITS; s++) {
        device const float * p = base + s * 132u;
        const float ms = p[0], ls = p[1];
        if (ls > 0.0f) {
            const float w = exp(ms - g_max);
            g_sum += ls * w;
            g_acc += *(device const float4 *) (p + 4u + lane * 4u) * w;
        }
    }
    const uint q_base = m_row * (a.nh * 128u) + h * 128u + lane * 4u;
    *(device half4 *) (((device half *) (A + a.out_off)) + q_base) = half4(g_acc / max(g_sum, 1e-20f));
}
