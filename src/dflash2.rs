#![allow(dead_code)]
//! Shared metadata-driven DFlash-2 Metal 4 drafter (supports BOTH Muse-Glimmer-1.5 and Qwen4-35B-A3B).
//!
//! Architecture (verified against llama.cpp `dflash.cpp` & `dflash2.cpp`):
//! - Inject: `fc.weight @ tap_buf` -> `enc.output_norm` -> per-layer `wk/wv` -> `k_norm` -> NeoX RoPE -> SWA ring KV.
//! - Draft: `[anchor, MASK, ..., MASK]` (`B = block_size`) -> shared target `token_embd` (raw, no RMSNorm) ->
//!   `L` layers of `[RMSNorm -> conv_in -> QKV -> QK-Norm + NeoX RoPE -> SDPA(injected KV + block KV) -> wo -> conv_out + res ->
//!   RMSNorm -> conv_in -> SwiGLU -> conv_out + res]` -> `output_norm` (slots `1..B`) -> shared target `output.weight` +
//!   `selector_hidden` -> GPU top-K -> 20us CPU rank-256 Markov lattice walk -> `B - 1` draft tokens.

use crate::engine::WRef;
use crate::gguf::{type_block, type_name, Gguf, Tensor, Value, T_BF16, T_F32, T_Q4_K, T_Q8_0};
use crate::metal::{wait_ok, Buf, Enc, Gpu, Pso};
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::time::Instant;

const DF_KERNEL_SRC: &str = include_str!("dflash2.metal");
const DF_KERNELS: &[&str] = &[
    "k_df_embed",
    "k_df_rmsnorm",
    "k_df_gemm_q8_0",
    "k_df_gemm_q4k",
    "k_df_gemm_bf16",
    "k_df_gemm64_q8_0",
    "k_df_gemm64_q4k",
    "k_df_gemm64_bf16",
    "k_df_gemm_tap_q8_0",
    "k_df_gemm_tap_q4k",
    "k_df_gemm_tap_bf16",
    "k_df_gemm_tap64_q8_0",
    "k_df_gemm_tap64_q4k",
    "k_df_gemm_tap64_bf16",
    "k_df_conv",
    "k_df_inject_kv",
    "k_df_inject_kv_batch",
    "k_df_qk_rope",
    "k_df_qk_rope_batch",
    "k_df_sdpa",
    "k_df_sdpa_splitk",
    "k_df_sdpa_reduce",
    "k_df_sdpa_splitk_batch",
    "k_df_sdpa_reduce_batch",
    "k_df_swiglu",
    "k_df_lm_head_q8_0",
    "k_df_lm_head_q4k",
    "k_df_lm_head_bf16",
    "k_df_lm_head64_q8_0",
    "k_df_lm_head64_q4k",
    "k_df_lm_head64_bf16",
    "k_df_softcap",
    "k_df_topk",
];

#[repr(C)] struct DfEmbedArgs { emb_lo: u32, emb_hi: u32, row_bytes: u32, ty: u32, out_off: u32, e: u32 }
#[repr(C)] struct DfNormArgs { in_off: u32, out_off: u32, half_off: u32, w_off: u32, n: u32, out_mode: u32, src_stride: u32, dst_per_w: u32, eps: f32 }
#[repr(C)] struct DfGemmArgs { w_lo: u32, w_hi: u32, row_bytes: u32, ty: u32, in_off: u32, out_off: u32, rows: u32, cols: u32, m_total: u32 }
#[repr(C)] struct DfConvArgs { in_off: u32, dyn_off: u32, out_off: u32, res_off: u32, base_off: u32, e: u32, m_tokens: u32, group_size: u32, kernel_sz: u32, side: u32, add_res: u32, block_len: u32 }
#[repr(C)] struct DfInjectKvArgs { k_off: u32, v_off: u32, kn_off: u32, kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, pos0: u32, nkv: u32, hd: u32, rope_theta: f32, eps: f32 }
#[repr(C)] struct DfInjectBatchArgs {
    k_off: u32, v_off: u32, kn_off: u32, kv_off_lo: u32, kv_off_hi: u32,
    worker_stride_lo: u32, worker_stride_hi: u32,
    kv_cap: u32, nkv: u32, hd: u32, rope_theta: f32, eps: f32,
    row_slots: [u32; 64],
    row_pos: [u32; 64],
}
#[repr(C)] struct DfQkRopeArgs { q_off: u32, k_off: u32, qn_off: u32, kn_off: u32, pos0: u32, nh: u32, nkv: u32, hd: u32, rope_theta: f32, eps: f32 }
#[repr(C)] struct DfQkRopeBatchArgs {
    q_off: u32, k_off: u32, qn_off: u32, kn_off: u32,
    b_len: u32, nh: u32, nkv: u32, hd: u32, rope_theta: f32, eps: f32,
    worker_pos0: [u32; 8],
}
#[repr(C)] struct DfSdpaArgs { q_off: u32, k_off: u32, v_off: u32, out_off: u32, scratch_off: u32, kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, swa: u32, pos0: u32, b_len: u32, nh: u32, nkv: u32, hd: u32, causal: u32, min_valid_pos: u32, scale: f32 }
#[repr(C)] struct DfSdpaBatchArgs {
    q_off: u32, k_off: u32, v_off: u32, out_off: u32, scratch_off: u32,
    kv_off_lo: u32, kv_off_hi: u32,
    worker_stride_lo: u32, worker_stride_hi: u32,
    kv_cap: u32, swa: u32, b_len: u32, n_workers: u32, nh: u32, nkv: u32, hd: u32, causal: u32,
    scale: f32,
    worker_slots: [u32; 8],
    worker_pos0: [u32; 8],
    worker_min_valid: [u32; 8],
}
#[repr(C)] struct DfSwigluArgs { gate_off: u32, up_off: u32, out_off: u32, n: u32 }
#[repr(C)] struct DfLmHeadArgs { w_lo: u32, w_hi: u32, row_bytes: u32, ty: u32, in_off: u32, rows: u32, cols: u32, m_out: u32, logit_scale: f32, softcap: f32 }
#[repr(C)] struct DfSoftcapArgs { n: u32, logit_scale: f32, softcap: f32 }
#[repr(C)] struct TopKArgs { n_vocab: u32, k: u32 }

fn wref_checked(t: &Tensor, role: &str, allowed: &[u32], exp_cols: usize, exp_rows: usize) -> WRef {
    assert!(
        allowed.contains(&t.ty),
        "DFlash2 unsupported type {} ({}) for {role} ({})",
        type_name(t.ty), t.ty, t.name
    );
    assert!(t.ne.len() >= 2, "DFlash2 tensor {} ({role}) dims {:?}", t.name, t.ne);
    let cols = t.ne[0] as usize;
    let rows = t.ne[1] as usize;
    assert_eq!((cols, rows), (exp_cols, exp_rows), "DFlash2 tensor {} ({role}) shape [{cols},{rows}] != [{exp_cols},{exp_rows}]", t.name);
    let (_bs, be) = type_block(t.ty);
    assert_eq!(cols % be, 0, "DFlash2 tensor {} cols {cols} not divisible by block {be}", t.name);
    WRef { off: t.file_off, row_bytes: t.row_bytes() as u32, ty: t.ty, rows: rows as u32, cols: cols as u32 }
}

struct DfLayer {
    kv_off_halves: u64,
    attn_norm_off: u32,
    q_norm_off: u32,
    k_norm_off: u32,
    ffn_norm_off: u32,
    attn_conv_base_off: u32,
    ffn_conv_base_off: u32,
    attn_conv_proj: WRef,
    ffn_conv_proj: WRef,
    wq: WRef,
    wk: WRef,
    wv: WRef,
    wo: WRef,
    ffn_gate: WRef,
    ffn_up: WRef,
    ffn_down: WRef,
}

struct Arena {
    h: u32,
    norm: u32,
    dyn_c: u32,
    conv: u32,
    q: u32,
    k: u32,
    v: u32,
    sdpa: u32,
    tmp: u32,
    ffg: u32,
    ffu: u32,
    gate: u32,
    half_buf: u32,
    sdpa_scratch: u32,
    total_floats: usize,
}

pub struct DFlash2 {
    // Drop safety: Metal buffers referencing `gguf` mmap MUST drop before `gguf`!
    w_buf: Buf,
    pb_buf: Buf,
    a_buf: Buf,
    kv_buf: Buf,
    logits_buf: Buf,
    toks_buf: Buf,
    topk_ids_buf: Buf,
    topk_vals_buf: Buf,
    gpu: Gpu,
    gguf: Gguf,

    p_embed: Pso,
    p_rmsnorm: Pso,
    p_gemm_q8: Pso,
    p_gemm_q4k: Pso,
    p_gemm_bf16: Pso,
    p_gemm64_q8: Pso,
    p_gemm64_q4k: Pso,
    p_gemm64_bf16: Pso,
    p_tap_q8: Pso,
    p_tap_q4k: Pso,
    p_tap_bf16: Pso,
    p_tap64_q8: Pso,
    p_tap64_q4k: Pso,
    p_tap64_bf16: Pso,
    p_conv: Pso,
    p_inject_kv: Pso,
    p_inject_kv_batch: Pso,
    p_qk_rope: Pso,
    p_qk_rope_batch: Pso,
    p_sdpa: Pso,
    p_sdpa_splitk: Pso,
    p_sdpa_reduce: Pso,
    p_sdpa_splitk_batch: Pso,
    p_sdpa_reduce_batch: Pso,
    p_swiglu: Pso,
    p_lm_q8: Pso,
    p_lm_q4k: Pso,
    p_lm_bf16: Pso,
    p_lm64_q8: Pso,
    p_lm64_q4k: Pso,
    p_lm64_bf16: Pso,
    p_softcap: Pso,
    p_topk: Pso,

    arena: Arena,
    layers: Vec<DfLayer>,
    fc: WRef,
    enc_norm_off: u32,
    out_norm_off: u32,
    sel_hidden: WRef,
    sel_prev: WRef,
    sel_next: WRef,

    pub n_layer: usize,
    pub e: usize,
    pub ff: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub swa: usize,
    pub swa_cap: usize,
    pub block_size: usize,
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub causal: bool,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub logit_scale: f32,
    pub softcap: f32,
    pub softcap_post: bool,
    pub mask_token_id: u32,
    pub n_vocab: usize,
    pub target_layers: Vec<usize>,
    pub injected_pos: usize,
    max_written_pos: usize,
    min_valid_pos: usize,
    pub(crate) fail_pool_alloc: bool,
    pub(crate) draft_sha256: Option<[u8; 32]>,
}

#[derive(Default)]
pub struct DraftCheckpoint {
    pub injected_pos: usize,
    pub max_written_pos: usize,
    pub min_valid_pos: usize,
    kv_buf: Option<Buf>,
}

impl DraftCheckpoint {
    pub fn is_valid(&self) -> bool {
        self.kv_buf.is_some() && self.injected_pos > 0
    }
    pub fn clear(&mut self) {
        self.injected_pos = 0;
        self.max_written_pos = 0;
        self.min_valid_pos = 0;
    }
    pub(crate) fn install_prepared(&mut self, buf: Buf, injected_pos: usize, min_valid_pos: usize) {
        self.kv_buf = Some(buf);
        self.injected_pos = injected_pos;
        self.max_written_pos = injected_pos;
        self.min_valid_pos = min_valid_pos.min(injected_pos);
    }
    pub fn can_rewind(&self, new_pos: usize, swa: usize, swa_cap: usize) -> bool {
        if self.kv_buf.is_none() || new_pos == 0 || new_pos > self.injected_pos || new_pos < self.min_valid_pos {
            return false;
        }
        let oldest_req = new_pos.saturating_sub(swa - 1).max(self.min_valid_pos);
        let oldest_kept = self.max_written_pos.saturating_sub(swa_cap).max(self.min_valid_pos);
        oldest_req >= oldest_kept
    }
}

/// Lazily allocated multi-worker DFlash-2 draft KV pool (up to 4 physical lanes × 50 MiB SWA rings
/// + 60-row draft logits/topk + 64-row target verify logits = ~295 MiB fixed regardless of `max_workers`!).
pub struct DraftSwarmPool {
    pub kv_buf: Buf,
    pub logits_buf: Buf,
    pub verify_logits_buf: Buf,
    pub topk_ids_buf: Buf,
    pub topk_vals_buf: Buf,
    pub worker_stride_halves: u64,
    pub worker_kv_bytes: usize,
    pub max_slots: usize,
    pub max_pred_rows: usize,
    pub n_vocab: usize,
    pub lane_owner: Vec<Option<usize>>,
    pub injected_pos: Vec<usize>,
    pub max_written_pos: Vec<usize>,
    pub min_valid_pos: Vec<usize>,
    pub seeded: Vec<bool>,
}
impl DraftSwarmPool {
    pub fn verify_logits_row(&self, row: usize) -> &[f32] {
        assert!(row < 64, "verify_logits_row({row}) out of 0..64");
        unsafe {
            let base = (self.verify_logits_buf.contents().as_ptr() as *const f32).add(row * self.n_vocab);
            std::slice::from_raw_parts(base, self.n_vocab)
        }
    }
    pub fn invalidate_slot(&mut self, swarm_slot: usize) {
        for l in 0..self.max_slots {
            if self.lane_owner[l] == Some(swarm_slot) {
                self.lane_owner[l] = None;
                self.seeded[l] = false;
                self.injected_pos[l] = 0;
                self.max_written_pos[l] = 0;
                self.min_valid_pos[l] = 0;
            }
        }
    }
    pub fn invalidate_all(&mut self) {
        for l in 0..self.max_slots {
            self.lane_owner[l] = None;
            self.seeded[l] = false;
            self.injected_pos[l] = 0;
            self.max_written_pos[l] = 0;
            self.min_valid_pos[l] = 0;
        }
    }
}

/// 16-node dynamic speculative tree built from ONE Pass-1 DFlash-2 forward pass.
#[derive(Clone, Debug)]
pub struct DraftTree {
    pub toks: Vec<u32>,
    pub depth: [u32; 16],
    pub mask: [u32; 16],
    pub children: Vec<Vec<usize>>,
}

impl DFlash2 {
    pub fn load(path: &str, target_n_vocab: usize, shared_gpu: Option<&Gpu>) -> std::io::Result<Self> {
        let t0 = Instant::now();
        let gguf = Gguf::open(path)?;
        let n_layer = gguf.u("dflash.block_count") as usize;
        let e = gguf.u("dflash.embedding_length") as usize;
        let ff = gguf.u("dflash.feed_forward_length") as usize;
        let nh = gguf.u("dflash.attention.head_count") as usize;
        let nkv = gguf.u("dflash.attention.head_count_kv") as usize;
        let hd = gguf.u("dflash.attention.key_length") as usize;
        let swa = gguf.u("dflash.attention.sliding_window") as usize;
        let block_size = gguf.u("dflash.block_size") as usize;
        let conv_kernel = gguf.u("dflash.conv_kernel_size") as usize;
        let conv_group = gguf.u("dflash.conv_group_size") as usize;
        let selector_rank = gguf.u("dflash.selector_rank") as usize;
        let selector_top_k = gguf.u("dflash.selector_top_k") as usize;
        let mask_token_id = gguf.u("tokenizer.ggml.mask_token_id") as u32;
        let causal = match gguf.kv.get("dflash.attention.causal") {
            Some(Value::B(b)) => *b,
            _ => false,
        };
        let rope_theta = gguf.f("dflash.rope.freq_base") as f32;
        let rms_eps = gguf.f("dflash.attention.layer_norm_rms_epsilon") as f32;
        let logit_scale = gguf.kv.get("dflash.logit_scale")
            .and_then(|v| match v { Value::F(f) => Some(*f as f32), _ => None })
            .unwrap_or(0.0);
        let softcap = gguf.kv.get("dflash.final_logit_softcapping")
            .and_then(|v| match v { Value::F(f) => Some(*f as f32), _ => None })
            .unwrap_or(0.0);
        let softcap_post = match gguf.kv.get("dflash.selector_softcap_after_correction") {
            Some(Value::B(b)) => *b,
            _ => false,
        };
        let target_layers: Vec<usize> = match gguf.kv.get("dflash.target_layers") {
            Some(Value::AI(v)) => v.iter().map(|&x| x as usize).collect(),
            other => panic!("missing dflash.target_layers: {other:?}"),
        };
        assert_eq!(hd, 128, "DFlash2 kernel assumes HD=128");
        assert!(nh % nkv == 0 && (nh / nkv) * 2 <= 8, "DFlash2 splitk requires nh % nkv == 0 and 2*gqa <= 8");
        assert!(block_size >= 2 && block_size <= 16, "unsupported block_size {block_size}");
        assert!(selector_top_k >= 1 && selector_top_k <= 16, "unsupported selector_top_k {selector_top_k}");
        assert_eq!(e % conv_group, 0);

        let swa_cap = swa + 512; // matches target SWA_CAP (protects SWA ring across 64-tok prefill & 512-tok tail rewinds)
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let n_groups = e / conv_group;
        let dyn_dim = 2 * conv_kernel * n_groups;
        let n_embd_inp = target_layers.len() * e;

        const W_TYPES: &[u32] = &[T_Q8_0, T_Q4_K, T_BF16];
        const SEL_TYPES: &[u32] = &[T_Q8_0, T_BF16];

        let fc = wref_checked(gguf.tensor("fc.weight"), "fc", W_TYPES, n_embd_inp, e);
        let sel_hidden = wref_checked(gguf.tensor("selector_hidden.weight"), "selector_hidden", W_TYPES, e, selector_rank);
        let sel_prev = wref_checked(gguf.tensor("selector_predecessor.weight"), "selector_predecessor", SEL_TYPES, selector_rank, target_n_vocab);
        let sel_next = wref_checked(gguf.tensor("selector_successor.weight"), "selector_successor", SEL_TYPES, selector_rank, target_n_vocab);

        let mut pb: Vec<u8> = Vec::new();
        let mut push_f32 = |name: &str, exp_elems: usize| -> u32 {
            let off = pb.len() as u32;
            let t = gguf.tensor(name);
            assert_eq!(t.ty, T_F32, "DFlash2 tensor {name} must be F32");
            let n: u64 = t.ne.iter().product();
            assert_eq!(n as usize, exp_elems, "DFlash2 tensor {name} elems {n} != {exp_elems}");
            pb.extend_from_slice(gguf.bytes(t));
            off
        };

        let enc_norm_off = push_f32("enc.output_norm.weight", e);
        let out_norm_off = push_f32("output_norm.weight", e);

        let mut layers = Vec::with_capacity(n_layer);
        let mut kv_off_halves: u64 = 0;
        for il in 0..n_layer {
            let layer = DfLayer {
                kv_off_halves,
                attn_norm_off: push_f32(&format!("blk.{il}.attn_norm.weight"), e),
                q_norm_off: push_f32(&format!("blk.{il}.attn_q_norm.weight"), hd),
                k_norm_off: push_f32(&format!("blk.{il}.attn_k_norm.weight"), hd),
                ffn_norm_off: push_f32(&format!("blk.{il}.ffn_norm.weight"), e),
                attn_conv_base_off: push_f32(&format!("blk.{il}.attn_conv_base"), e * conv_kernel * 2),
                ffn_conv_base_off: push_f32(&format!("blk.{il}.ffn_conv_base"), e * conv_kernel * 2),
                attn_conv_proj: wref_checked(gguf.tensor(&format!("blk.{il}.attn_conv_proj.weight")), "attn_conv_proj", W_TYPES, e, dyn_dim),
                ffn_conv_proj: wref_checked(gguf.tensor(&format!("blk.{il}.ffn_conv_proj.weight")), "ffn_conv_proj", W_TYPES, e, dyn_dim),
                wq: wref_checked(gguf.tensor(&format!("blk.{il}.attn_q.weight")), "wq", W_TYPES, e, q_dim),
                wk: wref_checked(gguf.tensor(&format!("blk.{il}.attn_k.weight")), "wk", W_TYPES, e, kv_dim),
                wv: wref_checked(gguf.tensor(&format!("blk.{il}.attn_v.weight")), "wv", W_TYPES, e, kv_dim),
                wo: wref_checked(gguf.tensor(&format!("blk.{il}.attn_output.weight")), "wo", W_TYPES, q_dim, e),
                ffn_gate: wref_checked(gguf.tensor(&format!("blk.{il}.ffn_gate.weight")), "ffn_gate", W_TYPES, e, ff),
                ffn_up: wref_checked(gguf.tensor(&format!("blk.{il}.ffn_up.weight")), "ffn_up", W_TYPES, e, ff),
                ffn_down: wref_checked(gguf.tensor(&format!("blk.{il}.ffn_down.weight")), "ffn_down", W_TYPES, ff, e),
            };
            kv_off_halves += 2u64 * (swa_cap as u64) * (kv_dim as u64);
            layers.push(layer);
        }

        // Dynamic arena sized for max(block_size, 64) tokens
        let mb = block_size.max(64);
        let h = 0u32;
        let norm = h + (mb * e) as u32;
        let dyn_c = norm + (mb * e) as u32;
        let conv = dyn_c + (mb * dyn_dim) as u32;
        let q = conv + (mb * e) as u32;
        let k = q + (mb * q_dim) as u32;
        let v = k + (mb * kv_dim) as u32;
        let sdpa = v + (mb * kv_dim) as u32;
        let tmp = sdpa + (mb * q_dim) as u32;
        let ffg = tmp + (mb * e) as u32;
        let ffu = ffg + (mb * ff) as u32;
        let gate = ffu + (mb * ff) as u32;
        let half_buf = gate + (mb * selector_rank) as u32;
        let half_floats = (mb * e.max(ff).max(q_dim)).div_ceil(2) as u32;
        let sdpa_scratch = (half_buf + half_floats + 3) & !3; // 16-byte aligned for float4
        let sdpa_scratch_floats = (mb * nh * 8 * 132) as u32;
        let total_floats = (sdpa_scratch + sdpa_scratch_floats) as usize;
        let arena = Arena { h, norm, dyn_c, conv, q, k, v, sdpa, tmp, ffg, ffu, gate, half_buf, sdpa_scratch, total_floats };

        let gpu = match shared_gpu {
            Some(parent) => Gpu::with_shared_queue(parent, DF_KERNEL_SRC, DF_KERNELS),
            None => Gpu::new(DF_KERNEL_SRC, DF_KERNELS),
        };
        let w_buf = gpu.buffer_nocopy(gguf.map, gguf.map_len);
        let pb_buf = gpu.buffer_with(&pb);
        let a_buf = gpu.buffer(arena.total_floats * 4);
        let kv_bytes = (kv_off_halves as usize) * 2;
        let kv_buf = gpu.buffer(kv_bytes);
        let n_draft = block_size - 1;
        let logits_buf = gpu.buffer(n_draft * target_n_vocab * 4);
        let toks_buf = gpu.buffer(mb * 4);
        let topk_ids_buf = gpu.buffer(n_draft * selector_top_k * 4);
        let topk_vals_buf = gpu.buffer(n_draft * selector_top_k * 4);
        gpu.set_resident(&[&w_buf, &pb_buf, &a_buf, &kv_buf, &logits_buf, &toks_buf, &topk_ids_buf, &topk_vals_buf]);

        let p_embed = gpu.pso("k_df_embed");
        let p_rmsnorm = gpu.pso("k_df_rmsnorm");
        let p_gemm_q8 = gpu.pso("k_df_gemm_q8_0");
        let p_gemm_q4k = gpu.pso("k_df_gemm_q4k");
        let p_gemm_bf16 = gpu.pso("k_df_gemm_bf16");
        let p_gemm64_q8 = gpu.pso("k_df_gemm64_q8_0");
        let p_gemm64_q4k = gpu.pso("k_df_gemm64_q4k");
        let p_gemm64_bf16 = gpu.pso("k_df_gemm64_bf16");
        let p_tap_q8 = gpu.pso("k_df_gemm_tap_q8_0");
        let p_tap_q4k = gpu.pso("k_df_gemm_tap_q4k");
        let p_tap_bf16 = gpu.pso("k_df_gemm_tap_bf16");
        let p_tap64_q8 = gpu.pso("k_df_gemm_tap64_q8_0");
        let p_tap64_q4k = gpu.pso("k_df_gemm_tap64_q4k");
        let p_tap64_bf16 = gpu.pso("k_df_gemm_tap64_bf16");
        let p_conv = gpu.pso("k_df_conv");
        let p_inject_kv = gpu.pso("k_df_inject_kv");
        let p_inject_kv_batch = gpu.pso("k_df_inject_kv_batch");
        let p_qk_rope = gpu.pso("k_df_qk_rope");
        let p_qk_rope_batch = gpu.pso("k_df_qk_rope_batch");
        let p_sdpa = gpu.pso("k_df_sdpa");
        let p_sdpa_splitk = gpu.pso("k_df_sdpa_splitk");
        let p_sdpa_reduce = gpu.pso("k_df_sdpa_reduce");
        let p_sdpa_splitk_batch = gpu.pso("k_df_sdpa_splitk_batch");
        let p_sdpa_reduce_batch = gpu.pso("k_df_sdpa_reduce_batch");
        let p_swiglu = gpu.pso("k_df_swiglu");
        let p_lm_q8 = gpu.pso("k_df_lm_head_q8_0");
        let p_lm_q4k = gpu.pso("k_df_lm_head_q4k");
        let p_lm_bf16 = gpu.pso("k_df_lm_head_bf16");
        let p_lm64_q8 = gpu.pso("k_df_lm_head64_q8_0");
        let p_lm64_q4k = gpu.pso("k_df_lm_head64_q4k");
        let p_lm64_bf16 = gpu.pso("k_df_lm_head64_bf16");
        let p_softcap = gpu.pso("k_df_softcap");
        let p_topk = gpu.pso("k_df_topk");

        eprintln!(
            "[dflash2] loaded {} ({:.2} GiB mmap, {}L E={} NH={} NKV={} B={} causal={} mask={} KV {:.1} MiB) in {:.1}ms",
            path,
            gguf.file_len as f64 / (1024.0 * 1024.0 * 1024.0),
            n_layer, e, nh, nkv, block_size, causal, mask_token_id,
            kv_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1000.0
        );

        Ok(Self {
            w_buf, pb_buf, a_buf, kv_buf, logits_buf, toks_buf, topk_ids_buf, topk_vals_buf, gpu, gguf,
            p_embed, p_rmsnorm,
            p_gemm_q8, p_gemm_q4k, p_gemm_bf16, p_gemm64_q8, p_gemm64_q4k, p_gemm64_bf16,
            p_tap_q8, p_tap_q4k, p_tap_bf16, p_tap64_q8, p_tap64_q4k, p_tap64_bf16,
            p_conv, p_inject_kv, p_inject_kv_batch, p_qk_rope, p_qk_rope_batch,
            p_sdpa, p_sdpa_splitk, p_sdpa_reduce, p_sdpa_splitk_batch, p_sdpa_reduce_batch,
            p_swiglu, p_lm_q8, p_lm_q4k, p_lm_bf16, p_lm64_q8, p_lm64_q4k, p_lm64_bf16, p_softcap, p_topk,
            arena, layers, fc, enc_norm_off, out_norm_off, sel_hidden, sel_prev, sel_next,
            n_layer, e, ff, nh, nkv, hd, swa, swa_cap, block_size, conv_kernel, conv_group,
            selector_rank, selector_top_k, causal, rope_theta, rms_eps, logit_scale, softcap, softcap_post,
            mask_token_id, n_vocab: target_n_vocab, target_layers, injected_pos: 0, max_written_pos: 0, min_valid_pos: 0,
            fail_pool_alloc: false, draft_sha256: None,
        })
    }

    pub(crate) fn gguf_ref(&self) -> &Gguf {
        &self.gguf
    }

    pub(crate) fn kv_buf_ref(&self) -> &Buf {
        &self.kv_buf
    }

    pub(crate) fn layer_kv_offs(&self) -> Vec<u64> {
        self.layers.iter().map(|l| l.kv_off_halves).collect()
    }

    pub(crate) fn valid_kv_range(&self) -> (usize, usize) {
        let start = self.min_valid_pos.max(self.max_written_pos.saturating_sub(self.swa_cap));
        if start < self.injected_pos {
            (start, self.injected_pos)
        } else {
            (self.injected_pos, self.injected_pos)
        }
    }

    pub(crate) fn commit_loaded_kv(&mut self, staged_bytes: &[u8], injected_pos: usize, min_valid_pos: usize) {
        assert_eq!(staged_bytes.len(), self.kv_buf.length(), "draft KV staging size mismatch");
        unsafe {
            let dst = self.kv_buf.contents().as_ptr() as *mut u8;
            std::ptr::copy_nonoverlapping(staged_bytes.as_ptr(), dst, staged_bytes.len());
        }
        self.injected_pos = injected_pos;
        self.max_written_pos = injected_pos;
        self.min_valid_pos = min_valid_pos.min(injected_pos);
    }

    pub fn reset(&mut self) {
        self.injected_pos = 0;
        self.max_written_pos = 0;
        self.min_valid_pos = 0;
    }

    pub fn can_rewind(&self, new_pos: usize) -> bool {
        if new_pos > self.injected_pos || new_pos < self.min_valid_pos { return false; }
        let oldest_req = new_pos.saturating_sub(self.swa - 1).max(self.min_valid_pos);
        let oldest_kept = self.max_written_pos.saturating_sub(self.swa_cap).max(self.min_valid_pos);
        oldest_req >= oldest_kept
    }

    pub fn rewind(&mut self, new_pos: usize) {
        assert!(self.can_rewind(new_pos), "unsafe DFlash2 rewind to {new_pos} (pos={}, max_written={}, min_valid={})", self.injected_pos, self.max_written_pos, self.min_valid_pos);
        self.injected_pos = new_pos;
    }

    /// Advance logical position for prefill tokens strictly outside the final `swa` window (zero GPU work!).
    pub fn skip_prefill(&mut self, n_tokens: usize) {
        self.injected_pos += n_tokens;
        self.max_written_pos = self.max_written_pos.max(self.injected_pos);
        self.min_valid_pos = self.injected_pos;
    }

    pub fn try_save_checkpoint(&self, ckpt: &mut DraftCheckpoint) -> bool {
        let len = self.kv_buf.length();
        if ckpt.kv_buf.is_none() {
            let Some(buf) = self.gpu.try_buffer(len) else { return false; };
            ckpt.kv_buf = Some(buf);
        }
        let dst = ckpt.kv_buf.as_ref().unwrap();
        self.gpu.blit_copies(&[(&self.kv_buf, 0, dst, 0, len)], "dflash2_save_ckpt");
        ckpt.injected_pos = self.injected_pos;
        ckpt.max_written_pos = self.max_written_pos;
        ckpt.min_valid_pos = self.min_valid_pos;
        true
    }

    pub fn restore_checkpoint(&mut self, ckpt: &DraftCheckpoint) {
        let len = self.kv_buf.length();
        let src = ckpt.kv_buf.as_ref().expect("empty DraftCheckpoint");
        self.gpu.blit_copies(&[(src, 0, &self.kv_buf, 0, len)], "dflash2_restore_ckpt");
        self.injected_pos = ckpt.injected_pos;
        self.max_written_pos = ckpt.max_written_pos;
        self.min_valid_pos = ckpt.min_valid_pos;
    }

    #[inline]
    fn dispatch_gemm(&self, enc: &Enc, from_tap: bool, w: WRef, in_off: u32, out_off: u32, m: usize) {
        let wide = m > 16;
        let pso = if from_tap {
            if wide {
                match w.ty { T_Q8_0 => &self.p_tap64_q8, T_Q4_K => &self.p_tap64_q4k, _ => &self.p_tap64_bf16 }
            } else {
                match w.ty { T_Q8_0 => &self.p_tap_q8, T_Q4_K => &self.p_tap_q4k, _ => &self.p_tap_bf16 }
            }
        } else if wide {
            match w.ty { T_Q8_0 => &self.p_gemm64_q8, T_Q4_K => &self.p_gemm64_q4k, _ => &self.p_gemm64_bf16 }
        } else {
            match w.ty { T_Q8_0 => &self.p_gemm_q8, T_Q4_K => &self.p_gemm_q4k, _ => &self.p_gemm_bf16 }
        };
        let nrb = if wide { 64 } else { 16 };
        enc.pso(pso);
        enc.bytes(&DfGemmArgs {
            w_lo: w.lo(), w_hi: w.hi(), row_bytes: w.row_bytes, ty: w.ty,
            in_off, out_off, rows: w.rows, cols: w.cols, m_total: m as u32,
        }, 5);
        enc.dispatch(((w.rows as usize).div_ceil(32), m.div_ceil(nrb), 1), 128);
    }

    /// Inject `n_tokens` (`1..=64`) committed target features from `tap_buf` at logical positions `pos0 .. pos0 + n_tokens`.
    pub fn inject(&mut self, tap_buf: &Buf, pos0: usize, n_tokens: usize) {
        assert!(n_tokens >= 1 && n_tokens <= 64);
        assert_eq!(pos0, self.injected_pos, "DFlash2 inject pos0={pos0} != expected {}", self.injected_pos);

        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        enc.buf(&self.w_buf, 0, 0);
        enc.buf(&self.pb_buf, 0, 1);
        enc.buf(&self.a_buf, 0, 2);
        enc.buf(&self.kv_buf, 0, 3);
        enc.buf(tap_buf, 0, 8);

        // 1. fc.weight @ tap_buf -> A.tmp, then enc.output_norm -> A.half_buf (direct FP16 for wk/wv!)
        self.dispatch_gemm(&enc, true, self.fc, 0, self.arena.tmp, n_tokens);
        enc.barrier();

        enc.pso(&self.p_rmsnorm);
        enc.bytes(&DfNormArgs {
            in_off: self.arena.tmp, out_off: self.arena.half_buf, half_off: 0, w_off: self.enc_norm_off,
            n: self.e as u32, out_mode: 1, src_stride: 0, dst_per_w: 0, eps: self.rms_eps,
        }, 5);
        enc.dispatch((n_tokens, 1, 1), 256);
        enc.barrier();

        // 2. Per-layer wk, wv (FP16xFP16!) -> k_norm + NeoX RoPE -> store to draft SWA KV ring
        for l in &self.layers {
            self.dispatch_gemm(&enc, false, l.wk, self.arena.half_buf, self.arena.k, n_tokens);
            self.dispatch_gemm(&enc, false, l.wv, self.arena.half_buf, self.arena.v, n_tokens);
            enc.barrier();

            enc.pso(&self.p_inject_kv);
            enc.bytes(&DfInjectKvArgs {
                k_off: self.arena.k, v_off: self.arena.v, kn_off: l.k_norm_off,
                kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                kv_cap: self.swa_cap as u32, pos0: pos0 as u32,
                nkv: self.nkv as u32, hd: self.hd as u32,
                rope_theta: self.rope_theta, eps: self.rms_eps,
            }, 5);
            enc.dispatch((self.nkv, n_tokens, 1), self.hd);
            enc.barrier();
        }

        enc.end();
        cb.commit();
        wait_ok(&cb, "dflash2_inject");
        self.injected_pos += n_tokens;
        self.max_written_pos = self.max_written_pos.max(self.injected_pos);
    }

    fn dequant_row(&self, w: WRef, row: usize, dst: &mut [f32]) {
        assert!(row < w.rows as usize && dst.len() == w.cols as usize);
        let off = w.off as usize + row * (w.row_bytes as usize);
        let bytes = unsafe { std::slice::from_raw_parts(self.gguf.map.add(off), w.row_bytes as usize) };
        match w.ty {
            T_Q8_0 => {
                let nb = dst.len() / 32;
                for ib in 0..nb {
                    let b = &bytes[ib * 34..(ib + 1) * 34];
                    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    for j in 0..32 {
                        dst[ib * 32 + j] = d * (b[2 + j] as i8 as f32);
                    }
                }
            }
            T_BF16 => {
                for i in 0..dst.len() {
                    let u = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
                    dst[i] = f32::from_bits((u as u32) << 16);
                }
            }
            other => panic!("unsupported selector tensor type {other}"),
        }
    }

    fn run_gpu_block(
        &self,
        target_w_buf: &Buf,
        target_emb: WRef,
        target_out_w: WRef,
        input_toks: &[u32],
        pos0: usize,
    ) {
        let b = self.block_size;
        let n_draft = b - 1;
        assert_eq!(pos0, self.injected_pos);
        assert_eq!(input_toks.len(), b);
        unsafe {
            let dst = self.toks_buf.contents().as_ptr() as *mut u32;
            for i in 0..b {
                assert!((input_toks[i] as usize) < self.n_vocab);
                *dst.add(i) = input_toks[i];
            }
        }

        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        enc.buf(&self.w_buf, 0, 0);
        enc.buf(&self.pb_buf, 0, 1);
        enc.buf(&self.a_buf, 0, 2);
        enc.buf(&self.kv_buf, 0, 3);
        enc.buf(&self.logits_buf, 0, 4);
        enc.buf(&self.toks_buf, 0, 6);
        enc.buf(target_w_buf, 0, 7);
        enc.buf(&self.topk_ids_buf, 0, 9);
        enc.buf(&self.topk_vals_buf, 0, 10);

        enc.pso(&self.p_embed);
        enc.bytes(&DfEmbedArgs {
            emb_lo: target_emb.lo(), emb_hi: target_emb.hi(), row_bytes: target_emb.row_bytes,
            ty: target_emb.ty, out_off: self.arena.h, e: self.e as u32,
        }, 5);
        enc.dispatch((b, 1, 1), 256);
        enc.barrier();

        let scale = 1.0f32 / (self.hd as f32).sqrt();
        let n_be = b * self.e;
        let n_bff = b * self.ff;

        let gqa = self.nh / self.nkv;
        for l in &self.layers {
            // Pre-attn norm -> float (for conv) AND half (for attn_conv_proj) in ONE pass!
            enc.pso(&self.p_rmsnorm);
            enc.bytes(&DfNormArgs {
                in_off: self.arena.h, out_off: self.arena.norm, half_off: self.arena.half_buf, w_off: l.attn_norm_off,
                n: self.e as u32, out_mode: 2, src_stride: 0, dst_per_w: 0, eps: self.rms_eps,
            }, 5);
            enc.dispatch((b, 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.attn_conv_proj, self.arena.half_buf, self.arena.dyn_c, b);
            enc.barrier();

            // conv side=0 writes half directly into A.half_buf for wq/wk/wv!
            enc.pso(&self.p_conv);
            enc.bytes(&DfConvArgs {
                in_off: self.arena.norm, dyn_off: self.arena.dyn_c, out_off: self.arena.half_buf, res_off: 0,
                base_off: l.attn_conv_base_off, e: self.e as u32, m_tokens: b as u32,
                group_size: self.conv_group as u32, kernel_sz: self.conv_kernel as u32, side: 0, add_res: 2, block_len: b as u32,
            }, 5);
            enc.dispatch((n_be.div_ceil(256), 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.wq, self.arena.half_buf, self.arena.q, b);
            self.dispatch_gemm(&enc, false, l.wk, self.arena.half_buf, self.arena.k, b);
            self.dispatch_gemm(&enc, false, l.wv, self.arena.half_buf, self.arena.v, b);
            enc.barrier();

            enc.pso(&self.p_qk_rope);
            enc.bytes(&DfQkRopeArgs {
                q_off: self.arena.q, k_off: self.arena.k, qn_off: l.q_norm_off, kn_off: l.k_norm_off,
                pos0: pos0 as u32, nh: self.nh as u32, nkv: self.nkv as u32, hd: self.hd as u32,
                rope_theta: self.rope_theta, eps: self.rms_eps,
            }, 5);
            enc.dispatch((self.nh + self.nkv, b, 1), self.hd);
            enc.barrier();

            let sa = DfSdpaArgs {
                q_off: self.arena.q, k_off: self.arena.k, v_off: self.arena.v,
                out_off: self.arena.half_buf, scratch_off: self.arena.sdpa_scratch,
                kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                kv_cap: self.swa_cap as u32, swa: self.swa as u32, pos0: pos0 as u32,
                b_len: b as u32, nh: self.nh as u32, nkv: self.nkv as u32, hd: self.hd as u32,
                causal: u32::from(self.causal), min_valid_pos: self.min_valid_pos as u32, scale,
            };
            if pos0.saturating_sub(self.min_valid_pos) >= 64 {
                enc.pso(&self.p_sdpa_splitk);
                enc.bytes(&sa, 5);
                enc.dispatch((self.nkv, b.div_ceil(2), 8), 2 * gqa * 32);
                enc.barrier();
                enc.pso(&self.p_sdpa_reduce);
                enc.bytes(&sa, 5);
                enc.dispatch((self.nh, b, 1), 32);
            } else {
                enc.pso(&self.p_sdpa);
                enc.bytes(&sa, 5);
                enc.dispatch((self.nh, b, 1), 32);
            }
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.wo, self.arena.half_buf, self.arena.tmp, b);
            enc.barrier();

            enc.pso(&self.p_conv);
            enc.bytes(&DfConvArgs {
                in_off: self.arena.tmp, dyn_off: self.arena.dyn_c, out_off: self.arena.h, res_off: self.arena.h,
                base_off: l.attn_conv_base_off, e: self.e as u32, m_tokens: b as u32,
                group_size: self.conv_group as u32, kernel_sz: self.conv_kernel as u32, side: 1, add_res: 1, block_len: b as u32,
            }, 5);
            enc.dispatch((n_be.div_ceil(256), 1, 1), 256);
            enc.barrier();

            enc.pso(&self.p_rmsnorm);
            enc.bytes(&DfNormArgs {
                in_off: self.arena.h, out_off: self.arena.norm, half_off: self.arena.half_buf, w_off: l.ffn_norm_off,
                n: self.e as u32, out_mode: 2, src_stride: 0, dst_per_w: 0, eps: self.rms_eps,
            }, 5);
            enc.dispatch((b, 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.ffn_conv_proj, self.arena.half_buf, self.arena.dyn_c, b);
            enc.barrier();

            enc.pso(&self.p_conv);
            enc.bytes(&DfConvArgs {
                in_off: self.arena.norm, dyn_off: self.arena.dyn_c, out_off: self.arena.half_buf, res_off: 0,
                base_off: l.ffn_conv_base_off, e: self.e as u32, m_tokens: b as u32,
                group_size: self.conv_group as u32, kernel_sz: self.conv_kernel as u32, side: 0, add_res: 2, block_len: b as u32,
            }, 5);
            enc.dispatch((n_be.div_ceil(256), 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.ffn_gate, self.arena.half_buf, self.arena.ffg, b);
            self.dispatch_gemm(&enc, false, l.ffn_up, self.arena.half_buf, self.arena.ffu, b);
            enc.barrier();

            enc.pso(&self.p_swiglu);
            enc.bytes(&DfSwigluArgs { gate_off: self.arena.ffg, up_off: self.arena.ffu, out_off: self.arena.half_buf, n: n_bff as u32 }, 5);
            enc.dispatch((n_bff.div_ceil(256), 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.ffn_down, self.arena.half_buf, self.arena.tmp, b);
            enc.barrier();

            enc.pso(&self.p_conv);
            enc.bytes(&DfConvArgs {
                in_off: self.arena.tmp, dyn_off: self.arena.dyn_c, out_off: self.arena.h, res_off: self.arena.h,
                base_off: l.ffn_conv_base_off, e: self.e as u32, m_tokens: b as u32,
                group_size: self.conv_group as u32, kernel_sz: self.conv_kernel as u32, side: 1, add_res: 1, block_len: b as u32,
            }, 5);
            enc.dispatch((n_be.div_ceil(256), 1, 1), 256);
            enc.barrier();
        }

        enc.pso(&self.p_rmsnorm);
        enc.bytes(&DfNormArgs {
            in_off: self.arena.h + self.e as u32, out_off: self.arena.half_buf, half_off: 0, w_off: self.out_norm_off,
            n: self.e as u32, out_mode: 1, src_stride: 0, dst_per_w: 0, eps: self.rms_eps,
        }, 5);
        enc.dispatch((n_draft, 1, 1), 256);
        enc.barrier();

        let pre_softcap = if self.softcap_post { 0.0 } else { self.softcap };
        let lm_pso = match target_out_w.ty {
            T_Q8_0 => &self.p_lm_q8,
            T_Q4_K => &self.p_lm_q4k,
            _ => &self.p_lm_bf16,
        };
        enc.pso(lm_pso);
        enc.bytes(&DfLmHeadArgs {
            w_lo: target_out_w.lo(), w_hi: target_out_w.hi(), row_bytes: target_out_w.row_bytes,
            ty: target_out_w.ty, in_off: self.arena.half_buf, rows: target_out_w.rows, cols: target_out_w.cols,
            m_out: n_draft as u32, logit_scale: self.logit_scale, softcap: pre_softcap,
        }, 5);
        enc.dispatch(((target_out_w.rows as usize).div_ceil(32), n_draft.div_ceil(16), 1), 128);
        self.dispatch_gemm(&enc, false, self.sel_hidden, self.arena.half_buf, self.arena.gate, n_draft);
        enc.barrier();

        if self.logit_scale != 0.0 || pre_softcap > 0.0 {
            let n_log = n_draft * self.n_vocab;
            enc.pso(&self.p_softcap);
            enc.bytes(&DfSoftcapArgs { n: n_log as u32, logit_scale: self.logit_scale, softcap: pre_softcap }, 5);
            enc.dispatch((n_log.div_ceil(256), 1, 1), 256);
            enc.barrier();
        }

        enc.pso(&self.p_topk);
        enc.bytes(&TopKArgs { n_vocab: self.n_vocab as u32, k: self.selector_top_k as u32 }, 5);
        enc.dispatch((n_draft, 1, 1), 256);

        enc.end();
        cb.commit();
        wait_ok(&cb, "dflash2_diag_block");
    }

    fn score_slot(&self, t: usize, prev_tok: u32, cand_ids: &[u32], cand_vals: &[f32], gates: &[f32]) -> Vec<(u32, f32)> {
        let k = self.selector_top_k;
        let rank = self.selector_rank;
        let mut prev_vec = vec![0.0f32; rank];
        let mut next_vec = vec![0.0f32; rank];
        let mut cond = vec![0.0f32; rank];
        self.dequant_row(self.sel_prev, prev_tok as usize, &mut prev_vec);
        let g = &gates[t * rank..(t + 1) * rank];
        for r in 0..rank { cond[r] = prev_vec[r] * g[r]; }
        let mut out = Vec::with_capacity(k);
        for c in 0..k {
            let cid = cand_ids[t * k + c];
            self.dequant_row(self.sel_next, cid as usize, &mut next_vec);
            let mut dot = 0.0f32;
            for r in 0..rank { dot += cond[r] * next_vec[r]; }
            let mut sc = dot + cand_vals[t * k + c];
            if self.softcap_post && self.softcap > 0.0 {
                sc = self.softcap * (sc / self.softcap).tanh();
            }
            out.push((cid, sc));
        }
        out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    fn build_draft_tree(
        &self,
        anchor: u32,
        tree_k: usize,
        pred_per_w: usize,
        cand_ids: &[u32],
        cand_vals: &[f32],
        gates: &[f32],
    ) -> DraftTree {
        let mut toks: Vec<u32> = Vec::with_capacity(tree_k);
        let mut depth = [0u32; 16];
        let mut mask = [0u32; 16];
        let mut children: Vec<Vec<usize>> = Vec::with_capacity(tree_k);

        toks.push(anchor);
        depth[0] = 0;
        mask[0] = 1u32;
        children.push(Vec::new());

        let max_branch = 6usize.min(self.selector_top_k);
        let mut frontier: Vec<(f32, usize, u32, u32)> = Vec::with_capacity(tree_k * max_branch);
        let push_children = |pid: usize, ptok: u32, pdep: u32, plp: f32, frontier: &mut Vec<(f32, usize, u32, u32)>| {
            let t = pdep as usize;
            if t >= pred_per_w { return; }
            let ranked = self.score_slot(t, ptok, cand_ids, cand_vals, gates);
            let max_s = ranked[0].1;
            let sum_e: f32 = ranked.iter().map(|&(_, s)| (s - max_s).exp()).sum::<f32>().max(1e-20);
            let log_z = max_s + sum_e.ln();
            for &(cid, sc) in ranked.iter().take(max_branch) {
                frontier.push((plp + (sc - log_z), pid, cid, pdep + 1));
            }
        };

        push_children(0, anchor, 0, 0.0, &mut frontier);

        while toks.len() < tree_k && !frontier.is_empty() {
            let mut best_i = 0usize;
            for i in 1..frontier.len() {
                if frontier[i].0 > frontier[best_i].0 { best_i = i; }
            }
            let (lp, pid, cid, dep) = frontier.swap_remove(best_i);
            let nid = toks.len();
            toks.push(cid);
            depth[nid] = dep;
            mask[nid] = mask[pid] | (1u32 << nid);
            children.push(Vec::new());
            children[pid].push(nid);
            push_children(nid, cid, dep, lp, &mut frontier);
        }

        DraftTree { toks, depth, mask, children }
    }

    /// Build a dynamic `self.block_size`-node (<=16) speculative tree from ONE Pass-1 DFlash-2 pass
    /// using priority-queue BFS on cumulative selector log-probabilities.
    pub fn draft_tree(
        &self,
        target_w_buf: &Buf,
        target_emb: WRef,
        target_out_w: WRef,
        id_last: u32,
        pos0: usize,
    ) -> DraftTree {
        let b = self.block_size;
        assert!(b <= 16, "DraftTree requires block_size <= 16 (got {b})");
        let n_draft = b - 1;
        let mut input_toks = vec![self.mask_token_id; b];
        input_toks[0] = id_last;
        self.run_gpu_block(target_w_buf, target_emb, target_out_w, &input_toks, pos0);

        let k = self.selector_top_k;
        let rank = self.selector_rank;
        let (cand_ids, cand_vals, gates) = unsafe {
            let ids = std::slice::from_raw_parts(self.topk_ids_buf.contents().as_ptr() as *const u32, n_draft * k);
            let vals = std::slice::from_raw_parts(self.topk_vals_buf.contents().as_ptr() as *const f32, n_draft * k);
            let gs = std::slice::from_raw_parts((self.a_buf.contents().as_ptr() as *const f32).add(self.arena.gate as usize), n_draft * rank);
            (ids, vals, gs)
        };
        self.build_draft_tree(id_last, b, n_draft, cand_ids, cand_vals, gates)
    }

    // ---- Multi-Worker Batched DFlash-2 Pool (`B <= 4` workers in ONE Metal 4 forward pass!) ----

    pub fn try_init_swarm_pool(&self, max_lanes: usize) -> Option<DraftSwarmPool> {
        if self.fail_pool_alloc || max_lanes == 0 || max_lanes > 4 {
            return None;
        }
        let worker_kv_bytes = self.kv_buf.length();
        let worker_stride_halves = (worker_kv_bytes / 2) as u64;
        let max_pred_rows = max_lanes * (self.block_size - 1); // up to 4 * 15 = 60 packed prediction rows
        let kv_buf = self.gpu.try_buffer(max_lanes * worker_kv_bytes)?;
        let logits_buf = self.gpu.try_buffer(max_pred_rows * self.n_vocab * 4)?;
        let verify_logits_buf = self.gpu.try_buffer(64 * self.n_vocab * 4)?;
        let topk_ids_buf = self.gpu.try_buffer(max_pred_rows * self.selector_top_k * 4)?;
        let topk_vals_buf = self.gpu.try_buffer(max_pred_rows * self.selector_top_k * 4)?;
        Some(DraftSwarmPool {
            kv_buf,
            logits_buf,
            verify_logits_buf,
            topk_ids_buf,
            topk_vals_buf,
            worker_stride_halves,
            worker_kv_bytes,
            max_slots: max_lanes,
            max_pred_rows,
            n_vocab: self.n_vocab,
            lane_owner: vec![None; max_lanes],
            injected_pos: vec![0; max_lanes],
            max_written_pos: vec![0; max_lanes],
            min_valid_pos: vec![0; max_lanes],
            seeded: vec![false; max_lanes],
        })
    }

    /// Map `active_slots` (`1..=pool.max_slots`) onto physical draft pool lanes, reusing any lane
    /// already synchronized to `prefix_len + worker_steps[slot]` and seeding/cold-starting misses!
    pub fn acquire_swarm_lanes(
        &self,
        pool: &mut DraftSwarmPool,
        active_slots: &[u32],
        prefix_len: usize,
        worker_steps: &[usize],
        base_df_ckpt: Option<&DraftCheckpoint>,
    ) -> Vec<u32> {
        assert!(active_slots.len() <= pool.max_slots);
        let mut assigned: Vec<Option<usize>> = vec![None; active_slots.len()];
        let mut lane_used = [false; 4];

        // Pass 1: keep any lane already owned by an active slot at its exact current position.
        for (i, &s_u32) in active_slots.iter().enumerate() {
            let s = s_u32 as usize;
            let abs_pos = prefix_len + worker_steps[s];
            for l in 0..pool.max_slots {
                if !lane_used[l]
                    && pool.lane_owner[l] == Some(s)
                    && pool.seeded[l]
                    && pool.injected_pos[l] == abs_pos
                {
                    assigned[i] = Some(l);
                    lane_used[l] = true;
                    break;
                }
            }
        }

        // Pass 2: assign remaining active slots to free/evicted lanes and seed them cleanly.
        for (i, &s_u32) in active_slots.iter().enumerate() {
            if assigned[i].is_some() {
                continue;
            }
            let s = s_u32 as usize;
            let step = worker_steps[s];
            let abs_pos = prefix_len + step;
            let lane = (0..pool.max_slots)
                .find(|&l| !lane_used[l] && pool.lane_owner[l].is_none())
                .or_else(|| (0..pool.max_slots).find(|&l| !lane_used[l]))
                .expect("pool has at least active_slots.len() lanes");
            lane_used[lane] = true;
            pool.lane_owner[lane] = Some(s);
            let ckpt = if step == 0 { base_df_ckpt } else { None };
            self.seed_swarm_slot(pool, lane, abs_pos, ckpt);
            assigned[i] = Some(lane);
        }

        assigned.into_iter().map(|l| l.unwrap() as u32).collect()
    }

    /// Seed a draft pool slot from `base_df_ckpt` (when worker has `cur_step == 0`) or cold-start at `abs_pos`.
    pub fn seed_swarm_slot(
        &self,
        pool: &mut DraftSwarmPool,
        slot: usize,
        abs_pos: usize,
        base_df_ckpt: Option<&DraftCheckpoint>,
    ) {
        assert!(slot < pool.max_slots);
        if let Some(ckpt) = base_df_ckpt {
            if ckpt.is_valid() && ckpt.injected_pos == abs_pos {
                let src = ckpt.kv_buf.as_ref().unwrap();
                let dst_off = slot * pool.worker_kv_bytes;
                self.gpu.blit_copies(
                    &[(src, 0, &pool.kv_buf, dst_off, pool.worker_kv_bytes)],
                    "dflash2_seed_pool_slot",
                );
                pool.injected_pos[slot] = ckpt.injected_pos;
                pool.max_written_pos[slot] = ckpt.max_written_pos;
                pool.min_valid_pos[slot] = ckpt.min_valid_pos;
                pool.seeded[slot] = true;
                return;
            }
        }
        pool.injected_pos[slot] = abs_pos;
        pool.max_written_pos[slot] = abs_pos;
        pool.min_valid_pos[slot] = abs_pos;
        pool.seeded[slot] = true;
    }

    pub fn reset_swarm_slot_cold(&self, pool: &mut DraftSwarmPool, slot: usize, abs_pos: usize) {
        assert!(slot < pool.max_slots);
        pool.injected_pos[slot] = abs_pos;
        pool.max_written_pos[slot] = abs_pos;
        pool.min_valid_pos[slot] = abs_pos;
        pool.seeded[slot] = true;
    }

    /// Batched ragged injection: inject `n_tokens` (`1..=64`) contiguous rows from `tap_buf`
    /// into per-row `(row_slots[i], row_pos[i])` in `pool.kv_buf` in ONE Metal 4 command buffer!
    pub fn inject_swarm_batch(
        &self,
        pool: &mut DraftSwarmPool,
        tap_buf: &Buf,
        row_slots: &[u32],
        row_pos: &[u32],
    ) {
        let n_tokens = row_slots.len();
        assert!(n_tokens >= 1 && n_tokens <= 64 && row_pos.len() == n_tokens);
        let mut rs = [0u32; 64];
        let mut rp = [0u32; 64];
        for i in 0..n_tokens {
            let s = row_slots[i] as usize;
            assert!(s < pool.max_slots);
            rs[i] = row_slots[i];
            rp[i] = row_pos[i];
        }

        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        enc.buf(&self.w_buf, 0, 0);
        enc.buf(&self.pb_buf, 0, 1);
        enc.buf(&self.a_buf, 0, 2);
        enc.buf(&pool.kv_buf, 0, 3);
        enc.buf(tap_buf, 0, 8);

        self.dispatch_gemm(&enc, true, self.fc, 0, self.arena.tmp, n_tokens);
        enc.barrier();

        enc.pso(&self.p_rmsnorm);
        enc.bytes(&DfNormArgs {
            in_off: self.arena.tmp, out_off: self.arena.half_buf, half_off: 0, w_off: self.enc_norm_off,
            n: self.e as u32, out_mode: 1, src_stride: 0, dst_per_w: 0, eps: self.rms_eps,
        }, 5);
        enc.dispatch((n_tokens, 1, 1), 256);
        enc.barrier();

        for l in &self.layers {
            self.dispatch_gemm(&enc, false, l.wk, self.arena.half_buf, self.arena.k, n_tokens);
            self.dispatch_gemm(&enc, false, l.wv, self.arena.half_buf, self.arena.v, n_tokens);
            enc.barrier();

            enc.pso(&self.p_inject_kv_batch);
            enc.bytes(&DfInjectBatchArgs {
                k_off: self.arena.k, v_off: self.arena.v, kn_off: l.k_norm_off,
                kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                worker_stride_lo: pool.worker_stride_halves as u32,
                worker_stride_hi: (pool.worker_stride_halves >> 32) as u32,
                kv_cap: self.swa_cap as u32, nkv: self.nkv as u32, hd: self.hd as u32,
                rope_theta: self.rope_theta, eps: self.rms_eps,
                row_slots: rs, row_pos: rp,
            }, 5);
            enc.dispatch((self.nkv, n_tokens, 1), self.hd);
            enc.barrier();
        }

        enc.end();
        cb.commit();
        wait_ok(&cb, "dflash2_inject_swarm_batch");

        for i in 0..n_tokens {
            let s = row_slots[i] as usize;
            let p_end = (row_pos[i] as usize) + 1;
            pool.injected_pos[s] = p_end;
            pool.max_written_pos[s] = pool.max_written_pos[s].max(p_end);
        }
    }

    /// Batched Pass-1 DFlash-2 draft across `n_workers` (`1..=4`, `D = block_size = 16`, `M_draft = B * 16 <= 64`)
    /// in ONE wide `NRB=64` Metal 4 forward pass, returning one `tree_k`-node (`2..=block_size`) `DraftTree` per worker!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_trees_batch(
        &self,
        pool: &DraftSwarmPool,
        target_w_buf: &Buf,
        target_emb: WRef,
        target_out_w: WRef,
        worker_slots: &[u32],
        anchors: &[u32],
        tree_k: usize,
    ) -> Vec<DraftTree> {
        let nw = worker_slots.len();
        let b = self.block_size;
        assert!(nw >= 1 && nw <= 4 && anchors.len() == nw);
        assert!(nw * b <= 64, "batched draft requires nw * block_size <= 64");
        assert!(tree_k >= 2 && tree_k <= b, "tree_k {tree_k} out of 2..={b}");
        let m_tot = nw * b;
        let pred_per_w = tree_k - 1;
        let m_pred = nw * pred_per_w;
        assert!(m_pred <= pool.max_pred_rows);

        let mut w_slots = [0u32; 8];
        let mut w_pos0 = [0u32; 8];
        let mut w_min_valid = [0u32; 8];
        unsafe {
            let dst = self.toks_buf.contents().as_ptr() as *mut u32;
            for wi in 0..nw {
                let s = worker_slots[wi] as usize;
                assert!(s < pool.max_slots && pool.seeded[s]);
                assert!((anchors[wi] as usize) < self.n_vocab);
                w_slots[wi] = s as u32;
                w_pos0[wi] = pool.injected_pos[s] as u32;
                w_min_valid[wi] = pool.min_valid_pos[s] as u32;
                *dst.add(wi * b) = anchors[wi];
                for j in 1..b {
                    *dst.add(wi * b + j) = self.mask_token_id;
                }
            }
        }

        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        enc.buf(&self.w_buf, 0, 0);
        enc.buf(&self.pb_buf, 0, 1);
        enc.buf(&self.a_buf, 0, 2);
        enc.buf(&pool.kv_buf, 0, 3);
        enc.buf(&pool.logits_buf, 0, 4);
        enc.buf(&self.toks_buf, 0, 6);
        enc.buf(target_w_buf, 0, 7);
        enc.buf(&pool.topk_ids_buf, 0, 9);
        enc.buf(&pool.topk_vals_buf, 0, 10);

        enc.pso(&self.p_embed);
        enc.bytes(&DfEmbedArgs {
            emb_lo: target_emb.lo(), emb_hi: target_emb.hi(), row_bytes: target_emb.row_bytes,
            ty: target_emb.ty, out_off: self.arena.h, e: self.e as u32,
        }, 5);
        enc.dispatch((m_tot, 1, 1), 256);
        enc.barrier();

        let scale = 1.0f32 / (self.hd as f32).sqrt();
        let n_me = m_tot * self.e;
        let n_mff = m_tot * self.ff;
        let gqa = self.nh / self.nkv;
        let pairs_per_w = b.div_ceil(2);

        for l in &self.layers {
            enc.pso(&self.p_rmsnorm);
            enc.bytes(&DfNormArgs {
                in_off: self.arena.h, out_off: self.arena.norm, half_off: self.arena.half_buf, w_off: l.attn_norm_off,
                n: self.e as u32, out_mode: 2, src_stride: 0, dst_per_w: 0, eps: self.rms_eps,
            }, 5);
            enc.dispatch((m_tot, 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.attn_conv_proj, self.arena.half_buf, self.arena.dyn_c, m_tot);
            enc.barrier();

            enc.pso(&self.p_conv);
            enc.bytes(&DfConvArgs {
                in_off: self.arena.norm, dyn_off: self.arena.dyn_c, out_off: self.arena.half_buf, res_off: 0,
                base_off: l.attn_conv_base_off, e: self.e as u32, m_tokens: m_tot as u32,
                group_size: self.conv_group as u32, kernel_sz: self.conv_kernel as u32, side: 0, add_res: 2, block_len: b as u32,
            }, 5);
            enc.dispatch((n_me.div_ceil(256), 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.wq, self.arena.half_buf, self.arena.q, m_tot);
            self.dispatch_gemm(&enc, false, l.wk, self.arena.half_buf, self.arena.k, m_tot);
            self.dispatch_gemm(&enc, false, l.wv, self.arena.half_buf, self.arena.v, m_tot);
            enc.barrier();

            enc.pso(&self.p_qk_rope_batch);
            enc.bytes(&DfQkRopeBatchArgs {
                q_off: self.arena.q, k_off: self.arena.k, qn_off: l.q_norm_off, kn_off: l.k_norm_off,
                b_len: b as u32, nh: self.nh as u32, nkv: self.nkv as u32, hd: self.hd as u32,
                rope_theta: self.rope_theta, eps: self.rms_eps, worker_pos0: w_pos0,
            }, 5);
            enc.dispatch((self.nh + self.nkv, m_tot, 1), self.hd);
            enc.barrier();

            let sa = DfSdpaBatchArgs {
                q_off: self.arena.q, k_off: self.arena.k, v_off: self.arena.v,
                out_off: self.arena.half_buf, scratch_off: self.arena.sdpa_scratch,
                kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                worker_stride_lo: pool.worker_stride_halves as u32,
                worker_stride_hi: (pool.worker_stride_halves >> 32) as u32,
                kv_cap: self.swa_cap as u32, swa: self.swa as u32, b_len: b as u32, n_workers: nw as u32,
                nh: self.nh as u32, nkv: self.nkv as u32, hd: self.hd as u32,
                causal: u32::from(self.causal), scale,
                worker_slots: w_slots, worker_pos0: w_pos0, worker_min_valid: w_min_valid,
            };
            enc.pso(&self.p_sdpa_splitk_batch);
            enc.bytes(&sa, 5);
            enc.dispatch((self.nkv, nw * pairs_per_w, 8), 2 * gqa * 32);
            enc.barrier();
            enc.pso(&self.p_sdpa_reduce_batch);
            enc.bytes(&sa, 5);
            enc.dispatch((self.nh, m_tot, 1), 32);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.wo, self.arena.half_buf, self.arena.tmp, m_tot);
            enc.barrier();

            enc.pso(&self.p_conv);
            enc.bytes(&DfConvArgs {
                in_off: self.arena.tmp, dyn_off: self.arena.dyn_c, out_off: self.arena.h, res_off: self.arena.h,
                base_off: l.attn_conv_base_off, e: self.e as u32, m_tokens: m_tot as u32,
                group_size: self.conv_group as u32, kernel_sz: self.conv_kernel as u32, side: 1, add_res: 1, block_len: b as u32,
            }, 5);
            enc.dispatch((n_me.div_ceil(256), 1, 1), 256);
            enc.barrier();

            enc.pso(&self.p_rmsnorm);
            enc.bytes(&DfNormArgs {
                in_off: self.arena.h, out_off: self.arena.norm, half_off: self.arena.half_buf, w_off: l.ffn_norm_off,
                n: self.e as u32, out_mode: 2, src_stride: 0, dst_per_w: 0, eps: self.rms_eps,
            }, 5);
            enc.dispatch((m_tot, 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.ffn_conv_proj, self.arena.half_buf, self.arena.dyn_c, m_tot);
            enc.barrier();

            enc.pso(&self.p_conv);
            enc.bytes(&DfConvArgs {
                in_off: self.arena.norm, dyn_off: self.arena.dyn_c, out_off: self.arena.half_buf, res_off: 0,
                base_off: l.ffn_conv_base_off, e: self.e as u32, m_tokens: m_tot as u32,
                group_size: self.conv_group as u32, kernel_sz: self.conv_kernel as u32, side: 0, add_res: 2, block_len: b as u32,
            }, 5);
            enc.dispatch((n_me.div_ceil(256), 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.ffn_gate, self.arena.half_buf, self.arena.ffg, m_tot);
            self.dispatch_gemm(&enc, false, l.ffn_up, self.arena.half_buf, self.arena.ffu, m_tot);
            enc.barrier();

            enc.pso(&self.p_swiglu);
            enc.bytes(&DfSwigluArgs { gate_off: self.arena.ffg, up_off: self.arena.ffu, out_off: self.arena.half_buf, n: n_mff as u32 }, 5);
            enc.dispatch((n_mff.div_ceil(256), 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, false, l.ffn_down, self.arena.half_buf, self.arena.tmp, m_tot);
            enc.barrier();

            enc.pso(&self.p_conv);
            enc.bytes(&DfConvArgs {
                in_off: self.arena.tmp, dyn_off: self.arena.dyn_c, out_off: self.arena.h, res_off: self.arena.h,
                base_off: l.ffn_conv_base_off, e: self.e as u32, m_tokens: m_tot as u32,
                group_size: self.conv_group as u32, kernel_sz: self.conv_kernel as u32, side: 1, add_res: 1, block_len: b as u32,
            }, 5);
            enc.dispatch((n_me.div_ceil(256), 1, 1), 256);
            enc.barrier();
        }

        // Pack ONLY the `nw * (tree_k - 1)` prediction rows `[w*16 + 1 .. w*16 + tree_k)` directly into half_buf!
        enc.pso(&self.p_rmsnorm);
        enc.bytes(&DfNormArgs {
            in_off: self.arena.h, out_off: self.arena.half_buf, half_off: 0, w_off: self.out_norm_off,
            n: self.e as u32, out_mode: 1, src_stride: b as u32, dst_per_w: pred_per_w as u32, eps: self.rms_eps,
        }, 5);
        enc.dispatch((m_pred, 1, 1), 256);
        enc.barrier();

        let pre_softcap = if self.softcap_post { 0.0 } else { self.softcap };
        let wide_lm = m_pred > 16;
        let lm_pso = if wide_lm {
            match target_out_w.ty { T_Q8_0 => &self.p_lm64_q8, T_Q4_K => &self.p_lm64_q4k, _ => &self.p_lm64_bf16 }
        } else {
            match target_out_w.ty { T_Q8_0 => &self.p_lm_q8, T_Q4_K => &self.p_lm_q4k, _ => &self.p_lm_bf16 }
        };
        let lm_nrb = if wide_lm { 64 } else { 16 };
        enc.pso(lm_pso);
        enc.bytes(&DfLmHeadArgs {
            w_lo: target_out_w.lo(), w_hi: target_out_w.hi(), row_bytes: target_out_w.row_bytes,
            ty: target_out_w.ty, in_off: self.arena.half_buf, rows: target_out_w.rows, cols: target_out_w.cols,
            m_out: m_pred as u32, logit_scale: self.logit_scale, softcap: pre_softcap,
        }, 5);
        enc.dispatch(((target_out_w.rows as usize).div_ceil(32), m_pred.div_ceil(lm_nrb), 1), 128);
        self.dispatch_gemm(&enc, false, self.sel_hidden, self.arena.half_buf, self.arena.gate, m_pred);
        enc.barrier();

        if self.logit_scale != 0.0 || pre_softcap > 0.0 {
            let n_log = m_pred * self.n_vocab;
            enc.pso(&self.p_softcap);
            enc.bytes(&DfSoftcapArgs { n: n_log as u32, logit_scale: self.logit_scale, softcap: pre_softcap }, 5);
            enc.dispatch((n_log.div_ceil(256), 1, 1), 256);
            enc.barrier();
        }

        enc.pso(&self.p_topk);
        enc.bytes(&TopKArgs { n_vocab: self.n_vocab as u32, k: self.selector_top_k as u32 }, 5);
        enc.dispatch((m_pred, 1, 1), 256);

        enc.end();
        cb.commit();
        wait_ok(&cb, "dflash2_draft_trees_batch");

        // Build each worker's `tree_k`-node speculative tree independently via Markov frontier BFS!
        let k = self.selector_top_k;
        let rank = self.selector_rank;
        let (all_ids, all_vals, all_gates) = unsafe {
            let ids = std::slice::from_raw_parts(pool.topk_ids_buf.contents().as_ptr() as *const u32, m_pred * k);
            let vals = std::slice::from_raw_parts(pool.topk_vals_buf.contents().as_ptr() as *const f32, m_pred * k);
            let gs = std::slice::from_raw_parts((self.a_buf.contents().as_ptr() as *const f32).add(self.arena.gate as usize), m_pred * rank);
            (ids, vals, gs)
        };

        let mut trees = Vec::with_capacity(nw);
        for wi in 0..nw {
            let base_row = wi * pred_per_w;
            let cand_ids = &all_ids[base_row * k..(base_row + pred_per_w) * k];
            let cand_vals = &all_vals[base_row * k..(base_row + pred_per_w) * k];
            let gates = &all_gates[base_row * rank..(base_row + pred_per_w) * rank];
            trees.push(self.build_draft_tree(anchors[wi], tree_k, pred_per_w, cand_ids, cand_vals, gates));
        }
        trees
    }
}

#[inline]
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (e << 23) | ((m & 0x03FF) << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
    }
}
