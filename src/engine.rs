#![allow(dead_code)]
//! Muse-Glimmer-1.5-30B Metal 4 engine (V1: M=1..16 batched prefill/verify + Split-K Flash-Decoding + DFlash-2 layer tap).

use crate::gguf::{type_block, type_name, Gguf, Tensor, Value, T_BF16, T_F16, T_F32, T_Q4_K, T_Q5_0, T_Q8_0};
use crate::metal::{wait_ok, Buf, Enc, Gpu, Pso};
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::time::Instant;

pub const E: usize = 6656;
pub const FF: usize = 19968;
pub const NH: usize = 32;
pub const NKV: usize = 2;
pub const HD: usize = 128;
pub const Q_DIM: usize = NH * HD;   // 4096
pub const KV_DIM: usize = NKV * HD; // 256
pub const SWA: usize = 2048;
pub const MAX_BATCH: usize = 64;
pub const MAX_VERIFY: usize = 16;
pub const SWA_CAP: usize = SWA + 512; // 2560: protects SWA ring across 64-tok prefill batches & 512-tok tail rewinds!
pub const SPLITS: usize = 32;
pub const INITIAL_GLOBAL_KV_CAP: usize = 8192; // ~0.20 GiB initial KV (grows dynamically up to native max_ctx!)
const GLOBAL_KV_STEP: usize = 32768;           // linear growth step past 65536 (~0.41 GiB/step)
const SWARM_GROW_STEP: usize = 8192;           // linear growth step past 16384 in try_grow_swarm
pub const DFLASH_TAPS: [usize; 5] = [2, 14, 26, 38, 50];

const KERNEL_SRC: &str = include_str!("muse.metal");
const KERNELS: &[&str] = &[
    "k_embed_batch",
    "k_rmsnorm_batch",
    "k_rmsnorm_res_pair",
    "k_gemm",
    "k_gemm_mt_q8_0",
    "k_gemm_mt_q5_0",
    "k_gemm_mt_q4k",
    "k_gemm_mt_bf16",
    "k_gemm_mt64_q8_0",
    "k_gemm_mt64_q5_0",
    "k_gemm_mt64_q4k",
    "k_gemm_mt64_bf16",
    "k_qk_rope_kv_batch",
    "k_sdpa_gated_batch",
    "k_sdpa_splitk",
    "k_sdpa_reduce_gated",
    "k_sdpa_gqa_splitk",
    "k_sdpa_gqa_reduce",
    "k_swiglu",
    "k_copy_tap",
    "k_lm_head_batch",
    "k_lm_head_mt_q8_0",
    "k_lm_head_mt_q4k",
    "k_lm_head_mt_bf16",
    "k_lm_head_mt64_q8_0",
    "k_lm_head_mt64_q4k",
    "k_lm_head_mt64_bf16",
    "k_logits_softcap",
    "k_f32_to_f16",
    "k_compact_tree_kv",
    "k_qk_rope_kv_swarm",
    "k_sdpa_swarm",
    "k_sdpa_swarm_tail_splitk",
    "k_sdpa_swarm_reduce",
    "k_commit_swarm_tree_kv",
];

#[repr(C)] struct EmbedBatchArgs { emb_lo: u32, emb_hi: u32, row_bytes: u32, ty: u32, out_off: u32, eps: f32 }
#[repr(C)] struct NormBatchArgs { in_off: u32, out_off: u32, res_off: u32, w_off: u32, n: u32, add_res: u32, eps: f32 }
#[repr(C)] struct NormPairArgs { in_off: u32, res_off: u32, out_off: u32, w1_off: u32, w2_off: u32, out_half: u32, eps1: f32, eps2: f32 }
#[repr(C)] struct GemmArgs { w_lo: u32, w_hi: u32, row_bytes: u32, ty: u32, in_off: u32, out_off: u32, rows: u32, cols: u32, m_total: u32 }
#[repr(C)] struct QkRopeBatchArgs {
    q_off: u32, k_off: u32, v_off: u32, qn_off: u32, kn_off: u32, qh_off: u32,
    kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, kv_stride: u32, pos0: u32, is_swa: u32, m_stride: u32,
    rope_theta: f32, eps: f32, scale: f32,
    tree_mode: u32,
    tree_depth: [u32; 16],
}
#[repr(C)] struct SdpaBatchArgs {
    q_off: u32, gate_off: u32, out_off: u32,
    kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, kv_stride: u32, pos0: u32, is_swa: u32, scale: f32,
    tree_mode: u32, out_half: u32,
    tree_depth: [u32; 16],
    tree_mask: [u32; 16],
}
#[repr(C)] struct SdpaSplitArgs {
    q_off: u32, gate_off: u32, out_off: u32, scratch_off: u32,
    kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, kv_stride: u32, pos: u32, is_swa: u32, scale: f32,
}
#[repr(C)] struct SdpaGqaArgs {
    q_off: u32, gate_off: u32, out_off: u32, scratch_off: u32,
    kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, kv_stride: u32, pos0: u32, m_tokens: u32, n_splits: u32, is_swa: u32, m_stride: u32, scale: f32,
    tree_mode: u32,
    tree_depth: [u32; 16],
    tree_mask: [u32; 16],
    worker_steps: [u32; 64],
}
#[repr(C)] #[derive(Clone, Copy)] struct CompactKvLayer {
    kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, kv_stride: u32, is_swa: u32,
}
#[repr(C)] struct CompactKvArgs {
    pos0: u32, commit_n: u32, n_layers: u32,
    path: [u32; 16],
    layers: [CompactKvLayer; 64],
}
#[repr(C)] struct SwigluArgs { gate_off: u32, up_off: u32, out_off: u32, n: u32, out_half: u32 }
#[repr(C)] struct CopyTapArgs { src_off: u32, m_tokens: u32, tap_idx: u32, n_taps: u32 }
#[repr(C)] struct LmHeadArgs { w_lo: u32, w_hi: u32, row_bytes: u32, ty: u32, in_off: u32, rows: u32, cols: u32, m_out: u32, logit_scale: f32, softcap: f32 }
#[repr(C)] struct SoftcapArgs { n: u32, logit_scale: f32, softcap: f32 }
#[repr(C)] struct CastArgs { in_off: u32, out_off: u32, n: u32 }
#[repr(C)] struct SwarmQkArgs {
    q_off: u32, k_off: u32, v_off: u32, qn_off: u32, kn_off: u32, qh_off: u32,
    swarm_off_lo: u32, swarm_off_hi: u32,
    spec_off_lo: u32, spec_off_hi: u32,
    prefix_len: u32, layer_tail: u32, layer_stride: u32, m_stride: u32, is_swa: u32, tree_k: u32,
    rope_theta: f32, eps: f32, scale: f32,
    slot_ids: [u32; 64],
    worker_steps: [u32; 64],
    tree_depth: [u32; 64],
}
#[repr(C)] struct SwarmSdpaArgs {
    q_off: u32, gate_off: u32, out_off: u32, scratch_off: u32,
    qh_off: u32, tail_scratch_off: u32,
    kv_off_lo: u32, kv_off_hi: u32,
    swarm_off_lo: u32, swarm_off_hi: u32,
    spec_off_lo: u32, spec_off_hi: u32,
    kv_cap: u32, kv_stride: u32, prefix_len: u32, layer_tail: u32, layer_stride: u32,
    n_splits: u32, n_tail_splits: u32, m_stride: u32, is_swa: u32, out_half: u32, tree_k: u32,
    scale: f32,
    slot_ids: [u32; 64],
    worker_steps: [u32; 64],
    tree_depth: [u32; 64],
    tree_mask: [u32; 64],
}
#[repr(C)] #[derive(Clone, Copy)] struct CommitSwarmLayer {
    swarm_off_lo: u32, swarm_off_hi: u32, layer_tail: u32, layer_stride: u32, is_swa: u32,
}
#[repr(C)] struct CommitSwarmArgs {
    n_commit: u32, n_layers: u32,
    src_rows: [u32; 64],
    dst_slots: [u32; 64],
    dst_steps: [u32; 64],
    layers: [CommitSwarmLayer; 64],
}

/// Elastic shared-prefix multi-worker swarm state (up to `MAX_BATCH = 64` parallel Muse-30B workers!).
pub struct SwarmState {
    pub kv_buf: Buf,
    pub logits_buf: Buf,
    pub max_workers: usize,
    pub active_m: usize,
    pub max_tail: usize,
    pub global_cap: usize,
    pub layer_tail: Vec<usize>,
    pub layer_kv_off_halves: Vec<u64>,
    pub kv_bytes: usize,
    pub prefix_len: usize,
    pub worker_steps: Vec<usize>,
    pub n_vocab: usize,
}
impl SwarmState {
    pub fn logits_slot(&self, active_idx: usize) -> &[f32] {
        assert!(active_idx < self.active_m);
        unsafe {
            let ptr = self.logits_buf.contents().as_ptr() as *const f32;
            std::slice::from_raw_parts(ptr.add(active_idx * self.n_vocab), self.n_vocab)
        }
    }
    pub fn argmax_worker(&self, active_idx: usize) -> (u32, f32) {
        let l = self.logits_slot(active_idx);
        let mut bi = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in l.iter().enumerate() {
            if v > bv { bv = v; bi = i; }
        }
        (bi as u32, bv)
    }
}

#[derive(Clone, Copy)]
pub struct WRef { pub off: u64, pub row_bytes: u32, pub ty: u32, pub rows: u32, pub cols: u32 }
impl WRef {
    fn from_checked(t: &Tensor, role: &str, allowed: &[u32], exp_cols: usize, exp_rows: Option<usize>) -> Self {
        assert!(
            allowed.contains(&t.ty),
            "unsupported tensor type {} ({}) for {role} ({})",
            type_name(t.ty), t.ty, t.name
        );
        assert!(t.ne.len() >= 2, "tensor {} ({role}) expected >=2 dims, got {:?}", t.name, t.ne);
        let cols = t.ne[0] as usize;
        let rows = t.ne[1] as usize;
        assert_eq!(cols, exp_cols, "tensor {} ({role}) cols {cols} != expected {exp_cols}", t.name);
        if let Some(er) = exp_rows {
            assert_eq!(rows, er, "tensor {} ({role}) rows {rows} != expected {er}", t.name);
        }
        let (_bs, be) = type_block(t.ty);
        assert_eq!(cols % be, 0, "tensor {} ({role}) cols {cols} not divisible by block size {be}", t.name);
        let rb = t.row_bytes();
        assert!(rb <= u32::MAX as u64 && rows <= u32::MAX as usize && cols <= u32::MAX as usize);
        Self { off: t.file_off, row_bytes: rb as u32, ty: t.ty, rows: rows as u32, cols: cols as u32 }
    }
    pub fn lo(self) -> u32 { self.off as u32 }
    pub fn hi(self) -> u32 { (self.off >> 32) as u32 }
}

struct Layer {
    is_swa: bool,
    kv_off_halves: u64,
    kv_cap: u32,
    kv_stride: u32,
    attn_norm_off: u32,
    post_attn_norm_off: u32,
    q_norm_off: u32,
    k_norm_off: u32,
    ffn_norm_off: u32,
    post_ffn_norm_off: u32,
    wq: WRef,
    wk: WRef,
    wv: WRef,
    wgate: WRef,
    wo: WRef,
    ffn_gate: WRef,
    ffn_up: WRef,
    ffn_down: WRef,
}

// Batched activation arena offsets (sized for MAX_BATCH = 16 tokens in f32 elements)
const A_H: u32 = 0;                                         // [MAX_BATCH * E]
const A_NORM: u32 = A_H + (MAX_BATCH * E) as u32;           // [MAX_BATCH * E]
const A_Q: u32 = A_NORM + (MAX_BATCH * E) as u32;           // [MAX_BATCH * Q_DIM]
const A_K: u32 = A_Q + (MAX_BATCH * Q_DIM) as u32;          // [MAX_BATCH * KV_DIM]
const A_V: u32 = A_K + (MAX_BATCH * KV_DIM) as u32;         // [MAX_BATCH * KV_DIM]
const A_GATE: u32 = A_V + (MAX_BATCH * KV_DIM) as u32;      // [MAX_BATCH * Q_DIM]
const A_SDPA: u32 = A_GATE + (MAX_BATCH * Q_DIM) as u32;    // [MAX_BATCH * Q_DIM]
const A_TMP: u32 = A_SDPA + (MAX_BATCH * Q_DIM) as u32;     // [MAX_BATCH * E]
const A_FFG: u32 = A_TMP + (MAX_BATCH * E) as u32;          // [MAX_BATCH * FF]
const A_FFU: u32 = A_FFG + (MAX_BATCH * FF) as u32;         // [MAX_BATCH * FF]
const A_SPLIT: u32 = A_FFU + (MAX_BATCH * FF) as u32;       // aligned scratch for Split-K (HD+4) & GQA-FA
const A_HALF: u32 = A_SPLIT + ((MAX_BATCH / 2) * NKV * SPLITS * 32 * (HD + 4)) as u32; // half scratch for native FP16xFP16 matmul2d
const A_QH: u32 = A_HALF + ((MAX_BATCH * FF) / 2) as u32;                               // [NKV, MAX_BATCH, 16, HD] pre-scaled half Q for 8 KiB GQA-FA!
const A_TOTAL: usize = (A_QH + ((MAX_BATCH * Q_DIM) / 2) as u32) as usize;

#[derive(Default)]
pub struct MusePromptCheckpoint {
    pub pos: usize,
    pub max_written_pos: usize,
    pub swa_valid_from: usize,
    swa_kv: Option<Buf>,
}

impl MusePromptCheckpoint {
    pub fn is_valid(&self) -> bool {
        self.swa_kv.is_some() && self.pos > 0
    }
    pub fn has_buf(&self) -> bool {
        self.swa_kv.is_some()
    }
    pub fn clear(&mut self) {
        self.pos = 0;
        self.max_written_pos = 0;
        self.swa_valid_from = 0;
    }
    pub(crate) fn install_prepared(&mut self, buf: Buf, pos: usize, swa_valid_from: usize) {
        self.swa_kv = Some(buf);
        self.pos = pos;
        self.max_written_pos = pos;
        self.swa_valid_from = swa_valid_from;
    }
    pub(crate) fn take_buf(&mut self) -> Option<Buf> {
        self.clear();
        self.swa_kv.take()
    }
    pub fn can_rewind(&self, new_pos: usize) -> bool {
        if self.swa_kv.is_none() || new_pos == 0 || new_pos > self.pos { return false; }
        let oldest_req = new_pos.saturating_sub(SWA - 1);
        let oldest_kept = self.max_written_pos.saturating_sub(SWA_CAP).max(self.swa_valid_from);
        oldest_req >= oldest_kept
    }
}

pub struct MuseEngine {
    // Drop safety: Metal buffers referencing mmap MUST drop before `gguf` unmaps it!
    pub w_buf: Buf,
    pb_buf: Buf,
    a_buf: Buf,
    kv_buf: Buf,
    logits_buf: Buf,
    toks_buf: Buf,
    pub tap_buf: Buf,
    spec_kv_buf: Buf,
    pub gpu: Gpu,
    pub gguf: Gguf,
    p_embed: Pso,
    p_rmsnorm: Pso,
    p_rmsnorm_pair: Pso,
    p_gemm: Pso,
    p_gemm_q8: Pso,
    p_gemm_q5: Pso,
    p_gemm_q4k: Pso,
    p_gemm_bf16: Pso,
    p_gemm64_q8: Pso,
    p_gemm64_q5: Pso,
    p_gemm64_q4k: Pso,
    p_gemm64_bf16: Pso,
    p_qk_rope_kv: Pso,
    p_sdpa_gated: Pso,
    p_sdpa_splitk: Pso,
    p_sdpa_reduce: Pso,
    p_sdpa_gqa_splitk: Pso,
    p_sdpa_gqa_reduce: Pso,
    p_swiglu: Pso,
    p_copy_tap: Pso,
    p_lm_head: Pso,
    p_lm_q8: Pso,
    p_lm_q4k: Pso,
    p_lm_bf16: Pso,
    p_lm64_q8: Pso,
    p_lm64_q4k: Pso,
    p_lm64_bf16: Pso,
    p_softcap: Pso,
    p_cast_f16: Pso,
    p_compact_kv: Pso,
    p_qk_rope_swarm: Pso,
    p_sdpa_swarm: Pso,
    p_sdpa_swarm_tail_splitk: Pso,
    p_sdpa_swarm_reduce: Pso,
    p_commit_swarm_tree_kv: Pso,
    layers: Vec<Layer>,
    pub emb: WRef,
    pub out_w: WRef,
    out_norm_off: u32,
    pub n_vocab: usize,
    pub max_ctx: usize,
    pub global_kv_cap: usize,
    pub kv_bytes: usize,
    pub pos: usize,
    pub max_written_pos: usize,
    pub swa_valid_from: usize,
    valid_logits: usize,
    valid_taps: usize,
    pub(crate) fail_kv_grow: bool,
    pub(crate) fail_swarm_grow: bool,
    pub(crate) fail_ckpt_alloc: bool,
    pub(crate) model_sha256: Option<[u8; 32]>,
    rms_eps: f32,
    post_norm_eps: f32,
    rope_theta: f32,
    logit_scale: f32,
    softcap: f32,
}

impl MuseEngine {
    /// Load Muse-Glimmer-1.5 at its full native GGUF `context_length` (lazy shared KV, zero artificial cap!).
    pub fn load(path: &str) -> std::io::Result<Self> {
        let t0 = Instant::now();
        let gguf = Gguf::open(path)?;
        let max_ctx = gguf.u("muse-glimmer.context_length") as usize;
        let n_layer = gguf.u("muse-glimmer.block_count") as usize;
        let emb_len = gguf.u("muse-glimmer.embedding_length") as usize;
        let ff_len = gguf.u("muse-glimmer.feed_forward_length") as usize;
        assert_eq!((emb_len, ff_len), (E, FF), "unexpected Muse-Glimmer dims");

        let rms_eps = gguf.f("muse-glimmer.attention.layer_norm_rms_epsilon") as f32;
        let post_norm_eps = 1e-8f32;
        let rope_theta = gguf.f("muse-glimmer.rope.freq_base") as f32;
        let logit_scale = gguf.f("muse-glimmer.logit_scale") as f32;
        let softcap = gguf.kv.get("muse-glimmer.final_logit_softcapping")
            .and_then(|v| match v { Value::F(f) => Some(*f as f32), _ => None })
            .unwrap_or(30.0);

        let swa_pattern: Vec<bool> = match gguf.kv.get("muse-glimmer.attention.sliding_window_pattern") {
            Some(Value::AB(v)) if v.len() == n_layer => v.clone(),
            _ => (0..n_layer).map(|i| i % 4 != 3).collect(),
        };

        let emb_t = gguf.tensor("token_embd.weight");
        let out_t = gguf.tensor("output.weight");
        let n_vocab = out_t.ne[1] as usize;
        assert_eq!(emb_t.ne[1] as usize, n_vocab, "embed vocab != output vocab");

        const EMB_TYPES: &[u32] = &[T_Q8_0, T_Q4_K, T_BF16, T_F16];
        const GEMM_TYPES: &[u32] = &[T_Q8_0, T_Q5_0, T_Q4_K, T_BF16];
        const HEAD_TYPES: &[u32] = &[T_Q8_0, T_Q4_K, T_BF16];
        let emb = WRef::from_checked(emb_t, "token_embd", EMB_TYPES, E, Some(n_vocab));
        let out_w = WRef::from_checked(out_t, "lm_head", HEAD_TYPES, E, Some(n_vocab));

        let mut pb: Vec<u8> = Vec::new();
        let mut push_norm = |name: &str, exp_len: usize| -> u32 {
            let off = pb.len() as u32;
            let t = gguf.tensor(name);
            assert_eq!(t.ty, T_F32, "norm tensor {name} must be F32");
            assert_eq!(t.ne[0] as usize, exp_len, "norm tensor {name} len {} != {exp_len}", t.ne[0]);
            pb.extend_from_slice(gguf.bytes(t));
            off
        };

        let out_norm_off = push_norm("output_norm.weight", E);
        let global_kv_cap = INITIAL_GLOBAL_KV_CAP.min(max_ctx).max(1);
        let mut layers = Vec::with_capacity(n_layer);
        let mut kv_off_halves: u64 = 0;

        for il in 0..n_layer {
            let is_swa = swa_pattern[il];
            // Pad EVERY KV slab by +64 slots (SWA mirrors [0..64) at [kv_cap..kv_cap+64)) so static FA_C=64 tensor loads never wrap or OOB!
            // Global NoPE layers start at `global_kv_cap` (8K -> ~0.20 GiB) and grow dynamically on demand up to native `max_ctx` (1M)!
            let kv_cap = if is_swa { SWA_CAP } else { global_kv_cap };
            let kv_stride = kv_cap + 64;
            let layer = Layer {
                is_swa,
                kv_off_halves,
                kv_cap: kv_cap as u32,
                kv_stride: kv_stride as u32,
                attn_norm_off: push_norm(&format!("blk.{il}.attn_norm.weight"), E),
                post_attn_norm_off: push_norm(&format!("blk.{il}.post_attention_norm.weight"), E),
                q_norm_off: push_norm(&format!("blk.{il}.attn_q_norm.weight"), HD),
                k_norm_off: push_norm(&format!("blk.{il}.attn_k_norm.weight"), HD),
                ffn_norm_off: push_norm(&format!("blk.{il}.ffn_norm.weight"), E),
                post_ffn_norm_off: push_norm(&format!("blk.{il}.post_ffw_norm.weight"), E),
                wq: WRef::from_checked(gguf.tensor(&format!("blk.{il}.attn_q.weight")), "wq", GEMM_TYPES, E, Some(Q_DIM)),
                wk: WRef::from_checked(gguf.tensor(&format!("blk.{il}.attn_k.weight")), "wk", GEMM_TYPES, E, Some(KV_DIM)),
                wv: WRef::from_checked(gguf.tensor(&format!("blk.{il}.attn_v.weight")), "wv", GEMM_TYPES, E, Some(KV_DIM)),
                wgate: WRef::from_checked(gguf.tensor(&format!("blk.{il}.attn_gate.weight")), "wgate", GEMM_TYPES, E, Some(Q_DIM)),
                wo: WRef::from_checked(gguf.tensor(&format!("blk.{il}.attn_output.weight")), "wo", GEMM_TYPES, Q_DIM, Some(E)),
                ffn_gate: WRef::from_checked(gguf.tensor(&format!("blk.{il}.ffn_gate.weight")), "ffn_gate", GEMM_TYPES, E, Some(FF)),
                ffn_up: WRef::from_checked(gguf.tensor(&format!("blk.{il}.ffn_up.weight")), "ffn_up", GEMM_TYPES, E, Some(FF)),
                ffn_down: WRef::from_checked(gguf.tensor(&format!("blk.{il}.ffn_down.weight")), "ffn_down", GEMM_TYPES, FF, Some(E)),
            };
            kv_off_halves += 2u64 * (kv_stride as u64) * (KV_DIM as u64);
            layers.push(layer);
        }

        let gpu = Gpu::new(KERNEL_SRC, KERNELS);
        let w_buf = gpu.buffer_nocopy(gguf.map, gguf.map_len);
        let pb_buf = gpu.buffer_with(&pb);
        let a_buf = gpu.buffer(A_TOTAL * 4);
        let kv_bytes = (kv_off_halves as usize) * 2;
        let kv_buf = gpu.buffer(kv_bytes);
        let logits_buf = gpu.buffer(MAX_VERIFY * n_vocab * 4);
        let toks_buf = gpu.buffer(MAX_BATCH * 4);
        let tap_buf = gpu.buffer(DFLASH_TAPS.len() * MAX_BATCH * E * 4);
        let spec_kv_buf = gpu.buffer(n_layer * 2 * MAX_BATCH * KV_DIM * 2);
        // Pin ONLY fixed resident buffers (NEVER lazy 13.1 GiB 1M kv_buf!)
        gpu.set_resident(&[&w_buf, &pb_buf, &a_buf, &logits_buf, &toks_buf, &tap_buf, &spec_kv_buf]);

        let p_embed = gpu.pso("k_embed_batch");
        let p_rmsnorm = gpu.pso("k_rmsnorm_batch");
        let p_rmsnorm_pair = gpu.pso("k_rmsnorm_res_pair");
        let p_gemm = gpu.pso("k_gemm");
        let p_gemm_q8 = gpu.pso("k_gemm_mt_q8_0");
        let p_gemm_q5 = gpu.pso("k_gemm_mt_q5_0");
        let p_gemm_q4k = gpu.pso("k_gemm_mt_q4k");
        let p_gemm_bf16 = gpu.pso("k_gemm_mt_bf16");
        let p_gemm64_q8 = gpu.pso("k_gemm_mt64_q8_0");
        let p_gemm64_q5 = gpu.pso("k_gemm_mt64_q5_0");
        let p_gemm64_q4k = gpu.pso("k_gemm_mt64_q4k");
        let p_gemm64_bf16 = gpu.pso("k_gemm_mt64_bf16");
        let p_qk_rope_kv = gpu.pso("k_qk_rope_kv_batch");
        let p_sdpa_gated = gpu.pso("k_sdpa_gated_batch");
        let p_sdpa_splitk = gpu.pso("k_sdpa_splitk");
        let p_sdpa_reduce = gpu.pso("k_sdpa_reduce_gated");
        let p_sdpa_gqa_splitk = gpu.pso("k_sdpa_gqa_splitk");
        let p_sdpa_gqa_reduce = gpu.pso("k_sdpa_gqa_reduce");
        let p_swiglu = gpu.pso("k_swiglu");
        let p_copy_tap = gpu.pso("k_copy_tap");
        let p_lm_head = gpu.pso("k_lm_head_batch");
        let p_lm_q8 = gpu.pso("k_lm_head_mt_q8_0");
        let p_lm_q4k = gpu.pso("k_lm_head_mt_q4k");
        let p_lm_bf16 = gpu.pso("k_lm_head_mt_bf16");
        let p_lm64_q8 = gpu.pso("k_lm_head_mt64_q8_0");
        let p_lm64_q4k = gpu.pso("k_lm_head_mt64_q4k");
        let p_lm64_bf16 = gpu.pso("k_lm_head_mt64_bf16");
        let p_softcap = gpu.pso("k_logits_softcap");
        let p_cast_f16 = gpu.pso("k_f32_to_f16");
        let p_compact_kv = gpu.pso("k_compact_tree_kv");
        let p_qk_rope_swarm = gpu.pso("k_qk_rope_kv_swarm");
        let p_sdpa_swarm = gpu.pso("k_sdpa_swarm");
        let p_sdpa_swarm_tail_splitk = gpu.pso("k_sdpa_swarm_tail_splitk");
        let p_sdpa_swarm_reduce = gpu.pso("k_sdpa_swarm_reduce");
        let p_commit_swarm_tree_kv = gpu.pso("k_commit_swarm_tree_kv");

        let n_global = layers.iter().filter(|l| !l.is_swa).count();
        eprintln!(
            "[muse-metal v6.6] loaded {} ({:.2} GiB mmap, {} layers: {} SWA-{}(cap={}) + {} Global NoPE, KV {:.2} GiB @ cap={} / max_ctx={}, GPU alloc={:.2}/{:.2} GiB) in {:.1}ms",
            path,
            gguf.file_len as f64 / (1024.0 * 1024.0 * 1024.0),
            n_layer,
            n_layer - n_global,
            SWA,
            SWA_CAP,
            n_global,
            kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            global_kv_cap,
            max_ctx,
            gpu.current_allocated_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            gpu.recommended_working_set_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1000.0
        );

        Ok(Self {
            w_buf, pb_buf, a_buf, kv_buf, logits_buf, toks_buf, tap_buf, spec_kv_buf, gpu, gguf,
            p_embed, p_rmsnorm, p_rmsnorm_pair, p_gemm, p_gemm_q8, p_gemm_q5, p_gemm_q4k, p_gemm_bf16,
            p_gemm64_q8, p_gemm64_q5, p_gemm64_q4k, p_gemm64_bf16,
            p_qk_rope_kv, p_sdpa_gated, p_sdpa_splitk, p_sdpa_reduce, p_sdpa_gqa_splitk, p_sdpa_gqa_reduce,
            p_swiglu, p_copy_tap, p_lm_head, p_lm_q8, p_lm_q4k, p_lm_bf16, p_lm64_q8, p_lm64_q4k, p_lm64_bf16, p_softcap, p_cast_f16, p_compact_kv,
            p_qk_rope_swarm, p_sdpa_swarm, p_sdpa_swarm_tail_splitk, p_sdpa_swarm_reduce, p_commit_swarm_tree_kv,
            layers, emb, out_w, out_norm_off, n_vocab, max_ctx, global_kv_cap, kv_bytes, pos: 0,
            max_written_pos: 0, swa_valid_from: 0, valid_logits: 0, valid_taps: 0,
            fail_kv_grow: false, fail_swarm_grow: false, fail_ckpt_alloc: false, model_sha256: None,
            rms_eps, post_norm_eps, rope_theta, logit_scale, softcap,
        })
    }

    pub fn next_global_kv_cap(needed_tokens: usize, max_ctx: usize) -> usize {
        let floor = INITIAL_GLOBAL_KV_CAP.min(max_ctx).max(1);
        if needed_tokens <= floor {
            return floor;
        }
        let target = if needed_tokens <= 65_536 {
            needed_tokens.next_power_of_two()
        } else {
            needed_tokens.div_ceil(GLOBAL_KV_STEP) * GLOBAL_KV_STEP
        };
        target.min(max_ctx)
    }

    pub(crate) fn kv_layout_for(&self, global_cap: usize) -> (Vec<(u64, u32, u32)>, usize) {
        let mut meta = Vec::with_capacity(self.layers.len());
        let mut off_halves: u64 = 0;
        for l in &self.layers {
            let kv_cap = if l.is_swa { SWA_CAP } else { global_cap };
            let kv_stride = kv_cap + 64;
            meta.push((off_halves, kv_cap as u32, kv_stride as u32));
            off_halves += 2u64 * (kv_stride as u64) * (KV_DIM as u64);
        }
        (meta, (off_halves as usize) * 2)
    }

    fn try_resize_kv(&mut self, new_cap: usize) -> bool {
        let floor = INITIAL_GLOBAL_KV_CAP.min(self.max_ctx).max(1);
        if new_cap < floor || new_cap > self.max_ctx || new_cap < self.pos || new_cap < self.max_written_pos {
            return false;
        }
        if new_cap == self.global_kv_cap {
            return true;
        }
        let (new_meta, new_bytes) = self.kv_layout_for(new_cap);
        let Some(new_buf) = self.gpu.try_buffer_replacing(new_bytes, self.kv_bytes) else {
            return false;
        };
        if self.max_written_pos > 0 {
            let copy_global = self.max_written_pos.min(self.global_kv_cap);
            unsafe {
                let src_ptr = self.kv_buf.contents().as_ptr() as *const u16;
                let dst_ptr = new_buf.contents().as_ptr() as *mut u16;
                for (il, l) in self.layers.iter().enumerate() {
                    let (dst_off, _dst_cap, dst_stride) = new_meta[il];
                    let old_base = l.kv_off_halves as usize;
                    let dst_base = dst_off as usize;
                    if l.is_swa {
                        let n_h = 2 * (l.kv_stride as usize) * KV_DIM;
                        std::ptr::copy_nonoverlapping(src_ptr.add(old_base), dst_ptr.add(dst_base), n_h);
                    } else if copy_global > 0 {
                        let valid_h = copy_global * KV_DIM;
                        let old_slab = (l.kv_stride as usize) * KV_DIM;
                        let dst_slab = (dst_stride as usize) * KV_DIM;
                        std::ptr::copy_nonoverlapping(src_ptr.add(old_base), dst_ptr.add(dst_base), valid_h);
                        std::ptr::copy_nonoverlapping(
                            src_ptr.add(old_base + old_slab),
                            dst_ptr.add(dst_base + dst_slab),
                            valid_h,
                        );
                    }
                }
            }
        }
        for (il, l) in self.layers.iter_mut().enumerate() {
            let (off, cap, stride) = new_meta[il];
            l.kv_off_halves = off;
            l.kv_cap = cap;
            l.kv_stride = stride;
        }
        self.kv_buf = new_buf;
        self.global_kv_cap = new_cap;
        self.kv_bytes = new_bytes;
        true
    }

    /// Dynamically grow `self.kv_buf` to fit at least `needed_tokens` Global NoPE positions (up to native `max_ctx`).
    pub fn try_grow_kv(&mut self, needed_tokens: usize) -> bool {
        if needed_tokens > self.max_ctx {
            return false;
        }
        if needed_tokens <= self.global_kv_cap {
            return true;
        }
        if self.fail_kv_grow {
            return false;
        }
        let new_cap = Self::next_global_kv_cap(needed_tokens, self.max_ctx);
        self.try_resize_kv(new_cap)
    }

    /// Reclaim unused Global NoPE headroom in `self.kv_buf` while preserving all live KV `[0..max_written_pos)`.
    pub fn try_shrink_kv_to(&mut self, min_tokens: usize) -> bool {
        let req = min_tokens.max(self.pos).max(self.max_written_pos);
        if req > self.max_ctx {
            return false;
        }
        let new_cap = Self::next_global_kv_cap(req, self.max_ctx);
        if new_cap >= self.global_kv_cap {
            return true;
        }
        self.try_resize_kv(new_cap)
    }

    /// Transactional cold-reset preflight: allocates a replacement KV buffer sized for `needed_tokens`
    /// BEFORE discarding existing KV state! If allocation fails, existing live engine state is untouched.
    pub fn try_prepare_fresh_kv(&mut self, needed_tokens: usize) -> bool {
        if needed_tokens > self.max_ctx {
            return false;
        }
        let target_cap = Self::next_global_kv_cap(needed_tokens, self.max_ctx);
        if target_cap > self.global_kv_cap {
            if self.fail_kv_grow {
                return false;
            }
            let (new_meta, new_bytes) = self.kv_layout_for(target_cap);
            let Some(new_buf) = self.gpu.try_buffer_replacing(new_bytes, self.kv_bytes) else {
                return false;
            };
            for (il, l) in self.layers.iter_mut().enumerate() {
                let (off, cap, stride) = new_meta[il];
                l.kv_off_halves = off;
                l.kv_cap = cap;
                l.kv_stride = stride;
            }
            self.kv_buf = new_buf;
            self.global_kv_cap = target_cap;
            self.kv_bytes = new_bytes;
            self.reset();
            true
        } else {
            // Existing buffer already holds `needed_tokens`: reset cleanly, then best-effort shrink headroom.
            self.reset();
            let _ = self.try_shrink_kv_to(needed_tokens);
            true
        }
    }

    pub fn swa_ckpt_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| l.is_swa)
            .map(|l| 2 * (l.kv_stride as usize) * KV_DIM * 2)
            .sum()
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.max_written_pos = 0;
        self.swa_valid_from = 0;
        self.valid_logits = 0;
        self.valid_taps = 0;
    }

    #[inline]
    pub fn swa_oldest_kept(&self) -> usize {
        self.max_written_pos.saturating_sub(SWA_CAP).max(self.swa_valid_from)
    }

    pub fn can_rewind(&self, new_pos: usize) -> bool {
        if new_pos > self.pos { return false; }
        let oldest_req = new_pos.saturating_sub(SWA - 1);
        let oldest_kept = self.swa_oldest_kept();
        oldest_req >= oldest_kept
    }

    pub fn rewind(&mut self, new_pos: usize) {
        assert!(new_pos <= self.pos, "rewind target {new_pos} > pos {}", self.pos);
        let oldest_req = new_pos.saturating_sub(SWA - 1);
        let oldest_kept = self.swa_oldest_kept();
        assert!(
            oldest_req >= oldest_kept,
            "unsafe SWA rewind to {new_pos}: oldest required {oldest_req} < oldest kept {oldest_kept} (max_written={}, swa_valid_from={})",
            self.max_written_pos,
            self.swa_valid_from
        );
        self.pos = new_pos;
        self.valid_logits = 0;
    }

    /// Fallible GPU-blitted Turn-Start Checkpoint of the 39 SWA-2048 ring slabs (~99.94 MiB, ~0.2ms blit!).
    /// The 13 Global NoPE layers are linear [0..pos) and never overwrite positions < ckpt.pos during generation.
    pub fn try_save_checkpoint(&self, ckpt: &mut MusePromptCheckpoint) -> bool {
        let total_bytes = self.swa_ckpt_bytes();
        if ckpt.swa_kv.is_none() {
            if self.fail_ckpt_alloc {
                return false;
            }
            let Some(buf) = self.gpu.try_buffer(total_bytes) else { return false; };
            ckpt.swa_kv = Some(buf);
        }
        let dst = ckpt.swa_kv.as_ref().unwrap();
        let mut copies = Vec::with_capacity(self.layers.len());
        let mut dst_off = 0usize;
        for l in &self.layers {
            if l.is_swa {
                let src_off = (l.kv_off_halves as usize) * 2;
                let sz = 2 * (l.kv_stride as usize) * KV_DIM * 2;
                copies.push((&self.kv_buf, src_off, dst, dst_off, sz));
                dst_off += sz;
            }
        }
        self.gpu.blit_copies(&copies, "muse_save_ckpt");
        ckpt.pos = self.pos;
        ckpt.max_written_pos = self.max_written_pos;
        ckpt.swa_valid_from = self.swa_valid_from;
        true
    }

    pub fn save_checkpoint(&self, ckpt: &mut MusePromptCheckpoint) {
        assert!(self.try_save_checkpoint(ckpt), "failed to allocate SWA checkpoint buffer");
    }

    pub fn restore_checkpoint(&mut self, ckpt: &MusePromptCheckpoint) {
        assert!(ckpt.pos <= self.pos, "cannot restore checkpoint pos {} > live pos {}", ckpt.pos, self.pos);
        let src = ckpt.swa_kv.as_ref().expect("empty MusePromptCheckpoint");
        let mut copies = Vec::with_capacity(self.layers.len());
        let mut src_off = 0usize;
        for l in &self.layers {
            if l.is_swa {
                let dst_off = (l.kv_off_halves as usize) * 2;
                let sz = 2 * (l.kv_stride as usize) * KV_DIM * 2;
                copies.push((src, src_off, &self.kv_buf, dst_off, sz));
                src_off += sz;
            }
        }
        self.gpu.blit_copies(&copies, "muse_restore_ckpt");
        self.pos = ckpt.pos;
        self.max_written_pos = ckpt.max_written_pos;
        self.swa_valid_from = ckpt.swa_valid_from;
        self.valid_logits = 0;
        self.valid_taps = 0;
    }

    pub(crate) fn kv_buf_ref(&self) -> &Buf {
        &self.kv_buf
    }

    pub(crate) fn layer_kv_info(&self) -> Vec<(bool, u64, u32, u32)> {
        self.layers.iter().map(|l| (l.is_swa, l.kv_off_halves, l.kv_cap, l.kv_stride)).collect()
    }

    pub(crate) fn layer_pattern_mask(&self) -> u64 {
        let mut mask = 0u64;
        for (il, l) in self.layers.iter().enumerate() {
            if il < 64 && l.is_swa {
                mask |= 1u64 << il;
            }
        }
        mask
    }

    pub(crate) fn commit_loaded_kv(
        &mut self,
        new_buf: Buf,
        new_cap: usize,
        new_bytes: usize,
        new_meta: Vec<(u64, u32, u32)>,
        pos: usize,
        swa_valid_from: usize,
        logits: Option<&[f32]>,
    ) {
        for (il, l) in self.layers.iter_mut().enumerate() {
            let (off, cap, stride) = new_meta[il];
            l.kv_off_halves = off;
            l.kv_cap = cap;
            l.kv_stride = stride;
        }
        self.kv_buf = new_buf;
        self.global_kv_cap = new_cap;
        self.kv_bytes = new_bytes;
        self.pos = pos;
        self.max_written_pos = pos;
        self.swa_valid_from = swa_valid_from;
        self.valid_taps = 0;
        if let Some(ls) = logits {
            self.install_logits(ls);
        } else {
            self.valid_logits = 0;
        }
    }

    pub fn has_valid_logits(&self) -> bool {
        self.valid_logits >= 1
    }

    pub fn install_logits(&mut self, logits: &[f32]) {
        assert_eq!(logits.len(), self.n_vocab, "install_logits len {} != n_vocab {}", logits.len(), self.n_vocab);
        unsafe {
            let dst = self.logits_buf.contents().as_ptr() as *mut f32;
            std::ptr::copy_nonoverlapping(logits.as_ptr(), dst, self.n_vocab);
        }
        self.valid_logits = 1;
    }

    #[inline]
    fn cast_to_half(&self, enc: &Enc, in_off: u32, n: usize) {
        enc.pso(&self.p_cast_f16);
        enc.bytes(&CastArgs { in_off, out_off: A_HALF, n: n as u32 }, 5);
        enc.dispatch(((n / 4).div_ceil(256), 1, 1), 256);
        enc.barrier();
    }

    fn dispatch_gemm(&self, enc: &Enc, w: WRef, in_off: u32, out_off: u32, m: usize) {
        let eff_in = if m == 1 { in_off } else { A_HALF };
        enc.bytes(&GemmArgs {
            w_lo: w.lo(), w_hi: w.hi(), row_bytes: w.row_bytes, ty: w.ty,
            in_off: eff_in, out_off, rows: w.rows, cols: w.cols, m_total: m as u32,
        }, 5);
        if m == 1 {
            enc.pso(&self.p_gemm);
            enc.dispatch(((w.rows as usize).div_ceil(16), 1, 1), 128);
        } else if m > 16 {
            let pso = match w.ty {
                T_Q8_0 => &self.p_gemm64_q8,
                T_Q5_0 => &self.p_gemm64_q5,
                T_Q4_K => &self.p_gemm64_q4k,
                _ => &self.p_gemm64_bf16,
            };
            enc.pso(pso);
            enc.dispatch(((w.rows as usize).div_ceil(32), m.div_ceil(64), 1), 128);
        } else {
            let pso = match w.ty {
                T_Q8_0 => &self.p_gemm_q8,
                T_Q5_0 => &self.p_gemm_q5,
                T_Q4_K => &self.p_gemm_q4k,
                _ => &self.p_gemm_bf16,
            };
            enc.pso(pso);
            enc.dispatch(((w.rows as usize).div_ceil(32), m.div_ceil(16), 1), 128);
        }
    }

    pub fn forward_batch(&mut self, tokens: &[u32], logits_mode: u8, capture_taps: bool) {
        self.forward_batch_opts(tokens, logits_mode, capture_taps, None);
    }

    pub fn forward_batch_opts(&mut self, tokens: &[u32], logits_mode: u8, capture_taps: bool, force_splitk: Option<bool>) {
        self.forward_batch_impl(tokens, logits_mode, capture_taps, force_splitk, None);
    }

    /// Run a speculative verification tree (`1 <= tokens.len() <= MAX_VERIFY`) in ONE Metal 4 command buffer
    /// using exact per-node RoPE depths (`pos0 + tree_depth[m]`) and 16-bit ancestor masks (`tree_mask[m]`).
    pub fn forward_batch_tree(
        &mut self,
        tokens: &[u32],
        tree_depth: &[u32; 16],
        tree_mask: &[u32; 16],
        logits_mode: u8,
        capture_taps: bool,
    ) {
        assert!(tokens.len() <= MAX_VERIFY, "tree batch {} > MAX_VERIFY {}", tokens.len(), MAX_VERIFY);
        self.forward_batch_impl(tokens, logits_mode, capture_taps, None, Some((*tree_depth, *tree_mask)));
    }

    /// Compact a winning tree path `win_path` (strictly increasing indices starting with 0) into contiguous
    /// KV + tap slots `[p0 .. p0 + win_path.len())` and rewind `self.pos` to `p0 + win_path.len()`.
    /// Skips GPU/CPU compaction completely when `win_path` is already `[0, 1, ..., commit_n - 1]`.
    pub fn compact_tree_commit(&mut self, p0: usize, win_path: &[usize]) {
        let commit_n = win_path.len();
        assert!(commit_n >= 1 && commit_n <= MAX_VERIFY && win_path[0] == 0);
        for i in 1..commit_n {
            assert!(win_path[i] > win_path[i - 1] && win_path[i] < MAX_VERIFY);
        }
        let is_contiguous = win_path.iter().enumerate().all(|(i, &p)| i == p);
        if !is_contiguous {
            assert!(self.layers.len() <= 64, "compact_tree_kv supports <= 64 layers");
            let mut path_u32 = [0u32; 16];
            for (i, &p) in win_path.iter().enumerate() { path_u32[i] = p as u32; }
            let mut layer_meta = [CompactKvLayer { kv_off_lo: 0, kv_off_hi: 0, kv_cap: 0, kv_stride: 0, is_swa: 0 }; 64];
            for (il, l) in self.layers.iter().enumerate() {
                layer_meta[il] = CompactKvLayer {
                    kv_off_lo: l.kv_off_halves as u32,
                    kv_off_hi: (l.kv_off_halves >> 32) as u32,
                    kv_cap: l.kv_cap,
                    kv_stride: l.kv_stride,
                    is_swa: u32::from(l.is_swa),
                };
            }
            let cb = self.gpu.cmd();
            let enc = Enc::new(&cb);
            enc.buf(&self.kv_buf, 0, 3);
            enc.pso(&self.p_compact_kv);
            enc.bytes(&CompactKvArgs {
                pos0: p0 as u32,
                commit_n: commit_n as u32,
                n_layers: self.layers.len() as u32,
                path: path_u32,
                layers: layer_meta,
            }, 5);
            enc.dispatch((self.layers.len(), NKV, 1), HD);
            enc.end();
            cb.commit();
            wait_ok(&cb, "compact_tree_kv");

            // Compact token-major `tap_buf` rows (`win_path[i] >= i` guaranteed -> safe in ascending `i` order)
            if self.valid_taps > 0 {
                let row_elems = DFLASH_TAPS.len() * E;
                let base = self.tap_buf.contents().as_ptr() as *mut f32;
                for (i, &src_i) in win_path.iter().enumerate() {
                    assert!(src_i < self.valid_taps);
                    if src_i != i {
                        unsafe {
                            std::ptr::copy(
                                base.add(src_i * row_elems),
                                base.add(i * row_elems),
                                row_elems,
                            );
                        }
                    }
                }
            }
        }
        let last_slot = win_path[commit_n - 1];
        let had_last_logits = last_slot < self.valid_logits;
        if had_last_logits && last_slot != 0 {
            unsafe {
                let base = self.logits_buf.contents().as_ptr() as *mut f32;
                std::ptr::copy_nonoverlapping(base.add(last_slot * self.n_vocab), base, self.n_vocab);
            }
        }
        if self.valid_taps > 0 {
            self.valid_taps = commit_n;
        }
        self.rewind(p0 + commit_n);
        if had_last_logits {
            self.valid_logits = 1;
        }
    }

    fn forward_batch_impl(
        &mut self,
        tokens: &[u32],
        logits_mode: u8,
        capture_taps: bool,
        force_splitk: Option<bool>,
        tree: Option<([u32; 16], [u32; 16])>,
    ) {
        let (tree_mode, tree_depth, tree_mask) = match tree {
            Some((d, msk)) => (1u32, d, msk),
            None => (0u32, [0u32; 16], [0u32; 16]),
        };
        let m = tokens.len();
        assert!(m >= 1 && m <= MAX_BATCH, "batch size {m} out of 1..={MAX_BATCH}");
        assert!(logits_mode <= 2, "invalid logits_mode {logits_mode} (expected 0, 1, or 2)");
        assert!(logits_mode != 2 || m <= MAX_VERIFY, "logits_mode=2 requires m <= {MAX_VERIFY} (got {m})");
        assert!(self.pos + m <= self.max_ctx, "context full ({} + {} > {})", self.pos, m, self.max_ctx);
        assert!(
            self.try_grow_kv(self.pos + m),
            "failed growing KV buffer to {} tokens (cur cap={})",
            self.pos + m,
            self.global_kv_cap
        );
        for &tok in tokens {
            assert!((tok as usize) < self.n_vocab, "token id {tok} >= vocab {}", self.n_vocab);
        }

        unsafe {
            let dst = self.toks_buf.contents().as_ptr() as *mut u32;
            std::ptr::copy_nonoverlapping(tokens.as_ptr(), dst, m);
        }

        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        enc.buf(&self.w_buf, 0, 0);
        enc.buf(&self.pb_buf, 0, 1);
        enc.buf(&self.a_buf, 0, 2);
        enc.buf(&self.kv_buf, 0, 3);
        enc.buf(&self.logits_buf, 0, 4);
        enc.buf(&self.toks_buf, 0, 6);
        enc.buf(&self.tap_buf, 0, 7);

        // 1. Batched embed + unweighted RMSNorm -> initial Layer-0 pre-attention norm
        let (norm_out, norm_mode) = if m > 1 { (A_HALF, 2u32) } else { (A_NORM, 0u32) };
        enc.pso(&self.p_embed);
        enc.bytes(&EmbedBatchArgs {
            emb_lo: self.emb.lo(), emb_hi: self.emb.hi(), row_bytes: self.emb.row_bytes,
            ty: self.emb.ty, out_off: A_H, eps: self.rms_eps,
        }, 5);
        enc.dispatch((m, 1, 1), 256);
        enc.barrier();

        enc.pso(&self.p_rmsnorm);
        enc.bytes(&NormBatchArgs {
            in_off: A_H, out_off: norm_out, res_off: 0, w_off: self.layers[0].attn_norm_off,
            n: E as u32, add_res: norm_mode, eps: self.rms_eps,
        }, 5);
        enc.dispatch((m, 1, 1), 256);
        enc.barrier();

        let scale = 1.0f32 / (HD as f32).sqrt();
        let n_layers = self.layers.len();
        let mut final_norm_fused = false;
        for (il, l) in self.layers.iter().enumerate() {
            // Tap copy runs concurrently with Q, K, V, Gate (reads A_H while GEMMs read A_HALF/A_NORM!)
            if capture_taps {
                if let Some(ti) = DFLASH_TAPS.iter().position(|&t| t == il) {
                    let n = m * E;
                    enc.pso(&self.p_copy_tap);
                    enc.bytes(&CopyTapArgs {
                        src_off: A_H, m_tokens: m as u32, tap_idx: ti as u32, n_taps: DFLASH_TAPS.len() as u32,
                    }, 5);
                    enc.dispatch((n.div_ceil(256), 1, 1), 256);
                }
            }

            // Q, K, V, Gate concurrently
            for (w, out_off) in [(l.wq, A_Q), (l.wk, A_K), (l.wv, A_V), (l.wgate, A_GATE)] {
                self.dispatch_gemm(&enc, w, A_NORM, out_off, m);
            }
            enc.barrier();

            // QK-Norm + RoPE (SWA only) + KV store (+ pre-scaled [NKV, m_stride, 16, HD] half Q when m >= 2!)
            let m_stride = if m >= 2 { (m + 1) & !1 } else { 0 };
            enc.pso(&self.p_qk_rope_kv);
            enc.bytes(&QkRopeBatchArgs {
                q_off: A_Q, k_off: A_K, v_off: A_V, qn_off: l.q_norm_off, kn_off: l.k_norm_off, qh_off: A_QH,
                kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                kv_cap: l.kv_cap, kv_stride: l.kv_stride, pos0: self.pos as u32, is_swa: u32::from(l.is_swa), m_stride: m_stride as u32,
                rope_theta: self.rope_theta, eps: self.rms_eps, scale,
                tree_mode, tree_depth,
            }, 5);
            enc.dispatch((NH + NKV, m, 1), HD);
            enc.barrier();

            // SDPA * sigmoid(gate) -> writes half4 directly to A_HALF when m > 1 (zero cast_to_half dispatches!)
            let eff_len = if l.is_swa { (self.pos + m).min(SWA + m) } else { self.pos + m };
            let use_splitk = match force_splitk {
                Some(b) => m == 1 && b,
                None => m == 1 && (if l.is_swa { self.pos.min(SWA) } else { self.pos }) >= 512,
            };
            let use_gqa_fa = match force_splitk {
                Some(b) => m >= 2 && b,
                None => m >= 2 && eff_len >= 256,
            };
            if use_splitk {
                let sa = SdpaSplitArgs {
                    q_off: A_Q, gate_off: A_GATE, out_off: A_SDPA, scratch_off: A_SPLIT,
                    kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                    kv_cap: l.kv_cap, kv_stride: l.kv_stride, pos: self.pos as u32, is_swa: u32::from(l.is_swa), scale,
                };
                enc.pso(&self.p_sdpa_splitk);
                enc.bytes(&sa, 5);
                enc.dispatch((NH, SPLITS, 1), 32);
                enc.barrier();
                enc.pso(&self.p_sdpa_reduce);
                enc.bytes(&sa, 5);
                enc.dispatch((NH, 1, 1), 32);
            } else if use_gqa_fa {
                let n_blocks = eff_len.div_ceil(64);
                let n_splits = (n_blocks / 8).clamp(1, SPLITS);
                let m_pairs = m.div_ceil(2);
                let ga = SdpaGqaArgs {
                    q_off: A_QH, gate_off: A_GATE, out_off: A_HALF, scratch_off: A_SPLIT,
                    kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                    kv_cap: l.kv_cap, kv_stride: l.kv_stride, pos0: self.pos as u32, m_tokens: m as u32,
                    n_splits: n_splits as u32, is_swa: u32::from(l.is_swa), m_stride: m_stride as u32, scale,
                    tree_mode, tree_depth, tree_mask, worker_steps: [0u32; 64],
                };
                enc.pso(&self.p_sdpa_gqa_splitk);
                enc.bytes(&ga, 5);
                enc.dispatch((NKV, m_pairs, n_splits), 128);
                enc.barrier();
                enc.pso(&self.p_sdpa_gqa_reduce);
                enc.bytes(&ga, 5);
                enc.dispatch((NH, m, 1), 32);
            } else {
                enc.pso(&self.p_sdpa_gated);
                enc.bytes(&SdpaBatchArgs {
                    q_off: A_Q, gate_off: A_GATE, out_off: if m > 1 { A_HALF } else { A_SDPA },
                    kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                    kv_cap: l.kv_cap, kv_stride: l.kv_stride, pos0: self.pos as u32, is_swa: u32::from(l.is_swa), scale,
                    tree_mode, out_half: u32::from(m > 1), tree_depth, tree_mask,
                }, 5);
                enc.dispatch((NH, m, 1), 32);
            }
            enc.barrier();

            // o_proj (reads A_HALF directly when m > 1!)
            self.dispatch_gemm(&enc, l.wo, A_SDPA, A_TMP, m);
            enc.barrier();

            // Fused post_attention_norm + res + pre_ffn_norm in ONE dispatch!
            enc.pso(&self.p_rmsnorm_pair);
            enc.bytes(&NormPairArgs {
                in_off: A_TMP, res_off: A_H, out_off: norm_out,
                w1_off: l.post_attn_norm_off, w2_off: l.ffn_norm_off,
                out_half: u32::from(m > 1), eps1: self.post_norm_eps, eps2: self.rms_eps,
            }, 5);
            enc.dispatch((m, 1, 1), 256);
            enc.barrier();

            // ffn_gate & ffn_up concurrently
            self.dispatch_gemm(&enc, l.ffn_gate, A_NORM, A_FFG, m);
            self.dispatch_gemm(&enc, l.ffn_up, A_NORM, A_FFU, m);
            enc.barrier();

            // SwiGLU across all M*FF elements (writes directly to A_HALF when m > 1)
            let n_ff = m * FF;
            enc.pso(&self.p_swiglu);
            enc.bytes(&SwigluArgs {
                gate_off: A_FFG, up_off: A_FFU,
                out_off: if m > 1 { A_HALF } else { A_FFG },
                n: n_ff as u32, out_half: u32::from(m > 1),
            }, 5);
            enc.dispatch((n_ff.div_ceil(256), 1, 1), 256);
            enc.barrier();

            // ffn_down
            self.dispatch_gemm(&enc, l.ffn_down, A_FFG, A_TMP, m);
            enc.barrier();

            // Fused post_ffw_norm + res + next pre_attn_norm (or final out_norm when logits_mode == 2!)
            if il + 1 < n_layers {
                enc.pso(&self.p_rmsnorm_pair);
                enc.bytes(&NormPairArgs {
                    in_off: A_TMP, res_off: A_H, out_off: norm_out,
                    w1_off: l.post_ffn_norm_off, w2_off: self.layers[il + 1].attn_norm_off,
                    out_half: u32::from(m > 1), eps1: self.post_norm_eps, eps2: self.rms_eps,
                }, 5);
                enc.dispatch((m, 1, 1), 256);
                enc.barrier();
            } else if logits_mode == 2 && m > 1 {
                enc.pso(&self.p_rmsnorm_pair);
                enc.bytes(&NormPairArgs {
                    in_off: A_TMP, res_off: A_H, out_off: A_HALF,
                    w1_off: l.post_ffn_norm_off, w2_off: self.out_norm_off,
                    out_half: 1, eps1: self.post_norm_eps, eps2: self.rms_eps,
                }, 5);
                enc.dispatch((m, 1, 1), 256);
                enc.barrier();
                final_norm_fused = true;
            } else {
                enc.pso(&self.p_rmsnorm);
                enc.bytes(&NormBatchArgs {
                    in_off: A_TMP, out_off: A_H, res_off: A_H, w_off: l.post_ffn_norm_off,
                    n: E as u32, add_res: 1, eps: self.post_norm_eps,
                }, 5);
                enc.dispatch((m, 1, 1), 256);
                enc.barrier();
            }
        }

        if logits_mode > 0 {
            let (in_h_off, m_out) = if logits_mode == 2 {
                (A_H, m)
            } else {
                (A_H + ((m - 1) * E) as u32, 1)
            };
            let (lm_in, lm_mode) = if m_out > 1 { (A_HALF, 2u32) } else { (A_NORM, 0u32) };
            if !final_norm_fused {
                enc.pso(&self.p_rmsnorm);
                enc.bytes(&NormBatchArgs {
                    in_off: in_h_off, out_off: lm_in, res_off: 0, w_off: self.out_norm_off,
                    n: E as u32, add_res: lm_mode, eps: self.rms_eps,
                }, 5);
                enc.dispatch((m_out, 1, 1), 256);
                enc.barrier();
            }

            enc.bytes(&LmHeadArgs {
                w_lo: self.out_w.lo(), w_hi: self.out_w.hi(), row_bytes: self.out_w.row_bytes, ty: self.out_w.ty,
                in_off: lm_in, rows: self.out_w.rows, cols: self.out_w.cols, m_out: m_out as u32,
                logit_scale: self.logit_scale, softcap: self.softcap,
            }, 5);
            if m_out == 1 {
                enc.pso(&self.p_lm_head);
                enc.dispatch(((self.out_w.rows as usize).div_ceil(16), 1, 1), 128);
            } else {
                let pso = match self.out_w.ty {
                    T_Q8_0 => &self.p_lm_q8,
                    T_Q4_K => &self.p_lm_q4k,
                    _ => &self.p_lm_bf16,
                };
                enc.pso(pso);
                enc.dispatch(((self.out_w.rows as usize).div_ceil(32), m_out.div_ceil(16), 1), 128);
            }
        }

        enc.end();
        cb.commit();
        wait_ok(&cb, "forward_batch");
        self.pos += m;
        self.max_written_pos = self.max_written_pos.max(self.pos);
        self.valid_logits = match logits_mode {
            0 => 0,
            1 => 1,
            _ => m,
        };
        self.valid_taps = if capture_taps { m } else { 0 };
    }

    pub fn forward_token(&mut self, tok_id: u32, compute_logits: bool) {
        self.forward_batch(&[tok_id], u8::from(compute_logits), false);
    }

    /// Fallibly allocate an elastic shared-prefix swarm of up to `max_workers` (`1..=64`) sharing `[0..self.pos)` with ZERO copies!
    /// SWA layers cap per-worker tail storage at `min(max_tail, SWA)`; Global NoPE layers start at `min(max_tail, SWA)`
    /// and grow geometrically on demand via `try_grow_swarm` (Rule 3: zero artificial caps, zero upfront OOM!).
    pub fn try_init_swarm(&self, max_workers: usize, max_tail: usize) -> Option<SwarmState> {
        if max_workers < 1 || max_workers > MAX_BATCH || max_tail < 1 || self.pos + max_tail > self.max_ctx {
            return None;
        }
        let global_cap = max_tail.min(SWA);
        let (layer_tail, layer_kv_off_halves, kv_bytes) = self.swarm_layout(max_workers, global_cap);
        let logits_bytes = max_workers * self.n_vocab * 4;
        let kv_buf = self.gpu.try_buffer(kv_bytes)?;
        let logits_buf = self.gpu.try_buffer(logits_bytes)?;
        Some(SwarmState {
            kv_buf,
            logits_buf,
            max_workers,
            active_m: max_workers,
            max_tail,
            global_cap,
            layer_tail,
            layer_kv_off_halves,
            kv_bytes,
            prefix_len: self.pos,
            worker_steps: vec![0; max_workers],
            n_vocab: self.n_vocab,
        })
    }

    pub fn init_swarm(&self, max_workers: usize, max_tail: usize) -> SwarmState {
        assert!(max_workers >= 1 && max_workers <= MAX_BATCH, "max_workers {max_workers} out of 1..={MAX_BATCH}");
        assert!(max_tail >= 1 && self.pos + max_tail <= self.max_ctx);
        self.try_init_swarm(max_workers, max_tail)
            .expect("swarm kv/logits allocation failed")
    }

    fn swarm_layout(&self, max_workers: usize, global_cap: usize) -> (Vec<usize>, Vec<u64>, usize) {
        let mut layer_tail = Vec::with_capacity(self.layers.len());
        let mut layer_kv_off_halves = Vec::with_capacity(self.layers.len());
        let mut off_halves: u64 = 0;
        for l in &self.layers {
            // `layer_tail` is the logical ring/slab capacity; every layer allocates `layer_tail + 64` stride
            // (SWA +64 wrap mirror, Global NoPE +64 FA tile pad) for ALL-52-layer k_sdpa_swarm_tail_splitk!
            let lt = if l.is_swa { global_cap.min(SWA) } else { global_cap };
            let lstride = lt + 64;
            layer_tail.push(lt);
            layer_kv_off_halves.push(off_halves);
            off_halves += (max_workers as u64) * 2u64 * (lstride as u64) * (KV_DIM as u64);
        }
        (layer_tail, layer_kv_off_halves, (off_halves as usize) * 2)
    }

    /// Grow Global NoPE tail capacity on demand (doubling up to 16K, then 8K steps to avoid 2x OOM cliffs);
    /// returns `false` if Metal working-set / `MTLBuffer` limit is hit.
    pub fn try_grow_swarm(&self, swarm: &mut SwarmState, needed_step: usize) -> bool {
        if needed_step < swarm.global_cap { return true; }
        if swarm.global_cap >= swarm.max_tail || self.fail_swarm_grow { return false; }
        let req = needed_step + 1;
        let grown = if req <= 16_384 && swarm.global_cap < 16_384 {
            (swarm.global_cap * 2).min(16_384).max(req)
        } else {
            req.max(swarm.global_cap + SWARM_GROW_STEP).div_ceil(SWARM_GROW_STEP) * SWARM_GROW_STEP
        };
        let new_cap = grown.min(swarm.max_tail);
        let (new_lt, new_offs, new_bytes) = self.swarm_layout(swarm.max_workers, new_cap);
        let Some(new_buf) = self.gpu.try_buffer_replacing(new_bytes, swarm.kv_bytes) else { return false; };
        unsafe {
            let src_ptr = swarm.kv_buf.contents().as_ptr() as *const u16;
            let dst_ptr = new_buf.contents().as_ptr() as *mut u16;
            for (il, l) in self.layers.iter().enumerate() {
                let old_stride = swarm.layer_tail[il] + 64;
                let dst_stride = new_lt[il] + 64;
                let old_base = swarm.layer_kv_off_halves[il] as usize;
                let dst_base = new_offs[il] as usize;
                if l.is_swa {
                    let n_h = swarm.max_workers * 2 * old_stride * KV_DIM;
                    std::ptr::copy_nonoverlapping(src_ptr.add(old_base), dst_ptr.add(dst_base), n_h);
                } else {
                    let old_slab = old_stride * KV_DIM;
                    let dst_slab = dst_stride * KV_DIM;
                    for w in 0..swarm.max_workers {
                        let valid_h = swarm.worker_steps[w] * KV_DIM;
                        if valid_h == 0 { continue; }
                        let s_w = old_base + w * 2 * old_slab;
                        let d_w = dst_base + w * 2 * dst_slab;
                        std::ptr::copy_nonoverlapping(src_ptr.add(s_w), dst_ptr.add(d_w), valid_h);
                        std::ptr::copy_nonoverlapping(src_ptr.add(s_w + old_slab), dst_ptr.add(d_w + dst_slab), valid_h);
                    }
                }
            }
        }
        swarm.kv_buf = new_buf;
        swarm.global_cap = new_cap;
        swarm.layer_tail = new_lt;
        swarm.layer_kv_off_halves = new_offs;
        swarm.kv_bytes = new_bytes;
        true
    }

    /// Stage one swarm slot's private KV `[0..worker_steps[slot])` into `self.kv_buf[prefix_len .. prefix_len + cur_step)`.
    /// Ensures `self.kv_buf` holds `prefix_len + cur_step + min_extra_cap` and starts from clean `base_ckpt` `[0..prefix_len)`.
    pub fn stage_swarm_slot_in(
        &mut self,
        swarm: &SwarmState,
        slot: usize,
        base_ckpt: &MusePromptCheckpoint,
        min_extra_cap: usize,
    ) -> bool {
        if slot >= swarm.max_workers || !base_ckpt.is_valid() || base_ckpt.pos != swarm.prefix_len {
            return false;
        }
        let p_len = swarm.prefix_len;
        let cur_step = swarm.worker_steps[slot];
        let Some(end_pos) = p_len.checked_add(cur_step) else { return false; };
        let Some(needed) = end_pos.checked_add(min_extra_cap) else { return false; };
        if needed > self.max_ctx || !self.try_grow_kv(needed) {
            return false;
        }
        // Always start from clean prefix checkpoint `[0..p_len)` so SWA ring & +64 mirror are exact.
        if self.pos != p_len || self.max_written_pos != base_ckpt.max_written_pos || self.swa_valid_from != base_ckpt.swa_valid_from {
            if self.pos >= base_ckpt.pos {
                self.restore_checkpoint(base_ckpt);
            } else {
                return false;
            }
        }
        if cur_step > 0 {
            let tok_bytes = KV_DIM * 2;
            let mut in_copies = Vec::with_capacity(self.layers.len() * 4);
            for (il, l) in self.layers.iter().enumerate() {
                let lt = swarm.layer_tail[il];
                let lstride = lt + 64;
                let sw_layer_bytes = (swarm.layer_kv_off_halves[il] as usize) * 2;
                let sw_slab_bytes = lstride * tok_bytes;
                let sw_k_base = sw_layer_bytes + slot * 2 * sw_slab_bytes;
                let sw_v_base = sw_k_base + sw_slab_bytes;
                let eng_k_base = (l.kv_off_halves as usize) * 2;
                let eng_v_base = eng_k_base + (l.kv_stride as usize) * tok_bytes;

                if !l.is_swa {
                    let sz = cur_step * tok_bytes;
                    in_copies.push((&swarm.kv_buf, sw_k_base, &self.kv_buf, eng_k_base + p_len * tok_bytes, sz));
                    in_copies.push((&swarm.kv_buf, sw_v_base, &self.kv_buf, eng_v_base + p_len * tok_bytes, sz));
                } else {
                    let kv_cap = l.kv_cap as usize;
                    let keep = cur_step.min(SWA);
                    let mut t = cur_step - keep;
                    while t < cur_step {
                        let src_r = t % lt;
                        let dst_r = (p_len + t) % kv_cap;
                        let run = (cur_step - t).min(lt - src_r).min(kv_cap - dst_r);
                        let sz = run * tok_bytes;
                        in_copies.push((&swarm.kv_buf, sw_k_base + src_r * tok_bytes, &self.kv_buf, eng_k_base + dst_r * tok_bytes, sz));
                        in_copies.push((&swarm.kv_buf, sw_v_base + src_r * tok_bytes, &self.kv_buf, eng_v_base + dst_r * tok_bytes, sz));
                        if dst_r < 64 {
                            let m_run = run.min(64 - dst_r);
                            let m_sz = m_run * tok_bytes;
                            in_copies.push((&swarm.kv_buf, sw_k_base + src_r * tok_bytes, &self.kv_buf, eng_k_base + (kv_cap + dst_r) * tok_bytes, m_sz));
                            in_copies.push((&swarm.kv_buf, sw_v_base + src_r * tok_bytes, &self.kv_buf, eng_v_base + (kv_cap + dst_r) * tok_bytes, m_sz));
                        }
                        t += run;
                    }
                }
            }
            self.gpu.blit_copies(&in_copies, "swarm_stage_in");
            self.pos = end_pos;
            self.max_written_pos = end_pos;
            let mut valid_from = base_ckpt.max_written_pos.saturating_sub(SWA_CAP).max(base_ckpt.swa_valid_from);
            if cur_step > SWA {
                valid_from = valid_from.max(end_pos - SWA);
            }
            self.swa_valid_from = valid_from;
            self.valid_logits = 0;
            self.valid_taps = 0;
        }
        true
    }

    /// Export newly committed private KV `[p_len + from_step .. p_len + to_step)` from `self.kv_buf`
    /// into `swarm.kv_buf[slot]` and advance `swarm.worker_steps[slot] = to_step`.
    /// Caller must ensure `to_step <= swarm.global_cap`, `to_step <= swarm.max_tail`, and `self.pos >= p_len + to_step`.
    pub fn export_swarm_slot_out(
        &self,
        swarm: &mut SwarmState,
        slot: usize,
        from_step: usize,
        to_step: usize,
    ) {
        assert!(slot < swarm.max_workers, "export_swarm_slot_out slot {slot} >= {}", swarm.max_workers);
        assert!(from_step <= to_step, "export_swarm_slot_out from_step {from_step} > to_step {to_step}");
        assert!(
            to_step <= swarm.global_cap && to_step <= swarm.max_tail,
            "export_swarm_slot_out to_step {to_step} > cap/max ({}/{})",
            swarm.global_cap,
            swarm.max_tail
        );
        let p_len = swarm.prefix_len;
        assert!(self.pos >= p_len + to_step, "export_swarm_slot_out eng.pos {} < {}", self.pos, p_len + to_step);
        if to_step == from_step {
            swarm.worker_steps[slot] = to_step;
            return;
        }
        let len = to_step - from_step;
        let tok_bytes = KV_DIM * 2;
        let mut copies = Vec::with_capacity(self.layers.len() * 4);
        for (il, l) in self.layers.iter().enumerate() {
            let lt = swarm.layer_tail[il];
            let lstride = lt + 64;
            let sw_layer_bytes = (swarm.layer_kv_off_halves[il] as usize) * 2;
            let sw_slab_bytes = lstride * tok_bytes;
            let sw_k_base = sw_layer_bytes + slot * 2 * sw_slab_bytes;
            let sw_v_base = sw_k_base + sw_slab_bytes;
            let eng_k_base = (l.kv_off_halves as usize) * 2;
            let eng_v_base = eng_k_base + (l.kv_stride as usize) * tok_bytes;

            if !l.is_swa {
                let sz = len * tok_bytes;
                copies.push((&self.kv_buf, eng_k_base + (p_len + from_step) * tok_bytes, &swarm.kv_buf, sw_k_base + from_step * tok_bytes, sz));
                copies.push((&self.kv_buf, eng_v_base + (p_len + from_step) * tok_bytes, &swarm.kv_buf, sw_v_base + from_step * tok_bytes, sz));
            } else {
                let kv_cap = l.kv_cap as usize;
                let keep = len.min(SWA);
                let mut t = to_step - keep;
                while t < to_step {
                    let src_r = (p_len + t) % kv_cap;
                    let dst_r = t % lt;
                    let run = (to_step - t).min(kv_cap - src_r).min(lt - dst_r);
                    let sz = run * tok_bytes;
                    copies.push((&self.kv_buf, eng_k_base + src_r * tok_bytes, &swarm.kv_buf, sw_k_base + dst_r * tok_bytes, sz));
                    copies.push((&self.kv_buf, eng_v_base + src_r * tok_bytes, &swarm.kv_buf, sw_v_base + dst_r * tok_bytes, sz));
                    // Maintain +64 wrap mirror `[lt .. lt + 64)` for any written ring positions in `[0 .. 64)`.
                    if dst_r < 64 {
                        let m_run = run.min(64 - dst_r);
                        let m_sz = m_run * tok_bytes;
                        copies.push((&self.kv_buf, eng_k_base + src_r * tok_bytes, &swarm.kv_buf, sw_k_base + (lt + dst_r) * tok_bytes, m_sz));
                        copies.push((&self.kv_buf, eng_v_base + src_r * tok_bytes, &swarm.kv_buf, sw_v_base + (lt + dst_r) * tok_bytes, m_sz));
                    }
                    t += run;
                }
            }
        }
        self.gpu.blit_copies(&copies, "swarm_copy_append");
        swarm.worker_steps[slot] = to_step;
    }

    /// Chunked `M <= 64` Metal 4 TensorOps append for one worker's private tokens into `SWARM_KV[slot, cur..cur+len)`.
    /// Works for BOTH initial suffix (`cur == 0`) AND resumable multi-turn tool-result appends (`cur > 0`),
    /// preserving `[0..prefix_len)` and restoring `base_ckpt` afterward so `self.kv_buf` stays clean!
    /// When `on_chunk` is `Some`, captures DFlash-2 residual taps `[2,14,26,38,50]` for each chunk so the caller
    /// can keep per-worker draft KV rings 100% warm across non-empty suffixes and multi-turn appends!
    pub fn append_swarm_tokens_with_taps(
        &mut self,
        swarm: &mut SwarmState,
        slot: usize,
        tokens: &[u32],
        base_ckpt: &MusePromptCheckpoint,
        mut on_chunk: Option<&mut dyn FnMut(&Buf, usize, usize)>,
    ) -> Option<Vec<f32>> {
        if slot >= swarm.max_workers || tokens.is_empty() || !base_ckpt.is_valid() || base_ckpt.pos != swarm.prefix_len {
            return None;
        }
        let p_len = swarm.prefix_len;
        let cur_step = swarm.worker_steps[slot];
        let len = tokens.len();
        let new_step = cur_step.checked_add(len)?;
        if new_step > swarm.max_tail || p_len.checked_add(new_step)? > self.max_ctx {
            return None;
        }
        for &tok in tokens {
            if (tok as usize) >= self.n_vocab {
                return None;
            }
        }
        if new_step > swarm.global_cap && !self.try_grow_swarm(swarm, new_step - 1) {
            return None;
        }
        if !self.stage_swarm_slot_in(swarm, slot, base_ckpt, len) {
            return None;
        }
        let capture = on_chunk.is_some();
        let mut off = 0usize;
        while off < len {
            let end = (off + MAX_BATCH).min(len);
            let is_last = end == len;
            let p0 = self.pos;
            self.forward_batch(&tokens[off..end], u8::from(is_last), capture);
            if let Some(cb) = on_chunk.as_deref_mut() {
                cb(&self.tap_buf, p0, end - off);
            }
            off = end;
        }
        let logits = self.logits().to_vec();
        self.export_swarm_slot_out(swarm, slot, cur_step, new_step);
        self.restore_checkpoint(base_ckpt);
        Some(logits)
    }

    pub fn append_swarm_tokens(
        &mut self,
        swarm: &mut SwarmState,
        slot: usize,
        tokens: &[u32],
        base_ckpt: &MusePromptCheckpoint,
    ) -> Option<Vec<f32>> {
        self.append_swarm_tokens_with_taps(swarm, slot, tokens, base_ckpt, None)
    }

    /// Chunked `M <= 64` Metal 4 TensorOps prefill for one worker's initial suffix into `SWARM_KV[slot, 0..len)`.
    pub fn prefill_swarm_suffix(
        &mut self,
        swarm: &mut SwarmState,
        slot: usize,
        suffix: &[u32],
        base_ckpt: &MusePromptCheckpoint,
    ) -> Option<Vec<f32>> {
        assert!(swarm.worker_steps[slot] == 0, "prefill_swarm_suffix requires worker_steps[{slot}] == 0");
        self.append_swarm_tokens(swarm, slot, suffix, base_ckpt)
    }

    pub fn forward_swarm_step(&self, swarm: &mut SwarmState, tokens: &[u32]) {
        let slots: Vec<u32> = (0..tokens.len() as u32).collect();
        self.forward_swarm_step_slots(swarm, &slots, tokens, None);
    }

    /// Shared Metal 4 swarm forward pass used by BOTH bare `forward_swarm_step_slots` (`tree_k == 0`)
    /// and batched multi-tree `forward_swarm_tree_verify` (`tree_k > 0`, writing speculative KV into `SPEC_KV`).
    #[allow(clippy::too_many_arguments)]
    fn forward_swarm_core(
        &self,
        swarm: &SwarmState,
        logits_buf: &Buf,
        tokens: &[u32],
        slot_ids: [u32; 64],
        worker_steps: [u32; 64],
        eff_steps: [u32; 64],
        tree_depth: [u32; 64],
        tree_mask: [u32; 64],
        tree_k: usize,
        min_active_step: usize,
        max_active_step: usize,
        capture_taps: bool,
        force_hydragen: Option<bool>,
        label: &str,
    ) {
        let m = tokens.len();
        unsafe {
            let dst = self.toks_buf.contents().as_ptr() as *mut u32;
            std::ptr::copy_nonoverlapping(tokens.as_ptr(), dst, m);
        }

        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        enc.buf(&self.w_buf, 0, 0);
        enc.buf(&self.pb_buf, 0, 1);
        enc.buf(&self.a_buf, 0, 2);
        enc.buf(&self.kv_buf, 0, 3);
        enc.buf(logits_buf, 0, 4);
        enc.buf(&self.toks_buf, 0, 6);
        enc.buf(&swarm.kv_buf, 0, 7);
        enc.buf(&self.spec_kv_buf, 0, 8);

        let (norm_out, norm_mode) = if m > 1 { (A_HALF, 2u32) } else { (A_NORM, 0u32) };
        enc.pso(&self.p_embed);
        enc.bytes(&EmbedBatchArgs {
            emb_lo: self.emb.lo(), emb_hi: self.emb.hi(), row_bytes: self.emb.row_bytes,
            ty: self.emb.ty, out_off: A_H, eps: self.rms_eps,
        }, 5);
        enc.dispatch((m, 1, 1), 256);
        enc.barrier();

        enc.pso(&self.p_rmsnorm);
        enc.bytes(&NormBatchArgs {
            in_off: A_H, out_off: norm_out, res_off: 0, w_off: self.layers[0].attn_norm_off,
            n: E as u32, add_res: norm_mode, eps: self.rms_eps,
        }, 5);
        enc.dispatch((m, 1, 1), 256);
        enc.barrier();

        let scale = 1.0f32 / (HD as f32).sqrt();
        let n_layers = self.layers.len();
        let min_cur_pos = swarm.prefix_len + min_active_step;
        let zero16 = [0u32; 16];

        for (il, l) in self.layers.iter().enumerate() {
            if capture_taps {
                if let Some(ti) = DFLASH_TAPS.iter().position(|&t| t == il) {
                    let n = m * E;
                    enc.buf(&self.tap_buf, 0, 7);
                    enc.pso(&self.p_copy_tap);
                    enc.bytes(&CopyTapArgs {
                        src_off: A_H, m_tokens: m as u32, tap_idx: ti as u32, n_taps: DFLASH_TAPS.len() as u32,
                    }, 5);
                    enc.dispatch((n.div_ceil(256), 1, 1), 256);
                    enc.buf(&swarm.kv_buf, 0, 7);
                }
            }

            for (w, out_off) in [(l.wq, A_Q), (l.wk, A_K), (l.wv, A_V), (l.wgate, A_GATE)] {
                self.dispatch_gemm(&enc, w, A_NORM, out_off, m);
            }
            enc.barrier();

            let start_p = if l.is_swa && min_cur_pos >= SWA { min_cur_pos - SWA + 1 } else { 0 };
            let prefix_span = swarm.prefix_len.saturating_sub(start_p);
            let raw_tail = if tree_k > 0 { max_active_step } else { max_active_step + 1 };
            let tail_span = if l.is_swa { raw_tail.min(SWA) } else { raw_tail };
            let use_hydragen = match force_hydragen {
                Some(b) => prefix_span > 0 && b,
                None => prefix_span >= 256,
            };
            let use_tail_splitk = match force_hydragen {
                Some(b) => tail_span > 0 && b,
                None => tail_span >= 256,
            };
            let m_stride = if use_hydragen || use_tail_splitk { (m + 1) & !1 } else { 0 };
            let sw_off = swarm.layer_kv_off_halves[il];
            let spec_off = if tree_k > 0 { (il as u64) * 2u64 * (MAX_BATCH as u64) * (KV_DIM as u64) } else { 0 };
            let lt = swarm.layer_tail[il] as u32;
            let lstride = (swarm.layer_tail[il] + 64) as u32;

            enc.pso(&self.p_qk_rope_swarm);
            enc.bytes(&SwarmQkArgs {
                q_off: A_Q, k_off: A_K, v_off: A_V, qn_off: l.q_norm_off, kn_off: l.k_norm_off, qh_off: A_QH,
                swarm_off_lo: sw_off as u32, swarm_off_hi: (sw_off >> 32) as u32,
                spec_off_lo: spec_off as u32, spec_off_hi: (spec_off >> 32) as u32,
                prefix_len: swarm.prefix_len as u32, layer_tail: lt, layer_stride: lstride,
                m_stride: m_stride as u32, is_swa: u32::from(l.is_swa), tree_k: tree_k as u32,
                rope_theta: self.rope_theta, eps: self.rms_eps, scale,
                slot_ids, worker_steps, tree_depth,
            }, 5);
            enc.dispatch((NH + NKV, m, 1), HD);
            enc.barrier();

            if use_hydragen || use_tail_splitk {
                let m_pairs = m.div_ceil(2);
                let (n_splits, n_tail_splits) = match (use_hydragen, use_tail_splitk) {
                    (true, false) => ((prefix_span.div_ceil(64) / 8).clamp(1, SPLITS), 0),
                    (false, true) => (0, (tail_span.div_ceil(64) / 8).clamp(1, SPLITS)),
                    (true, true) => {
                        let p_want = (prefix_span.div_ceil(64) / 8).clamp(1, SPLITS);
                        let t_want = (tail_span.div_ceil(64) / 8).clamp(1, SPLITS);
                        if p_want + t_want <= SPLITS {
                            (p_want, t_want)
                        } else {
                            let ps = ((p_want * SPLITS) / (p_want + t_want)).clamp(1, SPLITS - 1);
                            (ps, SPLITS - ps)
                        }
                    }
                    (false, false) => unreachable!(),
                };
                let prefix_floats = m_pairs * NKV * n_splits * 32 * (HD + 2);
                let tail_scratch_off = A_SPLIT + prefix_floats as u32;
                let sdpa_args = SwarmSdpaArgs {
                    q_off: A_Q, gate_off: A_GATE, out_off: if m > 1 { A_HALF } else { A_SDPA }, scratch_off: A_SPLIT,
                    qh_off: A_QH, tail_scratch_off,
                    kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                    swarm_off_lo: sw_off as u32, swarm_off_hi: (sw_off >> 32) as u32,
                    spec_off_lo: spec_off as u32, spec_off_hi: (spec_off >> 32) as u32,
                    kv_cap: l.kv_cap, kv_stride: l.kv_stride, prefix_len: swarm.prefix_len as u32,
                    layer_tail: lt, layer_stride: lstride, n_splits: n_splits as u32, n_tail_splits: n_tail_splits as u32,
                    m_stride: m_stride as u32, is_swa: u32::from(l.is_swa), out_half: u32::from(m > 1), tree_k: tree_k as u32,
                    scale, slot_ids, worker_steps, tree_depth, tree_mask,
                };
                if use_hydragen {
                    enc.pso(&self.p_sdpa_gqa_splitk);
                    enc.bytes(&SdpaGqaArgs {
                        q_off: A_QH, gate_off: A_GATE, out_off: A_HALF, scratch_off: A_SPLIT,
                        kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                        kv_cap: l.kv_cap, kv_stride: l.kv_stride, pos0: swarm.prefix_len as u32,
                        m_tokens: m as u32, n_splits: n_splits as u32, is_swa: u32::from(l.is_swa),
                        m_stride: m_stride as u32, scale, tree_mode: 2,
                        tree_depth: zero16, tree_mask: zero16, worker_steps: eff_steps,
                    }, 5);
                    enc.dispatch((NKV, m_pairs, n_splits), 128);
                }
                if use_tail_splitk {
                    enc.pso(&self.p_sdpa_swarm_tail_splitk);
                    enc.bytes(&sdpa_args, 5);
                    enc.dispatch((NKV, m, n_tail_splits), 128);
                }
                enc.barrier();

                enc.pso(&self.p_sdpa_swarm_reduce);
                enc.bytes(&sdpa_args, 5);
                enc.dispatch((NH, m, 1), 32);
            } else {
                enc.pso(&self.p_sdpa_swarm);
                enc.bytes(&SwarmSdpaArgs {
                    q_off: A_Q, gate_off: A_GATE, out_off: if m > 1 { A_HALF } else { A_SDPA }, scratch_off: A_SPLIT,
                    qh_off: A_QH, tail_scratch_off: A_SPLIT,
                    kv_off_lo: l.kv_off_halves as u32, kv_off_hi: (l.kv_off_halves >> 32) as u32,
                    swarm_off_lo: sw_off as u32, swarm_off_hi: (sw_off >> 32) as u32,
                    spec_off_lo: spec_off as u32, spec_off_hi: (spec_off >> 32) as u32,
                    kv_cap: l.kv_cap, kv_stride: l.kv_stride, prefix_len: swarm.prefix_len as u32,
                    layer_tail: lt, layer_stride: lstride, n_splits: 0, n_tail_splits: 0,
                    m_stride: 0, is_swa: u32::from(l.is_swa), out_half: u32::from(m > 1), tree_k: tree_k as u32,
                    scale, slot_ids, worker_steps, tree_depth, tree_mask,
                }, 5);
                enc.dispatch((NH, m, 1), 32);
            }
            enc.barrier();

            self.dispatch_gemm(&enc, l.wo, A_SDPA, A_TMP, m);
            enc.barrier();

            enc.pso(&self.p_rmsnorm_pair);
            enc.bytes(&NormPairArgs {
                in_off: A_TMP, res_off: A_H, out_off: norm_out,
                w1_off: l.post_attn_norm_off, w2_off: l.ffn_norm_off,
                out_half: u32::from(m > 1), eps1: self.post_norm_eps, eps2: self.rms_eps,
            }, 5);
            enc.dispatch((m, 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, l.ffn_gate, A_NORM, A_FFG, m);
            self.dispatch_gemm(&enc, l.ffn_up, A_NORM, A_FFU, m);
            enc.barrier();

            enc.pso(&self.p_swiglu);
            enc.bytes(&SwigluArgs {
                gate_off: A_FFG, up_off: A_FFU, out_off: if m > 1 { A_HALF } else { A_FFG },
                n: (m * FF) as u32, out_half: u32::from(m > 1),
            }, 5);
            enc.dispatch(((m * FF).div_ceil(256), 1, 1), 256);
            enc.barrier();

            self.dispatch_gemm(&enc, l.ffn_down, A_FFG, A_TMP, m);
            enc.barrier();

            let next_w = if il + 1 < n_layers { self.layers[il + 1].attn_norm_off } else { self.out_norm_off };
            enc.pso(&self.p_rmsnorm_pair);
            enc.bytes(&NormPairArgs {
                in_off: A_TMP, res_off: A_H, out_off: norm_out,
                w1_off: l.post_ffn_norm_off, w2_off: next_w,
                out_half: u32::from(m > 1), eps1: self.post_norm_eps, eps2: self.rms_eps,
            }, 5);
            enc.dispatch((m, 1, 1), 256);
            enc.barrier();
        }

        let lm_in = if m > 1 { A_HALF } else { A_NORM };
        enc.bytes(&LmHeadArgs {
            w_lo: self.out_w.lo(), w_hi: self.out_w.hi(), row_bytes: self.out_w.row_bytes, ty: self.out_w.ty,
            in_off: lm_in, rows: self.out_w.rows, cols: self.out_w.cols, m_out: m as u32,
            logit_scale: self.logit_scale, softcap: self.softcap,
        }, 5);
        if m == 1 {
            enc.pso(&self.p_lm_head);
            enc.dispatch(((self.out_w.rows as usize).div_ceil(16), 1, 1), 128);
        } else if m > 16 {
            let pso = match self.out_w.ty {
                T_Q8_0 => &self.p_lm64_q8,
                T_Q4_K => &self.p_lm64_q4k,
                _ => &self.p_lm64_bf16,
            };
            enc.pso(pso);
            enc.dispatch(((self.out_w.rows as usize).div_ceil(32), m.div_ceil(64), 1), 128);
        } else {
            let pso = match self.out_w.ty {
                T_Q8_0 => &self.p_lm_q8,
                T_Q4_K => &self.p_lm_q4k,
                _ => &self.p_lm_bf16,
            };
            enc.pso(pso);
            enc.dispatch(((self.out_w.rows as usize).div_ceil(32), m.div_ceil(16), 1), 128);
        }

        enc.end();
        cb.commit();
        wait_ok(&cb, label);
    }

    /// Execute ONE synchronized forward step for `m = active_slots.len()` active swarm workers (`1..=max_workers`)
    /// using Hydragen Metal 4 TensorOps (`k_sdpa_gqa_splitk` + `k_sdpa_swarm_reduce`) over the shared prefix `[0..prefix_len)`
    /// with per-worker heterogeneous `worker_steps[64]` and zero-copy elastic `slot_ids[64]` compaction!
    pub fn forward_swarm_step_slots(
        &self,
        swarm: &mut SwarmState,
        active_slots: &[u32],
        tokens: &[u32],
        force_hydragen: Option<bool>,
    ) {
        let m = tokens.len();
        assert!(m >= 1 && m <= swarm.max_workers && active_slots.len() == m);
        let mut slot_ids = [0u32; 64];
        let mut worker_steps = [0u32; 64];
        let mut seen_mask = 0u64;
        let mut min_active_step = usize::MAX;
        let mut max_active_step = 0usize;
        for (i, &s) in active_slots.iter().enumerate() {
            assert!((s as usize) < swarm.max_workers, "slot {s} >= max_workers {}", swarm.max_workers);
            assert!((seen_mask & (1u64 << s)) == 0, "duplicate active slot {s}");
            seen_mask |= 1u64 << s;
            let st = swarm.worker_steps[s as usize];
            assert!(st < swarm.max_tail, "swarm worker {s} step {st} >= max_tail {}", swarm.max_tail);
            min_active_step = min_active_step.min(st);
            max_active_step = max_active_step.max(st);
            slot_ids[i] = s;
            worker_steps[i] = st as u32;
        }
        if max_active_step >= swarm.global_cap {
            assert!(self.try_grow_swarm(swarm, max_active_step), "failed growing SwarmState KV beyond {} tokens", swarm.global_cap);
        }
        for &tok in tokens {
            assert!((tok as usize) < self.n_vocab, "token id {tok} >= vocab {}", self.n_vocab);
        }

        self.forward_swarm_core(
            swarm, &swarm.logits_buf, tokens, slot_ids, worker_steps, worker_steps,
            [0u32; 64], [0u32; 64], 0, min_active_step, max_active_step, false, force_hydragen,
            "forward_swarm_step_slots",
        );
        for &s in active_slots {
            swarm.worker_steps[s as usize] += 1;
        }
        swarm.active_m = m;
    }

    /// Verify `B = active_slots.len()` (`1..=4`) worker-local speculative trees (`tree_k` nodes each, `M = B * tree_k <= 64`)
    /// in ONE Metal 4 forward pass! Speculative `(K, V)` are written ONLY to the 3.25 MiB `self.spec_kv_buf`
    /// scratch (leaving `swarm.kv_buf` and its 2048-token SWA ring 100% untouched!), DFlash-2 taps `[2,14,26,38,50]`
    /// are captured into `self.tap_buf`, and all `M` logit rows are written to `verify_logits_buf`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_swarm_tree_verify(
        &mut self,
        swarm: &SwarmState,
        verify_logits_buf: &Buf,
        active_slots: &[u32],
        trees: &[crate::dflash2::DraftTree],
        tree_k: usize,
        force_hydragen: Option<bool>,
    ) {
        let nw = active_slots.len();
        assert!(nw >= 1 && nw <= 4 && trees.len() == nw);
        assert!(tree_k >= 2 && tree_k <= 16 && nw * tree_k <= MAX_BATCH);
        let m = nw * tree_k;
        assert!(verify_logits_buf.length() >= m * self.n_vocab * 4);

        let mut slot_ids = [0u32; 64];
        let mut worker_steps = [0u32; 64];
        let mut eff_steps = [0u32; 64];
        let mut tree_depth = [0u32; 64];
        let mut tree_mask = [0u32; 64];
        let mut toks = [0u32; 64];
        let mut seen_mask = 0u64;
        let mut min_active_step = usize::MAX;
        let mut max_active_step = 0usize;

        for (wi, &s) in active_slots.iter().enumerate() {
            let su = s as usize;
            assert!(su < swarm.max_workers, "slot {s} >= max_workers {}", swarm.max_workers);
            assert!((seen_mask & (1u64 << s)) == 0, "duplicate active slot {s}");
            seen_mask |= 1u64 << s;
            let st = swarm.worker_steps[su];
            assert!(
                st + tree_k <= swarm.max_tail && swarm.prefix_len + st + tree_k <= self.max_ctx,
                "tree verify overflow slot {s} step {st} + {tree_k}"
            );
            assert_eq!(trees[wi].toks.len(), tree_k, "worker {wi} tree len != {tree_k}");
            min_active_step = min_active_step.min(st);
            max_active_step = max_active_step.max(st);
            for j in 0..tree_k {
                let row = wi * tree_k + j;
                let tid = trees[wi].toks[j];
                assert!((tid as usize) < self.n_vocab, "token id {tid} >= vocab {}", self.n_vocab);
                let d = trees[wi].depth[j];
                assert!((d as usize) < tree_k, "invalid tree depth {d} >= {tree_k}");
                toks[row] = tid;
                slot_ids[row] = s;
                worker_steps[row] = st as u32;
                eff_steps[row] = (st as u32) + d;
                tree_depth[row] = d;
                tree_mask[row] = trees[wi].mask[j];
            }
        }

        self.forward_swarm_core(
            swarm, verify_logits_buf, &toks[..m], slot_ids, worker_steps, eff_steps,
            tree_depth, tree_mask, tree_k, min_active_step, max_active_step, true, force_hydragen,
            "forward_swarm_tree_verify",
        );
        self.valid_taps = m;
    }

    /// Commit ragged winning tree nodes across all active workers in ONE Metal dispatch (`SPEC_KV -> SWARM_KV`
    /// with +64 SWA ring mirror across all 52 layers!), compact their captured `self.tap_buf` rows into
    /// `[0..n_commit)` in-place, and advance `swarm.worker_steps[slot]` for every committed worker.
    /// `src_rows` MUST be strictly ascending (`0..64`) and per-slot `dst_steps` MUST be contiguous from `swarm.worker_steps[slot]`.
    pub fn commit_swarm_tree_kv(
        &mut self,
        swarm: &mut SwarmState,
        src_rows: &[u32],
        dst_slots: &[u32],
        dst_steps: &[u32],
    ) {
        let n_commit = src_rows.len();
        assert_eq!(dst_slots.len(), n_commit);
        assert_eq!(dst_steps.len(), n_commit);
        if n_commit == 0 {
            self.valid_taps = 0;
            return;
        }
        assert!(n_commit <= MAX_BATCH && self.valid_taps > 0);
        for w in src_rows.windows(2) {
            assert!(w[0] < w[1], "commit_swarm_tree_kv requires strictly ascending src_rows");
        }
        let mut expected_steps = swarm.worker_steps.clone();
        let mut sr = [0u32; 64];
        let mut ds = [0u32; 64];
        let mut dp = [0u32; 64];
        for i in 0..n_commit {
            let r = src_rows[i] as usize;
            let s = dst_slots[i] as usize;
            let st = dst_steps[i] as usize;
            assert!(r < self.valid_taps, "src_row {r} >= valid_taps {}", self.valid_taps);
            assert!(s < swarm.max_workers, "dst_slot {s} >= max_workers {}", swarm.max_workers);
            assert_eq!(st, expected_steps[s], "non-contiguous commit step {st} != expected {} for slot {s}", expected_steps[s]);
            assert!(st < swarm.global_cap && st < swarm.max_tail, "commit step {st} out of bounds");
            expected_steps[s] += 1;
            sr[i] = src_rows[i];
            ds[i] = dst_slots[i];
            dp[i] = dst_steps[i];
        }

        let n_layers = self.layers.len();
        assert!(n_layers <= 64);
        let mut layers = [CommitSwarmLayer {
            swarm_off_lo: 0, swarm_off_hi: 0, layer_tail: 0, layer_stride: 0, is_swa: 0,
        }; 64];
        for (il, l) in self.layers.iter().enumerate() {
            let sw_off = swarm.layer_kv_off_halves[il];
            layers[il] = CommitSwarmLayer {
                swarm_off_lo: sw_off as u32,
                swarm_off_hi: (sw_off >> 32) as u32,
                layer_tail: swarm.layer_tail[il] as u32,
                layer_stride: (swarm.layer_tail[il] + 64) as u32,
                is_swa: u32::from(l.is_swa),
            };
        }

        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        enc.buf(&swarm.kv_buf, 0, 7);
        enc.buf(&self.spec_kv_buf, 0, 8);
        enc.pso(&self.p_commit_swarm_tree_kv);
        enc.bytes(&CommitSwarmArgs {
            n_commit: n_commit as u32,
            n_layers: n_layers as u32,
            src_rows: sr,
            dst_slots: ds,
            dst_steps: dp,
            layers,
        }, 5);
        enc.dispatch((n_layers, NKV, 1), HD);
        enc.end();
        cb.commit();
        wait_ok(&cb, "commit_swarm_tree_kv");

        // Compact `self.tap_buf` rows in-place (`src_rows` strictly ascending -> src >= dst, 100% race-free!)
        let row_floats = DFLASH_TAPS.len() * E;
        unsafe {
            let base = self.tap_buf.contents().as_ptr() as *mut f32;
            for (dst_i, &src_r) in src_rows.iter().enumerate() {
                let src_i = src_r as usize;
                if src_i != dst_i {
                    std::ptr::copy_nonoverlapping(base.add(src_i * row_floats), base.add(dst_i * row_floats), row_floats);
                }
            }
        }
        swarm.worker_steps = expected_steps;
        self.valid_taps = n_commit;
    }

    pub fn prefill(&mut self, tokens: &[u32], batch_size: usize) {
        let bs = batch_size.clamp(1, MAX_BATCH);
        let mut i = 0;
        while i < tokens.len() {
            let end = (i + bs).min(tokens.len());
            let is_last = end == tokens.len();
            self.forward_batch(&tokens[i..end], u8::from(is_last), false);
            i = end;
        }
    }

    /// Benchmark helper: tile already-prefilled KV entries [0..self.pos) up to `target_pos`
    /// so we can measure exact long-context attention bandwidth/parity at 8K/32K/64K/131K in milliseconds.
    pub fn tile_kv_to(&mut self, target_pos: usize) {
        assert!(self.pos > 0 && target_pos >= self.pos && target_pos + MAX_BATCH <= self.max_ctx);
        assert!(self.try_grow_kv(target_pos + MAX_BATCH), "failed growing KV for tile_kv_to({target_pos})");
        let src_len = self.pos;
        let ptr = self.kv_buf.contents().as_ptr() as *mut u16;
        let stride = KV_DIM;
        for l in &self.layers {
            if l.is_swa { continue; }
            let cap = l.kv_stride as usize;
            let k_base = l.kv_off_halves as usize;
            let v_base = k_base + cap * stride;
            unsafe {
                for base in [k_base, v_base] {
                    let mut dst_p = src_len;
                    while dst_p < target_pos {
                        let copy_p = src_len.min(target_pos - dst_p);
                        std::ptr::copy_nonoverlapping(
                            ptr.add(base),
                            ptr.add(base + dst_p * stride),
                            copy_p * stride,
                        );
                        dst_p += copy_p;
                    }
                }
            }
        }
        self.pos = target_pos;
        self.max_written_pos = self.max_written_pos.max(target_pos);
        self.valid_logits = 0;
        self.valid_taps = 0;
    }

    pub fn logits_slot(&self, slot: usize) -> &[f32] {
        assert!(slot < self.valid_logits, "logits_slot({slot}) out of range (valid={})", self.valid_logits);
        unsafe {
            let base = (self.logits_buf.contents().as_ptr() as *const f32).add(slot * self.n_vocab);
            std::slice::from_raw_parts(base, self.n_vocab)
        }
    }

    pub fn tap_slice(&self, n_tokens: usize) -> &[f32] {
        assert!(n_tokens <= self.valid_taps, "tap_slice({n_tokens}) > valid_taps {}", self.valid_taps);
        unsafe {
            let base = self.tap_buf.contents().as_ptr() as *const f32;
            std::slice::from_raw_parts(base, n_tokens * DFLASH_TAPS.len() * E)
        }
    }

    pub fn logits(&self) -> &[f32] { self.logits_slot(0) }

    pub fn argmax_slot(&self, slot: usize) -> (u32, f32) {
        let ls = self.logits_slot(slot);
        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in ls.iter().enumerate() {
            if v > bv { bv = v; bi = i; }
        }
        (bi as u32, bv)
    }

    pub fn argmax(&self) -> (u32, f32) { self.argmax_slot(0) }

    pub fn top_k(&self, k: usize) -> Vec<(u32, f32)> {
        let ls = self.logits();
        let mut idx: Vec<(u32, f32)> = ls.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        let nth = k.min(idx.len().saturating_sub(1));
        idx.select_nth_unstable_by(nth, |a, b| b.1.total_cmp(&a.1));
        idx.truncate(k);
        idx.sort_by(|a, b| b.1.total_cmp(&a.1));
        idx
    }
}
