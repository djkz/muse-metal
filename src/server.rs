//! Zero-dependency HTTP/1.1 token-ID inference RPC server for Muse-Glimmer-1.5 + DFlash-2.
//! Endpoints:
//!   GET  /health            -> {"status":"ok"}
//!   POST /tokenize          -> {"text":"..."} -> {"tokens":[...]}
//!   POST /detokenize        -> {"tokens":[...]} -> {"text":"..."}
//!   POST /generate          -> {"tokens":[...]} or {"kv_id":"...","suffix_tokens":[...]} -> generation
//!   POST /swarm_generate    -> {"prefix_tokens":[...]} or {"kv_id":"..."} + {"worker_suffixes":[[...],...]}
//!   POST /session/open      -> {"prefix_tokens":[...]} or {"kv_id":"..."} + {"max_workers":N}
//!   POST /session/step      -> {"session_id":ID,"slots":[...],"tails":[[...],...]}
//!   POST /session/drop_slot -> {"session_id":ID,"slot":S}
//!   POST /session/close     -> {"session_id":ID}
//!   POST /kv/save           -> {"name":"...","tokens":[...optional...]} (requires --kv-dir)
//!   POST /kv/load           -> {"name":"..."} (requires --kv-dir)
//!   POST /kv/info           -> {"name":"..."} (requires --kv-dir)

use crate::dflash2::{DFlash2, DraftCheckpoint, DraftSwarmPool};
use crate::engine::{self, MuseEngine, MusePromptCheckpoint};
use crate::kv_snap;
use crate::tokenizer::Tokenizer;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub(crate) struct Rng(u64);
impl Rng {
    pub(crate) fn new(seed: u64) -> Self { Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed }) }
    #[inline]
    pub(crate) fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Exact zero-202K-alloc filtered target distribution (top_k -> temp -> softmax -> min_p -> top_p).
/// Maintains an exact K-element top-K set with deterministic `(value desc, id asc)` tie-breaking.
pub(crate) fn target_dist(logits: &[f32], temp: f32, top_k: usize, top_p: f32, min_p: f32) -> Vec<(u32, f32)> {
    let n = logits.len();
    let k = if top_k > 0 && top_k < n { top_k } else { n };
    let t = temp.max(1e-6);

    let mut cands: Vec<(u32, f32)> = if k <= 256 && k < n {
        let mut buf: Vec<(u32, f32)> = Vec::with_capacity(k);
        let mut min_idx = 0usize;
        let mut min_val = f32::INFINITY;
        let mut min_id = u32::MAX;
        for (i, &val) in logits.iter().enumerate() {
            let id = i as u32;
            if buf.len() < k {
                buf.push((id, val));
                if buf.len() == k {
                    min_idx = 0;
                    min_val = buf[0].1;
                    min_id = buf[0].0;
                    for (j, &(bj_id, bj_v)) in buf.iter().enumerate().skip(1) {
                        if bj_v < min_val || (bj_v == min_val && bj_id > min_id) {
                            min_idx = j;
                            min_val = bj_v;
                            min_id = bj_id;
                        }
                    }
                }
            } else if val > min_val || (val == min_val && id < min_id) {
                buf[min_idx] = (id, val);
                min_idx = 0;
                min_val = buf[0].1;
                min_id = buf[0].0;
                for (j, &(bj_id, bj_v)) in buf.iter().enumerate().skip(1) {
                    if bj_v < min_val || (bj_v == min_val && bj_id > min_id) {
                        min_idx = j;
                        min_val = bj_v;
                        min_id = bj_id;
                    }
                }
            }
        }
        buf
    } else if k < n {
        let mut idx: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        idx.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        idx.truncate(k);
        idx
    } else {
        logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect()
    };
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_l = cands[0].1;
    let inv_t = 1.0 / t;
    let mut sum = 0.0f32;
    for (_, v) in &mut cands {
        *v = ((*v - max_l) * inv_t).exp();
        sum += *v;
    }
    let inv_s = 1.0 / sum.max(1e-20);
    for (_, v) in &mut cands { *v *= inv_s; }

    if min_p > 0.0 && min_p < 1.0 {
        let thresh = cands[0].1 * min_p;
        let mut keep = 1usize;
        while keep < cands.len() && cands[keep].1 >= thresh {
            keep += 1;
        }
        cands.truncate(keep);
        let new_s: f32 = cands.iter().map(|&(_, p)| p).sum();
        let inv = 1.0 / new_s.max(1e-20);
        for (_, p) in &mut cands { *p *= inv; }
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &cands {
            cum += p;
            keep += 1;
            if cum >= top_p { break; }
        }
        cands.truncate(keep.max(1));
        let new_s: f32 = cands.iter().map(|&(_, p)| p).sum();
        let inv = 1.0 / new_s.max(1e-20);
        for (_, p) in &mut cands { *p *= inv; }
    }
    cands
}

// Muse-Glimmer-1.5 structural tokens for exact `to=self` thinking-span tracking
pub(crate) const TOK_SPECIAL_MIN: u32 = 200000;
pub(crate) const TOK_EOS: u32 = 200001;
pub(crate) const TOK_EOM: u32 = 200007;
pub(crate) const TOK_EOT: u32 = 200008;
pub(crate) const TOK_START: u32 = 200022;
pub(crate) const TOK_MSG: u32 = 200023;

#[derive(Clone)]
pub(crate) struct MuseThinkState {
    in_header: bool,
    pub(crate) in_think: bool,
    header_overflow: bool,
    header_buf: Vec<u8>,
}

impl MuseThinkState {
    pub(crate) fn from_prompt(prompt: &[u32], tok: &Tokenizer) -> Self {
        let mut st = Self { in_header: false, in_think: false, header_overflow: false, header_buf: Vec::with_capacity(64) };
        let start_pos = prompt.iter().rposition(|&t| matches!(t, TOK_START | TOK_EOM | TOK_EOT | TOK_EOS)).unwrap_or(0);
        for &t in &prompt[start_pos..] {
            st.feed(t, tok);
        }
        st
    }

    pub(crate) fn feed(&mut self, t: u32, tok: &Tokenizer) {
        match t {
            TOK_START => {
                self.in_header = true;
                self.in_think = false;
                self.header_overflow = false;
                self.header_buf.clear();
            }
            TOK_EOM | TOK_EOT | TOK_EOS => {
                self.in_header = false;
                self.in_think = false;
                self.header_overflow = false;
                self.header_buf.clear();
            }
            TOK_MSG => {
                let hdr = String::from_utf8_lossy(&self.header_buf);
                self.in_think = self.in_header
                    && !self.header_overflow
                    && matches!(hdr.trim(), "assistant to=self" | "to=self");
                self.in_header = false;
                self.header_overflow = false;
                self.header_buf.clear();
            }
            _ => {
                if self.in_header {
                    let b = tok.decode_bytes(t);
                    if self.header_buf.len() + b.len() <= 128 {
                        self.header_buf.extend_from_slice(&b);
                    } else {
                        self.header_overflow = true;
                    }
                }
            }
        }
    }
}

pub(crate) fn sample_from_dist(dist: &[(u32, f32)], rng: &mut Rng) -> u32 {
    let mut u = rng.next_f64();
    for &(tid, p) in dist {
        u -= p as f64;
        if u < 0.0 { return tid; }
    }
    dist[0].0
}

pub(crate) fn sample_logits(logits: &[f32], temp: f32, top_k: usize, top_p: f32, min_p: f32, rng: &mut Rng) -> u32 {
    if temp <= 0.0 {
        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v > bv { bv = v; bi = i; }
        }
        return bi as u32;
    }
    let dist = target_dist(logits, temp, top_k, top_p, min_p);
    sample_from_dist(&dist, rng)
}

#[derive(Default)]
pub(crate) struct PromptCache {
    pub(crate) tokens: Vec<u32>,
    pub(crate) eng_ckpt: MusePromptCheckpoint,
    pub(crate) df_ckpt: DraftCheckpoint,
    pub(crate) last_logits: Option<Vec<f32>>,
    pub(crate) kv_id: Option<String>,
}

impl PromptCache {
    pub(crate) fn clear_meta(&mut self) {
        self.tokens.clear();
        self.eng_ckpt.clear();
        self.df_ckpt.clear();
        self.last_logits = None;
        self.kv_id = None;
    }

    pub(crate) fn is_intact(&self, eng: &MuseEngine, cached_tokens: &[u32]) -> bool {
        !self.tokens.is_empty()
            && self.eng_ckpt.is_valid()
            && self.eng_ckpt.pos == self.tokens.len()
            && self.eng_ckpt.pos <= eng.pos
            && cached_tokens.len() >= self.tokens.len()
            && cached_tokens[..self.tokens.len()] == self.tokens[..]
    }
}

fn common_prefix_len(a: &[u32], b: &[u32], limit: usize) -> usize {
    let n = a.len().min(b.len()).min(limit);
    let mut i = 0usize;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

fn restore_draft_or_cold(
    df: &mut Option<DFlash2>,
    ckpt: Option<&DraftCheckpoint>,
    target_pos: usize,
) {
    let Some(d) = df.as_mut() else { return; };
    if let Some(c) = ckpt {
        if c.is_valid() && c.can_rewind(target_pos, d.swa, d.swa_cap) {
            d.restore_checkpoint(c);
            if target_pos < d.injected_pos {
                d.rewind(target_pos);
            }
            return;
        }
    } else if d.can_rewind(target_pos) {
        if target_pos < d.injected_pos {
            d.rewind(target_pos);
        }
        return;
    }
    d.reset();
    d.skip_prefill(target_pos);
}

fn invalidate_beyond(writable_pos: usize, cache: &mut PromptCache, pinned_snap: &mut Option<PromptCache>) {
    if cache.tokens.len() > writable_pos {
        cache.clear_meta();
    }
    if let Some(ps) = pinned_snap.as_mut() {
        if ps.tokens.len() > writable_pos {
            ps.clear_meta();
        }
    }
}

/// Synchronize `eng` + `df` + `cached_tokens` to `prompt` using:
///   1) Exact zero-prefill fast path (live or Turn-Start/Pinned Checkpoint + saved `last_logits`),
///   2) Prefix reuse from live KV, Turn-Start Checkpoint, or Pinned Snapshot Checkpoint
///      (target eligibility is strictly decoupled from DFlash-2 so cold draft NEVER forces a full prefill!),
///   3) Transactional cold prefill fallback (preflights KV allocation before discarding prior state).
/// Returns `(cached_prefix_len, prefill_ms)`.
pub(crate) fn sync_prefix_kv(
    prompt: &[u32],
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    cached_tokens: &mut Vec<u32>,
    cache: &mut PromptCache,
    pinned_snap: &mut Option<PromptCache>,
    need_last_logits: bool,
) -> Result<(usize, f64), &'static str> {
    let t_pre = Instant::now();

    let cache_intact = cache.is_intact(eng, cached_tokens);
    let pin_intact = pinned_snap.as_ref().map_or(false, |ps| ps.is_intact(eng, cached_tokens));
    if pinned_snap.is_some() && !pin_intact {
        if let Some(ps) = pinned_snap.as_mut() {
            ps.clear_meta();
        }
    }

    // ---- 1. Exact-match zero-prefill fast path (0 forward passes, bit-exact logits!) ----
    if !prompt.is_empty() {
        // 1a. Live engine already sits at exact `prompt` with valid logits (if required)
        if cached_tokens.as_slice() == prompt
            && eng.pos == prompt.len()
            && (!need_last_logits || eng.has_valid_logits())
        {
            // Any checkpoint extending past `prompt.len()` will be overwritten once caller decodes!
            invalidate_beyond(prompt.len(), cache, pinned_snap);
            restore_draft_or_cold(df, None, prompt.len());
            if cache.tokens != prompt || cache.eng_ckpt.pos != prompt.len() {
                if eng.try_save_checkpoint(&mut cache.eng_ckpt) {
                    if let Some(d) = df.as_ref() {
                        if !d.try_save_checkpoint(&mut cache.df_ckpt) {
                            cache.df_ckpt.clear();
                        }
                    } else {
                        cache.df_ckpt.clear();
                    }
                    cache.tokens.clear();
                    cache.tokens.extend_from_slice(prompt);
                    cache.last_logits = if eng.has_valid_logits() { Some(eng.logits().to_vec()) } else { None };
                    cache.kv_id = None;
                }
            } else if need_last_logits && cache.last_logits.is_none() && eng.has_valid_logits() {
                cache.last_logits = Some(eng.logits().to_vec());
            }
            return Ok((prompt.len(), t_pre.elapsed().as_secs_f64() * 1000.0));
        }

        // 1b. Turn-Start Checkpoint exact match
        if cache_intact
            && cache.tokens.as_slice() == prompt
            && (!need_last_logits || cache.last_logits.is_some())
        {
            eng.restore_checkpoint(&cache.eng_ckpt);
            restore_draft_or_cold(df, Some(&cache.df_ckpt), prompt.len());
            if need_last_logits {
                eng.install_logits(cache.last_logits.as_ref().unwrap());
            }
            cached_tokens.clear();
            cached_tokens.extend_from_slice(prompt);
            // Invalidate any longer pinned snapshot whose Global NoPE ownership extends past `prompt.len()`.
            invalidate_beyond(prompt.len(), cache, pinned_snap);
            return Ok((prompt.len(), t_pre.elapsed().as_secs_f64() * 1000.0));
        }

        // 1c. Pinned Snapshot Checkpoint exact match (survives arbitrary generations past the snapshot!)
        if pin_intact {
            let ps = pinned_snap.as_ref().unwrap();
            if ps.tokens.as_slice() == prompt && (!need_last_logits || ps.last_logits.is_some()) {
                eng.restore_checkpoint(&ps.eng_ckpt);
                restore_draft_or_cold(df, Some(&ps.df_ckpt), prompt.len());
                if need_last_logits {
                    eng.install_logits(ps.last_logits.as_ref().unwrap());
                }
                cached_tokens.clear();
                cached_tokens.extend_from_slice(prompt);
                // Invalidate any longer Turn-Start checkpoint whose Global NoPE ownership extends past `prompt.len()`.
                invalidate_beyond(prompt.len(), cache, pinned_snap);
                return Ok((prompt.len(), t_pre.elapsed().as_secs_f64() * 1000.0));
            }
        }
    }

    // ---- 2. Prefix reuse selection (Target KV eligibility strictly decoupled from DFlash-2!) ----
    let max_lcp = if need_last_logits { prompt.len().saturating_sub(1) } else { prompt.len() };

    let lcp_cur = common_prefix_len(cached_tokens, prompt, max_lcp);
    let can_reuse_cur = lcp_cur > 0 && eng.can_rewind(lcp_cur);

    let lcp_ckpt = if cache_intact { common_prefix_len(&cache.tokens, prompt, max_lcp) } else { 0 };
    let can_reuse_ckpt = cache_intact && lcp_ckpt > 0 && cache.eng_ckpt.can_rewind(lcp_ckpt);

    let lcp_pin = if pin_intact {
        common_prefix_len(&pinned_snap.as_ref().unwrap().tokens, prompt, max_lcp)
    } else {
        0
    };
    let can_reuse_pin = pin_intact
        && lcp_pin > 0
        && pinned_snap.as_ref().unwrap().eng_ckpt.can_rewind(lcp_pin);

    // Pick the longest reusable target prefix (tie-break: live > turn-start ckpt > pinned snap)
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ReuseSrc { None, Live, Cache, Pin }
    let mut best_src = ReuseSrc::None;
    let mut best_lcp = 0usize;
    if can_reuse_cur && lcp_cur > best_lcp {
        best_src = ReuseSrc::Live;
        best_lcp = lcp_cur;
    }
    if can_reuse_ckpt && lcp_ckpt > best_lcp {
        best_src = ReuseSrc::Cache;
        best_lcp = lcp_ckpt;
    }
    if can_reuse_pin && lcp_pin > best_lcp {
        best_src = ReuseSrc::Pin;
        best_lcp = lcp_pin;
    }

    // Special case (P0.5): if a loaded pinned snapshot had `FLAG_HAS_LOGITS == 0` and caller requests
    // the exact pinned prompt with `need_last_logits == true`, we replay only the final token `[N-1]`
    // and then refresh the pinned checkpoint + logits so `kv_id` stays valid instead of self-invalidating!
    let refresh_pin_kv_id: Option<String> = if need_last_logits && pin_intact {
        let ps = pinned_snap.as_ref().unwrap();
        if ps.tokens.as_slice() == prompt && ps.last_logits.is_none() {
            ps.kv_id.clone()
        } else {
            None
        }
    } else {
        None
    };

    let start_idx = match best_src {
        ReuseSrc::Live => {
            if !eng.try_grow_kv(prompt.len()) {
                return Err("kv buffer allocation failed during prompt prefill");
            }
            if best_lcp < eng.pos {
                eng.rewind(best_lcp);
                cached_tokens.truncate(best_lcp);
            }
            restore_draft_or_cold(df, None, best_lcp);
            invalidate_beyond(best_lcp, cache, pinned_snap);
            best_lcp
        }
        ReuseSrc::Cache => {
            if !eng.try_grow_kv(prompt.len()) {
                return Err("kv buffer allocation failed during prompt prefill");
            }
            eng.restore_checkpoint(&cache.eng_ckpt);
            if best_lcp < cache.eng_ckpt.pos {
                eng.rewind(best_lcp);
            }
            restore_draft_or_cold(df, Some(&cache.df_ckpt), best_lcp);
            cached_tokens.clear();
            cached_tokens.extend_from_slice(&cache.tokens[..best_lcp]);
            invalidate_beyond(best_lcp, cache, pinned_snap);
            best_lcp
        }
        ReuseSrc::Pin => {
            if !eng.try_grow_kv(prompt.len()) {
                return Err("kv buffer allocation failed during prompt prefill");
            }
            let ps = pinned_snap.as_ref().unwrap();
            eng.restore_checkpoint(&ps.eng_ckpt);
            if best_lcp < ps.eng_ckpt.pos {
                eng.rewind(best_lcp);
            }
            restore_draft_or_cold(df, Some(&ps.df_ckpt), best_lcp);
            cached_tokens.clear();
            cached_tokens.extend_from_slice(&ps.tokens[..best_lcp]);
            invalidate_beyond(best_lcp, cache, pinned_snap);
            best_lcp
        }
        ReuseSrc::None => {
            // Transactional cold preflight: allocate new KV buffer BEFORE discarding prior live state!
            if !eng.try_prepare_fresh_kv(prompt.len()) {
                return Err("kv buffer allocation failed during prompt prefill");
            }
            if let Some(d) = df.as_mut() { d.reset(); }
            cached_tokens.clear();
            cache.clear_meta();
            if let Some(ps) = pinned_snap.as_mut() {
                ps.clear_meta();
            }
            0
        }
    };

    let bs = engine::MAX_BATCH;
    let mut p_off = start_idx;
    let inject_start = df.as_ref().map_or(usize::MAX, |d| prompt.len().saturating_sub(d.swa_cap));
    while p_off < prompt.len() {
        let end = (p_off + bs).min(prompt.len());
        let is_last = end == prompt.len();
        let need_inject = df.is_some() && end > inject_start;
        let p0 = eng.pos;
        let lmode = if is_last && need_last_logits { 1 } else { 0 };
        eng.forward_batch(&prompt[p_off..end], lmode, need_inject);
        if let Some(d) = df.as_mut() {
            if need_inject {
                d.inject(&eng.tap_buf, p0, end - p_off);
            } else {
                d.skip_prefill(end - p_off);
            }
        }
        p_off = end;
    }
    if start_idx < prompt.len() {
        cached_tokens.extend_from_slice(&prompt[start_idx..]);
    }
    if start_idx < prompt.len() || cache.tokens != prompt || cache.eng_ckpt.pos != prompt.len() {
        let eng_ok = eng.try_save_checkpoint(&mut cache.eng_ckpt);
        if eng_ok {
            if let Some(d) = df.as_ref() {
                if !d.try_save_checkpoint(&mut cache.df_ckpt) {
                    cache.df_ckpt.clear();
                }
            } else {
                cache.df_ckpt.clear();
            }
            cache.tokens.clear();
            cache.tokens.extend_from_slice(prompt);
            cache.last_logits = if need_last_logits && eng.has_valid_logits() {
                Some(eng.logits().to_vec())
            } else {
                None
            };
            cache.kv_id = None;
        } else {
            cache.clear_meta();
        }
    } else if need_last_logits && eng.has_valid_logits() {
        cache.last_logits = Some(eng.logits().to_vec());
    }

    // If we just reconstructed the final token logits for a missing-logits pinned snapshot,
    // rebuild `pinned_snap` consistently so `kv_id` remains valid and future exact calls hit 0-forward fast path!
    if let Some(kv_id) = refresh_pin_kv_id {
        if let Some(ps) = pinned_snap.as_mut() {
            if eng.try_save_checkpoint(&mut ps.eng_ckpt) {
                if let Some(d) = df.as_ref() {
                    if !d.try_save_checkpoint(&mut ps.df_ckpt) {
                        ps.df_ckpt.clear();
                    }
                } else {
                    ps.df_ckpt.clear();
                }
                ps.tokens.clear();
                ps.tokens.extend_from_slice(prompt);
                ps.last_logits = if eng.has_valid_logits() { Some(eng.logits().to_vec()) } else { None };
                ps.kv_id = Some(kv_id);
            }
        }
    }
    Ok((start_idx, t_pre.elapsed().as_secs_f64() * 1000.0))
}

pub fn serve(eng: &mut MuseEngine, mut df: Option<DFlash2>, port: u16, think_alpha: f32, kv_dir: Option<PathBuf>) {
    let tok = Tokenizer::load(&eng.gguf);
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).expect("bind server port");
    eprintln!(
        "[muse-metal serve] listening on http://{addr} (ctx={}, draft={}, think_alpha={:.3}, kv_dir={})",
        eng.max_ctx,
        df.is_some(),
        think_alpha,
        kv_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "disabled".to_string())
    );

    let mut cached_tokens: Vec<u32> = Vec::new();
    let mut cache = PromptCache::default();
    let mut pinned_snap: Option<PromptCache> = None;
    let mut active_session: Option<ActiveSession> = None;
    let mut next_session_id: u64 = 1;

    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue; };
        let _ = handle_conn(
            stream, eng, &mut df, &tok, &mut cached_tokens, &mut cache, &mut pinned_snap,
            &mut active_session, &mut next_session_id, think_alpha, kv_dir.as_deref(),
        );
    }
}

struct SessionSlotState {
    committed_tokens: Vec<u32>,
    rng: Rng,
    initialized: bool,
}

pub(crate) struct ActiveSession {
    session_id: u64,
    prefix: Vec<u32>,
    prefix_logits: Vec<f32>,
    base_ckpt: MusePromptCheckpoint,
    df_base_ckpt: DraftCheckpoint,
    draft_pool: Option<DraftSwarmPool>,
    swarm: crate::engine::SwarmState,
    slots: Vec<SessionSlotState>,
}

/// Default per-worker speculative tree size `K` for `B = active_len` (`2..=4`, `B * K <= 64`).
/// `B = 2` uses `K = 8` (`M = 16` target + `14`-row `NRB=16` draft head); `B = 3, 4` use full `K = 16`.
pub(crate) fn default_multi_tree_k(active_len: usize, block_size: usize) -> usize {
    let desired = match active_len {
        2 => 8,
        3 | 4 => 16,
        _ => 1,
    };
    desired.min(block_size).min(engine::MAX_BATCH / active_len.max(1))
}

pub(crate) struct MultiTreeWorkerOut {
    pub emitted: Vec<u32>,
    pub committed: Vec<u32>,
    pub next_pending: Option<u32>,
    pub finish_reason: Option<&'static str>,
}

pub(crate) enum MultiTreeRoundOut {
    Fallback,
    Done {
        #[allow(dead_code)]
        eff_k: usize,
        total_emitted: usize,
        workers: Vec<MultiTreeWorkerOut>,
    },
}

/// Execute ONE batched multi-tree speculative round across `2 <= active_slots.len() <= 4` workers!
/// Enforces every Astra P0 invariant:
/// - Preflights swarm KV growth BEFORE drafting or consuming any RNG (clean `Fallback` on OOM or tight ctx)
/// - Exact target distribution (`lenient = 0`) via caller's per-worker `sample_worker` closure
/// - Immediate stop / `rem_gen` / `max_tail` termination with ZERO surplus RNG draws
/// - Single-dispatch ragged `SPEC_KV -> SWARM_KV` commit (+64 SWA mirror) + single batched DFlash-2 tap inject!
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_multi_tree_round<F>(
    eng: &mut MuseEngine,
    df: &DFlash2,
    pool: &mut DraftSwarmPool,
    swarm: &mut crate::engine::SwarmState,
    base_df_ckpt: Option<&DraftCheckpoint>,
    active_slots: &[u32],
    anchors: &[u32],
    rem_gens: &[usize],
    export_to_swarm: bool,
    override_tree_k: Option<usize>,
    stop_tokens: &[u32],
    mut sample_worker: F,
) -> MultiTreeRoundOut
where
    F: FnMut(usize, &[f32]) -> u32,
{
    let nw = active_slots.len();
    if !(2..=4).contains(&nw) || nw > pool.max_slots || anchors.len() != nw || rem_gens.len() != nw {
        return MultiTreeRoundOut::Fallback;
    }
    let desired_k = override_tree_k
        .unwrap_or_else(|| default_multi_tree_k(nw, df.block_size))
        .min(df.block_size)
        .min(engine::MAX_BATCH / nw);
    let min_rem_cap = active_slots
        .iter()
        .map(|&s| {
            let st = swarm.worker_steps[s as usize];
            swarm
                .max_tail
                .saturating_sub(st)
                .min(eng.max_ctx.saturating_sub(swarm.prefix_len + st))
        })
        .min()
        .unwrap_or(0);
    let eff_k = desired_k.min(min_rem_cap);
    if eff_k < 2 {
        return MultiTreeRoundOut::Fallback;
    }

    // Atomic KV preflight BEFORE drafting or touching any RNG!
    let max_needed_step = active_slots
        .iter()
        .map(|&s| swarm.worker_steps[s as usize] + eff_k - 1)
        .max()
        .unwrap_or(0);
    if max_needed_step >= swarm.global_cap && !eng.try_grow_swarm(swarm, max_needed_step) {
        let _ = eng.try_shrink_kv_to(swarm.prefix_len);
        if !eng.try_grow_swarm(swarm, max_needed_step) {
            return MultiTreeRoundOut::Fallback;
        }
    }

    let lanes = df.acquire_swarm_lanes(pool, active_slots, swarm.prefix_len, &swarm.worker_steps, base_df_ckpt);
    let trees = df.draft_trees_batch(pool, &eng.w_buf, eng.emb, eng.out_w, &lanes, anchors, eff_k);
    eng.forward_swarm_tree_verify(swarm, &pool.verify_logits_buf, active_slots, &trees, eff_k, None);

    let mut workers_out: Vec<MultiTreeWorkerOut> = Vec::with_capacity(nw);
    let mut commit_src_rows: Vec<u32> = Vec::with_capacity(nw * eff_k);
    let mut commit_dst_slots: Vec<u32> = Vec::with_capacity(nw * eff_k);
    let mut commit_dst_steps: Vec<u32> = Vec::with_capacity(nw * eff_k);
    let mut commit_lanes: Vec<u32> = Vec::with_capacity(nw * eff_k);
    let mut commit_abs_pos: Vec<u32> = Vec::with_capacity(nw * eff_k);
    let mut total_emitted = 0usize;

    for wi in 0..nw {
        let slot = active_slots[wi];
        let su = slot as usize;
        let lane = lanes[wi];
        let step0 = swarm.worker_steps[su];
        let max_emit = rem_gens[wi];

        let mut local_path: Vec<usize> = Vec::with_capacity(eff_k);
        let mut emitted: Vec<u32> = Vec::with_capacity(eff_k);
        local_path.push(0);
        let mut cur = 0usize;
        let mut terminal: Option<&'static str> = None;
        let mut next_pending: Option<u32> = None;

        loop {
            let logits = pool.verify_logits_row(wi * eff_k + cur);
            let y = sample_worker(wi, logits);
            emitted.push(y);
            if stop_tokens.contains(&y) {
                terminal = Some("stop");
                break;
            }
            if emitted.len() >= max_emit || step0 + local_path.len() >= swarm.max_tail {
                terminal = Some("length");
                break;
            }
            if let Some(&ch) = trees[wi].children[cur].iter().find(|&&c| trees[wi].toks[c] == y) {
                local_path.push(ch);
                cur = ch;
            } else {
                next_pending = Some(y);
                break;
            }
        }

        total_emitted += emitted.len();
        let mut committed: Vec<u32> = Vec::new();
        if terminal.is_none() || export_to_swarm {
            committed.reserve(local_path.len());
            for (ci, &ni) in local_path.iter().enumerate() {
                let st = step0 + ci;
                commit_src_rows.push((wi * eff_k + ni) as u32);
                commit_dst_slots.push(slot);
                commit_dst_steps.push(st as u32);
                commit_lanes.push(lane);
                commit_abs_pos.push((swarm.prefix_len + st) as u32);
                committed.push(trees[wi].toks[ni]);
            }
        } else {
            pool.invalidate_slot(su);
        }

        workers_out.push(MultiTreeWorkerOut {
            emitted,
            committed,
            next_pending,
            finish_reason: terminal,
        });
    }

    if !commit_src_rows.is_empty() {
        eng.commit_swarm_tree_kv(swarm, &commit_src_rows, &commit_dst_slots, &commit_dst_steps);
        df.inject_swarm_batch(pool, &eng.tap_buf, &commit_lanes, &commit_abs_pos);
    }

    MultiTreeRoundOut::Done {
        eff_k,
        total_emitted,
        workers: workers_out,
    }
}

#[derive(Default, Debug, Clone)]
pub(crate) struct B1GearShiftOut {
    pub finish_reason: Option<&'static str>,
    pub b1_tail_tokens: usize,
    pub tree_rounds: usize,
    pub scalar_steps: usize,
    pub total_acc: usize,
    pub gear_shift_ms: f64,
    pub export_ms: f64,
    pub fallback_count: usize,
    pub lenient_hits: usize,
}

/// Shared strict `B=1` DFlash-2 Tree N=16 straggler continuation helper for `/swarm_generate` and `/session/step`.
/// Enforces:
/// - Strict target distribution (`think_alpha = 0.0`, `lenient_hits = 0`)
/// - Exact terminal-boundary tree walk (zero surplus RNG draws; final emitted token stays uncommitted)
/// - Lossless SWA + Global KV stage-in / export (guaranteed pre-round swarm capacity in session mode)
/// - Always restores BOTH `base_ckpt` and `df_base_ckpt` on exit so prefix caches stay 100% intact.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_b1_dflash_tail(
    eng: &mut MuseEngine,
    df: &mut DFlash2,
    swarm: &mut crate::engine::SwarmState,
    slot: usize,
    base_ckpt: &MusePromptCheckpoint,
    df_base_ckpt: &DraftCheckpoint,
    pending: &mut u32,
    gen: &mut Vec<u32>,
    mut committed_tokens: Option<&mut Vec<u32>>,
    max_gen: usize,
    export_to_swarm: bool,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    stop_tokens: &[u32],
    rng: &mut Rng,
) -> B1GearShiftOut {
    let mut out = B1GearShiftOut::default();
    let prefix_len = swarm.prefix_len;
    let start_step = swarm.worker_steps[slot];

    if gen.len() >= max_gen || start_step >= swarm.max_tail {
        out.finish_reason = Some("length");
        return out;
    }
    if !base_ckpt.is_valid()
        || base_ckpt.pos != prefix_len
        || !df_base_ckpt.is_valid()
        || df_base_ckpt.injected_pos != prefix_len
    {
        out.fallback_count = 1;
        return out;
    }

    let bs = df.block_size;
    let rem_ctx0 = eng.max_ctx.saturating_sub(prefix_len + start_step);
    if rem_ctx0 == 0 {
        out.finish_reason = Some("length");
        return out;
    }
    if export_to_swarm && rem_ctx0 < bs {
        out.fallback_count = 1;
        return out;
    }

    // In session mode, ensure round-1 swarm capacity BEFORE staging so OOM fails cleanly with zero blit cost.
    if export_to_swarm {
        let rem_gen0 = max_gen - gen.len();
        let rem_tail0 = swarm.max_tail - start_step;
        let first_max_commit = bs.min(rem_gen0).min(rem_tail0);
        if start_step + first_max_commit > swarm.global_cap
            && !eng.try_grow_swarm(swarm, start_step + first_max_commit - 1)
        {
            out.fallback_count = 1;
            return out;
        }
    }

    let t_gs = Instant::now();
    let mut fell_back = false;
    let mut staged = rem_ctx0 >= bs && eng.stage_swarm_slot_in(swarm, slot, base_ckpt, bs);
    if !staged && !export_to_swarm {
        // One-shot mode: if `< bs` native ctx slots remain OR full-block KV growth fails, still try
        // 1-token staging so scalar decoding can finish directly on the staged engine without swarm growth!
        if eng.stage_swarm_slot_in(swarm, slot, base_ckpt, 1) {
            staged = true;
            fell_back = true;
        }
    }
    if !staged {
        out.fallback_count = 1;
        return out;
    }
    if !fell_back {
        if start_step > 0 {
            df.reset();
            df.skip_prefill(prefix_len + start_step);
        } else if df.injected_pos != prefix_len {
            df.restore_checkpoint(df_base_ckpt);
        }
    }
    out.gear_shift_ms = t_gs.elapsed().as_secs_f64() * 1000.0;

    let mut cur_step = start_step;
    let mut commit_path: Vec<usize> = Vec::with_capacity(bs);

    while !fell_back {
        let rem_gen = max_gen.saturating_sub(gen.len());
        let rem_tail = swarm.max_tail.saturating_sub(cur_step);
        if rem_gen == 0 || rem_tail == 0 {
            out.finish_reason = Some("length");
            break;
        }
        let p0 = eng.pos;
        debug_assert_eq!(p0, prefix_len + cur_step);
        debug_assert_eq!(df.injected_pos, p0);

        let rem_ctx = eng.max_ctx.saturating_sub(p0);
        if rem_ctx < bs {
            fell_back = true;
            break;
        }
        let max_round_commit = bs.min(rem_gen).min(rem_tail);
        if !eng.try_grow_kv(p0 + bs) {
            fell_back = true;
            break;
        }
        if export_to_swarm
            && cur_step + max_round_commit > swarm.global_cap
            && !eng.try_grow_swarm(swarm, cur_step + max_round_commit - 1)
        {
            fell_back = true;
            break;
        }

        let tree = df.draft_tree(&eng.w_buf, eng.emb, eng.out_w, *pending, p0);
        eng.forward_batch_tree(&tree.toks, &tree.depth, &tree.mask, 2, true);

        // Strict target walk: check stop/max_gen/max_tail IMMEDIATELY per step so we NEVER draw
        // surplus RNG or commit a terminal emitted token!
        commit_path.clear();
        commit_path.push(0);
        let mut cur = 0usize;
        let mut emitted = 0usize;
        let mut terminal: Option<&'static str> = None;

        loop {
            let y = if temp <= 0.0 {
                eng.argmax_slot(cur).0
            } else {
                sample_logits(eng.logits_slot(cur), temp, top_k, top_p, min_p, rng)
            };
            gen.push(y);
            emitted += 1;

            if stop_tokens.contains(&y) {
                terminal = Some("stop");
                break;
            }
            if gen.len() >= max_gen || cur_step + commit_path.len() >= swarm.max_tail {
                terminal = Some("length");
                break;
            }
            if let Some(&ch) = tree.children[cur].iter().find(|&&c| tree.toks[c] == y) {
                commit_path.push(ch);
                cur = ch;
            } else {
                *pending = y;
                break;
            }
        }

        let commit_n = commit_path.len();
        debug_assert_eq!(commit_n, emitted);
        if let Some(ct) = committed_tokens.as_deref_mut() {
            for &ni in &commit_path {
                ct.push(tree.toks[ni]);
            }
        }
        if terminal.is_none() || export_to_swarm {
            eng.compact_tree_commit(p0, &commit_path);
            if terminal.is_none() {
                df.inject(&eng.tap_buf, p0, commit_n);
            }
        }
        cur_step += commit_n;
        out.tree_rounds += 1;
        out.total_acc += commit_n;
        out.b1_tail_tokens += emitted;

        if let Some(fin) = terminal {
            out.finish_reason = Some(fin);
            break;
        }
    }

    // One-shot mode (`export_to_swarm == false`): if we exited the tree loop due to `< bs` ctx
    // or `try_grow_kv(p0 + bs)` OOM, finish directly on the already-staged engine via scalar m=1
    // before falling back or declaring OOM (avoids needless swarm growth during one-shot OOM!).
    if fell_back && !export_to_swarm {
        while gen.len() < max_gen && cur_step < swarm.max_tail && eng.pos < eng.max_ctx {
            if !eng.try_grow_kv(eng.pos + 1) {
                break;
            }
            eng.forward_batch(&[*pending], 1, false);
            cur_step += 1;
            out.scalar_steps += 1;
            let nt = sample_logits(eng.logits(), temp, top_k, top_p, min_p, rng);
            gen.push(nt);
            out.b1_tail_tokens += 1;
            if stop_tokens.contains(&nt) {
                out.finish_reason = Some("stop");
                fell_back = false;
                break;
            }
            if gen.len() >= max_gen || cur_step >= swarm.max_tail {
                out.finish_reason = Some("length");
                fell_back = false;
                break;
            }
            *pending = nt;
        }
    }

    let t_exp = Instant::now();
    if export_to_swarm {
        if cur_step > start_step {
            eng.export_swarm_slot_out(swarm, slot, start_step, cur_step);
        }
        eng.restore_checkpoint(base_ckpt);
        df.restore_checkpoint(df_base_ckpt);
        if fell_back {
            let _ = eng.try_shrink_kv_to(prefix_len);
            out.fallback_count = 1;
        }
    } else {
        if fell_back {
            // Still unfinished after scalar fallback -> export if swarm can hold it, else return OOM.
            let can_export = cur_step == start_step
                || cur_step <= swarm.global_cap
                || eng.try_grow_swarm(swarm, cur_step - 1);
            if can_export {
                if cur_step > start_step {
                    eng.export_swarm_slot_out(swarm, slot, start_step, cur_step);
                }
                out.fallback_count = 1;
            } else {
                out.finish_reason = Some("oom");
                out.fallback_count = 1;
            }
        }
        eng.restore_checkpoint(base_ckpt);
        df.restore_checkpoint(df_base_ckpt);
        if fell_back {
            let _ = eng.try_shrink_kv_to(prefix_len);
        }
    }
    out.export_ms = t_exp.elapsed().as_secs_f64() * 1000.0;
    out
}

fn handle_conn(
    mut stream: TcpStream,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    tok: &Tokenizer,
    cached_tokens: &mut Vec<u32>,
    cache: &mut PromptCache,
    pinned_snap: &mut Option<PromptCache>,
    active_session: &mut Option<ActiveSession>,
    next_session_id: &mut u64,
    think_alpha: f32,
    kv_dir: Option<&Path>,
) -> std::io::Result<()> {
    const MAX_HTTP_BODY_BYTES: usize = 256 * 1024 * 1024;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 { return Ok(()); }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_resp(&mut stream, 400, r#"{"error":"bad request"}"#);
    }
    let (method, path) = (parts[0], parts[1]);

    let mut content_len: Option<usize> = None;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let tr = line.trim();
        if tr.is_empty() { break; }
        if let Some((k, v)) = tr.split_once(':') {
            if k.eq_ignore_ascii_case("transfer-encoding") {
                return write_resp(&mut stream, 400, r#"{"error":"transfer-encoding not supported"}"#);
            }
            if k.eq_ignore_ascii_case("content-length") {
                match v.trim().parse::<usize>() {
                    Ok(n) => {
                        if let Some(prev) = content_len {
                            if prev != n {
                                return write_resp(&mut stream, 400, r#"{"error":"conflicting content-length headers"}"#);
                            }
                        }
                        content_len = Some(n);
                    }
                    Err(_) => return write_resp(&mut stream, 400, r#"{"error":"invalid content-length"}"#),
                }
            }
        }
    }
    let content_len = content_len.unwrap_or(0);
    if content_len > MAX_HTTP_BODY_BYTES {
        return write_resp(&mut stream, 413, r#"{"error":"request body too large"}"#);
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        if reader.read_exact(&mut body).is_err() {
            return write_resp(&mut stream, 400, r#"{"error":"truncated request body"}"#);
        }
    }
    let body_str = String::from_utf8_lossy(&body);

    match (method, path) {
        ("GET", "/health") => write_resp(&mut stream, 200, r#"{"status":"ok"}"#),
        ("POST", "/tokenize") => {
            let text = json_get_str(&body_str, "text").unwrap_or_default();
            let ids = tok.encode(&text, true);
            let mut out = String::with_capacity(ids.len() * 7 + 16);
            out.push_str(r#"{"tokens":["#);
            for (i, id) in ids.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push_str(&id.to_string());
            }
            out.push_str("]}");
            write_resp(&mut stream, 200, &out)
        }
        ("POST", "/detokenize") => {
            let ids = json_get_u32_array(&body_str, "tokens").unwrap_or_default();
            let mut bytes = Vec::new();
            for id in ids { bytes.extend_from_slice(&tok.decode_bytes(id)); }
            let text = String::from_utf8_lossy(&bytes);
            let out = format!(r#"{{"text":{}}}"#, json_escape(&text));
            write_resp(&mut stream, 200, &out)
        }
        ("POST", "/generate") => {
            let (code, resp) = handle_generate(&body_str, eng, df, tok, cached_tokens, cache, pinned_snap, think_alpha);
            write_resp(&mut stream, code, &resp)
        }
        ("POST", "/swarm_generate") => {
            let (code, resp) = handle_swarm_generate(&body_str, eng, df, tok, cached_tokens, cache, pinned_snap, think_alpha);
            write_resp(&mut stream, code, &resp)
        }
        ("POST", "/session/open") => {
            let (code, resp) = handle_session_open(&body_str, eng, df, cached_tokens, cache, pinned_snap, active_session, next_session_id);
            write_resp(&mut stream, code, &resp)
        }
        ("POST", "/session/step") => {
            let resp = handle_session_step(&body_str, eng, df, cached_tokens, cache, pinned_snap, active_session);
            write_resp(&mut stream, 200, &resp)
        }
        ("POST", "/session/drop_slot") => {
            let resp = handle_session_drop_slot(&body_str, active_session);
            write_resp(&mut stream, 200, &resp)
        }
        ("POST", "/session/close") => {
            let resp = handle_session_close(&body_str, active_session);
            write_resp(&mut stream, 200, &resp)
        }
        ("POST", "/kv/save") => {
            let (code, resp) = handle_kv_save(&body_str, kv_dir, eng, df, cached_tokens, cache, pinned_snap, active_session);
            write_resp(&mut stream, code, &resp)
        }
        ("POST", "/kv/load") => {
            let (code, resp) = handle_kv_load(&body_str, kv_dir, eng, df, cached_tokens, cache, pinned_snap, active_session);
            write_resp(&mut stream, code, &resp)
        }
        ("POST", "/kv/info") => {
            let (code, resp) = handle_kv_info(&body_str, kv_dir, eng, df);
            write_resp(&mut stream, code, &resp)
        }
        _ => write_resp(&mut stream, 404, r#"{"error":"not found"}"#),
    }
}

fn resolve_prompt_or_kv_id(
    body: &str,
    tokens_key: &str,
    suffix_key: &str,
    eng: &MuseEngine,
    cached_tokens: &[u32],
    pinned_snap: &Option<PromptCache>,
) -> Result<Vec<u32>, (u16, String)> {
    if find_json_key(body, "kv_id").is_some() {
        if find_json_key(body, tokens_key).is_some() {
            return Err((
                400,
                format!(r#"{{"error":"specify either '{}' or 'kv_id', not both"}}"#, tokens_key),
            ));
        }
        let Some(req_id) = json_get_str(body, "kv_id") else {
            return Err((400, r#"{"error":"invalid kv_id"}"#.to_string()));
        };
        let Some(ps) = pinned_snap.as_ref() else {
            let msg = format!("no loaded snapshot matches kv_id {req_id}");
            return Err((409, format!(r#"{{"error":{}}}"#, json_escape(&msg))));
        };
        if !ps.is_intact(eng, cached_tokens) || ps.kv_id.as_deref() != Some(req_id.as_str()) {
            let msg = format!("stale or mismatched kv_id {req_id}");
            return Err((409, format!(r#"{{"error":{}}}"#, json_escape(&msg))));
        }
        let suffix = if find_json_key(body, suffix_key).is_some() {
            match json_get_u32_array(body, suffix_key) {
                Some(v) => v,
                None => {
                    let msg = format!("invalid '{suffix_key}' array");
                    return Err((400, format!(r#"{{"error":{}}}"#, json_escape(&msg))));
                }
            }
        } else {
            Vec::new()
        };
        let mut out = Vec::with_capacity(ps.tokens.len() + suffix.len());
        out.extend_from_slice(&ps.tokens);
        out.extend_from_slice(&suffix);
        return Ok(out);
    }
    Ok(json_get_u32_array(body, tokens_key).unwrap_or_default())
}

pub(crate) fn handle_kv_save(
    body: &str,
    kv_dir: Option<&Path>,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    cached_tokens: &mut Vec<u32>,
    cache: &mut PromptCache,
    pinned_snap: &mut Option<PromptCache>,
    active_session: &Option<ActiveSession>,
) -> (u16, String) {
    let Some(dir) = kv_dir else {
        return (403, r#"{"error":"KV persistence disabled (start server with --kv-dir <DIR>)"}"#.to_string());
    };
    let Some(name) = json_get_str(body, "name") else {
        return (400, r#"{"error":"missing snapshot 'name'"}"#.to_string());
    };
    if let Err(e) = kv_snap::validate_snapshot_name(&name) {
        return (400, format!(r#"{{"error":{}}}"#, json_escape(&e)));
    }
    // Preflight snapshot destination & exclusive temp file BEFORE mutating GPU/KV state!
    let staged_file = match kv_snap::begin_save_file(dir, &name) {
        Ok(f) => f,
        Err(e) => return (500, format!(r#"{{"error":{}}}"#, json_escape(&e))),
    };
    // Preflight pin checkpoint allocation BEFORE prefilling/saving so HTTP 200 never returns an unusable kv_id!
    let mut prealloc_pin_buf: Option<crate::metal::Buf> = None;
    if active_session.is_none() && !pinned_snap.as_ref().map_or(false, |p| p.eng_ckpt.has_buf()) {
        if eng.fail_ckpt_alloc {
            return (500, r#"{"error":"pin checkpoint buffer allocation failed (injected OOM)"}"#.to_string());
        }
        let ckpt_bytes = eng.swa_ckpt_bytes();
        match eng.gpu.try_buffer(ckpt_bytes) {
            Some(buf) => prealloc_pin_buf = Some(buf),
            None => return (500, r#"{"error":"pin checkpoint buffer allocation failed"}"#.to_string()),
        }
    }

    let mut prefill_ms = 0.0f64;
    if find_json_key(body, "tokens").is_some() {
        if active_session.is_some() {
            return (409, r#"{"error":"cannot prefill/mutate KV via /kv/save with tokens while a session is active"}"#.to_string());
        }
        let Some(tokens) = json_get_u32_array(body, "tokens") else {
            return (400, r#"{"error":"invalid 'tokens' array"}"#.to_string());
        };
        if tokens.is_empty() || tokens.len() > eng.max_ctx {
            return (400, format!(r#"{{"error":"tokens len {} out of 1..={}"}}"#, tokens.len(), eng.max_ctx));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| (t as usize) >= eng.n_vocab) {
            return (400, format!(r#"{{"error":"token id {bad} >= vocab {}"}}"#, eng.n_vocab));
        }
        match sync_prefix_kv(&tokens, eng, df, cached_tokens, cache, pinned_snap, true) {
            Ok((_, ms)) => prefill_ms = ms,
            Err(msg) => return (500, format!(r#"{{"error":{}}}"#, json_escape(msg))),
        }
    } else if cached_tokens.is_empty() || cached_tokens.len() != eng.pos {
        return (
            409,
            format!(
                r#"{{"error":"no committed KV state to save (cached_tokens={}, eng.pos={})"}}"#,
                cached_tokens.len(),
                eng.pos
            ),
        );
    }

    let last_logits_owned: Option<Vec<f32>> = if eng.has_valid_logits() {
        Some(eng.logits().to_vec())
    } else if cache.tokens == *cached_tokens && cache.last_logits.is_some() {
        cache.last_logits.clone()
    } else if pinned_snap.as_ref().map_or(false, |ps| ps.tokens == *cached_tokens && ps.last_logits.is_some()) {
        pinned_snap.as_ref().unwrap().last_logits.clone()
    } else {
        None
    };

    let res = match kv_snap::save_kv_snapshot_into(staged_file, dir, cached_tokens, last_logits_owned.as_deref(), eng, df) {
        Ok(r) => r,
        Err(e) => return (500, format!(r#"{{"error":{}}}"#, json_escape(&e))),
    };

    // Pin the saved snapshot so immediate kv_id suffix queries reuse it without reloading.
    let mut pinned = false;
    if active_session.is_none() {
        let mut ps = pinned_snap.take().unwrap_or_default();
        if let Some(buf) = prealloc_pin_buf.take() {
            ps.eng_ckpt.install_prepared(buf, 0, 0);
        }
        if eng.try_save_checkpoint(&mut ps.eng_ckpt) {
            if let Some(d) = df.as_ref() {
                if !d.try_save_checkpoint(&mut ps.df_ckpt) {
                    ps.df_ckpt.clear();
                }
            } else {
                ps.df_ckpt.clear();
            }
            ps.tokens.clear();
            ps.tokens.extend_from_slice(cached_tokens);
            ps.last_logits = last_logits_owned;
            ps.kv_id = Some(res.kv_id.clone());
            *pinned_snap = Some(ps);
            pinned = true;
        }
    }

    eprintln!(
        "[muse-metal kv/save] name={} tokens={} swa_rows={} bytes={:.2}MiB logits={} draft={} pinned={} prefill={:.1}ms save={:.1}ms kv_id={}..",
        name,
        res.tokens,
        res.swa_rows,
        res.bytes as f64 / (1024.0 * 1024.0),
        res.has_logits,
        res.has_draft_kv,
        pinned,
        prefill_ms,
        res.save_ms,
        &res.kv_id[..16.min(res.kv_id.len())]
    );

    (
        200,
        format!(
            r#"{{"name":{},"kv_id":{},"pinned":{},"tokens":{},"swa_rows":{},"bytes":{},"has_logits":{},"has_draft_kv":{},"prefill_ms":{:.2},"save_ms":{:.2}}}"#,
            json_escape(&name),
            json_escape(&res.kv_id),
            pinned,
            res.tokens,
            res.swa_rows,
            res.bytes,
            res.has_logits,
            res.has_draft_kv,
            prefill_ms,
            res.save_ms,
        ),
    )
}

pub(crate) fn handle_kv_load(
    body: &str,
    kv_dir: Option<&Path>,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    cached_tokens: &mut Vec<u32>,
    cache: &mut PromptCache,
    pinned_snap: &mut Option<PromptCache>,
    active_session: &Option<ActiveSession>,
) -> (u16, String) {
    let Some(dir) = kv_dir else {
        return (403, r#"{"error":"KV persistence disabled (start server with --kv-dir <DIR>)"}"#.to_string());
    };
    if active_session.is_some() {
        return (409, r#"{"error":"cannot load KV snapshot while a session is active (call /session/close first)"}"#.to_string());
    }
    let Some(name) = json_get_str(body, "name") else {
        return (400, r#"{"error":"missing snapshot 'name'"}"#.to_string());
    };
    if let Err(e) = kv_snap::validate_snapshot_name(&name) {
        return (400, format!(r#"{{"error":{}}}"#, json_escape(&e)));
    }

    // Phase 1 (fallible, non-mutating): validate, stream + SHA-256 verify, AND preflight target/draft checkpoints
    // BEFORE modifying live engine, draft, cached_tokens, cache, or pinned_snap!
    let prep = match kv_snap::prepare_kv_snapshot(dir, &name, true, eng, df) {
        Ok(p) => p,
        Err(e) => return (400, format!(r#"{{"error":{}}}"#, json_escape(&e))),
    };

    // Phase 2 (infallible, zero Metal CBs, zero fallible allocations): publish verified KV + checkpoints atomically!
    let mut ps = pinned_snap.take().unwrap_or_default();
    ps.clear_meta();
    let (res, tokens_for_pin) = kv_snap::commit_kv_snapshot(prep, eng, df, Some(&mut ps.eng_ckpt), Some(&mut ps.df_ckpt));
    let n_tokens = res.tokens.len();
    let has_logits = res.last_logits.is_some();
    *cached_tokens = res.tokens;
    cache.clear_meta();
    ps.tokens = tokens_for_pin;
    ps.last_logits = res.last_logits;
    ps.kv_id = Some(res.kv_id.clone());
    *pinned_snap = Some(ps);

    eprintln!(
        "[muse-metal kv/load] name={} tokens={} swa_rows={} bytes={:.2}MiB logits={} draft_in={} draft_restored={} load={:.1}ms kv_id={}..",
        name,
        n_tokens,
        res.swa_rows,
        res.bytes as f64 / (1024.0 * 1024.0),
        has_logits,
        res.has_draft_kv,
        res.draft_restored,
        res.load_ms,
        &res.kv_id[..16.min(res.kv_id.len())]
    );

    (
        200,
        format!(
            r#"{{"name":{},"kv_id":{},"tokens":{},"swa_rows":{},"bytes":{},"has_logits":{},"has_draft_kv":{},"draft_restored":{},"load_ms":{:.2}}}"#,
            json_escape(&name),
            json_escape(&res.kv_id),
            n_tokens,
            res.swa_rows,
            res.bytes,
            has_logits,
            res.has_draft_kv,
            res.draft_restored,
            res.load_ms,
        ),
    )
}

pub(crate) fn handle_kv_info(
    body: &str,
    kv_dir: Option<&Path>,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
) -> (u16, String) {
    let Some(dir) = kv_dir else {
        return (403, r#"{"error":"KV persistence disabled (start server with --kv-dir <DIR>)"}"#.to_string());
    };
    let Some(name) = json_get_str(body, "name") else {
        return (400, r#"{"error":"missing snapshot 'name'"}"#.to_string());
    };
    if let Err(e) = kv_snap::validate_snapshot_name(&name) {
        return (400, format!(r#"{{"error":{}}}"#, json_escape(&e)));
    }
    match kv_snap::inspect_kv_snapshot(dir, &name, eng, df) {
        Ok(info) => (
            200,
            format!(
                r#"{{"name":{},"kv_id":{},"tokens":{},"swa_rows":{},"bytes":{},"compatible_model":{},"has_logits":{},"has_draft_kv":{},"compatible_draft":{}}}"#,
                json_escape(&name),
                json_escape(&info.kv_id),
                info.tokens,
                info.swa_rows,
                info.bytes,
                info.compatible_model,
                info.has_logits,
                info.has_draft_kv,
                info.compatible_draft,
            ),
        ),
        Err(e) => (400, format!(r#"{{"error":{}}}"#, json_escape(&e))),
    }
}

struct SingleGenOut {
    tokens: Vec<u32>,
    cached_tokens: usize,
    prefill_ms: f64,
    decode_ms: f64,
    rounds: usize,
    mean_acc: f64,
    think_lenient_hits: usize,
    finish_reason: &'static str,
}

fn generate_single_core(
    prompt: &[u32],
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    seed: u64,
    stop_tokens: &[u32],
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    tok: &Tokenizer,
    cached_tokens: &mut Vec<u32>,
    cache: &mut PromptCache,
    pinned_snap: &mut Option<PromptCache>,
    think_alpha: f32,
) -> Result<SingleGenOut, &'static str> {
    let max_gen = max_tokens.min(eng.max_ctx.saturating_sub(prompt.len()));
    let (start_idx, prefill_ms) = sync_prefix_kv(prompt, eng, df, cached_tokens, cache, pinned_snap, true)?;

    let mut rng = Rng::new(seed);
    let mut gen: Vec<u32> = Vec::new();
    let mut finish_reason = "length";

    let t_dec = Instant::now();
    let mut rounds = 0usize;
    let mut total_acc = 0usize;
    let mut think_lenient_hits = 0usize;
    let mut think_state = MuseThinkState::from_prompt(prompt, tok);

    if max_gen > 0 {
        let mut id_last = sample_logits(eng.logits(), temp, top_k, top_p, min_p, &mut rng);
        gen.push(id_last);
        think_state.feed(id_last, tok);
        if stop_tokens.contains(&id_last) {
            finish_reason = "stop";
        } else if let Some(d) = df.as_mut() {
            let mut win_path: Vec<usize> = Vec::with_capacity(d.block_size);
            let mut win_lenient: Vec<bool> = Vec::with_capacity(d.block_size);
            let mut commit_path: Vec<usize> = Vec::with_capacity(d.block_size);
            while gen.len() < max_gen && eng.pos + d.block_size <= eng.max_ctx && finish_reason != "stop" {
                let p0 = eng.pos;
                if !eng.try_grow_kv(p0 + d.block_size) {
                    // Fall through to scalar m=1 loop so remaining allocated KV slots can still finish!
                    break;
                }
                let tree = d.draft_tree(&eng.w_buf, eng.emb, eng.out_w, id_last, p0);
                eng.forward_batch_tree(&tree.toks, &tree.depth, &tree.mask, 2, true);

                win_path.clear();
                win_lenient.clear();
                win_path.push(0);
                win_lenient.push(false);
                let mut cur = 0usize;
                let next_id: u32;

                if temp <= 0.0 {
                    loop {
                        let (pred, _) = eng.argmax_slot(cur);
                        if let Some(&ch) = tree.children[cur].iter().find(|&&c| tree.toks[c] == pred) {
                            win_path.push(ch);
                            win_lenient.push(false);
                            cur = ch;
                        } else {
                            next_id = pred;
                            break;
                        }
                    }
                } else {
                    let mut spec_state = think_state.clone();
                    loop {
                        let p_dist = target_dist(eng.logits_slot(cur), temp, top_k, top_p, min_p);
                        let y = sample_from_dist(&p_dist, &mut rng);
                        if let Some(&ch) = tree.children[cur].iter().find(|&&c| tree.toks[c] == y) {
                            win_path.push(ch);
                            win_lenient.push(false);
                            spec_state.feed(y, tok);
                            cur = ch;
                            continue;
                        }
                        let target_has_stop = p_dist.iter().any(|&(tid, _)| tid >= TOK_SPECIAL_MIN || stop_tokens.contains(&tid));
                        if think_alpha > 0.0 && spec_state.in_think && !target_has_stop {
                            let thresh = think_alpha * p_dist[0].1;
                            let mut best_ch: Option<(usize, f32)> = None;
                            for &c in &tree.children[cur] {
                                let ct = tree.toks[c];
                                if ct >= TOK_SPECIAL_MIN || stop_tokens.contains(&ct) { continue; }
                                if let Some(&(_, pv)) = p_dist.iter().find(|&&(t, _)| t == ct) {
                                    if pv >= thresh && best_ch.map_or(true, |(_, bp)| pv > bp) {
                                        best_ch = Some((c, pv));
                                    }
                                }
                            }
                            if let Some((ch, _)) = best_ch {
                                win_path.push(ch);
                                win_lenient.push(true);
                                spec_state.feed(tree.toks[ch], tok);
                                cur = ch;
                                continue;
                            }
                        }
                        next_id = y;
                        break;
                    }
                }

                let mut stopped = false;
                commit_path.clear();
                commit_path.push(0);
                for (&node_idx, &was_lenient) in win_path[1..].iter().zip(win_lenient[1..].iter()) {
                    let dt = tree.toks[node_idx];
                    if gen.len() < max_gen {
                        gen.push(dt);
                        think_state.feed(dt, tok);
                        if was_lenient { think_lenient_hits += 1; }
                        if stop_tokens.contains(&dt) {
                            finish_reason = "stop";
                            stopped = true;
                            break;
                        }
                        commit_path.push(node_idx);
                    } else {
                        break;
                    }
                }
                let commit_n = commit_path.len();
                eng.compact_tree_commit(p0, &commit_path);
                d.inject(&eng.tap_buf, p0, commit_n);
                cached_tokens.push(id_last);
                for &node_idx in &commit_path[1..] {
                    cached_tokens.push(tree.toks[node_idx]);
                }

                rounds += 1;
                total_acc += commit_n;

                if stopped || gen.len() >= max_gen {
                    break;
                }
                gen.push(next_id);
                think_state.feed(next_id, tok);
                if stop_tokens.contains(&next_id) {
                    finish_reason = "stop";
                    break;
                }
                id_last = next_id;
            }
            while gen.len() < max_gen && eng.pos < eng.max_ctx && finish_reason != "stop" && finish_reason != "oom" {
                let p0 = eng.pos;
                if !eng.try_grow_kv(p0 + 1) {
                    finish_reason = "oom";
                    break;
                }
                eng.forward_batch(&[id_last], 1, true);
                d.inject(&eng.tap_buf, p0, 1);
                cached_tokens.push(id_last);
                let nt = sample_logits(eng.logits(), temp, top_k, top_p, min_p, &mut rng);
                gen.push(nt);
                rounds += 1;
                total_acc += 1;
                if stop_tokens.contains(&nt) {
                    finish_reason = "stop";
                    break;
                }
                id_last = nt;
            }
        } else {
            while gen.len() < max_gen && eng.pos < eng.max_ctx && finish_reason != "stop" {
                if !eng.try_grow_kv(eng.pos + 1) {
                    finish_reason = "oom";
                    break;
                }
                eng.forward_token(id_last, true);
                cached_tokens.push(id_last);
                let nt = sample_logits(eng.logits(), temp, top_k, top_p, min_p, &mut rng);
                gen.push(nt);
                rounds += 1;
                total_acc += 1;
                if stop_tokens.contains(&nt) {
                    finish_reason = "stop";
                    break;
                }
                id_last = nt;
            }
        }
    }

    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let mean_acc = if rounds > 0 { total_acc as f64 / rounds as f64 } else { 0.0 };
    Ok(SingleGenOut {
        tokens: gen,
        cached_tokens: start_idx,
        prefill_ms,
        decode_ms,
        rounds,
        mean_acc,
        think_lenient_hits,
        finish_reason,
    })
}

pub(crate) fn handle_generate(
    body: &str,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    tok: &Tokenizer,
    cached_tokens: &mut Vec<u32>,
    cache: &mut PromptCache,
    pinned_snap: &mut Option<PromptCache>,
    think_alpha: f32,
) -> (u16, String) {
    let prompt = match resolve_prompt_or_kv_id(body, "tokens", "suffix_tokens", eng, cached_tokens, pinned_snap) {
        Ok(p) => p,
        Err(e) => return e,
    };
    if prompt.is_empty() {
        return (400, r#"{"error":"empty tokens"}"#.to_string());
    }
    for &tid in &prompt {
        if (tid as usize) >= eng.n_vocab {
            return (400, format!(r#"{{"error":"token id {tid} >= vocab {}"}}"#, eng.n_vocab));
        }
    }
    if prompt.len() > eng.max_ctx {
        return (400, format!(r#"{{"error":"prompt_len {} exceeds max_ctx {}"}}"#, prompt.len(), eng.max_ctx));
    }
    let max_tokens = json_get_f64(body, "max_tokens").map(|v| v as usize).unwrap_or(eng.max_ctx - prompt.len());
    let temp = json_get_f64(body, "temperature").map(|v| v as f32).unwrap_or(0.0);
    let top_p = json_get_f64(body, "top_p").map(|v| v as f32).unwrap_or(0.95);
    let top_k = json_get_f64(body, "top_k").map(|v| v as usize).unwrap_or(64);
    let min_p = json_get_f64(body, "min_p").map(|v| v as f32).unwrap_or(0.05);
    let seed = json_get_u64_exact(body, "seed").unwrap_or(42);
    let stop_tokens = json_get_u32_array(body, "stop_tokens").unwrap_or_else(|| vec![TOK_EOS, TOK_EOT]);

    let r = match generate_single_core(
        &prompt, max_tokens, temp, top_p, top_k, min_p, seed, &stop_tokens,
        eng, df, tok, cached_tokens, cache, pinned_snap, think_alpha,
    ) {
        Ok(r) => r,
        Err(msg) => return (500, format!(r#"{{"error":"{msg}"}}"#)),
    };
    let dec_tps = if r.decode_ms > 0.0 { r.tokens.len() as f64 / (r.decode_ms / 1000.0) } else { 0.0 };
    eprintln!(
        "[muse-metal req] prompt={} (cached={}) prefill={:.1}ms | gen={} decode={:.1}ms ({:.1} tok/s) rounds={} mean_acc={:.2} lenient={} stop={}",
        prompt.len(), r.cached_tokens, r.prefill_ms,
        r.tokens.len(), r.decode_ms, dec_tps, r.rounds, r.mean_acc, r.think_lenient_hits, r.finish_reason
    );

    let mut out = String::with_capacity(r.tokens.len() * 7 + 256);
    out.push_str(r#"{"tokens":["#);
    for (i, id) in r.tokens.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push_str(&id.to_string());
    }
    out.push_str(&format!(
        r#"],"prompt_tokens":{},"cached_tokens":{},"completion_tokens":{},"prefill_ms":{:.2},"decode_ms":{:.2},"rounds":{},"mean_acc":{:.3},"finish_reason":"{}"}}"#,
        prompt.len(),
        r.cached_tokens,
        r.tokens.len(),
        r.prefill_ms,
        r.decode_ms,
        r.rounds,
        r.mean_acc,
        r.finish_reason,
    ));
    (200, out)
}

fn write_resp(stream: &mut TcpStream, code: u16, body: &str) -> std::io::Result<()> {
    let status = match code {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        413 => "Payload Too Large",
        _ => "Internal Server Error",
    };
    write!(
        stream,
        "HTTP/1.1 {code} {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )?;
    stream.flush()
}

// ---- Minimal strict JSON extractors (no external crate needed) ----

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn find_json_key<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let b = s.as_bytes();
    let nb = needle.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    let mut depth = 0i32;
    while i < b.len() {
        let c = b[i];
        if in_str {
            if c == b'\\' { i += 2; continue; }
            if c == b'"' { in_str = false; }
            i += 1;
            continue;
        }
        match c {
            b'{' | b'[' => { depth += 1; i += 1; }
            b'}' | b']' => { depth -= 1; i += 1; }
            b'"' => {
                if depth == 1 && i + nb.len() <= b.len() && &b[i..i + nb.len()] == nb {
                    let mut j = i + nb.len();
                    while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                    if j < b.len() && b[j] == b':' {
                        j += 1;
                        while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                        return Some(&s[j..]);
                    }
                }
                in_str = true;
                i += 1;
            }
            _ => { i += 1; }
        }
    }
    None
}

fn json_get_str(s: &str, key: &str) -> Option<String> {
    let rest = find_json_key(s, key)?;
    let b = rest.as_bytes();
    if b.first() != Some(&b'"') { return None; }
    let mut i = 1usize;
    let mut out = String::new();
    while i < b.len() {
        let c = b[i];
        if c == b'"' { return Some(out); }
        if c == b'\\' && i + 1 < b.len() {
            i += 1;
            match b[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'u' if i + 4 < b.len() && rest.is_char_boundary(i + 1) && rest.is_char_boundary(i + 5) => {
                    let hex = &rest[i + 1..i + 5];
                    if let Ok(cp) = u32::from_str_radix(hex, 16) {
                        if (0xD800..=0xDBFF).contains(&cp)
                            && i + 10 < b.len()
                            && rest.is_char_boundary(i + 5)
                            && rest.is_char_boundary(i + 11)
                            && &rest[i + 5..i + 7] == "\\u"
                        {
                            if let Ok(lo) = u32::from_str_radix(&rest[i + 7..i + 11], 16) {
                                if (0xDC00..=0xDFFF).contains(&lo) {
                                    let full = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                    if let Some(ch) = char::from_u32(full) { out.push(ch); }
                                    i += 10;
                                }
                            }
                        } else if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                            i += 4;
                        }
                    }
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            let ch = rest[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

fn json_get_f64(s: &str, key: &str) -> Option<f64> {
    let rest = find_json_key(s, key)?;
    let end = rest.find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E'))).unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

fn json_get_u32_array(s: &str, key: &str) -> Option<Vec<u32>> {
    let rest = find_json_key(s, key)?;
    if !rest.starts_with('[') { return None; }
    let end = rest.find(']')?;
    let inner = rest[1..end].trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            return None;
        }
        out.push(t.parse::<u32>().ok()?);
    }
    Some(out)
}

fn json_get_u32_2d_array(s: &str, key: &str) -> Option<Vec<Vec<u32>>> {
    let rest = find_json_key(s, key)?;
    let b = rest.as_bytes();
    if b.first() != Some(&b'[') { return None; }
    let mut i = 1usize;
    let mut out = Vec::new();
    while i < b.len() {
        while i < b.len() && (b[i].is_ascii_whitespace() || b[i] == b',') { i += 1; }
        if i >= b.len() { return None; }
        if b[i] == b']' { return Some(out); }
        if b[i] != b'[' { return None; }
        let start = i + 1;
        let rel_end = rest[start..].find(']')?;
        let inner = &rest[start..start + rel_end];
        let mut row = Vec::new();
        for tok in inner.split(',') {
            let t = tok.trim();
            if !t.is_empty() {
                row.push(t.parse::<u32>().ok()?);
            }
        }
        out.push(row);
        i = start + rel_end + 1;
    }
    None
}

pub(crate) fn handle_swarm_generate(
    body: &str,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    tok: &Tokenizer,
    cached_tokens: &mut Vec<u32>,
    cache: &mut PromptCache,
    pinned_snap: &mut Option<PromptCache>,
    think_alpha: f32,
) -> (u16, String) {
    let prefix = match resolve_prompt_or_kv_id(body, "prefix_tokens", "prefix_suffix_tokens", eng, cached_tokens, pinned_snap) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let suffixes = json_get_u32_2d_array(body, "worker_suffixes").unwrap_or_default();
    if prefix.is_empty() {
        return (400, r#"{"error":"empty prefix_tokens"}"#.to_string());
    }
    let n_workers = suffixes.len();
    if n_workers == 0 || n_workers > engine::MAX_BATCH {
        return (400, format!(r#"{{"error":"worker_suffixes len {n_workers} out of 1..={}"}}"#, engine::MAX_BATCH));
    }
    for &tid in &prefix {
        if (tid as usize) >= eng.n_vocab {
            return (400, format!(r#"{{"error":"prefix token id {tid} >= vocab {}"}}"#, eng.n_vocab));
        }
    }
    for (wi, s) in suffixes.iter().enumerate() {
        if prefix.len() + s.len() + 1 > eng.max_ctx {
            return (400, format!(r#"{{"error":"worker {wi} prefix+suffix exceeds max_ctx {}"}}"#, eng.max_ctx));
        }
        for &tid in s {
            if (tid as usize) >= eng.n_vocab {
                return (400, format!(r#"{{"error":"worker {wi} token id {tid} >= vocab {}"}}"#, eng.n_vocab));
            }
        }
    }

    let req_max_tokens: Option<usize> = json_get_f64(body, "max_tokens").map(|v| v.max(0.0) as usize);
    let worker_max_gen: Vec<usize> = suffixes
        .iter()
        .map(|s| {
            let avail = eng.max_ctx.saturating_sub(prefix.len() + s.len());
            req_max_tokens.map_or(avail, |m| m.min(avail))
        })
        .collect();
    let temp = json_get_f64(body, "temperature").map(|v| v as f32).unwrap_or(0.0);
    let top_p = json_get_f64(body, "top_p").map(|v| v as f32).unwrap_or(0.95);
    let top_k = json_get_f64(body, "top_k").map(|v| v as usize).unwrap_or(64);
    let min_p = json_get_f64(body, "min_p").map(|v| v as f32).unwrap_or(0.05);
    let seed = json_get_u64_exact(body, "seed").unwrap_or(42);
    let stop_tokens = json_get_u32_array(body, "stop_tokens").unwrap_or_else(|| vec![TOK_EOS, TOK_EOT]);

    // Auto-route `n_workers == 1` to `DFlash-2 Tree N=16` (~8x faster than single-slot swarm decode!)
    if n_workers == 1 && df.is_some() {
        let mut full_prompt = Vec::with_capacity(prefix.len() + suffixes[0].len());
        full_prompt.extend_from_slice(&prefix);
        full_prompt.extend_from_slice(&suffixes[0]);
        let r = match generate_single_core(
            &full_prompt, worker_max_gen[0], temp, top_p, top_k, min_p, slot_seed(seed, 0), &stop_tokens,
            eng, df, tok, cached_tokens, cache, pinned_snap, think_alpha,
        ) {
            Ok(r) => r,
            Err(msg) => return (500, format!(r#"{{"error":"{msg}"}}"#)),
        };
        let decode_gen_toks = r.tokens.len().saturating_sub(1);
        let agg_tps = if r.decode_ms > 0.0 && decode_gen_toks > 0 {
            decode_gen_toks as f64 / (r.decode_ms / 1000.0)
        } else {
            0.0
        };
        eprintln!(
            "[muse-metal swarm->dflash2] workers=1 prompt={} (cached={}, prefill={:.1}ms) rounds={} mean_acc={:.2} gen_tok={} ({:.1}ms, {:.1} tok/s)",
            full_prompt.len(), r.cached_tokens, r.prefill_ms, r.rounds, r.mean_acc, r.tokens.len(), r.decode_ms, agg_tps
        );
        let mut out = String::with_capacity(r.tokens.len() * 7 + 256);
        out.push_str(r#"{"workers":[{"tokens":["#);
        for (i, &id) in r.tokens.iter().enumerate() {
            if i > 0 { out.push(','); }
            out.push_str(&id.to_string());
        }
        out.push_str(&format!(
            r#"],"finish_reason":"{}"}}],"prefix_tokens":{},"cached_tokens":{},"prefill_ms":{:.2},"suffix_prefill_ms":0.00,"decode_ms":{:.2},"steps":{},"total_generated_tokens":{},"agg_tps":{:.2}}}"#,
            r.finish_reason, full_prompt.len(), r.cached_tokens, r.prefill_ms, r.decode_ms, r.rounds, r.tokens.len(), agg_tps
        ));
        return (200, out);
    }

    let need_prefix_logits = suffixes.iter().enumerate().any(|(w, s)| s.is_empty() && worker_max_gen[w] > 0);
    let (start_idx, prefill_ms) = match sync_prefix_kv(&prefix, eng, df, cached_tokens, cache, pinned_snap, need_prefix_logits) {
        Ok(v) => v,
        Err(msg) => return (500, format!(r#"{{"error":"{msg}"}}"#)),
    };
    let prefix_logits_copy: Vec<f32> = if need_prefix_logits { eng.logits().to_vec() } else { Vec::new() };

    let mut rngs: Vec<Rng> = (0..n_workers)
        .map(|w| Rng::new(slot_seed(seed, w)))
        .collect();
    let mut gens: Vec<Vec<u32>> = vec![Vec::new(); n_workers];
    let mut finish_reasons: Vec<&'static str> = vec!["length"; n_workers];
    let mut pending_next: Vec<u32> = vec![0; n_workers];
    let mut active_slots: Vec<u32> = Vec::with_capacity(n_workers);

    let max_tail = (0..n_workers)
        .map(|w| suffixes[w].len() + worker_max_gen[w] + 1)
        .max()
        .unwrap_or(1)
        .min(eng.max_ctx.saturating_sub(prefix.len()))
        .max(1);
    let mut swarm = match eng.try_init_swarm(n_workers, max_tail) {
        Some(s) => s,
        None => return (500, r#"{"error":"swarm kv allocation failed during init_swarm"}"#.to_string()),
    };
    let mut steps = 0usize;
    let mut total_gen_toks = 0usize;
    let mut decode_gen_toks = 0usize;

    // Resolve the prefix checkpoint (either Turn-Start `cache` or `pinned_snap` loaded via /kv/load!)
    let active_prefix_ckpt: Option<(&MusePromptCheckpoint, &DraftCheckpoint)> =
        if cache.tokens == prefix && cache.eng_ckpt.is_valid() && cache.eng_ckpt.pos == prefix.len() {
            Some((&cache.eng_ckpt, &cache.df_ckpt))
        } else if let Some(ps) = pinned_snap.as_ref() {
            if ps.tokens == prefix && ps.eng_ckpt.is_valid() && ps.eng_ckpt.pos == prefix.len() {
                Some((&ps.eng_ckpt, &ps.df_ckpt))
            } else {
                None
            }
        } else {
            None
        };

    // Chunked M <= 64 Metal 4 TensorOps prefill for all non-empty per-worker suffixes
    // (When 2 <= n_workers <= 4 and draft is active, also keep DFlash-2 draft lanes 100% warm across suffixes!)
    let t_suf = Instant::now();
    let has_nonempty_suffix = (0..n_workers).any(|w| worker_max_gen[w] > 0 && !suffixes[w].is_empty());
    if has_nonempty_suffix && active_prefix_ckpt.is_none() {
        return (500, r#"{"error":"prefix checkpoint buffer unavailable for suffix prefill"}"#.to_string());
    }
    let mut pre_draft_pool: Option<DraftSwarmPool> = if has_nonempty_suffix && (2..=4).contains(&n_workers) {
        df.as_ref().and_then(|d| {
            let valid_df = active_prefix_ckpt
                .map(|(_, df_c)| df_c.is_valid() && df_c.injected_pos == prefix.len())
                .unwrap_or(false);
            if valid_df { d.try_init_swarm_pool(n_workers) } else { None }
        })
    } else {
        None
    };
    let mut any_suffix = false;
    let mut first_logits: Vec<Option<Vec<f32>>> = vec![None; n_workers];
    for w in 0..n_workers {
        if worker_max_gen[w] == 0 || suffixes[w].is_empty() {
            continue;
        }
        let (base_eng_ckpt, base_df_ckpt) = active_prefix_ckpt.unwrap();
        any_suffix = true;
        let res = if let (Some(d), Some(pool)) = (df.as_ref(), pre_draft_pool.as_mut()) {
            let total_end = prefix.len() + suffixes[w].len();
            let inj_start = total_end.saturating_sub(d.swa_cap);
            let mut seeded_lane = false;
            let mut chunk_lanes = [w as u32; engine::MAX_BATCH];
            let mut chunk_pos = [0u32; engine::MAX_BATCH];
            let mut cb = |tap_buf: &crate::metal::Buf, p0: usize, cnt: usize| {
                if !seeded_lane {
                    pool.lane_owner[w] = Some(w);
                    d.seed_swarm_slot(pool, w, prefix.len(), Some(base_df_ckpt));
                    seeded_lane = true;
                }
                if p0 + cnt > inj_start {
                    for k in 0..cnt {
                        chunk_lanes[k] = w as u32;
                        chunk_pos[k] = (p0 + k) as u32;
                    }
                    d.inject_swarm_batch(pool, tap_buf, &chunk_lanes[..cnt], &chunk_pos[..cnt]);
                } else {
                    let p_end = p0 + cnt;
                    pool.injected_pos[w] = p_end;
                    pool.max_written_pos[w] = pool.max_written_pos[w].max(p_end);
                    pool.min_valid_pos[w] = p_end;
                }
            };
            eng.append_swarm_tokens_with_taps(&mut swarm, w, &suffixes[w], base_eng_ckpt, Some(&mut cb))
        } else {
            eng.prefill_swarm_suffix(&mut swarm, w, &suffixes[w], base_eng_ckpt)
        };
        let res = match res {
            Some(l) => Some(l),
            None if pre_draft_pool.take().is_some() => {
                // Reclaim optional ~295 MiB draft pool and retry mandatory suffix prefill once!
                eng.prefill_swarm_suffix(&mut swarm, w, &suffixes[w], base_eng_ckpt)
            }
            None => None,
        };
        match res {
            Some(l) => first_logits[w] = Some(l),
            None => {
                if eng.pos != prefix.len() {
                    if eng.can_rewind(prefix.len()) {
                        eng.rewind(prefix.len());
                    } else {
                        eng.restore_checkpoint(base_eng_ckpt);
                    }
                }
                return (500, format!(r#"{{"error":"swarm kv allocation failed during suffix prefill for worker {w}"}}"#));
            }
        }
    }
    if any_suffix && eng.pos != prefix.len() {
        let base_eng_ckpt = active_prefix_ckpt.unwrap().0;
        if eng.can_rewind(prefix.len()) {
            eng.rewind(prefix.len());
        } else {
            eng.restore_checkpoint(base_eng_ckpt);
        }
    }
    let suffix_prefill_ms = t_suf.elapsed().as_secs_f64() * 1000.0;

    let t_dec = Instant::now();
    for w in 0..n_workers {
        if worker_max_gen[w] == 0 {
            continue;
        }
        let logits_ref: &[f32] = match first_logits[w].as_deref() {
            Some(v) => v,
            None => &prefix_logits_copy,
        };
        let first = sample_logits(logits_ref, temp, top_k, top_p, min_p, &mut rngs[w]);
        gens[w].push(first);
        total_gen_toks += 1;
        if stop_tokens.contains(&first) {
            finish_reasons[w] = "stop";
        } else if gens[w].len() < worker_max_gen[w] && swarm.worker_steps[w] < swarm.max_tail {
            pending_next[w] = first;
            active_slots.push(w as u32);
        }
    }

    let mut b1_tail_tokens = 0usize;
    let mut gear_shift_ms = 0.0f64;
    let mut tree_rounds = 0usize;
    let mut total_tree_acc = 0usize;
    let mut mt_rounds = 0usize;
    let mut mt_worker_rounds = 0usize;
    let mut mt_tokens = 0usize;
    let mut export_ms = 0.0f64;
    let mut fallback_count = 0usize;
    let lenient_hits = 0usize;

    if !active_slots.is_empty() {
        let mut step_toks: Vec<u32> = Vec::with_capacity(n_workers);
        let mut rem_gens: Vec<usize> = Vec::with_capacity(n_workers);
        let mut next_active: Vec<u32> = Vec::with_capacity(n_workers);
        let mut gear_shift_disabled = false;
        let mut mt_disabled = false;
        let mut draft_pool: Option<DraftSwarmPool> = pre_draft_pool;

        while !active_slots.is_empty() {
            if active_slots.len() == 1 && !gear_shift_disabled {
                draft_pool = None; // release ~295 MiB pool before B=1 stage-in!
                if let Some(d) = df.as_mut() {
                    let ckpt_pair = active_prefix_ckpt.filter(|(_, df_c)| {
                        df_c.is_valid() && df_c.injected_pos == prefix.len()
                    });
                    if let Some((base_eng_ckpt, base_df_ckpt)) = ckpt_pair {
                        let w = active_slots[0] as usize;
                        let gs = run_b1_dflash_tail(
                            eng, d, &mut swarm, w, base_eng_ckpt, base_df_ckpt,
                            &mut pending_next[w], &mut gens[w], None, worker_max_gen[w],
                            false, temp, top_k, top_p, min_p, &stop_tokens, &mut rngs[w],
                        );
                        b1_tail_tokens += gs.b1_tail_tokens;
                        gear_shift_ms += gs.gear_shift_ms;
                        tree_rounds += gs.tree_rounds;
                        total_tree_acc += gs.total_acc;
                        export_ms += gs.export_ms;
                        fallback_count += gs.fallback_count;
                        total_gen_toks += gs.b1_tail_tokens;
                        decode_gen_toks += gs.b1_tail_tokens;
                        steps += gs.tree_rounds + gs.scalar_steps;
                        if let Some(fin) = gs.finish_reason {
                            finish_reasons[w] = fin;
                            active_slots.clear();
                            break;
                        }
                        gear_shift_disabled = true;
                    } else {
                        gear_shift_disabled = true;
                    }
                }
            }

            if (2..=4).contains(&active_slots.len()) && !mt_disabled {
                if let Some(d) = df.as_ref() {
                    if draft_pool.is_none() {
                        match d.try_init_swarm_pool(n_workers.min(4)) {
                            Some(p) => draft_pool = Some(p),
                            None => {
                                mt_disabled = true;
                                fallback_count += 1;
                            }
                        }
                    }
                    if let Some(pool) = draft_pool.as_mut() {
                        step_toks.clear();
                        rem_gens.clear();
                        for &s in &active_slots {
                            let w = s as usize;
                            step_toks.push(pending_next[w]);
                            rem_gens.push(worker_max_gen[w].saturating_sub(gens[w].len()));
                        }
                        let base_df_ckpt = active_prefix_ckpt
                            .map(|(_, df_c)| df_c)
                            .filter(|c| c.is_valid() && c.injected_pos == prefix.len());
                        match run_multi_tree_round(
                            eng, d, pool, &mut swarm, base_df_ckpt,
                            &active_slots, &step_toks, &rem_gens, false, None, &stop_tokens,
                            |wi, logits| {
                                let w = active_slots[wi] as usize;
                                sample_logits(logits, temp, top_k, top_p, min_p, &mut rngs[w])
                            },
                        ) {
                            MultiTreeRoundOut::Done { total_emitted, workers, .. } => {
                                steps += 1;
                                mt_rounds += 1;
                                mt_worker_rounds += active_slots.len();
                                mt_tokens += total_emitted;
                                total_gen_toks += total_emitted;
                                decode_gen_toks += total_emitted;
                                next_active.clear();
                                for (wi, wout) in workers.into_iter().enumerate() {
                                    let s = active_slots[wi];
                                    let w = s as usize;
                                    gens[w].extend_from_slice(&wout.emitted);
                                    if let Some(fin) = wout.finish_reason {
                                        finish_reasons[w] = fin;
                                    } else if let Some(np) = wout.next_pending {
                                        pending_next[w] = np;
                                        next_active.push(s);
                                    }
                                }
                                std::mem::swap(&mut active_slots, &mut next_active);
                                continue;
                            }
                            MultiTreeRoundOut::Fallback => {
                                mt_disabled = true;
                                fallback_count += 1;
                                draft_pool = None;
                            }
                        }
                    }
                }
            }

            let max_st = active_slots.iter().map(|&s| swarm.worker_steps[s as usize]).max().unwrap_or(0);
            if max_st >= swarm.global_cap && !eng.try_grow_swarm(&mut swarm, max_st) {
                // Reclaim any temporary staging headroom in self.kv_buf and retry once before marking OOM!
                let _ = eng.try_shrink_kv_to(prefix.len());
                if !eng.try_grow_swarm(&mut swarm, max_st) {
                    for &s in &active_slots {
                        finish_reasons[s as usize] = "oom";
                    }
                    break;
                }
            }
            step_toks.clear();
            for &s in &active_slots {
                step_toks.push(pending_next[s as usize]);
            }

            eng.forward_swarm_step_slots(&mut swarm, &active_slots, &step_toks, None);
            if let Some(pool) = draft_pool.as_mut() {
                for &s in &active_slots {
                    pool.invalidate_slot(s as usize);
                }
            }
            steps += 1;

            next_active.clear();
            for (idx, &s) in active_slots.iter().enumerate() {
                let w = s as usize;
                let nt = sample_logits(swarm.logits_slot(idx), temp, top_k, top_p, min_p, &mut rngs[w]);
                gens[w].push(nt);
                total_gen_toks += 1;
                decode_gen_toks += 1;
                if stop_tokens.contains(&nt) {
                    finish_reasons[w] = "stop";
                } else if gens[w].len() >= worker_max_gen[w] || swarm.worker_steps[w] >= swarm.max_tail {
                    finish_reasons[w] = "length";
                } else {
                    pending_next[w] = nt;
                    next_active.push(s);
                }
            }
            std::mem::swap(&mut active_slots, &mut next_active);
        }
    }

    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let total_prefill_ms = prefill_ms + suffix_prefill_ms;
    let agg_tps = if steps > 0 && decode_ms > 0.0 {
        decode_gen_toks as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let mean_acc = if tree_rounds > 0 { total_tree_acc as f64 / tree_rounds as f64 } else { 0.0 };
    let mt_mean_acc = if mt_worker_rounds > 0 { mt_tokens as f64 / mt_worker_rounds as f64 } else { 0.0 };
    eprintln!(
        "[muse-metal swarm] workers={} prefix={} (cached={}, prefill={:.1}ms, suf_pre={:.1}ms) steps={} gen_tok={} ({:.1}ms, {:.1} agg tok/s) mt_rounds={} mt_tok={} mt_acc={:.2} b1_tail={} gs_ms={:.1} rounds={} mean_acc={:.2} exp_ms={:.1} fb={} lenient={}",
        n_workers, prefix.len(), start_idx, prefill_ms, suffix_prefill_ms, steps, total_gen_toks, decode_ms, agg_tps,
        mt_rounds, mt_tokens, mt_mean_acc, b1_tail_tokens, gear_shift_ms, tree_rounds, mean_acc, export_ms, fallback_count, lenient_hits
    );

    let mut out = String::with_capacity(total_gen_toks * 7 + n_workers * 64 + 320);
    out.push_str(r#"{"workers":["#);
    for w in 0..n_workers {
        if w > 0 { out.push(','); }
        out.push_str(r#"{"tokens":["#);
        for (i, &id) in gens[w].iter().enumerate() {
            if i > 0 { out.push(','); }
            out.push_str(&id.to_string());
        }
        out.push_str(&format!(r#"],"finish_reason":"{}"}}"#, finish_reasons[w]));
    }
    out.push_str(&format!(
        r#"],"prefix_tokens":{},"cached_tokens":{},"prefill_ms":{:.2},"suffix_prefill_ms":{:.2},"decode_ms":{:.2},"steps":{},"total_generated_tokens":{},"agg_tps":{:.2},"mt_rounds":{},"mt_tokens":{},"mt_mean_acc":{:.2},"b1_tail_tokens":{},"gear_shift_ms":{:.2},"tree_rounds":{},"mean_acc":{:.2},"export_ms":{:.2},"fallback_count":{},"lenient_hits":{}}}"#,
        prefix.len(), start_idx, total_prefill_ms, suffix_prefill_ms, decode_ms, steps, total_gen_toks, agg_tps,
        mt_rounds, mt_tokens, mt_mean_acc, b1_tail_tokens, gear_shift_ms, tree_rounds, mean_acc, export_ms, fallback_count, lenient_hits
    ));
    (200, out)
}

fn json_get_u64_exact(s: &str, key: &str) -> Option<u64> {
    let rest = find_json_key(s, key)?;
    let b = rest.as_bytes();
    if b.is_empty() || !b[0].is_ascii_digit() {
        return None;
    }
    let mut end = 0usize;
    while end < b.len() && b[end].is_ascii_digit() {
        end += 1;
    }
    // Reject trailing '.', 'e'/'E', signs, or junk; require valid JSON delimiter or EOF.
    if end < b.len() && !matches!(b[end], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
        return None;
    }
    // Reject leading zeros (e.g. "01") per RFC 8259.
    if end > 1 && b[0] == b'0' {
        return None;
    }
    rest[..end].parse::<u64>().ok()
}

fn slot_seed(base_seed: u64, slot: usize) -> u64 {
    let mut z = base_seed
        .wrapping_add(((slot as u64).wrapping_add(1)).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(crate) fn handle_session_open(
    body: &str,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    cached_tokens: &mut Vec<u32>,
    cache: &mut PromptCache,
    pinned_snap: &mut Option<PromptCache>,
    active_session: &mut Option<ActiveSession>,
    next_session_id: &mut u64,
) -> (u16, String) {
    let prefix = match resolve_prompt_or_kv_id(body, "prefix_tokens", "prefix_suffix_tokens", eng, cached_tokens, pinned_snap) {
        Ok(p) => p,
        Err(e) => return e,
    };
    if prefix.is_empty() || prefix.len() >= eng.max_ctx {
        return (400, format!(r#"{{"error":"prefix_tokens empty or >= max_ctx ({})"}}"#, eng.max_ctx));
    }
    if let Some(&bad) = prefix.iter().find(|&&t| (t as usize) >= eng.n_vocab) {
        return (400, format!(r#"{{"error":"prefix token id {bad} out of vocab"}}"#));
    }
    let max_workers = match find_json_key(body, "max_workers") {
        Some(_) => match json_get_u64_exact(body, "max_workers") {
            Some(v) => v as usize,
            None => return (400, r#"{"error":"invalid max_workers (must be non-negative integer)"}"#.to_string()),
        },
        None => 16,
    };
    if max_workers < 1 || max_workers > crate::engine::MAX_BATCH {
        return (400, format!(r#"{{"error":"max_workers {max_workers} out of 1..={}"}}"#, crate::engine::MAX_BATCH));
    }
    // Reclaim any optional ~295 MiB speculative draft pool on an existing session before allocating the new one,
    // while keeping the existing session's canonical KV/slots intact until the new session succeeds!
    if let Some(old) = active_session.as_mut() {
        old.draft_pool = None;
    }
    let (start_idx, prefill_ms) = match sync_prefix_kv(&prefix, eng, df, cached_tokens, cache, pinned_snap, true) {
        Ok(v) => v,
        Err(msg) => return (500, format!(r#"{{"error":"{msg}"}}"#)),
    };
    let _ = eng.try_shrink_kv_to(prefix.len());
    let prefix_logits = eng.logits().to_vec();
    let mut base_ckpt = MusePromptCheckpoint::default();
    if !eng.try_save_checkpoint(&mut base_ckpt) {
        return (500, r#"{"error":"session checkpoint buffer allocation failed"}"#.to_string());
    }
    let mut df_base_ckpt = DraftCheckpoint::default();
    if let Some(d) = df.as_ref() {
        let _ = d.try_save_checkpoint(&mut df_base_ckpt);
    }

    let max_tail = eng.max_ctx.saturating_sub(prefix.len());
    let Some(swarm) = eng.try_init_swarm(max_workers, max_tail) else {
        return (500, r#"{"error":"session kv allocation failed"}"#.to_string());
    };
    let sid = *next_session_id;
    *next_session_id += 1;
    let slots = (0..max_workers)
        .map(|w| SessionSlotState {
            committed_tokens: Vec::new(),
            rng: Rng::new(slot_seed(42, w)),
            initialized: false,
        })
        .collect();

    eprintln!(
        "[muse-metal session/open] id={} max_workers={} prefix={} (cached={}, prefill={:.1}ms, eng_kv={:.2}GiB, gpu_alloc={:.2}/{:.2}GiB)",
        sid, max_workers, prefix.len(), start_idx, prefill_ms,
        eng.kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        eng.gpu.current_allocated_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        eng.gpu.recommended_working_set_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    *active_session = Some(ActiveSession {
        session_id: sid,
        prefix: prefix.clone(),
        prefix_logits,
        base_ckpt,
        df_base_ckpt,
        draft_pool: None,
        swarm,
        slots,
    });
    (
        200,
        format!(
            r#"{{"session_id":{},"prefix_tokens":{},"cached_tokens":{},"prefill_ms":{:.2},"max_workers":{},"max_ctx":{}}}"#,
            sid, prefix.len(), start_idx, prefill_ms, max_workers, eng.max_ctx
        ),
    )
}

pub(crate) fn handle_session_drop_slot(body: &str, active_session: &mut Option<ActiveSession>) -> String {
    let Some(sess) = active_session.as_mut() else {
        return r#"{"error":"no active session"}"#.to_string();
    };
    let Some(req_sid) = json_get_u64_exact(body, "session_id") else {
        return r#"{"error":"missing or invalid session_id"}"#.to_string();
    };
    if req_sid != sess.session_id {
        return format!(r#"{{"error":"session_id mismatch (got {}, active {})"}}"#, req_sid, sess.session_id);
    }
    let Some(slot_u64) = json_get_u64_exact(body, "slot") else {
        return r#"{"error":"missing or invalid slot"}"#.to_string();
    };
    let slot = slot_u64 as usize;
    if slot >= sess.slots.len() {
        return format!(r#"{{"error":"slot {slot} >= max_workers {}"}}"#, sess.slots.len());
    }
    sess.swarm.worker_steps[slot] = 0;
    sess.slots[slot].committed_tokens.clear();
    sess.slots[slot].initialized = false;
    if let Some(pool) = sess.draft_pool.as_mut() {
        pool.invalidate_slot(slot);
    }
    format!(r#"{{"session_id":{},"dropped_slot":{}}}"#, sess.session_id, slot)
}

pub(crate) fn handle_session_close(body: &str, active_session: &mut Option<ActiveSession>) -> String {
    let Some(req_sid) = json_get_u64_exact(body, "session_id") else {
        return r#"{"error":"missing or invalid session_id"}"#.to_string();
    };
    let Some(sess) = active_session.as_ref() else {
        return format!(r#"{{"closed":false,"session_id":{req_sid}}}"#);
    };
    if req_sid != sess.session_id {
        return format!(r#"{{"error":"session_id mismatch (got {}, active {})"}}"#, req_sid, sess.session_id);
    }
    *active_session = None;
    format!(r#"{{"closed":true,"session_id":{req_sid}}}"#)
}

/// Resumable multi-slot step (`POST /session/step`):
/// Accepts canonical per-slot `tails` (tokens AFTER `session.prefix`), preflights KV capacity atomically
/// before mutating any slot, appends only the delta via `append_swarm_tokens` (or cleanly resets a slot
/// if chat-template history diverged), and runs ONE synchronized All-52-Layer Split-K decode turn across
/// all ready slots, retaining private KV across turns!
pub(crate) fn handle_session_step(
    body: &str,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    cached_tokens: &mut Vec<u32>,
    cache: &mut PromptCache,
    pinned_snap: &mut Option<PromptCache>,
    active_session: &mut Option<ActiveSession>,
) -> String {
    let Some(sess) = active_session.as_mut() else {
        return r#"{"error":"no active session"}"#.to_string();
    };
    let Some(req_sid) = json_get_u64_exact(body, "session_id") else {
        return r#"{"error":"missing or invalid session_id"}"#.to_string();
    };
    if req_sid != sess.session_id {
        return format!(r#"{{"error":"session_id mismatch (got {}, active {})"}}"#, req_sid, sess.session_id);
    }
    let req_slots = json_get_u32_array(body, "slots").unwrap_or_default();
    let tails = json_get_u32_2d_array(body, "tails").unwrap_or_default();
    if req_slots.is_empty() || req_slots.len() != tails.len() {
        return r#"{"error":"slots and tails must be non-empty arrays of equal length"}"#.to_string();
    }
    let mut seen_mask = 0u64;
    let mut max_needed_tail = 0usize;
    for (i, &s) in req_slots.iter().enumerate() {
        if (s as usize) >= sess.slots.len() {
            return format!(r#"{{"error":"slot {s} >= max_workers {}"}}"#, sess.slots.len());
        }
        if (seen_mask & (1u64 << s)) != 0 {
            return format!(r#"{{"error":"duplicate slot {s}"}}"#);
        }
        seen_mask |= 1u64 << s;
        if let Some(&bad) = tails[i].iter().find(|&&t| (t as usize) >= eng.n_vocab) {
            return format!(r#"{{"error":"slot {s} tail token id {bad} out of vocab"}}"#);
        }
        if sess.prefix.len() + tails[i].len() >= eng.max_ctx {
            return format!(r#"{{"error":"slot {s} tail exceeds native max_ctx {}"}}"#, eng.max_ctx);
        }
        max_needed_tail = max_needed_tail.max(tails[i].len());
    }

    // Atomic preflight: ensure prefix checkpoint & KV growth succeed BEFORE mutating any slot state!
    let mut prefix_resync_ms = 0.0f64;
    let df_pos_desynced = df.as_ref().map_or(false, |d| d.injected_pos != sess.prefix.len());
    if *cached_tokens != sess.prefix || eng.pos != sess.prefix.len() || df_pos_desynced {
        // Reclaim optional ~295 MiB draft pool BEFORE mandatory prefix resync KV allocation (it would be invalidated anyway)!
        sess.draft_pool = None;
        let (_, ms) = match sync_prefix_kv(&sess.prefix, eng, df, cached_tokens, cache, pinned_snap, true) {
            Ok(v) => v,
            Err(msg) => return format!(r#"{{"error":"{msg}"}}"#),
        };
        prefix_resync_ms = ms;
        sess.prefix_logits = eng.logits().to_vec();
        if !eng.try_save_checkpoint(&mut sess.base_ckpt) {
            return r#"{"error":"session checkpoint buffer allocation failed during prefix resync"}"#.to_string();
        }
        if let Some(d) = df.as_ref() {
            let _ = d.try_save_checkpoint(&mut sess.df_base_ckpt);
        }
    } else if let Some(d) = df.as_ref() {
        if !sess.df_base_ckpt.is_valid() || sess.df_base_ckpt.injected_pos != sess.prefix.len() {
            let _ = d.try_save_checkpoint(&mut sess.df_base_ckpt);
        }
    }
    if !eng.try_grow_kv(sess.prefix.len() + max_needed_tail) {
        // Reclaim optional ~295 MiB speculative draft pool before failing mandatory engine KV growth!
        if sess.draft_pool.take().is_none() || !eng.try_grow_kv(sess.prefix.len() + max_needed_tail) {
            return format!(
                r#"{{"error":"session engine kv preflight growth failed for {} total tokens (cap={})"}}"#,
                sess.prefix.len() + max_needed_tail, eng.global_kv_cap
            );
        }
    }
    if max_needed_tail > sess.swarm.global_cap && !eng.try_grow_swarm(&mut sess.swarm, max_needed_tail - 1) {
        // Reclaim optional draft pool + oversized engine KV down to exact staging need and retry once!
        sess.draft_pool = None;
        let _ = eng.try_shrink_kv_to(sess.prefix.len() + max_needed_tail);
        if !eng.try_grow_swarm(&mut sess.swarm, max_needed_tail - 1) {
            return format!(
                r#"{{"error":"session kv preflight growth failed for {} tail tokens (global_cap={})"}}"#,
                max_needed_tail, sess.swarm.global_cap
            );
        }
    }

    let req_max_tokens = json_get_u64_exact(body, "max_tokens").map(|v| v as usize);
    let temp = json_get_f64(body, "temperature").map(|v| v as f32).unwrap_or(0.6);
    let top_p = json_get_f64(body, "top_p").map(|v| v as f32).unwrap_or(0.95);
    let top_k = json_get_u64_exact(body, "top_k").map(|v| v as usize).unwrap_or(64);
    let min_p = json_get_f64(body, "min_p").map(|v| v as f32).unwrap_or(0.0);
    let base_seed = json_get_u64_exact(body, "seed").unwrap_or(42);
    let seeds = json_get_u32_array(body, "seeds");
    let stop_tokens = json_get_u32_array(body, "stop_tokens").unwrap_or_else(|| vec![TOK_EOS, TOK_EOT]);

    let n_req = req_slots.len();
    let mut first_logits: Vec<Option<Vec<f32>>> = vec![None; n_req];
    let mut worker_max_gen: Vec<usize> = vec![0; n_req];
    let mut inc_prefill_toks = 0usize;
    let mut replay_prefill_toks = 0usize;
    let mut slot_resets = 0usize;
    let mut slot_cache_hits = 0usize;

    let t_pre = Instant::now();
    for (i, &s_u32) in req_slots.iter().enumerate() {
        let s = s_u32 as usize;
        if !sess.slots[s].initialized {
            let sd = seeds
                .as_ref()
                .and_then(|v| v.get(i).copied())
                .map(|v| slot_seed(v as u64, 0))
                .unwrap_or_else(|| slot_seed(base_seed, s));
            sess.slots[s].rng = Rng::new(sd);
            sess.slots[s].initialized = true;
        }
        let avail = eng.max_ctx.saturating_sub(sess.prefix.len() + tails[i].len());
        worker_max_gen[i] = req_max_tokens.map_or(avail, |m| m.min(avail));

        let committed = &sess.slots[s].committed_tokens;
        let lcp = common_prefix_len(committed, &tails[i], committed.len());
        if lcp == committed.len() {
            let delta = &tails[i][lcp..];
            if !delta.is_empty() {
                if lcp > 0 {
                    slot_cache_hits += 1;
                }
                let Some(l) = eng.append_swarm_tokens(&mut sess.swarm, s, delta, &sess.base_ckpt) else {
                    return format!(r#"{{"error":"swarm kv append failed ({} tokens) for slot {s}"}}"#, delta.len());
                };
                if let Some(pool) = sess.draft_pool.as_mut() {
                    pool.invalidate_slot(s);
                }
                sess.slots[s].committed_tokens.extend_from_slice(delta);
                inc_prefill_toks += delta.len();
                first_logits[i] = Some(l);
            } else if committed.is_empty() {
                first_logits[i] = None; // use sess.prefix_logits
            } else {
                // Exact unchanged tail: re-evaluate ONLY the final token by rolling back 1 token if global-only
                // is unsafe on SWA; cleanly reset this slot without double-counting as cache hit.
                let prev_step = sess.swarm.worker_steps[s];
                sess.swarm.worker_steps[s] = 0;
                let Some(l) = eng.append_swarm_tokens(&mut sess.swarm, s, &tails[i], &sess.base_ckpt) else {
                    sess.swarm.worker_steps[s] = prev_step;
                    return format!(r#"{{"error":"swarm kv re-eval failed for slot {s}"}}"#);
                };
                if let Some(pool) = sess.draft_pool.as_mut() {
                    pool.invalidate_slot(s);
                }
                sess.slots[s].committed_tokens.clear();
                sess.slots[s].committed_tokens.extend_from_slice(&tails[i]);
                replay_prefill_toks += tails[i].len();
                slot_resets += 1;
                first_logits[i] = Some(l);
            }
        } else {
            // Canonical template rewrite diverged from committed history: cleanly reset ONLY this slot.
            let prev_step = sess.swarm.worker_steps[s];
            sess.swarm.worker_steps[s] = 0;
            if !tails[i].is_empty() {
                let Some(l) = eng.append_swarm_tokens(&mut sess.swarm, s, &tails[i], &sess.base_ckpt) else {
                    sess.swarm.worker_steps[s] = prev_step;
                    return format!(r#"{{"error":"swarm kv reset failed ({} tokens) for slot {s}"}}"#, tails[i].len());
                };
                sess.slots[s].committed_tokens.clear();
                sess.slots[s].committed_tokens.extend_from_slice(&tails[i]);
                replay_prefill_toks += tails[i].len();
                first_logits[i] = Some(l);
            } else {
                sess.slots[s].committed_tokens.clear();
            }
            if let Some(pool) = sess.draft_pool.as_mut() {
                pool.invalidate_slot(s);
            }
            slot_resets += 1;
        }
    }
    let append_prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut gens: Vec<Vec<u32>> = vec![Vec::new(); n_req];
    let mut finish_reasons: Vec<&'static str> = vec!["length"; n_req];
    let mut pending_next: Vec<u32> = vec![0; n_req];
    let mut active_indices: Vec<usize> = Vec::with_capacity(n_req);
    let mut total_gen_toks = 0usize;
    let mut decode_gen_toks = 0usize;
    let mut steps = 0usize;

    let t_dec = Instant::now();
    for i in 0..n_req {
        if worker_max_gen[i] == 0 {
            continue;
        }
        let s = req_slots[i] as usize;
        let logits_ref: &[f32] = match first_logits[i].as_deref() {
            Some(v) => v,
            None => &sess.prefix_logits,
        };
        let first = sample_logits(logits_ref, temp, top_k, top_p, min_p, &mut sess.slots[s].rng);
        gens[i].push(first);
        total_gen_toks += 1;
        if stop_tokens.contains(&first) {
            finish_reasons[i] = "stop";
        } else if gens[i].len() < worker_max_gen[i] && sess.swarm.worker_steps[s] < sess.swarm.max_tail {
            pending_next[i] = first;
            active_indices.push(i);
        }
    }

    let mut b1_tail_tokens = 0usize;
    let mut gear_shift_ms = 0.0f64;
    let mut tree_rounds = 0usize;
    let mut total_tree_acc = 0usize;
    let mut mt_rounds = 0usize;
    let mut mt_worker_rounds = 0usize;
    let mut mt_tokens = 0usize;
    let mut export_ms = 0.0f64;
    let mut fallback_count = 0usize;
    let lenient_hits = 0usize;

    if !active_indices.is_empty() {
        let mut active_slots: Vec<u32> = Vec::with_capacity(n_req);
        let mut step_toks: Vec<u32> = Vec::with_capacity(n_req);
        let mut rem_gens: Vec<usize> = Vec::with_capacity(n_req);
        let mut next_active: Vec<usize> = Vec::with_capacity(n_req);
        let mut gear_shift_disabled = false;
        let mut mt_disabled = false;

        while !active_indices.is_empty() {
            if active_indices.len() == 1 && !gear_shift_disabled {
                // Release optional ~295 MiB multi-tree pool before B=1 staging/export!
                sess.draft_pool = None;
                if let Some(d) = df.as_mut() {
                    if sess.base_ckpt.is_valid()
                        && sess.base_ckpt.pos == sess.prefix.len()
                        && sess.df_base_ckpt.is_valid()
                        && sess.df_base_ckpt.injected_pos == sess.prefix.len()
                    {
                        let i = active_indices[0];
                        let s = req_slots[i] as usize;
                        let slot_st = &mut sess.slots[s];
                        let gs = run_b1_dflash_tail(
                            eng, d, &mut sess.swarm, s, &sess.base_ckpt, &sess.df_base_ckpt,
                            &mut pending_next[i], &mut gens[i], Some(&mut slot_st.committed_tokens),
                            worker_max_gen[i], true, temp, top_k, top_p, min_p, &stop_tokens, &mut slot_st.rng,
                        );
                        b1_tail_tokens += gs.b1_tail_tokens;
                        gear_shift_ms += gs.gear_shift_ms;
                        tree_rounds += gs.tree_rounds;
                        total_tree_acc += gs.total_acc;
                        export_ms += gs.export_ms;
                        fallback_count += gs.fallback_count;
                        total_gen_toks += gs.b1_tail_tokens;
                        decode_gen_toks += gs.b1_tail_tokens;
                        steps += gs.tree_rounds;
                        if let Some(fin) = gs.finish_reason {
                            finish_reasons[i] = fin;
                            active_indices.clear();
                            break;
                        }
                        gear_shift_disabled = true;
                    } else {
                        gear_shift_disabled = true;
                    }
                }
            }

            if (2..=4).contains(&active_indices.len()) && !mt_disabled {
                if let Some(d) = df.as_ref() {
                    if sess.draft_pool.is_none() {
                        match d.try_init_swarm_pool(sess.slots.len().min(4)) {
                            Some(p) => sess.draft_pool = Some(p),
                            None => {
                                mt_disabled = true;
                                fallback_count += 1;
                            }
                        }
                    }
                    if let Some(pool) = sess.draft_pool.as_mut() {
                        active_slots.clear();
                        step_toks.clear();
                        rem_gens.clear();
                        for &i in &active_indices {
                            active_slots.push(req_slots[i]);
                            step_toks.push(pending_next[i]);
                            rem_gens.push(worker_max_gen[i].saturating_sub(gens[i].len()));
                        }
                        let base_df_ckpt = if sess.df_base_ckpt.is_valid()
                            && sess.df_base_ckpt.injected_pos == sess.prefix.len()
                        {
                            Some(&sess.df_base_ckpt)
                        } else {
                            None
                        };
                        let sess_slots = &mut sess.slots;
                        match run_multi_tree_round(
                            eng, d, pool, &mut sess.swarm, base_df_ckpt,
                            &active_slots, &step_toks, &rem_gens, true, None, &stop_tokens,
                            |wi, logits| {
                                let s = active_slots[wi] as usize;
                                sample_logits(logits, temp, top_k, top_p, min_p, &mut sess_slots[s].rng)
                            },
                        ) {
                            MultiTreeRoundOut::Done { total_emitted, workers, .. } => {
                                steps += 1;
                                mt_rounds += 1;
                                mt_worker_rounds += active_indices.len();
                                mt_tokens += total_emitted;
                                total_gen_toks += total_emitted;
                                decode_gen_toks += total_emitted;
                                next_active.clear();
                                for (wi, wout) in workers.into_iter().enumerate() {
                                    let i = active_indices[wi];
                                    let s = req_slots[i] as usize;
                                    sess_slots[s].committed_tokens.extend_from_slice(&wout.committed);
                                    gens[i].extend_from_slice(&wout.emitted);
                                    if let Some(fin) = wout.finish_reason {
                                        finish_reasons[i] = fin;
                                    } else if let Some(np) = wout.next_pending {
                                        pending_next[i] = np;
                                        next_active.push(i);
                                    }
                                }
                                std::mem::swap(&mut active_indices, &mut next_active);
                                continue;
                            }
                            MultiTreeRoundOut::Fallback => {
                                mt_disabled = true;
                                fallback_count += 1;
                                sess.draft_pool = None;
                            }
                        }
                    }
                }
            }

            if active_indices.len() > 4 && sess.draft_pool.is_some() {
                // Reclaim optional ~295 MiB multi-tree pool while decoding wide B > 4 bursts!
                sess.draft_pool = None;
            }
            let max_st = active_indices
                .iter()
                .map(|&i| sess.swarm.worker_steps[req_slots[i] as usize])
                .max()
                .unwrap_or(0);
            if max_st >= sess.swarm.global_cap && !eng.try_grow_swarm(&mut sess.swarm, max_st) {
                // Reclaim optional ~295 MiB draft pool + temporary staging headroom in self.kv_buf and retry once!
                sess.draft_pool = None;
                let _ = eng.try_shrink_kv_to(sess.prefix.len());
                if !eng.try_grow_swarm(&mut sess.swarm, max_st) {
                    // Preserve all already-committed KV and generated tokens cleanly instead of discarding state!
                    for &i in &active_indices {
                        finish_reasons[i] = "oom";
                    }
                    break;
                }
            }
            active_slots.clear();
            step_toks.clear();
            for &i in &active_indices {
                let s = req_slots[i] as usize;
                let tok_in = pending_next[i];
                active_slots.push(req_slots[i]);
                step_toks.push(tok_in);
                // Record committed input token in lockstep with `forward_swarm_step_slots`!
                sess.slots[s].committed_tokens.push(tok_in);
            }

            eng.forward_swarm_step_slots(&mut sess.swarm, &active_slots, &step_toks, None);
            if let Some(pool) = sess.draft_pool.as_mut() {
                for &s in &active_slots {
                    pool.invalidate_slot(s as usize);
                }
            }
            steps += 1;

            next_active.clear();
            for (batch_idx, &i) in active_indices.iter().enumerate() {
                let s = req_slots[i] as usize;
                let nt = sample_logits(sess.swarm.logits_slot(batch_idx), temp, top_k, top_p, min_p, &mut sess.slots[s].rng);
                gens[i].push(nt);
                total_gen_toks += 1;
                decode_gen_toks += 1;
                if stop_tokens.contains(&nt) {
                    finish_reasons[i] = "stop";
                } else if gens[i].len() >= worker_max_gen[i] || sess.swarm.worker_steps[s] >= sess.swarm.max_tail {
                    finish_reasons[i] = "length";
                } else {
                    pending_next[i] = nt;
                    next_active.push(i);
                }
            }
            std::mem::swap(&mut active_indices, &mut next_active);
        }
    }

    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let agg_tps = if steps > 0 && decode_ms > 0.0 {
        decode_gen_toks as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let mean_acc = if tree_rounds > 0 { total_tree_acc as f64 / tree_rounds as f64 } else { 0.0 };
    let mt_mean_acc = if mt_worker_rounds > 0 { mt_tokens as f64 / mt_worker_rounds as f64 } else { 0.0 };
    eprintln!(
        "[muse-metal session/step] id={} ready={} inc_pre={} replay={} resets={} hits={} pre_ms={:.1} steps={} gen={} ({:.1}ms, {:.1} agg tok/s) mt_rounds={} mt_tok={} mt_acc={:.2} b1_tail={} gs_ms={:.1} rounds={} mean_acc={:.2} exp_ms={:.1} fb={} lenient={} kv={:.2}GiB eng_kv={:.2}GiB gpu={:.2}/{:.2}GiB",
        sess.session_id, n_req, inc_prefill_toks, replay_prefill_toks, slot_resets, slot_cache_hits,
        append_prefill_ms + prefix_resync_ms, steps, total_gen_toks, decode_ms, agg_tps,
        mt_rounds, mt_tokens, mt_mean_acc, b1_tail_tokens, gear_shift_ms, tree_rounds, mean_acc, export_ms, fallback_count, lenient_hits,
        sess.swarm.kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        eng.kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        eng.gpu.current_allocated_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        eng.gpu.recommended_working_set_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    let mut out = String::with_capacity(total_gen_toks * 7 + n_req * 96 + 448);
    out.push_str(r#"{"workers":["#);
    for i in 0..n_req {
        if i > 0 { out.push(','); }
        let s = req_slots[i] as usize;
        out.push_str(&format!(r#"{{"slot":{},"committed_tail_len":{},"tokens":["#, s, sess.slots[s].committed_tokens.len()));
        for (j, &id) in gens[i].iter().enumerate() {
            if j > 0 { out.push(','); }
            out.push_str(&id.to_string());
        }
        out.push_str(&format!(r#"],"finish_reason":"{}"}}"#, finish_reasons[i]));
    }
    out.push_str(&format!(
        r#"],"session_id":{},"prefix_resync_ms":{:.2},"append_prefill_ms":{:.2},"decode_ms":{:.2},"steps":{},"total_generated_tokens":{},"agg_tps":{:.2},"mt_rounds":{},"mt_tokens":{},"mt_mean_acc":{:.2},"b1_tail_tokens":{},"gear_shift_ms":{:.2},"tree_rounds":{},"mean_acc":{:.2},"export_ms":{:.2},"fallback_count":{},"lenient_hits":{},"incremental_prefill_tokens":{},"replayed_prefill_tokens":{},"slot_resets":{},"slot_cache_hits":{},"kv_bytes":{}}}"#,
        sess.session_id, prefix_resync_ms, append_prefill_ms, decode_ms, steps, total_gen_toks, agg_tps,
        mt_rounds, mt_tokens, mt_mean_acc, b1_tail_tokens, gear_shift_ms, tree_rounds, mean_acc, export_ms, fallback_count, lenient_hits,
        inc_prefill_toks, replay_prefill_toks, slot_resets, slot_cache_hits, sess.swarm.kv_bytes
    ));
    out
}
