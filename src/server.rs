//! Zero-dependency HTTP/1.1 token-ID inference RPC server for Muse-Glimmer-1.5 + DFlash-2.
//! Endpoints:
//!   GET  /health      -> {"status":"ok"}
//!   POST /tokenize    -> {"text":"..."} -> {"tokens":[...]}
//!   POST /detokenize  -> {"tokens":[...]} -> {"text":"..."}
//!   POST /generate    -> {"tokens":[...],"max_tokens":N,"temperature":T,"top_p":P,"top_k":K,"seed":S,"stop_tokens":[...]}
//!                        -> {"tokens":[...],"prompt_tokens":...,"cached_tokens":...,"completion_tokens":...,
//!                            "prefill_ms":...,"decode_ms":...,"rounds":...,"mean_acc":...,"finish_reason":"..."}

use crate::dflash2::{DFlash2, DraftCheckpoint};
use crate::engine::{self, MuseEngine, MusePromptCheckpoint};
use crate::tokenizer::Tokenizer;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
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

pub fn serve(eng: &mut MuseEngine, mut df: Option<DFlash2>, port: u16, think_alpha: f32) {
    let tok = Tokenizer::load(&eng.gguf);
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).expect("bind server port");
    eprintln!(
        "[muse-metal serve] listening on http://{addr} (ctx={}, draft={}, think_alpha={:.3})",
        eng.max_ctx, df.is_some(), think_alpha
    );

    let mut cached_tokens: Vec<u32> = Vec::new();
    let mut ckpt_tokens: Vec<u32> = Vec::new();
    let mut eng_ckpt = MusePromptCheckpoint::default();
    let mut df_ckpt = DraftCheckpoint::default();

    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue; };
        let _ = handle_conn(stream, eng, &mut df, &tok, &mut cached_tokens, &mut ckpt_tokens, &mut eng_ckpt, &mut df_ckpt, think_alpha);
    }
}

fn handle_conn(
    mut stream: TcpStream,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    tok: &Tokenizer,
    cached_tokens: &mut Vec<u32>,
    ckpt_tokens: &mut Vec<u32>,
    eng_ckpt: &mut MusePromptCheckpoint,
    df_ckpt: &mut DraftCheckpoint,
    think_alpha: f32,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 { return Ok(()); }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_resp(&mut stream, 400, r#"{"error":"bad request"}"#);
    }
    let (method, path) = (parts[0], parts[1]);

    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let tr = line.trim();
        if tr.is_empty() { break; }
        if let Some((k, v)) = tr.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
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
            let resp = handle_generate(&body_str, eng, df, tok, cached_tokens, ckpt_tokens, eng_ckpt, df_ckpt, think_alpha);
            write_resp(&mut stream, 200, &resp)
        }
        ("POST", "/swarm_generate") => {
            let resp = handle_swarm_generate(&body_str, eng, df, tok, cached_tokens, ckpt_tokens, eng_ckpt, df_ckpt);
            write_resp(&mut stream, 200, &resp)
        }
        _ => write_resp(&mut stream, 404, r#"{"error":"not found"}"#),
    }
}

fn handle_generate(
    body: &str,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    tok: &Tokenizer,
    cached_tokens: &mut Vec<u32>,
    ckpt_tokens: &mut Vec<u32>,
    eng_ckpt: &mut MusePromptCheckpoint,
    df_ckpt: &mut DraftCheckpoint,
    think_alpha: f32,
) -> String {
    let prompt = json_get_u32_array(body, "tokens").unwrap_or_default();
    if prompt.is_empty() {
        return r#"{"error":"empty tokens"}"#.to_string();
    }
    for &tid in &prompt {
        if (tid as usize) >= eng.n_vocab {
            return format!(r#"{{"error":"token id {tid} >= vocab {}"}}"#, eng.n_vocab);
        }
    }
    if prompt.len() > eng.max_ctx {
        return format!(r#"{{"error":"prompt_len {} exceeds max_ctx {}"}}"#, prompt.len(), eng.max_ctx);
    }
    let max_tokens = json_get_f64(body, "max_tokens").map(|v| v as usize).unwrap_or(eng.max_ctx - prompt.len());
    let temp = json_get_f64(body, "temperature").map(|v| v as f32).unwrap_or(0.0);
    let top_p = json_get_f64(body, "top_p").map(|v| v as f32).unwrap_or(0.95);
    let top_k = json_get_f64(body, "top_k").map(|v| v as usize).unwrap_or(64);
    let min_p = json_get_f64(body, "min_p").map(|v| v as f32).unwrap_or(0.05);
    let seed = json_get_f64(body, "seed").map(|v| v as u64).unwrap_or(42);
    let stop_tokens = json_get_u32_array(body, "stop_tokens").unwrap_or_else(|| vec![200001, 200008]);

    let max_gen = max_tokens.min(eng.max_ctx.saturating_sub(prompt.len()));

    // Exact prefix KV + DFlash2 cache check with 0.5ms GPU-blitted Turn-Start Checkpoint fallback
    // (prevents 88s-502s cold KV flushes whenever Jinja re-rendering diverges past SWA_CAP-SWA=513!).
    let mut lcp_cur = 0usize;
    let max_lcp_cur = cached_tokens.len().min(prompt.len().saturating_sub(1));
    while lcp_cur < max_lcp_cur && cached_tokens[lcp_cur] == prompt[lcp_cur] {
        lcp_cur += 1;
    }
    let can_reuse_cur = lcp_cur > 0
        && eng.can_rewind(lcp_cur)
        && df.as_ref().map_or(true, |d| d.can_rewind(lcp_cur));

    let mut lcp_ckpt = 0usize;
    let max_lcp_ckpt = ckpt_tokens.len().min(prompt.len().saturating_sub(1));
    while lcp_ckpt < max_lcp_ckpt && ckpt_tokens[lcp_ckpt] == prompt[lcp_ckpt] {
        lcp_ckpt += 1;
    }
    // Global NoPE layers are linear [0..pos) and intact at [0..eng_ckpt.pos) iff ckpt_tokens is a prefix of cached_tokens!
    let ckpt_prefix_intact = !ckpt_tokens.is_empty()
        && eng_ckpt.pos == ckpt_tokens.len()
        && eng_ckpt.pos <= eng.pos
        && cached_tokens.len() >= ckpt_tokens.len()
        && cached_tokens[..ckpt_tokens.len()] == ckpt_tokens[..];
    let can_reuse_ckpt = ckpt_prefix_intact
        && lcp_ckpt > 0
        && eng_ckpt.can_rewind(lcp_ckpt)
        && df.as_ref().map_or(true, |d| df_ckpt.can_rewind(lcp_ckpt, d.swa, d.swa_cap));

    let t_pre = Instant::now();
    let start_idx = if can_reuse_cur && (!can_reuse_ckpt || lcp_cur >= lcp_ckpt) {
        eng.rewind(lcp_cur);
        if let Some(d) = df.as_mut() { d.rewind(lcp_cur); }
        cached_tokens.truncate(lcp_cur);
        lcp_cur
    } else if can_reuse_ckpt {
        eng.restore_checkpoint(eng_ckpt);
        if let Some(d) = df.as_mut() { d.restore_checkpoint(df_ckpt); }
        eng.rewind(lcp_ckpt);
        if let Some(d) = df.as_mut() { d.rewind(lcp_ckpt); }
        cached_tokens.clear();
        cached_tokens.extend_from_slice(&ckpt_tokens[..lcp_ckpt]);
        lcp_ckpt
    } else {
        eng.reset();
        if let Some(d) = df.as_mut() { d.reset(); }
        cached_tokens.clear();
        ckpt_tokens.clear();
        eng_ckpt.clear();
        df_ckpt.clear();
        0
    };

    let bs = engine::MAX_BATCH;
    let mut p_off = start_idx;
    let inject_start = df.as_ref().map_or(usize::MAX, |d| prompt.len().saturating_sub(d.swa_cap));
    while p_off < prompt.len() {
        let end = (p_off + bs).min(prompt.len());
        let is_last = end == prompt.len();
        let need_inject = df.is_some() && end > inject_start;
        let p0 = eng.pos;
        eng.forward_batch(&prompt[p_off..end], u8::from(is_last), need_inject);
        if let Some(d) = df.as_mut() {
            if need_inject {
                d.inject(&eng.tap_buf, p0, end - p_off);
            } else {
                d.skip_prefill(end - p_off);
            }
        }
        p_off = end;
    }
    cached_tokens.extend_from_slice(&prompt[start_idx..]);
    // Save 0.5ms Turn-Start Checkpoint right after prompt prefill so long generations (>513 tok) never flush KV!
    eng.save_checkpoint(eng_ckpt);
    if let Some(d) = df.as_ref() { d.save_checkpoint(df_ckpt); }
    ckpt_tokens.clear();
    ckpt_tokens.extend_from_slice(&prompt);
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut rng = Rng::new(seed);
    let mut gen: Vec<u32> = Vec::new();
    let mut finish_reason = "length";

    let t_dec = Instant::now();
    let mut rounds = 0usize;
    let mut total_acc = 0usize;
    let mut think_lenient_hits = 0usize;
    let mut think_state = MuseThinkState::from_prompt(&prompt, tok);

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
            while gen.len() < max_gen && eng.pos + d.block_size <= eng.max_ctx {
                let p0 = eng.pos;
                // Dynamic 16-node speculative tree from ONE Pass-1 DFlash-2 forward pass:
                // high-confidence code/JSON auto-degenerates into a 16-token linear chain;
                // uncertain `<think>` turns reallocate dead tail slots into early-slot branches at ZERO extra verify cost!
                let tree = d.draft_tree(&eng.w_buf, eng.emb, eng.out_w, id_last, p0);
                eng.forward_batch_tree(&tree.toks, &tree.depth, &tree.mask, 2, true);

                win_path.clear();
                win_lenient.clear();
                win_path.push(0); // node 0 = id_last (committed at p0)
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
                        // 100% exact lossless target draw first: if `y` is ANY child in the tree, accept losslessly!
                        let y = sample_from_dist(&p_dist, &mut rng);
                        if let Some(&ch) = tree.children[cur].iter().find(|&&c| tree.toks[c] == y) {
                            win_path.push(ch);
                            win_lenient.push(false);
                            spec_state.feed(y, tok);
                            cur = ch;
                            continue;
                        }
                        // Optional `to=self`-only lenient fallback (NEVER on control/stop tokens, NEVER when target has special/stop token!)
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

                // Append accepted draft tokens, stopping immediately on stop_token or max_gen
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
                // Compact winning tree branch into contiguous KV + taps `[p0..p0+commit_n)` & inject into DFlash2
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
            // Finish any remaining capacity near `max_ctx` (< block_size slots left) with scalar decoding,
            // keeping DFlash2 KV injection synchronized so prefix caching remains valid!
            while gen.len() < max_gen && eng.pos < eng.max_ctx && finish_reason != "stop" {
                let p0 = eng.pos;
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
            while gen.len() < max_gen && eng.pos < eng.max_ctx {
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
    let dec_tps = if decode_ms > 0.0 { gen.len() as f64 / (decode_ms / 1000.0) } else { 0.0 };
    eprintln!(
        "[muse-metal req] prompt={} (cached={}) prefill={:.1}ms | gen={} decode={:.1}ms ({:.1} tok/s) rounds={} mean_acc={:.2} lenient={} stop={}",
        prompt.len(), start_idx, prefill_ms,
        gen.len(), decode_ms, dec_tps, rounds, mean_acc, think_lenient_hits, finish_reason
    );

    let mut out = String::with_capacity(gen.len() * 7 + 256);
    out.push_str(r#"{"tokens":["#);
    for (i, id) in gen.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push_str(&id.to_string());
    }
    out.push_str(&format!(
        r#"],"prompt_tokens":{},"cached_tokens":{},"completion_tokens":{},"prefill_ms":{:.2},"decode_ms":{:.2},"rounds":{},"mean_acc":{:.3},"finish_reason":"{}"}}"#,
        prompt.len(),
        start_idx,
        gen.len(),
        prefill_ms,
        decode_ms,
        rounds,
        mean_acc,
        finish_reason,
    ));
    out
}

fn write_resp(stream: &mut TcpStream, code: u16, body: &str) -> std::io::Result<()> {
    let status = match code { 200 => "OK", 400 => "Bad Request", _ => "Not Found" };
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
    let inner = &rest[1..end];
    let mut out = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            out.push(t.parse::<u32>().ok()?);
        }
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

fn handle_swarm_generate(
    body: &str,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    tok: &Tokenizer,
    cached_tokens: &mut Vec<u32>,
    ckpt_tokens: &mut Vec<u32>,
    eng_ckpt: &mut MusePromptCheckpoint,
    df_ckpt: &mut DraftCheckpoint,
) -> String {
    let prefix = json_get_u32_array(body, "prefix_tokens").unwrap_or_default();
    let suffixes = json_get_u32_2d_array(body, "worker_suffixes").unwrap_or_default();
    if prefix.is_empty() {
        return r#"{"error":"empty prefix_tokens"}"#.to_string();
    }
    let n_workers = suffixes.len();
    if n_workers == 0 || n_workers > engine::MAX_BATCH {
        return format!(r#"{{"error":"worker_suffixes len {n_workers} out of 1..={}"}}"#, engine::MAX_BATCH);
    }
    for &tid in &prefix {
        if (tid as usize) >= eng.n_vocab {
            return format!(r#"{{"error":"prefix token id {tid} >= vocab {}"}}"#, eng.n_vocab);
        }
    }
    for (wi, s) in suffixes.iter().enumerate() {
        for &tid in s {
            if (tid as usize) >= eng.n_vocab {
                return format!(r#"{{"error":"worker {wi} token id {tid} >= vocab {}"}}"#, eng.n_vocab);
            }
        }
    }
    let max_suffix = suffixes.iter().map(|s| s.len()).max().unwrap_or(0);
    if prefix.len() + max_suffix + 1 > eng.max_ctx {
        return format!(r#"{{"error":"prefix+suffix exceeds max_ctx {}"}}"#, eng.max_ctx);
    }

    let max_tokens = json_get_f64(body, "max_tokens")
        .map(|v| v as usize)
        .unwrap_or(eng.max_ctx - prefix.len() - max_suffix);
    let temp = json_get_f64(body, "temperature").map(|v| v as f32).unwrap_or(0.0);
    let top_p = json_get_f64(body, "top_p").map(|v| v as f32).unwrap_or(0.95);
    let top_k = json_get_f64(body, "top_k").map(|v| v as usize).unwrap_or(64);
    let min_p = json_get_f64(body, "min_p").map(|v| v as f32).unwrap_or(0.05);
    let seed = json_get_f64(body, "seed").map(|v| v as u64).unwrap_or(42);
    let stop_tokens = json_get_u32_array(body, "stop_tokens").unwrap_or_else(|| vec![TOK_EOS, TOK_EOT]);
    let think_budget: Option<usize> = json_get_f64(body, "think_budget").map(|v| v.max(0.0) as usize);
    let think_close_tokens = json_get_u32_array(body, "think_close_tokens").unwrap_or_default();
    for &tid in &think_close_tokens {
        if (tid as usize) >= eng.n_vocab {
            return format!(r#"{{"error":"think_close_tokens id {tid} >= vocab {}"}}"#, eng.n_vocab);
        }
    }
    let max_gen = max_tokens.min(eng.max_ctx.saturating_sub(prefix.len() + max_suffix));

    // Reuse exact prefix KV + Turn-Start Checkpoint cache (identical to /generate)
    let mut lcp_cur = 0usize;
    let max_lcp_cur = cached_tokens.len().min(prefix.len().saturating_sub(1));
    while lcp_cur < max_lcp_cur && cached_tokens[lcp_cur] == prefix[lcp_cur] {
        lcp_cur += 1;
    }
    let can_reuse_cur = lcp_cur > 0
        && eng.can_rewind(lcp_cur)
        && df.as_ref().map_or(true, |d| d.can_rewind(lcp_cur));

    let mut lcp_ckpt = 0usize;
    let max_lcp_ckpt = ckpt_tokens.len().min(prefix.len().saturating_sub(1));
    while lcp_ckpt < max_lcp_ckpt && ckpt_tokens[lcp_ckpt] == prefix[lcp_ckpt] {
        lcp_ckpt += 1;
    }
    let ckpt_prefix_intact = !ckpt_tokens.is_empty()
        && eng_ckpt.pos == ckpt_tokens.len()
        && eng_ckpt.pos <= eng.pos
        && cached_tokens.len() >= ckpt_tokens.len()
        && cached_tokens[..ckpt_tokens.len()] == ckpt_tokens[..];
    let can_reuse_ckpt = ckpt_prefix_intact
        && lcp_ckpt > 0
        && eng_ckpt.can_rewind(lcp_ckpt)
        && df.as_ref().map_or(true, |d| df_ckpt.can_rewind(lcp_ckpt, d.swa, d.swa_cap));

    let t_pre = Instant::now();
    let start_idx = if can_reuse_cur && (!can_reuse_ckpt || lcp_cur >= lcp_ckpt) {
        eng.rewind(lcp_cur);
        if let Some(d) = df.as_mut() { d.rewind(lcp_cur); }
        cached_tokens.truncate(lcp_cur);
        lcp_cur
    } else if can_reuse_ckpt {
        eng.restore_checkpoint(eng_ckpt);
        if let Some(d) = df.as_mut() { d.restore_checkpoint(df_ckpt); }
        eng.rewind(lcp_ckpt);
        if let Some(d) = df.as_mut() { d.rewind(lcp_ckpt); }
        cached_tokens.clear();
        cached_tokens.extend_from_slice(&ckpt_tokens[..lcp_ckpt]);
        lcp_ckpt
    } else {
        eng.reset();
        if let Some(d) = df.as_mut() { d.reset(); }
        cached_tokens.clear();
        ckpt_tokens.clear();
        eng_ckpt.clear();
        df_ckpt.clear();
        0
    };

    let bs = engine::MAX_BATCH;
    let mut p_off = start_idx;
    let inject_start = df.as_ref().map_or(usize::MAX, |d| prefix.len().saturating_sub(d.swa_cap));
    let need_prefix_logits = suffixes.iter().any(|s| s.is_empty());
    while p_off < prefix.len() {
        let end = (p_off + bs).min(prefix.len());
        let is_last = end == prefix.len();
        let need_inject = df.is_some() && end > inject_start;
        let p0 = eng.pos;
        let lmode = if is_last && need_prefix_logits { 1 } else { 0 };
        eng.forward_batch(&prefix[p_off..end], lmode, need_inject);
        if let Some(d) = df.as_mut() {
            if need_inject {
                d.inject(&eng.tap_buf, p0, end - p_off);
            } else {
                d.skip_prefill(end - p_off);
            }
        }
        p_off = end;
    }
    cached_tokens.extend_from_slice(&prefix[start_idx..]);
    eng.save_checkpoint(eng_ckpt);
    if let Some(d) = df.as_ref() { d.save_checkpoint(df_ckpt); }
    ckpt_tokens.clear();
    ckpt_tokens.extend_from_slice(&prefix);
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let prefix_logits_copy: Vec<f32> = if need_prefix_logits { eng.logits().to_vec() } else { Vec::new() };
    let base_think = MuseThinkState::from_prompt(&prefix, tok);

    let mut rngs: Vec<Rng> = (0..n_workers)
        .map(|w| Rng::new(seed.wrapping_add((w as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))))
        .collect();
    let mut gens: Vec<Vec<u32>> = vec![Vec::new(); n_workers];
    let mut finish_reasons: Vec<&'static str> = vec!["length"; n_workers];
    let mut pending_next: Vec<u32> = vec![0; n_workers];
    let mut think_states: Vec<MuseThinkState> = vec![base_think; n_workers];
    let mut think_toks: Vec<usize> = vec![0; n_workers];
    let mut think_closed: Vec<bool> = vec![false; n_workers];
    let mut force_q: Vec<std::collections::VecDeque<u32>> = vec![std::collections::VecDeque::new(); n_workers];
    let mut active_slots: Vec<u32> = Vec::with_capacity(n_workers);

    let maybe_close_think = |w: usize,
                             think_states: &[MuseThinkState],
                             think_toks: &[usize],
                             think_closed: &mut [bool],
                             force_q: &mut [std::collections::VecDeque<u32>]| {
        if let Some(b) = think_budget {
            if !think_closed[w] && think_states[w].in_think && think_toks[w] >= b && !think_close_tokens.is_empty() {
                think_closed[w] = true;
                for &ct in &think_close_tokens {
                    force_q[w].push_back(ct);
                }
            }
        }
    };

    let t_dec = Instant::now();
    if max_gen > 0 {
        for w in 0..n_workers {
            if suffixes[w].is_empty() {
                // Handle think_budget == Some(0) if prefix already opened to=self
                maybe_close_think(w, &think_states, &think_toks, &mut think_closed, &mut force_q);
                let first = if let Some(ft) = force_q[w].pop_front() {
                    ft
                } else {
                    sample_logits(&prefix_logits_copy, temp, top_k, top_p, min_p, &mut rngs[w])
                };
                gens[w].push(first);
                let was_in_think = think_states[w].in_think;
                think_states[w].feed(first, tok);
                if was_in_think && think_states[w].in_think {
                    think_toks[w] += 1;
                }
                maybe_close_think(w, &think_states, &think_toks, &mut think_closed, &mut force_q);
                if stop_tokens.contains(&first) {
                    finish_reasons[w] = "stop";
                } else if gens[w].len() < max_gen {
                    pending_next[w] = first;
                    active_slots.push(w as u32);
                }
            } else {
                active_slots.push(w as u32);
            }
        }
    }

    let max_tail = (max_suffix + max_gen + 2).min(eng.max_ctx.saturating_sub(prefix.len())).max(1);
    let mut steps = 0usize;
    let mut total_gen_toks: usize = gens.iter().map(|g| g.len()).sum();

    if !active_slots.is_empty() {
        let mut swarm = eng.init_swarm(n_workers, max_tail);
        let mut step_toks: Vec<u32> = Vec::with_capacity(n_workers);
        let mut next_active: Vec<u32> = Vec::with_capacity(n_workers);

        while !active_slots.is_empty() && swarm.step < swarm.max_tail {
            if swarm.step >= swarm.global_cap && !eng.try_grow_swarm(&mut swarm) {
                break;
            }
            let t = swarm.step;
            step_toks.clear();
            for &s in &active_slots {
                let w = s as usize;
                let tok_in = if t < suffixes[w].len() {
                    let st = suffixes[w][t];
                    think_states[w].feed(st, tok);
                    if t + 1 == suffixes[w].len() {
                        maybe_close_think(w, &think_states, &think_toks, &mut think_closed, &mut force_q);
                    }
                    st
                } else {
                    pending_next[w]
                };
                step_toks.push(tok_in);
            }

            eng.forward_swarm_step_slots(&mut swarm, &active_slots, &step_toks, None);
            steps += 1;

            next_active.clear();
            for (idx, &s) in active_slots.iter().enumerate() {
                let w = s as usize;
                if t + 1 < suffixes[w].len() {
                    next_active.push(s);
                    continue;
                }
                let nt = if let Some(ft) = force_q[w].pop_front() {
                    ft
                } else {
                    sample_logits(swarm.logits_slot(idx), temp, top_k, top_p, min_p, &mut rngs[w])
                };
                gens[w].push(nt);
                total_gen_toks += 1;
                let was_in_think = think_states[w].in_think;
                think_states[w].feed(nt, tok);
                if was_in_think && think_states[w].in_think {
                    think_toks[w] += 1;
                }
                maybe_close_think(w, &think_states, &think_toks, &mut think_closed, &mut force_q);
                if stop_tokens.contains(&nt) {
                    finish_reasons[w] = "stop";
                } else if gens[w].len() >= max_gen {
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
    let agg_tps = if decode_ms > 0.0 { total_gen_toks as f64 / (decode_ms / 1000.0) } else { 0.0 };
    eprintln!(
        "[muse-metal swarm] workers={} prefix={} (cached={}, prefill={:.1}ms) steps={} gen_tok={} ({:.1}ms, {:.1} agg tok/s)",
        n_workers, prefix.len(), start_idx, prefill_ms, steps, total_gen_toks, decode_ms, agg_tps
    );

    let mut out = String::with_capacity(total_gen_toks * 7 + n_workers * 64 + 128);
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
        r#"],"prefix_tokens":{},"cached_tokens":{},"prefill_ms":{:.2},"decode_ms":{:.2},"steps":{},"total_generated_tokens":{},"agg_tps":{:.2}}}"#,
        prefix.len(), start_idx, prefill_ms, decode_ms, steps, total_gen_toks, agg_tps
    ));
    out
}
