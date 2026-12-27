//! Portable bit-exact KV snapshots (`.mnkv` v1) for `muse-metal`.
//!
//! Layout (`MNKV0001`, little-endian, streaming SHA-256 trailer):
//!   [Header: 224 bytes]
//!   [Tokens: u32 * n_tokens]
//!   [Target SWA KV: 39 layers * 2(K,V) * swa_rows * 256 * fp16 (<= 97.5 MiB fixed cap)]
//!   [Target Global NoPE KV: 13 layers * 2(K,V) * n_tokens * 256 * fp16 (13.0 KiB/tok)]
//!   [Optional Final Logits: f32 * n_vocab (808 KiB, when FLAG_HAS_LOGITS)]
//!   [Optional DFlash-2 SWA KV: df_layers * 2(K,V) * df_rows * df_kv_dim * fp16 (<= 50 MiB, when FLAG_HAS_DRAFT)]
//!   [SHA-256 Trailer: 32 bytes covering Header || Payload]

use crate::dflash2::{DFlash2, DraftCheckpoint};
use crate::engine::{MuseEngine, MusePromptCheckpoint, KV_DIM, SWA, SWA_CAP};
use crate::gguf::Gguf;
use crate::metal::Buf;
use objc2_metal::MTLBuffer;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub const MNKV_MAGIC: [u8; 8] = *b"MNKV0001";
pub const MNKV_VERSION: u32 = 1;
pub const MNKV_HEADER_BYTES: usize = 224;
pub const MNKV_TRAILER_BYTES: usize = 32;
pub const MNKV_KV_ABI: u32 = 1;

pub const FLAG_HAS_LOGITS: u32 = 1 << 0;
pub const FLAG_HAS_DRAFT: u32 = 1 << 1;
const KNOWN_FLAGS: u32 = FLAG_HAS_LOGITS | FLAG_HAS_DRAFT;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

// ---- Hardware-accelerated SHA-256 via macOS CommonCrypto (zero external crates) ----

#[repr(C)]
struct CcSha256Ctx {
    count: [u32; 2],
    hash: [u32; 8],
    wbuf: [u32; 16],
}

extern "C" {
    fn CC_SHA256_Init(c: *mut CcSha256Ctx) -> i32;
    fn CC_SHA256_Update(c: *mut CcSha256Ctx, data: *const c_void, len: u32) -> i32;
    fn CC_SHA256_Final(md: *mut u8, c: *mut CcSha256Ctx) -> i32;
}

pub struct Sha256 {
    ctx: CcSha256Ctx,
}

impl Sha256 {
    pub fn new() -> Self {
        let mut ctx = CcSha256Ctx { count: [0; 2], hash: [0; 8], wbuf: [0; 16] };
        unsafe { CC_SHA256_Init(&mut ctx); }
        Self { ctx }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        const MAX_CHUNK: usize = 1 << 30; // 1 GiB (fits comfortably in u32)
        while !data.is_empty() {
            let n = data.len().min(MAX_CHUNK);
            unsafe {
                CC_SHA256_Update(&mut self.ctx, data.as_ptr() as *const c_void, n as u32);
            }
            data = &data[n..];
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let mut out = [0u8; 32];
        unsafe { CC_SHA256_Final(out.as_mut_ptr(), &mut self.ctx); }
        out
    }
}

pub fn hex_digest(d: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in d {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

pub fn tokens_sha256(tokens: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(&(tokens.len() as u64).to_le_bytes());
    let mut chunk = [0u8; 4096];
    let mut i = 0usize;
    while i < tokens.len() {
        let n = (tokens.len() - i).min(1024);
        for j in 0..n {
            chunk[j * 4..j * 4 + 4].copy_from_slice(&tokens[i + j].to_le_bytes());
        }
        h.update(&chunk[..n * 4]);
        i += n;
    }
    h.finalize()
}

/// Deterministic chunked Merkle SHA-256 over the exact `gguf.file_len` bytes.
/// Uses identical 64 MiB chunk boundaries and leaf digests regardless of `max_threads`
/// so model identity is 100% portable across single- and multi-core hosts.
pub fn gguf_identity_sha256_with_threads(gguf: &Gguf, max_threads: usize) -> [u8; 32] {
    const CHUNK_BYTES: usize = 64 * 1024 * 1024;
    let total = gguf.file_len;
    let base_addr = gguf.map as usize;
    let n_chunks = total.div_ceil(CHUNK_BYTES).max(1);
    let n_threads = max_threads.max(1).min(8).min(n_chunks);
    let mut chunk_digests = vec![[0u8; 32]; n_chunks];

    let hash_chunk = |ci: usize| -> [u8; 32] {
        let off = ci * CHUNK_BYTES;
        let len = total.saturating_sub(off).min(CHUNK_BYTES);
        let bytes = unsafe { std::slice::from_raw_parts((base_addr + off) as *const u8, len) };
        let mut h = Sha256::new();
        h.update(bytes);
        h.finalize()
    };

    if n_threads <= 1 {
        for (ci, dst) in chunk_digests.iter_mut().enumerate() {
            *dst = hash_chunk(ci);
        }
    } else {
        let per_t = n_chunks.div_ceil(n_threads);
        std::thread::scope(|s| {
            for (ti, out_slice) in chunk_digests.chunks_mut(per_t).enumerate() {
                let start_chunk = ti * per_t;
                s.spawn(move || {
                    for (local_i, dst) in out_slice.iter_mut().enumerate() {
                        *dst = hash_chunk(start_chunk + local_i);
                    }
                });
            }
        });
    }

    let mut root = Sha256::new();
    root.update(b"MNKV_GGUF_MERKLE_V1");
    root.update(&(total as u64).to_le_bytes());
    root.update(&(CHUNK_BYTES as u64).to_le_bytes());
    for d in &chunk_digests {
        root.update(d);
    }
    root.finalize()
}

pub fn gguf_identity_sha256(gguf: &Gguf) -> [u8; 32] {
    let n_threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4);
    gguf_identity_sha256_with_threads(gguf, n_threads)
}

pub fn engine_model_sha256(eng: &mut MuseEngine) -> [u8; 32] {
    if let Some(d) = eng.model_sha256 {
        return d;
    }
    let t0 = Instant::now();
    let d = gguf_identity_sha256(&eng.gguf);
    eng.model_sha256 = Some(d);
    eprintln!(
        "[muse-metal kv] computed model SHA-256 {}.. ({:.2} GiB) in {:.1}ms",
        &hex_digest(&d)[..16],
        eng.gguf.file_len as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    d
}

pub fn draft_model_sha256(df: &mut DFlash2) -> [u8; 32] {
    if let Some(d) = df.draft_sha256 {
        return d;
    }
    let t0 = Instant::now();
    let d = gguf_identity_sha256(df.gguf_ref());
    df.draft_sha256 = Some(d);
    eprintln!(
        "[muse-metal kv] computed draft SHA-256 {}.. ({:.2} GiB) in {:.1}ms",
        &hex_digest(&d)[..16],
        df.gguf_ref().file_len as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    d
}

// ---- Strict snapshot name & path safety ----

pub fn validate_snapshot_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > 128 {
        return Err("snapshot name must be 1..=128 characters".to_string());
    }
    if name.starts_with('.') || name.contains("..") {
        return Err("snapshot name must not start with '.' or contain '..'".to_string());
    }
    if !name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')) {
        return Err("snapshot name may only contain [A-Za-z0-9._-]".to_string());
    }
    Ok(())
}

pub fn resolve_snapshot_path(kv_dir: &Path, name: &str) -> Result<PathBuf, String> {
    validate_snapshot_name(name)?;
    let md = std::fs::symlink_metadata(kv_dir).map_err(|e| format!("kv_dir unavailable: {e}"))?;
    if !md.file_type().is_dir() {
        return Err("kv_dir must be a real directory (not a symlink)".to_string());
    }
    let fname = if name.ends_with(".mnkv") {
        name.to_string()
    } else {
        format!("{name}.mnkv")
    };
    Ok(kv_dir.join(fname))
}

fn open_readonly_nofollow(path: &Path) -> Result<File, String> {
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .map_err(|e| format!("open snapshot failed: {e}"))?;
    let md = f.metadata().map_err(|e| format!("stat snapshot failed: {e}"))?;
    if !md.file_type().is_file() {
        return Err("snapshot path is not a regular file".to_string());
    }
    Ok(f)
}

pub struct StagedSaveFile {
    pub(crate) dst_path: PathBuf,
    pub(crate) tmp_path: PathBuf,
    pub(crate) file: Option<File>,
}

impl Drop for StagedSaveFile {
    fn drop(&mut self) {
        self.file.take();
        if self.tmp_path.exists() {
            let _ = std::fs::remove_file(&self.tmp_path);
        }
    }
}

/// Preflight snapshot destination & allocate an exclusive temporary file BEFORE any GPU prefill work!
pub fn begin_save_file(kv_dir: &Path, name: &str) -> Result<StagedSaveFile, String> {
    let dst_path = resolve_snapshot_path(kv_dir, name)?;
    if let Ok(md) = std::fs::symlink_metadata(&dst_path) {
        if !md.file_type().is_file() {
            return Err("snapshot destination exists and is not a regular file".to_string());
        }
    }
    let (tmp_path, file) = create_exclusive_tmp(kv_dir, name)?;
    Ok(StagedSaveFile { dst_path, tmp_path, file: Some(file) })
}

fn sync_parent_dir(dir: &Path) -> Result<(), String> {
    let d = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(dir)
        .map_err(|e| format!("open kv_dir for sync failed: {e}"))?;
    d.sync_all().map_err(|e| format!("sync kv_dir failed: {e}"))?;
    Ok(())
}

fn create_exclusive_tmp(kv_dir: &Path, name: &str) -> Result<(PathBuf, File), String> {
    let pid = std::process::id();
    for _ in 0..16 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = kv_dir.join(format!(".tmp.{name}.{pid}.{seq}.mnkv"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&tmp_path)
        {
            Ok(f) => return Ok((tmp_path, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create temp snapshot failed: {e}")),
        }
    }
    Err("could not allocate unique temp snapshot file".to_string())
}

// ---- Header serialization / checked geometry ----

#[derive(Debug, Clone)]
pub struct MnkvHeader {
    pub version: u32,
    pub flags: u32,
    pub kv_abi: u32,
    pub model_sha256: [u8; 32],
    pub draft_sha256: [u8; 32],
    pub tokens_sha256: [u8; 32],
    pub n_tokens: u64,
    pub swa_valid_from: u64,
    pub layer_pattern_mask: u64,
    pub n_vocab: u32,
    pub n_layers: u32,
    pub n_swa_layers: u32,
    pub n_global_layers: u32,
    pub kv_dim: u32,
    pub swa_rows: u32,
    pub df_n_layers: u32,
    pub df_kv_dim: u32,
    pub df_swa_cap: u32,
    pub df_rows: u32,
    pub df_min_valid_pos: u64,
    pub df_start_pos: u64,
    pub total_bytes: u64,
}

impl MnkvHeader {
    fn encode(&self) -> [u8; MNKV_HEADER_BYTES] {
        let mut b = [0u8; MNKV_HEADER_BYTES];
        let mut o = 0usize;
        let mut put = |s: &[u8]| {
            b[o..o + s.len()].copy_from_slice(s);
            o += s.len();
        };
        put(&MNKV_MAGIC);
        put(&self.version.to_le_bytes());
        put(&(MNKV_HEADER_BYTES as u32).to_le_bytes());
        put(&self.flags.to_le_bytes());
        put(&self.kv_abi.to_le_bytes());
        put(&self.model_sha256);
        put(&self.draft_sha256);
        put(&self.tokens_sha256);
        put(&self.n_tokens.to_le_bytes());
        put(&self.swa_valid_from.to_le_bytes());
        put(&self.layer_pattern_mask.to_le_bytes());
        put(&self.n_vocab.to_le_bytes());
        put(&self.n_layers.to_le_bytes());
        put(&self.n_swa_layers.to_le_bytes());
        put(&self.n_global_layers.to_le_bytes());
        put(&self.kv_dim.to_le_bytes());
        put(&self.swa_rows.to_le_bytes());
        put(&self.df_n_layers.to_le_bytes());
        put(&self.df_kv_dim.to_le_bytes());
        put(&self.df_swa_cap.to_le_bytes());
        put(&self.df_rows.to_le_bytes());
        put(&self.df_min_valid_pos.to_le_bytes());
        put(&self.df_start_pos.to_le_bytes());
        put(&self.total_bytes.to_le_bytes());
        debug_assert_eq!(o + 16, MNKV_HEADER_BYTES);
        b
    }

    fn decode(b: &[u8; MNKV_HEADER_BYTES]) -> Result<Self, String> {
        if b[0..8] != MNKV_MAGIC {
            return Err("invalid snapshot magic (expected MNKV0001)".to_string());
        }
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let arr32 = |o: usize| -> [u8; 32] { b[o..o + 32].try_into().unwrap() };

        let version = u32_at(8);
        let hdr_bytes = u32_at(12) as usize;
        let flags = u32_at(16);
        let kv_abi = u32_at(20);
        if version != MNKV_VERSION {
            return Err(format!("unsupported snapshot version {version}"));
        }
        if hdr_bytes != MNKV_HEADER_BYTES {
            return Err(format!("unexpected snapshot header_bytes {hdr_bytes}"));
        }
        if (flags & !KNOWN_FLAGS) != 0 {
            return Err(format!("unsupported snapshot flags 0x{flags:08x}"));
        }
        if kv_abi != MNKV_KV_ABI {
            return Err(format!("unsupported snapshot kv_abi {kv_abi} (expected {MNKV_KV_ABI})"));
        }
        if b[208..224].iter().any(|&x| x != 0) {
            return Err("non-zero reserved header bytes".to_string());
        }

        Ok(Self {
            version,
            flags,
            kv_abi,
            model_sha256: arr32(24),
            draft_sha256: arr32(56),
            tokens_sha256: arr32(88),
            n_tokens: u64_at(120),
            swa_valid_from: u64_at(128),
            layer_pattern_mask: u64_at(136),
            n_vocab: u32_at(144),
            n_layers: u32_at(148),
            n_swa_layers: u32_at(152),
            n_global_layers: u32_at(156),
            kv_dim: u32_at(160),
            swa_rows: u32_at(164),
            df_n_layers: u32_at(168),
            df_kv_dim: u32_at(172),
            df_swa_cap: u32_at(176),
            df_rows: u32_at(180),
            df_min_valid_pos: u64_at(184),
            df_start_pos: u64_at(192),
            total_bytes: u64_at(200),
        })
    }

    fn expected_total_bytes(&self) -> Result<u64, String> {
        let tok_bytes = self.n_tokens.checked_mul(4).ok_or("tokens size overflow")?;
        let swa_row_bytes = (self.kv_dim as u64).checked_mul(2).ok_or("swa row overflow")?;
        let swa_bytes = (self.n_swa_layers as u64)
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.swa_rows as u64))
            .and_then(|v| v.checked_mul(swa_row_bytes))
            .ok_or("swa section overflow")?;
        let global_bytes = (self.n_global_layers as u64)
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.n_tokens))
            .and_then(|v| v.checked_mul(swa_row_bytes))
            .ok_or("global section overflow")?;
        let logits_bytes = if (self.flags & FLAG_HAS_LOGITS) != 0 {
            (self.n_vocab as u64).checked_mul(4).ok_or("logits section overflow")?
        } else {
            0
        };
        let draft_bytes = if (self.flags & FLAG_HAS_DRAFT) != 0 {
            let df_row_bytes = (self.df_kv_dim as u64).checked_mul(2).ok_or("draft row overflow")?;
            (self.df_n_layers as u64)
                .checked_mul(2)
                .and_then(|v| v.checked_mul(self.df_rows as u64))
                .and_then(|v| v.checked_mul(df_row_bytes))
                .ok_or("draft section overflow")?
        } else {
            0
        };
        (MNKV_HEADER_BYTES as u64)
            .checked_add(tok_bytes)
            .and_then(|v| v.checked_add(swa_bytes))
            .and_then(|v| v.checked_add(global_bytes))
            .and_then(|v| v.checked_add(logits_bytes))
            .and_then(|v| v.checked_add(draft_bytes))
            .and_then(|v| v.checked_add(MNKV_TRAILER_BYTES as u64))
            .ok_or_else(|| "snapshot total_bytes overflow".to_string())
    }
}

// ---- Streaming Hashed Writer / Reader ----

struct HashWriter<W: Write> {
    inner: W,
    hasher: Sha256,
    written: u64,
}

impl<W: Write> HashWriter<W> {
    fn new(inner: W) -> Self {
        Self { inner, hasher: Sha256::new(), written: 0 }
    }
    fn write_all_hashed(&mut self, data: &[u8]) -> Result<(), String> {
        self.inner.write_all(data).map_err(|e| format!("write snapshot failed: {e}"))?;
        self.hasher.update(data);
        self.written += data.len() as u64;
        Ok(())
    }
    fn finish_with_trailer(mut self) -> Result<(W, [u8; 32], u64), String> {
        let digest = self.hasher.finalize();
        self.inner.write_all(&digest).map_err(|e| format!("write snapshot trailer failed: {e}"))?;
        self.inner.flush().map_err(|e| format!("flush snapshot failed: {e}"))?;
        Ok((self.inner, digest, self.written + MNKV_TRAILER_BYTES as u64))
    }
}

struct HashReader<R: Read> {
    inner: R,
    hasher: Sha256,
}

impl<R: Read> HashReader<R> {
    fn new(inner: R) -> Self {
        Self { inner, hasher: Sha256::new() }
    }
    fn read_exact_hashed(&mut self, buf: &mut [u8]) -> Result<(), String> {
        self.inner.read_exact(buf).map_err(|e| format!("read snapshot failed: {e}"))?;
        self.hasher.update(buf);
        Ok(())
    }
    fn skip_hashed(&mut self, mut n: u64) -> Result<(), String> {
        let mut scratch = [0u8; 64 * 1024];
        while n > 0 {
            let take = (n as usize).min(scratch.len());
            self.read_exact_hashed(&mut scratch[..take])?;
            n -= take as u64;
        }
        Ok(())
    }
    fn verify_trailer_and_eof(mut self) -> Result<[u8; 32], String> {
        let mut trailer = [0u8; MNKV_TRAILER_BYTES];
        self.inner.read_exact(&mut trailer).map_err(|e| format!("read snapshot trailer failed: {e}"))?;
        let mut extra = [0u8; 1];
        if self.inner.read(&mut extra).map_err(|e| format!("eof check failed: {e}"))? != 0 {
            return Err("snapshot has unexpected trailing bytes".to_string());
        }
        let computed = self.hasher.finalize();
        if computed != trailer {
            return Err("snapshot SHA-256 integrity check failed (corrupted file)".to_string());
        }
        Ok(computed)
    }
}

// ---- Public Results & API ----

#[derive(Debug, Clone)]
pub struct SaveKvResult {
    pub kv_id: String,
    pub tokens: usize,
    pub swa_rows: usize,
    pub bytes: u64,
    pub has_logits: bool,
    pub has_draft_kv: bool,
    pub save_ms: f64,
}

#[derive(Debug, Clone)]
pub struct LoadKvResult {
    pub tokens: Vec<u32>,
    pub kv_id: String,
    pub swa_rows: usize,
    pub bytes: u64,
    pub last_logits: Option<Vec<f32>>,
    pub has_draft_kv: bool,
    pub draft_restored: bool,
    pub load_ms: f64,
}

#[derive(Debug, Clone)]
pub struct KvInfoResult {
    pub kv_id: String,
    pub tokens: usize,
    pub swa_rows: usize,
    pub bytes: u64,
    pub compatible_model: bool,
    pub has_logits: bool,
    pub has_draft_kv: bool,
    pub compatible_draft: bool,
}

/// Save committed engine state `[0..eng.pos)` to `<kv_dir>/<name>.mnkv` atomically.
/// Caller must ensure `committed_tokens.len() == eng.pos` and `eng.pos > 0`.
pub fn save_kv_snapshot(
    kv_dir: &Path,
    name: &str,
    committed_tokens: &[u32],
    last_logits: Option<&[f32]>,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
) -> Result<SaveKvResult, String> {
    let staged = begin_save_file(kv_dir, name)?;
    save_kv_snapshot_into(staged, kv_dir, committed_tokens, last_logits, eng, df)
}

/// Write committed engine state into an already-preflighted `StagedSaveFile` and publish atomically.
pub fn save_kv_snapshot_into(
    mut staged: StagedSaveFile,
    kv_dir: &Path,
    committed_tokens: &[u32],
    last_logits: Option<&[f32]>,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
) -> Result<SaveKvResult, String> {
    let t0 = Instant::now();
    if committed_tokens.is_empty() || committed_tokens.len() != eng.pos {
        return Err(format!(
            "cannot save snapshot: committed_tokens.len()={} != eng.pos={} (or empty)",
            committed_tokens.len(),
            eng.pos
        ));
    }
    let n_tokens = eng.pos;
    if n_tokens > eng.max_ctx {
        return Err(format!("eng.pos {n_tokens} exceeds max_ctx {}", eng.max_ctx));
    }
    let swa_valid_from = eng.swa_oldest_kept();
    // Next token at `n_tokens` attends to `[n_tokens.saturating_sub(SWA - 1) .. n_tokens]` (2047 prior rows).
    let min_req_swa = n_tokens.saturating_sub(SWA - 1);
    if swa_valid_from > min_req_swa {
        return Err(format!(
            "target SWA history incomplete (swa_valid_from={swa_valid_from} > required {min_req_swa})"
        ));
    }
    let swa_rows = n_tokens.saturating_sub(swa_valid_from);
    if swa_rows > SWA_CAP {
        return Err(format!("swa_rows {swa_rows} > SWA_CAP {SWA_CAP}"));
    }

    if let Some(ls) = last_logits {
        if ls.len() != eng.n_vocab {
            return Err(format!("last_logits len {} != n_vocab {}", ls.len(), eng.n_vocab));
        }
    }

    let layer_info = eng.layer_kv_info();
    let n_layers = layer_info.len();
    let n_swa_layers = layer_info.iter().filter(|x| x.0).count();
    let n_global_layers = n_layers - n_swa_layers;
    let model_sha = engine_model_sha256(eng);
    let tok_sha = tokens_sha256(committed_tokens);

    let mut flags = 0u32;
    if last_logits.is_some() {
        flags |= FLAG_HAS_LOGITS;
    }

    // Optional warm DFlash-2 SWA KV block when draft is aligned & has valid injected rows.
    let mut draft_sha = [0u8; 32];
    let mut df_n_layers = 0u32;
    let mut df_kv_dim = 0u32;
    let mut df_swa_cap = 0u32;
    let mut df_rows = 0u32;
    let mut df_min_valid_pos = 0u64;
    let mut df_start_pos = 0u64;
    if let Some(d) = df.as_mut() {
        if d.injected_pos == n_tokens {
            let (d_start, d_end) = d.valid_kv_range();
            if d_start < d_end && (d_end - d_start) <= d.swa_cap {
                flags |= FLAG_HAS_DRAFT;
                draft_sha = draft_model_sha256(d);
                df_n_layers = d.n_layer as u32;
                df_kv_dim = (d.nkv * d.hd) as u32;
                df_swa_cap = d.swa_cap as u32;
                df_rows = (d_end - d_start) as u32;
                df_min_valid_pos = d_start as u64;
                df_start_pos = d_start as u64;
            }
        }
    }

    let mut hdr = MnkvHeader {
        version: MNKV_VERSION,
        flags,
        kv_abi: MNKV_KV_ABI,
        model_sha256: model_sha,
        draft_sha256: draft_sha,
        tokens_sha256: tok_sha,
        n_tokens: n_tokens as u64,
        swa_valid_from: swa_valid_from as u64,
        layer_pattern_mask: eng.layer_pattern_mask(),
        n_vocab: eng.n_vocab as u32,
        n_layers: n_layers as u32,
        n_swa_layers: n_swa_layers as u32,
        n_global_layers: n_global_layers as u32,
        kv_dim: KV_DIM as u32,
        swa_rows: swa_rows as u32,
        df_n_layers,
        df_kv_dim,
        df_swa_cap,
        df_rows,
        df_min_valid_pos,
        df_start_pos,
        total_bytes: 0,
    };
    hdr.total_bytes = hdr.expected_total_bytes()?;

    let file = staged.file.take().ok_or("staged save file already consumed")?;
    let write_res: Result<u64, String> = (|| {
        let mut hw = HashWriter::new(BufWriter::with_capacity(4 * 1024 * 1024, file));
        hw.write_all_hashed(&hdr.encode())?;

        // 1. Tokens [u32; n_tokens]
        let mut tok_buf = Vec::with_capacity(4096 * 4);
        for chunk in committed_tokens.chunks(4096) {
            tok_buf.clear();
            for &t in chunk {
                tok_buf.extend_from_slice(&t.to_le_bytes());
            }
            hw.write_all_hashed(&tok_buf)?;
        }

        let kv_base_ptr = eng.kv_buf_ref().contents().as_ptr() as *const u8;
        let row_bytes = KV_DIM * 2;

        // 2. Target SWA layers (chronological `[swa_valid_from .. n_tokens)` K then V)
        for &(is_swa, kv_off_halves, kv_cap, kv_stride) in &layer_info {
            if !is_swa {
                continue;
            }
            let cap = kv_cap as usize;
            let k_base = (kv_off_halves as usize) * 2;
            let v_base = k_base + (kv_stride as usize) * row_bytes;
            for slab_base in [k_base, v_base] {
                let mut p = swa_valid_from;
                while p < n_tokens {
                    let r = p % cap;
                    let run = (n_tokens - p).min(cap - r);
                    let src = unsafe {
                        std::slice::from_raw_parts(kv_base_ptr.add(slab_base + r * row_bytes), run * row_bytes)
                    };
                    hw.write_all_hashed(src)?;
                    p += run;
                }
            }
        }

        // 3. Target Global NoPE layers (linear `[0 .. n_tokens)` K then V)
        for &(is_swa, kv_off_halves, _kv_cap, kv_stride) in &layer_info {
            if is_swa {
                continue;
            }
            let k_base = (kv_off_halves as usize) * 2;
            let v_base = k_base + (kv_stride as usize) * row_bytes;
            let bytes = n_tokens * row_bytes;
            for slab_base in [k_base, v_base] {
                let src = unsafe { std::slice::from_raw_parts(kv_base_ptr.add(slab_base), bytes) };
                hw.write_all_hashed(src)?;
            }
        }

        // 4. Optional final logits [f32; n_vocab]
        if let Some(ls) = last_logits {
            let mut lbuf = Vec::with_capacity(4096 * 4);
            for chunk in ls.chunks(4096) {
                lbuf.clear();
                for &v in chunk {
                    lbuf.extend_from_slice(&v.to_le_bytes());
                }
                hw.write_all_hashed(&lbuf)?;
            }
        }

        // 5. Optional DFlash-2 chronological valid SWA KV
        if (flags & FLAG_HAS_DRAFT) != 0 {
            let d = df.as_ref().unwrap();
            let d_ptr = d.kv_buf_ref().contents().as_ptr() as *const u8;
            let d_row_bytes = (df_kv_dim as usize) * 2;
            let d_cap = d.swa_cap;
            let d_start = df_start_pos as usize;
            let d_end = d_start + (df_rows as usize);
            for kv_off_halves in d.layer_kv_offs() {
                let k_base = (kv_off_halves as usize) * 2;
                let v_base = k_base + d_cap * d_row_bytes;
                for slab_base in [k_base, v_base] {
                    let mut p = d_start;
                    while p < d_end {
                        let r = p % d_cap;
                        let run = (d_end - p).min(d_cap - r);
                        let src = unsafe {
                            std::slice::from_raw_parts(d_ptr.add(slab_base + r * d_row_bytes), run * d_row_bytes)
                        };
                        hw.write_all_hashed(src)?;
                        p += run;
                    }
                }
            }
        }

        let (bw, _digest, written_bytes) = hw.finish_with_trailer()?;
        let file = bw.into_inner().map_err(|e| format!("flush inner file failed: {e}"))?;
        file.sync_all().map_err(|e| format!("sync snapshot failed: {e}"))?;
        if written_bytes != hdr.total_bytes {
            return Err(format!("internal byte count mismatch: wrote {written_bytes} != {}", hdr.total_bytes));
        }
        Ok(written_bytes)
    })();

    let written_bytes = write_res?;

    if let Err(e) = std::fs::rename(&staged.tmp_path, &staged.dst_path) {
        return Err(format!("atomic rename snapshot failed: {e}"));
    }
    sync_parent_dir(kv_dir)?;

    let save_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(SaveKvResult {
        kv_id: hex_digest(&tok_sha),
        tokens: n_tokens,
        swa_rows,
        bytes: written_bytes,
        has_logits: (flags & FLAG_HAS_LOGITS) != 0,
        has_draft_kv: (flags & FLAG_HAS_DRAFT) != 0,
        save_ms,
    })
}

/// Inspect `.mnkv` header and compatibility without allocating GPU KV buffers.
pub fn inspect_kv_snapshot(
    kv_dir: &Path,
    name: &str,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
) -> Result<KvInfoResult, String> {
    let path = resolve_snapshot_path(kv_dir, name)?;
    let mut file = open_readonly_nofollow(&path)?;
    let file_len = file.metadata().map_err(|e| format!("stat failed: {e}"))?.len();
    let mut hdr_bytes = [0u8; MNKV_HEADER_BYTES];
    file.read_exact(&mut hdr_bytes).map_err(|e| format!("read header failed: {e}"))?;
    let hdr = MnkvHeader::decode(&hdr_bytes)?;
    let exp_bytes = hdr.expected_total_bytes()?;
    if hdr.total_bytes != exp_bytes || file_len != exp_bytes {
        return Err(format!(
            "snapshot size mismatch (file={file_len}, hdr={}, expected={exp_bytes})",
            hdr.total_bytes
        ));
    }

    let model_sha = engine_model_sha256(eng);
    let layer_info = eng.layer_kv_info();
    let n_swa = layer_info.iter().filter(|x| x.0).count() as u32;
    let n_global = (layer_info.len() as u32).saturating_sub(n_swa);
    let compatible_model = hdr.model_sha256 == model_sha
        && hdr.kv_abi == MNKV_KV_ABI
        && hdr.n_vocab == eng.n_vocab as u32
        && hdr.n_layers == layer_info.len() as u32
        && hdr.n_swa_layers == n_swa
        && hdr.n_global_layers == n_global
        && hdr.kv_dim == KV_DIM as u32
        && hdr.layer_pattern_mask == eng.layer_pattern_mask()
        && hdr.n_tokens >= 1
        && hdr.n_tokens <= eng.max_ctx as u64;

    let has_draft_kv = (hdr.flags & FLAG_HAS_DRAFT) != 0;
    let compatible_draft = if has_draft_kv {
        if let Some(d) = df.as_mut() {
            let d_sha = draft_model_sha256(d);
            hdr.draft_sha256 == d_sha
                && hdr.df_n_layers == d.n_layer as u32
                && hdr.df_kv_dim == (d.nkv * d.hd) as u32
                && hdr.df_swa_cap == d.swa_cap as u32
        } else {
            false
        }
    } else {
        false
    };

    Ok(KvInfoResult {
        kv_id: hex_digest(&hdr.tokens_sha256),
        tokens: hdr.n_tokens as usize,
        swa_rows: hdr.swa_rows as usize,
        bytes: file_len,
        compatible_model,
        has_logits: (hdr.flags & FLAG_HAS_LOGITS) != 0,
        has_draft_kv,
        compatible_draft,
    })
}

pub struct PreparedKvSnapshot {
    new_kv_buf: Buf,
    new_cap: usize,
    new_bytes: usize,
    new_meta: Vec<(u64, u32, u32)>,
    swa_ckpt_buf: Option<Buf>,
    df_ckpt_buf: Option<Buf>,
    swa_valid_from: usize,
    swa_rows: usize,
    tokens: Vec<u32>,
    tokens_for_pin: Vec<u32>,
    kv_id: String,
    bytes: u64,
    last_logits: Option<Vec<f32>>,
    has_draft_kv: bool,
    staged_draft: Option<(Vec<u8>, usize)>,
    t0: Instant,
}

/// Phase 1 (fallible, non-mutating): validate, preflight ALL candidate GPU/CPU storage (including
/// optional required target SWA checkpoint buffer!), stream & verify SHA-256 trailer completely
/// BEFORE touching any live engine, draft, or checkpoint state.
pub fn prepare_kv_snapshot(
    kv_dir: &Path,
    name: &str,
    prepare_target_ckpt: bool,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
) -> Result<PreparedKvSnapshot, String> {
    let t0 = Instant::now();
    let path = resolve_snapshot_path(kv_dir, name)?;
    let file = open_readonly_nofollow(&path)?;
    let file_len = file.metadata().map_err(|e| format!("stat snapshot failed: {e}"))?.len();

    let mut hr = HashReader::new(BufReader::with_capacity(4 * 1024 * 1024, file));
    let mut hdr_bytes = [0u8; MNKV_HEADER_BYTES];
    hr.read_exact_hashed(&mut hdr_bytes)?;
    let hdr = MnkvHeader::decode(&hdr_bytes)?;

    let exp_bytes = hdr.expected_total_bytes()?;
    if hdr.total_bytes != exp_bytes || file_len != exp_bytes {
        return Err(format!(
            "snapshot size mismatch (file={file_len}, hdr={}, expected={exp_bytes})",
            hdr.total_bytes
        ));
    }

    let layer_info = eng.layer_kv_info();
    let n_swa = layer_info.iter().filter(|x| x.0).count() as u32;
    let n_global = (layer_info.len() as u32).saturating_sub(n_swa);
    let model_sha = engine_model_sha256(eng);
    if hdr.model_sha256 != model_sha {
        return Err("snapshot model SHA-256 mismatch (different weights or quantization)".to_string());
    }
    if hdr.n_vocab != eng.n_vocab as u32
        || hdr.n_layers != layer_info.len() as u32
        || hdr.n_swa_layers != n_swa
        || hdr.n_global_layers != n_global
        || hdr.kv_dim != KV_DIM as u32
        || hdr.layer_pattern_mask != eng.layer_pattern_mask()
    {
        return Err("snapshot architecture/geometry mismatch".to_string());
    }
    if hdr.n_tokens == 0 || hdr.n_tokens > eng.max_ctx as u64 {
        return Err(format!("snapshot n_tokens={} out of 1..={}", hdr.n_tokens, eng.max_ctx));
    }
    let n_tokens = hdr.n_tokens as usize;
    let swa_valid_from = hdr.swa_valid_from as usize;
    let swa_rows = hdr.swa_rows as usize;
    if swa_valid_from > n_tokens || n_tokens - swa_valid_from != swa_rows || swa_rows > SWA_CAP {
        return Err(format!(
            "invalid snapshot SWA range (n_tokens={n_tokens}, swa_valid_from={swa_valid_from}, swa_rows={swa_rows})"
        ));
    }
    let min_req_swa = n_tokens.saturating_sub(SWA - 1);
    if swa_valid_from > min_req_swa {
        return Err(format!(
            "snapshot SWA window too short (swa_valid_from={swa_valid_from} > required {min_req_swa})"
        ));
    }

    let has_draft_kv = (hdr.flags & FLAG_HAS_DRAFT) != 0;
    if has_draft_kv {
        let d_start = hdr.df_start_pos as usize;
        let d_rows = hdr.df_rows as usize;
        if hdr.df_n_layers == 0
            || hdr.df_kv_dim == 0
            || hdr.df_swa_cap == 0
            || d_rows == 0
            || d_rows > hdr.df_swa_cap as usize
            || d_start.checked_add(d_rows) != Some(n_tokens)
            || hdr.df_min_valid_pos < hdr.df_start_pos
            || hdr.df_min_valid_pos > hdr.n_tokens
        {
            return Err("invalid snapshot draft KV metadata".to_string());
        }
    } else if hdr.df_n_layers != 0
        || hdr.df_kv_dim != 0
        || hdr.df_swa_cap != 0
        || hdr.df_rows != 0
        || hdr.df_min_valid_pos != 0
        || hdr.df_start_pos != 0
        || hdr.draft_sha256 != [0u8; 32]
    {
        return Err("non-zero draft metadata when FLAG_HAS_DRAFT is unset".to_string());
    }

    let draft_matches = if has_draft_kv {
        if let Some(d) = df.as_mut() {
            let d_sha = draft_model_sha256(d);
            hdr.draft_sha256 == d_sha
                && hdr.df_n_layers == d.n_layer as u32
                && hdr.df_kv_dim == (d.nkv * d.hd) as u32
                && hdr.df_swa_cap == d.swa_cap as u32
        } else {
            false
        }
    } else {
        false
    };

    // Preflight candidate Metal KV buffer AND required target SWA checkpoint buffer BEFORE mutating live state!
    let new_cap = MuseEngine::next_global_kv_cap(n_tokens, eng.max_ctx);
    let (new_meta, new_bytes) = eng.kv_layout_for(new_cap);
    if eng.fail_kv_grow {
        return Err("kv buffer allocation failed (injected OOM)".to_string());
    }
    let Some(new_kv_buf) = eng.gpu.try_buffer_replacing(new_bytes, eng.kv_bytes) else {
        return Err(format!(
            "kv buffer allocation failed for {} tokens ({:.2} GiB)",
            n_tokens,
            new_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        ));
    };

    let swa_ckpt_buf = if prepare_target_ckpt {
        if eng.fail_ckpt_alloc {
            return Err("target checkpoint buffer allocation failed (injected OOM)".to_string());
        }
        let ckpt_bytes = eng.swa_ckpt_bytes();
        let Some(buf) = eng.gpu.try_buffer(ckpt_bytes) else {
            return Err(format!(
                "target checkpoint buffer allocation failed ({:.2} MiB)",
                ckpt_bytes as f64 / (1024.0 * 1024.0)
            ));
        };
        Some(buf)
    } else {
        None
    };

    // Deterministically zero all SWA slabs (+64 mirror) and Global NoPE tail padding
    let row_bytes = KV_DIM * 2;
    let dst_base_ptr = new_kv_buf.contents().as_ptr() as *mut u8;
    unsafe {
        for (il, &(is_swa, _, _, _)) in layer_info.iter().enumerate() {
            let (off_h, _cap, stride) = new_meta[il];
            let base = (off_h as usize) * 2;
            let slab_bytes = (stride as usize) * row_bytes;
            if is_swa {
                std::ptr::write_bytes(dst_base_ptr.add(base), 0, 2 * slab_bytes);
            } else {
                let valid_bytes = n_tokens * row_bytes;
                let pad_bytes = slab_bytes - valid_bytes;
                std::ptr::write_bytes(dst_base_ptr.add(base + valid_bytes), 0, pad_bytes);
                std::ptr::write_bytes(dst_base_ptr.add(base + slab_bytes + valid_bytes), 0, pad_bytes);
            }
        }
    }

    // 1. Read & validate tokens (fallible allocation)
    let mut tokens: Vec<u32> = Vec::new();
    tokens
        .try_reserve_exact(n_tokens)
        .map_err(|_| format!("token array allocation failed for {n_tokens} tokens"))?;
    let mut tok_chunk = vec![0u8; 4096 * 4];
    let mut rem_toks = n_tokens;
    while rem_toks > 0 {
        let take = rem_toks.min(4096);
        hr.read_exact_hashed(&mut tok_chunk[..take * 4])?;
        for j in 0..take {
            let tid = u32::from_le_bytes(tok_chunk[j * 4..j * 4 + 4].try_into().unwrap());
            if (tid as usize) >= eng.n_vocab {
                return Err(format!("snapshot token id {tid} >= n_vocab {}", eng.n_vocab));
            }
            tokens.push(tid);
        }
        rem_toks -= take;
    }
    if tokens_sha256(&tokens) != hdr.tokens_sha256 {
        return Err("snapshot tokens digest mismatch".to_string());
    }

    // 2. Read & scatter 39 SWA layers into ring slots (p % SWA_CAP) + mirror (<64 -> SWA_CAP + r)
    for (il, &(is_swa, _, _, _)) in layer_info.iter().enumerate() {
        if !is_swa {
            continue;
        }
        let (off_h, kv_cap, kv_stride) = new_meta[il];
        let cap = kv_cap as usize;
        let k_base = (off_h as usize) * 2;
        let v_base = k_base + (kv_stride as usize) * row_bytes;
        for slab_base in [k_base, v_base] {
            let mut p = swa_valid_from;
            while p < n_tokens {
                let r = p % cap;
                let run = (n_tokens - p).min(cap - r);
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(dst_base_ptr.add(slab_base + r * row_bytes), run * row_bytes)
                };
                hr.read_exact_hashed(dst)?;
                if r < 64 {
                    let m_run = run.min(64 - r);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            dst_base_ptr.add(slab_base + r * row_bytes),
                            dst_base_ptr.add(slab_base + (cap + r) * row_bytes),
                            m_run * row_bytes,
                        );
                    }
                }
                p += run;
            }
        }
    }

    // 3. Stream 13 Global NoPE layers directly into candidate Metal buffer (zero extra CPU copy!)
    for (il, &(is_swa, _, _, _)) in layer_info.iter().enumerate() {
        if is_swa {
            continue;
        }
        let (off_h, _kv_cap, kv_stride) = new_meta[il];
        let k_base = (off_h as usize) * 2;
        let v_base = k_base + (kv_stride as usize) * row_bytes;
        let bytes = n_tokens * row_bytes;
        for slab_base in [k_base, v_base] {
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_base_ptr.add(slab_base), bytes) };
            hr.read_exact_hashed(dst)?;
        }
    }

    // 4. Optional final logits [f32; n_vocab]
    let last_logits = if (hdr.flags & FLAG_HAS_LOGITS) != 0 {
        let mut ls: Vec<f32> = Vec::new();
        ls.try_reserve_exact(eng.n_vocab)
            .map_err(|_| "logits staging allocation failed".to_string())?;
        let mut lchunk = vec![0u8; 4096 * 4];
        let mut rem = eng.n_vocab;
        while rem > 0 {
            let take = rem.min(4096);
            hr.read_exact_hashed(&mut lchunk[..take * 4])?;
            for j in 0..take {
                ls.push(f32::from_le_bytes(lchunk[j * 4..j * 4 + 4].try_into().unwrap()));
            }
            rem -= take;
        }
        Some(ls)
    } else {
        None
    };

    // 5. Optional DFlash-2 SWA KV (always hashed; fallibly staged only if matching draft loaded)
    let mut staged_draft: Option<(Vec<u8>, usize)> = None;
    if has_draft_kv {
        if draft_matches {
            let d = df.as_ref().unwrap();
            let d_len = d.kv_buf_ref().length();
            let mut buf: Vec<u8> = Vec::new();
            buf.try_reserve_exact(d_len)
                .map_err(|_| "draft KV staging allocation failed".to_string())?;
            buf.resize(d_len, 0u8);
            let d_row_bytes = (hdr.df_kv_dim as usize) * 2;
            let d_cap = d.swa_cap;
            let d_start = hdr.df_start_pos as usize;
            let d_end = d_start + (hdr.df_rows as usize);
            for kv_off_halves in d.layer_kv_offs() {
                let k_base = (kv_off_halves as usize) * 2;
                let v_base = k_base + d_cap * d_row_bytes;
                for slab_base in [k_base, v_base] {
                    let mut p = d_start;
                    while p < d_end {
                        let r = p % d_cap;
                        let run = (d_end - p).min(d_cap - r);
                        let off = slab_base + r * d_row_bytes;
                        hr.read_exact_hashed(&mut buf[off..off + run * d_row_bytes])?;
                        p += run;
                    }
                }
            }
            staged_draft = Some((buf, hdr.df_min_valid_pos as usize));
        } else {
            let df_bytes = (hdr.df_n_layers as u64) * 2 * (hdr.df_rows as u64) * (hdr.df_kv_dim as u64) * 2;
            hr.skip_hashed(df_bytes)?;
        }
    }

    // 6. Verify streaming SHA-256 trailer & EOF BEFORE populating checkpoint or committing anything!
    let _digest = hr.verify_trailer_and_eof()?;

    // 7. Populate prepared target SWA checkpoint & optional draft checkpoint CPU->CPU (zero Metal CB in commit!)
    if let Some(ref ckpt_buf) = swa_ckpt_buf {
        let ckpt_ptr = ckpt_buf.contents().as_ptr() as *mut u8;
        let mut dst_off = 0usize;
        for (il, &(is_swa, _, _, _)) in layer_info.iter().enumerate() {
            if !is_swa {
                continue;
            }
            let (off_h, _cap, stride) = new_meta[il];
            let src_off = (off_h as usize) * 2;
            let sz = 2 * (stride as usize) * row_bytes;
            unsafe {
                std::ptr::copy_nonoverlapping(dst_base_ptr.add(src_off), ckpt_ptr.add(dst_off), sz);
            }
            dst_off += sz;
        }
    }

    let mut df_ckpt_buf: Option<Buf> = None;
    if prepare_target_ckpt {
        if let (Some(d), Some((ref staged, _))) = (df.as_ref(), staged_draft.as_ref()) {
            // Optional warm draft checkpoint: best-effort allocation + CPU->CPU copy (if OOM, draft stays cold).
            if let Some(buf) = eng.gpu.try_buffer(staged.len()) {
                unsafe {
                    std::ptr::copy_nonoverlapping(staged.as_ptr(), buf.contents().as_ptr() as *mut u8, staged.len());
                }
                df_ckpt_buf = Some(buf);
            }
            let _ = d;
        }
    }

    let mut tokens_for_pin: Vec<u32> = Vec::new();
    if prepare_target_ckpt {
        tokens_for_pin
            .try_reserve_exact(tokens.len())
            .map_err(|_| "pin token array allocation failed".to_string())?;
        tokens_for_pin.extend_from_slice(&tokens);
    }

    Ok(PreparedKvSnapshot {
        new_kv_buf,
        new_cap,
        new_bytes,
        new_meta,
        swa_ckpt_buf,
        df_ckpt_buf,
        swa_valid_from,
        swa_rows,
        tokens,
        tokens_for_pin,
        kv_id: hex_digest(&hdr.tokens_sha256),
        bytes: file_len,
        last_logits,
        has_draft_kv,
        staged_draft,
        t0,
    })
}

/// Phase 2 (infallible, zero Metal CBs, zero fallible allocations): publish a fully verified
/// `PreparedKvSnapshot` into `eng`, `df`, and optional target/draft checkpoints.
pub fn commit_kv_snapshot(
    prep: PreparedKvSnapshot,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
    target_ckpt: Option<&mut MusePromptCheckpoint>,
    draft_ckpt: Option<&mut DraftCheckpoint>,
) -> (LoadKvResult, Vec<u32>) {
    let n_tokens = prep.tokens.len();
    eng.commit_loaded_kv(
        prep.new_kv_buf,
        prep.new_cap,
        prep.new_bytes,
        prep.new_meta,
        n_tokens,
        prep.swa_valid_from,
        prep.last_logits.as_deref(),
    );

    if let Some(ckpt) = target_ckpt {
        if let Some(buf) = prep.swa_ckpt_buf {
            ckpt.install_prepared(buf, n_tokens, prep.swa_valid_from);
        }
    }

    let mut draft_restored = false;
    if let Some(d) = df.as_mut() {
        if let Some((ref staged, min_valid)) = prep.staged_draft {
            d.commit_loaded_kv(staged, n_tokens, min_valid);
            draft_restored = true;
            if let Some(dc) = draft_ckpt {
                if let Some(buf) = prep.df_ckpt_buf {
                    dc.install_prepared(buf, n_tokens, min_valid);
                } else {
                    dc.clear();
                }
            }
        } else {
            d.reset();
            d.skip_prefill(n_tokens);
            if let Some(dc) = draft_ckpt {
                dc.clear();
            }
        }
    } else if let Some(dc) = draft_ckpt {
        dc.clear();
    }

    let load_ms = prep.t0.elapsed().as_secs_f64() * 1000.0;
    let res = LoadKvResult {
        tokens: prep.tokens,
        kv_id: prep.kv_id,
        swa_rows: prep.swa_rows,
        bytes: prep.bytes,
        last_logits: prep.last_logits,
        has_draft_kv: prep.has_draft_kv,
        draft_restored,
        load_ms,
    };
    (res, prep.tokens_for_pin)
}

/// Convenience transactional load (for direct callers/tests that don't need a separate target checkpoint).
pub fn load_kv_snapshot(
    kv_dir: &Path,
    name: &str,
    eng: &mut MuseEngine,
    df: &mut Option<DFlash2>,
) -> Result<LoadKvResult, String> {
    let prep = prepare_kv_snapshot(kv_dir, name, false, eng, df)?;
    Ok(commit_kv_snapshot(prep, eng, df, None, None).0)
}
