# muse-metal · Pure Rust + Metal 4 Engine for Muse-Glimmer-1.5-30B (`v4`)

> **Apple Silicon Metal 4 Local Engine Family:**
> **[`djkz/muse-metal`](https://github.com/djkz/muse-metal)** *(Muse-Glimmer-1.5 30B Dense — this repo)* ·
> **[`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal)** *(Qwen4-35B-A3B Hybrid GDN+QSA — `86–90 t/s` flat to `210K`)* ·
> **[`djkz/erisinky`](https://github.com/djkz/erisinky)** *(Inkling-2-Mini 26.4B/3.4B VarLoop — `95→53 t/s`, `<95K` reasoning)* ·
> **[`djkz/inkarus`](https://github.com/djkz/inkarus)** *(Shared Harness, Ontology Oracle & Black-Box Sheriff/QA)*

Hand-fused **Rust + Metal 4 (`mpp::tensor_ops::matmul2d`)** inference engine for **Muse-Glimmer-1.5-30B** (30B dense, 52 layers: 39 SWA-2048 RoPE + 13 Global NoPE, `Q8_HYBRID` `20.94 GiB` + `2.76 GiB` DFlash-2 speculative drafter) on Apple M5 Max (`48–64 GB`) at full native **`1M` lazy KV** (`1,048,576`, zero `--ctx` caps).

---

## 1. Cross-Engine Visual Scorecard & Performance (Apple M5 Max)

> **Legend:** `🟩` Official Docker Binary Pass (`BIN=1`) · `🟨` Near-miss (`>=80%` `min(F2P%, P2P%)`; `w` = working-tree solved, missed commit) · `🟥` `<80%` or abort · `·` pending.
> **DeepSWE (9 = Cohort 1 | Cohort 2 | Cohort 3):** `ofetch, fastapi, obsidian | textual, prom, dynamo | bandit, happydom, httpx` · **LiveBench-2 (4):** `coldchain, residue, spatial, table` · **TermBench (3):** `cython, fibsqrt, sched` · **ARC-3 (2):** `vc33, ls20`

| Model / Engine | DeepSWE Cohorts 1 \| 2 \| 3 (9) | LiveBench-2 (4) | TermBench (3) | ARC-3 (2) | Speed (Live Avg) | RAM |
|---|---|---|---|---|---:|---:|
| **Inkling 3L (bare ref)** | `[🟨100%w][ · ][ · ]\|[ · ][ · ][ · ]\|[🟨99%w][🟨93%w][ · ]` | `[ · ][ · ][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | 48→26 t/s | 19 GiB |
| **[`erisinky` 4L](https://github.com/djkz/erisinky) (bare)** | `[🟩100%][🟥0%][🟥0%]\|[ · ][ · ][ · ]\|[🟨100%w][🟨100%w][ · ]` | `[🟥0%][🟥63%][ · ][ · ]` | `[ · ][ · ][ · ]` | `[🟥14%][🟥0%]` | 95→53 t/s | 25 GiB |
| **  + [Sheriff / Black-Box QA](https://github.com/djkz/inkarus)** | `[ · ][ · ][ · ]\|[ · ][ · ][ · ]\|[ · ][ · ][ · ]` | `[🟩86%][🟨83%][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | 95→53 t/s | 25 GiB |
| **[`muse-metal` v4](https://github.com/djkz/muse-metal) (`Q8_HYBRID`, Tree-16, this repo)** | `[🟩100%][🟨95%][🟩100%]\|[🟩100%][🟩100%][🟨92%]\|[🟩100%][🟩100%][🟩100%]` | `[ · ][ · ][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | 70→78 t/s (1.92× wall) | 25 GiB |
| **[`qwen4-metal` v4](https://github.com/djkz/qwen4-metal) (`K=3`, 1M)** | `[🟩100%][🟥0%][🟥48%]\|[🟥0%][🟨94%][🟩100%]\|[ · ][ · ][ · ]` | `[ · ][ · ][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | 86→90 t/s (flat 210K) | 27 GiB |
| **Frontier (`claude -p`)** | `[ · ][ · ][ · ]\|[ · ][ · ][ · ]\|[ · ][ · ][ · ]` | `[ · ][ · ][ · ][ · ]` | `[ · ][ · ][ · ]` | `[ · ][ · ]` | cloud API | — |

### Same-Machine M5 Max Speed Ladder vs. `llama.cpp 1.2.0` (Cohort 1: `ofetch`, `fastapi`, `obsidian`)

| Engine Version | Cohort 1 Pass@1 | Cohort 1 Tests | Wall Clock | Avg Decode | vs. `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| **`llama.cpp 1.2.0` (`Q8_HYBRID` + DFlash-2)** | `2/3` | `4,402/4,403` | `101m 45s` | `35.7 t/s` | `1.00×` |
| **`muse-metal` v1** *(Pure Rust + Metal 4 port)* | **`3/3`** | `4,403/4,403` | `64m 59s` | `44.9 t/s` | `1.57×` wall · `1.26×` dec |
| **`muse-metal` v2** *(Native `FP16×FP16` NA matmul)* | **`3/3`** | `4,403/4,403` | `61m 11s` | `48.2 t/s` | `1.66×` wall · `1.35×` dec |
| **`muse-metal` v2b** *(`to=self` `--think-alpha 0.05`)* | **`3/3`** | `4,403/4,403` | `57m 04s` | `61.1 t/s` | `1.78×` wall · `1.71×` dec |
| **`muse-metal` v4** *(`Tree N=16` + `8.16 KiB` Union GQA-FA + `0.0h` V-Skip + DFlash-2 v2)* | `2/3` *(7/9 across C1–C3!)* | `4,401/4,403` (`99.95%`) | **`53m 00s`** | **`69.3 t/s`** *(72.3 t/s C1–C3)* | **`1.92×` wall · `1.94×` dec** |

> **Holdout generalization (`muse-metal` v4 bare, zero orchestration):** **`7/9` (`77.8%`) Official Docker Binary Pass@1** across Cohorts 1–3 (**`7,709/7,714` = `99.94%` tests, `0` P2P regressions**), including a **`3/3` clean sweep on unseen Cohort 3** (`bandit` `77.6 t/s`, `happy-dom` `75.0 t/s`, `httpx` `68.6 t/s`).

---

## 2. Engine Changes vs. `llama.cpp`

| # | Lever | Measured Effect |
|---:|---|---|
| **1** | **`Q8_HYBRID` mixed 8-bit weights** (`20.94 GiB`) | Keeps all 13 Global NoPE layers + all 52 attn/gate/norms/`lm_head` at `Q8_0`, local SWA FFN at `Q5_0`/`Q4_K` (`-31 GiB` vs BF16, `100%` Cohort 1 parity) |
| **2** | **Native Metal 4 `FP16×FP16 → FP32` `matmul2d`** (`sa = 8 KiB`, direct `device half *` L1/L2) | Zero `sb` shmem occupancy cliff (`NRB=64` prefill / `NRB=16` verify); `M=16` verify = `68.8 ms` vs `60.6 ms` `M=1` DRAM floor (`+6.85 ms` for 16 tokens!) |
| **3** | **Dynamic `Tree N=16` Speculative Verification inside `M=16`** (`draft_tree` + `k_compact_tree_kv`) | Packs a 16-node speculative tree into the exact `M=16` verify budget (`0%` extra verify cost) via `tree_depth[16]` & `tree_mask[16]`; slashes `to=self` lenient fallback from `~70% → 4.3%` (`95.7%` pure exact draws) |
| **4** | **`8.16 KiB` Shmem Union GQA-FA + Exact IEEE-754 `0.0h` `V`-Skip** (`k_sdpa_gqa_splitk`) | Pre-scaled `half Q` in `A_QH`, aliased `ss`/`sp`, reverse-block sweep skipping `V` loads whenever `half(exp(score - m_new)) == 0.0h`; **`131K` verify `84.94 ms` (`10.08×` vs Serial)** |
| **5** | **`-157` GPU Barriers + `Q4_K` `half4` FMA + Smart `n_splits`** | `104×` fused sandwich norms (`k_rmsnorm_res_pair`), `52×` fused SDPA `half4` output, fused LM-head `logit_scale`+`softcap` in `cT` registers, `8×` less SWA scratch |
| **6** | **DFlash-2 v2 (`FP16×FP16` NA + GQA-8 Split-K + SWA-Tail `skip_prefill`)** | `-272` net LOC; real `114.5K`-ctx coding+`<think>` A/B vs v2b: prefill `476 → 508 t/s` (`-14.9s`), decode **`35.4 → 41.7 t/s` (`+17.8%`, `-4.79 ms/round`)** |
| **7** | **Native `1M` Lazy KV + Scoped `to=self` `--think-alpha 0.05` Fallback** | Zero `--ctx` caps; `100%` strict exact verification outside `to=self` (all code/diffs/tool-JSON/answers), exact `K`-elem sampler with deterministic tie-break |

---

## 3. Quick Start (Apple Silicon + Metal 4)

```sh
# 1. Build release binary
cargo build --release

# 2. Run parity & kernel self-tests
./target/release/muse-metal \
  -m /path/to/Muse-Glimmer-1.5-30B-Q8_HYBRID.gguf \
  -md /path/to/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --selftest

# 3. Serve native RPC backend (full 1M lazy KV, Tree N=16 + DFlash-2)
./target/release/muse-metal \
  -m /path/to/Muse-Glimmer-1.5-30B-Q8_HYBRID.gguf \
  -md /path/to/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --think-alpha 0.05 --serve --port 10031
```

### Engine File Map (`src/`)

```text
src/engine.rs       52-layer Muse engine (39 SWA-2048 + 13 Global NoPE), Tree N=16 verify & KV compaction, 1M lazy KV
src/muse.metal      Metal 4 FP16xFP16 matmul2d, 8.16 KiB union GQA-FA + 0.0h V-skip, fused sandwich norms & Q4_K half4
src/dflash2.rs      5-layer DFlash-2 dynamic Tree N=16 drafter + SWA-tail skip_prefill
src/dflash2.metal   Native FP16xFP16 matmul2d + GQA-8 Split-K SDPA kernels for DFlash-2
src/server.rs       HTTP RPC server (/tokenize, /detokenize, /generate), exact-first tree draw, MuseThinkState
src/gguf.rs         Zero-copy mmap GGUF v3 parser (Q8_0, Q5_0, Q4_K, F16/F32)
src/metal.rs        Minimal Metal 4 objc2 wrapper (concurrent encoder, barriers, zero-copy buffers)
src/tokenizer.rs    Native BPE tokenizer + unicode_tables.rs
```

---

## Companion Repos & References

- **[`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal)** — Pure Rust + Metal 4 engine for **Qwen4-35B-A3B** (30 GDN + 10 QSA + CPU-mmap PLE, `86–90 t/s` flat to `210K`)
- **[`djkz/erisinky`](https://github.com/djkz/erisinky)** — Pure Rust + Metal 4 engine for **Inkling-2-Mini** (`4L` VarLoop, `95→53 t/s`, `<95K` reasoning/math)
- **[`djkz/inkarus`](https://github.com/djkz/inkarus)** — Shared Rust harness + optional Brain Plugins (`onto-oracle`, 7-Skeptic Sheriff / Black-Box QA)
- Extended write-ups: [dj.kz](https://dj.kz)
