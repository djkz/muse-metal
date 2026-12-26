# muse-metal · Muse-Glimmer-1.5-30B (Rust + Metal 4)

**1.92× faster C1 wall clock than `llama.cpp + DFlash-2` (`69.3 t/s` vs. `35.7 t/s` on C1 · `73.0 / 79.2 t/s` 13-repo avg / peak) · 10/13 (76.9%) DeepSWE bare · 25 GiB · 1M lazy KV**

| Engine | DeepSWE (13 · C1–C4) | Score | LB2 (8) | TB2.1 (3) | ARC-3 (2) | 13-Repo Clock *(C1)* | Avg / Peak Speed | RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`muse-metal` v4/v5** *(this repo)* | 🟩🟨🟩 \| 🟩🟩🟨 \| 🟩🟩🟩 \| 🟩🟩🟩🟨 | **10/13** *(7/9 C1–C3)* | `6/8` (`82.8%`) | **`2/3`** | **`2/14`** | **222m 34s** *(53m 00s)* | **73.0 / 79.2 t/s** *(1.92× C1 wall)* | 25 GiB |
| [`qwen4-metal` v5/v6](https://github.com/djkz/qwen4-metal) | 🟩🟩🟩 \| 🟩🟨🟩 \| 🟨🟩🟨 \| 🟨🟩🟨🟨 | **7/13** *(6/9 C1–C3)* | **`6/8` (`84.9%`)** | **`2/3`** | `1/14` | 293m 33s *(57m 20s)* | **92.1 / 100.8 t/s** *(flat to 314K)* | 26.5 GiB |
| [`erisinky` 4L](https://github.com/djkz/erisinky) *(bare)* | 🟩🟥🟥 \| ··· \| 🟨🟨· \| 🟥··· | 1/6 | `0/2`* | — | `1/14` | — | 66 / 117 t/s | 25 GiB |

`🟩` Pass · `🟨` >=80% near-miss · `🟥` <80%/abort · `·` unrun · *DeepSWE C1–C4: ofetch, fastapi, obsidian · textual, prom, dynamo · bandit, happydom, httpx · ipython, etree, mnamer, superjson · Cohort 5 (`muse-metal` v5 vs. `qwen4-metal` v6): 8 native LiveBench-2 tasks (`*erisinky` ran `coldchain` & `residue_limit_v3` only), 3 TerminalBench-2.1 Docker tasks (`cython`, `fibsqrt`, `sched`), 2 ARC-AGI-3 games (`vc33`, `ls20`, 14 lvls).*

> **Why use `muse-metal` instead of `llama.cpp` / Ollama (and how it fits our lineup)?**
> - **vs. `llama.cpp 1.2.0 + DFlash-2` / Ollama:** **`1.92×` faster wall clock** (`53m 00s` vs. `101m 45s` on Cohort 1) and **`1.94×` faster decode** (`69.3` vs. `35.7 t/s` on Cohort 1; `73.0 / 79.2 t/s` avg / peak across C1–C4) on identical `Muse-Glimmer-1.5-30B` weights, inside **`25 GiB` RAM** with native **`1M` lazy KV** (`v5` adds `0.28 ms` GPU-blitted Turn-Start Checkpoints eliminating `27m 12s` of mid-task cold KV flushes measured across C1–C4 on `v4`).
> - **vs. [`qwen4-metal`](https://github.com/djkz/qwen4-metal) & [`erisinky`](https://github.com/djkz/erisinky):** This is the **clear reasoning & wall-clock winner** of the trio — **`10/13` (`76.9%`) DeepSWE bare** (`8,386/8,393` = `99.92%` tests, `0` P2P regressions) vs. `qwen4-metal`'s `7/13` (`53.8%`), finishing all 13 repos **`71m` faster (`222m 34s` vs. `293m 33s`)** despite lower raw `tok/s` because 30B dense solves the same repos with **`36%` fewer tokens** (`588.0K` vs. `923.1K`). Combined union across both local models solves **`12/13` (`92.3%`)**. Reach for `muse-metal` when correctness on hard repos is #1; `qwen4-metal` for `92–101 t/s` iteration loops & flat `314K+` long-context scaling; `erisinky` for instant-KV memory & multi-day conversational recall.

> **Metal 4 Engines:** [`djkz/muse-metal`](https://github.com/djkz/muse-metal) (`10/13` DeepSWE, `73–79 t/s`) · [`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal) (`7/13` DeepSWE, `92–101 t/s`, flat to `314K`) · [`djkz/erisinky`](https://github.com/djkz/erisinky) (`90.2%` LongMemEval-S, instant `.zrk` KV) · [`djkz/inkarus`](https://github.com/djkz/inkarus) (harness)

### Same-Machine M5 Max Speed Ladder vs. `llama.cpp 1.2.0` (Cohort 1: `ofetch`, `fastapi`, `obsidian`)

| Engine Version | Cohort 1 Pass@1 | Cohort 1 Tests | Wall Clock | Avg Decode | vs. `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| **`llama.cpp 1.2.0` (`Q8_HYBRID` + DFlash-2)** | `2/3` | `4,402/4,403` | `101m 45s` | `35.7 t/s` | `1.00×` |
| **`muse-metal` v1** *(Pure Rust + Metal 4 port)* | **`3/3`** | `4,403/4,403` | `64m 59s` | `44.9 t/s` | `1.57×` wall · `1.26×` dec |
| **`muse-metal` v2** *(Native `FP16×FP16` NA matmul)* | **`3/3`** | `4,403/4,403` | `61m 11s` | `48.2 t/s` | `1.66×` wall · `1.35×` dec |
| **`muse-metal` v2b** *(`to=self` `--think-alpha 0.05`)* | **`3/3`** | `4,403/4,403` | `57m 04s` | `61.1 t/s` | `1.78×` wall · `1.71×` dec |
| **`muse-metal` v4** *(`Tree N=16` + `8.16 KiB` Union GQA-FA + `0.0h` V-Skip + DFlash-2 v2)* | `2/3` *(**10/13** C1–C4!)* | `4,401/4,403` (`99.95%`) | **`53m 00s`** | **`69.3 t/s`** *(73.0 t/s all-13)* | **`1.92×` wall · `1.94×` dec** |
| **`muse-metal` v5** *(current `main`: `0.28 ms` Turn-Start Checkpoint + `MTLResidencySet` + shared queue + `min_valid_pos`)* | *C5: `6/8` LB2, `2/3` TB2.1, `2/14` ARC-3 (`6/6` selftest)* | — | *`0` cold flushes across `248` C5 reqs up to `142.8K` ctx* | *`71–85 t/s` live (`162.6` peak LB2; `0.28 ms` ckpt @ `73.1K`)* | — |

> **Holdout generalization (zero orchestration, post-cohort audited `0` engine smells):**
> - **DeepSWE C1–C4 (`muse-metal` v4, 13 repos):** **`10/13` (`76.9%`) Official Docker Binary Pass@1** (**`8,386/8,393` = `99.92%` tests: `614/621` F2P + `7,772/7,772` P2P = `0` regressions**), including a **`3/3` sweep on C3** (`bandit` `77.6 t/s`, `happy-dom` `75.0 t/s`, `httpx` `68.6 t/s`) and **`3/4` on C4** (`ipython` `74.5 t/s`, `etree` `74.7 t/s`, `mnamer` `79.2 t/s`, `superjson` `78/80`).
> - **Cohort 5 (`muse-metal` v5, `0` cold flushes across `248` reqs up to `142.8K` ctx, `3` live Turn-Start Checkpoint restores):** **LiveBench-2 `6/8` (`82.8%` mean)** (`tablereformat` `162.6 t/s`, `spatial`, `catalog_lookup`, `log_triage`, `fix_interval_merge`, `retry` all `100%`; `residue_limit_v3` `57.0%`, `coldchain` `5.2%` [`58.8%` raw, `H=2`]); **TerminalBench-2.1 `2/3`** (`circuit-fibsqrt` `3/3` in `472.9s`, `constraints-scheduling` `3/3` in `80.9s`, `build-cython-ext` `900s` T/O); **ARC-AGI-3 bare `2/14`** (`vc33` **`2/7`** @ `85.4 t/s`, `ls20` `0/7`).

---

## 2. Engine Changes vs. `llama.cpp`

| # | Lever | Measured Effect |
|---:|---|---|
| **1** | **`Q8_HYBRID` mixed 8-bit weights** (`20.94 GiB`) | Keeps all 13 Global NoPE layers + all 52 attn/gate/norms/`lm_head` at `Q8_0`, local SWA FFN at `Q5_0`/`Q4_K` (`-31 GiB` vs BF16, `100%` Cohort 1 parity) |
| **2** | **Native Metal 4 `FP16×FP16 → FP32` `matmul2d`** (`sa = 8 KiB`, direct `device half *` L1/L2) | Zero `sb` shmem occupancy cliff (`NRB=64` prefill / `NRB=16` verify); `M=16` verify = `68.8 ms` vs `60.6 ms` `M=1` DRAM floor (`+6.85 ms` for 16 tokens!) |
| **3** | **Dynamic `Tree N=16` Speculative Verification inside `M=16`** (`draft_tree` + `k_compact_tree_kv`) | Packs a 16-node speculative tree into the exact `M=16` verify budget (`0%` extra verify cost) via `tree_depth[16]` & `tree_mask[16]`; slashes `to=self` lenient fallback from `~70% → 9.2%` inside `<think>` (`3.7%` of all C1–C4 tokens = `96.3%` pure exact draws) |
| **4** | **`8.16 KiB` Shmem Union GQA-FA + Exact IEEE-754 `0.0h` `V`-Skip** (`k_sdpa_gqa_splitk`) | Pre-scaled `half Q` in `A_QH`, aliased `ss`/`sp`, reverse-block sweep skipping `V` loads whenever `half(exp(score - m_new)) == 0.0h`; **`131K` verify `84.94 ms` (`10.08×` vs Serial)** |
| **5** | **`-157` GPU Barriers + `Q4_K` `half4` FMA + Smart `n_splits`** | `104×` fused sandwich norms (`k_rmsnorm_res_pair`), `52×` fused SDPA `half4` output, fused LM-head `logit_scale`+`softcap` in `cT` registers, `8×` less SWA scratch |
| **6** | **DFlash-2 v2 (`FP16×FP16` NA + GQA-8 Split-K + SWA-Tail `skip_prefill`)** | `-272` net LOC; real `114.5K`-ctx coding+`<think>` A/B vs v2b: prefill `476 → 508 t/s` (`-14.9s`), decode **`35.4 → 41.7 t/s` (`+17.8%`, `-4.79 ms/round`)** |
| **7** | **Native `1M` Lazy KV + Scoped `to=self` `--think-alpha 0.05` Fallback** | Zero `--ctx` caps; `100%` strict exact verification outside `to=self` (all code/diffs/tool-JSON/answers), exact `K`-elem sampler with deterministic tie-break |
| **8** | **`0.28 ms` GPU-Blitted Turn-Start Checkpoint + `MTLResidencySet` + Shared Queue (`v5`)** | Snapshots all 39 SWA-2048 slabs (`99.94 MiB`) + DFlash-2 KV (`50 MiB`) in `0.28 ms` (`13` linear Global NoPE layers need no copy), fixing `10` mid-task cold flushes (`27m 12s` wasted in `v4` C1–C4); verified bit-exact (`68.3 ms` vs `1,016.9 ms` cold ref) + `5 ms` residency keep-alive |
| **9** | **Hydragen Shared-Prefix Elastic Swarm Mode (`B = 1 ↔ 64`, `v6`)** | Zero-copy shared-prefix branching (`[0..P)` read-only in `KV`, per-worker private tails in `SWARM_KV` with SWA-2048 cap + on-demand geometric NoPE growth); reuses `k_sdpa_gqa_splitk` (`tree_mode=2`) + `k_sdpa_swarm_reduce` LSE merge + elastic `slot_ids[64]` compaction for **`549.4 t/s` @ `B=64`** (`24.17×` vs `B=1`) and **`459.1 t/s` @ `B=64 / 64K`** (`4.88×` vs serial; `5.45×` @ `B=16 / 64K`, `max_diff=0.012`) |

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

# 3. Serve native RPC backend (full 1M lazy KV, Tree N=16 + DFlash-2 + /swarm_generate)
./target/release/muse-metal \
  -m /path/to/Muse-Glimmer-1.5-30B-Q8_HYBRID.gguf \
  -md /path/to/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --think-alpha 0.05 --serve --port 10031

# 4. Run 64-worker shared-prefix scaling + 64K Hydragen benchmark
./target/release/muse-metal \
  -m /path/to/Muse-Glimmer-1.5-30B-Q8_HYBRID.gguf \
  --swarm-demo
```

### Shared-Prefix Elastic Swarm Mode (`B = 1 ↔ 64`, `POST /swarm_generate`)

Because Muse-30B is dense (`20.94 GiB` streamed per step), decoding `B = 16..64` workers sharing one joint KV prefix `[0..P)` amortizes weight bandwidth across all workers at `0` prefix KV copy cost — and **Hydragen TensorOps** (`k_sdpa_gqa_splitk` + `k_sdpa_swarm_reduce` LSE merge) keeps long-prefix throughput flat at `64K` context while elastic `slot_ids[64]` compaction drops finished workers live (`B = 64 → k → 1`):

| Regime | Batch (`B`) | Serial `k_sdpa_swarm` | Hydragen TensorOps | Speedup / Scaling | Max Logit Diff |
|---|---:|---:|---:|---:|---:|
| **Short prefix (`76` tok)** | `B = 1` | `43.99 ms/step` (`22.7 t/s`) | — | `1.00×` | — |
| **Short prefix (`76` tok)** | `B = 16` | `74.26 ms/step` (`215.5 t/s`) | — | `9.48×` vs `B=1` | — |
| **Short prefix (`76` tok)** | `B = 32` | `103.46 ms/step` (`309.3 t/s`) | — | `13.61×` vs `B=1` | — |
| **Short prefix (`76` tok)** | `B = 64` | `116.48 ms/step` (**`549.4 t/s`**) | — | **`24.17×` vs `B=1`** | `0.007911` *(vs `B=1`)* |
| **Long prefix (`64,000` tok)** | **`B = 16`** | `443.85 ms/step` (`36.0 t/s`) | **`81.38 ms/step` (`196.6 t/s`)** | **`5.45×` vs Serial** | `0.012256` |
| **Long prefix (`64,000` tok)** | **`B = 32`** | `485.57 ms/step` (`65.9 t/s`) | **`115.80 ms/step` (`276.3 t/s`)** | **`4.19×` vs Serial** | `0.012256` |
| **Long prefix (`64,000` tok)** | **`B = 64`** | `680.58 ms/step` (`94.0 t/s`) | **`139.40 ms/step` (`459.1 t/s`)** | **`4.88×` vs Serial** | `0.012256` |

*(Verified `6/6` in `--selftest`, including physical `SWA_CAP=2560` ring wrap + elastic `B=8→3` compaction at `pos=2600` with `max_diff=0.004345`.)*

```sh
# Fork up to 64 variable-length worker suffixes off one shared prefix (reuses prefix KV + Turn-Start Checkpoint):
curl -s http://127.0.0.1:10031/swarm_generate -d '{
  "prefix_tokens": [200000, ...],
  "worker_suffixes": [[...], [...]],
  "temperature": 0.2,
  "seed": 42,
  "stop_tokens": [200001, 200008]
}'
```

### Engine File Map (`src/`)

```text
src/engine.rs       52-layer Muse engine (39 SWA-2048 + 13 Global NoPE), Tree N=16 verify, Elastic SwarmState (1..64) & 1M lazy KV
src/muse.metal      Metal 4 FP16xFP16 matmul2d, 8.16 KiB union GQA-FA + 0.0h V-skip, Hydragen swarm SDPA & LSE merge, fused norms
src/dflash2.rs      5-layer DFlash-2 dynamic Tree N=16 drafter + SWA-tail skip_prefill
src/dflash2.metal   Native FP16xFP16 matmul2d + GQA-8 Split-K SDPA kernels for DFlash-2
src/server.rs       HTTP RPC server (/tokenize, /detokenize, /generate, /swarm_generate), exact-first tree draw, MuseThinkState
src/gguf.rs         Zero-copy mmap GGUF v3 parser (Q8_0, Q5_0, Q4_K, F16/F32)
src/metal.rs        Minimal Metal 4 objc2 wrapper (concurrent encoder, barriers, zero-copy & fallible buffers)
src/tokenizer.rs    Native BPE tokenizer + unicode_tables.rs
```

---

## Companion Repos & References

- **Write-up:** [Muse on Metal 4: Roofline Math From 35.7 to 69.3 tok/s](https://dj.kz/posts/muse-metal-dense-30b-roofline/)
- **[`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal)** — Pure Rust + Metal 4 engine for Qwen4-35B-A3B (`7/13` DeepSWE bare, `92–101 t/s` live, flat to `314K` ctx, `26.5 GiB`)
- **[`djkz/inkarus`](https://github.com/djkz/inkarus)** — Shared Rust harness, `onto-oracle`, and Black-Box QA
