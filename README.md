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
| **`muse-metal` v5** *(`0.28 ms` Turn-Start Checkpoint + `MTLResidencySet` + shared queue + `min_valid_pos`)* | *C5: `6/8` LB2, `2/3` TB2.1, `2/14` ARC-3 (`6/6` selftest)* | — | *`0` cold flushes across `248` C5 reqs up to `142.8K` ctx* | *`71–85 t/s` live (`162.6` peak LB2; `0.28 ms` ckpt @ `73.1K`)* | — |
| **`muse-metal` v6.4** *(current `main`: Dynamic `0.20 GiB` KV + All-52-Layer Private-Tail Split-K + Resumable `/session/*`)* | **`3/3`** *(C1 direct RPC)* | `4,403/4,403` (`100.0%`) | `61m 24s` *(obsidian `-5m` vs v4)* | `62.5 t/s` *(`177.7` pk · `0` flushes across `245` turns up to `224K`)* | `1.66×` wall · `1.75×` dec |

> **Holdout generalization (zero orchestration, post-cohort audited `0` engine smells):**
> - **DeepSWE C1–C4 (`muse-metal` v4, 13 repos):** **`10/13` (`76.9%`) Official Docker Binary Pass@1** (**`8,386/8,393` = `99.92%` tests: `614/621` F2P + `7,772/7,772` P2P = `0` regressions**), including a **`3/3` sweep on C3** (`bandit` `77.6 t/s`, `happy-dom` `75.0 t/s`, `httpx` `68.6 t/s`) and **`3/4` on C4** (`ipython` `74.5 t/s`, `etree` `74.7 t/s`, `mnamer` `79.2 t/s`, `superjson` `78/80`).
> - **Cohort 1 Direct RPC (`muse-metal` v6.4, `11/11` selftest PASS):** **`3/3` (`4,403/4,403`, `0` failed edits, `242/242` mid-task cache hits = `0` cold flushes up to `224K` ctx)** — `fastapi` `43/43` + `3,134/3,134`, `ofetch` `47/47` + `13/13`, `obsidian` `33/33` + `1,133/1,133` (`-5m 00s` vs `v4`). *(Note: `2/3 → 3/3` vs `v4` on C1 is trajectory variance; deterministic `v6.4` wins are `0` cold flushes, `+12.9 GiB` freed working set, `3.5×–17.9×` private-tail Split-K speedups, and lossless resumable multi-slot sessions.)*
> - **Cohort 5 (`muse-metal` v5, `0` cold flushes across `248` reqs up to `142.8K` ctx, `3` live Turn-Start Checkpoint restores):** **LiveBench-2 `6/8` (`82.8%` mean)** (`tablereformat` `162.6 t/s`, `spatial`, `catalog_lookup`, `log_triage`, `fix_interval_merge`, `retry` all `100%`; `residue_limit_v3` `57.0%`, `coldchain` `5.2%` [`58.8%` raw, `H=2`]); **TerminalBench-2.1 `2/3`** (`circuit-fibsqrt` `3/3` in `472.9s`, `constraints-scheduling` `3/3` in `80.9s`, `build-cython-ext` `900s` T/O); **ARC-AGI-3 bare `2/14`** (`vc33` **`2/7`** @ `85.4 t/s`, `ls20` `0/7`).

---

## 2. Engine Changes vs. `llama.cpp`

| # | Lever | Measured Effect |
|---:|---|---|
| **1** | **`Q8_HYBRID` mixed 8-bit weights** (`20.94 GiB`) | Keeps all 13 Global NoPE layers + all 52 attn/gate/norms/`lm_head` at `Q8_0`, local SWA FFN at `Q5_0`/`Q4_K` (`-31 GiB` vs BF16, `100%` Cohort 1 parity) |
| **2** | **Native Metal 4 `FP16×FP16 → FP32` `matmul2d`** (`sa = 8 KiB`, direct `device half *` L1/L2) | Zero `sb` shmem occupancy cliff (`NRB=64` prefill / `NRB=16` verify); `M=16` verify = `68.8 ms` vs `60.6 ms` `M=1` DRAM floor (`+8.2 ms` for 16 tokens!) |
| **3** | **Dynamic `Tree N=16` Speculative Verification inside `M=16`** (`draft_tree` + `k_compact_tree_kv`) | Packs a 16-node speculative tree into the exact `M=16` verify budget (`0%` extra verify cost) via `tree_depth[16]` & `tree_mask[16]`; slashes `to=self` lenient fallback from `~70% → 9.2%` inside `<think>` (`3.7%` of all C1–C4 tokens = `96.3%` pure exact draws) |
| **4** | **`8.16 KiB` Shmem Union GQA-FA + Exact IEEE-754 `0.0h` `V`-Skip** (`k_sdpa_gqa_splitk`) | Pre-scaled `half Q` in `A_QH`, aliased `ss`/`sp`, reverse-block sweep skipping `V` loads whenever `half(exp(score - m_new)) == 0.0h`; **`131K` verify `84.94 ms` (`10.08×` vs Serial)** |
| **5** | **`-157` GPU Barriers + `Q4_K` `half4` FMA + Smart `n_splits`** | `104×` fused sandwich norms (`k_rmsnorm_res_pair`), `52×` fused SDPA `half4` output, fused LM-head `logit_scale`+`softcap` in `cT` registers, `8×` less SWA scratch |
| **6** | **DFlash-2 v2 (`FP16×FP16` NA + GQA-8 Split-K + SWA-Tail `skip_prefill`)** | `-272` net LOC; real `114.5K`-ctx coding+`<think>` A/B vs v2b: prefill `476 → 508 t/s` (`-14.9s`), decode **`35.4 → 41.7 t/s` (`+17.8%`, `-4.79 ms/round`)** |
| **7** | **Native `1M` Lazy KV + Scoped `to=self` `--think-alpha 0.05` Fallback** | Zero `--ctx` caps; `100%` strict exact verification outside `to=self` (all code/diffs/tool-JSON/answers), exact `K`-elem sampler with deterministic tie-break |
| **8** | **`0.28 ms` GPU-Blitted Turn-Start Checkpoint + `MTLResidencySet` + Shared Queue (`v5`)** | Snapshots all 39 SWA-2048 slabs (`99.94 MiB`) + DFlash-2 KV (`50 MiB`) in `0.28 ms` (`13` linear Global NoPE layers need no copy), fixing `10` mid-task cold flushes (`27m 12s` wasted in `v4` C1–C4); verified bit-exact (`68.3 ms` vs `1,016.9 ms` cold ref) + `5 ms` residency keep-alive |
| **9** | **Hydragen Shared-Prefix + All-52-Layer Private-Tail Split-K (`B = 1 ↔ 64`, `v6`–`v6.4`)** | Zero-copy shared-prefix branching (`[0..P)` read-only in `KV`) + **`k_sdpa_swarm_tail_splitk` + SWA `+64` mirror** across ALL 52 layers for divergent private tails: **`549.4 t/s` @ `B=64`** short, **`459.1 t/s` @ `B=64 / 64K`** shared (`4.88×`), and synthetic `--swarm-private-bench` kernel speedups vs v6.1 serial: **`17.9×` @ `1×140K` (`47.4 ms`)**, **`6.1×` @ `10×100K` (`110.0 t/s`)**, **`3.5×` @ `10×40K` (`123.8 t/s`)**! |
| **10** | **Dynamic `0.20 GiB` KV + Resumable Multi-Slot Sessions (`v6.4`)** | Starts `self.kv_buf` at `8K` (`0.20 GiB` vs static `13.10 GiB`, freeing **`+12.9 GiB`** working set on 64 GiB Studio, auto-growing to native `1M` and auto-shrinking on reset) + Metal working-set guard + `8K` linear swarm growth + `POST /session/{open,step,drop_slot,close}` (`append_swarm_tokens` with `0` resets across `12` live multi-turn rounds, `11/11` `--selftest` PASS) |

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

# 4. Run 64-worker shared-prefix + private-tail Split-K scaling benchmarks
./target/release/muse-metal \
  -m /path/to/Muse-Glimmer-1.5-30B-Q8_HYBRID.gguf \
  --swarm-demo
./target/release/muse-metal \
  -m /path/to/Muse-Glimmer-1.5-30B-Q8_HYBRID.gguf \
  --swarm-private-bench
```

### Elastic Swarm Mode & Resumable Multi-Slot Sessions (`B = 1 ↔ 64`, `/swarm_generate` & `/session/*`)

Because Muse-30B is dense (`20.94 GiB` streamed per step), decoding `B = 16..64` workers sharing one joint KV prefix `[0..P)` amortizes weight bandwidth across all workers at `0` prefix KV copy cost — and **Hydragen TensorOps** (`k_sdpa_gqa_splitk`) + **All-52-Layer Private-Tail GQA-16 Split-K** (`k_sdpa_swarm_tail_splitk` + SWA `+64` mirror) keep BOTH long shared prefixes AND long divergent private tails fast on 64 GiB M5 Max (while dynamic `0.20 GiB` engine KV frees `+12.9 GiB` working set):

| Regime | Batch × Context | Serial `k_sdpa_swarm` | Hydragen / Private-Tail Split-K | Speedup / Scaling | Max Logit Diff |
|---|---:|---:|---:|---:|---:|
| **Short shared prefix (`76` tok)** | `B = 1` | `43.99 ms/step` (`22.7 t/s`) | — | `1.00×` | — |
| **Short shared prefix (`76` tok)** | `B = 16 / 32 / 64` | `74.3 / 103.5 / 116.5 ms` | — | **`24.17×`** (`549.4 t/s` @ `B=64`) | `0.007911` |
| **Long shared prefix (`64K` tok)** | **`B = 16 / 32 / 64`** | `443.9 / 485.6 / 680.6 ms` | **`81.4 / 115.8 / 139.4 ms` (`196.6 / 276.3 / 459.1 t/s`)** | **`4.19×–5.45×` vs Serial** | `0.012256` |
| **Long private tail (`prefix=400`, synthetic)** | **`1 × 140K` priv** | `850.5 ms` (`1.2 t/s`) | **`47.4 ms` (`21.1 t/s`)** | **`17.9×` vs v6.1 Serial** *(+136K = +3.6 ms)* | — *(see Selftest #9/#11)* |
| **Long private tails (`prefix=400`, synthetic)** | **`6 × 140K` priv** | `731.5 ms` (`8.2 t/s`) | **`84.9 ms` (`70.7 agg t/s`)** | **`8.6×` vs v6.1 Serial** | — *(see Selftest #9/#11)* |
| **Long private tails (`prefix=400`, synthetic)** | **`10 × 100K` priv** | `551.2 ms` (`18.1 t/s`) | **`90.9 ms` (`110.0 agg t/s`)** | **`6.1×` vs v6.1 Serial** | — *(see Selftest #9/#11)* |
| **Long private tails (`prefix=400`, synthetic)** | **`10 × 40K` priv** | `281.3 ms` (`35.5 t/s`) | **`80.8 ms` (`123.8 agg t/s`)** | **`3.5×` vs v6.1 Serial** *(within 7% of shared)* | — *(see Selftest #9/#11)* |
| **Shared `40K` + private tails (synthetic)** | **`16 / 32 × 40Ksh+256`** | — | **`79.4 / 111.5 ms` (`201.6 / 286.9 agg t/s`)** | — | — *(see Selftest #9/#11)* |

*(Private-tail rows above are synthetic bandwidth/latency microbenches via `--swarm-private-bench` with zero-filled private slabs comparing `v6.1` serial `k_sdpa_swarm` vs `v6.4` `k_sdpa_swarm_tail_splitk`; real-token numerical parity is verified **`11/11` in `--selftest`**: SWA wrap, Hydragen elastic compaction, heterogeneous suffix prefill + masked SWA pair, **Selftest #9** Private-Tail Split-K + multi-tail growth [`pos=50, lens=[0,300,1025,2200]`: `ser_diff=0.004324`, `full_diff=0.006242`], **Selftest #10** resumable multi-turn `append_swarm_tokens` + pause/rejoin + slot recycling [`max_diff=0.010852`], and **Selftest #11** dynamic `8K→16K→8K` KV growth/shrink + populated unaligned `16383→16384→24576` swarm resize [`grow=0.000000`, `shrink=0.000000`, `sw=0.003857`].)*

```sh
# 1. One-shot shared-prefix swarm (auto-routes B=1 to DFlash-2 Tree N=16):
curl -s http://127.0.0.1:10031/swarm_generate -d '{
  "prefix_tokens": [200000, ...],
  "worker_suffixes": [[...], [...]],
  "temperature": 0.2, "seed": 42, "stop_tokens": [200001, 200008]
}'

# 2. Resumable multi-turn multi-slot sessions (incremental M<=64 KV append, pause/rejoin, slot recycling):
#    POST /session/open       {"prefix_tokens":[...], "max_workers": 16}
#    POST /session/step       {"session_id": 1, "slots":[0,1], "tails":[[...],[...]], "temperature": 0.6}
#    POST /session/drop_slot  {"session_id": 1, "slot": 0}
#    POST /session/close      {"session_id": 1}
```

### Engine File Map (`src/`)

```text
src/engine.rs       52-layer Muse engine (39 SWA-2048 + 13 Global NoPE), dynamic 8K..1M KV, Tree N=16 verify, Elastic SwarmState (1..64)
src/muse.metal      Metal 4 FP16xFP16 matmul2d, 8.16 KiB union GQA-FA + 0.0h V-skip, Hydragen + All-52-Layer Private-Tail Split-K SDPA
src/dflash2.rs      5-layer DFlash-2 dynamic Tree N=16 drafter + SWA-tail skip_prefill
src/dflash2.metal   Native FP16xFP16 matmul2d + GQA-8 Split-K SDPA kernels for DFlash-2
src/server.rs       HTTP RPC server (/tokenize, /detokenize, /generate, /swarm_generate, /session/{open,step,drop_slot,close})
src/gguf.rs         Zero-copy mmap GGUF v3 parser (Q8_0, Q5_0, Q4_K, F16/F32)
src/metal.rs        Minimal Metal 4 objc2 wrapper (concurrent encoder, barriers, zero-copy & working-set guarded buffers)
src/tokenizer.rs    Native BPE tokenizer + unicode_tables.rs
```

---

## Companion Repos & References

- **Write-up:** [Muse on Metal 4: Roofline Math From 35.7 to 69.3 tok/s](https://dj.kz/posts/muse-metal-dense-30b-roofline/)
- **[`djkz/qwen4-metal`](https://github.com/djkz/qwen4-metal)** — Pure Rust + Metal 4 engine for Qwen4-35B-A3B (`7/13` DeepSWE bare, `92–101 t/s` live, flat to `314K` ctx, `26.5 GiB`)
- **[`djkz/inkarus`](https://github.com/djkz/inkarus)** — Shared Rust harness, `onto-oracle`, and Black-Box QA
