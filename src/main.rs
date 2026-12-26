mod dflash2;
mod engine;
mod gguf;
mod metal;
mod server;
mod tokenizer;
mod unicode_tables;

use dflash2::DFlash2;
use engine::MuseEngine;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model = String::from("Muse-Glimmer-1.5-30B-Q8_HYBRID.gguf");
    let mut tokens: Vec<u32> = vec![200000];
    let mut n_gen: usize = 16;
    let mut topk: usize = 10;
    let mut batch: usize = 16;
    let mut verify_bench: bool = false;
    let mut long_bench: bool = false;
    let mut selftest: bool = false;
    let mut draft_path: Option<String> = None;
    let mut spec_parity: bool = false;
    let mut bench_think: bool = false;
    let mut serve_mode: bool = false;
    let mut swarm_demo: bool = false;
    let mut port: u16 = 9931;
    let mut think_alpha: f32 = 0.0;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => { i += 1; model = args[i].clone(); }
            "-md" | "--draft" => { i += 1; draft_path = Some(args[i].clone()); }
            "-n" | "--gen" => { i += 1; n_gen = args[i].parse().unwrap(); }
            "-b" | "--batch" => { i += 1; batch = args[i].parse().unwrap(); }
            "--topk" => { i += 1; topk = args[i].parse().unwrap(); }
            "--verify-bench" => { verify_bench = true; }
            "--long-bench" => { long_bench = true; }
            "--selftest" => { selftest = true; }
            "--spec-parity" => { spec_parity = true; }
            "--bench-think" => { bench_think = true; }
            "--swarm-demo" => { swarm_demo = true; }
            "--serve" => { serve_mode = true; }
            "--port" => { i += 1; port = args[i].parse().unwrap(); }
            "--think-alpha" => { i += 1; think_alpha = args[i].parse().unwrap(); }
            "--tokens" => {
                i += 1;
                tokens = args[i].split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let mut eng = MuseEngine::load(&model).expect("load model");
    if selftest {
        run_selftest(&mut eng);
        return;
    }
    if long_bench {
        run_long_bench(&mut eng);
        return;
    }
    if bench_think {
        let dp = draft_path.expect("--bench-think requires --draft");
        let mut df = DFlash2::load(&dp, eng.n_vocab, Some(&eng.gpu)).expect("load dflash2");
        assert_eq!(df.target_layers.as_slice(), &engine::DFLASH_TAPS, "DFlash2 target_layers mismatch");
        run_bench_think(&mut eng, &mut df, think_alpha);
        return;
    }
    if swarm_demo {
        run_swarm_demo(&mut eng);
        return;
    }
    if serve_mode {
        let df = draft_path.map(|dp| {
            let d = DFlash2::load(&dp, eng.n_vocab, Some(&eng.gpu)).expect("load dflash2");
            assert_eq!(d.target_layers.as_slice(), &engine::DFLASH_TAPS, "DFlash2 target_layers mismatch");
            d
        });
        server::serve(&mut eng, df, port, think_alpha);
        return;
    }

    if let Some(dp) = draft_path {
        let mut df = DFlash2::load(&dp, eng.n_vocab, Some(&eng.gpu)).expect("load dflash2");
        assert_eq!(df.target_layers.as_slice(), &engine::DFLASH_TAPS, "DFlash2 target_layers mismatch");

        let bare_ref = if spec_parity {
            eng.reset();
            eng.prefill(&tokens, batch);
            let mut ref_gen = Vec::with_capacity(n_gen);
            for step in 0..n_gen {
                let (nt, _) = eng.argmax();
                ref_gen.push(nt);
                if step + 1 < n_gen { eng.forward_token(nt, true); }
            }
            Some(ref_gen)
        } else {
            None
        };

        eng.reset();
        df.reset();
        let t_pre = Instant::now();
        let bs = batch.clamp(1, engine::MAX_BATCH);
        let mut p_off = 0usize;
        while p_off < tokens.len() {
            let end = (p_off + bs).min(tokens.len());
            let is_last = end == tokens.len();
            let p0 = eng.pos;
            eng.forward_batch(&tokens[p_off..end], u8::from(is_last), true);
            df.inject(&eng.tap_buf, p0, end - p_off);
            p_off = end;
        }
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        println!("SPEC PREFILL {} tok in {:.1}ms ({:.1} tok/s)", tokens.len(), pre_ms, tokens.len() as f64 / (pre_ms / 1000.0));

        let mut gen = Vec::with_capacity(n_gen);
        let (mut id_last, _) = eng.argmax();
        gen.push(id_last);

        let t_dec = Instant::now();
        let mut rounds = 0usize;
        let mut total_acc = 0usize;
        let mut draft_ms = 0.0f64;
        let mut verify_ms = 0.0f64;
        let mut inject_ms = 0.0f64;
        let mut win_path = Vec::with_capacity(df.block_size);

        while gen.len() < n_gen {
            let p0 = eng.pos;
            let td = Instant::now();
            let tree = df.draft_tree(&eng.w_buf, eng.emb, eng.out_w, id_last, p0);
            draft_ms += td.elapsed().as_secs_f64() * 1000.0;

            let tv = Instant::now();
            eng.forward_batch_tree(&tree.toks, &tree.depth, &tree.mask, 2, true);
            verify_ms += tv.elapsed().as_secs_f64() * 1000.0;

            win_path.clear();
            win_path.push(0);
            let mut cur = 0usize;
            let next_id: u32;
            loop {
                let (pred, _) = eng.argmax_slot(cur);
                if let Some(&ch) = tree.children[cur].iter().find(|&&c| tree.toks[c] == pred) {
                    win_path.push(ch);
                    cur = ch;
                } else {
                    next_id = pred;
                    break;
                }
            }

            let acc_k = win_path.len();
            for &node_idx in &win_path[1..] {
                if gen.len() < n_gen { gen.push(tree.toks[node_idx]); }
            }
            if gen.len() < n_gen { gen.push(next_id); }

            let ti = Instant::now();
            eng.compact_tree_commit(p0, &win_path);
            df.inject(&eng.tap_buf, p0, acc_k);
            inject_ms += ti.elapsed().as_secs_f64() * 1000.0;

            id_last = next_id;
            rounds += 1;
            total_acc += acc_k;
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let new_toks = gen.len().saturating_sub(1).max(1);
        println!("GENERATED ({}): {:?}", gen.len(), gen);
        println!(
            "SPEC DECODE {} tok in {:.1}ms ({:.2} tok/s) | rounds={} mean_acc={:.2}/{} | avg draft={:.2}ms verify={:.2}ms inject={:.2}ms",
            new_toks, dec_ms, new_toks as f64 / (dec_ms / 1000.0),
            rounds, total_acc as f64 / rounds.max(1) as f64, df.block_size,
            draft_ms / rounds.max(1) as f64, verify_ms / rounds.max(1) as f64, inject_ms / rounds.max(1) as f64
        );
        if let Some(ref_gen) = bare_ref {
            let ok = ref_gen == gen;
            println!("SPEC PARITY vs BARE GREEDY ({} tok): {}", n_gen, if ok { "EXACT PASS" } else { "MISMATCH" });
            if !ok {
                let first_diff = ref_gen.iter().zip(gen.iter()).position(|(a, b)| a != b).unwrap_or(0);
                println!("  first diff at idx {first_diff}: bare={} spec={}", ref_gen[first_diff], gen[first_diff]);
                std::process::exit(1);
            }
        }
        return;
    }
    let t_pre = Instant::now();
    eng.prefill(&tokens, batch);
    let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    println!("PREFILL {} tok (batch={}) in {:.1}ms ({:.1} tok/s)", tokens.len(), batch, pre_ms, tokens.len() as f64 / (pre_ms / 1000.0));
    println!("TOP-{topk} after prompt:");
    for (tid, lv) in eng.top_k(topk) {
        println!("  tok={tid:<7} logit={lv:.6}");
    }

    let mut gen = Vec::with_capacity(n_gen);
    let t_dec = Instant::now();
    for step in 0..n_gen {
        let (next_tok, lv) = eng.argmax();
        gen.push(next_tok);
        if step + 1 < n_gen {
            eng.forward_token(next_tok, true);
        }
        if step < 8 {
            println!("  step={step:2} -> tok={next_tok:<7} logit={lv:.6}");
        }
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let measured_steps = n_gen.saturating_sub(1).max(1);
    println!("GENERATED ({}): {:?}", gen.len(), gen);
    println!("DECODE {} steps in {:.1}ms ({:.2} tok/s)", measured_steps, dec_ms, measured_steps as f64 / (dec_ms / 1000.0));

    if verify_bench {
        // Measure single-CB M=8 and M=16 verify latency (the exact DFlash-2 verify primitive!)
        for vm in [8usize, 16usize] {
            let p0 = eng.pos;
            let dummy: Vec<u32> = (0..vm).map(|k| 1000 + k as u32).collect();
            // warmup
            eng.forward_batch(&dummy, 2, true);
            eng.rewind(p0);
            let t0 = Instant::now();
            let iters = 5;
            for _ in 0..iters {
                eng.forward_batch(&dummy, 2, true);
                eng.rewind(p0);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            println!(
                "VERIFY M={vm:2}: {ms:.2} ms/step (target-only verify; prefill {:.1} tok/s)",
                (vm as f64) / (ms / 1000.0)
            );
        }
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn run_selftest(eng: &mut MuseEngine) {
    assert!(eng.max_ctx >= 2100, "--selftest requires -c >= 2100 (got {})", eng.max_ctx);
    let prompt: Vec<u32> = (0..32).map(|k| if k == 0 { 200000 } else { 1000 + (k * 73) % 5000 }).collect();

    // 1. Scalar (M=1) vs Batched (M=16) logits & token-major tap parity
    eng.reset();
    let mut scalar_logits = Vec::new();
    let mut scalar_taps = Vec::new();
    for &tok in &prompt {
        eng.forward_batch(&[tok], 2, true);
        scalar_logits.push(eng.logits_slot(0).to_vec());
        scalar_taps.push(eng.tap_slice(1).to_vec());
    }

    eng.reset();
    let mut max_batch_diff = 0.0f32;
    let mut max_tap_diff = 0.0f32;
    let mut max_tap_val = 0.0f32;
    for chunk_i in 0..2 {
        let base = chunk_i * 16;
        eng.forward_batch(&prompt[base..base + 16], 2, true);
        let taps = eng.tap_slice(16);
        let tap_stride = engine::DFLASH_TAPS.len() * engine::E;
        for j in 0..16 {
            let d = max_abs_diff(eng.logits_slot(j), &scalar_logits[base + j]);
            max_batch_diff = max_batch_diff.max(d);
            assert_eq!(eng.argmax_slot(j).0, argmax_vec(&scalar_logits[base + j]), "batch argmax mismatch at tok {}", base + j);
            let s_tap = &scalar_taps[base + j];
            let td = max_abs_diff(&taps[j * tap_stride..(j + 1) * tap_stride], s_tap);
            max_tap_diff = max_tap_diff.max(td);
            for &x in s_tap { max_tap_val = max_tap_val.max(x.abs()); }
        }
    }
    let tap_rel = max_tap_diff / max_tap_val.max(1e-6);
    assert!(max_batch_diff < 5e-2, "batch vs scalar max logit diff too high: {max_batch_diff}");
    assert!(tap_rel < 2e-2, "token-major tap rel diff too high: abs={max_tap_diff} rel={tap_rel}");
    println!("[PASS] 1. Scalar vs Batched M=16 parity: max_logit_diff={max_batch_diff:.6}, max_tap_diff={max_tap_diff:.6} (rel={tap_rel:.5})");

    // 2. Split-K boundary (pos = 511, 512, 513): Dense vs Split-K exact parity
    eng.reset();
    let prefix511: Vec<u32> = (0..511).map(|k| if k == 0 { 200000 } else { 500 + (k * 37) % 8000 }).collect();
    eng.prefill(&prefix511, 16);
    let mut max_split_diff = 0.0f32;
    for step in 0..3usize {
        let tok = 2000 + step as u32;
        let p = eng.pos;
        eng.forward_batch_opts(&[tok], 1, false, Some(false));
        let dense = eng.logits().to_vec();
        eng.rewind(p);
        eng.forward_batch_opts(&[tok], 1, false, Some(true));
        let split = eng.logits().to_vec();
        let d = max_abs_diff(&dense, &split);
        max_split_diff = max_split_diff.max(d);
        assert_eq!(argmax_vec(&dense), argmax_vec(&split), "splitk argmax mismatch at pos {p}");
    }
    assert!(max_split_diff < 5e-3, "Split-K vs Dense diff too high: {max_split_diff}");
    println!("[PASS] 2. Split-K boundary (pos=511,512,513): max_diff={max_split_diff:.6}");

    // 3. SWA wrap + future-token causality at pos0=2033 (crossing 2048!) and pos0=2048
    for pos0 in [2033usize, 2048usize] {
        eng.reset();
        let pre: Vec<u32> = (0..pos0).map(|k| if k == 0 { 200000 } else { (300 + (k * 19) % 7000) as u32 }).collect();
        eng.prefill(&pre, 16);
        let blk_a: Vec<u32> = (0..16).map(|k| 4000 + k).collect();
        let mut blk_b = blk_a.clone();
        for k in 8..16 { blk_b[k] = 9000 + k as u32; }

        eng.forward_batch(&blk_a, 2, false);
        let ref_a: Vec<Vec<f32>> = (0..8).map(|j| eng.logits_slot(j).to_vec()).collect();
        eng.rewind(pos0);
        eng.forward_batch(&blk_b, 2, false);
        let mut max_leak = 0.0f32;
        for j in 0..8 {
            let d = max_abs_diff(&ref_a[j], eng.logits_slot(j));
            max_leak = max_leak.max(d);
        }
        assert!(max_leak < 1e-4, "FUTURE-TOKEN LEAK at pos0={pos0}: max_diff={max_leak}");
        println!("[PASS] 3. SWA wrap causality at pos0={pos0} (M=16): max_future_leak={max_leak:.6}");
    }

    // 4. Speculative rejection + rewind past SWA wrap (pos0=2050, accept k=1,4,8,15)
    let pos0 = 2050usize;
    let pre: Vec<u32> = (0..pos0).map(|k| if k == 0 { 200000 } else { (300 + (k * 19) % 7000) as u32 }).collect();
    let draft: Vec<u32> = (0..16).map(|k| 6000 + k).collect();
    let next_tok = 7777u32;
    let mut max_rej_diff = 0.0f32;
    for acc_k in [1usize, 4, 8, 15] {
        // Fresh clean reference: pre + draft[..acc_k] + next_tok
        eng.reset();
        let mut clean = pre.clone();
        clean.extend_from_slice(&draft[..acc_k]);
        clean.push(next_tok);
        eng.prefill(&clean, 16);
        let clean_logits = eng.logits().to_vec();

        // Speculative verify M=16 -> rewind(pos0 + acc_k) -> forward next_tok
        eng.reset();
        eng.prefill(&pre, 16);
        eng.forward_batch(&draft, 2, false);
        eng.rewind(pos0 + acc_k);
        eng.forward_token(next_tok, true);
        let spec_logits = eng.logits().to_vec();

        let d = max_abs_diff(&clean_logits, &spec_logits);
        max_rej_diff = max_rej_diff.max(d);
        assert_eq!(argmax_vec(&clean_logits), argmax_vec(&spec_logits), "rejection argmax mismatch for acc_k={acc_k}");
    }
    assert!(max_rej_diff < 5e-2, "speculative rejection diff too high: {max_rej_diff}");
    println!("[PASS] 4. Speculative rejection past SWA wrap (pos0=2050, k=1,4,8,15): max_diff={max_rej_diff:.6}");

    // 5. GQA-Folded Metal 4 FlashAttention (Some(true)) vs Serial half4 SDPA (Some(false))
    //    across BOTH SWA=2048 AND physical SWA_CAP=2112 ring wrap for M=7, 16, and M=64 prefill!
    let mut max_gqa_diff = 0.0f32;
    for &p0 in &[256usize, 2050usize, 2104usize, 2112usize] {
        eng.reset();
        let pre_p: Vec<u32> = (0..p0).map(|k| if k == 0 { 200000 } else { (400 + (k * 23) % 7000) as u32 }).collect();
        eng.prefill(&pre_p, 64);
        for &m_len in &[16usize, 7usize, 64usize] {
            let blk: Vec<u32> = (0..m_len).map(|k| 5000 + k as u32).collect();
            let lmode = if m_len <= engine::MAX_VERIFY { 2 } else { 1 };
            let n_chk = if lmode == 2 { m_len } else { 1 };
            eng.forward_batch_opts(&blk, lmode, false, Some(false));
            let ref_logits: Vec<Vec<f32>> = (0..n_chk).map(|j| eng.logits_slot(j).to_vec()).collect();
            eng.rewind(p0);
            eng.forward_batch_opts(&blk, lmode, false, Some(true));
            for j in 0..n_chk {
                let d = max_abs_diff(&ref_logits[j], eng.logits_slot(j));
                max_gqa_diff = max_gqa_diff.max(d);
                assert_eq!(
                    argmax_vec(&ref_logits[j]),
                    eng.argmax_slot(j).0,
                    "GQA-FA argmax mismatch at pos0={p0} m={m_len} slot={j} (max_diff={d})"
                );
            }
            eng.rewind(p0);
        }
    }
    assert!(max_gqa_diff < 5e-2, "GQA-FA vs Serial SDPA diff too high: {max_gqa_diff}");
    println!("[PASS] 5. GQA-Folded Metal 4 FlashAttention vs Serial SDPA (pos0=256,2050,2104,2112; M=7,16,64): max_diff={max_gqa_diff:.6}");

    // 6. Hydragen Shared-Prefix Swarm (TensorOps + LSE merge) vs Serial Swarm + Elastic slot_ids compaction (B=8 -> 3, pos=2600 > SWA_CAP=2560!)
    eng.reset();
    let pre_sw: Vec<u32> = (0..2600usize).map(|k| if k == 0 { 200000 } else { (400 + (k * 29) % 7000) as u32 }).collect();
    eng.prefill(&pre_sw, 64);
    let slots_all: Vec<u32> = (0..8).collect();
    let slots_sub: Vec<u32> = vec![1, 4, 7];
    let step0_toks: Vec<u32> = (0..8).map(|k| 1200 + k as u32 * 13).collect();
    let step1_toks: Vec<u32> = vec![2201, 2204, 2207];

    let mut sw_ser = eng.init_swarm(8, 16);
    eng.forward_swarm_step_slots(&mut sw_ser, &slots_all, &step0_toks, Some(false));
    eng.forward_swarm_step_slots(&mut sw_ser, &slots_sub, &step1_toks, Some(false));
    let ser_logits: Vec<Vec<f32>> = (0..3).map(|j| sw_ser.logits_slot(j).to_vec()).collect();

    let mut sw_hyd = eng.init_swarm(8, 16);
    eng.forward_swarm_step_slots(&mut sw_hyd, &slots_all, &step0_toks, Some(true));
    eng.forward_swarm_step_slots(&mut sw_hyd, &slots_sub, &step1_toks, Some(true));
    let mut max_sw_diff = 0.0f32;
    for j in 0..3 {
        let d = max_abs_diff(&ser_logits[j], sw_hyd.logits_slot(j));
        max_sw_diff = max_sw_diff.max(d);
        assert_eq!(
            argmax_vec(&ser_logits[j]),
            sw_hyd.argmax_worker(j).0,
            "Hydragen swarm argmax mismatch at compacted worker {j} (max_diff={d})"
        );
    }
    assert!(max_sw_diff < 5e-2, "Hydragen swarm vs serial diff too high: {max_sw_diff}");
    println!("[PASS] 6. Hydragen Shared-Prefix Swarm vs Serial + Elastic Compaction (pos=2600, B=8->3): max_diff={max_sw_diff:.6}");
    println!("ALL SELFTESTS PASSED!");
}

fn run_long_bench(eng: &mut MuseEngine) {
    let seed: Vec<u32> = (0..engine::SWA_CAP).map(|k| if k == 0 { 200000 } else { (500 + (k * 41) % 9000) as u32 }).collect();
    let blk: Vec<u32> = (0..16).map(|k| 1200 + k).collect();
    eng.reset();
    eng.prefill(&seed, 16);
    println!("LONG-CONTEXT VERIFY M=16 BENCHMARK (Serial half4 SDPA vs ALL-52-LAYER GQA-Folded Metal 4 FA):");
    for &target_pos in &[engine::SWA_CAP, 8192, 32768, 65536, 131072] {
        if target_pos + 16 > eng.max_ctx { break; }
        if target_pos > eng.pos {
            eng.tile_kv_to(target_pos);
        }
        // Parity check + warmup
        eng.forward_batch_opts(&blk, 2, true, Some(false));
        let ref_l: Vec<Vec<f32>> = (0..16).map(|j| eng.logits_slot(j).to_vec()).collect();
        eng.rewind(target_pos);
        eng.forward_batch_opts(&blk, 2, true, Some(true));
        let mut max_d = 0.0f32;
        let mut argmax_ok = 0usize;
        for j in 0..16 {
            max_d = max_d.max(max_abs_diff(&ref_l[j], eng.logits_slot(j)));
            if argmax_vec(&ref_l[j]) == eng.argmax_slot(j).0 { argmax_ok += 1; }
        }
        eng.rewind(target_pos);

        // ABBA timing (5 iters each)
        let iters = 5;
        let t_off = Instant::now();
        for _ in 0..iters {
            eng.forward_batch_opts(&blk, 2, true, Some(false));
            eng.rewind(target_pos);
        }
        let ms_off = t_off.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let t_on = Instant::now();
        for _ in 0..iters {
            eng.forward_batch_opts(&blk, 2, true, Some(true));
            eng.rewind(target_pos);
        }
        let ms_on = t_on.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let speedup = ms_off / ms_on;
        let saved_ms = ms_off - ms_on;
        println!(
            "  ctx={target_pos:<6} | Serial={ms_off:6.2}ms | GQA-FA={ms_on:6.2}ms | speedup={speedup:.2}x (saved {saved_ms:+.2}ms) | parity={argmax_ok}/16 max_diff={max_d:.5}"
        );
    }
}

fn argmax_vec(v: &[f32]) -> u32 {
    let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x > bv { bv = x; bi = i; }
    }
    bi as u32
}

fn run_bench_think(eng: &mut MuseEngine, df: &mut DFlash2, think_alpha: f32) {
    use crate::server::{
        sample_from_dist, sample_logits, target_dist, MuseThinkState, Rng,
        TOK_EOM, TOK_EOS, TOK_EOT, TOK_MSG, TOK_SPECIAL_MIN, TOK_START,
    };
    use crate::tokenizer::Tokenizer;

    let tok = Tokenizer::load(&eng.gguf);
    // 1. SWA-wrap exact greedy parity check (verifies tree mask + tree RoPE + KV/mirror compaction across SWA_CAP=2560!)
    {
        let swa_prompt: Vec<u32> = (0..(engine::SWA_CAP - 5)).map(|k| if k == 0 { 200000 } else { (600 + (k * 37) % 8000) as u32 }).collect();
        eng.reset();
        eng.prefill(&swa_prompt, 64);
        let mut bare = Vec::with_capacity(64);
        for s in 0..64 {
            let (nt, _) = eng.argmax();
            bare.push(nt);
            if s + 1 < 64 { eng.forward_token(nt, true); }
        }
        eng.reset();
        df.reset();
        let mut off = 0usize;
        while off < swa_prompt.len() {
            let end = (off + 64).min(swa_prompt.len());
            let p0 = eng.pos;
            eng.forward_batch(&swa_prompt[off..end], u8::from(end == swa_prompt.len()), true);
            df.inject(&eng.tap_buf, p0, end - off);
            off = end;
        }
        let mut spec = Vec::with_capacity(64);
        let (mut id_last, _) = eng.argmax();
        spec.push(id_last);
        let mut win_path = Vec::with_capacity(16);
        let mut non_contig = 0usize;
        while spec.len() < 64 {
            let p0 = eng.pos;
            let tree = df.draft_tree(&eng.w_buf, eng.emb, eng.out_w, id_last, p0);
            eng.forward_batch_tree(&tree.toks, &tree.depth, &tree.mask, 2, true);
            win_path.clear();
            win_path.push(0);
            let mut cur = 0usize;
            let next_id = loop {
                let (pred, _) = eng.argmax_slot(cur);
                if let Some(&ch) = tree.children[cur].iter().find(|&&c| tree.toks[c] == pred) {
                    win_path.push(ch);
                    cur = ch;
                } else {
                    break pred;
                }
            };
            if !win_path.iter().enumerate().all(|(i, &p)| i == p) { non_contig += 1; }
            for &ni in &win_path[1..] { if spec.len() < 64 { spec.push(tree.toks[ni]); } }
            if spec.len() < 64 { spec.push(next_id); }
            eng.compact_tree_commit(p0, &win_path);
            df.inject(&eng.tap_buf, p0, win_path.len());
            id_last = next_id;
        }
        assert_eq!(bare, spec, "SWA-wrap Tree N=16 parity MISMATCH!");
        println!("SWA-WRAP TREE N=16 PARITY (ctx={}..{}, non_contig_commits={}): EXACT 64/64 PASS!", swa_prompt.len(), swa_prompt.len() + 64, non_contig);
    }

    // 2. Real <think> throughput benchmark (500 tokens @ temp=0.6, top_p=0.95, top_k=64, min_p=0.05)
    let user_msg = concat!(
        "We have a Python async web framework (like FastAPI) where a dependency graph can yield context managers ",
        "that share nested sub-dependencies across WebSocket and HTTP routes, while background tasks run after response ",
        "headers are sent. Design the exact lifecycle state machine and edge-case handling for cancellation, nested ",
        "ExceptionGroup propagation, re-entrant dependency caching, and cleanup ordering. Think deeply step by step ",
        "before writing any final design."
    );
    let mut prompt: Vec<u32> = Vec::new();
    prompt.push(200000);
    prompt.push(TOK_START);
    prompt.extend(tok.encode("user", false));
    prompt.push(TOK_MSG);
    prompt.extend(tok.encode(user_msg, false));
    prompt.push(TOK_EOT);
    prompt.push(TOK_START);
    prompt.extend(tok.encode("assistant to=self", false));
    prompt.push(TOK_MSG);

    eng.reset();
    df.reset();
    let mut off = 0usize;
    while off < prompt.len() {
        let end = (off + 16).min(prompt.len());
        let p0 = eng.pos;
        eng.forward_batch(&prompt[off..end], u8::from(end == prompt.len()), true);
        df.inject(&eng.tap_buf, p0, end - off);
        off = end;
    }

    let (temp, top_p, top_k, min_p) = (0.6f32, 0.95f32, 64usize, 0.05f32);
    let mut rng = Rng::new(42);
    let mut think_state = MuseThinkState::from_prompt(&prompt, &tok);
    let mut id_last = sample_logits(eng.logits(), temp, top_k, top_p, min_p, &mut rng);
    let mut gen = vec![id_last];
    think_state.feed(id_last, &tok);

    let t0 = Instant::now();
    let (mut rounds, mut total_acc, mut lenient_hits, mut non_contig) = (0usize, 0usize, 0usize, 0usize);
    let (mut d_ms, mut v_ms, mut c_ms) = (0.0f64, 0.0f64, 0.0f64);
    let mut win_path = Vec::with_capacity(16);

    while gen.len() < 500 && think_state.in_think {
        let p0 = eng.pos;
        let td = Instant::now();
        let tree = df.draft_tree(&eng.w_buf, eng.emb, eng.out_w, id_last, p0);
        d_ms += td.elapsed().as_secs_f64() * 1000.0;

        let tv = Instant::now();
        eng.forward_batch_tree(&tree.toks, &tree.depth, &tree.mask, 2, true);
        v_ms += tv.elapsed().as_secs_f64() * 1000.0;

        win_path.clear();
        win_path.push(0);
        let mut cur = 0usize;
        let mut st = think_state.clone();
        let next_id = loop {
            let p_dist = target_dist(eng.logits_slot(cur), temp, top_k, top_p, min_p);
            let y = sample_from_dist(&p_dist, &mut rng);
            if let Some(&ch) = tree.children[cur].iter().find(|&&c| tree.toks[c] == y) {
                win_path.push(ch);
                st.feed(y, &tok);
                cur = ch;
                continue;
            }
            let has_spec = p_dist.iter().any(|&(tid, _)| tid >= TOK_SPECIAL_MIN);
            if think_alpha > 0.0 && st.in_think && !has_spec {
                let thresh = think_alpha * p_dist[0].1;
                let mut best_ch: Option<(usize, f32)> = None;
                for &c in &tree.children[cur] {
                    let ct = tree.toks[c];
                    if ct >= TOK_SPECIAL_MIN { continue; }
                    if let Some(&(_, pv)) = p_dist.iter().find(|&&(t, _)| t == ct) {
                        if pv >= thresh && best_ch.map_or(true, |(_, bp)| pv > bp) {
                            best_ch = Some((c, pv));
                        }
                    }
                }
                if let Some((ch, _)) = best_ch {
                    lenient_hits += 1;
                    win_path.push(ch);
                    st.feed(tree.toks[ch], &tok);
                    cur = ch;
                    continue;
                }
            }
            break y;
        };

        let mut stopped = false;
        let mut commit_path = vec![0usize];
        for &ni in &win_path[1..] {
            let dt_tok = tree.toks[ni];
            if gen.len() < 500 {
                gen.push(dt_tok);
                think_state.feed(dt_tok, &tok);
                commit_path.push(ni);
                if matches!(dt_tok, TOK_EOS | TOK_EOT | TOK_EOM) { stopped = true; break; }
            } else { break; }
        }
        if !commit_path.iter().enumerate().all(|(i, &p)| i == p) { non_contig += 1; }
        let tc = Instant::now();
        eng.compact_tree_commit(p0, &commit_path);
        df.inject(&eng.tap_buf, p0, commit_path.len());
        c_ms += tc.elapsed().as_secs_f64() * 1000.0;

        rounds += 1;
        total_acc += commit_path.len();
        if stopped || gen.len() >= 500 { break; }
        gen.push(next_id);
        think_state.feed(next_id, &tok);
        if matches!(next_id, TOK_EOS | TOK_EOT | TOK_EOM) { break; }
        id_last = next_id;
    }

    let tot_s = t0.elapsed().as_secs_f64();
    let r = rounds.max(1) as f64;
    println!(
        "TREE N=16 <think> (alpha={:.2}): {} tok in {:.2}s ({:.1} tok/s) | rounds={} mean_acc={:.2} lenient={} non_contig={} | avg d={:.2}ms v={:.2}ms c+inj={:.2}ms",
        think_alpha, gen.len() - 1, tot_s, (gen.len() - 1) as f64 / tot_s,
        rounds, total_acc as f64 / r, lenient_hits, non_contig, d_ms / r, v_ms / r, c_ms / r
    );
}

fn extract_boxed(s: &str) -> Option<String> {
    let idx = s.rfind("\\boxed{")?;
    let rest = &s[idx + 7..];
    let end = rest.find('}')?;
    Some(rest[..end].trim().to_string())
}

fn run_swarm_demo(eng: &mut MuseEngine) {
    use server::{sample_logits, Rng, TOK_EOS, TOK_EOT, TOK_MSG, TOK_START};
    let tok = tokenizer::Tokenizer::load(&eng.gguf);
    const TOK_BOS: u32 = 200000;

    let problem = "Find the number of ordered triples (a, b, c) of positive integers such that a + b + c = 20, gcd(a, b, c) = 1, and a, b, c are the side lengths of a non-degenerate triangle. Be concise and put your final integer answer in \\boxed{N}.";
    let mut prompt = vec![TOK_BOS, TOK_START];
    prompt.extend(tok.encode("user", false));
    prompt.push(TOK_MSG);
    prompt.extend(tok.encode(problem, false));
    prompt.push(TOK_EOT);
    prompt.push(TOK_START);
    prompt.extend(tok.encode("assistant", false));
    prompt.push(TOK_MSG);

    // 1. Single-agent reference parity check (B=1 vs B=64 worker 0)
    eng.reset();
    eng.prefill(&prompt, 64);
    let p_logits = eng.logits().to_vec();
    let (first_tok, _) = eng.argmax();
    let mut ckpt = engine::MusePromptCheckpoint::default();
    eng.save_checkpoint(&mut ckpt);

    let mut ref_toks = vec![first_tok];
    let mut ref_last_logits = Vec::new();
    for step in 0..4 {
        eng.forward_token(*ref_toks.last().unwrap(), true);
        let (nt, _) = eng.argmax();
        ref_toks.push(nt);
        if step == 3 { ref_last_logits = eng.logits().to_vec(); }
    }

    eng.restore_checkpoint(&ckpt);
    let mut sw_check = eng.init_swarm(64, 16);
    let mut cur_toks = vec![first_tok; 64];
    for _ in 0..4 {
        eng.forward_swarm_step(&mut sw_check, &cur_toks);
        let (nt, _) = sw_check.argmax_worker(0);
        cur_toks.fill(nt);
    }
    let max_diff = ref_last_logits.iter().zip(sw_check.logits_slot(0).iter())
        .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!(
        "=== MUSE-METAL 64-WORKER SHARED-PREFIX SWARM DEMO ===\n[PARITY] B=1 vs B=64 worker 0 (4 greedy steps): ref={:?} swarm0_last={} max_logit_diff={:.6}",
        ref_toks, cur_toks[0], max_diff
    );
    drop(sw_check);

    // 2. Speed Scaling Ladder: B = 1, 16, 32, 64 (32 synchronized steps each!)
    println!("\n=== SPEED SCALING LADDER (shared prefix={} tok, 32 steps each) ===", eng.pos);
    let mut base_tps = 0.0f64;
    for &b in &[1usize, 16, 32, 64] {
        let mut sw = eng.init_swarm(b, 40);
        let mut toks = vec![first_tok; b];
        // 2 warmup steps
        for _ in 0..2 {
            eng.forward_swarm_step(&mut sw, &toks);
            for w in 0..b { toks[w] = sw.argmax_worker(w).0; }
        }
        let t0 = Instant::now();
        let steps = 32usize;
        for _ in 0..steps {
            eng.forward_swarm_step(&mut sw, &toks);
            for w in 0..b { toks[w] = sw.argmax_worker(w).0; }
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms_step = ms / steps as f64;
        let agg_tps = (b * steps) as f64 / (ms / 1000.0);
        let per_tps = steps as f64 / (ms / 1000.0);
        if b == 1 { base_tps = agg_tps; }
        let kv_mb = sw.kv_bytes as f64 / (1024.0 * 1024.0);
        println!(
            "  B={:<2} workers | {:6.2} ms/step | {:5.2} tok/s per worker | {:6.1} tok/s AGGREGATE ({:4.2}x vs B=1) | tail_kv={:.0} MiB",
            b, ms_step, per_tps, agg_tps, agg_tps / base_tps, kv_mb
        );
    }

    // 2B. Long-Prefix (P = 64,000!) Hydragen TensorOps vs Serial k_sdpa_swarm Proof (B=16 & B=32)
    let seed_swa: Vec<u32> = (0..engine::SWA_CAP).map(|k| if k == 0 { 200000 } else { (500 + (k * 41) % 9000) as u32 }).collect();
    eng.reset();
    eng.prefill(&seed_swa, 64);
    eng.tile_kv_to(64_000);
    println!("\n=== LONG-PREFIX HYDRAGEN VS SERIAL SWARM BENCH (shared prefix=64,000 tok, 13 Global NoPE + 39 SWA) ===");
    for &b in &[16usize, 32usize, 64usize] {
        let slots: Vec<u32> = (0..b as u32).collect();
        let toks: Vec<u32> = (0..b).map(|k| 1500 + k as u32).collect();
        let mut sw_s = eng.init_swarm(b, 16);
        eng.forward_swarm_step_slots(&mut sw_s, &slots, &toks, Some(false)); // warmup
        let t_s = Instant::now();
        for _ in 0..8 { eng.forward_swarm_step_slots(&mut sw_s, &slots, &toks, Some(false)); }
        let ms_ser = t_s.elapsed().as_secs_f64() * 1000.0 / 8.0;
        let ref_l = sw_s.logits_slot(0).to_vec();

        let mut sw_h = eng.init_swarm(b, 16);
        eng.forward_swarm_step_slots(&mut sw_h, &slots, &toks, Some(true)); // warmup
        let t_h = Instant::now();
        for _ in 0..8 { eng.forward_swarm_step_slots(&mut sw_h, &slots, &toks, Some(true)); }
        let ms_hyd = t_h.elapsed().as_secs_f64() * 1000.0 / 8.0;
        let diff = max_abs_diff(&ref_l, sw_h.logits_slot(0));
        println!(
            "  B={:<2} @ 64K | Serial: {:6.2} ms/step ({:5.1} t/s) | Hydragen: {:6.2} ms/step ({:5.1} t/s) | Speedup: {:.2}x | max_diff={:.6}",
            b, ms_ser, b as f64 / (ms_ser / 1000.0), ms_hyd, b as f64 / (ms_hyd / 1000.0), ms_ser / ms_hyd, diff
        );
    }
    // Restore original short prompt for Live 64-worker consensus demo
    eng.reset();
    eng.prefill(&prompt, 64);

    // 3. LIVE 64-WORKER BEST-OF-64 SOLVE (temp=0.7, 64 independent seeds!)
    let n_w = 64usize;
    let max_gen = 512usize;
    println!(
        "\n=== LIVE 64-WORKER BEST-OF-64 CONSENSUS SOLVE (temp=0.7, up to {} tok/worker = {} max tokens) ===",
        max_gen, n_w * max_gen
    );
    let mut sw = eng.init_swarm(n_w, max_gen + 2);
    let mut rngs: Vec<Rng> = (0..n_w).map(|w| Rng::new(1000 + w as u64)).collect();
    let mut gens: Vec<Vec<u32>> = vec![Vec::with_capacity(max_gen); n_w];
    let mut done: Vec<bool> = vec![false; n_w];
    let mut step_toks: Vec<u32> = Vec::with_capacity(n_w);
    // Sample diverse first tokens from shared prompt logits!
    for w in 0..n_w {
        let t = sample_logits(&p_logits, 0.7, 64, 0.95, 0.05, &mut rngs[w]);
        step_toks.push(t);
        gens[w].push(t);
    }

    let t_live = Instant::now();
    let mut active_toks_generated = n_w;
    let mut total_steps = 0usize;
    for step in 0..(max_gen - 1) {
        eng.forward_swarm_step(&mut sw, &step_toks);
        total_steps += 1;
        let mut active = 0usize;
        for w in 0..n_w {
            if done[w] { continue; }
            let nt = sample_logits(sw.logits_slot(w), 0.7, 64, 0.95, 0.05, &mut rngs[w]);
            step_toks[w] = nt;
            gens[w].push(nt);
            active_toks_generated += 1;
            if matches!(nt, TOK_EOT | TOK_EOS) {
                done[w] = true;
            } else {
                active += 1;
            }
        }
        if (step + 1) % 64 == 0 || active == 0 {
            let el = t_live.elapsed().as_secs_f64();
            println!(
                "  step {:3}/{}: active={:2}/64 finished={:2}/64 | wall={:5.2}s | raw_batch={:5.1} t/s | useful={:5.1} t/s",
                step + 1, max_gen - 1, active, n_w - active, el,
                (total_steps * n_w) as f64 / el, active_toks_generated as f64 / el
            );
        }
        if active == 0 { break; }
    }

    let wall_s = t_live.elapsed().as_secs_f64();
    let mut votes: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut parsed_n = 0usize;
    let mut samples: Vec<(usize, Option<String>, String)> = Vec::new();
    for w in 0..n_w {
        let bytes: Vec<u8> = gens[w].iter().flat_map(|&id| tok.decode_bytes(id)).collect();
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let ans = extract_boxed(&text);
        if let Some(ref a) = ans {
            *votes.entry(a.clone()).or_insert(0) += 1;
            parsed_n += 1;
        }
        if w < 4 {
            let snip: String = text.chars().take(180).collect::<String>().replace('\n', " ");
            samples.push((w, ans, snip));
        }
    }
    let mut ranked: Vec<(String, usize)> = votes.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1));

    println!(
        "\n=== 64-WORKER CONSENSUS RESULT ===\n  Wall time      : {:.2}s ({} steps, {} useful tokens across 64 workers)\n  Throughput     : {:.1} tok/s raw batch | {:.1} tok/s useful generated\n  Boxed parsed   : {}/64 workers finished with \\boxed{{...}}\n  Vote tally     : {:?}",
        wall_s, total_steps, active_toks_generated,
        (total_steps * n_w) as f64 / wall_s, active_toks_generated as f64 / wall_s,
        parsed_n, ranked
    );
    for (w, ans, snip) in samples {
        println!("  [worker {:02}] ans={:?} | {:?}...", w, ans, snip);
    }
}
