mod dflash2;
mod engine;
mod gguf;
mod kv_snap;
mod metal;
mod server;
mod tokenizer;
mod unicode_tables;

use dflash2::DFlash2;
use engine::MuseEngine;
use std::path::PathBuf;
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
    let mut selftest_12: bool = false;
    let mut selftest_13: bool = false;
    let mut kv_bench: bool = false;
    let mut draft_path: Option<String> = None;
    let mut kv_dir: Option<PathBuf> = None;
    let mut spec_parity: bool = false;
    let mut bench_think: bool = false;
    let mut serve_mode: bool = false;
    let mut swarm_demo: bool = false;
    let mut swarm_private_bench: bool = false;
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
            "--selftest-12" => { selftest_12 = true; }
            "--selftest-13" => { selftest_13 = true; }
            "--kv-bench" => { kv_bench = true; }
            "--kv-dir" => { i += 1; kv_dir = Some(PathBuf::from(&args[i])); }
            "--spec-parity" => { spec_parity = true; }
            "--bench-think" => { bench_think = true; }
            "--swarm-demo" => { swarm_demo = true; }
            "--swarm-private-bench" => { swarm_private_bench = true; }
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
    if selftest || selftest_12 || selftest_13 {
        let mut df = draft_path.map(|dp| {
            let d = DFlash2::load(&dp, eng.n_vocab, Some(&eng.gpu)).expect("load dflash2");
            assert_eq!(d.target_layers.as_slice(), &engine::DFLASH_TAPS, "DFlash2 target_layers mismatch");
            d
        });
        if selftest_12 {
            let mut d = df.expect("--selftest-12 requires --draft");
            run_selftest_12_gearshift(&mut eng, &mut d);
        } else if selftest_13 {
            run_selftest_13_kv_snapshots(&mut eng, &mut df);
        } else {
            run_selftest(&mut eng, &mut df);
        }
        return;
    }
    if kv_bench {
        let mut df = draft_path.map(|dp| {
            let d = DFlash2::load(&dp, eng.n_vocab, Some(&eng.gpu)).expect("load dflash2");
            assert_eq!(d.target_layers.as_slice(), &engine::DFLASH_TAPS, "DFlash2 target_layers mismatch");
            d
        });
        run_kv_bench(&mut eng, &mut df);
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
    if swarm_private_bench {
        run_swarm_private_bench(&mut eng);
        return;
    }
    if serve_mode {
        let df = draft_path.map(|dp| {
            let d = DFlash2::load(&dp, eng.n_vocab, Some(&eng.gpu)).expect("load dflash2");
            assert_eq!(d.target_layers.as_slice(), &engine::DFLASH_TAPS, "DFlash2 target_layers mismatch");
            d
        });
        server::serve(&mut eng, df, port, think_alpha, kv_dir);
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
    assert!(a.iter().chain(b.iter()).all(|x| x.is_finite()), "Non-finite value in parity comparison");
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn run_selftest(eng: &mut MuseEngine, df: &mut Option<DFlash2>) {
    assert!(eng.max_ctx >= 4900, "--selftest requires -c >= 4900 (got {})", eng.max_ctx);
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

    // 7. Single-Worker (m == 1) Split-K Hydragen vs Serial Swarm parity at pos=2600 (eliminates m==1 tail straggler penalty!)
    let mut sw_m1_ser = eng.init_swarm(4, 16);
    eng.forward_swarm_step_slots(&mut sw_m1_ser, &[2], &[3333], Some(false));
    let m1_ser = sw_m1_ser.logits_slot(0).to_vec();
    let mut sw_m1_hyd = eng.init_swarm(4, 16);
    eng.forward_swarm_step_slots(&mut sw_m1_hyd, &[2], &[3333], Some(true));
    let m1_diff = max_abs_diff(&m1_ser, sw_m1_hyd.logits_slot(0));
    assert_eq!(argmax_vec(&m1_ser), sw_m1_hyd.argmax_worker(0).0, "m=1 Hydragen argmax mismatch (diff={m1_diff})");
    assert!(m1_diff < 1.5e-2, "m=1 Hydragen vs serial diff too high: {m1_diff}");
    println!("[PASS] 7. m=1 Split-K Hydragen vs Serial Swarm (pos=2600): max_diff={m1_diff:.6}");

    // 8. Chunked M<=64 Suffix Prefill + Heterogeneous worker_steps[64] + try_grow_swarm (> SWA=2048!)
    //    AND fully-masked SWA pair (`[1, 3]` at steps 2101 & 2151 where min_start > prefix_len -> span_k == 0!)
    eng.reset();
    let pre_het: Vec<u32> = (0..2500usize).map(|k| if k == 0 { 200000 } else { (450 + (k * 31) % 7000) as u32 }).collect();
    eng.prefill(&pre_het, 64);
    let mut base_ckpt = engine::MusePromptCheckpoint::default();
    eng.save_checkpoint(&mut base_ckpt);
    let sufs: Vec<Vec<u32>> = vec![
        vec![],
        (0..2100usize).map(|k| 1100 + (k % 5000) as u32).collect(),
        (0..130usize).map(|k| 2100 + (k * 3) as u32).collect(),
        (0..2150usize).map(|k| 3100 + (k % 5000) as u32).collect(),
    ];
    let dec0: [u32; 4] = [4401, 4402, 4403, 4404];
    let dec1: [u32; 2] = [5501, 5503]; // fully-masked SWA pair [1, 3] past SWA=2048!
    let mut sw_het = eng.init_swarm(4, 2400);
    for w in 0..4 {
        if !sufs[w].is_empty() {
            let _ = eng.prefill_swarm_suffix(&mut sw_het, w, &sufs[w], &base_ckpt).expect("prefill_swarm_suffix");
        }
    }
    assert!(sw_het.global_cap >= 2150, "expected try_grow_swarm beyond SWA=2048");
    eng.restore_checkpoint(&base_ckpt);
    // Dispatch in `[0, 2, 1, 3]` order so pair 0 `(0, 2)` has `prefix_span > 0` (`use_hydragen = true`)
    // AND pair 1 `(1, 3)` has `min_start > prefix_len` (`span_k == 0`) INSIDE `k_sdpa_gqa_splitk`!
    let slots0: [u32; 4] = [0, 2, 1, 3];
    let toks0: [u32; 4] = [dec0[0], dec0[2], dec0[1], dec0[3]];
    eng.forward_swarm_step_slots(&mut sw_het, &slots0, &toks0, Some(true));
    let mut het_d0: Vec<Vec<f32>> = vec![Vec::new(); 4];
    for (j, &w) in slots0.iter().enumerate() {
        het_d0[w as usize] = sw_het.logits_slot(j).to_vec();
    }
    eng.forward_swarm_step_slots(&mut sw_het, &[1, 3], &dec1, Some(true));
    let het_d1: Vec<Vec<f32>> = (0..2).map(|j| sw_het.logits_slot(j).to_vec()).collect();

    let mut max_het_diff = 0.0f32;
    for w in 0..4 {
        eng.reset();
        let mut full = pre_het.clone();
        full.extend_from_slice(&sufs[w]);
        full.push(dec0[w]);
        eng.prefill(&full, 64);
        let d = max_abs_diff(eng.logits(), &het_d0[w]);
        max_het_diff = max_het_diff.max(d);
        assert_eq!(eng.argmax().0, argmax_vec(&het_d0[w]), "het step0 argmax mismatch w={w} (diff={d})");
        if w == 1 || w == 3 {
            let idx = if w == 1 { 0 } else { 1 };
            eng.forward_token(dec1[idx], true);
            let d2 = max_abs_diff(eng.logits(), &het_d1[idx]);
            max_het_diff = max_het_diff.max(d2);
            assert_eq!(eng.argmax().0, argmax_vec(&het_d1[idx]), "het step1 argmax mismatch w={w} (diff={d2})");
        }
    }
    assert!(max_het_diff < 5e-2, "Chunked suffix prefill + heterogeneous steps diff too high: {max_het_diff}");
    println!("[PASS] 8. Chunked Suffix Prefill + Heterogeneous worker_steps[64] + Growth >2048 + Masked SWA Pair (pos=2500, lens=[0,2100,130,2150]): max_diff={max_het_diff:.6}");

    // 9. Private-Tail GQA-16 Split-K (`k_sdpa_swarm_tail_splitk`) parity:
    //    - Short unsplit prefix (pos=50 < 256 -> n_splits=0, n_tail_splits>0!) with heterogeneous tails [0, 300, 1025, 2200]
    //    - AND forces `try_grow_swarm` while multiple populated unequal tails already exist!
    eng.reset();
    let pre_short: Vec<u32> = (0..50usize).map(|k| if k == 0 { 200000 } else { (600 + (k * 29) % 5000) as u32 }).collect();
    eng.prefill(&pre_short, 64);
    let mut short_ckpt = engine::MusePromptCheckpoint::default();
    eng.save_checkpoint(&mut short_ckpt);
    let sufs9: Vec<Vec<u32>> = vec![
        vec![],
        (0..300usize).map(|k| 1200 + (k * 3) as u32).collect(),
        (0..1025usize).map(|k| 2200 + (k * 5) as u32).collect(),
        (0..2200usize).map(|k| 3200 + (k * 7) as u32).collect(),
    ];
    let dec9: [u32; 4] = [6101, 6102, 6103, 6104];
    // Populate w=1 (300) and w=2 (1025) BEFORE w=3 (2200) triggers try_grow_swarm (>2048)!
    let mut sw9_ser = eng.init_swarm(4, 2400);
    let mut sw9_sp  = eng.init_swarm(4, 2400);
    for w in 0..4 {
        if !sufs9[w].is_empty() {
            let _ = eng.prefill_swarm_suffix(&mut sw9_ser, w, &sufs9[w], &short_ckpt).expect("sw9_ser suffix");
            let _ = eng.prefill_swarm_suffix(&mut sw9_sp, w, &sufs9[w], &short_ckpt).expect("sw9_sp suffix");
        }
    }
    eng.restore_checkpoint(&short_ckpt);
    eng.forward_swarm_step_slots(&mut sw9_ser, &[0, 1, 2, 3], &dec9, Some(false));
    eng.forward_swarm_step_slots(&mut sw9_sp,  &[0, 1, 2, 3], &dec9, None); // auto: n_splits=0 (prefix=50<256), n_tail_splits>0!
    let sw9_sp_logits: Vec<Vec<f32>> = (0..4).map(|w| sw9_sp.logits_slot(w).to_vec()).collect();
    let sw9_ser_logits: Vec<Vec<f32>> = (0..4).map(|w| sw9_ser.logits_slot(w).to_vec()).collect();
    let mut max_t9_diff = 0.0f32;
    let mut max_t9_full_diff = 0.0f32;
    for w in 0..4 {
        let d = max_abs_diff(&sw9_ser_logits[w], &sw9_sp_logits[w]);
        max_t9_diff = max_t9_diff.max(d);
        assert_eq!(argmax_vec(&sw9_ser_logits[w]), argmax_vec(&sw9_sp_logits[w]), "tail splitk vs ser argmax mismatch w={w} (diff={d})");

        // Independent full-prefill reference (catches any shared growth-copy bug!)
        eng.reset();
        let mut full = pre_short.clone();
        full.extend_from_slice(&sufs9[w]);
        full.push(dec9[w]);
        eng.prefill(&full, 64);
        let df = max_abs_diff(eng.logits(), &sw9_sp_logits[w]);
        max_t9_full_diff = max_t9_full_diff.max(df);
        assert_eq!(eng.argmax().0, argmax_vec(&sw9_sp_logits[w]), "tail splitk vs full-prefill argmax mismatch w={w} (diff={df})");
    }
    assert!(max_t9_diff < 2.5e-2 && max_t9_full_diff < 5e-2, "Private-Tail Split-K diff too high: ser={max_t9_diff}, full={max_t9_full_diff}");
    println!("[PASS] 9. Private-Tail GQA-16 Split-K + Multi-Tail Growth (pos=50, lens=[0,300,1025,2200]): ser_diff={max_t9_diff:.6}, full_diff={max_t9_full_diff:.6}");

    // 10. Resumable Multi-Turn `append_swarm_tokens` + Pause/Rejoin + SWA Wrap + Slot Recycling Parity
    eng.reset();
    let pre10: Vec<u32> = (0..2500usize).map(|k| if k == 0 { 200000 } else { (700 + (k * 43) % 6000) as u32 }).collect();
    eng.prefill(&pre10, 64);
    let mut ckpt10 = engine::MusePromptCheckpoint::default();
    eng.save_checkpoint(&mut ckpt10);
    let mut sw10 = eng.init_swarm(3, 4096);
    let mut hist: Vec<Vec<u32>> = vec![Vec::new(); 3];

    // Turn 1: initial heterogeneous appends [1, 65, 2100] (crosses MAX_BATCH=64, SWA_CAP=2560, and try_grow_swarm!)
    let t1_app: [Vec<u32>; 3] = [
        vec![8101],
        (0..65usize).map(|k| 8200 + (k * 3) as u32).collect(),
        (0..2100usize).map(|k| 8300 + (k % 4000) as u32).collect(),
    ];
    for w in 0..3 {
        let _ = eng.append_swarm_tokens(&mut sw10, w, &t1_app[w], &ckpt10).expect("t1 append");
        hist[w].extend_from_slice(&t1_app[w]);
    }
    // Decode 3 steps on all 3 slots
    for step in 0..3u32 {
        let toks = [9001 + step, 9011 + step, 9021 + step];
        eng.forward_swarm_step_slots(&mut sw10, &[0, 1, 2], &toks, None);
        for w in 0..3 { hist[w].push(toks[w]); }
    }
    // Turn 2: Worker 0 pauses (skips BOTH append AND a `[1, 2]` decode turn!); Workers 1 & 2 get multi-turn
    // tool-result appends [512, 130] (cur_step > 0, wrapping SWA!), verify returned append logits, decode `[1, 2]`,
    // then Worker 0 rejoins in reordered batch `[2, 0, 1]`!
    let t2_w1: Vec<u32> = (0..512usize).map(|k| 9100 + (k * 5) as u32).collect();
    let t2_w2: Vec<u32> = (0..130usize).map(|k| 9500 + (k * 7) as u32).collect();
    let app_l1 = eng.append_swarm_tokens(&mut sw10, 1, &t2_w1, &ckpt10).expect("t2 w1 append");
    hist[1].extend_from_slice(&t2_w1);
    let hist1_after_app = hist[1].clone();
    let app_l2 = eng.append_swarm_tokens(&mut sw10, 2, &t2_w2, &ckpt10).expect("t2 w2 append");
    hist[2].extend_from_slice(&t2_w2);
    let hist2_after_app = hist[2].clone();
    // Genuine pause decode: ONLY `[1, 2]` decode while slot 0 stays paused!
    eng.forward_swarm_step_slots(&mut sw10, &[1, 2], &[9701, 9702], None);
    hist[1].push(9701);
    hist[2].push(9702);
    // Rejoin decode: paused Worker 0 rejoins in reordered `[2, 0, 1]` batch!
    for step in 0..2u32 {
        let order: [u32; 3] = [2, 0, 1];
        let toks: [u32; 3] = [9801 + step, 9811 + step, 9821 + step];
        eng.forward_swarm_step_slots(&mut sw10, &order, &toks, None);
        for (bi, &w_u32) in order.iter().enumerate() {
            let w = w_u32 as usize;
            hist[w].push(toks[bi]);
        }
    }
    // Slot recycling + surviving-slot isolation: drop slot 2, reuse with 70-token sentinel, then decode ALL `[0, 1, 2]`!
    sw10.worker_steps[2] = 0;
    let rec_seq: Vec<u32> = (0..70usize).map(|k| 10100 + (k * 11) as u32).collect();
    let _ = eng.append_swarm_tokens(&mut sw10, 2, &rec_seq, &ckpt10).expect("recycled append");
    eng.forward_swarm_step_slots(&mut sw10, &[0, 1, 2], &[10997, 10998, 10999], None);
    hist[0].push(10997);
    hist[1].push(10998);
    let final_l0 = sw10.logits_slot(0).to_vec();
    let final_l1 = sw10.logits_slot(1).to_vec();
    let rec_logits = sw10.logits_slot(2).to_vec();

    // Independent from-scratch full-prefill parity for: append logits (w1, w2), surviving workers (w0, w1) post-recycle, and recycled slot 2!
    let mut max_t10_diff = 0.0f32;
    for (tag, seq, got) in [
        ("t2_app_w1", &hist1_after_app, &app_l1),
        ("t2_app_w2", &hist2_after_app, &app_l2),
        ("surv_w0", &hist[0], &final_l0),
        ("surv_w1", &hist[1], &final_l1),
    ] {
        eng.reset();
        let mut full = pre10.clone();
        full.extend_from_slice(seq);
        eng.prefill(&full, 64);
        let d = max_abs_diff(eng.logits(), got);
        max_t10_diff = max_t10_diff.max(d);
        assert_eq!(eng.argmax().0, argmax_vec(got), "selftest10 argmax mismatch {tag} (diff={d})");
    }
    eng.reset();
    let mut full_rec = pre10.clone();
    full_rec.extend_from_slice(&rec_seq);
    full_rec.push(10999);
    eng.prefill(&full_rec, 64);
    let d_rec = max_abs_diff(eng.logits(), &rec_logits);
    max_t10_diff = max_t10_diff.max(d_rec);
    assert_eq!(eng.argmax().0, argmax_vec(&rec_logits), "selftest10 recycled argmax mismatch (diff={d_rec})");
    assert!(max_t10_diff < 5e-2, "Resumable multi-turn append parity diff too high: {max_t10_diff}");
    println!("[PASS] 10. Resumable Multi-Turn append_swarm_tokens + Pause/Rejoin + SWA Wrap + Slot Recycle: max_diff={max_t10_diff:.6}");

    // 11. Dynamic self.kv_buf growth across INITIAL_GLOBAL_KV_CAP (8192 -> 16384), shrink + checkpoint preservation,
    //     AND incremental 8K try_grow_swarm past 16384 (16384 -> 24576, NOT 32768)!
    eng.reset();
    assert!(eng.try_shrink_kv_to(1), "shrink to initial cap failed");
    assert_eq!(eng.global_kv_cap, engine::INITIAL_GLOBAL_KV_CAP, "expected initial 8K cap");
    let seed11: Vec<u32> = (0..engine::SWA_CAP).map(|k| if k == 0 { 200000 } else { (800 + (k * 53) % 7000) as u32 }).collect();
    let blk60: Vec<u32> = (0..60usize).map(|k| 3100 + k as u32).collect();
    let blk20: Vec<u32> = (0..20usize).map(|k| 4100 + k as u32).collect();
    let tok11: u32 = 5123;

    // Path A: grows mid-stream across 8192 inside forward_batch (`8120 -> 8180 -> 8200`)
    eng.prefill(&seed11, 64);
    eng.tile_kv_to(8120);
    assert_eq!(eng.global_kv_cap, 8192, "expected cap still 8192 at pos=8120");
    eng.forward_batch(&blk60, 0, false);
    assert_eq!(eng.global_kv_cap, 8192, "expected cap still 8192 at pos=8180");
    eng.forward_batch(&blk20, 0, false);
    assert_eq!(eng.global_kv_cap, 16384, "expected dynamic growth 8192 -> 16384 at pos=8200");
    eng.forward_token(tok11, true);
    let logits_grown = eng.logits().to_vec();

    // Path B: pre-allocated at 16384 (no mid-stream resize)
    eng.reset();
    assert!(eng.try_grow_kv(16384));
    eng.prefill(&seed11, 64);
    eng.tile_kv_to(8120);
    eng.forward_batch(&blk60, 0, false);
    eng.forward_batch(&blk20, 0, false);
    eng.forward_token(tok11, true);
    let logits_prealloc = eng.logits().to_vec();
    let d_grow = max_abs_diff(&logits_grown, &logits_prealloc);
    assert_eq!(argmax_vec(&logits_grown), argmax_vec(&logits_prealloc), "dynkv growth argmax mismatch (diff={d_grow})");
    assert!(d_grow < 1e-4, "dynkv mid-stream growth diff too high: {d_grow}");

    // Shrink + genuine SWA-evicting checkpoint restore parity (16384 -> 8192 while live pos=3000,
    // then overwrite 600 tokens > 512 slack so SWA ring history needed by pos=3000 is genuinely evicted!)
    let pre11: Vec<u32> = (0..3000usize).map(|k| if k == 0 { 200000 } else { (900 + (k * 61) % 6000) as u32 }).collect();
    let overwrite600: Vec<u32> = (0..600usize).map(|k| 6000 + (k * 13) as u32).collect();
    eng.reset();
    assert_eq!(eng.global_kv_cap, 16384);
    eng.prefill(&pre11, 64);
    let mut ckpt11 = engine::MusePromptCheckpoint::default();
    eng.save_checkpoint(&mut ckpt11);
    assert!(eng.try_shrink_kv_to(3000), "shrink 16384 -> 8192 failed");
    assert_eq!(eng.global_kv_cap, 8192, "expected cap shrunk back to 8192");
    eng.forward_token(tok11, true);
    let logits_shrunk = eng.logits().to_vec();
    eng.prefill(&overwrite600, 64); // evicts SWA ring positions required by pos=3000!
    assert!(!eng.can_rewind(3000), "expected SWA ring eviction after +601 tokens");
    eng.restore_checkpoint(&ckpt11);
    eng.forward_token(tok11, true);
    let logits_restored = eng.logits().to_vec();
    eng.reset();
    eng.prefill(&pre11, 64);
    eng.forward_token(tok11, true);
    let logits_clean11 = eng.logits().to_vec();
    let d_shrink = max_abs_diff(&logits_clean11, &logits_shrunk).max(max_abs_diff(&logits_clean11, &logits_restored));
    assert_eq!(argmax_vec(&logits_clean11), argmax_vec(&logits_shrunk), "dynkv shrink argmax mismatch");
    assert_eq!(argmax_vec(&logits_clean11), argmax_vec(&logits_restored), "dynkv ckpt restore argmax mismatch");
    assert!(d_shrink < 1e-4, "dynkv shrink/restore diff too high: {d_shrink}");

    // Populated unequal tails + unaligned 16383 -> 16384 -> 24576 swarm growth parity (NO doubling cliff to 32766!)
    eng.reset();
    eng.prefill(&pre11, 64);
    let mut ckpt_sw11 = engine::MusePromptCheckpoint::default();
    eng.save_checkpoint(&mut ckpt_sw11);
    let mut sw11 = eng.init_swarm(2, 65536);
    let tail0: Vec<u32> = (0..50usize).map(|k| 7100 + k as u32).collect();
    let tail1: Vec<u32> = (0..210usize).map(|k| 7500 + (k * 3) as u32).collect();
    let _ = eng.append_swarm_tokens(&mut sw11, 0, &tail0, &ckpt_sw11).expect("sw11 tail0");
    let _ = eng.append_swarm_tokens(&mut sw11, 1, &tail1, &ckpt_sw11).expect("sw11 tail1");
    assert!(eng.try_grow_swarm(&mut sw11, 16382));
    assert_eq!(sw11.global_cap, 16383, "expected unaligned cap 16383");
    assert!(eng.try_grow_swarm(&mut sw11, 16383));
    assert_eq!(sw11.global_cap, 16384, "expected clamp to 16384 (not 32766!), got {}", sw11.global_cap);
    assert!(eng.try_grow_swarm(&mut sw11, 16384));
    assert_eq!(sw11.global_cap, 24576, "expected 8K linear step 16384 -> 24576, got {}", sw11.global_cap);
    eng.forward_swarm_step_slots(&mut sw11, &[0, 1], &[8801, 8802], None);
    let sw11_l0 = sw11.logits_slot(0).to_vec();
    let sw11_l1 = sw11.logits_slot(1).to_vec();
    let mut d_sw11 = 0.0f32;
    for (tail, dec, got, tag) in [(&tail0, 8801u32, &sw11_l0, "w0"), (&tail1, 8802u32, &sw11_l1, "w1")] {
        eng.reset();
        let mut full = pre11.clone();
        full.extend_from_slice(tail);
        full.push(dec);
        eng.prefill(&full, 64);
        let d = max_abs_diff(eng.logits(), got);
        d_sw11 = d_sw11.max(d);
        assert_eq!(eng.argmax().0, argmax_vec(got), "sw11 populated resize argmax mismatch {tag} (diff={d})");
    }
    assert!(d_sw11 < 5e-2, "sw11 populated resize diff too high: {d_sw11}");
    println!("[PASS] 11. Dynamic KV Growth (8K->16K), Shrink+SWA-Evict Ckpt (16K->8K), & Unaligned 8K Populated Swarm (16383->16384->24576): grow={d_grow:.6}, shrink={d_shrink:.6}, sw={d_sw11:.6}");

    if let Some(d) = df.as_mut() {
        run_selftest_12_gearshift(eng, d);
    } else {
        println!("[SKIP] 12. Dynamic B=1 DFlash-2 Gear-Shift (pass --draft <dflash.gguf> to run Selftest #12)");
    }
    run_selftest_13_kv_snapshots(eng, df);
    println!("ALL SELFTESTS PASSED!");
}

fn run_selftest_12_gearshift(eng: &mut MuseEngine, df: &mut DFlash2) {
    use dflash2::DraftCheckpoint;
    use engine::MusePromptCheckpoint;
    use server::{run_b1_dflash_tail, sample_logits, target_dist, Rng, TOK_EOS, TOK_EOT, TOK_MSG, TOK_START};

    // Helper: prefill engine + draft and save both checkpoints at `prefix`.
    let sync_both = |eng: &mut MuseEngine,
                     df: &mut DFlash2,
                     prefix: &[u32]|
     -> (MusePromptCheckpoint, DraftCheckpoint, Vec<f32>) {
        eng.reset();
        df.reset();
        let _ = eng.try_shrink_kv_to(prefix.len());
        assert!(eng.try_grow_kv(prefix.len()), "selftest12 prefix kv grow failed");
        let inject_start = prefix.len().saturating_sub(df.swa_cap);
        let mut off = 0usize;
        while off < prefix.len() {
            let end = (off + engine::MAX_BATCH).min(prefix.len());
            let is_last = end == prefix.len();
            let need_inj = end > inject_start;
            let p0 = eng.pos;
            eng.forward_batch(&prefix[off..end], u8::from(is_last), need_inj);
            if need_inj {
                df.inject(&eng.tap_buf, p0, end - off);
            } else {
                df.skip_prefill(end - off);
            }
            off = end;
        }
        let logits = eng.logits().to_vec();
        let mut e_ckpt = MusePromptCheckpoint::default();
        let mut d_ckpt = DraftCheckpoint::default();
        assert!(eng.try_save_checkpoint(&mut e_ckpt), "selftest12 save eng ckpt");
        assert!(df.try_save_checkpoint(&mut d_ckpt), "selftest12 save df ckpt");
        (e_ckpt, d_ckpt, logits)
    };

    // (1) Cold draft isolation: poison prior draft KV with two distinct histories, then verify
    //     reset() + skip_prefill() produces IDENTICAL finite draft trees at history lengths 0, 1, 63, 64!
    {
        let poison_a: Vec<u32> = (0..128usize).map(|k| if k == 0 { 200000 } else { 700 + k as u32 }).collect();
        let poison_b: Vec<u32> = (0..128usize).map(|k| if k == 0 { 200000 } else { 4200 + (k * 7) as u32 }).collect();
        let tail64: Vec<u32> = (0..64usize).map(|k| 1500 + (k * 11) as u32).collect();
        for &hist_len in &[0usize, 1, 63, 64] {
            let mut results: Vec<(Vec<u32>, [u32; 16], [u32; 16])> = Vec::new();
            for poison in [&poison_a, &poison_b] {
                eng.reset();
                df.reset();
                eng.forward_batch(&poison[..64], 0, true);
                df.inject(&eng.tap_buf, 0, 64);
                eng.forward_batch(&poison[64..128], 0, true);
                df.inject(&eng.tap_buf, 64, 64);

                eng.reset();
                df.reset();
                let base_p = 256usize;
                let base_toks: Vec<u32> = (0..base_p).map(|k| if k == 0 { 200000 } else { 900 + (k % 500) as u32 }).collect();
                eng.prefill(&base_toks, 64);
                df.skip_prefill(base_p);
                if hist_len > 0 {
                    eng.forward_batch(&tail64[..hist_len], 0, true);
                    df.inject(&eng.tap_buf, base_p, hist_len);
                }
                let t = df.draft_tree(&eng.w_buf, eng.emb, eng.out_w, 1234, base_p + hist_len);
                assert_eq!(t.toks.len(), df.block_size);
                assert!(t.toks.iter().all(|&id| (id as usize) < eng.n_vocab), "cold draft out-of-vocab token");
                results.push((t.toks, t.depth, t.mask));
            }
            assert_eq!(results[0], results[1], "selftest12 cold draft poisoned at hist_len={hist_len}");
        }
        println!("  [12.1] cold draft poisoning (hist=0,1,63,64): PASS");
    }

    // (2) SWA simultaneous dual-ring wrap (`P = 3584, C = 4091` -> crosses BOTH engine 2560 & swarm 2048 after 5 toks!)
    let d_swa_wrap = {
        let p_len = 3584usize;
        let c_len = 4091usize;
        let pre: Vec<u32> = (0..p_len).map(|k| if k == 0 { 200000 } else { (600 + (k * 37) % 6000) as u32 }).collect();
        let tail: Vec<u32> = (0..c_len).map(|k| (2000 + (k * 53) % 7000) as u32).collect();
        let (e_ckpt, d_ckpt, _) = sync_both(eng, df, &pre);
        let mut sw = eng.init_swarm(2, c_len + 128);
        let init_logits = eng.append_swarm_tokens(&mut sw, 0, &tail, &e_ckpt).expect("swa wrap append");
        assert_eq!(sw.worker_steps[0], c_len);

        let mut rng = Rng::new(77);
        let first = argmax_vec(&init_logits);
        let mut pending = first;
        let mut gen = vec![first];
        let mut committed = tail.clone();
        let gs = run_b1_dflash_tail(
            eng, df, &mut sw, 0, &e_ckpt, &d_ckpt,
            &mut pending, &mut gen, Some(&mut committed),
            1 + 16, true, 0.0, 64, 0.95, 0.05, &[TOK_EOS, TOK_EOT], &mut rng,
        );
        assert_eq!(gs.finish_reason, Some("length"));
        assert_eq!(gs.b1_tail_tokens, 16);
        assert_eq!(gs.lenient_hits, 0);
        assert_eq!(sw.worker_steps[0], c_len + 16);
        assert_eq!(committed.len(), sw.worker_steps[0]);
        assert_eq!(eng.pos, p_len);
        assert_eq!(df.injected_pos, p_len);

        // Step one more bare swarm token on slot 0 and compare against clean from-scratch full prefill!
        let probe_tok = 4321u32;
        eng.forward_swarm_step_slots(&mut sw, &[0], &[probe_tok], None);
        let got_l = sw.logits_slot(0).to_vec();

        eng.reset();
        let mut full = pre.clone();
        full.extend_from_slice(&committed);
        full.push(probe_tok);
        eng.prefill(&full, 64);
        let d = max_abs_diff(eng.logits(), &got_l);
        assert_eq!(eng.argmax().0, argmax_vec(&got_l), "selftest12 swa wrap argmax mismatch (diff={d})");
        assert!(d < 5e-2, "selftest12 swa wrap diff too high: {d}");
        println!("  [12.2] dual-ring SWA wrap (P=3584, C=4091): PASS (diff={d:.5})");
        d
    };

    // (3) Terminal boundaries (root stop, accepted-child stop, leaf/mismatch stop + rem budgets 0,1,2,15,16,17)
    //     Verify exact RNG consumption (zero surplus draws!) and final-token non-commitment!
    {
        let pre: Vec<u32> = (0..128usize).map(|k| if k == 0 { 200000 } else { (1000 + (k * 29) % 4000) as u32 }).collect();
        let tail: Vec<u32> = (0..20usize).map(|k| 3000 + k as u32).collect();
        let (e_ckpt, d_ckpt, _) = sync_both(eng, df, &pre);

        // Budgets rem in {0, 1, 2, 15, 16, 17} at temp=0.6
        for &rem in &[0usize, 1, 2, 15, 16, 17] {
            let mut sw = eng.init_swarm(2, 256);
            let l0 = eng.append_swarm_tokens(&mut sw, 0, &tail, &e_ckpt).expect("term append");
            let mut rng = Rng::new(12345 + rem as u64);
            let first = sample_logits(&l0, 0.6, 64, 0.95, 0.05, &mut rng);
            let mut ref_rng = Rng::new(12345 + rem as u64);
            let _ = sample_logits(&l0, 0.6, 64, 0.95, 0.05, &mut ref_rng);
            for _ in 0..rem { let _ = ref_rng.next_f64(); }

            let mut pending = first;
            let mut gen = vec![first];
            let mut committed = tail.clone();
            let gs = run_b1_dflash_tail(
                eng, df, &mut sw, 0, &e_ckpt, &d_ckpt,
                &mut pending, &mut gen, Some(&mut committed),
                1 + rem, true, 0.6, 64, 0.95, 0.05, &[], &mut rng,
            );
            assert_eq!(gs.finish_reason, Some("length"), "rem={rem} finish_reason");
            assert_eq!(gs.b1_tail_tokens, rem, "rem={rem} emitted");
            assert_eq!(gen.len(), 1 + rem, "rem={rem} gen len");
            assert_eq!(sw.worker_steps[0], tail.len() + rem, "rem={rem} worker_steps");
            assert_eq!(committed.len(), sw.worker_steps[0], "rem={rem} committed len");
            assert_eq!(rng.next_f64().to_bits(), ref_rng.next_f64().to_bits(), "rem={rem} RNG drift (surplus draws!)");
        }

        // Verified tree-boundary stop tests (stochastic temp=0.6) on a real tokenized prose prompt:
        // Probe up to 12 rounds so DFlash-2 warms up from cold skip_prefill and independently captures
        // a fresh root stop (always at idx 0), a fresh accepted-child stop, and a fresh leaf/mismatch stop!
        {
            let tok_b = tokenizer::Tokenizer::load(&eng.gguf);
            let mut pre_b = vec![200000u32, TOK_START];
            pre_b.extend(tok_b.encode("user", false));
            pre_b.push(TOK_MSG);
            pre_b.extend(tok_b.encode("Explain how merge sort achieves O(n log n) time complexity step by step in concise technical English.", false));
            pre_b.push(TOK_EOT);
            pre_b.push(TOK_START);
            pre_b.extend(tok_b.encode("assistant", false));
            pre_b.push(TOK_MSG);
            let tail_b = tok_b.encode("Merge sort is a classic divide-and-conquer sorting algorithm that recursively splits an array into two halves,", false);
            let (e_ckpt_b, d_ckpt_b, _) = sync_both(eng, df, &pre_b);
            let mut sw_p = eng.init_swarm(2, 512);
            let l0 = eng.append_swarm_tokens(&mut sw_p, 0, &tail_b, &e_ckpt_b).expect("stop probe append");
            let mut found_case: Option<(u64, u32, Vec<u32>, usize, usize, usize)> = None; // (seed, first, all_emitted, root_abs, child_abs, leaf_abs)
            for cand_seed in 100u64..115 {
                let mut rng_p = Rng::new(cand_seed);
                let first = sample_logits(&l0, 0.6, 64, 0.95, 0.05, &mut rng_p);
                assert!(eng.stage_swarm_slot_in(&sw_p, 0, &e_ckpt_b, df.block_size));
                df.reset();
                df.skip_prefill(pre_b.len() + tail_b.len());
                let mut pending = first;
                let mut all_emitted: Vec<u32> = Vec::new();
                let mut root_abs: Option<usize> = None;
                let mut child_abs: Option<usize> = None;
                let mut leaf_abs: Option<usize> = None;
                for _round in 0..12 {
                    let p0 = eng.pos;
                    let tree = df.draft_tree(&eng.w_buf, eng.emb, eng.out_w, pending, p0);
                    eng.forward_batch_tree(&tree.toks, &tree.depth, &tree.mask, 2, true);
                    let r_start = all_emitted.len();
                    let mut commit_path = vec![0usize];
                    let mut cur = 0usize;
                    let next_pending = loop {
                        let y = sample_logits(eng.logits_slot(cur), 0.6, 64, 0.95, 0.05, &mut rng_p);
                        all_emitted.push(y);
                        if let Some(&ch) = tree.children[cur].iter().find(|&&c| tree.toks[c] == y) {
                            commit_path.push(ch);
                            cur = ch;
                        } else {
                            break y;
                        }
                    };
                    let r_len = all_emitted.len() - r_start;
                    if root_abs.is_none() && !all_emitted[..r_start].contains(&all_emitted[r_start]) {
                        root_abs = Some(r_start);
                    }
                    if r_len >= 3 && child_abs.is_none() {
                        child_abs = ((r_start + 1)..(all_emitted.len() - 1)).find(|&idx| {
                            !all_emitted[..idx].contains(&all_emitted[idx])
                        });
                    }
                    if r_len >= 2 && leaf_abs.is_none() {
                        let la = all_emitted.len() - 1;
                        if !all_emitted[..la].contains(&all_emitted[la]) {
                            leaf_abs = Some(la);
                        }
                    }
                    if let (Some(ra), Some(ca), Some(la)) = (root_abs, child_abs, leaf_abs) {
                        found_case = Some((cand_seed, first, all_emitted.clone(), ra, ca, la));
                        break;
                    }
                    let cn = commit_path.len();
                    eng.compact_tree_commit(p0, &commit_path);
                    df.inject(&eng.tap_buf, p0, cn);
                    pending = next_pending;
                }
                eng.restore_checkpoint(&e_ckpt_b);
                df.restore_checkpoint(&d_ckpt_b);
                if found_case.is_some() {
                    break;
                }
            }
            let (cand_seed, first, all_emitted, root_abs, child_abs, leaf_abs) =
                found_case.expect("failed to find root/accepted-child/leaf-or-mismatch stop tokens");
            for (label, target_idx) in [("root", root_abs), ("accepted_child", child_abs), ("leaf_or_mismatch", leaf_abs)] {
                let stop_tok = all_emitted[target_idx];
                let expected_emitted = target_idx + 1;
                let mut sw = eng.init_swarm(2, 512);
                let _ = eng.append_swarm_tokens(&mut sw, 0, &tail_b, &e_ckpt_b).expect("stop test append");
                let mut rng_s = Rng::new(cand_seed);
                let first_check = sample_logits(&l0, 0.6, 64, 0.95, 0.05, &mut rng_s);
                assert_eq!(first_check, first);
                let mut ref_rng_s = Rng::new(cand_seed);
                let _ = sample_logits(&l0, 0.6, 64, 0.95, 0.05, &mut ref_rng_s);
                for _ in 0..expected_emitted { let _ = ref_rng_s.next_f64(); }

                let mut p = first;
                let mut g = vec![first];
                let mut committed = tail_b.clone();
                let gs = run_b1_dflash_tail(
                    eng, df, &mut sw, 0, &e_ckpt_b, &d_ckpt_b,
                    &mut p, &mut g, Some(&mut committed),
                    expected_emitted + 24, true, 0.6, 64, 0.95, 0.05, &[stop_tok], &mut rng_s,
                );
                assert_eq!(gs.finish_reason, Some("stop"), "{label} finish_reason");
                assert_eq!(gs.b1_tail_tokens, expected_emitted, "{label} emitted count");
                assert_eq!(&g[1..], &all_emitted[..expected_emitted], "{label} emitted sequence");
                assert_eq!(*g.last().unwrap(), stop_tok, "{label} last tok");
                assert_eq!(sw.worker_steps[0], tail_b.len() + expected_emitted, "{label} worker_steps");
                assert_eq!(committed.len(), sw.worker_steps[0], "{label} committed len");
                let mut expected_comm = tail_b.clone();
                expected_comm.push(first);
                expected_comm.extend_from_slice(&all_emitted[..target_idx]);
                assert_eq!(committed, expected_comm, "{label} exact committed sequence (stop token must stay uncommitted!)");
                assert_eq!(rng_s.next_f64().to_bits(), ref_rng_s.next_f64().to_bits(), "{label} stochastic RNG drift");
            }
            println!(
                "  [12.3] terminal boundaries (budgets 0..17 + root@{root_abs}/child@{child_abs}/leaf@{leaf_abs} stops): PASS"
            );
        }
    }

    // (4) Session continuity (`[5, 2, 7] -> [7] -> [2, 7]` + incremental append + slot 5 recycle)
    let d_sess = {
        let pre: Vec<u32> = (0..300usize).map(|k| if k == 0 { 200000 } else { (800 + (k * 43) % 5000) as u32 }).collect();
        let (e_ckpt, d_ckpt, _) = sync_both(eng, df, &pre);
        let mut sw = eng.init_swarm(8, 1024);
        let mut committed: Vec<Vec<u32>> = vec![Vec::new(); 8];
        let t5: Vec<u32> = (0..18usize).map(|k| 2100 + k as u32).collect();
        let t2: Vec<u32> = (0..35usize).map(|k| 2500 + k as u32).collect();
        let t7: Vec<u32> = (0..27usize).map(|k| 2900 + k as u32).collect();
        let _ = eng.append_swarm_tokens(&mut sw, 5, &t5, &e_ckpt).unwrap();
        let _ = eng.append_swarm_tokens(&mut sw, 2, &t2, &e_ckpt).unwrap();
        let l7 = eng.append_swarm_tokens(&mut sw, 7, &t7, &e_ckpt).unwrap();
        committed[5].extend_from_slice(&t5);
        committed[2].extend_from_slice(&t2);
        committed[7].extend_from_slice(&t7);

        // Multi-slot bare step on [5, 2, 7]
        let step_in = [5001u32, 5002, argmax_vec(&l7)];
        for (&sl, &tk) in [5usize, 2, 7].iter().zip(step_in.iter()) {
            committed[sl].push(tk);
        }
        eng.forward_swarm_step_slots(&mut sw, &[5, 2, 7], &step_in, None);
        let w7_first = argmax_vec(sw.logits_slot(2));

        // Drop to solo [7] -> Gear-Shift!
        let mut pending7 = w7_first;
        let mut gen7 = vec![w7_first];
        let mut rng7 = Rng::new(707);
        let gs = run_b1_dflash_tail(
            eng, df, &mut sw, 7, &e_ckpt, &d_ckpt,
            &mut pending7, &mut gen7, Some(&mut committed[7]),
            1 + 24, true, 0.0, 64, 0.95, 0.05, &[TOK_EOS, TOK_EOT], &mut rng7,
        );
        assert_eq!(gs.finish_reason, Some("length"));
        assert_eq!(sw.worker_steps[7], committed[7].len());
        assert_eq!(sw.worker_steps[2], committed[2].len());
        assert_eq!(sw.worker_steps[5], committed[5].len());

        // Incremental append to slot 7, then rejoin [2, 7], then recycle slot 5!
        let delta7: Vec<u32> = vec![*gen7.last().unwrap(), 6100, 6101, 6102];
        let _ = eng.append_swarm_tokens(&mut sw, 7, &delta7, &e_ckpt).unwrap();
        committed[7].extend_from_slice(&delta7);
        committed[2].push(6200);
        committed[7].push(6201);
        eng.forward_swarm_step_slots(&mut sw, &[2, 7], &[6200, 6201], None);
        let l2_post = sw.logits_slot(0).to_vec();
        let l7_post = sw.logits_slot(1).to_vec();

        // Recycle slot 5
        sw.worker_steps[5] = 0;
        committed[5].clear();
        let rec5: Vec<u32> = (0..12usize).map(|k| 7100 + k as u32).collect();
        let _ = eng.append_swarm_tokens(&mut sw, 5, &rec5, &e_ckpt).unwrap();
        committed[5].extend_from_slice(&rec5);
        committed[5].push(7200);
        eng.forward_swarm_step_slots(&mut sw, &[5], &[7200], None);
        let l5_post = sw.logits_slot(0).to_vec();

        let mut max_d = 0.0f32;
        for (sl, got) in [(2usize, &l2_post), (7usize, &l7_post), (5usize, &l5_post)] {
            assert_eq!(sw.worker_steps[sl], committed[sl].len());
            eng.reset();
            let mut full = pre.clone();
            full.extend_from_slice(&committed[sl]);
            eng.prefill(&full, 64);
            let d = max_abs_diff(eng.logits(), got);
            max_d = max_d.max(d);
            assert_eq!(eng.argmax().0, argmax_vec(got), "selftest12 session slot {sl} argmax mismatch (diff={d})");
        }
        assert!(max_d < 5e-2, "selftest12 session parity diff too high: {max_d}");
        println!("  [12.4] session continuity ([5,2,7]->[7]->[2,7]+recycle): PASS (diff={max_d:.5})");
        max_d
    };

    // (5) Growth 8K->16K inside gear-shift + Injected OOM failures (pre-stage KV OOM AND mid-loop swarm OOM!)
    {
        // 5a & 5b: P=8100, init_tail=80 -> P+C=8180 <= 8192 (still at 8K cap!), P+C+16=8196 crosses 8K->16K!
        let pre8k: Vec<u32> = (0..8100usize).map(|k| if k == 0 { 200000 } else { (900 + (k * 47) % 6000) as u32 }).collect();
        let (e_ckpt, d_ckpt, _) = sync_both(eng, df, &pre8k);
        assert_eq!(eng.global_kv_cap, 8192);
        let mut sw = eng.init_swarm(2, 4096);
        assert_eq!(sw.global_cap, 2048);
        let init_tail: Vec<u32> = (0..80usize).map(|k| 3100 + k as u32).collect();
        let l0 = eng.append_swarm_tokens(&mut sw, 0, &init_tail, &e_ckpt).unwrap();
        assert_eq!(sw.worker_steps[0], 80);
        assert_eq!(eng.global_kv_cap, 8192, "append stayed within 8K cap");

        // 5a) Pre-stage KV OOM -> fallback cleanly with zero mutation and zero RNG draw!
        let mut rng = Rng::new(888);
        let first = sample_logits(&l0, 0.6, 64, 0.95, 0.05, &mut rng);
        let mut ref_rng = Rng::new(888);
        let _ = sample_logits(&l0, 0.6, 64, 0.95, 0.05, &mut ref_rng);

        let mut pending = first;
        let mut gen = vec![first];
        let mut committed = init_tail.clone();
        eng.fail_kv_grow = true;
        let gs_fail0 = run_b1_dflash_tail(
            eng, df, &mut sw, 0, &e_ckpt, &d_ckpt,
            &mut pending, &mut gen, Some(&mut committed),
            1 + 40, true, 0.6, 64, 0.95, 0.05, &[], &mut rng,
        );
        eng.fail_kv_grow = false;
        assert_eq!(gs_fail0.finish_reason, None);
        assert_eq!(gs_fail0.fallback_count, 1);
        assert_eq!(gs_fail0.b1_tail_tokens, 0);
        assert_eq!(sw.worker_steps[0], 80);
        assert_eq!(committed.len(), 80);
        assert_eq!(gen.len(), 1);
        assert_eq!(pending, first);
        assert_eq!(eng.pos, pre8k.len());
        assert_eq!(df.injected_pos, pre8k.len());
        assert_eq!(eng.global_kv_cap, 8192);
        assert_eq!(rng.next_f64().to_bits(), ref_rng.next_f64().to_bits(), "pre-stage OOM RNG drift");

        // 5b) Successful 8K -> 16K dynamic KV growth INSIDE gear-shift!
        let mut rng_g = Rng::new(889);
        let mut p_g = first;
        let mut g_g = vec![first];
        let mut c_g = init_tail.clone();
        let gs_grow = run_b1_dflash_tail(
            eng, df, &mut sw, 0, &e_ckpt, &d_ckpt,
            &mut p_g, &mut g_g, Some(&mut c_g),
            1 + 32, true, 0.6, 64, 0.95, 0.05, &[], &mut rng_g,
        );
        assert_eq!(gs_grow.finish_reason, Some("length"));
        assert_eq!(gs_grow.b1_tail_tokens, 32);
        assert_eq!(eng.global_kv_cap, 16384, "expected 8K->16K growth inside gear-shift");
        assert_eq!(sw.worker_steps[0], 80 + 32);
        assert_eq!(c_g.len(), 80 + 32);
        assert_eq!(eng.pos, pre8k.len());
        assert_eq!(df.injected_pos, pre8k.len());

        // 5c) Mid-loop swarm OOM AFTER >= 1 successful rounds (max_tail=4096 > global_cap=2048!)
        let pre_m: Vec<u32> = (0..300usize).map(|k| if k == 0 { 200000 } else { (1100 + (k * 31) % 5000) as u32 }).collect();
        let (e_ckpt_m, d_ckpt_m, _) = sync_both(eng, df, &pre_m);
        let mut sw_m = eng.init_swarm(2, 4096);
        assert_eq!(sw_m.global_cap, 2048);
        assert!(sw_m.max_tail > sw_m.global_cap);
        let pad_m: Vec<u32> = (0..2028usize).map(|k| 3500 + (k % 300) as u32).collect();
        let l_m = eng.append_swarm_tokens(&mut sw_m, 0, &pad_m, &e_ckpt_m).unwrap();
        assert_eq!(sw_m.worker_steps[0], 2028);
        assert_eq!(sw_m.global_cap, 2048);

        let mut rng_b = Rng::new(999);
        let first_m = sample_logits(&l_m, 0.6, 64, 0.95, 0.05, &mut rng_b);
        let mut ref_rng_b = Rng::new(999);
        let _ = sample_logits(&l_m, 0.6, 64, 0.95, 0.05, &mut ref_rng_b);

        let mut p_b = first_m;
        let mut g_b = vec![first_m];
        let mut c_b = pad_m.clone();
        eng.fail_swarm_grow = true;
        let gs_mid = run_b1_dflash_tail(
            eng, df, &mut sw_m, 0, &e_ckpt_m, &d_ckpt_m,
            &mut p_b, &mut g_b, Some(&mut c_b),
            1 + 40, true, 0.6, 64, 0.95, 0.05, &[], &mut rng_b,
        );
        eng.fail_swarm_grow = false;
        assert_eq!(gs_mid.finish_reason, None, "expected mid-loop swarm OOM fallback");
        assert_eq!(gs_mid.fallback_count, 1);
        assert!(gs_mid.tree_rounds >= 1 && gs_mid.b1_tail_tokens >= 1, "expected >=1 successful round before OOM");
        assert_eq!(sw_m.worker_steps[0], c_b.len());
        assert_eq!(sw_m.worker_steps[0], 2028 + gs_mid.b1_tail_tokens);
        assert_eq!(eng.pos, pre_m.len());
        assert_eq!(df.injected_pos, pre_m.len());
        for _ in 0..gs_mid.b1_tail_tokens { let _ = ref_rng_b.next_f64(); }
        assert_eq!(rng_b.next_f64().to_bits(), ref_rng_b.next_f64().to_bits(), "mid-loop OOM RNG drift");

        // Resume seamlessly in bare swarm after OOM clears and verify parity vs full prefill!
        let next_st = sw_m.worker_steps[0];
        assert!(eng.try_grow_swarm(&mut sw_m, next_st));
        c_b.push(p_b);
        eng.forward_swarm_step_slots(&mut sw_m, &[0], &[p_b], None);
        let got_after_fb = sw_m.logits_slot(0).to_vec();
        eng.reset();
        let mut full = pre_m.clone();
        full.extend_from_slice(&c_b);
        eng.prefill(&full, 64);
        let d_fb = max_abs_diff(eng.logits(), &got_after_fb);
        assert_eq!(eng.argmax().0, argmax_vec(&got_after_fb), "post-OOM bare resume argmax mismatch (diff={d_fb})");
        assert!(d_fb < 5e-2, "post-OOM bare resume diff too high: {d_fb}");
        println!("  [12.5] 8K->16K growth + pre-stage & mid-loop OOM fallback: PASS (post_fb_diff={d_fb:.5})");
    }

    // (6) Long Export (2,600 newly committed tokens in ONE gear-shift > 2,560!) + SWA-evicting Cache Restoration
    //     + Strict Tree Distribution Parity & Real Speedup Gate!
    {
        let tok = tokenizer::Tokenizer::load(&eng.gguf);
        let prompt_txt = "Write a concise step-by-step derivation of the merge sort recurrence T(n) = 2T(n/2) + cn, then list 40 numbered prime numbers with brief one-line factor checks.";
        let mut pre = vec![200000u32, TOK_START];
        pre.extend(tok.encode("user", false));
        pre.push(TOK_MSG);
        pre.extend(tok.encode(prompt_txt, false));
        pre.push(TOK_EOT);
        pre.push(TOK_START);
        pre.extend(tok.encode("assistant", false));
        pre.push(TOK_MSG);
        // Pad prefix past SWA_CAP (3000 tokens) so SWA eviction on >600 overwrite is genuine!
        let mut pre3k = vec![200000u32];
        while pre3k.len() + pre.len() < 3000 {
            pre3k.push(1000 + ((pre3k.len() * 31) % 3000) as u32);
        }
        pre3k.extend_from_slice(&pre[1..]);
        let (e_ckpt, d_ckpt, p_logits) = sync_both(eng, df, &pre3k);
        let first = argmax_vec(&p_logits);

        // 6a) Speedup & greedy parity benchmark on a POPULATED private tail (`start_step = 256` -> exercises
        //     real stage-in blit + cold `df.reset(); df.skip_prefill(P+C)` draft recovery, matching live stragglers!)
        let mut sw_bare = eng.init_swarm(2, 3000);
        let mut init_priv: Vec<u32> = Vec::with_capacity(256);
        let mut cur_init = first;
        for _ in 0..256 {
            init_priv.push(cur_init);
            eng.forward_swarm_step_slots(&mut sw_bare, &[0], &[cur_init], None);
            cur_init = argmax_vec(sw_bare.logits_slot(0));
        }
        let straggler_first = cur_init;
        let mut bare_toks = vec![straggler_first];
        let mut cur_b = straggler_first;
        let t_bare = Instant::now();
        for _ in 0..128 {
            eng.forward_swarm_step_slots(&mut sw_bare, &[0], &[cur_b], None);
            cur_b = argmax_vec(sw_bare.logits_slot(0));
            bare_toks.push(cur_b);
        }
        let bare_tps = 128.0 / t_bare.elapsed().as_secs_f64();

        let mut sw_gs = eng.init_swarm(2, 3000);
        let l_init_gs = eng.append_swarm_tokens(&mut sw_gs, 0, &init_priv, &e_ckpt).unwrap();
        assert_eq!(sw_gs.worker_steps[0], 256);
        let gs_first = argmax_vec(&l_init_gs);
        let mut p_gs = gs_first;
        let mut gs_toks = vec![gs_first];
        let mut gs_comm: Vec<u32> = init_priv.clone();
        let mut rng_s = Rng::new(42);
        let t_gs = Instant::now();
        let gs128 = run_b1_dflash_tail(
            eng, df, &mut sw_gs, 0, &e_ckpt, &d_ckpt,
            &mut p_gs, &mut gs_toks, Some(&mut gs_comm),
            1 + 128, true, 0.0, 64, 0.95, 0.05, &[], &mut rng_s,
        );
        let gs_tps = gs128.b1_tail_tokens as f64 / t_gs.elapsed().as_secs_f64();
        let greedy_matches = bare_toks.iter().zip(gs_toks.iter()).filter(|(a, b)| a == b).count();
        assert_eq!(gs128.lenient_hits, 0);
        assert!(
            gs_tps > bare_tps * 1.5,
            "Simplicity gate failed on populated tail (C=256): strict gear-shift {gs_tps:.1} t/s <= 1.5x bare {bare_tps:.1} t/s"
        );

        // 6b) Direct speculative tree verification logit & filtered distribution parity on identical history!
        let (d_tree_logit, tv_diff) = {
            assert!(eng.stage_swarm_slot_in(&sw_gs, 0, &e_ckpt, df.block_size));
            df.reset();
            df.skip_prefill(eng.pos);
            let tree = df.draft_tree(&eng.w_buf, eng.emb, eng.out_w, p_gs, eng.pos);
            eng.forward_batch_tree(&tree.toks, &tree.depth, &tree.mask, 2, true);
            // Capture tree logits at root (depth 0) AND first child (depth 1, if any)!
            let l_root_tree = eng.logits_slot(0).to_vec();
            let ch_opt = tree.children[0].first().copied();
            let l_child_tree = ch_opt.map(|c| (tree.toks[c], eng.logits_slot(c).to_vec()));
            eng.restore_checkpoint(&e_ckpt);
            df.restore_checkpoint(&d_ckpt);

            let mut max_ld = 0.0f32;
            let mut max_tv = 0.0f32;
            let mut compare = |hist: &[u32], got_l: &[f32], tag: &str| {
                eng.reset();
                eng.prefill(hist, 64);
                let ref_l = eng.logits().to_vec();
                let ld = max_abs_diff(&ref_l, got_l);
                assert_eq!(argmax_vec(&ref_l), argmax_vec(got_l), "tree {tag} argmax mismatch (diff={ld})");
                assert!(ld < 5e-2, "tree {tag} logit diff too high: {ld}");
                let p_ref = target_dist(&ref_l, 0.6, 64, 0.95, 0.05);
                let p_got = target_dist(got_l, 0.6, 64, 0.95, 0.05);
                let mut tv = 0.0f32;
                for &(tid, pv) in &p_ref {
                    let gv = p_got.iter().find(|&&(t, _)| t == tid).map_or(0.0, |&(_, v)| v);
                    tv += (pv - gv).abs();
                }
                for &(tid, gv) in &p_got {
                    if !p_ref.iter().any(|&(t, _)| t == tid) { tv += gv; }
                }
                tv *= 0.5;
                assert!(tv < 2e-2, "tree {tag} filtered distribution TV diff too high: {tv}");
                max_ld = max_ld.max(ld);
                max_tv = max_tv.max(tv);
            };
            let mut h0 = pre3k.clone();
            h0.extend_from_slice(&gs_comm);
            h0.push(p_gs);
            compare(&h0, &l_root_tree, "root");
            if let Some((ch_tok, l_ch)) = l_child_tree {
                h0.push(ch_tok);
                compare(&h0, &l_ch, "child");
            }
            (max_ld, max_tv)
        };

        // 6c) Long single-operation export (> 2,560 NEWLY committed tokens from start_step=0!) + SWA-evicting cache restoration!
        let (e_ckpt3, d_ckpt3, _) = sync_both(eng, df, &pre3k);
        let mut sw_long = eng.init_swarm(2, 4096);
        let mut p_long = first;
        let mut g_long = vec![first];
        let mut c_long: Vec<u32> = Vec::new();
        let mut rng_long = Rng::new(314);
        let gs_long = run_b1_dflash_tail(
            eng, df, &mut sw_long, 0, &e_ckpt3, &d_ckpt3,
            &mut p_long, &mut g_long, Some(&mut c_long),
            1 + 2600, true, 0.0, 64, 0.95, 0.05, &[], &mut rng_long,
        );
        assert_eq!(gs_long.finish_reason, Some("length"));
        assert_eq!(gs_long.b1_tail_tokens, 2600);
        assert_eq!(sw_long.worker_steps[0], 2600);
        assert_eq!(c_long.len(), 2600);
        assert_eq!(eng.pos, pre3k.len());
        assert_eq!(df.injected_pos, pre3k.len());

        // Probe long-exported swarm BEFORE any divergent-prefix mutation of shared prefix KV!
        // First stage exported 2600 KV directly into eng and evaluate p_long (pure export+stage-in roundtrip!),
        // then step sw_long directly with p_long and verify roundtrip parity!
        assert!(eng.stage_swarm_slot_in(&sw_long, 0, &e_ckpt3, 1));
        eng.forward_token(p_long, true);
        let l_long_stage = eng.logits().to_vec();
        eng.restore_checkpoint(&e_ckpt3);
        eng.forward_swarm_step_slots(&mut sw_long, &[0], &[p_long], None);
        let l_long_post = sw_long.logits_slot(0).to_vec();
        let d_long_rt = max_abs_diff(&l_long_stage, &l_long_post);
        assert_eq!(argmax_vec(&l_long_stage), argmax_vec(&l_long_post), "long export 2600 roundtrip argmax mismatch");
        assert!(d_long_rt < 2e-2, "long export 2600 stage-in/swarm roundtrip diff too high: {d_long_rt}");
        c_long.push(p_long);

        // Verify restored checkpoints (after 2,600 > 512 SWA-evicting overwrite!) on identical & divergent prefix!
        let tree_ident = df.draft_tree(&eng.w_buf, eng.emb, eng.out_w, 5555, pre3k.len());
        eng.forward_token(5555, true);
        let l_ident = eng.logits().to_vec();

        eng.restore_checkpoint(&e_ckpt3);
        df.restore_checkpoint(&d_ckpt3);
        let div_pos = pre3k.len() - 20;
        eng.rewind(div_pos);
        df.rewind(div_pos);
        eng.forward_token(6666, true);
        let l_div = eng.logits().to_vec();

        // Clean from-scratch replays (verify exact argmax + tight FP16 logit & TV parity at 5,600 ctx + rt=0.004!)
        eng.reset();
        eng.prefill(&pre3k, 64);
        eng.prefill(&c_long[..c_long.len() - 1], 64);
        eng.forward_token(p_long, true);
        let l_long_ref = eng.logits().to_vec();
        let d_long = max_abs_diff(&l_long_ref, &l_long_post);
        assert_eq!(argmax_vec(&l_long_ref), argmax_vec(&l_long_post), "long export 2600 argmax mismatch (diff={d_long})");
        assert!(d_long < 1e-1, "long export 2600 diff too high: {d_long} (rt={d_long_rt})");
        let p_lref = target_dist(&l_long_ref, 0.6, 64, 0.95, 0.05);
        let p_lgot = target_dist(&l_long_post, 0.6, 64, 0.95, 0.05);
        let mut tv_long = 0.0f32;
        for &(tid, pv) in &p_lref {
            let gv = p_lgot.iter().find(|&&(t, _)| t == tid).map_or(0.0, |&(_, v)| v);
            tv_long += (pv - gv).abs();
        }
        for &(tid, gv) in &p_lgot {
            if !p_lref.iter().any(|&(t, _)| t == tid) { tv_long += gv; }
        }
        tv_long *= 0.5;
        assert!(tv_long < 2e-2, "long export 2600 TV diff too high: {tv_long}");

        let (_, _, _) = sync_both(eng, df, &pre3k);
        let tree_clean = df.draft_tree(&eng.w_buf, eng.emb, eng.out_w, 5555, pre3k.len());
        eng.forward_token(5555, true);
        let d_ident = max_abs_diff(eng.logits(), &l_ident);
        assert_eq!(eng.argmax().0, argmax_vec(&l_ident), "restored identical-prefix argmax mismatch");
        assert_eq!(tree_ident.toks, tree_clean.toks, "restored DFlash2 checkpoint draft mismatch!");
        assert!(d_ident < 1e-4, "restored identical-prefix diff too high: {d_ident}");

        eng.reset();
        eng.prefill(&pre3k[..div_pos], 64);
        eng.forward_token(6666, true);
        let d_div = max_abs_diff(eng.logits(), &l_div);
        assert_eq!(eng.argmax().0, argmax_vec(&l_div), "restored divergent-prefix argmax mismatch");
        assert!(d_div < 1e-4, "restored divergent-prefix diff too high: {d_div}");

        let long_tps = gs_long.b1_tail_tokens as f64 / ((gs_long.gear_shift_ms + gs_long.export_ms).max(1.0) / 1000.0);
        let _ = long_tps;
        println!(
            "[PASS] 12. Dynamic B=1 DFlash-2 Gear-Shift: swa_wrap={d_swa_wrap:.5}, sess={d_sess:.5}, long2600={d_long:.5}, ckpt={d_ident:.6}/{d_div:.6}, tree_d={d_tree_logit:.5}, tv={tv_diff:.4}, greedy={greedy_matches}/{}, speed={gs_tps:.1} vs bare {bare_tps:.1} t/s ({:.2}x, mean_acc={:.2}, lenient=0)",
            bare_toks.len(),
            gs_tps / bare_tps.max(1e-6),
            gs128.total_acc as f64 / gs128.tree_rounds.max(1) as f64
        );
    }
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

fn run_swarm_private_bench(eng: &mut MuseEngine) {
    println!("=== SWARM PRIVATE-TAIL vs SHARED-PREFIX BENCHMARK (M5 Max) ===");
    // 1. Track 1 Inter-task regime: short shared prefix (400 tok) + long private tails (4K..140K)
    eng.reset();
    let pre400: Vec<u32> = (0..400usize).map(|k| if k == 0 { 200000 } else { (500 + (k * 37) % 7000) as u32 }).collect();
    eng.prefill(&pre400, 64);

    println!("\n[Track 1: Inter-Task Private Tails, prefix=400]");
    println!("  {:>3} | {:>16} | {:>10} | {:>10} | {:>10} | {:>8}", "B", "Private Tails", "ms/step", "agg tok/s", "tok/s/w", "KV GiB");
    let cases: &[(usize, Vec<usize>, &str)] = &[
        (1,  vec![4_000],  "1x4K"),
        (3,  vec![4_000; 3],  "3x4K"),
        (6,  vec![4_000; 6],  "6x4K"),
        (10, vec![4_000; 10], "10x4K"),
        (1,  vec![40_000],  "1x40K"),
        (3,  vec![40_000; 3],  "3x40K"),
        (6,  vec![40_000; 6],  "6x40K"),
        (10, vec![40_000; 10], "10x40K"),
        (1,  vec![100_000],  "1x100K"),
        (3,  vec![100_000; 3],  "3x100K"),
        (6,  vec![100_000; 6],  "6x100K"),
        (10, vec![100_000; 10], "10x100K"),
        (1,  vec![140_000],  "1x140K"),
        (3,  vec![140_000; 3],  "3x140K"),
        (6,  vec![140_000; 6],  "6x140K"),
        (8,  vec![40_000, 40_000, 40_000, 40_000, 40_000, 40_000, 40_000, 140_000], "7x40K+1x140K"),
    ];
    for (b, tails, label) in cases {
        let max_t = *tails.iter().max().unwrap();
        let Some(mut sw) = eng.try_init_swarm(*b, max_t + 16) else {
            println!("  {:>3} | {:>16} | ALLOC FAILED", b, label);
            continue;
        };
        if !eng.try_grow_swarm(&mut sw, max_t + 12) {
            println!("  {:>3} | {:>16} | GROW FAILED", b, label);
            continue;
        }
        for w in 0..*b {
            sw.worker_steps[w] = tails[w];
        }
        let slots: Vec<u32> = (0..*b as u32).collect();
        let toks: Vec<u32> = (0..*b).map(|w| 1200 + w as u32).collect();
        // Warmup 2 steps, time 8 steps
        for _ in 0..2 {
            eng.forward_swarm_step_slots(&mut sw, &slots, &toks, None);
        }
        let t0 = Instant::now();
        for _ in 0..8 {
            eng.forward_swarm_step_slots(&mut sw, &slots, &toks, None);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / 8.0;
        let agg = (*b as f64) / (ms / 1000.0);
        let per_w = agg / (*b as f64);
        let gib = sw.kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!("  {:>3} | {:>16} | {:>10.2} | {:>10.1} | {:>10.1} | {:>8.2}", b, label, ms, agg, per_w, gib);
    }

    // 2. Track 2 Intra-task regime: long shared prefix (40K) + short private tails (256)
    eng.reset();
    let seed: Vec<u32> = (0..engine::SWA_CAP).map(|k| if k == 0 { 200000 } else { (500 + (k * 41) % 9000) as u32 }).collect();
    eng.prefill(&seed, 64);
    eng.tile_kv_to(40_000);
    println!("\n[Track 2: Intra-Task Shared Prefix, prefix=40K + private=256]");
    println!("  {:>3} | {:>16} | {:>10} | {:>10} | {:>10} | {:>8}", "B", "Regime", "ms/step", "agg tok/s", "tok/s/w", "KV GiB");
    for &b in &[1usize, 3, 6, 10, 16, 32] {
        let Some(mut sw) = eng.try_init_swarm(b, 512) else { continue; };
        for w in 0..b {
            sw.worker_steps[w] = 256;
        }
        let slots: Vec<u32> = (0..b as u32).collect();
        let toks: Vec<u32> = (0..b).map(|w| 1200 + w as u32).collect();
        for _ in 0..2 {
            eng.forward_swarm_step_slots(&mut sw, &slots, &toks, None);
        }
        let t0 = Instant::now();
        for _ in 0..8 {
            eng.forward_swarm_step_slots(&mut sw, &slots, &toks, None);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / 8.0;
        let agg = (b as f64) / (ms / 1000.0);
        let per_w = agg / (b as f64);
        let gib = sw.kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!("  {:>3} | {:>16} | {:>10.2} | {:>10.1} | {:>10.1} | {:>8.2}", b, "40Ksh+256priv", ms, agg, per_w, gib);
    }
}

fn assert_logits_bit_exact(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: logits len mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: bit mismatch at idx={i} (before={x} [0x{:08x}] != after={y} [0x{:08x}])",
            x.to_bits(),
            y.to_bits()
        );
    }
}

fn run_selftest_13_kv_snapshots(eng: &mut MuseEngine, df: &mut Option<DFlash2>) {
    use kv_snap::{
        gguf_identity_sha256_with_threads, inspect_kv_snapshot, load_kv_snapshot, save_kv_snapshot,
        validate_snapshot_name, MNKV_HEADER_BYTES, MNKV_TRAILER_BYTES,
    };
    use server::{
        handle_generate, handle_kv_info, handle_kv_load, handle_kv_save, handle_session_close,
        handle_session_open, handle_session_step, handle_swarm_generate, sync_prefix_kv,
        ActiveSession, PromptCache,
    };

    let tmp_dir = std::env::temp_dir().join(format!("muse-metal-selftest13-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("create selftest13 kv_dir");

    let tok = tokenizer::Tokenizer::load(&eng.gguf);
    let probe_scalar: [u32; 2] = [1421, 2913];
    let probe_batch8: [u32; 8] = [811, 5022, 1943, 3317, 712, 6044, 2189, 4451];

    let resign_mnkv = |path: &std::path::Path, mutate: &dyn Fn(&mut [u8])| {
        let mut bytes = std::fs::read(path).expect("read mnkv for mutation");
        let body_len = bytes.len() - MNKV_TRAILER_BYTES;
        mutate(&mut bytes[..body_len]);
        let mut h = kv_snap::Sha256::new();
        h.update(&bytes[..body_len]);
        let digest = h.finalize();
        bytes[body_len..].copy_from_slice(&digest);
        std::fs::write(path, &bytes).expect("write resigned mnkv");
    };

    // Helper: capture exact scalar + 8-token batched continuation logits from current live state, then restore via ckpt.
    let capture_continuations = |eng: &mut MuseEngine,
                                 ckpt: &engine::MusePromptCheckpoint|
     -> (Vec<Vec<f32>>, Vec<f32>) {
        let mut sc = Vec::with_capacity(probe_scalar.len());
        for &t in &probe_scalar {
            eng.forward_token(t, true);
            sc.push(eng.logits().to_vec());
        }
        eng.restore_checkpoint(ckpt);
        eng.forward_batch(&probe_batch8, 1, false);
        let b8 = eng.logits().to_vec();
        eng.restore_checkpoint(ckpt);
        (sc, b8)
    };

    // 13.0 — Portable Merkle SHA-256 must be identical across worker counts (1, 2, 4, 8)
    {
        let gg = df.as_ref().map(|d| d.gguf_ref()).unwrap_or(&eng.gguf);
        let h1 = gguf_identity_sha256_with_threads(gg, 1);
        let h2 = gguf_identity_sha256_with_threads(gg, 2);
        let h4 = gguf_identity_sha256_with_threads(gg, 4);
        let h8 = gguf_identity_sha256_with_threads(gg, 8);
        assert_eq!(h1, h2, "Merkle SHA-256 differs between 1 and 2 threads");
        assert_eq!(h1, h4, "Merkle SHA-256 differs between 1 and 4 threads");
        assert_eq!(h1, h8, "Merkle SHA-256 differs between 1 and 8 threads");
        println!("  [13.0] portable Merkle GGUF SHA-256 determinism (threads=1,2,4,8): PASS");
    }

    // 13.1 — Bit-exact (`to_bits()`) roundtrip across ALL short/mirror/SWA/wrap/8K->16K boundaries!
    {
        for &n in &[1usize, 63, 64, 65] {
            let seq: Vec<u32> = (0..n).map(|k| if k == 0 { 200000 } else { (400 + (k * 37) % 12000) as u32 }).collect();
            let mut cached = Vec::new();
            let mut cache = PromptCache::default();
            let mut pin: Option<PromptCache> = None;
            let (_, _) = sync_prefix_kv(&seq, eng, df, &mut cached, &mut cache, &mut pin, true).unwrap();
            let ref_last = eng.logits().to_vec();
            let name = format!("short_{n}");
            let sr = save_kv_snapshot(&tmp_dir, &name, &cached, Some(&ref_last), eng, df).unwrap();
            assert_eq!(sr.tokens, n);
            let (ref_sc, ref_b8) = capture_continuations(eng, &cache.eng_ckpt);

            // Poison + reload
            eng.reset();
            if let Some(d) = df.as_mut() { d.reset(); }
            let poison: Vec<u32> = (0..128usize).map(|k| if k == 0 { 200000 } else { 7777 + (k * 17) as u32 }).collect();
            eng.prefill(&poison, 64);

            let lr = load_kv_snapshot(&tmp_dir, &name, eng, df).unwrap();
            assert_eq!(lr.tokens, seq);
            assert_logits_bit_exact(&ref_last, eng.logits(), &format!("short_last[{n}]"));
            let mut load_ckpt = engine::MusePromptCheckpoint::default();
            eng.save_checkpoint(&mut load_ckpt);
            let (got_sc, got_b8) = capture_continuations(eng, &load_ckpt);
            for (k, (r, g)) in ref_sc.iter().zip(got_sc.iter()).enumerate() {
                assert_logits_bit_exact(r, g, &format!("short_sc{k}[{n}]"));
            }
            assert_logits_bit_exact(&ref_b8, &got_b8, &format!("short_batch8[{n}]"));
        }

        // Incremental sweep capturing exact live references at EVERY SWA/ring/dynamic-KV boundary!
        let boundaries: &[usize] = &[2047, 2048, 2049, 2559, 2560, 2561, 2623, 2624, 3100, 8191, 8192, 8193, 9000];
        let long_seq: Vec<u32> = (0..9000usize)
            .map(|k| if k == 0 { 200000 } else { (600 + (k * 53) % 25000) as u32 })
            .collect();
        let mut cached = Vec::new();
        let mut cache = PromptCache::default();
        let mut pin: Option<PromptCache> = None;
        let mut saved_refs: Vec<(usize, String, Vec<f32>, Vec<Vec<f32>>, Vec<f32>)> = Vec::new();
        let mut ref_draft_3100: Option<(Vec<u32>, [u32; 16], [u32; 16])> = None;

        for &n in boundaries {
            let (_, _) = sync_prefix_kv(&long_seq[..n], eng, df, &mut cached, &mut cache, &mut pin, true).unwrap();
            let ref_last = eng.logits().to_vec();
            let name = format!("pos_{n}");
            let sr = save_kv_snapshot(&tmp_dir, &name, &cached, Some(&ref_last), eng, df).unwrap();
            assert_eq!(sr.swa_rows, n.min(engine::SWA_CAP));
            if n == 3100 {
                if let Some(d) = df.as_ref() {
                    let t = d.draft_tree(&eng.w_buf, eng.emb, eng.out_w, 1234, n);
                    ref_draft_3100 = Some((t.toks, t.depth, t.mask));
                }
            }
            let (ref_sc, ref_b8) = capture_continuations(eng, &cache.eng_ckpt);
            // Re-sync draft checkpoint so next incremental step stays valid
            if let Some(d) = df.as_mut() {
                if cache.df_ckpt.is_valid() {
                    d.restore_checkpoint(&cache.df_ckpt);
                }
            }
            saved_refs.push((n, name, ref_last, ref_sc, ref_b8));
        }

        // Reload EVERY SINGLE saved boundary (forcing shrink 16K->8K before 9000) and verify bit-exact parity!
        for (n, name, ref_last, ref_sc, ref_b8) in &saved_refs {
            eng.reset();
            if let Some(d) = df.as_mut() { d.reset(); }
            let _ = eng.try_shrink_kv_to(64);
            let lr = load_kv_snapshot(&tmp_dir, name, eng, df).unwrap();
            assert_eq!(lr.tokens.len(), *n);
            if *n >= 8193 {
                assert!(eng.global_kv_cap >= 16384, "n={n} load must grow global_kv_cap >= 16384");
            }
            assert_logits_bit_exact(ref_last, eng.logits(), &format!("boundary_last[{n}]"));
            let mut load_ckpt = engine::MusePromptCheckpoint::default();
            eng.save_checkpoint(&mut load_ckpt);
            let (got_sc, got_b8) = capture_continuations(eng, &load_ckpt);
            for (k, (r, g)) in ref_sc.iter().zip(got_sc.iter()).enumerate() {
                assert_logits_bit_exact(r, g, &format!("boundary_sc{k}[{n}]"));
            }
            assert_logits_bit_exact(ref_b8, &got_b8, &format!("boundary_batch8[{n}]"));

            // Positive warm DFlash-2 restoration verification at wrapped pos=3100!
            if *n == 3100 {
                if let Some(ref ref_dt) = ref_draft_3100 {
                    assert!(lr.has_draft_kv && lr.draft_restored, "expected warm draft_restored=true at pos=3100");
                    let d = df.as_ref().unwrap();
                    let t = d.draft_tree(&eng.w_buf, eng.emb, eng.out_w, 1234, *n);
                    assert_eq!((t.toks, t.depth, t.mask), *ref_dt, "warm draft_tree mismatch after pos=3100 load");
                }
            }
        }
        println!("  [13.1] bit-exact (to_bits) scalar+batch8 parity across all 17 boundaries + warm draft tree: PASS");
    }

    // 13.2 — SWA rewind floor (N-513 allow / N-514 reject), 601-tok eviction, cross-ckpt invalidation, & missing-logits kv_id!
    {
        let lr = load_kv_snapshot(&tmp_dir, "pos_3100", eng, df).expect("load pos_3100");
        assert_eq!(lr.swa_rows, engine::SWA_CAP);
        assert_eq!(eng.swa_valid_from, 3100 - engine::SWA_CAP);
        // For N=3100, SWA=2048, SWA_CAP=2560: oldest_kept=540, oldest_req(2587)=540 (allow), oldest_req(2586)=539 (reject)
        assert!(eng.can_rewind(3100 - 1));
        assert!(eng.can_rewind(3100 - 20));
        assert!(eng.can_rewind(3100 - 512));
        assert!(eng.can_rewind(3100 - 513), "N-513 has oldest_req=540==oldest_kept=540 (must allow)");
        assert!(!eng.can_rewind(3100 - 514), "N-514 has oldest_req=539<oldest_kept=540 (must reject)");

        // Compact 2048-row SWA floor (`swa_valid_from = 3100 - 2048 = 1052`)
        let orig_floor = eng.swa_valid_from;
        eng.swa_valid_from = 3100 - engine::SWA;
        assert!(eng.can_rewind(3099));
        assert!(!eng.can_rewind(3098), "compact 2048-row SWA must reject unsafe rewind to 3098");
        eng.swa_valid_from = orig_floor;

        // Append 601 tokens past pos_3100 -> evicts live SWA, verify pinned restore hits 0 forwards + bit-exact logits!
        let mut cached = lr.tokens.clone();
        let mut cache = PromptCache::default();
        let mut pin = Some(PromptCache::default());
        {
            let ps = pin.as_mut().unwrap();
            assert!(eng.try_save_checkpoint(&mut ps.eng_ckpt));
            if let Some(d) = df.as_ref() {
                assert!(d.try_save_checkpoint(&mut ps.df_ckpt));
            }
            ps.tokens = lr.tokens.clone();
            ps.last_logits = lr.last_logits.clone();
            ps.kv_id = Some(lr.kv_id.clone());
        }
        let ref_3100_logits = lr.last_logits.clone().unwrap();
        let extra_601: Vec<u32> = (0..601usize).map(|k| (3000 + k) as u32).collect();
        let mut extended = lr.tokens.clone();
        extended.extend_from_slice(&extra_601);
        let (c_ext, _) = sync_prefix_kv(&extended, eng, df, &mut cached, &mut cache, &mut pin, true).unwrap();
        assert_eq!(c_ext, 3100);
        assert!(!eng.can_rewind(3100));
        assert!(pin.as_ref().unwrap().eng_ckpt.can_rewind(3100));

        // Exact restore of shorter pin (3100) MUST invalidate longer Turn-Start cache (3701)!
        let (c_back, ms_back) = sync_prefix_kv(&lr.tokens, eng, df, &mut cached, &mut cache, &mut pin, true).unwrap();
        assert_eq!(c_back, 3100);
        assert!(cache.tokens.is_empty(), "restoring shorter pin must invalidate longer Turn-Start cache");
        assert_logits_bit_exact(&ref_3100_logits, eng.logits(), "post_eviction_exact_restore");

        // Inverse cross-invalidation: Turn-Start cache has A (64), save longer A+B (80) as pin -> exact A must invalidate pin!
        let seq_a: Vec<u32> = (0..64usize).map(|k| if k == 0 { 200000 } else { (1100 + k * 9) as u32 }).collect();
        let mut seq_ab = seq_a.clone();
        seq_ab.extend((0..16u32).map(|k| 4400 + k));
        let _ = sync_prefix_kv(&seq_a, eng, df, &mut cached, &mut cache, &mut pin, true).unwrap();
        let (c_s, r_s) = handle_kv_save(
            r#"{"name":"pin_ab_nologits"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &None,
        );
        assert_eq!(c_s, 200, "save A failed: {r_s}");
        // Extend live KV to A+B without updating Turn-Start cache (simulating generation), then save A+B as pin
        eng.prefill(&seq_ab[64..], 16);
        cached.extend_from_slice(&seq_ab[64..]);
        let (c_sab, _) = handle_kv_save(
            r#"{"name":"pin_ab_longer"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &None,
        );
        assert_eq!(c_sab, 200);
        assert_eq!(pin.as_ref().unwrap().tokens.len(), 80);
        // Now exact request for shorter A restores Turn-Start cache (64) -> MUST invalidate longer pin (80)!
        let (c_a, _) = sync_prefix_kv(&seq_a, eng, df, &mut cached, &mut cache, &mut pin, true).unwrap();
        assert_eq!(c_a, 64);
        assert!(pin.as_ref().map_or(true, |p| p.tokens.is_empty()), "exact Turn-Start restore must invalidate longer pin");

        // Missing-logits snapshot (`FLAG_HAS_LOGITS == 0`) must NOT self-invalidate its own `kv_id` on exact `/generate`!
        let _ = save_kv_snapshot(&tmp_dir, "nologits_64", &seq_a, None, eng, df).unwrap();
        let (c_nl, _) = handle_kv_load(
            r#"{"name":"nologits_64"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &None,
        );
        assert_eq!(c_nl, 200);
        let nl_id = pin.as_ref().and_then(|p| p.kv_id.clone()).unwrap();
        let nl_req = format!(r#"{{"kv_id":"{nl_id}","max_tokens":4,"temperature":0.0,"seed":42}}"#);
        let (c_nl1, r_nl1) = handle_generate(&nl_req, eng, df, &tok, &mut cached, &mut cache, &mut pin, 0.0);
        assert_eq!(c_nl1, 200, "first generate on missing-logits kv_id failed: {r_nl1}");
        let (c_nl2, r_nl2) = handle_generate(&nl_req, eng, df, &tok, &mut cached, &mut cache, &mut pin, 0.0);
        assert_eq!(c_nl2, 200, "second generate on refreshed missing-logits kv_id failed: {r_nl2}");
        assert!(r_nl2.contains(r#""cached_tokens":64"#), "refreshed kv_id should now hit cached_tokens=64: {r_nl2}");
        println!("  [13.2] SWA floor (N-513/N-514), 601-tok eviction, cross-ckpt invalidation & missing-logits kv_id (ms={ms_back:.2}): PASS");
    }

    // 13.3 — Draft decoupling: matching, missing, and mismatched draft MUST NOT force full target prefill!
    if df.is_some() {
        let mut no_df: Option<DFlash2> = None;
        let lr_nodf = load_kv_snapshot(&tmp_dir, "pos_3100", eng, &mut no_df).expect("load without draft");
        assert!(lr_nodf.has_draft_kv && !lr_nodf.draft_restored);

        let src_p = tmp_dir.join("pos_3100.mnkv");
        let mis_p = tmp_dir.join("pos_3100_misdraft.mnkv");
        std::fs::copy(&src_p, &mis_p).expect("copy snap for misdraft");
        resign_mnkv(&mis_p, &|hdr_and_body| {
            hdr_and_body[56] ^= 0xAA; // flip draft_sha256 byte 0
        });
        let info_mis = inspect_kv_snapshot(&tmp_dir, "pos_3100_misdraft", eng, df).expect("inspect misdraft");
        assert!(info_mis.compatible_model && info_mis.has_draft_kv && !info_mis.compatible_draft);

        let lr_mis = load_kv_snapshot(&tmp_dir, "pos_3100_misdraft", eng, df).expect("load misdraft");
        assert!(lr_mis.has_draft_kv && !lr_mis.draft_restored);
        let mut cached = lr_mis.tokens.clone();
        let mut cache = PromptCache::default();
        let mut pin = Some(PromptCache::default());
        {
            let ps = pin.as_mut().unwrap();
            assert!(eng.try_save_checkpoint(&mut ps.eng_ckpt));
            assert!(df.as_ref().unwrap().try_save_checkpoint(&mut ps.df_ckpt));
            ps.tokens = lr_mis.tokens.clone();
            ps.last_logits = lr_mis.last_logits.clone();
            ps.kv_id = Some(lr_mis.kv_id.clone());
        }
        let (c_id, _) = sync_prefix_kv(&lr_mis.tokens, eng, df, &mut cached, &mut cache, &mut pin, true).unwrap();
        assert_eq!(c_id, 3100, "cold draft must NOT invalidate identical target KV reuse");
        let mut app = lr_mis.tokens.clone();
        app.extend_from_slice(&[111, 222, 333]);
        let (c_app, _) = sync_prefix_kv(&app, eng, df, &mut cached, &mut cache, &mut pin, true).unwrap();
        assert_eq!(c_app, 3100, "cold draft must NOT invalidate appended target KV reuse");
        let mut div = lr_mis.tokens[..3099].to_vec();
        div.push(999);
        let (c_div, _) = sync_prefix_kv(&div, eng, df, &mut cached, &mut cache, &mut pin, true).unwrap();
        assert_eq!(c_div, 3099, "cold draft must NOT invalidate N-1 target KV rewind");
        println!("  [13.3] draft decoupling (matching/missing/mismatched -> 0 cold prefills): PASS");
    }

    // 13.4 — HTTP handlers: /kv/info, /kv/load, exact token parity, B=2->1 gear-shift after load, /session/* + 409 + valid JSON!
    {
        let mut cached = Vec::new();
        let mut cache = PromptCache::default();
        let mut pin: Option<PromptCache> = None;
        let mut active_sess: Option<ActiveSession> = None;
        let mut next_sid = 1u64;

        let (c403, _) = handle_kv_info(r#"{"name":"pos_3100"}"#, None, eng, df);
        assert_eq!(c403, 403);

        let (c_info, r_info) = handle_kv_info(r#"{"name":"pos_3100"}"#, Some(&tmp_dir), eng, df);
        assert_eq!(c_info, 200, "kv/info failed: {r_info}");
        assert!(r_info.contains(r#""compatible_model":true"#));

        let (c_load, r_load) = handle_kv_load(
            r#"{"name":"pos_3100"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &active_sess,
        );
        assert_eq!(c_load, 200, "kv/load failed: {r_load}");
        let kv_id = pin.as_ref().and_then(|p| p.kv_id.clone()).unwrap();
        let pos_3100_toks = cached.clone();

        let extract_json_u64 = |resp: &str, key: &str| -> u64 {
            let pat = format!(r#""{key}":"#);
            let a = resp.find(&pat).unwrap_or_else(|| panic!("missing key {key} in {resp}")) + pat.len();
            let b = resp[a..].find(|c: char| !c.is_ascii_digit()).unwrap_or(resp.len() - a);
            resp[a..a + b].parse::<u64>().unwrap()
        };
        let tok_slice = |resp: &str| -> String {
            let a = resp.find(r#""tokens":["#).unwrap();
            let b = resp[a..].find(']').unwrap();
            resp[a..a + b + 1].to_string()
        };

        // Capture independent live greedy 10-token reference from fresh live prefill (no snapshot!),
        // then compare against reloaded kv_id generation (proves real parity, not self-consistency!).
        let live_ref_toks = {
            eng.reset();
            if let Some(d) = df.as_mut() { d.reset(); }
            let mut lc = Vec::new();
            let mut lch = PromptCache::default();
            let mut lpin: Option<PromptCache> = None;
            let mut req = String::from(r#"{"tokens":["#);
            for (i, &t) in pos_3100_toks.iter().enumerate() {
                if i > 0 { req.push(','); }
                req.push_str(&t.to_string());
            }
            req.push_str(r#"],"max_tokens":10,"temperature":0.0,"seed":42}"#);
            let (cl, rl) = handle_generate(&req, eng, df, &tok, &mut lc, &mut lch, &mut lpin, 0.0);
            assert_eq!(cl, 200);
            tok_slice(&rl)
        };

        // Reload snapshot via /kv/load and assert kv_id greedy generation matches independent live reference!
        let (c_load2, _) = handle_kv_load(
            r#"{"name":"pos_3100"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &active_sess,
        );
        assert_eq!(c_load2, 200);
        let g1_req = format!(r#"{{"kv_id":"{kv_id}","max_tokens":10,"temperature":0.0,"seed":42}}"#);
        let (c_g1, r_g1) = handle_generate(&g1_req, eng, df, &tok, &mut cached, &mut cache, &mut pin, 0.0);
        assert_eq!(c_g1, 200);
        assert!(r_g1.contains(r#""cached_tokens":3100"#));
        assert_eq!(tok_slice(&r_g1), live_ref_toks, "kv_id greedy tokens must match independent live prefill!");

        // Malformed suffix_tokens (both non-array and empty-element `[1,,2]`) must return HTTP 400!
        let bad_suf = format!(r#"{{"kv_id":"{kv_id}","suffix_tokens":"not_an_array","max_tokens":4}}"#);
        assert_eq!(handle_generate(&bad_suf, eng, df, &tok, &mut cached, &mut cache, &mut pin, 0.0).0, 400);
        let bad_suf2 = format!(r#"{{"kv_id":"{kv_id}","suffix_tokens":[1,,2],"max_tokens":4}}"#);
        assert_eq!(handle_generate(&bad_suf2, eng, df, &tok, &mut cached, &mut cache, &mut pin, 0.0).0, 400);

        // /swarm_generate via kv_id with deterministic straggler: use a real prose suffix for worker 1
        // so w0 and w1 first tokens differ, stop w0 on its 1st token -> assert b1_tail_tokens > 0, tree_rounds > 0, fallback_count == 0!
        let w1_suf = tok.encode("\nQuestion: What is 2 + 2?\nAnswer: The sum of 2 and 2 is ", false);
        let w1_suf_json: String = w1_suf.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
        let probe_sw = format!(
            r#"{{"kv_id":"{kv_id}","worker_suffixes":[[],[{w1_suf_json}]],"max_tokens":1,"temperature":0.0,"seed":42}}"#
        );
        let (c_psw, r_psw) = handle_swarm_generate(&probe_sw, eng, df, &tok, &mut cached, &mut cache, &mut pin, 0.0);
        assert_eq!(c_psw, 200);
        let first_two: Vec<u32> = r_psw
            .match_indices(r#""tokens":["#)
            .map(|(pos, _)| {
                let a = pos + 10;
                let b = r_psw[a..].find(']').unwrap();
                r_psw[a..a + b].parse::<u32>().unwrap()
            })
            .collect();
        assert_eq!(first_two.len(), 2);
        assert_ne!(first_two[0], first_two[1], "probed workers must emit distinct first tokens for deterministic gear-shift");
        let w0_first_tok = first_two[0];
        let gs_sw = format!(
            r#"{{"kv_id":"{kv_id}","worker_suffixes":[[],[{w1_suf_json}]],"max_tokens":20,"temperature":0.0,"seed":42,"stop_tokens":[{w0_first_tok}]}}"#
        );
        let (c_sw, r_sw) = handle_swarm_generate(&gs_sw, eng, df, &tok, &mut cached, &mut cache, &mut pin, 0.0);
        assert_eq!(c_sw, 200, "kv_id swarm_generate failed: {r_sw}");
        assert_eq!(extract_json_u64(&r_sw, "cached_tokens"), 3100);
        if df.is_some() {
            assert!(extract_json_u64(&r_sw, "b1_tail_tokens") > 0, "expected b1_tail_tokens > 0: {r_sw}");
            assert!(extract_json_u64(&r_sw, "tree_rounds") > 0, "expected tree_rounds > 0: {r_sw}");
            assert_eq!(extract_json_u64(&r_sw, "fallback_count"), 0, "expected fallback_count == 0: {r_sw}");
        }

        // /session/open via kv_id -> 409 active-session guards -> active session still usable!
        let so_req = format!(r#"{{"kv_id":"{kv_id}","max_workers":4}}"#);
        let (c_so, r_so) = handle_session_open(&so_req, eng, df, &mut cached, &mut cache, &mut pin, &mut active_sess, &mut next_sid);
        assert_eq!(c_so, 200, "kv_id session/open failed: {r_so}");
        assert!(r_so.contains(r#""cached_tokens":3100"#));

        let (c_load409, _) = handle_kv_load(
            r#"{"name":"pos_3100"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &active_sess,
        );
        assert_eq!(c_load409, 409);
        let (c_save409, _) = handle_kv_save(
            r#"{"name":"blocked","tokens":[200000,10,20]}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &active_sess,
        );
        assert_eq!(c_save409, 409);

        let st_req = r#"{"session_id":1,"slots":[0,1],"tails":[[500,501],[600,601]],"max_tokens":4,"temperature":0.0}"#;
        let r_st = handle_session_step(st_req, eng, df, &mut cached, &mut cache, &mut pin, &mut active_sess);
        assert!(!r_st.contains(r#""error""#), "session/step failed after 409: {r_st}");
        let r_cl = handle_session_close(r#"{"session_id":1}"#, &mut active_sess);
        assert!(r_cl.contains(r#""closed":true"#));

        // Unrelated prompt invalidates kv_id -> stale kv_id returns 409 with valid JSON (no unescaped inner quotes!)
        let (c_unrel, _) = handle_generate(
            r#"{"tokens":[200000,9999,8888],"max_tokens":2,"temperature":0.0}"#,
            eng, df, &tok, &mut cached, &mut cache, &mut pin, 0.0,
        );
        assert_eq!(c_unrel, 200);
        let (c_stale, r_stale) = handle_generate(&g1_req, eng, df, &tok, &mut cached, &mut cache, &mut pin, 0.0);
        assert_eq!(c_stale, 409);
        assert!(r_stale.starts_with(r#"{"error":""#) && r_stale.ends_with(r#""}"#));
        assert_eq!(r_stale.matches('"').count(), 4, "409 error JSON must have exactly 4 quotes: {r_stale}");
        println!("  [13.4] HTTP /kv/*, kv_id parity, B=2->1 gear-shift, /session/* & valid-JSON 409 guards: PASS");
    }

    // 13.5 — Transactional rollback across corruption, model mismatch, KV OOM, ckpt OOM, & cold-prefill OOM!
    {
        for bad in ["", "../escape", ".hidden", "a/b", "foo..bar"] {
            assert!(validate_snapshot_name(bad).is_err());
        }

        // Load short_64 via handle_kv_load so we have full live eng + df + cached_tokens + pinned_snap
        let mut cached = Vec::new();
        let mut cache = PromptCache::default();
        let mut pin: Option<PromptCache> = None;
        let (c_g, _) = handle_kv_load(
            r#"{"name":"short_64"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &None,
        );
        assert_eq!(c_g, 200);
        let guard_kv_id = pin.as_ref().and_then(|p| p.kv_id.clone()).unwrap();
        let guard_tokens = cached.clone();
        let guard_pos = eng.pos;
        let guard_logits = eng.logits().to_vec();
        let guard_df_pos = df.as_ref().map(|d| d.injected_pos);
        let (guard_sc, guard_b8) = capture_continuations(eng, &pin.as_ref().unwrap().eng_ckpt);
        eng.install_logits(&guard_logits);

        let verify_guard_intact = |eng: &mut MuseEngine,
                                   df: &Option<DFlash2>,
                                   cached: &[u32],
                                   pin: &Option<PromptCache>,
                                   label: &str| {
            assert_eq!(eng.pos, guard_pos, "{label}: eng.pos mutated");
            assert_eq!(cached, guard_tokens.as_slice(), "{label}: cached_tokens mutated");
            assert_eq!(df.as_ref().map(|d| d.injected_pos), guard_df_pos, "{label}: draft pos mutated");
            assert_eq!(pin.as_ref().and_then(|p| p.kv_id.as_deref()), Some(guard_kv_id.as_str()), "{label}: pin lost");
            assert_logits_bit_exact(&guard_logits, eng.logits(), &format!("{label}_logits"));
            let (sc, b8) = capture_continuations(eng, &pin.as_ref().unwrap().eng_ckpt);
            for (k, (r, g)) in guard_sc.iter().zip(sc.iter()).enumerate() {
                assert_logits_bit_exact(r, g, &format!("{label}_sc{k}"));
            }
            assert_logits_bit_exact(&guard_b8, &b8, &format!("{label}_b8"));
            eng.install_logits(&guard_logits);
        };

        let src_bytes = std::fs::read(tmp_dir.join("short_64.mnkv")).unwrap();

        // (a) Truncated file
        std::fs::write(tmp_dir.join("bad_trunc.mnkv"), &src_bytes[..src_bytes.len() - 7]).unwrap();
        assert_eq!(handle_kv_load(r#"{"name":"bad_trunc"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &None).0, 400);
        verify_guard_intact(eng, df, &cached, &pin, "after_trunc");

        // (b) Trailing byte
        let mut with_trail = src_bytes.clone();
        with_trail.push(0x42);
        std::fs::write(tmp_dir.join("bad_trail.mnkv"), &with_trail).unwrap();
        assert_eq!(handle_kv_load(r#"{"name":"bad_trail"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &None).0, 400);
        verify_guard_intact(eng, df, &cached, &pin, "after_trail");

        // (c) Single bit-flip in payload
        let mut flipped = src_bytes.clone();
        let mid = MNKV_HEADER_BYTES + (flipped.len() - MNKV_HEADER_BYTES - MNKV_TRAILER_BYTES) / 2;
        flipped[mid] ^= 0x01;
        std::fs::write(tmp_dir.join("bad_flip.mnkv"), &flipped).unwrap();
        assert_eq!(handle_kv_load(r#"{"name":"bad_flip"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &None).0, 400);
        verify_guard_intact(eng, df, &cached, &pin, "after_flip");

        // (d) Mismatched model SHA-256
        let mismodel_p = tmp_dir.join("bad_model.mnkv");
        std::fs::write(&mismodel_p, &src_bytes).unwrap();
        resign_mnkv(&mismodel_p, &|buf| { buf[24] ^= 0xFF; });
        assert!(!inspect_kv_snapshot(&tmp_dir, "bad_model", eng, df).unwrap().compatible_model);
        assert_eq!(handle_kv_load(r#"{"name":"bad_model"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &None).0, 400);
        verify_guard_intact(eng, df, &cached, &pin, "after_bad_model");

        // (e) Forced KV buffer OOM on /kv/load -> full prior state & continuation intact!
        eng.fail_kv_grow = true;
        assert_eq!(handle_kv_load(r#"{"name":"pos_9000"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &None).0, 400);
        eng.fail_kv_grow = false;
        verify_guard_intact(eng, df, &cached, &pin, "after_kv_oom");

        // (f) Forced target checkpoint OOM on /kv/load -> full prior state & kv_id intact!
        eng.fail_ckpt_alloc = true;
        assert_eq!(handle_kv_load(r#"{"name":"pos_3100"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &None).0, 400);
        eng.fail_ckpt_alloc = false;
        verify_guard_intact(eng, df, &cached, &pin, "after_ckpt_oom");

        // (g) True cold-prefill OOM (`big_unrel[0] != 200000` so common_prefix_len == 0 -> ReuseSrc::None -> try_prepare_fresh_kv!)
        let big_unrel: Vec<u32> = (0..9000usize).map(|k| if k == 0 { 12345 } else { (9000 + (k * 13) % 5000) as u32 }).collect();
        eng.fail_kv_grow = true;
        assert!(sync_prefix_kv(&big_unrel, eng, df, &mut cached, &mut cache, &mut pin, true).is_err());
        eng.fail_kv_grow = false;
        verify_guard_intact(eng, df, &cached, &pin, "after_cold_prefill_oom");

        // (h) Unwritable/nonexistent kv_dir & directory-at-destination on /kv/save fail BEFORE mutating live engine!
        let bad_dir = tmp_dir.join("does_not_exist_dir");
        assert_eq!(handle_kv_save(r#"{"name":"x","tokens":[12345,111,222,333]}"#, Some(&bad_dir), eng, df, &mut cached, &mut cache, &mut pin, &None).0, 500);
        verify_guard_intact(eng, df, &cached, &pin, "after_save_baddir");
        std::fs::create_dir_all(tmp_dir.join("dir_dest.mnkv")).unwrap();
        assert_eq!(handle_kv_save(r#"{"name":"dir_dest","tokens":[12345,111,222,333]}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut pin, &None).0, 500);
        verify_guard_intact(eng, df, &cached, &pin, "after_save_dirdest");

        // (i) Forced pin checkpoint OOM on /kv/save starting from pinned_snap = None -> returns 500 (never 200 with broken kv_id!)
        let mut empty_pin: Option<PromptCache> = None;
        eng.fail_ckpt_alloc = true;
        let (c_s500, _) = handle_kv_save(
            r#"{"name":"blocked_ckpt"}"#, Some(&tmp_dir), eng, df, &mut cached, &mut cache, &mut empty_pin, &None,
        );
        eng.fail_ckpt_alloc = false;
        assert_eq!(c_s500, 500, "kv/save with failed pin ckpt alloc must return 500");
        assert!(!tmp_dir.join("blocked_ckpt.mnkv").exists(), "failed preflight save must not publish file");

        println!("  [13.5] full transactional rollback (corruption/mismatch/KV-OOM/ckpt-OOM/cold-OOM/save-preflight): PASS");
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
    println!("[PASS] 13. Portable Bit-Exact KV Snapshots (.mnkv, /kv/*, kv_id)");
}

fn run_kv_bench(eng: &mut MuseEngine, df: &mut Option<DFlash2>) {
    use kv_snap::{load_kv_snapshot, save_kv_snapshot};
    use server::{sync_prefix_kv, PromptCache};

    let tmp_dir = std::env::temp_dir().join(format!("muse-metal-kvbench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("create kvbench dir");

    // Pre-warm lazy GGUF Merkle SHA-256 once (reported explicitly)
    let t_id = Instant::now();
    let _ = kv_snap::engine_model_sha256(eng);
    if let Some(d) = df.as_mut() {
        let _ = kv_snap::draft_model_sha256(d);
    }
    let id_ms = t_id.elapsed().as_secs_f64() * 1000.0;

    println!("\n=== Muse-Metal Portable KV Snapshot Benchmark (.mnkv v1, streaming SHA-256) ===");
    println!("One-time lazy GGUF Merkle SHA-256 identity: {:.1} ms", id_ms);
    println!(
        "\n[Part A: Real End-to-End Prefill vs .mnkv Save/Load (draft={}, saved logits)]",
        if df.is_some() { "warm DFlash-2" } else { "none" }
    );
    println!(
        "  {:>8} | {:>9} | {:>10} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Tokens", "Size MiB", "Prefill ms", "Save ms", "Load1 ms", "Load2 ms", "Sample us", "NextF ms", "Speedup"
    );

    for &n_tok in &[4_096usize, 16_384] {
        let toks: Vec<u32> = (0..n_tok)
            .map(|k| if k == 0 { 200000 } else { (500 + (k * 41) % 20000) as u32 })
            .collect();
        eng.reset();
        if let Some(d) = df.as_mut() { d.reset(); }
        let _ = eng.try_shrink_kv_to(64);
        let mut cached = Vec::new();
        let mut cache = PromptCache::default();
        let mut pin: Option<PromptCache> = None;
        let (_, prefill_ms) = sync_prefix_kv(&toks, eng, df, &mut cached, &mut cache, &mut pin, true).unwrap();
        let ref_logits = eng.logits().to_vec();
        let name = format!("real_{n_tok}");
        let sr = save_kv_snapshot(&tmp_dir, &name, &cached, Some(&ref_logits), eng, df).unwrap();

        eng.reset();
        if let Some(d) = df.as_mut() { d.reset(); }
        let _ = eng.try_shrink_kv_to(64);
        let lr1 = load_kv_snapshot(&tmp_dir, &name, eng, df).unwrap();
        assert_logits_bit_exact(&ref_logits, eng.logits(), &format!("bench_real_{n_tok}"));

        eng.reset();
        if let Some(d) = df.as_mut() { d.reset(); }
        let _ = eng.try_shrink_kv_to(64);
        let lr2 = load_kv_snapshot(&tmp_dir, &name, eng, df).unwrap();

        // Direct 0-forward first-token argmax from restored logits vs next-token forward pass
        let t_samp = Instant::now();
        let (first_tok, _) = eng.argmax();
        let samp_us = t_samp.elapsed().as_secs_f64() * 1e6;
        let t_fwd = Instant::now();
        eng.forward_token(first_tok, true);
        let next_fwd_ms = t_fwd.elapsed().as_secs_f64() * 1000.0;

        let speedup = prefill_ms / lr2.load_ms.max(0.001);
        println!(
            "  {:>8} | {:>9.1} | {:>10.1} | {:>9.1} | {:>9.1} | {:>9.1} | {:>9.1} | {:>9.1} | {:>8.1}x",
            n_tok,
            sr.bytes as f64 / (1024.0 * 1024.0),
            prefill_ms,
            sr.save_ms,
            lr1.load_ms,
            lr2.load_ms,
            samp_us,
            next_fwd_ms,
            speedup
        );
    }

    // Part B: 100K-token synthetic Global-NoPE I/O + SHA-256 throughput (explicitly labeled synthetic!)
    println!("\n[Part B: 100K-Token Snapshot I/O + Streaming SHA-256 Bandwidth (synthetic tiled KV, no prefill extrapolation)]");
    let seed_len = 4096usize;
    let seed_toks: Vec<u32> = (0..seed_len)
        .map(|k| if k == 0 { 200000 } else { (500 + (k * 41) % 20000) as u32 })
        .collect();
    eng.reset();
    if let Some(d) = df.as_mut() { d.reset(); }
    eng.prefill(&seed_toks, 64);
    eng.tile_kv_to(100_000);
    let full_100k: Vec<u32> = (0..100_000usize).map(|k| seed_toks[k % seed_len]).collect();
    let sr100 = save_kv_snapshot(&tmp_dir, "io_100k", &full_100k, None, eng, df).unwrap();
    eng.reset();
    let _ = eng.try_shrink_kv_to(64);
    let lr100_1 = load_kv_snapshot(&tmp_dir, "io_100k", eng, df).unwrap();
    eng.reset();
    let _ = eng.try_shrink_kv_to(64);
    let lr100_2 = load_kv_snapshot(&tmp_dir, "io_100k", eng, df).unwrap();
    let gib = sr100.bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "  100,000 tok | {:.2} GiB | save {:.1} ms ({:.2} GiB/s) | load1 {:.1} ms ({:.2} GiB/s) | load2 {:.1} ms ({:.2} GiB/s)",
        gib,
        sr100.save_ms, gib / (sr100.save_ms / 1000.0),
        lr100_1.load_ms, gib / (lr100_1.load_ms / 1000.0),
        lr100_2.load_ms, gib / (lr100_2.load_ms / 1000.0),
    );
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
