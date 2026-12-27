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
    assert!(a.iter().chain(b.iter()).all(|x| x.is_finite()), "Non-finite value in parity comparison");
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn run_selftest(eng: &mut MuseEngine) {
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
