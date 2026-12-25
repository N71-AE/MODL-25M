//! CLI runner & benchmark harness for the Zero-Dependency MODL - 25M Pure-Rust Runtime.
//!
//! Four modes:
//!   1. Raw token-ID mode (parity & benchmark harness):
//!        guardian_rs --gslm <path.gslm> [--engram <path.engram>] [--engram-mid <path_mid.engram>] [--lora <path.glora>] --tokens 1,5,... [--generate N] [--bench 20] [--json]
//!   2. Full End-to-End Mobile SDK mode (pure-Rust BPE + Tier-0 + Family Guard + Tracker):
//!        guardian_rs --gslm <path.gslm> [--engram <path.engram>] [--engram-mid <path_mid.engram>] [--lora <path.glora>] --gtok <path.gtok> --text "..." [--sender S] [--saved-contact] [--explain] [--json]
//!   3. Direct `.glora` Specialist Prompt mode (5-class Shield or Generative Router/Settings):
//!        guardian_rs --gslm <path.gslm> --engram <path.engram> --engram-mid <path_mid.engram> --lora <path.glora> --gtok <path.gtok> --prompt "..." [--generate N] [--no-early-exit] [--bench 5] [--json]
//!   4. Tokenizer-only parity check mode:
//!        guardian_rs --gtok <path.gtok> --encode-only --text "..."
//!   5. Persistent streaming JSONL batch mode (loads core + dual engram + tokenizer ONCE!):
//!        guardian_rs --gslm <path.gslm> --engram <path.engram> --engram-mid <path_mid.engram> --gtok <path.gtok> [--lora <path.glora>] --stdin-jsonl

use std::env;
use std::io::{self, BufRead, Write};
use std::process;
use std::time::Instant;

use guardian_rs::json::parse_json;
use guardian_rs::mem::get_process_memory;
use guardian_rs::model::LoopedGuardianEngine;
use guardian_rs::shield::{json_escape, GuardianShield};
use guardian_rs::tier0::{format_obf_prefix_readable, prepare_slm_input};
use guardian_rs::tokenizer::{GuardianTokenizer, TOK_EOS};

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut gslm_path = String::new();
    let mut engram_path = String::new();
    let mut engram_mid_path = String::new();
    let mut gtok_path = String::new();
    let mut lora_path = String::new();
    let mut tokens_str = String::new();
    let mut text_str = String::new();
    let mut prompt_str = String::new();
    let mut sender_id = String::new();
    let mut saved_contact = false;
    let mut explain = false;
    let mut encode_only = false;
    let mut stdin_jsonl = false;
    let mut bench_iters: usize = 1;
    let mut generate_max: usize = 0;
    let mut json_mode = false;
    let mut early_exit = true;
    let mut bench_ll = false;
    let mut top1_mode = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--gslm" => {
                i += 1;
                gslm_path = args.get(i).cloned().unwrap_or_default();
            }
            "--engram" | "--engram-entry" => {
                i += 1;
                engram_path = args.get(i).cloned().unwrap_or_default();
            }
            "--engram-mid" => {
                i += 1;
                engram_mid_path = args.get(i).cloned().unwrap_or_default();
            }
            "--gtok" => {
                i += 1;
                gtok_path = args.get(i).cloned().unwrap_or_default();
            }
            "--lora" => {
                i += 1;
                lora_path = args.get(i).cloned().unwrap_or_default();
            }
            "--tokens" => {
                i += 1;
                tokens_str = args.get(i).cloned().unwrap_or_default();
            }
            "--text" => {
                i += 1;
                text_str = args.get(i).cloned().unwrap_or_default();
            }
            "--prompt" => {
                i += 1;
                prompt_str = args.get(i).cloned().unwrap_or_default();
            }
            "--sender" => {
                i += 1;
                sender_id = args.get(i).cloned().unwrap_or_default();
            }
            "--saved-contact" => {
                saved_contact = true;
            }
            "--explain" => {
                explain = true;
            }
            "--encode-only" => {
                encode_only = true;
            }
            "--stdin-jsonl" => {
                stdin_jsonl = true;
            }
            "--bench" => {
                i += 1;
                bench_iters = args
                    .get(i)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1)
                    .max(1);
            }
            "--generate" => {
                i += 1;
                generate_max = args
                    .get(i)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(64);
            }
            "--json" => {
                json_mode = true;
            }
            "--no-early-exit" => {
                early_exit = false;
            }
            "--bench-ll" => {
                bench_ll = true;
            }
            "--top1" => {
                top1_mode = true;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    let eng_opt = if engram_path.is_empty() {
        None
    } else {
        Some(engram_path.as_str())
    };
    let eng_mid_opt = if engram_mid_path.is_empty() {
        None
    } else {
        Some(engram_mid_path.as_str())
    };

    // Mode 4: Pure-Rust tokenizer parity verification
    if encode_only {
        if gtok_path.is_empty() {
            eprintln!("--encode-only requires --gtok <path.gtok>");
            process::exit(2);
        }
        let tok = GuardianTokenizer::load(&gtok_path).unwrap_or_else(|e| {
            eprintln!("Tokenizer load error: {e}");
            process::exit(1);
        });
        let (prepared, _) = prepare_slm_input(&text_str);
        let ids = tok.encode_sft_prompt(&prepared, 240);
        let csv: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
        println!("{}", csv.join(","));
        return;
    }

    // Mode 5: Persistent Streaming JSONL Batch Mode (loads weights ONCE for 1,000+ msg emulator runs!)
    if stdin_jsonl {
        if gslm_path.is_empty() || gtok_path.is_empty() {
            eprintln!("--stdin-jsonl requires --gslm <file.gslm> and --gtok <file.gtok>");
            process::exit(2);
        }
        let t_load = Instant::now();
        let mut engine =
            LoopedGuardianEngine::load_with_dual_engram(&gslm_path, eng_opt, eng_mid_opt)
                .unwrap_or_else(|e| {
                    eprintln!("Load error: {e}");
                    process::exit(1);
                });
        if !lora_path.is_empty() {
            engine.load_adapter(&lora_path).unwrap_or_else(|e| {
                eprintln!("LoRA load error: {e}");
                process::exit(1);
            });
        }
        let tok = GuardianTokenizer::load(&gtok_path).unwrap_or_else(|e| {
            eprintln!("Tokenizer load error: {e}");
            process::exit(1);
        });
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let mem0 = get_process_memory();
        let stdout = io::stdout();
        let mut out_lock = stdout.lock();
        let _ = writeln!(
            out_lock,
            "{{\"ready\":true,\"model\":{},\"active_adapter\":{},\"dual_engram\":{},\"load_ms\":{:.3},\"weight_ram_mb\":{:.3},\"rss_mb\":{:.3},\"peak_rss_mb\":{:.3}}}",
            json_escape(&engine.cfg.name),
            json_escape(engine.active_adapter_name().unwrap_or("none")),
            engine.has_dual_engram_loaded(),
            load_ms,
            (engine.total_weight_ram_bytes() as f64) / (1024.0 * 1024.0),
            (mem0.current_rss_bytes as f64) / (1024.0 * 1024.0),
            (mem0.peak_rss_bytes as f64) / (1024.0 * 1024.0),
        );
        let _ = out_lock.flush();

        let stdin = io::stdin();
        for line_res in stdin.lock().lines() {
            let line = match line_res {
                Ok(l) => l,
                Err(_) => break,
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let obj = match parse_json(trimmed) {
                Ok(v) => v,
                Err(e) => {
                    let _ = writeln!(out_lock, "{{\"ok\":false,\"error\":{}}}", json_escape(&e));
                    let _ = out_lock.flush();
                    continue;
                }
            };
            let req_id = obj
                .get("id")
                .ok()
                .and_then(|v| v.as_str().ok())
                .unwrap_or("");
            if let Ok(cmd_val) = obj.get("cmd") {
                let cmd = cmd_val.as_str().unwrap_or("");
                match cmd {
                    "quit" => break,
                    "load_adapter" => {
                        let path = obj
                            .get("path")
                            .ok()
                            .and_then(|v| v.as_str().ok())
                            .unwrap_or("");
                        let t_swap = Instant::now();
                        let res = if path.is_empty() {
                            engine.set_adapter(None);
                            Ok("none".to_string())
                        } else {
                            engine.load_adapter(path)
                        };
                        let swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0;
                        let mem = get_process_memory();
                        match res {
                            Ok(name) => {
                                let _ = writeln!(
                                    out_lock,
                                    "{{\"ok\":true,\"id\":{},\"cmd\":\"load_adapter\",\"active_adapter\":{},\"swap_ms\":{:.3},\"rss_mb\":{:.3},\"peak_rss_mb\":{:.3}}}",
                                    json_escape(req_id),
                                    json_escape(&name),
                                    swap_ms,
                                    (mem.current_rss_bytes as f64) / (1024.0 * 1024.0),
                                    (mem.peak_rss_bytes as f64) / (1024.0 * 1024.0),
                                );
                            }
                            Err(e) => {
                                let _ = writeln!(
                                    out_lock,
                                    "{{\"ok\":false,\"id\":{},\"cmd\":\"load_adapter\",\"error\":{}}}",
                                    json_escape(req_id),
                                    json_escape(&e),
                                );
                            }
                        }
                        let _ = out_lock.flush();
                        continue;
                    }
                    "set_engram" => {
                        let en = obj
                            .get("enabled")
                            .ok()
                            .and_then(|v| v.as_bool().ok())
                            .unwrap_or(true);
                        engine.set_engram_enabled(en);
                        let _ = writeln!(
                            out_lock,
                            "{{\"ok\":true,\"id\":{},\"cmd\":\"set_engram\",\"engram_enabled\":{}}}",
                            json_escape(req_id),
                            en,
                        );
                        let _ = out_lock.flush();
                        continue;
                    }
                    _ => {
                        let _ = writeln!(
                            out_lock,
                            "{{\"ok\":false,\"id\":{},\"error\":\"unknown cmd\"}}",
                            json_escape(req_id),
                        );
                        let _ = out_lock.flush();
                        continue;
                    }
                }
            }

            let prompt = match obj.get("prompt").and_then(|v| v.as_str()) {
                Ok(p) => p,
                Err(e) => {
                    let _ = writeln!(
                        out_lock,
                        "{{\"ok\":false,\"id\":{},\"error\":{}}}",
                        json_escape(req_id),
                        json_escape(&e),
                    );
                    let _ = out_lock.flush();
                    continue;
                }
            };
            let max_tokens = obj
                .get("max_tokens")
                .ok()
                .and_then(|v| v.as_usize().ok())
                .unwrap_or(generate_max);
            let row_early_exit = obj
                .get("early_exit")
                .ok()
                .and_then(|v| v.as_bool().ok())
                .unwrap_or(early_exit);

            let (def_pre, def_suf) = engine
                .active_adapter()
                .and_then(|a| a.delimiters.as_ref())
                .map(|(p, s)| (p.as_str(), s.as_str()))
                .unwrap_or(("User:\n", "\nAssistant:"));
            let mut pre_owned = def_pre.to_string();
            let mut suf_owned = def_suf.to_string();
            if let Ok(delims) = obj.get("delimiters").and_then(|v| v.as_array()) {
                if delims.len() == 2 {
                    if let (Ok(p), Ok(s)) = (delims[0].as_str(), delims[1].as_str()) {
                        pre_owned = p.to_string();
                        suf_owned = s.to_string();
                    }
                }
            }
            let def_obf = engine
                .active_adapter()
                .map(|a| a.verdict_ids.is_some() || a.task.as_deref() == Some("shield_5class"))
                .unwrap_or(false);
            let use_obf_prefix = obj
                .get("use_obf_prefix")
                .ok()
                .and_then(|v| v.as_bool().ok())
                .unwrap_or(def_obf);
            let user_in = if use_obf_prefix {
                format_obf_prefix_readable(prompt)
            } else {
                prompt.trim().to_string()
            };
            let reserve = max_tokens.max(32) + 24;
            let max_user_toks = engine.cfg.max_seq_len.saturating_sub(reserve).max(32);
            let prompt_ids = tok.encode_glora_prompt(&pre_owned, &user_in, &suf_owned, max_user_toks);
            let adapter_name = engine.active_adapter_name().unwrap_or("none");

            // Optional generic K-class 1-token scoring (Shield / Router-4 / Ops-18)
            let class_ids_opt: Option<Vec<usize>> = obj
                .get("class_ids")
                .ok()
                .and_then(|v| v.as_array().ok())
                .map(|arr| arr.iter().filter_map(|x| x.as_usize().ok()).collect::<Vec<_>>())
                .filter(|v| !v.is_empty());

            if let Some(cids) = class_ids_opt {
                let t0 = Instant::now();
                match engine.score_class_ids(&prompt_ids, &cids, row_early_exit) {
                    Ok(res) => {
                        let lat_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let mem = get_process_memory();
                        let probs_json: Vec<String> = res.probs.iter().map(|p| format!("{:.6}", p)).collect();
                        let _ = writeln!(
                            out_lock,
                            "{{\"ok\":true,\"id\":{},\"mode\":\"classify_k\",\"active_adapter\":{},\"prompt_tokens\":{},\"best_idx\":{},\"best_token_id\":{},\"probs\":[{}],\"loops_used\":{},\"engram_bytes_read\":{},\"latency_ms\":{:.3},\"rss_mb\":{:.3},\"peak_rss_mb\":{:.3}}}",
                            json_escape(req_id),
                            json_escape(adapter_name),
                            prompt_ids.len(),
                            res.best_idx,
                            res.best_token_id,
                            probs_json.join(","),
                            res.loops_used,
                            res.engram_io.bytes_read,
                            lat_ms,
                            (mem.current_rss_bytes as f64) / (1024.0 * 1024.0),
                            (mem.peak_rss_bytes as f64) / (1024.0 * 1024.0),
                        );
                    }
                    Err(e) => {
                        let _ = writeln!(
                            out_lock,
                            "{{\"ok\":false,\"id\":{},\"error\":{}}}",
                            json_escape(req_id),
                            json_escape(&e),
                        );
                    }
                }
            } else if max_tokens > 0 {
                let t0 = Instant::now();
                match engine.generate_ids_with_stats(&prompt_ids, TOK_EOS, max_tokens, row_early_exit) {
                    Ok(gen_res) => {
                        let lat_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let generated_text = tok.decode(&gen_res.token_ids, true).trim().to_string();
                        let mem = get_process_memory();
                        let tok_s = if lat_ms > 0.0 {
                            (gen_res.token_ids.len() as f64) / (lat_ms / 1000.0)
                        } else {
                            0.0
                        };
                        let _ = writeln!(
                            out_lock,
                            "{{\"ok\":true,\"id\":{},\"mode\":\"generate\",\"active_adapter\":{},\"prompt_tokens\":{},\"generated_tokens\":{},\"generated_text\":{},\"avg_loops\":{:.3},\"engram_bytes_read\":{},\"latency_ms\":{:.3},\"tok_per_sec\":{:.2},\"rss_mb\":{:.3},\"peak_rss_mb\":{:.3}}}",
                            json_escape(req_id),
                            json_escape(adapter_name),
                            prompt_ids.len(),
                            gen_res.token_ids.len(),
                            json_escape(&generated_text),
                            gen_res.avg_loops,
                            gen_res.engram_io.bytes_read,
                            lat_ms,
                            tok_s,
                            (mem.current_rss_bytes as f64) / (1024.0 * 1024.0),
                            (mem.peak_rss_bytes as f64) / (1024.0 * 1024.0),
                        );
                    }
                    Err(e) => {
                        let _ = writeln!(
                            out_lock,
                            "{{\"ok\":false,\"id\":{},\"error\":{}}}",
                            json_escape(req_id),
                            json_escape(&e),
                        );
                    }
                }
            } else {
                let t0 = Instant::now();
                match engine.score_tokens_fast(&prompt_ids, row_early_exit) {
                    Ok(res) => {
                        let lat_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let mem = get_process_memory();
                        let _ = writeln!(
                            out_lock,
                            "{{\"ok\":true,\"id\":{},\"mode\":\"classify\",\"active_adapter\":{},\"prompt_tokens\":{},\"verdict\":{},\"risk_prob\":{:.6},\"prob_safe\":{:.6},\"prob_transaction\":{:.6},\"prob_promo\":{:.6},\"prob_suspicious\":{:.6},\"prob_phishing\":{:.6},\"loops_used\":{},\"engram_bytes_read\":{},\"latency_ms\":{:.3},\"rss_mb\":{:.3},\"peak_rss_mb\":{:.3}}}",
                            json_escape(req_id),
                            json_escape(adapter_name),
                            prompt_ids.len(),
                            json_escape(res.verdict),
                            res.risk_prob,
                            res.prob_safe,
                            res.prob_transaction,
                            res.prob_promo,
                            res.prob_suspicious,
                            res.prob_phishing,
                            res.loops_used,
                            res.engram_io.bytes_read,
                            lat_ms,
                            (mem.current_rss_bytes as f64) / (1024.0 * 1024.0),
                            (mem.peak_rss_bytes as f64) / (1024.0 * 1024.0),
                        );
                    }
                    Err(e) => {
                        let _ = writeln!(
                            out_lock,
                            "{{\"ok\":false,\"id\":{},\"error\":{}}}",
                            json_escape(req_id),
                            json_escape(&e),
                        );
                    }
                }
            }
            let _ = out_lock.flush();
        }
        return;
    }

    // Mode 2: Full End-to-End Mobile SDK (`GuardianShield`)
    if !text_str.is_empty() {
        if gslm_path.is_empty() || gtok_path.is_empty() {
            eprintln!("--text mode requires --gslm <file.gslm> and --gtok <file.gtok>");
            process::exit(2);
        }
        let mut shield =
            GuardianShield::load_with_dual_engram(&gslm_path, eng_opt, eng_mid_opt, &gtok_path)
                .unwrap_or_else(|e| {
                    eprintln!("Shield load error: {e}");
                    process::exit(1);
                });
        if !lora_path.is_empty() {
            shield.load_adapter(&lora_path).unwrap_or_else(|e| {
                eprintln!("LoRA load error: {e}");
                process::exit(1);
            });
        }
        let report = shield
            .scan_message(&text_str, &sender_id, saved_contact, explain)
            .unwrap_or_else(|e| {
                eprintln!("Scan error: {e}");
                process::exit(1);
            });
        if json_mode {
            println!("{}", report.to_json());
        } else {
            println!("=== MODL - 25M Pure-Rust Mobile SDK ===");
            println!(
                "  Verdict       : {} (risk={:.2}% | neural={})",
                report.final_verdict,
                report.risk_prob * 100.0,
                report.neural_executed
            );
            println!(
                "  Family Guard  : saved={} | fast_cleared={} | hijack_override={}",
                report.family_guard.is_saved_contact,
                report.family_guard.fast_cleared,
                report.family_guard.hijack_override_triggered
            );
            println!(
                "  Telemetry     : {} tokens | {}/{} loops | pread={:.2} KB | {:.2} ms | PeakRSS={:.2} MB",
                report.token_count,
                report.loops_used,
                report.max_loops,
                (report.engram_bytes_read as f64) / 1024.0,
                report.latency_ms,
                report.peak_rss_mb
            );
            if !report.explanation.is_empty() {
                println!("  Explanation   : {}", report.explanation);
            }
        }
        return;
    }

    // Mode 3: Direct `.glora` Specialist Prompt Mode (--prompt with optional --generate)
    if !prompt_str.is_empty() {
        if gslm_path.is_empty() || gtok_path.is_empty() {
            eprintln!("--prompt mode requires --gslm <file.gslm> and --gtok <file.gtok>");
            process::exit(2);
        }
        let t_load = Instant::now();
        let mut engine =
            LoopedGuardianEngine::load_with_dual_engram(&gslm_path, eng_opt, eng_mid_opt)
                .unwrap_or_else(|e| {
                    eprintln!("Load error: {e}");
                    process::exit(1);
                });
        if !lora_path.is_empty() {
            engine.load_adapter(&lora_path).unwrap_or_else(|e| {
                eprintln!("LoRA load error: {e}");
                process::exit(1);
            });
        }
        let tok = GuardianTokenizer::load(&gtok_path).unwrap_or_else(|e| {
            eprintln!("Tokenizer load error: {e}");
            process::exit(1);
        });
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let (pre, suf) = engine
            .active_adapter()
            .and_then(|a| a.delimiters.as_ref())
            .map(|(p, s)| (p.as_str(), s.as_str()))
            .unwrap_or(("User:\n", "\nAssistant:"));
        let use_obf_prefix = engine
            .active_adapter()
            .map(|a| a.verdict_ids.is_some() || a.task.as_deref() == Some("shield_5class"))
            .unwrap_or(false);
        let user_in = if use_obf_prefix {
            format_obf_prefix_readable(&prompt_str)
        } else {
            prompt_str.trim().to_string()
        };
        let reserve = generate_max.max(32) + 24;
        let max_user_toks = engine.cfg.max_seq_len.saturating_sub(reserve).max(32);
        let prompt_ids = tok.encode_glora_prompt(pre, &user_in, suf, max_user_toks);

        let adapter_name = engine.active_adapter_name().unwrap_or("none");
        if generate_max > 0 {
            let (gen_res, avg_ms) = if bench_iters == 1 {
                let t0 = Instant::now();
                let res = engine
                    .generate_ids_with_stats(&prompt_ids, TOK_EOS, generate_max, early_exit)
                    .unwrap_or_else(|e| {
                        eprintln!("Generation error: {e}");
                        process::exit(1);
                    });
                (res, t0.elapsed().as_secs_f64() * 1000.0)
            } else {
                let mut res = engine
                    .generate_ids_with_stats(&prompt_ids, TOK_EOS, generate_max, early_exit)
                    .unwrap_or_else(|e| {
                        eprintln!("Generation error: {e}");
                        process::exit(1);
                    });
                let t0 = Instant::now();
                for _ in 0..bench_iters {
                    res = engine
                        .generate_ids_with_stats(&prompt_ids, TOK_EOS, generate_max, early_exit)
                        .unwrap_or_else(|e| {
                            eprintln!("Generation error: {e}");
                            process::exit(1);
                        });
                }
                (res, (t0.elapsed().as_secs_f64() * 1000.0) / (bench_iters as f64))
            };
            let generated_text = tok.decode(&gen_res.token_ids, true).trim().to_string();
            let mem = get_process_memory();
            let weight_mb = (engine.total_weight_ram_bytes() as f64) / (1024.0 * 1024.0);
            let rss_mb = (mem.current_rss_bytes as f64) / (1024.0 * 1024.0);
            let peak_rss_mb = (mem.peak_rss_bytes as f64) / (1024.0 * 1024.0);
            let pread_kb = (gen_res.engram_io.bytes_read as f64) / 1024.0;
            let tok_per_sec = if avg_ms > 0.0 {
                (gen_res.token_ids.len() as f64) / (avg_ms / 1000.0)
            } else {
                0.0
            };

            if json_mode {
                println!(
                    "{{\"mode\":\"generate\",\"active_adapter\":{},\"dual_engram\":{},\"prompt_tokens\":{},\"generated_tokens\":{},\"generated_text\":{},\"avg_loops\":{:.3},\"mean_engram_gate\":{:.6},\"mean_engram_mid_gate\":{:.6},\"engram_bytes_read\":{},\"engram_unique_rows\":{},\"load_ms\":{:.3},\"avg_latency_ms\":{:.3},\"tok_per_sec\":{:.2},\"weight_ram_mb\":{:.3},\"rss_mb\":{:.3},\"peak_rss_mb\":{:.3}}}",
                    json_escape(adapter_name),
                    engine.has_dual_engram_loaded(),
                    prompt_ids.len(),
                    gen_res.token_ids.len(),
                    json_escape(&generated_text),
                    gen_res.avg_loops,
                    gen_res.mean_engram_gate,
                    gen_res.mean_engram_mid_gate,
                    gen_res.engram_io.bytes_read,
                    gen_res.engram_io.unique_rows_read,
                    load_ms,
                    avg_ms,
                    tok_per_sec,
                    weight_mb,
                    rss_mb,
                    peak_rss_mb,
                );
            } else {
                println!("=== MODL - 25M Pure-Rust Generation ===");
                println!(
                    "  Model/Adapter : {} | adapter={} | dual_engram={} | prompt={} tok",
                    engine.cfg.name,
                    adapter_name,
                    engine.has_dual_engram_loaded(),
                    prompt_ids.len()
                );
                println!("  Output ({} tok): {}", gen_res.token_ids.len(), generated_text);
                println!(
                    "  Loop & Engram : avg_loops={:.2}/{} | alpha_entry={:.4} alpha_mid={:.4} | flash pread={:.2} KB ({} rows)",
                    gen_res.avg_loops,
                    engine.cfg.max_loops,
                    gen_res.mean_engram_gate,
                    gen_res.mean_engram_mid_gate,
                    pread_kb,
                    gen_res.engram_io.unique_rows_read
                );
                println!(
                    "  Speed & RAM   : load={:.2} ms | gen={:.2} ms ({:.2} tok/s) | weights={:.2} MB | Peak RSS={:.2} MB",
                    load_ms, avg_ms, tok_per_sec, weight_mb, peak_rss_mb
                );
            }
        } else {
            let mut last_res = engine
                .score_tokens_fast(&prompt_ids, early_exit)
                .unwrap_or_else(|e| {
                    eprintln!("Inference error: {e}");
                    process::exit(1);
                });
            let t_bench = Instant::now();
            for _ in 0..bench_iters {
                last_res = engine
                    .score_tokens_fast(&prompt_ids, early_exit)
                    .unwrap_or_else(|e| {
                        eprintln!("Inference error: {e}");
                        process::exit(1);
                    });
            }
            let avg_ms = (t_bench.elapsed().as_secs_f64() * 1000.0) / (bench_iters as f64);
            let mem = get_process_memory();
            let weight_mb = (engine.total_weight_ram_bytes() as f64) / (1024.0 * 1024.0);
            let rss_mb = (mem.current_rss_bytes as f64) / (1024.0 * 1024.0);
            let peak_rss_mb = (mem.peak_rss_bytes as f64) / (1024.0 * 1024.0);
            let pread_kb = (last_res.engram_io.bytes_read as f64) / 1024.0;

            if json_mode {
                println!(
                    "{{\"mode\":\"classify\",\"active_adapter\":{},\"dual_engram\":{},\"prompt_tokens\":{},\"verdict\":{},\"risk_prob\":{:.6},\"prob_safe\":{:.6},\"prob_transaction\":{:.6},\"prob_promo\":{:.6},\"prob_suspicious\":{:.6},\"prob_phishing\":{:.6},\"loops_used\":{},\"mean_engram_gate\":{:.6},\"mean_engram_mid_gate\":{:.6},\"engram_bytes_read\":{},\"engram_unique_rows\":{},\"load_ms\":{:.3},\"avg_latency_ms\":{:.3},\"weight_ram_mb\":{:.3},\"rss_mb\":{:.3},\"peak_rss_mb\":{:.3}}}",
                    json_escape(adapter_name),
                    engine.has_dual_engram_loaded(),
                    prompt_ids.len(),
                    json_escape(last_res.verdict),
                    last_res.risk_prob,
                    last_res.prob_safe,
                    last_res.prob_transaction,
                    last_res.prob_promo,
                    last_res.prob_suspicious,
                    last_res.prob_phishing,
                    last_res.loops_used,
                    last_res.mean_engram_gate,
                    last_res.mean_engram_mid_gate,
                    last_res.engram_io.bytes_read,
                    last_res.engram_io.unique_rows_read,
                    load_ms,
                    avg_ms,
                    weight_mb,
                    rss_mb,
                    peak_rss_mb,
                );
            } else {
                println!("=== MODL - 25M Pure-Rust Classifier ===");
                println!(
                    "  Model/Adapter : {} | adapter={} | dual_engram={} | {} tokens",
                    engine.cfg.name,
                    adapter_name,
                    engine.has_dual_engram_loaded(),
                    prompt_ids.len()
                );
                println!(
                    "  Verdict       : {} (risk={:.2}% | SAFE={:.2}% TXN={:.2}% PROMO={:.2}% SUSP={:.2}% PHISH={:.2}%)",
                    last_res.verdict,
                    last_res.risk_prob * 100.0,
                    last_res.prob_safe * 100.0,
                    last_res.prob_transaction * 100.0,
                    last_res.prob_promo * 100.0,
                    last_res.prob_suspicious * 100.0,
                    last_res.prob_phishing * 100.0,
                );
                println!(
                    "  Loop & Engram : {}/{} loops | alpha_entry={:.4} alpha_mid={:.4} | flash pread={:.2} KB ({} rows)",
                    last_res.loops_used,
                    engine.cfg.max_loops,
                    last_res.mean_engram_gate,
                    last_res.mean_engram_mid_gate,
                    pread_kb,
                    last_res.engram_io.unique_rows_read
                );
                println!(
                    "  Speed & RAM   : load={:.2} ms | inference={:.2} ms/msg (avg of {}) | weights={:.2} MB | Peak RSS={:.2} MB",
                    load_ms, avg_ms, bench_iters, weight_mb, peak_rss_mb
                );
            }
        }
        return;
    }

    // Mode 1: Raw token-ID mode (parity benchmark) or --bench-ll
    if bench_ll {
        if gslm_path.is_empty() {
            eprintln!("--bench-ll requires --gslm <file.gslm>");
            process::exit(2);
        }
        let t_load = Instant::now();
        let mut engine =
            LoopedGuardianEngine::load_with_dual_engram(&gslm_path, eng_opt, eng_mid_opt)
                .unwrap_or_else(|e| {
                    eprintln!("Load error: {e}");
                    process::exit(1);
                });
        if !lora_path.is_empty() {
            engine.load_adapter(&lora_path).unwrap_or_else(|e| {
                eprintln!("LoRA load error: {e}");
                process::exit(1);
            });
        }
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let reps = bench_iters.max(1);
        let mut rows = Vec::new();
        for &(pp, tg) in &[(128usize, 0usize), (512usize, 0usize), (0usize, 128usize)] {
            if pp > engine.cfg.max_seq_len || tg > engine.cfg.max_seq_len {
                continue;
            }
            // 1 warmup + reps timed runs
            engine.bench_exact_pp_tg(pp, tg).unwrap_or_else(|e| {
                eprintln!("Bench warmup error: {e}");
                process::exit(1);
            });
            let mut ts_list = Vec::with_capacity(reps);
            let mut last_io_bytes = 0usize;
            for _ in 0..reps {
                let (ms, io) = engine.bench_exact_pp_tg(pp, tg).unwrap_or_else(|e| {
                    eprintln!("Bench error: {e}");
                    process::exit(1);
                });
                last_io_bytes = io.bytes_read;
                let n_tok = if pp > 0 { pp } else { tg } as f64;
                ts_list.push(n_tok / (ms / 1000.0).max(1e-9));
            }
            let mean_ts: f64 = ts_list.iter().sum::<f64>() / (ts_list.len() as f64);
            let var: f64 = if ts_list.len() > 1 {
                ts_list.iter().map(|v| (v - mean_ts).powi(2)).sum::<f64>()
                    / ((ts_list.len() - 1) as f64)
            } else {
                0.0
            };
            let std_ts = var.sqrt();
            rows.push(format!(
                "{{\"model\":{},\"n_prompt\":{},\"n_gen\":{},\"avg_ts\":{:.2},\"stddev_ts\":{:.2},\"engram_bytes\":{}}}",
                json_escape(&gslm_path),
                pp,
                tg,
                mean_ts,
                std_ts,
                last_io_bytes,
            ));
        }
        let mem = get_process_memory();
        println!(
            "{{\"mode\":\"bench_ll\",\"load_ms\":{:.2},\"active_loops\":{},\"weight_ram_mb\":{:.2},\"rss_mb\":{:.2},\"peak_rss_mb\":{:.2},\"results\":[{}]}}",
            load_ms,
            engine.active_loops,
            (engine.total_weight_ram_bytes() as f64) / (1024.0 * 1024.0),
            (mem.current_rss_bytes as f64) / (1024.0 * 1024.0),
            (mem.peak_rss_bytes as f64) / (1024.0 * 1024.0),
            rows.join(","),
        );
        return;
    }

    if gslm_path.is_empty() || tokens_str.is_empty() {
        eprintln!(
            "Usage: guardian_rs --gslm <file.gslm> [--engram <file.engram>] [--engram-mid <file_mid.engram>] [--lora <file.glora>] (--tokens 1,5,... | --gtok <file.gtok> --text \"...\" | --gtok <file.gtok> --prompt \"...\" [--generate N]) [--bench N] [--json]"
        );
        process::exit(2);
    }

    let token_ids: Vec<u32> = tokens_str
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<u32>().expect("Invalid token ID"))
        .collect();

    let t_load = Instant::now();
    let mut engine = LoopedGuardianEngine::load_with_dual_engram(&gslm_path, eng_opt, eng_mid_opt)
        .unwrap_or_else(|e| {
            eprintln!("Load error: {e}");
            process::exit(1);
        });
    if !lora_path.is_empty() {
        engine.load_adapter(&lora_path).unwrap_or_else(|e| {
            eprintln!("LoRA load error: {e}");
            process::exit(1);
        });
    }
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let adapter_name = engine.active_adapter_name().unwrap_or("none");

    if top1_mode {
        // Warmup 1 pass + bench_iters timed passes for exact median/min/max & full-vocab top-1 parity
        let (mut best_id, mut best_prob, mut loops_used, mut last_io) = engine
            .top1_full_vocab(&token_ids, early_exit)
            .unwrap_or_else(|e| {
                eprintln!("Top1 error: {e}");
                process::exit(1);
            });
        let mut lat_ms = Vec::with_capacity(bench_iters);
        for _ in 0..bench_iters {
            let t0 = Instant::now();
            let res = engine
                .top1_full_vocab(&token_ids, early_exit)
                .unwrap_or_else(|e| {
                    eprintln!("Top1 error: {e}");
                    process::exit(1);
                });
            lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            best_id = res.0;
            best_prob = res.1;
            loops_used = res.2;
            last_io = res.3;
        }
        lat_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_ms = if lat_ms.len() % 2 == 0 {
            0.5 * (lat_ms[lat_ms.len() / 2 - 1] + lat_ms[lat_ms.len() / 2])
        } else {
            lat_ms[lat_ms.len() / 2]
        };
        let min_ms = lat_ms[0];
        let max_ms = *lat_ms.last().unwrap_or(&med_ms);
        let safe_prob = if best_prob.is_finite() { best_prob } else { 0.0 };
        let mem = get_process_memory();
        println!(
            "{{\"mode\":\"top1\",\"active_adapter\":{},\"top1_id\":{},\"top1_prob\":{:.5},\"loops_used\":{},\"prompt_tokens\":{},\"engram_bytes_read\":{},\"engram_unique_rows\":{},\"load_ms\":{:.2},\"warm_median_ms\":{:.2},\"warm_min_ms\":{:.2},\"warm_max_ms\":{:.2},\"weight_ram_mb\":{:.2},\"rss_mb\":{:.2},\"peak_rss_mb\":{:.2}}}",
            json_escape(adapter_name),
            best_id,
            safe_prob,
            loops_used,
            token_ids.len(),
            last_io.bytes_read,
            last_io.unique_rows_read,
            load_ms,
            med_ms,
            min_ms,
            max_ms,
            (engine.total_weight_ram_bytes() as f64) / (1024.0 * 1024.0),
            (mem.current_rss_bytes as f64) / (1024.0 * 1024.0),
            (mem.peak_rss_bytes as f64) / (1024.0 * 1024.0),
        );
        return;
    }

    if generate_max > 0 {
        let t0 = Instant::now();
        let gen_res = engine
            .generate_ids_with_stats(&token_ids, TOK_EOS, generate_max, early_exit)
            .unwrap_or_else(|e| {
                eprintln!("Generation error: {e}");
                process::exit(1);
            });
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let decoded = if !gtok_path.is_empty() {
            GuardianTokenizer::load(&gtok_path)
                .map(|t| t.decode(&gen_res.token_ids, true).trim().to_string())
                .unwrap_or_default()
        } else {
            String::new()
        };
        let mem = get_process_memory();
        let weight_mb = (engine.total_weight_ram_bytes() as f64) / (1024.0 * 1024.0);
        let rss_mb = (mem.current_rss_bytes as f64) / (1024.0 * 1024.0);
        let peak_rss_mb = (mem.peak_rss_bytes as f64) / (1024.0 * 1024.0);
        let ids_csv: Vec<String> = gen_res.token_ids.iter().map(|x| x.to_string()).collect();
        if json_mode {
            println!(
                "{{\"mode\":\"generate\",\"active_adapter\":{},\"dual_engram\":{},\"generated_ids\":[{}],\"generated_text\":{},\"avg_loops\":{:.3},\"mean_engram_gate\":{:.6},\"mean_engram_mid_gate\":{:.6},\"engram_bytes_read\":{},\"engram_unique_rows\":{},\"load_ms\":{:.3},\"avg_latency_ms\":{:.3},\"weight_ram_mb\":{:.3},\"rss_mb\":{:.3},\"peak_rss_mb\":{:.3}}}",
                json_escape(adapter_name),
                engine.has_dual_engram_loaded(),
                ids_csv.join(","),
                json_escape(&decoded),
                gen_res.avg_loops,
                gen_res.mean_engram_gate,
                gen_res.mean_engram_mid_gate,
                gen_res.engram_io.bytes_read,
                gen_res.engram_io.unique_rows_read,
                load_ms,
                avg_ms,
                weight_mb,
                rss_mb,
                peak_rss_mb,
            );
        } else {
            println!("Generated IDs: [{}]", ids_csv.join(", "));
            if !decoded.is_empty() {
                println!("Decoded: {}", decoded);
            }
        }
        return;
    }

    let mut last_res = engine
        .score_tokens_fast(&token_ids, early_exit)
        .unwrap_or_else(|e| {
            eprintln!("Inference error: {e}");
            process::exit(1);
        });

    let t_bench = Instant::now();
    for _ in 0..bench_iters {
        last_res = engine
            .score_tokens_fast(&token_ids, early_exit)
            .unwrap_or_else(|e| {
                eprintln!("Inference error: {e}");
                process::exit(1);
            });
    }
    let avg_ms = (t_bench.elapsed().as_secs_f64() * 1000.0) / (bench_iters as f64);

    let mem = get_process_memory();
    let weight_mb = (engine.total_weight_ram_bytes() as f64) / (1024.0 * 1024.0);
    let rss_mb = (mem.current_rss_bytes as f64) / (1024.0 * 1024.0);
    let peak_rss_mb = (mem.peak_rss_bytes as f64) / (1024.0 * 1024.0);
    let pread_kb = (last_res.engram_io.bytes_read as f64) / 1024.0;

    if json_mode {
        println!(
            "{{\"verdict\":{},\"active_adapter\":{},\"dual_engram\":{},\"risk_prob\":{:.6},\"prob_safe\":{:.6},\"prob_transaction\":{:.6},\"prob_promo\":{:.6},\"prob_suspicious\":{:.6},\"prob_phishing\":{:.6},\"loops_used\":{},\"mean_engram_gate\":{:.6},\"mean_engram_mid_gate\":{:.6},\"engram_bytes_read\":{},\"engram_unique_rows\":{},\"load_ms\":{:.3},\"avg_latency_ms\":{:.3},\"weight_ram_mb\":{:.3},\"rss_mb\":{:.3},\"peak_rss_mb\":{:.3}}}",
            json_escape(last_res.verdict),
            json_escape(adapter_name),
            engine.has_dual_engram_loaded(),
            last_res.risk_prob,
            last_res.prob_safe,
            last_res.prob_transaction,
            last_res.prob_promo,
            last_res.prob_suspicious,
            last_res.prob_phishing,
            last_res.loops_used,
            last_res.mean_engram_gate,
            last_res.mean_engram_mid_gate,
            last_res.engram_io.bytes_read,
            last_res.engram_io.unique_rows_read,
            load_ms,
            avg_ms,
            weight_mb,
            rss_mb,
            peak_rss_mb,
        );
    } else {
        println!("=== MODL - 25M Pure-Rust Engine ===");
        println!(
            "  Model         : {} | adapter={} | dual_engram={} ({} tokens)",
            engine.cfg.name,
            adapter_name,
            engine.has_dual_engram_loaded(),
            token_ids.len()
        );
        println!(
            "  Verdict       : {} (risk={:.2}% | SAFE={:.2}% TXN={:.2}% PROMO={:.2}% SUSP={:.2}% PHISH={:.2}%)",
            last_res.verdict,
            last_res.risk_prob * 100.0,
            last_res.prob_safe * 100.0,
            last_res.prob_transaction * 100.0,
            last_res.prob_promo * 100.0,
            last_res.prob_suspicious * 100.0,
            last_res.prob_phishing * 100.0
        );
        println!(
            "  Loop & Engram : {}/{} loops | alpha_entry={:.4} alpha_mid={:.4} | flash pread={:.2} KB ({} unique rows)",
            last_res.loops_used,
            engine.cfg.max_loops,
            last_res.mean_engram_gate,
            last_res.mean_engram_mid_gate,
            pread_kb,
            last_res.engram_io.unique_rows_read
        );
        println!(
            "  Speed         : load={:.2} ms | inference={:.2} ms/msg (avg of {} runs)",
            load_ms, avg_ms, bench_iters
        );
        println!(
            "  OS Memory     : weights={:.2} MB | Current RSS={:.2} MB | Peak RSS={:.2} MB",
            weight_mb, rss_mb, peak_rss_mb
        );
    }
}
