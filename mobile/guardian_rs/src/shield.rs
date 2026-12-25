//! MODL - 25M: Unified On-Device Message Shield SDK.
//!
//! Combines:
//!   1. Security Normalization & Adversarial Obfuscation Detection (`tier0.rs`)
//!   2. Tier-0 Deterministic Bouncer + Hijacked-Family-Account Guard (`tier0.rs`)
//!   3. Pure-Rust `Guardian-32k` ByteLevel BPE Tokenizer (`tokenizer.rs`)
//!   4. Zero-GC Looped Transformer + Flash Engram Q4_0 INT4 Engine (`model.rs`, `engram.rs`)
//!   5. Multi-Turn `ConversationRiskTracker` (`tracker.rs`)
//!
//! Runs identically on iOS (`ILMessageFilterExtension` / SwiftUI), Android (Kotlin/JNI),
//! desktop CLI, AND inside iPhone Safari via `wasm32-unknown-unknown`!

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use crate::mem::get_process_memory;
use crate::model::{
    LoopedGuardianEngine, V4_VERDICT_IDS, VERDICT_PHISH_ID, VERDICT_PROMO_ID, VERDICT_SAFE_ID,
    VERDICT_SUSP_ID, VERDICT_TXN_ID,
};
use crate::tier0::{
    analyze_tier0, evaluate_family_guard, format_obf_prefix_readable, prepare_slm_input,
    FamilyGuardResult, Tier0Result,
};
use crate::tokenizer::{GuardianTokenizer, TOK_EOS};
use crate::tracker::{ConversationRiskTracker, ThreadDecision};

pub struct GuardianShield {
    pub engine: LoopedGuardianEngine,
    pub tokenizer: GuardianTokenizer,
    pub tracker: ConversationRiskTracker,
}

#[derive(Debug, Clone)]
pub struct ScanReport {
    pub verdict_mode: &'static str,  // "3class" | "5class"
    pub final_verdict: &'static str, // "SAFE" | "TRANSACTION" | "PROMOTION" | "SUSPICIOUS" | "PHISHING"
    pub risk_prob: f32,
    pub prob_safe: f32,
    pub prob_transaction: f32,
    pub prob_promo: f32,
    pub prob_suspicious: f32,
    pub prob_phishing: f32,
    pub tier0: Tier0Result,
    pub family_guard: FamilyGuardResult,
    pub neural_executed: bool,
    pub loops_used: usize,
    pub max_loops: usize,
    pub mean_engram_gate: f32,
    pub engram_bytes_read: usize,
    pub engram_unique_rows: usize,
    pub token_count: usize,
    pub explanation: String,
    pub thread: Option<ThreadDecision>,
    pub latency_ms: f64,
    pub peak_rss_mb: f64,
    pub weight_ram_mb: f64,
}

impl GuardianShield {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load<P1: AsRef<Path>, P2: AsRef<Path>, P3: AsRef<Path>>(
        gslm_path: P1,
        engram_path: Option<P2>,
        gtok_path: P3,
    ) -> Result<Self, String> {
        Self::load_with_dual_engram(gslm_path, engram_path, None::<&Path>, gtok_path)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_with_dual_engram<
        P1: AsRef<Path>,
        P2: AsRef<Path>,
        P3: AsRef<Path>,
        P4: AsRef<Path>,
    >(
        gslm_path: P1,
        engram_path: Option<P2>,
        engram_mid_path: Option<P3>,
        gtok_path: P4,
    ) -> Result<Self, String> {
        let engine =
            LoopedGuardianEngine::load_with_dual_engram(gslm_path, engram_path, engram_mid_path)?;
        let tokenizer = GuardianTokenizer::load(gtok_path)?;
        Ok(Self {
            engine,
            tokenizer,
            tracker: ConversationRiskTracker::default(),
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_adapter<P: AsRef<Path>>(&mut self, path: P) -> Result<String, String> {
        self.engine.load_adapter(path)
    }

    pub fn from_bytes(
        gslm_bytes: &[u8],
        engram_bytes: Option<Vec<u8>>,
        gtok_bytes: &[u8],
    ) -> Result<Self, String> {
        let engine = LoopedGuardianEngine::from_bytes(gslm_bytes, engram_bytes)?;
        let tokenizer = GuardianTokenizer::from_bytes(gtok_bytes)?;
        Ok(Self {
            engine,
            tokenizer,
            tracker: ConversationRiskTracker::default(),
        })
    }

    pub fn reset_thread(&mut self, sender_id: &str) {
        if sender_id.is_empty() {
            self.tracker.clear_all();
        } else {
            self.tracker.reset_sender(sender_id);
        }
    }

    /// Encode raw text with obfuscation flags and prompt delimiters.
    pub fn encode_prompt(&self, raw_text: &str, max_msg_tokens: usize) -> Vec<u32> {
        if let Some((ref pre, ref suf)) = self
            .engine
            .active_adapter()
            .and_then(|a| a.delimiters.as_ref())
        {
            let prepared = format_obf_prefix_readable(raw_text);
            self.tokenizer
                .encode_glora_prompt(pre, &prepared, suf, max_msg_tokens)
        } else if self.engine.uses_v4_shield_base() {
            let prepared = format_obf_prefix_readable(raw_text);
            self.tokenizer
                .encode_glora_prompt("Message:\n", &prepared, "\nVerdict:", max_msg_tokens)
        } else {
            let (prepared, _) = prepare_slm_input(raw_text);
            self.tokenizer.encode_sft_prompt(&prepared, max_msg_tokens)
        }
    }

    /// Scan an incoming SMS/WhatsApp message end-to-end with Tier-0, Family Guard, Tier-1 Neural,
    /// Multi-Turn Watchlist Escalation, and optional Arabic/English explanation generation!
    pub fn scan_message(
        &mut self,
        text: &str,
        sender_id: &str,
        is_saved_contact: bool,
        explain: bool,
    ) -> Result<ScanReport, String> {
        #[cfg(not(target_arch = "wasm32"))]
        let t0_clock = Instant::now();

        let t0 = analyze_tier0(text);
        let family_guard = evaluate_family_guard(&t0, is_saved_contact);
        let weight_ram_mb = (self.engine.total_weight_ram_bytes() as f64) / (1024.0 * 1024.0);

        // Fast-clear saved family/friend contact ONLY when zero hijack/money/OTP/link triggers exist
        // AND the sender isn't already on Watchlist!
        let sender_on_watchlist = !sender_id.is_empty()
            && self
                .tracker
                .get_state(sender_id)
                .map_or(false, |st| st.accumulated_risk >= self.tracker.watch_threshold);

        if family_guard.fast_cleared && !sender_on_watchlist {
            let mem = get_process_memory();
            #[cfg(not(target_arch = "wasm32"))]
            let latency_ms = t0_clock.elapsed().as_secs_f64() * 1000.0;
            #[cfg(target_arch = "wasm32")]
            let latency_ms = 0.0;

            return Ok(ScanReport {
                verdict_mode: if self.engine.is_five_class() { "5class" } else { "3class" },
                final_verdict: "SAFE",
                risk_prob: 0.0,
                prob_safe: 1.0,
                prob_transaction: 0.0,
                prob_promo: 0.0,
                prob_suspicious: 0.0,
                prob_phishing: 0.0,
                tier0: t0,
                family_guard,
                neural_executed: false,
                loops_used: 0,
                max_loops: self.engine.cfg.max_loops,
                mean_engram_gate: 0.0,
                engram_bytes_read: 0,
                engram_unique_rows: 0,
                token_count: 0,
                explanation: if explain {
                    "Safe: Verified saved contact with no links, codes, or money requests.".to_string()
                } else {
                    String::new()
                },
                thread: None,
                latency_ms,
                peak_rss_mb: (mem.peak_rss_bytes as f64) / (1024.0 * 1024.0),
                weight_ram_mb,
            });
        }

        // Tier-1 Neural Scan (1-Pass Fast Score, full K loops: `early_exit = false` by default!)
        let max_msg = self.engine.cfg.max_seq_len.saturating_sub(16);
        let prompt_ids = self.encode_prompt(text, max_msg);
        let token_count = prompt_ids.len();
        let fast = self.engine.score_tokens_fast(&prompt_ids, false)?;

        let mut final_verdict = if t0.decision == "block"
            || matches!(fast.verdict, "<RISK_PHISHING>" | "PHISHING_SCAM")
        {
            "PHISHING"
        } else if t0.decision == "escalate"
            || matches!(fast.verdict, "<RISK_SUSPICIOUS>" | "PII_SUSPICIOUS")
            || fast.risk_prob >= 0.40
        {
            "SUSPICIOUS"
        } else if matches!(fast.verdict, "<SYSTEM>" | "TRANSACTION") {
            "TRANSACTION"
        } else if matches!(fast.verdict, "<URL>" | "PROMO_SPAM") {
            "PROMOTION"
        } else {
            "SAFE"
        };

        // Optional Multi-Turn Conversation Risk Accumulator
        let mut thread_dec: Option<ThreadDecision> = None;
        if !sender_id.is_empty() {
            let engine = &self.engine;
            let tokenizer = &self.tokenizer;
            let fast_verdict = fast.verdict;
            let fast_risk = fast.risk_prob;
            let dec = self.tracker.process_turn(sender_id, text, |msg| {
                if msg == text {
                    Ok((fast_verdict, fast_risk))
                } else {
                    let ids = if let Some((ref pre, ref suf)) =
                        engine.active_adapter().and_then(|a| a.delimiters.as_ref())
                    {
                        let prep = format_obf_prefix_readable(msg);
                        tokenizer.encode_glora_prompt(pre, &prep, suf, max_msg)
                    } else if engine.uses_v4_shield_base() {
                        let prep = format_obf_prefix_readable(msg);
                        tokenizer.encode_glora_prompt("Message:\n", &prep, "\nVerdict:", max_msg)
                    } else {
                        let (prep, _) = prepare_slm_input(msg);
                        tokenizer.encode_sft_prompt(&prep, max_msg)
                    };
                    let r = engine.score_tokens_fast(&ids, false)?;
                    Ok((r.verdict, r.risk_prob))
                }
            })?;
            if dec.final_status != "SAFE" || (final_verdict != "TRANSACTION" && final_verdict != "PROMOTION") {
                final_verdict = dec.final_status;
            }
            thread_dec = Some(dec);
        }

        // Optional calm 1-sentence Arabic/English explanation generation (Main App mode)
        let explanation = if explain {
            let max_expl_msg = self.engine.cfg.max_seq_len.saturating_sub(40);
            let expl_prompt = self.encode_prompt(text, max_expl_msg);
            let verdict_id = if let Some(vids) = self
                .engine
                .active_adapter()
                .and_then(|a| a.verdict_ids)
                .or_else(|| {
                    if self.engine.uses_v4_shield_base() {
                        Some(V4_VERDICT_IDS)
                    } else {
                        None
                    }
                }) {
                match final_verdict {
                    "PHISHING" => vids.phishing as u32,
                    "SUSPICIOUS" => vids.suspicious as u32,
                    "TRANSACTION" => vids.transaction as u32,
                    "PROMOTION" => vids.promo as u32,
                    _ => vids.safe as u32,
                }
            } else {
                match final_verdict {
                    "PHISHING" => VERDICT_PHISH_ID as u32,
                    "SUSPICIOUS" => VERDICT_SUSP_ID as u32,
                    "TRANSACTION" => VERDICT_TXN_ID as u32,
                    "PROMOTION" => VERDICT_PROMO_ID as u32,
                    _ => VERDICT_SAFE_ID as u32,
                }
            };
            let gen_ids =
                self.engine
                    .generate_explanation_ids(&expl_prompt, verdict_id, TOK_EOS, 36)?;
            self.tokenizer.decode(&gen_ids, true).trim().to_string()
        } else {
            String::new()
        };

        let mem = get_process_memory();
        #[cfg(not(target_arch = "wasm32"))]
        let latency_ms = t0_clock.elapsed().as_secs_f64() * 1000.0;
        #[cfg(target_arch = "wasm32")]
        let latency_ms = 0.0;

        Ok(ScanReport {
            verdict_mode: if self.engine.is_five_class() { "5class" } else { "3class" },
            final_verdict,
            risk_prob: fast.risk_prob,
            prob_safe: fast.prob_safe,
            prob_transaction: fast.prob_transaction,
            prob_promo: fast.prob_promo,
            prob_suspicious: fast.prob_suspicious,
            prob_phishing: fast.prob_phishing,
            tier0: t0,
            family_guard,
            neural_executed: true,
            loops_used: fast.loops_used,
            max_loops: self.engine.cfg.max_loops,
            mean_engram_gate: fast.mean_engram_gate,
            engram_bytes_read: fast.engram_io.bytes_read,
            engram_unique_rows: fast.engram_io.unique_rows_read,
            token_count,
            explanation,
            thread: thread_dec,
            latency_ms,
            peak_rss_mb: (mem.peak_rss_bytes as f64) / (1024.0 * 1024.0),
            weight_ram_mb,
        })
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_str_array(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_escape(s));
    }
    out.push(']');
    out
}

impl ScanReport {
    /// Zero-dependency JSON serialization for C-ABI FFI, Swift, Kotlin, CLI, and WebAssembly!
    pub fn to_json(&self) -> String {
        let obf_flags: Vec<String> = self
            .tier0
            .obfuscation
            .security_prefix_tokens()
            .into_iter()
            .map(|s| s.to_string())
            .collect();

        let thread_json = match &self.thread {
            Some(th) => format!(
                "{{\"sender_id\":{},\"turn_index\":{},\"single_risk\":{:.4},\"thread_risk\":{:.4},\"accumulated_risk\":{:.4},\"escalated_by_history\":{},\"reason\":{}}}",
                json_escape(&th.sender_id),
                th.turn_index,
                th.single_risk,
                th.thread_risk,
                th.accumulated_risk,
                th.escalated_by_history,
                json_escape(th.reason),
            ),
            None => "null".to_string(),
        };

        format!(
            "{{\"verdict_mode\":{},\"final_verdict\":{},\"risk_prob\":{:.6},\"prob_safe\":{:.6},\"prob_transaction\":{:.6},\"prob_promo\":{:.6},\"prob_suspicious\":{:.6},\"prob_phishing\":{:.6},\"neural_executed\":{},\"loops_used\":{},\"max_loops\":{},\"mean_engram_gate\":{:.6},\"engram_bytes_read\":{},\"engram_unique_rows\":{},\"token_count\":{},\"explanation\":{},\"tier0\":{{\"decision\":{},\"score\":{:.4},\"reasons\":{},\"obfuscation_flags\":{}}},\"family_guard\":{{\"is_saved_contact\":{},\"fast_cleared\":{},\"hijack_override_triggered\":{},\"triggers\":{}}},\"thread\":{},\"latency_ms\":{:.3},\"peak_rss_mb\":{:.3},\"weight_ram_mb\":{:.3}}}",
            json_escape(self.verdict_mode),
            json_escape(self.final_verdict),
            self.risk_prob,
            self.prob_safe,
            self.prob_transaction,
            self.prob_promo,
            self.prob_suspicious,
            self.prob_phishing,
            self.neural_executed,
            self.loops_used,
            self.max_loops,
            self.mean_engram_gate,
            self.engram_bytes_read,
            self.engram_unique_rows,
            self.token_count,
            json_escape(&self.explanation),
            json_escape(self.tier0.decision),
            self.tier0.risk_score,
            json_str_array(&self.tier0.reasons),
            json_str_array(&obf_flags),
            self.family_guard.is_saved_contact,
            self.family_guard.fast_cleared,
            self.family_guard.hijack_override_triggered,
            json_str_array(&self.family_guard.triggers),
            thread_json,
            self.latency_ms,
            self.peak_rss_mb,
            self.weight_ram_mb,
        )
    }
}
