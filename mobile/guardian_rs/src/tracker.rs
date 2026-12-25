//! MODL - 25M: Pure-Rust Multi-Turn Conversation Risk Accumulator.
//!
//! Zero-dependency state machine tracking rolling sender risk across turns.

use std::collections::HashMap;

use crate::tier0::{analyze_tier0, canonicalize_for_engram};

const ESCALATION_TRIGGERS: &[&str] = &[
    "http://",
    "https://",
    "www.",
    ".xyz",
    ".top",
    ".vip",
    ".click",
    ".shop",
    ".online",
    ".link",
    ".site",
    "iban",
    "ايبان",
    "حول",
    "حولي",
    "طرش",
    "طرشي",
    "الرابط",
    "رابط",
    "الكود",
    "الرمز",
    "otp",
    "pin",
    "cvv",
    "transfer",
    "bitcoin",
    "btc",
];

#[derive(Debug, Clone)]
pub struct ThreadState {
    pub sender_id: String,
    pub turns: Vec<String>,
    pub accumulated_risk: f32,
    pub status: String, // "SAFE" | "WATCHLIST" | "PHISHING"
    pub turn_count: usize,
}

#[derive(Debug, Clone)]
pub struct ThreadDecision {
    pub sender_id: String,
    pub turn_index: usize,
    pub single_verdict: &'static str,
    pub single_risk: f32,
    pub thread_verdict: &'static str,
    pub thread_risk: f32,
    pub accumulated_risk: f32,
    pub final_status: &'static str, // "SAFE" | "SUSPICIOUS" | "PHISHING"
    pub escalated_by_history: bool,
    pub reason: &'static str,
}

pub struct ConversationRiskTracker {
    pub max_turns: usize,
    pub benign_decay: f32,
    pub watch_threshold: f32,
    pub phish_threshold: f32,
    threads: HashMap<String, ThreadState>,
}

impl Default for ConversationRiskTracker {
    fn default() -> Self {
        Self {
            max_turns: 3,
            benign_decay: 0.45,
            watch_threshold: 0.35,
            phish_threshold: 0.55,
            threads: HashMap::new(),
        }
    }
}

#[inline]
fn is_phishing_verdict(v: &str) -> bool {
    matches!(v, "<RISK_PHISHING>" | "PHISHING_SCAM")
}

#[inline]
fn is_suspicious_verdict(v: &str) -> bool {
    matches!(v, "<RISK_SUSPICIOUS>" | "PII_SUSPICIOUS")
}

impl ConversationRiskTracker {
    pub fn get_state(&self, sender_id: &str) -> Option<&ThreadState> {
        self.threads.get(sender_id)
    }

    pub fn reset_sender(&mut self, sender_id: &str) {
        self.threads.remove(sender_id);
    }

    pub fn clear_all(&mut self) {
        self.threads.clear();
    }

    pub fn process_turn<F>(
        &mut self,
        sender_id: &str,
        message: &str,
        mut score_fn: F,
    ) -> Result<ThreadDecision, String>
    where
        F: FnMut(&str) -> Result<(&'static str, f32), String>,
    {
        let prev_risk = self
            .threads
            .get(sender_id)
            .map_or(0.0, |s| s.accumulated_risk);
        let was_watchlist = prev_risk >= self.watch_threshold;

        // 1. Score single turn + Tier-0
        let t0_single = analyze_tier0(message);
        let (mut s_verdict, mut s_risk) = score_fn(message)?;
        if t0_single.decision == "block" {
            s_verdict = "<RISK_PHISHING>";
            s_risk = s_risk.max(t0_single.risk_score);
        }

        // 2. Append to sliding window and score combined context if multi-turn
        let state = self
            .threads
            .entry(sender_id.to_string())
            .or_insert_with(|| ThreadState {
                sender_id: sender_id.to_string(),
                turns: Vec::new(),
                accumulated_risk: 0.0,
                status: "SAFE".to_string(),
                turn_count: 0,
            });

        state.turns.push(message.to_string());
        if state.turns.len() > self.max_turns {
            let drain = state.turns.len() - self.max_turns;
            state.turns.drain(0..drain);
        }
        state.turn_count += 1;

        let turn_count = state.turn_count;
        let combined_opt = if state.turns.len() > 1 {
            Some(state.turns.join("\n"))
        } else {
            None
        };

        let (th_verdict, th_risk) = if let Some(ref combined) = combined_opt {
            let t0_comb = analyze_tier0(combined);
            let (mut v, mut r) = score_fn(combined)?;
            if t0_comb.decision == "block" {
                v = "<RISK_PHISHING>";
                r = r.max(t0_comb.risk_score);
            }
            (v, r)
        } else {
            (s_verdict, s_risk)
        };

        // 3. Accumulate or decay risk cleanly
        let canon = canonicalize_for_engram(message);
        let has_trigger = ESCALATION_TRIGGERS.iter().any(|&kw| canon.contains(kw));
        let mut escalated_by_history = false;
        let reason: &'static str;
        let new_risk: f32;
        let final_status: &'static str;

        if is_phishing_verdict(s_verdict) && s_risk >= self.phish_threshold {
            new_risk = s_risk.max(prev_risk);
            final_status = "PHISHING";
            reason = "direct_phishing";
        } else if is_phishing_verdict(th_verdict)
            && th_risk >= self.phish_threshold
            && (was_watchlist || has_trigger || s_risk >= 0.25)
        {
            new_risk = th_risk.max(prev_risk);
            final_status = "PHISHING";
            escalated_by_history = combined_opt.is_some() && !is_phishing_verdict(s_verdict);
            reason = if escalated_by_history {
                "thread_context_escalation"
            } else {
                "direct_phishing"
            };
        } else if was_watchlist && (has_trigger || s_risk >= 0.30 || th_risk >= 0.45) {
            new_risk = th_risk.max(prev_risk + 0.35).min(0.99);
            final_status = "PHISHING";
            escalated_by_history = true;
            reason = "watchlist_trigger_escalation";
        } else if is_suspicious_verdict(s_verdict)
            || (is_suspicious_verdict(th_verdict)
                && (was_watchlist || has_trigger || s_risk >= 0.20))
            || s_risk >= self.watch_threshold
        {
            new_risk = (prev_risk * 0.85).max(0.45).min(0.54);
            final_status = "SUSPICIOUS";
            reason = "elevated_to_watchlist";
        } else {
            new_risk = if s_risk < 0.20 {
                prev_risk * self.benign_decay
            } else {
                s_risk.max(prev_risk * 0.70)
            };
            final_status = if new_risk < self.watch_threshold {
                "SAFE"
            } else {
                "SUSPICIOUS"
            };
            reason = "benign_decay";
        }

        let rounded_acc = (new_risk * 10000.0).round() / 10000.0;
        if let Some(st) = self.threads.get_mut(sender_id) {
            st.accumulated_risk = rounded_acc;
            st.status = if final_status == "SUSPICIOUS" {
                "WATCHLIST".to_string()
            } else {
                final_status.to_string()
            };
        }

        Ok(ThreadDecision {
            sender_id: sender_id.to_string(),
            turn_index: turn_count,
            single_verdict: s_verdict,
            single_risk: (s_risk * 10000.0).round() / 10000.0,
            thread_verdict: th_verdict,
            thread_risk: (th_risk * 10000.0).round() / 10000.0,
            accumulated_risk: rounded_acc,
            final_status,
            escalated_by_history,
            reason,
        })
    }
}
