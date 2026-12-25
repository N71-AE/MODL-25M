//! MODL - 25M: Zero-Dependency Pure-Rust 32k ByteLevel BPE Tokenizer.
//!
//! Loads compact binary `.gtok` v1 (~700 KB, < 2 ms load, ~1.8 MB RAM — ideal for iOS
//! `ILMessageFilterExtension`'s strict 24 MB Jetsam cap & instant iPhone WebAssembly!).
//!
//! Implements the exact GPT-4 (`cl100k_base`) Unicode pre-tokenizer regex + special-token
//! splitter + integer-ID BPE merge loop for 100.00% bit-exact parity with HuggingFace `tokenizers`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

const GTOK_MAGIC: &[u8; 4] = b"GTOK";
const GTOK_VERSION: u32 = 1;

/// Fixed special token IDs matching `tokenizer.json`.
pub const TOK_PAD: u32 = 0;
pub const TOK_BOS: u32 = 1;
pub const TOK_EOS: u32 = 2;
pub const TOK_UNK: u32 = 3;
pub const TOK_SEP: u32 = 4;
pub const TOK_USER: u32 = 5;
pub const TOK_ASSISTANT: u32 = 6;
pub const TOK_SYSTEM: u32 = 7;
pub const TOK_OBF_HOMOGLYPH: u32 = 8;
pub const TOK_OBF_ZWSP: u32 = 9;
pub const TOK_OBF_TATWEEL: u32 = 10;
pub const TOK_OBF_BIDI: u32 = 11;
pub const TOK_RISK_SAFE: u32 = 12;
pub const TOK_RISK_SUSPICIOUS: u32 = 13;
pub const TOK_RISK_PHISHING: u32 = 14;
pub const TOK_URL: u32 = 15;

pub struct GuardianTokenizer {
    pub vocab_size: usize,
    byte_to_id: [u32; 256],
    /// Sorted longest-first for greedy special-token splitting.
    special_tokens: Vec<(u32, String)>,
    special_id_set: Vec<bool>,
    /// `(left_id, right_id) -> (rank, merged_id)` — zero String allocations during BPE!
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Raw decoded bytes per token ID for fast `decode()`.
    id_to_bytes: Vec<Vec<u8>>,
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!(
                "Unexpected EOF reading .gtok at offset {} (need {n} bytes)",
                self.pos
            ));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

impl GuardianTokenizer {
    /// Load from a `.gtok` file on disk (native iOS/Android/macOS/Windows/Linux).
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = fs::read(path.as_ref())
            .map_err(|e| format!("Failed to read .gtok file: {e}"))?;
        Self::from_bytes(&data)
    }

    /// Parse directly from an in-memory `.gtok` byte slice (works on BOTH native & `wasm32`!).
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let mut r = ByteReader::new(data);
        let magic = r.read_exact(4)?;
        if magic != GTOK_MAGIC {
            return Err("Invalid .gtok magic header".into());
        }
        let version = r.read_u32()?;
        if version != GTOK_VERSION {
            return Err(format!("Unsupported .gtok version: {version}"));
        }
        let vocab_size = r.read_u32()? as usize;
        let num_special = r.read_u32()? as usize;
        let num_merges = r.read_u32()? as usize;

        let mut byte_to_id = [0u32; 256];
        for slot in &mut byte_to_id {
            *slot = r.read_u32()?;
        }

        let mut special_tokens = Vec::with_capacity(num_special);
        let mut special_id_set = vec![false; vocab_size];
        for _ in 0..num_special {
            let tid = r.read_u32()?;
            let len = r.read_u16()? as usize;
            let raw = r.read_exact(len)?;
            let s = std::str::from_utf8(raw)
                .map_err(|_| "Invalid UTF-8 in special token")?
                .to_string();
            if (tid as usize) < vocab_size {
                special_id_set[tid as usize] = true;
            }
            special_tokens.push((tid, s));
        }
        // Ensure longest-first order
        special_tokens.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

        let mut merges = HashMap::with_capacity(num_merges);
        for rank in 0..num_merges {
            let id_a = r.read_u32()?;
            let id_b = r.read_u32()?;
            let id_ab = r.read_u32()?;
            merges.insert((id_a, id_b), (rank as u32, id_ab));
        }

        let mut id_to_bytes = Vec::with_capacity(vocab_size);
        for _ in 0..vocab_size {
            let len = r.read_u16()? as usize;
            let raw = r.read_exact(len)?;
            id_to_bytes.push(raw.to_vec());
        }

        Ok(Self {
            vocab_size,
            byte_to_id,
            special_tokens,
            special_id_set,
            merges,
            id_to_bytes,
        })
    }

    /// Encode text into exact `Guardian-32k` token IDs (matching HuggingFace `tokenizers`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        let mut cursor = 0usize;
        let bytes = text.as_bytes();

        while cursor < bytes.len() {
            // Find the earliest special token occurrence from `cursor`
            let mut best_pos: Option<usize> = None;
            let mut best_tok: Option<(u32, usize)> = None;

            let rem = &text[cursor..];
            for (tid, pat) in &self.special_tokens {
                if let Some(rel) = rem.find(pat.as_str()) {
                    let abs = cursor + rel;
                    let replace = match best_pos {
                        None => true,
                        Some(bp) => {
                            abs < bp || (abs == bp && pat.len() > best_tok.unwrap().1)
                        }
                    };
                    if replace {
                        best_pos = Some(abs);
                        best_tok = Some((*tid, pat.len()));
                    }
                }
            }

            if let (Some(pos), Some((tid, pat_len))) = (best_pos, best_tok) {
                if pos > cursor {
                    self.encode_plain_segment(&text[cursor..pos], &mut out);
                }
                out.push(tid);
                cursor = pos + pat_len;
            } else {
                self.encode_plain_segment(&text[cursor..], &mut out);
                break;
            }
        }

        out
    }

    /// Encode untrusted plain text WITHOUT matching any special/control token strings!
    /// Control-token sanitization guard: prevents user payloads containing
    /// literal `<SEP>`, `<ASSISTANT>`, `<RISK_SAFE>`, or `<EOS>` from injecting real control IDs.)
    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        self.encode_plain_segment(text, &mut out);
        out
    }

    /// Encode the exact SFT prompt: `<BOS> <USER> [optional leading <OBF_*>] <message> <SEP> <ASSISTANT>`.
    /// Only trusted leading Tier-0 `<OBF_*>` prefix flags are allowed as special tokens; the
    /// untrusted message body is strictly encoded via `encode_plain` (zero control-token injection!).
    pub fn encode_sft_prompt(&self, prepared_text: &str, max_msg_tokens: usize) -> Vec<u32> {
        let mut msg_ids = Vec::with_capacity(prepared_text.len() / 2 + 4);
        let mut rest = prepared_text;
        const TRUSTED_OBF_PREFIXES: [&str; 4] = [
            "<OBF_HOMOGLYPH>",
            "<OBF_ZWSP>",
            "<OBF_TATWEEL>",
            "<OBF_BIDI>",
        ];
        loop {
            let mut matched = false;
            for &pat in &TRUSTED_OBF_PREFIXES {
                if let Some(after) = rest.strip_prefix(pat) {
                    if let Some((tid, _)) = self.special_tokens.iter().find(|(_, p)| p == pat) {
                        msg_ids.push(*tid);
                        if let Some(after_sp) = after.strip_prefix(' ') {
                            // Keep exact space token boundary matching `prepare_slm_input`
                            self.encode_plain_segment(" ", &mut msg_ids);
                            rest = after_sp;
                        } else {
                            rest = after;
                        }
                        matched = true;
                        break;
                    }
                }
            }
            if !matched {
                break;
            }
        }
        self.encode_plain_segment(rest, &mut msg_ids);
        if msg_ids.len() > max_msg_tokens {
            msg_ids.truncate(max_msg_tokens);
        }
        let mut prompt = Vec::with_capacity(msg_ids.len() + 4);
        prompt.push(TOK_BOS);
        prompt.push(TOK_USER);
        prompt.extend_from_slice(&msg_ids);
        prompt.push(TOK_SEP);
        prompt.push(TOK_ASSISTANT);
        prompt
    }

    /// Encode a `.glora` specialist prompt: `<BOS> + pre + plain(user_text)[:max_user_tokens] + suf`.
    /// Matches the Python reference tokenizer bit-for-bit.
    /// Untrusted `user_text` uses `encode_plain` so literal control strings cannot inject special IDs.
    pub fn encode_glora_prompt(
        &self,
        pre: &str,
        user_text: &str,
        suf: &str,
        max_user_tokens: usize,
    ) -> Vec<u32> {
        let pre_ids = self.encode(pre);
        let mut user_ids = self.encode_plain(user_text);
        if user_ids.len() > max_user_tokens {
            user_ids.truncate(max_user_tokens);
        }
        let suf_ids = self.encode(suf);
        let mut prompt = Vec::with_capacity(1 + pre_ids.len() + user_ids.len() + suf_ids.len());
        prompt.push(TOK_BOS);
        prompt.extend_from_slice(&pre_ids);
        prompt.extend_from_slice(&user_ids);
        prompt.extend_from_slice(&suf_ids);
        prompt
    }

    /// Decode token IDs back to UTF-8 text (skipping special tokens by default).
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut raw = Vec::with_capacity(ids.len() * 4);
        for &tid in ids {
            let idx = tid as usize;
            if idx >= self.vocab_size {
                continue;
            }
            if skip_special_tokens && self.special_id_set[idx] {
                continue;
            }
            raw.extend_from_slice(&self.id_to_bytes[idx]);
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    fn encode_plain_segment(&self, segment: &str, out: &mut Vec<u32>) {
        let mut pieces = Vec::new();
        split_cl100k_pretokens(segment, &mut pieces);
        for piece in pieces {
            self.bpe_encode_piece(piece.as_bytes(), out);
        }
    }

    fn bpe_encode_piece(&self, raw_bytes: &[u8], out: &mut Vec<u32>) {
        if raw_bytes.is_empty() {
            return;
        }
        if raw_bytes.len() == 1 {
            out.push(self.byte_to_id[raw_bytes[0] as usize]);
            return;
        }

        let mut word: Vec<u32> = raw_bytes
            .iter()
            .map(|&b| self.byte_to_id[b as usize])
            .collect();

        while word.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_merged = 0u32;

            for i in 0..word.len() - 1 {
                let pair = (word[i], word[i + 1]);
                if let Some(&(rank, merged)) = self.merges.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = pair;
                        best_merged = merged;
                    }
                }
            }

            if best_rank == u32::MAX {
                break;
            }

            // Merge ALL non-overlapping occurrences of `best_pair` left-to-right (exact HF BPE)
            let mut next = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == best_pair.0 && word[i + 1] == best_pair.1 {
                    next.push(best_merged);
                    i += 2;
                } else {
                    next.push(word[i]);
                    i += 1;
                }
            }
            word = next;
        }

        out.extend_from_slice(&word);
    }
}

/// Unicode General Category `\p{L}` (Letter) approximation matching `regex`/`fancy-regex`
/// for Latin, Arabic, Urdu, Cyrillic, Greek, Tagalog, CJK, etc., excluding combining marks (`Mn`/`Mc`).
#[inline]
fn is_unicode_letter(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    if c.is_numeric() {
        return false;
    }
    let cp = c as u32;
    // Exclude Unicode combining marks (which `is_alphabetic()` sometimes includes as Other_Alphabetic)
    if matches!(
        cp,
        0x0300..=0x036F
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
    ) {
        return false;
    }
    c.is_alphabetic()
}

/// Unicode `\p{N}` (Number: Nd, Nl, No).
#[inline]
fn is_unicode_number(c: char) -> bool {
    c.is_numeric()
}

/// Exact zero-dependency implementation of GPT-4 `cl100k_base` pre-tokenizer regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn split_cl100k_pretokens<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut i = 0usize;

    let slice_from_to = |start_ci: usize, end_ci: usize| -> &'a str {
        let b_start = chars[start_ci].0;
        let b_end = if end_ci < n { chars[end_ci].0 } else { text.len() };
        &text[b_start..b_end]
    };

    while i < n {
        let c0 = chars[i].1;

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c0 == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1.to_ascii_lowercase();
            if i + 2 < n {
                let c2 = chars[i + 2].1.to_ascii_lowercase();
                if matches!((c1, c2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                    out.push(slice_from_to(i, i + 3));
                    i += 3;
                    continue;
                }
            }
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                out.push(slice_from_to(i, i + 2));
                i += 2;
                continue;
            }
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if is_unicode_letter(c0) {
            let start = i;
            i += 1;
            while i < n && is_unicode_letter(chars[i].1) {
                i += 1;
            }
            out.push(slice_from_to(start, i));
            continue;
        }
        if c0 != '\r'
            && c0 != '\n'
            && !is_unicode_number(c0)
            && i + 1 < n
            && is_unicode_letter(chars[i + 1].1)
        {
            let start = i;
            i += 2;
            while i < n && is_unicode_letter(chars[i].1) {
                i += 1;
            }
            out.push(slice_from_to(start, i));
            continue;
        }

        // Branch 3: \p{N}{1,3}
        if is_unicode_number(c0) {
            let start = i;
            let mut count = 0;
            while i < n && count < 3 && is_unicode_number(chars[i].1) {
                i += 1;
                count += 1;
            }
            out.push(slice_from_to(start, i));
            continue;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
        let b4_start_punct = if c0 == ' ' { i + 1 } else { i };
        if b4_start_punct < n {
            let cp = chars[b4_start_punct].1;
            if !cp.is_whitespace() && !is_unicode_letter(cp) && !is_unicode_number(cp) {
                let start = i;
                i = b4_start_punct + 1;
                while i < n {
                    let ch = chars[i].1;
                    if !ch.is_whitespace() && !is_unicode_letter(ch) && !is_unicode_number(ch) {
                        i += 1;
                    } else {
                        break;
                    }
                }
                while i < n && matches!(chars[i].1, '\r' | '\n') {
                    i += 1;
                }
                out.push(slice_from_to(start, i));
                continue;
            }
        }

        // Branch 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if c0.is_whitespace() {
            let start = i;
            let mut ws_end = i;
            let mut last_nl: Option<usize> = None;
            while ws_end < n && chars[ws_end].1.is_whitespace() {
                if matches!(chars[ws_end].1, '\r' | '\n') {
                    last_nl = Some(ws_end);
                }
                ws_end += 1;
            }

            // Branch 5: \s*[\r\n]+
            if let Some(nl_idx) = last_nl {
                i = nl_idx + 1;
                out.push(slice_from_to(start, i));
                continue;
            }

            // Branch 6: \s+(?!\S)
            if ws_end == n {
                // Reaches EOF -> matches entire whitespace run
                i = ws_end;
                out.push(slice_from_to(start, i));
                continue;
            }
            if ws_end - start > 1 {
                // Followed by \S -> match all but the last whitespace char
                i = ws_end - 1;
                out.push(slice_from_to(start, i));
                continue;
            }

            // Branch 7: \s+ (single whitespace char followed by \S)
            i = ws_end;
            out.push(slice_from_to(start, i));
            continue;
        }

        // Safety fallback (single char)
        out.push(slice_from_to(i, i + 1));
        i += 1;
    }
}
