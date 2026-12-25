//! MODL - 25M: Pure-Rust Security Normalization, Tier-0 Fast Guard &
//! Hijacked-Family-Account Guard.
//!
//! Zero-dependency security layer covering:
//!   - Pre-normalization obfuscation inspection (mixed-script AND pure Cyrillic/Greek confusables,
//!     UTS#39 styled/fullwidth/presentation-form glyphs, ZWSP, Tatweel, Bidi overrides).
//!   - NFKC-aligned Arabic + Latin + Fullwidth + Math-Alphanumeric canonical folding.
//!   - Hardened URL extractor catching `http(s)://`, `www.`, bare domains (`dewaonline.me`,
//!     `bit.ly/...`), defanged URLs (`hxxps://`, `[.]`, `(dot)`), spaced domains
//!     (`salik - uae . top`), and Punycode (`xn--`) IDN homograph attacks!
//!   - Hijacked-Family-Account Guard (`evaluate_family_guard`).

#[derive(Debug, Clone, Default)]
pub struct ObfuscationReport {
    pub zero_width_count: usize,
    pub bidi_control_count: usize,
    pub tatweel_count: usize,
    pub mixed_script_tokens: Vec<String>,
}

impl ObfuscationReport {
    pub fn has_obfuscation(&self) -> bool {
        self.zero_width_count > 0
            || self.bidi_control_count > 0
            || self.tatweel_count >= 2
            || !self.mixed_script_tokens.is_empty()
    }

    pub fn security_prefix_tokens(&self) -> Vec<&'static str> {
        let mut tokens = Vec::new();
        if !self.mixed_script_tokens.is_empty() {
            tokens.push("<OBF_HOMOGLYPH>");
        }
        if self.zero_width_count > 0 {
            tokens.push("<OBF_ZWSP>");
        }
        if self.tatweel_count >= 2 {
            tokens.push("<OBF_TATWEEL>");
        }
        if self.bidi_control_count > 0 {
            tokens.push("<OBF_BIDI>");
        }
        tokens
    }
}

/// Readable obfuscation prefix for message-filtering adapters (`[FLAG: homoglyph zwsp] <text>`).
pub fn format_obf_prefix_readable(text: &str) -> String {
    let trimmed = text.trim();
    let rep = inspect_obfuscation(trimmed);
    let mut flags = Vec::new();
    if !rep.mixed_script_tokens.is_empty() {
        flags.push("homoglyph");
    }
    if rep.zero_width_count > 0 {
        flags.push("zwsp");
    }
    if rep.tatweel_count >= 2 {
        flags.push("tatweel");
    }
    if rep.bidi_control_count > 0 {
        flags.push("bidi");
    }
    if flags.is_empty() {
        trimmed.to_string()
    } else {
        format!("[FLAG: {}] {}", flags.join(" "), trimmed)
    }
}

#[derive(Debug, Clone)]
pub struct Tier0Result {
    pub decision: &'static str, // "allow" | "escalate" | "block"
    pub risk_score: f32,
    pub reasons: Vec<String>,
    pub obfuscation: ObfuscationReport,
    pub canonical_text: String,
    pub has_untrusted_url: bool,
}

#[derive(Debug, Clone, Default)]
pub struct FamilyGuardResult {
    pub is_saved_contact: bool,
    pub fast_cleared: bool,
    pub hijack_override_triggered: bool,
    pub triggers: Vec<String>,
}

const OFFICIAL_DOMAINS: &[&str] = &[
    "emiratespost.ae",
    "salik.ae",
    "rta.ae",
    "dewa.gov.ae",
    "adcb.com",
    "emiratesnbd.com",
    "bankfab.com",
    "adib.ae",
    "dib.ae",
    "uaepass.ae",
    "icp.gov.ae",
    "abudhabipolice.gov.ae",
    "dubaipolice.gov.ae",
    "etisalat.ae",
    "eand.com",
    "eand.ae",
    "du.ae",
    "aramex.com",
    "dhl.com",
    "fedex.com",
    "tabby.ai",
    "tamara.co",
    "careem.com",
    "noon.com",
    "talabat.com",
    "adnoc.ae",
];

const SUSPICIOUS_TLDS: &[&str] = &[
    ".xyz", ".top", ".vip", ".online", ".click", ".buzz", ".shop", ".icu", ".site", ".link", ".tk",
    ".ml", ".ga", ".cf",
];

const KNOWN_BARE_TLDS: &[&str] = &[
    "ae", "com", "net", "org", "info", "gov", "edu", "me", "co", "io", "ly", "gd", "gy", "at",
    "top", "xyz", "vip", "online", "click", "buzz", "shop", "icu", "site", "link", "cc", "live",
    "app", "pro", "store", "tk", "ml", "ga", "cf", "ru", "cn", "sa", "uk", "us",
];

const URL_SHORTENERS: &[&str] = &[
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "rb.gy",
    "is.gd",
    "shorturl.at",
    "cutt.ly",
    "t.ly",
];

const CREDENTIAL_PATTERNS_EN: &[&str] = &[
    "verify your card",
    "enter your password",
    "send me the otp",
    "reply with the 6-digit",
    "debit card front and back",
    "account has been suspended",
    "will expire today",
    "unpaid toll fine",
    "held at customs",
    "claim your prize",
];

const CREDENTIAL_PATTERNS_AR: &[&str] = &[
    "ارسل رمز التحقق",
    "قراءه رمز التحقق",
    "تم ايقاف بطاقتك",
    "تم تجميد حسابك",
    "رسوم جمركيه",
    "مخالفه مروريه غير مدفوعه",
    "مخالفه رادار",
    "برقم البطاقه البنكيه",
    "الرقم السري",
    "حدث بياناتك فورا",
];

const LEGIT_OTP_DISCLAIMERS: &[&str] = &[
    "never share this code",
    "do not share this code",
    "لا تشارك هذا الرمز",
    "لا تشاركه مع احد",
];

const BRAND_KEYWORDS: &[&str] = &[
    "emirates post",
    "بريد الامارات",
    "salik",
    "سالك",
    "dewa",
    "ديوا",
    "كهرباء دبي",
    "rta",
    "هيئه الطرق",
    "emirates nbd",
    "الامارات دبي الوطني",
    "adcb",
    "بنك ابوظبي",
    "fab",
    "مصرف ابوظبي",
    "uae pass",
    "الهويه الرقميه",
    "emirates id",
    "الهويه الاماراتيه",
    "شرطه ابوظبي",
    "شرطه دبي",
    "etisalat",
    "اتصالات",
    "aramex",
    "ارامكس",
    "dhl",
    "fedex",
    "tabby",
    "tamara",
    "careem",
    "noon",
    "talabat",
    "adnoc",
    "ادنوك",
];

/// High-risk hijack triggers (in canonicalized lowercase/Alef-folded form!) that OVERRIDE
/// saved-contact trust (e.g., hijacked son/daughter WhatsApp).
const HIJACK_TRIGGERS_CANON: &[&str] = &[
    // Financial / transfer / OTP (AR + Emirati + EN)
    "حول",
    "حولي",
    "حوليلي",
    "تحولين",
    "تحويل",
    "طرش",
    "طرشي",
    "طرشيلي",
    "ايبان",
    "iban",
    "درهم",
    "فلوس",
    "مبلغ",
    "حسابي",
    "بطاقتي",
    "رمز التحقق",
    "كود",
    "الرقم السري",
    "otp",
    "pin",
    "cvv",
    "transfer",
    "wire",
    "aed",
    "bank account",
    "card number",
    "bitcoin",
    "crypto",
    // Remote-access & takeover tools
    "anydesk",
    "teamviewer",
    // New-number / broken-phone family impersonation
    "رقمي الجديد",
    "رقمي اليديد",
    "تلفوني اخترب",
    "تيلفوني",
    "نسيت تيلفوني",
    "بطاقتي تكنسلت",
    "new number",
    "phone broke",
    "lost my phone",
    // Urgency + links
    "http://",
    "https://",
    "hxxp://",
    "hxxps://",
    "www.",
    "bit.ly",
    "tinyurl",
    "xn--",
    "الرابط",
    "رابط",
    "ضروري",
    "عاجل",
    "بسرعه",
    "urgent",
];

#[inline]
fn is_zero_width(ch: char) -> bool {
    matches!(
        ch,
        '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' | '\u{2060}' | '\u{00AD}'
    )
}

#[inline]
fn is_bidi_control(ch: char) -> bool {
    matches!(
        ch,
        '\u{202A}'
            | '\u{202B}'
            | '\u{202C}'
            | '\u{202D}'
            | '\u{202E}'
            | '\u{2066}'
            | '\u{2067}'
            | '\u{2068}'
            | '\u{2069}'
    )
}

#[inline]
fn is_arabic_diacritic(ch: char) -> bool {
    let cp = ch as u32;
    (0x064B..=0x065F).contains(&cp) || cp == 0x0670
}

#[inline]
fn is_confusable_non_latin(ch: char) -> bool {
    "аеорсухіјѕАЕОРСУХІЈЅαεικνορτχΑΒΕΗΙΚΜΝΟΡΤΧ".contains(ch)
}

#[inline]
fn is_styled_uts39(ch: char) -> bool {
    let cp = ch as u32;
    (0x1D400..=0x1D7FF).contains(&cp)
        || (0xFF01..=0xFF5E).contains(&cp)
        || (0xFB50..=0xFDFF).contains(&cp)
        || (0xFE70..=0xFEFC).contains(&cp)
}

/// NFKC-equivalent folding for Fullwidth ASCII, Math-Alphanumeric styled ASCII,
/// and Arabic Presentation Forms-B (`U+FE80..=U+FEFC`) without external Unicode tables!
#[inline]
fn fold_nfkc_compat(ch: char) -> char {
    let cp = ch as u32;
    // Fullwidth ASCII ('！'..'～' -> '!'..'~')
    if (0xFF01..=0xFF5E).contains(&cp) {
        return char::from_u32(cp - 0xFEE0).unwrap_or(ch);
    }
    if cp == 0x3000 {
        return ' ';
    }
    // Mathematical Alphanumeric ASCII blocks (Bold/Italic/Sans/Monospace A-Z, a-z, 0-9)
    if (0x1D400..=0x1D6A3).contains(&cp) {
        // Each style spans 52 codepoints (26 upper + 26 lower) starting at 0x1D400
        let off = (cp - 0x1D400) % 52;
        if off < 26 {
            return char::from_u32(b'a' as u32 + off).unwrap_or(ch);
        } else {
            return char::from_u32(b'a' as u32 + (off - 26)).unwrap_or(ch);
        }
    }
    if (0x1D7CE..=0x1D7FF).contains(&cp) {
        let digit = (cp - 0x1D7CE) % 10;
        return char::from_u32(b'0' as u32 + digit).unwrap_or(ch);
    }
    // Arabic Presentation Forms-B (`U+FE80..=U+FEFC`) -> Standard Arabic base letters
    match cp {
        0xFE80 => 'ء',
        0xFE81..=0xFE84 | 0xFE8D..=0xFE8E => 'ا',
        0xFE85..=0xFE86 => 'و',
        0xFE87..=0xFE88 => 'ا',
        0xFE89..=0xFE8C => 'ي',
        0xFE8F..=0xFE92 => 'ب',
        0xFE93..=0xFE94 => 'ه',
        0xFE95..=0xFE98 => 'ت',
        0xFE99..=0xFE9C => 'ث',
        0xFE9D..=0xFEA0 => 'ج',
        0xFEA1..=0xFEA4 => 'ح',
        0xFEA5..=0xFEA8 => 'خ',
        0xFEA9..=0xFEAA => 'د',
        0xFEAB..=0xFEAC => 'ذ',
        0xFEAD..=0xFEAE => 'ر',
        0xFEAF..=0xFEB0 => 'ز',
        0xFEB1..=0xFEB4 => 'س',
        0xFEB5..=0xFEB8 => 'ش',
        0xFEB9..=0xFEBC => 'ص',
        0xFEBD..=0xFEC0 => 'ض',
        0xFEC1..=0xFEC4 => 'ط',
        0xFEC5..=0xFEC8 => 'ظ',
        0xFEC9..=0xFECC => 'ع',
        0xFECD..=0xFED0 => 'غ',
        0xFED1..=0xFED4 => 'ف',
        0xFED5..=0xFED8 => 'ق',
        0xFED9..=0xFEDC => 'ك',
        0xFEDD..=0xFEE0 => 'ل',
        0xFEE1..=0xFEE4 => 'م',
        0xFEE5..=0xFEE8 => 'ن',
        0xFEE9..=0xFEEC => 'ه',
        0xFEED..=0xFEEE => 'و',
        0xFEEF..=0xFEF4 => 'ي',
        _ => ch,
    }
}

/// Scan raw input for adversarial text obfuscation BEFORE any normalization.
/// Catches mixed-script spoofs, UTS#39 styled glyphs, AND 100% Cyrillic/Greek confusable
/// spoof tokens (e.g., `https://рау.ае/login` where zero ASCII Latin letters appear in the host!).
pub fn inspect_obfuscation(text: &str) -> ObfuscationReport {
    let mut zw = 0usize;
    let mut bidi = 0usize;
    let mut tatweel = 0usize;
    let mut msg_has_latin = false;
    let mut msg_has_url_cue = false;

    for ch in text.chars() {
        if is_zero_width(ch) {
            zw += 1;
        }
        if is_bidi_control(ch) {
            bidi += 1;
        }
        if ch == '\u{0640}' {
            tatweel += 1;
        }
        if ch.is_ascii_alphabetic() {
            msg_has_latin = true;
        }
        if matches!(ch, '.' | '/' | ':') {
            msg_has_url_cue = true;
        }
    }

    let mut mixed = Vec::new();
    for tok in text.split(|c: char| {
        c.is_whitespace() || matches!(c, '/' | '?' | '.' | ':' | '=' | '&' | '-' | '[' | ']' | '(' | ')')
    }) {
        if tok.is_empty() {
            continue;
        }
        let mut has_latin = false;
        let mut has_styled = false;
        let mut alpha_count = 0usize;
        let mut confusable_count = 0usize;
        for c in tok.chars() {
            if c.is_ascii_alphabetic() {
                has_latin = true;
            }
            if is_styled_uts39(c) {
                has_styled = true;
            }
            if c.is_alphabetic() {
                alpha_count += 1;
                if is_confusable_non_latin(c) {
                    confusable_count += 1;
                }
            }
        }
        let all_confusable_spoof =
            alpha_count >= 2 && confusable_count == alpha_count && (msg_has_latin || msg_has_url_cue);
        if (has_latin && confusable_count > 0) || has_styled || all_confusable_spoof {
            mixed.push(tok.to_string());
        }
    }

    ObfuscationReport {
        zero_width_count: zw,
        bidi_control_count: bidi,
        tatweel_count: tatweel,
        mixed_script_tokens: mixed,
    }
}

/// Canonical Arabic + Latin + NFKC compat folding matching `canonicalize_for_engram()` in Python.
pub fn canonicalize_for_engram(text: &str) -> String {
    let mut buf = String::with_capacity(text.len());
    let mut last_was_space = true;

    for ch in text.chars() {
        if is_zero_width(ch) || is_bidi_control(ch) || is_arabic_diacritic(ch) || ch == '\u{0640}' {
            continue;
        }
        let compat = fold_nfkc_compat(ch);
        let mapped = match compat {
            'أ' | 'إ' | 'آ' | 'ٱ' => 'ا',
            'ى' | 'ئ' => 'ي',
            'ة' => 'ه',
            'ؤ' => 'و',
            c => c,
        };
        if mapped.is_whitespace() {
            if !last_was_space {
                buf.push(' ');
                last_was_space = true;
            }
        } else {
            for lc in mapped.to_lowercase() {
                buf.push(lc);
            }
            last_was_space = false;
        }
    }

    if buf.ends_with(' ') {
        buf.pop();
    }
    buf
}

/// Prepend explicit `<OBF_*>` security signal tokens while keeping raw text lossless.
pub fn prepare_slm_input(text: &str) -> (String, ObfuscationReport) {
    let report = inspect_obfuscation(text);
    let prefix = report.security_prefix_tokens();
    if prefix.is_empty() {
        (text.to_string(), report)
    } else {
        (format!("{} {}", prefix.join(" "), text), report)
    }
}

fn normalize_defanged_for_urls(text: &str) -> String {
    // Strip zero-width & bidi, fold fullwidth ASCII, lowercase
    let mut s = String::with_capacity(text.len());
    for ch in text.chars() {
        if is_zero_width(ch) || is_bidi_control(ch) {
            continue;
        }
        for lc in fold_nfkc_compat(ch).to_lowercase() {
            s.push(lc);
        }
    }
    // Refang common smishing evasions
    let s = s
        .replace("hxxps://", "https://")
        .replace("hxxp://", "http://")
        .replace("h**ps://", "https://")
        .replace("h**p://", "http://")
        .replace("[.]", ".")
        .replace("(.)", ".")
        .replace("{.}", ".")
        .replace("[dot]", ".")
        .replace("(dot)", ".");

    // Collapse spaced-out domains (`salik - uae . top` -> `salik-uae.top`, `bit . ly` -> `bit.ly`)
    let mut compact = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    while i < n {
        if chars[i].is_whitespace() {
            // Check if whitespace sits directly beside `.` or `-` between hostname chars
            let prev = compact.chars().last();
            let mut j = i;
            while j < n && chars[j].is_whitespace() {
                j += 1;
            }
            let next = chars.get(j).copied();
            let join_dot = matches!(prev, Some('.'))
                && next.map_or(false, |c| c.is_ascii_alphanumeric());
            let join_before_dot = prev.map_or(false, |c| c.is_ascii_alphanumeric())
                && matches!(next, Some('.'));
            let join_hyphen = (matches!(prev, Some('-'))
                && next.map_or(false, |c| c.is_ascii_alphanumeric()))
                || (prev.map_or(false, |c| c.is_ascii_alphanumeric())
                    && matches!(next, Some('-'))
                    && j + 1 < n
                    && chars.get(j + 1).map_or(false, |c| c.is_whitespace() || c.is_ascii_alphanumeric()));
            if join_dot || join_before_dot || join_hyphen {
                i = j;
                continue;
            }
            compact.push(' ');
            i = j;
        } else {
            compact.push(chars[i]);
            i += 1;
        }
    }
    compact
}

fn is_valid_host_label(lbl: &str) -> bool {
    !lbl.is_empty()
        && lbl.len() <= 63
        && !lbl.starts_with('-')
        && !lbl.ends_with('-')
        && lbl
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn push_unique_host(hosts: &mut Vec<String>, raw_host: &str) {
    let mut h = raw_host.trim_matches(|c: char| matches!(c, '.' | ',' | ';' | '!' | '?' | ')' | ']' | '"' | '\''));
    if let Some(at) = h.rfind('@') {
        h = &h[at + 1..];
    }
    if let Some(stripped) = h.strip_prefix("www.") {
        h = stripped;
    }
    if h.is_empty() {
        return;
    }
    if !hosts.iter().any(|existing| existing == h) {
        hosts.push(h.to_string());
    }
}

/// Extract URL hostnames across `http(s)://`, defanged (`hxxps://`, `[.]`), `www.`,
/// spaced-out domains (`salik - uae . top`), bare domains (`dewaonline.me`, `bit.ly/x`),
/// and Punycode (`xn--...`).
pub fn extract_url_hosts(text: &str) -> Vec<String> {
    let mut hosts = Vec::new();
    let lower = normalize_defanged_for_urls(text);
    let bytes = lower.as_bytes();
    let mut pos = 0usize;

    // 1. Explicit scheme URLs (`http://`, `https://`)
    while pos < bytes.len() {
        let rest = &lower[pos..];
        let next_http = rest.find("http://");
        let next_https = rest.find("https://");
        let found = match (next_http, next_https) {
            (Some(a), Some(b)) => Some(if a < b { (a, 7) } else { (b, 8) }),
            (Some(a), None) => Some((a, 7)),
            (None, Some(b)) => Some((b, 8)),
            (None, None) => None,
        };
        let Some((rel, scheme_len)) = found else {
            break;
        };
        let host_start = pos + rel + scheme_len;
        let mut end = host_start;
        while end < bytes.len() {
            let b = bytes[end];
            if b.is_ascii_whitespace()
                || matches!(b, b'/' | b'?' | b'#' | b'<' | b'>' | b'"' | b'\'' | b':' | b')' | b']')
            {
                break;
            }
            end += 1;
        }
        if end > host_start {
            push_unique_host(&mut hosts, &lower[host_start..end]);
        }
        pos = end.max(host_start + 1);
    }

    // 2. Bare domains & `www.` links (`dewaonline.me`, `bit.ly/3xYz`, `www.salik-pay.top`)
    for token in lower.split(|c: char| {
        c.is_whitespace() || matches!(c, '<' | '>' | '"' | '\'' | '(' | ')' | '[' | ']' | ',' | ';')
    }) {
        if token.is_empty() || token.contains("://") {
            continue;
        }
        // Ignore email addresses (`name@domain.com`) unless preceded by scheme
        if token.contains('@') {
            continue;
        }
        let host_part = token
            .split(|c: char| matches!(c, '/' | '?' | '#' | ':'))
            .next()
            .unwrap_or("")
            .trim_matches('.');
        if !host_part.contains('.') {
            continue;
        }
        let labels: Vec<&str> = host_part.split('.').collect();
        if labels.len() < 2 {
            continue;
        }
        let tld = labels[labels.len() - 1];
        if !KNOWN_BARE_TLDS.contains(&tld) {
            continue;
        }
        let has_alpha_domain = labels[..labels.len() - 1]
            .iter()
            .any(|l| l.bytes().any(|b| b.is_ascii_alphabetic()));
        if !has_alpha_domain {
            continue;
        }
        if labels.iter().all(|l| is_valid_host_label(l)) {
            push_unique_host(&mut hosts, host_part);
        }
    }

    hosts
}

fn is_official_host(host: &str) -> bool {
    OFFICIAL_DOMAINS
        .iter()
        .any(|&dom| host == dom || host.ends_with(&format!(".{dom}")))
}

/// Fast deterministic Tier-0 risk scoring (< 0.1 ms).
pub fn analyze_tier0(text: &str) -> Tier0Result {
    let mut score = 0.0f32;
    let mut reasons = Vec::new();

    // 1. Pre-normalization obfuscation checks
    let obf = inspect_obfuscation(text);
    if let Some(first_mix) = obf.mixed_script_tokens.first() {
        score += 0.75;
        reasons.push(format!("homoglyph_spoof:{first_mix}"));
    }
    if obf.zero_width_count > 0 {
        score += 0.55;
        reasons.push(format!("zero_width_chars:{}", obf.zero_width_count));
    }
    if obf.tatweel_count >= 2 {
        score += 0.45;
        reasons.push(format!("arabic_tatweel_obfuscation:{}", obf.tatweel_count));
    }
    if obf.bidi_control_count > 0 {
        score += 0.65;
        reasons.push(format!("bidi_override:{}", obf.bidi_control_count));
    }

    // 2. Canonicalize for EN + AR lexical matching
    let canon = canonicalize_for_engram(text);

    // 3. URL & brand-impersonation analysis (covers scheme, bare, defanged, spaced & Punycode!)
    let hosts = extract_url_hosts(text);
    let mentions_brand = BRAND_KEYWORDS.iter().any(|&b| canon.contains(b));
    let mut has_untrusted_url = false;

    for host in &hosts {
        if is_official_host(host) {
            continue;
        }
        has_untrusted_url = true;
        if host.contains("xn--") {
            score += 0.75;
            reasons.push(format!("punycode_homograph:{host}"));
        }
        if URL_SHORTENERS.iter().any(|&s| host == s) {
            score += 0.50;
            reasons.push(format!("url_shortener:{host}"));
        }
        if SUSPICIOUS_TLDS.iter().any(|&tld| host.ends_with(tld)) {
            score += 0.45;
            reasons.push(format!("suspicious_tld:{host}"));
        }
        if mentions_brand {
            score += 0.50;
            reasons.push(format!("brand_domain_mismatch:{host}"));
        }
    }

    // 4. Credential / urgency patterns (EN + AR)
    for &pat in CREDENTIAL_PATTERNS_EN {
        if canon.contains(pat) {
            score += 0.45;
            reasons.push(format!("en_lure:{pat}"));
        }
    }
    for &pat in CREDENTIAL_PATTERNS_AR {
        if canon.contains(pat) {
            score += 0.45;
            reasons.push(format!("ar_lure:{pat}"));
        }
    }

    // 5. Real bank OTP disclaimer calibration
    if !has_untrusted_url && LEGIT_OTP_DISCLAIMERS.iter().any(|&d| canon.contains(d)) {
        score = (score - 0.40).max(0.0);
        reasons.push("legit_otp_disclaimer".to_string());
    }

    score = score.clamp(0.0, 1.0);
    let decision = if score >= 0.70 {
        "block"
    } else if score >= 0.40 {
        "escalate"
    } else {
        "allow"
    };

    Tier0Result {
        decision,
        risk_score: score,
        reasons,
        obfuscation: obf,
        canonical_text: canon,
        has_untrusted_url,
    }
}

/// Hijacked-Family-Account Guard:
/// - Saved contact + zero risk triggers => fast-clears at Tier-0 (0.02 ms, zero battery drain!)
/// - Saved contact + ANY money/OTP/link/new-number/obfuscation trigger => overrides trust and
///   forces full Tier-1 neural scanning!
pub fn evaluate_family_guard(t0: &Tier0Result, is_saved_contact: bool) -> FamilyGuardResult {
    if !is_saved_contact {
        return FamilyGuardResult {
            is_saved_contact: false,
            fast_cleared: false,
            hijack_override_triggered: false,
            triggers: Vec::new(),
        };
    }

    let mut triggers = Vec::new();
    if t0.obfuscation.has_obfuscation() {
        triggers.push("obfuscation".to_string());
    }
    if t0.has_untrusted_url {
        triggers.push("untrusted_url".to_string());
    }
    if t0.decision != "allow" {
        triggers.push(format!("tier0_{}", t0.decision));
    }
    for &kw in HIJACK_TRIGGERS_CANON {
        if t0.canonical_text.contains(kw) {
            triggers.push(format!("cue:{kw}"));
            if triggers.len() >= 4 {
                break;
            }
        }
    }

    if triggers.is_empty() {
        FamilyGuardResult {
            is_saved_contact: true,
            fast_cleared: true,
            hijack_override_triggered: false,
            triggers,
        }
    } else {
        FamilyGuardResult {
            is_saved_contact: true,
            fast_cleared: false,
            hijack_override_triggered: true,
            triggers,
        }
    }
}
