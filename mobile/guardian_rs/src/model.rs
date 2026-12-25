//! MODL - 25M: Complete Zero-Dependency Looped Transformer Engine (`.gslm` Q8_0/Q4_0 + `.engram` Flash).
//!
//! Architecture executed identically to Python `LoopedGuardianTransformer`:
//!   `tok_emb (Q4_0)` -> `entry_layers` -> `EngramModule (pread)` ->
//!   `shared_layers x 1..K (early-exit + exact per-loop KV-cache)` ->
//!   `exit_layers` -> `final_norm` -> `K-way verdict logits` (or full vocab logits).
//!
//! Runtime Design:
//!   - Reusable `BlockScratch` buffers (~90% fewer heap allocations per pass).
//!   - O(T) in-place `LayerKvCache` append (eliminates O(T^2) KV reallocation/copy during decode).
//!   - Polymorphic `LinearWeight` for Engram gates (loads Q4_0, FP16, or FP32) + `u16`/`u32` canonical maps.
//!   - Orthogonal 5-class verdict support + accurate `total_weight_ram_bytes()`.
//!   - Optional repetition penalty + min-p decoding via `generate_ids_with_options()`.

use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use crate::engram::{rms_norm_vec, EngramDiskStore, EngramIoStats, EngramModule};
use crate::json::{parse_json, JsonValue};
use crate::lora::{BlockLoRA, LoRAAdapter, VerdictTokenIds};
use crate::quant::{axpy_f32, dot_f32, pool, LinearWeight, Q4Matrix, Q8Matrix};

const GSLM_MAGIC: &[u8; 4] = b"GSLM";
const GSLM_VERSION: u32 = 1;

/// Legacy special verdict token IDs.
pub const VERDICT_TXN_ID: usize = 7;    // <SYSTEM> -> TRANSACTION (iOS .transaction)
pub const VERDICT_SAFE_ID: usize = 12;  // <RISK_SAFE> -> SAFE_PERSONAL (iOS .allow)
pub const VERDICT_SUSP_ID: usize = 13;  // <RISK_SUSPICIOUS> -> PII_SUSPICIOUS (iOS .junk amber)
pub const VERDICT_PHISH_ID: usize = 14; // <RISK_PHISHING> -> PHISHING_SCAM (iOS .junk red)
pub const VERDICT_PROMO_ID: usize = 15; // <URL> -> PROMO_SPAM (iOS .promotion)

/// Orthogonal pretrained 5-class Shield verbalizer token IDs.
pub const V4_VERDICT_IDS: VerdictTokenIds = VerdictTokenIds {
    safe: 6353,
    transaction: 8821,
    promo: 7648,
    suspicious: 16918,
    phishing: 32529,
};

#[derive(Debug, Clone)]
pub struct GuardianConfig {
    pub name: String,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub n_entry_layers: usize,
    pub n_exit_layers: usize,
    pub max_loops: usize,
    pub exit_threshold: f32,
    pub use_engram: bool,
    pub engram_n_orders: Vec<usize>,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_table_size: usize,
    pub use_dual_engram: bool,
    pub engram_mid_loop: usize,
}

impl GuardianConfig {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn kv_repeat(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    pub fn n_shared_layers(&self) -> usize {
        self.n_layers - self.n_entry_layers - self.n_exit_layers
    }

    fn from_json(v: &JsonValue) -> Result<Self, String> {
        let orders_arr = v.get("engram_n_orders")?.as_array()?;
        let mut engram_n_orders = Vec::with_capacity(orders_arr.len());
        for item in orders_arr {
            engram_n_orders.push(item.as_usize()?);
        }
        let cfg = Self {
            name: v.get("name")?.as_str()?.to_string(),
            vocab_size: v.get("vocab_size")?.as_usize()?,
            d_model: v.get("d_model")?.as_usize()?,
            n_layers: v.get("n_layers")?.as_usize()?,
            n_heads: v.get("n_heads")?.as_usize()?,
            n_kv_heads: v.get("n_kv_heads")?.as_usize()?,
            d_ff: v.get("d_ff")?.as_usize()?,
            max_seq_len: v.get("max_seq_len")?.as_usize()?,
            rope_theta: v.get("rope_theta")?.as_f64()? as f32,
            rms_norm_eps: v.get("rms_norm_eps")?.as_f64()? as f32,
            tie_word_embeddings: v.get("tie_word_embeddings")?.as_bool()?,
            n_entry_layers: v.get("n_entry_layers")?.as_usize()?,
            n_exit_layers: v.get("n_exit_layers")?.as_usize()?,
            max_loops: v.get("max_loops")?.as_usize()?,
            exit_threshold: v.get("exit_threshold")?.as_f64()? as f32,
            use_engram: v.get("use_engram")?.as_bool()?,
            engram_n_orders,
            engram_n_heads: v.get("engram_n_heads")?.as_usize()?,
            engram_head_dim: v.get("engram_head_dim")?.as_usize()?,
            engram_table_size: v.get("engram_table_size")?.as_usize()?,
            use_dual_engram: v
                .get("use_dual_engram")
                .ok()
                .and_then(|x| x.as_bool().ok())
                .unwrap_or(false),
            engram_mid_loop: v
                .get("engram_mid_loop")
                .ok()
                .and_then(|x| x.as_usize().ok())
                .unwrap_or(1),
        };
        if cfg.vocab_size == 0
            || cfg.d_model == 0
            || cfg.n_heads == 0
            || cfg.n_kv_heads == 0
            || cfg.d_ff == 0
            || cfg.max_seq_len == 0
            || cfg.max_loops == 0
            || cfg.d_model % cfg.n_heads != 0
            || (cfg.d_model / cfg.n_heads) % 2 != 0
            || cfg.n_heads % cfg.n_kv_heads != 0
            || cfg.n_entry_layers.saturating_add(cfg.n_exit_layers) > cfg.n_layers
        {
            return Err(format!("Invalid GuardianConfig dimensions: {cfg:?}"));
        }
        Ok(cfg)
    }
}

struct TransformerBlock {
    attn_norm: Vec<f32>,
    w_q: LinearWeight,
    w_k: LinearWeight,
    w_v: LinearWeight,
    w_o: LinearWeight,
    ffn_norm: Vec<f32>,
    w_gate: LinearWeight,
    w_up: LinearWeight,
    w_down: LinearWeight,
}

/// Exact-loop KV-Cache for a single layer (`[cached_len, n_kv_heads * head_dim]`).
/// Supports O(1) in-place append & rewind to eliminate O(T^2) cloning during generation.
#[derive(Debug, Clone, Default)]
pub struct LayerKvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub seq_len: usize,
}

impl LayerKvCache {
    pub fn with_capacity(max_tokens: usize, kv_dim: usize) -> Self {
        Self {
            k: Vec::with_capacity(max_tokens * kv_dim),
            v: Vec::with_capacity(max_tokens * kv_dim),
            seq_len: 0,
        }
    }

    #[inline]
    pub fn truncate_tokens(&mut self, keep_tokens: usize, kv_dim: usize) {
        self.k.truncate(keep_tokens * kv_dim);
        self.v.truncate(keep_tokens * kv_dim);
        self.seq_len = keep_tokens;
    }

    #[inline]
    pub fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
        self.seq_len = 0;
    }
}

/// Reusable scratch buffers shared across all blocks in a forward pass or generation loop.
/// Eliminates ~100-400+ transient heap allocations per message!
#[derive(Default)]
struct BlockScratch {
    norm_all: Vec<f32>,
    q_all: Vec<f32>,
    scores: Vec<f32>,
    attn_all: Vec<f32>,
    proj_all: Vec<f32>,
    gate_all: Vec<f32>,
    up_all: Vec<f32>,
    tmp_kv: LayerKvCache,
}

impl BlockScratch {
    fn ensure_sizes(&mut self, seq_len: usize, total_len: usize, d: usize, d_ff: usize) {
        let sd = seq_len * d;
        let sf = seq_len * d_ff;
        if self.norm_all.len() < sd {
            self.norm_all.resize(sd, 0.0);
        }
        if self.q_all.len() < sd {
            self.q_all.resize(sd, 0.0);
        }
        if self.scores.len() < total_len {
            self.scores.resize(total_len, 0.0);
        }
        if self.attn_all.len() < sd {
            self.attn_all.resize(sd, 0.0);
        }
        if self.proj_all.len() < sd {
            self.proj_all.resize(sd, 0.0);
        }
        if self.gate_all.len() < sf {
            self.gate_all.resize(sf, 0.0);
        }
        if self.up_all.len() < sf {
            self.up_all.resize(sf, 0.0);
        }
    }
}

#[derive(Debug, Clone)]
pub struct FastScoreResult {
    pub verdict: &'static str,
    pub risk_prob: f32,
    pub prob_safe: f32,
    pub prob_transaction: f32,
    pub prob_promo: f32,
    pub prob_suspicious: f32,
    pub prob_phishing: f32,
    pub loops_used: usize,
    pub mean_engram_gate: f32,
    pub mean_engram_mid_gate: f32,
    pub engram_io: EngramIoStats,
    pub engram_mid_io: EngramIoStats,
}

#[derive(Debug, Clone)]
pub struct ClassScoreResult {
    pub best_idx: usize,
    pub best_token_id: usize,
    pub probs: Vec<f32>,
    pub loops_used: usize,
    pub mean_engram_gate: f32,
    pub mean_engram_mid_gate: f32,
    pub engram_io: EngramIoStats,
}

#[derive(Debug, Clone)]
pub struct GenerateResult {
    pub token_ids: Vec<u32>,
    pub avg_loops: f32,
    pub mean_engram_gate: f32,
    pub mean_engram_mid_gate: f32,
    pub engram_io: EngramIoStats,
}

#[derive(Debug, Clone, Copy)]
pub struct GenerateOptions {
    pub repetition_penalty: f32, // 1.0 = disabled (greedy exact), e.g. 1.15 for chat
    pub repetition_window: usize,
    pub min_p: f32,              // 0.0 = disabled (greedy exact)
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            repetition_penalty: 1.0,
            repetition_window: 64,
            min_p: 0.0,
        }
    }
}

pub struct LoopedGuardianEngine {
    pub cfg: GuardianConfig,
    pub five_class: bool,
    pub weight_bytes_in_ram: usize,
    pub engram_enabled: bool,
    pub active_loops: usize,
    tok_emb: LinearWeight,
    entry_layers: Vec<TransformerBlock>,
    engram: Option<EngramModule>,
    engram_mid: Option<EngramModule>,
    shared_layers: Vec<TransformerBlock>,
    exit_layers: Vec<TransformerBlock>,
    loop_step_emb: Vec<f32>,      // [max_loops * d_model]
    input_inject_scale: Vec<f32>, // [d_model]
    halt_norm: Vec<f32>,          // [d_model]
    halt_head_w: Vec<f32>,        // [d_model]
    halt_head_b: f32,
    final_norm: Vec<f32>,         // [d_model]
    rope_cos: Vec<f32>,           // [max_seq_len * (head_dim / 2)]
    rope_sin: Vec<f32>,           // [max_seq_len * (head_dim / 2)]
    active_adapter: Option<LoRAAdapter>, // MODL Pillar M: hot-swappable `.glora` module!
}

struct RawTensorMeta {
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
}

impl LoopedGuardianEngine {
    /// Stream `.gslm` Q4_0 weights tensor-by-tensor straight from disk (ZERO double-buffering!)
    /// and open `.engram` flash handle (`0.00 MB` table RAM!).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load<P1: AsRef<Path>, P2: AsRef<Path>>(
        gslm_path: P1,
        engram_path: Option<P2>,
    ) -> Result<Self, String> {
        Self::load_with_dual_engram(gslm_path, engram_path, None::<&Path>)
    }

    /// Stream `.gslm` Q4_0 weights + Dual Flash Engram (`entry` + optional `_mid.engram` handles,
    /// `0.00 MB` table RAM!). Backward-compatible when `engram_mid_path` is `None`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_with_dual_engram<P1: AsRef<Path>, P2: AsRef<Path>, P3: AsRef<Path>>(
        gslm_path: P1,
        engram_path: Option<P2>,
        engram_mid_path: Option<P3>,
    ) -> Result<Self, String> {
        let file = File::open(gslm_path.as_ref())
            .map_err(|e| format!("Failed to open .gslm file: {e}"))?;
        let store = match engram_path {
            Some(p) => Some(EngramDiskStore::open(p)?),
            None => None,
        };
        let mid_store = match engram_mid_path {
            Some(p) => Some(EngramDiskStore::open(p)?),
            None => None,
        };
        Self::load_from_reader(file, store, mid_store)
    }

    /// Load directly from in-memory `.gslm` and `.engram` byte buffers (for iPhone Safari `wasm32`!).
    pub fn from_bytes(gslm_bytes: &[u8], engram_bytes: Option<Vec<u8>>) -> Result<Self, String> {
        Self::from_bytes_with_dual_engram(gslm_bytes, engram_bytes, None)
    }

    /// Load directly from in-memory `.gslm`, `.engram`, and optional `_mid.engram` byte buffers.
    pub fn from_bytes_with_dual_engram(
        gslm_bytes: &[u8],
        engram_bytes: Option<Vec<u8>>,
        engram_mid_bytes: Option<Vec<u8>>,
    ) -> Result<Self, String> {
        let store = match engram_bytes {
            Some(b) => Some(EngramDiskStore::from_bytes(b)?),
            None => None,
        };
        let mid_store = match engram_mid_bytes {
            Some(b) => Some(EngramDiskStore::from_bytes(b)?),
            None => None,
        };
        Self::load_from_reader(Cursor::new(gslm_bytes), store, mid_store)
    }

    fn load_from_reader<R: Read + Seek>(
        mut file: R,
        engram_store: Option<EngramDiskStore>,
        engram_mid_store: Option<EngramDiskStore>,
    ) -> Result<Self, String> {
        let mut prefix = [0u8; 16];
        file.read_exact(&mut prefix)
            .map_err(|e| format!("Failed to read .gslm prefix: {e}"))?;
        if &prefix[0..4] != GSLM_MAGIC {
            return Err("Invalid .gslm magic".into());
        }
        let version = u32::from_le_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]);
        if version != GSLM_VERSION {
            return Err(format!("Unsupported .gslm version: {version}"));
        }
        let header_len =
            u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize;
        let payload_offset =
            u32::from_le_bytes([prefix[12], prefix[13], prefix[14], prefix[15]]) as usize;

        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes)
            .map_err(|e| format!("Failed to read .gslm header JSON: {e}"))?;
        let header_str = std::str::from_utf8(&header_bytes)
            .map_err(|_| "Invalid UTF-8 in .gslm JSON header")?;
        let header = parse_json(header_str)?;
        let five_class = header
            .get("verdict_mode")
            .ok()
            .and_then(|v| v.as_str().ok())
            .map_or(false, |s| s == "5class");
        let cfg = GuardianConfig::from_json(header.get("config")?)?;

        let mut meta_map: HashMap<String, RawTensorMeta> = HashMap::new();
        for item in header.get("tensors")?.as_array()? {
            let name = item.get("name")?.as_str()?.to_string();
            let dtype = item.get("dtype")?.as_str()?.to_string();
            let offset = item.get("offset")?.as_usize()?;
            let nbytes = item.get("nbytes")?.as_usize()?;
            let mut shape = Vec::new();
            for d in item.get("shape")?.as_array()? {
                shape.push(d.as_usize()?);
            }
            meta_map.insert(
                name,
                RawTensorMeta {
                    dtype,
                    shape,
                    offset,
                    nbytes,
                },
            );
        }
        drop(header_bytes);

        let mut weight_bytes_in_ram = 0usize;

        let read_raw = |f: &mut R, m: &RawTensorMeta| -> Result<Vec<u8>, String> {
            let pos = (payload_offset + m.offset) as u64;
            f.seek(SeekFrom::Start(pos))
                .map_err(|e| format!("Seek failed at {pos}: {e}"))?;
            let mut raw = vec![0u8; m.nbytes];
            f.read_exact(&mut raw)
                .map_err(|e| format!("Read failed at {pos}: {e}"))?;
            Ok(raw)
        };

        let take_linear = |f: &mut R,
                           name: &str,
                           exp_rows: usize,
                           exp_cols: usize,
                           bytes_acc: &mut usize|
         -> Result<LinearWeight, String> {
            let m = meta_map
                .get(name)
                .ok_or_else(|| format!("Missing 2D tensor '{name}'"))?;
            if m.shape.len() != 2 || m.shape[0] != exp_rows || m.shape[1] != exp_cols {
                return Err(format!(
                    "Tensor '{name}' expected shape [{exp_rows}, {exp_cols}], got {:?}",
                    m.shape
                ));
            }
                let raw = read_raw(f, m)?;
                *bytes_acc += raw.len();
                match m.dtype.as_str() {
                    "q4_0" => Ok(LinearWeight::Q4(Q4Matrix::from_bytes(
                        m.shape[0], m.shape[1], raw,
                    )?)),
                    "q8_0" => Ok(LinearWeight::Q8(Q8Matrix::from_bytes(
                        m.shape[0], m.shape[1], raw,
                    )?)),
                    "fp16" | "f16" => {
                        if raw.len() != m.shape[0] * m.shape[1] * 2 {
                            return Err(format!("Tensor '{name}' f16 byte length mismatch"));
                        }
                        let mut data = Vec::with_capacity(m.shape[0] * m.shape[1]);
                        for c in raw.chunks_exact(2) {
                            data.push(u16::from_le_bytes([c[0], c[1]]));
                        }
                        Ok(LinearWeight::F16 {
                            rows: m.shape[0],
                            cols: m.shape[1],
                            data,
                        })
                    }
                    "fp32" | "f32" => {
                        if raw.len() != m.shape[0] * m.shape[1] * 4 {
                            return Err(format!("Tensor '{name}' f32 byte length mismatch"));
                        }
                        let mut data = Vec::with_capacity(m.shape[0] * m.shape[1]);
                        for c in raw.chunks_exact(4) {
                            data.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                        }
                        Ok(LinearWeight::F32 {
                            rows: m.shape[0],
                            cols: m.shape[1],
                            data,
                        })
                    }
                    other => Err(format!(
                        "Tensor '{name}' unsupported linear dtype '{other}'"
                    )),
                }
            };

        let take_f32 = |f: &mut R, name: &str, exp_len: usize, bytes_acc: &mut usize| -> Result<Vec<f32>, String> {
            let m = meta_map
                .get(name)
                .ok_or_else(|| format!("Missing fp32 tensor '{name}'"))?;
            if m.dtype != "fp32" || m.nbytes % 4 != 0 {
                return Err(format!("Tensor '{name}' expected fp32, got {}", m.dtype));
            }
            let raw = read_raw(f, m)?;
            let mut out = Vec::with_capacity(m.nbytes / 4);
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            if out.len() != exp_len {
                return Err(format!(
                    "Tensor '{name}' expected {exp_len} fp32 elems, got {}",
                    out.len()
                ));
            }
            *bytes_acc += m.nbytes;
            Ok(out)
        };

        let take_canon_u32 =
            |f: &mut R, name: &str, bytes_acc: &mut usize| -> Result<Vec<u32>, String> {
                let m = meta_map
                    .get(name)
                    .ok_or_else(|| format!("Missing canonical_map tensor '{name}'"))?;
                let raw = read_raw(f, m)?;
                match m.dtype.as_str() {
                    "u16" if m.nbytes % 2 == 0 => {
                        let mut out = Vec::with_capacity(m.nbytes / 2);
                        for chunk in raw.chunks_exact(2) {
                            out.push(u16::from_le_bytes([chunk[0], chunk[1]]) as u32);
                        }
                        *bytes_acc += out.len() * std::mem::size_of::<u32>();
                        Ok(out)
                    }
                    "u32" if m.nbytes % 4 == 0 => {
                        let mut out = Vec::with_capacity(m.nbytes / 4);
                        for chunk in raw.chunks_exact(4) {
                            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                        }
                        *bytes_acc += m.nbytes;
                        Ok(out)
                    }
                    other => Err(format!(
                        "Tensor '{name}' expected u16/u32 canonical_map, got {other}"
                    )),
                }
            };

        let d_model = cfg.d_model;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim();
        let d_ff = cfg.d_ff;
        let load_block =
            |f: &mut R, prefix: &str, bytes_acc: &mut usize| -> Result<TransformerBlock, String> {
                Ok(TransformerBlock {
                    attn_norm: take_f32(f, &format!("{prefix}.attn_norm.weight"), d_model, bytes_acc)?,
                    w_q: take_linear(f, &format!("{prefix}.attn.w_q.weight"), d_model, d_model, bytes_acc)?,
                    w_k: take_linear(f, &format!("{prefix}.attn.w_k.weight"), kv_dim, d_model, bytes_acc)?,
                    w_v: take_linear(f, &format!("{prefix}.attn.w_v.weight"), kv_dim, d_model, bytes_acc)?,
                    w_o: take_linear(f, &format!("{prefix}.attn.w_o.weight"), d_model, d_model, bytes_acc)?,
                    ffn_norm: take_f32(f, &format!("{prefix}.ffn_norm.weight"), d_model, bytes_acc)?,
                    w_gate: take_linear(f, &format!("{prefix}.ffn.w_gate.weight"), d_ff, d_model, bytes_acc)?,
                    w_up: take_linear(f, &format!("{prefix}.ffn.w_up.weight"), d_ff, d_model, bytes_acc)?,
                    w_down: take_linear(f, &format!("{prefix}.ffn.w_down.weight"), d_model, d_ff, bytes_acc)?,
                })
            };

        let tok_emb = take_linear(&mut file, "tok_emb.weight", cfg.vocab_size, d_model, &mut weight_bytes_in_ram)?;

        let mut entry_layers = Vec::with_capacity(cfg.n_entry_layers);
        for i in 0..cfg.n_entry_layers {
            entry_layers.push(load_block(
                &mut file,
                &format!("entry_layers.{i}"),
                &mut weight_bytes_in_ram,
            )?);
        }

        let engram = if cfg.use_engram {
            let store = engram_store
                .ok_or_else(|| "Model requires an .engram file, but none was provided".to_string())?;
            let canonical_map = if meta_map.contains_key("engram.canonical_map") {
                Some(take_canon_u32(
                    &mut file,
                    "engram.canonical_map",
                    &mut weight_bytes_in_ram,
                )?)
            } else {
                None
            };
            let num_tables = cfg.engram_n_orders.len() * cfg.engram_n_heads;
            let d_mem = num_tables * cfg.engram_head_dim;
            Some(EngramModule {
                d_model: cfg.d_model,
                n_orders: cfg.engram_n_orders.clone(),
                n_heads: cfg.engram_n_heads,
                head_dim: cfg.engram_head_dim,
                table_size: cfg.engram_table_size,
                num_tables,
                d_mem,
                rms_eps: cfg.rms_norm_eps,
                canonical_map,
                h_norm: take_f32(&mut file, "engram.h_norm.weight", d_model, &mut weight_bytes_in_ram)?,
                k_norm: take_f32(&mut file, "engram.k_norm.weight", d_model, &mut weight_bytes_in_ram)?,
                w_k: take_linear(&mut file, "engram.w_k.weight", d_model, d_mem, &mut weight_bytes_in_ram)?,
                w_v: take_linear(&mut file, "engram.w_v.weight", d_model, d_mem, &mut weight_bytes_in_ram)?,
                store,
            })
        } else {
            None
        };

        let engram_mid = if cfg.use_engram && cfg.use_dual_engram {
            match engram_mid_store {
                Some(store) => {
                    let canonical_map = if meta_map.contains_key("engram_mid.canonical_map") {
                        Some(take_canon_u32(
                            &mut file,
                            "engram_mid.canonical_map",
                            &mut weight_bytes_in_ram,
                        )?)
                    } else {
                        None
                    };
                    let num_tables = cfg.engram_n_orders.len() * cfg.engram_n_heads;
                    let d_mem = num_tables * cfg.engram_head_dim;
                    Some(EngramModule {
                        d_model: cfg.d_model,
                        n_orders: cfg.engram_n_orders.clone(),
                        n_heads: cfg.engram_n_heads,
                        head_dim: cfg.engram_head_dim,
                        table_size: cfg.engram_table_size,
                        num_tables,
                        d_mem,
                        rms_eps: cfg.rms_norm_eps,
                        canonical_map,
                        h_norm: take_f32(
                            &mut file,
                            "engram_mid.h_norm.weight",
                            d_model,
                            &mut weight_bytes_in_ram,
                        )?,
                        k_norm: take_f32(
                            &mut file,
                            "engram_mid.k_norm.weight",
                            d_model,
                            &mut weight_bytes_in_ram,
                        )?,
                        w_k: take_linear(
                            &mut file,
                            "engram_mid.w_k.weight",
                            d_model,
                            d_mem,
                            &mut weight_bytes_in_ram,
                        )?,
                        w_v: take_linear(
                            &mut file,
                            "engram_mid.w_v.weight",
                            d_model,
                            d_mem,
                            &mut weight_bytes_in_ram,
                        )?,
                        store,
                    })
                }
                None => None,
            }
        } else {
            None
        };

        let n_shared = cfg.n_shared_layers();
        let mut shared_layers = Vec::with_capacity(n_shared);
        for i in 0..n_shared {
            shared_layers.push(load_block(
                &mut file,
                &format!("shared_layers.{i}"),
                &mut weight_bytes_in_ram,
            )?);
        }

        let mut exit_layers = Vec::with_capacity(cfg.n_exit_layers);
        for i in 0..cfg.n_exit_layers {
            exit_layers.push(load_block(
                &mut file,
                &format!("exit_layers.{i}"),
                &mut weight_bytes_in_ram,
            )?);
        }

        let loop_step_emb = take_f32(&mut file, "loop_step_emb.weight", cfg.max_loops * d_model, &mut weight_bytes_in_ram)?;
        let input_inject_scale =
            take_f32(&mut file, "input_inject_scale", d_model, &mut weight_bytes_in_ram)?;
        let halt_norm = take_f32(&mut file, "halt_norm.weight", d_model, &mut weight_bytes_in_ram)?;
        let halt_head_w = take_f32(&mut file, "halt_head.weight", d_model, &mut weight_bytes_in_ram)?;
        let halt_head_b_vec = take_f32(&mut file, "halt_head.bias", 1, &mut weight_bytes_in_ram)?;
        let halt_head_b = halt_head_b_vec[0];
        let final_norm = take_f32(&mut file, "final_norm.weight", d_model, &mut weight_bytes_in_ram)?;

        // Precompute RoPE cos/sin tables deterministically (`[max_seq_len, head_dim / 2]`)
        let half_dim = cfg.head_dim() / 2;
        let mut rope_cos = vec![0.0f32; cfg.max_seq_len * half_dim];
        let mut rope_sin = vec![0.0f32; cfg.max_seq_len * half_dim];
        let mut inv_freq = vec![0.0f32; half_dim];
        for k in 0..half_dim {
            inv_freq[k] = 1.0f32 / cfg.rope_theta.powf((k as f32) / (half_dim as f32));
        }
        for pos in 0..cfg.max_seq_len {
            let p = pos as f32;
            for k in 0..half_dim {
                let angle = p * inv_freq[k];
                rope_cos[pos * half_dim + k] = angle.cos();
                rope_sin[pos * half_dim + k] = angle.sin();
            }
        }

        let env_loops = std::env::var("MODL1_NUM_LOOPS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 8))
            .unwrap_or(cfg.max_loops);
        let env_engram = std::env::var("MODL1_ENGRAM")
            .ok()
            .map(|s| {
                let lc = s.trim().to_ascii_lowercase();
                !matches!(lc.as_str(), "0" | "false" | "off" | "no")
            })
            .unwrap_or(true);

        Ok(Self {
            cfg,
            five_class,
            weight_bytes_in_ram,
            engram_enabled: env_engram,
            active_loops: env_loops,
            tok_emb,
            entry_layers,
            engram,
            engram_mid,
            shared_layers,
            exit_layers,
            loop_step_emb,
            input_inject_scale,
            halt_norm,
            halt_head_w,
            halt_head_b,
            final_norm,
            rope_cos,
            rope_sin,
            active_adapter: None,
        })
    }

    /// Accurate total weight RAM in bytes (frozen backbone + currently mounted FP16 `.glora` adapter).
    pub fn total_weight_ram_bytes(&self) -> usize {
        self.weight_bytes_in_ram
            + self.active_adapter.as_ref().map_or(0, |a| a.ram_bytes)
    }

    /// MODL Pillar M: Instant `<1 ms` in-RAM `.glora` adapter hot-swap (or `None` for raw Core!).
    pub fn set_adapter(&mut self, adapter: Option<LoRAAdapter>) {
        self.active_adapter = adapter;
    }

    /// Zero-copy move of the currently mounted adapter out of the engine (for RAM caching).
    pub fn take_adapter(&mut self) -> Option<LoRAAdapter> {
        self.active_adapter.take()
    }

    /// Load a `.glora` v1 binary from flash storage and mount it onto the frozen Core.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_adapter<P: AsRef<Path>>(&mut self, path: P) -> Result<String, String> {
        let adapter = LoRAAdapter::load(
            path,
            self.cfg.n_entry_layers,
            self.cfg.n_shared_layers(),
            self.cfg.n_exit_layers,
        )?;
        let name = adapter.adapter_name.clone();
        self.active_adapter = Some(adapter);
        Ok(name)
    }

    /// Load a `.glora` v1 adapter directly from bytes (works in `wasm32` too!).
    pub fn load_adapter_bytes(&mut self, bytes: &[u8]) -> Result<String, String> {
        let adapter = LoRAAdapter::from_bytes(
            bytes,
            self.cfg.n_entry_layers,
            self.cfg.n_shared_layers(),
            self.cfg.n_exit_layers,
        )?;
        let name = adapter.adapter_name.clone();
        self.active_adapter = Some(adapter);
        Ok(name)
    }

    pub fn active_adapter(&self) -> Option<&LoRAAdapter> {
        self.active_adapter.as_ref()
    }

    pub fn active_adapter_name(&self) -> Option<&str> {
        self.active_adapter
            .as_ref()
            .map(|a| a.adapter_name.as_str())
    }

    /// True when running a dedicated 5-class Shield Base without an external adapter.
    pub fn uses_v4_shield_base(&self) -> bool {
        self.active_adapter.is_none() && self.five_class && self.cfg.use_dual_engram
    }

    pub fn is_five_class(&self) -> bool {
        self.five_class
            || self
                .active_adapter
                .as_ref()
                .and_then(|a| a.verdict_ids)
                .is_some()
    }

    pub fn has_dual_engram_loaded(&self) -> bool {
        self.engram_enabled && self.engram_mid.is_some()
    }

    /// Live runtime ablation toggle for Flash Engram (`0.0 ms`, zero core reload).
    pub fn set_engram_enabled(&mut self, enabled: bool) {
        self.engram_enabled = enabled;
    }

    /// Execute one TransformerBlock over `h` (`[seq_len, d_model]`), appending K/V in-place into
    /// `kv_cache` (O(1) append, zero copying of past tokens!) and reusing `scratch` buffers.
    fn run_block_in_place(
        &self,
        blk: &TransformerBlock,
        block_lora: Option<&BlockLoRA>,
        h: &mut [f32],
        seq_len: usize,
        kv_cache: &mut LayerKvCache,
        scratch: &mut BlockScratch,
    ) {
        let d = self.cfg.d_model;
        let n_heads = self.cfg.n_heads;
        let n_kv = self.cfg.n_kv_heads;
        let head_dim = self.cfg.head_dim();
        let half_dim = head_dim / 2;
        let kv_repeat = self.cfg.kv_repeat();
        let kv_dim = n_kv * head_dim;
        let d_ff = self.cfg.d_ff;
        let past_len = kv_cache.seq_len;
        let total_len = past_len + seq_len;

        scratch.ensure_sizes(seq_len, total_len, d, d_ff);
        let sd = seq_len * d;
        let sf = seq_len * d_ff;

        // 1. Attention Pre-Norm + Cache-Tiled Q/K/V MatMat + RoPE
        let norm_all = &mut scratch.norm_all[..sd];
        for t in 0..seq_len {
            rms_norm_vec(
                &h[t * d..(t + 1) * d],
                &blk.attn_norm,
                self.cfg.rms_norm_eps,
                &mut norm_all[t * d..(t + 1) * d],
            );
        }

        let q_all = &mut scratch.q_all[..sd];
        let past_kv_elems = past_len * kv_dim;
        let total_kv_elems = total_len * kv_dim;
        kv_cache.k.resize(total_kv_elems, 0.0);
        kv_cache.v.resize(total_kv_elems, 0.0);

        blk.w_q.matmat(norm_all, seq_len, q_all);
        blk.w_k
            .matmat(norm_all, seq_len, &mut kv_cache.k[past_kv_elems..total_kv_elems]);
        blk.w_v
            .matmat(norm_all, seq_len, &mut kv_cache.v[past_kv_elems..total_kv_elems]);
        if let Some(bl) = block_lora {
            if let Some(ref p) = bl.w_q {
                p.add_matmat_into(norm_all, seq_len, q_all);
            }
            if let Some(ref p) = bl.w_k {
                p.add_matmat_into(
                    norm_all,
                    seq_len,
                    &mut kv_cache.k[past_kv_elems..total_kv_elems],
                );
            }
            if let Some(ref p) = bl.w_v {
                p.add_matmat_into(
                    norm_all,
                    seq_len,
                    &mut kv_cache.v[past_kv_elems..total_kv_elems],
                );
            }
        }
        kv_cache.seq_len = total_len;

        for t in 0..seq_len {
            let q_t = &mut q_all[t * d..(t + 1) * d];
            let k_t = &mut kv_cache.k[(past_len + t) * kv_dim..(past_len + t + 1) * kv_dim];
            let pos = past_len + t;
            let cos = &self.rope_cos[pos * half_dim..(pos + 1) * half_dim];
            let sin = &self.rope_sin[pos * half_dim..(pos + 1) * half_dim];

            for hd in 0..n_heads {
                let slice = &mut q_t[hd * head_dim..(hd + 1) * head_dim];
                for i in 0..half_dim {
                    let e = slice[2 * i];
                    let o = slice[2 * i + 1];
                    slice[2 * i] = e * cos[i] - o * sin[i];
                    slice[2 * i + 1] = e * sin[i] + o * cos[i];
                }
            }
            for hd in 0..n_kv {
                let slice = &mut k_t[hd * head_dim..(hd + 1) * head_dim];
                for i in 0..half_dim {
                    let e = slice[2 * i];
                    let o = slice[2 * i + 1];
                    slice[2 * i] = e * cos[i] - o * sin[i];
                    slice[2 * i + 1] = e * sin[i] + o * cos[i];
                }
            }
        }

        // 2. Causal Grouped-Query Attention (AVX2+FMA vectorized + multi-threaded prefill) + Residual #1
        let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();
        let attn_all = &mut scratch.attn_all[..sd];
        attn_all.fill(0.0);

        let k_all = &kv_cache.k[..total_len * kv_dim];
        let v_all = &kv_cache.v[..total_len * kv_dim];

        let run_attn_chunk = |t_start: usize, out_chunk: &mut [f32]| {
            let chunk_t = out_chunk.len() / d;
            let mut stack_scores = [0.0f32; 512];
            let mut heap_scores = if total_len > 512 {
                vec![0.0f32; total_len]
            } else {
                Vec::new()
            };
            let local_scores: &mut [f32] = if total_len <= 512 {
                &mut stack_scores[..total_len]
            } else {
                &mut heap_scores[..total_len]
            };
            for ti in 0..chunk_t {
                let t = t_start + ti;
                let abs_pos = past_len + t;
                let attend_len = abs_pos + 1;
                let q_t = &q_all[t * d..(t + 1) * d];
                let attn_t = &mut out_chunk[ti * d..(ti + 1) * d];

                for hq in 0..n_heads {
                    let hkv = hq / kv_repeat;
                    let q_vec = &q_t[hq * head_dim..(hq + 1) * head_dim];

                    let mut max_s = f32::NEG_INFINITY;
                    for tk in 0..attend_len {
                        let k_vec = &k_all
                            [tk * kv_dim + hkv * head_dim..tk * kv_dim + (hkv + 1) * head_dim];
                        let s = dot_f32(q_vec, k_vec) * inv_sqrt_hd;
                        local_scores[tk] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }

                    let mut sum_exp = 0.0f32;
                    for tk in 0..attend_len {
                        let e = (local_scores[tk] - max_s).exp();
                        local_scores[tk] = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0f32 / sum_exp;

                    let out_head = &mut attn_t[hq * head_dim..(hq + 1) * head_dim];
                    for tk in 0..attend_len {
                        let w = local_scores[tk] * inv_sum;
                        let v_vec = &v_all
                            [tk * kv_dim + hkv * head_dim..tk * kv_dim + (hkv + 1) * head_dim];
                        axpy_f32(out_head, w, v_vec);
                    }
                }
            }
        };

        if seq_len >= 16 && pool::num_threads() > 1 {
            pool::parallel_for_items_mut(attn_all, d, run_attn_chunk);
        } else {
            let scores = &mut scratch.scores[..total_len];
            for t in 0..seq_len {
                let abs_pos = past_len + t;
                let attend_len = abs_pos + 1;
                let q_t = &q_all[t * d..(t + 1) * d];
                let attn_t = &mut attn_all[t * d..(t + 1) * d];

                for hq in 0..n_heads {
                    let hkv = hq / kv_repeat;
                    let q_vec = &q_t[hq * head_dim..(hq + 1) * head_dim];

                    let mut max_s = f32::NEG_INFINITY;
                    for tk in 0..attend_len {
                        let k_vec = &k_all
                            [tk * kv_dim + hkv * head_dim..tk * kv_dim + (hkv + 1) * head_dim];
                        let s = dot_f32(q_vec, k_vec) * inv_sqrt_hd;
                        scores[tk] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }

                    let mut sum_exp = 0.0f32;
                    for tk in 0..attend_len {
                        let e = (scores[tk] - max_s).exp();
                        scores[tk] = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0f32 / sum_exp;

                    let out_head = &mut attn_t[hq * head_dim..(hq + 1) * head_dim];
                    for tk in 0..attend_len {
                        let w = scores[tk] * inv_sum;
                        let v_vec = &v_all
                            [tk * kv_dim + hkv * head_dim..tk * kv_dim + (hkv + 1) * head_dim];
                        axpy_f32(out_head, w, v_vec);
                    }
                }
            }
        }

        let proj_all = &mut scratch.proj_all[..sd];
        blk.w_o.matmat(attn_all, seq_len, proj_all);
        if let Some(bl) = block_lora {
            if let Some(ref p) = bl.w_o {
                p.add_matmat_into(attn_all, seq_len, proj_all);
            }
        }
        for i in 0..sd {
            h[i] += proj_all[i];
        }

        // 3. SwiGLU FFN Pre-Norm + Cache-Tiled MatMat + Residual #2
        for t in 0..seq_len {
            rms_norm_vec(
                &h[t * d..(t + 1) * d],
                &blk.ffn_norm,
                self.cfg.rms_norm_eps,
                &mut norm_all[t * d..(t + 1) * d],
            );
        }
        let gate_all = &mut scratch.gate_all[..sf];
        let up_all = &mut scratch.up_all[..sf];
        blk.w_gate.matmat(norm_all, seq_len, gate_all);
        blk.w_up.matmat(norm_all, seq_len, up_all);
        if let Some(bl) = block_lora {
            if let Some(ref p) = bl.w_gate {
                p.add_matmat_sliced_into(norm_all, seq_len, d, d_ff, gate_all);
            }
            if let Some(ref p) = bl.w_up {
                p.add_matmat_sliced_into(norm_all, seq_len, d, d_ff, up_all);
            }
        }

        for i in 0..sf {
            let g = gate_all[i];
            let silu = g / (1.0f32 + (-g).exp());
            gate_all[i] = silu * up_all[i];
        }
        blk.w_down.matmat(gate_all, seq_len, proj_all);
        if let Some(bl) = block_lora {
            if let Some(ref p) = bl.w_down {
                p.add_matmat_sliced_into(gate_all, seq_len, d_ff, d, proj_all);
            }
        }
        for i in 0..sd {
            h[i] += proj_all[i];
        }
    }

    /// Run the full Looped + Dual-Engram forward pass and return
    /// `(final_normed_last_hidden, loops_used, mean_gate, combined_engram_io, new_kv_caches)`.
    pub fn forward_hidden(
        &self,
        token_ids: &[u32],
        prefix_ids: &[u32],
        past_caches: Option<&[LayerKvCache]>,
        early_exit: bool,
    ) -> Result<(Vec<f32>, usize, f32, EngramIoStats, Vec<LayerKvCache>), String> {
        let mut caches = match past_caches {
            Some(c) => c.to_vec(),
            None => vec![LayerKvCache::default(); self.cfg.n_layers],
        };
        let mut scratch = BlockScratch::default();
        let (last_normed, loops_used, mean_gate, _mid_g, combined_io, _mid_io) =
            self.forward_hidden_melt_in_place(
                token_ids,
                prefix_ids,
                &mut caches,
                &mut scratch,
                early_exit,
            )?;
        Ok((last_normed, loops_used, mean_gate, combined_io, caches))
    }

    /// Fast 1-pass classification forward (discards KV after each block — reuses 1 tiny `tmp_kv`!).
    fn forward_hidden_classify(
        &self,
        token_ids: &[u32],
        early_exit: bool,
    ) -> Result<(Vec<f32>, usize, f32, f32, EngramIoStats, EngramIoStats), String> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err("Empty token_ids".into());
        }
        if seq_len > self.cfg.max_seq_len {
            return Err(format!(
                "Sequence length {} exceeds max_seq_len {}",
                seq_len, self.cfg.max_seq_len
            ));
        }

        let d = self.cfg.d_model;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim();
        let mut scratch = BlockScratch::default();
        scratch.tmp_kv = LayerKvCache::with_capacity(seq_len, kv_dim);

        let mut h = vec![0.0f32; seq_len * d];
        for (t, &tid) in token_ids.iter().enumerate() {
            if (tid as usize) >= self.cfg.vocab_size {
                return Err(format!("Token ID {tid} out of range"));
            }
            self.tok_emb
                .dequant_row_into(tid as usize, &mut h[t * d..(t + 1) * d]);
        }

        // Reuse ONE single LayerKvCache across all layers since classification never decodes!
        let mut block_kv = std::mem::take(&mut scratch.tmp_kv);

        for (idx, blk) in self.entry_layers.iter().enumerate() {
            block_kv.clear();
            let bl = self.active_adapter.as_ref().map(|a| &a.entry_layers[idx]);
            self.run_block_in_place(blk, bl, &mut h, seq_len, &mut block_kv, &mut scratch);
        }

        let (mean_gate, entry_io) = if self.engram_enabled {
            if let Some(ref eng) = self.engram {
                eng.apply_in_place(&mut h, token_ids, &[])?
            } else {
                (0.0, EngramIoStats::default())
            }
        } else {
            (0.0, EngramIoStats::default())
        };
        let h_entry = h.clone();

        let k_max = self.active_loops;
        let mut remaining = vec![1.0f32; seq_len];
        let mut halt_buf = vec![0.0f32; d];
        let mut loops_used = 0usize;
        let mut mean_mid_gate = 0.0f32;
        let mut mid_io = EngramIoStats::default();

        for step in 0..k_max {
            loops_used = step + 1;
            let emb_idx = step.min(self.cfg.max_loops.saturating_sub(1));
            let step_emb = &self.loop_step_emb[emb_idx * d..(emb_idx + 1) * d];
            if step == 0 {
                for t in 0..seq_len {
                    let h_t = &mut h[t * d..(t + 1) * d];
                    for i in 0..d {
                        h_t[i] += step_emb[i];
                    }
                }
            } else {
                for t in 0..seq_len {
                    let h_t = &mut h[t * d..(t + 1) * d];
                    let he_t = &h_entry[t * d..(t + 1) * d];
                    for i in 0..d {
                        h_t[i] += step_emb[i] + self.input_inject_scale[i] * he_t[i];
                    }
                }
            }

            for (idx, blk) in self.shared_layers.iter().enumerate() {
                block_kv.clear();
                let bl = self.active_adapter.as_ref().map(|a| &a.shared_layers[idx]);
                self.run_block_in_place(blk, bl, &mut h, seq_len, &mut block_kv, &mut scratch);
            }

            if self.engram_enabled {
                if let Some(ref eng_mid) = self.engram_mid {
                    if step == self.cfg.engram_mid_loop {
                        let (mg, mio) = eng_mid.apply_in_place(&mut h, token_ids, &[])?;
                        mean_mid_gate = mg;
                        mid_io = mio;
                    }
                }
            }

            if step < k_max - 1 {
                let mut halted_sum = 0.0f32;
                for t in 0..seq_len {
                    let h_t = &h[t * d..(t + 1) * d];
                    rms_norm_vec(h_t, &self.halt_norm, self.cfg.rms_norm_eps, &mut halt_buf);
                    let mut logit = self.halt_head_b;
                    for i in 0..d {
                        logit += halt_buf[i] * self.halt_head_w[i];
                    }
                    let hazard = 1.0f32 / (1.0f32 + (-logit).exp());
                    remaining[t] *= 1.0f32 - hazard;
                    halted_sum += 1.0f32 - remaining[t];
                }
                if early_exit {
                    let cum_halted = halted_sum / (seq_len as f32);
                    if cum_halted >= self.cfg.exit_threshold {
                        break;
                    }
                }
            }
        }

        for (idx, blk) in self.exit_layers.iter().enumerate() {
            block_kv.clear();
            let bl = self.active_adapter.as_ref().map(|a| &a.exit_layers[idx]);
            self.run_block_in_place(blk, bl, &mut h, seq_len, &mut block_kv, &mut scratch);
        }

        let mut last_normed = vec![0.0f32; d];
        rms_norm_vec(
            &h[(seq_len - 1) * d..seq_len * d],
            &self.final_norm,
            self.cfg.rms_norm_eps,
            &mut last_normed,
        );

        let combined_io = entry_io.combine(mid_io);
        Ok((
            last_normed,
            loops_used,
            mean_gate,
            mean_mid_gate,
            combined_io,
            mid_io,
        ))
    }

    /// Incremental decode forward updating `caches` in-place (O(1) append per decode token).
    fn forward_hidden_melt_in_place(
        &self,
        token_ids: &[u32],
        prefix_ids: &[u32],
        caches: &mut [LayerKvCache],
        scratch: &mut BlockScratch,
        early_exit: bool,
    ) -> Result<(Vec<f32>, usize, f32, f32, EngramIoStats, EngramIoStats), String> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err("Empty token_ids".into());
        }
        let past_len = caches.first().map_or(0, |c| c.seq_len);
        if past_len + seq_len > self.cfg.max_seq_len {
            return Err(format!(
                "Sequence length {} exceeds max_seq_len {}",
                past_len + seq_len,
                self.cfg.max_seq_len
            ));
        }

        let d = self.cfg.d_model;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim();
        let n_en = self.cfg.n_entry_layers;
        let n_sh = self.cfg.n_shared_layers();

        let mut h = vec![0.0f32; seq_len * d];
        for (t, &tid) in token_ids.iter().enumerate() {
            if (tid as usize) >= self.cfg.vocab_size {
                return Err(format!("Token ID {tid} out of range"));
            }
            self.tok_emb
                .dequant_row_into(tid as usize, &mut h[t * d..(t + 1) * d]);
        }

        for (idx, blk) in self.entry_layers.iter().enumerate() {
            let bl = self.active_adapter.as_ref().map(|a| &a.entry_layers[idx]);
            self.run_block_in_place(blk, bl, &mut h, seq_len, &mut caches[idx], scratch);
        }

        let (mean_gate, entry_io) = if self.engram_enabled {
            if let Some(ref eng) = self.engram {
                eng.apply_in_place(&mut h, token_ids, prefix_ids)?
            } else {
                (0.0, EngramIoStats::default())
            }
        } else {
            (0.0, EngramIoStats::default())
        };
        let h_entry = h.clone();

        let k_max = self.active_loops;
        let mut remaining = vec![1.0f32; seq_len];
        let mut halt_buf = vec![0.0f32; d];
        let mut loops_used = 0usize;
        let mut mean_mid_gate = 0.0f32;
        let mut mid_io = EngramIoStats::default();

        for step in 0..k_max {
            loops_used = step + 1;
            let emb_idx = step.min(self.cfg.max_loops.saturating_sub(1));
            let step_emb = &self.loop_step_emb[emb_idx * d..(emb_idx + 1) * d];
            if step == 0 {
                for t in 0..seq_len {
                    let h_t = &mut h[t * d..(t + 1) * d];
                    for i in 0..d {
                        h_t[i] += step_emb[i];
                    }
                }
            } else {
                for t in 0..seq_len {
                    let h_t = &mut h[t * d..(t + 1) * d];
                    let he_t = &h_entry[t * d..(t + 1) * d];
                    for i in 0..d {
                        h_t[i] += step_emb[i] + self.input_inject_scale[i] * he_t[i];
                    }
                }
            }

            // Rewind shared caches to `past_len` (O(1) truncate!) so only the final loop's KV persists
            for (idx, blk) in self.shared_layers.iter().enumerate() {
                let c = &mut caches[n_en + idx];
                c.truncate_tokens(past_len, kv_dim);
                let bl = self.active_adapter.as_ref().map(|a| &a.shared_layers[idx]);
                self.run_block_in_place(blk, bl, &mut h, seq_len, c, scratch);
            }

            if self.engram_enabled {
                if let Some(ref eng_mid) = self.engram_mid {
                    if step == self.cfg.engram_mid_loop {
                        let (mg, mio) = eng_mid.apply_in_place(&mut h, token_ids, prefix_ids)?;
                        mean_mid_gate = mg;
                        mid_io = mio;
                    }
                }
            }

            if step < k_max - 1 {
                let mut halted_sum = 0.0f32;
                for t in 0..seq_len {
                    let h_t = &h[t * d..(t + 1) * d];
                    rms_norm_vec(h_t, &self.halt_norm, self.cfg.rms_norm_eps, &mut halt_buf);
                    let mut logit = self.halt_head_b;
                    for i in 0..d {
                        logit += halt_buf[i] * self.halt_head_w[i];
                    }
                    let hazard = 1.0f32 / (1.0f32 + (-logit).exp());
                    remaining[t] *= 1.0f32 - hazard;
                    halted_sum += 1.0f32 - remaining[t];
                }
                if early_exit {
                    let cum_halted = halted_sum / (seq_len as f32);
                    if cum_halted >= self.cfg.exit_threshold {
                        break;
                    }
                }
            }
        }

        for (idx, blk) in self.exit_layers.iter().enumerate() {
            let bl = self.active_adapter.as_ref().map(|a| &a.exit_layers[idx]);
            self.run_block_in_place(
                blk,
                bl,
                &mut h,
                seq_len,
                &mut caches[n_en + n_sh + idx],
                scratch,
            );
        }

        let mut last_normed = vec![0.0f32; d];
        rms_norm_vec(
            &h[(seq_len - 1) * d..seq_len * d],
            &self.final_norm,
            self.cfg.rms_norm_eps,
            &mut last_normed,
        );

        let combined_io = entry_io.combine(mid_io);
        Ok((
            last_normed,
            loops_used,
            mean_gate,
            mean_mid_gate,
            combined_io,
            mid_io,
        ))
    }

    /// 1-Pass ultra-low-RAM Shield classification mode.
    /// Computes only the 3 or 5 verdict token logits without allocating a KV cache.
    /// verdict logits directly from weight-tied Q4_0 `tok_emb` — skipping 32,763 unneeded vocab dot products!
    pub fn score_tokens_fast(
        &self,
        prompt_ids: &[u32],
        early_exit: bool,
    ) -> Result<FastScoreResult, String> {
        let (last_normed, loops_used, mean_gate, mean_mid_gate, engram_io, engram_mid_io) =
            self.forward_hidden_classify(prompt_ids, early_exit)?;

        let modern_vids = self
            .active_adapter
            .as_ref()
            .and_then(|a| a.verdict_ids)
            .or_else(|| {
                if self.uses_v4_shield_base() {
                    Some(V4_VERDICT_IDS)
                } else {
                    None
                }
            });

        let (verdict, prob_safe, prob_transaction, prob_promo, prob_suspicious, prob_phishing) =
            if let Some(vids) = modern_vids {
                // Orthogonal pretrained 5-class verdict token IDs
                let l_safe = self.tok_emb.dot_row(vids.safe, &last_normed);
                let l_txn = self.tok_emb.dot_row(vids.transaction, &last_normed);
                let l_promo = self.tok_emb.dot_row(vids.promo, &last_normed);
                let l_susp = self.tok_emb.dot_row(vids.suspicious, &last_normed);
                let l_phish = self.tok_emb.dot_row(vids.phishing, &last_normed);
                let m = l_safe.max(l_txn).max(l_promo).max(l_susp).max(l_phish);
                let e_safe = (l_safe - m).exp();
                let e_txn = (l_txn - m).exp();
                let e_promo = (l_promo - m).exp();
                let e_susp = (l_susp - m).exp();
                let e_phish = (l_phish - m).exp();
                let inv = 1.0f32 / (e_safe + e_txn + e_promo + e_susp + e_phish);
                let p_safe = e_safe * inv;
                let p_txn = e_txn * inv;
                let p_promo = e_promo * inv;
                let p_susp = e_susp * inv;
                let p_phish = e_phish * inv;

                let cands = [
                    ("SAFE_PERSONAL", p_safe),
                    ("TRANSACTION", p_txn),
                    ("PROMO_SPAM", p_promo),
                    ("PII_SUSPICIOUS", p_susp),
                    ("PHISHING_SCAM", p_phish),
                ];
                let mut best = cands[0];
                for &c in &cands[1..] {
                    if c.1 > best.1 {
                        best = c;
                    }
                }
                (best.0, p_safe, p_txn, p_promo, p_susp, p_phish)
            } else {
                let l_safe = self.tok_emb.dot_row(VERDICT_SAFE_ID, &last_normed);
                let l_susp = self.tok_emb.dot_row(VERDICT_SUSP_ID, &last_normed);
                let l_phish = self.tok_emb.dot_row(VERDICT_PHISH_ID, &last_normed);

                if self.five_class {
                    let l_txn = self.tok_emb.dot_row(VERDICT_TXN_ID, &last_normed);
                    let l_promo = self.tok_emb.dot_row(VERDICT_PROMO_ID, &last_normed);
                    let m = l_safe.max(l_txn).max(l_promo).max(l_susp).max(l_phish);
                    let e_safe = (l_safe - m).exp();
                    let e_txn = (l_txn - m).exp();
                    let e_promo = (l_promo - m).exp();
                    let e_susp = (l_susp - m).exp();
                    let e_phish = (l_phish - m).exp();
                    let inv = 1.0f32 / (e_safe + e_txn + e_promo + e_susp + e_phish);
                    let p_safe = e_safe * inv;
                    let p_txn = e_txn * inv;
                    let p_promo = e_promo * inv;
                    let p_susp = e_susp * inv;
                    let p_phish = e_phish * inv;

                    let cands = [
                        ("<RISK_SAFE>", p_safe),
                        ("<SYSTEM>", p_txn),
                        ("<URL>", p_promo),
                        ("<RISK_SUSPICIOUS>", p_susp),
                        ("<RISK_PHISHING>", p_phish),
                    ];
                    let mut best = cands[0];
                    for &c in &cands[1..] {
                        if c.1 > best.1 {
                            best = c;
                        }
                    }
                    (best.0, p_safe, p_txn, p_promo, p_susp, p_phish)
                } else {
                    let m = l_safe.max(l_susp).max(l_phish);
                    let e_safe = (l_safe - m).exp();
                    let e_susp = (l_susp - m).exp();
                    let e_phish = (l_phish - m).exp();
                    let inv = 1.0f32 / (e_safe + e_susp + e_phish);
                    let p_safe = e_safe * inv;
                    let p_susp = e_susp * inv;
                    let p_phish = e_phish * inv;
                    let v = if p_phish >= p_safe && p_phish >= p_susp {
                        "<RISK_PHISHING>"
                    } else if p_susp >= p_safe && p_susp >= p_phish {
                        "<RISK_SUSPICIOUS>"
                    } else {
                        "<RISK_SAFE>"
                    };
                    (v, p_safe, 0.0, 0.0, p_susp, p_phish)
                }
            };

        let risk_prob = prob_suspicious + prob_phishing;

        Ok(FastScoreResult {
            verdict,
            risk_prob,
            prob_safe,
            prob_transaction,
            prob_promo,
            prob_suspicious,
            prob_phishing,
            loops_used,
            mean_engram_gate: mean_gate,
            mean_engram_mid_gate: mean_mid_gate,
            engram_io,
            engram_mid_io,
        })
    }

    /// Generic 1-Pass K-Class Verbalizer Classifier (`0 MB` KV cache).
    /// Computes exact dot-product logits + softmax ONLY over `class_token_ids` (e.g., 5-class
    /// Shield, 4-class Smart Router, or 18-class Android 14 Settings).
    pub fn score_class_ids(
        &self,
        prompt_ids: &[u32],
        class_token_ids: &[usize],
        early_exit: bool,
    ) -> Result<ClassScoreResult, String> {
        if class_token_ids.is_empty() {
            return Err("class_token_ids cannot be empty".into());
        }
        let (last_normed, loops_used, mean_gate, mean_mid_gate, engram_io, _mid_io) =
            self.forward_hidden_classify(prompt_ids, early_exit)?;

        let mut logits = Vec::with_capacity(class_token_ids.len());
        let mut max_l = f32::NEG_INFINITY;
        for &tid in class_token_ids {
            if tid >= self.cfg.vocab_size {
                return Err(format!(
                    "Class token ID {tid} out of range (vocab={})",
                    self.cfg.vocab_size
                ));
            }
            let l = self.tok_emb.dot_row(tid, &last_normed);
            if l > max_l {
                max_l = l;
            }
            logits.push(l);
        }
        let mut probs = Vec::with_capacity(logits.len());
        let mut sum_e = 0.0f32;
        for &l in &logits {
            let e = (l - max_l).exp();
            probs.push(e);
            sum_e += e;
        }
        let inv = 1.0f32 / sum_e.max(1e-12);
        let mut best_idx = 0usize;
        let mut best_p = -1.0f32;
        for (i, p) in probs.iter_mut().enumerate() {
            *p *= inv;
            if *p > best_p {
                best_p = *p;
                best_idx = i;
            }
        }
        Ok(ClassScoreResult {
            best_idx,
            best_token_id: class_token_ids[best_idx],
            probs,
            loops_used,
            mean_engram_gate: mean_gate,
            mean_engram_mid_gate: mean_mid_gate,
            engram_io,
        })
    }

    /// Compute full vocabulary logits `[vocab_size]` for the last token (parallelized across cores!).
    pub fn project_vocab_logits(&self, last_normed: &[f32]) -> Vec<f32> {
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.tok_emb.matvec(last_normed, &mut logits);
        logits
    }

    /// General greedy autoregressive generation for ANY MODL `.glora` specialist.
    pub fn generate_ids(
        &self,
        prompt_ids: &[u32],
        eos_id: u32,
        max_new_tokens: usize,
        early_exit: bool,
    ) -> Result<Vec<u32>, String> {
        Ok(self
            .generate_ids_with_stats(prompt_ids, eos_id, max_new_tokens, early_exit)?
            .token_ids)
    }

    /// General greedy autoregressive generation returning token IDs + Dual-Engram & loop telemetry.
    pub fn generate_ids_with_stats(
        &self,
        prompt_ids: &[u32],
        eos_id: u32,
        max_new_tokens: usize,
        early_exit: bool,
    ) -> Result<GenerateResult, String> {
        self.generate_ids_with_options(
            prompt_ids,
            eos_id,
            max_new_tokens,
            early_exit,
            GenerateOptions::default(),
        )
    }

    /// Autoregressive generation with O(T) in-place KV cache, reusable scratch buffers,
    /// and optional repetition penalty + min-p logit filtering.
    pub fn generate_ids_with_options(
        &self,
        prompt_ids: &[u32],
        eos_id: u32,
        max_new_tokens: usize,
        early_exit: bool,
        opts: GenerateOptions,
    ) -> Result<GenerateResult, String> {
        if prompt_ids.is_empty() {
            return Err("Empty prompt_ids".into());
        }
        let max_total = (prompt_ids.len() + max_new_tokens).min(self.cfg.max_seq_len);
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim();
        let mut seq = Vec::with_capacity(max_total);
        seq.extend_from_slice(prompt_ids);
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut total_io = EngramIoStats::default();
        let mut gate_sum = 0.0f32;
        let mut mid_gate_sum = 0.0f32;
        let mut loops_sum = 0usize;
        let mut forward_calls = 0usize;
        let mut scratch = BlockScratch::default();
        let mut logits_buf = vec![0.0f32; self.cfg.vocab_size];

        if !early_exit {
            let mut entry_c: Vec<LayerKvCache> = (0..self.cfg.n_entry_layers)
                .map(|_| LayerKvCache::with_capacity(max_total, kv_dim))
                .collect();
            let mut shared_c: Vec<Vec<LayerKvCache>> = (0..self.active_loops)
                .map(|_| {
                    (0..self.cfg.n_shared_layers())
                        .map(|_| LayerKvCache::with_capacity(max_total, kv_dim))
                        .collect()
                })
                .collect();
            let mut exit_c: Vec<LayerKvCache> = (0..self.cfg.n_exit_layers)
                .map(|_| LayerKvCache::with_capacity(max_total, kv_dim))
                .collect();

            let (mut last_normed, mg, mmg, io) = self.forward_hidden_exact_kv_in_place(
                &seq,
                &[],
                &mut entry_c,
                &mut shared_c,
                &mut exit_c,
                &mut scratch,
            )?;
            total_io.add_step(io);
            gate_sum += mg;
            mid_gate_sum += mmg;
            loops_sum += self.active_loops;
            forward_calls += 1;

            for _ in 0..max_new_tokens {
                if seq.len() >= self.cfg.max_seq_len {
                    break;
                }
                self.tok_emb.matvec(&last_normed, &mut logits_buf);
                let next_tok = select_next_token(&mut logits_buf, &seq, opts);
                if next_tok == eos_id {
                    break;
                }
                generated.push(next_tok);
                if generated.len() >= max_new_tokens || seq.len() + 1 >= self.cfg.max_seq_len {
                    break;
                }
                let prefix_start = seq.len().saturating_sub(4);
                let prefix = &seq[prefix_start..];
                let (next_normed, mg_s, mmg_s, io_s) = self.forward_hidden_exact_kv_in_place(
                    &[next_tok],
                    prefix,
                    &mut entry_c,
                    &mut shared_c,
                    &mut exit_c,
                    &mut scratch,
                )?;
                total_io.add_step(io_s);
                gate_sum += mg_s;
                mid_gate_sum += mmg_s;
                loops_sum += self.active_loops;
                forward_calls += 1;
                seq.push(next_tok);
                last_normed = next_normed;
            }
        } else {
            let mut caches: Vec<LayerKvCache> = (0..self.cfg.n_layers)
                .map(|_| LayerKvCache::with_capacity(max_total, kv_dim))
                .collect();
            let (mut last_normed, loops0, mg, mmg, io, _mid_io) =
                self.forward_hidden_melt_in_place(&seq, &[], &mut caches, &mut scratch, true)?;
            total_io.add_step(io);
            gate_sum += mg;
            mid_gate_sum += mmg;
            loops_sum += loops0;
            forward_calls += 1;

            for _ in 0..max_new_tokens {
                if seq.len() >= self.cfg.max_seq_len {
                    break;
                }
                self.tok_emb.matvec(&last_normed, &mut logits_buf);
                let next_tok = select_next_token(&mut logits_buf, &seq, opts);
                if next_tok == eos_id {
                    break;
                }
                generated.push(next_tok);
                if generated.len() >= max_new_tokens || seq.len() + 1 >= self.cfg.max_seq_len {
                    break;
                }
                let prefix_start = seq.len().saturating_sub(4);
                let prefix = &seq[prefix_start..];
                let (next_normed, loops_s, mg_s, mmg_s, io_s, _mid_io_s) = self
                    .forward_hidden_melt_in_place(
                        &[next_tok],
                        prefix,
                        &mut caches,
                        &mut scratch,
                        true,
                    )?;
                total_io.add_step(io_s);
                gate_sum += mg_s;
                mid_gate_sum += mmg_s;
                loops_sum += loops_s;
                forward_calls += 1;
                seq.push(next_tok);
                last_normed = next_normed;
            }
        }

        let denom = forward_calls.max(1) as f32;
        Ok(GenerateResult {
            token_ids: generated,
            avg_loops: (loops_sum as f32) / denom,
            mean_engram_gate: gate_sum / denom,
            mean_engram_mid_gate: mid_gate_sum / denom,
            engram_io: total_io,
        })
    }

    /// Greedy autoregressive explanation generation (Main App mode, exact per-loop KV-cache).
    pub fn generate_explanation_ids(
        &self,
        prompt_ids: &[u32],
        verdict_id: u32,
        eos_id: u32,
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, String> {
        let mut seq = Vec::with_capacity(prompt_ids.len() + 1);
        seq.extend_from_slice(prompt_ids);
        seq.push(verdict_id);
        self.generate_ids(&seq, eos_id, max_new_tokens, false)
    }

    /// Exact per-loop KV-cache forward pass (`[max_loops][n_shared]`) updated IN-PLACE!
    fn forward_hidden_exact_kv_in_place(
        &self,
        token_ids: &[u32],
        prefix_ids: &[u32],
        entry_caches: &mut [LayerKvCache],
        shared_caches: &mut [Vec<LayerKvCache>],
        exit_caches: &mut [LayerKvCache],
        scratch: &mut BlockScratch,
    ) -> Result<(Vec<f32>, f32, f32, EngramIoStats), String> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err("Empty token_ids".into());
        }
        let past_len = entry_caches.first().map_or(0, |c| c.seq_len);
        if past_len + seq_len > self.cfg.max_seq_len {
            return Err(format!(
                "Sequence length {} exceeds max_seq_len {}",
                past_len + seq_len,
                self.cfg.max_seq_len
            ));
        }

        let d = self.cfg.d_model;
        let k_max = self.active_loops;

        let mut h = vec![0.0f32; seq_len * d];
        for (t, &tid) in token_ids.iter().enumerate() {
            if (tid as usize) >= self.cfg.vocab_size {
                return Err(format!("Token ID {tid} out of range"));
            }
            self.tok_emb
                .dequant_row_into(tid as usize, &mut h[t * d..(t + 1) * d]);
        }

        for (idx, blk) in self.entry_layers.iter().enumerate() {
            let bl = self.active_adapter.as_ref().map(|a| &a.entry_layers[idx]);
            self.run_block_in_place(blk, bl, &mut h, seq_len, &mut entry_caches[idx], scratch);
        }

        let (mean_gate, entry_io) = if self.engram_enabled {
            if let Some(ref eng) = self.engram {
                eng.apply_in_place(&mut h, token_ids, prefix_ids)?
            } else {
                (0.0, EngramIoStats::default())
            }
        } else {
            (0.0, EngramIoStats::default())
        };
        let h_entry = h.clone();

        let mut mean_mid_gate = 0.0f32;
        let mut mid_io = EngramIoStats::default();
        for step in 0..k_max {
            let emb_idx = step.min(self.cfg.max_loops.saturating_sub(1));
            let step_emb = &self.loop_step_emb[emb_idx * d..(emb_idx + 1) * d];
            if step == 0 {
                for t in 0..seq_len {
                    let h_t = &mut h[t * d..(t + 1) * d];
                    for i in 0..d {
                        h_t[i] += step_emb[i];
                    }
                }
            } else {
                for t in 0..seq_len {
                    let h_t = &mut h[t * d..(t + 1) * d];
                    let he_t = &h_entry[t * d..(t + 1) * d];
                    for i in 0..d {
                        h_t[i] += step_emb[i] + self.input_inject_scale[i] * he_t[i];
                    }
                }
            }

            for (idx, blk) in self.shared_layers.iter().enumerate() {
                let bl = self.active_adapter.as_ref().map(|a| &a.shared_layers[idx]);
                self.run_block_in_place(
                    blk,
                    bl,
                    &mut h,
                    seq_len,
                    &mut shared_caches[step][idx],
                    scratch,
                );
            }

            if self.engram_enabled {
                if let Some(ref eng_mid) = self.engram_mid {
                    if step == self.cfg.engram_mid_loop {
                        let (mg, mio) = eng_mid.apply_in_place(&mut h, token_ids, prefix_ids)?;
                        mean_mid_gate = mg;
                        mid_io = mio;
                    }
                }
            }
        }

        for (idx, blk) in self.exit_layers.iter().enumerate() {
            let bl = self.active_adapter.as_ref().map(|a| &a.exit_layers[idx]);
            self.run_block_in_place(blk, bl, &mut h, seq_len, &mut exit_caches[idx], scratch);
        }

        let mut last_normed = vec![0.0f32; d];
        rms_norm_vec(
            &h[(seq_len - 1) * d..seq_len * d],
            &self.final_norm,
            self.cfg.rms_norm_eps,
            &mut last_normed,
        );

        let combined_io = entry_io.combine(mid_io);
        Ok((last_normed, mean_gate, mean_mid_gate, combined_io))
    }

    /// Exact llama-bench matched prefill (`pp_len`) or autoregressive decode (`tg_len`, ignoring EOS)
    /// benchmark using exact per-loop KV caching and full 32K vocab LM-head projection.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn bench_exact_pp_tg(
        &self,
        pp_len: usize,
        tg_len: usize,
    ) -> Result<(f64, EngramIoStats), String> {
        if (pp_len == 0 && tg_len == 0) || (pp_len > 0 && tg_len > 0) {
            return Err("bench_exact_pp_tg requires exactly one of pp_len or tg_len > 0".into());
        }
        let need_len = pp_len.max(tg_len);
        if need_len > self.cfg.max_seq_len {
            return Err(format!(
                "Requested bench length {need_len} exceeds max_seq_len {}",
                self.cfg.max_seq_len
            ));
        }
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim();
        let mut entry_c: Vec<LayerKvCache> = (0..self.cfg.n_entry_layers)
            .map(|_| LayerKvCache::with_capacity(need_len, kv_dim))
            .collect();
        let mut shared_c: Vec<Vec<LayerKvCache>> = (0..self.active_loops)
            .map(|_| {
                (0..self.cfg.n_shared_layers())
                    .map(|_| LayerKvCache::with_capacity(need_len, kv_dim))
                    .collect()
            })
            .collect();
        let mut exit_c: Vec<LayerKvCache> = (0..self.cfg.n_exit_layers)
            .map(|_| LayerKvCache::with_capacity(need_len, kv_dim))
            .collect();
        let mut scratch = BlockScratch::default();
        let mut logits_buf = vec![0.0f32; self.cfg.vocab_size];

        if pp_len > 0 {
            let span = self.cfg.vocab_size.saturating_sub(4).max(1);
            let base = if self.cfg.vocab_size > 4 { 3 } else { 0 };
            let toks: Vec<u32> = (0..pp_len)
                .map(|i| (((i * 131 + 17) % span) + base) as u32)
                .collect();
            let t0 = std::time::Instant::now();
            let (last_normed, _, _, io) = self.forward_hidden_exact_kv_in_place(
                &toks,
                &[],
                &mut entry_c,
                &mut shared_c,
                &mut exit_c,
                &mut scratch,
            )?;
            self.tok_emb.matvec(&last_normed, &mut logits_buf);
            let _ = argmax_id(&logits_buf);
            return Ok((t0.elapsed().as_secs_f64() * 1000.0, io));
        }

        // Exactly `tg_len` forward passes + `tg_len` full-vocab argmax steps (positions 0..tg_len)
        let mut seq = Vec::with_capacity(tg_len);
        let mut cur_tok: u32 = if self.cfg.vocab_size > 1 { 1 } else { 0 };
        let mut total_io = EngramIoStats::default();
        let t0 = std::time::Instant::now();
        for _ in 0..tg_len {
            let prefix_start = seq.len().saturating_sub(4);
            let prefix = &seq[prefix_start..];
            let (normed, _, _, io_s) = self.forward_hidden_exact_kv_in_place(
                &[cur_tok],
                prefix,
                &mut entry_c,
                &mut shared_c,
                &mut exit_c,
                &mut scratch,
            )?;
            total_io.add_step(io_s);
            seq.push(cur_tok);
            self.tok_emb.matvec(&normed, &mut logits_buf);
            cur_tok = argmax_id(&logits_buf);
        }
        Ok((t0.elapsed().as_secs_f64() * 1000.0, total_io))
    }

    /// Exact full-vocab top-1 token ID and softmax probability on `prompt_ids` (for parity with llama.cpp).
    pub fn top1_full_vocab(
        &self,
        prompt_ids: &[u32],
        early_exit: bool,
    ) -> Result<(u32, f32, usize, EngramIoStats), String> {
        let (last_normed, loops_used, _, _, io, _) =
            self.forward_hidden_classify(prompt_ids, early_exit)?;
        let logits = self.project_vocab_logits(&last_normed);
        let mut max_l = f32::NEG_INFINITY;
        let mut best_id = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > max_l {
                max_l = v;
                best_id = i;
            }
        }
        let mut sum_exp = 0.0f64;
        for &v in &logits {
            sum_exp += ((v - max_l) as f64).exp();
        }
        let prob = (1.0f64 / sum_exp) as f32;
        Ok((best_id as u32, prob, loops_used, io))
    }
}

#[inline]
fn select_next_token(logits: &mut [f32], history: &[u32], opts: GenerateOptions) -> u32 {
    if opts.repetition_penalty > 1.0 && !history.is_empty() {
        let start = history.len().saturating_sub(opts.repetition_window);
        let rp = opts.repetition_penalty;
        for &tid in &history[start..] {
            let idx = tid as usize;
            if idx < logits.len() {
                let v = logits[idx];
                logits[idx] = if v > 0.0 { v / rp } else { v * rp };
            }
        }
    }
    if opts.min_p > 0.0 {
        // Mask tokens below `min_p * max_prob` before argmax (preserves determinism)
        let mut max_l = f32::NEG_INFINITY;
        for &v in logits.iter() {
            if v > max_l {
                max_l = v;
            }
        }
        let log_thresh = max_l + opts.min_p.clamp(1e-6, 1.0).ln();
        for v in logits.iter_mut() {
            if *v < log_thresh {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    argmax_id(logits)
}

#[inline]
fn argmax_id(logits: &[f32]) -> u32 {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = idx;
        }
    }
    best_id as u32
}
