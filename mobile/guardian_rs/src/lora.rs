//! MODL Pillar M: Zero-Dependency Pure-Rust Dynamic Multi-LoRA (`.glora` v1) Hot-Swapper.
//!
//! Loads compact `GLRA` v1 FP16 adapter binaries (`~0.5-3.2 MB`) exported by
//! Python LoRA exporter, keeps weights tightly packed in FP16 (`Vec<u16>`,
//! cutting adapter RAM in HALF vs FP32!), and applies `y += (alpha/r) * B(Ax)` directly
//! on top of the frozen `Q4_0` INT4 `LoopedGuardianEngine` backbone in RAM (<1 ms hot-swap!).

use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use crate::json::{parse_json, JsonValue};
use crate::quant::{dot_f16_f32, f32_to_f16, pool};

const GLORA_MAGIC: &[u8; 4] = b"GLRA";
const GLORA_VERSION: u32 = 1;

/// Low-rank adaptation pair `(A: [rank, in_features], B: [out_features, rank])` stored in FP16.
#[derive(Debug, Clone)]
pub struct LoRAProj {
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub scaling: f32,
    pub lora_a: Vec<u16>, // [rank * in_features] IEEE-754 FP16 bits
    pub lora_b: Vec<u16>, // [out_features * rank] IEEE-754 FP16 bits
}

impl LoRAProj {
    /// Construct a compact FP16 `LoRAProj` from FP32 slices (used in unit tests).
    pub fn from_f32(
        rank: usize,
        in_features: usize,
        out_features: usize,
        scaling: f32,
        a: &[f32],
        b: &[f32],
    ) -> Self {
        Self {
            rank,
            in_features,
            out_features,
            scaling,
            lora_a: a.iter().map(|&v| f32_to_f16(v)).collect(),
            lora_b: b.iter().map(|&v| f32_to_f16(v)).collect(),
        }
    }

    /// Accumulate `out += scaling * (x @ A^T) @ B^T` for `x: [seq_len, in_features]`.
    /// Uses a zero-allocation stack `mid` buffer for all ranks `<= 64` + fast branchless f16 LUT.
    #[inline]
    pub fn add_matmat_into(&self, x: &[f32], seq_len: usize, out: &mut [f32]) {
        self.add_matmat_sliced_into(x, seq_len, self.in_features, self.out_features, out);
    }

    /// MatFormer-compatible sliced accumulation (supports `out_slice` and/or `in_slice`).
    /// Strictly bounds-validated: safely returns without panicking if an incompatible adapter
    /// slice exceeds the adapter's dimensions (prevents `SIGABRT` under `panic = "abort"`).
    #[inline]
    pub fn add_matmat_sliced_into(
        &self,
        x: &[f32],
        seq_len: usize,
        in_slice: usize,
        out_slice: usize,
        out: &mut [f32],
    ) {
        let r = self.rank;
        let k_full = self.in_features;
        let (Some(x_need), Some(out_need), Some(a_need), Some(b_need)) = (
            seq_len.checked_mul(in_slice),
            seq_len.checked_mul(out_slice),
            r.checked_mul(k_full),
            out_slice.checked_mul(r),
        ) else {
            return;
        };
        if r == 0
            || seq_len == 0
            || in_slice == 0
            || out_slice == 0
            || in_slice > k_full
            || out_slice > self.out_features
            || x.len() < x_need
            || out.len() < out_need
            || self.lora_a.len() < a_need
            || self.lora_b.len() < b_need
        {
            return;
        }

        let out_active = &mut out[..out_need];
        let scale = self.scaling;
        let run_chunk = |t_start: usize, out_chunk: &mut [f32]| {
            let chunk_t = out_chunk.len() / out_slice;
            let mut mid_stack = [0.0f32; 64];
            let mut mid_heap = if r > 64 { vec![0.0f32; r] } else { Vec::new() };
            let mid: &mut [f32] = if r <= 64 {
                &mut mid_stack[..r]
            } else {
                &mut mid_heap[..r]
            };

            for ti in 0..chunk_t {
                let t = t_start + ti;
                let x_t = &x[t * in_slice..(t + 1) * in_slice];
                for ri in 0..r {
                    let a_row = &self.lora_a[ri * k_full..ri * k_full + in_slice];
                    mid[ri] = dot_f16_f32(a_row, x_t) * scale;
                }
                let out_t = &mut out_chunk[ti * out_slice..(ti + 1) * out_slice];
                for o in 0..out_slice {
                    let b_row = &self.lora_b[o * r..(o + 1) * r];
                    out_t[o] += dot_f16_f32(b_row, mid);
                }
            }
        };

        let work = (r as u64)
            .saturating_mul((in_slice as u64).saturating_add(out_slice as u64))
            .saturating_mul(seq_len as u64);
        if seq_len >= 4 && work >= 262_144 && pool::num_threads() > 1 {
            pool::parallel_for_items_mut(out_active, out_slice, run_chunk);
        } else {
            run_chunk(0, out_active);
        }
    }
}

/// Optional LoRA projections for a single TransformerBlock.
#[derive(Debug, Clone, Default)]
pub struct BlockLoRA {
    pub w_q: Option<LoRAProj>,
    pub w_k: Option<LoRAProj>,
    pub w_v: Option<LoRAProj>,
    pub w_o: Option<LoRAProj>,
    pub w_gate: Option<LoRAProj>,
    pub w_up: Option<LoRAProj>,
    pub w_down: Option<LoRAProj>,
}

/// Optional 5-class orthogonal pretrained verdict token IDs from Phase 2 `.glora` metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerdictTokenIds {
    pub safe: usize,
    pub transaction: usize,
    pub promo: usize,
    pub suspicious: usize,
    pub phishing: usize,
}

/// Parse optional Phase 2 `.glora` header `metadata` (`task`, `delimiters`, `verdict_ids`).
pub fn parse_glora_metadata(
    header: &JsonValue,
) -> (Option<String>, Option<(String, String)>, Option<VerdictTokenIds>) {
    let meta = match header.get("metadata") {
        Ok(m) if m.as_object().is_ok() => m,
        _ => return (None, None, None),
    };
    let task = meta
        .get("task")
        .ok()
        .and_then(|v| v.as_str().ok())
        .map(|s| s.to_string());
    let delimiters = meta.get("delimiters").ok().and_then(|v| {
        let arr = v.as_array().ok()?;
        if arr.len() == 2 {
            let pre = arr[0].as_str().ok()?.to_string();
            let suf = arr[1].as_str().ok()?.to_string();
            Some((pre, suf))
        } else {
            None
        }
    });
    let verdict_ids = meta.get("verdict_ids").ok().and_then(|v| {
        let _ = v.as_object().ok()?;
        Some(VerdictTokenIds {
            safe: v.get("SAFE_PERSONAL").ok()?.as_usize().ok()?,
            transaction: v.get("TRANSACTION").ok()?.as_usize().ok()?,
            promo: v.get("PROMO_SPAM").ok()?.as_usize().ok()?,
            suspicious: v.get("PII_SUSPICIOUS").ok()?.as_usize().ok()?,
            phishing: v.get("PHISHING_SCAM").ok()?.as_usize().ok()?,
        })
    });
    (task, delimiters, verdict_ids)
}

/// Complete hot-swappable `.glora` v1 specialist adapter matching `LoopedGuardianEngine`.
#[derive(Debug, Clone)]
pub struct LoRAAdapter {
    pub adapter_name: String,
    pub base_preset: String,
    pub rank: usize,
    pub alpha: f32,
    pub num_projections: usize,
    pub ram_bytes: usize,
    pub task: Option<String>,
    pub delimiters: Option<(String, String)>,
    pub verdict_ids: Option<VerdictTokenIds>,
    pub entry_layers: Vec<BlockLoRA>,
    pub shared_layers: Vec<BlockLoRA>,
    pub exit_layers: Vec<BlockLoRA>,
}

struct RawGloraTensor {
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
}

impl LoRAAdapter {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load<P: AsRef<Path>>(
        path: P,
        n_entry: usize,
        n_shared: usize,
        n_exit: usize,
    ) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("Failed to open .glora file: {e}"))?;
        Self::load_from_reader(file, n_entry, n_shared, n_exit)
    }

    pub fn from_bytes(
        bytes: &[u8],
        n_entry: usize,
        n_shared: usize,
        n_exit: usize,
    ) -> Result<Self, String> {
        Self::load_from_reader(Cursor::new(bytes), n_entry, n_shared, n_exit)
    }

    fn load_from_reader<R: Read + Seek>(
        mut file: R,
        n_entry: usize,
        n_shared: usize,
        n_exit: usize,
    ) -> Result<Self, String> {
        let mut prefix = [0u8; 16];
        file.read_exact(&mut prefix)
            .map_err(|e| format!("Failed to read .glora prefix: {e}"))?;
        if &prefix[0..4] != GLORA_MAGIC {
            return Err("Invalid .glora magic (expected GLRA)".into());
        }
        let version = u32::from_le_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]);
        if version != GLORA_VERSION {
            return Err(format!("Unsupported .glora version: {version}"));
        }
        let header_len =
            u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize;
        let payload_offset =
            u32::from_le_bytes([prefix[12], prefix[13], prefix[14], prefix[15]]) as usize;

        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes)
            .map_err(|e| format!("Failed to read .glora header JSON: {e}"))?;
        let header_str = std::str::from_utf8(&header_bytes)
            .map_err(|_| "Invalid UTF-8 in .glora JSON header")?;
        let header = parse_json(header_str)?;

        let adapter_name = header.get("adapter_name")?.as_str()?.to_string();
        let base_preset = header.get("base_preset")?.as_str()?.to_string();
        let rank = header.get("rank")?.as_usize()?;
        let alpha = header.get("alpha")?.as_f64()? as f32;
        if rank == 0 {
            return Err("Invalid .glora rank 0".into());
        }
        let scaling = alpha / (rank as f32);
        let (task, delimiters, verdict_ids) = parse_glora_metadata(&header);

        let mut meta_map: HashMap<String, RawGloraTensor> = HashMap::new();
        for item in header.get("tensors")?.as_array()? {
            let name = item.get("name")?.as_str()?.to_string();
            let dtype = item.get("dtype")?.as_str()?;
            if dtype != "f16" {
                return Err(format!("Unsupported .glora tensor dtype {dtype} for {name}"));
            }
            let offset = item.get("offset")?.as_usize()?;
            let nbytes = item.get("nbytes")?.as_usize()?;
            let mut shape = Vec::new();
            for s in item.get("shape")?.as_array()? {
                shape.push(s.as_usize()?);
            }
            meta_map.insert(
                name,
                RawGloraTensor {
                    shape,
                    offset,
                    nbytes,
                },
            );
        }

        let mut read_f16_bits = |key: &str| -> Result<(Vec<usize>, Vec<u16>), String> {
            let m = meta_map
                .get(key)
                .ok_or_else(|| format!("Missing .glora tensor: {key}"))?;
            if m.nbytes % 2 != 0 {
                return Err(format!("Odd byte length {} for f16 tensor {key}", m.nbytes));
            }
            file.seek(SeekFrom::Start((payload_offset + m.offset) as u64))
                .map_err(|e| format!("Seek failed for {key}: {e}"))?;
            let mut raw = vec![0u8; m.nbytes];
            file.read_exact(&mut raw)
                .map_err(|e| format!("Read failed for {key}: {e}"))?;
            let mut out = Vec::with_capacity(m.nbytes / 2);
            for chunk in raw.chunks_exact(2) {
                out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            Ok((m.shape.clone(), out))
        };

        let mut num_projections = 0usize;
        let mut ram_bytes = 0usize;

        let mut load_proj = |prefix: &str| -> Result<Option<LoRAProj>, String> {
            let key_a = format!("{prefix}.lora_a");
            let key_b = format!("{prefix}.lora_b");
            if !meta_map.contains_key(&key_a) || !meta_map.contains_key(&key_b) {
                return Ok(None);
            }
            let (shape_a, lora_a) = read_f16_bits(&key_a)?;
            let (shape_b, lora_b) = read_f16_bits(&key_b)?;
            if shape_a.len() != 2 || shape_b.len() != 2 || shape_a[0] != rank || shape_b[1] != rank
            {
                return Err(format!(
                    "Shape mismatch for {prefix}: A={shape_a:?}, B={shape_b:?}, rank={rank}"
                ));
            }
            let in_features = shape_a[1];
            let out_features = shape_b[0];
            ram_bytes += (lora_a.len() + lora_b.len()) * std::mem::size_of::<u16>();
            num_projections += 1;
            Ok(Some(LoRAProj {
                rank,
                in_features,
                out_features,
                scaling,
                lora_a,
                lora_b,
            }))
        };

        let mut load_stack = |group: &str, count: usize| -> Result<Vec<BlockLoRA>, String> {
            let mut stack = Vec::with_capacity(count);
            for idx in 0..count {
                let p = format!("{group}.{idx}");
                stack.push(BlockLoRA {
                    w_q: load_proj(&format!("{p}.attn.w_q"))?,
                    w_k: load_proj(&format!("{p}.attn.w_k"))?,
                    w_v: load_proj(&format!("{p}.attn.w_v"))?,
                    w_o: load_proj(&format!("{p}.attn.w_o"))?,
                    w_gate: load_proj(&format!("{p}.ffn.w_gate"))?,
                    w_up: load_proj(&format!("{p}.ffn.w_up"))?,
                    w_down: load_proj(&format!("{p}.ffn.w_down"))?,
                });
            }
            Ok(stack)
        };

        let entry_layers = load_stack("entry_layers", n_entry)?;
        let shared_layers = load_stack("shared_layers", n_shared)?;
        let exit_layers = load_stack("exit_layers", n_exit)?;

        Ok(Self {
            adapter_name,
            base_preset,
            rank,
            alpha,
            num_projections,
            ram_bytes,
            task,
            delimiters,
            verdict_ids,
            entry_layers,
            shared_layers,
            exit_layers,
        })
    }
}
