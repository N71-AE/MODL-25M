//! MODL - 25M: Zero-RAM Flash Engram Store (Offset-Sorted `pread` / `seek_read`)
//! + Context-Aware Sigmoid Gate.
//!
//! Reads ONLY the exact unique N-gram rows needed for the current SMS straight from
//! the `.engram` flash file in strictly ascending byte-offset order (typically 2-15 KB per
//! message!), maximizing UFS/NVMe page-cache locality while keeping 0.00 MB of Engram
//! tables resident in iOS/Android RAM!

use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use crate::quant::{f16_lut, LinearWeight};

const ENGRAM_MAGIC: &[u8; 4] = b"ENGR";
const ENGRAM_HEADER_BYTES: usize = 20;
const DTYPE_FP16: u8 = 1;
const DTYPE_INT8: u8 = 2;

/// Deterministic 64-bit odd primes matching the Python reference implementation.
const HASH_PRIMES: [i64; 12] = [
    1_000_003,
    15_485_863,
    32_452_843,
    49_979_687,
    67_867_967,
    86_028_121,
    104_395_301,
    122_949_823,
    141_650_939,
    160_481_183,
    179_424_673,
    198_491_317,
];

const SM64_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SM64_C1: u64 = 0xBF58_476D_1CE4_E5B9;
const SM64_C2: u64 = 0x94D0_49BB_1331_11EB;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngramHashMode {
    Legacy,
    SplitMix64,
}

#[inline(always)]
fn splitmix64_step(mut z: u64) -> u64 {
    z ^= z >> 30;
    z = z.wrapping_mul(SM64_C1);
    z ^= z >> 27;
    z = z.wrapping_mul(SM64_C2);
    z ^= z >> 31;
    z
}

#[derive(Debug, Clone, Copy, Default)]
pub struct EngramIoStats {
    pub disk_file_bytes: u64,
    pub rows_requested: usize,
    pub unique_rows_read: usize,
    pub bytes_read: usize,
}

impl EngramIoStats {
    /// Combine two independent flash Engram tables (e.g., entry + mid-loop Dual Flash Engram).
    pub fn combine(self, other: Self) -> Self {
        Self {
            disk_file_bytes: self.disk_file_bytes + other.disk_file_bytes,
            rows_requested: self.rows_requested + other.rows_requested,
            unique_rows_read: self.unique_rows_read + other.unique_rows_read,
            bytes_read: self.bytes_read + other.bytes_read,
        }
    }

    /// Accumulate per-step I/O stats across autoregressive decode steps.
    pub fn add_step(&mut self, step: Self) {
        if self.disk_file_bytes == 0 {
            self.disk_file_bytes = step.disk_file_bytes;
        }
        self.rows_requested += step.rows_requested;
        self.unique_rows_read += step.unique_rows_read;
        self.bytes_read += step.bytes_read;
    }
}

/// Cross-platform exact positioned read (`pread` on Unix/iOS/Android/macOS, `seek_read` on Windows).
#[cfg(not(target_arch = "wasm32"))]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;

    while !buf.is_empty() {
        #[cfg(unix)]
        let n = file.read_at(buf, offset)?;
        #[cfg(windows)]
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "Unexpected EOF during positioned .engram read",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

enum EngramBacking {
    #[cfg(not(target_arch = "wasm32"))]
    Disk(File),
    Memory(Vec<u8>),
}

impl EngramBacking {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> Result<(), String> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            EngramBacking::Disk(file) => read_exact_at(file, buf, offset)
                .map_err(|e| format!("Engram pread failed at offset {offset}: {e}")),
            EngramBacking::Memory(data) => {
                let start = offset as usize;
                let end = start + buf.len();
                if end > data.len() {
                    return Err(format!(
                        "Engram memory read out of bounds ({start}..{end} > {})",
                        data.len()
                    ));
                }
                buf.copy_from_slice(&data[start..end]);
                Ok(())
            }
        }
    }
}

/// Zero-RAM flash store for `.engram` tables (or in-memory buffer on `wasm32`).
pub struct EngramDiskStore {
    backing: EngramBacking,
    pub disk_file_bytes: u64,
    pub dtype_code: u8,
    pub n_orders_count: usize,
    pub n_heads: usize,
    pub table_size: usize,
    pub head_dim: usize,
    pub num_tables: usize,
    pub row_stride: usize,
}

impl EngramDiskStore {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("Failed to open .engram file: {e}"))?;
        let disk_file_bytes = file
            .metadata()
            .map_err(|e| format!("Failed to stat .engram file: {e}"))?
            .len();
        Self::from_backing(EngramBacking::Disk(file), disk_file_bytes)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        let len = bytes.len() as u64;
        Self::from_backing(EngramBacking::Memory(bytes), len)
    }

    fn from_backing(backing: EngramBacking, disk_file_bytes: u64) -> Result<Self, String> {
        let mut hdr = [0u8; ENGRAM_HEADER_BYTES];
        backing.read_exact_at(&mut hdr, 0)?;

        if &hdr[0..4] != ENGRAM_MAGIC || hdr[4] != 1 {
            return Err("Invalid .engram header magic or version".into());
        }
        let dtype_code = hdr[5];
        if dtype_code != DTYPE_FP16 && dtype_code != DTYPE_INT8 {
            return Err(format!("Unsupported .engram dtype_code: {dtype_code}"));
        }
        let n_orders_count = hdr[6] as usize;
        let n_heads = hdr[7] as usize;
        let table_size = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let head_dim = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
        let num_tables = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
        let row_stride = if dtype_code == DTYPE_FP16 {
            head_dim * 2
        } else {
            head_dim + 2
        };

        Ok(Self {
            backing,
            disk_file_bytes,
            dtype_code,
            n_orders_count,
            n_heads,
            table_size,
            head_dim,
            num_tables,
            row_stride,
        })
    }

    /// Fetch `[T, num_tables]` row indices directly from flash, deduplicating repeated N-grams
    /// and sorting disk offsets in strictly ascending order for optimal OS page-cache / UFS locality.
    /// Returns `(flat_embeddings [T * num_tables * head_dim], EngramIoStats)`.
    pub fn fetch(&self, indices: &[usize], seq_len: usize) -> Result<(Vec<f32>, EngramIoStats), String> {
        debug_assert_eq!(indices.len(), seq_len * self.num_tables);
        let total_req = seq_len * self.num_tables;
        let mut unique_map: HashMap<(usize, usize), usize> = HashMap::with_capacity(total_req);
        let mut read_order: Vec<(u64, usize)> = Vec::with_capacity(total_req);

        for t in 0..seq_len {
            let base = t * self.num_tables;
            for tbl in 0..self.num_tables {
                let row = indices[base + tbl];
                let key = (tbl, row);
                if let std::collections::hash_map::Entry::Vacant(e) = unique_map.entry(key) {
                    let uid = read_order.len();
                    e.insert(uid);
                    let global_row = (tbl as u64) * (self.table_size as u64) + (row as u64);
                    let offset =
                        (ENGRAM_HEADER_BYTES as u64) + global_row * (self.row_stride as u64);
                    read_order.push((offset, uid));
                }
            }
        }

        // Sort disk reads by ascending file offset (sequential page order, exact same output!)
        read_order.sort_unstable_by_key(|&(off, _)| off);

        let n_unique = read_order.len();
        let lut = f16_lut();
        let mut stack_buf = [0u8; 256];
        let mut heap_buf = if self.row_stride > 256 {
            vec![0u8; self.row_stride]
        } else {
            Vec::new()
        };
        let raw_buf: &mut [u8] = if self.row_stride <= 256 {
            &mut stack_buf[..self.row_stride]
        } else {
            &mut heap_buf[..self.row_stride]
        };

        let mut fetched = vec![0.0f32; n_unique * self.head_dim];
        let mut bytes_read = 0usize;

        for &(offset, uid) in &read_order {
            self.backing.read_exact_at(raw_buf, offset)?;
            bytes_read += self.row_stride;

            let dst = &mut fetched[uid * self.head_dim..(uid + 1) * self.head_dim];
            if self.dtype_code == DTYPE_FP16 {
                for i in 0..self.head_dim {
                    let bits = u16::from_le_bytes([raw_buf[2 * i], raw_buf[2 * i + 1]]);
                    dst[i] = lut[bits as usize];
                }
            } else {
                let scale_bits =
                    u16::from_le_bytes([raw_buf[self.head_dim], raw_buf[self.head_dim + 1]]);
                let scale = lut[scale_bits as usize];
                for i in 0..self.head_dim {
                    dst[i] = (raw_buf[i] as i8 as f32) * scale;
                }
            }
        }

        // Gather into [T, num_tables * head_dim]
        let d_mem = self.num_tables * self.head_dim;
        let mut out = vec![0.0f32; seq_len * d_mem];
        for t in 0..seq_len {
            let idx_base = t * self.num_tables;
            for tbl in 0..self.num_tables {
                let uid = unique_map[&(tbl, indices[idx_base + tbl])];
                let src = &fetched[uid * self.head_dim..(uid + 1) * self.head_dim];
                let dst_start = t * d_mem + tbl * self.head_dim;
                out[dst_start..dst_start + self.head_dim].copy_from_slice(src);
            }
        }

        let stats = EngramIoStats {
            disk_file_bytes: self.disk_file_bytes,
            rows_requested: total_req,
            unique_rows_read: n_unique,
            bytes_read,
        };
        Ok((out, stats))
    }
}

/// Exact deterministic multi-head N-gram hashing matching Python `compute_engram_indices` bit-for-bit!
/// Accepts `u32` canonical token IDs.
pub fn compute_engram_indices(
    token_ids: &[u32],
    prefix_ids: &[u32],
    n_orders: &[usize],
    n_heads: usize,
    table_size: usize,
    canonical_map: Option<&[u32]>,
) -> Vec<usize> {
    compute_engram_indices_with_mode(
        token_ids,
        prefix_ids,
        n_orders,
        n_heads,
        table_size,
        canonical_map,
        EngramHashMode::Legacy,
    )
}

/// Multi-head N-gram hashing supporting both Legacy and SplitMix64 avalanche hashing.
pub fn compute_engram_indices_with_mode(
    token_ids: &[u32],
    prefix_ids: &[u32],
    n_orders: &[usize],
    n_heads: usize,
    table_size: usize,
    canonical_map: Option<&[u32]>,
    hash_mode: EngramHashMode,
) -> Vec<usize> {
    let seq_len = token_ids.len();
    let max_n = n_orders.iter().copied().max().unwrap_or(2);
    let pad_len = max_n - 1;
    let num_tables = n_orders.len() * n_heads;

    let map_tok = |tid: u32| -> i64 {
        if hash_mode == EngramHashMode::SplitMix64 && tid == 0 {
            return 0;
        }
        match canonical_map {
            Some(cmap) => cmap.get(tid as usize).copied().unwrap_or(tid) as i64,
            None => tid as i64,
        }
    };

    // Build padded canonical token stream of length `pad_len + seq_len`
    let mut padded = vec![0i64; pad_len + seq_len];
    if !prefix_ids.is_empty() {
        let take = prefix_ids.len().min(pad_len);
        let src_start = prefix_ids.len() - take;
        let dst_start = pad_len - take;
        for i in 0..take {
            padded[dst_start + i] = map_tok(prefix_ids[src_start + i]);
        }
    }
    for (i, &tid) in token_ids.iter().enumerate() {
        padded[pad_len + i] = map_tok(tid);
    }

    let mut indices = vec![0usize; seq_len * num_tables];
    let mut slot_idx = 0usize;
    let table_size_i64 = table_size as i64;
    let table_size_u64 = table_size as u64;

    for &n in n_orders {
        for _h in 0..n_heads {
            let p_base = HASH_PRIMES[slot_idx % HASH_PRIMES.len()];
            let p_mix = HASH_PRIMES[(slot_idx + 5) % HASH_PRIMES.len()];

            match hash_mode {
                EngramHashMode::SplitMix64 => {
                    let init_val = (p_base as u64)
                        ^ ((slot_idx as u64 + 1).wrapping_mul(SM64_GAMMA));
                    for t in 0..seq_len {
                        let mut acc = init_val;
                        for pos_i in 0..n {
                            let offset = (n - 1) - pos_i;
                            let tok_val = padded[pad_len + t - offset] as u64;
                            let pos_salt = ((pos_i as u64 + 1).wrapping_mul(p_mix as u64)) ^ SM64_GAMMA;
                            acc = splitmix64_step(acc ^ tok_val.wrapping_add(pos_salt));
                        }
                        indices[t * num_tables + slot_idx] =
                            ((acc & 0x7FFF_FFFF_FFFF_FFFF) % table_size_u64) as usize;
                    }
                }
                EngramHashMode::Legacy => {
                    for t in 0..seq_len {
                        let mut acc: i64 = p_base;
                        for pos_i in 0..n {
                            let offset = (n - 1) - pos_i;
                            let tok_val = padded[pad_len + t - offset];
                            let mult = p_mix.wrapping_add((pos_i as i64).wrapping_mul(2_654_435_761));
                            let rhs = tok_val
                                .wrapping_add(0x9E37_79B9_i64)
                                .wrapping_add((pos_i as i64).wrapping_mul(131));
                            acc = (acc.wrapping_mul(mult) ^ rhs) & 0x7FFF_FFFF_FFFF_FFFF_i64;
                        }
                        indices[t * num_tables + slot_idx] = (acc % table_size_i64) as usize;
                    }
                }
            }
            slot_idx += 1;
        }
    }

    indices
}

/// Complete Engram module holding tiny RAM gate weights + flash `.engram` disk handle.
pub struct EngramModule {
    pub d_model: usize,
    pub n_orders: Vec<usize>,
    pub n_heads: usize,
    pub head_dim: usize,
    pub table_size: usize,
    pub num_tables: usize,
    pub d_mem: usize,
    pub rms_eps: f32,
    pub canonical_map: Option<Vec<u32>>,
    pub h_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub w_k: LinearWeight,
    pub w_v: LinearWeight,
    pub store: EngramDiskStore,
}

impl EngramModule {
    /// Apply Engram conditional memory in-place to `h` (`[T * d_model]`).
    /// Returns `(mean_gate_alpha, EngramIoStats)`.
    pub fn apply_in_place(
        &self,
        h: &mut [f32],
        token_ids: &[u32],
        prefix_ids: &[u32],
    ) -> Result<(f32, EngramIoStats), String> {
        let seq_len = token_ids.len();
        let indices = compute_engram_indices(
            token_ids,
            prefix_ids,
            &self.n_orders,
            self.n_heads,
            self.table_size,
            self.canonical_map.as_deref(),
        );
        let (e_all, io_stats) = self.store.fetch(&indices, seq_len)?;

        let mut k_raw_all = vec![0.0f32; seq_len * self.d_model];
        let mut v_all = vec![0.0f32; seq_len * self.d_model];
        self.w_k.matmat(&e_all, seq_len, &mut k_raw_all);
        self.w_v.matmat(&e_all, seq_len, &mut v_all);

        let mut q_buf = vec![0.0f32; self.d_model];
        let mut k_buf = vec![0.0f32; self.d_model];
        let inv_sqrt_d = 1.0f32 / (self.d_model as f32).sqrt();
        let mut alpha_sum = 0.0f32;

        for t in 0..seq_len {
            let h_t = &mut h[t * self.d_model..(t + 1) * self.d_model];
            let k_raw = &k_raw_all[t * self.d_model..(t + 1) * self.d_model];
            let v_t = &v_all[t * self.d_model..(t + 1) * self.d_model];

            rms_norm_vec(h_t, &self.h_norm, self.rms_eps, &mut q_buf);
            rms_norm_vec(k_raw, &self.k_norm, self.rms_eps, &mut k_buf);

            let mut dot = 0.0f32;
            for i in 0..self.d_model {
                dot += q_buf[i] * k_buf[i];
            }
            let alpha = 1.0f32 / (1.0f32 + (-(dot * inv_sqrt_d)).exp());
            alpha_sum += alpha;

            for i in 0..self.d_model {
                h_t[i] += alpha * v_t[i];
            }
        }

        let mean_alpha = alpha_sum / (seq_len.max(1) as f32);
        Ok((mean_alpha, io_stats))
    }
}

#[inline]
pub fn rms_norm_vec(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv_rms = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
}
