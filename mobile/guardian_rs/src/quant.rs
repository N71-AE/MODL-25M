//! MODL - 25M: Compact In-RAM `Q8_0` / `Q4_0` Matrix Storage, Precomputed FP16 LUT,
//! Zero-Dependency Low-Latency Scoped Thread Pool, and Runtime-Dispatched AVX2+FMA / ARM64 NEON
//! Register-Tiled Dequant-Dot Kernels.
//!
//! Keeps every 2D weight matrix tightly packed at **0.5625 bytes/weight** (`18 bytes` per
//! 32 floats) in RAM and dequantizes on-the-fly inside SIMD vector registers / L1 cache!

use std::sync::OnceLock;

pub const Q4_0_BLOCK_SIZE: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18; // 2-byte IEEE-754 f16 scale + 16 packed nibble bytes
pub const Q8_0_BLOCK_SIZE: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34; // 2-byte IEEE-754 f16 scale + 32 signed i8 weights

/// Exact IEEE-754 half-precision (`f16`) to single-precision (`f32`) bit conversion.
#[inline]
pub fn f16_to_f32_exact(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16: value = (-1)^s * 2^-14 * (mant / 1024) = mant * 2^-24
        let val = (mant as f32) * (1.0 / 16_777_216.0);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        let f32_bits = sign | 0x7F80_0000 | (mant << 13);
        return f32::from_bits(f32_bits);
    }
    let f32_exp = (exp + 112) << 23; // 127 - 15 = 112
    let f32_mant = mant << 13;
    f32::from_bits(sign | f32_exp | f32_mant)
}

/// Precomputed 65,536-entry (`256 KiB`) branchless IEEE-754 `f16 -> f32` lookup table.
/// Hoist `let lut = f16_lut();` outside tight loops for single-instruction loads.
#[inline]
pub fn f16_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = Vec::with_capacity(65536);
        for bits in 0..=u16::MAX {
            v.push(f16_to_f32_exact(bits));
        }
        v.into_boxed_slice().try_into().expect("65536 entries")
    })
}

/// Fast branchless `f16 -> f32` lookup backed by the static 65,536-entry LUT.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    f16_lut()[bits as usize]
}

/// IEEE-754 single-precision (`f32`) to half-precision (`f16`) round-to-nearest-even conversion.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let rounded = (m + 0x0000_1000 + ((m >> 13) & 1)) >> 13;
        return sign | (rounded as u16);
    }

    let rounded = mant + 0x0000_1000 + ((mant >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_avx2_fma_f16c() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
    })
}

/// Zero-dependency persistent worker thread pool with a lock-free atomic spin fast path
/// (~0.5 us inter-layer dispatch, ZERO syscalls while active) and 0.00% CPU idle sleep
/// (disabled on `wasm32`).
#[cfg(not(target_arch = "wasm32"))]
pub mod pool {
    use std::any::Any;
    use std::cell::UnsafeCell;
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::thread;

    struct JobPayload {
        active_workers: usize,
        trampoline: fn(*const (), usize),
        data: *const (),
    }

    struct Shared {
        num_workers: AtomicUsize,
        epoch: AtomicU64,
        done_count: AtomicUsize,
        sleeping_workers: AtomicUsize,
        main_sleeping: AtomicBool,
        job: UnsafeCell<JobPayload>,
        panic_slot: Mutex<Option<Box<dyn Any + Send>>>,
        sleep_mu: Mutex<()>,
        cv_start: Condvar,
        done_mu: Mutex<()>,
        cv_done: Condvar,
    }

    // Safety: `job` is mutated exclusively by the holder of `ThreadPool::busy` strictly after all
    // spawned `num_workers` workers have completed the previous epoch (`done_count == num_workers`),
    // and read by workers strictly between observing the incremented `epoch` (Acquire) and completing
    // `done_count.fetch_add(1, SeqCst)`.
    unsafe impl Send for Shared {}
    unsafe impl Sync for Shared {}

    struct ThreadPool {
        total_threads: usize,
        busy: Mutex<()>,
        shared: Arc<Shared>,
    }

    fn noop(_: *const (), _: usize) {}

    fn detect_thread_count() -> usize {
        let hw = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        if let Ok(s) = std::env::var("MODL_THREADS") {
            if let Ok(n) = s.trim().parse::<usize>() {
                return n.clamp(1, 8);
            }
        }
        if let Ok(s) = std::env::var("OMP_NUM_THREADS") {
            if let Ok(n) = s.trim().parse::<usize>() {
                return n.clamp(1, hw.max(1));
            }
        }
        hw.clamp(1, 4)
    }

    fn stash_panic(slot: &Mutex<Option<Box<dyn Any + Send>>>, err: Box<dyn Any + Send>) {
        let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(err);
        }
    }

    fn global_pool() -> &'static ThreadPool {
        static POOL: OnceLock<ThreadPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let requested_threads = detect_thread_count();
            let requested_workers = requested_threads.saturating_sub(1);
            let shared = Arc::new(Shared {
                num_workers: AtomicUsize::new(0),
                epoch: AtomicU64::new(0),
                done_count: AtomicUsize::new(0),
                sleeping_workers: AtomicUsize::new(0),
                main_sleeping: AtomicBool::new(false),
                job: UnsafeCell::new(JobPayload {
                    active_workers: 0,
                    trampoline: noop,
                    data: std::ptr::null(),
                }),
                panic_slot: Mutex::new(None),
                sleep_mu: Mutex::new(()),
                cv_start: Condvar::new(),
                done_mu: Mutex::new(()),
                cv_done: Condvar::new(),
            });

            let mut spawned_workers = 0usize;
            for _ in 0..requested_workers {
                let worker_idx = spawned_workers;
                let sh = Arc::clone(&shared);
                let res = thread::Builder::new()
                    .name(format!("modl-w{worker_idx}"))
                    .spawn(move || {
                        let mut my_epoch = 0u64;
                        loop {
                            // Lock-free spin window (~1-2 ms) eliminates all futex syscalls
                            // across consecutive transformer layers and decode steps.
                            let mut cur = sh.epoch.load(Ordering::Acquire);
                            if cur == my_epoch {
                                for _ in 0..60_000 {
                                    std::hint::spin_loop();
                                    cur = sh.epoch.load(Ordering::Acquire);
                                    if cur != my_epoch {
                                        break;
                                    }
                                }
                            }
                            if cur == my_epoch {
                                let mut guard =
                                    sh.sleep_mu.lock().unwrap_or_else(|e| e.into_inner());
                                sh.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                                while sh.epoch.load(Ordering::SeqCst) == my_epoch {
                                    guard = sh
                                        .cv_start
                                        .wait(guard)
                                        .unwrap_or_else(|e| e.into_inner());
                                }
                                sh.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                                cur = sh.epoch.load(Ordering::Acquire);
                            }
                            my_epoch = cur;

                            let (active_workers, trampoline, data) = unsafe {
                                let j = &*sh.job.get();
                                (j.active_workers, j.trampoline, j.data)
                            };

                            if worker_idx < active_workers {
                                if let Err(err) = catch_unwind(AssertUnwindSafe(|| {
                                    trampoline(data, worker_idx + 1);
                                })) {
                                    stash_panic(&sh.panic_slot, err);
                                }
                            }

                            let n_workers = sh.num_workers.load(Ordering::Acquire);
                            let prev = sh.done_count.fetch_add(1, Ordering::SeqCst);
                            if prev + 1 == n_workers && sh.main_sleeping.load(Ordering::SeqCst) {
                                let _g = sh.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                                sh.cv_done.notify_one();
                            }
                        }
                    });
                if res.is_ok() {
                    spawned_workers += 1;
                }
            }
            shared.num_workers.store(spawned_workers, Ordering::SeqCst);

            ThreadPool {
                total_threads: spawned_workers + 1,
                busy: Mutex::new(()),
                shared,
            }
        })
    }

    #[inline]
    pub fn num_threads() -> usize {
        global_pool().total_threads
    }

    struct SlicePtr(*mut f32);
    unsafe impl Sync for SlicePtr {}
    impl SlicePtr {
        #[inline(always)]
        fn as_ptr(&self) -> *mut f32 {
            self.0
        }
    }

    /// Partition `out` (`n_items * stride` floats) into up to `num_threads()` disjoint mutable
    /// item ranges and run `f(item_start, out_chunk)` in parallel across the persistent pool.
    pub fn parallel_for_items_mut<F>(out: &mut [f32], stride: usize, f: F)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        if stride == 0 || out.is_empty() {
            return;
        }
        let n_items = out.len() / stride;
        let pool = global_pool();
        let n_chunks = pool.total_threads.min(n_items);
        if n_chunks <= 1 {
            f(0, out);
            return;
        }

        let Ok(_busy_guard) = pool.busy.try_lock() else {
            f(0, out);
            return;
        };

        let chunk_items = (n_items + n_chunks - 1) / n_chunks;
        let actual_chunks = (n_items + chunk_items - 1) / chunk_items;
        if actual_chunks <= 1 {
            f(0, out);
            return;
        }
        let active_workers = actual_chunks - 1;
        let num_workers = pool.shared.num_workers.load(Ordering::Acquire);
        if num_workers == 0 {
            f(0, out);
            return;
        }
        let out_ptr = SlicePtr(out.as_mut_ptr());

        let run_chunk = |chunk_idx: usize| {
            let item_start = chunk_idx * chunk_items;
            if item_start >= n_items {
                return;
            }
            let item_end = (item_start + chunk_items).min(n_items);
            let elem_start = item_start * stride;
            let elem_len = (item_end - item_start) * stride;
            let sub = unsafe {
                std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(elem_start), elem_len)
            };
            f(item_start, sub);
        };

        fn trampoline<G: Fn(usize) + Sync>(ptr: *const (), chunk_idx: usize) {
            let func = unsafe { &*(ptr as *const G) };
            func(chunk_idx);
        }
        fn bind<G: Fn(usize) + Sync>(g: &G) -> (fn(*const (), usize), *const ()) {
            (trampoline::<G>, (g as *const G) as *const ())
        }

        {
            let mut slot = pool
                .shared
                .panic_slot
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *slot = None;
        }
        let (tr, dp) = bind(&run_chunk);
        pool.shared.done_count.store(0, Ordering::Relaxed);
        unsafe {
            *pool.shared.job.get() = JobPayload {
                active_workers,
                trampoline: tr,
                data: dp,
            };
        }
        pool.shared.epoch.fetch_add(1, Ordering::SeqCst);
        if pool.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _g = pool
                .shared
                .sleep_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            pool.shared.cv_start.notify_all();
        }

        if let Err(err) = catch_unwind(AssertUnwindSafe(|| {
            run_chunk(0);
        })) {
            stash_panic(&pool.shared.panic_slot, err);
        }

        // Lock-free spin wait before parking on condvar; never unwind until all workers finish
        if pool.shared.done_count.load(Ordering::Acquire) < num_workers {
            let mut joined = false;
            for _ in 0..60_000 {
                std::hint::spin_loop();
                if pool.shared.done_count.load(Ordering::Acquire) >= num_workers {
                    joined = true;
                    break;
                }
            }
            if !joined {
                let mut g = pool
                    .shared
                    .done_mu
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                pool.shared.main_sleeping.store(true, Ordering::SeqCst);
                while pool.shared.done_count.load(Ordering::SeqCst) < num_workers {
                    g = pool
                        .shared
                        .cv_done
                        .wait(g)
                        .unwrap_or_else(|e| e.into_inner());
                }
                pool.shared.main_sleeping.store(false, Ordering::Release);
            }
        }

        let panic_err = pool
            .shared
            .panic_slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(err) = panic_err {
            resume_unwind(err);
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub mod pool {
    #[inline]
    pub fn num_threads() -> usize {
        1
    }

    #[inline]
    pub fn parallel_for_items_mut<F>(out: &mut [f32], stride: usize, f: F)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        if stride == 0 || out.is_empty() {
            return;
        }
        f(0, out);
    }
}

// ============================================================================
// Runtime-Dispatched x86_64 AVX2+FMA Q4_0 Kernels (10x faster than SSE2!)
// ============================================================================
#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi128 = _mm256_extractf128_ps(v, 1);
        let lo128 = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo128, hi128);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dequant_row_avx2(
        bytes: &[u8],
        cols: usize,
        out: &mut [f32],
        lut: &[f32; 65536],
    ) {
        let n_blocks = cols / 32;
        let mask_lo = _mm_set1_epi8(0x0F);
        let bias = _mm_set1_epi8(8);
        let mut src = bytes.as_ptr();
        let mut dst = out.as_mut_ptr();

        for _ in 0..n_blocks {
            let s_bits = u16::from_le_bytes([*src, *src.add(1)]);
            let vscale = _mm256_set1_ps(*lut.get_unchecked(s_bits as usize));

            let raw = _mm_loadu_si128(src.add(2) as *const __m128i);
            let lo = _mm_sub_epi8(_mm_and_si128(raw, mask_lo), bias);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), bias);
            let q01 = _mm_unpacklo_epi8(lo, hi);
            let q23 = _mm_unpackhi_epi8(lo, hi);

            let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q01)), vscale);
            let f1 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q01, 8))),
                vscale,
            );
            let f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q23)), vscale);
            let f3 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q23, 8))),
                vscale,
            );

            _mm256_storeu_ps(dst, f0);
            _mm256_storeu_ps(dst.add(8), f1);
            _mm256_storeu_ps(dst.add(16), f2);
            _mm256_storeu_ps(dst.add(24), f3);

            src = src.add(18);
            dst = dst.add(32);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_row_avx2(bytes: &[u8], cols: usize, x: &[f32], lut: &[f32; 65536]) -> f32 {
        let n_blocks = cols / 32;
        let mask_lo = _mm_set1_epi8(0x0F);
        let bias = _mm_set1_epi8(8);
        let mut src = bytes.as_ptr();
        let mut xp = x.as_ptr();
        let mut total = _mm256_setzero_ps();

        for _ in 0..n_blocks {
            let s_bits = u16::from_le_bytes([*src, *src.add(1)]);
            let vscale = _mm256_set1_ps(*lut.get_unchecked(s_bits as usize));

            let raw = _mm_loadu_si128(src.add(2) as *const __m128i);
            let lo = _mm_sub_epi8(_mm_and_si128(raw, mask_lo), bias);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), bias);
            let q01 = _mm_unpacklo_epi8(lo, hi);
            let q23 = _mm_unpackhi_epi8(lo, hi);

            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q01));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q01, 8)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q23));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q23, 8)));

            let mut acc = _mm256_mul_ps(f0, _mm256_loadu_ps(xp));
            acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp.add(8)), acc);
            acc = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp.add(16)), acc);
            acc = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp.add(24)), acc);
            total = _mm256_fmadd_ps(acc, vscale, total);

            src = src.add(18);
            xp = xp.add(32);
        }

        hsum256_ps(total)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matmat_chunk_avx2(
        data: &[u8],
        row_bytes: usize,
        rows: usize,
        cols: usize,
        x_chunk: &[f32],
        chunk_t: usize,
        out_chunk: &mut [f32],
        lut: &[f32; 65536],
    ) {
        let mut w_stack = [0.0f32; 2048];
        let mut w_heap = if cols > 2048 {
            vec![0.0f32; cols]
        } else {
            Vec::new()
        };
        let w_row: &mut [f32] = if cols <= 2048 {
            &mut w_stack[..cols]
        } else {
            &mut w_heap[..cols]
        };

        for r in 0..rows {
            let row_slice = &data[r * row_bytes..(r + 1) * row_bytes];
            dequant_row_avx2(row_slice, cols, w_row, lut);
            let wp = w_row.as_ptr();

            let mut t = 0usize;
            while t + 4 <= chunk_t {
                let x0 = x_chunk.as_ptr().add(t * cols);
                let x1 = x_chunk.as_ptr().add((t + 1) * cols);
                let x2 = x_chunk.as_ptr().add((t + 2) * cols);
                let x3 = x_chunk.as_ptr().add((t + 3) * cols);

                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();

                let mut k = 0usize;
                while k < cols {
                    let w = _mm256_loadu_ps(wp.add(k));
                    a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0.add(k)), a0);
                    a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1.add(k)), a1);
                    a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2.add(k)), a2);
                    a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3.add(k)), a3);
                    k += 8;
                }

                *out_chunk.get_unchecked_mut(t * rows + r) = hsum256_ps(a0);
                *out_chunk.get_unchecked_mut((t + 1) * rows + r) = hsum256_ps(a1);
                *out_chunk.get_unchecked_mut((t + 2) * rows + r) = hsum256_ps(a2);
                *out_chunk.get_unchecked_mut((t + 3) * rows + r) = hsum256_ps(a3);
                t += 4;
            }

            while t < chunk_t {
                let xt = x_chunk.as_ptr().add(t * cols);
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut k = 0usize;
                while k + 16 <= cols {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(k)), _mm256_loadu_ps(xt.add(k)), a0);
                    a1 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(wp.add(k + 8)),
                        _mm256_loadu_ps(xt.add(k + 8)),
                        a1,
                    );
                    k += 16;
                }
                while k < cols {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(k)), _mm256_loadu_ps(xt.add(k)), a0);
                    k += 8;
                }
                *out_chunk.get_unchecked_mut(t * rows + r) = hsum256_ps(_mm256_add_ps(a0, a1));
                t += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dequant_row_q8_avx2(
        bytes: &[u8],
        cols: usize,
        out: &mut [f32],
        lut: &[f32; 65536],
    ) {
        let n_blocks = cols / 32;
        let mut src = bytes.as_ptr();
        let mut dst = out.as_mut_ptr();

        for _ in 0..n_blocks {
            let s_bits = u16::from_le_bytes([*src, *src.add(1)]);
            let vscale = _mm256_set1_ps(*lut.get_unchecked(s_bits as usize));

            let q01 = _mm_loadu_si128(src.add(2) as *const __m128i);
            let q23 = _mm_loadu_si128(src.add(18) as *const __m128i);

            let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q01)), vscale);
            let f1 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q01, 8))),
                vscale,
            );
            let f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q23)), vscale);
            let f3 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q23, 8))),
                vscale,
            );

            _mm256_storeu_ps(dst, f0);
            _mm256_storeu_ps(dst.add(8), f1);
            _mm256_storeu_ps(dst.add(16), f2);
            _mm256_storeu_ps(dst.add(24), f3);

            src = src.add(34);
            dst = dst.add(32);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_row_q8_avx2(bytes: &[u8], cols: usize, x: &[f32], lut: &[f32; 65536]) -> f32 {
        let n_blocks = cols / 32;
        let mut src = bytes.as_ptr();
        let mut xp = x.as_ptr();
        let mut total = _mm256_setzero_ps();

        for _ in 0..n_blocks {
            let s_bits = u16::from_le_bytes([*src, *src.add(1)]);
            let vscale = _mm256_set1_ps(*lut.get_unchecked(s_bits as usize));

            let q01 = _mm_loadu_si128(src.add(2) as *const __m128i);
            let q23 = _mm_loadu_si128(src.add(18) as *const __m128i);

            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q01));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q01, 8)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q23));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q23, 8)));

            let mut acc = _mm256_mul_ps(f0, _mm256_loadu_ps(xp));
            acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp.add(8)), acc);
            acc = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp.add(16)), acc);
            acc = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp.add(24)), acc);
            total = _mm256_fmadd_ps(acc, vscale, total);

            src = src.add(34);
            xp = xp.add(32);
        }

        hsum256_ps(total)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matmat_chunk_q8_avx2(
        data: &[u8],
        row_bytes: usize,
        rows: usize,
        cols: usize,
        x_chunk: &[f32],
        chunk_t: usize,
        out_chunk: &mut [f32],
        lut: &[f32; 65536],
    ) {
        let mut w_stack = [0.0f32; 2048];
        let mut w_heap = if cols > 2048 {
            vec![0.0f32; cols]
        } else {
            Vec::new()
        };
        let w_row: &mut [f32] = if cols <= 2048 {
            &mut w_stack[..cols]
        } else {
            &mut w_heap[..cols]
        };

        for r in 0..rows {
            let row_slice = &data[r * row_bytes..(r + 1) * row_bytes];
            dequant_row_q8_avx2(row_slice, cols, w_row, lut);
            let wp = w_row.as_ptr();

            let mut t = 0usize;
            while t + 4 <= chunk_t {
                let x0 = x_chunk.as_ptr().add(t * cols);
                let x1 = x_chunk.as_ptr().add((t + 1) * cols);
                let x2 = x_chunk.as_ptr().add((t + 2) * cols);
                let x3 = x_chunk.as_ptr().add((t + 3) * cols);

                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();

                let mut k = 0usize;
                while k < cols {
                    let w = _mm256_loadu_ps(wp.add(k));
                    a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0.add(k)), a0);
                    a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1.add(k)), a1);
                    a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2.add(k)), a2);
                    a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3.add(k)), a3);
                    k += 8;
                }

                *out_chunk.get_unchecked_mut(t * rows + r) = hsum256_ps(a0);
                *out_chunk.get_unchecked_mut((t + 1) * rows + r) = hsum256_ps(a1);
                *out_chunk.get_unchecked_mut((t + 2) * rows + r) = hsum256_ps(a2);
                *out_chunk.get_unchecked_mut((t + 3) * rows + r) = hsum256_ps(a3);
                t += 4;
            }

            while t < chunk_t {
                let xt = x_chunk.as_ptr().add(t * cols);
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut k = 0usize;
                while k + 16 <= cols {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(k)), _mm256_loadu_ps(xt.add(k)), a0);
                    a1 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(wp.add(k + 8)),
                        _mm256_loadu_ps(xt.add(k + 8)),
                        a1,
                    );
                    k += 16;
                }
                while k < cols {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(k)), _mm256_loadu_ps(xt.add(k)), a0);
                    k += 8;
                }
                *out_chunk.get_unchecked_mut(t * rows + r) = hsum256_ps(_mm256_add_ps(a0, a1));
                t += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
            s1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8)),
                _mm256_loadu_ps(bp.add(i + 8)),
                s1,
            );
            i += 16;
        }
        while i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
            i += 8;
        }
        let mut total = hsum256_ps(_mm256_add_ps(s0, s1));
        while i < n {
            total += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        total
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_f32_avx2(dst: &mut [f32], alpha: f32, src: &[f32]) {
        let n = dst.len().min(src.len());
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let va = _mm256_set1_ps(alpha);
        let mut i = 0usize;
        while i + 16 <= n {
            let d0 = _mm256_loadu_ps(dp.add(i));
            let s0 = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(va, s0, d0));
            let d1 = _mm256_loadu_ps(dp.add(i + 8));
            let s1 = _mm256_loadu_ps(sp.add(i + 8));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(va, s1, d1));
            i += 16;
        }
        while i + 8 <= n {
            let d0 = _mm256_loadu_ps(dp.add(i));
            let s0 = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(va, s0, d0));
            i += 8;
        }
        while i < n {
            *dp.add(i) += alpha * *sp.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16_f32_avx2(w: &[u16], x: &[f32]) -> f32 {
        let n = w.len().min(x.len());
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let h0 = _mm_loadu_si128(wp.add(i) as *const __m128i);
            let h1 = _mm_loadu_si128(wp.add(i + 8) as *const __m128i);
            let f0 = _mm256_cvtph_ps(h0);
            let f1 = _mm256_cvtph_ps(h1);
            s0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp.add(i)), s0);
            s1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp.add(i + 8)), s1);
            i += 16;
        }
        while i + 8 <= n {
            let h0 = _mm_loadu_si128(wp.add(i) as *const __m128i);
            let f0 = _mm256_cvtph_ps(h0);
            s0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp.add(i)), s0);
            i += 8;
        }
        let mut total = hsum256_ps(_mm256_add_ps(s0, s1));
        if i < n {
            let lut = super::f16_lut();
            while i < n {
                total += *lut.get_unchecked(*wp.add(i) as usize) * *xp.add(i);
                i += 1;
            }
        }
        total
    }
}

// ============================================================================
// ARM64 NEON Q4_0 Kernels (Mandatory on ALL modern Android & iOS phones!)
// ============================================================================
#[cfg(target_arch = "aarch64")]
mod simd_arm64 {
    use std::arch::aarch64::*;

    #[inline(always)]
    pub unsafe fn dequant_row_neon(
        bytes: &[u8],
        cols: usize,
        out: &mut [f32],
        lut: &[f32; 65536],
    ) {
        let n_blocks = cols / 32;
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        let mut src = bytes.as_ptr();
        let mut dst = out.as_mut_ptr();

        for _ in 0..n_blocks {
            let s_bits = u16::from_le_bytes([*src, *src.add(1)]);
            let vscale = vdupq_n_f32(*lut.get_unchecked(s_bits as usize));

            let raw = vld1q_u8(src.add(2));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), bias);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), bias);
            let q01 = vzip1q_s8(lo, hi);
            let q23 = vzip2q_s8(lo, hi);

            let q0_16 = vmovl_s8(vget_low_s8(q01));
            let q1_16 = vmovl_s8(vget_high_s8(q01));
            let q2_16 = vmovl_s8(vget_low_s8(q23));
            let q3_16 = vmovl_s8(vget_high_s8(q23));

            vst1q_f32(dst, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_16))), vscale));
            vst1q_f32(dst.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_16))), vscale));
            vst1q_f32(dst.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_16))), vscale));
            vst1q_f32(dst.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_16))), vscale));
            vst1q_f32(dst.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2_16))), vscale));
            vst1q_f32(dst.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q2_16))), vscale));
            vst1q_f32(dst.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3_16))), vscale));
            vst1q_f32(dst.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q3_16))), vscale));

            src = src.add(18);
            dst = dst.add(32);
        }
    }

    #[inline(always)]
    pub unsafe fn dot_row_neon(bytes: &[u8], cols: usize, x: &[f32], lut: &[f32; 65536]) -> f32 {
        let n_blocks = cols / 32;
        let mask_lo = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        let mut src = bytes.as_ptr();
        let mut xp = x.as_ptr();
        let mut total = vdupq_n_f32(0.0);

        for _ in 0..n_blocks {
            let s_bits = u16::from_le_bytes([*src, *src.add(1)]);
            let vscale = vdupq_n_f32(*lut.get_unchecked(s_bits as usize));

            let raw = vld1q_u8(src.add(2));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), bias);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), bias);
            let q01 = vzip1q_s8(lo, hi);
            let q23 = vzip2q_s8(lo, hi);

            let q0_16 = vmovl_s8(vget_low_s8(q01));
            let q1_16 = vmovl_s8(vget_high_s8(q01));
            let q2_16 = vmovl_s8(vget_low_s8(q23));
            let q3_16 = vmovl_s8(vget_high_s8(q23));

            let mut acc = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_16))), vld1q_f32(xp));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_16))), vld1q_f32(xp.add(4)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_16))), vld1q_f32(xp.add(8)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_16))), vld1q_f32(xp.add(12)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2_16))), vld1q_f32(xp.add(16)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q2_16))), vld1q_f32(xp.add(20)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3_16))), vld1q_f32(xp.add(24)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q3_16))), vld1q_f32(xp.add(28)));

            total = vfmaq_f32(total, acc, vscale);
            src = src.add(18);
            xp = xp.add(32);
        }

        vaddvq_f32(total)
    }

    pub unsafe fn matmat_chunk_neon(
        data: &[u8],
        row_bytes: usize,
        rows: usize,
        cols: usize,
        x_chunk: &[f32],
        chunk_t: usize,
        out_chunk: &mut [f32],
        lut: &[f32; 65536],
    ) {
        let mut w_stack = [0.0f32; 2048];
        let mut w_heap = if cols > 2048 {
            vec![0.0f32; cols]
        } else {
            Vec::new()
        };
        let w_row: &mut [f32] = if cols <= 2048 {
            &mut w_stack[..cols]
        } else {
            &mut w_heap[..cols]
        };

        for r in 0..rows {
            let row_slice = &data[r * row_bytes..(r + 1) * row_bytes];
            dequant_row_neon(row_slice, cols, w_row, lut);
            let wp = w_row.as_ptr();

            let mut t = 0usize;
            while t + 4 <= chunk_t {
                let x0 = x_chunk.as_ptr().add(t * cols);
                let x1 = x_chunk.as_ptr().add((t + 1) * cols);
                let x2 = x_chunk.as_ptr().add((t + 2) * cols);
                let x3 = x_chunk.as_ptr().add((t + 3) * cols);

                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);

                let mut k = 0usize;
                while k < cols {
                    let w = vld1q_f32(wp.add(k));
                    a0 = vfmaq_f32(a0, w, vld1q_f32(x0.add(k)));
                    a1 = vfmaq_f32(a1, w, vld1q_f32(x1.add(k)));
                    a2 = vfmaq_f32(a2, w, vld1q_f32(x2.add(k)));
                    a3 = vfmaq_f32(a3, w, vld1q_f32(x3.add(k)));
                    k += 4;
                }

                *out_chunk.get_unchecked_mut(t * rows + r) = vaddvq_f32(a0);
                *out_chunk.get_unchecked_mut((t + 1) * rows + r) = vaddvq_f32(a1);
                *out_chunk.get_unchecked_mut((t + 2) * rows + r) = vaddvq_f32(a2);
                *out_chunk.get_unchecked_mut((t + 3) * rows + r) = vaddvq_f32(a3);
                t += 4;
            }

            while t < chunk_t {
                let xt = x_chunk.as_ptr().add(t * cols);
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut k = 0usize;
                while k + 8 <= cols {
                    a0 = vfmaq_f32(a0, vld1q_f32(wp.add(k)), vld1q_f32(xt.add(k)));
                    a1 = vfmaq_f32(a1, vld1q_f32(wp.add(k + 4)), vld1q_f32(xt.add(k + 4)));
                    k += 8;
                }
                while k < cols {
                    a0 = vfmaq_f32(a0, vld1q_f32(wp.add(k)), vld1q_f32(xt.add(k)));
                    k += 4;
                }
                *out_chunk.get_unchecked_mut(t * rows + r) = vaddvq_f32(vaddq_f32(a0, a1));
                t += 1;
            }
        }
    }

    #[inline(always)]
    pub unsafe fn dequant_row_q8_neon(
        bytes: &[u8],
        cols: usize,
        out: &mut [f32],
        lut: &[f32; 65536],
    ) {
        let n_blocks = cols / 32;
        let mut src = bytes.as_ptr();
        let mut dst = out.as_mut_ptr();

        for _ in 0..n_blocks {
            let s_bits = u16::from_le_bytes([*src, *src.add(1)]);
            let vscale = vdupq_n_f32(*lut.get_unchecked(s_bits as usize));

            let q01 = vld1q_s8(src.add(2) as *const i8);
            let q23 = vld1q_s8(src.add(18) as *const i8);

            let q0_16 = vmovl_s8(vget_low_s8(q01));
            let q1_16 = vmovl_s8(vget_high_s8(q01));
            let q2_16 = vmovl_s8(vget_low_s8(q23));
            let q3_16 = vmovl_s8(vget_high_s8(q23));

            vst1q_f32(dst, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_16))), vscale));
            vst1q_f32(dst.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_16))), vscale));
            vst1q_f32(dst.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_16))), vscale));
            vst1q_f32(dst.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_16))), vscale));
            vst1q_f32(dst.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2_16))), vscale));
            vst1q_f32(dst.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q2_16))), vscale));
            vst1q_f32(dst.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3_16))), vscale));
            vst1q_f32(dst.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q3_16))), vscale));

            src = src.add(34);
            dst = dst.add(32);
        }
    }

    #[inline(always)]
    pub unsafe fn dot_row_q8_neon(bytes: &[u8], cols: usize, x: &[f32], lut: &[f32; 65536]) -> f32 {
        let n_blocks = cols / 32;
        let mut src = bytes.as_ptr();
        let mut xp = x.as_ptr();
        let mut total = vdupq_n_f32(0.0);

        for _ in 0..n_blocks {
            let s_bits = u16::from_le_bytes([*src, *src.add(1)]);
            let vscale = vdupq_n_f32(*lut.get_unchecked(s_bits as usize));

            let q01 = vld1q_s8(src.add(2) as *const i8);
            let q23 = vld1q_s8(src.add(18) as *const i8);

            let q0_16 = vmovl_s8(vget_low_s8(q01));
            let q1_16 = vmovl_s8(vget_high_s8(q01));
            let q2_16 = vmovl_s8(vget_low_s8(q23));
            let q3_16 = vmovl_s8(vget_high_s8(q23));

            let mut acc = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_16))), vld1q_f32(xp));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_16))), vld1q_f32(xp.add(4)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_16))), vld1q_f32(xp.add(8)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_16))), vld1q_f32(xp.add(12)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2_16))), vld1q_f32(xp.add(16)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q2_16))), vld1q_f32(xp.add(20)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3_16))), vld1q_f32(xp.add(24)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q3_16))), vld1q_f32(xp.add(28)));

            total = vfmaq_f32(total, acc, vscale);
            src = src.add(34);
            xp = xp.add(32);
        }

        vaddvq_f32(total)
    }

    pub unsafe fn matmat_chunk_q8_neon(
        data: &[u8],
        row_bytes: usize,
        rows: usize,
        cols: usize,
        x_chunk: &[f32],
        chunk_t: usize,
        out_chunk: &mut [f32],
        lut: &[f32; 65536],
    ) {
        let mut w_stack = [0.0f32; 2048];
        let mut w_heap = if cols > 2048 {
            vec![0.0f32; cols]
        } else {
            Vec::new()
        };
        let w_row: &mut [f32] = if cols <= 2048 {
            &mut w_stack[..cols]
        } else {
            &mut w_heap[..cols]
        };

        for r in 0..rows {
            let row_slice = &data[r * row_bytes..(r + 1) * row_bytes];
            dequant_row_q8_neon(row_slice, cols, w_row, lut);
            let wp = w_row.as_ptr();

            let mut t = 0usize;
            while t + 4 <= chunk_t {
                let x0 = x_chunk.as_ptr().add(t * cols);
                let x1 = x_chunk.as_ptr().add((t + 1) * cols);
                let x2 = x_chunk.as_ptr().add((t + 2) * cols);
                let x3 = x_chunk.as_ptr().add((t + 3) * cols);

                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);

                let mut k = 0usize;
                while k < cols {
                    let w = vld1q_f32(wp.add(k));
                    a0 = vfmaq_f32(a0, w, vld1q_f32(x0.add(k)));
                    a1 = vfmaq_f32(a1, w, vld1q_f32(x1.add(k)));
                    a2 = vfmaq_f32(a2, w, vld1q_f32(x2.add(k)));
                    a3 = vfmaq_f32(a3, w, vld1q_f32(x3.add(k)));
                    k += 4;
                }

                *out_chunk.get_unchecked_mut(t * rows + r) = vaddvq_f32(a0);
                *out_chunk.get_unchecked_mut((t + 1) * rows + r) = vaddvq_f32(a1);
                *out_chunk.get_unchecked_mut((t + 2) * rows + r) = vaddvq_f32(a2);
                *out_chunk.get_unchecked_mut((t + 3) * rows + r) = vaddvq_f32(a3);
                t += 4;
            }

            while t < chunk_t {
                let xt = x_chunk.as_ptr().add(t * cols);
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut k = 0usize;
                while k + 8 <= cols {
                    a0 = vfmaq_f32(a0, vld1q_f32(wp.add(k)), vld1q_f32(xt.add(k)));
                    a1 = vfmaq_f32(a1, vld1q_f32(wp.add(k + 4)), vld1q_f32(xt.add(k + 4)));
                    k += 8;
                }
                while k < cols {
                    a0 = vfmaq_f32(a0, vld1q_f32(wp.add(k)), vld1q_f32(xt.add(k)));
                    k += 4;
                }
                *out_chunk.get_unchecked_mut(t * rows + r) = vaddvq_f32(vaddq_f32(a0, a1));
                t += 1;
            }
        }
    }
}

/// A 2D weight matrix `[rows, cols]` stored permanently in packed `Q4_0` INT4 bytes.
#[derive(Debug, Clone)]
pub struct Q4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub data: Vec<u8>,
}

impl Q4Matrix {
    pub fn from_bytes(rows: usize, cols: usize, data: Vec<u8>) -> Result<Self, String> {
        if cols % Q4_0_BLOCK_SIZE != 0 {
            return Err(format!("Q4Matrix cols ({cols}) must be divisible by 32"));
        }
        let row_bytes = (cols / Q4_0_BLOCK_SIZE) * Q4_0_BLOCK_BYTES;
        let expected = rows * row_bytes;
        if data.len() != expected {
            return Err(format!(
                "Q4Matrix [{rows}, {cols}] expected {expected} bytes, got {}",
                data.len()
            ));
        }
        Ok(Self {
            rows,
            cols,
            row_bytes,
            data,
        })
    }

    #[inline(always)]
    pub fn row_slice(&self, row: usize) -> &[u8] {
        let start = row * self.row_bytes;
        &self.data[start..start + self.row_bytes]
    }

    /// Dequantize a single row (used for `tok_emb` lookup and L1-tiled `matmat`).
    #[inline]
    pub fn dequant_row_into(&self, row: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let lut = f16_lut();
        self.dequant_row_into_with_lut(row, out, lut);
    }

    #[inline(always)]
    fn dequant_row_sliced_into_with_lut(
        &self,
        row: usize,
        active_cols: usize,
        out: &mut [f32],
        lut: &[f32; 65536],
    ) {
        assert!(active_cols <= self.cols && active_cols % Q4_0_BLOCK_SIZE == 0);
        assert_eq!(out.len(), active_cols);
        let bytes = self.row_slice(row);
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            unsafe {
                simd_x86::dequant_row_avx2(bytes, active_cols, out, lut);
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                simd_arm64::dequant_row_neon(bytes, active_cols, out, lut);
            }
            return;
        }
        #[allow(unreachable_code)]
        {
            let n_blocks = active_cols / Q4_0_BLOCK_SIZE;
            for b in 0..n_blocks {
                let blk = &bytes[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
                let scale = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
                let dst = &mut out[b * Q4_0_BLOCK_SIZE..(b + 1) * Q4_0_BLOCK_SIZE];
                let q = &blk[2..18];
                for j in 0..16 {
                    let byte = q[j];
                    dst[2 * j] = ((byte & 0x0F) as i32 - 8) as f32 * scale;
                    dst[2 * j + 1] = ((byte >> 4) as i32 - 8) as f32 * scale;
                }
            }
        }
    }

    #[inline(always)]
    fn dequant_row_into_with_lut(&self, row: usize, out: &mut [f32], lut: &[f32; 65536]) {
        self.dequant_row_sliced_into_with_lut(row, self.cols, out, lut);
    }

    /// Fused Q4_0 dot product of row `row` with activation vector `x` (`len == cols`).
    #[inline]
    pub fn dot_row(&self, row: usize, x: &[f32]) -> f32 {
        assert_eq!(x.len(), self.cols);
        let lut = f16_lut();
        self.dot_row_sliced_with_lut(row, self.cols, x, lut)
    }

    #[inline(always)]
    fn dot_row_sliced_with_lut(
        &self,
        row: usize,
        active_cols: usize,
        x: &[f32],
        lut: &[f32; 65536],
    ) -> f32 {
        assert!(active_cols <= self.cols && active_cols % Q4_0_BLOCK_SIZE == 0);
        assert_eq!(x.len(), active_cols);
        let bytes = self.row_slice(row);
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            return unsafe { simd_x86::dot_row_avx2(bytes, active_cols, x, lut) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { simd_arm64::dot_row_neon(bytes, active_cols, x, lut) };
        }
        #[allow(unreachable_code)]
        {
            let n_blocks = active_cols / Q4_0_BLOCK_SIZE;
            let mut total = 0.0f32;
            for b in 0..n_blocks {
                let blk = &bytes[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
                let scale = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
                let xb = &x[b * Q4_0_BLOCK_SIZE..(b + 1) * Q4_0_BLOCK_SIZE];
                let q = &blk[2..18];
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let mut j = 0usize;
                while j < 16 {
                    let b0 = q[j];
                    let b1 = q[j + 1];
                    let x_idx = 2 * j;
                    a0 += ((b0 & 0x0F) as i32 - 8) as f32 * xb[x_idx];
                    a1 += ((b0 >> 4) as i32 - 8) as f32 * xb[x_idx + 1];
                    a2 += ((b1 & 0x0F) as i32 - 8) as f32 * xb[x_idx + 2];
                    a3 += ((b1 >> 4) as i32 - 8) as f32 * xb[x_idx + 3];
                    j += 2;
                }
                total += ((a0 + a1) + (a2 + a3)) * scale;
            }
            total
        }
    }

    #[inline(always)]
    fn dot_row_with_lut(&self, row: usize, x: &[f32], lut: &[f32; 65536]) -> f32 {
        self.dot_row_sliced_with_lut(row, self.cols, x, lut)
    }

    /// Matrix-vector multiply: `out[r] = dot(self[r, :], x)` for `r in 0..rows`.
    /// Parallelizes large projections (FFN & 32K vocab head) across CPU cores without waking
    /// workers on sub-50us attention matrices.
    #[inline]
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        let lut = f16_lut();
        if (self.rows as u64).saturating_mul(self.cols as u64) >= 131_072 && pool::num_threads() > 1 {
            pool::parallel_for_items_mut(out, 1, |row_start, out_chunk| {
                for (i, slot) in out_chunk.iter_mut().enumerate() {
                    *slot = self.dot_row_with_lut(row_start + i, x, lut);
                }
            });
        } else {
            for r in 0..self.rows {
                out[r] = self.dot_row_with_lut(r, x, lut);
            }
        }
    }

    /// Cache-tiled, multi-threaded, AVX2+FMA / NEON 4-token register-blocked Matrix-Matrix multiply:
    /// `out[t, r] = dot(self[r, :], x[t, :])`.
    pub fn matmat(&self, x_all: &[f32], seq_len: usize, out_all: &mut [f32]) {
        assert_eq!(x_all.len(), seq_len.checked_mul(self.cols).expect("matmat x overflow"));
        assert_eq!(out_all.len(), seq_len.checked_mul(self.rows).expect("matmat out overflow"));
        if seq_len == 0 || self.rows == 0 {
            return;
        }
        if seq_len == 1 {
            self.matvec(x_all, out_all);
            return;
        }
        let cols = self.cols;
        let rows = self.rows;
        let lut = f16_lut();

        let compute_token_slice = |t_start: usize, out_chunk: &mut [f32]| {
            let chunk_t = out_chunk.len() / rows;
            let x_chunk = &x_all[t_start * cols..(t_start + chunk_t) * cols];

            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                unsafe {
                    simd_x86::matmat_chunk_avx2(
                        &self.data,
                        self.row_bytes,
                        rows,
                        cols,
                        x_chunk,
                        chunk_t,
                        out_chunk,
                        lut,
                    );
                }
                return;
            }

            #[cfg(target_arch = "aarch64")]
            {
                unsafe {
                    simd_arm64::matmat_chunk_neon(
                        &self.data,
                        self.row_bytes,
                        rows,
                        cols,
                        x_chunk,
                        chunk_t,
                        out_chunk,
                        lut,
                    );
                }
                return;
            }

            #[allow(unreachable_code)]
            {
                let mut w_stack = [0.0f32; 2048];
                let mut w_heap = if cols > 2048 {
                    vec![0.0f32; cols]
                } else {
                    Vec::new()
                };
                let w_row: &mut [f32] = if cols <= 2048 {
                    &mut w_stack[..cols]
                } else {
                    &mut w_heap[..cols]
                };

                for r in 0..rows {
                    self.dequant_row_into_with_lut(r, w_row, lut);

                    let mut t = 0usize;
                    while t + 4 <= chunk_t {
                        let x0 = &x_chunk[t * cols..(t + 1) * cols];
                        let x1 = &x_chunk[(t + 1) * cols..(t + 2) * cols];
                        let x2 = &x_chunk[(t + 2) * cols..(t + 3) * cols];
                        let x3 = &x_chunk[(t + 3) * cols..(t + 4) * cols];

                        let mut a0 = [0.0f32; 4];
                        let mut a1 = [0.0f32; 4];
                        let mut a2 = [0.0f32; 4];
                        let mut a3 = [0.0f32; 4];
                        for ((((wb, b0), b1), b2), b3) in w_row
                            .chunks_exact(4)
                            .zip(x0.chunks_exact(4))
                            .zip(x1.chunks_exact(4))
                            .zip(x2.chunks_exact(4))
                            .zip(x3.chunks_exact(4))
                        {
                            for k in 0..4 {
                                let wk = wb[k];
                                a0[k] += wk * b0[k];
                                a1[k] += wk * b1[k];
                                a2[k] += wk * b2[k];
                                a3[k] += wk * b3[k];
                            }
                        }
                        out_chunk[t * rows + r] = (a0[0] + a0[1]) + (a0[2] + a0[3]);
                        out_chunk[(t + 1) * rows + r] = (a1[0] + a1[1]) + (a1[2] + a1[3]);
                        out_chunk[(t + 2) * rows + r] = (a2[0] + a2[1]) + (a2[2] + a2[3]);
                        out_chunk[(t + 3) * rows + r] = (a3[0] + a3[1]) + (a3[2] + a3[3]);
                        t += 4;
                    }

                    while t < chunk_t {
                        let xt = &x_chunk[t * cols..(t + 1) * cols];
                        let mut acc = [0.0f32; 8];
                        for (wb, xb) in w_row.chunks_exact(8).zip(xt.chunks_exact(8)) {
                            for k in 0..8 {
                                acc[k] += wb[k] * xb[k];
                            }
                        }
                        out_chunk[t * rows + r] = ((acc[0] + acc[1]) + (acc[2] + acc[3]))
                            + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
                        t += 1;
                    }
                }
            }
        };

        if seq_len >= 4
            && (rows as u64)
                .saturating_mul(cols as u64)
                .saturating_mul(seq_len as u64)
                >= 1_048_576
            && pool::num_threads() > 1
        {
            pool::parallel_for_items_mut(out_all, rows, compute_token_slice);
        } else {
            compute_token_slice(0, out_all);
        }
    }

    /// MatFormer-sliced matrix multiply: `out[t, r] = dot(self[r, :in_slice], x[t, :in_slice])`
    /// for `r in 0..out_slice` (zero copies; `in_slice` must be a multiple of 32).
    pub fn matmat_sliced(
        &self,
        x_all: &[f32],
        seq_len: usize,
        in_slice: usize,
        out_slice: usize,
        out_all: &mut [f32],
    ) {
        if in_slice == self.cols && out_slice == self.rows {
            self.matmat(x_all, seq_len, out_all);
            return;
        }
        assert!(in_slice <= self.cols && in_slice % Q4_0_BLOCK_SIZE == 0);
        assert!(out_slice <= self.rows);
        assert_eq!(x_all.len(), seq_len.checked_mul(in_slice).expect("matmat_sliced x overflow"));
        assert_eq!(out_all.len(), seq_len.checked_mul(out_slice).expect("matmat_sliced out overflow"));
        if seq_len == 0 || out_slice == 0 {
            return;
        }

        let lut = f16_lut();
        if seq_len == 1 {
            if (out_slice as u64).saturating_mul(in_slice as u64) >= 131_072 && pool::num_threads() > 1 {
                pool::parallel_for_items_mut(out_all, 1, |row_start, out_chunk| {
                    for (i, slot) in out_chunk.iter_mut().enumerate() {
                        *slot = self.dot_row_sliced_with_lut(row_start + i, in_slice, x_all, lut);
                    }
                });
            } else {
                for r in 0..out_slice {
                    out_all[r] = self.dot_row_sliced_with_lut(r, in_slice, x_all, lut);
                }
            }
            return;
        }

        let compute_token_slice = |t_start: usize, out_chunk: &mut [f32]| {
            let chunk_t = out_chunk.len() / out_slice;
            let x_chunk = &x_all[t_start * in_slice..(t_start + chunk_t) * in_slice];

            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                unsafe {
                    simd_x86::matmat_chunk_avx2(
                        &self.data,
                        self.row_bytes,
                        out_slice,
                        in_slice,
                        x_chunk,
                        chunk_t,
                        out_chunk,
                        lut,
                    );
                }
                return;
            }

            #[cfg(target_arch = "aarch64")]
            {
                unsafe {
                    simd_arm64::matmat_chunk_neon(
                        &self.data,
                        self.row_bytes,
                        out_slice,
                        in_slice,
                        x_chunk,
                        chunk_t,
                        out_chunk,
                        lut,
                    );
                }
                return;
            }

            #[allow(unreachable_code)]
            {
                let mut w_row = vec![0.0f32; in_slice];
                for r in 0..out_slice {
                    self.dequant_row_sliced_into_with_lut(r, in_slice, &mut w_row, lut);
                    for t in 0..chunk_t {
                        let xt = &x_chunk[t * in_slice..(t + 1) * in_slice];
                        let mut acc = 0.0f32;
                        for k in 0..in_slice {
                            acc += w_row[k] * xt[k];
                        }
                        out_chunk[t * out_slice + r] = acc;
                    }
                }
            }
        };

        if seq_len >= 4
            && (out_slice as u64)
                .saturating_mul(in_slice as u64)
                .saturating_mul(seq_len as u64)
                >= 1_048_576
            && pool::num_threads() > 1
        {
            pool::parallel_for_items_mut(out_all, out_slice, compute_token_slice);
        } else {
            compute_token_slice(0, out_all);
        }
    }
}

/// A 2D weight matrix `[rows, cols]` stored permanently in packed `Q8_0` INT8 bytes
/// (`34 bytes` per 32 weights = `1.0625 B/weight`, near-lossless PC/workstation default!).
#[derive(Debug, Clone)]
pub struct Q8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub data: Vec<u8>,
}

impl Q8Matrix {
    pub fn from_bytes(rows: usize, cols: usize, data: Vec<u8>) -> Result<Self, String> {
        if cols % Q8_0_BLOCK_SIZE != 0 {
            return Err(format!("Q8Matrix cols ({cols}) must be divisible by 32"));
        }
        let row_bytes = (cols / Q8_0_BLOCK_SIZE) * Q8_0_BLOCK_BYTES;
        let expected = rows * row_bytes;
        if data.len() != expected {
            return Err(format!(
                "Q8Matrix [{rows}, {cols}] expected {expected} bytes, got {}",
                data.len()
            ));
        }
        Ok(Self {
            rows,
            cols,
            row_bytes,
            data,
        })
    }

    #[inline(always)]
    pub fn row_slice(&self, row: usize) -> &[u8] {
        let start = row * self.row_bytes;
        &self.data[start..start + self.row_bytes]
    }

    #[inline]
    pub fn dequant_row_into(&self, row: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let lut = f16_lut();
        self.dequant_row_sliced_into_with_lut(row, self.cols, out, lut);
    }

    #[inline(always)]
    fn dequant_row_sliced_into_with_lut(
        &self,
        row: usize,
        active_cols: usize,
        out: &mut [f32],
        lut: &[f32; 65536],
    ) {
        assert!(active_cols <= self.cols && active_cols % Q8_0_BLOCK_SIZE == 0);
        assert_eq!(out.len(), active_cols);
        let bytes = self.row_slice(row);
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            unsafe {
                simd_x86::dequant_row_q8_avx2(bytes, active_cols, out, lut);
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                simd_arm64::dequant_row_q8_neon(bytes, active_cols, out, lut);
            }
            return;
        }
        #[allow(unreachable_code)]
        {
            let n_blocks = active_cols / Q8_0_BLOCK_SIZE;
            for b in 0..n_blocks {
                let blk = &bytes[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                let scale = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
                let dst = &mut out[b * Q8_0_BLOCK_SIZE..(b + 1) * Q8_0_BLOCK_SIZE];
                let q = &blk[2..34];
                for j in 0..32 {
                    dst[j] = (q[j] as i8 as f32) * scale;
                }
            }
        }
    }

    #[inline]
    pub fn dot_row(&self, row: usize, x: &[f32]) -> f32 {
        assert_eq!(x.len(), self.cols);
        let lut = f16_lut();
        self.dot_row_sliced_with_lut(row, self.cols, x, lut)
    }

    #[inline(always)]
    fn dot_row_sliced_with_lut(
        &self,
        row: usize,
        active_cols: usize,
        x: &[f32],
        lut: &[f32; 65536],
    ) -> f32 {
        assert!(active_cols <= self.cols && active_cols % Q8_0_BLOCK_SIZE == 0);
        assert_eq!(x.len(), active_cols);
        let bytes = self.row_slice(row);
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            return unsafe { simd_x86::dot_row_q8_avx2(bytes, active_cols, x, lut) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { simd_arm64::dot_row_q8_neon(bytes, active_cols, x, lut) };
        }
        #[allow(unreachable_code)]
        {
            let n_blocks = active_cols / Q8_0_BLOCK_SIZE;
            let mut total = 0.0f32;
            for b in 0..n_blocks {
                let blk = &bytes[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                let scale = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
                let xb = &x[b * Q8_0_BLOCK_SIZE..(b + 1) * Q8_0_BLOCK_SIZE];
                let q = &blk[2..34];
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let mut j = 0usize;
                while j < 32 {
                    a0 += (q[j] as i8 as f32) * xb[j];
                    a1 += (q[j + 1] as i8 as f32) * xb[j + 1];
                    a2 += (q[j + 2] as i8 as f32) * xb[j + 2];
                    a3 += (q[j + 3] as i8 as f32) * xb[j + 3];
                    j += 4;
                }
                total += ((a0 + a1) + (a2 + a3)) * scale;
            }
            total
        }
    }

    #[inline]
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        self.matmat_sliced(x, 1, self.cols, self.rows, out);
    }

    #[inline]
    pub fn matmat(&self, x_all: &[f32], seq_len: usize, out_all: &mut [f32]) {
        self.matmat_sliced(x_all, seq_len, self.cols, self.rows, out_all);
    }

    pub fn matmat_sliced(
        &self,
        x_all: &[f32],
        seq_len: usize,
        in_slice: usize,
        out_slice: usize,
        out_all: &mut [f32],
    ) {
        assert!(in_slice <= self.cols && in_slice % Q8_0_BLOCK_SIZE == 0);
        assert!(out_slice <= self.rows);
        assert_eq!(x_all.len(), seq_len.checked_mul(in_slice).expect("q8 matmat x overflow"));
        assert_eq!(out_all.len(), seq_len.checked_mul(out_slice).expect("q8 matmat out overflow"));
        if seq_len == 0 || out_slice == 0 {
            return;
        }
        let lut = f16_lut();

        if seq_len == 1 {
            if (out_slice as u64).saturating_mul(in_slice as u64) >= 131_072 && pool::num_threads() > 1 {
                pool::parallel_for_items_mut(out_all, 1, |row_start, out_chunk| {
                    for (i, slot) in out_chunk.iter_mut().enumerate() {
                        *slot = self.dot_row_sliced_with_lut(row_start + i, in_slice, x_all, lut);
                    }
                });
            } else {
                for r in 0..out_slice {
                    out_all[r] = self.dot_row_sliced_with_lut(r, in_slice, x_all, lut);
                }
            }
            return;
        }

        let compute_token_slice = |t_start: usize, out_chunk: &mut [f32]| {
            let chunk_t = out_chunk.len() / out_slice;
            let x_chunk = &x_all[t_start * in_slice..(t_start + chunk_t) * in_slice];

            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                unsafe {
                    simd_x86::matmat_chunk_q8_avx2(
                        &self.data,
                        self.row_bytes,
                        out_slice,
                        in_slice,
                        x_chunk,
                        chunk_t,
                        out_chunk,
                        lut,
                    );
                }
                return;
            }

            #[cfg(target_arch = "aarch64")]
            {
                unsafe {
                    simd_arm64::matmat_chunk_q8_neon(
                        &self.data,
                        self.row_bytes,
                        out_slice,
                        in_slice,
                        x_chunk,
                        chunk_t,
                        out_chunk,
                        lut,
                    );
                }
                return;
            }

            #[allow(unreachable_code)]
            {
                let mut w_row = vec![0.0f32; in_slice];
                for r in 0..out_slice {
                    self.dequant_row_sliced_into_with_lut(r, in_slice, &mut w_row, lut);
                    for t in 0..chunk_t {
                        let xt = &x_chunk[t * in_slice..(t + 1) * in_slice];
                        let mut acc = 0.0f32;
                        for k in 0..in_slice {
                            acc += w_row[k] * xt[k];
                        }
                        out_chunk[t * out_slice + r] = acc;
                    }
                }
            }
        };

        if seq_len >= 4
            && (out_slice as u64)
                .saturating_mul(in_slice as u64)
                .saturating_mul(seq_len as u64)
                >= 1_048_576
            && pool::num_threads() > 1
        {
            pool::parallel_for_items_mut(out_all, out_slice, compute_token_slice);
        } else {
            compute_token_slice(0, out_all);
        }
    }
}

/// Polymorphic 2D projection weight supporting `Q4_0`, `Q8_0`, compact `FP16`, or `FP32`.
#[derive(Debug, Clone)]
pub enum LinearWeight {
    Q4(Q4Matrix),
    Q8(Q8Matrix),
    F16 {
        rows: usize,
        cols: usize,
        data: Vec<u16>,
    },
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
}

impl LinearWeight {
    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            LinearWeight::Q4(m) => m.rows,
            LinearWeight::Q8(m) => m.rows,
            LinearWeight::F16 { rows, .. } | LinearWeight::F32 { rows, .. } => *rows,
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            LinearWeight::Q4(m) => m.cols,
            LinearWeight::Q8(m) => m.cols,
            LinearWeight::F16 { cols, .. } | LinearWeight::F32 { cols, .. } => *cols,
        }
    }

    #[inline]
    pub fn ram_bytes(&self) -> usize {
        match self {
            LinearWeight::Q4(m) => m.data.len(),
            LinearWeight::Q8(m) => m.data.len(),
            LinearWeight::F16 { data, .. } => data.len() * 2,
            LinearWeight::F32 { data, .. } => data.len() * 4,
        }
    }

    #[inline]
    pub fn dequant_row_into(&self, row: usize, out: &mut [f32]) {
        match self {
            LinearWeight::Q4(m) => m.dequant_row_into(row, out),
            LinearWeight::Q8(m) => m.dequant_row_into(row, out),
            LinearWeight::F16 { cols, data, .. } => {
                let lut = f16_lut();
                let src = &data[row * *cols..(row + 1) * *cols];
                for i in 0..*cols {
                    out[i] = lut[src[i] as usize];
                }
            }
            LinearWeight::F32 { cols, data, .. } => {
                let src = &data[row * *cols..(row + 1) * *cols];
                out.copy_from_slice(src);
            }
        }
    }

    #[inline]
    pub fn dot_row(&self, row: usize, x: &[f32]) -> f32 {
        match self {
            LinearWeight::Q4(m) => m.dot_row(row, x),
            LinearWeight::Q8(m) => m.dot_row(row, x),
            LinearWeight::F16 { cols, data, .. } => {
                assert_eq!(x.len(), *cols);
                let src = &data[row * *cols..(row + 1) * *cols];
                dot_f16_f32(src, x)
            }
            LinearWeight::F32 { cols, data, .. } => {
                assert_eq!(x.len(), *cols);
                let src = &data[row * *cols..(row + 1) * *cols];
                dot_f32(src, x)
            }
        }
    }

    #[inline]
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        self.matmat_sliced(x, 1, self.cols(), self.rows(), out);
    }

    #[inline]
    pub fn matmat(&self, x_all: &[f32], seq_len: usize, out_all: &mut [f32]) {
        self.matmat_sliced(x_all, seq_len, self.cols(), self.rows(), out_all);
    }

    pub fn matmat_sliced(
        &self,
        x_all: &[f32],
        seq_len: usize,
        in_slice: usize,
        out_slice: usize,
        out_all: &mut [f32],
    ) {
        match self {
            LinearWeight::Q4(m) => m.matmat_sliced(x_all, seq_len, in_slice, out_slice, out_all),
            LinearWeight::Q8(m) => m.matmat_sliced(x_all, seq_len, in_slice, out_slice, out_all),
            LinearWeight::F16 { rows, cols, data } => {
                let cols = *cols;
                assert!(in_slice <= cols && out_slice <= *rows);
                assert_eq!(x_all.len(), seq_len.checked_mul(in_slice).expect("f16 x overflow"));
                assert_eq!(out_all.len(), seq_len.checked_mul(out_slice).expect("f16 out overflow"));
                if seq_len == 0 || out_slice == 0 {
                    return;
                }
                let run_slice = |t_start: usize, out_chunk: &mut [f32]| {
                    let chunk_t = out_chunk.len() / out_slice;
                    for ti in 0..chunk_t {
                        let t = t_start + ti;
                        let xt = &x_all[t * in_slice..(t + 1) * in_slice];
                        let ot = &mut out_chunk[ti * out_slice..(ti + 1) * out_slice];
                        for r in 0..out_slice {
                            let w = &data[r * cols..r * cols + in_slice];
                            ot[r] = dot_f16_f32(w, xt);
                        }
                    }
                };
                let work = (out_slice as u64)
                    .saturating_mul(in_slice as u64)
                    .saturating_mul(seq_len as u64);
                if seq_len == 1 && work >= 131_072 && pool::num_threads() > 1 {
                    pool::parallel_for_items_mut(out_all, 1, |row_start, out_chunk| {
                        for (i, slot) in out_chunk.iter_mut().enumerate() {
                            let w = &data[(row_start + i) * cols..(row_start + i) * cols + in_slice];
                            *slot = dot_f16_f32(w, x_all);
                        }
                    });
                } else if seq_len >= 4 && work >= 262_144 && pool::num_threads() > 1 {
                    pool::parallel_for_items_mut(out_all, out_slice, run_slice);
                } else {
                    run_slice(0, out_all);
                }
            }
            LinearWeight::F32 { rows, cols, data } => {
                let cols = *cols;
                assert!(in_slice <= cols && out_slice <= *rows);
                assert_eq!(x_all.len(), seq_len.checked_mul(in_slice).expect("f32 x overflow"));
                assert_eq!(out_all.len(), seq_len.checked_mul(out_slice).expect("f32 out overflow"));
                if seq_len == 0 || out_slice == 0 {
                    return;
                }
                let work = (out_slice as u64)
                    .saturating_mul(in_slice as u64)
                    .saturating_mul(seq_len as u64);
                if seq_len == 1 && work >= 131_072 && pool::num_threads() > 1 {
                    pool::parallel_for_items_mut(out_all, 1, |row_start, out_chunk| {
                        for (i, slot) in out_chunk.iter_mut().enumerate() {
                            let w = &data[(row_start + i) * cols..(row_start + i) * cols + in_slice];
                            *slot = dot_f32(w, x_all);
                        }
                    });
                } else {
                    let run_slice = |t_start: usize, out_chunk: &mut [f32]| {
                        let chunk_t = out_chunk.len() / out_slice;
                        for ti in 0..chunk_t {
                            let t = t_start + ti;
                            let xt = &x_all[t * in_slice..(t + 1) * in_slice];
                            let ot = &mut out_chunk[ti * out_slice..(ti + 1) * out_slice];
                            for r in 0..out_slice {
                                let w = &data[r * cols..r * cols + in_slice];
                                ot[r] = dot_f32(w, xt);
                            }
                        }
                    };
                    if seq_len >= 4 && work >= 262_144 && pool::num_threads() > 1 {
                        pool::parallel_for_items_mut(out_all, out_slice, run_slice);
                    } else {
                        run_slice(0, out_all);
                    }
                }
            }
        }
    }
}

/// Runtime-dispatched AVX2+FMA FP32 dot product with scalar fallback.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return unsafe { simd_x86::dot_f32_avx2(a, b) };
    }
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut total = (s0 + s1) + (s2 + s3);
    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

/// Runtime-dispatched AVX2+FMA `dst += alpha * src` with scalar fallback.
#[inline]
pub fn axpy_f32(dst: &mut [f32], alpha: f32, src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { simd_x86::axpy_f32_avx2(dst, alpha, src) };
        return;
    }
    let n = dst.len().min(src.len());
    for i in 0..n {
        dst[i] += alpha * src[i];
    }
}

/// Runtime-dispatched AVX2+FMA+F16C dot product between FP16 weights and FP32 activations.
#[inline]
pub fn dot_f16_f32(w_f16: &[u16], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        return unsafe { simd_x86::dot_f16_f32_avx2(w_f16, x) };
    }
    let n = w_f16.len().min(x.len());
    let lut = f16_lut();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += lut[w_f16[i] as usize] * x[i];
        s1 += lut[w_f16[i + 1] as usize] * x[i + 1];
        s2 += lut[w_f16[i + 2] as usize] * x[i + 2];
        s3 += lut[w_f16[i + 3] as usize] * x[i + 3];
        i += 4;
    }
    let mut total = (s0 + s1) + (s2 + s3);
    while i < n {
        total += lut[w_f16[i] as usize] * x[i];
        i += 1;
    }
    total
}
