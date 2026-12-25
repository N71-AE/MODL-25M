//! MODL - 25M: Zero-Dependency WebAssembly (`wasm32-unknown-unknown`) Exports.
//!
//! Runs the EXACT same Rust Q4_0 INT4 Looped Transformer + Engram + Guardian-32k BPE + Tier-0 +
//! Hijacked-Family Guard + Multi-Turn Tracker 100% locally on your iPhone's Apple Silicon CPU inside
//! Safari — zero server calls, works even in Airplane Mode once loaded!

#![cfg(target_arch = "wasm32")]

use std::cell::RefCell;

use crate::shield::GuardianShield;

thread_local! {
    static SHIELD: RefCell<Option<GuardianShield>> = const { RefCell::new(None) };
    static LAST_RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn set_last_result(s: String) -> u32 {
    LAST_RESULT.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        buf.extend_from_slice(s.as_bytes());
        buf.len() as u32
    })
}

/// Allocate `len` bytes inside WASM linear memory so JavaScript can copy model files / strings in.
#[no_mangle]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// Free a buffer previously allocated via `wasm_alloc(len)`.
#[no_mangle]
pub unsafe extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let _ = Vec::from_raw_parts(ptr, 0, len);
    }
}

/// Pointer to the UTF-8 JSON bytes produced by the last `wasm_init_shield` or `wasm_scan_json` call.
#[no_mangle]
pub extern "C" fn wasm_result_ptr() -> *const u8 {
    LAST_RESULT.with(|cell| cell.borrow().as_ptr())
}

/// Byte length of the UTF-8 JSON produced by the last call.
#[no_mangle]
pub extern "C" fn wasm_result_len() -> u32 {
    LAST_RESULT.with(|cell| cell.borrow().len() as u32)
}

/// Initialize the on-device `GuardianShield` directly from `.gslm`, `.engram`, and `.gtok` byte buffers.
/// Returns `1` on success, `0` on error (error text available via `wasm_result_ptr`/`wasm_result_len`).
#[no_mangle]
pub unsafe extern "C" fn wasm_init_shield(
    gslm_ptr: *const u8,
    gslm_len: usize,
    engram_ptr: *const u8,
    engram_len: usize,
    gtok_ptr: *const u8,
    gtok_len: usize,
) -> u32 {
    let gslm = std::slice::from_raw_parts(gslm_ptr, gslm_len);
    let eng_opt = if !engram_ptr.is_null() && engram_len > 0 {
        Some(std::slice::from_raw_parts(engram_ptr, engram_len).to_vec())
    } else {
        None
    };
    let gtok = std::slice::from_raw_parts(gtok_ptr, gtok_len);

    match GuardianShield::from_bytes(gslm, eng_opt, gtok) {
        Ok(shield) => {
            let weight_mb = (shield.engine.weight_bytes_in_ram as f64) / (1024.0 * 1024.0);
            let name = shield.engine.cfg.name.clone();
            let vocab = shield.tokenizer.vocab_size;
            SHIELD.with(|cell| {
                *cell.borrow_mut() = Some(shield);
            });
            set_last_result(format!(
                "{{\"ok\":true,\"model_name\":\"{}\",\"vocab_size\":{},\"weight_ram_mb\":{:.3}}}",
                name, vocab, weight_mb
            ));
            1
        }
        Err(e) => {
            set_last_result(format!("{{\"ok\":false,\"error\":\"{}\"}}", e.replace('"', "'")));
            0
        }
    }
}

/// Scan an SMS/WhatsApp message on-device and store the JSON report in `wasm_result_ptr()`.
/// Returns byte length of the JSON report (`0` if uninitialized).
#[no_mangle]
pub unsafe extern "C" fn wasm_scan_json(
    text_ptr: *const u8,
    text_len: usize,
    sender_ptr: *const u8,
    sender_len: usize,
    is_saved_contact: u32,
    explain: u32,
) -> u32 {
    let text = std::str::from_utf8(std::slice::from_raw_parts(text_ptr, text_len)).unwrap_or("");
    let sender = if !sender_ptr.is_null() && sender_len > 0 {
        std::str::from_utf8(std::slice::from_raw_parts(sender_ptr, sender_len)).unwrap_or("")
    } else {
        ""
    };

    SHIELD.with(|cell| {
        let mut opt = cell.borrow_mut();
        let Some(ref mut shield) = *opt else {
            return set_last_result("{\"error\":\"shield not initialized\"}".to_string());
        };
        match shield.scan_message(text, sender, is_saved_contact != 0, explain != 0) {
            Ok(report) => set_last_result(report.to_json()),
            Err(e) => set_last_result(format!("{{\"error\":\"{}\"}}", e.replace('"', "'"))),
        }
    })
}

/// Reset multi-turn conversation history for `sender` (or all threads if `sender_len == 0`).
#[no_mangle]
pub unsafe extern "C" fn wasm_reset_thread(sender_ptr: *const u8, sender_len: usize) {
    let sender = if !sender_ptr.is_null() && sender_len > 0 {
        std::str::from_utf8(std::slice::from_raw_parts(sender_ptr, sender_len)).unwrap_or("")
    } else {
        ""
    };
    SHIELD.with(|cell| {
        if let Some(ref mut shield) = *cell.borrow_mut() {
            shield.reset_thread(sender);
        }
    });
}
