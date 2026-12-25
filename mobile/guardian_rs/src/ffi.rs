//! MODL - 25M: Zero-Dependency C-ABI FFI Bridge for Native Mobile Runtimes.
//!
//! Matches `mobile/guardian_rs/include/guardian_shield.h` 1-to-1!
//! Zero external proc-macro crates => keeps the compiled iOS staticlib ultra-tiny (< 350 KB)
//! and 100% deterministic under Apple's 24 MB `ILMessageFilterExtension` Jetsam cap.

#![cfg(not(target_arch = "wasm32"))]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::ptr;
use std::sync::Mutex;

use crate::shield::GuardianShield;

/// Opaque thread-safe handle passed across C / Swift / Kotlin FFI.
pub struct GuardianShieldHandle {
    inner: Mutex<GuardianShield>,
}

unsafe fn cstr_to_str<'a>(p: *const c_char) -> &'a str {
    if p.is_null() {
        ""
    } else {
        CStr::from_ptr(p).to_str().unwrap_or("")
    }
}

fn string_to_c(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(cs) => cs.into_raw(),
        Err(_) => CString::new("{\"error\":\"interior nul byte\"}")
            .unwrap()
            .into_raw(),
    }
}

/// Create a `GuardianShield` instance from `.gslm`, optional `.engram`, and `.gtok` file paths.
/// Returns NULL on error (pass an optional `err_out` pointer to inspect any failure string).
#[no_mangle]
pub unsafe extern "C" fn guardian_shield_create(
    gslm_path: *const c_char,
    engram_path: *const c_char,
    gtok_path: *const c_char,
    err_out: *mut *mut c_char,
) -> *mut GuardianShieldHandle {
    let gslm = cstr_to_str(gslm_path);
    let eng = cstr_to_str(engram_path);
    let gtok = cstr_to_str(gtok_path);
    let eng_opt = if eng.is_empty() { None } else { Some(eng) };

    match GuardianShield::load(gslm, eng_opt, gtok) {
        Ok(shield) => {
            if !err_out.is_null() {
                *err_out = ptr::null_mut();
            }
            Box::into_raw(Box::new(GuardianShieldHandle {
                inner: Mutex::new(shield),
            }))
        }
        Err(e) => {
            if !err_out.is_null() {
                *err_out = string_to_c(e);
            }
            ptr::null_mut()
        }
    }
}

/// Scan an SMS/WhatsApp message and return a newly allocated UTF-8 JSON report string.
/// Caller MUST free the returned pointer with `guardian_shield_free_string()`.
#[no_mangle]
pub unsafe extern "C" fn guardian_shield_scan_json(
    handle: *mut GuardianShieldHandle,
    text: *const c_char,
    sender_id: *const c_char,
    is_saved_contact: c_int,
    explain: c_int,
) -> *mut c_char {
    if handle.is_null() {
        return string_to_c("{\"error\":\"null handle\"}".to_string());
    }
    let h = &*handle;
    let msg = cstr_to_str(text);
    let sender = cstr_to_str(sender_id);

    let mut guard = match h.inner.lock() {
        Ok(g) => g,
        Err(_) => return string_to_c("{\"error\":\"mutex poisoned\"}".to_string()),
    };

    match guard.scan_message(msg, sender, is_saved_contact != 0, explain != 0) {
        Ok(report) => string_to_c(report.to_json()),
        Err(e) => string_to_c(format!("{{\"error\":\"{}\"}}", e.replace('"', "'"))),
    }
}

/// Reset multi-turn watchlist history for `sender_id` (or all senders if NULL / empty).
#[no_mangle]
pub unsafe extern "C" fn guardian_shield_reset_thread(
    handle: *mut GuardianShieldHandle,
    sender_id: *const c_char,
) {
    if handle.is_null() {
        return;
    }
    let h = &*handle;
    let sender = cstr_to_str(sender_id);
    if let Ok(mut guard) = h.inner.lock() {
        guard.reset_thread(sender);
    }
}

/// Free a string returned by `guardian_shield_scan_json` or `guardian_shield_create` (`err_out`).
#[no_mangle]
pub unsafe extern "C" fn guardian_shield_free_string(s: *mut c_char) {
    if !s.is_null() {
        let _ = CString::from_raw(s);
    }
}

/// Destroy a `GuardianShieldHandle` and release all native memory.
#[no_mangle]
pub unsafe extern "C" fn guardian_shield_destroy(handle: *mut GuardianShieldHandle) {
    if !handle.is_null() {
        let _ = Box::from_raw(handle);
    }
}
