#ifndef GUARDIAN_SHIELD_H
#define GUARDIAN_SHIELD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque thread-safe handle to a loaded MODL - 25M on-device shield. */
typedef struct GuardianShieldHandle GuardianShieldHandle;

/**
 * Load `.gslm` (Q4_0 INT4 weights), optional `.engram` (zero-RAM flash pread table),
 * and `.gtok` (compact binary Guardian-32k BPE tokenizer).
 *
 * Returns NULL on failure; if `err_out` is non-NULL, it receives an error string
 * that MUST be freed with `guardian_shield_free_string()`.
 */
GuardianShieldHandle* guardian_shield_create(
    const char* gslm_path,
    const char* engram_path,
    const char* gtok_path,
    char** err_out
);

/**
 * Scan an SMS/WhatsApp message end-to-end (Tier-0 + Hijacked-Family-Account Guard +
 * Guardian-32k BPE + Looped Transformer + Flash Engram + Multi-Turn Risk Tracker).
 *
 * - `sender_id`: optional sender phone/handle for 3-turn watchlist tracking ("" or NULL to disable).
 * - `is_saved_contact`: 1 if sender is in the user's Contacts (enables Family Guard fast-clear
 *                       for safe chats while STILL forcing neural scan on money/OTP/link cues!).
 * - `explain`: 0 for 1-pass `ILMessageFilterExtension` mode (~20-70ms, zero decoding);
 *              1 for Main App mode (generates calm 1-sentence Arabic/English warning).
 *
 * Returns a newly allocated UTF-8 JSON report string. Caller MUST free with `guardian_shield_free_string()`.
 */
char* guardian_shield_scan_json(
    GuardianShieldHandle* handle,
    const char* text,
    const char* sender_id,
    int32_t is_saved_contact,
    int32_t explain
);

/** Reset multi-turn watchlist history for `sender_id` (pass "" or NULL to clear all). */
void guardian_shield_reset_thread(
    GuardianShieldHandle* handle,
    const char* sender_id
);

/** Free any string returned by `guardian_shield_scan_json` or `err_out`. */
void guardian_shield_free_string(char* s);

/** Destroy the shield and release all native memory. */
void guardian_shield_destroy(GuardianShieldHandle* handle);

#ifdef __cplusplus
}
#endif

#endif /* GUARDIAN_SHIELD_H */
