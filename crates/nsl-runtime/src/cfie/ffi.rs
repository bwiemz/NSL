//! CFIE C-ABI surface: the KV sequence-slot free-list.  The compiled serve binary calls the slot
//! functions from the serve-init wiring emitted by `serve.rs`; the decode
//! loop itself is in `engine.rs`.

use std::sync::{Mutex, OnceLock};

// ---------------------------------------------------------------------------
// KV slot allocator (Feature 1 runtime half)
// ---------------------------------------------------------------------------

use crate::cfie::kv_slots::KvSlotAllocator;

static GLOBAL_KV_SLOTS: OnceLock<Mutex<Option<KvSlotAllocator>>> = OnceLock::new();

/// Shared with `cfie::engine` — the KV-pool alloc/destroy FFIs attach
/// and detach the device buffer, and the launch FFIs inject
/// `device_base()` as the kernels' `kv_base` parameter.
pub(crate) fn kv_slots_global() -> &'static Mutex<Option<KvSlotAllocator>> {
    GLOBAL_KV_SLOTS.get_or_init(|| Mutex::new(None))
}

fn slot_arg(v: i64) -> Option<u32> {
    u32::try_from(v).ok()
}

/// (Re)create the global KV slot allocator.  Called once at server
/// startup by the CFIE-compiled binary from the compile-time
/// `slot_count x per_slot_tokens` envelope; drops any prior state.
/// Returns 0 on success, -1 on non-positive / out-of-range arguments.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_cfie_kv_slots_init(slot_count: i64, per_slot_tokens: i64) -> i64 {
    if slot_count <= 0 || per_slot_tokens <= 0 {
        return -1;
    }
    let (slots, tokens) = match (slot_arg(slot_count), slot_arg(per_slot_tokens)) {
        (Some(s), Some(t)) => (s, t),
        _ => return -1,
    };
    // Mirror the decode kernel's invariant: the global token pool
    // (slot_count * per_slot_tokens) must fit the kernel's 32-bit
    // token index.  Also bounds the eager per-slot Vec allocations.
    if (slots as u64) * (tokens as u64) > u32::MAX as u64 {
        return -1;
    }
    let mut g = match kv_slots_global().lock() {
        Ok(g) => g,
        Err(_) => return -1,
    };
    *g = Some(KvSlotAllocator::new(slots, tokens));
    0
}

/// Claim a slot for a new sequence.  Returns the slot id, or -1 when
/// all slots are occupied or the allocator is uninitialized — the
/// scheduler back-pressures the request ring on -1.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_cfie_kv_slot_acquire() -> i64 {
    let mut g = match kv_slots_global().lock() {
        Ok(g) => g,
        Err(_) => return -1,
    };
    match g.as_mut().and_then(|a| a.acquire()) {
        Some(slot) => slot as i64,
        None => -1,
    }
}

/// Return a finished sequence's slot to the free-list.  Returns 1 on
/// success, 0 when the slot is not active (double-release or bad id),
/// -1 on internal error / uninitialized allocator.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_cfie_kv_slot_release(slot: i64) -> i64 {
    let slot = match slot_arg(slot) {
        Some(s) => s,
        None => return 0,
    };
    let mut g = match kv_slots_global().lock() {
        Ok(g) => g,
        Err(_) => return -1,
    };
    match g.as_mut() {
        Some(a) => {
            if a.release(slot) {
                1
            } else {
                0
            }
        }
        None => -1,
    }
}

/// Record `n_tokens` appended to the slot, returning the new sequence
/// length.  Returns -1 when the append would exceed the per-slot
/// budget or the slot is inactive — the compiled decode loop checks
/// this *before* writing KV entries, so a refusal never corrupts the
/// buffer.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_cfie_kv_slot_advance(slot: i64, n_tokens: i64) -> i64 {
    let (slot, n) = match (slot_arg(slot), slot_arg(n_tokens)) {
        (Some(s), Some(n)) => (s, n),
        _ => return -1,
    };
    let mut g = match kv_slots_global().lock() {
        Ok(g) => g,
        Err(_) => return -1,
    };
    match g.as_mut().and_then(|a| a.advance(slot, n)) {
        Some(new_len) => new_len as i64,
        None => -1,
    }
}

/// Un-append `n_tokens` after a speculative-decoding rejection,
/// returning the new sequence length.  Returns -1 when `n_tokens`
/// exceeds the current length or the slot is inactive.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_cfie_kv_slot_rollback(slot: i64, n_tokens: i64) -> i64 {
    let (slot, n) = match (slot_arg(slot), slot_arg(n_tokens)) {
        (Some(s), Some(n)) => (s, n),
        _ => return -1,
    };
    let mut g = match kv_slots_global().lock() {
        Ok(g) => g,
        Err(_) => return -1,
    };
    match g.as_mut().and_then(|a| a.rollback(slot, n)) {
        Some(new_len) => new_len as i64,
        None => -1,
    }
}

#[cfg(test)]
mod kv_slot_tests {
    use super::*;
    use std::sync::MutexGuard;

    // These tests share GLOBAL_KV_SLOTS with the engine tests in
    // engine.rs — both modules must serialize under the SAME lock or
    // `cargo test --lib cfie` interleaves slot-allocator mutations
    // across modules (reproduced flake).
    fn kv_serial_lock() -> MutexGuard<'static, ()> {
        crate::cfie::test_serial_lock()
    }

    fn deinit_kv_slots() {
        *kv_slots_global().lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    #[test]
    fn calls_before_init_return_error() {
        let _serial = kv_serial_lock();
        deinit_kv_slots();
        assert_eq!(nsl_cfie_kv_slot_acquire(), -1);
        assert_eq!(nsl_cfie_kv_slot_release(0), -1);
        assert_eq!(nsl_cfie_kv_slot_advance(0, 1), -1);
        assert_eq!(nsl_cfie_kv_slot_rollback(0, 1), -1);
    }

    #[test]
    fn init_rejects_bad_args() {
        let _serial = kv_serial_lock();
        assert_eq!(nsl_cfie_kv_slots_init(0, 8), -1);
        assert_eq!(nsl_cfie_kv_slots_init(8, 0), -1);
        assert_eq!(nsl_cfie_kv_slots_init(-1, 8), -1);
        assert_eq!(nsl_cfie_kv_slots_init(8, -1), -1);
        assert_eq!(nsl_cfie_kv_slots_init(i64::MAX, 8), -1);
    }

    #[test]
    fn acquire_advance_release_roundtrip() {
        let _serial = kv_serial_lock();
        assert_eq!(nsl_cfie_kv_slots_init(2, 4), 0);
        let s0 = nsl_cfie_kv_slot_acquire();
        let s1 = nsl_cfie_kv_slot_acquire();
        assert_eq!(s0, 0);
        assert_eq!(s1, 1);
        assert_eq!(nsl_cfie_kv_slot_acquire(), -1); // exhausted

        assert_eq!(nsl_cfie_kv_slot_advance(s0, 3), 3);
        assert_eq!(nsl_cfie_kv_slot_advance(s0, 1), 4);
        assert_eq!(nsl_cfie_kv_slot_advance(s0, 1), -1); // past budget
        assert_eq!(nsl_cfie_kv_slot_rollback(s0, 2), 2);
        assert_eq!(nsl_cfie_kv_slot_rollback(s0, 3), -1); // n > seq_len

        assert_eq!(nsl_cfie_kv_slot_release(s0), 1);
        assert_eq!(nsl_cfie_kv_slot_release(s0), 0); // double release
        assert_eq!(nsl_cfie_kv_slot_release(99), 0); // out of range
        assert_eq!(nsl_cfie_kv_slot_release(-3), 0); // negative id
        // LIFO recycle hands the released slot back.
        assert_eq!(nsl_cfie_kv_slot_acquire(), s0);
    }

    #[test]
    fn advance_rejects_negative_and_inactive() {
        let _serial = kv_serial_lock();
        assert_eq!(nsl_cfie_kv_slots_init(1, 8), 0);
        assert_eq!(nsl_cfie_kv_slot_advance(-1, 1), -1);
        assert_eq!(nsl_cfie_kv_slot_advance(0, -1), -1);
        assert_eq!(nsl_cfie_kv_slot_advance(0, 1), -1); // never acquired
    }

}
