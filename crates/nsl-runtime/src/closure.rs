//! Lifetimes of function values.
//!
//! Every function value an NSL program holds is a pointer to
//! `{ code, references, owned, capture, capture, ... }`, one 8-byte word
//! each, built by the compiler (`nsl-codegen/src/closure.rs`). The code is
//! called with the value's own address after its arguments, which is how a
//! closure finds its captures.
//!
//! A named function, or a lambda that captures nothing, is a static object
//! whose reference count is 0: it is never counted and never freed, and may
//! be in read-only memory. A closure starts with one reference. It holds a
//! reference of its own on each tensor, function value and tuple it captured,
//! so those stay alive as long as the closure can be called.
//!
//! `owned` counts them, in the order the captures are laid out: the low 16
//! bits are the number of tensor captures, bits 32 to 47 the number of
//! function captures and the top 16 the number of tuple captures. Any other
//! capture is a plain copy (or a tuple the closure never gives up). Bits 16
//! to 31 are the compiler's: the parameters that what the function returns
//! holds without a reference, which a caller reads.

use std::sync::atomic::{AtomicI64, Ordering};

/// The first three words of a function value.
#[repr(C)]
struct Header {
    code: i64,
    references: AtomicI64,
    owned: u64,
}

/// The reference count of `value`, unless it is static or null.
///
/// # Safety
/// `value` is 0 or a function value that is still alive.
unsafe fn counted<'a>(value: i64) -> Option<&'a AtomicI64> {
    if value == 0 {
        return None;
    }
    // SAFETY: the caller passes a live function value, which starts with a
    // `Header`. A static one is in read-only memory, so it is only loaded
    // from here, and never written.
    let references = unsafe { &(*(value as *const Header)).references };
    (references.load(Ordering::Relaxed) != 0).then_some(references)
}

/// Take a reference to a function value.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_closure_retain(value: i64) {
    // SAFETY: compiled code passes 0 or a function value it can still call.
    if let Some(references) = unsafe { counted(value) } {
        references.fetch_add(1, Ordering::Relaxed);
    }
}

/// Drop a reference to a function value, freeing it and what it holds when
/// that was the last one.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_closure_release(value: i64) {
    // A list rather than recursion: closures built by composing closures
    // make chains as long as the loop that built them.
    let mut pending = Vec::new();
    let mut next = Some(value);
    while let Some(value) = next {
        // SAFETY: the caller held a reference to `value`, or it was captured
        // by a closure just freed, which held one.
        if let Some(references) = unsafe { counted(value) }
            && references.fetch_sub(1, Ordering::AcqRel) == 1
        {
            // SAFETY: that was the last reference. The compiler allocated
            // the object with `nsl_alloc` as a header and then every capture,
            // and `owned` counts only captures it stored.
            unsafe {
                let owned = (*(value as *const Header)).owned;
                let tensors = (owned & u64::from(u16::MAX)) as usize;
                let functions = (owned >> 32 & 0xffff) as usize;
                let tuples = (owned >> 48) as usize;
                let captures = (value as *const u8).add(size_of::<Header>()) as *const i64;
                for i in 0..tensors {
                    crate::tensor::nsl_tensor_free(*captures.add(i));
                }
                for i in tensors..tensors + functions {
                    pending.push(*captures.add(i));
                }
                // A tuple holds no function values it would have to release.
                for i in tensors + functions..tensors + functions + tuples {
                    crate::list::nsl_tuple_release(*captures.add(i));
                }
            }
            crate::memory::nsl_free(value as *mut u8);
        }
        next = pending.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::nsl_alloc;

    /// A closure with one reference that captured the tensors and then the
    /// function values given.
    fn closure(tensors: &[i64], functions: &[i64]) -> i64 {
        let words = 3 + tensors.len() + functions.len();
        let ptr = nsl_alloc((words * 8) as i64) as *mut i64;
        // SAFETY: `ptr` is a fresh allocation of `words` words.
        unsafe {
            *ptr = 0;
            *ptr.add(1) = 1;
            *ptr.add(2) = tensors.len() as i64 | (functions.len() as i64) << 32;
            for (i, &value) in tensors.iter().chain(functions).enumerate() {
                *ptr.add(3 + i) = value;
            }
        }
        ptr as i64
    }

    fn references(value: i64) -> i64 {
        // SAFETY: the tests read only closures they still hold.
        unsafe { (*(value as *const Header)).references.load(Ordering::Relaxed) }
    }

    #[test]
    fn a_static_value_is_never_counted() {
        // Read-only memory: a write here would fault.
        static FUNCTION: [u64; 3] = [1, 0, 0];
        let value = FUNCTION.as_ptr() as i64;
        nsl_closure_retain(value);
        nsl_closure_release(value);
        nsl_closure_release(value);
        assert_eq!(references(value), 0);
    }

    #[test]
    fn null_is_nothing() {
        nsl_closure_retain(0);
        nsl_closure_release(0);
    }

    #[test]
    fn a_captured_closure_outlives_the_one_that_holds_it() {
        let inner = closure(&[], &[]);
        nsl_closure_retain(inner);
        let outer = closure(&[], &[inner]);
        assert_eq!(references(inner), 2);
        nsl_closure_release(outer);
        assert_eq!(references(inner), 1);
        nsl_closure_release(inner);
    }

    #[test]
    fn a_captured_tensor_is_held_until_the_last_reference_goes() {
        let shape = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape, 2);
        let tensor = crate::tensor::nsl_tensor_zeros(shape);
        let held = || crate::tensor::NslTensor::from_ptr(tensor).refcount.load(Ordering::SeqCst);
        crate::tensor::nsl_tensor_retain(tensor);
        let value = closure(&[tensor], &[]);
        nsl_closure_retain(value);
        nsl_closure_release(value);
        assert_eq!(held(), 2);
        nsl_closure_release(value);
        assert_eq!(held(), 1);
        crate::tensor::nsl_tensor_free(tensor);
        crate::list::nsl_list_free(shape);
    }

    #[test]
    fn a_captured_tuple_is_released_with_the_closure() {
        let shape = crate::list::nsl_list_new();
        crate::list::nsl_list_push(shape, 2);
        let tensor = crate::tensor::nsl_tensor_zeros(shape);
        let held = || crate::tensor::NslTensor::from_ptr(tensor).refcount.load(Ordering::SeqCst);
        // A tuple with its own reference to the tensor, held here and by the
        // closure.
        let tuple = crate::list::nsl_list_new();
        crate::list::nsl_list_push(tuple, tensor);
        crate::tensor::nsl_tensor_retain(tensor);
        crate::list::nsl_tuple_mark(tuple, 1, 0);
        crate::list::nsl_tuple_retain(tuple);
        let value = closure(&[], &[tuple]);
        // SAFETY: `value` is the closure just made. Its one capture is a
        // tuple, not a function value.
        unsafe { *(value as *mut i64).add(2) = 1 << 48 };
        crate::list::nsl_tuple_release(tuple);
        assert_eq!(held(), 2);
        nsl_closure_release(value);
        assert_eq!(held(), 1);
        crate::tensor::nsl_tensor_free(tensor);
        crate::list::nsl_list_free(shape);
    }

    #[test]
    fn a_long_chain_is_freed_without_recursion() {
        // On a stack too small for a frame per link. The allocator tracks
        // blocks per thread, so the chain is built here as well.
        std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn(|| {
                let mut value = closure(&[], &[]);
                for _ in 0..100_000 {
                    // Each link holds the only reference to the one before.
                    value = closure(&[], &[value]);
                }
                nsl_closure_release(value);
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
