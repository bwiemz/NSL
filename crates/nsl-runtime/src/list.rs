use crate::memory::{checked_alloc, checked_realloc};

const INITIAL_CAP: i64 = 8;

/// What a list starts with, so that indexing anything else stops with a
/// message. No str begins with it (`0xFF` is in no UTF-8 text), and its low
/// half is not a tensor's magic number.
pub(crate) const LIST_MAGIC: u64 = u64::from_le_bytes(*b"\xffNSLIST\xff");

/// A list, or a tuple. A tuple is shared by reference count: compiled code
/// takes a reference for each holder and releases it (`nsl_tuple_retain`,
/// `nsl_tuple_release`), and the tuple holds its own reference to the tensors
/// and tuples a literal put in it (`nsl_tuple_mark`). A list takes no further
/// references and marks nothing.
#[repr(C)]
pub struct NslList {
    magic: u64,
    pub(crate) data: *mut i64,
    pub(crate) len: i64,
    cap: i64,
    /// References beyond the first.
    shares: i64,
    /// Of the first 64 slots, those holding a tensor this list has a
    /// reference to.
    tensors: u64,
    /// Likewise for tuples.
    tuples: u64,
}

impl NslList {
    pub(crate) fn from_ptr(ptr: i64) -> &'static mut NslList {
        unsafe { &mut *(ptr as *mut NslList) }
    }

    /// `ptr` as a list, for what compiled code calls on a value it may not
    /// have known the type of: anything else stops with a message.
    pub(crate) fn checked(ptr: i64) -> &'static mut NslList {
        if crate::value::magic_of(ptr) != Some(LIST_MAGIC) {
            not_a_list(ptr);
        }
        NslList::from_ptr(ptr)
    }
}

#[cold]
fn not_a_list(ptr: i64) -> ! {
    let what = match crate::value::magic_of(ptr) {
        Some(magic) if magic == crate::dict::DICT_MAGIC => {
            "a dict, which has no positions; read its entries by key, as in `d[\"name\"]`"
        }
        Some(magic) if magic as u32 == crate::tensor::TENSOR_MAGIC => "a tensor, not a list",
        _ => "not a list",
    };
    crate::fatal::die(
        crate::fatal::Fatal::Unsupported,
        &format!(
            "nsl: cannot index, unpack or take the length of this value: it is {what}. The \
             compiler did not know its type; annotate the parameter it comes from"
        ),
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_new() -> i64 {
    let list = Box::new(NslList {
        magic: LIST_MAGIC,
        data: checked_alloc((INITIAL_CAP as usize) * std::mem::size_of::<i64>()) as *mut i64,
        len: 0,
        cap: INITIAL_CAP,
        shares: 0,
        tensors: 0,
        tuples: 0,
    });
    Box::into_raw(list) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_push(list_ptr: i64, value: i64) {
    let list = NslList::checked(list_ptr);
    if list.len >= list.cap {
        let old_size = (list.cap as usize) * std::mem::size_of::<i64>();
        list.cap *= 2;
        let new_size = (list.cap as usize) * std::mem::size_of::<i64>();
        list.data = unsafe { checked_realloc(list.data as *mut u8, old_size, new_size) as *mut i64 };
    }
    unsafe {
        *list.data.add(list.len as usize) = value;
    }
    list.len += 1;
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_get(list_ptr: i64, index: i64) -> i64 {
    let list = NslList::checked(list_ptr);
    // Support negative indices: -1 is last element, -2 is second to last, etc.
    let actual = if index < 0 { index + list.len } else { index };
    if actual < 0 || actual >= list.len {
        crate::nsl_log!(ERROR, "nsl", "nsl: list index out of bounds (index {}, length {})",
            index, list.len
        );
        std::process::abort();
    }
    unsafe { *list.data.add(actual as usize) }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_len(list_ptr: i64) -> i64 {
    let list = NslList::checked(list_ptr);
    list.len
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_set(list_ptr: i64, index: i64, value: i64) {
    let list = NslList::checked(list_ptr);
    let actual = if index < 0 { index + list.len } else { index };
    if actual < 0 || actual >= list.len {
        crate::nsl_log!(ERROR, "nsl", "nsl: list index out of bounds in assignment (index {}, length {})",
            index, list.len
        );
        std::process::abort();
    }
    unsafe {
        *list.data.add(actual as usize) = value;
    }
    // The reference to what the slot held is not given up: a parameter or a
    // loop name may still be borrowing it.
    if actual < 64 {
        list.tensors &= !(1 << actual);
        list.tuples &= !(1 << actual);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_slice(list_ptr: i64, lo: i64, hi: i64, step_val: i64) -> i64 {
    let list = NslList::checked(list_ptr);
    let len = list.len;
    let step = if step_val == i64::MIN { 1 } else { step_val };

    if step == 0 {
        crate::nsl_log!(ERROR, "nsl", "nsl: slice step cannot be zero");
        std::process::abort();
    }

    let result = nsl_list_new();
    // A copy of a slot the list has a reference for takes one of its own.
    let copy = |i: i64| {
        let value = unsafe { *list.data.add(i as usize) };
        let held = |mask: u64| i < 64 && mask >> i & 1 != 0;
        let at = NslList::from_ptr(result).len;
        nsl_list_push(result, value);
        if at < 64 && held(list.tensors) {
            crate::tensor::nsl_tensor_retain(value);
            NslList::from_ptr(result).tensors |= 1 << at;
        }
        if at < 64 && held(list.tuples) {
            nsl_tuple_retain(value);
            NslList::from_ptr(result).tuples |= 1 << at;
        }
    };

    if step > 0 {
        let mut low = if lo == i64::MIN { 0 } else { lo };
        let mut high = if hi == i64::MIN { len } else { hi };
        if low < 0 { low += len; }
        if high < 0 { high += len; }
        if low < 0 { low = 0; }
        if high > len { high = len; }

        let mut i = low;
        while i < high {
            copy(i);
            i += step;
        }
    } else {
        let mut low = if lo == i64::MIN { len - 1 } else { lo };
        let high = if hi == i64::MIN { -(len + 1) } else { hi };
        let mut adj_high = high;
        if low < 0 { low += len; }
        if adj_high < 0 { adj_high += len; }
        if low >= len { low = len - 1; }

        let mut i = low;
        while i > adj_high {
            if i >= 0 && i < len {
                copy(i);
            }
            i += step;
        }
    }

    result
}

/// Give up one reference to an NslList; the last one frees it and its backing
/// data buffer. Does NOT free the elements — they are owned by whoever stored
/// them.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_free(list_ptr: i64) {
    if list_ptr == 0 {
        return;
    }
    if NslList::from_ptr(list_ptr).shares > 0 {
        NslList::from_ptr(list_ptr).shares -= 1;
        return;
    }
    let list = unsafe { Box::from_raw(list_ptr as *mut NslList) };
    let size = (list.cap as usize) * std::mem::size_of::<i64>();
    unsafe { crate::memory::checked_free(list.data as *mut u8, size); }
    // Box drops here, freeing the NslList struct
}

/// Free a list of tensors that holds its own reference to every element:
/// release each element, then the list. Compiled code calls this only for a
/// list its analysis owns outright (`owned_locals`, `Heap::TensorList`).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_release_tensors(list_ptr: i64) {
    if list_ptr == 0 {
        return;
    }
    let list = NslList::from_ptr(list_ptr);
    for i in 0..list.len as usize {
        crate::tensor::nsl_tensor_free(unsafe { *list.data.add(i) });
    }
    nsl_list_free(list_ptr);
}

/// `xs[i] = v` for a list of [`nsl_list_release_tensors`]: the list takes
/// over the caller's reference to `value` and gives up the one it held to what
/// was there. The new value is stored first, so `xs[i] = xs[i]` is sound.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_replace_tensor(list_ptr: i64, index: i64, value: i64) {
    let old = {
        let list = NslList::from_ptr(list_ptr);
        let actual = if index < 0 { index + list.len } else { index };
        // Out of range: `nsl_list_set` below reports it and aborts.
        (0..list.len).contains(&actual).then(|| unsafe { *list.data.add(actual as usize) })
    };
    nsl_list_set(list_ptr, index, value);
    if let Some(old) = old {
        crate::tensor::nsl_tensor_free(old);
    }
}

/// Record the references a tuple literal took: one bit per slot, for the
/// tensors and for the tuples in it.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tuple_mark(tuple_ptr: i64, tensors: i64, tuples: i64) {
    let tuple = NslList::from_ptr(tuple_ptr);
    tuple.tensors = tensors as u64;
    tuple.tuples = tuples as u64;
}

/// One more holder of a tuple.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tuple_retain(tuple_ptr: i64) {
    if tuple_ptr != 0 {
        NslList::from_ptr(tuple_ptr).shares += 1;
    }
}

/// One holder of a tuple is done with it. The last one also gives up the
/// tuple's references to what is in it.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_tuple_release(tuple_ptr: i64) {
    if tuple_ptr == 0 {
        return;
    }
    let tuple = NslList::from_ptr(tuple_ptr);
    if tuple.shares == 0 {
        for i in 0..tuple.len.min(64) {
            let value = unsafe { *tuple.data.add(i as usize) };
            if tuple.tensors >> i & 1 != 0 {
                crate::tensor::nsl_tensor_free_if_valid(value);
            } else if tuple.tuples >> i & 1 != 0 {
                nsl_tuple_release(value);
            }
        }
    }
    nsl_list_free(tuple_ptr);
}
