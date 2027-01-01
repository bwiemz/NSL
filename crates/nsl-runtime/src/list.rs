use crate::memory::{checked_alloc, checked_realloc};

/// A new list has room for `1 << INITIAL_CAP_BITS` slots, and a push into a
/// full one doubles that.
const INITIAL_CAP_BITS: u32 = 3;

/// What a list starts with, so that indexing anything else stops with a
/// message. No str begins with it (`0xFF` is in no UTF-8 text), and its low
/// half is not a tensor's magic number.
pub(crate) const LIST_MAGIC: u64 = u64::from_le_bytes(*b"\xffNSLIST\xff");

/// A list, or a tuple. A tuple is shared by reference count: compiled code
/// takes a reference for each holder and releases it (`nsl_tuple_retain`,
/// `nsl_tuple_release`), and the tuple holds its own reference to the tensors
/// and tuples a literal put in it (`nsl_tuple_mark`). A list may hold a
/// reference of its own to a tensor or a list in a slot
/// (`nsl_list_push_owned`, `nsl_list_set_owned` for a tensor,
/// `nsl_list_push_shared`, `nsl_list_set_shared` for a list), which it gives up
/// when the slot is written by another such store or when the list is freed. A
/// read that may keep the handle forfeits that reference, so the value leaks and
/// is never freed under it. One that takes a reference of its own
/// (`nsl_list_get_tensor`, `nsl_list_get_shared`, a slice) forfeits nothing.
#[repr(C)]
pub struct NslList {
    magic: u64,
    data: *mut i64,
    pub(crate) len: i64,
    /// References beyond the first. A count that reaches `u32::MAX` stays
    /// there, and the list is never freed.
    shares: u32,
    /// `data` has room for `1 << cap_bits` slots.
    cap_bits: u32,
    /// Of the first 64 slots, those holding a tensor this list has a
    /// reference to.
    tensors: u64,
    /// Likewise for tuples.
    tuples: u64,
    /// The slots holding a tensor or a list this list has a reference of its
    /// own to, and may give up.
    owned: Owned,
}

// Every list and tuple a program holds is one of these. One word more would
// move it to the allocator's next size, 16 bytes more each.
const _: () = assert!(std::mem::size_of::<NslList>() == 56);

/// One bit per slot, in one word. 0 where no bit is set. A word with its low
/// bit set holds those of the first [`INLINE_SLOTS`] above it, so that a list
/// of a few tensors allocates nothing for them. Any other is a `Box<Vec<u64>>`
/// with the bits of every slot, freed by [`Owned::clear`]: not by a `Drop`,
/// which would cost every list that is freed a second look at the word.
struct Owned(u64);

const INLINE_SLOTS: usize = 63;

impl Owned {
    const NONE: Owned = Owned(0);

    #[inline]
    fn is_none(&self) -> bool {
        self.0 == 0
    }

    #[inline]
    fn inline(&self) -> bool {
        self.0 & 1 != 0
    }

    /// The words of a boxed set.
    fn words(&self) -> Option<&Vec<u64>> {
        if self.is_none() || self.inline() {
            return None;
        }
        // SAFETY: any other word than those is the box `set` made.
        Some(unsafe { &*(self.0 as *const Vec<u64>) })
    }

    fn words_mut(&mut self) -> Option<&mut Vec<u64>> {
        if self.is_none() || self.inline() {
            return None;
        }
        // SAFETY: as in `words`, and `self` is borrowed for as long.
        Some(unsafe { &mut *(self.0 as *mut Vec<u64>) })
    }

    /// Forget every bit.
    fn clear(&mut self) {
        if !(self.is_none() || self.inline()) {
            // SAFETY: the box `set` made, which only this word names.
            drop(unsafe { Box::from_raw(self.0 as *mut Vec<u64>) });
        }
        self.0 = 0;
    }

    fn set(&mut self, index: usize) {
        if self.is_none() || self.inline() {
            if index < INLINE_SLOTS {
                self.0 |= 1 | 2 << index;
                return;
            }
            self.0 = Box::into_raw(Box::new(vec![self.0 >> 1])) as u64;
        }
        let words = self.words_mut().expect("boxed just above");
        if index / 64 >= words.len() {
            words.resize(index / 64 + 1, 0);
        }
        words[index / 64] |= 1 << (index % 64);
    }

    fn has(&self, index: usize) -> bool {
        if self.inline() {
            return index < INLINE_SLOTS && self.0 >> (index + 1) & 1 != 0;
        }
        let word = self.words().and_then(|words| words.get(index / 64));
        word.is_some_and(|word| word >> (index % 64) & 1 != 0)
    }

    /// Clear the bit of `index`, and say whether it was set.
    fn take(&mut self, index: usize) -> bool {
        let had = self.has(index);
        if had && self.inline() {
            self.0 &= !(2 << index);
            if self.0 == 1 {
                self.0 = 0;
            }
        } else if had && let Some(words) = self.words_mut() {
            words[index / 64] &= !(1 << (index % 64));
        }
        had
    }
}

// The accessors run for every read and write of every list, so they are inlined
// into their callers, and what only a list that owns something does is kept out
// of line.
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

    // The slots are read through `peek` or `share` and written through
    // `replace_raw`, so that a list knows who may still hold a handle it
    // took out of it.

    /// Every slot, for a reader that is done with what it reads before it
    /// returns: it stores no handle and hands none on.
    #[inline]
    pub(crate) fn peek_all(&self) -> &[i64] {
        // SAFETY: a list holds `len` slots.
        unsafe { std::slice::from_raw_parts(self.data, self.len as usize) }
    }

    /// The slot at `index`, for a reader as [`NslList::peek_all`].
    #[inline]
    pub(crate) fn peek(&self, index: usize) -> i64 {
        assert!(index < self.len as usize);
        // SAFETY: a list holds `len` slots. No slice of them is made for one
        // read: with debug assertions on, making one is checked too, which
        // slowed a loop over an int list by a quarter.
        unsafe { *self.data.add(index) }
    }

    /// The slot at `index`, for any other reader: it may keep the handle, so
    /// the list's own reference to it, if any, is never given up. A new read
    /// starts here until it is shown to keep none.
    #[inline]
    pub(crate) fn share(&mut self, index: usize) -> i64 {
        if !self.owned.is_none() {
            return self.share_marked(index);
        }
        self.peek(index)
    }

    /// [`NslList::share`] in a list that owns something.
    #[cold]
    #[inline(never)]
    fn share_marked(&mut self, index: usize) -> i64 {
        self.unmark(index);
        self.peek(index)
    }

    /// Every slot, for a reader as [`NslList::share`].
    pub(crate) fn share_all(&mut self) -> &[i64] {
        if !self.owned.is_none() {
            self.owned.clear();
        }
        self.peek_all()
    }

    /// Store `value` over the slot at `index`, which is in range. Returns what
    /// was there if the list had a reference of its own to it, for the caller
    /// to give up or to leave.
    #[inline]
    fn replace_raw(&mut self, index: usize, value: i64) -> Option<i64> {
        if !self.owned.is_none() {
            return self.replace_marked(index, value);
        }
        assert!(index < self.len as usize);
        // SAFETY: a list holds `len` slots.
        unsafe { *self.data.add(index) = value };
        None
    }

    /// [`NslList::replace_raw`] in a list that owns something.
    #[cold]
    #[inline(never)]
    fn replace_marked(&mut self, index: usize, value: i64) -> Option<i64> {
        let old = self.unmark(index).then(|| self.peek(index));
        assert!(index < self.len as usize);
        // SAFETY: a list holds `len` slots.
        unsafe { *self.data.add(index) = value };
        old
    }

    fn mark(&mut self, index: usize) {
        self.owned.set(index);
    }

    #[inline]
    fn unmark(&mut self, index: usize) -> bool {
        self.owned.take(index)
    }

    fn marked(&self, index: usize) -> bool {
        self.owned.has(index)
    }

    /// The slot `index` names, a negative one counting from the end. `what`
    /// is for the message when there is none.
    #[inline(always)]
    fn slot(&self, index: i64, what: &str) -> usize {
        // No overflow: a negative `index` and a length have opposite signs.
        let actual = if index < 0 { index.wrapping_add(self.len) } else { index };
        // One comparison: an `actual` still negative is above every length.
        if actual as u64 >= self.len as u64 {
            out_of_bounds(what, index, self.len);
        }
        actual as usize
    }

    /// The bytes `data` has room for.
    fn data_bytes(&self) -> usize {
        (1usize << self.cap_bits) * std::mem::size_of::<i64>()
    }

    /// `replace_raw` for a store by the program.
    #[inline]
    fn store(&mut self, index: usize, value: i64) -> Option<i64> {
        // The reference a tuple literal took on what was there is not given
        // up: a parameter or a loop name may still be borrowing it.
        if index < 64 {
            self.tensors &= !(1 << index);
            self.tuples &= !(1 << index);
        }
        self.replace_raw(index, value)
    }
}

/// Whether `value` is a list, or a tuple.
#[inline]
fn is_list(value: i64) -> bool {
    crate::value::magic_of(value) == Some(LIST_MAGIC)
}

/// Take, and give up, a reference for a slot to what is in it: a list, or a
/// tensor.
fn retain_slot(value: i64) {
    if is_list(value) { nsl_tuple_retain(value) } else { crate::tensor::nsl_tensor_retain(value) }
}

fn release_slot(value: i64) {
    if is_list(value) { nsl_list_free(value) } else { crate::tensor::release_held(value) }
}

/// Store `value`, to which the caller took a reference for the list, over the
/// slot at `index`, and give up the one the list had to what was there: last,
/// so that `xs[i] = xs[i]` is sound.
fn store_held(list: &mut NslList, index: usize, value: i64) {
    let old = list.store(index, value);
    list.mark(index);
    if let Some(old) = old {
        release_slot(old);
    }
}

/// Kept out of line, so that the message does not stop
/// [`NslList::slot`] being inlined.
#[cold]
#[inline(never)]
fn out_of_bounds(what: &str, index: i64, len: i64) -> ! {
    crate::nsl_log!(ERROR, "nsl", "nsl: list index out of bounds{} (index {}, length {})",
        what, index, len
    );
    std::process::abort();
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
        data: checked_alloc((1 << INITIAL_CAP_BITS) * std::mem::size_of::<i64>()) as *mut i64,
        len: 0,
        shares: 0,
        cap_bits: INITIAL_CAP_BITS,
        tensors: 0,
        tuples: 0,
        owned: Owned::NONE,
    });
    Box::into_raw(list) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_push(list_ptr: i64, value: i64) {
    let list = NslList::checked(list_ptr);
    if list.len as usize >= 1 << list.cap_bits {
        let old_size = list.data_bytes();
        list.cap_bits += 1;
        let new_size = list.data_bytes();
        list.data = unsafe { checked_realloc(list.data as *mut u8, old_size, new_size) as *mut i64 };
    }
    unsafe {
        *list.data.add(list.len as usize) = value;
    }
    list.len += 1;
}

/// [`nsl_list_push`], where the caller hands the list a reference it took for
/// it to the tensor `value`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_push_owned(list_ptr: i64, value: i64) {
    nsl_list_push(list_ptr, value);
    let list = NslList::from_ptr(list_ptr);
    list.mark(list.len as usize - 1);
}

/// [`nsl_list_push`] of a value that a name may go on to release: the list
/// takes a reference of its own to it, if it is a list.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_push_shared(list_ptr: i64, value: i64) {
    nsl_list_push(list_ptr, value);
    if is_list(value) {
        nsl_tuple_retain(value);
        let list = NslList::from_ptr(list_ptr);
        list.mark(list.len as usize - 1);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_get(list_ptr: i64, index: i64) -> i64 {
    let list = NslList::checked(list_ptr);
    // Support negative indices: -1 is last element, -2 is second to last, etc.
    let actual = list.slot(index, "");
    list.share(actual)
}

/// `xs[i]`, a tensor, with a reference for the reader, which gives it up when
/// it is done. The list keeps its own, so it can still give that one up.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_get_tensor(list_ptr: i64, index: i64) -> i64 {
    let list = NslList::checked(list_ptr);
    let value = list.peek(list.slot(index, ""));
    crate::tensor::nsl_tensor_retain(value);
    value
}

/// `name = xs[i]`, where the name takes a reference of its own to the list in
/// the slot and gives it up with [`nsl_list_release`]. The slot keeps its own.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_get_shared(list_ptr: i64, index: i64) -> i64 {
    let list = NslList::checked(list_ptr);
    let value = list.peek(list.slot(index, ""));
    if is_list(value) {
        nsl_tuple_retain(value);
    }
    value
}

/// The first `count` slots of a list as they are now, for a loop over `zip` or
/// `enumerate` to walk while the list may be written. As in the pairs those
/// make, the copy has no reference to what it holds, and the list keeps none of
/// what was copied that it may give up: `nsl_list_free` frees the copy alone.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_snapshot(list_ptr: i64, count: i64) -> i64 {
    let list = NslList::checked(list_ptr);
    let result = nsl_list_new();
    for i in 0..count.min(list.len) {
        nsl_list_push(result, list.share(i as usize));
    }
    result
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_len(list_ptr: i64) -> i64 {
    let list = NslList::checked(list_ptr);
    list.len
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_set(list_ptr: i64, index: i64, value: i64) {
    let list = NslList::checked(list_ptr);
    let actual = list.slot(index, " in assignment");
    // A reference the list had to what was there is left: the new value is not
    // one it may release, and nothing says the old one is done with.
    list.store(actual, value);
}

/// [`nsl_list_set`], where the caller hands the list a reference it took for it
/// to the tensor `value`. The list gives up the one it had to what was there.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_set_owned(list_ptr: i64, index: i64, value: i64) {
    let list = NslList::checked(list_ptr);
    let actual = list.slot(index, " in assignment");
    store_held(list, actual, value);
}

/// `xs[i] = v` as [`nsl_list_push_shared`] appends: a list is stored with a
/// reference of the list's own, anything else as [`nsl_list_set`] stores it.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_set_shared(list_ptr: i64, index: i64, value: i64) {
    if !is_list(value) {
        return nsl_list_set(list_ptr, index, value);
    }
    let list = NslList::checked(list_ptr);
    let actual = list.slot(index, " in assignment");
    nsl_tuple_retain(value);
    store_held(list, actual, value);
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
        let value = list.peek(i as usize);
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
        if list.marked(i as usize) {
            retain_slot(value);
            NslList::from_ptr(result).mark(at as usize);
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
/// data buffer, and gives up the references of its own it still has to the
/// tensors and lists in it. Every other element is owned by whoever stored it.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_free(list_ptr: i64) {
    if list_ptr == 0 {
        return;
    }
    let shares = NslList::from_ptr(list_ptr).shares;
    if shares > 0 {
        if shares < u32::MAX {
            NslList::from_ptr(list_ptr).shares = shares - 1;
        }
        return;
    }
    let mut list = unsafe { Box::from_raw(list_ptr as *mut NslList) };
    if !list.owned.is_none() {
        release_owned(&mut list);
    }
    let size = list.data_bytes();
    unsafe { crate::memory::checked_free(list.data as *mut u8, size); }
    // Box drops here, freeing the NslList struct
}

/// [`nsl_list_free`] of a list whose strs nothing else holds, as `split`
/// makes: they are freed with it. While something else shares the list, they
/// stay with it.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_free_strs(list_ptr: i64) {
    if list_ptr == 0 {
        return;
    }
    let list = NslList::from_ptr(list_ptr);
    if list.shares == 0 {
        for &text in list.peek_all() {
            crate::string::nsl_string_free(text);
        }
    }
    nsl_list_free(list_ptr);
}

/// Give up the references of its own a list that is being freed has.
#[cold]
#[inline(never)]
fn release_owned(list: &mut NslList) {
    for (i, &value) in list.peek_all().iter().enumerate() {
        if list.marked(i) {
            release_slot(value);
        }
    }
    list.owned.clear();
}

/// [`nsl_list_free`] for a name's slot, which may have been filled by a read
/// of a slot that holds no list: anything else is left alone.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_release(value: i64) {
    if is_list(value) {
        nsl_list_free(value);
    }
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
    for &value in list.share_all() {
        crate::tensor::nsl_tensor_free(value);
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
        (0..list.len).contains(&actual).then(|| list.peek(actual as usize))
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
        let tuple = NslList::from_ptr(tuple_ptr);
        tuple.shares = tuple.shares.saturating_add(1);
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
            let value = tuple.peek(i as usize);
            if tuple.tensors >> i & 1 != 0 {
                crate::tensor::nsl_tensor_free_if_valid(value);
            } else if tuple.tuples >> i & 1 != 0 {
                nsl_tuple_release(value);
            }
        }
    }
    nsl_list_free(tuple_ptr);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{NslTensor, nsl_tensor_free, nsl_tensor_retain};
    use std::sync::atomic::Ordering;

    /// A tensor with a reference for the test and `extra` more, for a list to
    /// be given. Counting what is left says what was released.
    fn tensor(extra: i64) -> i64 {
        let tensor = crate::cpu::create_tensor_with_shape_rs(&[4]);
        for _ in 0..extra {
            nsl_tensor_retain(tensor);
        }
        tensor
    }

    fn refs(tensor: i64) -> i64 {
        NslTensor::from_ptr(tensor).refcount.load(Ordering::SeqCst)
    }

    fn give_back(tensors: &[i64]) {
        for &tensor in tensors {
            nsl_tensor_free(tensor);
        }
    }

    #[test]
    fn strs_are_freed_with_a_list_that_nothing_else_holds() {
        use crate::memory::stats;
        let (text, sep) = (c"ab,c", c",");
        stats::reset();
        let list = crate::string::nsl_str_split(text.as_ptr() as i64, sep.as_ptr() as i64);
        // Shared, the list and its strs stay for the other holder.
        NslList::from_ptr(list).shares = 1;
        nsl_list_free_strs(list);
        let parts: Vec<_> = NslList::from_ptr(list)
            .peek_all()
            .iter()
            // SAFETY: each slot holds a str the split made.
            .map(|&part| unsafe { std::ffi::CStr::from_ptr(part as *const std::ffi::c_char) })
            .collect();
        assert_eq!(parts, [c"ab", c"c"]);
        nsl_list_free_strs(list);
        assert_eq!(stats::alloc_bytes(), stats::free_bytes());
    }

    #[test]
    fn an_owned_slot_is_released_once_when_replaced_and_when_the_list_is_freed() {
        let (a, b) = (tensor(1), tensor(2));
        let list = nsl_list_new();
        nsl_list_push_owned(list, a);
        nsl_list_set_owned(list, -1, b);
        assert_eq!((refs(a), refs(b)), (1, 3));
        // The same tensor again, with a second reference of the list's.
        nsl_list_set_owned(list, 0, b);
        assert_eq!(refs(b), 2);
        nsl_list_free(list);
        assert_eq!((refs(a), refs(b)), (1, 1));
        give_back(&[a, b]);
    }

    #[test]
    fn a_read_that_may_keep_the_handle_forfeits_it_and_the_others_do_not() {
        let (a, b, c) = (tensor(1), tensor(1), tensor(1));
        let list = nsl_list_new();
        for t in [a, b, c] {
            nsl_list_push_owned(list, t);
        }
        assert_eq!(nsl_list_get_tensor(list, 0), a);
        assert_eq!(refs(a), 3);
        nsl_tensor_free(a);
        assert_eq!(NslList::from_ptr(list).peek(1), b);
        assert_eq!(nsl_list_get(list, 2), c);
        nsl_list_free(list);
        assert_eq!((refs(a), refs(b), refs(c)), (1, 1, 2));
        give_back(&[a, b, c, c]);
    }

    #[test]
    fn a_reader_of_every_slot_forfeits_them_all() {
        let (a, b) = (tensor(1), tensor(1));
        let list = nsl_list_new();
        nsl_list_push_owned(list, a);
        nsl_list_push_owned(list, b);
        assert_eq!(NslList::from_ptr(list).share_all(), [a, b]);
        nsl_list_free(list);
        assert_eq!((refs(a), refs(b)), (2, 2));
        give_back(&[a, a, b, b]);
    }

    #[test]
    fn a_plain_store_leaves_both_the_old_value_and_the_new_one() {
        let (a, b) = (tensor(1), tensor(1));
        let list = nsl_list_new();
        nsl_list_push_owned(list, a);
        nsl_list_set(list, 0, b);
        assert_eq!((refs(a), refs(b)), (2, 2));
        nsl_list_free(list);
        assert_eq!((refs(a), refs(b)), (2, 2));
        give_back(&[a, a, b, b]);
    }

    #[test]
    fn a_slice_takes_references_of_its_own_to_the_owned_slots() {
        let tensors: Vec<i64> = (0..70).map(|_| tensor(1)).collect();
        let plain = tensor(0);
        let list = nsl_list_new();
        for &t in &tensors {
            nsl_list_push_owned(list, t);
        }
        nsl_list_push(list, plain);
        let slice = nsl_list_slice(list, 1, i64::MIN, i64::MIN);
        assert!(tensors[1..].iter().all(|&t| refs(t) == 3));
        assert_eq!((refs(tensors[0]), refs(plain)), (2, 1));
        nsl_list_free(list);
        assert!(tensors[1..].iter().all(|&t| refs(t) == 2));
        nsl_list_free(slice);
        assert!(tensors.iter().all(|&t| refs(t) == 1));
        assert_eq!(refs(plain), 1);
        give_back(&tensors);
        nsl_tensor_free(plain);
    }

    #[test]
    fn owned_slots_past_the_first_word_keep_those_before() {
        // In the word itself, then in a box, then back to none.
        let mut owned = Owned::NONE;
        for index in [0, 62] {
            owned.set(index);
        }
        assert!(owned.inline() && owned.has(0) && owned.has(62) && !owned.has(63));
        owned.set(63);
        owned.set(200);
        assert!(!owned.inline() && !owned.is_none());
        for index in [0, 62, 63, 200] {
            assert!(owned.take(index), "{index}");
            assert!(!owned.take(index), "{index}");
        }
        assert!(!owned.has(1) && !owned.has(1000));
        owned.clear();
        assert!(owned.is_none() && !owned.has(200));
        let mut inline = Owned::NONE;
        inline.set(5);
        assert!(inline.take(5) && inline.is_none());
    }

    #[test]
    fn a_list_grows_past_its_first_room_and_keeps_its_slots() {
        let list = nsl_list_new();
        for i in 0..1000 {
            nsl_list_push(list, i);
        }
        assert_eq!(NslList::from_ptr(list).peek_all(), (0..1000).collect::<Vec<i64>>());
        assert_eq!((nsl_list_get(list, -1000), nsl_list_get(list, -1)), (0, 999));
        nsl_list_free(list);
    }

    #[test]
    fn a_share_count_that_fills_stays_full_and_keeps_the_list() {
        let list = nsl_list_new();
        NslList::from_ptr(list).shares = u32::MAX - 1;
        nsl_tuple_retain(list);
        nsl_tuple_retain(list);
        nsl_tuple_release(list);
        nsl_list_free(list);
        assert_eq!(NslList::from_ptr(list).shares, u32::MAX);
        NslList::from_ptr(list).shares = 0;
        nsl_list_free(list);
    }

    /// The references to `list` beyond the first.
    fn shares(list: i64) -> u32 {
        NslList::from_ptr(list).shares
    }

    /// A list holding `value`, for a list of lists to be given.
    fn inner(value: i64) -> i64 {
        let list = nsl_list_new();
        nsl_list_push(list, value);
        list
    }

    #[test]
    fn a_shared_slot_holds_one_reference_until_it_is_replaced_or_the_list_is_freed() {
        let (a, b, outer) = (inner(1), inner(2), nsl_list_new());
        nsl_list_push_shared(outer, a);
        nsl_list_push_shared(outer, a);
        assert_eq!(shares(a), 2);
        nsl_list_set_shared(outer, 0, b);
        assert_eq!((shares(a), shares(b)), (1, 1));
        // Over itself, where the slot holds the only reference to `b`: the new
        // one comes before the old one goes, or `b` is freed in between.
        nsl_list_release(b);
        assert_eq!(shares(b), 0);
        nsl_list_set_shared(outer, -2, b);
        assert_eq!((shares(b), nsl_list_get(b, 0)), (0, 2));
        // The outer list takes `b` with it, and leaves this test's `a`.
        nsl_list_free(outer);
        assert_eq!((shares(a), nsl_list_get(a, 0)), (0, 1));
        nsl_list_release(a);
    }

    #[test]
    fn a_counted_read_keeps_the_list_and_the_slot_and_a_plain_one_forfeits_the_slot() {
        let (a, b, outer) = (inner(1), inner(2), nsl_list_new());
        nsl_list_push_shared(outer, a);
        nsl_list_push_shared(outer, b);
        assert_eq!(nsl_list_get_shared(outer, 0), a);
        assert_eq!(nsl_list_get(outer, 1), b);
        assert_eq!((shares(a), shares(b)), (2, 1));
        // The slot gives up its own reference to `a`, and leaves the one to `b`.
        nsl_list_set_shared(outer, 0, b);
        assert_eq!((shares(a), shares(b)), (1, 2));
        nsl_list_set_shared(outer, 1, a);
        assert_eq!((shares(a), shares(b)), (2, 2));
        nsl_list_free(outer);
        assert_eq!((shares(a), shares(b)), (1, 1));
        for list in [a, a, b, b] {
            nsl_list_release(list);
        }
    }

    #[test]
    fn a_plain_store_over_a_shared_slot_leaves_its_reference() {
        let (a, b, outer) = (inner(1), inner(2), nsl_list_new());
        nsl_list_push_shared(outer, a);
        nsl_list_set(outer, 0, b);
        nsl_list_free(outer);
        assert_eq!((shares(a), shares(b)), (1, 0));
        for list in [a, a, b] {
            nsl_list_release(list);
        }
    }

    #[test]
    fn what_is_no_list_is_stored_read_and_released_as_it_is() {
        let (a, outer, tensor) = (inner(1), nsl_list_new(), tensor(0));
        nsl_list_push_shared(outer, 7);
        nsl_list_push_shared(outer, 0);
        nsl_list_push_shared(outer, a);
        nsl_list_set_shared(outer, 2, 9);
        nsl_list_set_shared(outer, 1, tensor);
        assert_eq!(NslList::from_ptr(outer).peek_all(), [7, tensor, 9]);
        assert_eq!(nsl_list_get_shared(outer, 0), 7);
        assert_eq!((nsl_list_get_shared(outer, 1), refs(tensor)), (tensor, 1));
        nsl_list_release(7);
        nsl_list_release(0);
        nsl_list_release(tensor);
        assert_eq!(refs(tensor), 1);
        nsl_list_free(outer);
        // A plain store leaves the list's reference to what was there.
        assert_eq!((shares(a), refs(tensor)), (1, 1));
        nsl_list_release(a);
        nsl_list_release(a);
        nsl_tensor_free(tensor);
    }

    #[test]
    fn a_slice_takes_references_of_its_own_to_the_shared_slots() {
        let lists: Vec<i64> = (0..70).map(inner).collect();
        let outer = nsl_list_new();
        for &list in &lists {
            nsl_list_push_shared(outer, list);
        }
        let slice = nsl_list_slice(outer, 1, i64::MIN, i64::MIN);
        assert!(lists[1..].iter().all(|&list| shares(list) == 2));
        assert_eq!(shares(lists[0]), 1);
        nsl_list_free(outer);
        assert!(lists[1..].iter().all(|&list| shares(list) == 1));
        nsl_list_free(slice);
        assert!(lists.iter().all(|&list| shares(list) == 0));
        assert!(lists.iter().enumerate().all(|(i, &list)| nsl_list_get(list, 0) == i as i64));
        lists.iter().for_each(|&list| nsl_list_release(list));
    }

    #[test]
    fn a_snapshot_keeps_what_was_there_and_the_list_gives_none_of_it_up() {
        let (a, b, c) = (tensor(1), tensor(1), tensor(1));
        let list = nsl_list_new();
        nsl_list_push_owned(list, a);
        nsl_list_push_owned(list, b);
        let copy = nsl_list_snapshot(list, 1);
        nsl_list_set(list, 0, c);
        nsl_list_push(list, c);
        assert_eq!(NslList::from_ptr(copy).peek_all(), [a]);
        // The copied slot's reference is forfeited, the other's is not.
        nsl_list_set_owned(list, 1, c);
        assert_eq!((refs(a), refs(b)), (2, 1));
        nsl_list_free(copy);
        assert_eq!(refs(a), 2);
        nsl_list_free(list);
        give_back(&[a, a, b, c]);
    }

    #[test]
    fn a_shared_list_releases_only_with_its_last_reference() {
        let a = tensor(1);
        let list = nsl_list_new();
        nsl_list_push_owned(list, a);
        nsl_tuple_retain(list);
        nsl_list_free(list);
        assert_eq!(refs(a), 2);
        nsl_list_free(list);
        assert_eq!(refs(a), 1);
        nsl_tensor_free(a);
    }
}
