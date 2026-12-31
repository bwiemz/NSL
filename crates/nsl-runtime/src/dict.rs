//! String-keyed dictionaries. Iteration follows insertion order, and
//! assigning to an existing key keeps its place.
//!
//! A dict counts no reference to its values, except to a tensor stored with
//! [`nsl_dict_set_owned`]: that one it releases when the value is replaced or
//! the dict is freed. A read that hands the value out ([`nsl_dict_get_str`])
//! gives that reference up for good, so what reaches the tensor keeps it
//! alive, or it leaks.
//!
//! The keys are strs, which count no references: [`nsl_dict_keys`] hands out
//! their addresses, so a dict whose keys were listed for a loop is freed
//! without them ([`nsl_dict_free_keep_keys`]).

use std::ffi::CStr;
use std::os::raw::c_char;

use entry::Entry;

use crate::list::{nsl_list_new, nsl_list_push};

/// A module of its own, so that every read of a value says which kind it is.
mod entry {
    use std::ffi::CString;

    /// Set in [`Entry::tagged`] when the dict has a reference of its own to
    /// the value, a tensor. A field for it would grow every entry.
    pub(super) const OWNED: u64 = 1 << 63;

    fn tag(owned: bool) -> u64 {
        if owned { OWNED } else { 0 }
    }

    pub(super) struct Entry {
        /// The key's hash, which leaves [`OWNED`] clear, and that bit.
        tagged: u64,
        /// `nsl_dict_keys` hands out this buffer's address; growing `entries`
        /// does not move it.
        pub(super) key: CString,
        value: i64,
    }

    impl Entry {
        pub(super) fn new(hash: u64, key: CString, value: i64, owned: bool) -> Self {
            Entry { tagged: hash | tag(owned), key, value }
        }

        #[inline]
        pub(super) fn hash(&self) -> u64 {
            self.tagged & !OWNED
        }

        /// The value, to look at: the dict keeps its reference, so nothing of
        /// it may be kept past the dict's next change.
        #[inline]
        pub(super) fn peek(&self) -> i64 {
            self.value
        }

        /// The value, to keep: the dict will not release it.
        #[inline]
        pub(super) fn share(&mut self) -> i64 {
            self.tagged &= !OWNED;
            self.value
        }

        /// The value, when the dict has a reference to it to give up.
        #[inline]
        pub(super) fn held(&self) -> Option<i64> {
            (self.tagged & OWNED != 0).then_some(self.value)
        }

        /// Store `value`, and give back the reference the dict had to what it
        /// replaces, for the caller to release.
        #[inline]
        pub(super) fn replace(&mut self, value: i64, owned: bool) -> Option<i64> {
            let old = self.held();
            self.tagged = self.hash() | tag(owned);
            self.value = value;
            old
        }
    }
}

/// What a dict starts with, so that a read by name of anything else stops.
/// No str begins with it: `0xFF` is in no UTF-8 text.
pub(crate) const DICT_MAGIC: u64 = u64::from_le_bytes(*b"\xffNSDICT\xff");

#[derive(Default)]
#[repr(C)]
struct NslDict {
    magic: u64,
    entries: Vec<Entry>,
    /// Open-addressed table of positions in `entries` plus one; 0 is empty.
    /// The length is zero or a power of two, and at most 3/4 is in use.
    slots: Vec<u32>,
}

/// FNV-1a, without the bit an entry keeps for itself.
fn hash(key: &[u8]) -> u64 {
    let h = key.iter().fold(14695981039346656037, |h, &b| (h ^ b as u64).wrapping_mul(1099511628211));
    h & !entry::OWNED
}

impl NslDict {
    fn from_ptr(ptr: i64) -> &'static mut NslDict {
        unsafe { &mut *(ptr as *mut NslDict) }
    }

    // The lookup and the store are inlined into the entry points: a program
    // runs them for every `d[k]`.
    #[inline]
    fn find(&self, hash: u64, key: &[u8]) -> Option<usize> {
        let mask = self.slots.len().checked_sub(1)?;
        let mut at = hash as usize & mask;
        while let Some(i) = (self.slots[at] as usize).checked_sub(1) {
            let entry = &self.entries[i];
            if entry.hash() == hash && entry.key.as_bytes() == key {
                return Some(i);
            }
            at = (at + 1) & mask;
        }
        None
    }

    /// Store `value` under `key`, and give back the reference the dict had to
    /// what it replaces.
    #[inline]
    fn set(&mut self, key: &CStr, value: i64, owned: bool) -> Option<i64> {
        let hash = hash(key.to_bytes());
        if let Some(i) = self.find(hash, key.to_bytes()) {
            return self.entries[i].replace(value, owned);
        }
        self.entries.push(Entry::new(hash, key.to_owned(), value, owned));
        if self.entries.len() * 4 > self.slots.len() * 3 {
            self.slots = vec![0; (self.slots.len() * 2).max(8)];
            for i in 0..self.entries.len() {
                self.place(i);
            }
        } else {
            self.place(self.entries.len() - 1);
        }
        None
    }

    /// Record `entries[i]` in the first free slot of its probe sequence.
    fn place(&mut self, i: usize) {
        let mask = self.slots.len() - 1;
        let mut at = self.entries[i].hash() as usize & mask;
        while self.slots[at] != 0 {
            at = (at + 1) & mask;
        }
        self.slots[at] = i as u32 + 1;
    }

    #[inline]
    fn position(&self, key: &CStr) -> Option<usize> {
        self.find(hash(key.to_bytes()), key.to_bytes())
    }
}

/// Whether the bytes at `ptr` are those of `word`, reading none after the
/// first that differs: `word` holds no zero byte, so on a str this stops
/// within it.
fn starts_with(ptr: i64, word: u64) -> bool {
    // SAFETY: `ptr` is a str or a container; see above.
    word.to_le_bytes()
        .iter()
        .enumerate()
        .all(|(i, &byte)| unsafe { *(ptr as *const u8).add(i) } == byte)
}

/// Whether `value`, a pointer, is a dict, a list or a tensor rather than a str.
/// A str may well begin with a tensor's four magic bytes, so the guard after
/// them is compared too.
fn is_container(value: i64) -> bool {
    let tensor = u64::from(crate::tensor::TENSOR_GUARD) << 32
        | u64::from(crate::tensor::TENSOR_MAGIC);
    [DICT_MAGIC, crate::list::LIST_MAGIC, tensor]
        .into_iter()
        .any(|word| starts_with(value, word))
}

/// `key` as a str. The compiler refuses any other key type it can see; one it
/// could not is stopped here when it is no pointer (an int, a float) or one of
/// the runtime's containers, rather than read as text.
fn key_of(key: i64) -> &'static CStr {
    if !crate::value::is_address(key) || is_container(key) {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            "nsl: a dict key must be a str, and this one is not. The compiler did not know its \
             type; annotate the parameter it comes from",
        );
    }
    // SAFETY: a str is a NUL-terminated string.
    unsafe { CStr::from_ptr(key as *const c_char) }
}

/// `ptr` as a dict, for what compiled code calls on a value it may not have
/// known the type of: anything else stops with a message.
fn checked(ptr: i64, what: &str) -> &'static mut NslDict {
    if crate::value::magic_of(ptr) != Some(DICT_MAGIC) {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "nsl: cannot {what} this value: it is not a dict. The compiler did not know its \
                 type; annotate the parameter it comes from"
            ),
        );
    }
    NslDict::from_ptr(ptr)
}

/// Every `(key, value slot)` of a dict, in insertion order, to look at (see
/// [`Entry::peek`]).
pub(crate) fn entries(dict_ptr: i64) -> impl Iterator<Item = (&'static CStr, i64)> {
    NslDict::from_ptr(dict_ptr).entries.iter().map(|e| (e.key.as_c_str(), e.peek()))
}

/// The value under `key`, to look at (see [`Entry::peek`]).
pub(crate) fn peek(dict_ptr: i64, key: &CStr) -> Option<i64> {
    let dict = NslDict::from_ptr(dict_ptr);
    dict.position(key).map(|i| dict.entries[i].peek())
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_new() -> i64 {
    Box::into_raw(Box::new(NslDict { magic: DICT_MAGIC, ..NslDict::default() })) as i64
}

/// Stores a value the dict counts no reference to. One it had to the value
/// this replaces is left, to leak.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_set_str(dict_ptr: i64, key: i64, value: i64) {
    checked(dict_ptr, "store into").set(key_of(key), value, false);
}

/// [`nsl_dict_set_str`] of a tensor the caller has given the dict a reference
/// to. The one the dict had to the replaced value is released once the new
/// value is stored: they may be one tensor, with a reference from each store.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_set_owned(dict_ptr: i64, key: i64, value: i64) {
    if let Some(old) = checked(dict_ptr, "store into").set(key_of(key), value, true) {
        crate::tensor::release_held(old);
    }
}

/// The entry under `key` in the dict at `dict_ptr`, for a read by name.
#[inline(always)]
fn read_by_name(dict_ptr: i64, key: i64) -> &'static mut Entry {
    let key = key_of(key);
    // The compiler reads by name what it cannot type, so this may be a
    // tensor or a struct.
    if crate::value::magic_of(dict_ptr) != Some(DICT_MAGIC) {
        not_a_dict(key);
    }
    let dict = NslDict::from_ptr(dict_ptr);
    let Some(i) = dict.position(key) else {
        no_such_key(key);
    };
    &mut dict.entries[i]
}

#[cold]
#[inline(never)]
fn not_a_dict(key: &CStr) -> ! {
    crate::fatal::die(
        crate::fatal::Fatal::Unsupported,
        &format!(
            "nsl: cannot read `{}` of this value: it is not a dict. The compiler did not \
             know its type; annotate the parameter it comes from",
            key.to_string_lossy()
        ),
    )
}

#[cold]
#[inline(never)]
fn no_such_key(key: &CStr) -> ! {
    crate::nsl_log!(ERROR, "nsl", "nsl: key not found in dict: '{}'", key.to_str().unwrap_or("?"));
    std::process::abort();
}

/// The value under `key`, which the dict will no longer release.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_get_str(dict_ptr: i64, key: i64) -> i64 {
    read_by_name(dict_ptr, key).share()
}

/// The value under `key` for compiled code that copies or computes with it at
/// once and keeps nothing of it, so the dict keeps its reference.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_peek_str(dict_ptr: i64, key: i64) -> i64 {
    read_by_name(dict_ptr, key).peek()
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_len(dict_ptr: i64) -> i64 {
    checked(dict_ptr, "take the length of").entries.len() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_contains(dict_ptr: i64, key: i64) -> i8 {
    checked(dict_ptr, "look for a key in").position(key_of(key)).is_some() as i8
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_keys(dict_ptr: i64) -> i64 {
    let result = nsl_list_new();
    for entry in &checked(dict_ptr, "list the keys of").entries {
        nsl_list_push(result, entry.key.as_ptr() as i64);
    }
    result
}

/// Frees the dict and its keys, and releases the references it has to values
/// ([`nsl_dict_set_owned`]). The other values belong to the caller, as with
/// `nsl_list_free`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_free(dict_ptr: i64) {
    if dict_ptr == 0 {
        return;
    }
    let dict = unsafe { Box::from_raw(dict_ptr as *mut NslDict) };
    for value in dict.entries.iter().filter_map(Entry::held) {
        crate::tensor::release_held(value);
    }
}

/// [`nsl_dict_free`] for a dict that a `for` or a comprehension walks: every
/// key stays allocated, for good. The loop variable is the address of one (see
/// [`nsl_dict_keys`]), and it may still be in a name or a container.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_free_keep_keys(dict_ptr: i64) {
    if dict_ptr == 0 {
        return;
    }
    let dict = unsafe { Box::from_raw(dict_ptr as *mut NslDict) };
    for entry in dict.entries {
        if let Some(value) = entry.held() {
            crate::tensor::release_held(value);
        }
        std::mem::forget(entry.key);
    }
}

/// Frees a dict whose every value is a tensor it alone holds, releasing each
/// once: `share` leaves [`nsl_dict_free`] none to release again.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_free_tensor_values(dict_ptr: i64) {
    if dict_ptr != 0 {
        for entry in &mut NslDict::from_ptr(dict_ptr).entries {
            crate::tensor::nsl_tensor_free(entry.share());
        }
    }
    nsl_dict_free(dict_ptr);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{NslTensor, nsl_tensor_free, nsl_tensor_retain};
    use std::ffi::CString;
    use std::sync::atomic::Ordering;

    #[test]
    fn keys_keep_insertion_order_through_growth_and_overwrites() {
        let dict = nsl_dict_new();
        let keys: Vec<CString> = (0..1000).map(|i| CString::new(format!("k{}", i * 7919 % 1000)).unwrap()).collect();
        assert_eq!(nsl_dict_contains(dict, keys[0].as_ptr() as i64), 0);
        for (i, key) in keys.iter().enumerate() {
            nsl_dict_set_str(dict, key.as_ptr() as i64, i as i64);
        }
        nsl_dict_set_str(dict, keys[3].as_ptr() as i64, -1);
        assert_eq!(nsl_dict_len(dict), 1000);
        for (i, ((key, value), want)) in entries(dict).zip(&keys).enumerate() {
            assert_eq!(key, want.as_c_str());
            assert_eq!(value, if i == 3 { -1 } else { i as i64 });
            assert_eq!(nsl_dict_get_str(dict, want.as_ptr() as i64), value);
        }
        nsl_dict_free(dict);
    }

    /// A tensor with a reference for the test and `extra` more, for a dict to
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

    fn key(name: &CStr) -> i64 {
        name.as_ptr() as i64
    }

    #[test]
    fn an_owned_value_is_released_once_when_replaced_and_when_the_dict_is_freed() {
        let (a, b) = (tensor(1), tensor(2));
        let dict = nsl_dict_new();
        nsl_dict_set_owned(dict, key(c"k"), a);
        assert_eq!(refs(a), 2, "storing a first value releases nothing");
        nsl_dict_set_owned(dict, key(c"k"), b);
        assert_eq!((refs(a), refs(b)), (1, 3));
        // The same tensor again, with a second reference of the dict's.
        nsl_dict_set_owned(dict, key(c"k"), b);
        assert_eq!(refs(b), 2);
        nsl_dict_free(dict);
        assert_eq!((refs(a), refs(b)), (1, 1));
        nsl_tensor_free(a);
        nsl_tensor_free(b);
    }

    #[test]
    fn a_read_that_hands_the_value_out_forfeits_it_and_a_look_does_not() {
        let (a, b) = (tensor(1), tensor(1));
        let dict = nsl_dict_new();
        nsl_dict_set_owned(dict, key(c"looked"), a);
        nsl_dict_set_owned(dict, key(c"taken"), b);
        assert_eq!(nsl_dict_peek_str(dict, key(c"looked")), a);
        assert_eq!(nsl_dict_get_str(dict, key(c"taken")), b);
        nsl_dict_set_str(dict, key(c"taken"), 0);
        nsl_dict_free(dict);
        assert_eq!((refs(a), refs(b)), (1, 2));
        for t in [a, b, b] {
            nsl_tensor_free(t);
        }
    }

    #[test]
    fn a_value_stored_without_a_reference_is_left_alone() {
        let (a, b) = (tensor(1), tensor(1));
        let dict = nsl_dict_new();
        nsl_dict_set_str(dict, key(c"k"), a);
        nsl_dict_set_owned(dict, key(c"k"), b);
        assert_eq!(refs(a), 2, "the dict had no reference to it");
        // Over an owned value, the dict's reference to it is left.
        nsl_dict_set_str(dict, key(c"k"), a);
        assert_eq!((refs(a), refs(b)), (2, 2));
        nsl_dict_free(dict);
        assert_eq!((refs(a), refs(b)), (2, 2));
        for t in [a, a, b, b] {
            nsl_tensor_free(t);
        }
    }

    #[test]
    fn keys_listed_for_a_loop_outlive_a_dict_freed_keeping_them() {
        let name = |i: i64| CString::new(format!("key number {i:04}")).unwrap();
        let dict = nsl_dict_new();
        for i in 0..100 {
            nsl_dict_set_str(dict, key(&name(i)), i);
        }
        let keys = nsl_dict_keys(dict);
        nsl_dict_free_keep_keys(dict);
        // Strs of the same length, to take the place of any that was freed.
        let after: Vec<CString> = (100..300).map(name).collect();
        for i in 0..100 {
            let kept = crate::list::nsl_list_get(keys, i) as *const c_char;
            // SAFETY: a key of the dict, which this free leaves allocated.
            assert_eq!(unsafe { CStr::from_ptr(kept) }, name(i).as_c_str());
        }
        drop(after);
        crate::list::nsl_list_free(keys);
        nsl_dict_free_keep_keys(0);
    }

    #[test]
    fn a_dict_freed_keeping_its_keys_releases_what_it_holds() {
        let (a, b) = (tensor(2), tensor(1));
        let dict = nsl_dict_new();
        nsl_dict_set_owned(dict, key(c"owned"), a);
        nsl_dict_set_owned(dict, key(c"taken"), a);
        nsl_dict_set_str(dict, key(c"plain"), b);
        assert_eq!(nsl_dict_get_str(dict, key(c"taken")), a);
        nsl_dict_free_keep_keys(dict);
        assert_eq!((refs(a), refs(b)), (2, 2), "only the value still held is released");
        for t in [a, a, b, b] {
            nsl_tensor_free(t);
        }
    }

    #[test]
    fn freeing_a_dict_with_its_values_releases_each_once() {
        let (a, b) = (tensor(2), tensor(1));
        let dict = nsl_dict_new();
        nsl_dict_set_owned(dict, key(c"owned"), a);
        nsl_dict_set_str(dict, key(c"plain"), b);
        nsl_dict_free_tensor_values(dict);
        assert_eq!((refs(a), refs(b)), (2, 1));
        for t in [a, a, b] {
            nsl_tensor_free(t);
        }
    }

    #[test]
    fn a_release_waits_for_an_open_tape_also_while_it_is_paused() {
        let a = tensor(1);
        let dict = nsl_dict_new();
        nsl_dict_set_owned(dict, key(c"k"), a);
        crate::autodiff::TAPE.with(|t| {
            let mut tape = t.borrow_mut();
            tape.recording = true;
            tape.pause_depth = 1;
        });
        nsl_dict_set_str(dict, key(c"other"), 0);
        nsl_dict_set_owned(dict, key(c"k"), 0);
        let during = refs(a);
        // Closed before asserting, to leave the thread's tape as it was.
        crate::autodiff::nsl_tape_stop();
        assert_eq!((during, refs(a)), (2, 1));
        nsl_dict_free(dict);
        nsl_tensor_free(a);
    }

    #[test]
    fn a_tensor_lent_without_a_reference_is_not_released() {
        let a = tensor(1);
        crate::tensor::nsl_tensor_lend_uncounted(a);
        let dict = nsl_dict_new();
        nsl_dict_set_owned(dict, key(c"k"), a);
        nsl_dict_free(dict);
        assert_eq!(refs(a), 2);
        nsl_tensor_free(a);
        nsl_tensor_free(a);
    }

    /// Compiled code types a quantized weight as a tensor, and `.clone()` of
    /// one is the same handle with one more reference. It has no mark to say
    /// who holds it, so a dict and a list leave it.
    #[test]
    fn a_quantized_weight_is_left_by_a_dict_and_a_list() {
        use crate::list::{nsl_list_free, nsl_list_push_owned, nsl_list_set_owned};
        use crate::quantize::{DTYPE_INT8, GRAN_PER_TENSOR, QuantizedTensor, alloc_qtensor};

        let shape = [4_i64];
        let weight = alloc_qtensor(shape.as_ptr(), 1, DTYPE_INT8, GRAN_PER_TENSOR, 0, 0) as i64;
        let cloned = || {
            nsl_tensor_retain(weight);
            weight
        };
        let dict = nsl_dict_new();
        nsl_dict_set_owned(dict, key(c"k"), cloned());
        nsl_dict_set_owned(dict, key(c"k"), cloned());
        nsl_dict_free(dict);
        let list = nsl_list_new();
        nsl_list_push_owned(list, cloned());
        nsl_list_set_owned(list, 0, cloned());
        nsl_list_free(list);
        assert_eq!(QuantizedTensor::from_ptr_ref(weight).refcount.load(Ordering::SeqCst), 5);
        for _ in 0..5 {
            nsl_tensor_free(weight);
        }
    }

    /// A str is a key whatever it spells, and a container never is one. The
    /// first strs here begin as the headers of the runtime's objects do.
    #[test]
    fn a_str_that_spells_a_header_is_a_key() {
        let spelled = ["NSLDICT", "NSLLIST", "TLSN", "TLSNegotiation", "DEAD", "", "T"];
        let dict = nsl_dict_new();
        // Aligned to 8 and no longer than the str, as a str on the heap is.
        let keys: Vec<Box<[u64]>> = spelled
            .iter()
            .map(|word| {
                let mut bytes = word.as_bytes().to_vec();
                bytes.resize((bytes.len() + 1).next_multiple_of(8), 0);
                bytes.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
            })
            .collect();
        for (i, key) in keys.iter().enumerate() {
            assert!(!is_container(key.as_ptr() as i64), "{}", spelled[i]);
            nsl_dict_set_str(dict, key.as_ptr() as i64, i as i64);
        }
        for (i, (key, value)) in entries(dict).enumerate() {
            assert_eq!((key.to_str().unwrap(), value), (spelled[i], i as i64));
        }
        assert_eq!(nsl_dict_len(dict), spelled.len() as i64);

        let list = nsl_list_new();
        let tensor = crate::tensor::ad_ops::nsl_tensor_scalar(1.0, 0);
        for container in [dict, list, tensor] {
            assert!(is_container(container));
        }
        crate::tensor::nsl_tensor_free(tensor);
        crate::list::nsl_list_free(list);
        nsl_dict_free(dict);
    }
}
