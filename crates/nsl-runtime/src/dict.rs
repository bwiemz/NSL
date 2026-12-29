//! String-keyed dictionaries. Iteration follows insertion order, and
//! assigning to an existing key keeps its place.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;

use crate::list::{nsl_list_new, nsl_list_push};

struct Entry {
    hash: u64,
    /// `nsl_dict_keys` hands out this buffer's address; growing `entries`
    /// does not move it.
    key: CString,
    value: i64,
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

/// FNV-1a.
fn hash(key: &[u8]) -> u64 {
    key.iter().fold(14695981039346656037, |h, &b| (h ^ b as u64).wrapping_mul(1099511628211))
}

impl NslDict {
    fn from_ptr(ptr: i64) -> &'static mut NslDict {
        unsafe { &mut *(ptr as *mut NslDict) }
    }

    fn find(&self, hash: u64, key: &[u8]) -> Option<usize> {
        let mask = self.slots.len().checked_sub(1)?;
        let mut at = hash as usize & mask;
        while let Some(i) = (self.slots[at] as usize).checked_sub(1) {
            let entry = &self.entries[i];
            if entry.hash == hash && entry.key.as_bytes() == key {
                return Some(i);
            }
            at = (at + 1) & mask;
        }
        None
    }

    fn set(&mut self, key: &CStr, value: i64) {
        let hash = hash(key.to_bytes());
        if let Some(i) = self.find(hash, key.to_bytes()) {
            self.entries[i].value = value;
            return;
        }
        self.entries.push(Entry { hash, key: key.to_owned(), value });
        if self.entries.len() * 4 > self.slots.len() * 3 {
            self.slots = vec![0; (self.slots.len() * 2).max(8)];
            for i in 0..self.entries.len() {
                self.place(i);
            }
        } else {
            self.place(self.entries.len() - 1);
        }
    }

    /// Record `entries[i]` in the first free slot of its probe sequence.
    fn place(&mut self, i: usize) {
        let mask = self.slots.len() - 1;
        let mut at = self.entries[i].hash as usize & mask;
        while self.slots[at] != 0 {
            at = (at + 1) & mask;
        }
        self.slots[at] = i as u32 + 1;
    }

    fn get(&self, key: &CStr) -> Option<i64> {
        self.find(hash(key.to_bytes()), key.to_bytes()).map(|i| self.entries[i].value)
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

/// Every `(key, value slot)` of a dict, in insertion order.
pub(crate) fn entries(dict_ptr: i64) -> impl Iterator<Item = (&'static CStr, i64)> {
    NslDict::from_ptr(dict_ptr).entries.iter().map(|e| (e.key.as_c_str(), e.value))
}

pub(crate) fn get(dict_ptr: i64, key: &CStr) -> Option<i64> {
    NslDict::from_ptr(dict_ptr).get(key)
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_new() -> i64 {
    Box::into_raw(Box::new(NslDict { magic: DICT_MAGIC, ..NslDict::default() })) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_set_str(dict_ptr: i64, key: i64, value: i64) {
    checked(dict_ptr, "store into").set(key_of(key), value);
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_get_str(dict_ptr: i64, key: i64) -> i64 {
    let key = key_of(key);
    // The compiler reads by name what it cannot type, so this may be a
    // tensor or a struct.
    if crate::value::magic_of(dict_ptr) != Some(DICT_MAGIC) {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            &format!(
                "nsl: cannot read `{}` of this value: it is not a dict. The compiler did not \
                 know its type; annotate the parameter it comes from",
                key.to_string_lossy()
            ),
        );
    }
    NslDict::from_ptr(dict_ptr).get(key).unwrap_or_else(|| {
        crate::nsl_log!(ERROR, "nsl", "nsl: key not found in dict: '{}'", key.to_str().unwrap_or("?"));
        std::process::abort();
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_len(dict_ptr: i64) -> i64 {
    checked(dict_ptr, "take the length of").entries.len() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_contains(dict_ptr: i64, key: i64) -> i8 {
    checked(dict_ptr, "look for a key in").get(key_of(key)).is_some() as i8
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_keys(dict_ptr: i64) -> i64 {
    let result = nsl_list_new();
    for entry in &checked(dict_ptr, "list the keys of").entries {
        nsl_list_push(result, entry.key.as_ptr() as i64);
    }
    result
}

/// Frees the dict and its keys. Values belong to the caller, as with
/// `nsl_list_free`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_free(dict_ptr: i64) {
    if dict_ptr != 0 {
        drop(unsafe { Box::from_raw(dict_ptr as *mut NslDict) });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_dict_free_tensor_values(dict_ptr: i64) {
    if dict_ptr != 0 {
        for entry in &NslDict::from_ptr(dict_ptr).entries {
            crate::tensor::nsl_tensor_free(entry.value);
        }
    }
    nsl_dict_free(dict_ptr);
}

#[cfg(test)]
mod tests {
    use super::*;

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
