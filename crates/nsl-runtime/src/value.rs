//! Typed operations on container slots.
//!
//! A list, tuple or dict stores every element as one untyped 64-bit slot: an
//! integer or bool by value, a float by its bits, a string / tensor / nested
//! container by pointer. The slot does not say which, but the compiler knows
//! the static type, so it passes a short descriptor beside the slot and the
//! functions here follow it. One descriptor-directed walk gives `print`,
//! `==`, `in` and `sorted` for every nesting of the types below.
//!
//! Descriptor grammar (ASCII, NUL-terminated on the wire):
//!
//! ```text
//! i int   f float   b bool   s str   t tensor   ? opaque handle
//! [T      list of T
//! (T..)   tuple, one descriptor per element
//! {T      dict with string keys and values of T
//! ```

use std::cmp::Ordering;
use std::ffi::{c_char, CStr};
use std::fmt::Write;

use crate::list::{nsl_list_get, nsl_list_len, nsl_list_new, nsl_list_push, nsl_list_slice, NslList};
use crate::string::nsl_str_from_rust;
use crate::tensor::{nsl_tensor_select, nsl_tensor_shape_dim, nsl_tensor_slice, TENSOR_MAGIC};

type Desc<'a> = &'a [u8];

fn desc<'a>(ptr: i64) -> Desc<'a> {
    unsafe { CStr::from_ptr(ptr as *const c_char) }.to_bytes()
}

fn text<'a>(slot: i64) -> std::borrow::Cow<'a, str> {
    if slot == 0 {
        return "(null)".into();
    }
    unsafe { CStr::from_ptr(slot as *const c_char) }.to_string_lossy()
}

/// The slots of a list that is only compared or printed here.
fn items<'a>(slot: i64) -> &'a [i64] {
    NslList::checked(slot).peek_all()
}

/// Whether `value` is in the range of a user-space address: small ints and the
/// bits of floats are not.
pub(crate) fn is_address(value: i64) -> bool {
    (0x1_0000..0x0000_8000_0000_0000).contains(&(value as u64))
}

/// The first word of what `value` points at, or `None` where it cannot be a
/// pointer to one of the runtime's objects, which are aligned to 8.
pub(crate) fn magic_of(value: i64) -> Option<u64> {
    let at = value as u64;
    (is_address(value) && at.is_multiple_of(8))
        // SAFETY: an aligned address of a heap object, at least 8 bytes long.
        .then(|| unsafe { *(value as *const u64) })
}

/// Is `value`, a list or a tensor, a tensor? A tensor starts with its magic
/// number, and a list with a different one.
fn is_tensor(value: i64) -> bool {
    const { assert!(crate::list::LIST_MAGIC as u32 != TENSOR_MAGIC) };
    value != 0 && unsafe { *(value as *const u32) } == TENSOR_MAGIC
}

/// `value[index]` where the compiler could not tell a list from a tensor.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_value_get(value: i64, index: i64) -> i64 {
    if is_tensor(value) { nsl_tensor_select(value, 0, index) } else { nsl_list_get(value, index) }
}

/// How many elements a loop over `value`, a list or a tensor, has.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_value_len(value: i64) -> i64 {
    if is_tensor(value) { nsl_tensor_shape_dim(value, 0) } else { nsl_list_len(value) }
}

/// `value[low:high:step]` of a list or a tensor; an absent bound is
/// `i64::MIN`.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_value_slice(value: i64, low: i64, high: i64, step: i64) -> i64 {
    if !is_tensor(value) {
        return nsl_list_slice(value, low, high, step);
    }
    if step != i64::MIN {
        crate::fatal::die(crate::fatal::Fatal::Unsupported, "a tensor slice has no step");
    }
    let or = |bound: i64, absent: i64| if bound == i64::MIN { absent } else { bound };
    nsl_tensor_slice(value, 0, or(low, 0), or(high, i64::MAX))
}

/// The part of `d` after its first complete descriptor.
fn rest(d: Desc) -> Desc {
    match d.first() {
        Some(b'[' | b'{') => rest(&d[1..]),
        Some(b'(') => {
            let mut inner = &d[1..];
            while !matches!(inner.first(), Some(b')') | None) {
                inner = rest(inner);
            }
            inner.get(1..).unwrap_or(&[])
        }
        Some(_) => &d[1..],
        None => d,
    }
}

/// The element descriptors of a tuple, or the one descriptor every element of
/// a list shares.
fn elements<'a>(d: Desc<'a>) -> impl Iterator<Item = Desc<'a>> {
    let tuple = d[0] == b'(';
    let mut next = &d[1..];
    std::iter::from_fn(move || {
        let this = next;
        if tuple {
            if matches!(this.first(), Some(b')') | None) {
                return None;
            }
            next = rest(this);
        }
        Some(this)
    })
}

fn float(slot: i64) -> f64 {
    f64::from_bits(slot as u64)
}

/// The number a tensor to be ordered holds.
fn only_number(tensor: i64) -> f64 {
    if crate::tensor::NslTensor::from_ptr(tensor).len != 1 {
        crate::fatal::die(
            crate::fatal::Fatal::Unsupported,
            "nsl: cannot order tensors of more than one element: give `sorted` a `key` that \
             returns a number",
        );
    }
    crate::tensor::nsl_tensor_item(tensor)
}

fn equal(a: i64, b: i64, d: Desc) -> bool {
    match d[0] {
        b'f' => float(a) == float(b),
        b's' => a == b || (a != 0 && b != 0 && text(a) == text(b)),
        b'[' | b'(' => {
            let (xs, ys) = (items(a), items(b));
            xs.len() == ys.len()
                && xs.iter().zip(ys).zip(elements(d)).all(|((x, y), e)| equal(*x, *y, e))
        }
        b'{' => {
            crate::dict::nsl_dict_len(a) == crate::dict::nsl_dict_len(b)
                && crate::dict::entries(a)
                    .all(|(k, x)| crate::dict::peek(b, k).is_some_and(|y| equal(x, y, &d[1..])))
        }
        _ => a == b,
    }
}

fn compare(a: i64, b: i64, d: Desc) -> Ordering {
    match d[0] {
        b'f' => float(a).total_cmp(&float(b)),
        b's' => text(a).cmp(&text(b)),
        b'[' | b'(' => {
            let (xs, ys) = (items(a), items(b));
            xs.iter()
                .zip(ys)
                .zip(elements(d))
                .map(|((x, y), e)| compare(*x, *y, e))
                .find(|o| o.is_ne())
                .unwrap_or(xs.len().cmp(&ys.len()))
        }
        // By the one number each holds, as in Python.
        b't' => {
            let (x, y) = (only_number(a), only_number(b));
            x.partial_cmp(&y).unwrap_or_else(|| x.total_cmp(&y))
        }
        _ => a.cmp(&b),
    }
}

/// `nested` is false only for the value being printed itself, so a string
/// prints bare on its own and quoted inside a container.
fn format(out: &mut String, slot: i64, d: Desc, nested: bool) {
    match d[0] {
        b'i' => write!(out, "{slot}").unwrap(),
        b'f' => out.push_str(&crate::print::format_float(float(slot))),
        b'b' => out.push_str(if slot & 0xff != 0 { "true" } else { "false" }),
        b's' if nested => write!(out, "{:?}", text(slot)).unwrap(),
        b's' => out.push_str(&text(slot)),
        b't' => out.push_str(&text(crate::tensor::nsl_tensor_to_str(slot))),
        b'[' | b'(' => {
            let (open, close) = if d[0] == b'[' { ('[', ']') } else { ('(', ')') };
            let xs = items(slot);
            out.push(open);
            for (i, (x, e)) in xs.iter().zip(elements(d)).enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                format(out, *x, e, true);
            }
            if d[0] == b'(' && xs.len() == 1 {
                out.push(',');
            }
            out.push(close);
        }
        b'{' => {
            out.push('{');
            for (i, (k, v)) in crate::dict::entries(slot).enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write!(out, "{:?}: ", k.to_string_lossy()).unwrap();
                format(out, v, &d[1..], true);
            }
            out.push('}');
        }
        _ => write!(out, "<{slot:#x}>").unwrap(),
    }
}

/// `str(v)` / `print(v)` / f-string interpolation of a container.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_value_to_str(slot: i64, ty: i64) -> i64 {
    let mut out = String::new();
    format(&mut out, slot, desc(ty), false);
    nsl_str_from_rust(&out)
}

/// `a == b` for two values of one type.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_value_eq(a: i64, b: i64, ty: i64) -> i8 {
    equal(a, b, desc(ty)) as i8
}

/// `v in xs`: `ty` describes the element.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_list_contains(list: i64, value: i64, ty: i64) -> i8 {
    let d = desc(ty);
    items(list).iter().any(|x| equal(*x, value, d)) as i8
}

/// A sorted copy of a list: `ty` describes the element.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_sorted(list: i64, ty: i64) -> i64 {
    nsl_sorted_by(list, 0, ty, 0)
}

/// `sorted(list, key=.., reverse=..)`: the elements of `list` ordered by
/// `keys`, which holds their keys in the same order (0 to order the elements
/// by themselves) and which `ty` describes. Equal keys keep their order, also
/// when `reverse`, as in Python.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_sorted_by(list: i64, keys: i64, ty: i64, reverse: i64) -> i64 {
    let d = desc(ty);
    // The copy keeps the handles.
    let values: &[i64] = NslList::checked(list).share_all();
    let keys = if keys == 0 { values } else { items(keys) };
    assert_eq!(keys.len(), values.len(), "one key for each element");
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&i, &j| {
        let by_key = compare(keys[i], keys[j], d);
        if reverse == 0 { by_key } else { by_key.reverse() }
    });
    let result = nsl_list_new();
    for i in order {
        nsl_list_push(result, values[i]);
    }
    result
}

/// Byte-wise order of two strings: negative, zero or positive.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_str_cmp(a: i64, b: i64) -> i64 {
    compare(a, b, b"s") as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &str) -> i64 {
        nsl_str_from_rust(v)
    }
    fn list(xs: &[i64]) -> i64 {
        let l = nsl_list_new();
        xs.iter().for_each(|x| nsl_list_push(l, *x));
        l
    }
    fn f(v: f64) -> i64 {
        v.to_bits() as i64
    }
    fn show(slot: i64, d: &str) -> String {
        text(nsl_value_to_str(slot, s(d))).into_owned()
    }

    #[test]
    fn formats_every_shape_of_nesting() {
        assert_eq!(show(list(&[1, 2]), "[i"), "[1, 2]");
        assert_eq!(show(list(&[f(1.5), f(2.0)]), "[f"), "[1.5, 2]");
        assert_eq!(show(list(&[]), "[i"), "[]");
        assert_eq!(show(s("bare"), "s"), "bare");
        let row = |a, b| list(&[a, b]);
        assert_eq!(show(list(&[row(1, 2), row(3, 4)]), "[[i"), "[[1, 2], [3, 4]]");
        // A tuple whose first element is itself a tuple: `rest` must skip it.
        let pair = list(&[list(&[1, s("x")]), 1]);
        assert_eq!(show(pair, "((is)b)"), "((1, \"x\"), true)");
        assert_eq!(show(list(&[7]), "(i)"), "(7,)");
    }

    #[test]
    fn equality_follows_the_element_type_not_the_bits() {
        let eq = |a, b, d: &str| nsl_value_eq(a, b, s(d)) != 0;
        assert!(eq(list(&[f(0.0)]), list(&[f(-0.0)]), "[f"));
        assert!(!eq(list(&[f(f64::NAN)]), list(&[f(f64::NAN)]), "[f"));
        assert!(eq(list(&[s("ab")]), list(&[s("ab")]), "[s"));
        assert!(!eq(list(&[1, 2]), list(&[1, 2, 3]), "[i"));
        assert!(eq(list(&[1, s("a")]), list(&[1, s("a")]), "(is)"));
    }

    /// `sorted(.., key=, reverse=)`: by the keys, equal keys in their first
    /// order both ways, as Python's.
    #[test]
    fn sorts_by_key_and_keeps_equals_in_order() {
        let values = list(&[10, 11, 12, 13]);
        let keys = list(&[2, 1, 2, 1]);
        let by = |reverse| show(nsl_sorted_by(values, keys, s("i"), reverse), "[i");
        assert_eq!(by(0), "[11, 13, 10, 12]");
        assert_eq!(by(1), "[10, 12, 11, 13]");
        let floats = list(&[f(1.5), f(-2.0), f(-0.5)]);
        let out = nsl_sorted_by(floats, 0, s("f"), 1);
        assert_eq!(show(out, "[f"), "[1.5, -0.5, -2]");
    }

    #[test]
    fn small_ints_and_float_bits_are_not_read_as_objects() {
        for value in [0, 1, 8, 4096, -8, f(1.5), f(-1.5)] {
            assert_eq!(magic_of(value), None, "{value:#x}");
        }
        assert_eq!(magic_of(list(&[])), Some(crate::list::LIST_MAGIC));
    }

    #[test]
    fn sorts_and_searches_by_value() {
        let sorted = nsl_sorted(list(&[f(2.5), f(-1.0), f(0.0)]), s("f"));
        assert_eq!(show(sorted, "[f"), "[-1, 0, 2.5]");
        assert_eq!(show(nsl_sorted(list(&[s("b"), s("a")]), s("s")), "[s"), "[\"a\", \"b\"]");
        assert_eq!(nsl_list_contains(list(&[s("xy")]), s("xy"), s("s")), 1);
        assert_eq!(nsl_list_contains(list(&[1]), 2, s("i")), 0);
        assert!(nsl_str_cmp(s("apple"), s("banana")) < 0);
    }
}
