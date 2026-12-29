use crate::list::{nsl_list_new, nsl_list_push, NslList};

#[unsafe(no_mangle)]
pub extern "C" fn nsl_enumerate(list_ptr: i64) -> i64 {
    let src = NslList::from_ptr(list_ptr);
    let result = nsl_list_new();
    for i in 0..src.len {
        let pair = nsl_list_new();
        nsl_list_push(pair, i);
        nsl_list_push(pair, src.share(i as usize));
        nsl_list_push(result, pair);
    }
    result
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_zip(list_a: i64, list_b: i64) -> i64 {
    let a = NslList::from_ptr(list_a);
    let b = NslList::from_ptr(list_b);
    let min_len = a.len.min(b.len);
    let result = nsl_list_new();
    for i in 0..min_len {
        let pair = nsl_list_new();
        nsl_list_push(pair, a.share(i as usize));
        nsl_list_push(pair, b.share(i as usize));
        nsl_list_push(result, pair);
    }
    result
}

#[unsafe(no_mangle)]
pub extern "C" fn nsl_reversed(list_ptr: i64) -> i64 {
    let src = NslList::from_ptr(list_ptr);
    let result = nsl_list_new();
    for i in (0..src.len).rev() {
        nsl_list_push(result, src.share(i as usize));
    }
    result
}
