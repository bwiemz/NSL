//! A tensor's elements as the packed row-major bytes a file or a message
//! holds, and the way back. Every checkpoint and weight-file writer and reader
//! goes through here.
//!
//! `data[0 .. len]` is those bytes only for a row-major tensor in host memory.
//! A transposed view holds the same elements in another order, an expanded one
//! holds fewer of them than its shape has, and a device tensor's `data` is not
//! a host address. A view's offset is already part of its `data` pointer.

use std::borrow::Cow;

use super::strided_copy::{copy_strided, layout, row_major_strides};
use super::{
    DTYPE_CUSTOM_START, DTYPE_INT8_BLOCKWISE, DTYPE_INT8_FP16_BLK64, DTYPE_OS4_B32, NslTensor,
    for_each_element_offset,
};

/// Whether the buffer is not one value per element: blockwise int8 keeps its
/// scales behind the values, and a custom block format packs several to a block.
fn is_block_packed(t: &NslTensor) -> bool {
    t.dtype == DTYPE_INT8_BLOCKWISE
        || t.dtype == DTYPE_OS4_B32
        || t.dtype == DTYPE_INT8_FP16_BLK64
        || (t.dtype >= DTYPE_CUSTOM_START
            && t.data_byte_size() != t.len as usize * t.element_size())
}

/// How many elements from `data` on a strided box of `shape` reaches: one past
/// its furthest element.
fn span(shape: &[i64], strides: &[i64]) -> Result<usize, String> {
    if shape.contains(&0) {
        return Ok(0);
    }
    if let Some(s) = strides.iter().find(|&&s| s < 0) {
        return Err(format!("has a negative stride ({s})"));
    }
    Ok(1 + shape
        .iter()
        .zip(strides)
        .map(|(&n, &s)| (n - 1) * s)
        .sum::<i64>() as usize)
}

/// Whether the strides themselves show that no two indices share an element:
/// taken finest first, every axis steps past all that the finer ones reach.
fn elements_are_distinct(shape: &[i64], strides: &[i64]) -> bool {
    let mut axes: Vec<(i64, i64)> = strides
        .iter()
        .copied()
        .zip(shape.iter().copied())
        .filter(|&(_, n)| n > 1)
        .collect();
    axes.sort_unstable();
    let mut reach = 0;
    axes.iter().all(|&(stride, len)| {
        let clear = stride > reach;
        reach += (len - 1) * stride;
        clear
    })
}

/// The shape, strides and element span of a tensor that is not row-major.
fn strided(t: &NslTensor) -> Result<(&[i64], &[i64], usize), String> {
    if is_block_packed(t) {
        return Err(
            "is a view of a block-packed tensor, whose elements have no strided layout".into(),
        );
    }
    let (shape, strides) = layout(t);
    Ok((shape, strides, span(shape, strides)?))
}

/// The first `n` bytes at a device tensor's `data`.
#[cfg(feature = "cuda")]
fn download(t: &NslTensor, n: usize) -> Result<Vec<u8>, String> {
    // The same two refusals as `nsl_tensor_to_device`'s download.
    if t.dtype == super::DTYPE_F64 {
        return Err("is a GPU tensor tagged f64, whose element width is unknown".into());
    }
    if crate::param_storage::is_stored_data(t.data as u64)
        || crate::os4_storage::is_os4_data(t.data as u64)
    {
        return Err(
            "is a weight matrix stored compressed by param_dtype= inside its train block; \
                    save via model_save or access it after the train block"
                .into(),
        );
    }
    crate::cuda::inner::ensure_context();
    // SAFETY: a context is current; queued kernels may still be writing `data`.
    unsafe { cudarc::driver::sys::cuCtxSynchronize() };
    let mut host = vec![0u8; n];
    crate::cuda::inner::memcpy_dtoh(host.as_mut_ptr().cast(), t.data, n);
    Ok(host)
}

#[cfg(not(feature = "cuda"))]
fn download(_: &NslTensor, _: usize) -> Result<Vec<u8>, String> {
    Err("is on a GPU, and this runtime was built without CUDA".into())
}

/// `t`'s elements in row-major order of its shape, in host memory
/// (`t.data_byte_size()` of them): the buffer itself when it already is that,
/// a copy read through the strides and from the device otherwise. An `Err`
/// completes a sentence that names the tensor.
pub(crate) fn packed_bytes(t: &NslTensor) -> Result<Cow<'_, [u8]>, String> {
    let bytes = t.data_byte_size();
    if bytes == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    let view = if t.strides_are_row_major() {
        None
    } else {
        Some(strided(t)?)
    };
    let elem = t.element_size();
    let stored = view.map_or(bytes, |(_, _, span)| span * elem);
    if t.data.is_null() {
        return Err("has no data in memory".into());
    }
    let host: Cow<'_, [u8]> = if t.device == 0 {
        // SAFETY: a row-major buffer holds `data_byte_size()` bytes, and a
        // view's strides reach `span` elements of its owner's buffer.
        Cow::Borrowed(unsafe { std::slice::from_raw_parts(t.data as *const u8, stored) })
    } else {
        Cow::Owned(download(t, stored)?)
    };
    let Some((shape, strides, _)) = view else {
        return Ok(host);
    };
    let mut packed = vec![0u8; bytes];
    // SAFETY: `host` covers every offset the strides reach, and `packed` has a
    // row-major slot for each index of the shape.
    unsafe {
        copy_strided(
            host.as_ptr(),
            strides,
            packed.as_mut_ptr(),
            &row_major_strides(shape),
            shape,
            elem,
        );
    }
    Ok(Cow::Owned(packed))
}

/// Refuse, before anything is written, what [`write_packed`] could not store:
/// the wrong number of bytes, or two different values for one element of
/// memory (an expanded view).
pub(crate) fn check_write(t: &NslTensor, src: &[u8]) -> Result<(), String> {
    let bytes = t.data_byte_size();
    if src.len() != bytes {
        return Err(format!("holds {bytes} bytes and {} were given", src.len()));
    }
    if bytes == 0 {
        return Ok(());
    }
    if t.data.is_null() {
        return Err("has no data in memory".into());
    }
    if t.strides_are_row_major() {
        return Ok(());
    }
    let (shape, strides, span) = strided(t)?;
    if elements_are_distinct(shape, strides) {
        return Ok(());
    }
    let elem = t.element_size();
    let value = |i: usize| &src[i * elem..(i + 1) * elem];
    // The index that first claimed each element of memory.
    let mut claimed = vec![usize::MAX; span];
    let (mut index, mut differs) = (0, false);
    for_each_element_offset(t, false, |offset| {
        match claimed[offset] {
            usize::MAX => claimed[offset] = index,
            first => differs |= value(first) != value(index),
        }
        index += 1;
    });
    if differs {
        return Err("is an expanded view: several of its elements share one place in memory, and the values \
                    to store there differ. Give it a tensor of its own (`.contiguous()`) first"
            .into());
    }
    Ok(())
}

/// Each element of `src`, row-major, to its place under `t`'s strides from `dst`.
///
/// # Safety
/// `dst` must be writable for every element `t`'s strides reach.
unsafe fn scatter(t: &NslTensor, src: &[u8], dst: *mut u8) {
    let (shape, strides) = layout(t);
    let elem = t.element_size();
    if elements_are_distinct(shape, strides) {
        // SAFETY: the caller's contract; no two indices share a destination.
        unsafe {
            copy_strided(
                src.as_ptr(),
                &row_major_strides(shape),
                dst,
                strides,
                shape,
                elem,
            )
        };
    } else {
        // One thread: several indices write one element (the same value).
        let mut from = src.chunks_exact(elem);
        for_each_element_offset(t, false, |offset| {
            if let Some(value) = from.next() {
                // SAFETY: the caller's contract.
                unsafe {
                    std::ptr::copy_nonoverlapping(value.as_ptr(), dst.add(offset * elem), elem)
                };
            }
        });
    }
}

/// Store `src`, the packed row-major bytes of `t`'s shape, into `t` through its
/// strides, on its device. Writes nothing when it returns an `Err`, which
/// completes a sentence that names the tensor.
pub(crate) fn write_packed(t: &NslTensor, src: &[u8]) -> Result<(), String> {
    check_write(t, src)?;
    if src.is_empty() {
        return Ok(());
    }
    let row_major = t.strides_are_row_major();
    if t.device == 0 {
        // SAFETY: `check_write` accepted the layout: a row-major buffer holds
        // `src.len()` bytes, a view's strides stay inside its owner's buffer.
        unsafe {
            if row_major {
                std::ptr::copy_nonoverlapping(src.as_ptr(), t.data as *mut u8, src.len());
            } else {
                scatter(t, src, t.data as *mut u8);
            }
        }
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    {
        if row_major {
            crate::cuda::inner::memcpy_htod(t.data, src.as_ptr().cast(), src.len());
        } else {
            // What lies between a view's elements belongs to its owner, so the
            // whole stretch comes down, takes the new values and goes back.
            let mut host = download(t, strided(t)?.2 * t.element_size())?;
            // SAFETY: `host` covers every offset the strides reach.
            unsafe { scatter(t, src, host.as_mut_ptr()) };
            crate::cuda::inner::memcpy_htod(t.data, host.as_ptr().cast(), host.len());
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    Err("is on a GPU, and this runtime was built without CUDA".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layout_is_distinct_when_each_axis_clears_the_finer_ones() {
        assert!(elements_are_distinct(&[], &[]));
        assert!(elements_are_distinct(&[2, 3], &[3, 1]));
        // Transposed, sliced (gaps between rows), and size-one axes.
        assert!(elements_are_distinct(&[3, 2], &[1, 3]));
        assert!(elements_are_distinct(&[2, 2], &[10, 2]));
        assert!(elements_are_distinct(&[1, 4, 1], &[0, 1, 0]));
        // Broadcast and overlapping.
        assert!(!elements_are_distinct(&[4], &[0]));
        assert!(!elements_are_distinct(&[2, 3], &[0, 1]));
        assert!(!elements_are_distinct(&[2, 2], &[1, 1]));
    }

    #[test]
    fn a_column_view_is_read_and_written_at_its_offset() {
        let root = crate::cpu::create_tensor_with_shape_rs_dtype(&[3, 4], super::super::DTYPE_F32);
        let storage = NslTensor::from_ptr(root).data as *mut f32;
        for i in 0..12 {
            unsafe { *storage.add(i) = i as f32 };
        }
        // Column 2: the view's offset is in its `data`, its step in the stride.
        let column = NslTensor::new_view_i64(root, &[3], &[4], 1, 3);
        NslTensor::from_ptr(column).data = unsafe { storage.add(2) }.cast();
        let t = NslTensor::from_ptr_ref(column);
        let bytes = |v: [f32; 3]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
        assert_eq!(*packed_bytes(t).unwrap(), bytes([2.0, 6.0, 10.0])[..]);

        write_packed(t, &bytes([20.0, 60.0, 100.0])).unwrap();
        let after: Vec<f32> = (0..12).map(|i| unsafe { *storage.add(i) }).collect();
        assert_eq!(
            after,
            [
                0.0, 1.0, 20.0, 3.0, 4.0, 5.0, 60.0, 7.0, 8.0, 9.0, 100.0, 11.0
            ]
        );
        assert!(
            write_packed(t, &[0; 8]).is_err(),
            "two elements for a view of three"
        );

        super::super::nsl_tensor_free(column);
        super::super::nsl_tensor_free(root);
    }

    #[test]
    fn the_span_ends_at_the_furthest_element() {
        assert_eq!(span(&[], &[]), Ok(1));
        assert_eq!(span(&[2, 3], &[3, 1]), Ok(6));
        assert_eq!(span(&[3, 2], &[1, 3]), Ok(6));
        assert_eq!(span(&[1000], &[0]), Ok(1));
        assert_eq!(span(&[2, 0], &[0, 1]), Ok(0));
        assert!(span(&[2], &[-1]).is_err());
    }
}
