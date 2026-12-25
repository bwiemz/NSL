//! The TensorLoader's source: `x` and optionally `y`, batched along dim 0.
//!
//! The loader holds the program's tensors (a row-major one is not copied). A
//! batch of a loader that does not shuffle is a view of the next rows: no
//! data moves, and an element write into it is refused so it cannot change
//! the data. With `shuffle` the batch's rows are gathered into new tensors.
//! Batches are built when asked for: copying rows costs less than handing
//! them between threads.
//!
//! The train block walks the loader epoch by epoch (`begin_epoch`,
//! `epoch_batch`). A `for` loop is an iteration of its own, as a new iterator
//! is in Python: it starts at the first batch and, when shuffling, has its own
//! row order, so loops can nest and can run while a train block is part way
//! through an epoch.

use std::ffi::c_void;
use std::sync::atomic::Ordering;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use crate::dict::{nsl_dict_new, nsl_dict_set_str};
use crate::memory::checked_alloc;
use crate::string::nsl_str_from_rust;
use crate::tensor::{
    DTYPE_BF16, DTYPE_F32, DTYPE_F64, DTYPE_FP16, DTYPE_I32, DTYPE_U16_TOKEN, NslTensor,
    dtype_element_size, nsl_tensor_contiguous, nsl_tensor_free,
};

/// One of the loader's tensors.
struct Column {
    /// A read-only alias of the row-major host tensor; the loader holds one
    /// reference to it, and each view batch holds another.
    alias: i64,
    /// Elements in one row (the product of the dimensions after the first).
    row_len: usize,
}

impl Column {
    /// `name` is `x` or `y`, for the error messages.
    fn new(name: &str, tensor_ptr: i64) -> (Column, usize) {
        let t = NslTensor::from_ptr(tensor_ptr);
        let refuse = |why: String| -> ! {
            crate::nsl_log!(ERROR, "nsl", "nsl: TensorLoader: `{name}` {why}");
            std::process::abort();
        };
        if t.device != 0 {
            refuse(
                "is on the GPU; build the loader from host tensors (a train step moves each float \
                 batch to the model's device)"
                    .to_string(),
            );
        }
        if t.ndim == 0 {
            refuse("is a scalar; it needs a leading row dimension".to_string());
        }
        if !matches!(
            t.dtype,
            DTYPE_F64 | DTYPE_F32 | DTYPE_FP16 | DTYPE_BF16 | DTYPE_I32 | DTYPE_U16_TOKEN
        ) {
            refuse(format!("has dtype {}, which the loader cannot batch", t.dtype));
        }
        let rows = unsafe { *t.shape } as usize;
        // Its own reference: the same tensor when it is row-major, a
        // row-major copy otherwise.
        let owned = nsl_tensor_contiguous(tensor_ptr);
        let alias = NslTensor::new_read_only_alias(owned);
        let row_len = (1..t.ndim as usize)
            .map(|d| unsafe { *t.shape.add(d) } as usize)
            .product();
        (Column { alias, row_len }, rows)
    }

    fn tensor(&self) -> &'static NslTensor {
        NslTensor::from_ptr_ref(self.alias)
    }

    fn row_bytes(&self) -> usize {
        self.row_len * dtype_element_size(self.tensor().dtype)
    }

    /// Shape and row-major strides of a batch of `count` rows.
    fn batch_layout(&self, count: usize) -> (*mut i64, *mut i64) {
        let t = self.tensor();
        let shape = NslTensor::copy_shape(t.shape, t.ndim);
        unsafe { *shape = count as i64 };
        (shape, NslTensor::compute_strides(shape, t.ndim))
    }

    /// Rows `start..start + count`, sharing the loader's storage.
    fn view(&self, start: usize, count: usize) -> i64 {
        let t = self.tensor();
        let (shape, strides) = self.batch_layout(count);
        t.refcount.fetch_add(1, Ordering::SeqCst);
        let data = unsafe { (t.data as *mut u8).add(start * self.row_bytes()) };
        NslTensor::publish(Box::new(NslTensor::new(
            data as *mut c_void,
            shape,
            strides,
            t.ndim,
            (count * self.row_len) as i64,
            0,
            t.dtype,
            0,
            self.alias,
        )))
    }

    /// The rows named by `rows`, in that order, in a new tensor.
    fn gather(&self, rows: &[usize]) -> i64 {
        let t = self.tensor();
        let (shape, strides) = self.batch_layout(rows.len());
        let row_bytes = self.row_bytes();
        let data = checked_alloc(rows.len() * row_bytes);
        for (i, &row) in rows.iter().enumerate() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (t.data as *const u8).add(row * row_bytes),
                    data.add(i * row_bytes),
                    row_bytes,
                );
            }
        }
        NslTensor::publish(Box::new(NslTensor::new(
            data as *mut c_void,
            shape,
            strides,
            t.ndim,
            (rows.len() * self.row_len) as i64,
            0,
            t.dtype,
            1,
            0,
        )))
    }

    fn bytes(&self, rows: usize) -> &[u8] {
        let len = rows * self.row_bytes();
        if len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.tensor().data as *const u8, len) }
    }
}

/// Row orders kept for running `for` loops. A loop whose order was dropped
/// gets the same one again from its key, so the limit only costs time.
const LOOP_ORDERS: usize = 4;

pub(crate) struct RowSource {
    x: Column,
    y: Option<Column>,
    pub(crate) rows: usize,
    /// The train block's epoch: its shuffle key, and its row order once a
    /// batch was asked for.
    epoch_key: Option<u64>,
    epoch_order: Option<Vec<usize>>,
    /// `for` loops begun so far.
    loops: u64,
    /// The row orders of the shuffled loops that are running, newest last.
    loop_orders: Vec<(u64, Vec<usize>)>,
}

impl RowSource {
    /// `x` and `y` (0 for none) stay the caller's; the loader takes its own
    /// references.
    pub(crate) fn new(x: i64, y: i64) -> RowSource {
        if x == 0 {
            crate::nsl_log!(ERROR, "nsl", "nsl: TensorLoader requires a data tensor");
            std::process::abort();
        }
        let (x, rows) = Column::new("x", x);
        let y = (y != 0).then(|| {
            let (y, y_rows) = Column::new("y", y);
            if y_rows != rows {
                crate::nsl_log!(ERROR, "nsl", "nsl: TensorLoader: `x` has {rows} rows but `y` has {y_rows}; their first \
                     dimensions must match"
                );
                std::process::abort();
            }
            y
        });
        if rows == 0 {
            crate::nsl_log!(ERROR, "nsl", "nsl: TensorLoader: `x` has no rows");
            std::process::abort();
        }
        RowSource {
            x,
            y,
            rows,
            epoch_key: None,
            epoch_order: None,
            loops: 0,
            loop_orders: Vec::new(),
        }
    }

    /// Start a train block's epoch: its rows are in a permutation keyed by
    /// `shuffle_key`, or in the data's own order without one.
    pub(crate) fn begin_epoch(&mut self, shuffle_key: Option<u64>) {
        self.epoch_key = shuffle_key;
        self.epoch_order = None;
    }

    /// The dict `{x, y}` for the epoch's rows `start..start + count`.
    pub(crate) fn epoch_batch(&mut self, start: usize, count: usize) -> i64 {
        if self.epoch_order.is_none() {
            self.epoch_order = self.epoch_key.map(|key| row_order(self.rows, key));
        }
        self.batch(self.epoch_order.as_deref(), start, count)
    }

    /// Number a new `for` loop over the loader.
    pub(crate) fn begin_loop(&mut self) -> u64 {
        self.loops += 1;
        self.loops - 1
    }

    /// The dict `{x, y}` for rows `start..start + count` of loop `number`,
    /// whose row order is keyed by `shuffle_key`.
    pub(crate) fn loop_batch(
        &mut self,
        number: u64,
        shuffle_key: Option<u64>,
        start: usize,
        count: usize,
    ) -> i64 {
        let Some(key) = shuffle_key else {
            return self.batch(None, start, count);
        };
        let at = match self.loop_orders.iter().position(|(n, _)| *n == number) {
            Some(at) => at,
            None => {
                if self.loop_orders.len() == LOOP_ORDERS {
                    self.loop_orders.remove(0);
                }
                self.loop_orders.push((number, row_order(self.rows, key)));
                self.loop_orders.len() - 1
            }
        };
        self.batch(Some(&self.loop_orders[at].1), start, count)
    }

    /// Loop `number` is over; its row order is not needed again.
    pub(crate) fn end_loop(&mut self, number: u64) {
        self.loop_orders.retain(|(n, _)| *n != number);
    }

    fn batch(&self, order: Option<&[usize]>, start: usize, count: usize) -> i64 {
        let count = count.min(self.rows - start);
        let tensor = |column: &Column| match order {
            Some(order) => column.gather(&order[start..start + count]),
            None => column.view(start, count),
        };
        let dict = nsl_dict_new();
        for (key, column) in [("x", Some(&self.x)), ("y", self.y.as_ref())] {
            if let Some(column) = column {
                let key = nsl_str_from_rust(key);
                nsl_dict_set_str(dict, key, tensor(column));
                crate::string::nsl_string_free(key);
            }
        }
        dict
    }

    /// Feed the data's shape, dtype and a fingerprint of its bytes (the first
    /// and last MiB of each tensor) to a checkpoint identity hash.
    pub(crate) fn mix_identity(&self, mix: &mut dyn FnMut(&[u8])) {
        const CHUNK: usize = 1 << 20;
        for column in [Some(&self.x), self.y.as_ref()] {
            let Some(column) = column else {
                mix(&[0]);
                continue;
            };
            let t = column.tensor();
            mix(&[1]);
            mix(&t.dtype.to_le_bytes());
            for d in 0..t.ndim as usize {
                mix(&unsafe { *t.shape.add(d) }.to_le_bytes());
            }
            let bytes = column.bytes(self.rows);
            mix(&bytes[..CHUNK.min(bytes.len())]);
            if bytes.len() > CHUNK {
                mix(&bytes[bytes.len() - CHUNK..]);
            }
        }
    }
}

impl Drop for RowSource {
    fn drop(&mut self) {
        nsl_tensor_free(self.x.alias);
        if let Some(y) = &self.y {
            nsl_tensor_free(y.alias);
        }
    }
}

fn row_order(rows: usize, key: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..rows).collect();
    order.shuffle(&mut StdRng::seed_from_u64(key));
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::create_tensor_with_shape_rs_dtype;
    use crate::dict::{nsl_dict_contains, nsl_dict_get_str};

    fn tensor(shape: &[i64], dtype: u16, values: impl IntoIterator<Item = f64>) -> i64 {
        let p = create_tensor_with_shape_rs_dtype(shape, dtype);
        let t = NslTensor::from_ptr(p);
        for (i, v) in values.into_iter().enumerate() {
            t.write_scalar_from_f64(i, v);
        }
        p
    }

    fn values(p: i64) -> Vec<f64> {
        let t = NslTensor::from_ptr(p);
        (0..t.len as usize).map(|i| t.read_scalar_as_f64(i)).collect()
    }

    fn shape(p: i64) -> Vec<i64> {
        let t = NslTensor::from_ptr(p);
        (0..t.ndim as usize).map(|d| unsafe { *t.shape.add(d) }).collect()
    }

    fn entry(dict: i64, key: &str) -> i64 {
        let k = nsl_str_from_rust(key);
        let v = nsl_dict_get_str(dict, k);
        crate::string::nsl_string_free(k);
        v
    }

    fn refcount(p: i64) -> i64 {
        NslTensor::from_ptr(p).refcount.load(Ordering::SeqCst)
    }

    fn free_batch(dict: i64) {
        // Frees the tensors and the dict.
        crate::dict::nsl_dict_free_tensor_values(dict);
    }

    #[test]
    fn unshuffled_batches_are_read_only_views_of_the_data() {
        // 5 rows of 2 features, one target per row.
        let x = tensor(&[5, 2], DTYPE_F32, (0..10).map(f64::from));
        let y = tensor(&[5], DTYPE_I32, (0..5).map(f64::from));
        let mut source = RowSource::new(x, y);
        assert_eq!(source.rows, 5);
        // The loader holds the tensors themselves, not copies.
        assert_eq!(refcount(x), 2);

        let first = source.epoch_batch(0, 2);
        let tail = source.epoch_batch(4, 2);
        let (bx, by) = (entry(first, "x"), entry(first, "y"));
        assert_eq!(shape(bx), [2, 2]);
        assert_eq!(shape(by), [2]);
        assert_eq!(values(bx), [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(values(by), [0.0, 1.0]);
        // The ragged tail is shorter.
        assert_eq!(shape(entry(tail, "x")), [1, 2]);
        assert_eq!(values(entry(tail, "x")), [8.0, 9.0]);
        assert_eq!(values(entry(tail, "y")), [4.0]);
        // Zero-copy: the second batch starts inside x's buffer.
        assert_eq!(
            NslTensor::from_ptr(entry(tail, "x")).data as usize,
            NslTensor::from_ptr(x).data as usize + 8 * 4
        );
        assert!(!NslTensor::from_ptr(bx).has_writable_storage());
        // A view of a view (reshape) is read-only too, and the data itself
        // stays writable.
        let flat = NslTensor::new_view_i64(bx, &[4], &[1], 1, 4);
        assert!(!NslTensor::from_ptr(flat).has_writable_storage());
        assert!(NslTensor::from_ptr(x).has_writable_storage());

        // A batch outlives the loader and the program's own reference.
        drop(source);
        nsl_tensor_free(x);
        nsl_tensor_free(y);
        assert_eq!(values(bx), [0.0, 1.0, 2.0, 3.0]);
        nsl_tensor_free(flat);
        free_batch(first);
        free_batch(tail);
    }

    #[test]
    fn freeing_loader_and_batches_releases_every_reference() {
        let x = tensor(&[4, 3], DTYPE_F64, (0..12).map(f64::from));
        let mut source = RowSource::new(x, 0);
        let batch = source.epoch_batch(0, 2);
        let k = nsl_str_from_rust("y");
        assert_eq!(nsl_dict_contains(batch, k), 0, "no `y` without labels");
        crate::string::nsl_string_free(k);
        free_batch(batch);
        drop(source);
        assert_eq!(refcount(x), 1, "the loader and its batches kept a reference");
        nsl_tensor_free(x);
    }

    #[test]
    fn shuffled_batches_are_seeded_copies_that_keep_rows_paired() {
        let x = tensor(&[8, 2], DTYPE_F32, (0..16).map(f64::from));
        let y = tensor(&[8, 1], DTYPE_F32, (0..8).map(f64::from));
        let mut source = RowSource::new(x, y);
        let epoch = |source: &mut RowSource, key: u64| -> Vec<f64> {
            source.begin_epoch(Some(key));
            let mut seen = Vec::new();
            for start in (0..8).step_by(3) {
                let batch = source.epoch_batch(start, 3);
                let (bx, by) = (values(entry(batch, "x")), values(entry(batch, "y")));
                for (row, label) in by.iter().enumerate() {
                    assert_eq!(bx[2 * row], 2.0 * label, "row and label came apart");
                    assert_eq!(bx[2 * row + 1], 2.0 * label + 1.0);
                }
                // A copy: writable, and not inside x.
                assert!(NslTensor::from_ptr(entry(batch, "x")).has_writable_storage());
                seen.extend(by);
                free_batch(batch);
            }
            seen
        };
        let a = epoch(&mut source, 11);
        let mut sorted = a.clone();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(sorted, (0..8).map(f64::from).collect::<Vec<_>>());
        assert_ne!(a, sorted, "the seed left the rows in order");
        assert_eq!(a, epoch(&mut source, 11), "same key, same order");
        assert_ne!(a, epoch(&mut source, 12), "another key, another order");
        drop(source);
        nsl_tensor_free(x);
        nsl_tensor_free(y);
    }

    #[test]
    fn loops_have_their_own_orders_and_leave_the_epoch_alone() {
        let x = tensor(&[64], DTYPE_F32, (0..64).map(f64::from));
        let mut source = RowSource::new(x, 0);
        source.begin_epoch(Some(1));
        let take = |batch: i64| {
            let v = values(entry(batch, "x"));
            free_batch(batch);
            v
        };
        let epoch_head = take(source.epoch_batch(0, 8));
        let epoch_next = take(source.epoch_batch(8, 8));
        // More loops at once than the orders kept: each still sees its own.
        let numbers: Vec<u64> = (0..LOOP_ORDERS + 2).map(|_| source.begin_loop()).collect();
        assert_eq!(numbers, (0..numbers.len() as u64).collect::<Vec<_>>());
        let firsts: Vec<Vec<f64>> = numbers
            .iter()
            .map(|&n| take(source.loop_batch(n, Some(100 + n), 0, 8)))
            .collect();
        for (&n, first) in numbers.iter().zip(&firsts) {
            assert_eq!(&take(source.loop_batch(n, Some(100 + n), 0, 8)), first);
            assert!(source.loop_orders.len() <= LOOP_ORDERS);
            source.end_loop(n);
        }
        assert!(source.loop_orders.is_empty(), "an ended loop kept its order");
        assert_ne!(firsts[0], firsts[1]);
        // The epoch is where it was.
        assert_eq!(take(source.epoch_batch(0, 8)), epoch_head);
        assert_eq!(take(source.epoch_batch(8, 8)), epoch_next);
        // Without a key a loop reads the data's own order.
        let n = source.begin_loop();
        assert_eq!(take(source.loop_batch(n, None, 4, 2)), [4.0, 5.0]);
        drop(source);
        assert_eq!(refcount(x), 1);
        nsl_tensor_free(x);
    }

    #[test]
    fn identity_covers_the_data_of_both_tensors() {
        let ident = |x: i64, y: i64| {
            let mut bytes = Vec::new();
            RowSource::new(x, y).mix_identity(&mut |b| bytes.extend_from_slice(b));
            bytes
        };
        let x = tensor(&[3, 1], DTYPE_F32, [1.0, 2.0, 3.0]);
        let y = tensor(&[3], DTYPE_F32, [0.0, 1.0, 0.0]);
        let z = tensor(&[3], DTYPE_F32, [0.0, 1.0, 1.0]);
        assert_eq!(ident(x, y), ident(x, y));
        assert_ne!(ident(x, y), ident(x, z));
        assert_ne!(ident(x, y), ident(x, 0));
        for p in [x, y, z] {
            assert_eq!(refcount(p), 1);
            nsl_tensor_free(p);
        }
    }
}
