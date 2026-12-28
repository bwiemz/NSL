//! The tensors a train block's optimizer steps stay the ones the model reads.
//!
//! The optimizer holds the parameter tensors it collected once, at setup. A
//! step or a callback that stores a computed tensor into a parameter field
//! (`m.w = clamp(m.w, -1.0, 1.0)`) put another tensor in the field, and the
//! optimizer went on updating the one nothing read. After each piece of user
//! code ([`nsl_train_params_sync`]) what the field of a weight holds is copied
//! into the parameter tensor, which goes back into the field: the in-place
//! write PyTorch needs here (`w.copy_(v)`), so optimizer state, tied weights
//! and other names of the parameter are undisturbed. Fields bound to one
//! parameter are tied: a value stored through one is stored through all of
//! them at once ([`nsl_train_param_written`]).
//!
//! A field is a weight once the loss has reached its parameter. Until then (a
//! count, an average or a snapshot of the weights) it keeps what the program
//! put there and the sync leaves it alone, except that a value computed from
//! that field alone (a clip of a head only later steps use) carries the
//! parameter's tape id, so that the first backward to read it reaches the
//! parameter. State that the loss does read (a running mean, a recurrent `h`)
//! is told apart by what it was computed from
//! ([`crate::autodiff::classify_stored`]) and is not followed again.
//!
//! Between two weights, `m.b = m.a` is PyTorch's rebinding: from the end of
//! that step or callback `m.b` is `a`'s parameter.
//!
//! The compiler starts this only for a train block whose model the program
//! assigns a field of. In a program with a train block, every store of a
//! tensor in a model field calls [`nsl_train_param_written`], which does
//! nothing while no such block runs.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char};

use crate::list::NslList;
use crate::tensor::{self, NslTensor};

/// A slot address with this bit set is in a model's adapter side table, which
/// owns one reference on what it holds, without the record a struct field
/// keeps.
const SIDE_TABLE: i64 = 1;

/// [`nsl_train_params_sync`] after a backward whose gradients are filed by the
/// tensor read. (0 is after a step or a callback.)
const AFTER_BACKWARD: i8 = 1;
/// After a backward whose gradients are filed by the path read: the
/// accumulators of a deferred window under `--source-ad`.
const AFTER_BACKWARD_BY_PATH: i8 = 2;

struct TrainParams {
    /// The block's `param_list`, which a gradient list is aligned with.
    param_list: i64,
    /// Per parameter path: the address of its field, or 0 once it is no longer
    /// followed, being state.
    slots: Vec<i64>,
    /// Per parameter path: the parameter tensor, one reference held for each.
    /// A tied tensor is here once per path.
    params: Vec<i64>,
    /// The tensors of `params`.
    tensors: HashSet<i64>,
    /// Per parameter path: the parameter its field is bound to, which a
    /// computed value stored there is copied into. `params` at the start.
    bound: Vec<i64>,
    names: Vec<String>,
    /// The fields of the model that are not trained (buffers, frozen
    /// weights): each address, and whether the step being recorded stored
    /// into it.
    constants: Vec<(i64, bool)>,
    /// Per parameter path: whether what was last stored in its field was
    /// computed from that field.
    updates: Vec<bool>,
    /// Parameters the loss has reached.
    connected: HashSet<i64>,
    /// Backwards synced so far.
    backwards: u64,
    /// `--layerwise-accum`: the backward runs at the end of the accumulation
    /// window and reads the parameters as they were.
    windowed: bool,
    /// One reference on each tensor that passed through a followed field
    /// since the last sync (see [`TrainParams::keep`]).
    lent: Vec<i64>,
}

thread_local! {
    /// The running train blocks, innermost last.
    static ACTIVE: RefCell<Vec<*mut TrainParams>> = const { RefCell::new(Vec::new()) };
}

fn field(slot: i64) -> *mut i64 {
    (slot & !SIDE_TABLE) as *mut i64
}

/// What the field at `slot` holds. Zero is the address of a field of a
/// sub-model that is unset.
fn read(slot: i64) -> i64 {
    if slot == 0 {
        return 0;
    }
    // SAFETY: the address of a tensor field of a live model: codegen computes
    // it from the model the train block holds.
    unsafe { *field(slot) }
}

fn die(message: std::fmt::Arguments<'_>) -> ! {
    crate::nsl_log!(ERROR, "nsl", "nsl: {message}");
    std::process::abort();
}

fn list_items(list: i64) -> &'static [i64] {
    let list = NslList::from_ptr(list);
    if list.len <= 0 {
        return &[];
    }
    // SAFETY: a list's data holds `len` values; nothing pushes to these lists
    // while the slice is read.
    unsafe { std::slice::from_raw_parts(list.data, list.len as usize) }
}

fn shape(t: &NslTensor) -> &[i64] {
    if t.ndim <= 0 {
        return &[];
    }
    // SAFETY: a tensor's shape holds `ndim` values.
    unsafe { std::slice::from_raw_parts(t.shape, t.ndim as usize) }
}

fn dtype_name(dtype: u16) -> &'static str {
    match dtype {
        tensor::DTYPE_F32 => "f32",
        tensor::DTYPE_F64 => "f64",
        tensor::DTYPE_FP16 => "fp16",
        tensor::DTYPE_BF16 => "bf16",
        tensor::DTYPE_INT8 => "int8",
        tensor::DTYPE_I32 => "i32",
        _ => "a packed dtype",
    }
}

fn is_float(dtype: u16) -> bool {
    matches!(
        dtype,
        tensor::DTYPE_F32 | tensor::DTYPE_F64 | tensor::DTYPE_FP16 | tensor::DTYPE_BF16
    )
}

/// Why the values of `x` cannot be copied into the parameter `p`.
fn mismatch(p: i64, x: i64) -> Option<String> {
    let (p, x) = (NslTensor::from_ptr_ref(p), NslTensor::from_ptr_ref(x));
    if shape(p) != shape(x) {
        return Some(format!(
            "a tensor of shape {:?} was assigned to it, and it has shape {:?}",
            shape(x),
            shape(p)
        ));
    }
    let whole_elements =
        is_float(p.dtype) || matches!(p.dtype, tensor::DTYPE_INT8 | tensor::DTYPE_I32);
    if (p.dtype == x.dtype && whole_elements) || (is_float(p.dtype) && is_float(x.dtype)) {
        return None;
    }
    Some(format!(
        "a tensor of {} was assigned to it, and it is {}",
        dtype_name(x.dtype),
        dtype_name(p.dtype)
    ))
}

/// A new contiguous tensor with the values of `x`, in the dtype and on the
/// device of the parameter `p`. The tape does not see it made.
fn copy_like(x: i64, p: i64) -> i64 {
    let _pause = crate::autodiff::TapePause::new();
    let (dtype, device) = {
        let p = NslTensor::from_ptr_ref(p);
        (p.dtype, p.device)
    };
    let mut out = tensor::nsl_tensor_clone(x);
    if NslTensor::from_ptr_ref(out).dtype != dtype {
        let converted = tensor::precision_cast::convert_untaped(out, dtype);
        tensor::nsl_tensor_free(out);
        out = converted;
    }
    if NslTensor::from_ptr_ref(out).device != device {
        let moved = tensor::nsl_tensor_to_device(out, i64::from(device));
        tensor::nsl_tensor_free(out);
        out = moved;
    }
    out
}

/// Whether `x` can be read as the value of the parameter `p` as it is.
fn matches_storage(x: i64, p: i64) -> bool {
    let (x, p) = (NslTensor::from_ptr_ref(x), NslTensor::from_ptr_ref(p));
    x.dtype == p.dtype && x.device == p.device && x.is_contiguous()
}

/// Whether any element of the gradient `g` is not zero.
fn has_nonzero(g: i64) -> bool {
    if g == 0 {
        return false;
    }
    let contiguous = tensor::shape_ops::nsl_tensor_contiguous(g);
    let host = tensor::nsl_tensor_to_device(contiguous, 0);
    let t = NslTensor::from_ptr_ref(host);
    let len = t.len.max(0) as usize;
    // SAFETY: a contiguous host tensor holds `len` elements of its dtype.
    let found = unsafe {
        match t.dtype {
            tensor::DTYPE_F32 => std::slice::from_raw_parts(t.data as *const f32, len)
                .iter()
                .any(|&v| v != 0.0),
            tensor::DTYPE_F64 => std::slice::from_raw_parts(t.data as *const f64, len)
                .iter()
                .any(|&v| v != 0.0),
            tensor::DTYPE_FP16 | tensor::DTYPE_BF16 => {
                std::slice::from_raw_parts(t.data as *const u16, len)
                    .iter()
                    .any(|&v| v & 0x7fff != 0)
            }
            _ => true,
        }
    };
    tensor::nsl_tensor_free(host);
    tensor::nsl_tensor_free(contiguous);
    found
}

impl TrainParams {
    /// Record which parameters this step's gradients reach, where the tape
    /// has not said so itself ([`reached`]).
    fn note_gradients(&mut self, grads: i64, by_path: bool) {
        let owners = if by_path {
            &self.bound[..]
        } else {
            list_items(self.param_list)
        };
        for (&p, &g) in owners.iter().zip(list_items(grads)) {
            if !self.connected.contains(&p) && has_nonzero(g) {
                self.connected.insert(p);
            }
        }
    }

    /// Hold `t` until the next sync. Reading a field may take no reference
    /// (an argument, an element of a list or struct literal, a tied field the
    /// program never assigns by name), and the next store to the field
    /// releases what it held. A parameter is held as long as the block runs.
    fn keep(&mut self, t: i64) {
        if t != 0 && !self.tensors.contains(&t) {
            tensor::nsl_tensor_retain(t);
            self.lent.push(t);
        }
    }

    /// Put `tensor` in the field, which takes a reference of its own.
    fn lend(&mut self, slot: i64, tensor: i64) {
        let previous = read(slot);
        self.keep(previous);
        self.keep(tensor);
        if slot & SIDE_TABLE != 0 {
            // The slot owns one reference, which goes with what it held.
            tensor::nsl_tensor_retain(tensor);
            tensor::nsl_tensor_free(previous);
        } else {
            tensor::nsl_tensor_slot_hold(field(slot) as i64, tensor, tensor::SLOT_RETAINS);
        }
        // SAFETY: as in `read`.
        unsafe { *field(slot) = tensor };
    }

    /// The code that may have read the fields is over.
    fn release_lent(&mut self) {
        for t in self.lent.drain(..) {
            tensor::nsl_tensor_free(t);
        }
    }

    /// Follow the paths whose field moved: a sub-model or an element of an
    /// array was swapped or re-pointed (`m.active = m.expert`), which is fine
    /// when the object there holds weights being trained. A new object with
    /// weights of its own cannot be: the optimizer does not have them.
    /// `first` says that this is the first backward, at which the step itself
    /// replaced it.
    fn follow_moved(&mut self, now: &[i64], first: bool) {
        if now.iter().zip(&self.slots).all(|(&new, &old)| old == 0 || new == old) {
            return;
        }
        // The binding belongs to the field, whichever path reaches it.
        let fields: HashMap<i64, i64> = self
            .slots
            .iter()
            .copied()
            .zip(self.bound.iter().copied())
            .filter(|&(slot, _)| slot != 0)
            .collect();
        for (i, &slot) in now.iter().enumerate() {
            if slot == self.slots[i] || self.slots[i] == 0 {
                continue;
            }
            // Zero: the sub-model on the way is unset now.
            let held = read(slot);
            let known = fields
                .get(&slot)
                .copied()
                .or_else(|| self.tensors.contains(&held).then_some(held));
            if let Some(p) = known {
                self.slots[i] = slot;
                self.bound[i] = p;
            } else if first || self.connected.contains(&self.bound[i]) {
                die(format_args!(
                    "`{}` is another object than the one being trained: the model, one of its \
                     sub-models or an element of a `[Block; N]` array was replaced during \
                     training, and the optimizer would go on updating the old weights. Assign \
                     the weights instead (`m.layer.w = other.w`).",
                    self.names[i]
                ));
            } else {
                self.slots[i] = 0;
            }
        }
    }

    /// Whether a field bound to `p` is taken for a weight's: the loss has
    /// reached `p`, or no backward has run to say what it reaches.
    fn is_weight(&self, p: i64) -> bool {
        self.connected.is_empty() || self.connected.contains(&p)
    }

    /// Whether storing the tensor `x` in a field bound to `p` binds the field
    /// to `x`: both are weights the loss has reached.
    fn rebinds(&self, x: i64, p: i64) -> bool {
        x != p
            && self.tensors.contains(&x)
            && self.connected.contains(&x)
            && self.connected.contains(&p)
            && mismatch(p, x).is_none()
    }

    /// The fields that hold an update of a weight the loss has not reached
    /// yet (a clip of a head that only later steps use).
    fn unreached_updates(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.slots.len()).filter(|&i| {
            self.slots[i] != 0
                && self.updates[i]
                && !self.connected.contains(&self.bound[i])
                && read(self.slots[i]) != self.bound[i]
        })
    }

    /// Such a field keeps its tensor, which carries the parameter's tape id:
    /// the step that first reads it reaches the parameter, and the sync after
    /// that backward copies it in.
    fn tag_unreached_updates(&mut self) {
        let unreached: Vec<usize> = self.unreached_updates().collect();
        for i in unreached {
            let (slot, p) = (self.slots[i], self.bound[i]);
            let mut x = read(slot);
            let id = NslTensor::from_ptr_ref(p).tape_id;
            if x == 0 || id == 0 || self.tensors.contains(&x) || mismatch(p, x).is_some() {
                continue;
            }
            if !matches_storage(x, p) {
                x = copy_like(x, p);
                self.lend(slot, x);
                tensor::nsl_tensor_free(x);
            }
            NslTensor::from_ptr(x).tape_id = id;
        }
    }

    /// Copy what the followed fields hold into the parameters.
    fn store(&mut self) {
        let followed: Vec<usize> =
            (0..self.slots.len()).filter(|&i| self.slots[i] != 0).collect();
        if followed.iter().all(|&i| read(self.slots[i]) == self.bound[i]) {
            return;
        }
        for &i in &followed {
            let x = read(self.slots[i]);
            if self.rebinds(x, self.bound[i]) {
                if self.windowed {
                    self.die_windowed(i);
                }
                self.bound[i] = x;
            }
        }
        // (weight, the paths bound to it whose field holds something else)
        let mut stored: Vec<(i64, Vec<usize>)> = Vec::new();
        for i in followed {
            let x = read(self.slots[i]);
            let p = self.bound[i];
            if x == 0 || x == p || !self.connected.contains(&p) {
                continue;
            }
            match stored.iter_mut().find(|(q, _)| *q == p) {
                Some((_, paths)) => paths.push(i),
                None => stored.push((p, vec![i])),
            }
        }
        let owners: HashSet<i64> = self
            .tensors
            .iter()
            .map(|&p| crate::autodiff::storage_owner(p))
            .collect();
        // Every source is made before a parameter is written: a value may be a
        // view of one (`m.w = m.w.transpose(0, 1)`).
        // (parameter, value, whether it is ours to free, paths)
        let mut writes: Vec<(i64, i64, bool, Vec<usize>)> = Vec::new();
        for (p, paths) in stored {
            let value = read(self.slots[paths[0]]);
            if let Some(why) = mismatch(p, value) {
                die(format_args!(
                    "cannot train `{}`: {why}. Training updates a parameter in place, so its \
                     shape and dtype stay. For state that is not trained, declare the field \
                     `Buffer<...>` or start its name with `_`.",
                    self.names[paths[0]]
                ));
            }
            if self.windowed {
                self.die_windowed(paths[0]);
            }
            // `param_dtype=`: the tensor holds only what its GEMMs read, and
            // the optimizer state the rest.
            if crate::param_storage::lookup(p).is_some() {
                die(format_args!(
                    "cannot assign the parameter `{}` during training with param_dtype=, which keeps \
                     part of its value in optimizer state. Drop param_dtype=.",
                    self.names[paths[0]]
                ));
            }
            let shares = owners.contains(&crate::autodiff::storage_owner(value));
            let (source, ours) = if !shares && matches_storage(value, p) {
                (value, false)
            } else {
                (copy_like(value, p), true)
            };
            writes.push((p, source, ours, paths));
        }
        for &(p, source, _, _) in &writes {
            tensor::nsl_tensor_copy_data(p, source);
        }
        for (p, source, ours, paths) in writes {
            if ours {
                tensor::nsl_tensor_free(source);
            }
            for i in paths {
                if read(self.slots[i]) != p {
                    self.lend(self.slots[i], p);
                }
            }
        }
    }

    fn die_windowed(&self, path: usize) -> ! {
        die(format_args!(
            "cannot assign the parameter `{}` during training with --layerwise-accum, which \
             differentiates at the end of the window. Remove the flag.",
            self.names[path]
        ));
    }

    /// Move what the accumulator of a rebound path holds to the accumulator of
    /// the parameter the path now reads.
    fn fold_rebound(&self, accum: i64) {
        let accum = list_items(accum);
        for i in 0..self.bound.len().min(accum.len()) {
            if self.bound[i] == self.params[i] {
                continue;
            }
            let Some(to) = self.params.iter().position(|&p| p == self.bound[i]) else {
                continue;
            };
            if to < accum.len() {
                tensor::nsl_tensor_scalar_mul_add_inplace(accum[to], accum[i], 1.0);
                tensor::nsl_tensor_mul_scalar_inplace(accum[i], 0.0);
            }
        }
    }

    /// A tensor was just stored in the field at `slot`, if that is one of
    /// these. Returns false if it is not. `in_method`: by a model's method.
    fn written(&mut self, slot: i64, in_method: bool, update: bool) -> bool {
        let Some(at) = self.slots.iter().position(|&s| s != 0 && s & !SIDE_TABLE == slot) else {
            let found = self.constants.iter_mut().find(|(s, _)| s & !SIDE_TABLE == slot);
            let Some((_, stored)) = found else {
                return false;
            };
            *stored |= crate::autodiff::is_tape_open();
            return true;
        };
        let slot = self.slots[at];
        let x = read(slot);
        let p = self.bound[at];
        self.updates[at] = update;
        if x == 0 {
            return true;
        }
        self.keep(x);
        let mut value = x;
        if x != p && self.tensors.contains(&x) {
            // Another parameter's tensor. Between two weights this is a
            // rebinding, made at the sync; a field that is no weight simply
            // holds that tensor. Only a weight takes a copy of its values, so
            // that later in-place writes and the gradient of what reads it
            // reach the copy and not `x`.
            if self.rebinds(x, p) || !self.connected.contains(&p) || mismatch(p, x).is_some() {
                return true;
            }
            value = copy_like(x, p);
            let copied = crate::autodiff::Store {
                in_method: false,
                update: false,
                from_field: true,
                constants: &[],
            };
            let id = match crate::autodiff::is_tape_open() {
                true => match crate::autodiff::classify_stored(value, p, &copied) {
                    crate::autodiff::Stored::Weight { id } => id,
                    crate::autodiff::Stored::State => None,
                },
                false => None,
            };
            if let Some(id) = id {
                NslTensor::from_ptr(value).tape_id = id;
            }
            self.lend(slot, value);
            tensor::nsl_tensor_free(value);
        } else if x != p && crate::autodiff::is_tape_open() {
            // Neither data nor another weight: the buffers, and the updated
            // fields of weights the loss does not read.
            let constants: Vec<i64> = self
                .constants
                .iter()
                .filter(|&&(_, stored)| !stored)
                .map(|&(s, _)| read(s))
                .chain(self.unreached_updates().filter(|&i| i != at).map(|i| read(self.slots[i])))
                .filter(|&t| t != 0)
                .collect();
            let holds = |s: i64| s != 0 && s & !SIDE_TABLE != slot & !SIDE_TABLE && read(s) == x;
            let from_field = self.slots.iter().any(|&s| holds(s))
                || self.constants.iter().any(|&(s, _)| holds(s));
            let store = crate::autodiff::Store {
                in_method,
                update,
                from_field,
                constants: &constants,
            };
            match crate::autodiff::classify_stored(x, p, &store) {
                crate::autodiff::Stored::State => {
                    for s in &mut self.slots {
                        if *s & !SIDE_TABLE == slot & !SIDE_TABLE {
                            *s = 0;
                        }
                    }
                    return true;
                }
                // File the gradient of what reads the field under the
                // parameter: what PyTorch gives after `w.copy_(x)` under
                // `no_grad`. The copy into the parameter is made by the sync
                // after the backward, so that
                // `let w0 = m.w; m.w = m.w + e; ...; m.w = w0` still finds the
                // old values in `w0`. The field gets a tensor of its own to
                // carry the id: `x` may have a name that is read later.
                crate::autodiff::Stored::Weight { id: Some(id) }
                    if (self.is_weight(p) || update) && mismatch(p, x).is_none() =>
                {
                    value = copy_like(x, p);
                    NslTensor::from_ptr(value).tape_id = id;
                    self.lend(slot, value);
                    tensor::nsl_tensor_free(value);
                }
                crate::autodiff::Stored::Weight { .. } => {}
            }
        }
        // The other fields bound to the parameter are the same weight.
        if self.is_weight(p) {
            let same_field = |s: i64| s & !SIDE_TABLE == slot & !SIDE_TABLE;
            for i in 0..self.slots.len() {
                let other = self.slots[i];
                if self.bound[i] != p || other == 0 || same_field(other) {
                    continue;
                }
                let held = read(other);
                if held != value && !self.rebinds(held, p) {
                    self.lend(other, value);
                }
            }
        }
        true
    }
}

/// The train backward reached the parameter `param`: a gradient that happens
/// to be zero (an adapter whose other half is zero) does not make it state.
pub(crate) fn reached(param: i64) {
    ACTIVE.with(|a| {
        for &ptr in a.borrow().iter() {
            // SAFETY: live until `nsl_train_params_free` takes it off the list.
            let train = unsafe { &mut *ptr };
            if train.tensors.contains(&param) {
                train.connected.insert(param);
            }
        }
    });
}

/// Start following the fields of a train block's parameters. `slots` points at
/// `count` field addresses, in `param_list` order where the list was built from
/// the same paths, and `names` is their paths, one a line.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_train_params_new(
    param_list: i64,
    slots: i64,
    names: i64,
    count: i64,
    windowed: i8,
) -> i64 {
    // SAFETY: a NUL-terminated string in the program's data.
    let names = unsafe { CStr::from_ptr(names as *const c_char) }.to_string_lossy();
    let names: Vec<String> = names.split('\n').map(str::to_owned).collect();
    // SAFETY: codegen stored `count` addresses there.
    let mut slots =
        unsafe { std::slice::from_raw_parts(slots as *const i64, count.max(0) as usize) }.to_vec();
    let constants = slots.split_off(names.len());
    // A field that holds no tensor here is not trained: its parameter is the
    // placeholder the list holds for it, and the field is not followed.
    let listed = list_items(param_list);
    let mut params = Vec::with_capacity(slots.len());
    for (i, slot) in slots.iter_mut().enumerate() {
        let mut p = read(*slot);
        if p == 0 {
            *slot = 0;
            p = listed.get(i).copied().unwrap_or(0);
        }
        params.push(p);
    }
    for &p in &params {
        tensor::nsl_tensor_retain(p);
    }
    let train = Box::into_raw(Box::new(TrainParams {
        param_list,
        names,
        constants: constants.into_iter().map(|s| (s, false)).collect(),
        updates: vec![false; slots.len()],
        slots,
        tensors: params.iter().copied().collect(),
        bound: params.clone(),
        params,
        connected: HashSet::new(),
        backwards: 0,
        windowed: windowed != 0,
        lent: Vec::new(),
    }));
    ACTIVE.with(|a| a.borrow_mut().push(train));
    train as i64
}

fn train(handle: i64) -> &'static mut TrainParams {
    // SAFETY: the pointer `nsl_train_params_new` returned, not yet freed; one
    // thread runs a train block, and these calls do not re-enter.
    unsafe { &mut *(handle as *mut TrainParams) }
}

/// The loss reaches the parameter at `index`, as the step's differentiation plan
/// says under source AD, where a gradient list may not show it.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_train_params_connect(handle: i64, index: i64) {
    let train = train(handle);
    if let Some(&p) = train.params.get(index as usize) {
        train.connected.insert(p);
    }
}

/// Copy into the parameters what the program assigned to their fields, and put
/// the parameters back. `slots` is where the fields are now. After a backward
/// (`after` is [`AFTER_BACKWARD`] or [`AFTER_BACKWARD_BY_PATH`]) `grads` is a
/// list aligned with `param_list` that holds this step's gradients, or the
/// window's gradients so far.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_train_params_sync(handle: i64, slots: i64, grads: i64, after: i8) {
    let train = train(handle);
    let by_path = after == AFTER_BACKWARD_BY_PATH;
    let backward = by_path || after == AFTER_BACKWARD;
    if backward {
        train.backwards += 1;
        // For what neither the tape nor the differentiation plan reported:
        // once, since reading every gradient costs.
        if train.backwards == 1 {
            train.note_gradients(grads, by_path);
        }
    }
    // SAFETY: codegen stored one address per path there.
    let now = unsafe {
        std::slice::from_raw_parts(slots as *const i64, train.params.len() + train.constants.len())
    };
    let (now, constants) = now.split_at(train.params.len());
    for (constant, &slot) in train.constants.iter_mut().zip(constants) {
        *constant = (slot, false);
    }
    train.follow_moved(now, backward && train.backwards == 1);
    train.store();
    train.tag_unreached_updates();
    if by_path {
        train.fold_rebound(grads);
    }
    train.release_lent();
}

/// The end of the train block: release the references on the parameters. What
/// is in `lent` here was stored by a callback that is returning, whose result
/// may still read it, so it is left alive.
#[unsafe(no_mangle)]
pub extern "C" fn nsl_train_params_free(handle: i64) {
    let ptr = handle as *mut TrainParams;
    ACTIVE.with(|a| a.borrow_mut().retain(|&t| t != ptr));
    // SAFETY: from `Box::into_raw`, freed once.
    let train = unsafe { Box::from_raw(ptr) };
    for &p in &train.params {
        tensor::nsl_tensor_free(p);
    }
}

/// The flags of [`nsl_train_param_written`]: a method of a model did the store,
/// and the value was computed from the field it was stored in and no other
/// tensor.
const BY_METHOD: i8 = 1;
const UPDATE: i8 = 2;

/// After a tensor is stored in a model field: keep the fields of a train
/// block's parameter together (see [`TrainParams::written`]).
#[unsafe(no_mangle)]
pub extern "C" fn nsl_train_param_written(slot: i64, flags: i8) {
    ACTIVE.with(|a| {
        for &ptr in a.borrow().iter().rev() {
            // SAFETY: live until `nsl_train_params_free` takes it off the list.
            let train = unsafe { &mut *ptr };
            if train.written(slot, flags & BY_METHOD != 0, flags & UPDATE != 0) {
                return;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::list::{nsl_list_new, nsl_list_push};

    /// A `param_dtype=` parameter keeps part of its value in optimizer state,
    /// so what a program assigns to its field cannot be copied into it. In a
    /// child process: the refusal aborts.
    #[test]
    fn assigning_a_bf16_stored_parameter_is_refused() {
        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .args([
                "train_params::tests::zz_assigned_stored_parameter_child",
                "--exact",
                "--nocapture",
                "--include-ignored",
            ])
            .env("NSL_TRAIN_PARAMS_STORED_CHILD", "1")
            .output()
            .expect("re-exec the lib test binary");
        let all = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!out.status.success(), "{all}");
        assert!(
            all.contains("cannot assign the parameter `w` during training with param_dtype="),
            "{all}"
        );
    }

    /// An adapter's side table owns one reference on what a slot holds, so
    /// putting the parameter back releases the one on what was stored there.
    #[test]
    fn putting_a_parameter_back_in_an_adapter_slot_releases_what_was_stored() {
        use std::sync::atomic::Ordering;
        let tensor = || crate::cpu::create_tensor_with_shape_rs_dtype(&[4], tensor::DTYPE_F32);
        let refs = |t: i64| NslTensor::from_ptr_ref(t).refcount.load(Ordering::SeqCst);
        let (p, x) = (tensor(), tensor());
        let list = nsl_list_new();
        nsl_list_push(list, p);
        let table = Box::into_raw(Box::new(p));
        let slots = [table as i64 | SIDE_TABLE];
        let handle =
            nsl_train_params_new(list, slots.as_ptr() as i64, c"w".as_ptr() as i64, 1, 0);
        nsl_train_params_connect(handle, 0);
        // What the program's store does: release the slot's reference and
        // move `x` in. The test keeps a reference of its own to look at it.
        tensor::nsl_tensor_retain(x);
        tensor::nsl_tensor_free(p);
        // SAFETY: `table` is live until it is boxed again below.
        unsafe { *table = x };
        nsl_train_params_sync(handle, slots.as_ptr() as i64, 0, 0);
        // SAFETY: as above.
        assert_eq!(unsafe { *table }, p);
        assert_eq!(refs(x), 1);
        nsl_train_params_free(handle);
        assert_eq!(refs(p), 1);
        tensor::nsl_tensor_free(p);
        tensor::nsl_tensor_free(x);
        crate::list::nsl_list_free(list);
        // SAFETY: from `Box::into_raw`, freed once.
        drop(unsafe { Box::from_raw(table) });
    }

    #[test]
    #[ignore = "child process of assigning_a_bf16_stored_parameter_is_refused"]
    fn zz_assigned_stored_parameter_child() {
        if std::env::var("NSL_TRAIN_PARAMS_STORED_CHILD").is_err() {
            return;
        }
        let tensor = || crate::cpu::create_tensor_with_shape_rs_dtype(&[4], tensor::DTYPE_F32);
        let (p, x) = (tensor(), tensor());
        let list = nsl_list_new();
        nsl_list_push(list, p);
        let idx = nsl_list_new();
        nsl_list_push(idx, 0);
        crate::param_storage::nsl_param_store_bf16(list, idx, nsl_abi::wire::param_storage::SPLIT);
        let mut model_field = p;
        let slots = [&mut model_field as *mut i64 as i64];
        let handle =
            nsl_train_params_new(list, slots.as_ptr() as i64, c"w".as_ptr() as i64, 1, 0);
        nsl_train_params_connect(handle, 0);
        // SAFETY: `model_field` is live until the end of the function.
        unsafe { *(slots[0] as *mut i64) = x };
        nsl_train_params_sync(handle, slots.as_ptr() as i64, 0, 0);
    }
}
