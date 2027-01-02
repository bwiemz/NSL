//! The runtime-function table: every `extern "C"` symbol the codegen can
//! emit a call to, declared ONCE, in a form each consumer expands without
//! parsing text (roadmap A3, step 1 of the design in
//! `docs/superpowers/specs/2026-09-08-a3-abi-extern-table-design.md`).
//!
//! The table is the X-macro [`for_each_runtime_fn!`]: a consumer passes the
//! name of its own `macro_rules!` and receives every row as tokens. Three
//! consumers exist today:
//!
//! * `nsl-abi` itself builds [`RUNTIME_ABI`], the table as data (`FnDecl`),
//!   for the cross-check, the generators and the tests;
//! * `nsl-codegen` (`builtins/mod.rs`) renders each row as a Cranelift
//!   signature — the declarations it used to keep in fourteen hand-written
//!   `RUNTIME_FUNCTIONS*` tables;
//! * `nsl-runtime` (`abi_check.rs`) renders each row as a compile-time
//!   assertion that the named implementation has that signature, checked by
//!   `rustc` through [`crate::typed`].
//!
//! # Row grammar
//!
//! ```text
//! [group] name(param, …) -> ret = module::path::name [interop];
//! ```
//!
//! * `group` — the subsystem the row belongs to; the groups are the former
//!   table files (`memory`, `io`, `scalar`, `collections`, `tensor` for what
//!   a program calls directly; `abi_tensor`, `training`, `optimizer`,
//!   `distributed`, `inference`, `quantization`, `diagnostics`,
//!   `abi_memory`, `interop` for the implementation surface behind it).
//! * `param`/`ret` — the ABI scalar, spelled `i64`, `i32`, `i8`, `f64`,
//!   `f32`; `()` for no return value. This is the register class and width
//!   ([`AbiScalar`]), which is what the calling convention sees: a runtime
//!   implementation may spell an `i64` slot as `u64`, `usize` or a raw
//!   pointer, and the typed check accepts those (see [`crate::typed`]).
//! * `module::path::name` — the implementation's path inside `nsl-runtime`,
//!   relative to the crate root, so the runtime's rendering can name it.
//! * `[interop]` — the implementation lives in a module behind the runtime's
//!   `interop` feature; without the feature the symbol is the stub of the
//!   same name in `interop_stubs`.
//!
//! Row order is the order the codegen declares the functions in, which the
//! emitted CLIF never observes (see `builtins/mod.rs`); the grouping and the
//! comments are carried over from the tables the rows were generated from.
//!
//! # Adding a runtime function
//!
//! Implement the `#[unsafe(no_mangle)] extern "C" fn` in `nsl-runtime`, then
//! add one row here, in the group its subject belongs to. Nothing else is
//! edited: the codegen declares it and the runtime's build checks it
//! (`abi_check.rs` casts the implementation to the row's signature, so a
//! disagreement in arity, register class or path fails `cargo build -p
//! nsl-runtime` naming the function).

use crate::AbiScalar;

/// One row of the table, as data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FnDecl {
    /// The subsystem group (see the module docs).
    pub group: &'static str,
    /// The link symbol.
    pub name: &'static str,
    /// Parameter register classes, in order.
    pub params: &'static [AbiScalar],
    /// Return register class; `None` for no return value.
    pub ret: Option<AbiScalar>,
    /// The implementation's path inside `nsl-runtime`, as segments after
    /// `crate`.
    pub path: &'static [&'static str],
    /// Whether the implementation is behind an `interop-*` runtime feature.
    pub interop: bool,
    /// Optional runtime Cargo feature gating this symbol's implementation.
    pub feature: Option<&'static str>,
}

/// Map a row's scalar spelling to an [`AbiScalar`] value.
#[macro_export]
macro_rules! abi_scalar {
    (i64) => { $crate::AbiScalar::Int(64) };
    (i32) => { $crate::AbiScalar::Int(32) };
    (i16) => { $crate::AbiScalar::Int(16) };
    (i8) => { $crate::AbiScalar::Int(8) };
    (f64) => { $crate::AbiScalar::Float(64) };
    (f32) => { $crate::AbiScalar::Float(32) };
}

/// Map a row's return spelling to an `Option<AbiScalar>` value.
#[macro_export]
macro_rules! abi_ret {
    (()) => { ::core::option::Option::None };
    ($t:ident) => { ::core::option::Option::Some($crate::abi_scalar!($t)) };
}

/// `true` when a row carries an `[interop_*]` flag.
#[doc(hidden)]
#[macro_export]
macro_rules! __abi_is_interop {
    () => { false };
    (interop) => { true };
    (interop_hub) => { true };
    (interop_onnx) => { true };
    ($other:ident) => { false };
}

/// Optional Cargo feature name for a row's `[feature]` tag.
#[doc(hidden)]
#[macro_export]
macro_rules! __abi_feature_name {
    () => { ::core::option::Option::None };
    (interop) => { ::core::option::Option::Some("interop") };
    (interop_hub) => { ::core::option::Option::Some("interop-hub") };
    (interop_onnx) => { ::core::option::Option::Some("interop-onnx") };
    (experimental_wrga) => { ::core::option::Option::Some("experimental-wrga") };
    (experimental_cfie) => { ::core::option::Option::Some("experimental-cfie") };
    (experimental_csha) => { ::core::option::Option::Some("experimental-csha") };
    (experimental_cpdt) => { ::core::option::Option::Some("experimental-cpdt") };
    (experimental_cpkd) => { ::core::option::Option::Some("experimental-cpkd") };
}

macro_rules! __decl_runtime_abi {
    ($([$g:ident] $n:ident ($($p:ident),*) -> $r:tt = $($seg:ident)::+ $([$f:ident])? ;)*) => {
        /// The table as data: one [`FnDecl`] per row, in row order.
        pub static RUNTIME_ABI: &[FnDecl] = &[
            $(FnDecl {
                group: stringify!($g),
                name: stringify!($n),
                params: &[$($crate::abi_scalar!($p)),*],
                ret: $crate::abi_ret!($r),
                path: &[$(stringify!($seg)),+],
                interop: $crate::__abi_is_interop!($($f)?),
                feature: $crate::__abi_feature_name!($($f)?),
            },)*
        ];
    };
}

/// The table. Invoke with the name of a `macro_rules!` that accepts the row
/// grammar in the module docs; it receives every row in one invocation.
#[macro_export]
macro_rules! for_each_runtime_fn {
    ($m:ident) => {
        $m! {

            // ── memory (was builtins/memory.rs) ──
            // Memory
            [memory] nsl_alloc(i64) -> i64 = memory::nsl_alloc;
            [memory] nsl_free(i64) -> () = memory::nsl_free;
            // References to function values; see `nsl-runtime/src/closure.rs`.
            [memory] nsl_closure_retain(i64) -> () = closure::nsl_closure_retain;
            [memory] nsl_closure_release(i64) -> () = closure::nsl_closure_release;

            // ── io (was builtins/io.rs) ──
            // Print
            [io] nsl_print_int(i64) -> () = print::nsl_print_int;
            [io] nsl_print_float(f64) -> () = print::nsl_print_float;
            [io] nsl_print_str(i64) -> () = print::nsl_print_str;
            [io] nsl_print_bool(i8) -> () = print::nsl_print_bool;
            // Stdin I/O
            [io] nsl_read_line() -> i64 = io::nsl_read_line;
            // File I/O
            [io] nsl_read_file(i64) -> i64 = file_io::nsl_read_file;
            [io] nsl_write_file(i64, i64) -> () = file_io::nsl_write_file;
            [io] nsl_append_file(i64, i64) -> () = file_io::nsl_append_file;
            [io] nsl_file_exists(i64) -> i8 = file_io::nsl_file_exists;
            // Command-line args
            [io] nsl_args_init(i32, i64) -> () = args::nsl_args_init;
            [io] nsl_args() -> i64 = args::nsl_args;

            // ── scalar (was builtins/scalar.rs) ──
            // Power
            [scalar] nsl_pow_int(i64, i64) -> i64 = power::nsl_pow_int;
            [scalar] nsl_pow_float(f64, f64) -> f64 = power::nsl_pow_float;
            // Floored division and remainder
            [scalar] nsl_float_floordiv(f64, f64) -> f64 = tensor::array_ops::nsl_float_floordiv;
            [scalar] nsl_float_mod(f64, f64) -> f64 = tensor::array_ops::nsl_float_mod;
            [scalar] nsl_integer_zero_division(i64) -> () = tensor::array_ops::nsl_integer_zero_division;
            // Type conversions
            [scalar] nsl_str_to_int(i64) -> i64 = string::nsl_str_to_int;
            [scalar] nsl_str_to_float(i64) -> f64 = string::nsl_str_to_float;
            [scalar] nsl_str_len(i64) -> i64 = string::nsl_str_len;
            // Math
            [scalar] nsl_log(f64) -> f64 = math::nsl_log;
            [scalar] nsl_exp(f64) -> f64 = math::nsl_exp;
            [scalar] nsl_sin(f64) -> f64 = math::nsl_sin;
            [scalar] nsl_cos(f64) -> f64 = math::nsl_cos;
            [scalar] nsl_float_round_digits(f64, i64) -> f64 = math::nsl_float_round_digits;
            [scalar] nsl_int_round_digits(i64, i64) -> i64 = math::nsl_int_round_digits;
            // Assert & Exit & Error Slot
            [scalar] nsl_assert(i8, i64) -> () = assert::nsl_assert;
            [scalar] nsl_exit(i64) -> () = assert::nsl_exit;
            [scalar] nsl_error_set(i64, i64, i64) -> () = context::nsl_error_set;
            [scalar] nsl_error_has() -> i8 = context::nsl_error_has;
            [scalar] nsl_error_tag() -> i64 = context::nsl_error_tag;
            [scalar] nsl_error_take() -> i64 = context::nsl_error_take;
            [scalar] nsl_error_abort_if_uncaught() -> () = context::nsl_error_abort_if_uncaught;
            // Assert functions (M15 test framework)
            [scalar] nsl_assert_eq_int(i64, i64, i64, i64) -> () = assert::nsl_assert_eq_int;
            [scalar] nsl_assert_eq_float(f64, f64, i64, i64) -> () = assert::nsl_assert_eq_float;
            [scalar] nsl_assert_close(i64, i64, f64, f64, i64, i64) -> () = assert::nsl_assert_close;

            // ── collections (was builtins/collections.rs) ──
            // List
            [collections] nsl_list_new() -> i64 = list::nsl_list_new;
            [collections] nsl_list_push(i64, i64) -> () = list::nsl_list_push;
            [collections] nsl_list_push_owned(i64, i64) -> () = list::nsl_list_push_owned;
            [collections] nsl_list_push_shared(i64, i64) -> () = list::nsl_list_push_shared;
            [collections] nsl_list_get(i64, i64) -> i64 = list::nsl_list_get;
            [collections] nsl_list_get_tensor(i64, i64) -> i64 = list::nsl_list_get_tensor;
            [collections] nsl_list_get_shared(i64, i64) -> i64 = list::nsl_list_get_shared;
            [collections] nsl_list_snapshot(i64, i64) -> i64 = list::nsl_list_snapshot;
            [collections] nsl_list_len(i64) -> i64 = list::nsl_list_len;
            [collections] nsl_list_set(i64, i64, i64) -> () = list::nsl_list_set;
            [collections] nsl_list_set_owned(i64, i64, i64) -> () = list::nsl_list_set_owned;
            [collections] nsl_list_set_shared(i64, i64, i64) -> () = list::nsl_list_set_shared;
            [collections] nsl_list_contains(i64, i64, i64) -> i8 = value::nsl_list_contains;
            [collections] nsl_list_free(i64) -> () = list::nsl_list_free;
            [collections] nsl_list_release(i64) -> () = list::nsl_list_release;
            // A list of strs that nothing else holds, freed with them
            [collections] nsl_list_free_strs(i64) -> () = list::nsl_list_free_strs;
            // A list of tensors that holds a reference to each element
            [collections] nsl_list_release_tensors(i64) -> () = list::nsl_list_release_tensors;
            [collections] nsl_list_replace_tensor(i64, i64, i64) -> () = list::nsl_list_replace_tensor;
            // Tuples
            [collections] nsl_tuple_mark(i64, i64, i64) -> () = list::nsl_tuple_mark;
            [collections] nsl_tuple_retain(i64) -> () = list::nsl_tuple_retain;
            [collections] nsl_tuple_release(i64) -> () = list::nsl_tuple_release;
            // String
            [collections] nsl_str_concat(i64, i64) -> i64 = string::nsl_str_concat;
            [collections] nsl_int_to_str(i64) -> i64 = string::nsl_int_to_str;
            [collections] nsl_float_to_str(f64) -> i64 = string::nsl_float_to_str;
            [collections] nsl_bool_to_str(i8) -> i64 = string::nsl_bool_to_str;
            // Range
            [collections] nsl_range(i64, i64, i64) -> i64 = range::nsl_range;
            // Dict
            [collections] nsl_dict_new() -> i64 = dict::nsl_dict_new;
            [collections] nsl_dict_set_str(i64, i64, i64) -> () = dict::nsl_dict_set_str;
            [collections] nsl_dict_set_owned(i64, i64, i64) -> () = dict::nsl_dict_set_owned;
            [collections] nsl_dict_get_str(i64, i64) -> i64 = dict::nsl_dict_get_str;
            [collections] nsl_dict_peek_str(i64, i64) -> i64 = dict::nsl_dict_peek_str;
            [collections] nsl_dict_len(i64) -> i64 = dict::nsl_dict_len;
            [collections] nsl_dict_contains(i64, i64) -> i8 = dict::nsl_dict_contains;
            [collections] nsl_dict_keys(i64) -> i64 = dict::nsl_dict_keys;
            [collections] nsl_dict_free(i64) -> () = dict::nsl_dict_free;
            [collections] nsl_dict_free_tensor_values(i64) -> () = dict::nsl_dict_free_tensor_values;
            // String comparison
            [collections] nsl_str_eq(i64, i64) -> i64 = string_ops::nsl_str_eq;
            // String repeat & slice
            [collections] nsl_str_repeat(i64, i64) -> i64 = string_ops::nsl_str_repeat;
            [collections] nsl_list_slice(i64, i64, i64, i64) -> i64 = list::nsl_list_slice;
            [collections] nsl_str_slice(i64, i64, i64, i64) -> i64 = string_ops::nsl_str_slice;
            // String methods
            [collections] nsl_str_upper(i64) -> i64 = string::nsl_str_upper;
            [collections] nsl_str_lower(i64) -> i64 = string::nsl_str_lower;
            [collections] nsl_str_strip(i64) -> i64 = string::nsl_str_strip;
            [collections] nsl_str_split(i64, i64) -> i64 = string::nsl_str_split;
            [collections] nsl_str_split_max(i64, i64, i64) -> i64 = string::nsl_str_split_max;
            [collections] nsl_str_strip_chars(i64, i64) -> i64 = string::nsl_str_strip_chars;
            [collections] nsl_str_join(i64, i64) -> i64 = string::nsl_str_join;
            [collections] nsl_str_replace(i64, i64, i64) -> i64 = string::nsl_str_replace;
            [collections] nsl_str_find(i64, i64) -> i64 = string::nsl_str_find;
            [collections] nsl_str_startswith(i64, i64) -> i8 = string::nsl_str_startswith;
            [collections] nsl_str_endswith(i64, i64) -> i8 = string::nsl_str_endswith;
            [collections] nsl_str_contains(i64, i64) -> i8 = string::nsl_str_contains;
            // Higher-order functions. Third arg = ret_is_bool: the function
            // pointer is invoked as fn(i64)->i64, but a bool-returning NSL fn
            // compiles to an I8 return whose upper register bits are undefined —
            // the runtime masks to the low byte when this flag is set (hof.rs).
            [collections] nsl_enumerate(i64) -> i64 = hof::nsl_enumerate;
            [collections] nsl_zip(i64, i64) -> i64 = hof::nsl_zip;
            [collections] nsl_sorted(i64, i64) -> i64 = value::nsl_sorted;
            [collections] nsl_sorted_by(i64, i64, i64, i64) -> i64 = value::nsl_sorted_by;
            [collections] nsl_value_to_str(i64, i64) -> i64 = value::nsl_value_to_str;
            // Subscripts and loops over a value of unknown type
            [collections] nsl_value_get(i64, i64) -> i64 = value::nsl_value_get;
            [collections] nsl_value_len(i64) -> i64 = value::nsl_value_len;
            [collections] nsl_value_slice(i64, i64, i64, i64) -> i64 = value::nsl_value_slice;
            [collections] nsl_value_eq(i64, i64, i64) -> i8 = value::nsl_value_eq;
            [collections] nsl_str_cmp(i64, i64) -> i64 = value::nsl_str_cmp;
            [collections] nsl_reversed(i64) -> i64 = hof::nsl_reversed;
            // String deallocation (M15)
            [collections] nsl_string_free(i64) -> () = string::nsl_string_free;

            // ── tensor (was builtins/tensor.rs) ──
            // Tensor creation
            [tensor] nsl_tensor_zeros(i64) -> i64 = tensor::creation::nsl_tensor_zeros;
            [tensor] nsl_tensor_ones(i64) -> i64 = tensor::creation::nsl_tensor_ones;
            [tensor] nsl_tensor_rand(i64) -> i64 = tensor::creation::nsl_tensor_rand;
            [tensor] nsl_tensor_randn(i64) -> i64 = tensor::creation::nsl_tensor_randn;
            // C5 step 3: creation in a chosen dtype (f64 when an annotation picks it)
            [tensor] nsl_tensor_zeros_dtype(i64, i64) -> i64 = tensor::creation::nsl_tensor_zeros_dtype;
            [tensor] nsl_tensor_ones_dtype(i64, i64) -> i64 = tensor::creation::nsl_tensor_ones_dtype;
            [tensor] nsl_tensor_rand_dtype(i64, i64) -> i64 = tensor::creation::nsl_tensor_rand_dtype;
            [tensor] nsl_tensor_randn_dtype(i64, i64) -> i64 = tensor::creation::nsl_tensor_randn_dtype;
            [tensor] nsl_tensor_full_dtype(i64, f64, i64) -> i64 = tensor::creation::nsl_tensor_full_dtype;
            [tensor] nsl_tensor_arange_dtype(f64, f64, f64, i64) -> i64 = tensor::creation::nsl_tensor_arange_dtype;
            // Tensor element access
            [tensor] nsl_tensor_get(i64, i64) -> f64 = tensor::nsl_tensor_get;
            [tensor] nsl_tensor_set(i64, i64, f64) -> () = tensor::nsl_tensor_set;
            [tensor] nsl_tensor_set_compound(i64, i64, f64, f64) -> () = tensor::nsl_tensor_set_compound;
            // Tensor shape ops
            [tensor] nsl_tensor_shape(i64) -> i64 = tensor::shape_ops::nsl_tensor_shape;
            [tensor] nsl_tensor_shape_dim(i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_shape_dim;
            // M28: Dynamic shape assertions
            [tensor] nsl_tensor_assert_dim(i64, i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_assert_dim;
            [tensor] nsl_tensor_assert_dim_bound(i64, i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_assert_dim_bound;
            [tensor] nsl_tensor_ndim(i64) -> i64 = tensor::shape_ops::nsl_tensor_ndim;
            // PCA Stage C: non-aborting shape probe (0 for out-of-range dims).
            [tensor] nsl_tensor_dim_or_zero(i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_dim_or_zero;
            [tensor] nsl_tensor_len(i64) -> i64 = tensor::shape_ops::nsl_tensor_len;
            [tensor] nsl_tensor_get_dtype(i64) -> i64 = tensor::shape_ops::nsl_tensor_get_dtype;
            [tensor] nsl_tensor_reshape(i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_reshape;
            [tensor] nsl_tensor_transpose(i64, i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_transpose;
            // Tensor arithmetic (elementwise)
            [tensor] nsl_tensor_add(i64, i64, i8) -> i64 = tensor::arithmetic::nsl_tensor_add;
            [tensor] nsl_tensor_sub(i64, i64, i8) -> i64 = tensor::arithmetic::nsl_tensor_sub;
            [tensor] nsl_tensor_mul(i64, i64, i8) -> i64 = tensor::arithmetic::nsl_tensor_mul;
            [tensor] nsl_tensor_div(i64, i64, i8) -> i64 = tensor::arithmetic::nsl_tensor_div;
            [tensor] nsl_tensor_neg(i64) -> i64 = tensor::arithmetic::nsl_tensor_neg;
            // Tensor scalar ops
            [tensor] nsl_tensor_add_scalar(i64, f64, i8) -> i64 = tensor::arithmetic::nsl_tensor_add_scalar;
            [tensor] nsl_tensor_mul_scalar(i64, f64, i8) -> i64 = tensor::arithmetic::nsl_tensor_mul_scalar;
            // Scalar-immediate siblings (MFU campaign C3): x / s and x - s with the
            // scalar as an argument instead of a broadcast-materialized tensor.
            [tensor] nsl_tensor_div_scalar(i64, f64, i8) -> i64 = tensor::arithmetic::nsl_tensor_div_scalar;
            [tensor] nsl_tensor_sub_scalar(i64, f64, i8) -> i64 = tensor::arithmetic::nsl_tensor_sub_scalar;
            // Dispatching scalar-immediate entry (review fix): f32 -> the dedicated
            // scalar kernel; any other dtype -> the literal decomposed baseline
            // (identical to it, including its mixed-dtype refusal, C5 step 4).
            // (tensor, f64 scalar, descriptor-v1 opcode) -> result handle.
            [tensor] nsl_tensor_scalar_rhs(i64, f64, i64) -> i64 = tensor::fused_chain::nsl_tensor_scalar_rhs;
            // Tensor matmul
            [tensor] nsl_tensor_matmul(i64, i64, i8) -> i64 = tensor::arithmetic::nsl_tensor_matmul;
            // Tensor reductions (return scalar tensor ptr, not f64)
            [tensor] nsl_tensor_sum(i64) -> i64 = tensor::reduction::nsl_tensor_sum;
            [tensor] nsl_tensor_mean(i64) -> i64 = tensor::reduction::nsl_tensor_mean;
            // Tensor scalar extraction
            [tensor] nsl_tensor_item(i64) -> f64 = tensor::nsl_tensor_item;
            [tensor] nsl_tensor_l2_norm(i64) -> f64 = tensor::nsl_tensor_l2_norm;
            // Tensor display
            [tensor] nsl_tensor_print(i64) -> () = tensor::nsl_tensor_print;
            [tensor] nsl_tensor_to_str(i64) -> i64 = tensor::nsl_tensor_to_str;
            // f-string format specs: (value, spec C string) -> str.
            [strings] nsl_format_int(i64, i64) -> i64 = format_value::nsl_format_int;
            [strings] nsl_format_float(f64, i64) -> i64 = format_value::nsl_format_float;
            [strings] nsl_format_str(i64, i64) -> i64 = format_value::nsl_format_str;
            [strings] nsl_format_tensor(i64, i64) -> i64 = format_value::nsl_format_tensor;
            // Tensor memory
            [tensor] nsl_tensor_clone(i64) -> i64 = tensor::nsl_tensor_clone;
            [tensor] nsl_tensor_clone_traced(i64) -> i64 = tensor::nsl_tensor_clone_traced;
            [tensor] nsl_tensor_clone_stored(i64) -> i64 = tensor::nsl_tensor_clone_stored;
            [tensor] nsl_tensor_lend_stored(i64) -> i64 = tensor::nsl_tensor_lend_stored;
            [tensor] nsl_tensor_free(i64) -> () = tensor::nsl_tensor_free;
            [tensor] nsl_tensor_free_if_valid(i64) -> () = tensor::nsl_tensor_free_if_valid;
            [tensor] nsl_tensor_free_transient(i64) -> () = tensor::nsl_tensor_free_transient;
            [tensor] nsl_tensor_retain(i64) -> () = tensor::nsl_tensor_retain;
            [tensor] nsl_tensor_retain_if_sole(i64) -> () = tensor::nsl_tensor_retain_if_sole;
            [tensor] nsl_tensor_slot_hold(i64, i64, i8) -> () = tensor::nsl_tensor_slot_hold;
            [tensor] nsl_tensor_lend_uncounted(i64) -> () = tensor::nsl_tensor_lend_uncounted;
            // Ownership of values of unknown type
            [tensor] nsl_value_retain(i64) -> () = tensor::nsl_value_retain;
            [tensor] nsl_value_handle(i64) -> i64 = tensor::nsl_value_handle;
            // Element-wise tensor ops (M14)
            [tensor] nsl_tensor_exp(i64) -> i64 = tensor::activation::nsl_tensor_exp;
            [tensor] nsl_tensor_log(i64) -> i64 = tensor::activation::nsl_tensor_log;
            [tensor] nsl_tensor_sqrt(i64) -> i64 = tensor::activation::nsl_tensor_sqrt;
            [tensor] nsl_tensor_abs(i64) -> i64 = tensor::activation::nsl_tensor_abs;
            [tensor] nsl_tensor_sign(i64) -> i64 = tensor::activation::nsl_tensor_sign;
            [tensor] nsl_tensor_clamp(i64, f64, f64) -> i64 = tensor::activation::nsl_tensor_clamp;
            // Dimensional reductions (M14)
            [tensor] nsl_tensor_sum_dim(i64, i64, i64) -> i64 = tensor::reduction::nsl_tensor_sum_dim;
            [tensor] nsl_tensor_mean_dim(i64, i64, i64) -> i64 = tensor::reduction::nsl_tensor_mean_dim;
            [tensor] nsl_tensor_reduce_max(i64, i64, i64) -> i64 = tensor::reduction::nsl_tensor_reduce_max;
            [tensor] nsl_tensor_gather(i64, i64, i64) -> i64 = tensor::reduction::nsl_tensor_gather;
            // In-place mutation ops (M14)
            [tensor] nsl_tensor_copy_data(i64, i64) -> () = tensor::nsl_tensor_copy_data;
            [tensor] nsl_tensor_add_inplace(i64, i64) -> () = tensor::nsl_tensor_add_inplace;
            [tensor] nsl_tensor_zero_inplace(i64) -> () = tensor::nsl_tensor_zero_inplace;
            [tensor] nsl_tensor_zeros_like(i64) -> i64 = tensor::nsl_tensor_zeros_like;
            // M52b: Create tensor from static .rodata data (compile-time constant folded)
            [tensor] nsl_tensor_from_static(i64, i64, i64) -> i64 = tensor::nsl_tensor_from_static;
            // Activation functions (M15)
            [tensor] nsl_tensor_relu(i64) -> i64 = tensor::activation::nsl_tensor_relu;
            [tensor] nsl_tensor_gelu(i64) -> i64 = tensor::activation::nsl_tensor_gelu;
            [tensor] nsl_tensor_silu(i64) -> i64 = tensor::activation::nsl_tensor_silu;
            [tensor] nsl_tensor_sigmoid(i64) -> i64 = tensor::activation::nsl_tensor_sigmoid;
            [tensor] nsl_tensor_tanh_act(i64) -> i64 = tensor::activation::nsl_tensor_tanh_act;
            // Tensor trig (RoPE support)
            [tensor] nsl_tensor_sin(i64) -> i64 = tensor::trig::nsl_tensor_sin;
            [tensor] nsl_tensor_cos(i64) -> i64 = tensor::trig::nsl_tensor_cos;
            // Fused rotate_half (RoPE support)
            [tensor] nsl_tensor_rotate_half(i64) -> i64 = tensor::shape_ops::nsl_tensor_rotate_half;
            // Slice & Cat (M15)
            [tensor] nsl_tensor_slice(i64, i64, i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_slice;
            [tensor] nsl_tensor_cat(i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_cat;
            [tensor] nsl_tensor_squeeze(i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_squeeze;
            // Embedding lookup (M15)
            [tensor] nsl_tensor_embedding_lookup(i64, i64) -> i64 = tensor::nsl_tensor_embedding_lookup;
            // LayerNorm & RMSNorm (M15)
            [tensor] nsl_tensor_layernorm(i64, i64, i64, f64) -> i64 = tensor::nsl_tensor_layernorm;
            [tensor] nsl_tensor_rmsnorm(i64, i64, f64) -> i64 = tensor::nsl_tensor_rmsnorm;
            // Dropout, Conv2d, MaxPool2d (M15)
            [tensor] nsl_tensor_dropout(i64, f64, i8) -> i64 = tensor::nsl_tensor_dropout;
            // Bias add (M15 — broadcast 1D bias over 2D tensor)
            [tensor] nsl_tensor_bias_add(i64, i64) -> i64 = tensor::nsl_tensor_bias_add;
            // Tensor creation helpers (M17)
            [tensor] nsl_tensor_zeros_on(i64, i64) -> i64 = tensor::nsl_tensor_zeros_on;
            // CSHA Gap I.3 (A+F): f16 (dtype=2, 2 bytes/element) zeros allocator.
            // The Tier C backward kernel writes dq/dk/dv/dwq/dwk/dwv via
            // `st.global.u16`; the f32 `_zeros_on` variant over-allocates by 2×
            // and leaves every second byte uninitialised → host-side f32 reads
            // then interpret raw f16 bits as f32 → garbage → weight corruption.
            // `dx` stays on `_zeros_on` because the kernel writes it as f32.
            [tensor] nsl_tensor_zeros_f16_on(i64, i64) -> i64 = tensor::nsl_tensor_zeros_f16_on;
            [tensor] nsl_tensor_ones_like(i64) -> i64 = tensor::nsl_tensor_ones_like;
            // Shape manipulation ops (M18a)
            [tensor] nsl_tensor_unsqueeze(i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_unsqueeze;
            [tensor] nsl_tensor_select(i64, i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_select;
            [tensor] nsl_tensor_stack(i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_stack;
            [tensor] nsl_tensor_expand(i64, i64) -> i64 = tensor::shape_ops::nsl_tensor_expand;
            [tensor] nsl_tensor_contiguous(i64) -> i64 = tensor::shape_ops::nsl_tensor_contiguous;
            [tensor] nsl_tensor_causal_mask(i64) -> i64 = tensor::shape_ops::nsl_tensor_causal_mask;
            // Sampling primitives (M19)
            [tensor] nsl_manual_seed(i64) -> () = sampling::nsl_manual_seed;
            [tensor] nsl_tensor_topk(i64, i64, i64) -> i64 = sampling::nsl_tensor_topk;
            [tensor] nsl_tensor_multinomial(i64, i64) -> i64 = sampling::nsl_tensor_multinomial;
            [tensor] nsl_tensor_argmax(i64, i64) -> i64 = sampling::nsl_tensor_argmax;
            [tensor] nsl_tensor_cumsum(i64, i64) -> i64 = sampling::nsl_tensor_cumsum;
            [tensor] nsl_tensor_lt_scalar(i64, f64) -> i64 = sampling::nsl_tensor_lt_scalar;
            // NumPy / PyTorch array ops: exact comparisons, `//` `%` `**`, rounding,
            // min / max and their indices, construction.
            [tensor] nsl_tensor_compare_exact(i64, i64, i64) -> i64 = tensor::array_ops::nsl_tensor_compare_exact;
            [tensor] nsl_tensor_compare_number(i64, f64, i64) -> i64 = tensor::array_ops::nsl_tensor_compare_number;
            [tensor] nsl_tensor_elementwise_pair(i64, i64, i64) -> i64 = tensor::array_ops::nsl_tensor_elementwise_pair;
            [tensor] nsl_tensor_elementwise_number(i64, f64, i64, i64) -> i64 = tensor::array_ops::nsl_tensor_elementwise_number;
            [tensor] nsl_tensor_rounding(i64, i64) -> i64 = tensor::array_ops::nsl_tensor_rounding;
            [tensor] nsl_tensor_resolve_dim(i64, i64) -> i64 = tensor::array_ops::nsl_tensor_resolve_dim;
            [tensor] nsl_tensor_reduce_dims(i64, i64, i64, i64, i64) -> i64 = tensor::array_ops::nsl_tensor_reduce_dims;
            [tensor] nsl_tensor_matrix_t(i64) -> i64 = tensor::array_ops::nsl_tensor_matrix_t;
            [tensor] nsl_tensor_extreme(i64, i64, i64, i64, i64) -> i64 = tensor::array_ops::nsl_tensor_extreme;
            [tensor] nsl_tensor_arg_extreme(i64, i64, i64, i64, i64) -> i64 = tensor::array_ops::nsl_tensor_arg_extreme;
            [tensor] nsl_tensor_from_values(i64, i64, i64, i64) -> i64 = tensor::array_ops::nsl_tensor_from_values;
            [tensor] nsl_tensor_from_list(i64, i64, i64, i64) -> i64 = tensor::array_ops::nsl_tensor_from_list;
            [tensor] nsl_tensor_full_like(i64, f64) -> i64 = tensor::array_ops::nsl_tensor_full_like;
            [tensor] nsl_tensor_one_hot(i64, i64) -> i64 = tensor::array_ops::nsl_tensor_one_hot;
            [tensor] nsl_tensor_randint(i64, i64, i64) -> i64 = tensor::array_ops::nsl_tensor_randint;
            [tensor] nsl_tensor_randperm(i64) -> i64 = tensor::array_ops::nsl_tensor_randperm;
            [tensor] nsl_tensor_eye(i64, i64, i64) -> i64 = tensor::array_ops::nsl_tensor_eye;
            [tensor] nsl_tensor_linspace(f64, f64, i64, i64) -> i64 = tensor::array_ops::nsl_tensor_linspace;
            // Tensor mutation (M19)
            // BatchNorm + AvgPool2d (proper implementations replacing approximations)
            [tensor] nsl_tensor_batchnorm(i64, i64, i64, f64, i64) -> i64 = tensor::ad_ops::nsl_tensor_batchnorm;
            [tensor] nsl_tensor_avgpool2d(i64, i64, i64, i64, i64) -> i64 = tensor::ad_ops::nsl_tensor_avgpool2d;

            // ── abi_tensor (was runtime_abi/tensor.rs) ──
            // Fused elementwise-chain launcher (MFU campaign C3):
            // (ptx, kname, descriptor, desc_len, in0..in5, n_inputs) -> result handle.
            [abi_tensor] nsl_fused_ew_chain(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = tensor::fused_chain::nsl_fused_ew_chain;
            // FASE fused scaled-add epilogue (p4): m += s * g, in place, void.
            [abi_tensor] nsl_tensor_scalar_mul_add_inplace(i64, i64, f64) -> () = tensor::arithmetic::nsl_tensor_scalar_mul_add_inplace;
            // Item 7 fused weight-gradient accumulate: m += s * (x^T @ g), in place,
            // void. Args (m_partial, x, g, s) — x/g are the PRE-transpose activation
            // and the upstream gradient; the transpose is folded into the GEMM.
            [abi_tensor] nsl_tensor_wgrad_accum(i64, i64, i64, f64) -> () = tensor::arithmetic::nsl_tensor_wgrad_accum;
            [abi_tensor] nsl_tensor_wgrad_accum_mx(i64, i64, i64, f64) -> () = tensor::arithmetic::nsl_tensor_wgrad_accum_mx;
            [abi_tensor] nsl_tensor_wgrad_accum_mx_h(i64, i64, i64, f64, i64, i64) -> () = tensor::arithmetic::nsl_tensor_wgrad_accum_mx_h;
            // WRGA B.3 Task 4: fused LoRA/IA³ adapter matmul FFIs.
            // LoRA args: (x_ptr, w_ptr, a_ptr, b_ptr, scale_f64, kernel_handle_i64).
            // The scale is f64 at the FFI boundary because NSL FloatLiteral is f64;
            // the runtime narrows to f32 internally.
            [abi_tensor] nsl_adapter_fused_lora_matmul(i64, i64, i64, i64, f64, i64) -> i64 = fused_adapter::nsl_adapter_fused_lora_matmul [experimental_wrga];
            // IA³ args: (x_ptr, w_ptr, ia3_scale_ptr, kernel_handle_i64)
            [abi_tensor] nsl_adapter_fused_ia3_matmul(i64, i64, i64, i64) -> i64 = fused_adapter::nsl_adapter_fused_ia3_matmul [experimental_wrga];
            // B.3.1 GatedLoRA args: (x_ptr, w_ptr, a_ptr, b_ptr, scale_f64, gate_ptr, kernel_handle_i64).
            // Body is a stub returning the base matmul (x @ W) until Task 5.0.c registers the real
            // fused PTX kernel.  The FFI declaration is needed here so compile_call resolves the
            // callee symbol and falls through to compile_traced_call rather than compile_indirect_call.
            [abi_tensor] nsl_adapter_fused_gatedlora_matmul(i64, i64, i64, i64, f64, i64, i64) -> i64 = fused_adapter::nsl_adapter_fused_gatedlora_matmul [experimental_wrga];
            // WRGA B.3 Task 5.6: fused-PTX runtime registry registration.
            // Args: (handle_i64, ptx_ptr_i64, ptx_len_i64, name_ptr_i64, name_len_i64).
            // Called from `main` preamble, one call per unique (m,n,k,rank,sm) key.
            [abi_tensor] nsl_wrga_register_fused_ptx(i64, i64, i64, i64, i64) -> () = fused_adapter::nsl_wrga_register_fused_ptx [experimental_wrga];
            // Fused elementwise operations (M31 fusion lowering)
            [abi_tensor] nsl_fused_elementwise_2(i64, i64, i64, i64) -> i64 = cpu::nsl_fused_elementwise_2;
            [abi_tensor] nsl_fused_elementwise_1(i64, i64, i64) -> i64 = cpu::nsl_fused_elementwise_1;
            // FBIP Phase 2: unconditional in-place variants (compiler-guaranteed single-use)
            [abi_tensor] nsl_tensor_relu_inplace(i64) -> i64 = tensor::activation::nsl_tensor_relu_inplace;
            [abi_tensor] nsl_tensor_exp_inplace(i64) -> i64 = tensor::activation::nsl_tensor_exp_inplace;
            [abi_tensor] nsl_tensor_log_inplace(i64) -> i64 = tensor::activation::nsl_tensor_log_inplace;
            [abi_tensor] nsl_tensor_sqrt_inplace(i64) -> i64 = tensor::activation::nsl_tensor_sqrt_inplace;
            [abi_tensor] nsl_tensor_abs_inplace(i64) -> i64 = tensor::activation::nsl_tensor_abs_inplace;
            [abi_tensor] nsl_tensor_sigmoid_inplace(i64) -> i64 = tensor::activation::nsl_tensor_sigmoid_inplace;
            [abi_tensor] nsl_tensor_tanh_inplace(i64) -> i64 = tensor::activation::nsl_tensor_tanh_inplace;
            [abi_tensor] nsl_tensor_neg_inplace(i64) -> i64 = tensor::activation::nsl_tensor_neg_inplace;
            [abi_tensor] nsl_tensor_sign_inplace(i64) -> i64 = tensor::activation::nsl_tensor_sign_inplace;
            [abi_tensor] nsl_tensor_gelu_inplace(i64) -> i64 = tensor::activation::nsl_tensor_gelu_inplace;
            [abi_tensor] nsl_tensor_silu_inplace(i64) -> i64 = tensor::activation::nsl_tensor_silu_inplace;
            // CFTP §4.3 / Tier A activation — extract raw device pointer from
            // NslTensor* for use by nsl_packing_metadata_set. Returns 0 when
            // tensor_ptr == 0. See spec 2026-05-17-pca-rope-activation-design.md.
            [abi_tensor] nsl_tensor_data_ptr(i64) -> i64 = tensor::nsl_tensor_data_ptr;
            // CFTP §4.3 / Tier A activation — thread-local registry for the
            // segment_ids/doc_starts pointers. Train block sets per step;
            // CSHA call sites read.
            [abi_tensor] nsl_packing_metadata_set(i64, i64) -> () = pca_rope_runtime::nsl_packing_metadata_set;
            [abi_tensor] nsl_packing_metadata_get_segment_ids() -> i64 = pca_rope_runtime::nsl_packing_metadata_get_segment_ids;
            [abi_tensor] nsl_packing_metadata_get_doc_starts() -> i64 = pca_rope_runtime::nsl_packing_metadata_get_doc_starts;
            // PCA Tier A (spec §6.1) — mismatch warning: warns once if a
            // segment-masked module sees no segment_ids in the first N steps.
            [abi_tensor] nsl_pca_packing_mismatch_check(i64) -> () = pca_rope_runtime::nsl_pca_packing_mismatch_check;
            // CPDT precision-adaptive optimizer: cast / zeros helpers
            [abi_tensor] nsl_tensor_cast(i64, i64) -> i64 = tensor::precision_cast::nsl_tensor_cast;
            [abi_tensor] nsl_tensor_cast_into(i64, i64) -> () = tensor::precision_cast::nsl_tensor_cast_into;
            [abi_tensor] nsl_tensor_zeros_like_dtype(i64, i64) -> i64 = tensor::precision_cast::nsl_tensor_zeros_like_dtype;
            // Optimizer-state offload (scaling campaign item 4): host-resident f32
            // zeros with the template's shape, regardless of the template's device.
            [abi_tensor] nsl_tensor_zeros_like_host_f32(i64) -> i64 = tensor::nsl_tensor_zeros_like_host_f32;
            // Offload P0.2: async copy-back (CONSUMES src — replaces the emitted
            // copy_data+free pair) + the once-per-step drain point.
            [abi_tensor] nsl_tensor_copy_data_async(i64, i64) -> () = tensor::nsl_tensor_copy_data_async;
            [abi_tensor] nsl_offload_drain() -> () = tensor::nsl_offload_drain;
            // Offload P0.3 (offload x reduced-precision composition): host state
            // at the planned dtype + the cross-device quant/dequant envelope.
            [abi_tensor] nsl_tensor_zeros_like_host_dtype(i64, i64) -> i64 = tensor::precision_cast::nsl_tensor_zeros_like_host_dtype;
            [abi_tensor] nsl_tensor_cast_to_host_into(i64, i64) -> () = tensor::precision_cast::nsl_tensor_cast_to_host_into;
            [abi_tensor] nsl_tensor_cast_from_host(i64, i64) -> i64 = tensor::precision_cast::nsl_tensor_cast_from_host;
            // CFTP v6 forward inline-cast wrappers: src_ptr -> new tensor (scope-tracked).
            [abi_tensor] nsl_tensor_to_bf16(i64) -> i64 = tensor::precision_cast::nsl_tensor_to_bf16;
            // CCR compressed saves: f32 -> bf16, refusing any other source dtype.
            [abi_tensor] nsl_ccr_compress_bf16(i64) -> i64 = tensor::precision_cast::nsl_ccr_compress_bf16;
            [abi_tensor] nsl_tensor_to_fp16(i64) -> i64 = tensor::precision_cast::nsl_tensor_to_fp16;
            [abi_tensor] nsl_tensor_to_f32(i64) -> i64 = tensor::precision_cast::nsl_tensor_to_f32;
            [abi_tensor] nsl_tensor_to_dtype(i64, i64) -> i64 = tensor::precision_cast::nsl_tensor_to_dtype;
            [abi_tensor] nsl_tensor_cast_like(i64, i64) -> i64 = tensor::precision_cast::nsl_tensor_cast_like;
            [abi_tensor] nsl_tensor_half_to_f32(i64) -> i64 = tensor::precision_cast::nsl_tensor_half_to_f32;
            // M52c: CSR sparse matmul (row_ptrs, col_indices, values, B, nrows, ncols, nnz) -> C
            // Fused RoPE backward: -rotate_half(dy) in one launch (bit-exact)
            [abi_tensor] nsl_tensor_rotate_half_neg(i64) -> i64 = tensor::shape_ops::nsl_tensor_rotate_half_neg;
            [abi_tensor] nsl_tensor_softmax(i64, i64) -> i64 = tensor::reduction::nsl_tensor_softmax;
            // Item 9: fused RMSNorm input-gradient (dy, x, gamma, eps) -> dx.
            [abi_tensor] nsl_rmsnorm_dx_backward(i64, i64, i64, f64) -> i64 = tensor::nsl_rmsnorm_dx_backward;
            // P5 slice C: fused RMSNorm dx + residual fold (dy, x, gamma, res, eps) -> dx+res.
            [abi_tensor] nsl_rmsnorm_dx_backward_add(i64, i64, i64, i64, f64) -> i64 = tensor::nsl_rmsnorm_dx_backward_add;
            // P5 item 20 slice A: fused RMSNorm gamma-gradient (dy, x, gamma, eps) -> dgamma.
            [abi_tensor] nsl_rmsnorm_dgamma_backward(i64, i64, i64, f64) -> i64 = tensor::nsl_rmsnorm_dgamma_backward;
            // Round 3: the RMSNorm backward in one pass (dy, x, gamma, res|0, eps) -> [dx, dgamma].
            [abi_tensor] nsl_rmsnorm_backward_fused(i64, i64, i64, i64, f64) -> i64 = tensor::nsl_rmsnorm_backward_fused;
            // Source AD: reduce gradient to match parameter shape (matmul broadcast backward)
            [abi_tensor] nsl_tensor_reduce_to_shape(i64, i64) -> i64 = tensor::ad_ops::nsl_tensor_reduce_to_shape;
            // CCR: a one-element broadcast view with the operand's shape and device, read by
            // `nsl_tensor_reduce_to_shape` in place of a block interior freed after the forward.
            [abi_tensor] nsl_tensor_shape_stub(i64) -> i64 = tensor::ad_ops::nsl_tensor_shape_stub;
            // Source-AD dropout forward: returns an NslList [out, mask] so the
            // compiled backward can consume the exact RNG mask (two-op split,
            // wengert.rs DropoutMask).
            [abi_tensor] nsl_tensor_dropout_fwd_mask(i64, f64) -> i64 = tensor::nsl_tensor_dropout_fwd_mask;
            // The same forward keeping a 32-byte key (counter base, threshold, scale,
            // length) instead of the mask on a device: NslList [out, key].
            [abi_tensor] nsl_tensor_dropout_fwd_key(i64, f64) -> i64 = tensor::nsl_tensor_dropout_fwd_key;
            // Its backward: (grad, key, p) -> dx, the mask redrawn from the key.
            [abi_tensor] nsl_tensor_dropout_bwd(i64, i64, f64) -> i64 = tensor::nsl_tensor_dropout_bwd;
            // Its replay: (x, key, p) -> the forward's output again (a CCR recompute).
            [abi_tensor] nsl_tensor_dropout_apply(i64, i64, f64) -> i64 = tensor::nsl_tensor_dropout_apply;
            // Storage-generic (f32/bf16) key dropout forward, backward, and replay.
            [abi_tensor] nsl_tensor_dropout_key_dt(i64, f64, i64) -> i64 = storage_dt::nsl_tensor_dropout_key_dt;
            [abi_tensor] nsl_tensor_dropout_bwd_dt(i64, i64, f64, i64) -> i64 = storage_dt::nsl_tensor_dropout_bwd_dt;
            [abi_tensor] nsl_tensor_dropout_apply_dt(i64, i64, f64, i64) -> i64 = storage_dt::nsl_tensor_dropout_apply_dt;
            [abi_tensor] nsl_tensor_conv2d(i64, i64, i64, i64, i64, i64, i64) -> i64 = tensor::nsl_tensor_conv2d;
            // Source-AD conv2d backward FFIs: (grad, input, weight, sh, sw, ph, pw) -> grad.
            [abi_tensor] nsl_conv2d_input_backward(i64, i64, i64, i64, i64, i64, i64) -> i64 = autodiff::backward::nsl_conv2d_input_backward;
            [abi_tensor] nsl_conv2d_weight_backward(i64, i64, i64, i64, i64, i64, i64) -> i64 = autodiff::backward::nsl_conv2d_weight_backward;
            [abi_tensor] nsl_conv2d_bias_backward(i64, i64, i64, i64, i64, i64, i64) -> i64 = autodiff::backward::nsl_conv2d_bias_backward;
            // Reify grad_output to the conv2d output shape once per node, shared by
            // the 3 FFIs above: (grad, input, weight, sh, sw, ph, pw) -> grad.
            [abi_tensor] nsl_materialize_conv_output_grad(i64, i64, i64, i64, i64, i64, i64) -> i64 = autodiff::backward::nsl_materialize_conv_output_grad;
            [abi_tensor] nsl_tensor_maxpool2d(i64, i64, i64, i64, i64) -> i64 = tensor::nsl_tensor_maxpool2d;
            // FlashAttention-2 launch wrappers (M27)
            [abi_tensor] nsl_flash_attention(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = flash_attention::nsl_flash_attention;
            // CSHA Tier A.1: FA launcher variant carrying per-layer CSHA extras.
            // Same 24-arg prelude as `nsl_flash_attention`, then 9 CSHA args:
            //   x, norm_weight, Wq, Wk, Wv, Wo, rmsnorm_eps_bits, active_heads, d_model.
            // Stub today — forwards to `nsl_flash_attention`; A.2 will light up
            // the CSHA PTX body.
            [abi_tensor] nsl_flash_attention_csha(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = flash_attention::nsl_flash_attention_csha;
            // Gap A: CSHA FA launcher with activation-save pointers for source-AD
            // backward. Identical to `nsl_flash_attention_csha` plus 6 trailing
            // save-pointer args (q_proj, k_proj, v_proj, row_max, row_sum, x_raw).
            // Emitted by `compile_flash_attention_call` when
            // `CshaExtras.save_activations_for_backward` is true (i.e. inside a
            // `@train` block with CSHA fused).
            [abi_tensor] nsl_flash_attention_csha_with_saves(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = flash_attention::nsl_flash_attention_csha_with_saves;
            // Gap A: codegen-side allocator for the 6 CSHA backward-activation
            // HBM buffers. Writes 6 device-pointer i64s contiguously into
            // `out_ptr` (caller-supplied stack-slot). Returns 0 on success.
            [abi_tensor] nsl_csha_alloc_backward_activations_into(i64, i64, i64, i64, i64) -> i64 = flash_attention::nsl_csha_alloc_backward_activations_into;
            // Gap A: codegen-side free helper. Takes 6 i64 pointers matching the
            // layout written by `nsl_csha_alloc_backward_activations_into`.
            [abi_tensor] nsl_csha_free_backward_activations_from(i64, i64, i64, i64, i64, i64) -> () = flash_attention::nsl_csha_free_backward_activations_from;
            // Gap D / Tier C (extended by Gap I.5 Option A): CSHA fused backward
            // launch. i64 args matching the wengert_lower.rs
            // `PrimalOp::FusedCshaBackward` emission order:
            //   36-arg forward-side prelude mirrored off `_with_saves`,
            //   + 6 forward-saved activation pointers,
            //   + dO input + 8 gradient outputs
            //     (dq, dk, dv, dwq, dwk, dwv, dx, dx_norm).
            // First surfaced as "undefined function" in the Gap I.3 smoke once
            // A+F let the backward launch actually fire. Gap I.5 appended the
            // 8th output (`dx_norm`) so the AD-side `RmsNormGammaBackward` gets
            // the correct `dy_norm` input.
            [abi_tensor] nsl_flash_attention_csha_backward(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = flash_attention::nsl_flash_attention_csha_backward;
            // FlashAttention-2 backward (M27 backward pass)
            // Returns NslList [dQ, dK, dV]. When logsumexp_ptr == 0, auto-computes lse.
            //
            // The trailing Tier-B sentinel pair (planner spec §4) was added to the
            // runtime FFI but this declaration and the wengert_lower call site were
            // never extended — Cranelift emitted 16-arg calls against the 18-param C
            // function, so the runtime read undefined stack/registers for the pair
            // and `assert_tier_b_sentinels` aborted the process at the FIRST plain-
            // SDPA training backward (found by the roadmap-4.2 pretrain e2e; no prior
            // test ran the compiler-EMITTED call — GPU parity tests build FFI args by
            // hand). Keep this in lock-step with `nsl_flash_attention_backward` in
            // nsl-runtime/src/flash_attention.rs.
            [abi_tensor] nsl_flash_attention_backward(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = flash_attention::nsl_flash_attention_backward;
            // PCA Stage C: plain fused SDPA forward with saves. Launches the v2
            // scalar forward (csha: None) selected by the wengert lowering's
            // per-head_dim variant table; returns an NslList* [out, lse] or 0 to
            // DECLINE (caller's decomposed fallback runs). segment_ids != 0 selects
            // the segment-masked kernel family (packed attention); the Tier-B pair
            // is the tile-skip variant behind the runtime gate. Keep in lock-step
            // with `nsl_sdpa_fused_forward` in nsl-runtime/src/flash_attention.rs.
            [abi_tensor] nsl_sdpa_fused_forward(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = flash_attention::nsl_sdpa_fused_forward;
            // Grouped-query attention: K or V expanded to Q's head count for a
            // path that computes on expanded K/V (the decomposed SDPA chain, the
            // `@flash_attention` launch), or 0 when there is nothing to expand.
            // Keep in lock-step with `nsl_sdpa_expand_kv` in
            // nsl-runtime/src/sdpa_gqa.rs.
            [abi_tensor] nsl_sdpa_expand_kv(i64, i64) -> i64 = sdpa_gqa::nsl_sdpa_expand_kv;
            // The packed and masked attention builtins refuse grouped K/V with a
            // message (which: 0 = packed, 1 = masked). Keep in lock-step with
            // `nsl_sdpa_require_equal_kv_heads` in nsl-runtime/src/sdpa_gqa.rs.
            [abi_tensor] nsl_sdpa_require_equal_kv_heads(i64, i64, i64, i64) -> () = sdpa_gqa::nsl_sdpa_require_equal_kv_heads;
            // PCA Stage C: align packed-batch mask/segment tensors to the params'
            // device at step start (train-block batch prep). No-op for CPU models
            // and unpacked batches. Keep in lock-step with
            // `nsl_packed_batch_align_device` in nsl-runtime/src/packing.rs.
            [abi_tensor] nsl_packed_batch_align_device(i64, i64) -> i64 = packing::nsl_packed_batch_align_device;
            // Campaign item 5: derive the dense [b,1,s,s] packed mask from
            // segment_ids at the decomposed-fallback site (the DataLoader no
            // longer ships attention_mask by default). Keep in lock-step with
            // `nsl_packed_mask_from_segment_ids` in nsl-runtime/src/packing.rs.
            [abi_tensor] nsl_packed_mask_from_segment_ids(i64) -> i64 = packing::nsl_packed_mask_from_segment_ids;
            // --- M46: Deterministic kernel variants ---
            [abi_tensor] nsl_tensor_reduce_sum_deterministic(i64, i64, i64) -> i64 = deterministic_ops::nsl_tensor_reduce_sum_deterministic;
            [abi_tensor] nsl_tensor_reduce_mean_deterministic(i64, i64, i64) -> i64 = deterministic_ops::nsl_tensor_reduce_mean_deterministic;
            [abi_tensor] nsl_tensor_scatter_add_deterministic(i64, i64, i64) -> i64 = deterministic_ops::nsl_tensor_scatter_add_deterministic;
            // --- M46: Global deterministic mode flag + RNG seeding ---
            [abi_tensor] nsl_set_deterministic(i64) -> i64 = deterministic_ops::nsl_set_deterministic;
            [abi_tensor] nsl_rng_seed(i64) -> i64 = deterministic_ops::nsl_rng_seed;
            // Item 4 (2026-09-02): the matmul arithmetic configuration, promoted from
            // the NSL_MATMUL_BF16* environment family. Installed before user code, from
            // the same compile options the execution fingerprint renders -- so the
            // runtime and the fingerprint cannot disagree about which arithmetic ran.
            // (mode, rounding, min_ratio, cast_cache, lt, lt_workspace_mib, lt_tune)
            [abi_tensor] nsl_set_matmul_config(i64, i64, f64, i64, i64, i64, i64) -> i64 = matmul_config::nsl_set_matmul_config;
            // --- M40: Source AD runtime helpers ---
            [abi_tensor] nsl_tensor_compare(i64, i64, i64) -> i64 = tensor::ad_ops::nsl_tensor_compare;
            [abi_tensor] nsl_tensor_where(i64, i64, i64) -> i64 = tensor::ad_ops::nsl_tensor_where;
            [abi_tensor] nsl_tensor_scalar(f64, i64) -> i64 = tensor::ad_ops::nsl_tensor_scalar;
            [abi_tensor] nsl_tensor_pad_zero(i64, i64, i64, i64) -> i64 = tensor::ad_ops::nsl_tensor_pad_zero;
            [abi_tensor] nsl_tensor_scatter_add(i64, i64, i64) -> i64 = tensor::ad_ops::nsl_tensor_scatter_add;
            [abi_tensor] nsl_tensor_gather_backward(i64, i64, i64, i64) -> i64 = tensor::ad_ops::nsl_tensor_gather_backward;
            [abi_tensor] nsl_embedding_backward(i64, i64, i64) -> i64 = tensor::ad_ops::nsl_embedding_backward;
            // The embedding backward scatter-added, scaled (f64, the window's
            // 1/N), into an existing [vocab, embed] accumulation buffer (a tied
            // embedding's gradient in place). Keep in lock-step with
            // `nsl_embedding_backward_accum` in nsl-runtime/src/tensor/ad_ops.rs.
            [abi_tensor] nsl_embedding_backward_accum(i64, i64, i64, f64) -> () = tensor::ad_ops::nsl_embedding_backward_accum;
            [abi_tensor] nsl_cross_entropy_backward(i64, i64, i64) -> i64 = tensor::ad_ops::nsl_cross_entropy_backward;
            [abi_tensor] nsl_mse_backward(i64, i64, i64) -> i64 = tensor::ad_ops::nsl_mse_backward;
            [abi_tensor] nsl_l1_backward(i64, i64, i64) -> i64 = tensor::ad_ops::nsl_l1_backward;
            // p4 slice 2: fused SiLU backward — grad * σ(x)*(1 + x*(1-σ(x))).
            [abi_tensor] nsl_tensor_silu_backward(i64, i64) -> i64 = tensor::activation::nsl_tensor_silu_backward;
            // P5 item 20 slice B: fused SwiGLU gate backward (y_bar, up, gate_in) -> dgate.
            [abi_tensor] nsl_tensor_swiglu_gate_backward(i64, i64, i64) -> i64 = tensor::activation::nsl_tensor_swiglu_gate_backward;
            // bf16 activation storage: dtype-explicit elementwise ops (storage_dt.rs).
            // `op` is an `nsl_abi::wire::dt_op` code; the last argument the output dtype tag.
            [abi_tensor] nsl_tensor_binary_dt(i64, i64, i64, i64) -> i64 = storage_dt::nsl_tensor_binary_dt;
            [abi_tensor] nsl_tensor_unary_dt(i64, i64, i64) -> i64 = storage_dt::nsl_tensor_unary_dt;
            [abi_tensor] nsl_tensor_swiglu_gate_backward_dt(i64, i64, i64, i64) -> i64 = storage_dt::nsl_tensor_swiglu_gate_backward_dt;
            [abi_tensor] nsl_tensor_rotate_half_dt(i64, i64, i64) -> i64 = storage_dt::nsl_tensor_rotate_half_dt;
            [abi_tensor] nsl_storage_dt_fallback_count() -> i64 = storage_dt::nsl_storage_dt_fallback_count;
            [abi_tensor] nsl_tensor_rmsnorm_dt(i64, i64, f64, i64) -> i64 = storage_dt::nsl_tensor_rmsnorm_dt;
            [abi_tensor] nsl_tensor_matmul_dt(i64, i64, i64) -> i64 = storage_dt::nsl_tensor_matmul_dt;
            [abi_tensor] nsl_tensor_matmul_mx(i64, i64, i64) -> i64 = storage_dt::nsl_tensor_matmul_mx;
            // `gemm_dtype=`: compiled `main` declares MXFP8 projection GEMMs (banner, and a
            // device without MXFP8 stops the run instead of declining to bf16).
            [abi_tensor] nsl_set_gemm_dtype(i64) -> () = storage_dt::nsl_set_gemm_dtype;
            // A value several MXFP8 GEMMs of a step read, quantized once: codegen makes the
            // handle before the first reader (mask 1 rows, 2 columns, 3 both), passes it to
            // each `_h` reader and frees it after the last; 0 means "quantize yourself".
            [abi_tensor] nsl_mx_operand_new(i64, i64) -> i64 = storage_dt::nsl_mx_operand_new;
            [abi_tensor] nsl_mx_operand_free(i64) -> () = storage_dt::nsl_mx_operand_free;
            [abi_tensor] nsl_tensor_matmul_mx_h(i64, i64, i64, i64) -> i64 = storage_dt::nsl_tensor_matmul_mx_h;
            [abi_tensor] nsl_tensor_matmul_acc_mx_h(i64, i64, i64, i64) -> i64 = storage_dt::nsl_tensor_matmul_acc_mx_h;
            // A GEMM planned only because it reads a bf16-stored parameter (`param_dtype=`):
            // the eager bf16 matmul mode's per-shape rule, over the parameter's exact f32 value
            // where that rule picks f32 operands.
            [abi_tensor] nsl_tensor_matmul_pdt(i64, i64) -> i64 = storage_dt::nsl_tensor_matmul_pdt;
            // Compiled `main` declares bf16 activation storage (prints the banner).
            [abi_tensor] nsl_set_activation_storage(i64) -> () = storage_dt::nsl_set_activation_storage;
            [abi_tensor] nsl_tensor_reduce_to_shape_dt(i64, i64, i64) -> i64 = storage_dt::nsl_tensor_reduce_to_shape_dt;
            // The `rope` builtin (fused RoPE) and its adjoint; `_dt` forms name the output dtype.
            [abi_tensor] nsl_tensor_rope(i64, i64, i64) -> i64 = rope::nsl_tensor_rope;
            [abi_tensor] nsl_tensor_rope_backward(i64, i64, i64) -> i64 = rope::nsl_tensor_rope_backward;
            [abi_tensor] nsl_tensor_rope_dt(i64, i64, i64, i64) -> i64 = rope::nsl_tensor_rope_dt;
            [abi_tensor] nsl_tensor_rope_backward_dt(i64, i64, i64, i64) -> i64 = rope::nsl_tensor_rope_backward_dt;
            // Fused SwiGLU (source AD's `swiglu` op): forward, the up branch's adjoint, and both
            // adjoints from one launch (an NslList [dgate, dup]); `_dt` forms name the output dtype.
            [abi_tensor] nsl_tensor_swiglu(i64, i64) -> i64 = swiglu::nsl_tensor_swiglu;
            [abi_tensor] nsl_tensor_swiglu_dt(i64, i64, i64) -> i64 = swiglu::nsl_tensor_swiglu_dt;
            [abi_tensor] nsl_tensor_swiglu_up_backward(i64, i64) -> i64 = swiglu::nsl_tensor_swiglu_up_backward;
            [abi_tensor] nsl_tensor_swiglu_up_backward_dt(i64, i64, i64) -> i64 = swiglu::nsl_tensor_swiglu_up_backward_dt;
            [abi_tensor] nsl_tensor_swiglu_backward(i64, i64, i64) -> i64 = swiglu::nsl_tensor_swiglu_backward;
            [abi_tensor] nsl_tensor_swiglu_backward_dt(i64, i64, i64, i64) -> i64 = swiglu::nsl_tensor_swiglu_backward_dt;
            // Both adjoints and the recomputed forward value: an NslList [dgate, dup, p].
            [abi_tensor] nsl_tensor_swiglu_backward_recompute(i64, i64, i64) -> i64 = swiglu::nsl_tensor_swiglu_backward_recompute;
            [abi_tensor] nsl_tensor_swiglu_backward_recompute_dt(i64, i64, i64, i64) -> i64 = swiglu::nsl_tensor_swiglu_backward_recompute_dt;
            // The pre-norm residual add and the RMSNorm of its sum in one launch: an NslList
            // [h, n]; the two i64 are the unfused calls' routes (0 plain, 1 f32, 3 bf16).
            [abi_tensor] nsl_tensor_add_rmsnorm(i64, i64, i64, f64, i64, i64) -> i64 = residual_norm::nsl_tensor_add_rmsnorm;
            // A linear layer's input gradient added to the gradient summed so far for the same
            // value, by GEMM accumulation (beta = 1): (a, b, c, route) -> c + a @ b, f32.
            [abi_tensor] nsl_tensor_matmul_acc(i64, i64, i64, i64) -> i64 = storage_dt::nsl_tensor_matmul_acc;
            // p4 slice 3: fused Sigmoid backward — grad * y*(1-y), y = σ output.
            [abi_tensor] nsl_tensor_sigmoid_backward(i64, i64) -> i64 = tensor::activation::nsl_tensor_sigmoid_backward;
            // p4 slice 3: fused Tanh backward — grad * (1 - y*y), y = tanh output.
            [abi_tensor] nsl_tensor_tanh_backward(i64, i64) -> i64 = tensor::activation::nsl_tensor_tanh_backward;
            // p4 slice 4: source-AD in-place suppression guard (on!=0 enter / on==0 leave)
            // — raised around the source-AD forward so FBIP preserves primal inputs.
            [abi_tensor] nsl_set_inplace_suppressed(i64) -> () = tensor::nsl_set_inplace_suppressed;
            // p4 GELU fix: fused GELU backward — grad * gelu'(x), per-device derivative.
            [abi_tensor] nsl_tensor_gelu_backward(i64, i64) -> i64 = tensor::activation::nsl_tensor_gelu_backward;
            // LSE tape-carry gates: fused-SDPA launch counter (0 = base fwd kernel,
            // 1 = Tier-B tile-skip) — NSL-callable as sdpa_fused_launch_count(v).
            [abi_tensor] nsl_sdpa_fused_launch_count(i64) -> i64 = flash_attention::nsl_sdpa_fused_launch_count;
            // --- M39b: vmap runtime ---

            // ── training (was runtime_abi/training.rs) ──
            // Training mode
            [training] nsl_set_training_mode(i8) -> () = tensor::nsl_set_training_mode;
            [training] nsl_is_training() -> i8 = tensor::nsl_is_training;
            [training] nsl_tensor_full(i64, f64) -> i64 = tensor::creation::nsl_tensor_full;
            [training] nsl_tensor_arange(f64, f64, f64) -> i64 = tensor::creation::nsl_tensor_arange;
            // Autodiff tape management
            [training] nsl_tape_assert_idle() -> () = autodiff::nsl_tape_assert_idle;
            // What a grad block or train step of a compiled program starts
            // with: `nsl_tape_start`, refused while a tape is recording.
            [training] nsl_tape_begin(i64) -> () = autodiff::nsl_tape_begin;
            [training] nsl_tape_start(i64) -> () = autodiff::nsl_tape_start;
            [training] nsl_tape_stop() -> () = autodiff::nsl_tape_stop;
            [training] nsl_tape_backward(i64, i64) -> i64 = autodiff::backward::nsl_tape_backward;
            [training] nsl_tape_backward_train(i64, i64) -> i64 = autodiff::backward::nsl_tape_backward_train;
            [training] nsl_tape_pause() -> () = autodiff::nsl_tape_pause;
            [training] nsl_tape_resume() -> () = autodiff::nsl_tape_resume;
            // Gradient checkpointing
            // Gradient clipping (M14)
            [training] nsl_clip_grad_norm(i64, f64) -> () = tensor::nsl_clip_grad_norm;
            // Collect all tensor params from a model struct (recursive, magic-probed)
            [training] nsl_collect_model_params(i64, i64) -> i64 = tensor::nsl_collect_model_params;
            // Debug training: gradient checksum (--debug-training)
            [training] nsl_debug_grad_checksum(i64, i64) -> () = autodiff::backward::nsl_debug_grad_checksum;
            // P0.3 gradient-integrity gate (--grad-integrity)
            [training] nsl_grad_integrity_arm() -> () = grad_integrity::nsl_grad_integrity_arm;
            [training] nsl_grad_integrity_check(i64, i64) -> () = grad_integrity::nsl_grad_integrity_check;
            // (num_params, expected_notes_per_param) — the second argument is what
            // lets the runtime distinguish "every micro-batch reached this param"
            // from "k of N did", which the CSLA window bracket otherwise merges away.
            [training] nsl_grad_integrity_step_begin(i64, i64) -> () = grad_integrity::nsl_grad_integrity_step_begin;
            [training] nsl_grad_integrity_note(i64, i64) -> () = grad_integrity::nsl_grad_integrity_note;
            [training] nsl_grad_integrity_step_end() -> () = grad_integrity::nsl_grad_integrity_step_end;
            // Prefetch tensor to GPU asynchronously
            [training] nsl_tensor_prefetch(i64, i64) -> () = tensor::nsl_tensor_prefetch;
            // Item 2 (2026-08-25): refuse a host-resident dense-float step input on
            // a GPU-parameter train — the left-operand device-reconciliation rule
            // would otherwise silently drag the whole graph to the host.
            [training] nsl_train_input_device_guard(i64, i64) -> () = tensor::nsl_train_input_device_guard;
            // Tied parameters under --source-ad with a deferred accumulation
            // window: moves each repeat's gradient to the tensor's first slot
            // (param_list, accum_list).
            [training] nsl_train_fold_tied_grads(i64, i64) -> () = tensor::nsl_train_fold_tied_grads;
            // A parameter the step reads under another name under --source-ad:
            // its slot (tensor_ptr, param_list), and the refusal where no
            // gradient can be added for it.
            [training] nsl_train_optim_params(i64) -> i64 = tensor::nsl_train_optim_params;
            [training] nsl_train_optim_params_free(i64, i64) -> () = tensor::nsl_train_optim_params_free;
            [training] nsl_train_param_slot(i64, i64) -> i64 = tensor::nsl_train_param_slot;
            [training] nsl_train_param_alias_guard(i64, i64) -> () = tensor::nsl_train_param_alias_guard;
            // A field on the way to a parameter may be unset: the slot at
            // (object, offset), or null for a null object; and the parameter
            // at its place in the list, or a zero where there is none (ptr, name).
            [training] nsl_field_or_null(i64, i64) -> i64 = tensor::nsl_field_or_null;
            [training] nsl_train_param_or_placeholder(i64, i64) -> i64 = tensor::nsl_train_param_or_placeholder;
            // A train block whose model the program assigns a field of: what
            // was stored goes into the parameter the optimizer steps.
            // (param_list, field_addresses, names, count, layerwise_accum)
            [training] nsl_train_params_new(i64, i64, i64, i64, i8) -> i64 = train_params::nsl_train_params_new;
            // (handle, field_addresses, grads_or_accum_list, after_backward)
            [training] nsl_train_params_sync(i64, i64, i64, i8) -> () = train_params::nsl_train_params_sync;
            // (handle, parameter_index): the loss reaches it (source AD plan).
            [training] nsl_train_params_connect(i64, i64) -> () = train_params::nsl_train_params_connect;
            [training] nsl_train_params_free(i64) -> () = train_params::nsl_train_params_free;
            // (field_address, flags), after a store to a model field.
            [training] nsl_train_param_written(i64, i8) -> () = train_params::nsl_train_param_written;
            // Checkpoint I/O (M14)
            [training] nsl_model_save(i64, i64, i64, i64) -> () = checkpoint::nsl_model_save;
            [training] nsl_model_load(i64, i64, i64) -> () = checkpoint::nsl_model_load;
            // `model_load`: also checks each entry's name against the live parameter
            // at its position (path_ptr, path_len, names_list, param_list).
            [training] nsl_model_load_named(i64, i64, i64, i64) -> () = checkpoint::nsl_model_load_named;
            // `model_load` of a model with adapters: the tensors past `base_count` are
            // adapter tensors, which the file may hold or leave out
            // (path_ptr, path_len, names_list, param_list, base_count).
            [training] nsl_model_load_with_adapters(i64, i64, i64, i64, i64) -> () = checkpoint::nsl_model_load_with_adapters;
            // `-w`: open the weights file at startup and check the tensors the compile
            // specialized on (path_ptr, path_len, expectation_table_ptr, table_len); then
            // each model constructor copies a named tensor into a field
            // (tensor, name_ptr, name_len, strict: 0 skips a tensor whose
            // shape is not the field's).
            [training] nsl_weights_bind(i64, i64, i64, i64) -> () = weights_file::nsl_weights_bind;
            [training] nsl_weights_load_field(i64, i64, i64, i64) -> () = weights_file::nsl_weights_load_field;
            // A constant folded from two weights, converted to the dtype and device
            // of an operand of the operation it replaces (constant, like) -> owned.
            [training] nsl_weights_const_like(i64, i64) -> i64 = weights_file::nsl_weights_const_like;
            // Milestone B + item 8: full training-state checkpoint (θ .nslm + .optim
            // sidecar with m/v moments, micro-batch step counter, data position and
            // RNG state). Save: (path_ptr, path_len, names_list, param_list,
            // state_list_1, state_list_2, step_count, dataloader_handle_or_0,
            // train_epoch). Load: (path_ptr, path_len, names_list, param_list,
            // state_list_1, state_list_2, dataloader_handle_or_0, epochs) -> saved
            // step counter; the
            // restored training epoch comes back through nsl_train_resume_epoch.
            [training] nsl_train_checkpoint_save(i64, i64, i64, i64, i64, i64, i64, i64, i64) -> () = checkpoint::nsl_train_checkpoint_save;
            [training] nsl_train_checkpoint_load(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = checkpoint::nsl_train_checkpoint_load;
            [training] nsl_train_resume_epoch() -> i64 = checkpoint::nsl_train_resume_epoch;
            // Data sources (M19)
            [training] nsl_load_jsonl(i64, i64, i64, i64) -> i64 = data_source::nsl_load_jsonl;
            [training] nsl_load_csv(i64, i64, i64, i64) -> i64 = data_source::nsl_load_csv;
            // (path_ptr, path_len, has_header: 1/0/-1 = detect) -> f32 [rows, cols].
            [training] nsl_load_csv_tensor(i64, i64, i64) -> i64 = data_source::nsl_load_csv_tensor;
            [training] nsl_load_mmap(i64, i64, i64) -> i64 = data_source::nsl_load_mmap;
            // DataLoader (M19)
            [training] nsl_dataloader_create(i64, i64, i64, i64) -> i64 = dataloader::nsl_dataloader_create;
            [training] nsl_dataloader_start(i64) -> () = dataloader::nsl_dataloader_start;
            [training] nsl_dataloader_next_batch(i64) -> i64 = dataloader::nsl_dataloader_next_batch;
            [training] nsl_dataloader_reset(i64) -> () = dataloader::nsl_dataloader_reset;
            [training] nsl_dataloader_stop(i64) -> () = dataloader::nsl_dataloader_stop;
            [training] nsl_dataloader_free(i64) -> () = dataloader::nsl_dataloader_free;
            // Batches per epoch, `len(loader)`.
            [training] nsl_dataloader_total_batches(i64) -> i64 = dataloader::nsl_dataloader_total_batches;
            // A `for` loop over a loader: begin -> iteration, next(loader,
            // iteration, index) -> batch dict or 0, end.
            [training] nsl_dataloader_iter_begin(i64) -> i64 = dataloader::nsl_dataloader_iter_begin;
            [training] nsl_dataloader_iter_next(i64, i64, i64) -> i64 = dataloader::nsl_dataloader_iter_next;
            [training] nsl_dataloader_iter_end(i64, i64) -> () = dataloader::nsl_dataloader_iter_end;
            // Item 8: resumable data position. `slot` is the loader's next DELIVERY
            // slot (not a batch count — the ragged-packed-tail sentinel makes those
            // differ), `identity` fingerprints the corpus + geometry it indexes.
            [training] nsl_dataloader_epoch(i64) -> i64 = dataloader::nsl_dataloader_epoch;
            [training] nsl_dataloader_slot(i64) -> i64 = dataloader::nsl_dataloader_slot;
            [training] nsl_dataloader_identity(i64) -> i64 = dataloader::nsl_dataloader_identity;
            [training] nsl_dataloader_resume_to(i64, i64, i64) -> () = dataloader::nsl_dataloader_resume_to;
            // Packing efficiency (M19)
            // CFTP §4.4 G3 (Sprint 4): fused linear-CE FFI signatures.
            // Sprint v3-2 added trailing `dtype_tag` (0=F32 sentinel preserves
            // pre-v3-2 ABI; 1=F16). Sprint v4-1 extended the sentinel space
            // with 2=Bf16 (same single-i64 trailing arg — no ABI bump).
            // The Cranelift IR call sites in wengert_lower.rs derive the tag
            // from the @fused_lm_ce(dtype=...) decorator via
            // `fused_ce_dtype_for_compiler`. Note: v4-2 wengert refuses
            // tag != 0 pending precision_cast plumbing (see review Finding 2);
            // direct FFI tests with caller-managed 16-bit HBM allocation
            // exercise tags 1 and 2 end-to-end.
            // Forward v1 (small vocab, single CTA per row).
            [training] nsl_fused_linear_ce_forward(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = fused_linear_ce::nsl_fused_linear_ce_forward;
            // Forward large-vocab (Sprint 3 two-kernel path, vocab > 8192).
            [training] nsl_fused_linear_ce_forward_large(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = fused_linear_ce::nsl_fused_linear_ce_forward_large;
            // Backward (shared between v1 and large-vocab forward paths).
            [training] nsl_fused_linear_ce_backward(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = fused_linear_ce::nsl_fused_linear_ce_backward;
            // Sprint 2.5: GEMM-chunked fused linear-CE (production path for large
            // vocab and every biasless head). No PTX/kname/smem args — chunk
            // kernels are runtime constants, heavy math is cuBLAS. bias/dbias
            // pointers are the literal 0 when has_bias == 0.
            [training] nsl_fused_linear_ce_forward_gemm(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = fused_linear_ce::nsl_fused_linear_ce_forward_gemm;
            [training] nsl_fused_linear_ce_backward_gemm(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = fused_linear_ce::nsl_fused_linear_ce_backward_gemm;
            // The same backward with dW ADDED, times dw_alpha (f32 bits, the
            // 16th arg), into a weight's accumulation buffer (a tied embedding's
            // gradient in place). Keep in lock-step with
            // `nsl_fused_linear_ce_backward_gemm_acc` in nsl-runtime/src/fused_linear_ce.rs.
            [training] nsl_fused_linear_ce_backward_gemm_acc(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = fused_linear_ce::nsl_fused_linear_ce_backward_gemm_acc;
            // The head's forward that also computes its backward (dW added,
            // times dw_alpha, into the accumulation buffer; dx written), and
            // the backward's check of the upstream gradient it assumed. Keep in
            // lock-step with `nsl_fused_linear_ce_forward_gemm_grad` /
            // `nsl_fused_lce_check_upstream_grad` in nsl-runtime/src/fused_linear_ce.rs.
            [training] nsl_fused_linear_ce_forward_gemm_grad(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = fused_linear_ce::nsl_fused_linear_ce_forward_gemm_grad;
            [training] nsl_fused_lce_check_upstream_grad(i64, i64) -> () = fused_linear_ce::nsl_fused_lce_check_upstream_grad;
            // CPKD: fused KL-CE distillation loss (forward + backward).
            //
            // ABI LOCK-STEP: these declarations, the call sites in
            // wengert_lower.rs (lower_fused_kl_ce_forward / _backward_extract),
            // and the runtime extern "C" fns in
            // crates/nsl-runtime/src/fused_kl_ce.rs must agree on arg count and
            // order BY HAND — there is no compile-time cross-check (see the
            // 16-vs-18-arg Tier-B lesson above nsl_flash_attention_backward).
            // Forward = 20 args; backward = 23 args.
            [training] nsl_fused_kl_ce_forward(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = fused_kl_ce::nsl_fused_kl_ce_forward [experimental_cpkd];
            [training] nsl_fused_kl_ce_backward(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = fused_kl_ce::nsl_fused_kl_ce_backward [experimental_cpkd];
            // --- M40b: Backward context for source-to-source AD (handle-based) ---
            // --- M43: Gradient accumulation (ABI-fixed) ---
            // (dst, src, num_elems)
            [training] nsl_grad_zero(i64, i64) -> i64 = optim_step::nsl_grad_zero;
            // (grad_ptr, num_elems)
            // Item 4 (2026-08-25): the resolved train/optimizer/scheduler record,
            // installed at TRAIN-BLOCK entry (per block, not per program — a module
            // can hold several train blocks). Joins the .optim sidecar as checkpoint
            // identity; see nsl-runtime/src/train_config_record.rs for the policy.
            [training] nsl_set_train_config_record(i64, i64) -> i64 = train_config_record::nsl_set_train_config_record;
            // D1 (CSLA Stage-2): window-backward anti-vacuity counter — mark once per
            // accumulation window at the head of the buffered backward phase, plus the
            // in-process getter for gates.
            [training] nsl_csla_window_mark() -> () = csla_stat::nsl_csla_window_mark;
            [training] nsl_csla_window_count() -> i64 = csla_stat::nsl_csla_window_count;
            // D1b: one-time pointer-tie guard over param_list (aborts loudly on any
            // aliased pair — per-layer in-place updates would corrupt the alias).
            [training] nsl_csla_assert_params_unaliased(i64) -> () = csla_stat::nsl_csla_assert_params_unaliased;
            // Fused-CE tape-carry gates: fused linear-CE launch counter (0 =
            // forward, 1 = forward_large, 2 = backward) — NSL-callable as
            // fused_lce_launch_count(k).
            [training] nsl_fused_lce_launch_count(i64) -> i64 = fused_linear_ce::nsl_fused_lce_launch_count;
            // Milestone B: weight-stream stat surface — NSL-callable as
            // weight_stream_stat(kind); kinds documented on the runtime fn.
            [training] nsl_weight_stream_stat(i64) -> i64 = weight_stream::nsl_weight_stream_stat;
            // Fused-CE targets dtype bridge: the kernels read targets as s64 but
            // NSL GPU labels are f32 — materialize/free a device i64 copy around
            // each fused forward/backward FFI.
            // Second arg: expected row count (decorator batch*seq) — the runtime
            // aborts loudly on mismatch instead of overreading the staging buffer.
            // Third: vocab_size, for the label range check (negatives become
            // the ignore index, a label >= vocab aborts). Fourth: which
            // decorator the site belongs to (0 @fused_lm_ce, 1 @fused_kl_ce).
            [training] nsl_fused_lce_targets_i64_alloc(i64, i64, i64, i64) -> i64 = fused_linear_ce::nsl_fused_lce_targets_i64_alloc;
            // (x_tensor, w_tensor, batch, seq, vocab_size, hidden_size, site_code)
            // -> void. Aborts when the decorator hints disagree with the head
            // tensors. batch and seq stay SEPARATE: collapsing them to rows here
            // would let a swapped pair through, and the backward builds dx from the
            // pair. site_code names the caller in the diagnostic (0 = @fused_lm_ce,
            // 1/2 = @fused_kl_ce student/teacher) so a refusal never blames the
            // wrong decorator or the wrong hint name.
            [training] nsl_fused_lce_pin_hint_extents(i64, i64, i64, i64, i64, i64, i64) -> () = fused_linear_ce::nsl_fused_lce_pin_hint_extents;
            [training] nsl_fused_lce_targets_i64_free(i64) -> () = fused_linear_ce::nsl_fused_lce_targets_i64_free;
            // D2b weight streaming: pointer-identity host offload of model params
            // (side-table mirrors; tensor pointers never change).
            [training] nsl_weight_stream_register(i64) -> () = weight_stream::nsl_weight_stream_register;
            [training] nsl_weight_stream_upload(i64) -> () = weight_stream::nsl_weight_stream_upload;
            [training] nsl_weight_stream_evict(i64, i64) -> () = weight_stream::nsl_weight_stream_evict;
            [training] nsl_weight_stream_upload_all() -> () = weight_stream::nsl_weight_stream_upload_all;
            // Item 12: re-evict everything after a scoped `upload_all` around a
            // model-touching callback. Arg = writeback (1 if the callback may mutate).
            [training] nsl_weight_stream_reevict_all(i64) -> () = weight_stream::nsl_weight_stream_reevict_all;
            // Item 10: contiguous layer-pack transfers. Arg = NslList of the pack's
            // param tensor pointers; evict also takes writeback.
            [training] nsl_weight_stream_upload_pack(i64) -> () = weight_stream::nsl_weight_stream_upload_pack;
            [training] nsl_weight_stream_evict_pack(i64, i64) -> () = weight_stream::nsl_weight_stream_evict_pack;
            // Item 11: async double-buffer prefetch + event-ordered await.
            [training] nsl_weight_stream_prefetch_pack(i64) -> () = weight_stream::nsl_weight_stream_prefetch_pack;
            [training] nsl_weight_stream_evict_pack_async(i64) -> () = weight_stream::nsl_weight_stream_evict_pack_async;
            [training] nsl_weight_stream_await_pack(i64) -> () = weight_stream::nsl_weight_stream_await_pack;
            [training] nsl_weight_stream_teardown() -> () = weight_stream::nsl_weight_stream_teardown;
            [training] nsl_weight_stream_upload_count() -> i64 = weight_stream::nsl_weight_stream_upload_count;
            [training] nsl_tensor_logsoftmax(i64, i64) -> i64 = tensor::ad_ops::nsl_tensor_logsoftmax;
            [training] nsl_tensor_repeat(i64, i64) -> i64 = tensor::ad_ops::nsl_tensor_repeat;
            [training] nsl_tensor_rope_inverse(i64, i64) -> i64 = tensor::ad_ops::nsl_tensor_rope_inverse;

            // ── optimizer (was runtime_abi/optimizer.rs) ──
            // P1 Muon items 8+10: planned Newton-Schulz orthogonalization primitive
            // (no .item() sync; device-resident norm; materialized tall/wide).
            [optimizer] nsl_tensor_muon_orthogonalize(i64, f64) -> i64 = muon::nsl_tensor_muon_orthogonalize;
            // Muon perf campaign: batched momentum + Newton-Schulz + param update
            // over (params, grads, m, routes) lists; f64 lr/momentum/wd, i64
            // nesterov flag, f64 ns_steps.
            [optimizer] nsl_muon_step_batch(i64, i64, i64, i64, f64, f64, f64, i64, f64) -> () = nsl_muon_step_batch;
            // Muon internal profiler (perf-campaign item 2): explicit begin/end
            // region markers + on-demand report, no-ops unless NSL_MUON_PROF is set.
            [optimizer] nsl_muon_prof_begin(i64) -> () = muon_prof::nsl_muon_prof_begin;
            [optimizer] nsl_muon_prof_end(i64) -> () = muon_prof::nsl_muon_prof_end;
            [optimizer] nsl_muon_prof_report() -> () = muon_prof::nsl_muon_prof_report;
            // Fusion item 1: multi-tensor fused AdamW final step over the whole
            // param/m/v/m_partial lists (one pointer-table launch, bit-identical).
            //
            // The two trailing I64s are the AdamW parameter groups (0 = no no_decay);
            // the final F64 is mp_scale, the two-phase-clip factor folded into the
            // m_partial read, 1.0 = unclipped (exact legacy behaviour, branched around
            // in-kernel). The two features are independent and BOTH are load-bearing —
            // this list, the emission order in `stmt.rs`, and the Rust signature in
            // `fase_step.rs` must stay in lockstep or arguments silently shift.
            [optimizer] nsl_fase_fused_adamw_step_multi(i64, i64, i64, i64, f64, f64, f64, f64, f64, f64, f64, f64, f64, i64, i64, f64) -> () = fase_step::nsl_fase_fused_adamw_step_multi;
            // The same step leaving the accumulators in place for `accum_fresh` to
            // mark: the next window's first writes overwrite them. Same arguments.
            [optimizer] nsl_fase_fused_adamw_step_multi_keep_mp(i64, i64, i64, i64, f64, f64, f64, f64, f64, f64, f64, f64, f64, i64, i64, f64) -> () = fase_step::nsl_fase_fused_adamw_step_multi_keep_mp;
            // Zero-sync device grad-clip + device-control-block multi-tensor AdamW.
            [optimizer] nsl_fase_clip_and_adamw_step_multi(i64, i64, i64, i64, f64, f64, f64, f64, f64, f64, f64, f64, f64, i64, i64, f64, i64) -> () = fase_step::nsl_fase_clip_and_adamw_step_multi;
            // Full-step CUDA Graph capture & 2-slot ping-pong replay.
            [optimizer] nsl_step_graph_begin(i64, f64, f64, f64) -> i64 = cuda::step_graph::nsl_step_graph_begin;
            [optimizer] nsl_step_graph_replay_loss() -> i64 = cuda::step_graph::nsl_step_graph_replay_loss;
            [optimizer] nsl_step_graph_end(i64) -> i64 = cuda::step_graph::nsl_step_graph_end;
            // Fused multi-tensor Lion optimizer step (f32 or bf16 first moment,
            // per-bucket no_decay, optional clip mp_scale and mp zeroing).
            [optimizer] nsl_fase_fused_lion_step_multi(i64, i64, i64, f64, f64, f64, f64, i64, i64, f64, i64) -> () = fase_step::nsl_fase_fused_lion_step_multi;
            // Accumulators that are logically zero (`accum_fresh`): mark a list
            // after the keep-mp step, zero what is still fresh before the buffers
            // are read as gradients, drop the marks before they are freed.
            [optimizer] nsl_accum_mark_fresh(i64) -> () = accum_fresh::nsl_accum_mark_fresh;
            [optimizer] nsl_accum_materialize(i64) -> () = accum_fresh::nsl_accum_materialize;
            [optimizer] nsl_accum_forget(i64) -> () = accum_fresh::nsl_accum_forget;
            // bf16 parameter storage on the normal schedule (`param_dtype=`): compiled `main`
            // declares the mode (banner); the train step stores its selected parameters
            // (param list, index list, mode; idempotent, emitted per micro-step) and its
            // teardown widens them back; the converted count is the gates' anti-vacuity read.
            [optimizer] nsl_set_param_storage(i64) -> () = param_storage::nsl_set_param_storage;
            [optimizer] nsl_param_store_bf16(i64, i64, i64) -> i64 = param_storage::nsl_param_store_bf16;
            [optimizer] nsl_param_store_f32(i64) -> i64 = param_storage::nsl_param_store_f32;
            [optimizer] nsl_param_store_converted() -> i64 = param_storage::nsl_param_store_converted;
            // Master-weight-free OS4-RHT4-PrecondQMC-v14 (sm_120a) storage,
            // compressed transient RHT-64/INT8-64 gradient accumulation, and
            // multi-tensor PrecondQMCAdamW / PrecondQMCMuonHybrid step.
            [optimizer] nsl_param_store_os4(i64, i64, i64, i64) -> i64 = os4_storage::nsl_param_store_os4;
            [optimizer] nsl_os4_wgrad_accum(i64, i64, i64, f64) -> () = os4_storage::nsl_os4_wgrad_accum;
            [optimizer] nsl_os4_grad_accum(i64, i64, f64) -> () = os4_storage::nsl_os4_grad_accum;
            [optimizer] nsl_os4_opt_step(i64, i64, f64, f64, f64, f64, f64, f64, f64, i64, i64, f64, i64, i64) -> () = os4_storage::nsl_os4_opt_step;
            [optimizer] nsl_os4_stats_launched() -> i64 = os4_storage::nsl_os4_stats_launched;
            // Item 8, CSLA half: subset variant — same contract with an extra NslList
            // of i64 param indices (arg 5) selecting which parameters to step. The
            // CSLA layerwise window emits one call per layer group. Same lockstep
            // warning as above: this list, the `stmt.rs` emission order, and the Rust
            // signature in `fase_step.rs` must not drift.
            [optimizer] nsl_fase_fused_adamw_step_multi_idx(i64, i64, i64, i64, i64, f64, f64, f64, f64, f64, f64, f64, f64, f64, i64, i64, f64) -> () = fase_step::nsl_fase_fused_adamw_step_multi_idx;
            // Item 8, bf16-SR arm: the SR twin of the idx entry above. Same contract
            // minus mp_scale (the SR path has no clip fold; the layerwise schedule
            // refuses grad_clip) plus the trailing `step` the SR counter stream is
            // keyed on. No full-list twin exists: bf16-sr requires --weight-stream,
            // which requires --layerwise-accum, so SR only ever batches from the
            // CSLA group update. Same lockstep warning: this list, the `stmt.rs`
            // emission order, and the Rust signature in `sr_bf16.rs` must not drift.
            [optimizer] nsl_fase_fused_adamw_step_bf16sr_multi_idx(i64, i64, i64, i64, i64, f64, f64, f64, f64, f64, f64, f64, f64, f64, i64, i64, i64) -> () = sr_bf16::nsl_fase_fused_adamw_step_bf16sr_multi_idx;
            // FASE two-phase-clip Phase A: global sum-of-squares over an NslList of
            // m_partial tensors with ONE pipeline drain (batched device reduction).
            [optimizer] nsl_fase_sum_sq_list(i64) -> f64 = fase_step::nsl_fase_sum_sq_list;
            // FASE Deferred bias correction: 1/(1 - base^step).  Scalar, no tensor args.
            [optimizer] nsl_bias_correction_inv(f64, i64) -> f64 = fase_bc::nsl_bias_correction_inv;
            // A trailing partial accumulation window that was not stepped on:
            // (pending micro-batches, window, reason code) -> stderr warning.
            [optimizer] nsl_train_partial_window_dropped(i64, i64, i64) -> () = fase_bc::nsl_train_partial_window_dropped;
            // AdamW parameter groups: resolve ONE param's weight decay from its
            // compile-time role flag + its runtime rank.
            // (param, static_exempt, exempt_non_rank2, wd) -> wd_for_this_param
            [optimizer] nsl_optim_param_wd(i64, i64, i64, f64) -> f64 = optim_groups::nsl_optim_param_wd;
            // The stdlib `adam_step` / `adamw_step` / `sgd_step` on dense CPU
            // tensors. Called only from the top of those functions; a 0 result
            // means "not mine", and the function's body runs.
            // (param, gradient, m, v, lr, beta1, beta2, eps, wd, t) -> handled
            [optimizer] nsl_optim_adam_step(i64, i64, i64, i64, f64, f64, f64, f64, f64, f64) -> i64 = optim_step::nsl_optim_adam_step;
            // (param, gradient, velocity, lr, momentum, dampening, wd, nesterov) -> handled
            [optimizer] nsl_optim_sgd_step(i64, i64, i64, f64, f64, f64, f64, i8) -> i64 = optim_step::nsl_optim_sgd_step;
            // FASE Deferred two-phase grad clip: sum of squared elements, in-place scale.
            [optimizer] nsl_tensor_sum_sq(i64) -> f64 = tensor::nsl_tensor_sum_sq;
            [optimizer] nsl_tensor_mul_scalar_inplace(i64, f64) -> () = tensor::nsl_tensor_mul_scalar_inplace;
            // Item 3: the compiled ParameterPlan, cross-checked against the three
            // residency tables at run time. LOCKSTEP: the flag bits are
            // `nsl_runtime::param_plan::PLAN_*`, re-exported by
            // `crate::parameter_plan` — there is no second copy to keep in sync.
            [optimizer] nsl_param_plan_declare(i64, i64, i64) -> i64 = param_plan::nsl_param_plan_declare;
            // (tensor, idx, flags)
            [optimizer] nsl_param_plan_verify() -> i64 = param_plan::nsl_param_plan_verify;
            [optimizer] nsl_param_plan_teardown() -> i64 = param_plan::nsl_param_plan_teardown;
            // P4 item 17: SR-BF16 authoritative weights
            [optimizer] nsl_sr_bf16_enable() -> () = sr_bf16::nsl_sr_bf16_enable;
            [optimizer] nsl_sr_bf16_note_param(i64, i64) -> () = sr_bf16::nsl_sr_bf16_note_param;
            // (tensor, idx)
            // P4 item 18 rung 2: (src_f32, dst_bf16, step, param_idx)
            [optimizer] nsl_muon_state_sr_store(i64, i64, i64, i64) -> () = sr_bf16::nsl_muon_state_sr_store;
            [optimizer] nsl_sr_bf16_step_adamw(i64, i64, i64, i64, f64, f64, f64, f64, f64, f64, f64, f64, f64, i64) -> () = sr_bf16::nsl_sr_bf16_step_adamw;
            [optimizer] nsl_zero3_reduce_grad_slot(i64, i64) -> i64 = zero::nsl_zero3_reduce_grad_slot [experimental_cpdt];
            // (list, idx)
            // p9: fused per-param FASE-Deferred AdamW step — one launch for the whole
            // m/v/θ update. (theta, m, v, m_partial, lr, β₁, 1-β₁, β₂, 1-β₂, ε, wd,
            // bc1_inv, bc2_inv) → void.
            [optimizer] nsl_fase_fused_adamw_step(i64, i64, i64, i64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> () = fase_step::nsl_fase_fused_adamw_step;

            // ── distributed (was runtime_abi/distributed.rs) ──
            // --- M41: Disaggregated inference ---
            [distributed] nsl_disagg_init(i64, i64, i64, i64) -> i64 = disaggregated::router::nsl_disagg_init [experimental_cfie];
            [distributed] nsl_disagg_get_role() -> i64 = disaggregated::router::nsl_disagg_get_role [experimental_cfie];
            [distributed] nsl_disagg_get_rank() -> i64 = disaggregated::router::nsl_disagg_get_rank [experimental_cfie];
            [distributed] nsl_disagg_destroy() -> i64 = disaggregated::router::nsl_disagg_destroy [experimental_cfie];
            [distributed] nsl_disagg_worker_init(i64, i64, i64) -> i64 = disaggregated::worker::nsl_disagg_worker_init [experimental_cfie];
            [distributed] nsl_disagg_worker_destroy() -> i64 = disaggregated::worker::nsl_disagg_worker_destroy [experimental_cfie];
            [distributed] nsl_disagg_prefill_loop(i64) -> i64 = disaggregated::worker::nsl_disagg_prefill_loop [experimental_cfie];
            [distributed] nsl_disagg_decode_loop(i64) -> i64 = disaggregated::worker::nsl_disagg_decode_loop [experimental_cfie];
            // --- M41b: KV transfer backends ---
            [distributed] nsl_kv_transfer_init(i64, i64) -> i64 = disaggregated::kv_transfer::nsl_kv_transfer_init [experimental_cfie];
            [distributed] nsl_kv_transfer_send(i64, i64, i64, i64, i64) -> i64 = disaggregated::kv_transfer::nsl_kv_transfer_send [experimental_cfie];
            [distributed] nsl_kv_transfer_recv(i64, i64, i64, i64) -> i64 = disaggregated::kv_transfer::nsl_kv_transfer_recv [experimental_cfie];
            [distributed] nsl_kv_transfer_destroy() -> i64 = disaggregated::kv_transfer::nsl_kv_transfer_destroy [experimental_cfie];
            // --- M30: Tensor parallelism ---
            [distributed] nsl_tp_init() -> i64 = tensor_parallel::ffi::nsl_tp_init [experimental_cpdt];
            [distributed] nsl_tp_rank() -> i64 = tensor_parallel::ffi::nsl_tp_rank [experimental_cpdt];
            [distributed] nsl_tp_world_size() -> i64 = tensor_parallel::ffi::nsl_tp_world_size [experimental_cpdt];
            [distributed] nsl_tp_all_reduce_sum(i64, i64, i64, i64, i64) -> i64 = tensor_parallel::ffi::nsl_tp_all_reduce_sum [experimental_cpdt];
            [distributed] nsl_tp_all_gather(i64, i64, i64, i64, i64) -> i64 = tensor_parallel::ffi::nsl_tp_all_gather [experimental_cpdt];
            [distributed] nsl_tp_broadcast(i64, i64, i64, i64, i64) -> i64 = tensor_parallel::ffi::nsl_tp_broadcast [experimental_cpdt];
            [distributed] nsl_tp_barrier() -> i64 = tensor_parallel::ffi::nsl_tp_barrier [experimental_cpdt];
            [distributed] nsl_tp_destroy() -> i64 = tensor_parallel::ffi::nsl_tp_destroy [experimental_cpdt];
            // --- M43: Pipeline parallelism ---
            [distributed] nsl_pipeline_init(i64, i64, i64) -> i64 = pipeline::comm::nsl_pipeline_init [experimental_cpdt];
            [distributed] nsl_pipeline_send(i64, i64, i64, i64) -> i64 = pipeline::comm::nsl_pipeline_send [experimental_cpdt];
            [distributed] nsl_pipeline_recv(i64, i64, i64, i64, i64, i64) -> i64 = pipeline::comm::nsl_pipeline_recv [experimental_cpdt];
            [distributed] nsl_pipeline_send_grad(i64, i64, i64, i64) -> i64 = pipeline::comm::nsl_pipeline_send_grad [experimental_cpdt];
            [distributed] nsl_pipeline_recv_grad(i64, i64, i64, i64, i64, i64) -> i64 = pipeline::comm::nsl_pipeline_recv_grad [experimental_cpdt];
            [distributed] nsl_pipeline_barrier() -> i64 = pipeline::comm::nsl_pipeline_barrier [experimental_cpdt];
            [distributed] nsl_pipeline_destroy() -> i64 = pipeline::comm::nsl_pipeline_destroy [experimental_cpdt];
            // --- M43: ZeRO optimizer (ABI-fixed: match runtime signatures exactly) ---
            [distributed] nsl_zero_init(i64, i64) -> i64 = zero::nsl_zero_init [experimental_cpdt];
            // (stage, world_size)
            // (num_params)
            [distributed] nsl_zero_partition_bytes(i64, i64) -> i64 = zero::nsl_zero_partition_bytes [experimental_cpdt];
            // (param_list, num_params)
            [distributed] nsl_zero_destroy() -> i64 = zero::nsl_zero_destroy [experimental_cpdt];
            [distributed] nsl_zero_reduce_grads(i64, i64) -> i64 = zero::nsl_zero_reduce_grads [experimental_cpdt];
            // (grad_ptr, num_elems)
            [distributed] nsl_zero_step() -> i64 = zero::nsl_zero_step [experimental_cpdt];
            // ()
            // D3 (ZeRO-1): post-step parameter sync — broadcast each param from
            // its owner rank (idx % world_size) so all ranks hold the full model.
            [distributed] nsl_zero_sync_params(i64, i64) -> i64 = zero::nsl_zero_sync_params [experimental_cpdt];
            // (param_list, num_params)
            [distributed] nsl_zero_owns_param(i64) -> i64 = zero::nsl_zero_owns_param [experimental_cpdt];
            // (param_idx) -> 1 if owned
            // (accum_list, num_params) -> NslList of owned indices; zeroes non-owners'
            // m_partial. Caller frees the list.
            [distributed] nsl_zero_owned_step_indices(i64, i64) -> i64 = zero::nsl_zero_owned_step_indices [experimental_cpdt];
            // P3 ZeRO-3: tensor-granular parameter sharding (items 12-14).
            [distributed] nsl_zero3_enable() -> i64 = zero::nsl_zero3_enable [experimental_cpdt];
            [distributed] nsl_zero3_note_param(i64, i64) -> i64 = zero::nsl_zero3_note_param [experimental_cpdt];
            // (tensor, idx)
            // Item 11: elementwise 1/ws sharding (--zero-elementwise). Mark is
            // plan-driven and precedes the registration belt (the sr-note pattern);
            // the step runs on EVERY rank over its own slice — scalar order mirrors
            // nsl_fase_fused_adamw_step.
            // (tensor, idx, sr) — `sr` is the plan entry's storage decision (item 16x11)
            [distributed] nsl_zero3_mark_elementwise(i64, i64, i64) -> i64 = zero::nsl_zero3_mark_elementwise [experimental_cpdt];
            // Owner-only moments: THIS RANK's slice-sized m/v for an elementwise
            // param. Sized from the carved ElemShard, so it MUST be emitted after
            // the weight-stream register belt (it aborts otherwise). Notes its own
            // element count against `optim_elems`.
            [distributed] nsl_zero3_alloc_elem_moment(i64, i64) -> i64 = zero::nsl_zero3_alloc_elem_moment [experimental_cpdt];
            // (theta, idx)
            [distributed] nsl_zero3_elem_adamw_step(i64, i64, i64, i64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> i64 = zero::nsl_zero3_elem_adamw_step [experimental_cpdt];
            // Item 16×11: the composed bf16-sr elementwise step — same scalar order
            // plus the trailing optimizer step the SR counter stream is keyed on.
            [distributed] nsl_zero3_elem_sr_adamw_step(i64, i64, i64, i64, f64, f64, f64, f64, f64, f64, f64, f64, f64, i64) -> i64 = zero::nsl_zero3_elem_sr_adamw_step [experimental_cpdt];
            // D3 v2: record an owned optimizer-moment allocation's element count so the
            // G3 gate can prove per-rank optimizer state shrank to ~1/world_size.
            [distributed] nsl_zero_note_optim_alloc(i64) -> i64 = zero::nsl_zero_note_optim_alloc [experimental_cpdt];
            // (tensor_ptr) -> running elems
            // (tensor_ptr) -> running REPLICA elems; the MomentFill::Full half that
            // nsl_zero_note_optim_alloc deliberately excludes.
            [distributed] nsl_zero_note_replicated_optim_alloc(i64) -> i64 = zero::nsl_zero_note_replicated_optim_alloc [experimental_cpdt];
            // --- M34: Context parallelism (ring attention) ---
            // Extern signatures REMOVED across two cycles:
            //   * CPDT Part III v2.22 unlinked the ring FFI chain from codegen
            //     (`nsl_cp_init` / `nsl_sequence_partition` / `nsl_ring_attention`
            //     / `nsl_ring_send_recv` / `nsl_sequence_gather` / `nsl_cp_destroy`)
            //     and fell `@context_parallel` through to naive attention.
            //   * M34 v1 (this cycle) deleted the six runtime stubs themselves from
            //     `crates/nsl-runtime/src/context_parallel/ffi.rs` (they were dead
            //     symbols with wrong positional layouts) and shipped the
            //     single-node ring-attention composer
            //     (`run_ring_attention_full`) verified against `naive_attention`
            //     on a matrix of shapes and ring sizes. Multi-device distribution
            //     is deferred until NCCL/IPC lands.
            // When multi-device distribution lands, a fresh runtime FFI shape gets
            // designed and the extern table + emission + runtime impl all get
            // wired together against the new shape.

            // ── inference (was runtime_abi/inference.rs) ──
            // Standalone weight provider and arg parser (M24)
            [inference] nsl_standalone_init_embedded(i64, i64) -> () = weight_provider::nsl_standalone_init_embedded;
            [inference] nsl_standalone_init_sidecar(i64, i64) -> () = weight_provider::nsl_standalone_init_sidecar;
            [inference] nsl_standalone_args_init(i64, i64) -> () = weight_provider::nsl_standalone_args_init;
            [inference] nsl_standalone_args_finish() -> () = weight_provider::nsl_standalone_args_finish;
            // Paged KV-cache (M25)
            [inference] nsl_kv_cache_init(i64, i64, i64, i64, i64) -> i64 = paged_kv::manager::nsl_kv_cache_init [experimental_cfie];
            [inference] nsl_kv_cache_init_gpu(i64, i64, i64, i64, i64) -> i64 = paged_kv::manager::nsl_kv_cache_init_gpu [experimental_cfie];
            [inference] nsl_kv_cache_alloc_seq(i64) -> i64 = paged_kv::manager::nsl_kv_cache_alloc_seq [experimental_cfie];
            [inference] nsl_kv_cache_append(i64, i64) -> i64 = paged_kv::manager::nsl_kv_cache_append [experimental_cfie];
            [inference] nsl_kv_cache_k_ptr(i64, i64, i64) -> i64 = paged_kv::manager::nsl_kv_cache_k_ptr [experimental_cfie];
            [inference] nsl_kv_cache_v_ptr(i64, i64, i64) -> i64 = paged_kv::manager::nsl_kv_cache_v_ptr [experimental_cfie];
            [inference] nsl_kv_cache_free_seq(i64, i64) -> () = paged_kv::manager::nsl_kv_cache_free_seq [experimental_cfie];
            [inference] nsl_kv_cache_seq_len(i64, i64) -> i64 = paged_kv::manager::nsl_kv_cache_seq_len [experimental_cfie];
            [inference] nsl_kv_cache_seq_blocks(i64, i64) -> i64 = paged_kv::manager::nsl_kv_cache_seq_blocks [experimental_cfie];
            [inference] nsl_kv_cache_seq_num_blocks(i64, i64) -> i64 = paged_kv::manager::nsl_kv_cache_seq_num_blocks [experimental_cfie];
            [inference] nsl_kv_cache_utilization(i64) -> f64 = paged_kv::manager::nsl_kv_cache_utilization [experimental_cfie];
            [inference] nsl_kv_cache_destroy(i64) -> () = paged_kv::manager::nsl_kv_cache_destroy [experimental_cfie];
            // M29: Serving engine
            [inference] nsl_serve_init(i64, i64, i64, i64) -> i64 = serving::ffi::nsl_serve_init [experimental_cfie];
            [inference] nsl_serve_destroy() -> i64 = serving::ffi::nsl_serve_destroy [experimental_cfie];
            // --- CFIE: grammar-table lookup (host-side; tests only) ---
            // --- CFIE: KV sequence-slot free-list ---
            [inference] nsl_cfie_kv_slots_init(i64, i64) -> i64 = cfie::ffi::nsl_cfie_kv_slots_init [experimental_cfie];
            [inference] nsl_cfie_kv_slot_acquire() -> i64 = cfie::ffi::nsl_cfie_kv_slot_acquire [experimental_cfie];
            [inference] nsl_cfie_kv_slot_release(i64) -> i64 = cfie::ffi::nsl_cfie_kv_slot_release [experimental_cfie];
            [inference] nsl_cfie_kv_slot_advance(i64, i64) -> i64 = cfie::ffi::nsl_cfie_kv_slot_advance [experimental_cfie];
            [inference] nsl_cfie_kv_slot_rollback(i64, i64) -> i64 = cfie::ffi::nsl_cfie_kv_slot_rollback [experimental_cfie];
            // --- CFIE: compiled-engine registration/lifecycle + launch FFIs.
            // All params/returns i64.  Kernel kinds: 1=fused_sample,
            // 2=decode_block, 6=draft decode_block, 7=draft_sample. ---
            [inference] nsl_cfie_register_kernel(i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = cfie::engine::nsl_cfie_register_kernel [experimental_cfie];
            [inference] nsl_cfie_kv_pool_alloc(i64) -> i64 = cfie::engine::nsl_cfie_kv_pool_alloc [experimental_cfie];
            // bytes
            [inference] nsl_cfie_engine_finalize() -> i64 = cfie::engine::nsl_cfie_engine_finalize [experimental_cfie];
            [inference] nsl_cfie_engine_destroy() -> i64 = cfie::engine::nsl_cfie_engine_destroy [experimental_cfie];
            // --- CFIE Cycle 9: runtime weight binding (production upload FFIs).
            // Cast host f32 [out][in] row-major -> device f16/f32, persistent
            // pool, engine-tracked; reset frees them. ---
            [inference] nsl_cfie_upload_weight_f16(i64, i64) -> i64 = cfie::engine::nsl_cfie_upload_weight_f16 [experimental_cfie];
            [inference] nsl_cfie_upload_weight_f32(i64, i64) -> i64 = cfie::engine::nsl_cfie_upload_weight_f32 [experimental_cfie];
            [inference] nsl_cfie_weights_reset() -> i64 = cfie::engine::nsl_cfie_weights_reset [experimental_cfie];
            [inference] nsl_cfie_launch_fused_sample(i64, i64, i64, i64, i64, i64) -> i64 = cfie::engine::nsl_cfie_launch_fused_sample [experimental_cfie];
            [inference] nsl_cfie_launch_decode_block(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = cfie::engine::nsl_cfie_launch_decode_block [experimental_cfie];
            [inference] nsl_cfie_decode_step(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = cfie::engine::nsl_cfie_decode_step [experimental_cfie];
            // --- CFIE Cycle 10: model binding + generation driver. bind_model
            // resolves an NslModel's host f32 weights by the HF-Llama name
            // convention, uploads them, and records the device weight table;
            // generate drives the decode loop over a prompt; generate_reset
            // clears the binding without freeing the weight buffers. ---
            [inference] nsl_cfie_bind_model(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = cfie::engine::nsl_cfie_bind_model [experimental_cfie];
            [inference] nsl_cfie_generate(i64, i64, i64, i64, i64, i64, i64) -> i64 = cfie::engine::nsl_cfie_generate [experimental_cfie];
            [inference] nsl_cfie_generate_reset() -> i64 = cfie::engine::nsl_cfie_generate_reset [experimental_cfie];
            // --- CFIE Cycle 12: host token-buffer <-> tokenizer-tensor bridge.
            // tokens_to_tensor turns generate's out-buffer into the 1-D f64
            // tensor nsl_tokenizer_decode consumes (text output); tensor_to_tokens
            // turns nsl_tokenizer_encode's tensor into generate's host i64 prompt
            // array (runtime-encoded prompt). ---
            [inference] nsl_cfie_tokens_to_tensor(i64, i64) -> i64 = cfie::bridge::nsl_cfie_tokens_to_tensor [experimental_cfie];
            [inference] nsl_cfie_tensor_to_tokens(i64, i64, i64) -> i64 = cfie::bridge::nsl_cfie_tensor_to_tokens [experimental_cfie];
            // --- CFIE Cycle 13 (G15 draft-model-in-binary): draft-model binding
            // + engine-held draft KV pool + speculative decode driver.  The
            // serve wiring emits bind_draft_model/draft_pool_alloc at serve init
            // (after the target bind) and speculative_generate from the
            // endpoint's generate() when the speculative draft is configured;
            // the launch FFIs are the kind-6/7 wrappers the driver uses
            // internally (registered for ABI completeness + direct testing). ---
            [inference] nsl_cfie_bind_draft_model(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = cfie::engine::nsl_cfie_bind_draft_model [experimental_cfie];
            [inference] nsl_cfie_draft_pool_alloc(i64) -> i64 = cfie::engine::nsl_cfie_draft_pool_alloc [experimental_cfie];
            // bytes
            [inference] nsl_cfie_draft_reset() -> i64 = cfie::engine::nsl_cfie_draft_reset [experimental_cfie];
            [inference] nsl_cfie_launch_draft_block(i64, i64, i64, i64) -> i64 = cfie::engine::nsl_cfie_launch_draft_block [experimental_cfie];
            [inference] nsl_cfie_launch_draft_sample(i64, i64, i64, i64) -> i64 = cfie::engine::nsl_cfie_launch_draft_sample [experimental_cfie];
            [inference] nsl_cfie_speculative_generate(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = cfie::engine::nsl_cfie_speculative_generate [experimental_cfie];
            // --- M32: MoE runtime functions ---
            [inference] nsl_moe_scatter(i64, i64, i64, i64, i64, i64) -> i64 = moe::ffi::nsl_moe_scatter [experimental_cpdt];
            [inference] nsl_moe_gather(i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = moe::ffi::nsl_moe_gather [experimental_cpdt];
            [inference] nsl_moe_dispatch_full(i64, i64, i64, i64, i64) -> i64 = moe::ffi::nsl_moe_dispatch_full [experimental_cpdt];
            // CPDT Part III v1 production-forward (M32 gap closure): same as v1
            // plus `experts_ptr`, `hidden_dim`, `intermediate_dim` (3 extra i64
            // args, total 8). Returns NslTensor `[total_tokens, intermediate_dim]`
            // (note: trailing dim differs from v1's `[total_tokens, hidden_dim]`
            // identity output). See crates/nsl-runtime/src/moe/ffi.rs.
            [inference] nsl_moe_dispatch_full_v2(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = moe::ffi::nsl_moe_dispatch_full_v2 [experimental_cpdt];
            // CPDT Part III v2.2 paper-faithful MoE FFN: per-expert kernel is
            // `up → SiLU → down` instead of v2's single matmul. 10 i64 args:
            // tokens, logits, experts_up, experts_down, num_experts, top_k,
            // capacity_factor_bits, hidden_dim, intermediate_dim, activation_kind,
            // experts_up_bias_ptr, experts_down_bias_ptr (v2.11: bias args are
            // nullable — pass 0 for no bias).
            // Returns NslTensor `[total_tokens, hidden_dim]` (back to hidden,
            // unlike v2's intermediate). See nsl-runtime/src/moe/ffi.rs.
            [inference] nsl_moe_dispatch_full_v3(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = moe::ffi::nsl_moe_dispatch_full_v3 [experimental_cpdt];
            // CPDT Part III v2.5+v2.8 Mixtral gated MoE FFN: per-expert kernel is
            // `gate_act(gate) * up → down` where gate_act is selected by
            // gate_activation_kind. 11 i64 args: tokens, logits, experts_gate,
            // experts_up, experts_down, num_experts, top_k, capacity_factor_bits,
            // hidden_dim, intermediate_dim, gate_activation_kind (v2.8: 1=SwiGLU,
            // 2=GeGLU, 3=ReGLU). Output shape matches v3
            // `[total_tokens, hidden_dim]`. See nsl-runtime/src/moe/ffi.rs.
            [inference] nsl_moe_dispatch_full_v4(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = moe::ffi::nsl_moe_dispatch_full_v4 [experimental_cpdt];
            // --- M33: Speculative decoding runtime functions ---
            [inference] nsl_speculative_decode_step(i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = speculative::ffi::nsl_speculative_decode_step [experimental_cfie];
            // --- M44: Constrained decoding (grammar FSM) ---
            // M44b: Constrained decoding serve integration

            // ── quantization (was runtime_abi/quantization.rs) ──
            // CPDT §3.2: INT8 blockwise quantization (the headline 4× memory result)
            [quantization] nsl_tensor_quant_int8_blockwise(i64, i64) -> i64 = tensor::int8_blockwise::nsl_tensor_quant_int8_blockwise;
            [quantization] nsl_tensor_dequant_int8_blockwise(i64) -> i64 = tensor::int8_blockwise::nsl_tensor_dequant_int8_blockwise;
            // Quantization (M16)
            [quantization] nsl_qtensor_quantize(i64, i64, i64, i64, i64) -> i64 = quantize::nsl_qtensor_quantize;
            [quantization] nsl_qtensor_dequantize(i64) -> i64 = quantize::nsl_qtensor_dequantize;
            [quantization] nsl_qtensor_matmul_mixed(i64, i64) -> i64 = quantize::nsl_qtensor_matmul_mixed;
            [quantization] nsl_qtensor_free(i64) -> () = quantize::nsl_qtensor_free;
            [quantization] nsl_qtensor_release(i64) -> () = quantize::nsl_qtensor_release;
            [quantization] nsl_qtensor_dtype(i64) -> i64 = quantize::nsl_qtensor_dtype;
            [quantization] nsl_qtensor_shape(i64) -> i64 = quantize::nsl_qtensor_shape;
            [quantization] nsl_qtensor_to_device(i64, i64) -> i64 = quantize::nsl_qtensor_to_device;
            [quantization] nsl_qtensor_memory_bytes(i64) -> i64 = quantize::nsl_qtensor_memory_bytes;
            [quantization] nsl_qtensor_calibrate_awq(i64, i64, i64, i64, i64, i64, i64) -> i64 = quantize::nsl_qtensor_calibrate_awq;
            [quantization] nsl_qtensor_quantize_mse(i64, i64, i64, i64, i64) -> i64 = quantize::nsl_qtensor_quantize_mse;
            [quantization] nsl_tensor_fake_quant(i64, i64, i64, i64) -> i64 = quantize::nsl_tensor_fake_quant;
            [quantization] nsl_tensor_fake_quant_backward(i64, i64, i64, i64, i64) -> i64 = quantize::nsl_tensor_fake_quant_backward;
            // Custom dtype registry (M23)
            [quantization] nsl_register_custom_dtype(i64, i64, i64, i64, i64, i64, i64, i64) -> () = tensor::nsl_register_custom_dtype;
            [quantization] nsl_finalize_dtype_registry() -> () = tensor::nsl_finalize_dtype_registry;
            [quantization] nsl_tensor_to_custom_dtype(i64, i64) -> i64 = tensor::nsl_tensor_to_custom_dtype;
            [quantization] nsl_tensor_from_custom_dtype(i64) -> i64 = tensor::nsl_tensor_from_custom_dtype;
            // M42b: Quantized FlashAttention (KV-cache in INT8/FP8)
            [quantization] nsl_rope_cache_write(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = flash_attention::nsl_rope_cache_write;
            // --- M35: FP8 compute ---
            [quantization] nsl_fp8_cast(i64, i64, f64) -> i64 = fp8::nsl_fp8_cast;
            [quantization] nsl_fp8_matmul_training(i64, i64, i8) -> i64 = fp8::nsl_fp8_matmul_training;
            [quantization] nsl_fp8_quantize_e5m2(i64, f64) -> i64 = fp8::nsl_fp8_quantize_e5m2;
            // --- M35: 4-bit packed weight, per-group round-to-nearest (named AWQ; see awq.rs) ---
            // --- M35: GPTQ quantization ---
            // --- M42: KV-cache compression ---

            // ── diagnostics (was runtime_abi/diagnostics.rs) ──
            // Training diagnostics (temporary)
            [diagnostics] nsl_debug_gpu_mem(i64) -> () = tensor::nsl_debug_gpu_mem;
            [diagnostics] nsl_gpu_drain_cache() -> () = tensor::nsl_gpu_drain_cache;
            [diagnostics] nsl_gpu_set_persistent_pool() -> () = tensor::nsl_gpu_set_persistent_pool;
            [diagnostics] nsl_gpu_set_transient_pool() -> () = tensor::nsl_gpu_set_transient_pool;
            // P0.1 per-surface VRAM accounting (tag values: caching_allocator::SurfaceTag)
            [diagnostics] nsl_gpu_set_alloc_surface(i8) -> () = tensor::nsl_gpu_set_alloc_surface;
            [diagnostics] nsl_gpu_get_alloc_surface() -> i8 = tensor::nsl_gpu_get_alloc_surface;
            // A1 unified accounting: numeric VRAM getters (peak / counts / per-surface)
            // + stable allocation identity. First in-process VRAM-peak API — gates and
            // WGGO read these instead of scraping NSL_MEMSTATS stderr.
            [diagnostics] nsl_gpu_peak_allocated_bytes() -> i64 = tensor::nsl_gpu_peak_allocated_bytes;
            [diagnostics] nsl_flash_bwd_det_routed_count() -> i64 = flash_attention::nsl_flash_bwd_det_routed_count;
            [diagnostics] nsl_gpu_cumulative_alloc_count() -> i64 = tensor::nsl_gpu_cumulative_alloc_count;
            [diagnostics] nsl_gpu_surface_peak_bytes(i8) -> i64 = tensor::nsl_gpu_surface_peak_bytes;
            [diagnostics] nsl_gpu_surface_at_peak_bytes(i8) -> i64 = tensor::nsl_gpu_surface_at_peak_bytes;
            [diagnostics] nsl_gpu_reset_mem_stats() -> () = tensor::nsl_gpu_reset_mem_stats;
            [diagnostics] nsl_debug_gpu_alloc_summary(i64) -> () = tensor::nsl_debug_gpu_alloc_summary;
            // Health monitor FFI (dev-tools phase 4)
            [diagnostics] nsl_health_record_loss(f64, i64) -> () = health::ffi::nsl_health_record_loss;
            [diagnostics] nsl_health_record_grad_norm(i64, i64, i32, f64) -> () = health::ffi::nsl_health_record_grad_norm;
            [diagnostics] nsl_health_record_weight_norm(i64, i64, f64, i8) -> () = health::ffi::nsl_health_record_weight_norm;
            [diagnostics] nsl_health_flush_snapshot(i64, i64) -> i32 = health::ffi::nsl_health_flush_snapshot;
            [diagnostics] nsl_health_set_flush_interval(i64) -> () = health::ffi::nsl_health_set_flush_interval;
            // Inspector FFI (dev-tools phase 5)
            [diagnostics] nsl_tensor_stats(i64, i64) -> i32 = inspect::stats_kernel::nsl_tensor_stats;
            [diagnostics] nsl_inspect_record_stats(i64, i64, i64, i64) -> i32 = inspect::ffi::nsl_inspect_record_stats;
            [diagnostics] nsl_inspect_dump_full(i64, i64, i64, i64) -> i32 = inspect::ffi::nsl_inspect_dump_full;
            [diagnostics] nsl_inspect_set_dir(i64, i64) -> () = inspect::ffi::nsl_inspect_set_dir;
            [diagnostics] nsl_health_get_last_loss() -> f64 = health::ffi::nsl_health_get_last_loss;
            [diagnostics] nsl_health_get_loss_ema() -> f64 = health::ffi::nsl_health_get_loss_ema;
            [diagnostics] nsl_health_get_loss_ema_slope() -> f64 = health::ffi::nsl_health_get_loss_ema_slope;
            [diagnostics] nsl_health_get_grad_norm_total() -> f64 = health::ffi::nsl_health_get_grad_norm_total;
            [diagnostics] nsl_health_get_nan_inf_count_window() -> i64 = health::ffi::nsl_health_get_nan_inf_count_window;
            // Timing and allocation tracking
            [diagnostics] nsl_clock() -> f64 = math::nsl_clock;
            // NSL_PHASE_TIMING train-block instrumentation (deferral-closure
            // 2026-07-14): device sync + per-phase wall-clock report lines.
            [diagnostics] nsl_cuda_device_synchronize() -> () = math::nsl_cuda_device_synchronize;
            [diagnostics] nsl_phase_fwd_bwd_report(f64, f64) -> () = math::nsl_phase_fwd_bwd_report;
            [diagnostics] nsl_phase_optim_report(f64) -> () = math::nsl_phase_optim_report;
            [diagnostics] nsl_alloc_reset() -> i64 = math::nsl_alloc_reset;
            [diagnostics] nsl_alloc_count() -> i64 = math::nsl_alloc_count;
            [diagnostics] nsl_alloc_bytes() -> i64 = math::nsl_alloc_bytes;
            [diagnostics] nsl_model_to_device(i64, i64, i64) -> () = tensor::nsl_model_to_device;
            // Memory profiler (M25)
            [diagnostics] nsl_profiler_start(i64) -> () = profiling::nsl_profiler_start;
            [diagnostics] nsl_profiler_stop() -> () = profiling::nsl_profiler_stop;
            [diagnostics] nsl_profiler_dump(i64, i64) -> () = profiling::nsl_profiler_dump;
            [diagnostics] nsl_profiler_peak() -> i64 = profiling::nsl_profiler_peak;
            // Dev Tools Phase 2, Task 5: kernel-launch profile hooks.
            // Emitted around every GPU `kernel { ... }` launch when codegen runs
            // with `profile_kernels` enabled. Take a single i32 kernel_id matching
            // the dense ids assigned by ManifestBuilder::reserve_id().
            [diagnostics] nsl_profile_kernel_begin(i32) -> () = profiler::ffi::nsl_profile_kernel_begin;
            [diagnostics] nsl_profile_kernel_end(i32) -> () = profiler::ffi::nsl_profile_kernel_end;
            // Kernel profiler (M26) — flush is NOT registered here (Rust-only atexit call)
            [diagnostics] nsl_kernel_profiler_start() -> () = kernel_profiler::nsl_kernel_profiler_start;
            [diagnostics] nsl_kernel_profiler_stop() -> () = kernel_profiler::nsl_kernel_profiler_stop;
            // Execution fingerprint: (ptr, len) of a .rodata k=v record naming the
            // compile flags that decide training arithmetic. Installed before user
            // code so a checkpoint written later carries it.
            [diagnostics] nsl_set_exec_fingerprint(i64, i64) -> i64 = exec_fingerprint::nsl_set_exec_fingerprint;
            // --- M45: Tensor debugger trace ---
            [diagnostics] nsl_trace_init() -> i64 = tensor_trace::nsl_trace_init;
            [diagnostics] nsl_trace_flush() -> i64 = tensor_trace::nsl_trace_flush;
            [diagnostics] nsl_trace_record_op(i64, i64, i64, i64) -> i64 = tensor_trace::nsl_trace_record_op;
            [diagnostics] nsl_trace_nan_warning(i64, i64) -> i64 = tensor_trace::nsl_trace_nan_warning;

            // ── abi_memory (was runtime_abi/memory.rs) ──
            // Milestone C p2 Stage-2B: the placed transient arena. `bind` arms a
            // single-shot, size-exact pin that the device allocator consumes; `unbind`
            // disarms it so an op that took a non-allocating path cannot leak the pin
            // into an unrelated allocation.
            [abi_memory] nsl_arena_init(i64, i64) -> i64 = transient_arena::nsl_arena_init;
            [abi_memory] nsl_arena_bind(i64, i64, i64) -> () = transient_arena::nsl_arena_bind;
            [abi_memory] nsl_arena_unbind() -> () = transient_arena::nsl_arena_unbind;
            [abi_memory] nsl_arena_unbind_verify(i64) -> () = transient_arena::nsl_arena_unbind_verify;
            [abi_memory] nsl_arena_declare_slot(i64, i64) -> () = transient_arena::nsl_arena_declare_slot;
            [abi_memory] nsl_arena_check() -> i64 = transient_arena::nsl_arena_check;
            [abi_memory] nsl_arena_check_step(i64) -> () = transient_arena::nsl_arena_check_step;
            [abi_memory] nsl_arena_destroy() -> () = transient_arena::nsl_arena_destroy;
            // M36: GPU memory slab (compile-time planned device memory arena)
            [abi_memory] nsl_gpu_slab_init(i64) -> i64 = slab::nsl_gpu_slab_init;
            [abi_memory] nsl_slab_offset(i64, i64) -> i64 = slab::nsl_slab_offset;
            [abi_memory] nsl_gpu_slab_destroy() -> () = slab::nsl_gpu_slab_destroy;
            [abi_memory] nsl_cuda_shutdown() -> () = cuda::nsl_cuda_shutdown;
            [abi_memory] nsl_tensor_from_slab(i64, i64, i64, i64) -> i64 = tensor::nsl_tensor_from_slab;
            // P5 item 19: opportunistic per-region CUDA graph capture/replay
            [abi_memory] nsl_cuda_graphs_enable(i64) -> () = cuda::graph_capture::nsl_cuda_graphs_enable;
            // (accum_window)
            [abi_memory] nsl_cuda_graph_region_begin(i64) -> () = cuda::graph_capture::nsl_cuda_graph_region_begin;
            // (region_id)
            [abi_memory] nsl_cuda_graph_region_end(i64) -> () = cuda::graph_capture::nsl_cuda_graph_region_end;
            // (region_id)
            [abi_memory] nsl_cuda_graphs_report() -> () = cuda::graph_capture::nsl_cuda_graphs_report;

            // ── interop (was runtime_abi/interop.rs) ──
            // Tokenizer functions (M15)
            [interop] nsl_byte_tokenizer_new() -> i64 = tokenizer::nsl_byte_tokenizer_new;
            [interop] nsl_bpe_train(i64, i64, i64, i64) -> i64 = tokenizer::nsl_bpe_train;
            [interop] nsl_tokenizer_load(i64) -> i64 = tokenizer::nsl_tokenizer_load;
            [interop] nsl_tokenizer_save(i64, i64) -> () = tokenizer::nsl_tokenizer_save;
            [interop] nsl_tokenizer_encode(i64, i64) -> i64 = tokenizer::nsl_tokenizer_encode;
            [interop] nsl_tokenizer_decode(i64, i64) -> i64 = tokenizer::nsl_tokenizer_decode;
            [interop] nsl_tokenizer_vocab_size(i64) -> i64 = tokenizer::nsl_tokenizer_vocab_size;
            [interop] nsl_tokenizer_encode_batch(i64, i64, i8, i8, i64) -> i64 = tokenizer::nsl_tokenizer_encode_batch;
            // GPU runtime functions (M17)
            [interop] nsl_cuda_init() -> i64 = cuda::nsl_cuda_init;
            [interop] nsl_kernel_launch(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = cuda::nsl_kernel_launch;
            // User `kernel` block launch: args array holds NslTensor handles; the
            // runtime extracts each `.data` device pointer and builds the kernelParams.
            [interop] nsl_kernel_launch_tensors(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = cuda::nsl_kernel_launch_tensors;
            [interop] nsl_tensor_to_device(i64, i64) -> i64 = tensor::nsl_tensor_to_device;
            [interop] nsl_tensor_to_device_like(i64, i64) -> i64 = tensor::nsl_tensor_to_device_like;
            [interop] nsl_grad_migrate_like(i64, i64) -> i64 = tensor::nsl_grad_migrate_like;
            // Safetensors I/O (M18b) — always-on in default builds
            [interop] nsl_safetensors_load(i64, i64, i64) -> i64 = safetensors_io::nsl_safetensors_load;
            [interop] nsl_safetensors_save(i64, i64, i64) -> () = safetensors_io::nsl_safetensors_save;
            [interop] nsl_save_quantized_safetensors(i64, i64) -> () = safetensors_io::nsl_save_quantized_safetensors;
            [interop] nsl_load_quantized_safetensors(i64, i64) -> i64 = safetensors_io::nsl_load_quantized_safetensors;
            // HuggingFace Hub download + weight loading (M18b)
            [interop] nsl_hf_load(i64, i64, i64, i64, i64, i64) -> i64 = huggingface::nsl_hf_load [interop_hub];
            // Trace infrastructure for ONNX export (M18b Task 7)
            [interop] nsl_trace_start() -> () = trace::nsl_trace_start [interop_onnx];
            [interop] nsl_trace_register_input(i64, i64) -> () = trace::nsl_trace_register_input [interop_onnx];
            [interop] nsl_trace_register_output(i64, i64) -> () = trace::nsl_trace_register_output [interop_onnx];
            [interop] nsl_trace_stop() -> i64 = trace::nsl_trace_stop [interop_onnx];
            // ONNX export (M18b Tasks 9-10)
            [interop] nsl_onnx_export(i64, i64, i64) -> () = onnx::nsl_onnx_export [interop_onnx];
            // --- M48: Multimodal primitives ---
            // Explicit-sample-rate variant; the 4-arg form assumes 16 kHz.
            // --- M62: Legacy Interop — DLPack bridge + C API ---
            [interop] nsl_dlpack_export(i64) -> i64 = dlpack::nsl_dlpack_export;
            [interop] nsl_dlpack_import(i64) -> i64 = dlpack::nsl_dlpack_import;
            [interop] nsl_dlpack_free(i64) -> () = dlpack::nsl_dlpack_free;
            [interop] nsl_model_create(i64) -> i64 = c_api::nsl_model_create;
            [interop] nsl_model_destroy(i64) -> i64 = c_api::nsl_model_destroy;
            [interop] nsl_model_forward(i64, i64, i64, i64, i64) -> i64 = c_api::nsl_model_forward;
            [interop] nsl_model_forward_dlpack(i64, i64, i64, i64, i64) -> i64 = c_api::nsl_model_forward_dlpack;
            [interop] nsl_model_backward(i64, i64, i64, i64, i64) -> i64 = grad_context::nsl_model_backward;
            [interop] nsl_model_get_version() -> i64 = c_api::nsl_model_get_version;
            [interop] nsl_get_last_error() -> i64 = c_api::nsl_get_last_error;
            [interop] nsl_clear_error() -> i64 = c_api::nsl_clear_error;

        }
    };
}

for_each_runtime_fn!(__decl_runtime_abi);

/// Look a row up by symbol name.
pub fn lookup(name: &str) -> Option<&'static FnDecl> {
    RUNTIME_ABI.iter().find(|d| d.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn names_are_unique_and_prefixed() {
        let mut seen = BTreeSet::new();
        for d in RUNTIME_ABI {
            assert!(d.name.starts_with("nsl_"), "{}", d.name);
            assert!(seen.insert(d.name), "duplicate row: {}", d.name);
            assert_eq!(d.path.last().copied(), Some(d.name), "path must end in the symbol: {}", d.name);
        }
    }

    #[test]
    fn interop_rows_live_in_interop_modules() {
        const INTEROP: &[&str] = &["huggingface", "weight_map", "trace", "onnx", "onnx_proto"];
        for d in RUNTIME_ABI {
            let in_interop = INTEROP.contains(&d.path[0]);
            assert_eq!(d.interop, in_interop, "{}: [interop_*] flag must match its module", d.name);
        }
    }

    #[test]
    fn table_is_the_recorded_size() {
        // The count is pinned so a row dropped by a bad merge is noticed; move
        // it with a row that is deliberately added or removed.
        // 650: 625 before the array operations (608, the retain-if-sole row, the
        // two closure reference rows, the two optimizer step rows, nine format
        // and dataloader rows and three tuple rows), the seventeen array
        // operation rows, the three aliased-parameter rows, the two rows for
        // lists that hold their tensors, nsl_tape_begin, the two optimizer
        // parameter list rows and the `cast_like` and `half_to_f32` rows.
        // 657: the five rows that keep assigned parameters trained.
        // 659: with the two rows for a train block over unset fields.
        // 660: the train step's idle-tape check.
        // 662: the two rows that own a value of unknown type.
        // 663: the row that keeps a field tensor lent without a reference.
        // Both lines of work add rows:
        // 667: the reduction over several dims, `split` with a limit, `strip`
        // of given characters and `sorted` by key.
        // 671: packed QuantizedTensor GPU/memory/AWQ/MSE + quantized safetensors I/O rows.
        // 675: QAT STE fake_quant forward & backward rows.
        // 679: storage-generic dropout_{key,bwd,apply}_dt + fused multi-tensor Lion step.
        // 681: the two rows for dict values a dict releases.
        // 684: the three for list elements a list releases.
        // Both lines of work add rows again:
        // 687: the scalar float `//` and `%` and the integer zero-divisor report.
        // 689: `round(x, ndigits)` on a float and on an int.
        // 690: the copy of a container's tensor that keeps `none`.
        // 694: the four for lists whose slots hold a reference to a list.
        // 695: the stored tensor an operator is lent instead of a copy.
        // 696: a temporary list of strs freed with them.
        // 697: the copy of a list that a pair loop walks.
        // 702: the five runtime error-slot helpers for fail/catch/try-propagate.
        // 703: nsl_tensor_squeeze.
        // 708: five Phase 3 GPU runtime FFI entries.
        // 713: five OS4-RHT4-PrecondQMC-v14 (sm_120a) storage/wgrad/optimizer FFI entries.
        assert_eq!(RUNTIME_ABI.len(), 713);
    }
}
