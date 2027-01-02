use nsl_ast::Symbol;
use nsl_errors::Span;
use nsl_lexer::Interner;

use crate::scope::{ScopeId, ScopeMap, SymbolInfo};
use crate::types::{Type, Shape, DType, Device};

/// Register all built-in symbols in the root scope.
pub fn register_builtins(scopes: &mut ScopeMap, interner: &mut Interner) {
    let root = ScopeId::ROOT;

    let msg_sym = Symbol(interner.get_or_intern("message"));
    for err_name in &[
        "Error",
        "IoError",
        "ShapeMismatch",
        "ParseError",
        "KeyError",
        "ValueError",
        "RuntimeError",
        "GradError",
        "DeviceError",
    ] {
        let sym = Symbol(interner.get_or_intern(err_name));
        let _ = scopes.declare(
            root,
            sym,
            SymbolInfo {
                ty: Type::Struct {
                    name: sym,
                    fields: vec![(msg_sym, Type::Str)],
                },
                def_span: Span::DUMMY,
                is_const: true,
                is_param: false,
                is_used: true,
                is_builtin: true,
            },
        );
    }

    let mut def = |name: &str, ty: Type| {
        let sym = Symbol(interner.get_or_intern(name));
        let _ = scopes.declare(
            root,
            sym,
            SymbolInfo {
                ty,
                def_span: Span::DUMMY,
                is_const: true,
                is_param: false,
                is_used: true,
                is_builtin: true,
            },
        );
    };

    // Built-in functions
    def(
        "print",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "range",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::List(Box::new(Type::Int))),
        },
    );
    def(
        "len",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "abs",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Unknown),
        },
    );
    def(
        "min",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Unknown),
        },
    );
    def(
        "max",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Unknown),
        },
    );

    // Benchmarking intrinsics
    def(
        "clock",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Float),
        },
    );
    def(
        "alloc_reset",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "alloc_count",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "alloc_bytes",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Int),
        },
    );

    // A1 GPU memory-accounting intrinsics — in-process numeric VRAM getters
    // (peak / cumulative alloc count / per-surface peak) for regression gates
    // and WGGO's memory oracle. Return 0 in non-CUDA builds.
    def(
        "gpu_peak_bytes",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Int),
        },
    );
    // M46 anti-vacuity probe: how many device flash BACKWARD calls were routed
    // to the deterministic CPU reference instead of the atomicAdd phase-2
    // kernel. A determinism gate that only diffs loss streams passes just as
    // well when the routing never fired, so the gate asserts this is non-zero.
    def(
        "flash_bwd_det_routed_count",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "gpu_alloc_count",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Int),
        },
    );
    // Surface tag argument: 0=other 1=weights 2=optim_m 3=optim_v 4=m_partial
    // 5=grads 6=activations 7=attn_workspace.
    def(
        "gpu_surface_peak_bytes",
        Type::Function {
            params: vec![Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    // CSLA tape-carry gate intrinsic: fused-SDPA launch counter (variant
    // 0 = base fused forward kernel, 1 = Tier-B tile-skip). Returns 0 when
    // the fused path never launched (declined / CPU builds), -1 on an
    // unknown variant.
    def(
        "sdpa_fused_launch_count",
        Type::Function {
            params: vec![Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    // Fused-CE tape-carry twin: successful fused linear-CE launches
    // (kind 0 = forward, 1 = forward_large, 2 = backward); -1 on an
    // unknown kind, 0 when the fused path never engaged.
    def(
        "fused_lce_launch_count",
        Type::Function {
            params: vec![Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    // Milestone B: weight-stream stat surface (kind 0 = H2D traffic bytes,
    // 1 = D2H traffic bytes, 2 = pinned count, 3 = pinned bytes,
    // 4 = streamed storage bytes, 5 = plan reserve, 6 = plan must_free,
    // 7 = plan free-at-decision, 8 = LIVE total device VRAM,
    // 9 = registered). Kinds 5-7 return -1 until the residency decision ran.
    def(
        "weight_stream_stat",
        Type::Function {
            params: vec![Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "gpu_surface_at_peak_bytes",
        Type::Function {
            params: vec![Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "gpu_reset_mem_stats",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Void),
        },
    );

    // Tensor creation functions. f32 is the default float dtype (C5 step 3):
    // it is what the runtime makes, every GPU kernel computes and checkpoints
    // hold. A declaration's annotation can choose f64 (`check_var_decl`).
    let creation_ret = Type::Tensor {
        shape: Shape::unknown(),
        dtype: DType::F32,
        device: Device::Cpu,
    };
    for name in &["zeros", "ones", "rand", "randn", "empty"] {
        def(
            name,
            Type::Function {
                params: vec![Type::List(Box::new(Type::Int))],
                ret: Box::new(creation_ret.clone()),
            },
        );
    }
    // full(shape, value) -> Tensor
    def(
        "full",
        Type::Function {
            params: vec![Type::List(Box::new(Type::Int)), Type::Float],
            ret: Box::new(creation_ret.clone()),
        },
    );
    // arange(start, stop, step) -> Tensor (variadic via Unknown)
    def(
        "arange",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(creation_ret.clone()),
        },
    );

    // Every other builtin takes and returns tensors of any dtype. The runtime
    // keeps its operand's dtype, so a fixed f32 here typed `relu(x)` f32 for
    // an f64 `x` -- harmless while the checker ignored dtype mismatches, a
    // false refusal of a correct f64 program once it does (C5 step 4) -- and
    // an f32 parameter would refuse an f64 argument. Unknown matches any
    // dtype; the runtime refuses a mismatch the checker cannot see. The
    // device is open for the same reason: the result is on the operand's
    // device, and a cpu here made a GPU argument a false device mismatch once
    // an unknown shape stopped skipping the device check (C5 step 5).
    let tensor_ret = Type::Tensor {
        shape: Shape::unknown(),
        dtype: DType::Unknown,
        device: Device::Unknown,
    };

    // Activation functions, tensor trig, and rotate_half (take tensor, return tensor)
    for name in &["relu", "gelu", "silu", "sigmoid", "tanh", "tensor_sin", "tensor_cos", "rotate_half"] {
        def(
            name,
            Type::Function {
                params: vec![tensor_ret.clone()],
                ret: Box::new(tensor_ret.clone()),
            },
        );
    }
    // matmul(a, b) -> tensor (free-function form of a @ b)
    def(
        "matmul",
        Type::Function {
            params: vec![tensor_ret.clone(), tensor_ret.clone()],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // softmax(tensor, dim) -> tensor
    def(
        "softmax",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // log_softmax(tensor, dim) -> tensor
    def(
        "log_softmax",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // Training mode
    def(
        "is_training",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Bool),
        },
    );
    def(
        "set_training_mode",
        Type::Function {
            params: vec![Type::Bool],
            ret: Box::new(Type::Void),
        },
    );

    // Utility functions
    def(
        "assert",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "assert_eq",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "assert_close",
        Type::Function {
            params: vec![
                Type::Tensor { shape: Shape::unknown(), dtype: DType::Unknown, device: Device::Unknown },
                Type::Tensor { shape: Shape::unknown(), dtype: DType::Unknown, device: Device::Unknown },
                Type::Float,
                Type::Float,
            ],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "exit",
        Type::Function {
            params: vec![Type::Int],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "read_line",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Str),
        },
    );
    def(
        "read_file",
        Type::Function {
            params: vec![Type::Str],
            ret: Box::new(Type::Str),
        },
    );
    def(
        "write_file",
        Type::Function {
            params: vec![Type::Str, Type::Str],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "append_file",
        Type::Function {
            params: vec![Type::Str, Type::Str],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "file_exists",
        Type::Function {
            params: vec![Type::Str],
            ret: Box::new(Type::Bool),
        },
    );
    def(
        "args",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::List(Box::new(Type::Str))),
        },
    );

    // Optimizer constructors (used in train block DSL: optimizer: SGD(lr=0.01))
    for name in &["SGD", "Adam", "AdamW", "Lion", "Muon", "SOAP"] {
        def(
            name,
            Type::Function {
                params: vec![Type::Unknown],
                ret: Box::new(Type::Unknown),
            },
        );
    }

    // Tensor mutation: copy_data(dest, src) — in-place copy
    def(
        "copy_data",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(Type::Void),
        },
    );

    // rope(x, cos, sin) -> tensor: the fused rotary embedding
    // x * cos + rotate_half(x) * sin for x [b, h, s, d] and the [s, d] position
    // tables (constants: no gradient flows into them).
    def(
        "rope",
        Type::Function {
            params: vec![tensor_ret.clone(), tensor_ret.clone(), tensor_ret.clone()],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // embedding_lookup(weight, indices) -> tensor
    def(
        "embedding_lookup",
        Type::Function {
            params: vec![tensor_ret.clone(), tensor_ret.clone()],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // muon_orthogonalize_fast(g, ns_steps) -> tensor — P1 Muon items 8+10:
    // the planned runtime Newton-Schulz primitive (see nsl-runtime muon.rs).
    def(
        "muon_orthogonalize_fast",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Float],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // layernorm(input, weight, bias, eps) -> tensor
    def(
        "layernorm",
        Type::Function {
            params: vec![tensor_ret.clone(), tensor_ret.clone(), tensor_ret.clone(), Type::Float],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // rmsnorm(input, weight, eps) -> tensor
    def(
        "rmsnorm",
        Type::Function {
            params: vec![tensor_ret.clone(), tensor_ret.clone(), Type::Float],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // dropout(tensor, p, training) -> tensor
    def(
        "dropout",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Float, Type::Bool],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // conv2d(input, weight, bias, stride_h, stride_w, pad_h, pad_w) -> tensor
    def(
        "conv2d",
        Type::Function {
            params: vec![tensor_ret.clone(), tensor_ret.clone(), tensor_ret.clone(), Type::Int, Type::Int, Type::Int, Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // maxpool2d(input, kernel_h, kernel_w, stride, padding) -> tensor
    def(
        "maxpool2d",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Int, Type::Int, Type::Int, Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // bias_add(tensor, bias) -> tensor — a 1-D bias along the last dim of [..., C]
    def(
        "bias_add",
        Type::Function {
            params: vec![tensor_ret.clone(), tensor_ret.clone()],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // Tensor reduction / element-wise builtins (take tensor(s), return tensor)
    for name in &["mean", "sum", "neg", "clamp", "reduce_max", "gather"] {
        def(
            name,
            Type::Function {
                params: vec![Type::Unknown],
                ret: Box::new(Type::Unknown),
            },
        );
    }

    // Element-wise tensor `sign` (Tensor -> Tensor). Its runtime FFI
    // (`nsl_tensor_sign`), Cranelift signature, and codegen call-dispatch all
    // already existed; only this semantic registration was missing, which made
    // the stdlib Lion optimizer (`sign(β₁m+(1-β₁)g)`) fail type-checking.
    //
    // It is deliberately typed concretely as Tensor->Tensor (not `Unknown` like
    // `abs`): a `sign(...)` result typed `Unknown` would make a downstream
    // `scalar * result` (e.g. Lion's `lr * update`) mis-dispatch to a scalar
    // multiply, producing an f64 where a tensor pointer is required. Unlike
    // `abs`, `sign` has no scalar-argument codegen path — the scalar version is
    // `nsl.math.sign`, which shadows this builtin via codegen's
    // user-defined-function check when imported (same pattern as `clamp`).
    def(
        "sign",
        Type::Function {
            params: vec![tensor_ret.clone()],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // tensor_slice(tensor, dim, start, end) -> tensor
    def(
        "tensor_slice",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Int, Type::Int, Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    def(
        "slice",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Int, Type::Int, Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // tensor_cat(list_of_tensors, dim) -> tensor
    def(
        "tensor_cat",
        Type::Function {
            params: vec![Type::List(Box::new(tensor_ret.clone())), Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    def(
        "cat",
        Type::Function {
            params: vec![Type::List(Box::new(tensor_ret.clone())), Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    def(
        "reshape",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::List(Box::new(Type::Int))],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    def(
        "transpose",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Int, Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    def(
        "squeeze",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // contiguous(tensor) -> tensor — materialize non-contiguous views
    def(
        "contiguous",
        Type::Function {
            params: vec![tensor_ret.clone()],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // M18a shape manipulation free functions
    // unsqueeze(tensor, dim) -> tensor
    def(
        "unsqueeze",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // stack(list_of_tensors, dim) -> tensor
    def(
        "stack",
        Type::Function {
            params: vec![Type::List(Box::new(tensor_ret.clone())), Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // causal_mask(seq_len) -> tensor
    def(
        "causal_mask",
        Type::Function {
            params: vec![Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // M27: scaled_dot_product_attention(Q, K, V, scale, causal=true) -> tensor
    // 5th param (causal bool) is optional — semantic checker allows fewer args than declared
    def(
        "scaled_dot_product_attention",
        Type::Function {
            params: vec![
                tensor_ret.clone(),  // Q
                tensor_ret.clone(),  // K
                tensor_ret.clone(),  // V
                Type::Float,         // scale
                Type::Unknown,       // causal (optional, makes it variadic)
            ],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // PCA Stage B: masked attention for packed sequences.
    // scaled_dot_product_attention_masked(Q, K, V, scale, mask) -> tensor
    // `mask` is an ADDITIVE attention mask (0 = attend, -inf/-1e9 = blocked),
    // broadcast-added to the scaled scores BEFORE softmax. It REPLACES the
    // causal mask: a packed block-diagonal mask already encodes within-doc
    // causality, and stacking both would be redundant.
    def(
        "scaled_dot_product_attention_masked",
        Type::Function {
            params: vec![
                tensor_ret.clone(),  // Q
                tensor_ret.clone(),  // K
                tensor_ret.clone(),  // V
                Type::Float,         // scale
                tensor_ret.clone(),  // additive mask
            ],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // PCA Stage C: PACKED attention — fused segment-masked flash kernel on
    // GPU (per-doc tile skipping), decomposed additive-mask fallback
    // elsewhere. scaled_dot_product_attention_packed(Q, K, V, scale,
    // segment_ids) -> tensor.
    // The masking contract is causal-within-`segment_ids` on BOTH paths:
    // the fused kernel derives it in-kernel, and the decomposed fallback
    // derives the dense additive mask from the same segment_ids at runtime
    // (`nsl_packed_mask_from_segment_ids`) — no dense mask argument.
    // `scale` must be the default 1/sqrt(head_dim) (the fused backward
    // re-derives it from Q's shape, like the plain fused op). For
    // arbitrary masks use scaled_dot_product_attention_masked.
    def(
        "scaled_dot_product_attention_packed",
        Type::Function {
            params: vec![
                tensor_ret.clone(),  // Q
                tensor_ret.clone(),  // K
                tensor_ret.clone(),  // V
                Type::Float,         // scale
                tensor_ret.clone(),  // segment_ids [b, s]
            ],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // Tokenizer functions (M15)
    def(
        "byte_tokenizer_new",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "bpe_train",
        Type::Function {
            params: vec![Type::Str, Type::Int, Type::Int, Type::List(Box::new(Type::Str))],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "tokenizer_load",
        Type::Function {
            params: vec![Type::Str],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "tokenizer_save",
        Type::Function {
            params: vec![Type::Int, Type::Str],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "tokenizer_encode",
        Type::Function {
            params: vec![Type::Int, Type::Str],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    def(
        "tokenizer_decode",
        Type::Function {
            params: vec![Type::Int, tensor_ret.clone()],
            ret: Box::new(Type::Str),
        },
    );
    def(
        "tokenizer_vocab_size",
        Type::Function {
            params: vec![Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "tokenizer_encode_batch",
        Type::Function {
            params: vec![Type::Int, Type::List(Box::new(Type::Str)), Type::Int, Type::Int, Type::Int],
            ret: Box::new(Type::List(Box::new(tensor_ret.clone()))),
        },
    );

    // Quantization functions (M16)
    // nsl_qtensor_quantize(tensor, dtype, granularity, axis, group_size) -> QuantizedTensor
    def(
        "nsl_qtensor_quantize",
        Type::Function {
            params: vec![Type::Unknown, Type::Int, Type::Int, Type::Int, Type::Int],
            ret: Box::new(Type::QuantizedTensor),
        },
    );
    // nsl_qtensor_dequantize(qtensor) -> Tensor
    def(
        "nsl_qtensor_dequantize",
        Type::Function {
            params: vec![Type::QuantizedTensor],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // nsl_qtensor_matmul_mixed(tensor, qtensor) -> Tensor
    def(
        "nsl_qtensor_matmul_mixed",
        Type::Function {
            params: vec![Type::Unknown, Type::QuantizedTensor],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // nsl_qtensor_dtype(qtensor) -> Int
    def(
        "nsl_qtensor_dtype",
        Type::Function {
            params: vec![Type::QuantizedTensor],
            ret: Box::new(Type::Int),
        },
    );
    // nsl_qtensor_shape(qtensor) -> Tensor (1D shape as f64 values)
    def(
        "nsl_qtensor_shape",
        Type::Function {
            params: vec![Type::QuantizedTensor],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // nsl_qtensor_to_device(qtensor, device) -> QuantizedTensor
    def(
        "nsl_qtensor_to_device",
        Type::Function {
            params: vec![Type::QuantizedTensor, Type::Int],
            ret: Box::new(Type::QuantizedTensor),
        },
    );
    // nsl_qtensor_memory_bytes(qtensor) -> Int
    def(
        "nsl_qtensor_memory_bytes",
        Type::Function {
            params: vec![Type::QuantizedTensor],
            ret: Box::new(Type::Int),
        },
    );
    // nsl_qtensor_calibrate_awq(weight, calib_data, dtype, granularity, axis, group_size, samples) -> QuantizedTensor
    def(
        "nsl_qtensor_calibrate_awq",
        Type::Function {
            params: vec![
                Type::Unknown,
                Type::Unknown,
                Type::Int,
                Type::Int,
                Type::Int,
                Type::Int,
                Type::Int,
            ],
            ret: Box::new(Type::QuantizedTensor),
        },
    );
    // nsl_qtensor_quantize_mse(tensor, dtype, granularity, axis, group_size) -> QuantizedTensor
    def(
        "nsl_qtensor_quantize_mse",
        Type::Function {
            params: vec![Type::Unknown, Type::Int, Type::Int, Type::Int, Type::Int],
            ret: Box::new(Type::QuantizedTensor),
        },
    );
    // nsl_save_quantized_safetensors(dict, path) -> void
    def(
        "nsl_save_quantized_safetensors",
        Type::Function {
            params: vec![Type::Unknown, Type::Str],
            ret: Box::new(Type::Void),
        },
    );
    // nsl_load_quantized_safetensors(path, device) -> dict<str, QuantizedTensor>
    def(
        "nsl_load_quantized_safetensors",
        Type::Function {
            params: vec![Type::Str, Type::Int],
            ret: Box::new(Type::Dict(Box::new(Type::Str), Box::new(Type::QuantizedTensor))),
        },
    );
    // QAT / STE fake quantization (Slice Q3-B)
    // nsl_tensor_fake_quant(x, mode, group_size, clip_grad) -> Tensor
    def(
        "nsl_tensor_fake_quant",
        Type::Function {
            params: vec![Type::Unknown, Type::Int, Type::Int, Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // nsl_tensor_fake_quant_backward(dy, x, mode, group_size, clip_grad) -> Tensor
    def(
        "nsl_tensor_fake_quant_backward",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown, Type::Int, Type::Int, Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // fake_quant(x, dtype_str, group_size) -> Tensor (Source-AD STE intrinsic)
    def(
        "fake_quant",
        Type::Function {
            params: vec![Type::Unknown, Type::Str, Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // Math functions (always return Float — coerce int args at codegen level)
    for name in &["sqrt", "log", "exp", "sin", "cos", "floor"] {
        def(
            name,
            Type::Function {
                params: vec![Type::Unknown],
                ret: Box::new(Type::Float),
            },
        );
    }

    // NumPy / PyTorch array builtins. Variadic here; the checker binds their
    // arguments and computes their types (`checker/array_ops.rs`). `floor`,
    // `ceil` and `round` also take a number.
    for name in &["ceil", "round"] {
        def(
            name,
            Type::Function {
                params: vec![Type::Unknown],
                ret: Box::new(Type::Float),
            },
        );
    }
    for name in &[
        "tensor", "zeros_like", "ones_like", "full_like", "one_hot", "randint", "randperm", "eye",
        "linspace", "argmin", "cast_like", "half_to_f32",
    ] {
        def(
            name,
            Type::Function {
                params: vec![Type::Unknown],
                ret: Box::new(tensor_ret.clone()),
            },
        );
    }

    // Type conversion functions
    def(
        "int",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "float",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Float),
        },
    );
    def(
        "bool",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Bool),
        },
    );
    def(
        "str",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Str),
        },
    );
    def("void", Type::Void);

    // GPU kernel intrinsics (M17)
    for name in &["thread_id", "thread_id_y", "block_id", "block_id_y", "block_dim"] {
        def(
            name,
            Type::Function {
                params: vec![],
                ret: Box::new(Type::Int),
            },
        );
    }
    def(
        "sync_threads",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Void),
        },
    );
    // Device identifier constants (M17)
    def("cuda", Type::Int);
    def("cpu", Type::Int);

    // Dtype identifier constants (M23 BYOD) — used in .to(f32), .to(f64) etc.
    // `.to(fp16)` / `.to(bf16)` convert too (nsl_tensor_to_dtype).
    def("f32", Type::Int);
    def("f64", Type::Int);
    def("fp16", Type::Int);
    def("f16", Type::Int);
    def("bf16", Type::Int);

    // Higher-order functions
    def(
        "map",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(Type::List(Box::new(Type::Unknown))),
        },
    );
    def(
        "filter",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(Type::List(Box::new(Type::Unknown))),
        },
    );
    def(
        "enumerate",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::List(Box::new(Type::Unknown))),
        },
    );
    def(
        "zip",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(Type::List(Box::new(Type::Unknown))),
        },
    );
    def(
        "sorted",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::List(Box::new(Type::Unknown))),
        },
    );
    def(
        "reversed",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::List(Box::new(Type::Unknown))),
        },
    );

    // Interop intrinsics (M18b)
    // load_safetensors(path, device=0) -> Dict[str, Tensor]
    def(
        "load_safetensors",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Dict(Box::new(Type::Str), Box::new(tensor_ret.clone()))),
        },
    );
    // save_safetensors(dict, path) -> void
    def(
        "save_safetensors",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(Type::Void),
        },
    );
    // from_hf(repo_id, model, device=0) -> model
    def(
        "from_hf",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Unknown),
        },
    );
    // to_onnx(model, input, path) -> void
    def(
        "to_onnx",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Void),
        },
    );

    // Data pipeline intrinsics (M19)
    def(
        "load_jsonl",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(Type::List(Box::new(Type::Str))),
        },
    );
    def(
        "load_csv",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(Type::List(Box::new(Type::Str))),
        },
    );
    def(
        "load_csv_tensor",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    def(
        "load_mmap",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // DataLoader returns an opaque handle; iterating it yields Dict<Str, Tensor> batches.
    // We type the constructor return as List<Dict<Str, Tensor>> so that for-loop iteration
    // naturally produces Dict<Str, Tensor> as the element type.
    let batch_dict = Type::Dict(Box::new(Type::Str), Box::new(tensor_ret.clone()));
    for name in ["DataLoader", "TensorLoader"] {
        def(
            name,
            Type::Function {
                params: vec![Type::Unknown, Type::Unknown],
                ret: Box::new(Type::List(Box::new(batch_dict.clone()))),
            },
        );
    }

    // Sampling intrinsics (M19)
    def(
        "topk",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(Type::Dict(Box::new(Type::Str), Box::new(tensor_ret.clone()))),
        },
    );
    def(
        "multinomial",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    def(
        "argmax",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    def(
        "manual_seed",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Void),
        },
    );
    // CFIE Cycle 11: generate(target_model, prompt, params=...) drives
    // the compiled decode loop inside a CFIE serve endpoint.  Variadic
    // (the trailing `params` / kwargs are accepted for source
    // compatibility); returns the generated token COUNT (Int) in v1.
    def(
        "generate",
        Type::Function {
            params: vec![Type::Unknown],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "cumsum",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    def(
        "lt_scalar",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // Paged KV-cache functions (M25)
    def(
        "kv_cache_init",
        Type::Function {
            params: vec![Type::Int, Type::Int, Type::Int, Type::Int, Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "kv_cache_init_gpu",
        Type::Function {
            params: vec![Type::Int, Type::Int, Type::Int, Type::Int, Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "kv_cache_alloc_seq",
        Type::Function {
            params: vec![Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "kv_cache_append",
        Type::Function {
            params: vec![Type::Int, Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "kv_cache_k_ptr",
        Type::Function {
            params: vec![Type::Int, Type::Int, Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "kv_cache_v_ptr",
        Type::Function {
            params: vec![Type::Int, Type::Int, Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "kv_cache_free_seq",
        Type::Function {
            params: vec![Type::Int, Type::Int],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "kv_cache_seq_len",
        Type::Function {
            params: vec![Type::Int, Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "kv_cache_seq_blocks",
        Type::Function {
            params: vec![Type::Int, Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "kv_cache_seq_num_blocks",
        Type::Function {
            params: vec![Type::Int, Type::Int],
            ret: Box::new(Type::Int),
        },
    );
    def(
        "kv_cache_utilization",
        Type::Function {
            params: vec![Type::Int],
            ret: Box::new(Type::Float),
        },
    );
    def(
        "kv_cache_destroy",
        Type::Function {
            params: vec![Type::Int],
            ret: Box::new(Type::Void),
        },
    );

    // Memory profiler functions (M25)
    def(
        "profiler_start",
        Type::Function {
            params: vec![Type::Int],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "profiler_stop",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "profiler_peak",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Int),
        },
    );
    // Kernel profiler builtins (M26)
    def(
        "kernel_profiler_start",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "kernel_profiler_stop",
        Type::Function {
            params: vec![],
            ret: Box::new(Type::Void),
        },
    );

    // M32: MoE dispatch intrinsic
    def(
        "moe_dispatch",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown, Type::Unknown],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // CPDT Part III v2.3: paper-faithful MoE FFN intrinsic
    // (`moe_dispatch_ffn(tokens, logits, experts_up, experts_down)`).
    // Opt-in 4-arg variant that lowers to `nsl_moe_dispatch_full_v3`
    // (up → SiLU → down). Coexists with the 3-arg `moe_dispatch`
    // (v1/v2 path); users opt into v3 by switching intrinsics.
    def(
        "moe_dispatch_ffn",
        Type::Function {
            params: vec![Type::Unknown, Type::Unknown, Type::Unknown, Type::Unknown],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // CPDT Part III v2.5+v2.8: Mixtral's gated MoE FFN intrinsic
    // (`moe_dispatch_swiglu(tokens, logits, experts_gate, experts_up,
    // experts_down)`). 5-arg opt-in that lowers to
    // `nsl_moe_dispatch_full_v4`. Gate activation selected by
    // `@moe(activation="silu"|"gelu"|"relu")` — default silu→SwiGLU,
    // gelu→GeGLU (v2.8), relu→ReGLU (v2.8). `@moe(activation="identity")`
    // is refused at codegen (use `moe_dispatch_ffn` v3 for a 2-weight
    // FFN). Coexists with v2 / v3 source intrinsics.
    def(
        "moe_dispatch_swiglu",
        Type::Function {
            params: vec![
                Type::Unknown,
                Type::Unknown,
                Type::Unknown,
                Type::Unknown,
                Type::Unknown,
            ],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // M33: Speculative decode step intrinsic
    def(
        "speculative_decode",
        Type::Function {
            params: vec![
                tensor_ret.clone(),  // draft_tokens
                tensor_ret.clone(),  // draft_logits
                tensor_ret.clone(),  // verifier_logits
                Type::Int,           // vocab_size
            ],
            ret: Box::new(tensor_ret.clone()),
        },
    );

    // Checkpoint I/O (M14): model_save(model, path), model_load(model, path)
    def(
        "model_save",
        Type::Function {
            params: vec![Type::Unknown, Type::Str],
            ret: Box::new(Type::Void),
        },
    );
    def(
        "model_load",
        Type::Function {
            params: vec![Type::Unknown, Type::Str],
            ret: Box::new(Type::Void),
        },
    );

    // Source-AD backward lowering helpers (Task 2 of source-AD training backend)
    // nsl_tensor_compare(a, b, cmp_kind) -> tensor  — elementwise 0/1 comparison
    def(
        "nsl_tensor_compare",
        Type::Function {
            params: vec![tensor_ret.clone(), tensor_ret.clone(), Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // nsl_tensor_where(cond, true_val, false_val) -> tensor  — ternary select
    def(
        "nsl_tensor_where",
        Type::Function {
            params: vec![tensor_ret.clone(), tensor_ret.clone(), tensor_ret.clone()],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // nsl_tensor_scalar(val) -> tensor  — create 0-dim scalar tensor
    def(
        "nsl_tensor_scalar",
        Type::Function {
            params: vec![Type::Float],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // nsl_tensor_pad_zero(tensor, dim, pad_before, pad_after) -> tensor
    def(
        "nsl_tensor_pad_zero",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Int, Type::Int, Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // nsl_tensor_scatter_add(src, indices, dim) -> tensor  — embedding backward
    def(
        "nsl_tensor_scatter_add",
        Type::Function {
            params: vec![tensor_ret.clone(), tensor_ret.clone(), Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // nsl_tensor_logsoftmax(tensor, dim) -> tensor
    def(
        "nsl_tensor_logsoftmax",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // nsl_tensor_repeat(tensor, kernel) -> tensor  — spatial repeat for avgpool backward
    def(
        "nsl_tensor_repeat",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
    // nsl_tensor_rope_inverse(tensor, dim) -> tensor  — inverse RoPE rotation
    def(
        "nsl_tensor_rope_inverse",
        Type::Function {
            params: vec![tensor_ret.clone(), Type::Int],
            ret: Box::new(tensor_ret.clone()),
        },
    );
}

/// Structured signature + effect + doc record for built-in NSL functions.
/// Shared by `nsl map --sig`, `nsl show --docs`, `nsl doc skill`, and `nsl doc llms`.
#[derive(Debug, Clone, Copy)]
pub struct BuiltinDoc {
    pub name: &'static str,
    pub category: &'static str,
    pub signature: &'static str,
    pub effects: &'static str,
    pub summary: &'static str,
}

const BUILTIN_DOCS: &[BuiltinDoc] = &[
    BuiltinDoc { name: "zeros", category: "tensor", signature: "fn zeros(shape: list<int>) -> Tensor<_, f32>", effects: "Pure", summary: "Create a zero-initialized tensor on CPU." },
    BuiltinDoc { name: "ones", category: "tensor", signature: "fn ones(shape: list<int>) -> Tensor<_, f32>", effects: "Pure", summary: "Create a one-initialized tensor on CPU." },
    BuiltinDoc { name: "full", category: "tensor", signature: "fn full(shape: list<int>, value: float) -> Tensor<_, f32>", effects: "Pure", summary: "Create a tensor filled with `value`." },
    BuiltinDoc { name: "empty", category: "tensor", signature: "fn empty(shape: list<int>) -> Tensor<_, f32>", effects: "Pure", summary: "Allocate an uninitialized tensor." },
    BuiltinDoc { name: "rand", category: "tensor", signature: "fn rand(shape: list<int>) -> Tensor<_, f32>", effects: "Random", summary: "Create a uniform [0, 1) random tensor." },
    BuiltinDoc { name: "randn", category: "tensor", signature: "fn randn(shape: list<int>) -> Tensor<_, f32>", effects: "Random", summary: "Create a standard normal random tensor." },
    BuiltinDoc { name: "arange", category: "tensor", signature: "fn arange(start: int, stop: int, step: int) -> Tensor<_, f32>", effects: "Pure", summary: "Create a 1D arithmetic sequence tensor." },
    BuiltinDoc { name: "matmul", category: "linalg", signature: "fn matmul(a: Tensor, b: Tensor) -> Tensor", effects: "Pure", summary: "Matrix multiplication (supports batched 3D/4D broadcasting)." },
    BuiltinDoc { name: "sum", category: "reduce", signature: "fn sum(x: Tensor, dim: int, keepdim: bool) -> Tensor", effects: "Pure", summary: "Sum tensor elements globally or along `dim`." },
    BuiltinDoc { name: "mean", category: "reduce", signature: "fn mean(x: Tensor, dim: int, keepdim: bool) -> Tensor", effects: "Pure", summary: "Arithmetic mean globally or along `dim`." },
    BuiltinDoc { name: "max", category: "reduce", signature: "fn max(x: Tensor, dim: int) -> Tensor", effects: "Pure", summary: "Maximum value across tensor or dimension." },
    BuiltinDoc { name: "min", category: "reduce", signature: "fn min(x: Tensor, dim: int) -> Tensor", effects: "Pure", summary: "Minimum value across tensor or dimension." },
    BuiltinDoc { name: "argmax", category: "reduce", signature: "fn argmax(x: Tensor, dim: int) -> Tensor<_, i64>", effects: "Pure", summary: "Indices of maximum values along `dim`." },
    BuiltinDoc { name: "reshape", category: "shape", signature: "fn reshape(x: Tensor, shape: list<int>) -> Tensor", effects: "Pure", summary: "Reshape tensor to `shape` (one `-1` dimension allowed); also `x.reshape(shape)`." },
    BuiltinDoc { name: "transpose", category: "shape", signature: "fn transpose(x: Tensor, d0: int, d1: int) -> Tensor", effects: "Pure", summary: "Swap dimensions `d0` and `d1`; also `x.transpose(d0, d1)`." },
    BuiltinDoc { name: "cat", category: "shape", signature: "fn cat(tensors: list<Tensor>, dim: int) -> Tensor", effects: "Pure", summary: "Concatenate tensors along `dim` (alias `tensor_cat`)." },
    BuiltinDoc { name: "stack", category: "shape", signature: "fn stack(tensors: list<Tensor>, dim: int) -> Tensor", effects: "Pure", summary: "Stack tensors along a new dimension `dim`." },
    BuiltinDoc { name: "slice", category: "shape", signature: "fn slice(x: Tensor, dim: int, start: int, end: int) -> Tensor", effects: "Pure", summary: "Slice `x` along `dim` from `start` to `end` (alias `tensor_slice`; also `x.slice(dim, start, end)`)." },
    BuiltinDoc { name: "unsqueeze", category: "shape", signature: "fn unsqueeze(x: Tensor, dim: int) -> Tensor", effects: "Pure", summary: "Insert size-1 axis at `dim`; also `x.unsqueeze(dim)`." },
    BuiltinDoc { name: "squeeze", category: "shape", signature: "fn squeeze(x: Tensor, dim: int) -> Tensor", effects: "Pure", summary: "Remove size-1 axis at `dim` (or all size-1 axes via `squeeze(x)` / `x.squeeze(...)`)." },
    BuiltinDoc { name: "contiguous", category: "shape", signature: "fn contiguous(x: Tensor) -> Tensor", effects: "Pure", summary: "Return contiguous tensor copy if strided; also `x.contiguous()`." },
    BuiltinDoc { name: "relu", category: "nn", signature: "fn relu(x: Tensor) -> Tensor", effects: "Pure", summary: "Rectified linear unit activation." },
    BuiltinDoc { name: "gelu", category: "nn", signature: "fn gelu(x: Tensor) -> Tensor", effects: "Pure", summary: "Gaussian error linear unit activation." },
    BuiltinDoc { name: "silu", category: "nn", signature: "fn silu(x: Tensor) -> Tensor", effects: "Pure", summary: "Sigmoid linear unit (Swish) activation." },
    BuiltinDoc { name: "sigmoid", category: "nn", signature: "fn sigmoid(x: Tensor) -> Tensor", effects: "Pure", summary: "Logistic sigmoid activation." },
    BuiltinDoc { name: "tanh", category: "nn", signature: "fn tanh(x: Tensor) -> Tensor", effects: "Pure", summary: "Hyperbolic tangent activation." },
    BuiltinDoc { name: "softmax", category: "nn", signature: "fn softmax(x: Tensor, dim: int) -> Tensor", effects: "Pure", summary: "Normalized exponential softmax along `dim`." },
    BuiltinDoc { name: "log_softmax", category: "nn", signature: "fn log_softmax(x: Tensor, dim: int) -> Tensor", effects: "Pure", summary: "Logarithm of softmax along `dim`." },
    BuiltinDoc { name: "layernorm", category: "nn", signature: "fn layernorm(x: Tensor, weight: Tensor, bias: Tensor, eps: float) -> Tensor", effects: "Pure", summary: "Layer normalization." },
    BuiltinDoc { name: "rmsnorm", category: "nn", signature: "fn rmsnorm(x: Tensor, weight: Tensor, eps: float) -> Tensor", effects: "Pure", summary: "Root mean square layer normalization." },
    BuiltinDoc { name: "embedding_lookup", category: "nn", signature: "fn embedding_lookup(table: Tensor, indices: Tensor) -> Tensor", effects: "Pure", summary: "Lookup embeddings by integer token IDs." },
    BuiltinDoc { name: "exp", category: "math", signature: "fn exp(x: Tensor) -> Tensor", effects: "Pure", summary: "Element-wise natural exponential." },
    BuiltinDoc { name: "log", category: "math", signature: "fn log(x: Tensor) -> Tensor", effects: "Pure", summary: "Element-wise natural logarithm." },
    BuiltinDoc { name: "sqrt", category: "math", signature: "fn sqrt(x: Tensor) -> Tensor", effects: "Pure", summary: "Element-wise square root." },
    BuiltinDoc { name: "sin", category: "math", signature: "fn sin(x: Tensor) -> Tensor", effects: "Pure", summary: "Element-wise sine." },
    BuiltinDoc { name: "cos", category: "math", signature: "fn cos(x: Tensor) -> Tensor", effects: "Pure", summary: "Element-wise cosine." },
    BuiltinDoc { name: "abs", category: "math", signature: "fn abs(x: Tensor) -> Tensor", effects: "Pure", summary: "Element-wise absolute value." },
    BuiltinDoc { name: "sign", category: "math", signature: "fn sign(x: Tensor) -> Tensor", effects: "Pure", summary: "Element-wise sign (-1, 0, +1)." },
    BuiltinDoc { name: "clamp", category: "math", signature: "fn clamp(x: Tensor, min: float, max: float) -> Tensor", effects: "Pure", summary: "Clamp tensor values into [min, max]." },
    BuiltinDoc { name: "print", category: "io", signature: "fn print(value: _) -> void needs { Io }", effects: "Io", summary: "Write formatted value to stdout." },
    BuiltinDoc { name: "read_file", category: "fs", signature: "fn read_file(path: str) -> str needs { Fs } fails { IoError }", effects: "Fs", summary: "Read UTF-8 text file from disk." },
    BuiltinDoc { name: "write_file", category: "fs", signature: "fn write_file(path: str, content: str) -> void needs { Fs } fails { IoError }", effects: "Fs", summary: "Write UTF-8 text file to disk." },
    BuiltinDoc { name: "model_save", category: "fs", signature: "fn model_save(model: Model, path: str) -> void needs { Fs } fails { IoError }", effects: "Fs", summary: "Save model checkpoint/safetensors to `path`." },
    BuiltinDoc { name: "model_load", category: "fs", signature: "fn model_load(model: Model, path: str) -> void needs { Fs, Mutation } fails { IoError }", effects: "Fs, Mutation", summary: "Load model weights from `path` into `model` in place." },
    BuiltinDoc { name: "save_safetensors", category: "fs", signature: "fn save_safetensors(weights: dict<str, Tensor>, path: str) -> void needs { Fs } fails { IoError }", effects: "Fs", summary: "Save tensor dictionary to a `.safetensors` file at `path`." },
    BuiltinDoc { name: "load_safetensors", category: "fs", signature: "fn load_safetensors(path: str, device: int = 0) -> dict<str, Tensor> needs { Fs } fails { IoError }", effects: "Fs", summary: "Load tensor dictionary from a `.safetensors` file (`0` = CPU, `1` = CUDA)." },
    BuiltinDoc { name: "load_mmap", category: "fs", signature: "fn load_mmap(path: str, dtype: int) -> Tensor needs { Fs } fails { IoError }", effects: "Fs", summary: "Memory-map a flat binary token/tensor shard (`0` = f64, `1` = f32, `2` = i32, `3` = u16 tokens)." },
    BuiltinDoc { name: "DataLoader", category: "data", signature: "fn DataLoader(data: Tensor, batch_size: int = 32, seq_len: int = 128, shuffle: bool = false, drop_last: bool = true) -> list<dict<str, Tensor>>", effects: "Pure", summary: "Create streaming batch iterator over tokenized/packed tensor data." },
    BuiltinDoc { name: "len", category: "core", signature: "fn len(x: _) -> int", effects: "Pure", summary: "Length of list, dict, or string (use `x.shape` for tensors)." },
    BuiltinDoc { name: "range", category: "core", signature: "fn range(start: int, stop: int) -> list<int>", effects: "Pure", summary: "Integer sequence." },
    BuiltinDoc { name: "assert", category: "test", signature: "fn assert(cond: bool, msg: str = \"assertion failed\") -> void", effects: "Pure", summary: "Abort if `cond` is false (`assert(cond, \"msg\")`, `assert cond`, or `assert cond, \"msg\"`)." },
    BuiltinDoc { name: "assert_eq", category: "test", signature: "fn assert_eq(a: _, b: _) -> void", effects: "Pure", summary: "Assert two scalars, strings, or containers are equal (use `assert_close` for tensors)." },
    BuiltinDoc { name: "assert_close", category: "test", signature: "fn assert_close(a: Tensor, b: Tensor, tol: float = 1e-5, atol: float = 1e-5) -> void", effects: "Pure", summary: "Assert tensors `a` and `b` are close (`assert_close(a, b, tol)` or `assert_close(a, b, rtol, atol)`)." },
    BuiltinDoc { name: "clock", category: "bench", signature: "fn clock() -> float", effects: "Pure", summary: "Monotonic wall-clock time in seconds." },
    BuiltinDoc { name: "gpu_peak_bytes", category: "bench", signature: "fn gpu_peak_bytes() -> int needs { Gpu }", effects: "Gpu", summary: "Peak allocated CUDA VRAM in bytes." },
];

pub fn builtin_docs() -> &'static [BuiltinDoc] {
    BUILTIN_DOCS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The element-wise tensor `sign` builtin must be registered as
    /// `Tensor -> Tensor`. If it is missing, the stdlib Lion optimizer fails to
    /// type-check (`undefined variable sign`). If it is registered as `Unknown`
    /// instead of `Tensor`, a downstream `scalar * sign(...)` (Lion's
    /// `lr * update`) mis-dispatches to a scalar multiply and fails Cranelift
    /// verification with "arg has type f64, expected i64". This test guards both.
    #[test]
    fn sign_is_registered_as_tensor_to_tensor() {
        let mut scopes = ScopeMap::new();
        let mut interner = Interner::new();
        register_builtins(&mut scopes, &mut interner);

        let sym = Symbol(interner.get_or_intern("sign"));
        let (_, info) = scopes
            .lookup(ScopeId::ROOT, sym)
            .expect("`sign` must be a registered builtin");

        match &info.ty {
            Type::Function { params, ret, .. } => {
                assert_eq!(params.len(), 1, "sign takes exactly one argument");
                assert!(
                    matches!(params[0], Type::Tensor { .. }),
                    "sign's parameter must be Tensor (got {:?}); an Unknown param would let \
                     the result stay untyped and mis-dispatch downstream arithmetic",
                    params[0]
                );
                assert!(
                    matches!(**ret, Type::Tensor { .. }),
                    "sign must return Tensor (got {:?}), not Unknown",
                    ret
                );
            }
            other => panic!("`sign` must be a Function type, got {:?}", other),
        }
    }

    #[test]
    fn builtin_docs_match_classify_builtin_effects() {
        for doc in builtin_docs() {
            let eff = crate::effects::classify_builtin_effects(doc.name);
            let names = eff.canonical_names();
            let actual = if names.is_empty() {
                "Pure".to_string()
            } else {
                names.join(", ")
            };
            assert_eq!(
                doc.effects, actual,
                "BuiltinDoc `{}` says effects=`{}`, but classify_builtin_effects returns `{actual}`",
                doc.name, doc.effects
            );
        }
    }

    #[test]
    fn every_builtin_doc_is_registered_in_root_scope() {
        let mut scopes = ScopeMap::new();
        let mut interner = Interner::new();
        register_builtins(&mut scopes, &mut interner);

        for doc in builtin_docs() {
            let sym = Symbol(interner.get_or_intern(doc.name));
            assert!(
                scopes.lookup(ScopeId::ROOT, sym).is_some(),
                "BuiltinDoc `{}` is documented in SKILL.md / BUILTIN_DOCS but not registered in register_builtins()",
                doc.name
            );
        }
    }
}
