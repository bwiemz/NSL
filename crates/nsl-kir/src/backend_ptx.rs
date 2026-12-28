// crates/nsl-kir/src/backend_ptx.rs
//! M47: KIR -> PTX text emission backend.
//!
//! Lowers a `KernelIR` to null-terminated PTX text bytes suitable for
//! `cuModuleLoadData`. Uses PTX ISA 7.0 targeting sm_70.

use crate::FeatureSet;
use crate::kernel_ir::*;
use crate::regalloc::RegClass;
use std::collections::HashMap;
use std::fmt::Write;

/// Lower a KernelIR to PTX text bytes (null-terminated).
pub fn lower_kir_to_ptx(ir: &KernelIR) -> Vec<u8> {
    lower_kir_module_to_ptx(&[ir])
}

/// Lower several kernels into one PTX module (null-terminated): one
/// `.version`/`.target` header covering every kernel's features, the
/// shared-memory block declared once, then each entry in order.
///
/// Roadmap A2 step 10: the fused linear-CE large-vocab forward is two
/// kernels (per-tile partials, per-row finalize) the launcher loads as one
/// module. For a single kernel the text is exactly
/// [`lower_kir_to_ptx`]'s.
///
/// # Panics
///
/// If `irs` is empty, or two kernels declare different shared blocks:
/// both would be the module-scope symbol `shared_mem`.
pub fn lower_kir_module_to_ptx(irs: &[&KernelIR]) -> Vec<u8> {
    assert!(!irs.is_empty(), "a PTX module needs at least one kernel");
    let has = |f: FeatureSet| irs.iter().any(|ir| ir.required_features.contains(f));
    let mut ptx = String::new();

    // Header. `cp.async` (FeatureSet::ASYNC_COPY) is an sm_80 instruction;
    // every other op lowers on sm_70, the floor this backend has always
    // targeted, so the bump is taken only when a kernel asks for it.
    // A bf16 conversion (FeatureSet::BF16_ARITHMETIC) is PTX ISA 7.8 and
    // sm_80 as well (roadmap A2 step 4).
    // The E4M3 conversion (FeatureSet::FP8_CONVERT) is sm_89 with PTX ISA
    // 8.1 (ptxas: 7.8 accepts it only on sm_90).
    let bf16 = has(FeatureSet::BF16_ARITHMETIC);
    let fp8 = has(FeatureSet::FP8_CONVERT);
    let version = if fp8 {
        "8.1"
    } else if bf16 {
        "7.8"
    } else {
        "7.0"
    };
    writeln!(ptx, ".version {version}").unwrap();
    // The tensor-core ops (`ldmatrix`, `mma.sync` m16n8k16 f16) are sm_80
    // instructions as well.
    let target = if fp8 {
        "sm_89"
    } else if has(FeatureSet::ASYNC_COPY) || has(FeatureSet::TENSOR_CORES) || bf16 {
        "sm_80"
    } else {
        "sm_70"
    };
    writeln!(ptx, ".target {}", target).unwrap();
    writeln!(ptx, ".address_size 64").unwrap();
    writeln!(ptx).unwrap();

    let mut declared: Option<(String, &str)> = None;
    for ir in irs {
        if let Some(decl) = shared_decl(ir) {
            match &declared {
                None => {
                    ptx.push_str(&decl);
                    writeln!(ptx).unwrap();
                    declared = Some((decl, &ir.name));
                }
                Some((first, owner)) => assert!(
                    *first == decl,
                    "`{}` and `{owner}` declare different shared blocks in one module",
                    ir.name
                ),
            }
        }
    }

    for (i, ir) in irs.iter().enumerate() {
        if i > 0 {
            writeln!(ptx).unwrap();
        }
        ptx.push_str(&print_entry(ir));
    }

    // Null-terminate
    let mut bytes = ptx.into_bytes();
    bytes.push(0);
    bytes
}

/// The declaration of `ir`'s shared-memory block (with its newline), if it
/// has one.
fn shared_decl(ir: &KernelIR) -> Option<String> {
    // The flat block and a region layout are alternatives (rule 8 refuses
    // both); either way the block is the one symbol `shared_mem` that
    // `SharedBase` and `SharedRegion` address.
    if ir.shared_mem_bytes > 0 {
        return Some(format!(".shared .align 4 .b8 shared_mem[{}];\n", ir.shared_mem_bytes));
    }
    if ir.smem_layout.regions.is_empty() {
        return None;
    }
    // Roadmap A2 step 9: the first region-layout kernel to reach the
    // printer (CFIE decode attention) found this branch missing — the
    // `SharedRegion` arm named `shared_mem` and nothing declared it.
    // The block is aligned to the strictest region, since `offset_of`
    // aligns each region relative to the block's start.
    let align = ir.smem_layout.regions.iter().map(|r| r.align.max(1)).max().unwrap_or(1);
    Some(if ir.smem_layout.dynamic {
        format!(".extern .shared .align {} .b8 shared_mem[];\n", align)
    } else {
        // Rule 8 has already refused a layout whose size overflows;
        // `unwrap_or(0)` keeps the printer total for an unverified one.
        let total = ir.smem_layout.total_bytes().unwrap_or(0);
        format!(".shared .align {} .b8 shared_mem[{}];\n", align, total)
    })
}

/// One `.visible .entry`, from its declaration to its closing brace.
fn print_entry(ir: &KernelIR) -> String {
    // Roadmap A2 step 5: the body is printed first with virtual
    // `%<class><VarId>` names, the allocator (`crate::regalloc`) renames
    // them to dense per-class indices, and the header's `.reg` declarations
    // are written last from the counts that produced.
    let mut body = String::new();

    // Load parameters into registers
    for param in &ir.params {
        match &param.ty {
            KirType::Ptr(_, _) => {
                writeln!(
                    body,
                    "    ld.param.u64 %rd{}, [param_{}];",
                    param.id, param.name
                )
                .unwrap();
            }
            KirType::U32 => {
                writeln!(
                    body,
                    "    ld.param.u32 %r{}, [param_{}];",
                    param.id, param.name
                )
                .unwrap();
            }
            KirType::I32 => {
                writeln!(
                    body,
                    "    ld.param.s32 %r{}, [param_{}];",
                    param.id, param.name
                )
                .unwrap();
            }
            KirType::F32 => {
                writeln!(
                    body,
                    "    ld.param.f32 %f{}, [param_{}];",
                    param.id, param.name
                )
                .unwrap();
            }
            KirType::F64 => {
                writeln!(
                    body,
                    "    ld.param.f64 %fd{}, [param_{}];",
                    param.id, param.name
                )
                .unwrap();
            }
            // A 64-bit integer parameter lives in the 64-bit file, like a
            // pointer. Without these arms it fell to the `_` catch-all below
            // and was loaded with `ld.param.u32` into `%r{id}` — while every
            // USE of the value, being typed `U64`, reads `%rd{id}`. The
            // result was PTX naming a register nothing had defined.
            KirType::U64 => {
                writeln!(
                    body,
                    "    ld.param.u64 %rd{}, [param_{}];",
                    param.id, param.name
                )
                .unwrap();
            }
            KirType::I64 => {
                writeln!(
                    body,
                    "    ld.param.s64 %rd{}, [param_{}];",
                    param.id, param.name
                )
                .unwrap();
            }
            _ => {
                writeln!(
                    body,
                    "    ld.param.u32 %r{}, [param_{}];",
                    param.id, param.name
                )
                .unwrap();
            }
        }
    }
    writeln!(body).unwrap();

    // Emit blocks, then the edge trampolines conditional branches need.
    let mut trampolines = String::new();
    for block in &ir.blocks {
        writeln!(body, "BB{}:", block.id).unwrap();
        for op in &block.ops {
            emit_op(&mut body, op, ir);
        }
        if let Some(ref term) = block.terminator {
            emit_terminator(&mut body, &mut trampolines, term, ir, block.id);
        }
    }
    body.push_str(&trampolines);
    let alloc = crate::regalloc::allocate(ir);
    let (body, extra) = rename_registers(&body, &alloc);

    let mut ptx = String::new();

    // Entry point
    write!(ptx, ".visible .entry {}(", ir.name).unwrap();
    for (i, param) in ir.params.iter().enumerate() {
        if i > 0 {
            write!(ptx, ", ").unwrap();
        }
        let ptx_type = match &param.ty {
            KirType::Ptr(_, _) => ".u64",
            KirType::U32 => ".u32",
            KirType::I32 => ".s32",
            KirType::F32 => ".f32",
            KirType::F64 => ".f64",
            KirType::U64 => ".u64",
            KirType::I64 => ".s64",
            _ => ".u32",
        };
        write!(ptx, ".param {} param_{}", ptx_type, param.name).unwrap();
    }
    write!(ptx, ")").unwrap();

    // Roadmap A2 step 5: launch bounds and the register cap.
    //
    // These belong to the entry's *declaration*, between the parameter
    // list and the opening brace — `ptxas` rejects them inside the body
    // with "Parsing error near '.maxntid'". They were printed after the
    // brace until the cast kernels (step 7) became the first KIR module
    // with launch bounds to reach a `ptxas` gate.
    let has_directives = ir.launch_bounds.is_some() || ir.max_registers.is_some();
    if has_directives {
        writeln!(ptx).unwrap();
        if let Some(lb) = ir.launch_bounds {
            writeln!(ptx, ".maxntid {}, 1, 1", lb.max_threads).unwrap();
            if let Some(m) = lb.min_blocks_per_sm {
                writeln!(ptx, ".minnctapersm {}", m).unwrap();
            }
        }
        if let Some(n) = ir.max_registers {
            writeln!(ptx, ".maxnreg {}", n).unwrap();
        }
        writeln!(ptx, "{{").unwrap();
    } else {
        // A kernel with no directives keeps `) {` on one line, so the
        // snapshots for every other KIR module are unchanged.
        writeln!(ptx, " {{").unwrap();
    }

    // Register declarations: one class at its allocated count (plus any
    // registers the rename pass had to invent for a value printed in a
    // class other than its own).
    let pressure = alloc.pressure();
    for (i, class) in RegClass::ALL.iter().enumerate() {
        let count = pressure.of(*class) + extra[i];
        if count > 0 {
            writeln!(ptx, "    .reg .{} {}<{}>;", class.ptx_type(), class.prefix(), count).unwrap();
        }
    }
    // Roadmap A2 step 2: an edge that passes block arguments is a parallel
    // copy into the target's parameter registers. A cycle in that copy (a
    // swap) needs one scratch register of the class; declared only when a
    // kernel has block parameters (or selects a predicate, which lowers
    // through the same scratch), so every other kernel's text is unchanged.
    let selects_a_bool = ir.blocks.iter().flat_map(|b| b.ops.iter()).any(|op| {
        matches!(op, KirOp::Select(d, _, t, _)
            if ir.var_types.get(d).or_else(|| ir.var_types.get(t)) == Some(&KirType::Bool))
    });
    if ir.blocks.iter().any(|b| !b.params.is_empty()) || selects_a_bool {
        for (ty, name) in EDGE_SCRATCH {
            writeln!(ptx, "    .reg .{ty} {name};").unwrap();
        }
    }
    // `GlobalId` lowers through two u32 temporaries of its own.
    if ir.blocks.iter().flat_map(|b| b.ops.iter()).any(|op| matches!(op, KirOp::GlobalId(..))) {
        writeln!(ptx, "    .reg .u32 %gid0;").unwrap();
        writeln!(ptx, "    .reg .u32 %gid1;").unwrap();
    }
    writeln!(ptx).unwrap();

    ptx.push_str(&body);
    writeln!(ptx, "}}").unwrap();
    ptx
}

/// Roadmap A2 step 5: rename every virtual `%<class><VarId>` register in
/// `text` to the allocated `%<class><index>`. A value printed in a class
/// other than its own (`extract`-style mismatches the verifier would have
/// reported) gets a fresh register of the printed class past the allocated
/// count; the per-class number of those is returned so the declarations
/// can cover them.
fn rename_registers(text: &str, alloc: &crate::regalloc::Allocation) -> (String, [u32; 7]) {
    let mut out = String::with_capacity(text.len());
    let mut extra = [0u32; 7];
    let mut invented: HashMap<(RegClass, VarId), u32> = HashMap::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        // `%` + letters + digits, not followed by an identifier character.
        let mut j = i + 1;
        while j < bytes.len() && bytes[j].is_ascii_lowercase() {
            j += 1;
        }
        let mut k = j;
        while k < bytes.len() && bytes[k].is_ascii_digit() {
            k += 1;
        }
        let followed_by_ident = k < bytes.len() && (bytes[k].is_ascii_alphanumeric() || bytes[k] == b'_');
        let class = RegClass::from_prefix(&text[i..j]);
        match class {
            Some(class) if k > j && !followed_by_ident => {
                let var: VarId = text[j..k].parse().unwrap();
                let index = match alloc.class(var) {
                    Some(c) if c == class => alloc.index(var).unwrap(),
                    _ => {
                        let slot = RegClass::ALL.iter().position(|c| *c == class).unwrap();
                        *invented.entry((class, var)).or_insert_with(|| {
                            let idx = alloc.pressure().of(class) + extra[slot];
                            extra[slot] += 1;
                            idx
                        })
                    }
                };
                out.push_str(class.prefix());
                out.push_str(&index.to_string());
                i = k;
            }
            _ => {
                out.push('%');
                i += 1;
            }
        }
    }
    (out, extra)
}

fn emit_op(ptx: &mut String, op: &KirOp, ir: &KernelIR) {
    match op {
        KirOp::Add(dst, a, b) => {
            let ty = var_ptx_type(ir, *dst, *a);
            let prefix = var_reg_prefix(ir, *dst, *a);
            writeln!(
                ptx,
                "    add.{} {}{}, {}{}, {}{};",
                ty, prefix, dst, prefix, a, prefix, b
            )
            .unwrap();
        }
        KirOp::Sub(dst, a, b) => {
            let ty = var_ptx_type(ir, *dst, *a);
            let prefix = var_reg_prefix(ir, *dst, *a);
            writeln!(
                ptx,
                "    sub.{} {}{}, {}{}, {}{};",
                ty, prefix, dst, prefix, a, prefix, b
            )
            .unwrap();
        }
        KirOp::Mul(dst, a, b) => {
            let ty = var_ptx_type(ir, *dst, *a);
            let prefix = var_reg_prefix(ir, *dst, *a);
            // `.lo` (the low half of the product) is the integer form;
            // a float multiply has no such modifier (roadmap A2 step 3:
            // `mul.lo.f32` is not PTX).
            let lo = match ir.var_types.get(dst).or_else(|| ir.var_types.get(a)) {
                Some(KirType::F16) | Some(KirType::Bf16) | Some(KirType::F32) | Some(KirType::F64) => "",
                _ => ".lo",
            };
            writeln!(
                ptx,
                "    mul{}.{} {}{}, {}{}, {}{};",
                lo, ty, prefix, dst, prefix, a, prefix, b
            )
            .unwrap();
        }
        KirOp::AddRn(dst, a, b) | KirOp::SubRn(dst, a, b) | KirOp::MulRn(dst, a, b) => {
            // The verifier holds these to f32/f64, where `.rn` is the IEEE
            // rounding the bare form already has; spelling it out is what
            // keeps ptxas from contracting a `mul` and the `add` that reads
            // it into one `fma`.
            let name = match op {
                KirOp::AddRn(..) => "add",
                KirOp::SubRn(..) => "sub",
                _ => "mul",
            };
            let ty = var_ptx_type(ir, *dst, *a);
            let prefix = var_reg_prefix(ir, *dst, *a);
            writeln!(
                ptx,
                "    {}.rn.{} {}{}, {}{}, {}{};",
                name, ty, prefix, dst, prefix, a, prefix, b
            )
            .unwrap();
        }
        KirOp::Div(dst, a, b) => {
            let ty = var_ptx_type(ir, *dst, *a);
            let prefix = var_reg_prefix(ir, *dst, *a);
            // A float division carries a rounding modifier (`div.f32` is
            // not PTX); integer division has none. Roadmap A2 step 3: the
            // IEEE `.rn` form, which is what `/` means.
            let round = match ir.var_types.get(dst).or_else(|| ir.var_types.get(a)) {
                Some(KirType::F32) | Some(KirType::F64) => ".rn",
                _ => "",
            };
            writeln!(
                ptx,
                "    div{}.{} {}{}, {}{}, {}{};",
                round, ty, prefix, dst, prefix, a, prefix, b
            )
            .unwrap();
        }
        KirOp::DivApprox(dst, a, b) => {
            let prefix = var_reg_prefix(ir, *dst, *a);
            writeln!(
                ptx,
                "    div.approx.f32 {}{}, {}{}, {}{};",
                prefix, dst, prefix, a, prefix, b
            )
            .unwrap();
        }
        KirOp::Fma(dst, a, b, c) => {
            let ty = var_ptx_type(ir, *dst, *a);
            let prefix = var_reg_prefix(ir, *dst, *a);
            writeln!(
                ptx,
                "    fma.rn.{} {}{}, {}{}, {}{}, {}{};",
                ty, prefix, dst, prefix, a, prefix, b, prefix, c
            )
            .unwrap();
        }
        KirOp::Neg(dst, src) => {
            let ty = var_ptx_type(ir, *dst, *src);
            let prefix = var_reg_prefix(ir, *dst, *src);
            writeln!(ptx, "    neg.{} {}{}, {}{};", ty, prefix, dst, prefix, src).unwrap();
        }
        KirOp::Abs(dst, src) => {
            let ty = var_ptx_type(ir, *dst, *src);
            let prefix = var_reg_prefix(ir, *dst, *src);
            writeln!(ptx, "    abs.{} {}{}, {}{};", ty, prefix, dst, prefix, src).unwrap();
        }
        KirOp::Sqrt(dst, src) => {
            let ty = var_ptx_type(ir, *dst, *src);
            let prefix = var_reg_prefix(ir, *dst, *src);
            writeln!(
                ptx,
                "    sqrt.rn.{} {}{}, {}{};",
                ty, prefix, dst, prefix, src
            )
            .unwrap();
        }
        KirOp::Exp(dst, src) => {
            let prefix = var_reg_prefix(ir, *dst, *src);
            // e^x = 2^(x * log2(e)); ex2.approx computes 2^x, so pre-scale
            // by log2(e) = 1.4426950408889634 (0f3FB8AA3B). src is read only
            // by the first instruction, so the sequence is safe when
            // dst == src.
            writeln!(
                ptx,
                "    mul.f32 {}{}, {}{}, 0f3FB8AA3B;",
                prefix, dst, prefix, src
            )
            .unwrap();
            writeln!(
                ptx,
                "    ex2.approx.f32 {}{}, {}{};",
                prefix, dst, prefix, dst
            )
            .unwrap();
        }
        KirOp::Log(dst, src) => {
            let prefix = var_reg_prefix(ir, *dst, *src);
            // ln(x) = log2(x) * ln(2); lg2.approx computes log2(x), so
            // post-scale by ln(2) = 0.6931471805599453 (0f3F317218). src is
            // read only by the first instruction, so the sequence is safe
            // when dst == src.
            writeln!(
                ptx,
                "    lg2.approx.f32 {}{}, {}{};",
                prefix, dst, prefix, src
            )
            .unwrap();
            writeln!(
                ptx,
                "    mul.f32 {}{}, {}{}, 0f3F317218;",
                prefix, dst, prefix, dst
            )
            .unwrap();
        }
        KirOp::Sin(dst, src) => {
            let prefix = var_reg_prefix(ir, *dst, *src);
            writeln!(
                ptx,
                "    sin.approx.f32 {}{}, {}{};",
                prefix, dst, prefix, src
            )
            .unwrap();
        }
        KirOp::Cos(dst, src) => {
            let prefix = var_reg_prefix(ir, *dst, *src);
            writeln!(
                ptx,
                "    cos.approx.f32 {}{}, {}{};",
                prefix, dst, prefix, src
            )
            .unwrap();
        }
        KirOp::Tanh(dst, src) => {
            let prefix = var_reg_prefix(ir, *dst, *src);
            // PTX has no native tanh; expand as tanh(x) = 2*sigmoid(2x) - 1
            // = 2/(1 + exp(-2x)) - 1, with exp via ex2.approx and the base
            // conversion folded in (-2x * log2(e) = -2x * 0f3FB8AA3B).
            // Same instruction sequence as the proven "tanh" epilogue in
            // epilogue_fusion.rs. src is read only by the first instruction,
            // so the expansion is safe when dst == src.
            writeln!(
                ptx,
                "    add.f32 {}{}, {}{}, {}{};",
                prefix, dst, prefix, src, prefix, src
            )
            .unwrap();
            writeln!(ptx, "    neg.f32 {}{}, {}{};", prefix, dst, prefix, dst).unwrap();
            writeln!(
                ptx,
                "    mul.f32 {}{}, {}{}, 0f3FB8AA3B;",
                prefix, dst, prefix, dst
            )
            .unwrap();
            writeln!(
                ptx,
                "    ex2.approx.f32 {}{}, {}{};",
                prefix, dst, prefix, dst
            )
            .unwrap();
            writeln!(
                ptx,
                "    add.f32 {}{}, {}{}, 0f3F800000;",
                prefix, dst, prefix, dst
            )
            .unwrap();
            writeln!(
                ptx,
                "    rcp.approx.f32 {}{}, {}{};",
                prefix, dst, prefix, dst
            )
            .unwrap();
            writeln!(
                ptx,
                "    add.f32 {}{}, {}{}, {}{};",
                prefix, dst, prefix, dst, prefix, dst
            )
            .unwrap();
            writeln!(
                ptx,
                "    sub.f32 {}{}, {}{}, 0f3F800000;",
                prefix, dst, prefix, dst
            )
            .unwrap();
        }
        KirOp::Pow(dst, base, exp) => {
            let prefix = var_reg_prefix(ir, *dst, *base);
            // pow(a, b) = exp2(b * log2(a))
            writeln!(
                ptx,
                "    lg2.approx.f32 {}{}, {}{};",
                prefix, dst, prefix, base
            )
            .unwrap();
            writeln!(
                ptx,
                "    mul.f32 {}{}, {}{}, {}{};",
                prefix, dst, prefix, dst, prefix, exp
            )
            .unwrap();
            writeln!(
                ptx,
                "    ex2.approx.f32 {}{}, {}{};",
                prefix, dst, prefix, dst
            )
            .unwrap();
        }
        KirOp::Cast(dst, src, target_ty) => {
            emit_cvt(ptx, ir, *dst, *src, target_ty, None);
        }
        KirOp::Bitcast(dst, src) => {
            // The verifier holds both sides to one width (32 or 64 bits).
            let bits = ir.var_types.get(dst).map_or(4, KirType::size_bytes) * 8;
            let (dp, sp) = (var_reg_prefix(ir, *dst, *dst), var_reg_prefix(ir, *src, *src));
            writeln!(ptx, "    mov.b{bits} {dp}{dst}, {sp}{src};").unwrap();
        }
        KirOp::CastRounded { dst, src, ty, mode } => {
            emit_cvt(ptx, ir, *dst, *src, ty, Some(*mode));
        }
        KirOp::Load(dst, ptr, addr_space) => {
            let space = address_space_str(*addr_space);
            let ty = mem_type(var_ptx_type(ir, *dst, *dst));
            let dst_prefix = var_reg_prefix(ir, *dst, *dst);
            let ptr_prefix = var_reg_prefix(ir, *ptr, *ptr);
            writeln!(
                ptx,
                "    ld.{}.{} {}{}, [{}{}];",
                space, ty, dst_prefix, dst, ptr_prefix, ptr
            )
            .unwrap();
        }
        KirOp::Store(ptr, val, addr_space) => {
            let space = address_space_str(*addr_space);
            let ty = mem_type(var_ptx_type(ir, *val, *val));
            let val_prefix = var_reg_prefix(ir, *val, *val);
            let ptr_prefix = var_reg_prefix(ir, *ptr, *ptr);
            writeln!(
                ptx,
                "    st.{}.{} [{}{}], {}{};",
                space, ty, ptr_prefix, ptr, val_prefix, val
            )
            .unwrap();
        }
        KirOp::AtomicAdd(ptr, val, addr_space) => {
            // `AtomicAdd` returns nothing, so it lowers to `red`, the
            // reduction without a result. It printed `atom d, [p], v` with
            // `d` = `v`, writing the old value into the value's register
            // behind the allocator's back: a later read of `v`, or a value
            // sharing its register, saw memory's old contents (roadmap A2
            // step 10, the fused linear-CE backward, found it).
            let space = address_space_str(*addr_space);
            let ty = var_ptx_type(ir, *val, *val);
            let val_prefix = var_reg_prefix(ir, *val, *val);
            let ptr_prefix = var_reg_prefix(ir, *ptr, *ptr);
            writeln!(
                ptx,
                "    red.{}.add.{} [{}{}], {}{};",
                space, ty, ptr_prefix, ptr, val_prefix, val
            )
            .unwrap();
        }
        KirOp::AtomicMax(ptr, val, addr_space) => {
            let space = address_space_str(*addr_space);
            let ty = var_ptx_type(ir, *val, *val);
            let val_prefix = var_reg_prefix(ir, *val, *val);
            let ptr_prefix = var_reg_prefix(ir, *ptr, *ptr);
            writeln!(ptx, "    red.{}.max.{} [{}{}], {}{};", space, ty, ptr_prefix, ptr, val_prefix, val).unwrap();
        }
        KirOp::ThreadId(dst, dim) => {
            let dim_name = dim_char(*dim);
            writeln!(ptx, "    mov.u32 %r{}, %tid.{};", dst, dim_name).unwrap();
        }
        KirOp::BlockIdx(dst, dim) => {
            let dim_name = dim_char(*dim);
            writeln!(ptx, "    mov.u32 %r{}, %ctaid.{};", dst, dim_name).unwrap();
        }
        KirOp::BlockDim(dst, dim) => {
            let dim_name = dim_char(*dim);
            writeln!(ptx, "    mov.u32 %r{}, %ntid.{};", dst, dim_name).unwrap();
        }
        KirOp::GridDim(dst, dim) => {
            let dim_name = dim_char(*dim);
            writeln!(ptx, "    mov.u32 %r{}, %nctaid.{};", dst, dim_name).unwrap();
        }
        KirOp::GlobalId(dst, dim) => {
            // GlobalId = blockIdx * blockDim + threadIdx
            // IMPORTANT: Use mul.lo.u32 + add.u32, NOT mad.lo.u32 (causes INVALID_PTX on ISA 7.0)
            let dim_name = dim_char(*dim);
            // Two named temporaries of the printer's own (declared with the
            // classes; roadmap A2 step 5 retired the `dst + 1000` idiom).
            writeln!(ptx, "    mov.u32 %gid0, %ctaid.{};", dim_name).unwrap();
            writeln!(ptx, "    mov.u32 %gid1, %ntid.{};", dim_name).unwrap();
            writeln!(ptx, "    mul.lo.u32 %gid0, %gid0, %gid1;").unwrap();
            writeln!(ptx, "    mov.u32 %r{}, %tid.{};", dst, dim_name).unwrap();
            writeln!(ptx, "    add.u32 %r{}, %gid0, %r{};", dst, dst).unwrap();
        }
        KirOp::Barrier => {
            writeln!(ptx, "    bar.sync 0;").unwrap();
        }
        KirOp::WarpShuffle { dst, val, lane, mode, width } => {
            let prefix = var_reg_prefix(ir, *dst, *val);
            // The `c` operand packs the segment mask: `(32 - width) << 8`
            // in the upper byte, and the clamp (0x1f) in the lower byte for
            // every mode but `up`, whose clamp is 0.
            let segmask = (32u32 - u32::from(*width).clamp(1, 32)) << 8;
            let (mnemonic, c) = match mode {
                ShuffleMode::Down => ("down", segmask | 0x1f),
                ShuffleMode::Up => ("up", segmask),
                ShuffleMode::Xor => ("bfly", segmask | 0x1f),
                ShuffleMode::Idx => ("idx", segmask | 0x1f),
            };
            writeln!(
                ptx,
                "    shfl.sync.{}.b32 {}{}, {}{}, %r{}, 0x{:x}, 0xffffffff;",
                mnemonic, prefix, dst, prefix, val, lane, c
            )
            .unwrap();
        }
        KirOp::Vote { dst, pred, mode } => match mode {
            VoteMode::Any => writeln!(ptx, "    vote.sync.any.pred %p{}, %p{}, 0xffffffff;", dst, pred).unwrap(),
            VoteMode::All => writeln!(ptx, "    vote.sync.all.pred %p{}, %p{}, 0xffffffff;", dst, pred).unwrap(),
            VoteMode::Ballot => {
                writeln!(ptx, "    vote.sync.ballot.b32 %r{}, %p{}, 0xffffffff;", dst, pred).unwrap()
            }
        },
        KirOp::LaneId(dst) => {
            writeln!(ptx, "    mov.u32 %r{}, %laneid;", dst).unwrap();
        }
        KirOp::WarpId(dst) => {
            writeln!(ptx, "    mov.u32 %r{}, %warpid;", dst).unwrap();
        }
        // Roadmap A2 step 4: the integer / bitwise ISA.
        KirOp::And(dst, a, b) | KirOp::Or(dst, a, b) | KirOp::Xor(dst, a, b) => {
            let mnemonic = match op {
                KirOp::And(..) => "and",
                KirOp::Or(..) => "or",
                _ => "xor",
            };
            let (ty, prefix) = bit_class(ir, *dst, *a);
            writeln!(ptx, "    {}.{} {}{}, {}{}, {}{};", mnemonic, ty, prefix, dst, prefix, a, prefix, b)
                .unwrap();
        }
        KirOp::Not(dst, src) => {
            let (ty, prefix) = bit_class(ir, *dst, *src);
            writeln!(ptx, "    not.{} {}{}, {}{};", ty, prefix, dst, prefix, src).unwrap();
        }
        KirOp::Shl(dst, a, amount) => {
            let (ty, prefix) = bit_class(ir, *dst, *a);
            writeln!(ptx, "    shl.{} {}{}, {}{}, %r{};", ty, prefix, dst, prefix, a, amount).unwrap();
        }
        KirOp::Shr(dst, a, amount) => {
            // Arithmetic for signed types, logical otherwise.
            let ty = var_ptx_type(ir, *dst, *a);
            let prefix = var_reg_prefix(ir, *dst, *a);
            let ty = match ty {
                "s32" | "s8" | "s16" => "s32",
                "s64" => "s64",
                "u64" => "u64",
                _ => "u32",
            };
            writeln!(ptx, "    shr.{} {}{}, {}{}, %r{};", ty, prefix, dst, prefix, a, amount).unwrap();
        }
        KirOp::Rem(dst, a, b) => {
            let ty = var_ptx_type(ir, *dst, *a);
            let prefix = var_reg_prefix(ir, *dst, *a);
            writeln!(ptx, "    rem.{} {}{}, {}{}, {}{};", ty, prefix, dst, prefix, a, prefix, b).unwrap();
        }
        KirOp::Min(dst, a, b) | KirOp::Max(dst, a, b) => {
            let mnemonic = if matches!(op, KirOp::Min(..)) { "min" } else { "max" };
            let ty = var_ptx_type(ir, *dst, *a);
            let prefix = var_reg_prefix(ir, *dst, *a);
            writeln!(ptx, "    {}.{} {}{}, {}{}, {}{};", mnemonic, ty, prefix, dst, prefix, a, prefix, b)
                .unwrap();
        }
        KirOp::Rcp(dst, src) => {
            let prefix = var_reg_prefix(ir, *dst, *src);
            let mnemonic = if var_ptx_type(ir, *dst, *src) == "f64" { "rcp.rn.f64" } else { "rcp.approx.f32" };
            writeln!(ptx, "    {} {}{}, {}{};", mnemonic, prefix, dst, prefix, src).unwrap();
        }
        KirOp::Rsqrt(dst, src) => {
            let prefix = var_reg_prefix(ir, *dst, *src);
            let mnemonic =
                if var_ptx_type(ir, *dst, *src) == "f64" { "rsqrt.approx.f64" } else { "rsqrt.approx.f32" };
            writeln!(ptx, "    {} {}{}, {}{};", mnemonic, prefix, dst, prefix, src).unwrap();
        }
        KirOp::Exp2(dst, src) => {
            writeln!(ptx, "    ex2.approx.f32 %f{}, %f{};", dst, src).unwrap();
        }
        KirOp::Log2(dst, src) => {
            writeln!(ptx, "    lg2.approx.f32 %f{}, %f{};", dst, src).unwrap();
        }
        KirOp::LoadVec { dsts, ptr, space } => {
            let first = dsts.first().copied().unwrap_or(0);
            let ty = mem_type(var_ptx_type(ir, first, first));
            let prefix = var_reg_prefix(ir, first, first);
            let regs: Vec<String> = dsts.iter().map(|d| format!("{prefix}{d}")).collect();
            writeln!(
                ptx,
                "    ld.{}.v{}.{} {{{}}}, [{}{}];",
                address_space_str(*space),
                dsts.len(),
                ty,
                regs.join(", "),
                var_reg_prefix(ir, *ptr, *ptr),
                ptr
            )
            .unwrap();
        }
        KirOp::StoreVec { ptr, vals, space } => {
            let first = vals.first().copied().unwrap_or(0);
            let ty = mem_type(var_ptx_type(ir, first, first));
            let prefix = var_reg_prefix(ir, first, first);
            let regs: Vec<String> = vals.iter().map(|v| format!("{prefix}{v}")).collect();
            writeln!(
                ptx,
                "    st.{}.v{}.{} [{}{}], {{{}}};",
                address_space_str(*space),
                vals.len(),
                ty,
                var_reg_prefix(ir, *ptr, *ptr),
                ptr,
                regs.join(", ")
            )
            .unwrap();
        }
        KirOp::Predicated { pred, negate, op: inner } => {
            // Lower the wrapped op on its own and guard every line of it.
            let mut body = String::new();
            emit_op(&mut body, inner, ir);
            let guard = if *negate { format!("@!%p{pred} ") } else { format!("@%p{pred} ") };
            for line in body.lines() {
                let trimmed = line.trim_start();
                if trimmed.is_empty() {
                    continue;
                }
                writeln!(ptx, "    {guard}{trimmed}").unwrap();
            }
        }
        KirOp::Cmp(dst, a, b, cmp_op) => {
            let ty = var_ptx_type(ir, *a, *a);
            let prefix = var_reg_prefix(ir, *a, *a);
            let op_str = match cmp_op {
                CmpOp::Eq => "eq",
                CmpOp::Ne => "ne",
                CmpOp::Lt => "lt",
                CmpOp::Le => "le",
                CmpOp::Gt => "gt",
                CmpOp::Ge => "ge",
            };
            writeln!(
                ptx,
                "    setp.{}.{} %p{}, {}{}, {}{};",
                op_str, ty, dst, prefix, a, prefix, b
            )
            .unwrap();
        }
        KirOp::Select(dst, cond, true_val, false_val) => {
            match ir.var_types.get(dst).or_else(|| ir.var_types.get(true_val)) {
                // No `selp.pred`: d = (c & t) | (!c & f) over the predicate class.
                Some(KirType::Bool) => {
                    writeln!(ptx, "    and.pred %edge_p, %p{}, %p{};", cond, true_val).unwrap();
                    writeln!(ptx, "    not.pred %p{}, %p{};", dst, cond).unwrap();
                    writeln!(ptx, "    and.pred %p{}, %p{}, %p{};", dst, dst, false_val).unwrap();
                    writeln!(ptx, "    or.pred %p{}, %p{}, %edge_p;", dst, dst).unwrap();
                }
                Some(ty) => {
                    let prefix = ty.ptx_reg_prefix();
                    // selp takes .b16/.b32/.b64 and the numeric types; the
                    // 32-bit integer classes keep the historical `.b32`.
                    let sel_ty = match ty {
                        KirType::F32 => "f32",
                        KirType::F64 => "f64",
                        KirType::U64 | KirType::I64 | KirType::Ptr(_, _) => "b64",
                        KirType::F16 | KirType::Bf16 => "b16",
                        _ => "b32",
                    };
                    writeln!(
                        ptx,
                        "    selp.{} {}{}, {}{}, {}{}, %p{};",
                        sel_ty, prefix, dst, prefix, true_val, prefix, false_val, cond
                    )
                    .unwrap();
                }
                None => {
                    writeln!(ptx, "    selp.b32 %r{}, %r{}, %r{}, %p{};", dst, true_val, false_val, cond)
                        .unwrap();
                }
            }
        }
        KirOp::Const(dst, konst) => match &konst.value {
            ConstValue::U32(v) => writeln!(ptx, "    mov.u32 %r{}, {};", dst, v).unwrap(),
            ConstValue::I32(v) => writeln!(ptx, "    mov.s32 %r{}, {};", dst, v).unwrap(),
            ConstValue::U64(v) => writeln!(ptx, "    mov.u64 %rd{}, {};", dst, v).unwrap(),
            ConstValue::I64(v) => writeln!(ptx, "    mov.s64 %rd{}, {};", dst, v).unwrap(),
            ConstValue::F32(v) => {
                writeln!(ptx, "    mov.f32 %f{}, 0f{:08X};", dst, v.to_bits()).unwrap()
            }
            ConstValue::F64(v) => {
                writeln!(ptx, "    mov.f64 %fd{}, 0d{:016X};", dst, v.to_bits()).unwrap()
            }
            ConstValue::Bool(v) => writeln!(
                ptx,
                "    setp.eq.u32 %p{}, 1, {};",
                dst,
                if *v { 1 } else { 0 }
            )
            .unwrap(),
        },
        KirOp::PtrOffset(dst, base, offset) => {
            // dst = base + offset * sizeof(pointee)
            // Widen offset to 64-bit, multiply by element size, add to base pointer
            let pointee_size = if let Some(KirType::Ptr(inner, _)) = ir.var_types.get(dst) {
                inner.size_bytes() as u32
            } else if let Some(KirType::Ptr(inner, _)) = ir.var_types.get(base) {
                inner.size_bytes() as u32
            } else {
                4 // default f32
            };
            // The offset may already be 64-bit — a grid-stride induction
            // variable is. Reading `%r{offset}` unconditionally named the
            // 32-bit file for a value that lives in the 64-bit one, so the
            // emitted `cvt.u64.u32` took its source from a register nothing
            // had defined.
            let offset_is_64 = matches!(
                ir.var_types.get(offset),
                Some(KirType::U64) | Some(KirType::I64) | Some(KirType::Ptr(_, _))
            );
            if offset_is_64 {
                writeln!(ptx, "    mov.u64 %rd{}, %rd{};", dst, offset).unwrap();
            } else {
                writeln!(ptx, "    cvt.u64.u32 %rd{}, %r{};", dst, offset).unwrap();
            }
            if pointee_size > 1 {
                writeln!(
                    ptx,
                    "    mul.lo.u64 %rd{}, %rd{}, {};",
                    dst, dst, pointee_size
                )
                .unwrap();
            }
            writeln!(ptx, "    add.u64 %rd{}, %rd{}, %rd{};", dst, base, dst).unwrap();
        }
        KirOp::SharedMemFence => {
            writeln!(ptx, "    membar.cta;").unwrap();
        }
        KirOp::SharedBase(dst) => {
            // The shared block is declared `shared_mem` (see the header);
            // its address is a shared-window offset, moved into the 64-bit
            // pointer register the `.shared` loads/stores already use.
            let prefix = var_reg_prefix(ir, *dst, *dst);
            writeln!(ptx, "    mov.u64 {}{}, shared_mem;", prefix, dst).unwrap();
        }
        KirOp::SharedRegion { dst, region } => {
            // One `mov` to the block, then the region's offset folded in.
            // The offset comes from `SmemLayout::offset_of` — the same
            // computation the accessors derive from, so a region cannot be
            // at one address here and another there. Rule 8 has already
            // bounds-checked `region`; `unwrap_or(0)` keeps the printer
            // total for a kernel that reached it unverified.
            let prefix = var_reg_prefix(ir, *dst, *dst);
            let offset = ir.smem_layout.offset_of(*region as usize).unwrap_or(0);
            writeln!(ptx, "    mov.u64 {}{}, shared_mem;", prefix, dst).unwrap();
            if offset != 0 {
                writeln!(
                    ptx,
                    "    add.u64 {}{}, {}{}, {};",
                    prefix, dst, prefix, dst, offset
                )
                .unwrap();
            }
        }
        KirOp::CpAsync { dst, src, bytes } => {
            let dst_prefix = var_reg_prefix(ir, *dst, *dst);
            let src_prefix = var_reg_prefix(ir, *src, *src);
            writeln!(
                ptx,
                "    cp.async.ca.shared.global [{}{}], [{}{}], {};",
                dst_prefix, dst, src_prefix, src, bytes
            )
            .unwrap();
        }
        KirOp::CpAsyncZfill { dst, src, bytes, src_size } => {
            let dst_prefix = var_reg_prefix(ir, *dst, *dst);
            let src_prefix = var_reg_prefix(ir, *src, *src);
            let sz_prefix = var_reg_prefix(ir, *src_size, *src_size);
            let cache_op = if *bytes == 16 { "cg" } else { "ca" };
            writeln!(
                ptx,
                "    cp.async.{}.shared.global [{}{}], [{}{}], {}, {}{};",
                cache_op, dst_prefix, dst, src_prefix, src, bytes, sz_prefix, src_size
            )
            .unwrap();
        }
        KirOp::CpAsyncCommit => {
            writeln!(ptx, "    cp.async.commit_group;").unwrap();
        }
        KirOp::CpAsyncWait { pending } => {
            writeln!(ptx, "    cp.async.wait_group {};", pending).unwrap();
        }
        KirOp::LdMatrix { dst, addr, trans } => {
            let regs = dst
                .iter()
                .map(|v| format!("{}{}", var_reg_prefix(ir, *v, *v), v))
                .collect::<Vec<_>>()
                .join(", ");
            let addr_prefix = var_reg_prefix(ir, *addr, *addr);
            // The `.x{N}` token is the operand-vector arity: rule 6 has
            // already held `dst.len()` to 1, 2 or 4, the only forms PTX has.
            writeln!(
                ptx,
                "    ldmatrix.sync.aligned.m8n8.x{}{}.shared.b16 {{{}}}, [{}{}];",
                dst.len(),
                if *trans { ".trans" } else { "" },
                regs,
                addr_prefix,
                addr
            )
            .unwrap();
        }
        KirOp::Mma { shape, a_ty, d, a, b, c } => {
            let list = |vars: &[VarId]| {
                vars.iter()
                    .map(|v| format!("{}{}", var_reg_prefix(ir, *v, *v), v))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            // `.f32.<ty>.<ty>.f32` — the accumulator is f32 at every estate
            // site, so only the A/B type varies with `a_ty`.
            writeln!(
                ptx,
                "    mma.sync.aligned.{}.row.col.f32.{}.{}.f32 {{{}}}, {{{}}}, {{{}}}, {{{}}};",
                shape.ptx_shape(),
                a_ty.ptx_type(),
                a_ty.ptx_type(),
                list(d),
                list(a),
                list(b),
                list(c)
            )
            .unwrap();
        }
        KirOp::CvtPack { dst, hi, lo, ty } => {
            // PTX: "the value converted from input a is stored in the upper
            // half of d and the value converted from input b in the lower
            // half" — so `hi` is printed first.
            writeln!(
                ptx,
                "    cvt.rn.{}x2.f32 {}{}, {}{}, {}{};",
                ty.ptx_type(),
                var_reg_prefix(ir, *dst, *dst),
                dst,
                var_reg_prefix(ir, *hi, *hi),
                hi,
                var_reg_prefix(ir, *lo, *lo),
                lo
            )
            .unwrap();
        }
        KirOp::PackE4m3x4 { dst, vals } => {
            // As `CvtPack`, the first source lands in the upper half: `lo`
            // holds vals[1]:vals[0], `hi` vals[3]:vals[2], and `mov.b32 {lo,
            // hi}` puts `lo` in the low 16 bits. The braces scope the two
            // `.b16` registers to this op.
            let r = |v: VarId| format!("{}{}", var_reg_prefix(ir, v, v), v);
            writeln!(
                ptx,
                "    {{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, {}, {}; \
                 cvt.rn.satfinite.e4m3x2.f32 hi, {}, {}; mov.b32 {}, {{lo, hi}}; }}",
                r(vals[1]),
                r(vals[0]),
                r(vals[3]),
                r(vals[2]),
                r(*dst)
            )
            .unwrap();
        }
        KirOp::PackE5m2x4 { dst, vals } => {
            let r = |v: VarId| format!("{}{}", var_reg_prefix(ir, v, v), v);
            writeln!(
                ptx,
                "    {{ .reg .b16 lo, hi; cvt.rn.satfinite.e5m2x2.f32 lo, {}, {}; \
                 cvt.rn.satfinite.e5m2x2.f32 hi, {}, {}; mov.b32 {}, {{lo, hi}}; }}",
                r(vals[1]),
                r(vals[0]),
                r(vals[3]),
                r(vals[2]),
                r(*dst)
            )
            .unwrap();
        }
        KirOp::UnpackE4m3x2 { dst, src } => {
            let r = |v: VarId| format!("{}{}", var_reg_prefix(ir, v, v), v);
            writeln!(
                ptx,
                "    {{ .reg .b16 raw, h0, h1; .reg .b32 pair; cvt.u16.u32 raw, {}; \
                 cvt.rn.f16x2.e4m3x2 pair, raw; mov.b32 {{h0, h1}}, pair; \
                 cvt.f32.f16 {}, h0; cvt.f32.f16 {}, h1; }}",
                r(*src),
                r(dst[0]),
                r(dst[1])
            )
            .unwrap();
        }
        KirOp::UnpackE5m2x2 { dst, src } => {
            let r = |v: VarId| format!("{}{}", var_reg_prefix(ir, v, v), v);
            writeln!(
                ptx,
                "    {{ .reg .b16 raw, h0, h1; .reg .b32 pair; cvt.u16.u32 raw, {}; \
                 cvt.rn.f16x2.e5m2x2 pair, raw; mov.b32 {{h0, h1}}, pair; \
                 cvt.f32.f16 {}, h0; cvt.f32.f16 {}, h1; }}",
                r(*src),
                r(dst[0]),
                r(dst[1])
            )
            .unwrap();
        }
    }
}

/// The scratch register per class for breaking a cycle in an edge's
/// parallel copy: (PTX type, register name), one per `ptx_reg_prefix`
/// class plus the predicate class.
const EDGE_SCRATCH: [(&str, &str); 7] = [
    ("u32", "%edge_r"),
    ("u64", "%edge_rd"),
    ("f32", "%edge_f"),
    ("f64", "%edge_fd"),
    ("b16", "%edge_h"),
    ("pred", "%edge_p"),
    ("b32", "%edge_v"),
];

/// The register class a variable moves in: (mov type, register prefix,
/// scratch name). `Bool` lives in the predicate class (`setp` writes `%p`,
/// `CondBranch` reads it), the 16-bit floats move as `.b16`, packed
/// fragments as `.b32`; an untyped variable is a `%r`.
fn mov_class(ir: &KernelIR, dst: VarId, src: VarId) -> (&'static str, &'static str, &'static str) {
    match ir.var_types.get(&dst).or_else(|| ir.var_types.get(&src)) {
        Some(KirType::Bool) => ("pred", "%p", "%edge_p"),
        Some(KirType::F16) | Some(KirType::Bf16) => ("b16", "%h", "%edge_h"),
        Some(KirType::Vec(_, _)) => ("b32", "%v", "%edge_v"),
        Some(KirType::F32) => ("f32", "%f", "%edge_f"),
        Some(KirType::F64) => ("f64", "%fd", "%edge_fd"),
        Some(KirType::U64) | Some(KirType::I64) | Some(KirType::Ptr(_, _)) => ("u64", "%rd", "%edge_rd"),
        // U32, I32, I8, I16, untyped.
        _ => ("u32", "%r", "%edge_r"),
    }
}

/// Roadmap A2 step 2: implement an edge's arguments as a parallel copy into
/// the target's parameter registers — every parameter receives its
/// argument's value as it was *before* the copy. Moves are sequenced so a
/// register is written only once nothing pending still reads it; when every
/// pending destination is still read (a cycle), the first destination's
/// current value is saved in the class's scratch register and the reads are
/// redirected there.
fn emit_edge_copies(ptx: &mut String, ir: &KernelIR, edge: &KirEdge) {
    let target = &ir.blocks[edge.target as usize];
    // (dst register text, src register text, mov type), self-moves dropped.
    let mut pending: Vec<(String, String, &'static str)> = Vec::new();
    for (param, arg) in target.params.iter().zip(&edge.args) {
        if param.id == *arg {
            continue;
        }
        let (mov_ty, prefix, _) = mov_class(ir, param.id, *arg);
        pending.push((format!("{prefix}{}", param.id), format!("{prefix}{}", arg), mov_ty));
    }
    while !pending.is_empty() {
        // A destination nobody pending still reads can be written now.
        let ready = pending
            .iter()
            .position(|(dst, _, _)| !pending.iter().any(|(_, src, _)| src == dst));
        match ready {
            Some(i) => {
                let (dst, src, mov_ty) = pending.remove(i);
                writeln!(ptx, "    mov.{mov_ty} {dst}, {src};").unwrap();
            }
            None => {
                // Every destination is still read: a cycle. Park the first
                // destination's value in scratch and redirect its readers.
                let (dst, _, mov_ty) = pending[0].clone();
                let scratch = EDGE_SCRATCH
                    .iter()
                    .find(|(ty, _)| *ty == mov_ty)
                    .map(|(_, name)| *name)
                    .expect("every mov class has a scratch register");
                writeln!(ptx, "    mov.{mov_ty} {scratch}, {dst};").unwrap();
                for (_, src, _) in pending.iter_mut() {
                    if *src == dst {
                        *src = scratch.to_string();
                    }
                }
            }
        }
    }
}

fn emit_terminator(ptx: &mut String, trampolines: &mut String, term: &KirTerminator, ir: &KernelIR, block: BlockId) {
    match term {
        KirTerminator::Branch(edge) => {
            emit_edge_copies(ptx, ir, edge);
            writeln!(ptx, "    bra BB{};", edge.target).unwrap();
        }
        KirTerminator::CondBranch(cond, taken, fallthrough)
            if taken.args.is_empty() && fallthrough.args.is_empty() =>
        {
            writeln!(ptx, "    @%p{} bra BB{};", cond, taken.target).unwrap();
            writeln!(ptx, "    bra BB{};", fallthrough.target).unwrap();
        }
        KirTerminator::CondBranch(cond, taken, fallthrough) => {
            // Each edge's copies run only when that edge is taken. An edge
            // that carries copies branches to a trampoline of its own,
            // printed after the last block, which makes the copies and then
            // jumps to the target. The branch itself stays a plain
            // `@p bra; bra` pair: with the copies printed inline around it
            // (the earlier `@!p bra else; copies; bra; else: ...` form),
            // ptxas stopped recognising the loops such branches close, and
            // neither unrolled nor if-converted them (new-roadmap item 5,
            // found migrating the batched Muon reduction).
            let mut target = |edge: &crate::kernel_ir::KirEdge, tag: &str| -> String {
                if edge.args.is_empty() {
                    format!("BB{}", edge.target)
                } else {
                    let label = format!("BB{block}_{tag}");
                    writeln!(trampolines, "{label}:").unwrap();
                    emit_edge_copies(trampolines, ir, edge);
                    writeln!(trampolines, "    bra BB{};", edge.target).unwrap();
                    label
                }
            };
            let t = target(taken, "t");
            let f = target(fallthrough, "f");
            writeln!(ptx, "    @%p{} bra {t};", cond).unwrap();
            writeln!(ptx, "    bra {f};").unwrap();
        }
        KirTerminator::Return => {
            writeln!(ptx, "    ret;").unwrap();
        }
    }
}

/// The memory-op type for a register type: the 16-bit floats move as
/// `.b16` (`ld.global.bf16` is not an instruction), everything else as its
/// own type.
fn mem_type(ty: &'static str) -> &'static str {
    match ty {
        "f16" | "bf16" => "b16",
        other => other,
    }
}

/// The (type, prefix) a bitwise op uses: predicates for `Bool`, otherwise
/// the untyped class of the register's width.
fn bit_class(ir: &KernelIR, primary: VarId, fallback: VarId) -> (&'static str, &'static str) {
    match ir.var_types.get(&primary).or_else(|| ir.var_types.get(&fallback)) {
        Some(KirType::Bool) => ("pred", "%p"),
        Some(KirType::U64) | Some(KirType::I64) | Some(KirType::Ptr(_, _)) => ("b64", "%rd"),
        Some(KirType::F16) | Some(KirType::Bf16) => ("b16", "%h"),
        Some(KirType::Vec(_, _)) => ("b32", "%v"),
        _ => ("b32", "%r"),
    }
}

/// `cvt` with the rounding modifier PTX requires (roadmap A2 step 4): a
/// float result of a float source that loses width, or of an integer
/// source, rounds (`.rn` by default); an integer result of a float source
/// rounds to an integer (`.rzi` by default); everything else is exact and
/// takes no modifier. An explicit `mode` overrides the default where a
/// modifier applies. The source type falls back to `u32` when untyped,
/// as the other arms do.
fn emit_cvt(ptx: &mut String, ir: &KernelIR, dst: VarId, src: VarId, target: &KirType, mode: Option<RoundMode>) {
    let src_kty = ir.var_types.get(&src);
    let src_ty = var_ptx_type(ir, src, src);
    let dst_ty = target.ptx_type();
    let src_prefix = var_reg_prefix(ir, src, src);
    let dst_prefix = target.ptx_reg_prefix();
    let is_f = |t: Option<&KirType>| {
        matches!(t, Some(KirType::F16) | Some(KirType::Bf16) | Some(KirType::F32) | Some(KirType::F64))
    };
    let src_float = is_f(src_kty);
    let dst_float = is_f(Some(target));
    let float_result_rounds = dst_float
        && (!src_float || src_kty.is_some_and(|t| t.size_bytes() > target.size_bytes()));
    let modifier = if float_result_rounds {
        match mode.unwrap_or(RoundMode::Rn) {
            RoundMode::Rn => ".rn",
            RoundMode::Rz => ".rz",
            RoundMode::Rm => ".rm",
            RoundMode::Rp => ".rp",
        }
    } else if src_float && !dst_float && *target != KirType::Bool {
        match mode.unwrap_or(RoundMode::Rz) {
            RoundMode::Rn => ".rni",
            RoundMode::Rz => ".rzi",
            RoundMode::Rm => ".rmi",
            RoundMode::Rp => ".rpi",
        }
    } else {
        ""
    };
    writeln!(ptx, "    cvt{}.{}.{} {}{}, {}{};", modifier, dst_ty, src_ty, dst_prefix, dst, src_prefix, src)
        .unwrap();
}

/// Get the PTX type string for a variable, looking up in var_types.
fn var_ptx_type(ir: &KernelIR, primary: VarId, fallback: VarId) -> &'static str {
    if let Some(ty) = ir.var_types.get(&primary) {
        return ty.ptx_type();
    }
    if let Some(ty) = ir.var_types.get(&fallback) {
        return ty.ptx_type();
    }
    "u32" // default
}

/// Get the PTX register prefix for a variable.
fn var_reg_prefix(ir: &KernelIR, primary: VarId, fallback: VarId) -> &'static str {
    if let Some(ty) = ir.var_types.get(&primary) {
        return ty.ptx_reg_prefix();
    }
    if let Some(ty) = ir.var_types.get(&fallback) {
        return ty.ptx_reg_prefix();
    }
    "%r" // default u32
}

fn address_space_str(space: AddressSpace) -> &'static str {
    match space {
        AddressSpace::Global => "global",
        AddressSpace::Shared => "shared",
        AddressSpace::Local => "local",
        AddressSpace::Constant => "const",
    }
}

/// Initializers per line of a [`global_byte_array`]: 24 worst-case
/// three-digit bytes occupy 4 (indent) + 24*4 (digits + comma) + 23
/// (spaces) = 123 ASCII columns, under a 132-column line. (32 per line
/// reaches 163 columns on dense data.)
pub const GLOBAL_BYTES_PER_LINE: usize = 24;

/// A module-scope, initialized byte array:
///
/// ```text
/// .global .align 1 .b8 <name>[<len>] = {
///     b0, b1, ..., b23,
///     ...
/// };
/// ```
///
/// Roadmap A2 step 9: data a kernel *reads* rather than computes — the
/// CFIE grammar mask, baked at compile time and bound by the host through
/// `cuModuleGetGlobal` — is still PTX text, and PTX text is this module's
/// to print. An emitter splices the returned fragment into a module's
/// scope (after `.address_size`, before any entry). It begins at the
/// `.global` directive and ends with `};` and a newline.
///
/// # Panics
///
/// If `bytes` is empty (PTX has no zero-length array) or `name` is not a
/// PTX identifier — either would be refused by `ptxas`, far from the cause.
pub fn global_byte_array(name: &str, bytes: &[u8]) -> String {
    assert!(!bytes.is_empty(), "a .global array needs at least one byte ({name})");
    let mut chars = name.chars();
    let first_ok = chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || c == '$');
    assert!(
        first_ok && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$'),
        "`{name}` is not a PTX identifier"
    );
    let mut p = String::with_capacity(bytes.len() * 4 + 64);
    write!(p, ".global .align 1 .b8 {}[{}] = {{", name, bytes.len()).unwrap();
    for (i, b) in bytes.iter().enumerate() {
        if i % GLOBAL_BYTES_PER_LINE == 0 {
            p.push_str("\n    ");
        } else {
            p.push(' ');
        }
        write!(p, "{}", b).unwrap();
        if i + 1 != bytes.len() {
            p.push(',');
        }
    }
    p.push_str("\n};\n");
    p
}

fn dim_char(dim: u8) -> char {
    match dim {
        0 => 'x',
        1 => 'y',
        2 => 'z',
        _ => 'x',
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn build_simple_add_kernel() -> KernelIR {
        let mut b = KirBuilder::new("test_add");
        let a_ptr = b.add_param(
            "a",
            KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let b_ptr = b.add_param(
            "b",
            KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let out_ptr = b.add_param(
            "out",
            KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let len = b.add_param("len", KirType::U32, AddressSpace::Local);

        let entry = b.new_block();
        let body = b.new_block();
        let exit = b.new_block();

        b.set_block(entry);
        let tid = b.new_var();
        b.emit(KirOp::GlobalId(tid, 0));
        let in_bounds = b.new_var();
        b.emit(KirOp::Cmp(in_bounds, tid, len, CmpOp::Lt));
        b.terminate(KirTerminator::CondBranch(in_bounds, body.into(), exit.into()));

        b.set_block(body);
        let a_addr = b.new_typed_var(KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global));
        b.emit(KirOp::PtrOffset(a_addr, a_ptr, tid));
        let a_val = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Load(a_val, a_addr, AddressSpace::Global));
        let b_addr = b.new_typed_var(KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global));
        b.emit(KirOp::PtrOffset(b_addr, b_ptr, tid));
        let b_val = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Load(b_val, b_addr, AddressSpace::Global));
        let sum = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Add(sum, a_val, b_val));
        let out_addr = b.new_typed_var(KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global));
        b.emit(KirOp::PtrOffset(out_addr, out_ptr, tid));
        b.emit(KirOp::Store(out_addr, sum, AddressSpace::Global));
        b.terminate(KirTerminator::Branch(exit.into()));

        b.set_block(exit);
        b.terminate(KirTerminator::Return);

        b.set_workgroup_size([256, 1, 1]);
        b.finalize()
    }

    #[test]
    fn test_simple_add_ptx() {
        let ir = build_simple_add_kernel();
        let ptx_bytes = lower_kir_to_ptx(&ir);
        let ptx = String::from_utf8_lossy(&ptx_bytes[..ptx_bytes.len() - 1]); // exclude null

        assert!(ptx.contains(".version 7.0"));
        assert!(ptx.contains(".target sm_70"));
        assert!(ptx.contains(".visible .entry test_add"));
        assert!(ptx.contains("add.f32"));
        assert!(ptx.contains("ld.global.f32"));
        assert!(ptx.contains("st.global.f32"));
        assert!(ptx.contains("ret;"));
    }

    #[test]
    fn test_ptx_thread_indexing() {
        // GlobalId must emit mul.lo.u32 + add.u32, NOT mad.lo.u32
        let mut b = KirBuilder::new("test_indexing");
        let entry = b.new_block();
        b.set_block(entry);
        let tid = b.new_var();
        b.emit(KirOp::GlobalId(tid, 0));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();

        let ptx_bytes = lower_kir_to_ptx(&ir);
        let ptx = String::from_utf8_lossy(&ptx_bytes[..ptx_bytes.len() - 1]);

        assert!(ptx.contains("mul.lo.u32"), "GlobalId must use mul.lo.u32");
        assert!(ptx.contains("add.u32"), "GlobalId must use add.u32");
        assert!(
            !ptx.contains("mad.lo.u32"),
            "GlobalId must NOT use mad.lo.u32 (INVALID_PTX on ISA 7.0)"
        );
    }

    #[test]
    fn test_ptx_shared_memory_declaration() {
        let mut b = KirBuilder::new("test_shared");
        b.set_shared_mem(1024);
        let entry = b.new_block();
        b.set_block(entry);
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();

        let ptx_bytes = lower_kir_to_ptx(&ir);
        let ptx = String::from_utf8_lossy(&ptx_bytes[..ptx_bytes.len() - 1]);

        assert!(ptx.contains(".shared .align 4 .b8 shared_mem[1024]"));
    }

    /// Roadmap A2 step 9: the grammar mask's fragment, byte for byte as
    /// `cfie_grammar_ptx` printed it by hand — wrapped at 24 initializers,
    /// the last without a comma.
    #[test]
    fn a_global_byte_array_prints_the_initialized_directive() {
        assert_eq!(global_byte_array("m", &[32, 0]), ".global .align 1 .b8 m[2] = {\n    32, 0\n};\n");
        let bytes: Vec<u8> = (0..30).map(|i| (i * 9) as u8).collect();
        let text = global_byte_array("nsl_mask", &bytes);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], ".global .align 1 .b8 nsl_mask[30] = {");
        assert_eq!(lines[1].matches(',').count(), GLOBAL_BYTES_PER_LINE);
        assert_eq!(lines[2], "    216, 225, 234, 243, 252, 5");
        assert_eq!(lines[3], "};");
        assert_eq!(lines.len(), 4);
        // Worst case stays under the 132-column line.
        let dense = global_byte_array("d", &[255; 100]);
        assert!(dense.lines().all(|l| l.len() <= 132), "{dense}");
    }

    #[test]
    #[should_panic(expected = "at least one byte")]
    fn an_empty_global_byte_array_is_refused() {
        let _ = global_byte_array("m", &[]);
    }

    #[test]
    #[should_panic(expected = "not a PTX identifier")]
    fn a_global_byte_array_needs_an_identifier() {
        let _ = global_byte_array("9lives", &[1]);
    }

    /// Roadmap A2 step 9: a kernel whose shared memory is a region layout
    /// declares the block its `SharedRegion` addresses are offsets into —
    /// static at the layout's padded size, dynamic as an `extern` block
    /// sized at launch — aligned to the strictest region.
    #[test]
    fn a_region_layout_declares_the_block_its_regions_live_in() {
        let layout = |dynamic| SmemLayout {
            regions: vec![
                SmemRegion { name: "a".into(), bytes: 12, align: 4, elem: KirType::F32 },
                SmemRegion { name: "b".into(), bytes: 64, align: 16, elem: KirType::F16 },
            ],
            dynamic,
        };
        let print = |dynamic| {
            let mut b = KirBuilder::new("test_regions");
            b.set_smem_layout(layout(dynamic));
            let entry = b.new_block();
            b.set_block(entry);
            let p = b.new_typed_var(KirType::Ptr(Box::new(KirType::F16), AddressSpace::Shared));
            b.emit(KirOp::SharedRegion { dst: p, region: 1 });
            b.terminate(KirTerminator::Return);
            let ir = b.finalize();
            assert!(crate::kir_verify::verify(&ir).is_ok(), "{:?}", crate::kir_verify::verify(&ir));
            let bytes = lower_kir_to_ptx(&ir);
            String::from_utf8_lossy(&bytes[..bytes.len() - 1]).into_owned()
        };

        // `a` is 12 bytes at 0; `b` rounds up to 16 and runs to 80.
        assert_eq!(layout(false).total_bytes(), Some(80));
        let fixed = print(false);
        assert!(fixed.contains(".shared .align 16 .b8 shared_mem[80];\n"), "{fixed}");
        assert!(fixed.contains("mov.u64 %rd0, shared_mem;\n    add.u64 %rd0, %rd0, 16;"), "{fixed}");
        assert!(!fixed.contains(".extern"), "{fixed}");

        let sized_at_launch = print(true);
        assert!(sized_at_launch.contains(".extern .shared .align 16 .b8 shared_mem[];\n"), "{sized_at_launch}");
        assert!(!sized_at_launch.contains("shared_mem[80]"), "{sized_at_launch}");
    }

    /// A kernel that only returns, with an optional dynamic shared region
    /// and optionally a bf16 conversion.
    fn bare_kernel(name: &str, shared: bool, bf16: bool) -> KernelIR {
        let mut b = KirBuilder::new(name);
        if shared {
            b.set_smem_layout(SmemLayout {
                regions: vec![SmemRegion { name: "t".into(), bytes: 64, align: 4, elem: KirType::F32 }],
                dynamic: true,
            });
        }
        let entry = b.new_block();
        b.set_block(entry);
        if bf16 {
            let f = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Const(f, KirConst { ty: KirType::F32, value: ConstValue::F32(1.0) }));
            let h = b.new_typed_var(KirType::Bf16);
            b.emit(KirOp::Cast(h, f, KirType::Bf16));
        }
        b.terminate(KirTerminator::Return);
        b.finalize()
    }

    fn module_text(irs: &[&KernelIR]) -> String {
        let bytes = lower_kir_module_to_ptx(irs);
        assert_eq!(bytes.last(), Some(&0));
        String::from_utf8(bytes[..bytes.len() - 1].to_vec()).unwrap()
    }

    #[test]
    fn test_module_of_one_kernel_is_that_kernels_ptx() {
        for (shared, bf16) in [(false, false), (true, false), (true, true)] {
            let ir = bare_kernel("one", shared, bf16);
            assert_eq!(lower_kir_module_to_ptx(&[&ir]), lower_kir_to_ptx(&ir));
        }
    }

    #[test]
    fn test_module_of_two_kernels_has_one_header_and_one_shared_block() {
        // Roadmap A2 step 10: the fused linear-CE large-vocab pair. Only the
        // second kernel converts to bf16; the header covers it.
        let a = bare_kernel("kernel_a", true, false);
        let b = bare_kernel("kernel_b", false, true);
        let ptx = module_text(&[&a, &b]);
        assert!(ptx.starts_with(".version 7.8\n.target sm_80\n.address_size 64\n\n"), "{ptx}");
        assert_eq!(ptx.matches(".version").count(), 1);
        assert_eq!(ptx.matches(".extern .shared .align 4 .b8 shared_mem[];").count(), 1);
        let (at_a, at_b) = (ptx.find(".visible .entry kernel_a(").unwrap(), ptx.find(".visible .entry kernel_b(").unwrap());
        assert!(ptx.find("shared_mem[]").unwrap() < at_a && at_a < at_b, "{ptx}");
        // Each entry is exactly what it prints alone, past the header.
        for ir in [&a, &b] {
            let alone = module_text(&[ir]);
            let entry = &alone[alone.find(".visible .entry ").unwrap()..];
            assert!(ptx.contains(entry), "{ptx}");
        }
        // Two kernels with the same shared block share its declaration.
        let a2 = bare_kernel("kernel_a2", true, false);
        assert_eq!(module_text(&[&a, &a2]).matches("shared_mem[]").count(), 1);
    }

    #[test]
    #[should_panic(expected = "declare different shared blocks")]
    fn test_module_refuses_two_different_shared_blocks() {
        let a = bare_kernel("kernel_a", true, false);
        let mut b = KirBuilder::new("kernel_b");
        b.set_smem_layout(SmemLayout {
            regions: vec![SmemRegion { name: "u".into(), bytes: 64, align: 16, elem: KirType::F32 }],
            dynamic: true,
        });
        let entry = b.new_block();
        b.set_block(entry);
        b.terminate(KirTerminator::Return);
        let b = b.finalize();
        lower_kir_module_to_ptx(&[&a, &b]);
    }

    #[test]
    fn test_ptx_null_terminated() {
        let mut b = KirBuilder::new("test_null");
        let entry = b.new_block();
        b.set_block(entry);
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();

        let ptx_bytes = lower_kir_to_ptx(&ir);
        assert_eq!(
            *ptx_bytes.last().unwrap(),
            0u8,
            "PTX output must be null-terminated"
        );
    }

    #[test]
    fn test_ptx_barrier() {
        let mut b = KirBuilder::new("test_barrier");
        let entry = b.new_block();
        b.set_block(entry);
        b.emit(KirOp::Barrier);
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();

        let ptx_bytes = lower_kir_to_ptx(&ir);
        let ptx = String::from_utf8_lossy(&ptx_bytes[..ptx_bytes.len() - 1]);

        assert!(ptx.contains("bar.sync 0;"));
    }

    /// GlobalId emits synthetic u32 temporaries at dst+1000 and dst+1001
    /// (to avoid collision with normal VarIds).  These indices are NOT
    /// returned by `extract_var_ids`, so without an explicit fix the
    /// `.reg .u32 %r<N>` declaration is too small and ptxas rejects the PTX
    /// with an "undeclared register" error at `cuModuleLoadData` time.
    #[test]
    fn test_ptx_async_copy_group_lowers_on_sm_80() {
        let mut b = KirBuilder::new("cp");
        let src = b.add_param(
            "src",
            KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global),
            AddressSpace::Global,
        );
        b.set_shared_mem(64);
        let entry = b.new_block();
        b.set_block(entry);
        let smem = b.new_typed_var(KirType::Ptr(Box::new(KirType::F32), AddressSpace::Shared));
        b.emit(KirOp::SharedBase(smem));
        b.emit(KirOp::CpAsync { dst: smem, src, bytes: 16 });
        b.emit(KirOp::CpAsyncCommit);
        b.emit(KirOp::CpAsyncWait { pending: 0 });
        b.emit(KirOp::Barrier);
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        assert_eq!(ir.verify(), Ok(()));
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        assert!(ptx.contains(".target sm_80"), "{ptx}");
        assert!(!ptx.contains(".target sm_70"), "{ptx}");
        assert!(ptx.contains(&format!("    mov.u64 %rd{}, shared_mem;\n", smem)), "{ptx}");
        assert!(
            ptx.contains(&format!("    cp.async.ca.shared.global [%rd{}], [%rd{}], 16;\n", smem, src)),
            "{ptx}"
        );
        assert!(ptx.contains("    cp.async.commit_group;\n"), "{ptx}");
        assert!(ptx.contains("    cp.async.wait_group 0;\n"), "{ptx}");
        assert!(ptx.contains("    bar.sync 0;\n"), "{ptx}");
    }

    #[test]
    fn test_ptx_tensor_core_ops_lower_with_a_packed_register_class() {
        let mut b = KirBuilder::new("mma");
        let out = b.add_param(
            "out",
            KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global),
            AddressSpace::Global,
        );
        b.set_shared_mem(512);
        let entry = b.new_block();
        b.set_block(entry);
        let frag = || KirType::Vec(Box::new(KirType::F16), 2);
        let smem = b.new_typed_var(KirType::Ptr(Box::new(KirType::F16), AddressSpace::Shared));
        b.emit(KirOp::SharedBase(smem));
        let a = [b.new_typed_var(frag()), b.new_typed_var(frag()), b.new_typed_var(frag()), b.new_typed_var(frag())];
        b.emit(KirOp::LdMatrix { dst: a.to_vec(), addr: smem, trans: false });
        let bb = [b.new_typed_var(frag()), b.new_typed_var(frag()), b.new_typed_var(frag()), b.new_typed_var(frag())];
        b.emit(KirOp::LdMatrix { dst: bb.to_vec(), addr: smem, trans: true });
        let mut c = [0; 4];
        for slot in &mut c {
            *slot = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Const(*slot, KirConst { ty: KirType::F32, value: ConstValue::F32(0.0) }));
        }
        let d = [b.new_typed_var(KirType::F32), b.new_typed_var(KirType::F32), b.new_typed_var(KirType::F32), b.new_typed_var(KirType::F32)];
        b.emit(KirOp::Mma { shape: MmaShape::M16N8K16, a_ty: MmaOperandTy::F16, d: d.to_vec(), a: a.to_vec(), b: vec![bb[0], bb[1]], c: c.to_vec() });
        b.emit(KirOp::Store(out, d[0], AddressSpace::Global));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        assert_eq!(ir.verify(), Ok(()));
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let al = crate::regalloc::allocate(&ir);
        let n = |v: VarId| al.name(v);
        assert!(ptx.contains(".target sm_80"), "{ptx}");
        assert!(ptx.contains("    .reg .b32 %v<8>;"), "{ptx}");
        assert!(
            ptx.contains(&format!(
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}, {}, {}, {}}}, [{}];\n",
                n(a[0]), n(a[1]), n(a[2]), n(a[3]), n(smem)
            )),
            "{ptx}"
        );
        assert!(ptx.contains("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"), "{ptx}");
        assert!(
            ptx.contains(&format!(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};\n",
                n(d[0]), n(d[1]), n(d[2]), n(d[3]), n(a[0]), n(a[1]), n(a[2]), n(a[3]), n(bb[0]), n(bb[1]), n(c[0]), n(c[1]), n(c[2]), n(c[3])
            )),
            "{ptx}"
        );
    }

    /// `CvtPack` prints `cvt.rn.<ty>x2.f32 dst, hi, lo`: PTX puts its first
    /// source in the HIGH half, so `hi` must be printed first. Swapping them
    /// would still assemble and silently transpose every fragment pair.
    #[test]
    fn test_ptx_cvt_pack_prints_the_high_half_first() {
        for (ty, token) in [(MmaOperandTy::F16, "f16x2"), (MmaOperandTy::Bf16, "bf16x2")] {
            let mut b = KirBuilder::new("pack");
            let out = b.add_param(
                "out",
                KirType::Ptr(Box::new(ty.fragment_ty()), AddressSpace::Global),
                AddressSpace::Global,
            );
            let entry = b.new_block();
            b.set_block(entry);
            let lo = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Const(lo, KirConst { ty: KirType::F32, value: ConstValue::F32(1.0) }));
            let hi = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Const(hi, KirConst { ty: KirType::F32, value: ConstValue::F32(2.0) }));
            let packed = b.new_typed_var(ty.fragment_ty());
            b.emit(KirOp::CvtPack { dst: packed, hi, lo, ty });
            b.emit(KirOp::Store(out, packed, AddressSpace::Global));
            b.terminate(KirTerminator::Return);
            let ir = b.finalize();
            assert_eq!(ir.verify(), Ok(()));
            assert!(ir.required_features.contains(FeatureSet::TENSOR_CORES));
            assert_eq!(ir.required_features.contains(FeatureSet::BF16_ARITHMETIC), ty == MmaOperandTy::Bf16);
            let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
            let al = crate::regalloc::allocate(&ir);
            let n = |v: VarId| al.name(v);
            assert!(ptx.contains(".target sm_80"), "{ptx}");
            assert!(
                ptx.contains(&format!("    cvt.rn.{token}.f32 {}, {}, {};\n", n(packed), n(hi), n(lo))),
                "{ptx}"
            );
            assert!(ptx.contains(&format!("    st.global.b32 [{}], {};\n", n(out), n(packed))), "{ptx}");
        }
    }

    /// `AtomicMax` lowers to `red.<space>.max.<ty>`, the reduction without
    /// a result, like `AtomicAdd`.
    #[test]
    fn test_ptx_atomic_max_lowers_to_red_max() {
        let mut b = KirBuilder::new("amax");
        let out = b.add_param(
            "out",
            KirType::Ptr(Box::new(KirType::U32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let entry = b.new_block();
        b.set_block(entry);
        let v = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Const(v, KirConst { ty: KirType::U32, value: ConstValue::U32(7) }));
        b.emit(KirOp::AtomicMax(out, v, AddressSpace::Global));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        assert_eq!(ir.verify(), Ok(()));
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let al = crate::regalloc::allocate(&ir);
        assert!(
            ptx.contains(&format!("    red.global.max.u32 [{}], {};\n", al.name(out), al.name(v))),
            "{ptx}"
        );
    }

    #[test]
    fn test_ptx_target_stays_sm_70_without_async_copy() {
        let ir = build_simple_add_kernel();
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        assert!(ptx.contains(".target sm_70"), "{ptx}");
    }

    #[test]
    fn test_ptx_global_id_uses_named_scratch() {
        // Roadmap A2 step 5: `GlobalId` lowers through two named
        // temporaries declared with the classes, not through registers at
        // `dst + 1000` that the declaration count had to be padded for.
        let mut b = KirBuilder::new("test_global_id_regs");
        let entry = b.new_block();
        b.set_block(entry);
        let tid = b.new_var();
        b.emit(KirOp::GlobalId(tid, 0));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        assert!(ptx.contains("    .reg .u32 %r<1>;\n"), "{ptx}");
        assert!(ptx.contains("    .reg .u32 %gid0;\n    .reg .u32 %gid1;\n"), "{ptx}");
        assert!(ptx.contains("    mul.lo.u32 %gid0, %gid0, %gid1;\n    mov.u32 %r0, %tid.x;\n    add.u32 %r0, %gid0, %r0;\n"), "{ptx}");
        assert!(!ptx.contains("%r1000"), "{ptx}");
    }

    /// Build a trivial kernel with a single unary math op `emit(dst, src)`
    /// applied to two fresh f32 vars (src = VarId 0, dst = VarId 1) and
    /// return the emitted PTX text.
    fn ptx_for_unary_op(name: &str, op: fn(VarId, VarId) -> KirOp) -> String {
        let mut b = KirBuilder::new(name);
        let entry = b.new_block();
        b.set_block(entry);
        let src = b.new_typed_var(KirType::F32);
        let dst = b.new_typed_var(KirType::F32);
        b.emit(op(dst, src));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();

        let ptx_bytes = lower_kir_to_ptx(&ir);
        String::from_utf8_lossy(&ptx_bytes[..ptx_bytes.len() - 1]).into_owned()
    }

    /// KirOp::Exp must compute e^x, not 2^x: ex2.approx computes 2^x, so the
    /// input must be pre-scaled by log2(e) = 0f3FB8AA3B.
    #[test]
    fn test_ptx_exp_applies_base_conversion() {
        let ptx = ptx_for_unary_op("test_exp", KirOp::Exp);

        let mul = ptx
            .find("mul.f32 %f1, %f0, 0f3FB8AA3B;")
            .expect("Exp must pre-multiply the input by log2(e) (0f3FB8AA3B)");
        let ex2 = ptx
            .find("ex2.approx.f32 %f1, %f1;")
            .expect("Exp must apply ex2.approx to the pre-scaled value");
        assert!(
            mul < ex2,
            "log2(e) pre-scale must come before ex2.approx:\n{}",
            ptx
        );
        assert!(
            !ptx.contains("ex2.approx.f32 %f1, %f0;"),
            "Exp must not feed the raw input to ex2.approx (that computes 2^x):\n{}",
            ptx
        );
    }

    /// KirOp::Log must compute ln(x), not log2(x): lg2.approx computes
    /// log2(x), so the result must be post-scaled by ln(2) = 0f3F317218.
    #[test]
    fn test_ptx_log_applies_base_conversion() {
        let ptx = ptx_for_unary_op("test_log", KirOp::Log);

        let lg2 = ptx
            .find("lg2.approx.f32 %f1, %f0;")
            .expect("Log must apply lg2.approx to the input");
        let mul = ptx
            .find("mul.f32 %f1, %f1, 0f3F317218;")
            .expect("Log must post-multiply the lg2 result by ln(2) (0f3F317218)");
        assert!(
            lg2 < mul,
            "ln(2) post-scale must come after lg2.approx:\n{}",
            ptx
        );
    }

    /// KirOp::Tanh must emit a real expansion (tanh(x) = 2*sigmoid(2x) - 1,
    /// mirroring the epilogue_fusion.rs sequence), not the old silent
    /// identity `mov.f32 dst, src`.
    #[test]
    fn test_ptx_tanh_emits_expansion_not_identity() {
        let ptx = ptx_for_unary_op("test_tanh", KirOp::Tanh);

        assert!(
            !ptx.contains("mov.f32 %f1, %f0;"),
            "Tanh must not emit a bare mov identity:\n{}",
            ptx
        );
        let expected = [
            "add.f32 %f1, %f0, %f0;",       // 2x
            "neg.f32 %f1, %f1;",            // -2x
            "mul.f32 %f1, %f1, 0f3FB8AA3B;", // -2x * log2(e)
            "ex2.approx.f32 %f1, %f1;",     // exp(-2x)
            "add.f32 %f1, %f1, 0f3F800000;", // 1 + exp(-2x)
            "rcp.approx.f32 %f1, %f1;",     // sigmoid(2x)
            "add.f32 %f1, %f1, %f1;",       // 2*sigmoid(2x)
            "sub.f32 %f1, %f1, 0f3F800000;", // 2*sigmoid(2x) - 1
        ];
        let mut cursor = 0;
        for instr in expected {
            match ptx[cursor..].find(instr) {
                Some(pos) => cursor += pos + instr.len(),
                None => panic!(
                    "Tanh expansion missing (or out of order): `{}`\nPTX:\n{}",
                    instr, ptx
                ),
            }
        }
    }

    /// The unary math expansions read the source register only in their
    /// first instruction, so they must stay correct when dst == src.
    #[test]
    fn test_ptx_unary_math_dst_src_aliasing() {
        let mut b = KirBuilder::new("test_alias");
        let entry = b.new_block();
        b.set_block(entry);
        let x = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Exp(x, x));
        b.emit(KirOp::Tanh(x, x));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();

        let ptx_bytes = lower_kir_to_ptx(&ir);
        let ptx = String::from_utf8_lossy(&ptx_bytes[..ptx_bytes.len() - 1]);

        // Exp(x, x): the log2(e) pre-scale reads %f0 before overwriting it.
        assert!(
            ptx.contains("mul.f32 %f0, %f0, 0f3FB8AA3B;"),
            "aliased Exp must pre-scale in-place:\n{}",
            ptx
        );
        // Tanh(x, x): the doubling reads %f0 twice before overwriting it.
        assert!(
            ptx.contains("add.f32 %f0, %f0, %f0;"),
            "aliased Tanh must double in-place:\n{}",
            ptx
        );
        assert!(
            ptx.contains("sub.f32 %f0, %f0, 0f3F800000;"),
            "aliased Tanh must complete the 2*sigmoid(2x) - 1 expansion:\n{}",
            ptx
        );
    }

    // ── Roadmap A2 step 2: block parameters lower to edge copies ─────

    /// A grid-stride `out[i] = a[i]` copy: the header takes `i`, the entry
    /// edge passes the thread's first index, the back edge `i + stride`.
    fn grid_stride_copy() -> KernelIR {
        let f32_ptr = KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global);
        let mut b = KirBuilder::new("grid_stride_copy");
        let a = b.add_param("a", f32_ptr.clone(), AddressSpace::Global);
        let out = b.add_param("out", f32_ptr.clone(), AddressSpace::Global);
        let n = b.add_param("n", KirType::U32, AddressSpace::Local);
        let entry = b.new_block();
        let header = b.new_block();
        let body = b.new_block();
        let exit = b.new_block();
        let i = b.add_block_param(header, KirType::U32);
        b.set_block(entry);
        let start = b.new_typed_var(KirType::U32);
        b.emit(KirOp::GlobalId(start, 0));
        b.terminate(KirTerminator::Branch(KirEdge::with(header, vec![start])));
        b.set_block(header);
        let more = b.new_typed_var(KirType::Bool);
        b.emit(KirOp::Cmp(more, i, n, CmpOp::Lt));
        b.terminate(KirTerminator::CondBranch(more, body.into(), exit.into()));
        b.set_block(body);
        let src = b.new_typed_var(f32_ptr.clone());
        b.emit(KirOp::PtrOffset(src, a, i));
        let v = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Load(v, src, AddressSpace::Global));
        let dst = b.new_typed_var(f32_ptr);
        b.emit(KirOp::PtrOffset(dst, out, i));
        b.emit(KirOp::Store(dst, v, AddressSpace::Global));
        let bdim = b.new_typed_var(KirType::U32);
        b.emit(KirOp::BlockDim(bdim, 0));
        let gdim = b.new_typed_var(KirType::U32);
        b.emit(KirOp::GridDim(gdim, 0));
        let stride = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Mul(stride, bdim, gdim));
        let next = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Add(next, i, stride));
        b.terminate(KirTerminator::Branch(KirEdge::with(header, vec![next])));
        b.set_block(exit);
        b.terminate(KirTerminator::Return);
        b.finalize()
    }

    #[test]
    fn a_loop_edge_copies_its_argument_into_the_parameter_register() {
        let ir = grid_stride_copy();
        assert_eq!(ir.verify(), Ok(()));
        let i = ir.blocks[1].params[0].id;
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let al = crate::regalloc::allocate(&ir);
        let n = |v: VarId| al.name(v);
        // Entry edge: the first index moves into the parameter, then the jump.
        let start = crate::kir_verify::op_dst(&ir.blocks[0].ops[0]).unwrap();
        assert!(ptx.contains(&format!("    mov.u32 {}, {};\n    bra BB1;\n", n(i), n(start))), "{ptx}");
        // Back edge: the next index moves into the same register.
        let next = ir.blocks[2].ops.iter().rev().find_map(crate::kir_verify::op_dst).unwrap();
        assert!(ptx.contains(&format!("    mov.u32 {}, {};\n    bra BB1;\n", n(i), n(next))), "{ptx}");
        // Arg-less conditional edges keep the two-line form.
        let more = crate::kir_verify::op_dst(&ir.blocks[1].ops[0]).unwrap();
        assert!(ptx.contains(&format!("    @{} bra BB2;\n    bra BB3;\n", n(more))), "{ptx}");
        // The scratch class is declared once; the u32 class holds i, start,
        // n, bdim, gdim, stride, next at their densest.
        assert_eq!(ptx.matches(".reg .u32 %edge_r;").count(), 1, "{ptx}");
        assert!(ptx.contains(".reg .u32 %r<"), "{ptx}");
        assert_eq!(al.pressure().of(crate::regalloc::RegClass::P), 1);
    }

    #[test]
    fn a_swap_on_an_edge_goes_through_the_scratch_register() {
        // header(p0, p1) with a back edge passing (p1, p0): a two-cycle.
        let mut b = KirBuilder::new("swap");
        let flag = b.add_param("flag", KirType::Bool, AddressSpace::Local);
        let entry = b.new_block();
        let header = b.new_block();
        let exit = b.new_block();
        let p0 = b.add_block_param(header, KirType::F32);
        let p1 = b.add_block_param(header, KirType::F32);
        b.set_block(entry);
        let x = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Const(x, KirConst { ty: KirType::F32, value: ConstValue::F32(1.0) }));
        let y = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Const(y, KirConst { ty: KirType::F32, value: ConstValue::F32(2.0) }));
        b.terminate(KirTerminator::Branch(KirEdge::with(header, vec![x, y])));
        b.set_block(header);
        b.terminate(KirTerminator::CondBranch(
            flag,
            KirEdge::with(header, vec![p1, p0]),
            exit.into(),
        ));
        b.set_block(exit);
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        assert_eq!(ir.verify(), Ok(()));
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let al = crate::regalloc::allocate(&ir);
        let (f, r0, r1) = (al.name(flag), al.name(p0), al.name(p1));
        // The copy-carrying back edge goes through a trampoline printed
        // after the last block; the branch itself is a plain pair.
        let branch = format!("    @{f} bra BB1_t;\n    bra BB2;\n");
        let trampoline = format!(
            "BB1_t:\n    mov.f32 %edge_f, {r0};\n    mov.f32 {r0}, {r1};\n    mov.f32 {r1}, %edge_f;\n    bra BB1;\n"
        );
        assert!(ptx.contains(&branch) && ptx.contains(&trampoline), "{ptx}");
        assert!(ptx.find(&trampoline) > ptx.find("BB2:"), "the trampoline follows the last block\n{ptx}");
    }

    #[test]
    fn a_chain_on_an_edge_writes_the_read_register_last() {
        // header(p0, p1) with an edge passing (v, p0): p1 <- p0 must run
        // before p0 <- v.
        let mut b = KirBuilder::new("chain");
        let entry = b.new_block();
        let header = b.new_block();
        let p0 = b.add_block_param(header, KirType::U32);
        let p1 = b.add_block_param(header, KirType::U32);
        b.set_block(entry);
        let v = b.new_typed_var(KirType::U32);
        b.emit(KirOp::ThreadId(v, 0));
        b.terminate(KirTerminator::Branch(KirEdge::with(header, vec![v, p0])));
        b.set_block(header);
        b.terminate(KirTerminator::Return);
        let mut ir = b.finalize();
        // Not verifiable (the entry reads p0 before the header defines it);
        // the sequencing is what is under test.
        ir.var_types.insert(p0, KirType::U32);
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let al = crate::regalloc::allocate(&ir);
        let (r0, r1, rv) = (al.name(p0), al.name(p1), al.name(v));
        let expected = format!("    mov.u32 {r1}, {r0};\n    mov.u32 {r0}, {rv};\n    bra BB1;\n");
        assert!(ptx.contains(&expected), "{ptx}");
    }

    #[test]
    fn kernels_without_block_params_declare_no_scratch() {
        let ir = grid_stride_copy();
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        assert!(ptx.contains("%edge_"));
        let mut b = KirBuilder::new("plain");
        let e = b.new_block();
        b.set_block(e);
        b.terminate(KirTerminator::Return);
        let ptx = String::from_utf8(lower_kir_to_ptx(&b.finalize())).unwrap();
        assert!(!ptx.contains("%edge_"), "{ptx}");
    }

    // ── Roadmap A2 step 4: the scalar ISA ────────────────────────────

    /// Build a one-block kernel and print it; returns the text and the
    /// allocation so expectations name registers the way the printer does.
    fn ptx_of(build: impl FnOnce(&mut KirBuilder)) -> (String, crate::regalloc::Allocation) {
        let mut b = KirBuilder::new("isa");
        let e = b.new_block();
        b.set_block(e);
        build(&mut b);
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        (String::from_utf8(lower_kir_to_ptx(&ir)).unwrap(), crate::regalloc::allocate(&ir))
    }

    fn u32_const(b: &mut KirBuilder, v: u32) -> VarId {
        let d = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Const(d, KirConst { ty: KirType::U32, value: ConstValue::U32(v) }));
        d
    }

    fn f32_const(b: &mut KirBuilder, v: f32) -> VarId {
        let d = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Const(d, KirConst { ty: KirType::F32, value: ConstValue::F32(v) }));
        d
    }

    #[test]
    fn bitwise_and_shift_ops_print_their_class() {
        let mut ids = Vec::new();
        let (ptx, al) = ptx_of(|b| {
            let x = u32_const(b, 6);
            let y = u32_const(b, 3);
            let a = b.new_typed_var(KirType::U32);
            b.emit(KirOp::And(a, x, y));
            let o = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Or(o, x, y));
            let xo = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Xor(xo, x, y));
            let n = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Not(n, x));
            let l = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Shl(l, x, y));
            let r = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Shr(r, x, y));
            let m = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Rem(m, x, y));
            let mn = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Min(mn, x, y));
            let mx = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Max(mx, x, y));
            // 64-bit and signed shapes.
            let w = b.new_typed_var(KirType::U64);
            b.emit(KirOp::Const(w, KirConst { ty: KirType::U64, value: ConstValue::U64(9) }));
            let ws = b.new_typed_var(KirType::U64);
            b.emit(KirOp::Shl(ws, w, y));
            let wa = b.new_typed_var(KirType::U64);
            b.emit(KirOp::And(wa, w, w));
            let i = b.new_typed_var(KirType::I32);
            b.emit(KirOp::Const(i, KirConst { ty: KirType::I32, value: ConstValue::I32(-8) }));
            let ia = b.new_typed_var(KirType::I32);
            b.emit(KirOp::Shr(ia, i, y));
            ids = vec![x, y, a, o, xo, n, l, r, m, mn, mx, w, ws, wa, i, ia];
        });
        let n = |k: usize| al.name(ids[k]);
        let (x, y) = (n(0), n(1));
        for expected in [
            format!("and.b32 {}, {x}, {y};", n(2)),
            format!("or.b32 {}, {x}, {y};", n(3)),
            format!("xor.b32 {}, {x}, {y};", n(4)),
            format!("not.b32 {}, {x};", n(5)),
            format!("shl.b32 {}, {x}, {y};", n(6)),
            format!("shr.u32 {}, {x}, {y};", n(7)),
            format!("rem.u32 {}, {x}, {y};", n(8)),
            format!("min.u32 {}, {x}, {y};", n(9)),
            format!("max.u32 {}, {x}, {y};", n(10)),
            format!("shl.b64 {}, {}, {y};", n(12), n(11)),
            format!("and.b64 {}, {}, {};", n(13), n(11), n(11)),
            format!("shr.s32 {}, {}, {y};", n(15), n(14)),
        ] {
            assert!(ptx.contains(&expected), "missing `{expected}` in\n{ptx}");
        }
        assert!(n(11).starts_with("%rd") && n(14).starts_with("%r") && !n(14).starts_with("%rd"));
    }

    #[test]
    fn bool_bitwise_ops_use_the_predicate_class() {
        let mut ids = (0, 0, 0);
        let (ptx, al) = ptx_of(|b| {
            let x = u32_const(b, 1);
            let p = b.new_typed_var(KirType::Bool);
            b.emit(KirOp::Cmp(p, x, x, CmpOp::Eq));
            let q = b.new_typed_var(KirType::Bool);
            b.emit(KirOp::Not(q, p));
            let r = b.new_typed_var(KirType::Bool);
            b.emit(KirOp::And(r, p, q));
            ids = (p, q, r);
        });
        let (p, q, r) = (al.name(ids.0), al.name(ids.1), al.name(ids.2));
        assert!(p.starts_with("%p"), "{p}");
        assert!(ptx.contains(&format!("not.pred {q}, {p};")), "{ptx}");
        assert!(ptx.contains(&format!("and.pred {r}, {p}, {q};")), "{ptx}");
        assert!(ptx.contains("    .reg .pred %p<3>;"), "{ptx}");
    }

    #[test]
    fn rcp_rsqrt_and_exp2_pick_the_float_forms() {
        let mut ids = Vec::new();
        let (ptx, al) = ptx_of(|b| {
            let x = f32_const(b, 4.0);
            let r = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Rcp(r, x));
            let q = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Rsqrt(q, x));
            let d = b.new_typed_var(KirType::F64);
            b.emit(KirOp::Const(d, KirConst { ty: KirType::F64, value: ConstValue::F64(4.0) }));
            let rd = b.new_typed_var(KirType::F64);
            b.emit(KirOp::Rcp(rd, d));
            let mn = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Min(mn, x, x));
            let e2 = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Exp2(e2, x));
            let l2 = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Log2(l2, x));
            ids = vec![x, r, q, d, rd, mn, e2, l2];
        });
        let n = |k: usize| al.name(ids[k]);
        assert!(ptx.contains(&format!("rcp.approx.f32 {}, {};", n(1), n(0))), "{ptx}");
        assert!(ptx.contains(&format!("rsqrt.approx.f32 {}, {};", n(2), n(0))), "{ptx}");
        assert!(ptx.contains(&format!("rcp.rn.f64 {}, {};", n(4), n(3))), "{ptx}");
        assert!(ptx.contains(&format!("min.f32 {}, {}, {};", n(5), n(0), n(0))), "{ptx}");
        // Exp2 is the bare instruction: no log2(e) pre-scale, unlike Exp.
        assert!(ptx.contains(&format!("ex2.approx.f32 {}, {};", n(6), n(0))), "{ptx}");
        assert!(!ptx.contains("0f3FB8AA3B"), "{ptx}");
        // Log2 likewise: no ln(2) post-scale, unlike Log.
        assert!(ptx.contains(&format!("lg2.approx.f32 {}, {};", n(7), n(0))), "{ptx}");
        assert!(!ptx.contains("0f3F317218"), "{ptx}");
        assert!(n(3).starts_with("%fd"));
    }

    #[test]
    fn casts_carry_the_rounding_ptx_requires() {
        let mut ids = Vec::new();
        let (ptx, al) = ptx_of(|b| {
            let f = f32_const(b, 1.5);
            let h = b.new_typed_var(KirType::F16);
            b.emit(KirOp::Cast(h, f, KirType::F16));
            let bf = b.new_typed_var(KirType::Bf16);
            b.emit(KirOp::Cast(bf, f, KirType::Bf16));
            let back = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Cast(back, bf, KirType::F32));
            let i = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Cast(i, f, KirType::U32));
            let g = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Cast(g, i, KirType::F32));
            let w = b.new_typed_var(KirType::U64);
            b.emit(KirOp::Cast(w, i, KirType::U64));
            let d = b.new_typed_var(KirType::F64);
            b.emit(KirOp::Cast(d, f, KirType::F64));
            let fl = b.new_typed_var(KirType::I32);
            b.emit(KirOp::CastRounded { dst: fl, src: f, ty: KirType::I32, mode: RoundMode::Rm });
            let z = b.new_typed_var(KirType::F16);
            b.emit(KirOp::CastRounded { dst: z, src: f, ty: KirType::F16, mode: RoundMode::Rz });
            ids = vec![f, h, bf, back, i, g, w, d, fl, z];
        });
        let n = |k: usize| al.name(ids[k]);
        let f = n(0);
        for expected in [
            ".version 7.8".to_string(),
            ".target sm_80".to_string(),
            ".reg .b16 %h<".to_string(),
            format!("cvt.rn.f16.f32 {}, {f};", n(1)),
            format!("cvt.rn.bf16.f32 {}, {f};", n(2)),
            format!("cvt.f32.bf16 {}, {};", n(3), n(2)),
            format!("cvt.rzi.u32.f32 {}, {f};", n(4)),
            format!("cvt.rn.f32.u32 {}, {};", n(5), n(4)),
            format!("cvt.u64.u32 {}, {};", n(6), n(4)),
            format!("cvt.f64.f32 {}, {f};", n(7)),
            format!("cvt.rmi.s32.f32 {}, {f};", n(8)),
            format!("cvt.rz.f16.f32 {}, {f};", n(9)),
        ] {
            assert!(ptx.contains(&expected), "missing `{expected}` in\n{ptx}");
        }
    }

    #[test]
    fn sixteen_bit_and_f64_classes_are_declared_up_to_the_highest_register() {
        // Roadmap A2 step 4 gate regression (fixed in the pre-allocator
        // printer, kept as a property here): every register class a kernel
        // uses is declared with a count above the highest index the body
        // names. The step-4 kernel's first bf16 value had VarId 26 and the
        // old printer wrote `.reg .b16 %h<2>`, so ptxas saw an unknown `%h26`.
        let mut names = (0, 0);
        let (ptx, al) = ptx_of(|b| {
            let f = f32_const(b, 1.5);
            for _ in 0..20 {
                let t = b.new_typed_var(KirType::F32);
                b.emit(KirOp::Add(t, f, f));
            }
            let h = b.new_typed_var(KirType::Bf16);
            b.emit(KirOp::Cast(h, f, KirType::Bf16));
            let d = b.new_typed_var(KirType::F64);
            b.emit(KirOp::Cast(d, f, KirType::F64));
            names = (h, d);
        });
        let (h, d) = (al.name(names.0), al.name(names.1));
        assert!(ptx.contains(&format!("cvt.rn.bf16.f32 {h}, ")), "{ptx}");
        assert!(ptx.contains(&format!("cvt.f64.f32 {d}, ")), "{ptx}");
        for (decl, prefix) in [(".reg .b16 %h<", "%h"), (".reg .f64 %fd<", "%fd")] {
            let at = ptx.find(decl).unwrap_or_else(|| panic!("no `{decl}` in\n{ptx}")) + decl.len();
            let declared: u32 = ptx[at..].split('>').next().unwrap().parse().unwrap();
            let body = &ptx[ptx.find("\n\n").unwrap()..];
            let highest = body
                .match_indices(prefix)
                .filter_map(|(i, _)| {
                    let digits: String = body[i + prefix.len()..]
                        .chars()
                        .take_while(|c| c.is_ascii_digit())
                        .collect();
                    digits.parse::<u32>().ok()
                })
                .max()
                .unwrap_or_else(|| panic!("no `{prefix}` register used in\n{ptx}"));
            assert!(highest < declared, "`{prefix}{highest}` used but only {declared} declared:\n{ptx}");
        }
    }

    #[test]
    fn a_kernel_without_bf16_keeps_version_7_0() {
        let (ptx, _) = ptx_of(|b| {
            let f = f32_const(b, 1.5);
            let h = b.new_typed_var(KirType::F16);
            b.emit(KirOp::Cast(h, f, KirType::F16));
        });
        assert!(ptx.contains(".version 7.0\n.target sm_70"), "{ptx}");
    }

    #[test]
    fn sixteen_bit_values_move_through_memory_as_b16() {
        let bf16_ptr = KirType::Ptr(Box::new(KirType::Bf16), AddressSpace::Global);
        let mut b = KirBuilder::new("b16");
        let p = b.add_param("p", bf16_ptr, AddressSpace::Global);
        let e = b.new_block();
        b.set_block(e);
        let v = b.new_typed_var(KirType::Bf16);
        b.emit(KirOp::Load(v, p, AddressSpace::Global));
        b.emit(KirOp::Store(p, v, AddressSpace::Global));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        assert_eq!(ir.verify(), Ok(()));
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let al = crate::regalloc::allocate(&ir);
        let (pr, vr) = (al.name(p), al.name(v));
        assert!(ptx.contains(&format!("ld.global.b16 {vr}, [{pr}];")), "{ptx}");
        assert!(ptx.contains(&format!("st.global.b16 [{pr}], {vr};")), "{ptx}");
        assert!(ptx.contains("    .reg .b16 %h<1>;"), "{ptx}");
    }

    #[test]
    fn vector_loads_and_stores_print_the_brace_list() {
        let f32_ptr = KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global);
        let mut b = KirBuilder::new("vec");
        let p = b.add_param("p", f32_ptr, AddressSpace::Global);
        let e = b.new_block();
        b.set_block(e);
        let d: Vec<VarId> = (0..4).map(|_| b.new_typed_var(KirType::F32)).collect();
        b.emit(KirOp::LoadVec { dsts: d.clone(), ptr: p, space: AddressSpace::Global });
        b.emit(KirOp::StoreVec { ptr: p, vals: vec![d[1], d[0]], space: AddressSpace::Global });
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        assert_eq!(ir.verify(), Ok(()));
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let al = crate::regalloc::allocate(&ir);
        let n = |v: VarId| al.name(v);
        assert!(
            ptx.contains(&format!("ld.global.v4.f32 {{{}, {}, {}, {}}}, [{}];", n(d[0]), n(d[1]), n(d[2]), n(d[3]), n(p))),
            "{ptx}"
        );
        assert!(ptx.contains(&format!("st.global.v2.f32 [{}], {{{}, {}}};", n(p), n(d[1]), n(d[0]))), "{ptx}");
    }

    #[test]
    fn shuffle_modes_votes_and_lane_ids() {
        let mut ids = Vec::new();
        let (ptx, al) = ptx_of(|b| {
            let x = u32_const(b, 7);
            let one = u32_const(b, 1);
            ids.push(x);
            ids.push(one);
            for (mode, width) in [
                (ShuffleMode::Down, 32),
                (ShuffleMode::Up, 32),
                (ShuffleMode::Xor, 32),
                (ShuffleMode::Idx, 32),
                (ShuffleMode::Down, 16),
            ] {
                let d = b.new_typed_var(KirType::U32);
                b.emit(KirOp::WarpShuffle { dst: d, val: x, lane: one, mode, width });
                ids.push(d);
            }
            let p = b.new_typed_var(KirType::Bool);
            b.emit(KirOp::Cmp(p, x, one, CmpOp::Gt));
            let any = b.new_typed_var(KirType::Bool);
            b.emit(KirOp::Vote { dst: any, pred: p, mode: VoteMode::Any });
            let all = b.new_typed_var(KirType::Bool);
            b.emit(KirOp::Vote { dst: all, pred: p, mode: VoteMode::All });
            let bits = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Vote { dst: bits, pred: p, mode: VoteMode::Ballot });
            let lane = b.new_typed_var(KirType::U32);
            b.emit(KirOp::LaneId(lane));
            let warp = b.new_typed_var(KirType::U32);
            b.emit(KirOp::WarpId(warp));
            ids.extend([p, any, all, bits, lane, warp]);
        });
        let n = |k: usize| al.name(ids[k]);
        let (x, one, p) = (n(0), n(1), n(7));
        for expected in [
            format!("shfl.sync.down.b32 {}, {x}, {one}, 0x1f, 0xffffffff;", n(2)),
            format!("shfl.sync.up.b32 {}, {x}, {one}, 0x0, 0xffffffff;", n(3)),
            format!("shfl.sync.bfly.b32 {}, {x}, {one}, 0x1f, 0xffffffff;", n(4)),
            format!("shfl.sync.idx.b32 {}, {x}, {one}, 0x1f, 0xffffffff;", n(5)),
            format!("shfl.sync.down.b32 {}, {x}, {one}, 0x101f, 0xffffffff;", n(6)),
            format!("vote.sync.any.pred {}, {p}, 0xffffffff;", n(8)),
            format!("vote.sync.all.pred {}, {p}, 0xffffffff;", n(9)),
            format!("vote.sync.ballot.b32 {}, {p}, 0xffffffff;", n(10)),
            format!("mov.u32 {}, %laneid;", n(11)),
            format!("mov.u32 {}, %warpid;", n(12)),
        ] {
            assert!(ptx.contains(&expected), "missing `{expected}` in\n{ptx}");
        }
    }

    #[test]
    fn a_predicated_store_is_guarded_and_a_bool_select_uses_the_scratch_predicate() {
        let f32_ptr = KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global);
        let mut b = KirBuilder::new("pred");
        let p = b.add_param("p", f32_ptr, AddressSpace::Global);
        let e = b.new_block();
        b.set_block(e);
        let x = u32_const(&mut b, 1);
        let c = b.new_typed_var(KirType::Bool);
        b.emit(KirOp::Cmp(c, x, x, CmpOp::Eq));
        let v = f32_const(&mut b, 2.0);
        b.emit(KirOp::Predicated {
            pred: c,
            negate: false,
            op: Box::new(KirOp::Store(p, v, AddressSpace::Global)),
        });
        b.emit(KirOp::Predicated {
            pred: c,
            negate: true,
            op: Box::new(KirOp::AtomicAdd(p, v, AddressSpace::Global)),
        });
        let d = b.new_typed_var(KirType::Bool);
        let nc = b.new_typed_var(KirType::Bool);
        b.emit(KirOp::Not(nc, c));
        b.emit(KirOp::Select(d, c, nc, c));
        let s = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Select(s, c, v, v));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        assert_eq!(ir.verify(), Ok(()), "{:?}", ir.verify());
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let al = crate::regalloc::allocate(&ir);
        let n = |v: VarId| al.name(v);
        let (pc, pp, pv, pd, pnc, ps) = (n(c), n(p), n(v), n(d), n(nc), n(s));
        assert!(ptx.contains(&format!("    @{pc} st.global.f32 [{pp}], {pv};")), "{ptx}");
        assert!(ptx.contains(&format!("    @!{pc} red.global.add.f32 [{pp}], {pv};")), "{ptx}");
        assert!(ptx.contains(".reg .pred %edge_p;"), "{ptx}");
        assert!(
            ptx.contains(&format!("and.pred %edge_p, {pc}, {pnc};\n    not.pred {pd}, {pc};\n    and.pred {pd}, {pd}, {pc};\n    or.pred {pd}, {pd}, %edge_p;")),
            "{ptx}"
        );
        assert!(ptx.contains(&format!("selp.f32 {ps}, {pv}, {pv}, {pc};")), "{ptx}");
    }

    // ── Roadmap A2 step 5: the allocator ─────────────────────────────

    /// `.maxntid` / `.minnctapersm` / `.maxnreg` are part of the entry's
    /// declaration: PTX puts them between the parameter list and the body,
    /// and `ptxas` rejects them inside it outright ("Parsing error near
    /// '.maxntid'").
    ///
    /// Asserted as the grammar rule — every directive lies before the
    /// entry's opening brace — rather than as a text match, so it holds
    /// whatever the allocator numbers the registers and whichever subset
    /// of the three a kernel sets.
    #[test]
    fn the_entry_directives_precede_the_body() {
        for (bounds, regs) in [
            (Some((256u32, None)), None),
            (Some((128, Some(4))), Some(32u32)),
            (None, Some(40)),
        ] {
            let f32_ptr = KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global);
            let mut b = KirBuilder::new("attrs");
            let p = b.add_param("p", f32_ptr, AddressSpace::Global);
            if let Some((t, m)) = bounds {
                b.set_launch_bounds(t, m);
            }
            if let Some(n) = regs {
                b.set_max_registers(n);
            }
            let e = b.new_block();
            b.set_block(e);
            let v = f32_const(&mut b, 1.0);
            b.emit(KirOp::Store(p, v, AddressSpace::Global));
            b.terminate(KirTerminator::Return);
            let ptx = String::from_utf8(lower_kir_to_ptx(&b.finalize())).unwrap();

            let entry = ptx.find(".visible .entry").expect("an entry");
            let brace = ptx[entry..].find('{').expect("an opening brace") + entry;
            for directive in [".maxntid", ".minnctapersm", ".maxnreg"] {
                if let Some(at) = ptx.find(directive) {
                    assert!(
                        at < brace,
                        "{directive} must precede the entry body, not sit inside it:\n{ptx}"
                    );
                }
            }
            // And the ones that were asked for are actually printed.
            assert_eq!(ptx.contains(".maxntid"), bounds.is_some(), "{ptx}");
            assert_eq!(
                ptx.contains(".minnctapersm"),
                matches!(bounds, Some((_, Some(_)))),
                "{ptx}"
            );
            assert_eq!(ptx.contains(".maxnreg"), regs.is_some(), "{ptx}");
        }
    }

    #[test]
    fn declarations_are_the_allocated_counts_and_attributes_print() {
        let f32_ptr = KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global);
        let mut b = KirBuilder::new("dense");
        let p = b.add_param("p", f32_ptr, AddressSpace::Global);
        b.set_launch_bounds(256, Some(2));
        b.set_max_registers(64);
        let e = b.new_block();
        b.set_block(e);
        // Ten f32 values, each dead after the next one is made: two
        // registers suffice.
        let mut prev = f32_const(&mut b, 1.0);
        for _ in 0..9 {
            let next = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Neg(next, prev));
            prev = next;
        }
        b.emit(KirOp::Store(p, prev, AddressSpace::Global));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        assert_eq!(ir.verify(), Ok(()));
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        // The three directives belong to the entry *declaration*, between
        // the parameter list and the opening brace. Printed inside the
        // body they are a `ptxas` syntax error, which is how they shipped
        // until the cast kernels reached a `ptxas` gate — this assertion
        // pinned the invalid form.
        assert!(
            ptx.contains(")\n.maxntid 256, 1, 1\n.minnctapersm 2\n.maxnreg 64\n{\n    .reg .u64 %rd<1>;\n    .reg .f32 %f<2>;\n\n"),
            "{ptx}"
        );
        assert!(!ptx.contains(".reg .u32"), "{ptx}");
        assert!(!ptx.contains(".reg .pred"), "{ptx}");
        let pressure = ir.register_pressure();
        assert_eq!(pressure.of(crate::regalloc::RegClass::F), 2);
        assert_eq!(pressure.of(crate::regalloc::RegClass::Rd), 1);
        assert_eq!(pressure.of(crate::regalloc::RegClass::R), 0);
    }

    #[test]
    fn a_value_printed_in_a_foreign_class_gets_a_register_past_the_count() {
        // `rename_registers` on its own: v0 is an f32, but the text names
        // it as a `%r`; the pass invents `%r` index `count(R)` for it.
        let mut b = KirBuilder::new("t");
        let e = b.new_block();
        b.set_block(e);
        let x = f32_const(&mut b, 1.0);
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        let al = crate::regalloc::allocate(&ir);
        let (text, extra) = rename_registers(&format!("    mov.b32 %r{x}, %f{x};\n    mov.u32 %r7, %tid.x; %edge_r %gid0\n"), &al);
        assert_eq!(text, "    mov.b32 %r0, %f0;\n    mov.u32 %r1, %tid.x; %edge_r %gid0\n");
        assert_eq!(extra[0], 2);
    }

    /// Roadmap A2 step 3: `mul.lo` and a bare `div` are the integer
    /// spellings; a float multiply has no `.lo` and a float division
    /// carries `.rn`.
    #[test]
    fn float_mul_and_div_spell_as_ptx() {
        let mut b = KirBuilder::new("fmuldiv");
        let entry = b.new_block();
        b.set_block(entry);
        let x = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Const(x, KirConst { ty: KirType::F32, value: ConstValue::F32(2.0) }));
        let m = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Mul(m, x, x));
        let d = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Div(d, m, x));
        let i = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Const(i, KirConst { ty: KirType::U32, value: ConstValue::U32(3) }));
        let im = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Mul(im, i, i));
        let id = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Div(id, im, i));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let alloc = crate::regalloc::allocate(&ir);
        assert!(ptx.contains(&format!("mul.f32 {}, {}, {};", alloc.name(m), alloc.name(x), alloc.name(x))), "{ptx}");
        assert!(ptx.contains(&format!("div.rn.f32 {}, {}, {};", alloc.name(d), alloc.name(m), alloc.name(x))), "{ptx}");
        assert!(ptx.contains(&format!("mul.lo.u32 {}, {}, {};", alloc.name(im), alloc.name(i), alloc.name(i))), "{ptx}");
        assert!(ptx.contains(&format!("div.u32 {}, {}, {};", alloc.name(id), alloc.name(im), alloc.name(i))), "{ptx}");
        assert!(!ptx.contains("mul.lo.f32") && !ptx.contains("div.f32 "), "{ptx}");
    }

    /// The explicitly rounded forms print `.rn`, for f32 and f64, and the
    /// bare forms stay bare: the modifier is what stops ptxas contracting a
    /// multiply and the add that reads it into one `fma`.
    #[test]
    fn rounded_arithmetic_spells_rn() {
        for (ty, value, suffix) in [
            (KirType::F32, ConstValue::F32(2.0), "f32"),
            (KirType::F64, ConstValue::F64(2.0), "f64"),
        ] {
            let mut b = KirBuilder::new("rn");
            let entry = b.new_block();
            b.set_block(entry);
            let x = b.new_typed_var(ty.clone());
            b.emit(KirOp::Const(x, KirConst { ty: ty.clone(), value }));
            let m = b.new_typed_var(ty.clone());
            b.emit(KirOp::MulRn(m, x, x));
            let a = b.new_typed_var(ty.clone());
            b.emit(KirOp::AddRn(a, m, x));
            let s = b.new_typed_var(ty.clone());
            b.emit(KirOp::SubRn(s, a, m));
            let bare = b.new_typed_var(ty);
            b.emit(KirOp::Add(bare, s, x));
            b.terminate(KirTerminator::Return);
            let ir = b.finalize();
            crate::kir_verify::verify(&ir).expect("verifies");
            let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
            let al = crate::regalloc::allocate(&ir);
            let n = |v| al.name(v);
            assert!(ptx.contains(&format!("mul.rn.{suffix} {}, {}, {};", n(m), n(x), n(x))), "{ptx}");
            assert!(ptx.contains(&format!("add.rn.{suffix} {}, {}, {};", n(a), n(m), n(x))), "{ptx}");
            assert!(ptx.contains(&format!("sub.rn.{suffix} {}, {}, {};", n(s), n(a), n(m))), "{ptx}");
            assert!(ptx.contains(&format!("add.{suffix} {}, {}, {};", n(bare), n(s), n(x))), "{ptx}");
        }
    }
    /// `DivApprox` prints `div.approx.f32`; the IEEE `Div` stays `div.rn`.
    #[test]
    fn approximate_division_spells_div_approx() {
        let mut b = KirBuilder::new("divapprox");
        let entry = b.new_block();
        b.set_block(entry);
        let x = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Const(x, KirConst { ty: KirType::F32, value: ConstValue::F32(3.0) }));
        let q = b.new_typed_var(KirType::F32);
        b.emit(KirOp::DivApprox(q, x, x));
        let r = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Div(r, q, x));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        crate::kir_verify::verify(&ir).expect("verifies");
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let al = crate::regalloc::allocate(&ir);
        assert!(ptx.contains(&format!("div.approx.f32 {}, {}, {};", al.name(q), al.name(x), al.name(x))), "{ptx}");
        assert!(ptx.contains(&format!("div.rn.f32 {}, {}, {};", al.name(r), al.name(q), al.name(x))), "{ptx}");
    }

    /// `Bitcast` keeps the bits: `mov.b32` between `F32` and `U32`, `mov.b64`
    /// between `F64` and `U64`. A `U16` loads and stores as `.u16` through a
    /// 32-bit `%r` register and widens with `cvt.u32.u16`.
    #[test]
    fn bitcast_and_u16_spell_the_bf16_bit_path() {
        let mut b = KirBuilder::new("bits");
        let p = b.add_param("p", KirType::Ptr(Box::new(KirType::U16), AddressSpace::Global), AddressSpace::Global);
        let entry = b.new_block();
        b.set_block(entry);
        let h = b.new_typed_var(KirType::U16);
        b.emit(KirOp::Load(h, p, AddressSpace::Global));
        let w = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Cast(w, h, KirType::U32));
        let f = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Bitcast(f, w));
        let back = b.new_typed_var(KirType::U32);
        b.emit(KirOp::Bitcast(back, f));
        let d = b.new_typed_var(KirType::F64);
        b.emit(KirOp::Const(d, KirConst { ty: KirType::F64, value: ConstValue::F64(2.0) }));
        let dbits = b.new_typed_var(KirType::U64);
        b.emit(KirOp::Bitcast(dbits, d));
        let narrow = b.new_typed_var(KirType::U16);
        b.emit(KirOp::Cast(narrow, back, KirType::U16));
        b.emit(KirOp::Store(p, narrow, AddressSpace::Global));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        crate::kir_verify::verify(&ir).expect("verifies");
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let al = crate::regalloc::allocate(&ir);
        let n = |v| al.name(v);
        for want in [
            format!("ld.global.u16 {}, [", n(h)),
            format!("cvt.u32.u16 {}, {};", n(w), n(h)),
            format!("mov.b32 {}, {};", n(f), n(w)),
            format!("mov.b32 {}, {};", n(back), n(f)),
            format!("mov.b64 {}, {};", n(dbits), n(d)),
            format!("cvt.u16.u32 {}, {};", n(narrow), n(back)),
            format!("], {};", n(narrow)),
        ] {
            assert!(ptx.contains(&want), "{want}\n{ptx}");
        }
        assert!(n(h).starts_with("%r") && n(f).starts_with("%f") && n(dbits).starts_with("%rd"), "{ptx}");
        assert!(ptx.contains("st.global.u16 ["), "{ptx}");
    }

    /// Every register a kernel READS must be one the kernel DEFINES.
    ///
    /// This is the property both of the bugs below violated, and it is
    /// checked structurally rather than by matching text: collect the
    /// destination of every instruction that writes a register, then walk
    /// the operands and assert each was written, was a `ld.param`
    /// destination, or is one of the printer's own scratch names.
    fn assert_no_undefined_registers(ptx: &str) {
        use std::collections::HashSet;
        let mut defined: HashSet<String> = HashSet::new();
        // The printer's own scratch and the special registers.
        for r in ["%gid0", "%gid1", "%edge_r", "%edge_rd", "%edge_f", "%edge_fd",
                  "%edge_h", "%edge_p", "%edge_v"] {
            defined.insert(r.to_string());
        }
        let mut used: Vec<(String, String)> = Vec::new();
        for line in ptx.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('.') || line.ends_with(':') {
                continue;
            }
            let regs: Vec<String> = line
                .split(|c: char| !(c.is_alphanumeric() || c == '%' || c == '_'))
                .filter(|t| t.starts_with('%') && !t.starts_with("%tid") && !t.starts_with("%ctaid")
                            && !t.starts_with("%ntid") && !t.starts_with("%nctaid")
                            && !t.starts_with("%laneid") && !t.starts_with("%warpid"))
                .map(|t| t.to_string())
                .collect();
            if regs.is_empty() {
                continue;
            }
            // `st.*` and `@%p bra` read their first register; everything else
            // writes its first and reads the rest.
            let writes_first = !line.starts_with("st.") && !line.starts_with('@')
                && !line.starts_with("bra") && !line.starts_with("ret");
            for (i, r) in regs.iter().enumerate() {
                if writes_first && i == 0 {
                    defined.insert(r.clone());
                } else {
                    used.push((r.clone(), line.to_string()));
                }
            }
        }
        for (r, line) in used {
            assert!(
                defined.contains(&r),
                "PTX reads {r}, which nothing defines:\n    {line}\n--- full ---\n{ptx}"
            );
        }
    }

    /// A `u64` scalar parameter must load into the 64-bit register file.
    /// It used to fall to the `_` catch-all and load with `ld.param.u32`
    /// into `%r{id}`, while every use read `%rd{id}`.
    #[test]
    fn a_u64_parameter_loads_into_the_64_bit_file() {
        let mut b = KirBuilder::new("u64_param");
        let n = b.add_param("numel", KirType::U64, AddressSpace::Local);
        let e = b.new_block();
        b.set_block(e);
        let p = b.new_typed_var(KirType::Bool);
        b.emit(KirOp::Cmp(p, n, n, CmpOp::Ge));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let _ = n;
        assert!(
            ptx.contains("ld.param.u64") && ptx.contains("[param_numel]"),
            "a .u64 param must load with ld.param.u64; got:\n{ptx}"
        );
        assert!(
            !ptx.contains("ld.param.u32 %r0, [param_numel];"),
            "a .u64 param must not load with ld.param.u32; got:\n{ptx}"
        );
        assert_no_undefined_registers(&ptx);
    }

    /// `PtrOffset` with a 64-bit index must read the index from the 64-bit
    /// file. It used to emit `cvt.u64.u32 %rdN, %rK` unconditionally, and
    /// `%rK` did not exist when the index was a `u64` — which is exactly
    /// what a grid-stride induction variable is.
    #[test]
    fn ptr_offset_accepts_a_64_bit_index() {
        let mut b = KirBuilder::new("u64_index");
        let base = b.add_param(
            "src",
            KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let e = b.new_block();
        b.set_block(e);
        let idx = b.new_typed_var(KirType::U64);
        b.emit(KirOp::Const(idx, KirConst { ty: KirType::U64, value: ConstValue::U64(7) }));
        let addr = b.new_typed_var(KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global));
        b.emit(KirOp::PtrOffset(addr, base, idx));
        let v = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Load(v, addr, AddressSpace::Global));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let _ = (addr, idx);
        // The register numbers below are the ALLOCATOR's, not VarIds, so the
        // check is on the mnemonic: a 64-bit index is copied, never widened.
        assert!(
            !ptx.contains("cvt.u64.u32"),
            "a 64-bit index must not be widened from the 32-bit file; got:\n{ptx}"
        );
        assert!(
            ptx.contains("mul.lo.u64"),
            "the offset must still be scaled by the element size; got:\n{ptx}"
        );
        assert_no_undefined_registers(&ptx);
    }

    /// A 32-bit index still widens, so the fix did not trade one file for
    /// the other.
    #[test]
    fn ptr_offset_still_widens_a_32_bit_index() {
        let mut b = KirBuilder::new("u32_index");
        let base = b.add_param(
            "src",
            KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let e = b.new_block();
        b.set_block(e);
        let idx = b.new_typed_var(KirType::U32);
        b.emit(KirOp::GlobalId(idx, 0));
        let addr = b.new_typed_var(KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global));
        b.emit(KirOp::PtrOffset(addr, base, idx));
        let v = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Load(v, addr, AddressSpace::Global));
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        let _ = (addr, idx);
        assert!(
            ptx.contains("cvt.u64.u32"),
            "a 32-bit index must still widen; got:\n{ptx}"
        );
        assert_no_undefined_registers(&ptx);
    }

    #[test]
    fn cp_async_zfill_emits_cg_for_16b_and_ca_for_8b() {
        let mut b = KirBuilder::new("cp_async_zfill_test");
        let src = b.add_param(
            "src",
            KirType::Ptr(Box::new(KirType::Bf16), AddressSpace::Global),
            AddressSpace::Global,
        );
        let sz = b.add_param("sz", KirType::U32, AddressSpace::Local);
        b.set_smem_layout(SmemLayout {
            regions: vec![SmemRegion {
                name: "tile".into(),
                bytes: 64,
                align: 16,
                elem: MmaOperandTy::Bf16.fragment_ty(),
            }],
            dynamic: false,
        });
        let e = b.new_block();
        b.set_block(e);
        let smem = b.new_typed_var(KirType::Ptr(
            Box::new(MmaOperandTy::Bf16.fragment_ty()),
            AddressSpace::Shared,
        ));
        b.emit(KirOp::SharedRegion { dst: smem, region: 0 });
        b.emit(KirOp::CpAsyncZfill { dst: smem, src, bytes: 16, src_size: sz });
        b.emit(KirOp::CpAsyncZfill { dst: smem, src, bytes: 8, src_size: sz });
        b.emit(KirOp::CpAsyncCommit);
        b.emit(KirOp::CpAsyncWait { pending: 0 });
        b.terminate(KirTerminator::Return);
        let ir = b.finalize();
        assert_eq!(ir.verify(), Ok(()));
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        assert!(ptx.contains(".target sm_80"), "{ptx}");
        assert!(ptx.contains("cp.async.cg.shared.global"), "{ptx}");
        assert!(ptx.contains("cp.async.ca.shared.global"), "{ptx}");
        assert_no_undefined_registers(&ptx);
    }

    #[test]
    fn fp8_pack_e5m2_and_unpack_ops_emit_ptx81_sm89() {
        let mut b = KirBuilder::new("fp8_pack_unpack_test");
        let in_f = b.add_param(
            "in_f",
            KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let out_u = b.add_param(
            "out_u",
            KirType::Ptr(Box::new(KirType::U32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let out_f = b.add_param(
            "out_f",
            KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global),
            AddressSpace::Global,
        );
        let e = b.new_block();
        b.set_block(e);
        let mut vals = [0; 4];
        for (i, slot) in vals.iter_mut().enumerate() {
            let idx = b.new_typed_var(KirType::U32);
            b.emit(KirOp::Const(idx, KirConst { ty: KirType::U32, value: ConstValue::U32(i as u32) }));
            let p = b.new_typed_var(KirType::Ptr(Box::new(KirType::F32), AddressSpace::Global));
            b.emit(KirOp::PtrOffset(p, in_f, idx));
            let v = b.new_typed_var(KirType::F32);
            b.emit(KirOp::Load(v, p, AddressSpace::Global));
            *slot = v;
        }
        let p_e5 = b.new_typed_var(KirType::U32);
        b.emit(KirOp::PackE5m2x4 { dst: p_e5, vals });
        b.emit(KirOp::Store(out_u, p_e5, AddressSpace::Global));

        let u4_0 = b.new_typed_var(KirType::F32);
        let u4_1 = b.new_typed_var(KirType::F32);
        b.emit(KirOp::UnpackE4m3x2 { dst: [u4_0, u4_1], src: p_e5 });
        let u5_0 = b.new_typed_var(KirType::F32);
        let u5_1 = b.new_typed_var(KirType::F32);
        b.emit(KirOp::UnpackE5m2x2 { dst: [u5_0, u5_1], src: p_e5 });
        let s0 = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Add(s0, u4_0, u4_1));
        let s1 = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Add(s1, u5_0, u5_1));
        let sum = b.new_typed_var(KirType::F32);
        b.emit(KirOp::Add(sum, s0, s1));
        b.emit(KirOp::Store(out_f, sum, AddressSpace::Global));
        b.terminate(KirTerminator::Return);

        let ir = b.finalize();
        assert_eq!(ir.verify(), Ok(()));
        assert!(ir.required_features.contains(FeatureSet::FP8_CONVERT));
        let ptx = String::from_utf8(lower_kir_to_ptx(&ir)).unwrap();
        assert!(ptx.contains(".version 8.1\n.target sm_89"), "{ptx}");
        assert!(ptx.contains("cvt.rn.satfinite.e5m2x2.f32"), "{ptx}");
        assert!(ptx.contains("cvt.rn.f16x2.e4m3x2"), "{ptx}");
        assert!(ptx.contains("cvt.rn.f16x2.e5m2x2"), "{ptx}");
        assert_no_undefined_registers(&ptx);
    }

}
