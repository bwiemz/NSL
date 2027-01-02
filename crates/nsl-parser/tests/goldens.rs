//! Golden-file parser tests.
//!
//! Every `tests/parse/*.nsl` is lexed and parsed, and the outcome — the
//! lexer's and parser's diagnostics first, then the AST — is rendered to
//! text and compared against `tests/parse/<stem>.ast.snap` with insta.
//! A fixture whose stem starts with `err_` is expected to produce at least
//! one error and the harness checks that it does, so a golden of "no
//! diagnostics" can never be accepted for one by mistake; every other
//! fixture must parse clean.
//!
//! The AST text is the `Debug` form of the module with the three things
//! that would make it unreadable or non-deterministic rewritten:
//! `NodeId`s (a process-global counter, so they depend on which tests ran
//! first) are dropped, interned `Symbol`s are resolved to their names,
//! and spans are printed as `line:col-line:col`. Nothing else is filtered,
//! so a golden pins every field the parser fills in.
//!
//! To add a fixture, drop the `.nsl` file in `tests/parse/` and run the
//! test once: insta writes `<stem>.ast.snap.new` beside it. Review the
//! rendering, then rename it to `.ast.snap` (or use `cargo insta review`).
//! A changed golden shows up as a diff in the PR, which is the point.

use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use nsl_errors::{Diagnostic, FileId, Level, Span};
use nsl_lexer::Interner;
use regex::Regex;

/// `tests/parse/` in this crate — fixtures and their goldens live together.
fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("parse")
}

/// Every `*.nsl` under [`fixture_dir`], sorted so failures list stably.
fn fixtures() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = fs::read_dir(fixture_dir())
        .expect("tests/parse/ exists")
        .map(|e| e.expect("readable entry").path())
        .filter(|p| p.extension().is_some_and(|e| e == "nsl"))
        .collect();
    out.sort();
    out
}

/// Lex + parse one fixture and render diagnostics followed by the AST.
fn render(source: &str) -> Rendered {
    let mut interner = Interner::new();
    let (tokens, lex_diags) = nsl_lexer::tokenize(source, FileId(0), &mut interner);
    let parsed = nsl_parser::parse(&tokens, &mut interner);

    let lines = LineIndex::new(source);
    let mut out = String::new();

    let total = lex_diags.len() + parsed.diagnostics.len();
    let errors = lex_diags
        .iter()
        .chain(&parsed.diagnostics)
        .filter(|d| d.level == Level::Error)
        .count();
    if total == 0 {
        out.push_str("diagnostics: none\n");
    } else {
        out.push_str(&format!("diagnostics: {total}\n"));
        for d in &lex_diags {
            out.push_str(&render_diagnostic("lex", d, &lines));
        }
        for d in &parsed.diagnostics {
            out.push_str(&render_diagnostic("parse", d, &lines));
        }
    }

    out.push_str("\nast:\n");
    out.push_str(&readable_debug(
        &expand_debug_module(&parsed.module),
        &interner,
        &lines,
    ));
    Rendered { text: out, errors }
}

#[allow(dead_code)]
fn expand_debug_module(module: &nsl_ast::Module) -> String {
    use nsl_ast::block::{CalibrationConfig, DatatypeMethodKind, QuantDtype, QuantGranularity};
    use nsl_ast::decl::ModelMember as AstModelMember;
    use nsl_ast::operator::{AssignOp, BinOp, UnaryOp};
    use nsl_ast::{AstArena, ExprId, PatternId, Span, StmtId, SubscriptId, Symbol, TypeExprId};

    #[derive(Debug)]
    struct Module {
        stmts: Vec<Stmt>,
        span: Span,
    }
    #[derive(Debug)]
    struct Stmt {
        kind: StmtKind,
        span: Span,
    }
    #[derive(Debug)]
    struct Block {
        stmts: Vec<Stmt>,
        span: Span,
    }
    #[derive(Debug)]
    enum StmtKind {
        Decorated { decorators: Vec<Decorator>, stmt: Box<Stmt> },
        VarDecl { is_const: bool, pattern: Pattern, type_ann: Option<TypeExpr>, value: Option<Expr> },
        Assign { target: Expr, op: AssignOp, value: Expr },
        FnDef(FnDef),
        ModelDef(ModelDef),
        StructDef(StructDef),
        EnumDef(EnumDef),
        TrainBlock(TrainBlock),
        DistillBlock(DistillBlock),
        QuantBlock(QuantBlock),
        KernelDef(KernelDef),
        DatasetDef(DatasetDef),
        DatatypeDef(DatatypeDef),
        ServeBlock(ServeBlock),
        GradBlock(GradBlock),
        If { condition: Expr, then_block: Block, elif_clauses: Vec<(Expr, Block)>, else_block: Option<Block> },
        For { pattern: Pattern, iterable: Expr, body: Block },
        While { condition: Expr, body: Block },
        WhileLet { pattern: Pattern, expr: Expr, body: Block },
        Match { subject: Expr, arms: Vec<MatchArm> },
        Return(Option<Expr>),
        Break,
        Continue,
        Import(ImportStmt),
        FromImport(FromImportStmt),
        Expr(Expr),
    }
    #[derive(Debug)]
    struct Expr {
        kind: ExprKind,
        span: Span,
    }
    #[derive(Debug)]
    enum ExprKind {
        IntLiteral(i64),
        FloatLiteral(f64),
        StringLiteral(String),
        FString(Vec<FStringPart>),
        BoolLiteral(bool),
        NoneLiteral,
        ListLiteral(Vec<Expr>),
        TupleLiteral(Vec<Expr>),
        DictLiteral(Vec<(Expr, Expr)>),
        ListComp { element: Box<Expr>, generators: Vec<CompGenerator> },
        Ident(Symbol),
        SelfRef,
        BinaryOp { left: Box<Expr>, op: BinOp, right: Box<Expr> },
        UnaryOp { op: UnaryOp, operand: Box<Expr> },
        Pipe { left: Box<Expr>, right: Box<Expr> },
        MemberAccess { object: Box<Expr>, member: Symbol },
        Subscript { object: Box<Expr>, index: Box<SubscriptKind> },
        Call { callee: Box<Expr>, args: Vec<Arg> },
        Lambda { params: Vec<LambdaParam>, body: Box<Expr> },
        IfExpr { condition: Box<Expr>, then_expr: Box<Expr>, else_expr: Box<Expr> },
        BlockExpr(Block),
        Range { start: Option<Box<Expr>>, end: Option<Box<Expr>>, inclusive: bool },
        Paren(Box<Expr>),
        TryPropagate(Box<Expr>),
        Catch { expr: Box<Expr>, arms: Vec<CatchArm> },
        Coalesce { lhs: Box<Expr>, rhs: Box<Expr> },
        Error,
    }
    #[derive(Debug)]
    struct CatchArm { pattern: Pattern, body: Expr, span: Span }
    #[derive(Debug)]
    enum FStringPart { Text(String), Expr(Expr), Spec(String) }
    #[derive(Debug)]
    enum SubscriptKind { Index(Expr), Slice { lower: Option<Expr>, upper: Option<Expr>, step: Option<Expr> }, MultiDim(Vec<SubscriptKind>) }
    #[derive(Debug)]
    struct Arg { name: Option<Symbol>, value: Expr, span: Span }
    #[derive(Debug)]
    struct LambdaParam { name: Symbol, type_ann: Option<TypeExpr>, span: Span }
    #[derive(Debug)]
    struct CompGenerator { pattern: Pattern, iterable: Expr, conditions: Vec<Expr> }
    #[derive(Debug)]
    struct MatchArm { pattern: Pattern, guard: Option<Expr>, body: Block, span: Span }
    #[derive(Debug)]
    struct Pattern { kind: PatternKind, span: Span }
    #[derive(Debug)]
    enum PatternKind {
        Ident(Symbol), Wildcard, Literal(Box<Expr>), Tuple(Vec<Pattern>), List(Vec<Pattern>),
        Constructor { path: Vec<Symbol>, args: Vec<Pattern> }, Rest(Option<Symbol>), Or(Vec<Pattern>),
    }
    #[derive(Debug)]
    struct TypeExpr { kind: TypeExprKind, span: Span }
    #[derive(Debug)]
    enum TypeExprKind {
        Named(Symbol), Generic { name: Symbol, args: Vec<TypeExpr> },
        Tensor { shape: Vec<DimExpr>, dtype: Symbol, device: Option<DeviceExpr> },
        Tuple(Vec<TypeExpr>), Function { params: Vec<TypeExpr>, ret: Box<TypeExpr> },
        FixedArray { element_type: Box<TypeExpr>, size: i64 }, Borrow(Box<TypeExpr>), Wildcard,
    }
    #[derive(Debug)]
    enum DimExpr { Concrete(i64), Symbolic(Symbol), Named { name: Symbol, value: DimValue }, Bounded { name: Symbol, upper_bound: i64 }, Wildcard }
    #[derive(Debug)]
    enum DimValue { Int(i64) }
    #[derive(Debug)]
    enum DeviceExpr { Cpu, Cuda(Option<Box<Expr>>), Metal, Rocm(Option<Box<Expr>>), Npu(Symbol) }
    #[derive(Debug)]
    struct FnDef { name: Symbol, params: Vec<Param>, return_type: Option<TypeExpr>, body: Block, span: Span }
    #[derive(Debug)]
    struct Param { name: Symbol, type_ann: Option<TypeExpr>, default: Option<Expr>, is_variadic: bool, span: Span }
    #[derive(Debug)]
    struct ModelDef { name: Symbol, params: Vec<Param>, members: Vec<ModelMember>, span: Span }
    #[derive(Debug)]
    enum ModelMember { LayerDecl { name: Symbol, type_ann: TypeExpr, init: Option<Expr>, decorators: Vec<Decorator>, span: Span }, Method(FnDef, Vec<Decorator>) }
    #[derive(Debug)]
    struct StructDef { name: Symbol, fields: Vec<StructField>, span: Span }
    #[derive(Debug)]
    struct StructField { name: Symbol, type_ann: TypeExpr, default: Option<Expr>, span: Span }
    #[derive(Debug)]
    struct EnumDef { name: Symbol, variants: Vec<EnumVariant>, span: Span }
    #[derive(Debug)]
    struct EnumVariant { name: Symbol, fields: Vec<TypeExpr>, value: Option<Expr>, span: Span }
    #[derive(Debug)]
    struct Decorator { name: Vec<Symbol>, args: Option<Vec<Arg>>, span: Span }
    #[derive(Debug)]
    struct ImportStmt { path: Vec<Symbol>, items: ImportItems, alias: Option<Symbol>, span: Span }
    #[derive(Debug)]
    enum ImportItems { Module, Glob, Named(Vec<ImportItem>) }
    #[derive(Debug)]
    struct ImportItem { name: Symbol, alias: Option<Symbol>, span: Span }
    #[derive(Debug)]
    struct FromImportStmt { module_path: Vec<Symbol>, items: ImportItems, span: Span }
    #[derive(Debug)]
    struct TrainBlock { config: Vec<Arg>, sections: Vec<TrainSection>, span: Span }
    #[derive(Debug)]
    enum TrainSection {
        Data(Vec<Stmt>), Callbacks(Vec<CallbackDef>), Optimizer(Expr), Scheduler(Expr),
        Distribute(Expr), Step { param: Symbol, body: Block }, Eval { param: Symbol, body: Block }, Stmt(Box<Stmt>),
    }
    #[derive(Debug)]
    struct CallbackDef { name: Symbol, params: Vec<Param>, body: Block, span: Span }
    #[derive(Debug)]
    struct DistillBlock { config: Vec<Arg>, sections: Vec<TrainSection>, loss: Vec<Arg>, span: Span }
    #[derive(Debug)]
    struct GradBlock { outputs: Option<Pattern>, targets: Expr, body: Block, span: Span }
    #[derive(Debug)]
    struct QuantBlock { name: Symbol, source: Symbol, default_dtype: Option<QuantDtype>, default_granularity: Option<QuantGranularity>, exclude: Vec<String>, calibration: Option<CalibrationConfig>, span: Span }
    #[derive(Debug)]
    struct KernelDef { name: Symbol, params: Vec<Param>, return_type: Option<TypeExpr>, body: Block, decorators: Vec<Decorator>, span: Span }
    #[derive(Debug)]
    struct KeyValueEntry { key: Symbol, value: Expr, span: Span }
    #[derive(Debug)]
    struct DatasetDef { name: Symbol, source: Expr, body: Vec<KeyValueEntry>, span: Span }
    #[derive(Debug)]
    struct DatatypeDef { name: Symbol, bits: Option<u8>, block_size: Option<u32>, methods: Vec<DatatypeMethod>, span: Span }
    #[derive(Debug)]
    struct DatatypeMethod { kind: DatatypeMethodKind, params: Vec<Param>, return_type: Option<TypeExpr>, body: Vec<Stmt>, span: Span }
    #[derive(Debug)]
    struct ServeBlock { name: Symbol, config: Vec<ServeConfigEntry>, sub_blocks: Vec<ServeSubBlock>, endpoints: Vec<EndpointDef>, span: Span }
    #[derive(Debug)]
    struct ServeConfigEntry { key: Symbol, type_ann: Option<TypeExpr>, value: Expr, span: Span }
    #[derive(Debug)]
    struct ServeSubBlock { key: Symbol, entries: Vec<ServeConfigEntry>, span: Span }
    #[derive(Debug)]
    struct EndpointDef { name: Symbol, params: Vec<Param>, return_type: Option<TypeExpr>, body: Block, span: Span }

    fn ex_expr(a: &AstArena, id: ExprId) -> Expr {
        let kind = match *a.expr_kind(id) {
            nsl_ast::expr::ExprKind::IntLiteral(v) => ExprKind::IntLiteral(v),
            nsl_ast::expr::ExprKind::FloatLiteral(v) => ExprKind::FloatLiteral(v),
            nsl_ast::expr::ExprKind::StringLiteral(s) => ExprKind::StringLiteral(a.str(s).to_owned()),
            nsl_ast::expr::ExprKind::FString(parts) => ExprKind::FString(
                a.fstring_parts(parts).iter().map(|p| match *p {
                    nsl_ast::expr::FStringPart::Text(t) => FStringPart::Text(a.str(t).to_owned()),
                    nsl_ast::expr::FStringPart::Expr(e) => FStringPart::Expr(ex_expr(a, e)),
                    nsl_ast::expr::FStringPart::Spec(s) => FStringPart::Spec(a.str(s).to_owned()),
                }).collect()
            ),
            nsl_ast::expr::ExprKind::BoolLiteral(b) => ExprKind::BoolLiteral(b),
            nsl_ast::expr::ExprKind::NoneLiteral => ExprKind::NoneLiteral,
            nsl_ast::expr::ExprKind::ListLiteral(xs) => ExprKind::ListLiteral(a.exprs(xs).iter().map(|&e| ex_expr(a, e)).collect()),
            nsl_ast::expr::ExprKind::TupleLiteral(xs) => ExprKind::TupleLiteral(a.exprs(xs).iter().map(|&e| ex_expr(a, e)).collect()),
            nsl_ast::expr::ExprKind::DictLiteral(ps) => ExprKind::DictLiteral(a.pair_exprs(ps).iter().map(|&(k, v)| (ex_expr(a, k), ex_expr(a, v))).collect()),
            nsl_ast::expr::ExprKind::ListComp { element, generators } => ExprKind::ListComp {
                element: Box::new(ex_expr(a, element)),
                generators: a.comp_gens(generators).iter().map(|g| CompGenerator {
                    pattern: ex_pat(a, g.pattern),
                    iterable: ex_expr(a, g.iterable),
                    conditions: a.exprs(g.conditions).iter().map(|&c| ex_expr(a, c)).collect(),
                }).collect(),
            },
            nsl_ast::expr::ExprKind::Ident(s) => ExprKind::Ident(s),
            nsl_ast::expr::ExprKind::SelfRef => ExprKind::SelfRef,
            nsl_ast::expr::ExprKind::BinaryOp { left, op, right } => ExprKind::BinaryOp { left: Box::new(ex_expr(a, left)), op, right: Box::new(ex_expr(a, right)) },
            nsl_ast::expr::ExprKind::UnaryOp { op, operand } => ExprKind::UnaryOp { op, operand: Box::new(ex_expr(a, operand)) },
            nsl_ast::expr::ExprKind::Pipe { left, right } => ExprKind::Pipe { left: Box::new(ex_expr(a, left)), right: Box::new(ex_expr(a, right)) },
            nsl_ast::expr::ExprKind::MemberAccess { object, member } => ExprKind::MemberAccess { object: Box::new(ex_expr(a, object)), member },
            nsl_ast::expr::ExprKind::Subscript { object, index } => ExprKind::Subscript { object: Box::new(ex_expr(a, object)), index: Box::new(ex_sub(a, index)) },
            nsl_ast::expr::ExprKind::Call { callee, args } => ExprKind::Call { callee: Box::new(ex_expr(a, callee)), args: ex_args(a, args) },
            nsl_ast::expr::ExprKind::Lambda { params, body } => ExprKind::Lambda {
                params: a.lambda_params(params).iter().map(|p| LambdaParam { name: p.name, type_ann: p.type_ann.map(|t| ex_ty(a, t)), span: p.span }).collect(),
                body: Box::new(ex_expr(a, body)),
            },
            nsl_ast::expr::ExprKind::IfExpr { condition, then_expr, else_expr } => ExprKind::IfExpr { condition: Box::new(ex_expr(a, condition)), then_expr: Box::new(ex_expr(a, then_expr)), else_expr: Box::new(ex_expr(a, else_expr)) },
            nsl_ast::expr::ExprKind::BlockExpr(b) => ExprKind::BlockExpr(ex_block(a, b)),
            nsl_ast::expr::ExprKind::Range { start, end, inclusive } => ExprKind::Range { start: start.map(|e| Box::new(ex_expr(a, e))), end: end.map(|e| Box::new(ex_expr(a, e))), inclusive },
            nsl_ast::expr::ExprKind::Paren(e) => ExprKind::Paren(Box::new(ex_expr(a, e))),
            nsl_ast::expr::ExprKind::TryPropagate(e) => ExprKind::TryPropagate(Box::new(ex_expr(a, e))),
            nsl_ast::expr::ExprKind::Catch { expr, arms } => ExprKind::Catch {
                expr: Box::new(ex_expr(a, expr)),
                arms: a.catch_arms(arms).iter().map(|arm| CatchArm { pattern: ex_pat(a, arm.pattern), body: ex_expr(a, arm.body), span: arm.span }).collect(),
            },
            nsl_ast::expr::ExprKind::Coalesce { lhs, rhs } => ExprKind::Coalesce { lhs: Box::new(ex_expr(a, lhs)), rhs: Box::new(ex_expr(a, rhs)) },
            nsl_ast::expr::ExprKind::Error => ExprKind::Error,
        };
        Expr { kind, span: a.expr_span(id) }
    }
    fn ex_sub(a: &AstArena, id: SubscriptId) -> SubscriptKind {
        match *a.subscript(id) {
            nsl_ast::expr::SubscriptKind::Index(e) => SubscriptKind::Index(ex_expr(a, e)),
            nsl_ast::expr::SubscriptKind::Slice { lower, upper, step } => SubscriptKind::Slice { lower: lower.map(|e| ex_expr(a, e)), upper: upper.map(|e| ex_expr(a, e)), step: step.map(|e| ex_expr(a, e)) },
            nsl_ast::expr::SubscriptKind::MultiDim(ss) => SubscriptKind::MultiDim(a.subscript_slice(ss).iter().map(|&s| ex_sub(a, s)).collect()),
        }
    }
    fn ex_args(a: &AstArena, s: nsl_ast::ArgSlice) -> Vec<Arg> {
        a.args(s).iter().map(|arg| Arg { name: arg.name, value: ex_expr(a, arg.value), span: arg.span }).collect()
    }
    fn ex_pat(a: &AstArena, id: PatternId) -> Pattern {
        let kind = match *a.pattern_kind(id) {
            nsl_ast::pattern::PatternKind::Ident(s) => PatternKind::Ident(s),
            nsl_ast::pattern::PatternKind::Wildcard => PatternKind::Wildcard,
            nsl_ast::pattern::PatternKind::Literal(e) => PatternKind::Literal(Box::new(ex_expr(a, e))),
            nsl_ast::pattern::PatternKind::Tuple(ps) => PatternKind::Tuple(a.patterns(ps).iter().map(|&p| ex_pat(a, p)).collect()),
            nsl_ast::pattern::PatternKind::List(ps) => PatternKind::List(a.patterns(ps).iter().map(|&p| ex_pat(a, p)).collect()),
            nsl_ast::pattern::PatternKind::Constructor { path, args } => PatternKind::Constructor { path: a.symbols(path).to_vec(), args: a.patterns(args).iter().map(|&p| ex_pat(a, p)).collect() },
            nsl_ast::pattern::PatternKind::Rest(s) => PatternKind::Rest(s),
            nsl_ast::pattern::PatternKind::Or(ps) => PatternKind::Or(a.patterns(ps).iter().map(|&p| ex_pat(a, p)).collect()),
        };
        Pattern { kind, span: a.pattern_span(id) }
    }
    fn ex_dims(a: &AstArena, s: nsl_ast::DimSlice) -> Vec<DimExpr> {
        a.dims(s).iter().map(|d| match *d {
            nsl_ast::types::DimExpr::Concrete(n) => DimExpr::Concrete(n),
            nsl_ast::types::DimExpr::Symbolic(s) => DimExpr::Symbolic(s),
            nsl_ast::types::DimExpr::Named { name, value } => DimExpr::Named {
                name,
                value: match value {
                    nsl_ast::types::DimValue::Int(i) => DimValue::Int(i),
                },
            },
            nsl_ast::types::DimExpr::Bounded { name, upper_bound } => DimExpr::Bounded { name, upper_bound },
            nsl_ast::types::DimExpr::Wildcard => DimExpr::Wildcard,
        }).collect()
    }
    fn ex_dev(a: &AstArena, d: nsl_ast::types::DeviceExpr) -> DeviceExpr {
        match d {
            nsl_ast::types::DeviceExpr::Cpu => DeviceExpr::Cpu,
            nsl_ast::types::DeviceExpr::Cuda(e) => DeviceExpr::Cuda(e.map(|e| Box::new(ex_expr(a, e)))),
            nsl_ast::types::DeviceExpr::Metal => DeviceExpr::Metal,
            nsl_ast::types::DeviceExpr::Rocm(e) => DeviceExpr::Rocm(e.map(|e| Box::new(ex_expr(a, e)))),
            nsl_ast::types::DeviceExpr::Npu(s) => DeviceExpr::Npu(s),
        }
    }
    fn ex_ty(a: &AstArena, id: TypeExprId) -> TypeExpr {
        let kind = match *a.type_kind(id) {
            nsl_ast::types::TypeExprKind::Named(s) => TypeExprKind::Named(s),
            nsl_ast::types::TypeExprKind::Generic { name, args } => TypeExprKind::Generic { name, args: a.types(args).iter().map(|&t| ex_ty(a, t)).collect() },
            nsl_ast::types::TypeExprKind::Tensor { shape, dtype, device } => TypeExprKind::Tensor { shape: ex_dims(a, shape), dtype, device: device.map(|d| ex_dev(a, d)) },
            nsl_ast::types::TypeExprKind::Tuple(ts) => TypeExprKind::Tuple(a.types(ts).iter().map(|&t| ex_ty(a, t)).collect()),
            nsl_ast::types::TypeExprKind::Function { params, ret } => TypeExprKind::Function { params: a.types(params).iter().map(|&t| ex_ty(a, t)).collect(), ret: Box::new(ex_ty(a, ret)) },
            nsl_ast::types::TypeExprKind::FixedArray { element_type, size } => TypeExprKind::FixedArray { element_type: Box::new(ex_ty(a, element_type)), size },
            nsl_ast::types::TypeExprKind::Borrow(t) => TypeExprKind::Borrow(Box::new(ex_ty(a, t))),
            nsl_ast::types::TypeExprKind::Wildcard => TypeExprKind::Wildcard,
        };
        TypeExpr { kind, span: a.type_span(id) }
    }
    fn ex_params(a: &AstArena, s: nsl_ast::ParamSlice) -> Vec<Param> {
        a.params(s).iter().map(|p| Param { name: p.name, type_ann: p.type_ann.map(|t| ex_ty(a, t)), default: p.default.map(|e| ex_expr(a, e)), is_variadic: p.is_variadic, span: p.span }).collect()
    }
    fn ex_decos(a: &AstArena, s: nsl_ast::DecoratorSlice) -> Vec<Decorator> {
        a.decorators(s).iter().map(|d| Decorator { name: a.symbols(d.name).to_vec(), args: d.args.map(|args| ex_args(a, args)), span: d.span }).collect()
    }
    fn ex_fn(a: &AstArena, f: nsl_ast::decl::FnDef) -> FnDef {
        FnDef { name: f.name, params: ex_params(a, f.params), return_type: f.return_type.map(|t| ex_ty(a, t)), body: ex_block(a, f.body), span: f.span }
    }
    fn ex_block(a: &AstArena, b: nsl_ast::stmt::Block) -> Block {
        Block { stmts: a.stmts(b.stmts).iter().map(|&s| ex_stmt(a, s)).collect(), span: b.span }
    }
    fn ex_items(a: &AstArena, i: nsl_ast::decl::ImportItems) -> ImportItems {
        match i {
            nsl_ast::decl::ImportItems::Module => ImportItems::Module,
            nsl_ast::decl::ImportItems::Glob => ImportItems::Glob,
            nsl_ast::decl::ImportItems::Named(ns) => ImportItems::Named(a.import_items(ns).iter().map(|x| ImportItem { name: x.name, alias: x.alias, span: x.span }).collect()),
        }
    }
    fn ex_sections(a: &AstArena, s: nsl_ast::TrainSectionSlice) -> Vec<TrainSection> {
        a.train_sections(s).iter().map(|sec| match *sec {
            nsl_ast::block::TrainSection::Data(ss) => TrainSection::Data(a.stmts(ss).iter().map(|&st| ex_stmt(a, st)).collect()),
            nsl_ast::block::TrainSection::Callbacks(cs) => TrainSection::Callbacks(a.callbacks(cs).iter().map(|c| CallbackDef { name: c.name, params: ex_params(a, c.params), body: ex_block(a, c.body), span: c.span }).collect()),
            nsl_ast::block::TrainSection::Optimizer(e) => TrainSection::Optimizer(ex_expr(a, e)),
            nsl_ast::block::TrainSection::Scheduler(e) => TrainSection::Scheduler(ex_expr(a, e)),
            nsl_ast::block::TrainSection::Distribute(e) => TrainSection::Distribute(ex_expr(a, e)),
            nsl_ast::block::TrainSection::Step { param, body } => TrainSection::Step { param, body: ex_block(a, body) },
            nsl_ast::block::TrainSection::Eval { param, body } => TrainSection::Eval { param, body: ex_block(a, body) },
            nsl_ast::block::TrainSection::Stmt(st) => TrainSection::Stmt(Box::new(ex_stmt(a, st))),
        }).collect()
    }
    fn ex_stmt(a: &AstArena, id: StmtId) -> Stmt {
        let kind = match *a.stmt_kind(id) {
            nsl_ast::stmt::StmtKind::Decorated { decorators, stmt } => StmtKind::Decorated { decorators: ex_decos(a, decorators), stmt: Box::new(ex_stmt(a, stmt)) },
            nsl_ast::stmt::StmtKind::VarDecl { is_const, pattern, type_ann, value } => StmtKind::VarDecl { is_const, pattern: ex_pat(a, pattern), type_ann: type_ann.map(|t| ex_ty(a, t)), value: value.map(|e| ex_expr(a, e)) },
            nsl_ast::stmt::StmtKind::Assign { target, op, value } => StmtKind::Assign { target: ex_expr(a, target), op, value: ex_expr(a, value) },
            nsl_ast::stmt::StmtKind::FnDef(f) => StmtKind::FnDef(ex_fn(a, f)),
            nsl_ast::stmt::StmtKind::ModelDef(m) => StmtKind::ModelDef(ModelDef {
                name: m.name,
                params: ex_params(a, m.params),
                members: a.model_members(m.members).iter().map(|mem| match *mem {
                    AstModelMember::LayerDecl { name, type_ann, init, decorators, span, .. } => ModelMember::LayerDecl { name, type_ann: ex_ty(a, type_ann), init: init.map(|e| ex_expr(a, e)), decorators: ex_decos(a, decorators), span },
                    AstModelMember::Method(f, decos) => ModelMember::Method(ex_fn(a, f), ex_decos(a, decos)),
                }).collect(),
                span: m.span,
            }),
            nsl_ast::stmt::StmtKind::StructDef(s) => StmtKind::StructDef(StructDef {
                name: s.name,
                fields: a.struct_fields(s.fields).iter().map(|f| StructField { name: f.name, type_ann: ex_ty(a, f.type_ann), default: f.default.map(|e| ex_expr(a, e)), span: f.span }).collect(),
                span: s.span,
            }),
            nsl_ast::stmt::StmtKind::EnumDef(e) => StmtKind::EnumDef(EnumDef {
                name: e.name,
                variants: a.enum_variants(e.variants).iter().map(|v| EnumVariant { name: v.name, fields: a.types(v.fields).iter().map(|&t| ex_ty(a, t)).collect(), value: v.value.map(|val| ex_expr(a, val)), span: v.span }).collect(),
                span: e.span,
            }),
            nsl_ast::stmt::StmtKind::TrainBlock(t) => StmtKind::TrainBlock(TrainBlock { config: ex_args(a, t.config), sections: ex_sections(a, t.sections), span: t.span }),
            nsl_ast::stmt::StmtKind::DistillBlock(d) => StmtKind::DistillBlock(DistillBlock { config: ex_args(a, d.config), sections: ex_sections(a, d.sections), loss: ex_args(a, d.loss), span: d.span }),
            nsl_ast::stmt::StmtKind::QuantBlock(q) => StmtKind::QuantBlock(QuantBlock { name: q.name, source: q.source, default_dtype: q.default_dtype, default_granularity: q.default_granularity, exclude: a.strs(q.exclude).iter().map(|&s| a.str(s).to_owned()).collect(), calibration: q.calibration, span: q.span }),
            nsl_ast::stmt::StmtKind::KernelDef(k) => StmtKind::KernelDef(KernelDef { name: k.name, params: ex_params(a, k.params), return_type: k.return_type.map(|t| ex_ty(a, t)), body: ex_block(a, k.body), decorators: ex_decos(a, k.decorators), span: k.span }),
            nsl_ast::stmt::StmtKind::DatasetDef(d) => StmtKind::DatasetDef(DatasetDef { name: d.name, source: ex_expr(a, d.source), body: a.kvs(d.body).iter().map(|kv| KeyValueEntry { key: kv.key, value: ex_expr(a, kv.value), span: kv.span }).collect(), span: d.span }),
            nsl_ast::stmt::StmtKind::DatatypeDef(dt) => StmtKind::DatatypeDef(DatatypeDef { name: dt.name, bits: dt.bits, block_size: dt.block_size, methods: a.datatype_methods(dt.methods).iter().map(|m| DatatypeMethod { kind: m.kind, params: ex_params(a, m.params), return_type: m.return_type.map(|t| ex_ty(a, t)), body: a.stmts(m.body).iter().map(|&s| ex_stmt(a, s)).collect(), span: m.span }).collect(), span: dt.span }),
            nsl_ast::stmt::StmtKind::ServeBlock(sb) => StmtKind::ServeBlock(ServeBlock {
                name: sb.name,
                config: a.serve_configs(sb.config).iter().map(|c| ServeConfigEntry { key: c.key, type_ann: c.type_ann.map(|t| ex_ty(a, t)), value: ex_expr(a, c.value), span: c.span }).collect(),
                sub_blocks: a.serve_sub_blocks(sb.sub_blocks).iter().map(|sub| ServeSubBlock { key: sub.key, entries: a.serve_configs(sub.entries).iter().map(|c| ServeConfigEntry { key: c.key, type_ann: c.type_ann.map(|t| ex_ty(a, t)), value: ex_expr(a, c.value), span: c.span }).collect(), span: sub.span }).collect(),
                endpoints: a.endpoints(sb.endpoints).iter().map(|ep| EndpointDef { name: ep.name, params: ex_params(a, ep.params), return_type: ep.return_type.map(|t| ex_ty(a, t)), body: ex_block(a, ep.body), span: ep.span }).collect(),
                span: sb.span,
            }),
            nsl_ast::stmt::StmtKind::GradBlock(g) => StmtKind::GradBlock(GradBlock { outputs: g.outputs.map(|p| ex_pat(a, p)), targets: ex_expr(a, g.targets), body: ex_block(a, g.body), span: g.span }),
            nsl_ast::stmt::StmtKind::If { condition, then_block, elif_clauses, else_block } => StmtKind::If {
                condition: ex_expr(a, condition),
                then_block: ex_block(a, then_block),
                elif_clauses: a.elifs(elif_clauses).iter().map(|&(c, b)| (ex_expr(a, c), ex_block(a, b))).collect(),
                else_block: else_block.map(|b| ex_block(a, b)),
            },
            nsl_ast::stmt::StmtKind::For { pattern, iterable, body } => StmtKind::For { pattern: ex_pat(a, pattern), iterable: ex_expr(a, iterable), body: ex_block(a, body) },
            nsl_ast::stmt::StmtKind::While { condition, body } => StmtKind::While { condition: ex_expr(a, condition), body: ex_block(a, body) },
            nsl_ast::stmt::StmtKind::WhileLet { pattern, expr, body } => StmtKind::WhileLet { pattern: ex_pat(a, pattern), expr: ex_expr(a, expr), body: ex_block(a, body) },
            nsl_ast::stmt::StmtKind::Match { subject, arms } => StmtKind::Match { subject: ex_expr(a, subject), arms: a.match_arms(arms).iter().map(|arm| MatchArm { pattern: ex_pat(a, arm.pattern), guard: arm.guard.map(|g| ex_expr(a, g)), body: ex_block(a, arm.body), span: arm.span }).collect() },
            nsl_ast::stmt::StmtKind::Return(e) => StmtKind::Return(e.map(|e| ex_expr(a, e))),
            nsl_ast::stmt::StmtKind::Fail(e) => StmtKind::Return(Some(ex_expr(a, e))),
            nsl_ast::stmt::StmtKind::Provide { body, .. } | nsl_ast::stmt::StmtKind::WithGrad { body, .. } => StmtKind::If {
                condition: Expr { kind: ExprKind::BoolLiteral(true), span: body.span },
                then_block: ex_block(a, body),
                elif_clauses: Vec::new(),
                else_block: None,
            },
            nsl_ast::stmt::StmtKind::Break => StmtKind::Break,
            nsl_ast::stmt::StmtKind::Continue => StmtKind::Continue,
            nsl_ast::stmt::StmtKind::Import(i) => StmtKind::Import(ImportStmt { path: a.symbols(i.path).to_vec(), items: ex_items(a, i.items), alias: i.alias, span: i.span }),
            nsl_ast::stmt::StmtKind::FromImport(i) => StmtKind::FromImport(FromImportStmt { module_path: a.symbols(i.module_path).to_vec(), items: ex_items(a, i.items), span: i.span }),
            nsl_ast::stmt::StmtKind::Expr(e) => StmtKind::Expr(ex_expr(a, e)),
        };
        Stmt { kind, span: a.stmt_span(id) }
    }

    let expanded = Module {
        stmts: module.stmts().iter().map(|&s| ex_stmt(&module.arena, s)).collect(),
        span: module.span,
    };
    format!("{expanded:#?}")
}

struct Rendered {
    text: String,
    errors: usize,
}

fn render_diagnostic(stage: &str, d: &Diagnostic, lines: &LineIndex) -> String {
    let level = match d.level {
        Level::Error => "error",
        Level::Warning => "warning",
        Level::Info => "info",
    };
    let mut s = format!("  {stage} {level}: {}\n", d.message);
    for label in &d.labels {
        let style = match label.style {
            nsl_errors::LabelStyle::Primary => "-->",
            nsl_errors::LabelStyle::Secondary => "...",
        };
        s.push_str(&format!(
            "    {style} {} {}\n",
            lines.span(label.span),
            label.message
        ));
    }
    for note in &d.notes {
        s.push_str(&format!("    note: {note}\n"));
    }
    s
}

/// Byte offset → `line:col` (both 1-based, columns in chars).
struct LineIndex {
    /// Byte offset at which each line starts.
    starts: Vec<usize>,
    source: String,
}

impl LineIndex {
    fn new(source: &str) -> Self {
        let mut starts = vec![0];
        for (i, b) in source.bytes().enumerate() {
            if b == b'\n' {
                starts.push(i + 1);
            }
        }
        Self {
            starts,
            source: source.to_string(),
        }
    }

    fn line_col(&self, offset: usize) -> (usize, usize) {
        let line = match self.starts.binary_search(&offset) {
            Ok(i) => i,
            Err(i) => i - 1,
        };
        let start = self.starts[line];
        let end = offset.min(self.source.len());
        let col = self.source[start..end].chars().count();
        (line + 1, col + 1)
    }

    fn span(&self, span: Span) -> String {
        if span == Span::DUMMY {
            return "<dummy>".to_string();
        }
        if span.file_id != FileId(0) {
            return format!("<file {}>", span.file_id.0);
        }
        let (l1, c1) = self.line_col(span.start.0 as usize);
        let (l2, c2) = self.line_col(span.end.0 as usize);
        format!("{l1}:{c1}-{l2}:{c2}")
    }
}

/// Rewrite the pretty `Debug` of an AST into the golden form described in
/// the module docs. Each regex matches both the single-line and the
/// multi-line (`{:#?}`) rendering of the type it targets.
fn readable_debug(debug: &str, interner: &Interner, lines: &LineIndex) -> String {
    // `Symbol(SymbolU32 { value: 7 })` → `` `name` ``. The map is built by
    // formatting each interned symbol the same way the AST does, so it
    // holds whatever the interner's Debug happens to print — the test
    // never assumes how a symbol index relates to the printed number.
    let sym_re = Regex::new(r"Symbol\(\s*SymbolU32 \{\s*value: (\d+),?\s*\},?\s*\)").unwrap();
    let mut names = std::collections::HashMap::new();
    for (sym, name) in interner.iter() {
        let printed = format!("{:?}", nsl_ast::Symbol(sym));
        let key = sym_re
            .captures(&printed)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string())
            .unwrap_or_else(|| panic!("symbol Debug form changed: {printed}"));
        names.insert(key, name.to_string());
    }
    let text = sym_re.replace_all(debug, |caps: &regex::Captures| {
        let key = &caps[1];
        match names.get(key) {
            Some(name) => format!("`{name}`"),
            None => format!("`<symbol {key} not in interner>`"),
        }
    });

    // `Span { file_id: FileId(0), start: BytePos(4), end: BytePos(9) }`
    // → `1:5-1:10`.
    let span_re = Regex::new(
        r"Span \{\s*file_id: FileId\(\s*(\d+),?\s*\),\s*start: BytePos\(\s*(\d+),?\s*\),\s*end: BytePos\(\s*(\d+),?\s*\),?\s*\}",
    )
    .unwrap();
    let text = span_re.replace_all(&text, |caps: &regex::Captures| {
        let n = |i: usize| caps[i].parse::<u32>().expect("digits");
        let span = Span::new(
            FileId(n(1) as usize),
            nsl_errors::BytePos(n(2)),
            nsl_errors::BytePos(n(3)),
        );
        lines.span(span)
    });

    // Drop `id: NodeId(n),` lines entirely.
    let id_re = Regex::new(r"\n\s*id: NodeId\(\s*\d+,?\s*\),").unwrap();
    let text = id_re.replace_all(&text, "");

    // Pretty Debug puts even a lone scalar on its own line:
    // `Int(\n    1,\n)` → `Int(1)`. Collapsing any parenthesised group whose
    // whole content is one line, until nothing changes, folds
    // `Some(\n    Int(\n        1,\n    ),\n)` into `Some(Int(1))` while
    // leaving multi-field structs and lists laid out as before.
    let one_line_re = Regex::new(r"\(\n\s*([^\n]+?),?\n\s*\)").unwrap();
    let mut text = text.into_owned();
    loop {
        let next = one_line_re.replace_all(&text, "($1)").into_owned();
        if next == text {
            break;
        }
        text = next;
    }
    text
}

#[test]
fn goldens() {
    let fixtures = fixtures();
    assert!(
        fixtures.len() >= 10,
        "tests/parse/ holds {} fixtures; the corpus was larger — was it moved?",
        fixtures.len()
    );

    // A golden with no fixture is a stale file nobody will ever re-check.
    let stems: std::collections::HashSet<String> = fixtures
        .iter()
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    let orphans: Vec<String> = fs::read_dir(fixture_dir())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".ast.snap"))
        .filter(|n| !stems.contains(n.trim_end_matches(".ast.snap")))
        .collect();
    assert!(orphans.is_empty(), "goldens without a fixture: {orphans:?}");

    let mut failed = Vec::new();
    for path in &fixtures {
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let source = fs::read_to_string(path).unwrap();
        let rendered = render(&source);

        // The prefix is the contract: an `err_` fixture that parses clean
        // has stopped testing recovery, and a clean fixture that errors
        // is a regression even if its golden were updated to match.
        let expects_error = stem.starts_with("err_");
        if expects_error != (rendered.errors > 0) {
            let diagnostics = rendered.text.split("\nast:\n").next().unwrap_or("");
            eprintln!(
                "{stem}: {} error diagnostics, but the `err_` prefix says {}\n{diagnostics}",
                rendered.errors,
                if expects_error { "at least one" } else { "none" }
            );
            failed.push(stem);
            continue;
        }

        let mut settings = insta::Settings::clone_current();
        settings.set_snapshot_path(fixture_dir());
        settings.set_prepend_module_to_snapshot(false);
        settings.set_omit_expression(true);
        settings.set_input_file(path);
        let ok = settings.bind(|| {
            catch_unwind(AssertUnwindSafe(|| {
                insta::assert_snapshot!(format!("{stem}.ast"), rendered.text);
            }))
            .is_ok()
        });
        if !ok {
            failed.push(stem);
        }
    }
    assert!(
        failed.is_empty(),
        "{} of {} goldens mismatched: {}",
        failed.len(),
        fixtures.len(),
        failed.join(", ")
    );
}
