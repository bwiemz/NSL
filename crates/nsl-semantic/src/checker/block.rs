use std::collections::HashSet;

use super::*;

/// Allowlist of legal `data:` section config keys. Mirrors the codegen-side
/// table at `nsl-codegen/src/stmt.rs` (search for `DATA_SECTION_KEYS`); both
/// must stay in sync or a key accepted here will hit a "variable" error at
/// codegen time. v8 ships with a single key; future keys (loader, prefetch,
/// format, …) should land in both places at once.
const DATA_SECTION_KEYS: &[&str] = &["source"];

impl<'a> TypeChecker<'a> {
    /// True when a train or distill block lies between the current scope and
    /// what `return` would leave, or `break` and `continue` when
    /// `stops_at_loop`.
    pub(crate) fn leaves_train_block(&self, stops_at_loop: bool) -> bool {
        let Some(outside) = self.train_block else {
            return false;
        };
        let mut scope = Some(self.current_scope);
        while let Some(id) = scope {
            if id == outside {
                return true;
            }
            match self.scopes.kind(id) {
                ScopeKind::Function | ScopeKind::Method | ScopeKind::Lambda => return false,
                ScopeKind::Loop if stops_at_loop => return false,
                _ => scope = self.scopes.parent(id),
            }
        }
        false
    }

    /// A train block sets up its optimizer before the first epoch and takes
    /// it down after the last, so control cannot jump out of it.
    pub(crate) fn refuse_leaving_train_block(&mut self, keyword: &str, span: Span) {
        self.diagnostics.push(
            Diagnostic::error(format!("`{keyword}` cannot leave a train block")).with_label(
                span,
                "the block runs all of its epochs; set a variable here and test it after the block",
            ),
        );
    }

    /// A block builds its parameter list from the class of the model it is
    /// given, which a parameter without a type does not say.
    fn refuse_untyped_model(&mut self, arg: &nsl_ast::expr::Arg) {
        let nsl_ast::expr::ExprKind::Ident(sym) = *self.arena.expr_kind(arg.value) else {
            return;
        };
        let key = arg.name.map(|s| self.resolve_name(s)).unwrap_or_default();
        let untyped = matches!(key.as_str(), "model" | "teacher" | "student")
            && self
                .scopes
                .lookup(self.current_scope, sym)
                .is_some_and(|(scope, _)| self.untyped_params.contains_key(&(scope, sym)));
        if untyped {
            let name = self.resolve_name(sym).to_string();
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "cannot train `{name}`: parameter `{name}` has no type annotation"
                ))
                .with_label(arg.span, format!("annotate the parameter with its model: `{name}: MyModel`")),
            );
        }
    }

    pub(crate) fn check_train_block(&mut self, train: &TrainBlock) {
        // Check config expressions (model=, epochs=, etc.)
        for arg in self.arena.args(train.config) {
            self.check_expr(arg.value);
            self.refuse_untyped_model(arg);
        }

        let train_cfg = match crate::train_config::resolve_train_config(
            self.arena,
            train,
            &|sym| self.resolve_name(sym),
            crate::train_config::TrainConfigPurpose::UserTrainBlock,
        ) {
            Ok(cfg) => Some(cfg),
            Err(diags) => {
                self.diagnostics.extend(diags);
                None
            }
        };

        let header_optimizer = train_cfg.as_ref().and_then(|c| c.optimizer);
        let optim_cfg = match crate::optim_config::resolve_optim_config_with_header(
            self.arena,
            header_optimizer,
            train.sections,
            train.span,
            &|sym| self.resolve_name(sym),
            crate::train_config::TrainConfigPurpose::UserTrainBlock,
        ) {
            Ok(cfg) => Some(cfg),
            Err(diags) => {
                self.diagnostics.extend(diags);
                None
            }
        };

        if let (Some(train_cfg), Some(optim_cfg)) = (&train_cfg, &optim_cfg) {
            let stepped = optim_cfg.scheduler.as_ref().is_some_and(|s| {
                !matches!(s, crate::optim_config::ResolvedScheduler::ConstantLr)
            });
            if let Some(message) = crate::train_config::schedule_unit_warning(
                train_cfg.grad_accumulation,
                train_cfg.schedule_unit,
                stepped,
            ) {
                let at = self
                    .arena
                    .args(train.config)
                    .iter()
                    .find(|arg| {
                        arg.name.is_some_and(|n| self.resolve_name(n) == "grad_accumulation")
                    })
                    .map_or(train.span, |arg| arg.span);
                self.diagnostics.push(
                    Diagnostic::warning(message)
                        .with_label(at, "a scheduler: section is combined with this"),
                );
            }
        }

        let mut has_step = false;

        for &section in self.arena.train_sections(train.sections) {
            match section {
                TrainSection::Data(stmts) => {
                    for &stmt in self.arena.stmts(stmts) {
                        if let StmtKind::Assign {
                            target,
                            value,
                            op: nsl_ast::operator::AssignOp::Assign,
                        } = *self.arena.stmt_kind(stmt)
                            && let nsl_ast::expr::ExprKind::Ident(name_sym) =
                                *self.arena.expr_kind(target)
                        {
                            let name = self.resolve_name(name_sym);
                            if DATA_SECTION_KEYS.contains(&name.as_str()) {
                                self.check_expr(value);
                            } else {
                                self.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "unknown data-section key '{name}'"
                                    ))
                                    .with_label(
                                        self.arena.expr_span(target),
                                        "unknown data-section key",
                                    ),
                                );
                            }
                            continue;
                        }
                        self.check_stmt(stmt);
                    }
                }
                TrainSection::Optimizer(_expr) | TrainSection::Scheduler(_expr) => {}
                TrainSection::Step { param, body } => {
                    has_step = true;
                    use crate::types::{Shape, DType, Device};
                    let batch_type = Type::Dict(
                        Box::new(Type::Str),
                        Box::new(Type::Tensor {
                            shape: Shape::unknown(),
                            dtype: DType::Unknown,
                            device: Device::Unknown,
                        }),
                    );
                    let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
                    self.repeating_scopes.insert(scope);
                    let prev = self.current_scope;
                    self.current_scope = scope;
                    self.declare_symbol(param, batch_type, body.span, false, true);
                    self.note_own_bindings();
                    self.tape_scopes.push((scope, "train step"));
                    let step_stmts = self.arena.stmts(body.stmts);
                    let last_idx = step_stmts.len().saturating_sub(1);
                    for (idx, &s) in step_stmts.iter().enumerate() {
                        if idx == last_idx
                            && let StmtKind::Return(Some(loss_expr)) = *self.arena.stmt_kind(s)
                        {
                            self.check_expr(loss_expr);
                            continue;
                        }
                        self.check_stmt(s);
                    }
                    self.current_scope = prev;
                }
                TrainSection::Eval { param, body } => {
                    let eval_type = Type::Dict(
                        Box::new(Type::Str),
                        Box::new(Type::Tensor {
                            shape: Shape::unknown(),
                            dtype: DType::Unknown,
                            device: Device::Unknown,
                        }),
                    );
                    let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
                    self.repeating_scopes.insert(scope);
                    let prev = self.current_scope;
                    self.current_scope = scope;
                    self.declare_symbol(param, eval_type, body.span, false, true);
                    self.note_own_bindings();
                    for &s in self.arena.stmts(body.stmts) {
                        self.check_stmt(s);
                    }
                    self.current_scope = prev;
                }
                TrainSection::Callbacks(callbacks) => {
                    for cb in self.arena.callbacks(callbacks) {
                        let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
                        self.repeating_scopes.insert(scope);
                        let prev = self.current_scope;
                        self.current_scope = scope;

                        for param in self.arena.params(cb.params) {
                            let param_ty = if let Some(type_ann) = param.type_ann {
                                self.resolve_type(type_ann)
                            } else {
                                let pname = self.resolve_name(param.name);
                                match pname.as_str() {
                                    "step" | "epoch" => Type::Int,
                                    "loss" => Type::Tensor {
                                        shape: Shape::unknown(),
                                        dtype: DType::Unknown,
                                        device: Device::Unknown,
                                    },
                                    _ => Type::Unknown,
                                }
                            };
                            self.declare_symbol(param.name, param_ty, param.span, false, true);
                        }
                        self.note_own_bindings();

                        for &s in self.arena.stmts(cb.body.stmts) {
                            self.check_stmt(s);
                        }

                        self.current_scope = prev;
                    }
                }
                TrainSection::Distribute(expr) => {
                    self.check_expr(expr);
                }
                TrainSection::Stmt(stmt) => {
                    self.check_stmt(stmt);
                }
            }
        }

        if !has_step {
            self.diagnostics.push(
                Diagnostic::warning("train block missing 'step' section")
                    .with_label(train.span, "expected a step(batch): section"),
            );
        }
    }

    pub(crate) fn check_distill_block(&mut self, distill: &nsl_ast::block::DistillBlock) {
        use nsl_ast::expr::ExprKind;

        let mut has_teacher = false;
        let mut has_student = false;
        let mut teacher_sym: Option<Symbol> = None;
        let mut student_sym: Option<Symbol> = None;

        let mut seen_config: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut accumulation: (i64, Option<nsl_errors::Span>) = (1, None);
        let mut schedule_unit: Option<crate::train_config::ScheduleUnit> = None;

        for arg in self.arena.args(distill.config) {
            let key = arg
                .name
                .map(|s| self.resolve_name(s))
                .unwrap_or_default();
            if !key.is_empty() && !seen_config.insert(key.clone()) {
                self.diagnostics.push(
                    Diagnostic::error(format!("duplicate distill config key '{key}'"))
                        .with_label(arg.span, "already specified"),
                );
                continue;
            }
            self.refuse_untyped_model(arg);
            match key.as_str() {
                "teacher" | "student" => {
                    if let ExprKind::Ident(sym) = *self.arena.expr_kind(arg.value) {
                        if key == "teacher" {
                            has_teacher = true;
                            teacher_sym = Some(sym);
                        } else {
                            has_student = true;
                            student_sym = Some(sym);
                        }
                        self.check_expr(arg.value);
                    } else {
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "distill '{key}' must be a plain model variable in v1 \
                                 (separately-compiled teachers are deferred)"
                            ))
                            .with_label(arg.span, "expected a model variable"),
                        );
                    }
                }
                "epochs" => {
                    match *self.arena.expr_kind(arg.value) {
                        ExprKind::IntLiteral(n) if n >= 1 => {}
                        ExprKind::IntLiteral(n) => {
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "distill 'epochs' must be >= 1 (got {n}) — \
                                     the epoch loop would run zero iterations \
                                     and silently train nothing"
                                ))
                                .with_label(arg.span, "expected an integer literal >= 1"),
                            );
                        }
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    "distill 'epochs' must be an integer literal",
                                )
                                .with_label(arg.span, "expected an integer literal"),
                            );
                        }
                    }
                    self.check_expr(arg.value);
                }
                "grad_accumulation" => {
                    match *self.arena.expr_kind(arg.value) {
                        ExprKind::IntLiteral(n) if n >= 1 => accumulation = (n, Some(arg.span)),
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    "distill 'grad_accumulation' must be a positive \
                                     integer literal",
                                )
                                .with_label(arg.span, "expected an integer literal >= 1"),
                            );
                        }
                    }
                    self.check_expr(arg.value);
                }
                "schedule_unit" => {
                    use crate::train_config::ScheduleUnit;
                    match *self.arena.expr_kind(arg.value) {
                        ExprKind::StringLiteral(s) if self.arena.str(s) == "micro_batch" => {
                            schedule_unit = Some(ScheduleUnit::MicroBatch);
                        }
                        ExprKind::StringLiteral(s) if self.arena.str(s) == "optimizer_step" => {
                            schedule_unit = Some(ScheduleUnit::OptimizerStep);
                        }
                        _ => {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    "distill 'schedule_unit' must be \"micro_batch\" or \
                                     \"optimizer_step\" (a string literal): what one step \
                                     of the scheduler: section counts under \
                                     grad_accumulation",
                                )
                                .with_label(
                                    arg.span,
                                    "expected \"micro_batch\" or \"optimizer_step\"",
                                ),
                            );
                        }
                    }
                }
                other => {
                    self.diagnostics.push(
                        Diagnostic::error(format!("unknown distill config key '{other}'"))
                            .with_label(
                                arg.span,
                                "expected teacher=, student=, epochs=, grad_accumulation=, \
                                 or schedule_unit=",
                            ),
                    );
                }
            }
        }

        if !has_teacher || !has_student {
            self.diagnostics.push(
                Diagnostic::error("distill block requires both teacher= and student=")
                    .with_label(distill.span, "missing teacher/student config"),
            );
        }

        for (label, sym) in [("teacher", teacher_sym), ("student", student_sym)] {
            let Some(sym) = sym else { continue };
            let ty = self
                .scopes
                .lookup(self.current_scope, sym)
                .map(|(_, info)| info.ty.clone());
            match ty {
                Some(Type::Model { .. }) | Some(Type::Error) | Some(Type::Unknown) | None => {}
                Some(_) => {
                    let name = self
                        .interner
                        .resolve(sym.0)
                        .unwrap_or("<unknown>")
                        .to_string();
                    self.diagnostics.push(
                        Diagnostic::error(format!(
                            "distill {label} '{name}' is not a model instance"
                        ))
                        .with_label(distill.span, "expected a model-typed variable"),
                    );
                }
            }
        }
        if let (Some(t), Some(s)) = (teacher_sym, student_sym)
            && t == s
        {
            self.diagnostics.push(
                Diagnostic::error(
                    "distill teacher and student must be distinct model instances",
                )
                .with_label(distill.span, "teacher == student"),
            );
        }

        const LOSS_KEYS: &[&str] = &[
            "alpha",
            "temperature",
            "feature_layers",
            "feature_weight",
            "attn_transfer",
        ];
        let mut seen_loss_keys: HashSet<String> = HashSet::new();
        for entry in self.arena.args(distill.loss) {
            let key = entry
                .name
                .map(|s| self.resolve_name(s))
                .unwrap_or_default();
            if !LOSS_KEYS.contains(&key.as_str()) {
                self.diagnostics.push(
                    Diagnostic::error(format!("unknown distill loss key '{key}'"))
                        .with_label(entry.span, "unknown loss config key"),
                );
                continue;
            }
            if !seen_loss_keys.insert(key.clone()) {
                self.diagnostics.push(
                    Diagnostic::error(format!("duplicate distill loss key '{key}'"))
                        .with_label(entry.span, "already specified"),
                );
                continue;
            }
            let val_span = self.arena.expr_span(entry.value);
            match key.as_str() {
                "alpha" => match *self.arena.expr_kind(entry.value) {
                    ExprKind::FloatLiteral(v) if (0.0..=1.0).contains(&v) => {}
                    ExprKind::IntLiteral(v) if v == 0 || v == 1 => {}
                    _ => self.diagnostics.push(
                        Diagnostic::error(
                            "distill loss alpha must be a literal in [0.0, 1.0] in v1",
                        )
                        .with_label(val_span, "expected float literal in [0, 1]"),
                    ),
                },
                "temperature" => match *self.arena.expr_kind(entry.value) {
                    ExprKind::FloatLiteral(v) if v > 0.0 => {}
                    ExprKind::IntLiteral(v) if v > 0 => {}
                    _ => self.diagnostics.push(
                        Diagnostic::error(
                            "distill loss temperature must be a positive literal in v1",
                        )
                        .with_label(val_span, "expected positive numeric literal"),
                    ),
                },
                "feature_weight" | "feature_layers" => self.diagnostics.push(
                    Diagnostic::error(format!(
                        "distill loss key `{key}` is not supported: feature matching is \
                         not implemented, so the key would have no effect. Remove it; \
                         a feature loss can be written in the step body."
                    ))
                    .with_label(entry.span, "unsupported loss config key"),
                ),
                "attn_transfer" => match *self.arena.expr_kind(entry.value) {
                    ExprKind::BoolLiteral(false) => {}
                    ExprKind::BoolLiteral(true) => self.diagnostics.push(
                        Diagnostic::error(
                            "distill attention transfer is not implemented in CPKD v1: \
                             fused attention kernels never materialize post-softmax \
                             attention weights in HBM (set attn_transfer = false)",
                        )
                        .with_label(val_span, "deferred feature"),
                    ),
                    _ => self.diagnostics.push(
                        Diagnostic::error(
                            "distill loss attn_transfer must be a bool literal",
                        )
                        .with_label(val_span, "expected true or false"),
                    ),
                },
                _ => unreachable!("key membership checked above"),
            }
        }

        match crate::optim_config::resolve_optim_config(
            self.arena,
            distill.sections,
            distill.span,
            &|sym| self.resolve_name(sym),
            crate::train_config::TrainConfigPurpose::DistillLowering,
        ) {
            Err(diags) => self.diagnostics.extend(diags),
            Ok(optim_cfg) => {
                let stepped = optim_cfg.scheduler.as_ref().is_some_and(|s| {
                    !matches!(s, crate::optim_config::ResolvedScheduler::ConstantLr)
                });
                if let Some(message) = crate::train_config::schedule_unit_warning(
                    accumulation.0,
                    schedule_unit,
                    stepped,
                ) {
                    self.diagnostics.push(
                        Diagnostic::warning(message).with_label(
                            accumulation.1.unwrap_or(distill.span),
                            "a scheduler: section is combined with this",
                        ),
                    );
                }
            }
        }

        let mut has_step = false;
        for &section in self.arena.train_sections(distill.sections) {
            match section {
                TrainSection::Data(stmts) => {
                    for &stmt in self.arena.stmts(stmts) {
                        if let StmtKind::Assign {
                            target,
                            value,
                            op: nsl_ast::operator::AssignOp::Assign,
                        } = *self.arena.stmt_kind(stmt)
                            && let nsl_ast::expr::ExprKind::Ident(name_sym) =
                                *self.arena.expr_kind(target)
                        {
                            let name = self.resolve_name(name_sym);
                            if DATA_SECTION_KEYS.contains(&name.as_str()) {
                                self.check_expr(value);
                            } else {
                                self.diagnostics.push(
                                    Diagnostic::error(format!(
                                        "unknown data-section key '{name}'"
                                    ))
                                    .with_label(
                                        self.arena.expr_span(target),
                                        "unknown data-section key",
                                    ),
                                );
                            }
                            continue;
                        }
                        self.check_stmt(stmt);
                    }
                }
                TrainSection::Optimizer(_expr) | TrainSection::Scheduler(_expr) => {}
                TrainSection::Step { param, body } | TrainSection::Eval { param, body } => {
                    if matches!(section, TrainSection::Step { .. }) {
                        has_step = true;
                    }
                    use crate::types::{DType, Device, Shape};
                    let batch_type = Type::Dict(
                        Box::new(Type::Str),
                        Box::new(Type::Tensor {
                            shape: Shape::unknown(),
                            dtype: DType::Unknown,
                            device: Device::Unknown,
                        }),
                    );
                    let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
                    self.repeating_scopes.insert(scope);
                    let prev = self.current_scope;
                    self.current_scope = scope;
                    self.declare_symbol(param, batch_type, body.span, false, true);
                    self.note_own_bindings();
                    if matches!(section, TrainSection::Step { .. }) {
                        self.tape_scopes.push((scope, "train step"));
                    }
                    for &s in self.arena.stmts(body.stmts) {
                        self.check_stmt(s);
                    }
                    self.current_scope = prev;
                }
                TrainSection::Callbacks(callbacks) => {
                    for cb in self.arena.callbacks(callbacks) {
                        let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
                        self.repeating_scopes.insert(scope);
                        let prev = self.current_scope;
                        self.current_scope = scope;
                        for param in self.arena.params(cb.params) {
                            let param_ty = if let Some(type_ann) = param.type_ann {
                                self.resolve_type(type_ann)
                            } else {
                                let pname = self.resolve_name(param.name);
                                match pname.as_str() {
                                    "step" | "epoch" => Type::Int,
                                    "loss" => Type::Tensor {
                                        shape: crate::types::Shape::unknown(),
                                        dtype: crate::types::DType::Unknown,
                                        device: crate::types::Device::Unknown,
                                    },
                                    _ => Type::Unknown,
                                }
                            };
                            self.declare_symbol(param.name, param_ty, param.span, false, true);
                        }
                        self.note_own_bindings();
                        for &s in self.arena.stmts(cb.body.stmts) {
                            self.check_stmt(s);
                        }
                        self.current_scope = prev;
                    }
                }
                TrainSection::Distribute(_) => {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "distill block `distribute:` sections are not supported; \
                             configure distribution via CLI options (`@pipeline` is \
                             not an option here — distill refuses pipeline-parallel \
                             training in CPKD v1)",
                        )
                        .with_label(distill.span, "unsupported section"),
                    );
                }
                TrainSection::Stmt(stmt) => {
                    self.check_stmt(stmt);
                }
            }
        }

        if !has_step {
            self.diagnostics.push(
                Diagnostic::warning("distill block missing 'step' section")
                    .with_label(distill.span, "expected a step(batch): section"),
            );
        }
    }

    pub(crate) fn check_serve_block(&mut self, serve: &nsl_ast::block::ServeBlock) {
        for entry in self.arena.serve_configs(serve.config) {
            if let Some(type_ann) = entry.type_ann {
                self.resolve_type(type_ann);
            }
            self.check_expr(entry.value);
        }
        for sub in self.arena.serve_sub_blocks(serve.sub_blocks) {
            for entry in self.arena.serve_configs(sub.entries) {
                if let Some(type_ann) = entry.type_ann {
                    self.resolve_type(type_ann);
                }
            }
        }
        #[cfg(feature = "experimental-cfie")]
        {
            let resolve = |s: nsl_ast::Symbol| -> String {
                self.interner.resolve(s.0).unwrap_or("").to_string()
            };
            crate::cfie::validate_serve_config(self.arena, serve, &resolve, &mut self.diagnostics);
        }
        for endpoint in self.arena.endpoints(serve.endpoints) {
            if let Some(ret_type) = endpoint.return_type {
                self.resolve_type(ret_type);
            }
            let scope = self.scopes.push_scope(self.current_scope, ScopeKind::Block);
            let prev = self.current_scope;
            self.current_scope = scope;
            for param in self.arena.params(endpoint.params) {
                let param_ty = if let Some(type_ann) = param.type_ann {
                    self.resolve_type(type_ann)
                } else {
                    Type::Unknown
                };
                self.declare_symbol(param.name, param_ty, param.span, false, true);
            }
            self.check_block(&endpoint.body, ScopeKind::Block);
            self.current_scope = prev;
        }
        if serve.endpoints.is_empty() {
            self.diagnostics.push(
                Diagnostic::error("serve block must define at least one @endpoint function")
                    .with_label(serve.span, "no endpoints defined"),
            );
        }

        self.check_disaggregated_serve(serve);
    }

    pub(crate) fn check_disaggregated_serve(&mut self, serve: &nsl_ast::block::ServeBlock) {
        let mut _prefill_workers = 1i64;
        let mut _decode_workers = 1i64;
        let mut _kv_transfer: Option<String> = None;

        for entry in self.arena.serve_configs(serve.config) {
            let key = self.resolve_name(entry.key);
            let val_span = self.arena.expr_span(entry.value);
            match key.as_str() {
                "prefill_workers" => {
                    if let ExprKind::IntLiteral(v) = *self.arena.expr_kind(entry.value) {
                        _prefill_workers = v;
                        if v < 1 {
                            self.diagnostics.push(
                                Diagnostic::error("prefill_workers must be >= 1")
                                    .with_label(val_span, "invalid worker count"),
                            );
                        }
                    }
                }
                "decode_workers" => {
                    if let ExprKind::IntLiteral(v) = *self.arena.expr_kind(entry.value) {
                        _decode_workers = v;
                        if v < 1 {
                            self.diagnostics.push(
                                Diagnostic::error("decode_workers must be >= 1")
                                    .with_label(val_span, "invalid worker count"),
                            );
                        }
                    }
                }
                "kv_transfer" => {
                    if let ExprKind::StringLiteral(s) = *self.arena.expr_kind(entry.value) {
                        let s = self.arena.str(s);
                        let valid = ["rdma", "nvlink", "tcp", "shared_mem", "auto"];
                        if !valid.contains(&s) {
                            self.diagnostics.push(
                                Diagnostic::error(format!(
                                    "unknown kv_transfer backend '{}', expected one of: {}",
                                    s,
                                    valid.join(", ")
                                ))
                                .with_label(val_span, "invalid backend"),
                            );
                        }
                        _kv_transfer = Some(s.to_owned());
                    }
                }
                "drain_timeout_ms" => {
                    if let ExprKind::IntLiteral(v) = *self.arena.expr_kind(entry.value)
                        && v < 0
                    {
                        self.diagnostics.push(
                            Diagnostic::error("drain_timeout_ms must be >= 0")
                                .with_label(val_span, "negative timeout"),
                        );
                    }
                }
                _ => {}
            }
        }
    }

    pub(crate) fn check_dataset_def(&mut self, ds: &DatasetDef) {
        self.declare_symbol(ds.name, Type::Unknown, ds.span, true, false);

        self.check_assignable_expr(ds.source, &Type::Str, "dataset name");

        let mut seen_fields = HashSet::new();
        for entry in self.arena.kvs(ds.body) {
            self.check_duplicate_key(&mut seen_fields, entry, "dataset field");
            let key = self.resolve_name(entry.key);
            match key.as_str() {
                "packing" => {
                    self.check_assignable_expr(entry.value, &Type::Bool, &format!("dataset {key}"));
                    self.check_dataset_literal(entry.value, key.as_str(), "`true` or `false`");
                }
                "mean_doc_length" | "doc_length_stddev" => {
                    self.check_int_or_float_expr(entry.value, &format!("dataset {key}"));
                    self.check_non_negative_literal(entry.value, key.as_str());
                    self.check_dataset_literal(entry.value, key.as_str(), "a number");
                }
                "max_sequence_length" | "max_seq_len" => {
                    self.check_assignable_expr(entry.value, &Type::Int, &format!("dataset {key}"));
                    self.check_non_negative_literal(entry.value, key.as_str());
                    self.check_dataset_literal(entry.value, key.as_str(), "an integer");
                }
                other => {
                    match (*self.arena.expr_kind(entry.value), other) {
                        (ExprKind::Ident(_), "format") => {}
                        _ => {
                            self.check_expr(entry.value);
                        }
                    }
                    let message = match unsupported_dataset_field(other) {
                        Some(reason) => format!(
                            "dataset field '{other}' is not supported: {reason}. A dataset block \
                             declares packing statistics for attention planning (packing, \
                             max_sequence_length, mean_doc_length, doc_length_stddev) and \
                             loads no data; load data with load_mmap(...) and DataLoader(...)"
                        ),
                        None => format!("unknown dataset field '{other}'"),
                    };
                    let label = if unsupported_dataset_field(other).is_some() {
                        "nothing reads this field"
                    } else {
                        "unknown dataset field"
                    };
                    self.diagnostics
                        .push(Diagnostic::error(message).with_label(entry.span, label));
                }
            }
        }
    }

    fn check_dataset_literal(&mut self, expr: ExprId, field: &str, wanted: &str) {
        let literal = |kind: &ExprKind| {
            matches!(
                kind,
                ExprKind::BoolLiteral(_) | ExprKind::IntLiteral(_) | ExprKind::FloatLiteral(_)
            )
        };
        let ok = match *self.arena.expr_kind(expr) {
            ExprKind::UnaryOp { op: nsl_ast::operator::UnaryOp::Neg, operand } => {
                literal(self.arena.expr_kind(operand))
            }
            ref kind => literal(kind),
        };
        if !ok {
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "dataset {field} must be a literal ({wanted}): the block is read at \
                     compile time, and a name or an expression here would be ignored"
                ))
                .with_label(self.arena.expr_span(expr), "not a literal"),
            );
        }
    }

    fn check_duplicate_key(
        &mut self,
        seen: &mut HashSet<Symbol>,
        entry: &KeyValueEntry,
        context: &str,
    ) {
        if !seen.insert(entry.key) {
            let key = self.resolve_name(entry.key);
            self.diagnostics.push(
                Diagnostic::error(format!("duplicate {context} '{key}'"))
                    .with_label(entry.span, "duplicate entry"),
            );
        }
    }

    fn check_assignable_expr(&mut self, expr: ExprId, expected: &Type, context: &str) {
        let ty = self.check_expr(expr);
        if !is_assignable(&ty, expected) {
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "{context} must be {}, got {}",
                    display_type(expected),
                    display_type(&ty)
                ))
                .with_label(self.arena.expr_span(expr), "wrong type"),
            );
        }
    }

    fn check_int_or_float_expr(&mut self, expr: ExprId, context: &str) {
        let ty = self.check_expr(expr);
        if !is_assignable(&ty, &Type::Int) && !is_assignable(&ty, &Type::Float) {
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "{context} must be int or float, got {}",
                    display_type(&ty)
                ))
                .with_label(self.arena.expr_span(expr), "wrong type"),
            );
        }
    }

    fn check_non_negative_literal(&mut self, expr: ExprId, field: &str) {
        let negative = match *self.arena.expr_kind(expr) {
            ExprKind::IntLiteral(n) => n < 0,
            ExprKind::FloatLiteral(f) => f.is_sign_negative() && f != 0.0,
            ExprKind::UnaryOp {
                op: nsl_ast::operator::UnaryOp::Neg,
                operand,
            } => matches!(
                *self.arena.expr_kind(operand),
                ExprKind::IntLiteral(n) if n > 0
            ) || matches!(
                *self.arena.expr_kind(operand),
                ExprKind::FloatLiteral(f) if f > 0.0
            ),
            _ => false,
        };
        if negative {
            self.diagnostics.push(
                Diagnostic::error(format!(
                    "dataset {field} must be non-negative"
                ))
                .with_label(self.arena.expr_span(expr), "negative value"),
            );
        }
    }

}


/// Why a `dataset` field that used to be accepted is refused, or `None`
/// for a name that was never a field. Every one of these parsed, passed
/// the checker and was read by nothing.
pub(crate) fn unsupported_dataset_field(key: &str) -> Option<&'static str> {
    match key {
        "source" | "format" => Some("a dataset block does not open or read a file"),
        "transform" | "filter" => Some("a dataset block applies no function to samples"),
        "shuffle" | "shuffle_buffer" => {
            Some("a dataset block does not order data; pass `shuffle` to DataLoader(...)")
        }
        "max_samples" => Some("a dataset block does not limit how much data is read"),
        "sequence_length" => Some(
            "a dataset block does not cut sequences; pass `seq_len` to DataLoader(...) \
             (the planning bound is `max_sequence_length`)",
        ),
        "pack_separator" | "separator_token_id" => Some(
            "the token that ends a document is given to the loader, as \
             DataLoader(..., packing = true, pack_separator = <token id>)",
        ),
        "resume_from" => Some(
            "a dataset block has no position to resume; a train block resumes with \
             `checkpoint_load`",
        ),
        _ => None,
    }
}
