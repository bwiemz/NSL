//! The domain blocks: `train`, `distill`, `quant`, `kernel`, `dataset`,
//! `datatype` and `serve`.

use nsl_ast::block::*;
use nsl_ast::expr::Arg;
use nsl_ast::stmt::StmtKind;
use nsl_ast::{ArgSlice, DecoratorSlice, ExprId, StrId};
use nsl_lexer::TokenKind;

use crate::decl::parse_param_list;
use crate::expr::{parse_args, parse_expr};
use crate::parser::Parser;
use crate::types::parse_type;

/// The key NAMESPACE of the config is closed downstream
/// (nsl_semantic::train_config); the parser accepts any `key=value`.
pub fn parse_train_block(p: &mut Parser) -> StmtKind {
    let start = p.advance().span; // train
    let config = parse_config(p);
    let mut sections = Vec::new();
    p.body(|p| sections.push(parse_train_section(p)));
    let sections = p.arena.alloc_train_sections(sections);
    StmtKind::TrainBlock(TrainBlock { config, sections, span: p.since(start) })
}

/// CPKD: `distill(teacher=t, student=s, epochs=N):`
///
/// The sections of `train`, and `loss:`, an indented list of `key = value`
/// entries.
pub fn parse_distill_block(p: &mut Parser) -> StmtKind {
    let start = p.advance().span; // distill
    let config = parse_config(p);
    let mut sections = Vec::new();
    let mut loss = Vec::new();
    p.body(|p| {
        if p.word() == "loss" && matches!(p.peek_at(1), TokenKind::Colon) {
            p.advance();
            p.advance();
            p.skip_newlines();
            if p.at(&TokenKind::Indent) {
                p.indented(|p| {
                    let entry = parse_key_value(p);
                    loss.push(Arg { name: Some(entry.key), value: entry.value, span: entry.span });
                });
            }
        } else {
            sections.push(parse_train_section(p));
        }
    });
    let sections = p.arena.alloc_train_sections(sections);
    let loss = p.arena.alloc_args(loss);
    StmtKind::DistillBlock(DistillBlock { config, sections, loss, span: p.since(start) })
}

fn parse_config(p: &mut Parser) -> ArgSlice {
    if let TokenKind::Ident(_) = p.peek() {
        p.error("this block takes no name", p.current_span(), "remove the name");
        p.advance();
    }
    if !p.eat(&TokenKind::LeftParen) {
        return ArgSlice::empty();
    }
    let args = parse_args(p);
    p.expect(&TokenKind::RightParen);
    args
}

/// A section of a `train` or `distill` body, or a statement.
fn parse_train_section(p: &mut Parser) -> TrainSection {
    fn expr_section(p: &mut Parser) -> ExprId {
        let expr = parse_expr(p);
        p.expect_end_of_stmt();
        expr
    }

    match (p.word(), p.peek_at(1)) {
        ("data", TokenKind::Colon) => {
            p.advance();
            TrainSection::Data(p.colon_block().stmts)
        }
        ("callbacks", TokenKind::Colon) => {
            p.advance();
            let mut callbacks = Vec::new();
            p.body(|p| {
                let (name, start) = p.expect_ident();
                let params = parse_param_list(p);
                let body = p.colon_block();
                callbacks.push(CallbackDef { name, params, body, span: p.since(start) });
            });
            TrainSection::Callbacks(p.arena.alloc_callbacks(callbacks))
        }
        (name @ ("optimizer" | "scheduler" | "distribute"), TokenKind::Colon) => {
            let section = match name {
                "optimizer" => TrainSection::Optimizer,
                "scheduler" => TrainSection::Scheduler,
                _ => TrainSection::Distribute,
            };
            p.advance();
            p.advance();
            section(expr_section(p))
        }
        (name @ ("step" | "eval"), TokenKind::LeftParen) => {
            let is_step = name == "step";
            p.advance();
            p.advance();
            let (param, _) = p.expect_ident();
            p.expect(&TokenKind::RightParen);
            let body = p.colon_block();
            if is_step {
                TrainSection::Step { param, body }
            } else {
                TrainSection::Eval { param, body }
            }
        }
        _ => TrainSection::Stmt(crate::stmt::parse_stmt(p)),
    }
}

/// A `key = value` line.
fn parse_key_value(p: &mut Parser) -> KeyValueEntry {
    let (key, start) = p.expect_ident();
    p.expect(&TokenKind::Eq);
    let value = parse_expr(p);
    let span = p.since(start);
    p.expect_end_of_stmt();
    KeyValueEntry { key, value, span }
}

/// `quant static name from model:` and its settings.
pub fn parse_quant_block(p: &mut Parser) -> StmtKind {
    let start = p.advance().span; // quant
    if p.word() != "static" {
        let found = match p.word() {
            "" => p.peek().to_string(),
            word => format!("'{word}'"),
        };
        p.error(format!("expected 'static', found {found}"), p.current_span(), "expected 'static'");
    }
    p.advance();
    let (name, _) = p.expect_ident();
    p.expect(&TokenKind::From);
    let (source, _) = p.expect_ident();

    let mut default_dtype = None;
    let mut default_granularity = None;
    let mut exclude = Vec::new();
    let mut calibration = None;
    p.body(|p| match p.word() {
        "default" => {
            p.advance();
            p.expect(&TokenKind::Colon);
            default_dtype = parse_quant_dtype(p).or(default_dtype.take());
            if p.eat(&TokenKind::Comma) {
                default_granularity = Some(parse_quant_granularity(p));
            }
            p.expect_end_of_stmt();
        }
        "exclude" => {
            p.advance();
            p.expect(&TokenKind::Colon);
            p.expect(&TokenKind::LeftBracket);
            exclude.extend(
                p.comma_list(&TokenKind::RightBracket, |p| parse_string(p, "string literal in exclude list"))
                    .into_iter()
                    .flatten(),
            );
            p.expect(&TokenKind::RightBracket);
            p.expect_end_of_stmt();
        }
        "calibration" => {
            p.advance();
            let mut data = None;
            let mut samples = 0;
            p.body(|p| match p.word() {
                "data" => {
                    p.advance();
                    p.expect(&TokenKind::Colon);
                    data = Some(p.expect_ident().0);
                    p.expect_end_of_stmt();
                }
                "samples" => {
                    p.advance();
                    p.expect(&TokenKind::Colon);
                    samples = parse_int(p, "integer literal", "expected integer").unwrap_or(samples);
                    p.expect_end_of_stmt();
                }
                _ => refuse_key(p, "calibration key"),
            });
            if let Some(data) = data {
                calibration = Some(CalibrationConfig { data, samples });
            }
        }
        _ => refuse_key(p, "quant config key"),
    });
    let exclude = p.arena.alloc_strs(exclude);
    let block = QuantBlock {
        name,
        source,
        default_dtype,
        default_granularity,
        exclude,
        calibration,
        span: p.since(start),
    };
    StmtKind::QuantBlock(block)
}

/// A line of a body that starts with none of the keys it takes.
fn refuse_key(p: &mut Parser, what: &str) {
    let found = match p.word() {
        "" => p.peek().to_string(),
        word => format!("'{word}'"),
    };
    p.error(format!("unexpected {what} {found}"), p.current_span(), "unexpected key");
    p.skip_to_next_line();
}

fn parse_int(p: &mut Parser, what: &str, label: &str) -> Option<i64> {
    let TokenKind::IntLiteral(n) = p.peek() else {
        p.error_expected(what, label);
        return None;
    };
    p.advance();
    Some(*n)
}

fn parse_string(p: &mut Parser, what: &str) -> Option<StrId> {
    let TokenKind::StringLiteral(s) = p.peek() else {
        p.error_expected(what, "expected string");
        p.advance();
        return None;
    };
    let s = s.clone();
    p.advance();
    Some(p.intern_str(&s))
}

fn parse_quant_dtype(p: &mut Parser) -> Option<QuantDtype> {
    let dtype = match p.word() {
        "int4" => QuantDtype::Int4,
        "int8" => QuantDtype::Int8,
        "fp8_e4m3" => QuantDtype::Fp8E4m3,
        "awq4" => QuantDtype::Awq4,
        "gptq4" => QuantDtype::Gptq4,
        "gptq8" => QuantDtype::Gptq8,
        found => {
            let message = format!(
                "expected quant dtype (int4, int8, fp8_e4m3, awq4, gptq4, gptq8), found '{found}'"
            );
            p.error(message, p.current_span(), "expected quant dtype");
            p.advance();
            return None;
        }
    };
    p.advance();
    Some(dtype)
}

/// `per_tensor`, `per_channel`, `per_channel(axis)`, `per_group(size)` or
/// `per_group(axis, size)`
fn parse_quant_granularity(p: &mut Parser) -> QuantGranularity {
    let int = |p: &mut Parser| parse_int(p, "integer", "expected integer").unwrap_or(0);
    let name = p.word().to_string();
    match name.as_str() {
        "per_tensor" => {
            p.advance();
            QuantGranularity::PerTensor
        }
        "per_channel" => {
            p.advance();
            let axis = p.eat(&TokenKind::LeftParen).then(|| {
                let axis = int(p);
                p.expect(&TokenKind::RightParen);
                axis
            });
            QuantGranularity::PerChannel(axis.unwrap_or(0))
        }
        "per_group" => {
            p.advance();
            p.expect(&TokenKind::LeftParen);
            let first = int(p);
            let second = p.eat(&TokenKind::Comma).then(|| int(p));
            p.expect(&TokenKind::RightParen);
            match second {
                Some(size) => QuantGranularity::PerGroup(first, size),
                None => QuantGranularity::PerGroup(0, first),
            }
        }
        _ => {
            p.error_expected("granularity (per_tensor, per_channel, per_group)", "expected granularity");
            p.advance();
            QuantGranularity::PerTensor
        }
    }
}

/// `kernel name(params) -> Type:`
pub fn parse_kernel_def(p: &mut Parser) -> StmtKind {
    let start = p.advance().span; // kernel
    let (name, _) = p.expect_ident();
    let params = parse_param_list(p);
    let return_type = p.eat(&TokenKind::Arrow).then(|| parse_type(p));
    let body = p.colon_block();
    StmtKind::KernelDef(KernelDef {
        name,
        params,
        return_type,
        body,
        decorators: DecoratorSlice::empty(),
        span: p.since(start),
    })
}

/// `dataset name("source"):` and its `key = value` lines.
pub fn parse_dataset_def(p: &mut Parser) -> StmtKind {
    let start = p.advance().span; // dataset
    let (name, _) = p.expect_ident();
    p.expect(&TokenKind::LeftParen);
    let source = parse_expr(p);
    p.expect(&TokenKind::RightParen);

    let mut body = Vec::new();
    p.body(|p| {
        if let (TokenKind::Ident(_), TokenKind::Eq) = (p.peek(), p.peek_at(1)) {
            body.push(parse_key_value(p));
        } else {
            p.error(
                "expected dataset field assignment",
                p.current_span(),
                "invalid dataset body entry",
            );
            p.skip_to_next_line();
        }
    });
    let body = p.arena.alloc_kvs(body);
    StmtKind::DatasetDef(DatasetDef { name, source, body, span: p.since(start) })
}

/// `datatype Name:` with `bits: N`, `block_size: N`, `@pack` and `@unpack`.
pub fn parse_datatype_def(p: &mut Parser) -> StmtKind {
    let start = p.advance().span; // datatype
    let (name, _) = p.expect_ident();
    let mut bits = None;
    let mut block_size = None;
    let mut methods = Vec::new();
    p.body(|p| {
        if p.at(&TokenKind::At) {
            methods.extend(parse_datatype_method(p));
            return;
        }
        let is_bits = match p.word() {
            "bits" => true,
            "block_size" => false,
            _ => return refuse_key(p, "entry in a datatype block (`bits`, `block_size`, `@pack`, `@unpack`):"),
        };
        p.advance();
        p.expect(&TokenKind::Colon);
        if let Some(n) = parse_int(p, "integer literal", "expected integer") {
            if is_bits {
                bits = Some(n as u8);
            } else {
                block_size = Some(n as u32);
            }
        }
        p.expect_end_of_stmt();
    });
    let methods = p.arena.alloc_datatype_methods(methods);
    StmtKind::DatatypeDef(DatatypeDef { name, bits, block_size, methods, span: p.since(start) })
}

/// `@pack(params) -> Type:` or `@unpack(params) -> Type:` and a body.
fn parse_datatype_method(p: &mut Parser) -> Option<DatatypeMethod> {
    let start = p.advance().span; // @
    let kind = match p.word() {
        "pack" => DatatypeMethodKind::Pack,
        "unpack" => DatatypeMethodKind::Unpack,
        name => {
            let message = match name {
                // Accepted once, and read by nothing.
                "backward" | "pack_ptx" | "unpack_ptx" | "arithmetic_ptx" => format!(
                    "`@{name}` in a datatype block was removed: it never had an effect"
                ),
                _ => format!("unknown datatype decorator @{name}; expected @pack or @unpack"),
            };
            p.error(message, start, "unknown decorator");
            p.skip_to_next_line();
            return None;
        }
    };
    p.advance();
    let params = parse_param_list(p);
    let return_type = p.eat(&TokenKind::Arrow).then(|| parse_type(p));
    let body = p.colon_block().stmts;
    Some(DatatypeMethod { kind, params, return_type, body, span: p.since(start) })
}

/// `serve Name:` with config entries, nested sections and endpoints.
pub fn parse_serve_block(p: &mut Parser) -> StmtKind {
    let start = p.advance().span; // serve
    let (name, _) = p.expect_ident();
    let mut config = Vec::new();
    let mut sub_blocks = Vec::new();
    let mut endpoints = Vec::new();
    p.body(|p| match (p.peek(), p.peek_at(1), p.peek_at(2)) {
        (TokenKind::At | TokenKind::Fn, ..) => endpoints.push(parse_endpoint(p)),
        // A nested section: nothing after the colon but indented entries
        // (`sampling:`, `speculative:`, `grammar:`).
        (TokenKind::Ident(_), TokenKind::Colon, TokenKind::Newline) => {
            sub_blocks.push(parse_serve_sub_block(p))
        }
        _ => config.push(parse_serve_config_entry(p)),
    });
    let config = p.arena.alloc_serve_configs(config);
    let sub_blocks = p.arena.alloc_serve_sub_blocks(sub_blocks);
    let endpoints = p.arena.alloc_endpoints(endpoints);
    StmtKind::ServeBlock(ServeBlock {
        name,
        config,
        sub_blocks,
        endpoints,
        span: p.since(start),
    })
}

fn parse_serve_sub_block(p: &mut Parser) -> ServeSubBlock {
    let (key, start) = p.expect_ident();
    p.expect(&TokenKind::Colon);
    p.skip_newlines();
    let mut entries = Vec::new();
    if p.at(&TokenKind::Indent) {
        p.indented(|p| entries.push(parse_serve_config_entry(p)));
    } else {
        p.error(
            "expected an indented block of `key: value` entries after this serve section",
            start,
            "empty serve section",
        );
    }
    let entries = p.arena.alloc_serve_configs(entries);
    ServeSubBlock { key, entries, span: p.since(start) }
}

/// `key: value` or `key: Type = value`
fn parse_serve_config_entry(p: &mut Parser) -> ServeConfigEntry {
    let (key, start) = p.expect_ident();
    p.expect(&TokenKind::Colon);
    let mut type_ann = None;
    if let (TokenKind::Ident(_), TokenKind::Eq) = (p.peek(), p.peek_at(1)) {
        type_ann = Some(parse_type(p));
        p.expect(&TokenKind::Eq);
    }
    let value = parse_expr(p);
    p.expect_end_of_stmt();
    ServeConfigEntry { key, type_ann, value, span: p.since(start) }
}

/// A function of a `serve` block, with or without `@endpoint` above it.
fn parse_endpoint(p: &mut Parser) -> EndpointDef {
    if p.eat(&TokenKind::At) {
        if p.word() != "endpoint" {
            let message = format!("expected @endpoint, got @{}", p.word());
            p.error(message, p.current_span(), "expected @endpoint");
        }
        p.advance();
        p.skip_newlines();
    }
    let nsl_ast::decl::FnDef { name, params, return_type, body, span, .. } = crate::decl::parse_fn_def(p);
    EndpointDef { name, params, return_type, body, span }
}

#[cfg(test)]
mod serve_tests {
    #[test]
    fn parse_serve_block() {
        let source = "serve Inference:\n    max_batch: 32\n    kv_blocks: 2048\n\n    @endpoint\n    fn generate(prompt: str) -> str:\n        return prompt\n";
        let mut interner = nsl_lexer::Interner::new();
        let file_id = nsl_errors::FileId(0);
        let (tokens, _lex_errs) = nsl_lexer::tokenize(source, file_id, &mut interner);
        let result = crate::parse(&tokens, &mut interner);
        assert_eq!(result.module.stmts().len(), 1);
        let arena = &result.module.arena;
        if let nsl_ast::stmt::StmtKind::ServeBlock(sb) = arena.stmt_kind(result.module.stmts()[0]) {
            assert_eq!(sb.config.len(), 2);
            assert_eq!(sb.endpoints.len(), 1);
            assert!(sb.sub_blocks.is_empty());
        } else {
            panic!("Expected ServeBlock");
        }
    }

    #[test]
    fn parse_serve_block_with_cfie_sub_blocks() {
        let source = "serve Inference:\n    max_batch: 32\n    kv_layout: \"static\"\n\n    sampling:\n        temperature: 0.7\n        top_k: 50\n        top_p: 0.9\n        fused: true\n\n    speculative:\n        tokens: 5\n        method: \"tree\"\n        tree_width: 2\n\n    @endpoint\n    fn generate(prompt: str) -> str:\n        return prompt\n";
        let mut interner = nsl_lexer::Interner::new();
        let file_id = nsl_errors::FileId(0);
        let (tokens, _lex_errs) = nsl_lexer::tokenize(source, file_id, &mut interner);
        let result = crate::parse(&tokens, &mut interner);
        assert!(
            result.diagnostics.is_empty(),
            "unexpected parser diagnostics: {:?}",
            result.diagnostics
        );
        assert_eq!(result.module.stmts().len(), 1);
        let arena = &result.module.arena;
        if let nsl_ast::stmt::StmtKind::ServeBlock(sb) = arena.stmt_kind(result.module.stmts()[0]) {
            assert_eq!(sb.config.len(), 2, "flat config: max_batch + kv_layout");
            assert_eq!(sb.sub_blocks.len(), 2, "sampling + speculative sections");
            assert_eq!(sb.endpoints.len(), 1);
            let subs = arena.serve_sub_blocks(sb.sub_blocks);
            let sampling = &subs[0];
            assert_eq!(interner.resolve(sampling.key.0), Some("sampling"));
            assert_eq!(sampling.entries.len(), 4);
            let speculative = &subs[1];
            assert_eq!(interner.resolve(speculative.key.0), Some("speculative"));
            assert_eq!(speculative.entries.len(), 3);
        } else {
            panic!("Expected ServeBlock");
        }
    }

    #[test]
    fn serve_sub_block_entries_after_section_still_parse() {
        // A flat entry AFTER a nested section must not be swallowed by it.
        let source = "serve S:\n    sampling:\n        top_k: 50\n    max_seq: 2048\n";
        let mut interner = nsl_lexer::Interner::new();
        let file_id = nsl_errors::FileId(0);
        let (tokens, _lex_errs) = nsl_lexer::tokenize(source, file_id, &mut interner);
        let result = crate::parse(&tokens, &mut interner);
        assert!(
            result.diagnostics.is_empty(),
            "unexpected parser diagnostics: {:?}",
            result.diagnostics
        );
        let arena = &result.module.arena;
        if let nsl_ast::stmt::StmtKind::ServeBlock(sb) = arena.stmt_kind(result.module.stmts()[0]) {
            let subs = arena.serve_sub_blocks(sb.sub_blocks);
            assert_eq!(subs.len(), 1);
            assert_eq!(subs[0].entries.len(), 1);
            assert_eq!(sb.config.len(), 1, "max_seq after the section");
        } else {
            panic!("Expected ServeBlock");
        }
    }

    #[test]
    fn serve_empty_sub_block_diagnoses() {
        let source = "serve S:\n    sampling:\n";
        let mut interner = nsl_lexer::Interner::new();
        let file_id = nsl_errors::FileId(0);
        let (tokens, _lex_errs) = nsl_lexer::tokenize(source, file_id, &mut interner);
        let result = crate::parse(&tokens, &mut interner);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.message.contains("serve section")),
            "expected empty-section diagnostic, got: {:?}",
            result.diagnostics
        );
    }
}

#[cfg(test)]
mod dataset_tests {
    #[test]
    fn parse_dataset_field_entries() {
        let source = "dataset train_data(\"demo\"):\n    source = \"data.bin\"\n    sequence_length = 128\n    packing = true\n    pack_separator = 0\n";
        let mut interner = nsl_lexer::Interner::new();
        let file_id = nsl_errors::FileId(0);
        let (tokens, _lex_errs) = nsl_lexer::tokenize(source, file_id, &mut interner);
        let result = crate::parse(&tokens, &mut interner);

        assert!(result.diagnostics.is_empty(), "unexpected parser diagnostics: {:?}", result.diagnostics);
        assert_eq!(result.module.stmts().len(), 1);

        if let nsl_ast::stmt::StmtKind::DatasetDef(ds) = result.module.arena.stmt_kind(result.module.stmts()[0]) {
            assert_eq!(ds.body.len(), 4);
        } else {
            panic!("Expected DatasetDef");
        }
    }
}
