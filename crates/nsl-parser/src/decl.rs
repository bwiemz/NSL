use nsl_ast::decl::*;
use nsl_ast::stmt::StmtKind;
use nsl_ast::Symbol;
use nsl_lexer::TokenKind;

use crate::expr::parse_expr;
use crate::parser::Parser;
use crate::stmt::parse_decorators;
use crate::types::{parse_type, parse_type_no_borrow};

/// `fn name(params) -> Type:` and its body, for functions and methods alike.
pub fn parse_fn_def(p: &mut Parser) -> FnDef {
    let start = p.expect(&TokenKind::Fn);
    let name = parse_decl_name(p);
    let params = parse_param_list(p);
    // Borrows cannot escape the function, so not in its return type.
    let return_type = p
        .eat(&TokenKind::Arrow)
        .then(|| parse_type_no_borrow(p));
    let body = p.colon_block();
    FnDef { name, params, return_type, body, span: p.since(start) }
}

/// The name of a declaration. `<T>` after it is refused: type parameters were
/// parsed, but no function that used one compiled, and a struct's `T` had no
/// operation but being printed.
fn parse_decl_name(p: &mut Parser) -> Symbol {
    let (name, _) = p.expect_ident();
    if p.at(&TokenKind::Lt) {
        let start = p.current_span();
        let mut depth = 0u32;
        while !p.at_line_end() {
            match p.advance().kind {
                TokenKind::Lt => depth += 1,
                TokenKind::Gt => depth -= 1,
                _ => continue,
            }
            if depth == 0 {
                break;
            }
        }
        p.error(
            "NSL has no type parameters: write the type each use needs",
            p.since(start),
            "remove the type parameters",
        );
    }
    name
}

pub fn parse_model_def(p: &mut Parser) -> StmtKind {
    let start = p.advance().span; // model
    let name = parse_decl_name(p);
    let params = p.optional_args(parse_param).unwrap_or_default();
    let mut members = Vec::new();
    p.body(|p| {
        let decorators = parse_decorators(p);
        if p.at(&TokenKind::Fn) {
            members.push(ModelMember::Method(parse_fn_def(p), decorators));
        } else {
            // name: Type = init
            let start = p.current_span();
            let (name, type_ann, init) = parse_field(p);
            let span = p.since(start);
            members.push(ModelMember::LayerDecl { name, type_ann, init, decorators, span });
        }
    });
    StmtKind::ModelDef(ModelDef { name, params, members, span: p.since(start) })
}

/// A `name: Type = value` line.
fn parse_field(p: &mut Parser) -> (Symbol, nsl_ast::types::TypeExpr, Option<nsl_ast::expr::Expr>) {
    let (name, _) = p.expect_ident();
    p.expect(&TokenKind::Colon);
    let type_ann = parse_type(p);
    let value = p.eat(&TokenKind::Eq).then(|| parse_expr(p));
    p.expect_end_of_stmt();
    (name, type_ann, value)
}

pub fn parse_struct_def(p: &mut Parser) -> StmtKind {
    let start = p.advance().span; // struct
    let name = parse_decl_name(p);
    let mut fields = Vec::new();
    p.body(|p| {
        let start = p.current_span();
        let (name, type_ann, default) = parse_field(p);
        fields.push(StructField { name, type_ann, default, span: p.since(start) });
    });
    StmtKind::StructDef(StructDef { name, fields, span: p.since(start) })
}

pub fn parse_enum_def(p: &mut Parser) -> StmtKind {
    let start = p.advance().span; // enum
    let name = parse_decl_name(p);
    let mut variants = Vec::new();
    p.body(|p| {
        let (name, start) = p.expect_ident();
        let fields = p.optional_args(parse_type).unwrap_or_default();
        let value = p.eat(&TokenKind::Eq).then(|| parse_expr(p));
        p.expect_end_of_stmt();
        variants.push(EnumVariant { name, fields, value, span: p.since(start) });
    });
    StmtKind::EnumDef(EnumDef { name, variants, span: p.since(start) })
}

/// `import a.b`, `import a.b as c`, `import a.b.*`, `import a.b.{x, y as z}`
pub fn parse_import(p: &mut Parser) -> StmtKind {
    let start = p.advance().span; // import
    let mut path = vec![p.expect_name().0];
    let mut items = ImportItems::Module;
    while p.eat(&TokenKind::Dot) {
        if p.eat(&TokenKind::Star) {
            items = ImportItems::Glob;
            break;
        }
        if p.at(&TokenKind::LeftBrace) {
            items = ImportItems::Named(parse_braced_items(p));
            break;
        }
        path.push(p.expect_name().0);
    }
    let alias = match items {
        ImportItems::Module => parse_alias(p),
        _ => None,
    };
    StmtKind::Import(ImportStmt { path, items, alias, span: p.since(start) })
}

/// `from a.b import x, y as z`, `from a.b import *`, `from a.b import {x}`
pub fn parse_from_import(p: &mut Parser) -> StmtKind {
    let start = p.advance().span; // from
    let mut module_path = vec![p.expect_name().0];
    while p.eat(&TokenKind::Dot) {
        module_path.push(p.expect_name().0);
    }
    p.expect(&TokenKind::Import);
    let items = if p.eat(&TokenKind::Star) {
        ImportItems::Glob
    } else if p.at(&TokenKind::LeftBrace) {
        ImportItems::Named(parse_braced_items(p))
    } else {
        let mut items = vec![parse_import_item(p)];
        while p.eat(&TokenKind::Comma) {
            items.push(parse_import_item(p));
        }
        ImportItems::Named(items)
    };
    StmtKind::FromImport(FromImportStmt { module_path, items, span: p.since(start) })
}

fn parse_braced_items(p: &mut Parser) -> Vec<ImportItem> {
    p.advance(); // {
    let items = p.comma_list(&TokenKind::RightBrace, parse_import_item);
    p.expect(&TokenKind::RightBrace);
    items
}

fn parse_import_item(p: &mut Parser) -> ImportItem {
    let (name, start) = p.expect_ident();
    ImportItem { name, alias: parse_alias(p), span: p.since(start) }
}

fn parse_alias(p: &mut Parser) -> Option<Symbol> {
    p.eat(&TokenKind::As).then(|| p.expect_ident().0)
}

/// `(a: int, b: float = 0.0, *rest)`
pub fn parse_param_list(p: &mut Parser) -> Vec<Param> {
    p.expect(&TokenKind::LeftParen);
    let params = p.comma_list(&TokenKind::RightParen, parse_param);
    p.expect(&TokenKind::RightParen);
    params
}

fn parse_param(p: &mut Parser) -> Param {
    let start = p.current_span();
    let is_variadic = p.eat(&TokenKind::Star);
    let name = if p.eat(&TokenKind::SelfKw) {
        p.intern("self")
    } else {
        p.expect_ident().0
    };
    let type_ann = p.eat(&TokenKind::Colon).then(|| parse_type(p));
    let default = p.eat(&TokenKind::Eq).then(|| parse_expr(p));
    Param { name, type_ann, default, is_variadic, span: p.since(start) }
}
