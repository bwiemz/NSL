//! What `nsl check` says about f-string format specs, and about layer names
//! that used to be declared as builtins nothing implemented.

use nsl_errors::{Diagnostic, FileId, Level};
use nsl_lexer::Interner;

fn errors(src: &str) -> Vec<Diagnostic> {
    let mut interner = Interner::new();
    let (tokens, lex) = nsl_lexer::tokenize(src, FileId(0), &mut interner);
    assert!(lex.is_empty(), "lex errors: {lex:?}");
    let parsed = nsl_parser::parse(&tokens, &mut interner);
    assert!(parsed.diagnostics.is_empty(), "parse errors: {:?}", parsed.diagnostics);
    nsl_semantic::analyze(&parsed.module, &mut interner)
        .diagnostics
        .into_iter()
        .filter(|d| d.level == Level::Error)
        .collect()
}

fn messages(src: &str) -> Vec<String> {
    errors(src).into_iter().map(|d| d.message).collect()
}

#[test]
fn specs_that_fit_their_values_check_clean() {
    let src = "let x = 1.5\nlet n = 3\nlet s = \"a\"\nlet ok = true\n\
               print(f\"{x:.4f} {x:>10.3e} {n:05d} {n:.2f} {n:,} {s:<8} {ok:d} {x:.1%}\")\n";
    assert_eq!(messages(src), Vec::<String>::new());
}

#[test]
fn a_spec_that_does_not_fit_its_value_is_an_error_naming_it() {
    for (value, spec, expected) in [
        ("1.5", "d", "`d` does not format a float"),
        ("\"a\"", ".2f", "`f` formats a number, not a string"),
        ("1.5", ".4q", "`q` is not supported"),
        ("1", ".2d", "an integer takes no precision"),
    ] {
        let found = messages(&format!("let v = {value}\nprint(f\"{{v:{spec}}}\")\n"));
        assert_eq!(found.len(), 1, "{value}:{spec}: {found:?}");
        assert!(found[0].contains(expected), "{value}:{spec}: {found:?}");
    }
}

#[test]
fn an_unimported_layer_name_says_where_it_is() {
    for (name, module) in [
        ("Linear", "nsl.nn.layers"),
        ("Embedding", "nsl.nn.layers"),
        ("LayerNorm", "nsl.nn.norms"),
        ("Dropout", "nsl.nn.dropout"),
    ] {
        let found = errors(&format!("let l = {name}(4)\n"));
        assert_eq!(found.len(), 1, "{name}: {found:?}");
        assert_eq!(found[0].message, format!("undefined variable `{name}`"));
        let note = format!("`from {module} import {name}`");
        assert!(found[0].notes.iter().any(|n| n.contains(&note)), "{name}: {:?}", found[0].notes);
    }
}

#[test]
fn a_layer_nsl_does_not_have_says_so() {
    for name in ["Conv1d", "Conv2d", "BatchNorm", "MultiheadAttention"] {
        let found = errors(&format!("let l = {name}(4)\n"));
        assert_eq!(found.len(), 1, "{name}: {found:?}");
        assert_eq!(found[0].message, format!("undefined variable `{name}`"));
        assert!(found[0].notes.iter().any(|n| n.contains("not implemented")), "{:?}", found[0].notes);
    }
}

#[test]
fn a_program_may_define_its_own_model_of_a_layer_name() {
    let src = "model Linear(n: int):\n    fn forward(self, x: Tensor) -> Tensor:\n        return x\n\
               let l = Linear(4)\n";
    assert_eq!(messages(src), Vec::<String>::new());
}
