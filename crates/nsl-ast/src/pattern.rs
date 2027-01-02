use serde::Serialize;

use crate::arena::{ExprId, PatternSlice, SymbolSlice};
use crate::Symbol;

#[derive(Debug, Clone, Copy, Serialize)]
pub enum PatternKind {
    /// Variable binding: `x`
    Ident(Symbol),
    /// Wildcard: `_`
    Wildcard,
    /// Literal pattern: `0`, `"hello"`, `true`, `none`
    Literal(ExprId),
    /// Tuple destructuring: `(a, b)`
    Tuple(PatternSlice),
    /// List destructuring: `[a, b, *rest]`
    List(PatternSlice),
    /// Enum/struct constructor: `Some(x)`, `Err(e)`, `Color.Red`
    Constructor {
        path: SymbolSlice,
        args: PatternSlice,
    },
    /// Rest/spread: `*rest`
    Rest(Option<Symbol>),
    /// Or pattern: `1 | 2 | 3`
    Or(PatternSlice),
}
