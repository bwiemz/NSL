//! Which argument of an array builtin fills which parameter.
//!
//! Calls bind by position in NSL, but these builtins take the optional
//! arguments NumPy and PyTorch users name (`x.sum(keepdim=true)`), so they are
//! bound here, once, for the checker and for codegen.

use nsl_ast::Symbol;
use nsl_ast::expr::Arg;

/// The accepted names of one parameter, the first being the one in messages.
type Param = &'static [&'static str];

const INPUT: Param = &["input", "x"];
const DIM: Param = &["dim", "axis"];
const KEEPDIM: Param = &["keepdim", "keepdims"];

/// An array builtin's parameters, those of the method form `x.name(..)` when
/// `method`, and how many of the leading ones a call must give. `None` when
/// `name` is not an array builtin.
fn signature(name: &str, method: bool) -> Option<(&'static [Param], usize)> {
    let reduction: &[Param] = &[INPUT, DIM, KEEPDIM];
    let (params, required): (&[Param], usize) = match name {
        "sum" | "mean" | "max" | "min" | "argmax" | "argmin" | "reduce_max" => (reduction, 1),
        "floor" | "ceil" | "round" => (&[INPUT], 1),
        "zeros_like" | "ones_like" if !method => (&[INPUT], 1),
        "full_like" if !method => (&[INPUT, &["fill_value", "value"]], 2),
        "one_hot" if !method => (&[&["indices", "input"], &["num_classes"]], 2),
        "cast_like" if !method => (&[INPUT, &["like", "other"]], 2),
        "half_to_f32" if !method => (&[INPUT], 1),
        "tensor" if !method => (&[&["data"]], 1),
        "randint" if !method => (&[&["low"], &["high"], &["size", "shape"]], 0),
        "randperm" if !method => (&[&["n"]], 1),
        "eye" if !method => (&[&["n"], &["m"]], 1),
        "linspace" if !method => (&[&["start"], &["end", "stop"], &["steps", "num"]], 3),
        _ => return None,
    };
    // The method form has its receiver already.
    Some(if method {
        (&params[1..], required - 1)
    } else {
        (params, required)
    })
}

/// Whether `name` is an array builtin, or an array method when `method`.
pub fn is_array_builtin(name: &str, method: bool) -> bool {
    signature(name, method).is_some()
}

/// Whether `name` makes a tensor from plain numbers, shapes or lists, so the
/// array builtin applies whatever its first argument is.
pub fn is_array_constructor(name: &str) -> bool {
    matches!(name, "tensor" | "randint" | "randperm" | "eye" | "linspace")
}

/// `args` in parameter order, `None` where a parameter is not given. `resolve`
/// spells a name's symbol. The error is the message and the index of the
/// argument at fault.
pub fn bind_array_args<'a, 's>(
    name: &str,
    method: bool,
    args: &'a [Arg],
    resolve: impl Fn(Symbol) -> &'s str,
) -> Result<Vec<Option<&'a Arg>>, (String, Option<usize>)> {
    let Some((params, required)) = signature(name, method) else {
        return Err((format!("`{name}` is not an array builtin"), None));
    };
    let mut bound: Vec<Option<&Arg>> = vec![None; params.len()];
    // `randint(high, size)` leaves out `low`, as PyTorch's does.
    let no_low = name == "randint"
        && args.len() == 2
        && args.iter().all(|a| a.name.map(&resolve) != Some("low"));
    let mut next = usize::from(no_low);
    let mut named = false;
    for (i, arg) in args.iter().enumerate() {
        let slot = match arg.name {
            None if named => {
                return Err((
                    format!("`{name}`: a positional argument follows a named one"),
                    Some(i),
                ));
            }
            None => {
                next += 1;
                next - 1
            }
            Some(sym) => {
                named = true;
                let given = resolve(sym);
                if given == "dtype" {
                    return Err((
                        format!(
                            "`{name}` takes no `dtype`: annotate the variable instead, as in \
                             `let x: Tensor<[3], f64> = ...`"
                        ),
                        Some(i),
                    ));
                }
                match params.iter().position(|names| names.contains(&given)) {
                    Some(slot) => slot,
                    None => {
                        let known: Vec<&str> = params.iter().map(|names| names[0]).collect();
                        return Err((
                            format!(
                                "`{name}` has no parameter `{given}`; its parameters are {}",
                                known.join(", ")
                            ),
                            Some(i),
                        ));
                    }
                }
            }
        };
        let Some(place) = bound.get_mut(slot) else {
            return Err((
                format!(
                    "`{name}` takes at most {} arguments, not {}",
                    params.len(),
                    args.len()
                ),
                Some(i),
            ));
        };
        if place.is_some() {
            return Err((
                format!("`{name}`: `{}` is given twice", params[slot][0]),
                Some(i),
            ));
        }
        *place = Some(arg);
    }
    // `randint` requires its bounds and shape by name, not by position.
    let missing = if name == "randint" {
        [1, 2].into_iter().find(|&i| bound[i].is_none())
    } else {
        (0..required).find(|&i| bound[i].is_none())
    };
    if let Some(i) = missing {
        return Err((format!("`{name}` needs `{}`", params[i][0]), None));
    }
    Ok(bound)
}
