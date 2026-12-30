# NeuralScript Language Specification v0.1

# Section 1 — Syntax & Language Fundamentals

## Design Rationale

NeuralScript (NSL) syntax is designed for immediate familiarity to Python developers while
eliminating Python's pain points: ambiguous scoping, lack of static types, and the GIL.
The syntax is indentation-based with optional type annotations, where the compiler infers
types at compile time. Keywords read like natural English, making ML code self-documenting.

## Formal Grammar (EBNF Subset)

```ebnf
program        ::= (statement NEWLINE)*
statement      ::= declaration | assignment | expression | control_flow | block_stmt
declaration    ::= ('let' | 'const') IDENT (':' type)? '=' expression
assignment     ::= lvalue ('=' | '+=' | '-=' | '*=' | '/=' | '//=' | '%=') expression
lvalue         ::= IDENT | IDENT '[' expression ']' | IDENT '.' IDENT
type           ::= primitive_type | tensor_type | function_type | generic_type
primitive_type ::= 'int' | 'float' | 'bool' | 'str' | 'void' | 'f32' | 'f64'
function_type  ::= '(' type_list? ')' '->' type
generic_type   ::= ('list' | 'dict' | 'Optional') '<' type_list '>'
tensor_type    ::= 'Tensor' '<' shape ',' dtype (',' device)? '>'
shape          ::= '[' dim_list ']'
dim_list       ::= dim (',' dim)*
dim            ::= INT | IDENT | IDENT '=' STRING
dtype          ::= 'fp32' | 'fp16' | 'bf16' | 'fp8' | 'int8' | 'int4' | 'uint8' | 'int32' | 'int64'
device         ::= 'cpu' | 'cuda' | 'metal' | 'rocm' | 'npu' '<' IDENT '>'

control_flow   ::= if_stmt | for_stmt | while_stmt | match_stmt
if_stmt        ::= 'if' expression ':' INDENT block DEDENT ('elif' expression ':' INDENT block DEDENT)* ('else' ':' INDENT block DEDENT)?
for_stmt       ::= 'for' pattern 'in' expression ':' INDENT block DEDENT
while_stmt     ::= 'while' expression ':' INDENT block DEDENT
match_stmt     ::= 'match' expression ':' INDENT pattern_arm+ DEDENT
pattern_arm    ::= 'case' pattern ('|' pattern)* ('if' expression)? ':' INDENT block DEDENT

block_stmt     ::= fn_def | model_def | train_def | kernel_def
fn_def         ::= 'fn' IDENT '(' param_list? ')' ('->' type)? ':' INDENT block DEDENT
param_list     ::= param (',' param)*
param          ::= IDENT (':' type)? ('=' expression)?

expression     ::= pipe_expr | lambda_expr | binary_expr | unary_expr | call_expr | literal
pipe_expr      ::= expression '|>' expression
lambda_expr    ::= '|' (IDENT (':' type)? (',' IDENT (':' type)?)*)? '|' expression
call_expr      ::= expression '(' arg_list? ')'
binary_expr    ::= expression BINOP expression
comparison     ::= expression (CMP expression)+
CMP            ::= '==' | '!=' | '<' | '>' | '<=' | '>=' | 'in'
BINOP          ::= '+' | '-' | '*' | '/' | '//' | '%' | '**' | '@' | 'and' | 'or'
```

## Lexical Rules

- **Indentation**: 4 spaces per level (tabs are a compile error)
- **Comments**: `#` for line comments, `##` for doc comments
- **String literals**: `"double"`, `'single'`, `"""triple"""` for multiline
- **f-strings**: `f"value is {x}"` with compile-time format checking
- **Newlines**: statement terminators (no semicolons)
- **Line continuation**: trailing `\` or implicit inside `()`, `[]`, `{}`

## Keywords (Reserved)

```
let const fn return if elif else for in while break continue
match case import from as true false none and or not is
struct enum self
```

A keyword can still name a member: `node.match`, `import nsl.struct`.

The words that open a block (`model`, `train`, `distill`, `grad`, `quant`,
`kernel`, `dataset`, `datatype`, `serve`) are not reserved. They open a block
where a statement starts with `word Name`, `word:` or `word(...):`, and are
ordinary names everywhere else.

## 10 Annotated Syntax Examples

Examples 1 to 7 and 9 are complete programs, run by the test
`the_spec_examples_run` in `crates/nsl-cli/tests/language.rs`.

### Example 1: Variable Declaration & Type Inference

```nsl
# 'let' declares mutable variables, 'const' declares immutable ones
# Type inference: compiler determines types from right-hand side

let x = 42                      # inferred as int
let name = "NeuralScript"       # inferred as str
let ratio = 3.14                # inferred as float (64-bit)
const MAX_SEQ = 2048            # inferred as int, immutable
const PI: f32 = 3.14159         # explicit type annotation

# Multiple assignment via destructuring
let (a, b, c) = (1, 2.5, "x")   # tuple destructuring
let [head, *rest] = [1, 2, 3]   # list destructuring

# Mutable vs immutable semantics
let counter = 0
counter = counter + 1            # OK: let is mutable
# MAX_SEQ = 4096                 # COMPILE ERROR: const is immutable
```

A module-level `const` whose value is a literal, or arithmetic (`+ - * / // %`,
negation) on literals and earlier such constants, is a compile-time constant:
functions, model methods and field initialisers read it, and a `DataLoader`
keyword that takes a constant accepts it (`batch_size = BATCH`). Other
module-level bindings belong to the program's top level only; a function reads
them through its parameters. (`train(...)` header keys and decorator arguments
still take literals.)

`/` is true division, as in Python 3: `7 / 2` is `3.5`, a float even when both
operands are ints. `//` is floor division (`-7 // 2` is `-4`) and `%` takes the
divisor's sign, for every integer width. An int becomes a float wherever a
float is wanted: `let x: float = 3`, an argument, a `return`. Where an int is
required (a `range` bound, an index, a shape dimension, an `int` parameter) a
float is a type error that asks for `//`; a list literal with a float element
is a list of floats, so `[n / 2, 4]` is not a shape. `x op= y` means `x = x op
y`, so `n /= 2` is an error for an int `n`.

Comparisons chain: `0 < x <= 1` is `0 < x and x <= 1`. The middle of a chain
must be a literal, a name or a field of one, which can be read twice. Numbers
and strings are ordered. Strings, lists, tuples and dicts compare by contents
with `==`, and only with their own type. `in` looks for a value in a list or
tuple, a key in a dict, or a substring in a str. A number other than zero, and
a string or container that is not empty, count as true.

A list holds one type of element and a dict maps strings to one type of value.
Ints and floats in one list are all floats; other mixtures are errors. Dicts
keep insertion order. Strings are indexed, sliced and measured in characters.
`len`, `sum`, `mean`, `min`, `max` and `sorted` take a list.

An index into a tensor drops its axis and a slice keeps it: `t[0]` is a row,
`t[1:3, 0]` the first column of two rows, each a new tensor. An index for every
axis reads or writes one element, a number. A loop over a tensor visits its rows.

### Example 2: Function Definition with Type Annotations

```nsl
# Functions use 'fn' keyword. All types are checked at compile time.

fn add(a: int, b: int) -> int:
    return a + b

fn sigmoid(x: float) -> float:
    return 1.0 / (1.0 + exp(-x))

# Named arguments are written in the order the parameters are declared
print(add(a = 1, b = 2))
```

A parameter without a type annotation is a tensor. Passing it a number, a
string or a container is an error that asks for the annotation. A function
without `->` returns nothing. Default parameter values, generic functions
(`fn f<T>`) and variadic parameters are not supported.

The statements outside functions are the program. A program without any runs
its `fn main()`, if it has one, or the `main` it imports by name
(`from train import main`); the `main` of a module it only takes other names
from is not run. `const` declarations do not count as
statements, so `main` still runs with them, unless a `const` or a definition
other than `main` itself names `main`: a `const` may call it that way, and it
is not run a second time. A program with other statements runs those and not
`main`, so a `fn main` that nothing calls is a compile error.

### Example 3: For Loops and Iteration

```nsl
# Range-based for loop (exclusive upper bound)
for i in 0..100:
    print(f"step {i}")

# Inclusive range
for i in 0..=99:
    print(f"step {i}")

# Every second number, and backwards
for i in range(0, 100, 2):
    print(f"even: {i}")
for i in range(10, 0, -1):
    print(i)

# A list, with or without the position
let names = ["alice", "bob", "charlie"]
for name in names:
    print(name)
for (idx, name) in enumerate(names):
    print(f"{idx}: {name}")

# Two lists side by side
for (x, y) in zip([1, 2], [0.5, 1.5]):
    print(x * y)

# A dict gives its keys, in insertion order; a string its characters
let ages = {"ann": 3, "bo": 4}
for who in ages:
    print(who, ages[who])

# List comprehension
let squares = [x * x for x in 0..10 if x % 2 == 0]
```

A range in a `for` loop or a comprehension is counted, not stored: `for i in
0..1000000000` allocates nothing.

### Example 4: While Loop and Break/Continue

```nsl
let loss = 1.0
let epoch = 0
while loss > 0.01:
    loss /= 2
    epoch += 1
    if epoch > 1000:
        print("early stopping")
        break
```

### Example 5: If/Elif/Else and Ternary

```nsl
const MAX_SEQ = 2048
let batch_size = 32

# Standard conditional
if batch_size > 64:
    print("large batch")
elif batch_size > 16:
    print("medium batch")
else:
    print("small batch")

# If as an expression: each branch is a block whose last line is its value
let (step, warmup_steps, base_lr) = (10, 100, 0.001)
let lr = if step < warmup_steps:
    base_lr * step / warmup_steps
else:
    base_lr

# Guard clauses
fn validate_shape(t: Tensor<[_, _], fp32>) -> bool:
    if t.shape[0] == 0:
        return false
    if t.shape[1] > MAX_SEQ:
        return false
    return true
```

### Example 6: Pattern Matching

```nsl
enum Activation:
    Relu
    Gelu
    Silu

fn describe(act: Activation) -> str:
    match act:
        case Activation.Relu:
            return "piecewise linear"
        case Gelu:                  # the enum's name can be left out
            return "smooth"
        case _:
            return "something else"

fn size(n: int) -> str:
    match n:
        case 0:
            return "none"
        case 1 | 2:                 # either value
            return "few"
        case k if k < 0:            # binds the value, with a guard
            return "negative"
        case _:
            return "many"
```

A pattern is a literal, an enum variant, a name (which binds the value), `_`,
or alternatives of these. Arms are tried in order. A name that is not a variant
of the enum being matched is an error, not a catch-all.

### Example 7: Closures and First-Class Functions

```nsl
# Lambda syntax uses |params| body
let double = |x: int| x * 2
let add = |a: int, b: int| a + b

# Functions are first-class values
fn apply(f: (int) -> int, x: int) -> int:
    return f(x)

let result = apply(double, 21)          # 42
let same = apply(|x| x * 2, 21)         # x is an int: `apply` says so

# A lambda copies the variables it uses when it is made
let scale = 0.1
let scaled = map(|x| x * scale, [1.0, 2.0])      # [0.1, 0.2]
let evens = filter(|x| x % 2 == 0, [1, 2, 3, 4]) # [2, 4]
```

A lambda's body is one expression. Its parameters take their types from the
function they are passed to, from the list in `map` and `filter`, or from an
annotation (`let f: (int) -> int = |x| x + 1`).

### Example 8: Pipe Operator for ML Chains

```nsl
# The |> operator passes the left value as the first argument to the right function.
# This makes model pipelines read left-to-right instead of inside-out.

let output = input
    |> embedding
    |> positional_encode
    |> transformer_block
    |> layer_norm
    |> lm_head
    |> softmax(dim=-1)

# Without pipe (nested calls — harder to read):
# let output = softmax(lm_head(layer_norm(transformer_block(positional_encode(embedding(input))))), dim=-1)

# Pipe with partial application
let preprocessed = raw_text
    |> tokenizer.encode
    |> pad(max_len=2048)
    |> to_tensor(dtype=int32)
    |> to_device(cuda)
```

### Example 9: Structs and Enums

```nsl
# Struct definition
struct TrainConfig:
    lr: float
    batch_size: int

# Every field is given, in order; the names are optional
let config = TrainConfig(lr = 1e-4, batch_size = 32)
config.batch_size = 64
print(config.lr, config.batch_size)

# Enums name a fixed set of values
enum Schedule:
    Constant
    Cosine
let schedule = Schedule.Cosine
print(schedule == Schedule.Constant)    # false
```

### Example 10: Modules, Imports, and Visibility

```nsl
# File: models/attention.nsl

# Public items are accessible outside the module
pub fn scaled_dot_product(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    let d_k = q.shape[-1].to_f32()
    let scores = (q @ k.transpose(-2, -1)) / d_k.sqrt()
    let weights = softmax(scores, dim=-1)
    return weights @ v

# Private helper — only accessible within this module
fn _apply_mask(scores: Tensor, mask: Tensor) -> Tensor:
    return scores.masked_fill(mask == 0, -1e9)

# Importing from another module
import nsl.nn.{Linear, LayerNorm, Dropout}
from models.feedforward import MLP

# Re-export pattern
pub import models.attention.{scaled_dot_product as sdp}

# Conditional import (compile-time feature flag)
#[cfg(feature = "flash_attn")]
import nsl.nn.flash_attention as flash_attn
```

Two modules of a program may define the same name. Each module's code means
its own definition or the one it imports, and `from m import f as g` imports
`f` under the name `g`: a program can define its own `MLP` and still import
`Linear` from `nsl.nn.layers`, which has an `MLP` of its own.

## Design Tensions & Tradeoffs

1. **Indentation vs Braces**: We chose indentation for Python familiarity, but this
   makes copy-paste from web sources error-prone. Mitigation: the formatter (`nsl fmt`)
   auto-fixes indentation, and the compiler gives precise column-level errors.

2. **Type Inference vs Explicit Types**: Heavy inference risks "spooky action at a distance"
   where changing one line changes inferred types elsewhere. Mitigation: the compiler always
   infers the most specific type and warns when inference crosses module boundaries. Public
   API functions require explicit return type annotations.

3. **`let` mutability**: Unlike Rust's `let` (immutable by default), NSL's `let` is mutable
   by default for Python ergonomics. `const` provides immutability. This is a conscious
   tradeoff of safety for approachability. We may revisit this in v2.

4. **Pipe operator precedence**: `|>` binds looser than all arithmetic operators but tighter
   than comparison operators. This matches Elixir/F# conventions and reads naturally for
   ML pipelines.
