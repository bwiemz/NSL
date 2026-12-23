//! What NSL programs mean: small programs run through `nsl run` and compared
//! with the output the language rules call for, and programs `nsl check` must
//! refuse. Each case here once printed something else, crashed, or stopped
//! the compiler.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn nsl(command: &str, name: &str, source: &str) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let file: PathBuf = dir.path().join(format!("{name}.nsl"));
    std::fs::write(&file, source).unwrap();
    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg(command)
        .arg(&file)
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", stdlib)
        .output()
        .expect("spawn nsl")
}

/// `cases` are `line of NSL => what it prints`, run as one program.
#[track_caller]
fn prints(name: &str, setup: &str, cases: &[(&str, &str)]) {
    let mut source = format!("{setup}\n");
    let mut expected = String::new();
    for (code, output) in cases {
        source += code;
        source += "\n";
        if !output.is_empty() {
            expected += output;
            expected += "\n";
        }
    }
    let out = nsl("run", name, &source);
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{name} failed:\n{stderr}\n{stdout}");
    assert_eq!(stdout, expected, "{name} printed something else; stderr:\n{stderr}");
}

/// Each program must be refused with an error containing the given text.
#[track_caller]
fn refused(cases: &[(&str, &str)]) {
    for (source, message) in cases {
        let out = nsl("check", "refused", source);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "accepted:\n{source}");
        assert!(stderr.contains(message), "expected `{message}` for:\n{source}\ngot:\n{stderr}");
    }
}

#[test]
fn numbers() {
    prints(
        "numbers",
        "fn one() -> float:\n    return 1\nlet n = 7\nlet f = 1.5",
        &[
            ("print(7 / 2, 7 // 2, -7 // 2, -7 % 3, 2 ** 3, 2.0 ** 0.5)", "3.5 3 -4 2 8 1.4142135623730951"),
            ("print(1 < 2.5, 3 // 2.0, 1 + 0.5)", "true 1 1.5"),
            ("n //= 2\nprint(n)", "3"),
            ("n %= 2\nprint(n)", "1"),
            ("f += 1\nprint(f)", "2.5"),
            ("f = 4\nf /= 8\nprint(f)", "0.5"),
            ("let g: float = 3\nprint(g / 2)", "1.5"),
            ("print(one() / 2)", "0.5"),
            ("print(0.0 <= 5.0 <= 1.0, 0 < 5 < 10, 1 < 3 < 2)", "false true false"),
            ("print(sum([1, 2, 3]) + 1, sum([0.5, 1.0]), sum([true, true]), mean([1, 2]))", "7 1.5 2 1.5"),
            ("print(min(3, 1, 2), max(1, 2.5) + 1, min([4, 2, 3]), max([0.5, 1.5]))", "1 3.5 2 1.5"),
            ("print(abs(-3) + 1, abs(-0.5), sqrt(9), floor(2.75))", "4 0.5 3 2"),
        ],
    );
}

#[test]
fn strings() {
    prints(
        "strings",
        "let ab = \"a\" + \"b\"",
        &[
            ("print(ab == \"ab\", \"apple\" < \"banana\", \"b\" < \"a\")", "true true false"),
            ("print(\"ell\" in \"hello\", \"x\" in \"hello\", ab in [\"ab\"])", "true false true"),
            ("print(\"hello\"[1], \"hello\"[-1], \"hello\"[1:3])", "e o el"),
            ("for c in \"hi\":\n    print(c)", "h\ni"),
            ("print(len(\"h\u{e9}llo\"), \"h\u{e9}llo\"[1], \"h\u{e9}llo\"[::-1])", "5 \u{e9} oll\u{e9}h"),
            ("print(max([\"b\", \"c\", \"a\"]), len([]), len({\"a\": 1}))", "c 0 1"),
            ("if \"\":\n    print(\"wrong\")", ""),
            ("print(not \"\", not ab)", "true false"),
            ("let x = 1 ## a comment after code\nprint(x)", "1"),
        ],
    );
}

#[test]
fn containers() {
    prints(
        "containers",
        "let xs = [1.5, 2.5]\nlet d = {\"a\": 1.5}\nlet empty = []\n\
         fn first(v: list<float>) -> float:\n    return v[0]",
        &[
            ("print(xs, xs[1], [[1, 2], [3]], (1, \"two\", 3.5))", "[1.5, 2.5] 2.5 [[1, 2], [3]] (1, \"two\", 3.5)"),
            ("print(zeros([2, 3]).shape, [true, false])", "[2, 3] [true, false]"),
            ("print([1, 2] == [1, 2], [1] == [2], [\"a\"] != [\"b\"])", "true false true"),
            ("xs[0] *= 2\nxs.append(4)\nprint(xs, xs[0:1], 4.0 in xs)", "[3, 2.5, 4] [3] true"),
            ("d[\"a\"] += 1\nd[\"b\"] = 0.25\nprint(d, \"b\" in d)", "{\"a\": 2.5, \"b\": 0.25} true"),
            ("for k in d:\n    print(k, d[k])", "a 2.5\nb 0.25"),
            ("empty.append(1.25)\nprint(empty)", "[1.25]"),
            ("print(sorted([2.5, -1.0, 2.0]), sorted([\"b\", \"a\"]))", "[-1, 2, 2.5] [\"a\", \"b\"]"),
            ("print(first([1, 2]) / 2)", "0.5"),
            ("let (a, b) = (1, 2.5)\nprint(a + b)", "3.5"),
            ("assert_eq([1, 2], [1, 2])", ""),
        ],
    );
}

/// A slot holds a float by its bits, so an int stored where a float is read
/// (or the reverse) prints another number, with no error.
#[test]
fn ints_and_floats_mixed_inside_containers() {
    prints(
        "mixed",
        "fn total(p: (float, float)) -> float:\n    return p[0] + p[1]\n\
         fn pair() -> (float, int):\n    return (1, 2)",
        &[
            ("let p: (float, float) = (1, 2)\nprint(p, p[0] / 2, total((3, 4)), pair())", "(1, 2) 0.5 7 (1, 2)"),
            ("let e: list<(float, int)> = [(1, 2)]\nprint(e)", "[(1, 2)]"),
            ("let ps = [(1, 2.5), (2, 3)]\nfor (a, b) in ps:\n    print(a, b / 2)", "1 1.25\n2 1.5"),
            ("print([[1, 2], [3.5, 4.0]], [[], [1.5]], [[1.5], []])", "[[1, 2], [3.5, 4]] [[], [1.5]] [[1.5], []]"),
            ("print({\"a\": [1], \"b\": [0.5]}, {\"a\": (1, 2.5), \"b\": (2.5, 1)}[\"b\"][0])", "{\"a\": [1], \"b\": [0.5]} 2.5"),
            ("for (t, s) in [(ones([2]), 1.5), (ones([3]), 2.5)]:\n    print(t.shape, s)", "[2] 1.5\n[3] 2.5"),
            ("for x in (2.5, 1.0):\n    print(x)", "2.5\n1"),
            ("print(1 in (2.5, 1.0), 2 in (1, 3))", "true false"),
        ],
    );
    refused(&[
        ("for x in (2.5, 1):\n    print(x)\n", "its elements have different types"),
        ("print([x for x in (2.5, 1)])\n", "its elements have different types"),
        ("print(1 in (2.5, 1))\n", "`in` cannot search (float, int)"),
        ("print(2 in (1, 2.0))\n", "`in` cannot search (int, float)"),
        ("let xs = [1, 2]\nprint([xs, [1.5]])\n", "list elements have different types"),
        ("print([(1, 2.5), (\"a\", 1.5)])\n", "list elements have different types"),
    ]);
}

#[test]
fn functions_as_values() {
    prints(
        "functions",
        "let k = 10\nfn square(x: float) -> float:\n    return x * x",
        &[
            ("print(map(|x| x * 2.5, [1.0, 2.0]))", "[2.5, 5]"),
            ("print(map(|x| x * k, [1, 2]))", "[10, 20]"),
            ("print(map(square, [1, 2, 3]))", "[1, 4, 9]"),
            ("print(filter(|x| x > 1.5, [1.0, 2.0]))", "[2]"),
            ("for (i, x) in enumerate([0.5, 1.5]):\n    print(i, x)", "0 0.5\n1 1.5"),
            ("for (n, s) in zip([0.5], [\"a\"]):\n    print(n, s)", "0.5 a"),
        ],
    );
}

#[test]
fn loops() {
    prints(
        "loops",
        "let s = 0",
        &[
            ("for i in 0..5:\n    s += i\nprint(s)", "10"),
            ("for i in range(10, 0, -4):\n    print(i)", "10\n6\n2"),
            ("for i in 1..=2:\n    for _ in 0..2:\n        print(i)", "1\n1\n2\n2"),
            ("print([y for row in [[1, 2], [3]] for y in row if y != 2])", "[1, 3]"),
            ("for i in 0..10:\n    if i % 2 == 0:\n        continue\n    if i > 4:\n        break\n    print(i)", "1\n3"),
            // A range is counted, not built: this list would be 8 GB.
            ("for i in 0..1000000000:\n    if i == 3:\n        break\nprint(\"done\")", "done"),
        ],
    );
}

#[test]
fn matching() {
    prints(
        "matching",
        "enum Color:\n    Red\n    Green\n    Blue\n\
         fn size(n: int) -> str:\n    match n:\n        case 1 | 2:\n            return \"small\"\n        \
         case x if x > 100:\n            return \"big\"\n        case -1:\n            return \"negative\"\n        \
         case _:\n            return \"medium\"",
        &[
            ("print(size(2), size(3), size(-1), size(101))", "small medium negative big"),
            ("match \"te\" + \"xt\":\n    case \"text\":\n        print(\"text\")\n    case _:\n        print(\"wrong\")", "text"),
            ("match Color.Blue:\n    case Red | Green:\n        print(\"wrong\")\n    case Blue:\n        print(\"blue\")", "blue"),
            ("print(Color.Red == Color.Red, Color.Red == Color.Green)", "true false"),
        ],
    );
}

#[test]
fn structs_models_and_shapes() {
    prints(
        "fields",
        "struct P:\n    x: float\n    n: int\n\
         model Net:\n    scale: float = 2\n    n: int = 3\n\n    fn bump(self):\n        self.n += 1\n        self.scale /= 4\n\
         fn rows(t: Tensor<[_, _], f32>) -> int:\n    return t.shape[0]\n\
         let p = P(x = 1, n = 2)\nlet m = Net()",
        &[
            ("p.x += 0.5\np.n *= 3\nprint(p.x, p.n)", "1.5 6"),
            ("p.x = 2\nprint(p.x)", "2"),
            ("m.bump()\nprint(m.n, m.scale)", "4 0.5"),
            ("print(rows(zeros([2, 3])))", "2"),
            ("let _ = rows(zeros([1, 1]))", ""),
        ],
    );
}

/// The compiler opened the file `load_safetensors` names, so a program that
/// writes the file first did not compile.
#[test]
fn a_program_loads_the_weights_it_saved() {
    prints(
        "round_trip",
        "let weights = {scale: full([2], 1.5)}\nsave_safetensors(weights, \"saved.safetensors\")",
        &[
            ("let loaded = load_safetensors(\"saved.safetensors\")", ""),
            ("print(loaded[\"scale\"])", "tensor([1.5, 1.5])"),
        ],
    );
    let out = nsl("run", "missing", "let w = load_safetensors(\"missing.safetensors\")\nprint(\"loaded\")\n");
    assert!(!out.status.success());
    assert!(!String::from_utf8_lossy(&out.stdout).contains("loaded"));
    assert!(String::from_utf8_lossy(&out.stderr).contains("missing.safetensors"));
}

#[test]
fn programs_without_a_meaning_are_refused() {
    let color = "enum Color:\n    Red\n    Green\nlet c = Color.Red\n";
    let typo = format!("{color}match c:\n    case Redd:\n        print(1)\n");
    let member = format!("{color}print(Color.Bleu)\n");
    let point = "struct P:\n    x: float\n    n: int\n";
    let swapped = format!("{point}let p = P(n = 2, x = 1)\n");
    let missing = format!("{point}let p = P(1.0)\n");
    let compared = format!("{point}let p = P(1.0, 2)\nprint(p == p)\n");
    refused(&[
        (&typo, "`Color` has no variant `Redd`"),
        (&member, "`Color` has no variant `Bleu`"),
        (&swapped, "passed in position 1"),
        (&missing, "P has 2 fields, but 1 were given"),
        (&compared, "cannot compare P and P"),
        ("let x = 7\nx /= 2\n", "`/=` gives float, but the target is int"),
        ("print(zeros([2]).sum() > 0.5)\n", "`>` cannot compare tensors"),
        ("print(\"a\" < 1)\n", "`<` cannot compare str and int"),
        ("print([1] < [2])\n", "`<` cannot compare list<int> and list<int>"),
        ("print(1 in [\"a\"])\n", "`in` cannot look for int"),
        ("let a = 1\nprint(a is a)\n", "NSL has no `is` operator"),
        ("print([1.5, \"a\"])\n", "list elements have different types"),
        ("let xs = [1]\nxs.append(\"a\")\n", "cannot append str to a list of int"),
        ("for i in 5:\n    print(i)\n", "cannot loop over int"),
        ("for v in (1, \"a\"):\n    print(v)\n", "its elements have different types"),
        ("print((1, 2)[2])\n", "index 2 is out of range for a tuple of 2"),
        ("print(map(|x| x, [1], [2]))\n", "takes exactly 2 arguments, not 3"),
        ("let x = 1\nif true:\n    let x = 2.5\nprint(x)\n", "`x` is int outside this block"),
        ("print(len(5))\n", "int has no `len`"),
        ("print(len(zeros([2])))\n", "a tensor's sizes are in `x.shape`"),
        ("print(sum([\"a\"]))\n", "`sum` cannot reduce list<str>"),
        ("print(min(1, \"a\"))\n", "`min` compares numbers"),
        ("print(0 < len([1]) < 5)\n", "the middle of a chained comparison must be a simple value"),
        ("match 1:\n    case \"a\":\n        print(1)\n", "cannot compare int and str"),
    ]);
}

/// The syntax examples of `spec/01-syntax-fundamentals.nsl.md`, except the
/// ones about pipelines and modules, which name models and files that do not
/// exist.
#[test]
fn the_spec_examples_run() {
    let spec = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/01-syntax-fundamentals.nsl.md");
    let text = std::fs::read_to_string(spec).unwrap().replace("\r\n", "\n");
    let mut run = Vec::new();
    for example in text.split("\n### Example ").skip(1) {
        let number = example.split(':').next().unwrap();
        if matches!(number, "8" | "10") {
            continue;
        }
        let code = example.split("```nsl\n").nth(1).unwrap().split("```").next().unwrap();
        let out = nsl("run", "example", code);
        assert!(out.status.success(), "example {number}:\n{}", String::from_utf8_lossy(&out.stderr));
        run.push(number.to_string());
    }
    assert_eq!(run, ["1", "2", "3", "4", "5", "6", "7", "9"]);
}

#[test]
fn parameters_take_their_types_from_use() {
    prints(
        "parameters",
        "fn apply(f: (int) -> int, x: int) -> int:\n    return f(x)\nfn double(x: int) -> int:\n    return x * 2",
        &[
            ("print(apply(double, 4), apply(|x| x + 1, 4))", "8 5"),
            ("let g: (float) -> float = |x| x / 2\nprint(g(3))", "1.5"),
            ("let k = 1\nlet add_k = |x: int| x + k\nk = 100\nprint(add_k(1))", "2"),
            ("print(map(double, [1, 2]), filter(|x| x > 1, [1, 2]))", "[2, 4] [2]"),
            ("if true:\n    fn double(x: float) -> float:\n        return x + 0.5\n    print(double(1.0))\nprint(double(3))", "1.5\n6"),
            ("if true:\n    fn sum(x: int) -> int:\n        return x + 1\n    print(sum(1))\nprint(sum([1, 2]))", "2\n3"),
        ],
    );
    refused(&[
        ("let f = |x| x * 2\nprint(f(3))\n", "annotate the parameter: `x: int`"),
        ("fn f(x) -> int:\n    return 1\nprint(f(1.5))\n", "annotate the parameter: `x: float`"),
        ("fn f(x) -> int:\n    return 1\nlet t = zeros([2])\nprint(f(t, t))\n", "too many arguments"),
    ]);
}

/// A program may be definitions only, and may use names the C library has.
#[test]
fn programs_and_symbol_names() {
    let out = |source: &str| {
        let out = nsl("run", "symbols", source);
        assert!(out.status.success(), "{source}\n{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    assert_eq!(out("fn f() -> int:\n    return 1\n"), "");
    assert_eq!(out("fn main():\n    print(1)\n"), "1\n");
    assert_eq!(out("fn main() -> int:\n    return 2\nprint(main())\n"), "2\n");
    let clash = "fn write(a: int) -> int:\n    return a\nfn malloc(a: int) -> int:\n    return a\nprint(write(malloc(3)))\n";
    assert_eq!(out(clash), "3\n");
    assert_eq!(out(&format!("from nsl.optim.schedulers import constant_lr\n{clash}")), "3\n");
}
