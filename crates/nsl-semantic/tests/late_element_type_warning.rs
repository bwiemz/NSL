//! The warning for a `[]` or `{}` read before a store gives it its type.
//!
//! Generated code takes an element of unknown type for an int, so a float, str,
//! list or dict read that way printed an address, aborted or segfaulted.

use nsl_errors::{Diagnostic, FileId, Level};
use nsl_lexer::Interner;

fn diagnostics(source: &str) -> Vec<Diagnostic> {
    let mut interner = Interner::new();
    let (tokens, lexed) = nsl_lexer::tokenize(source, FileId(0), &mut interner);
    assert!(lexed.is_empty(), "{lexed:?}");
    let parsed = nsl_parser::parse(&tokens, &mut interner);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    nsl_semantic::analyze(&parsed.module, &mut interner).diagnostics
}

/// The warnings of `source`, which has no errors.
fn warnings(source: &str) -> Vec<String> {
    let (warnings, errors): (Vec<_>, Vec<_>) =
        diagnostics(source).into_iter().partition(|d| d.level == Level::Warning);
    assert!(errors.is_empty(), "{source}\n{errors:?}");
    warnings.into_iter().map(|d| d.message).collect()
}

fn advises(source: &str, annotation: &str) {
    let found = warnings(source);
    let wanted = format!(
        "is read before its element type is known: annotate it, `{annotation}`"
    );
    assert!(found.len() == 1 && found[0].ends_with(&wanted), "{source}\n{found:?}");
    // Following the advice leaves a program that checks.
    let name = annotation.split(':').next().unwrap();
    let annotated = source.replace(&format!("let {name} = "), &format!("let {annotation} = "));
    assert_ne!(annotated, source);
    assert!(warnings(&annotated).is_empty(), "{annotated}");
}

fn silent(source: &str) {
    let found = warnings(source);
    assert!(found.is_empty(), "{source}\n{found:?}");
}

/// A dict and a list, each read above the store of `value`.
fn read_then_store(value: &str) -> [String; 2] {
    [
        format!("let d = {{}}\nfor i in 0..2:\n    if \"a\" in d:\n        print(d[\"a\"])\n    d[\"a\"] = {value}\n"),
        format!("let xs = []\nfor i in 0..2:\n    if len(xs) > 0:\n        print(xs[0])\n    xs.append({value})\n"),
    ]
}

#[test]
fn a_float_str_list_or_dict_element_is_warned_about() {
    for (value, ty) in [
        ("0.5", "float"),
        ("\"x\"", "str"),
        ("[1]", "List<int>"),
        ("[[0.5]]", "List<List<float>>"),
        ("{\"k\": 1}", "Dict<str, int>"),
        ("{\"k\": [\"s\"]}", "Dict<str, List<str>>"),
    ] {
        let [dict, list] = read_then_store(value);
        advises(&dict, &format!("d: Dict<str, {ty}>"));
        advises(&list, &format!("xs: List<{ty}>"));
    }
}

#[test]
fn an_int_bool_tensor_tuple_struct_or_enum_element_is_not() {
    let prelude = "struct P:\n    x: float\nenum E:\n    A\n    B\n";
    for value in [
        "1",
        "true",
        "zeros([2])",
        "(1.5, 2)",
        "P(x = 1.5)",
        "E.A",
        // Nor one nested in a list or a dict, nor a type not known in full.
        "[zeros([2])]",
        "[(1.5, 2)]",
        "{\"k\": zeros([2])}",
        "[]",
        "{}",
    ] {
        for program in read_then_store(value) {
            silent(&format!("{prelude}{program}"));
        }
    }
}

#[test]
fn an_annotated_container_is_not() {
    silent("let d: Dict<str, float> = {}\nfor i in 0..2:\n    if \"a\" in d:\n        print(d[\"a\"])\n    d[\"a\"] = 0.5\n");
    silent("let xs: List<str> = []\nfor x in xs:\n    print(x)\nxs.append(\"a\")\n");
}

#[test]
fn a_read_after_the_store_is_not() {
    silent("let d = {}\nd[\"a\"] = 0.5\nprint(d[\"a\"])\nd[\"a\"] += 0.5\n");
    silent("let xs = []\nxs.append(\"a\")\nfor x in xs:\n    print(x)\nprint(xs)\n");
    // A store is not a read, and neither is a length or a key test.
    silent("let d = {}\nd[\"a\"] = 0.5\n");
    silent("let xs = []\nfor i in 0..2:\n    if len(xs) == 0 and \"a\" in {\"a\": 1}:\n        xs.append(0.5)\n    xs.append(1.5)\n");
    silent("let d = {}\nif len(d) == 0 and \"a\" not in d:\n    d[\"a\"] = 0.5\n");
}

#[test]
fn a_read_that_never_gets_a_type_is_not() {
    silent("let xs = []\nfor x in xs:\n    print(x)\nprint(xs)\n");
    silent("let d = {}\nif \"a\" in d:\n    print(d[\"a\"])\n");
    // Nor one through another name, which a store to this one does not type.
    silent("fn f():\n    let xs = []\n    print(xs)\nfn g():\n    let xs = []\n    xs.append(0.5)\n");
}

#[test]
fn every_way_of_reading_an_element_is_seen() {
    for read in [
        "print(xs[0])",
        "print(xs[0:1])",
        "xs[0] += 0.5",
        "xs[0] = xs[0]",
        "for x in xs:\n            print(x)",
        "print([x for x in xs])",
        "for (i, x) in enumerate(xs):\n            print(x)",
        "for (a, b) in zip(xs, [1]):\n            print(a)",
        "for x in reversed(xs):\n            print(x)",
        "print(sorted(xs))",
        "print(map(|x: float| x, xs))",
        "print(max(xs))",
        "print(sum(xs))",
        "print(xs)",
        "print(str(xs))",
        "print(f\"{xs}\")",
        "print(1 in xs)",
        "print([xs])",
        "print((xs, 1))",
        "print({\"k\": [xs]})",
        "print(f\"{[xs]}\")",
        "let (a, b) = xs",
    ] {
        let source = format!(
            "let xs = []\nfor i in 0..2:\n    if len(xs) > 0:\n        {read}\n    xs.append(0.5)\n"
        );
        advises(&source, "xs: List<float>");
    }
    advises(
        "let d = {}\nfor i in 0..2:\n    for k in d:\n        print(k)\n    d[\"a\"] = 0.5\n",
        "d: Dict<str, float>",
    );
    advises(
        "let d = {}\nfor i in 0..2:\n    if \"a\" in d:\n        print(d.a)\n    d[\"a\"] = \"x\"\n",
        "d: Dict<str, str>",
    );
}

#[test]
fn a_container_is_warned_about_once_at_its_first_read() {
    let source = "fn main():\n    let d = {}\n    for i in 0..4:\n        if \"a\" in d:\n            d[\"a\"] = d[\"a\"] + 0.5\n            print(d[\"a\"])\n        else:\n            d[\"a\"] = 0.5\n        d[\"b\"] = 1.5\n";
    advises(source, "d: Dict<str, float>");
    let found = diagnostics(source);
    let read = found[0].labels[0].span;
    assert_eq!(read.start.0 as usize, source.find("d[\"a\"] + 0.5").unwrap());

    let two = "let a = []\nlet b = []\nfor i in 0..2:\n    if i > 0:\n        print(a[0] + b[0])\n    a.append(0.5)\n    b.append(1.5)\n";
    assert_eq!(warnings(two).len(), 2);
}

#[test]
fn a_store_in_a_function_below_the_read_counts() {
    advises(
        "let d = {}\nfn show():\n    print(d[\"a\"])\nfn fill():\n    d[\"a\"] = 0.5\nfill()\nshow()\n",
        "d: Dict<str, float>",
    );
}

#[test]
fn no_annotation_is_advised_that_would_not_compile() {
    // With `xs: List<float>`, each of these is a type error.
    for read in [
        "let n: int = xs[0]",
        "for x in xs:\n            total = total + x",
        "print(xs[0] + \"s\")",
    ] {
        silent(&format!(
            "let total = 0\nlet xs = []\nfor i in 0..2:\n    if len(xs) > 0:\n        {read}\n    xs.append(0.5)\n"
        ));
    }
    // Another container's advice stands.
    advises(
        "let xs = []\nlet ys = []\nfor i in 0..2:\n    if i > 0:\n        let n: int = xs[0]\n        print(ys[0])\n    xs.append(0.5)\n    ys.append(0.5)\n",
        "ys: List<float>",
    );
}

#[test]
fn the_advice_is_given_beside_errors_the_annotation_does_not_add() {
    let found = diagnostics(
        "let d = {}\nfor i in 0..2:\n    if \"a\" in d:\n        print(d[\"a\"])\n    d[\"a\"] = 0.5\nprint(missing)\n",
    );
    let levels: Vec<Level> = found.iter().map(|d| d.level).collect();
    assert_eq!(levels, [Level::Error, Level::Warning], "{found:?}");
}

/// A list of `value`s, read by `read` above the store; `before` comes first.
fn list_read(before: &str, value: &str, read: &str) -> String {
    let read = read.replace('\n', "\n        ");
    format!(
        "{before}let xs = []\nfor i in 0..2:\n    if len(xs) > 0:\n        {read}\n    xs.append({value})\n"
    )
}

#[test]
fn a_read_that_is_right_without_the_type_is_not() {
    let str_case = "match xs[0]:\n    case \"a\" | \"b\":\n        print(1)\n    case _:\n        print(2)";
    let show = "fn show(e: str):\n    print(e)\nfn list(e: List<int>):\n    print(e)\n";
    let get = "fn get() -> str:\n    let xs = []\n    for i in 0..2:\n        if len(xs) > 0:\n            return xs[0]\n        xs.append(\"a\")\n    return \"\"\n";
    // Floats are found and compared by their bits.
    for read in ["print(0.5 in xs)", "print(0.5 not in xs)", "print(xs == [0.5])", "print(xs != [0.5])"] {
        silent(&list_read("", "0.5", read));
    }
    // The length of an element with no type is a list's.
    silent(&list_read("", "[0.5]", "print(len(xs[0]))"));
    // A str on the left, or in the patterns, compares as strs.
    for read in ["print(\"a\" == xs[0])", "print(\"a\" != (xs[0]))", "print(\"a\" < xs[0])", str_case] {
        silent(&list_read("", "\"a\"", read));
    }
    // A str, list or dict goes as it is where the type is declared.
    silent(&list_read(show, "\"a\"", "show(xs[0])"));
    silent(&list_read(show, "[1]", "list(xs[0])"));
    silent(&list_read("", "\"a\"", "let y: str = xs[0]\nprint(y)"));
    silent(&list_read("", "{\"k\": 1}", "let y: Dict<str, int> = xs[0]\nprint(y)"));
    silent(get);
    // An empty literal is compared by length, and a typed left operand by type.
    silent(&list_read("", "\"a\"", "print(xs == [])"));
    silent(&list_read("", "\"a\"", "print([\"a\"] == xs)"));
}

#[test]
fn the_same_read_of_another_type_is_warned_about() {
    let float_case = "match xs[0]:\n    case 0.5:\n        print(1)\n    case _:\n        print(2)";
    let bound = "match xs[0]:\n    case \"a\":\n        print(1)\n    case other:\n        print(other)";
    let show = "fn show(e: float):\n    print(e)\n";
    advises(&list_read("", "\"a\"", "print(\"a\" in xs)"), "xs: List<str>");
    advises(&list_read("", "\"a\"", "print(len(xs[0]))"), "xs: List<str>");
    advises(&list_read("", "{\"k\": 1}", "print(len(xs[0]))"), "xs: List<Dict<str, int>>");
    advises(&list_read("", "\"a\"", "print(xs[0] == \"a\")"), "xs: List<str>");
    advises(&list_read("", "\"a\"", bound), "xs: List<str>");
    advises(&list_read("", "0.5", float_case), "xs: List<float>");
    advises(&list_read(show, "0.5", "show(xs[0])"), "xs: List<float>");
    advises(&list_read("", "0.5", "let y: float = xs[0]\nprint(y)"), "xs: List<float>");
    // A list that is read right at one place and wrong at a later one.
    advises(&list_read("", "[0.5]", "print(len(xs[0]))\nprint(xs[0])"), "xs: List<List<float>>");
}

#[test]
fn comparing_whole_containers_without_their_type_is_warned_about() {
    advises(&list_read("", "\"a\"", "print(xs == [\"a\"])"), "xs: List<str>");
    advises(&list_read("", "[0.5]", "print(xs != [[0.5]])"), "xs: List<List<float>>");
    advises(&list_read("", "{\"k\": 1}", "print(xs == [{\"k\": 1}])"), "xs: List<Dict<str, int>>");
}

/// Generated code reads a float through `.key` as its bits, with the
/// annotation too, so annotating is not advised for it.
#[test]
fn a_float_read_through_a_key_is_not() {
    let above = |value: &str, read: &str| {
        format!("let d = {{}}\nfor i in 0..2:\n    if len(d) > 0:\n        {read}\n    d[\"a\"] = {value}\n")
    };
    silent(&above("0.5", "print(d.a)"));
    silent(&above("0.5", "d.a += 1.0"));
    silent(&above("0.5", "print(d[\"a\"])\n        print(d.a)"));
    silent(&above("{\"b\": 0.5}", "print(d.a.b)"));
    silent(&above("{\"b\": 0.5}", "print(d[\"a\"].b)"));
    // A str, list or dict is read right once its type is known.
    advises(&above("\"x\"", "print(d.a)"), "d: Dict<str, str>");
    advises(&above("[0.5]", "print(d.a)"), "d: Dict<str, List<float>>");
    advises(&above("{\"b\": 1}", "print(d.a.b)"), "d: Dict<str, Dict<str, int>>");
    // One such dict does not silence another container.
    let both = format!("{}{}", above("0.5", "print(d.a)"), list_read("", "0.5", "print(xs[0])"));
    advises(&both, "xs: List<float>");
}

/// The warnings' annotations are tried together, and only a set that does not
/// check is split, so what is advised checks as a whole.
#[test]
fn only_the_containers_that_can_be_annotated_are_advised() {
    let mut source = String::new();
    // Every third one appends a list to a list, which has no `+` once typed.
    for i in 0..9 {
        let store = if i % 3 == 1 { "xs[0] += [\"b\"]" } else { "print(1)" };
        source += &format!(
            "fn f{i}():\n    let xs{i} = []\n    for i in 0..2:\n        if len(xs{i}) > 0:\n            print(xs{i})\n            {}\n        xs{i}.append([\"a\"])\n",
            store.replace("xs", &format!("xs{i}"))
        );
    }
    let found = warnings(&source);
    let named: Vec<&str> = found.iter().map(|w| w.split('`').nth(1).unwrap()).collect();
    assert_eq!(named, ["xs0", "xs2", "xs3", "xs5", "xs6", "xs8"], "{found:?}");

    // Each of these checks alone; both together make one list of two types.
    let pair = "let xs = []\nlet ys = []\nfor i in 0..2:\n    if len(xs) > 0:\n        print([xs, ys])\n    xs.append(0.5)\n    ys.append(\"a\")\n";
    advises(pair, "xs: List<float>");
}
