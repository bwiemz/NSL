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

/// A list of floats, read by `read` above the store.
fn float_list(read: &str) -> String {
    format!("let xs = []\nfor i in 0..2:\n    if len(xs) > 0:\n        {read}\n    xs.append(0.5)\n")
}

#[test]
fn a_read_that_is_shown_or_put_back_is_warned_about() {
    for read in [
        "print(xs[0])",
        "print(xs[0:1])",
        "xs[0] += 0.5",
        "xs[0] = xs[0]",
        "xs.append(xs[0] * 2.0)",
        "for x in xs:\n            print(x)",
        "print(sorted(xs))",
        "print(max(xs))",
        "print(sum(xs))",
        "print(xs)",
        "print(str(xs))",
        "print(float(xs[0]))",
        "print(f\"{xs}\")",
        "print(f\"{xs[0]:.4f}\")",
        "print(0.5 in xs)",
        "print(xs[0] > 0)",
        "print(-xs[0] + 1)",
        "if xs[0] > 0.0 and not xs[0] > 1.0:\n            print(1)",
        "let y = xs[0]\n        print(y + 1.0)",
        "let same = xs[0] == 0.5\n        print(same)",
    ] {
        advises(&float_list(read), "xs: List<float>");
    }
    advises(
        "let d = {}\nfor i in 0..2:\n    for k in d:\n        print(k)\n    d[\"a\"] = 0.5\n",
        "d: Dict<str, float>",
    );
    advises(
        "let d = {}\nfor i in 0..2:\n    for k in d:\n        d[k] = d[k] * 0.5\n    d[\"a\"] = 0.5\n",
        "d: Dict<str, float>",
    );
    advises(
        "let d = {}\nfor i in 0..2:\n    if \"a\" in d:\n        print(d.a)\n    d[\"a\"] = \"x\"\n",
        "d: Dict<str, str>",
    );
}

/// What is not one of the uses above may be right with the annotation too, but
/// is not looked into.
/// A dict whose element is `used` above the store of `value`.
fn used_before_store(used: &str, value: &str) -> String {
    let used = used.replace('\n', "\n        ");
    format!("let d = {{}}\nfor i in 0..2:\n    if len(d) > 0:\n        {used}\n    d[\"a\"] = {value}\n")
}

// Until the type is known `""`, `[]` and `-0.0` are true, and converting a str
// gives its address. Annotated, `assert(d["a"])` on such a value stops the
// program.
#[test]
fn a_truth_test_of_what_is_read_early_is_not() {
    let uses = [
        "if d[\"a\"]:\n    print(1)",
        "while d[\"a\"]:\n    break",
        "assert(d[\"a\"])",
        "print(not d[\"a\"])",
        "print(1 if d[\"a\"] else 2)",
        "let y = d[\"a\"]\nif y:\n    print(1)",
        "let y = d[\"a\"]\nassert(y)",
        "for k in d:\n    if k:\n        print(1)",
    ];
    for value in ["\"\"", "[1]", "-0.0"] {
        for used in uses {
            silent(&used_before_store(used, value));
        }
    }
    for used in ["print(int(d[\"a\"]))", "print(float(d[\"a\"]))", "let y = d[\"a\"]\nprint(int((y)))"] {
        silent(&used_before_store(used, "\"\""));
    }
}

#[test]
fn a_comparison_or_conversion_of_an_early_number_is_warned_about() {
    for used in [
        "if d[\"a\"] > 0.0:\n    print(1)",
        "assert(d[\"a\"] != 1.0, \"one\")",
        "print(not d[\"a\"] == 1.0)",
        "print(int(d[\"a\"]))",
        "let y = d[\"a\"]\nprint(float(y))",
        "if d:\n    print(d[\"a\"])",
    ] {
        advises(&used_before_store(used, "0.5"), "d: Dict<str, float>");
    }
}

#[test]
fn any_other_use_of_what_is_read_early_is_not() {
    for read in [
        "print([x for x in xs])",
        "for (i, x) in enumerate(xs):\n            print(x)",
        "for x in reversed(xs):\n            print(x)",
        "print(map(|x: float| x, xs))",
        "print([xs])",
        "print((xs, 1))",
        "let (a, b) = xs",
        "let m = max(xs)",
        "let y = xs[0]\n        let z = [y]",
    ] {
        silent(&float_list(read));
    }
}

#[test]
fn a_container_is_warned_about_once_at_its_first_read() {
    let source = "fn main():\n    let d = {}\n    for i in 0..4:\n        if \"a\" in d:\n            d[\"a\"] = d[\"a\"] + 0.5\n            print(d[\"a\"])\n        else:\n            d[\"a\"] = 0.5\n        d[\"b\"] = 1.5\n";
    advises(source, "d: Dict<str, float>");
    let found = diagnostics(source);
    let read = found[0].labels[0].span;
    assert_eq!(read.start.0 as usize, source.find("d[\"a\"] + 0.5").unwrap());

    let two = "let a = []\nlet b = []\nfor i in 0..2:\n    if i > 0:\n        print(a[0])\n        print(b[0])\n    a.append(0.5)\n    b.append(1.5)\n";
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
fn a_read_of_a_str_list_or_dict_is_warned_about() {
    let case = "match xs[0]:\n    case 0.5:\n        print(1)\n    case _:\n        print(2)";
    advises(&list_read("", "\"a\"", "print(\"a\" in xs)"), "xs: List<str>");
    advises(&list_read("", "\"a\"", "print(len(xs[0]))"), "xs: List<str>");
    advises(&list_read("", "{\"k\": 1}", "print(len(xs[0]))"), "xs: List<Dict<str, int>>");
    advises(&list_read("", "\"a\"", "print(xs[0] == \"a\")"), "xs: List<str>");
    // A str on the left printed 1 for true.
    advises(&list_read("", "\"a\"", "print(\"a\" == xs[0])"), "xs: List<str>");
    advises(&list_read("", "\"a\"", "let same = \"a\" == xs[0]\nprint(same)"), "xs: List<str>");
    advises(&list_read("", "0.5", case), "xs: List<float>");
    advises(&list_read("", "0.5", "let y: float = xs[0]\nprint(y)"), "xs: List<float>");
    // -0.0 is found and equal only once the elements are known to be floats.
    advises(&list_read("", "-1.0 * 0.0", "print(0.0 in xs)\nprint(xs == [0.0])"), "xs: List<float>");
    // A value passed to a function, and a `match` that binds it, are not
    // looked into.
    let show = "fn show(e: float):\n    print(e)\n";
    silent(&list_read(show, "0.5", "show(xs[0])"));
    let bound = "match xs[0]:\n    case \"a\":\n        print(1)\n    case other:\n        print(other)";
    silent(&list_read("", "\"a\"", bound));
    // The type of `[1]` says nothing of what its sibling holds.
    silent(&list_read("", "[0.5]", "let n = [[1], xs[0]]\nprint(n)"));
}

#[test]
fn comparing_whole_containers_without_their_type_is_warned_about() {
    advises(&list_read("", "\"a\"", "print(xs == [\"a\"])"), "xs: List<str>");
    advises(&list_read("", "[0.5]", "print(xs != [[0.5]])"), "xs: List<List<float>>");
    advises(&list_read("", "{\"k\": 1}", "print(xs == [{\"k\": 1}])"), "xs: List<Dict<str, int>>");
}

/// Generated code reads a float through `.key` as its bits, with the
/// annotation too, and does not build a bool read that way. Only a str read by
/// member name is advised.
#[test]
fn only_a_str_is_read_by_member_name() {
    let above = |value: &str, read: &str| {
        format!("let d = {{}}\nfor i in 0..2:\n    if len(d) > 0:\n        {read}\n    d[\"a\"] = {value}\n")
    };
    silent(&above("0.5", "print(d.a)"));
    silent(&above("0.5", "d.a += 1.0"));
    silent(&above("0.5", "print(d[\"a\"])\n        print(d.a)"));
    silent(&above("{\"b\": 0.5}", "print(d.a.b)"));
    silent(&above("{\"b\": 0.5}", "print(d[\"a\"].b)"));
    for value in ["true", "1", "[true]", "{\"c\": \"x\"}"] {
        let value = format!("{{\"b\": {value}}}");
        for read in ["print(d.a.b)", "print(d[\"a\"].b)", "let y = d.a.b\n        print(y)"] {
            silent(&above(&value, read));
        }
        // Nor once the type is known.
        silent(&format!("{}print(d.a.b)\n", above(&value, "print(d[\"a\"])")));
    }
    silent(&above("[0.5]", "print(d.a)"));
    silent(&above("{\"b\": 1}", "print(d.a)"));
    // A list of dicts, and a bool further down.
    silent(&list_read("", "{\"b\": true}", "print(xs[0].b)"));
    silent(&above("{\"b\": {\"c\": true}}", "print(d.a.b.c)"));
    silent(&above("{\"b\": {\"c\": true}}", "print(d.a[\"b\"][\"c\"])"));
    // By key, a bool is read right.
    advises(&above("{\"b\": true}", "print(d[\"a\"][\"b\"])"), "d: Dict<str, Dict<str, bool>>");
    advises(&above("\"x\"", "print(d.a)"), "d: Dict<str, str>");
    advises(&above("{\"b\": \"x\"}", "print(d.a.b)"), "d: Dict<str, Dict<str, str>>");
    advises(&above("{\"b\": \"x\"}", "print(d[\"a\"].b)"), "d: Dict<str, Dict<str, str>>");
    advises(&list_read("", "{\"b\": \"x\"}", "print(xs[0].b)"), "xs: List<Dict<str, str>>");
    // One such dict does not silence another container.
    let both = format!("{}{}", above("0.5", "print(d.a)"), list_read("", "0.5", "print(xs[0])"));
    advises(&both, "xs: List<float>");
}

/// `match` on a read of a list of `value`s with the one pattern `pattern`.
fn matched(value: &str, pattern: &str) -> String {
    let read = format!("match xs[0]:\n    case {pattern}:\n        print(1)\n    case _:\n        print(2)");
    list_read("", value, &read)
}

// Annotated, `case none` stopped the program and `case true` matched 1.0.
#[test]
fn a_match_against_another_kind_of_literal_is_not() {
    for (value, ty, own, others) in [
        ("0.5", "float", ["0.5", "1", "0.5 | 1.5"], ["none", "true", "\"a\"", "0.5 | \"a\""]),
        ("\"x\"", "str", ["\"x\"", "\"\"", "\"x\" | \"y\""], ["none", "true", "1", "\"x\" | 1"]),
    ] {
        for pattern in own {
            advises(&matched(value, pattern), &format!("xs: List<{ty}>"));
        }
        for pattern in others {
            silent(&matched(value, pattern));
        }
    }
    // A list or a dict is compared with no literal.
    for value in ["[0.5]", "{\"k\": 1}"] {
        for pattern in ["none", "1", "\"x\""] {
            silent(&matched(value, pattern));
        }
        advises(&matched(value, "_"), &format!("xs: List<{}>", if value.starts_with('[') { "List<float>" } else { "Dict<str, int>" }));
    }
    // Through a name.
    for pattern in ["none", "true"] {
        let read = format!("let y = xs[0]\nmatch y:\n    case {pattern}:\n        print(1)\n    case _:\n        print(2)");
        silent(&list_read("", "0.5", &read));
    }
    advises(&list_read("", "0.5", "let y = xs[0]\nmatch y:\n    case 0.5:\n        print(1)"), "xs: List<float>");
}

#[test]
fn an_assert_message_that_is_not_a_str_is_not() {
    for value in ["0.5", "[0.5]", "{\"k\": \"x\"}"] {
        for message in ["xs[0]", "xs", "(xs[0])"] {
            silent(&list_read("", value, &format!("assert(len(xs) > 0, {message})")));
        }
        silent(&list_read("", value, "let y = xs[0]\nassert(len(xs) > 0, y)"));
    }
    silent(&list_read("", "0.5", "assert(len(xs) > 0, -xs[0])"));
    silent(&list_read("", "0.5", "assert(len(xs) > 0, xs[0] + 1.0)"));
    for message in ["xs[0]", "\"m\" + xs[0]", "f\"{xs[0]}\"", "str(xs[0])"] {
        advises(&list_read("", "\"x\"", &format!("assert(len(xs) > 0, {message})")), "xs: List<str>");
    }
    advises(&list_read("", "\"x\"", "let y = xs[0]\nassert(len(xs) > 0, y)"), "xs: List<str>");
}

// A key bound to a second name is still a str: `int(z)` parses it once the
// type is known.
#[test]
fn a_conversion_of_a_key_by_another_name_is_not() {
    let over_keys = |body: &str| {
        let body = body.replace('\n', "\n        ");
        format!("let d = {{}}\nfor i in 0..2:\n    for k in d:\n        {body}\n    d[\"a\"] = 1.5\n")
    };
    for body in [
        "print(int(k))",
        "let z = k\nprint(int(z))",
        "let z = k\nprint(float(z))",
        "let z = k\nif int(z) > 0:\n    print(1)",
        "let z = k\nlet w = z\nprint(int(w))",
        "let z = k + k\nprint(int(z))",
        "print(int(k + k))",
        "print(float(k * 2))",
    ] {
        silent(&over_keys(body));
    }
    advises(&over_keys("let z = k\nprint(z)"), "d: Dict<str, float>");
    advises(&over_keys("let y = d[k]\nprint(int(y))"), "d: Dict<str, float>");
    advises(&over_keys("print(int(d[k] * 2.0))"), "d: Dict<str, float>");
    advises(&list_read("", "0.5", "for x in xs:\n    print(int(x))"), "xs: List<float>");
}

/// The warnings' annotations are tried together, and only a set that does not
/// check is split, so what is advised checks as a whole. Each of `n`
/// containers here holds floats, and a float has no `len` once it is known.
fn containers(n: usize, fails: impl Fn(usize) -> bool) -> String {
    (0..n)
        .map(|i| {
            let read = if fails(i) { format!("print(len(xs{i}[0]))") } else { format!("print(xs{i}[0])") };
            format!(
                "fn f{i}():\n    let xs{i} = []\n    for i in 0..2:\n        if len(xs{i}) > 0:\n            {read}\n        xs{i}.append(0.5)\n"
            )
        })
        .collect()
}

fn named(found: &[String]) -> Vec<&str> {
    found.iter().map(|w| w.split('`').nth(1).unwrap()).collect()
}

#[test]
fn only_the_containers_that_can_be_annotated_are_advised() {
    let found = warnings(&containers(9, |i| i % 3 == 1));
    assert_eq!(named(&found), ["xs0", "xs2", "xs3", "xs5", "xs6", "xs8"], "{found:?}");
}

/// Splitting stops after a fixed number of checks: the rest is left unsaid.
#[test]
fn the_number_of_checks_is_bounded() {
    let found = warnings(&containers(64, |i| i % 2 == 1));
    let named = named(&found);
    assert!(!named.is_empty() && named.len() < 16, "{named:?}");
    for name in named {
        assert_eq!(name[2..].parse::<usize>().unwrap() % 2, 0, "{name}");
    }
}

/// `d["k"]` is read above the store of a str, with `other` done first.
fn str_dict(other: &str) -> String {
    let other = other.replace('\n', "\n    ");
    format!(
        "let cfg = {{\"a\": 3, \"b\": \"z\"}}\nlet d = {{}}\nfor i in 0..2:\n    if len(d) > 0:\n        print(d[\"k\"])\n    {other}\n    d[\"k\"] = \"x\"\n"
    )
}

/// `xs[0][0]` is read above the append of a list of floats, with `other` done
/// first.
fn nested_list(other: &str) -> String {
    let other = other.replace('\n', "\n    ");
    format!(
        "let cfg = {{\"a\": 3, \"b\": \"z\"}}\nlet xs = []\nfor i in 0..2:\n    if len(xs) > 0:\n        print(xs[0][0])\n    {other}\n    xs.append([0.5])\n"
    )
}

/// Annotated, an element is read as a str whatever was stored: an int stored
/// there segfaulted.
#[test]
fn a_value_of_a_type_not_seen_gives_no_advice() {
    advises(&str_dict("print(1)"), "d: Dict<str, str>");
    for other in [
        // Stored as it is, or added.
        "d[\"n\"] = cfg[\"a\"]",
        "d[\"n\"] = [cfg[\"a\"]][0]",
        "d[\"k\"] += cfg[\"a\"]",
        // Through a name that was given one.
        "let v = cfg[\"a\"]\nd[\"n\"] = v",
        "let v = \"y\"\nv = cfg[\"a\"]\nd[\"n\"] = v",
        "let v: str = cfg[\"a\"]\nd[\"n\"] = v",
        "for v in [cfg[\"a\"]]:\n    d[\"n\"] = v",
        "let v = \"y\"\nlet w = \"z\"\n(v, w) = (cfg[\"a\"], \"z\")\nd[\"n\"] = v",
        "fn put(v):\n    let v = v + \"\"\n    d[\"n\"] = v\nput(cfg[\"a\"])",
        // The dict handed to something else.
        "let e = d",
        "let e = d\ne[\"n\"] = 3",
        "let all = [d]",
        "let all = {}\nall[\"d\"] = d",
        "let all = []\nall.append(d)",
        "let t = (d, 1)",
        // Another put in its place.
        "let o = {}\no[\"n\"] = cfg[\"a\"]\nd = o",
        // Read early and compared with one: the ints were compared.
        "if len(d) > 0:\n    print(d[\"k\"] == cfg[\"a\"])",
        "if len(d) > 0:\n    let y = d[\"k\"]\n    y = cfg[\"a\"]\n    print(y)",
        "if len(d) > 0:\n    let y = d[\"k\"]\n    let l = [y, cfg[\"a\"]]\n    print(l)",
    ] {
        silent(&str_dict(other));
    }
    // A function or a nested block that writes it.
    for other in ["fn put(v):\n    d[\"n\"] = v\nput(cfg[\"a\"])", "fn put(v: str):\n    d[\"n\"] = v\nput(cfg[\"a\"])"] {
        silent(&str_dict(other));
    }
    silent(&str_dict("if i > 5:\n    let d = cfg"));
}

#[test]
fn an_inner_list_handed_on_gives_no_advice() {
    advises(&nested_list("print(1)"), "xs: List<List<float>>");
    advises(&nested_list("if len(xs) > 0:\n    xs[0].append(1.5)\n    xs.append(xs[0])"), "xs: List<List<float>>");
    for other in [
        "if len(xs) > 0:\n    xs[0].append(cfg[\"a\"])",
        "if len(xs) > 0:\n    xs[0][0] = cfg[\"a\"]",
        "if len(xs) > 0:\n    let inner = xs[0]\n    inner.append(cfg[\"a\"])",
        "for v in xs:\n    v.append(cfg[\"a\"])",
        "let inner = []\nif len(xs) > 0:\n    inner = xs[0]\ninner.append(3)",
        "xs.append([cfg[\"a\"]])",
        "xs.append(cfg[\"a\"])",
        "let put = |v: float| xs.append([v])\nput(cfg[\"a\"])",
    ] {
        silent(&nested_list(other));
    }
    // Late reads too: the list read out can still be written.
    silent("let cfg = {\"a\": 3, \"b\": \"z\"}\nlet xs = []\nfor i in 0..2:\n    if len(xs) > 0:\n        print(xs[0][0])\n    xs.append([0.5])\nlet inner = xs[0]\ninner.append(cfg[\"a\"])\n");
}

/// What is put in is of the element type by how it is written.
#[test]
fn a_value_plain_from_how_it_is_written_is_advised() {
    for (value, ty) in [
        ("float(cfg[\"a\"])", "float"),
        ("-0.5 * 2", "float"),
        ("2 * float(i)", "float"),
        ("total", "float"),
        ("len(xs) * 0.5", "float"),
        ("str(cfg[\"a\"])", "str"),
        ("f\"{i}\" + \"x\"", "str"),
        ("[i]", "List<int>"),
        ("[i + 1, len(xs), int(cfg[\"a\"])]", "List<int>"),
        ("{\"k\": i * 2}", "Dict<str, int>"),
    ] {
        advises(
            &format!(
                "let cfg = {{\"a\": 3, \"b\": \"z\"}}\nlet total = 0.0\nlet xs = []\nfor i in 0..2:\n    total += 0.5\n    if len(xs) > 0:\n        print(xs[0])\n    xs.append({value})\n"
            ),
            &format!("xs: List<{ty}>"),
        );
    }
    // A loss, as a training script keeps them.
    advises(
        "let losses = []\nlet t = zeros([2])\nfor i in 0..2:\n    if len(losses) > 0:\n        print(losses[-1])\n    losses.append(t.sum().item())\n",
        "losses: List<float>",
    );
}

/// Once the type is known, numbers and strs read out go anywhere.
#[test]
fn a_late_read_of_a_number_or_str_goes_anywhere() {
    let after = "fn show(e: float):\n    print(e)\nfn first() -> float:\n    let d = {}\n    for i in 0..2:\n        if \"a\" in d:\n            print(d[\"a\"])\n        d[\"a\"] = 0.5\n    let total = 0.0\n    for k in d:\n        total = total + d[k]\n    show(d[\"a\"])\n    let kept = [d[\"a\"], total]\n    print(kept)\n    return d[\"a\"]\n";
    advises(after, "d: Dict<str, float>");
    let after = "let xs = []\nfor i in 0..2:\n    if len(xs) > 0:\n        print(xs[0])\n    xs.append(0.5)\nlet total = sum(xs)\nlet best = max(xs)\nlet ordered = sorted(xs)\nlet head = xs[0:1]\nlet doubled = [x * 2.0 for x in xs]\nlet has = total in xs\nlet same = xs == ordered\nfor (i, x) in enumerate(xs):\n    print(x + total + best)\n";
    advises(after, "xs: List<float>");
    // Per-class sums read early by a compound store, then averaged.
    let metrics = "fn run(text: str):\n    let pred_n = {}\n    let conf_sum = {}\n    for line in text.split(\"\\n\"):\n        let parts = line.split(\",\")\n        let p = parts[2]\n        let c = float(parts[3])\n        if p in pred_n:\n            pred_n[p] += 1\n            conf_sum[p] += c\n        else:\n            pred_n[p] = 1\n            conf_sum[p] = c\n    for lab in sorted([k for k in pred_n]):\n        print(f\"{lab} {conf_sum[lab] / float(pred_n[lab]):.4f}\")\n";
    advises(metrics, "conf_sum: Dict<str, float>");
}
