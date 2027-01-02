//! Values that were silently wrong or crashed in the PyTorch benchmarks:
//! division by a number computed as a multiply by the rounded reciprocal, a
//! `const` that stopped `fn main` from running, arithmetic on integer token
//! tensors, `arange` past 2^24, and indices past it, which are refused.

use std::path::Path;
use std::process::{Command, Output};

fn run(dir: &Path, source: &str) -> Output {
    let program = dir.join("program.nsl");
    std::fs::write(&program, source).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nsl"))
        .arg("run")
        .arg(&program)
        .current_dir(dir)
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        .output()
        .unwrap()
}

#[track_caller]
fn prints_in(dir: &Path, source: &str, expected: &[&str]) {
    let out = run(dir, source);
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}\n{stdout}");
    assert_eq!(stdout.lines().collect::<Vec<_>>(), expected, "{stderr}");
}

#[track_caller]
fn prints(source: &str, expected: &[&str]) {
    prints_in(tempfile::tempdir().unwrap().path(), source, expected);
}

/// `source` must stop, with `message` on stderr.
#[track_caller]
fn fails_in(dir: &Path, source: &str, message: &str) {
    let out = run(dir, source);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "ran:\n{source}\n{}", String::from_utf8_lossy(&out.stdout));
    assert!(stderr.contains(message), "expected `{message}` for:\n{source}\ngot:\n{stderr}");
}

#[track_caller]
fn fails(source: &str, message: &str) {
    fails_in(tempfile::tempdir().unwrap().path(), source, message);
}

#[test]
fn dividing_by_a_number_is_ieee_division() {
    // 49 * (1 / 49) is 0.99999994 in f32.
    prints(
        "let x = full([1], 49.0)\n\
         print(x / 49.0, x / 7.0)\n\
         let y = arange(0, 100000) / 1009.0\n\
         print(int(sum(y == arange(0, 100000) / full([100000], 1009.0))))\n\
         print(int(sum((arange(0, 100000) / 4.0) == arange(0, 100000) * 0.25)))\n\
         let z: Tensor<[1], f64> = full([1], 49.0)\n\
         print(z / 49.0)\n\
         let w = full([2], 6.0)\n\
         w /= 3.0\n\
         print(w)\n",
        &[
            "tensor([1.0]) tensor([7.0])",
            "100000",
            "100000",
            "tensor([1.0])",
            "tensor([2.0, 2.0])",
        ],
    );
}

#[test]
fn the_gradient_of_a_division_by_a_number_divides() {
    prints(
        "let w = full([2], 3.0)\n\
         let (loss, g) = grad(w):\n    sum(w / 49.0)\n\
         print(g)\n\
         print(g == full([2], 1.0) / full([2], 49.0))\n",
        &["tensor([0.020408163, 0.020408163])", "tensor([1.0, 1.0])"],
    );
}

#[test]
fn a_const_does_not_stop_main() {
    prints("const N = 3\n\nfn main():\n    print(N + 1)\n", &["4"]);
    prints("const N = 3\nfn main():\n    print(N)\nmain()\n", &["3"]);
}

#[test]
fn a_main_a_const_reaches_through_a_function_runs_once() {
    prints(
        "fn main():\n    print(\"main ran\")\n\nfn start() -> int:\n    main()\n    return 0\n\nconst RC = start()\n",
        &["main ran"],
    );
    prints(
        "fn setup() -> int:\n    print(\"setup\")\n    main()\n    return 4\n\n\
         fn main():\n    print(\"main ran\")\n\nconst N: int = setup()\n",
        &["setup", "main ran"],
    );
}

#[test]
fn a_const_does_not_run_an_imported_main() {
    let dir = tempfile::tempdir().unwrap();
    let module = |name: &str, source: &str| std::fs::write(dir.path().join(name), source).unwrap();
    module(
        "lib.nsl",
        "fn main():\n    print(\"lib main ran\")\n\nfn helper() -> int:\n    main()\n    return 1\n",
    );
    module("deep.nsl", "fn util() -> int:\n    return 1\n\nfn main():\n    print(\"deep main ran\")\n");
    module("mid.nsl", "from deep import util\n\nfn helper() -> int:\n    return util()\n");
    module("train.nsl", "fn main(epochs: int):\n    print(epochs)\n\nfn count() -> int:\n    return 1\n");
    // The library calls its own `main`: that is the only time it runs.
    prints_in(dir.path(), "from lib import helper\n\nconst X = helper()\n", &["lib main ran"]);
    // Nothing calls it, directly or two imports away.
    prints_in(dir.path(), "from lib import helper\n\nconst X = 1\n", &[]);
    prints_in(dir.path(), "from mid import helper\n\nconst X = helper()\n", &[]);
    // Its parameters are no concern of the program that imports it.
    prints_in(dir.path(), "from train import count\n\nconst X = count()\n", &[]);
    // The program's own `main` still runs, not the imported one.
    prints_in(
        dir.path(),
        "from lib import helper\n\nconst X = 1\n\nfn main():\n    print(\"own main\")\n",
        &["own main"],
    );
}

#[test]
fn a_library_with_a_const_and_a_main_builds() {
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("lib.nsl");
    std::fs::write(
        &program,
        "const N = 4\n\nfn main(path: str):\n    print(path)\n\n\
         @export\nfn add(a: Tensor<[4], f32>, b: Tensor<[4], f32>) -> Tensor<[4], f32>:\n    return a + b\n",
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nsl"))
        .args(["build", "--shared-lib"])
        .arg(&program)
        .arg("-o")
        .arg(dir.path().join("lib.shared"))
        .current_dir(dir.path())
        .env("NSL_STDLIB_PATH", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn a_main_that_nothing_calls_is_refused() {
    fails(
        "let x = 1\nfn main():\n    print(2)\n",
        "`fn main` is never called",
    );
    fails(
        "print(1)\nfn main():\n    print(2)\n",
        "`fn main` is never called",
    );
}

/// A batch of one row: ids 0 to 3, labels 1 to 3 and -100, the ignored index
/// at the end of the stream's window.
const BATCH: &str = "let loader = DataLoader(arange(0, 8), batch_size=1, seq_len=4, shuffle=false)\n\
     for batch in loader:\n\
     \x20   let x = batch[\"input_ids\"]\n\
     \x20   let y = batch[\"labels\"]\n";

fn in_batch(lines: &[&str]) -> String {
    let mut source = BATCH.to_string();
    for line in lines {
        source += "    ";
        source += line;
        source += "\n";
    }
    source + "    break\n"
}

#[test]
fn integer_batches_do_arithmetic() {
    prints(
        &in_batch(&[
            "print(x * 2, x * 2.5)",
            "print(x / 2, 2 * x, 1 - x)",
            "print(-x, abs(x - y), relu(x - y))",
            "print(x + y, x * y, x - y)",
            "print(x / y)",
            "print(sum(x), mean(x), sum(x, 1), mean(x, 1))",
            "print(cumsum(x, 1))",
            "print(x.to(f32) * 0.5)",
            "print(exp(x - x))",
        ]),
        &[
            "tensor([[0.0, 2.0, 4.0, 6.0]]) tensor([[0.0, 2.5, 5.0, 7.5]])",
            "tensor([[0.0, 0.5, 1.0, 1.5]]) tensor([[0.0, 2.0, 4.0, 6.0]]) tensor([[1.0, 0.0, -1.0, -2.0]])",
            "tensor([[0.0, -1.0, -2.0, -3.0]]) tensor([[1.0, 1.0, 1.0, 103.0]]) tensor([[0.0, 0.0, 0.0, 103.0]])",
            "tensor([[1.0, 3.0, 5.0, -97.0]]) tensor([[0.0, 2.0, 6.0, -300.0]]) tensor([[-1.0, -1.0, -1.0, 103.0]])",
            "tensor([[0.0, 0.5, 0.6666667, -0.03]])",
            "6.0 1.5 tensor([6.0]) tensor([1.5])",
            "tensor([[0.0, 1.0, 3.0, 6.0]])",
            "tensor([[0.0, 0.5, 1.0, 1.5]])",
            "tensor([[1.0, 1.0, 1.0, 1.0]])",
        ],
    );
}

#[test]
fn sin_and_cos_of_integers_are_f32_and_the_other_float_ops_refuse() {
    prints(
        &in_batch(&[
            "print(sin(x - x), cos(x - x))",
            "print(tensor_sin(x - x), tensor_cos(x - x))",
            "print(int(sum(sin(x) == sin(x.to(f32)))), int(sum(cos(x) == cos(x.to(f32)))))",
        ]),
        &[
            "tensor([[0.0, 0.0, 0.0, 0.0]]) tensor([[1.0, 1.0, 1.0, 1.0]])",
            "tensor([[0.0, 0.0, 0.0, 0.0]]) tensor([[1.0, 1.0, 1.0, 1.0]])",
            "4 4",
        ],
    );
    fails(&in_batch(&["print(rotate_half(x))"]), "rotate_half: not defined for i32 tensors");
    fails(&in_batch(&["print(lt_scalar(x, 2.0))"]), "lt_scalar: not defined for i32 tensors");
}

#[test]
fn a_u16_token_file_does_arithmetic() {
    let dir = tempfile::tempdir().unwrap();
    let ids: Vec<u8> = [1u16, 2, 3, 65535].iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.path().join("ids.bin"), ids).unwrap();
    prints_in(
        dir.path(),
        "let d = load_mmap(\"ids.bin\", 3)\n\
         print(int(sum(d)), mean(d))\n\
         print(d * 2)\n\
         print(d + d)\n",
        &[
            "65541 16385.25",
            "tensor([2.0, 4.0, 6.0, 131070.0])",
            "tensor([2.0, 4.0, 6.0, 131070.0])",
        ],
    );
    fails_in(
        dir.path(),
        "let d = load_mmap(\"ids.bin\", 3)\nprint(d * d)\n",
        "int32 result overflows",
    );
}

#[test]
fn integers_f32_cannot_hold_are_refused_not_rounded() {
    let ids = "let t: Tensor<[8], f64> = arange(16777216, 16777224)\n\
         let loader = DataLoader(t, batch_size=1, seq_len=4, shuffle=false)\n\
         for batch in loader:\n\
         \x20   print(batch[\"input_ids\"] * 1)\n\
         \x20   break\n";
    fails(ids, "cannot be held exactly in f32");
    // A whole number past 2^24 is still integer arithmetic.
    fails(&in_batch(&["print(x + 16777217)"]), "cannot be held exactly in f32");
    fails(&in_batch(&["print(x * 16777217)"]), "cannot be held exactly in f32");
    fails(
        &in_batch(&["print(softmax(x, 1))"]),
        "not defined for i32 tensors",
    );
}

#[test]
fn arange_past_2_to_the_24_is_exact_or_refused() {
    fails("print(arange(0, 16777220))\n", "f32 cannot hold 16777217 exactly");
    prints(
        "let t: Tensor<[16777220], f64> = arange(0, 16777220)\n\
         print(t[16777217])\n\
         let e = arange(0, 33554432, 2)\n\
         print(int(e[16777215]))\n",
        &["16777217.0", "33554430"],
    );
}

/// An integer operand's indices are f32, as a float one's, and one f32 cannot
/// hold is refused. `argmax` and `topk` of floats are in
/// `nan_and_bad_index_gate`.
#[test]
fn indices_past_2_to_the_24_are_refused_not_rounded() {
    let message = "an f32 tensor cannot hold indices above 2^24";
    // One row of ids; the ones are at 16777217 and after.
    let ids = "let loader = DataLoader(tensor_cat([zeros([16777217]), ones([3])], 0), \
               batch_size=1, seq_len=16777219, shuffle=false)\n\
               for batch in loader:\n\
               \x20   let x = batch[\"input_ids\"]\n";
    fails(&format!("{ids}    print(topk(x, 1, 1)[\"indices\"])\n"), message);
    fails(&format!("{ids}    print(argmax(x, 1))\n"), message);

    let late = "let x = tensor_cat([zeros([16777217]), ones([1])], 0)\n";
    fails(&format!("{late}print(multinomial(x, 2))\n"), message);
    // f64 weights give f64 indices, which hold them.
    prints(
        &format!("{late}print(multinomial(x.to(f64), 2))\n"),
        &["tensor([16777217.0, 16777217.0])"],
    );
    // Every index drawn is exact, so nothing is refused.
    prints(
        "let x = tensor_cat([ones([1]), zeros([16777217])], 0)\nprint(multinomial(x, 2))\n",
        &["tensor([0.0, 0.0])"],
    );
}

/// A transposed, sliced or expanded integer tensor holds its elements in
/// another order than its shape, or fewer of them.
#[test]
fn integer_views_are_read_through_their_strides() {
    prints(
        "let loader = DataLoader(arange(0, 16), batch_size=2, seq_len=4, shuffle=false)\n\
         for batch in loader:\n\
         \x20   let x = batch[\"input_ids\"]\n\
         \x20   let t = x.transpose(0, 1)\n\
         \x20   print(t * 2.5)\n\
         \x20   print(t + t, -t)\n\
         \x20   print(t / 2)\n\
         \x20   print(sum(t, 0), mean(t, 1), cumsum(t, 1))\n\
         \x20   print(clamp(t, 1.0, 5.0), abs(t), t % 3)\n\
         \x20   print(t.to(f32), t.to(f64))\n\
         \x20   # Indices are f32: they add to an f32 tensor.\n\
         \x20   print(argmax(t, 1) + full([4], 0.5), t.argmax(0) + full([2], 0.5))\n\
         \x20   let best = topk(t, 1, 1)\n\
         \x20   print(best[\"values\"], best[\"indices\"] + full([4, 1], 0.5))\n\
         \x20   let e = x.slice(0, 1, 2).expand([2, 4])\n\
         \x20   print(e + e, sum(e, 0), cumsum(e, 1))\n\
         \x20   break\n",
        &[
            "tensor([[0.0, 10.0], [2.5, 12.5], [5.0, 15.0], [7.5, 17.5]])",
            "tensor([[0.0, 8.0], [2.0, 10.0], [4.0, 12.0], [6.0, 14.0]]) \
             tensor([[0.0, -4.0], [-1.0, -5.0], [-2.0, -6.0], [-3.0, -7.0]])",
            "tensor([[0.0, 2.0], [0.5, 2.5], [1.0, 3.0], [1.5, 3.5]])",
            "tensor([6.0, 22.0]) tensor([2.0, 3.0, 4.0, 5.0]) \
             tensor([[0.0, 4.0], [1.0, 6.0], [2.0, 8.0], [3.0, 10.0]])",
            "tensor([[1.0, 4.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0]]) \
             tensor([[0.0, 4.0], [1.0, 5.0], [2.0, 6.0], [3.0, 7.0]]) \
             tensor([[0.0, 1.0], [1.0, 2.0], [2.0, 0.0], [0.0, 1.0]])",
            "tensor([[0.0, 4.0], [1.0, 5.0], [2.0, 6.0], [3.0, 7.0]]) \
             tensor([[0.0, 4.0], [1.0, 5.0], [2.0, 6.0], [3.0, 7.0]])",
            "tensor([1.5, 1.5, 1.5, 1.5]) tensor([3.5, 3.5])",
            "tensor([[4.0], [5.0], [6.0], [7.0]]) tensor([[1.5], [1.5], [1.5], [1.5]])",
            "tensor([[8.0, 10.0, 12.0, 14.0], [8.0, 10.0, 12.0, 14.0]]) \
             tensor([8.0, 10.0, 12.0, 14.0]) \
             tensor([[4.0, 9.0, 15.0, 22.0], [4.0, 9.0, 15.0, 22.0]])",
        ],
    );
}
