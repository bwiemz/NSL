//! `nsl init` — new project scaffolding.
//!
//! Extracted verbatim from `main.rs`; behavior is unchanged.

use std::process;

pub(crate) fn run_init(name: &str) {
    run_new(name, "bin");
}

pub(crate) fn run_new(name: &str, template: &str) {
    let root = std::path::Path::new(name);

    // Refuse to overwrite an existing directory
    if root.exists() {
        nsl_log::nsl_log!(ERROR, "cli", "error: directory '{}' already exists", name);
        process::exit(1);
    }

    // Create project root and sub-directories
    for dir in &[
        root.to_path_buf(),
        root.join("src"),
        root.join("tests"),
        root.join("data"),
        root.join("weights"),
    ] {
        if let Err(e) = std::fs::create_dir_all(dir) {
            nsl_log::nsl_log!(ERROR, "cli", "error: could not create directory '{}': {e}", dir.display());
            process::exit(1);
        }
    }

    let (entry_rel, main_nsl) = match template {
        "model" => (
            "src/main.nsl",
            "\
# Canonical NeuralScript Model Project

model TinyNet(d_in: int, d_out: int):
    param weight: Tensor<[d_in, d_out], f32> = ones([d_in, d_out]) * 0.1
    buffer scale: Tensor<[1], f32> = ones([1])

    fn forward(self, x: Tensor<[B, d_in], f32>) -> Tensor<[B, d_out], f32>:
        return (x @ self.weight) * self.scale

fn main() needs { Io, Grad }:
    let m = TinyNet(4, 2)
    let x = ones([2, 4])
    with no_grad:
        let y = m.forward(x)
        print(f\"Output shape: {y.shape}\")
",
        ),
        "lib" => (
            "src/lib.nsl",
            "\
# Canonical NeuralScript Library

## Compute element-wise square sum.
fn sum_squares(x: &Tensor<[N], f32>) -> Tensor:
    return sum(x * x)
",
        ),
        _ => (
            "src/main.nsl",
            "\
# Canonical NeuralScript Project

fn main() needs { Io }:
    let x = zeros([2, 3])
    let y = ones([2, 3])
    let z = x + y
    print(z)
    print(f\"Sum: {z.sum()}\")
",
        ),
    };

    let test_nsl = "\
# Project smoke test

@test
fn test_tensor_add():
    let x = ones([2, 2])
    let y = ones([2, 2])
    let z = x + y
    assert(z.sum().item() == 8.0)
";

    // nsl.toml
    let nsl_toml = format!(
        "\
# NeuralScript Project Configuration

[project]
name = \"{name}\"
version = \"0.1.0\"
entry = \"{entry_rel}\"
"
    );

    // .gitignore
    let gitignore = "\
# Build
*.exe
*.o
.nsl-cache/

# ML artifacts
*.safetensors
*.bin
*.nslm
/weights/
/data/
";

    let files: &[(&str, &str)] = &[
        (entry_rel, main_nsl),
        ("tests/basic_test.nsl", test_nsl),
        ("nsl.toml", &nsl_toml),
        (".gitignore", gitignore),
    ];

    for (filename, contents) in files {
        let path = root.join(filename);
        if let Err(e) = std::fs::write(&path, contents) {
            nsl_log::nsl_log!(ERROR, "cli", "error: could not write '{}': {e}", path.display());
            process::exit(1);
        }
    }

    println!("Created project '{name}' (template: {template}). Run: cd {name} && nsl check {entry_rel}");
}
