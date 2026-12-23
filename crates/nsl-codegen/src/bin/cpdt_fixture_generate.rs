//! Writes the CPDT calibration fixtures, which are deterministic synthetic
//! transformer weights:
//!
//!   calib_tiny   — 2L / d_model=128 / d_ffn=512 / vocab=256,  f32, ~2.2 MB
//!   calib_small  — 8L / d_model=512 / d_ffn=1792 / vocab=8192, f16, ~69 MB
//!   calib_medium — 16L / d_model=1024 / d_ffn=4096 / vocab=32768, f16
//!
//! Only calib_tiny is committed. The tests generate calib_small themselves;
//! `cpdt_calibrate` reads all three from the directory this writes.
//!
//! Usage (from repo root):
//!   cargo run --features calibrate --bin cpdt_fixture_generate -- <output_dir>

use std::path::Path;

#[path = "../../tests/common/cpdt_fixture.rs"]
mod cpdt_fixture;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut include_medium = false;
    let mut output_dir: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--include-medium" => {
                include_medium = true;
                i += 1;
            }
            "--output-dir" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --output-dir requires a value");
                    std::process::exit(2);
                }
                output_dir = Some(args[i].clone());
                i += 1;
            }
            other => {
                if other.starts_with("--") {
                    eprintln!("error: unknown flag or missing space after flag name: {other}");
                    std::process::exit(2);
                }
                positional.push(other.to_string());
                i += 1;
            }
        }
    }

    // Positional output_dir (back-compat) OR --output-dir (new form).
    let out_dir_string = match (output_dir, positional.first()) {
        (Some(d), _) => d,
        (None, Some(d)) => d.clone(),
        (None, None) => {
            eprintln!(
                "usage: cpdt_fixture_generate [--include-medium] [--output-dir DIR | DIR]"
            );
            std::process::exit(1);
        }
    };
    let out_dir = Path::new(&out_dir_string);
    std::fs::create_dir_all(out_dir).unwrap();

    write_fixture(out_dir, "calib_tiny");
    write_fixture(out_dir, "calib_small");

    if include_medium {
        write_fixture(out_dir, "calib_medium");
    } else {
        eprintln!(
            "calib_medium was not written (about 1 GB); pass --include-medium to write it too."
        );
    }
}

fn write_fixture(out_dir: &Path, name: &str) {
    let bytes = cpdt_fixture::fixture_bytes(name);
    let path = out_dir.join(format!("{name}.safetensors"));
    std::fs::write(&path, &bytes).unwrap();
    eprintln!("wrote {} ({} bytes)", path.display(), bytes.len());
}
