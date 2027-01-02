use std::path::Path;
use std::process::Command;
use std::time::Instant;

use serde::Serialize;

use clap::Parser as _;

use crate::args::{Cli, CliOutputFormat};

#[derive(Serialize)]
struct BenchReport {
    file: String,
    iters: usize,
    warmup: usize,
    min_ms: f64,
    median_ms: f64,
    max_ms: f64,
    mean_ms: f64,
}

pub(crate) fn run(
    file: &Path,
    iters: usize,
    warmup: usize,
    target: &str,
    format: CliOutputFormat,
) {
    let iters = iters.max(1);
    let stem = file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("nsl_bench");
    let temp_dir = std::env::temp_dir().join(format!("nsl_bench_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&temp_dir);
    let out_bin = temp_dir.join(stem);

    let file_str = file.to_string_lossy().into_owned();
    let out_str = out_bin.to_string_lossy().into_owned();
    match Cli::try_parse_from([
        "nsl",
        "build",
        "--target",
        target,
        "-o",
        &out_str,
        &file_str,
    ]) {
        Ok(Cli::Build(build_args)) => crate::commands::build::dispatch(build_args),
        Ok(_) => unreachable!(),
        Err(e) => {
            if format == CliOutputFormat::Json {
                println!(
                    "{{\"ok\":false,\"status\":\"error\",\"error\":{}}}",
                    serde_json::to_string(&format!("invalid benchmark build args: {e}"))
                        .unwrap_or_default()
                );
            } else {
                eprintln!("error: invalid benchmark build args: {e}");
            }
            let _ = std::fs::remove_dir_all(&temp_dir);
            std::process::exit(1);
        }
    }

    for _ in 0..warmup {
        let output = Command::new(&out_bin).output();
        if !output.is_ok_and(|out| out.status.success()) {
            if format == CliOutputFormat::Json {
                println!("{{\"ok\":false,\"status\":\"error\",\"error\":\"benchmark warmup run failed\"}}");
            } else {
                eprintln!("error: benchmark warmup run failed");
            }
            let _ = std::fs::remove_dir_all(&temp_dir);
            std::process::exit(1);
        }
    }

    let mut samples_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let output = Command::new(&out_bin).output();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        match output {
            Ok(out) if out.status.success() => samples_ms.push(elapsed_ms),
            Ok(out) => {
                let msg = format!(
                    "benchmark iteration failed (exit {:?}): {}",
                    out.status.code(),
                    String::from_utf8_lossy(&out.stderr).trim()
                );
                if format == CliOutputFormat::Json {
                    println!(
                        "{{\"ok\":false,\"status\":\"error\",\"error\":{}}}",
                        serde_json::to_string(&msg).unwrap_or_default()
                    );
                } else {
                    eprintln!("error: {msg}");
                }
                let _ = std::fs::remove_dir_all(&temp_dir);
                std::process::exit(1);
            }
            Err(e) => {
                let msg = format!("failed to launch benchmark binary: {e}");
                if format == CliOutputFormat::Json {
                    println!(
                        "{{\"ok\":false,\"status\":\"error\",\"error\":{}}}",
                        serde_json::to_string(&msg).unwrap_or_default()
                    );
                } else {
                    eprintln!("error: {msg}");
                }
                let _ = std::fs::remove_dir_all(&temp_dir);
                std::process::exit(1);
            }
        }
    }

    let _ = std::fs::remove_dir_all(&temp_dir);

    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let min_ms = *samples_ms.first().unwrap_or(&0.0);
    let max_ms = *samples_ms.last().unwrap_or(&0.0);
    let median_ms = samples_ms[samples_ms.len() / 2];
    let mean_ms = samples_ms.iter().sum::<f64>() / (samples_ms.len() as f64);

    let report = BenchReport {
        file: file.display().to_string(),
        iters,
        warmup,
        min_ms,
        median_ms,
        max_ms,
        mean_ms,
    };

    match format {
        CliOutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(&report).unwrap_or_default()
            );
        }
        CliOutputFormat::Compact => {
            println!(
                "{}: iters={} median={:.3}ms min={:.3}ms max={:.3}ms",
                report.file, report.iters, report.median_ms, report.min_ms, report.max_ms
            );
        }
        CliOutputFormat::Tty => {
            println!("Benchmark: {} ({iters} iters, {warmup} warmup)", report.file);
            println!("  median: {median_ms:.3} ms");
            println!("  mean:   {mean_ms:.3} ms");
            println!("  min:    {min_ms:.3} ms");
            println!("  max:    {max_ms:.3} ms");
        }
    }
}
