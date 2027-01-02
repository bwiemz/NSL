//! `nsl test` — compile-and-run NSL test files.
//!
//! Uses per-definition `.nsl-cache/v1/` incremental compilation and `DefGraph`
//! invalidation to skip unaffected `@test` functions (printing `PASS (cached)`)
//! unless `--all` is passed.

use std::collections::HashSet;
use std::path::PathBuf;
use std::process;

pub(crate) fn run_test(
    file: &PathBuf,
    filter: Option<&str>,
    run_all: bool,
    format: nsl_errors::OutputFormat,
) {
    let options = nsl_codegen::CompileOptions::default();

    let (exe_path, temp_dir, test_fns, split_opt) = if crate::commands::build::normal::needs_multi_file(file) {
        let (exe_path, temp_dir, test_fns) =
            crate::commands::build::normal::build_multi_test_exe(file, &options, format);
        (exe_path, temp_dir, test_fns, None)
    } else {
        let (source_map, interner, parse_result, analysis) =
            crate::pipeline::frontend_with_source_map_formatted(file, false, format);

        match crate::incremental_cache::prepare_split_objects(
            file,
            &parse_result.module,
            &interner,
            &analysis.type_map,
            &options,
            nsl_codegen::incremental::HarnessMode::Test,
            false,
        ) {
            Ok(Some(split)) => {
                let temp_dir = crate::commands::build::create_scratch_dir(&format!(
                    "nsl_test_{}",
                    std::process::id()
                ))
                .unwrap_or_else(|e| {
                    nsl_log::nsl_log!(ERROR, "cli", "error: could not create temp dir: {e}");
                    process::exit(1);
                });
                let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("test");
                let exe_name = if cfg!(target_os = "windows") {
                    format!("{stem}.exe")
                } else {
                    stem.to_string()
                };
                let exe_path = temp_dir.join(&exe_name);
                crate::commands::build::emit_pass_trace();
                if let Err(e) = nsl_codegen::linker::link_multi(&split.obj_paths, &exe_path) {
                    nsl_log::nsl_log!(ERROR, "cli", "link error: {e}");
                    process::exit(1);
                }
                let test_fns = split.test_fns.clone();
                (exe_path, temp_dir, test_fns, Some(split))
            }
            Ok(None) => {
                // Fallback: whole-module compilation
                let (obj_bytes, test_fns) = match nsl_codegen::compile_test(
                    &parse_result.module,
                    &interner,
                    &analysis.type_map,
                    false,
                    &options,
                ) {
                    Ok(result) => result,
                    Err(e) => crate::pipeline::exit_on_codegen_error_with_format(&source_map, &e, None, format),
                };
                let temp_dir = crate::commands::build::create_scratch_dir(&format!(
                    "nsl_test_{}",
                    std::process::id()
                ))
                .unwrap_or_else(|e| {
                    nsl_log::nsl_log!(ERROR, "cli", "error: could not create temp dir: {e}");
                    process::exit(1);
                });
                let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("test");
                let obj_path = temp_dir.join(format!("{stem}.o"));
                let exe_name = if cfg!(target_os = "windows") {
                    format!("{stem}.exe")
                } else {
                    stem.to_string()
                };
                let exe_path = temp_dir.join(&exe_name);
                if let Err(e) = std::fs::write(&obj_path, &obj_bytes) {
                    nsl_log::nsl_log!(ERROR, "cli", "error: could not write object file: {e}");
                    process::exit(1);
                }
                crate::commands::build::emit_pass_trace();
                match nsl_codegen::linker::link(&obj_path, &exe_path) {
                    Ok(()) => {
                        let _ = std::fs::remove_file(&obj_path);
                    }
                    Err(e) => {
                        nsl_log::nsl_log!(ERROR, "cli", "link error: {e}");
                        process::exit(1);
                    }
                }
                (exe_path, temp_dir, test_fns, None)
            }
            Err(e) => crate::pipeline::exit_on_codegen_error_with_format(&source_map, &e, None, format),
        }
    };

    // Apply filter
    let tests: Vec<&String> = if let Some(f) = filter {
        test_fns.iter().filter(|name| name.contains(f)).collect()
    } else {
        test_fns.iter().collect()
    };

    if tests.is_empty() {
        crate::commands::build::cleanup_temp_dir(&temp_dir);
        if format == nsl_errors::OutputFormat::Json {
            println!(
                "{{\"ok\":false,\"passed\":0,\"failed\":0,\"matched\":0,\"filter\":{},\"tests\":[]}}",
                serde_json::to_string(&filter).unwrap_or_else(|_| "null".to_string())
            );
        } else if let Some(f) = filter {
            nsl_log::nsl_log!(ERROR, "cli", "no tests match filter '{f}'");
        } else {
            nsl_log::nsl_log!(ERROR, "cli", "no @test functions found");
        }
        process::exit(2);
    }

    // Run each test (skipping clean, previously-passed tests unless --all).
    let mut passed = 0u32;
    let mut failed = 0u32;
    let mut newly_passed: HashSet<String> = HashSet::new();
    let mut json_tests: Vec<String> = Vec::new();

    if let Some(ref split) = split_opt {
        for clean_name in &test_fns {
            if !split.dirty_tests.contains(clean_name)
                && split.prev_passed_tests.contains(clean_name)
            {
                newly_passed.insert(clean_name.clone());
            }
        }
    }

    for test_name in &tests {
        let can_skip = !run_all
            && split_opt.as_ref().is_some_and(|split| {
                !split.dirty_tests.contains(*test_name)
                    && split.prev_passed_tests.contains(*test_name)
            });

        if can_skip {
            if format == nsl_errors::OutputFormat::Json {
                json_tests.push(format!(
                    "{{\"name\":{},\"passed\":true,\"cached\":true,\"stderr\":\"\"}}",
                    serde_json::to_string(test_name).unwrap_or_default()
                ));
            } else {
                println!("{test_name} ... PASS (cached)");
            }
            passed += 1;
            continue;
        }

        let output = std::process::Command::new(&exe_path)
            .args(["--run", test_name])
            .output()
            .unwrap_or_else(|e| {
                if format == nsl_errors::OutputFormat::Json {
                    println!(
                        "{{\"ok\":false,\"status\":\"error\",\"message\":{}}}",
                        serde_json::to_string(&format!("could not execute '{}': {e}", exe_path.display()))
                            .unwrap_or_default()
                    );
                } else {
                    nsl_log::nsl_log!(ERROR, "cli", "error: could not execute '{}': {e}", exe_path.display());
                }
                process::exit(1);
            });

        if output.status.success() {
            if format == nsl_errors::OutputFormat::Json {
                json_tests.push(format!(
                    "{{\"name\":{},\"passed\":true,\"cached\":false,\"stderr\":\"\"}}",
                    serde_json::to_string(test_name).unwrap_or_default()
                ));
            } else {
                println!("{test_name} ... PASS");
            }
            passed += 1;
            newly_passed.insert((*test_name).clone());
        } else {
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            if format == nsl_errors::OutputFormat::Json {
                json_tests.push(format!(
                    "{{\"name\":{},\"passed\":false,\"cached\":false,\"stderr\":{}}}",
                    serde_json::to_string(test_name).unwrap_or_default(),
                    serde_json::to_string(stderr.trim()).unwrap_or_default()
                ));
            } else {
                println!("{test_name} ... FAIL");
                if !stderr.is_empty() {
                    for line in stderr.lines() {
                        println!("  {line}");
                    }
                }
            }
            newly_passed.remove(*test_name);
            failed += 1;
        }
    }

    if let Some(ref split) = split_opt {
        let mut passed_list: Vec<String> = newly_passed.into_iter().collect();
        passed_list.sort();
        split.save_meta(&passed_list);
    }

    // Clean up
    crate::commands::build::cleanup_temp_dir(&temp_dir);

    // Summary
    if format == nsl_errors::OutputFormat::Json {
        println!(
            "{{\"ok\":{},\"passed\":{passed},\"failed\":{failed},\"matched\":{},\"tests\":[{}]}}",
            failed == 0,
            passed + failed,
            json_tests.join(",")
        );
    } else {
        println!("\n{passed} passed, {failed} failed");
    }

    if failed > 0 {
        process::exit(1);
    }
}

