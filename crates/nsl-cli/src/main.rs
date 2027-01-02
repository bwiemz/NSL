mod activation_enforce;
mod args;
mod ast_scan;
mod cli_reference;
mod commands;
mod debug;
mod formatter;
mod incremental_cache;
mod loader;
mod matmul_args;
mod meta_flags;
mod pipeline;
mod mangling;
mod resolver;
mod skill_gen;
mod specialize;
mod standalone;
mod stdlib_reference;
mod unique_names;

use std::process;

use clap::Parser as ClapParser;

use crate::args::{AbiCmd, Cli, DocCmd};

/// Scan a parsed module for a top-level `train { ... }` block.
///
/// Dev Tools Phase 4 Task 6: `nsl run --monitor` uses this detection to
/// decide whether to enable the health monitor (train program) or fall
/// back to the Phase 1/2 kernel-timing profile path (non-train program).
/// A train block may also stand inside a function, a loop or an `if`.
pub(crate) fn has_train_block(module: &nsl_ast::Module) -> bool {
    use nsl_ast::stmt::StmtKind;
    use nsl_ast::visitor::Visitor;

    struct Find(bool);
    impl Visitor for Find {
        fn visit_stmt(&mut self, arena: &nsl_ast::AstArena, stmt: nsl_ast::StmtId) {
            match *arena.stmt_kind(stmt) {
                StmtKind::TrainBlock(_) | StmtKind::DistillBlock(_) => self.0 = true,
                _ => nsl_ast::visitor::walk_stmt(self, arena, stmt),
            }
        }
    }
    let mut find = Find(false);
    nsl_ast::visitor::walk_module(&mut find, module);
    find.0
}


fn main() {
    // `NSL_EVENTS` is the compiled program's stream, not the compiler's: the
    // CLI inherits the variable it passes through to `nsl run`'s child, and
    // its compile-time diagnostics go through `nsl_log!` like the runtime's,
    // so without this the two processes would interleave their own `seq`
    // sequences in one file (`events_stream_gate` pins single-writer seq).
    nsl_log::ensure_installed();
    // Windows debug builds easily overflow the 1MB main-thread stack
    // because NSL's compile pipeline has deeply-nested passes (WRGA +
    // WGGO + source-AD + Cranelift lowering).  Run the real entry
    // point on a thread with a 16MB stack.  Release builds don't need
    // this but the cost is negligible.
    let child = std::thread::Builder::new()
        .name("nsl-main".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(main_inner)
        .expect("failed to spawn nsl-main thread");
    match child.join() {
        Ok(()) => {}
        Err(_) => std::process::exit(101),
    }
}

fn main_inner() {
    let cli = Cli::parse();

    match cli {
        Cli::Check(args) => commands::check::dispatch(args),
        Cli::Autotune { file, elements, freeze } => {
            commands::autotune::run_autotune(&file, elements, freeze.as_deref())
        }
        // Toolchain pin (NSL V2 plan 0.1): a model directory's
        // `nsl-toolchain.toml` decides which toolchain builds and runs it.
        // Honoured before anything is compiled; on a channel mismatch this
        // either hands the whole invocation to the pinned toolchain or exits.
        Cli::Build(args) => {
            nsl_cli::toolchain::enforce_pin(&args.file, args.ignore_toolchain_pin);
            commands::build::dispatch(args)
        }
        Cli::Run(args) => {
            nsl_cli::toolchain::enforce_pin(&args.file, args.ignore_toolchain_pin);
            commands::run::dispatch(args)
        }
        Cli::Test { file, filter, all, format } => {
            commands::test::run_test(&file, filter.as_deref(), all, format.into());
        }
        Cli::Export {
            file,
            output,
            format,
        } => {
            commands::export::run_export(&file, output.as_deref(), format.as_deref());
        }
        Cli::Convert { input, output } => {
            commands::convert::run_convert(&input, &output);
        }
        Cli::New { name, template } => {
            commands::init::run_new(&name, &template);
        }
        Cli::Init { name } => {
            commands::init::run_init(&name);
        }
        Cli::Bench {
            file,
            iters,
            warmup,
            target,
            format,
        } => {
            commands::bench::run(&file, iters, warmup, &target, format);
        }
        Cli::Guide { topic, format } => {
            commands::guide::run(topic.as_deref(), format);
        }
        Cli::Map {
            sig,
            module,
            effect,
            format,
        } => {
            commands::map::run(
                sig.as_deref(),
                module.as_deref(),
                effect.as_deref(),
                format,
            );
        }
        Cli::Show {
            symbol,
            docs,
            format,
        } => {
            commands::show::run(symbol.as_deref(), docs.as_deref(), format);
        }
        Cli::Fmt { files, check } => {
            commands::fmt::run_fmt(&files, check);
        }
        Cli::Debug {
            file,
            find_nan,
            diff,
            export_chrome,
        } => {
            debug::run_debug(
                &file,
                find_nan,
                diff.as_deref(),
                export_chrome.as_deref(),
            );
        }
        Cli::Profile {
            file,
            target,
            dtype,
            batch,
            seq,
            dim,
            no_fusion,
            memory,
            entry,
            json,
            explain_wggo,
            html,
        } => {
            let args = nsl_cli::profile::ProfileArgs {
                file,
                target,
                dtype,
                batch,
                seq,
                dim,
                fusion: !no_fusion,
                memory,
                entry,
                json,
                explain_wggo,
                html,
            };
            match nsl_cli::profile::run_profile(&args) {
                Ok(s) => println!("{s}"),
                Err(e) => {
                    nsl_log::nsl_log!(ERROR, "cli", "error: {e}");
                    process::exit(1);
                }
            }
        }
        #[cfg(feature = "tokenizer-onig")]
        Cli::Tokenize { dirs, output, vocab_size, min_freq, ext, transition, max_token_bytes } => {
            commands::tokenize::run_tokenize(
                &dirs, &output, vocab_size, min_freq, &ext, transition, max_token_bytes,
            );
        }

        Cli::PtxMetadata { file } => {
            commands::ptx_metadata::run(&file);
        }
        Cli::Env { cmd } => {
            commands::env::run(cmd);
        }
        Cli::Abi { cmd: AbiCmd::Python } => {
            print!("{}", nsl_abi::capi::render_python());
        }
        Cli::Doc { cmd: DocCmd::Cli } => {
            use clap::CommandFactory as _;
            print!("{}", cli_reference::render_markdown(&Cli::command()));
        }
        Cli::Doc { cmd: DocCmd::Stdlib } => {
            let Some(root) = resolver::stdlib_roots().into_iter().next() else {
                nsl_log::nsl_log!(ERROR, "cli", 
                    "nsl doc stdlib: no stdlib directory found (looked at $NSL_STDLIB_PATH, \
                     <exe>/stdlib, the toolchain layout, and ./stdlib)"
                );
                std::process::exit(1);
            };
            match stdlib_reference::render_markdown(&root) {
                Ok(md) => print!("{md}"),
                Err(e) => {
                    nsl_log::nsl_log!(ERROR, "cli", "nsl doc stdlib: {e}");
                    std::process::exit(1);
                }
            }
        }
        Cli::Doc { cmd: DocCmd::Skill } => {
            use clap::CommandFactory as _;
            let Some(root) = resolver::stdlib_roots().into_iter().next() else {
                nsl_log::nsl_log!(
                    ERROR,
                    "cli",
                    "nsl doc skill: no stdlib directory found"
                );
                std::process::exit(1);
            };
            match skill_gen::render_skill_md(&Cli::command(), &root) {
                Ok(md) => print!("{md}"),
                Err(e) => {
                    nsl_log::nsl_log!(ERROR, "cli", "nsl doc skill: {e}");
                    std::process::exit(1);
                }
            }
        }
        Cli::Doc { cmd: DocCmd::Llms } => {
            use clap::CommandFactory as _;
            let Some(root) = resolver::stdlib_roots().into_iter().next() else {
                nsl_log::nsl_log!(
                    ERROR,
                    "cli",
                    "nsl doc llms: no stdlib directory found"
                );
                std::process::exit(1);
            };
            match skill_gen::render_llms_txt(&Cli::command(), &root) {
                Ok(txt) => print!("{txt}"),
                Err(e) => {
                    nsl_log::nsl_log!(ERROR, "cli", "nsl doc llms: {e}");
                    std::process::exit(1);
                }
            }
        }
    }
}
