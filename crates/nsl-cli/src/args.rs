//! Command-line argument definitions (clap) for the `nsl` binary.
//!
//! The `Cli` enum and its subcommand/value enums were extracted verbatim
//! from `main.rs`; `main_inner` (still in `main.rs`) matches on them.

use std::path::PathBuf;

use clap::Parser as ClapParser;

/// Diagnostic/tool output format (`--format=tty|compact|json`).
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum CliOutputFormat {
    #[default]
    Tty,
    Compact,
    Json,
}

impl From<CliOutputFormat> for nsl_errors::OutputFormat {
    fn from(f: CliOutputFormat) -> Self {
        match f {
            CliOutputFormat::Tty => nsl_errors::OutputFormat::Tty,
            CliOutputFormat::Compact => nsl_errors::OutputFormat::Compact,
            CliOutputFormat::Json => nsl_errors::OutputFormat::Json,
        }
    }
}

/// Output format for `--training-report`.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingReportFormat {
    Text,
    Json,
}

/// `--target` value parser for `nsl build` / `nsl run`.
///
/// The compiler maps any target string it does not recognise to CUDA
/// (`GpuTarget::from_target_string`). Without this parser, a misspelt target
/// or a removed backend (`--target rocm`) would compile CUDA kernels without
/// any error. `validate_cli_target` documents the accepted spellings.
pub(crate) fn parse_target_arg(s: &str) -> Result<String, String> {
    nsl_codegen::gpu_target::validate_cli_target(s).map(|()| s.to_string())
}

// The clap command enum carries many subcommand-specific flags, so keeping it
// as a single enum is clearer than splitting every large variant into boxes.
#[allow(clippy::large_enum_variant)]
#[derive(ClapParser)]
// `nsl --version` names the toolchain channel too (`nsl 0.10.0 (toolchain
// channel dev)`): a pinned model's run says which toolchain it ran on.
#[command(
    name = "nsl",
    about = "NeuralScript Language Toolchain",
    version = nsl_cli::toolchain::VERSION
)]
pub(crate) enum Cli {
    /// Parse and type-check an NSL file
    Check(CheckArgs),

    /// Compile and execute an NSL program
    Run(RunArgs),

    /// Compile an NSL file to a native executable
    Build(BuildArgs),

    /// Run @test functions in an NSL file
    Test {
        /// Path to the .nsl test file
        file: PathBuf,

        /// Filter tests by name substring
        #[arg(long)]
        filter: Option<String>,

        /// Re-run all matching @test functions, bypassing incremental test skipping
        #[arg(long)]
        all: bool,

        /// Diagnostic and test summary output format
        #[arg(long, value_enum, default_value_t = CliOutputFormat::Tty)]
        format: CliOutputFormat,
    },

    /// Export model to ONNX or checkpoint to safetensors
    Export {
        /// Input file (.nsl for ONNX export, .nslm for safetensors conversion)
        file: PathBuf,

        /// Output file path
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Output format (onnx, safetensors) — inferred from extension if omitted
        #[arg(long)]
        format: Option<String>,
    },

    /// Convert between checkpoint formats (.nslm ↔ .safetensors)
    Convert {
        /// Input file (.nslm or .safetensors)
        input: PathBuf,

        /// Output file (.safetensors or .nslm) — extension determines direction
        output: PathBuf,
    },

    /// Create a new NeuralScript project
    New {
        /// Project name (creates directory)
        name: String,

        /// Project template (bin, lib, model)
        #[arg(long, default_value = "bin", value_parser = ["bin", "lib", "model"])]
        template: String,
    },

    /// Initialize a new NeuralScript project (alias of `nsl new`)
    Init {
        /// Project name (creates directory)
        name: String,
    },

    /// Run an NSL benchmark multiple times and report latency statistics
    Bench {
        /// Path to the .nsl file
        file: PathBuf,

        /// Number of timed iterations
        #[arg(long, default_value_t = 5)]
        iters: usize,

        /// Number of warmup runs before timing
        #[arg(long, default_value_t = 1)]
        warmup: usize,

        /// Compilation target (`cpu` or `cuda`/`sm_*`)
        #[arg(long, default_value = "cpu", value_parser = parse_target_arg)]
        target: String,

        /// Output format (tty, compact, json)
        #[arg(long, value_enum, default_value_t = CliOutputFormat::Tty)]
        format: CliOutputFormat,
    },

    /// Read built-in NeuralScript language & idioms guides offline
    Guide {
        /// Guide topic (omit or pass `list` to list all topics)
        topic: Option<String>,

        /// Output format (tty, compact, json)
        #[arg(long, value_enum, default_value_t = CliOutputFormat::Tty)]
        format: CliOutputFormat,
    },

    /// Search typed builtin and standard-library signatures
    Map {
        /// Filter by signature/name/glob pattern (e.g. `Tensor -> Tensor`, `*norm*`)
        #[arg(long)]
        sig: Option<String>,

        /// Filter by module prefix (e.g. `nsl.nn`)
        #[arg(long)]
        module: Option<String>,

        /// Filter by capability effect (e.g. `Fs`, `Io`, `Gpu`)
        #[arg(long)]
        effect: Option<String>,

        /// Output format (tty, compact, json)
        #[arg(long, value_enum, default_value_t = CliOutputFormat::Tty)]
        format: CliOutputFormat,
    },

    /// Inspect full documentation and effects for a symbol
    Show {
        /// Symbol name (e.g. `cross_entropy`, `RMSNorm`)
        symbol: Option<String>,

        /// Show docs for the named symbol
        #[arg(long)]
        docs: Option<String>,

        /// Output format (tty, compact, json)
        #[arg(long, value_enum, default_value_t = CliOutputFormat::Tty)]
        format: CliOutputFormat,
    },

    /// Format NeuralScript source files
    Fmt {
        /// Files to format
        files: Vec<String>,
        /// Check mode: exit non-zero if changes needed
        #[arg(long)]
        check: bool,
    },

    /// Read and analyze a tensor operation trace (.nsltrace binary)
    Debug {
        /// Path to the .nsltrace binary file
        file: PathBuf,

        /// Find first NaN/Inf operation
        #[arg(long)]
        find_nan: bool,

        /// Compare with another trace file
        #[arg(long)]
        diff: Option<PathBuf>,

        /// Export to Chrome tracing JSON file
        #[arg(long)]
        export_chrome: Option<PathBuf>,
    },

    /// Predictive performance profile for a target GPU
    Profile {
        /// Path to the .nsl file
        file: PathBuf,

        /// Target GPU (e.g., "h100", "a100", "rtx-4090")
        #[arg(long, default_value = "h100")]
        target: String,

        /// Dtype to cost (e.g., "bf16", "fp16", "fp8")
        #[arg(long, default_value = "bf16")]
        dtype: String,

        /// Concrete batch size to resolve shape symbols
        #[arg(long, default_value_t = 1)]
        batch: u64,

        /// Concrete sequence length to resolve shape symbols
        #[arg(long, default_value_t = 2048)]
        seq: u64,

        /// Extra shape-env bindings as "name=N" (repeatable)
        #[arg(long)]
        dim: Vec<String>,

        /// Disable fusion plan in the report
        #[arg(long)]
        no_fusion: bool,

        /// Include memory timeline in the report (Task 5)
        #[arg(long)]
        memory: bool,

        /// Entry point: "auto", "train", or "fn:<name>"
        #[arg(long, default_value = "auto")]
        entry: String,

        /// Emit machine-readable JSON instead of a formatted table
        #[arg(long)]
        json: bool,

        /// Run WGGO Full mode and append/attach the decision explanation
        #[arg(long)]
        explain_wggo: bool,

        /// Write a self-contained HTML report (inline-SVG roofline plot,
        /// per-op table, memory timeline) to this path
        #[arg(long)]
        html: Option<PathBuf>,
    },

    /// Measure @autotune kernel variants on this GPU and cache the winners
    /// (roadmap item 10 — the measured path; compiles themselves never
    /// benchmark). A Measured cache record short-circuits the cost model at
    /// every subsequent compile of the same kernel on the same device.
    Autotune {
        /// Path to the .nsl file containing @autotune kernels
        file: PathBuf,

        /// Representative element count for synthesized tensor arguments
        /// (matches the cost model's own workload assumption by default)
        #[arg(long, default_value_t = 1_048_576)]
        elements: usize,

        /// Also write a frozen tuning database of this run's measured
        /// records; prints the sha256 to pin with --autotune-db-sha256
        #[arg(long)]
        freeze: Option<PathBuf>,
    },

    /// Train a BPE tokenizer from source files
    #[cfg(feature = "tokenizer-onig")]
    Tokenize {
        /// Directories to scan for source files (default: stdlib/ examples/ tests/)
        #[arg(long, num_args = 1..)]
        dirs: Vec<String>,

        /// Output path for the tokenizer JSON file
        #[arg(short, long, default_value = "tokenizer.json")]
        output: PathBuf,

        /// Vocabulary size (default: 49152 — matches coder50m config)
        #[arg(long, default_value_t = 49152)]
        vocab_size: usize,

        /// Minimum token frequency (default: 2)
        #[arg(long, default_value_t = 2)]
        min_freq: u64,

        /// File extensions to include (default: .nsl)
        #[arg(long, default_value = "nsl")]
        ext: String,

        /// Vocabulary size at which the token boundary widens from words to
        /// whole lines, letting merges cross word boundaries (SuperBPE-style).
        /// Set to --vocab-size or above for ordinary word-bounded BPE.
        ///
        /// The default spends 5/6 of the vocabulary on ordinary subwords and the
        /// last sixth on cross-boundary units, which measured 29.7% fewer tokens
        /// for the same corpus while keeping the in-domain/out-of-domain
        /// compression gap at 1.24x (full relaxation from the start gives 1.44x).
        #[arg(long, default_value_t = 40960)]
        transition: usize,

        /// Longest token surface permitted, in bytes; 0 disables the cap.
        #[arg(long, default_value_t = 0)]
        max_token_bytes: usize,
    },

    /// Report static per-kernel PTX metadata (declared registers, shared
    /// memory, target SM) parsed from a synthesized `.ptx` file. Pure text
    /// analysis — no GPU or CUDA toolkit required.
    PtxMetadata {
        /// Path to a `.ptx` file (NSL- or ptxas-generated).
        file: PathBuf,
    },

    /// The `NSL_*` environment variables the toolchain reads: list the
    /// registry, or show which are set in the current environment.
    Env {
        #[command(subcommand)]
        cmd: EnvCmd,
    },

    /// Generated reference documentation: the CLI and standard-library reference pages.
    Doc {
        #[command(subcommand)]
        cmd: DocCmd,
    },

    /// The runtime C-ABI tables in `nsl-abi`: render the host-language mirrors.
    Abi {
        #[command(subcommand)]
        cmd: AbiCmd,
    },
}

/// `nsl abi` subcommands (roadmap A3: the C-API table in `nsl_abi::capi`,
/// rendered for host languages and gated against the checked-in copy).
#[derive(clap::Subcommand)]
pub(crate) enum AbiCmd {
    /// Emit the Python ctypes mirror that python/nslpy/_abi.py is generated
    /// from: one argtypes/restype pair per C-API symbol, from the table
    /// the runtime's build asserts against its implementations.
    Python,
}

/// `nsl doc` subcommands (roadmap Doc2: reference pages rendered from the
/// source of truth, gated against the checked-in copy).
#[derive(clap::Subcommand)]
pub(crate) enum DocCmd {
    /// Emit the Markdown CLI reference that docs/wiki/CLI-Reference.md is
    /// generated from: every subcommand with its positionals and flags,
    /// in the words of `nsl <command> --help`.
    Cli,
    /// Emit the Markdown standard-library reference that
    /// docs/wiki/Stdlib-Reference.md is generated from: every module in
    /// `stdlib/` with its functions and models, signatures from the parser
    /// and descriptions from `##` doc comments.
    Stdlib,
    /// Emit `SKILL.md` synthesized from `clap` CLI, builtins, and `stdlib/`.
    Skill,
    /// Emit `llms.txt` compact index synthesized from CLI, builtins, and `stdlib/`.
    Llms,
}

/// `nsl env` subcommands (roadmap A5: the env-var registry in `nsl-env`).
#[derive(clap::Subcommand)]
pub(crate) enum EnvCmd {
    /// Print the registry: every variable with its kind, default, tier and doc.
    List {
        /// Only this tier: behavior, perf, safety, platform, diagnostic, test.
        #[arg(long)]
        tier: Option<String>,

        /// Emit the Markdown page that docs/wiki/Environment-Variables.md is
        /// generated from (always the whole registry).
        #[arg(long, conflicts_with_all = ["json", "tier"])]
        markdown: bool,

        /// Emit a JSON array instead of the text table.
        #[arg(long)]
        json: bool,
    },

    /// Show the NSL_* variables set in this environment and their values,
    /// registered ones first; an NSL_* variable that is set but not in the
    /// registry is flagged (and makes the exit code 1 with --strict).
    Current {
        /// Exit 1 if any set NSL_* variable is not registered.
        #[arg(long)]
        strict: bool,

        /// Emit JSON.
        #[arg(long)]
        json: bool,
    },
}


#[derive(clap::Args)]
pub(crate) struct CheckArgs {
        /// Path to the .nsl file
        pub(crate) file: PathBuf,

        /// Print the token stream
        #[arg(long)]
        pub(crate) dump_tokens: bool,

        /// Print the AST as JSON
        #[arg(long)]
        pub(crate) dump_ast: bool,

        /// Print the inferred type map
        #[arg(long)]
        pub(crate) dump_types: bool,

        /// Print a compile-time shape-propagation trace
        #[arg(long)]
        pub(crate) shapes: bool,

        /// M37: Run roofline performance analysis (delegates to the
        /// `nsl profile` engine with its defaults; use `nsl profile`
        /// directly for entry-point/dim/JSON control)
        #[arg(long)]
        pub(crate) perf: bool,

        /// M37: Target GPU for performance analysis (e.g., "H100",
        /// "A100-PCIe"); requires --perf
        #[arg(long)]
        pub(crate) gpu: Option<String>,

        /// M37: Write Chrome tracing JSON to file. NOT IMPLEMENTED on
        /// `nsl check` — refused with an error; use
        /// `nsl debug <file.nsltrace> --export-chrome <out>` instead
        #[arg(long)]
        pub(crate) trace: Option<String>,

        /// M38a: Enable linear types ownership checking
        #[arg(long)]
        pub(crate) linear_types: bool,

        /// M45: Run compile-time NaN/Inf risk analysis
        #[arg(long)]
        pub(crate) nan_analysis: bool,

        /// M46: Deterministic mode. Compile-time non-determinism detection AND
        /// runtime routing to bit-reproducible kernel variants: the no-atomics
        /// embedding backward, the non-coalesced `sum_dim` route, and the
        /// flash-attention backward (whose phase-2 kernel accumulates dQ with
        /// a cross-CTA float atomicAdd, so its rounding follows scheduling
        /// order).
        ///
        /// The flash backward has no deterministic GPU variant yet, so this
        /// routes it to the CPU reference — correct, and roughly 36x the
        /// per-step cost at Coder-50M. `--deterministic` already makes that
        /// trade elsewhere (its deterministic sum/mean kernels are sequential
        /// single-thread PTX); budget for it before using this on a long run.
        #[arg(long)]
        pub(crate) deterministic: bool,

        /// M52: Run weight analysis report
        #[arg(long)]
        pub(crate) weight_analysis: bool,

        /// M52: Path to safetensors weight file for weight analysis
        #[arg(long)]
        pub(crate) weights: Option<PathBuf>,

        /// M52: Dead weight threshold for analysis (default: 1e-6)
        #[arg(long, default_value_t = 1e-6)]
        pub(crate) dead_weight_threshold: f64,

        /// M52: Sparsity threshold for analysis (default: 0.5)
        #[arg(long, default_value_t = 0.5)]
        pub(crate) sparse_threshold: f64,

        /// Emit a training-pipeline decision audit for every train block in the file.
        /// Pass without value for text output, or `--training-report=json` for JSON.
        #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "text")]
        pub(crate) training_report: Option<TrainingReportFormat>,

        /// CEP: rank the architectures the @search axes span, by the
        /// @cep_search objective, on an analytic cost estimate. Fails when
        /// no candidate meets the constraints.
        #[arg(long)]
        pub(crate) cep_search: bool,
        /// CEP: print an analytic cost estimate for the model (parameters,
        /// FLOPs, memory traffic, roofline latency of one forward pass).
        /// Nothing is compiled or measured.
        #[arg(long)]
        pub(crate) cep_profile: bool,
        /// CEP: target GPU for analysis (e.g. H100-SXM).
        #[arg(long)]
        pub(crate) cep_target: Option<String>,
        /// CEP: write the delta JSON here (default: <model>.cep.json).
        #[arg(long)]
        pub(crate) cep_out: Option<PathBuf>,

        /// CPKD Innovation 5: design a student architecture under a parameter
        /// budget via the CEP search oracle and print the teacher->student
        /// layer mapping. Budget accepts a raw integer or K/M/B suffix (e.g.
        /// "125M", "1.1B", "350000000"). Requires @search axes on the model.
        /// Uses `--weights` (if given) for teacher layer importance; without
        /// weights the mapping degenerates to the first k layers.
        #[arg(long, value_name = "PARAMS")]
        pub(crate) cpkd_design_student: Option<String>,
        /// CPKD: target GPU for student design (e.g. "H100-SXM", "RTX-4090");
        /// defaults to H100-SXM. Requires --cpkd-design-student.
        #[arg(long, value_name = "GPU")]
        pub(crate) cpkd_target: Option<String>,

        /// WRGA paper §8.3: emit the WRGA compilation report without running
        /// codegen output. Pass without value (or `-`) for stdout; provide a
        /// path to write to a file. Sister of `nsl build --wrga-report` but
        /// avoids producing a `.o`. Requires `@wrga` decorators in the source.
        #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "-")]
        pub(crate) wrga_analyze: Option<PathBuf>,

        /// WRGA paper §8.3: target GPU for the WRGA roofline analysis (e.g.
        /// "H100-SXM", "A100-PCIe", "rtx4090"). Overrides any `target=` set
        /// on `@wrga(...)` decorators. Looked up in the codegen GPU spec
        /// database; a name it does not have is an error.
        #[arg(long)]
        pub(crate) wrga_target: Option<String>,

        /// WRGA paper §8.3: emit a comparison of adapter parameter counts (this
        /// plan vs. LoRA at rank 16, GaLore and ReFT on the same sites) without
        /// running codegen output.
        /// Pass without value (or `-`) for stdout; provide a path to write to
        /// a file. Mutually exclusive with `--wrga-analyze`. Requires `@wrga`
        /// decorators in the source.
        #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "-")]
        pub(crate) wrga_compare: Option<PathBuf>,

        /// CSHA: attention-fusion mode ("auto", "boundary", "pipeline",
        /// "block", or "off").  Passing `--csha` without a value enables
        /// auto mode.  Mirrors `nsl run --csha` / `nsl build --csha`;
        /// drives the planner-only diagnostic surfaced by `--csha-report`.
        #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "auto")]
        pub(crate) csha: Option<String>,

        /// CSHA: print the attention-fusion report (paper §6.3) to stderr.
        /// Mirrors `nsl run --csha-report` / `nsl build --csha-report`.
        /// Runs the planner against the file's train block (if any) and
        /// emits the per-layer Boundary / Pipeline / Block tier decisions
        /// plus the backward-tier choice. No kernels are emitted.
        #[arg(long)]
        pub(crate) csha_report: bool,

        /// WRGA paper §9.3: ablate one or more Innovations from this run.
        /// Comma-separated tokens from `wengert | roofline | spectral | fusion
        /// | memory | all | none`. Default `none` (no ablation). `all` is
        /// shorthand for every Innovation. Combines with `--wrga-analyze` /
        /// `--wrga-compare` so users can measure the per-Innovation
        /// contribution to the report.
        ///
        /// Examples:
        ///   nsl check --wrga-analyze --wrga-ablate=fusion model.nsl
        ///   nsl check --wrga-compare --wrga-ablate=wengert,fusion model.nsl
        #[arg(long)]
        pub(crate) wrga_ablate: Option<String>,

        /// Milestone A: print the activation-contract report — one line per
        /// requested optimization surface (flag or decorator) with what
        /// became of it (applied / declined / witnessed / UNSATISFIED). On
        /// `nsl check` the report is informational only; enforcement happens
        /// on `build`/`run`, where the compile actually runs.
        #[arg(long)]
        pub(crate) activation_report: bool,

        /// Milestone A escape hatch: demote unsatisfied activation contracts
        /// (a requested feature whose owner recorded no disposition) from a
        /// hard error to a warning. For migration only — an inert request is
        /// a correctness bug in the invocation or the compiler.
        #[arg(long)]
        pub(crate) allow_inert_requests: bool,

        /// Milestone A escape hatch: demote UNKNOWN-decorator-name errors to
        /// warnings (one release, for migration).
        /// Documented-but-unimplemented decorators (e.g. @tie_weights) stay
        /// hard errors — accepting those would resurrect the silence this
        /// flag's namespace close exists to end.
        #[arg(long)]
        pub(crate) allow_unknown_decorators: bool,

        /// Diagnostic output format (tty, compact, json)
        #[arg(long, value_enum, default_value_t = CliOutputFormat::Tty)]
        pub(crate) format: CliOutputFormat,
}

/// Source-AD is in effect if EITHER `--source-ad` is given explicitly or
/// `--pretrain-optimized` is, since the bundle expands to include it.
///
/// Flags that need source-AD must require THIS GROUP, not `source_ad`:
/// `expand_pretrain_optimized` sets `source_ad` long after clap has finished
/// validating, so a bare `requires = "source_ad"` rejects
/// `--pretrain-optimized --fuse-wgrad-accum` even though the bundle would have
/// satisfied it. `multiple(true)` keeps `--source-ad --pretrain-optimized`
/// legal (an auto-created group would make them conflict).
macro_rules! source_ad_mode_group {
    () => {
        clap::ArgGroup::new("source_ad_mode")
            .args(["source_ad", "pretrain_optimized"])
            .multiple(true)
    };
}

#[derive(clap::Args)]
#[command(group(source_ad_mode_group!()))]
pub(crate) struct BuildArgs {
        /// Path to the .nsl file
        pub(crate) file: PathBuf,

        /// Output file path (default: input stem + .exe on Windows)
        #[arg(short, long)]
        pub(crate) output: Option<PathBuf>,

        /// Emit only the object file (skip linking). It goes to -o when given,
        /// else <stem>.o beside the source. A program that imports other
        /// modules emits one object per module into a scratch directory
        /// instead (each path is printed), and -o does not apply
        #[arg(long)]
        pub(crate) emit_obj: bool,

        /// Print the Cranelift IR for each function
        #[arg(long)]
        pub(crate) dump_ir: bool,

        /// Produce a zero-dependency standalone bundle (requires -w/--weights)
        #[arg(long)]
        pub(crate) standalone: bool,

        /// Path to the model's weights file (.safetensors). The built program
        /// loads it into the model when it starts (every parameter the file
        /// names), and may be specialized on the values of parameters it never
        /// writes; it then refuses to start if those tensors have changed.
        /// With --standalone the file is bundled into the executable instead
        #[arg(short = 'w', long)]
        pub(crate) weights: Option<PathBuf>,

        /// Weight embedding strategy: auto, always, never (default: auto)
        #[arg(long, default_value = "auto")]
        pub(crate) embed_weights: String,

        /// Size threshold in bytes above which auto mode streams weights instead of embedding (default: 256 MiB)
        #[arg(long, default_value_t = 268_435_456)]
        pub(crate) embed_threshold: u64,

        /// Skip @autotune benchmarking; use middle values from each parameter range
        #[arg(long)]
        pub(crate) no_autotune: bool,

        /// Re-run all @autotune benchmarks, ignoring cached results
        #[arg(long)]
        pub(crate) autotune_fresh: bool,

        /// Frozen tuning database (written by `nsl autotune --freeze`).
        /// Records are validated per lookup — device identity, cache key,
        /// schema — and win over the per-machine cache when they match.
        #[arg(long)]
        pub(crate) autotune_db: Option<PathBuf>,

        /// Refuse the tuning database unless its content sha256 matches —
        /// the reproducible-build pin printed by `nsl autotune --freeze`
        #[arg(long, requires = "autotune_db")]
        pub(crate) autotune_db_sha256: Option<String>,

        /// Delete the autotune cache directory and exit
        #[arg(long)]
        pub(crate) autotune_clean: bool,

        /// Show fusion optimization report on stderr
        #[arg(long)]
        pub(crate) fusion_report: bool,

        /// M36: VRAM budget (e.g., "8GB", "512MB") — fail if plan exceeds
        #[arg(long)]
        pub(crate) vram_budget: Option<String>,

        /// M36: Print memory plan report
        #[arg(long)]
        pub(crate) memory_report: bool,

        /// M38a: Enable linear types ownership checking
        #[arg(long)]
        pub(crate) linear_types: bool,

        /// Compile target: cuda (default), sm_<N> (e.g. sm_120; also sm<N>,
        /// cuda_sm<N>), or cpu. The ROCm, Metal, WebGPU and FPGA backends were
        /// removed (tag attic/scope-freeze-2026-10); naming one is an error
        #[arg(long, default_value = "cuda", value_parser = parse_target_arg)]
        pub(crate) target: String,

        /// Disable all fusion optimizations (for differential testing)
        #[arg(long)]
        pub(crate) disable_fusion: bool,

        /// Force tape-based AD (disable source-to-source AD)
        #[arg(long)]
        pub(crate) tape_ad: bool,

        /// Use compile-time source-to-source AD instead of runtime tape AD
        #[arg(long)]
        pub(crate) source_ad: bool,

        /// Pretraining bundle: the measured production flag set, `--source-ad
        /// --checkpoint-blocks --checkpoint-selective --fuse-rmsnorm-backward
        /// --fuse-wgrad-accum`, plus `--fuse-lm-head auto`. Explicit flags win
        /// (only unset values are filled; a typed `--checkpoint-blocks` alone
        /// keeps full block recompute); conflicts with `--tape-ad`.
        ///
        /// CHANGED 2026-11-15: the bundle used to be `--source-ad --wggo greedy
        /// --csha auto` plus the two fusions. `--wggo greedy` changes no memory
        /// and took the optimizer step off the batched multi-tensor AdamW
        /// launch: 0.82x tok/s at Coder-1B and 0.89x at Coder-500M against
        /// this set (models/benchmarks/MEMORY_OPTIONS_2026_11.md). Pass `--wggo greedy` / `--csha auto`
        /// explicitly for the planners.
        ///
        /// The two fusions change the ARITHMETIC, not just the schedule — that
        /// is why they are opt-in elsewhere. `--fuse-wgrad-accum` needs
        /// `grad_accumulation >= 2` in the train block (codegen says per block
        /// when it declines: `[wgrad-fusion] declined: ...`). A model without
        /// `blocks.N` parameters runs without checkpointing (CCR declines with a
        /// warning). `--training-reference` strips the fusions and the
        /// checkpointing back out, and `--fuse-wgrad-accum` is skipped (with a
        /// note) when `--grad-integrity`, `--optim-state-offload` or
        /// `--layerwise-accum` is set, since it refuses those.
        #[arg(long, conflicts_with = "tape_ad")]
        pub(crate) pretrain_optimized: bool,

        /// Debug training: disable fusion + FBIP, emit gradient checksums
        #[arg(long)]
        pub(crate) debug_training: bool,

        /// P0.3: gradient-integrity gate — assert every trainable parameter
        /// gets a finite, mostly-nonzero gradient each step; prints the
        /// [grad-integrity] snapshot at exit. Observes only (no opt changes).
        #[arg(long)]
        pub(crate) grad_integrity: bool,

        /// P1.7: reference-training mode — disable every training optimization
        /// (CCR, CSLA, weight-stream, offload, WGGO, CPDT/precision, CSHA,
        /// @fuse, FBIP, fused FASE step, fused-CE) for an independent baseline.
        #[arg(long)]
        pub(crate) training_reference: bool,

        /// M45: Run compile-time NaN/Inf risk analysis before codegen
        #[arg(long)]
        pub(crate) nan_analysis: bool,

        /// M43: 3D parallelism config (e.g., "dp=2, tp=4, pp=4")
        #[arg(long)]
        pub(crate) distribute: Option<String>,

        /// M43: ZeRO optimizer sharding stage (1, 2, or 3). ZeRO shards across
        /// ranks: with one device (`--devices 1`, the default) it shards
        /// nothing, saves no memory (measured 2026-11) and says so at compile
        /// time.
        #[arg(long)]
        pub(crate) zero_stage: Option<u32>,

        /// Item 11: elementwise 1/ws parameter sharding under --zero-stage 3.
        /// Eligible streamed params (static numel divisible by --devices)
        /// live as per-rank slices: all_gather materializes the layer
        /// window, gradients reduce_scatter, and every rank runs the fused
        /// AdamW step on its own slice. Ineligible params stay
        /// tensor-granular. AdamW/Adam only (Muon needs whole matrices).
        #[arg(long, requires = "zero_stage")]
        pub(crate) zero_elementwise: bool,

        /// M46: Deterministic mode. Compile-time non-determinism detection AND
        /// runtime routing to bit-reproducible kernel variants: the no-atomics
        /// embedding backward, the non-coalesced `sum_dim` route, and the
        /// flash-attention backward (whose phase-2 kernel accumulates dQ with
        /// a cross-CTA float atomicAdd, so its rounding follows scheduling
        /// order).
        ///
        /// The flash backward has no deterministic GPU variant yet, so this
        /// routes it to the CPU reference — correct, and roughly 36x the
        /// per-step cost at Coder-50M. `--deterministic` already makes that
        /// trade elsewhere (its deterministic sum/mean kernels are sequential
        /// single-thread PTX); budget for it before using this on a long run.
        #[arg(long)]
        pub(crate) deterministic: bool,

        /// Matmul arithmetic: --matmul-mode and the --bf16-* family.
        #[command(flatten)]
        pub(crate) matmul: crate::matmul_args::MatmulArgs,

        /// P0 certification: RNG seed for randn/rand/stochastic ops (see
        /// `run --seed`).
        #[arg(long)]
        pub(crate) seed: Option<u64>,

        /// M52: Dead weight threshold (default: 1e-6). Weights with |value| < threshold are
        /// zeroed in the compiler's copy, and a weight within it of the identity counts as the
        /// identity. With -w, rewrites that depend on weight values use the file's exact values
        /// unless this is given
        #[arg(long)]
        pub(crate) dead_weight_threshold: Option<f64>,

        /// M52: Sparsity threshold (default: 0.5). Matrices with near-zero fraction >= threshold get sparse annotation.
        #[arg(long, default_value_t = 0.5)]
        pub(crate) sparse_threshold: f64,

        /// M52: Disable constant folding of weight expressions
        #[arg(long)]
        pub(crate) no_constant_fold: bool,

        /// M52: Disable dead weight elimination
        #[arg(long)]
        pub(crate) no_dead_weight: bool,

        /// M52: Disable sparsity-aware codegen annotations
        #[arg(long)]
        pub(crate) no_sparse_codegen: bool,

        /// M62: Build as shared library (.so/.dylib/.dll) with stable C API
        #[arg(long)]
        pub(crate) shared_lib: bool,

        /// WRGA Milestone B.1: Emit the WRGA compilation report.
        /// With no value, prints to stdout.  With a path, writes to that file.
        #[arg(long, value_name = "PATH", num_args = 0..=1, default_missing_value = "-")]
        pub(crate) wrga_report: Option<PathBuf>,

        /// WRGA Milestone B.2 Task 3: fold WRGA memory hints into real
        /// allocations.  Default off — observational mode ships per B.1.
        #[arg(long, default_value_t = false)]
        pub(crate) wrga_fold_allocations: bool,

        /// WGGO: global-optimization mode ("full", "greedy", or "off").
        /// Passing `--wggo` without a value enables full mode.
        ///
        /// Not a memory option. With the production flags `greedy` changes no
        /// memory and costs 0.82x tok/s at Coder-1B bf16 and 0.89x at
        /// Coder-500M TF32 (2026-11, models/benchmarks/MEMORY_OPTIONS_2026_11.md): its plan routes the
        /// optimizer step off the batched multi-tensor AdamW launch.
        #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "full")]
        pub(crate) wggo: Option<String>,

        /// WGGO: print the global-optimization report to stderr
        #[arg(long)]
        pub(crate) wggo_report: bool,

        /// WGGO: lower the plan's optimizer-moment precision decisions
        /// (optim_m/v_bits) to real m/v storage dtypes. Opt-in: changes
        /// training numerics. WGGO decides reduced moments only with
        /// sensitivity data (`--wggo-weights`) or under `--wggo-memory-budget`;
        /// a train block for which it decided none is a compile error rather
        /// than a run identical to one without the flag (on the production
        /// recipes it was byte-identical, 2026-11). For a bf16 first moment
        /// regardless of a plan, use the optimizer argument
        /// `first_moment_dtype="bf16"`.
        #[arg(long)]
        pub(crate) wggo_moment_precision: bool,

        /// WGGO Stage 3: path to a `.nslweights` sidecar for real
        /// weight-based importance scoring.  Without this flag the
        /// analyzer falls back to uniform head scores.
        #[arg(long, value_name = "PATH")]
        pub(crate) wggo_weights: Option<PathBuf>,

        /// WGGO Stage 3: fraction of heads the default
        /// `min_retained_importance` threshold allows to be pruned.
        /// Clamped to [0.0, 0.9]; default 0.25.
        #[arg(long, value_name = "F")]
        pub(crate) wggo_prune_fraction: Option<f64>,

        /// WGGO: prune these layers (comma-separated, named as WGGO's layer
        /// graph names them, e.g. `blocks.1,blocks.3`). A whole block is
        /// removed by collapsing its residual chain to an identity; an
        /// unknown or non-prunable name is a hard error listing the known
        /// layers. Requires --source-ad and --wggo <full|greedy|auto>.
        #[arg(long, value_name = "NAMES")]
        pub(crate) wggo_prune_layers: Option<String>,

        /// WGGO: additionally prune floor(F x n) of the n block layers with the
        /// lowest weight-magnitude importance (RMS of each block's weights in
        /// --wggo-weights, normalized by the max), 0 < F < 1, never every
        /// block. Requires --wggo-weights, --source-ad and --wggo
        /// <full|greedy|auto>; a fraction that selects no layer is refused.
        #[arg(long, value_name = "F")]
        pub(crate) wggo_layer_prune_fraction: Option<f64>,

        /// WGGO: per-device resident training-memory budget in MiB. When
        /// set, the planner enforces the cap at both optimization levels
        /// (inter-layer DP + per-layer ILP) and, for a layer that does not
        /// fit with full-precision Adam moments, stores its first moment in
        /// BF16 — implies --wggo-moment-precision. The second moment is
        /// never narrowed, so the saving is 2 of the 8 moment bytes per
        /// parameter. Rejected if 0 or unparseable. A plan that cannot fit
        /// even then is a hard compile error. The planner sizes layers from
        /// a nominal shape, not this model's: treat the figures in its
        /// messages as model units.
        #[arg(long, value_name = "MIB")]
        pub(crate) wggo_memory_budget: Option<u64>,

        /// Optimizer-state offload (single-GPU ZeRO-Offload analog): keep the
        /// Adam/momentum state (m/v) HOST-resident (pinned when a GPU is
        /// live) and stage it to the device for each optimizer step. The
        /// gradient accumulator (m_partial) is host-resident too and is
        /// staged on every micro-batch: 3x parameter bytes of VRAM freed
        /// for AdamW (-11.8 GiB at Coder-1B), at 0.42x tok/s there (0.60x of
        /// the same flags without --fuse-wgrad-accum, which it refuses;
        /// 2026-11, models/benchmarks/MEMORY_OPTIONS_2026_11.md). The update math still runs on the
        /// GPU in f32, so FASE == AdamW exactness is preserved; the copy-back
        /// overlaps the next parameter's update on a dedicated transfer
        /// stream. COMPOSES with reduced-precision moments
        /// (--wggo-moment-precision / --wggo-memory-budget): host state is
        /// then stored at the planned dtype and staged through an on-device
        /// quant/dequant envelope, halving the PCIe staging traffic. Env
        /// kill-switches: NSL_OFFLOAD_SYNC=1 (synchronous copy-back),
        /// NSL_OFFLOAD_PAGEABLE=1 (pageable host buffers). Not supported on
        /// pipelined train blocks.
        #[arg(long)]
        pub(crate) optim_state_offload: bool,

        /// CCR (docs/research/CCR.pdf) block-granular activation
        /// checkpointing on the source-AD path: each transformer block's
        /// interior activations are freed after the forward and recomputed
        /// just before that block's backward, so activation residency drops
        /// from O(layers x interiors) to O(layers x boundaries + one
        /// block's interiors). Bit-exact — the recompute replays the same
        /// kernels in the same order on the same inputs (dropout results
        /// and random draws are never replayed; they stay saved). The build
        /// fails on a model without `blocks.N`-style structure.
        #[arg(long)]
        pub(crate) checkpoint_blocks: bool,

        /// With --checkpoint-blocks: selective policy (never recompute
        /// matmul-class ops; replay only cheap norms/RoPE/elementwise).
        /// Less memory reduction at near-zero recompute cost.
        #[arg(long, requires = "checkpoint_blocks")]
        pub(crate) checkpoint_selective: bool,

        /// With --checkpoint-blocks: a budget in MiB, used once. At a fixed
        /// --checkpoint-stride it is the bytes of block interiors that may
        /// stay SAVED: a knapsack flips the tensors that cost most to
        /// recompute (an operation count from their shapes) back to SAVE
        /// within it. Under --checkpoint-stride auto|dp it is instead the
        /// cap on the projected block-activation peak the search honours.
        /// It is the number given; nothing is added to it. Needs static
        /// tensor sizes (literal shapes, or a DataLoader with literal
        /// batch_size and seq_len and drop_last=true): the build fails when
        /// no recomputed tensor has one.
        #[arg(long, requires = "checkpoint_blocks")]
        pub(crate) checkpoint_budget_mib: Option<u64>,

        /// With --checkpoint-blocks: periodic checkpointing (Item 8). `N`
        /// (an integer >= 1) coalesces every N transformer-block anchors into
        /// one CCR super-segment — saving only every N-th block boundary and
        /// recomputing the N-block span, for a ~N x smaller saved-boundary
        /// surface (the activation surface CSLA buffers across the accumulation
        /// window). `1` (default) = classic per-block. `auto` searches uniform
        /// strides: the smallest stride whose projected peak fits
        /// --checkpoint-budget-mib, or the smallest projected peak when no
        /// budget is given or none fits. `dp` (P5 item 21) runs the
        /// non-uniform partition DP — minimum estimated recompute time
        /// subject to --checkpoint-budget-mib (smallest projected peak
        /// without one), with the CSLA window applied. Its time estimate is
        /// a launch count times the local GPU's database constants, not a
        /// measurement. The projected peak counts the tensors computed
        /// inside the blocks only, not the rest of the step or the
        /// backward's temporaries. `auto` and `dp` need a static size for
        /// every tensor computed inside the blocks (from literal shapes, or
        /// from a DataLoader with literal batch_size and seq_len and
        /// drop_last=true) and fail the build otherwise. Any choice is
        /// bit-exact.
        #[arg(
            long,
            requires = "checkpoint_blocks",
            default_value = "1",
            value_parser = crate::meta_flags::checkpoint_stride_arg
        )]
        pub(crate) checkpoint_stride: String,

        /// Item 9 + P5 item 20: lower the source-AD RMSNorm input gradient
        /// AND the gamma gradient to fused kernels (native GPU / CPU) instead
        /// of the ~11-op / 7-op decompositions — fewer launches, no
        /// [rows, cols] temporaries, less HBM traffic. Requires source-AD
        /// (`--source-ad`, or `--pretrain-optimized`, which enables this too).
        /// Matches the decomposition to an f32 tolerance (opt-in speedup);
        /// the fused paths are bit-deterministic run-to-run.
        #[arg(long, requires = "source_ad_mode")]
        pub(crate) fuse_rmsnorm_backward: bool,

        /// Item 7: collapse the source-AD weight-gradient chain
        /// (transpose -> batched matmul -> reduce) AND the FASE Deferred
        /// accumulate into ONE cuBLAS call, writing straight into m_partial.
        /// Removes the [B, d, o] raw-gradient temporary — B times the size of
        /// the parameter — and the reduce's full read-back over it.
        /// Requires source-AD (`--source-ad`, or `--pretrain-optimized`, which
        /// enables this too) and a FASE-Deferred plan.
        ///
        /// A Deferred plan needs `grad_accumulation >= 2` in the train block.
        /// Every block that cannot reach it is named on stderr
        /// (`[wgrad-fusion] declined: train block #N — ...`); the flag is
        /// REFUSED only when no block in the whole program could fuse, so a
        /// program that accumulates in one block and not another still builds.
        ///
        /// NOT bit-exact: products are summed in cuBLAS's order rather than
        /// rounding each per-batch partial first. Measured against an f64
        /// reference it is closer to the true gradient than the chain it
        /// replaces in 2 of 3 shapes, but validate loss parity at the repo's
        /// 3-4 dp standard before relying on it.
        ///
        /// Refuses --grad-integrity (which must read the raw gradient this
        /// never materializes), --optim-state-offload (host-resident
        /// m_partial the device GEMM cannot write), and --layerwise-accum
        /// (pre-sliced tapes defeat the fusion's single-reader proof).
        ///
        /// Measured with the other production flags (2026-11, models/benchmarks/MEMORY_OPTIONS_2026_11.md):
        /// 1.41x tok/s at Coder-1B with bf16 GEMMs, 1.25x with TF32, 1.29x at
        /// Coder-500M TF32, at no memory cost.
        #[arg(
            long,
            requires = "source_ad_mode",
            conflicts_with_all = ["grad_integrity", "optim_state_offload", "layerwise_accum"]
        )]
        pub(crate) fuse_wgrad_accum: bool,

        /// With --checkpoint-selective: store the saved matmul-class
        /// activations as bf16, each cast at the end of its block segment
        /// and widened back before the backward reads it. Not bit-exact —
        /// backward reads rounded activations; validate loss parity at the
        /// 3-4 dp standard. `bf16` is the only format: IEEE half precision
        /// (fp16) was withdrawn because it overflows above 65504 with no
        /// range check and turned the loss into NaN.
        #[arg(long, requires = "checkpoint_selective", value_parser = ["bf16"])]
        pub(crate) checkpoint_compress: Option<String>,

        /// CSLA Stage-2 (docs/research/CSLA paper §7): window-buffered
        /// training schedule. The N micro-batches of a FASE-Deferred
        /// accumulation window run their forwards first (buffering only
        /// the adjoint-read batch-dependent tensors), then the backward
        /// replays the whole window. Bit-exact with the interleaved
        /// baseline. Requires --checkpoint-blocks + --source-ad and a
        /// FASE-Deferred plan (AdamW/Adam, grad_accumulation >= 2);
        /// refuses grad_clip / --optim-state-offload / mode tables loudly.
        #[arg(long, requires = "checkpoint_blocks")]
        pub(crate) layerwise_accum: bool,

        /// With --layerwise-accum: layer WEIGHT streaming (D2b). A streamed
        /// layer-grouped parameter lives in a pinned host mirror and holds a
        /// device buffer only inside its brackets: the forward uploads each
        /// layer right before its CCR segment and evicts it after its last
        /// primal read; the window backward re-uploads per replay range and
        /// writes back after that layer's update. Teardown restores residency
        /// for model_save/eval. Byte-preserving / bit-exact.
        ///
        /// WHETHER anything streams is decided at run time: a residency
        /// policy keeps parameters device-resident while the VRAM free at
        /// the first registration exceeds a reserve (half the card,
        /// NSL_WS_RESIDENT_RESERVE_MIB), and streams only the excess. On a
        /// 32 GB card it streams nothing at Coder-1B and the run then runs
        /// out of memory; NSL_WS_RESIDENT=0 streams every layer, and
        /// NSL_WS_COUNTER=1 prints the decision at exit. Measured (2026-11,
        /// models/benchmarks/MEMORY_OPTIONS_2026_11.md), streaming everything removes the layer weights
        /// (3.4 GiB at 1B) at 0.83x of the same flags without streaming, but
        /// --layerwise-accum's forward keeps every block's activations until
        /// the end of the forward, so the run's peak is above the
        /// production flags' (+0.3 GiB at 1B, +8 GiB at 500M).
        #[arg(long, requires = "layerwise_accum")]
        pub(crate) weight_stream: bool,

        /// P4 item 17: authoritative parameter storage dtype for training.
        /// `bf16-sr` stores every streamed parameter as a device-resident
        /// BF16 buffer (no FP32 master copy) and applies the fused AdamW
        /// update with compiler-owned counter-based stochastic rounding
        /// (deterministic in --seed, the step, and the parameter/element
        /// index). Requires --weight-stream + the fused AdamW step; refuses
        /// Muon, ZeRO, offload, and reduced-precision-moment compositions.
        #[arg(long, value_name = "DTYPE", default_value = "f32",
              value_parser = ["f32", "bf16-sr"])]
        pub(crate) param_dtype: String,

        /// Item 5 (Milestone C p2 Stage-2B): place admitted backward
        /// temporaries at fixed transient-arena offsets instead of letting the
        /// caching allocator choose an address per step.
        ///
        /// Admission is narrow on purpose — statically sized, non-escaping,
        /// non-aliasing backward temporaries produced by an op proven to make
        /// exactly one device allocation. Saved tensors, views, external
        /// workspaces and optimizer-visible values are excluded by
        /// construction. `[arena] placement:` reports what was admitted and,
        /// more usefully, what was refused and to which rule.
        ///
        /// The payoff is address stability for CUDA-graph capture, not bytes.
        /// EXPERIMENTAL until `scripts/arena-parity.sh` is green: a liveness
        /// error here is silent memory corruption, which is why placement is
        /// staged behind the analysis rather than shipped with it.
        #[arg(long)]
        pub(crate) transient_arena: bool,

        /// Item 4: authorize the compiler to install a fused LM head that no
        /// `@fused_lm_ce` decorator asked for.
        ///
        /// `auto` recognises the `matmul(x, transpose(W)) [+ bias] ->
        /// cross_entropy` chain, reads `(vocab, hidden)` off the weight's
        /// declared dims and the row count off the DataLoader, and falls back
        /// to the composite path (saying why, on stderr) when any of that
        /// cannot be proven. `require` makes the fallback a compile error.
        /// `--pretrain-optimized` selects `auto`.
        ///
        /// An explicit `@fused_lm_ce` on a train block always wins, including
        /// `enabled = false`, which is an opt-out this must not overturn.
        #[arg(long, value_name = "MODE", value_parser = ["off", "auto", "require"])]
        pub(crate) fuse_lm_head: Option<String>,

        /// P4 item 18: Muon optimizer-state storage ladder. `bf16` stores
        /// the first-moment (momentum) buffers in BF16 with an FP32 working
        /// buffer per update and a counter-based stochastically-rounded
        /// store (v stays f32). `int8-blockwise` and `int4-structural` are
        /// later ladder rungs — currently refused.
        #[arg(long, value_name = "DTYPE", default_value = "f32",
              value_parser = ["f32", "bf16", "int8-blockwise", "int4-structural"])]
        pub(crate) muon_state_dtype: String,

        /// Muon perf campaign: shape-grouped batched Newton-Schulz for all
        /// Muon-routed rank-2 hidden matrices — one batched-GEMM pipeline
        /// per optimizer step (tensor-core TF32 strided-batched GEMMs over
        /// persistent workspaces) instead of ~15 GEMM launches per matrix.
        /// GPU-only; tolerance-equivalent to the sequential primitive (the
        /// AdamW-routed arm stays bit-for-bit stdlib). Refuses
        /// --layerwise-accum, --optim-state-offload and --zero-stage.
        #[arg(long, default_value_t = false)]
        pub(crate) muon_batch_ns: bool,

        /// Muon perf campaign: with --optim-state-offload, keep Muon-routed
        /// params' momentum DEVICE-resident (skips its per-step PCIe
        /// stage-in/writeback; AdamW state for embeddings/head/vectors
        /// stays offloaded). Removes the mixed recipe's only per-step
        /// optimizer-state round trip at the cost of one f32 momentum
        /// surface in VRAM.
        #[arg(long, default_value_t = false)]
        pub(crate) muon_resident_momentum: bool,



        /// P5 item 19: opportunistic per-region CUDA graph capture/replay.
        /// Each source-AD lowering (forward slice, backward layer range,
        /// recompute segment) records its launch sequence, captures it as a
        /// CUDA graph once stable across steps, and replays it with
        /// per-launch verification + eager self-repair on any divergence.
        /// Requires --source-ad; refuses ZeRO, @pipeline, --cuda-sync and
        /// the kernel profiler. Bit-exact (same kernels, same order, same
        /// stream). NSL_CUDA_GRAPHS=0 disables at runtime;
        /// NSL_CUDA_GRAPH_LOG=1 traces capture decisions.
        ///
        /// It turns off the timed cublasLt GEMM selection (the tune
        /// synchronises) and, with bf16 GEMMs, the bf16 weight-cast cache.
        /// Measured with the production flags (2026-11, models/benchmarks/MEMORY_OPTIONS_2026_11.md):
        /// 0.85x tok/s at Coder-1B TF32, 0.90x with bf16 GEMMs (where it
        /// also lowers the peak by the cast cache's 1.8 GiB), 0.84x at
        /// Coder-500M TF32.
        #[arg(long)]
        pub(crate) cuda_graphs: bool,

        /// Item 10 (requires --weight-stream): batch each layer's per-param
        /// transfers into ONE contiguous host<->device transfer through a
        /// stable, reused device staging arena. Fewer CUDA calls, one large
        /// PCIe transaction per layer, stable device addresses, less
        /// fragmentation. Bit-exact with the per-param path. Measured
        /// (2026-11): 0.83x of per-parameter streaming at Coder-1B and
        /// -500M, because every pack upload first gathers the per-parameter
        /// host mirrors into a staging buffer with one host memcpy.
        #[arg(long, requires = "weight_stream")]
        pub(crate) stream_arena: bool,

        /// Item 11 (requires --stream-arena): double-buffer the backward
        /// weight stream — prefetch each layer's pack (async HtoD) while the
        /// previous layer computes, guarded by a per-pack CUDA event. WGGO
        /// activates the overlap only where compute hides the transfer.
        /// Bit-exact with the synchronous arena path. Measured (2026-11):
        /// within 1% of the arena path without it.
        #[arg(long, requires = "stream_arena")]
        pub(crate) stream_prefetch: bool,

        /// Item 11 writeback half (requires --stream-arena): issue each layer
        /// pack's post-update DtoH on the transfer stream instead of blocking
        /// — the next layer's compute overlaps the writeback; the mirror
        /// scatter lands at the runtime's drain points. Bit-exact. Measured
        /// (2026-11), with --stream-prefetch: 1.01-1.02x of the arena path.
        #[arg(long, requires = "stream_arena")]
        pub(crate) stream_async_writeback: bool,

        /// Number of devices in the target cluster (compile-time
        /// `world_size`).  Drives WGGO's ZeRO sharding budget and the
        /// tensor-parallel `world_size` baked into the artifact.  Unlike the
        /// `run` command's `--devices`, this does not spawn processes — it
        /// only informs the compiler's global-optimization plan.
        #[arg(long, default_value_t = 1)]
        pub(crate) devices: u32,

        /// CSHA: attention-fusion mode ("auto", "boundary", "pipeline",
        /// "block", or "off").  Passing `--csha` without a value enables
        /// auto mode.
        #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "auto")]
        pub(crate) csha: Option<String>,

        /// CSHA: print the attention-fusion report to stderr
        #[arg(long)]
        pub(crate) csha_report: bool,

        /// CPDT: planner mode ("full", "zero_only", or "off").
        /// Passing `--cpdt` without a value enables full mode.
        #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "full")]
        pub(crate) cpdt: Option<String>,

        /// CPDT: number of GPUs in the target cluster. Required when `--cpdt` is set.
        #[arg(long, value_name = "N")]
        pub(crate) cpdt_num_gpus: Option<u32>,

        /// CPDT: intra-node bandwidth in bytes/sec (default 9e11 = 900 GB/s).
        #[arg(long, value_name = "BPS", default_value_t = 9e11)]
        pub(crate) cpdt_intra_bw: f64,

        /// CPDT: inter-node bandwidth in bytes/sec (default 1e11 = 100 GB/s).
        #[arg(long, value_name = "BPS", default_value_t = 1e11)]
        pub(crate) cpdt_inter_bw: f64,

        /// CPDT: emit the full plan to stdout. Implies `--cpdt` (full mode).
        #[arg(long, default_value_t = false)]
        pub(crate) cpdt_report: bool,

        /// CPDT: memory available on each GPU, in GiB, for the ZeRO planner's
        /// fit test (default 80).
        #[arg(long, value_name = "GIB", default_value_t = 80.0)]
        pub(crate) cpdt_memory_budget: f64,

        /// CPDT: under `--cpdt full` with weights, slice out MoE experts whose
        /// router column has norm below 0.01. Off by default: a near-zero
        /// column does not show an expert is unused, so this can change the
        /// model's output.
        #[arg(long, default_value_t = false)]
        pub(crate) cpdt_prune_experts: bool,

        /// CFIE: compiler-fused inference-engine mode ("full",
        /// "sampling", or "off").  Passing `--cfie` without a value
        /// enables full mode.  Overrides the serve block's `@cfie`
        /// decorator; serve-block CFIE keys (kv_layout, sampling:, ...)
        /// activate CFIE even without this flag.
        #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "full")]
        pub(crate) cfie: Option<String>,

        /// CFIE: also write the inference build report to this file.
        /// The report always prints to stderr when CFIE is active.
        #[arg(long, value_name = "PATH")]
        pub(crate) cfie_report: Option<PathBuf>,

        /// CEP: plan a structured prune of attention heads and FFN width
        /// from weight magnitudes (requires --weights, .nslm or
        /// .safetensors). Prints a report and writes the delta; builds no
        /// binary. Fails, writing nothing, when the sparsity target or a
        /// constraint cannot be met.
        #[arg(long)]
        pub(crate) cep_prune: bool,
        /// CEP: as --cep-prune, and whole layers may be dropped as well.
        /// Requires --weights. Mutually exclusive with --cep-prune.
        #[arg(long)]
        pub(crate) cep_joint: bool,
        /// CEP: target GPU for analysis (e.g. H100-SXM).
        #[arg(long)]
        pub(crate) cep_target: Option<String>,
        /// CEP: override the decorator's prune sparsity.
        #[arg(long)]
        pub(crate) cep_sparsity: Option<f64>,
        /// CEP: write the delta JSON here (default: <model>.cep.json).
        #[arg(long)]
        pub(crate) cep_out: Option<PathBuf>,
        /// CEP: also write the pruned (sliced) weights here. A .nslm path
        /// (which `model_load` reads) needs --weights to be .nslm too;
        /// any other path is written as .safetensors.
        #[arg(long)]
        pub(crate) cep_emit_weights: Option<PathBuf>,
        /// CEP: also write the NSL source with the pruned dimensions here.
        /// The plan is then kept uniform across layers, and `preserve` is
        /// refused, because the source has one block constructor.
        #[arg(long)]
        pub(crate) cep_emit_source: Option<PathBuf>,

        /// Milestone A: print the activation-contract report — one line per
        /// requested optimization surface (flag or decorator) with what
        /// became of it (applied / declined / witnessed / UNSATISFIED).
        #[arg(long)]
        pub(crate) activation_report: bool,

        /// Milestone A escape hatch: demote unsatisfied activation contracts
        /// (a requested feature whose owner recorded no disposition) from a
        /// hard error to a warning. For migration only — an inert request is
        /// a correctness bug in the invocation or the compiler.
        #[arg(long)]
        pub(crate) allow_inert_requests: bool,

        /// Milestone A escape hatch: demote UNKNOWN-decorator-name errors to
        /// warnings (one release, for migration).
        /// Documented-but-unimplemented decorators (e.g. @tie_weights) stay
        /// hard errors — accepting those would resurrect the silence this
        /// flag's namespace close exists to end.
        #[arg(long)]
        pub(crate) allow_unknown_decorators: bool,

        /// Run on this toolchain even when the input's `nsl-toolchain.toml`
        /// pins another toolchain channel. Without it, a pinned model hands
        /// over to the installed toolchain for its channel
        /// (`~/.nsl/toolchains/<channel>/bin/nsl`), or is refused when none is
        /// installed. The nearest pin file in the input's directory or above
        /// it applies; a malformed pin file is refused even with this flag.
        #[arg(long)]
        pub(crate) ignore_toolchain_pin: bool,
}

#[derive(clap::Args)]
#[command(group(source_ad_mode_group!()))]
pub(crate) struct RunArgs {
        /// Path to the .nsl file
        pub(crate) file: PathBuf,

        /// Enable memory profiling (writes memory_profile.json on exit)
        #[arg(long)]
        pub(crate) profile_memory: bool,

        /// Enable kernel profiling (writes kernel_profile.json on exit)
        #[arg(long)]
        pub(crate) profile_kernels: bool,

        /// Enable all profilers and merge into profile.json
        #[arg(long)]
        pub(crate) profile: bool,

        /// Number of GPUs for tensor parallelism (spawns N processes)
        #[arg(long, default_value = "1")]
        pub(crate) devices: u32,

        /// P4 item 14: collective backend for multi-rank runs — "sim"
        /// (CPU-shm reference, default), "sim-gpu" (CUDA-aware TEST backend —
        /// device-pointer API staged through the CPU-shm reduce; validates the
        /// GPU plumbing on one GPU), or "nccl" (real CUDA-aware
        /// collectives; requires an nccl-featured build with libnccl).
        #[arg(long, default_value = "sim")]
        pub(crate) collectives: String,

        /// M41: Number of prefill workers for disaggregated inference
        #[arg(long, default_value = "1")]
        pub(crate) prefill_workers: u32,

        /// M41: Number of decode workers for disaggregated inference
        #[arg(long, default_value = "1")]
        pub(crate) decode_workers: u32,

        /// Compile target: cuda (default), sm_<N> (e.g. sm_120; also sm<N>,
        /// cuda_sm<N>), or cpu. The ROCm, Metal, WebGPU and FPGA backends were
        /// removed (tag attic/scope-freeze-2026-10); naming one is an error
        #[arg(long, default_value = "cuda", value_parser = parse_target_arg)]
        pub(crate) target: String,

        /// Disable all fusion optimizations (for differential testing)
        #[arg(long)]
        pub(crate) disable_fusion: bool,

        /// Force tape-based AD (disable source-to-source AD)
        #[arg(long)]
        pub(crate) tape_ad: bool,

        /// Use compile-time source-to-source AD instead of runtime tape AD
        #[arg(long)]
        pub(crate) source_ad: bool,

        /// Pretraining bundle: the measured production flag set, `--source-ad
        /// --checkpoint-blocks --checkpoint-selective --fuse-rmsnorm-backward
        /// --fuse-wgrad-accum`, plus `--fuse-lm-head auto`. Explicit flags win
        /// (only unset values are filled; a typed `--checkpoint-blocks` alone
        /// keeps full block recompute); conflicts with `--tape-ad`.
        ///
        /// CHANGED 2026-11-15: the bundle used to be `--source-ad --wggo greedy
        /// --csha auto` plus the two fusions. `--wggo greedy` changes no memory
        /// and took the optimizer step off the batched multi-tensor AdamW
        /// launch: 0.82x tok/s at Coder-1B and 0.89x at Coder-500M against
        /// this set (models/benchmarks/MEMORY_OPTIONS_2026_11.md). Pass `--wggo greedy` / `--csha auto`
        /// explicitly for the planners.
        ///
        /// The two fusions change the ARITHMETIC, not just the schedule — that
        /// is why they are opt-in elsewhere. `--fuse-wgrad-accum` needs
        /// `grad_accumulation >= 2` in the train block (codegen says per block
        /// when it declines: `[wgrad-fusion] declined: ...`). A model without
        /// `blocks.N` parameters runs without checkpointing (CCR declines with a
        /// warning). `--training-reference` strips the fusions and the
        /// checkpointing back out, and `--fuse-wgrad-accum` is skipped (with a
        /// note) when `--grad-integrity`, `--optim-state-offload` or
        /// `--layerwise-accum` is set, since it refuses those.
        #[arg(long, conflicts_with = "tape_ad")]
        pub(crate) pretrain_optimized: bool,

        /// Debug training: disable fusion + FBIP, emit gradient checksums
        #[arg(long)]
        pub(crate) debug_training: bool,

        /// P0.3: gradient-integrity gate — assert every trainable parameter
        /// gets a finite, mostly-nonzero gradient each step; prints the
        /// [grad-integrity] snapshot at exit. Observes only (no opt changes).
        #[arg(long)]
        pub(crate) grad_integrity: bool,

        /// P1.7: reference-training mode — disable every training optimization
        /// (CCR, CSLA, weight-stream, offload, WGGO, CPDT/precision, CSHA,
        /// @fuse, FBIP, fused FASE step, fused-CE) for an independent baseline.
        #[arg(long)]
        pub(crate) training_reference: bool,

        /// Record every tensor operation to `trace.nsltrace` for `nsl debug`, and
        /// warn at the first NaN/Inf
        #[arg(long)]
        pub(crate) trace_ops: bool,

        /// M46: Deterministic mode. Compile-time non-determinism detection AND
        /// runtime routing to bit-reproducible kernel variants: the no-atomics
        /// embedding backward, the non-coalesced `sum_dim` route, and the
        /// flash-attention backward (whose phase-2 kernel accumulates dQ with
        /// a cross-CTA float atomicAdd, so its rounding follows scheduling
        /// order).
        ///
        /// The flash backward has no deterministic GPU variant yet, so this
        /// routes it to the CPU reference — correct, and roughly 36x the
        /// per-step cost at Coder-50M. `--deterministic` already makes that
        /// trade elsewhere (its deterministic sum/mean kernels are sequential
        /// single-thread PTX); budget for it before using this on a long run.
        #[arg(long)]
        pub(crate) deterministic: bool,

        /// Matmul arithmetic: --matmul-mode and the --bf16-* family.
        #[command(flatten)]
        pub(crate) matmul: crate::matmul_args::MatmulArgs,

        /// P0 certification: RNG seed for randn/rand/stochastic ops.
        /// Overrides the historical 42 under --deterministic and also seeds
        /// non-deterministic runs (distinct reproducible inits for
        /// multi-seed campaigns).
        #[arg(long)]
        pub(crate) seed: Option<u64>,

        /// M43: 3D parallelism config (e.g., "dp=2, tp=4, pp=4")
        #[arg(long)]
        pub(crate) distribute: Option<String>,

        /// M43: ZeRO optimizer sharding stage (1, 2, or 3). ZeRO shards across
        /// ranks: with one device (`--devices 1`, the default) it shards
        /// nothing, saves no memory (measured 2026-11) and says so at compile
        /// time.
        #[arg(long)]
        pub(crate) zero_stage: Option<u32>,

        /// Item 11: elementwise 1/ws parameter sharding under --zero-stage 3
        /// (see `nsl build --help` for the full description).
        #[arg(long, requires = "zero_stage")]
        pub(crate) zero_elementwise: bool,

        /// GPU model for the `--monitor` predicted-vs-actual profile when the
        /// program has no train block (e.g., "A100-SXM", "Orin"; default "h100")
        #[arg(long)]
        pub(crate) gpu: Option<String>,

        /// Synchronize after every CUDA kernel launch (debug: surfaces async GPU errors)
        #[arg(long)]
        pub(crate) cuda_sync: bool,

        /// ELTLS instrumentation: print a GPU memory report at end of run.
        /// Prints epilog_frees_total plus (with --features cuda) the
        /// live caching-allocator block summary and driver/allocator stats.
        #[arg(long)]
        pub(crate) gpu_mem_report: bool,

        /// Render predicted-vs-actual kernel timings instead of running the program
        #[arg(long)]
        pub(crate) monitor: bool,

        /// Health-monitor flush interval in steps (default 100; requires --monitor)
        #[arg(long, value_name = "N")]
        pub(crate) health_interval: Option<u64>,

        /// Activate @inspect hooks: dump tensor stats/contents to .nsl-inspect/
        #[arg(long)]
        pub(crate) inspect: bool,

        /// CSHA: attention-fusion mode ("auto", "boundary", "pipeline",
        /// "block", or "off").  Passing `--csha` without a value enables
        /// auto mode.  Mirrors `nsl build --csha`.
        #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "auto")]
        pub(crate) csha: Option<String>,

        /// CSHA: print the attention-fusion report to stderr
        #[arg(long)]
        pub(crate) csha_report: bool,

        /// M38a: Enable linear types ownership checking
        #[arg(long)]
        pub(crate) linear_types: bool,

        /// CPDT: planner mode ("full", "zero_only", or "off").
        /// Passing `--cpdt` without a value enables full mode.
        /// Mirrors `nsl build --cpdt` so precision-adaptive training
        /// executes end-to-end via `nsl run`.
        #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "full")]
        pub(crate) cpdt: Option<String>,

        /// CPDT: number of GPUs in the target cluster. Required when `--cpdt` is set.
        #[arg(long, value_name = "N")]
        pub(crate) cpdt_num_gpus: Option<u32>,

        /// CPDT: intra-node bandwidth in bytes/sec (default 9e11 = 900 GB/s).
        #[arg(long, value_name = "BPS", default_value_t = 9e11)]
        pub(crate) cpdt_intra_bw: f64,

        /// CPDT: inter-node bandwidth in bytes/sec (default 1e11 = 100 GB/s).
        #[arg(long, value_name = "BPS", default_value_t = 1e11)]
        pub(crate) cpdt_inter_bw: f64,

        /// CPDT: emit the full plan to stdout. Implies `--cpdt` (full mode).
        #[arg(long, default_value_t = false)]
        pub(crate) cpdt_report: bool,

        /// CPDT: memory available on each GPU, in GiB, for the ZeRO planner's
        /// fit test (default 80).
        #[arg(long, value_name = "GIB", default_value_t = 80.0)]
        pub(crate) cpdt_memory_budget: f64,

        /// CPDT: under `--cpdt full` with weights, slice out MoE experts whose
        /// router column has norm below 0.01. Off by default: a near-zero
        /// column does not show an expert is unused, so this can change the
        /// model's output.
        #[arg(long, default_value_t = false)]
        pub(crate) cpdt_prune_experts: bool,

        /// WGGO: global-optimization mode ("full", "greedy", "off", or "auto").
        /// Passing `--wggo` without a value enables full mode. Mirrors
        /// `nsl build --wggo` so the WGGO mode-table dispatch reaches
        /// `emit_unified_optim_step_dispatch` end-to-end via `nsl run`.
        ///
        /// Not a memory option. With the production flags `greedy` changes no
        /// memory and costs 0.82x tok/s at Coder-1B bf16 and 0.89x at
        /// Coder-500M TF32 (2026-11, models/benchmarks/MEMORY_OPTIONS_2026_11.md): its plan routes the
        /// optimizer step off the batched multi-tensor AdamW launch.
        #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "full")]
        pub(crate) wggo: Option<String>,

        /// WGGO: print the global-optimization report to stderr
        #[arg(long)]
        pub(crate) wggo_report: bool,

        /// WGGO: lower the plan's optimizer-moment precision decisions
        /// (optim_m/v_bits) to real m/v storage dtypes. Opt-in: changes
        /// training numerics. WGGO decides reduced moments only with
        /// sensitivity data (`--wggo-weights`) or under `--wggo-memory-budget`;
        /// a train block for which it decided none is a compile error rather
        /// than a run identical to one without the flag (on the production
        /// recipes it was byte-identical, 2026-11). For a bf16 first moment
        /// regardless of a plan, use the optimizer argument
        /// `first_moment_dtype="bf16"`.
        #[arg(long)]
        pub(crate) wggo_moment_precision: bool,

        /// WGGO Stage 3: path to a `.nslweights` sidecar for real
        /// weight-based importance scoring. Without this flag the analyzer
        /// falls back to uniform head scores.
        #[arg(long, value_name = "PATH")]
        pub(crate) wggo_weights: Option<PathBuf>,

        /// WGGO Stage 3: fraction of heads the default
        /// `min_retained_importance` threshold allows to be pruned.
        /// Clamped to [0.0, 0.9]; default 0.25.
        #[arg(long, value_name = "F")]
        pub(crate) wggo_prune_fraction: Option<f64>,

        /// WGGO: prune these layers (comma-separated, named as WGGO's layer
        /// graph names them, e.g. `blocks.1,blocks.3`). A whole block is
        /// removed by collapsing its residual chain to an identity; an
        /// unknown or non-prunable name is a hard error listing the known
        /// layers. Requires --source-ad and --wggo <full|greedy|auto>.
        #[arg(long, value_name = "NAMES")]
        pub(crate) wggo_prune_layers: Option<String>,

        /// WGGO: additionally prune floor(F x n) of the n block layers with the
        /// lowest weight-magnitude importance (RMS of each block's weights in
        /// --wggo-weights, normalized by the max), 0 < F < 1, never every
        /// block. Requires --wggo-weights, --source-ad and --wggo
        /// <full|greedy|auto>; a fraction that selects no layer is refused.
        #[arg(long, value_name = "F")]
        pub(crate) wggo_layer_prune_fraction: Option<f64>,

        /// WGGO: per-device resident training-memory budget in MiB. When
        /// set, the planner enforces the cap at both optimization levels
        /// (inter-layer DP + per-layer ILP) and, for a layer that does not
        /// fit with full-precision Adam moments, stores its first moment in
        /// BF16 — implies --wggo-moment-precision. The second moment is
        /// never narrowed, so the saving is 2 of the 8 moment bytes per
        /// parameter. Rejected if 0 or unparseable. A plan that cannot fit
        /// even then is a hard compile error. The planner sizes layers from
        /// a nominal shape, not this model's: treat the figures in its
        /// messages as model units.
        #[arg(long, value_name = "MIB")]
        pub(crate) wggo_memory_budget: Option<u64>,

        /// Optimizer-state offload (single-GPU ZeRO-Offload analog): keep the
        /// Adam/momentum state (m/v) HOST-resident (pinned when a GPU is
        /// live) and stage it to the device for each optimizer step. The
        /// gradient accumulator (m_partial) is host-resident too and is
        /// staged on every micro-batch: 3x parameter bytes of VRAM freed
        /// for AdamW (-11.8 GiB at Coder-1B), at 0.42x tok/s there (0.60x of
        /// the same flags without --fuse-wgrad-accum, which it refuses;
        /// 2026-11, models/benchmarks/MEMORY_OPTIONS_2026_11.md). The update math still runs on the
        /// GPU in f32, so FASE == AdamW exactness is preserved; the copy-back
        /// overlaps the next parameter's update on a dedicated transfer
        /// stream. COMPOSES with reduced-precision moments
        /// (--wggo-moment-precision / --wggo-memory-budget): host state is
        /// then stored at the planned dtype and staged through an on-device
        /// quant/dequant envelope, halving the PCIe staging traffic. Env
        /// kill-switches: NSL_OFFLOAD_SYNC=1 (synchronous copy-back),
        /// NSL_OFFLOAD_PAGEABLE=1 (pageable host buffers). Not supported on
        /// pipelined train blocks.
        #[arg(long)]
        pub(crate) optim_state_offload: bool,

        /// CCR (docs/research/CCR.pdf) block-granular activation
        /// checkpointing on the source-AD path: each transformer block's
        /// interior activations are freed after the forward and recomputed
        /// just before that block's backward, so activation residency drops
        /// from O(layers x interiors) to O(layers x boundaries + one
        /// block's interiors). Bit-exact — the recompute replays the same
        /// kernels in the same order on the same inputs (dropout results
        /// and random draws are never replayed; they stay saved). The build
        /// fails on a model without `blocks.N`-style structure.
        #[arg(long)]
        pub(crate) checkpoint_blocks: bool,

        /// With --checkpoint-blocks: selective policy (never recompute
        /// matmul-class ops; replay only cheap norms/RoPE/elementwise).
        /// Less memory reduction at near-zero recompute cost.
        #[arg(long, requires = "checkpoint_blocks")]
        pub(crate) checkpoint_selective: bool,

        /// With --checkpoint-blocks: a budget in MiB, used once. At a fixed
        /// --checkpoint-stride it is the bytes of block interiors that may
        /// stay SAVED: a knapsack flips the tensors that cost most to
        /// recompute (an operation count from their shapes) back to SAVE
        /// within it. Under --checkpoint-stride auto|dp it is instead the
        /// cap on the projected block-activation peak the search honours.
        /// It is the number given; nothing is added to it. Needs static
        /// tensor sizes (literal shapes, or a DataLoader with literal
        /// batch_size and seq_len and drop_last=true): the build fails when
        /// no recomputed tensor has one.
        #[arg(long, requires = "checkpoint_blocks")]
        pub(crate) checkpoint_budget_mib: Option<u64>,

        /// With --checkpoint-blocks: periodic checkpointing (Item 8). `N`
        /// (an integer >= 1) coalesces every N transformer-block anchors into
        /// one CCR super-segment — saving only every N-th block boundary and
        /// recomputing the N-block span, for a ~N x smaller saved-boundary
        /// surface (the activation surface CSLA buffers across the accumulation
        /// window). `1` (default) = classic per-block. `auto` searches uniform
        /// strides: the smallest stride whose projected peak fits
        /// --checkpoint-budget-mib, or the smallest projected peak when no
        /// budget is given or none fits. `dp` (P5 item 21) runs the
        /// non-uniform partition DP — minimum estimated recompute time
        /// subject to --checkpoint-budget-mib (smallest projected peak
        /// without one), with the CSLA window applied. Its time estimate is
        /// a launch count times the local GPU's database constants, not a
        /// measurement. The projected peak counts the tensors computed
        /// inside the blocks only, not the rest of the step or the
        /// backward's temporaries. `auto` and `dp` need a static size for
        /// every tensor computed inside the blocks (from literal shapes, or
        /// from a DataLoader with literal batch_size and seq_len and
        /// drop_last=true) and fail the build otherwise. Any choice is
        /// bit-exact.
        #[arg(
            long,
            requires = "checkpoint_blocks",
            default_value = "1",
            value_parser = crate::meta_flags::checkpoint_stride_arg
        )]
        pub(crate) checkpoint_stride: String,

        /// Item 9 + P5 item 20: lower the source-AD RMSNorm input gradient
        /// AND the gamma gradient to fused kernels (native GPU / CPU) instead
        /// of the ~11-op / 7-op decompositions — fewer launches, no
        /// [rows, cols] temporaries, less HBM traffic. Requires source-AD
        /// (`--source-ad`, or `--pretrain-optimized`, which enables this too).
        /// Matches the decomposition to an f32 tolerance (opt-in speedup);
        /// the fused paths are bit-deterministic run-to-run.
        #[arg(long, requires = "source_ad_mode")]
        pub(crate) fuse_rmsnorm_backward: bool,

        /// Item 7: collapse the source-AD weight-gradient chain
        /// (transpose -> batched matmul -> reduce) AND the FASE Deferred
        /// accumulate into ONE cuBLAS call, writing straight into m_partial.
        /// Removes the [B, d, o] raw-gradient temporary — B times the size of
        /// the parameter — and the reduce's full read-back over it.
        /// Requires source-AD (`--source-ad`, or `--pretrain-optimized`, which
        /// enables this too) and a FASE-Deferred plan.
        ///
        /// A Deferred plan needs `grad_accumulation >= 2` in the train block.
        /// Every block that cannot reach it is named on stderr
        /// (`[wgrad-fusion] declined: train block #N — ...`); the flag is
        /// REFUSED only when no block in the whole program could fuse, so a
        /// program that accumulates in one block and not another still builds.
        ///
        /// NOT bit-exact: products are summed in cuBLAS's order rather than
        /// rounding each per-batch partial first. Measured against an f64
        /// reference it is closer to the true gradient than the chain it
        /// replaces in 2 of 3 shapes, but validate loss parity at the repo's
        /// 3-4 dp standard before relying on it.
        ///
        /// Refuses --grad-integrity (which must read the raw gradient this
        /// never materializes), --optim-state-offload (host-resident
        /// m_partial the device GEMM cannot write), and --layerwise-accum
        /// (pre-sliced tapes defeat the fusion's single-reader proof).
        ///
        /// Measured with the other production flags (2026-11, models/benchmarks/MEMORY_OPTIONS_2026_11.md):
        /// 1.41x tok/s at Coder-1B with bf16 GEMMs, 1.25x with TF32, 1.29x at
        /// Coder-500M TF32, at no memory cost.
        #[arg(
            long,
            requires = "source_ad_mode",
            conflicts_with_all = ["grad_integrity", "optim_state_offload", "layerwise_accum"]
        )]
        pub(crate) fuse_wgrad_accum: bool,

        /// With --checkpoint-selective: store the saved matmul-class
        /// activations as bf16, each cast at the end of its block segment
        /// and widened back before the backward reads it. Not bit-exact —
        /// backward reads rounded activations; validate loss parity at the
        /// 3-4 dp standard. `bf16` is the only format: IEEE half precision
        /// (fp16) was withdrawn because it overflows above 65504 with no
        /// range check and turned the loss into NaN.
        #[arg(long, requires = "checkpoint_selective", value_parser = ["bf16"])]
        pub(crate) checkpoint_compress: Option<String>,

        /// CSLA Stage-2 (docs/research/CSLA paper §7): window-buffered
        /// training schedule. The N micro-batches of a FASE-Deferred
        /// accumulation window run their forwards first (buffering only
        /// the adjoint-read batch-dependent tensors), then the backward
        /// replays the whole window. Bit-exact with the interleaved
        /// baseline. Requires --checkpoint-blocks + --source-ad and a
        /// FASE-Deferred plan (AdamW/Adam, grad_accumulation >= 2);
        /// refuses grad_clip / --optim-state-offload / mode tables loudly.
        #[arg(long, requires = "checkpoint_blocks")]
        pub(crate) layerwise_accum: bool,

        /// With --layerwise-accum: layer WEIGHT streaming (D2b). A streamed
        /// layer-grouped parameter lives in a pinned host mirror and holds a
        /// device buffer only inside its brackets: the forward uploads each
        /// layer right before its CCR segment and evicts it after its last
        /// primal read; the window backward re-uploads per replay range and
        /// writes back after that layer's update. Teardown restores residency
        /// for model_save/eval. Byte-preserving / bit-exact.
        ///
        /// WHETHER anything streams is decided at run time: a residency
        /// policy keeps parameters device-resident while the VRAM free at
        /// the first registration exceeds a reserve (half the card,
        /// NSL_WS_RESIDENT_RESERVE_MIB), and streams only the excess. On a
        /// 32 GB card it streams nothing at Coder-1B and the run then runs
        /// out of memory; NSL_WS_RESIDENT=0 streams every layer, and
        /// NSL_WS_COUNTER=1 prints the decision at exit. Measured (2026-11,
        /// models/benchmarks/MEMORY_OPTIONS_2026_11.md), streaming everything removes the layer weights
        /// (3.4 GiB at 1B) at 0.83x of the same flags without streaming, but
        /// --layerwise-accum's forward keeps every block's activations until
        /// the end of the forward, so the run's peak is above the
        /// production flags' (+0.3 GiB at 1B, +8 GiB at 500M).
        #[arg(long, requires = "layerwise_accum")]
        pub(crate) weight_stream: bool,

        /// P4 item 17: authoritative parameter storage dtype for training.
        /// `bf16-sr` stores every streamed parameter as a device-resident
        /// BF16 buffer (no FP32 master copy) and applies the fused AdamW
        /// update with compiler-owned counter-based stochastic rounding
        /// (deterministic in --seed, the step, and the parameter/element
        /// index). Requires --weight-stream + the fused AdamW step; refuses
        /// Muon, ZeRO, offload, and reduced-precision-moment compositions.
        #[arg(long, value_name = "DTYPE", default_value = "f32",
              value_parser = ["f32", "bf16-sr"])]
        pub(crate) param_dtype: String,

        /// Item 5 (Milestone C p2 Stage-2B): place admitted backward
        /// temporaries at fixed transient-arena offsets instead of letting the
        /// caching allocator choose an address per step.
        ///
        /// Admission is narrow on purpose — statically sized, non-escaping,
        /// non-aliasing backward temporaries produced by an op proven to make
        /// exactly one device allocation. Saved tensors, views, external
        /// workspaces and optimizer-visible values are excluded by
        /// construction. `[arena] placement:` reports what was admitted and,
        /// more usefully, what was refused and to which rule.
        ///
        /// The payoff is address stability for CUDA-graph capture, not bytes.
        /// EXPERIMENTAL until `scripts/arena-parity.sh` is green: a liveness
        /// error here is silent memory corruption, which is why placement is
        /// staged behind the analysis rather than shipped with it.
        #[arg(long)]
        pub(crate) transient_arena: bool,

        /// Item 4: authorize the compiler to install a fused LM head that no
        /// `@fused_lm_ce` decorator asked for.
        ///
        /// `auto` recognises the `matmul(x, transpose(W)) [+ bias] ->
        /// cross_entropy` chain, reads `(vocab, hidden)` off the weight's
        /// declared dims and the row count off the DataLoader, and falls back
        /// to the composite path (saying why, on stderr) when any of that
        /// cannot be proven. `require` makes the fallback a compile error.
        /// `--pretrain-optimized` selects `auto`.
        ///
        /// An explicit `@fused_lm_ce` on a train block always wins, including
        /// `enabled = false`, which is an opt-out this must not overturn.
        #[arg(long, value_name = "MODE", value_parser = ["off", "auto", "require"])]
        pub(crate) fuse_lm_head: Option<String>,

        /// P4 item 18: Muon optimizer-state storage ladder. `bf16` stores
        /// the first-moment (momentum) buffers in BF16 with an FP32 working
        /// buffer per update and a counter-based stochastically-rounded
        /// store (v stays f32). `int8-blockwise` and `int4-structural` are
        /// later ladder rungs — currently refused.
        #[arg(long, value_name = "DTYPE", default_value = "f32",
              value_parser = ["f32", "bf16", "int8-blockwise", "int4-structural"])]
        pub(crate) muon_state_dtype: String,

        /// Muon perf campaign: shape-grouped batched Newton-Schulz for all
        /// Muon-routed rank-2 hidden matrices — one batched-GEMM pipeline
        /// per optimizer step (tensor-core TF32 strided-batched GEMMs over
        /// persistent workspaces) instead of ~15 GEMM launches per matrix.
        /// GPU-only; tolerance-equivalent to the sequential primitive (the
        /// AdamW-routed arm stays bit-for-bit stdlib). Refuses
        /// --layerwise-accum, --optim-state-offload and --zero-stage.
        #[arg(long, default_value_t = false)]
        pub(crate) muon_batch_ns: bool,

        /// Muon perf campaign: with --optim-state-offload, keep Muon-routed
        /// params' momentum DEVICE-resident (skips its per-step PCIe
        /// stage-in/writeback; AdamW state for embeddings/head/vectors
        /// stays offloaded). Removes the mixed recipe's only per-step
        /// optimizer-state round trip at the cost of one f32 momentum
        /// surface in VRAM.
        #[arg(long, default_value_t = false)]
        pub(crate) muon_resident_momentum: bool,



        /// P5 item 19: opportunistic per-region CUDA graph capture/replay.
        /// Each source-AD lowering (forward slice, backward layer range,
        /// recompute segment) records its launch sequence, captures it as a
        /// CUDA graph once stable across steps, and replays it with
        /// per-launch verification + eager self-repair on any divergence.
        /// Requires --source-ad; refuses ZeRO, @pipeline, --cuda-sync and
        /// the kernel profiler. Bit-exact (same kernels, same order, same
        /// stream). NSL_CUDA_GRAPHS=0 disables at runtime;
        /// NSL_CUDA_GRAPH_LOG=1 traces capture decisions.
        ///
        /// It turns off the timed cublasLt GEMM selection (the tune
        /// synchronises) and, with bf16 GEMMs, the bf16 weight-cast cache.
        /// Measured with the production flags (2026-11, models/benchmarks/MEMORY_OPTIONS_2026_11.md):
        /// 0.85x tok/s at Coder-1B TF32, 0.90x with bf16 GEMMs (where it
        /// also lowers the peak by the cast cache's 1.8 GiB), 0.84x at
        /// Coder-500M TF32.
        #[arg(long)]
        pub(crate) cuda_graphs: bool,

        /// Item 10 (requires --weight-stream): batch each layer's per-param
        /// transfers into ONE contiguous host<->device transfer through a
        /// stable, reused device staging arena. Bit-exact with per-param.
        /// Measured (2026-11): 0.83x of per-parameter streaming at Coder-1B
        /// and -500M (each upload gathers the host mirrors with a memcpy).
        #[arg(long, requires = "weight_stream")]
        pub(crate) stream_arena: bool,

        /// Item 11 (requires --stream-arena): double-buffer the backward
        /// weight stream with async prefetch + per-pack CUDA events. Bit-exact.
        /// Measured (2026-11): within 1% of the arena path without it.
        #[arg(long, requires = "stream_arena")]
        pub(crate) stream_prefetch: bool,

        /// Item 11 writeback half (requires --stream-arena): async pack
        /// writeback DtoH on the transfer stream; scatter at drain points.
        /// Measured (2026-11), with --stream-prefetch: 1.01-1.02x of the arena path.
        #[arg(long, requires = "stream_arena")]
        pub(crate) stream_async_writeback: bool,

        /// Path to the model's weights file (.safetensors). The program runs
        /// with the file's values: every parameter the file names is loaded
        /// when its model is constructed. Also the input to the weight-aware
        /// planners (CPDT, WRGA, CEP). Mirrors `nsl build -w/--weights`.
        #[arg(short = 'w', long)]
        pub(crate) weights: Option<PathBuf>,

        /// Milestone A: print the activation-contract report — one line per
        /// requested optimization surface (flag or decorator) with what
        /// became of it (applied / declined / witnessed / UNSATISFIED).
        #[arg(long)]
        pub(crate) activation_report: bool,

        /// Milestone A escape hatch: demote unsatisfied activation contracts
        /// (a requested feature whose owner recorded no disposition) from a
        /// hard error to a warning. For migration only — an inert request is
        /// a correctness bug in the invocation or the compiler.
        #[arg(long)]
        pub(crate) allow_inert_requests: bool,

        /// Milestone A escape hatch: demote UNKNOWN-decorator-name errors to
        /// warnings (one release, for migration).
        /// Documented-but-unimplemented decorators (e.g. @tie_weights) stay
        /// hard errors — accepting those would resurrect the silence this
        /// flag's namespace close exists to end.
        #[arg(long)]
        pub(crate) allow_unknown_decorators: bool,

        /// Run on this toolchain even when the input's `nsl-toolchain.toml`
        /// pins another toolchain channel. Without it, a pinned model hands
        /// over to the installed toolchain for its channel
        /// (`~/.nsl/toolchains/<channel>/bin/nsl`), or is refused when none is
        /// installed. The nearest pin file in the input's directory or above
        /// it applies; a malformed pin file is refused even with this flag.
        #[arg(long)]
        pub(crate) ignore_toolchain_pin: bool,

        /// Arguments to pass to the compiled program
        #[arg(last = true)]
        pub(crate) args: Vec<String>,
}

#[cfg(test)]
mod source_ad_mode_tests {
    use super::Cli;
    use clap::Parser as _;

    fn parses(args: &[&str]) -> Result<(), String> {
        Cli::try_parse_from(args).map(|_| ()).map_err(|e| e.to_string())
    }

    /// The bug this group exists to fix: `--pretrain-optimized` expands to
    /// include `--source-ad`, but that happens in `expand_pretrain_optimized`,
    /// long after clap has validated. While the fusion flags required the bare
    /// `source_ad` field, the pretraining bundle could not be combined with
    /// either of them — clap rejected the invocation with "the following
    /// required arguments were not provided: --source-ad".
    #[test]
    fn pretrain_optimized_satisfies_the_fusion_flags_source_ad_requirement() {
        for extra in [
            vec!["--fuse-rmsnorm-backward"],
            vec!["--fuse-wgrad-accum"],
            vec!["--fuse-rmsnorm-backward", "--fuse-wgrad-accum"],
        ] {
            let mut args = vec!["nsl", "run", "--pretrain-optimized"];
            args.extend(&extra);
            args.push("m.nsl");
            assert!(
                parses(&args).is_ok(),
                "--pretrain-optimized should satisfy source-AD for {extra:?}, got: {:?}",
                parses(&args).unwrap_err()
            );
        }
    }

    /// The requirement must still BITE: neither fusion may be used without
    /// source-AD arriving from somewhere.
    #[test]
    fn fusion_flags_still_require_source_ad_from_somewhere() {
        for flag in ["--fuse-rmsnorm-backward", "--fuse-wgrad-accum"] {
            let err = parses(&["nsl", "run", flag, "m.nsl"])
                .expect_err("must be rejected without source-AD");
            assert!(
                err.contains("--source-ad") || err.contains("source_ad"),
                "{flag}: error should name the missing requirement, got: {err}"
            );
        }
    }

    /// `multiple(true)` on the group — an auto-created clap group would make
    /// these two mutually exclusive, breaking a combination that is legal today.
    #[test]
    fn source_ad_and_pretrain_optimized_remain_combinable() {
        assert!(parses(&["nsl", "run", "--source-ad", "--pretrain-optimized", "m.nsl"]).is_ok());
    }

    /// The same rules must hold for `nsl build`, which declares its own copy of
    /// every flag (the historical drift failure mode these structs have).
    #[test]
    fn build_declares_the_same_group() {
        for flag in ["--fuse-wgrad-accum", "--fuse-rmsnorm-backward"] {
            assert!(
                parses(&["nsl", "build", "--pretrain-optimized", flag, "m.nsl"]).is_ok(),
                "build: bundle should satisfy source-AD for {flag}"
            );
            assert!(
                parses(&["nsl", "build", flag, "m.nsl"]).is_err(),
                "build: {flag} must still require source-AD from somewhere"
            );
        }
        assert!(
            parses(&["nsl", "build", "--source-ad", "--pretrain-optimized", "m.nsl"]).is_ok(),
            "build: multiple(true) must keep both group members combinable"
        );
    }

    /// The group must not become a back door around the bundle's own conflict:
    /// `--pretrain-optimized` conflicts with `--tape-ad`, and tape-AD cannot
    /// satisfy a fusion's source-AD requirement.
    #[test]
    fn tape_ad_still_cannot_reach_the_fusions() {
        assert!(
            parses(&["nsl", "run", "--tape-ad", "--fuse-wgrad-accum", "m.nsl"]).is_err(),
            "--tape-ad must not satisfy the source-AD requirement"
        );
        assert!(
            parses(&["nsl", "run", "--tape-ad", "--pretrain-optimized", "m.nsl"]).is_err(),
            "--pretrain-optimized still conflicts with --tape-ad"
        );
    }
}

#[cfg(test)]
mod target_flag_tests {
    use super::Cli;
    use clap::Parser as _;

    fn parse(args: &[&str]) -> Result<(), String> {
        Cli::try_parse_from(args).map(|_| ()).map_err(|e| e.to_string())
    }

    /// Before the scope freeze, an unknown `--target` compiled CUDA kernels
    /// without any error (`GpuTarget::from_target_string` falls back to CUDA).
    /// After the ROCm/Metal/WebGPU and FPGA removals, `--target rocm` or
    /// `--target fpga` would have done the same. Both subcommands must refuse
    /// it at parse time and name the tag that preserves the removed code.
    #[test]
    fn a_removed_backend_is_refused_on_build_and_run() {
        for sub in ["build", "run"] {
            for removed in ["rocm", "metal", "webgpu", "hip", "wgsl", "fpga"] {
                let err = parse(&["nsl", sub, "--target", removed, "m.nsl"])
                    .expect_err("a removed backend must not parse");
                assert!(err.contains("removed"), "{sub} --target {removed}: {err}");
                assert!(
                    err.contains("attic/scope-freeze-2026-10"),
                    "{sub} --target {removed}: {err}"
                );
            }
        }
    }

    #[test]
    fn an_unknown_target_is_refused_on_build_and_run() {
        for sub in ["build", "run"] {
            for bad in ["vulkan", "h100", "sm_90a", "CUDA"] {
                assert!(
                    parse(&["nsl", sub, "--target", bad, "m.nsl"]).is_err(),
                    "{sub} --target {bad} must be refused"
                );
            }
        }
    }

    /// The spellings the tree already passes: the default, the SM forms the
    /// GPU gates use (`sm_89`, `cuda_sm80`, `cuda_sm70`), and `cpu` (the CSLA
    /// packed-GQA CPU parity gate).
    #[test]
    fn the_accepted_targets_parse_on_build_and_run() {
        for sub in ["build", "run"] {
            assert!(parse(&["nsl", sub, "m.nsl"]).is_ok(), "{sub} default target");
            for ok in ["cuda", "sm_120", "sm_89", "sm80", "cuda_sm80", "cuda_sm70", "cpu"] {
                assert!(
                    parse(&["nsl", sub, "--target", ok, "m.nsl"]).is_ok(),
                    "{sub} --target {ok}: {:?}",
                    parse(&["nsl", sub, "--target", ok, "m.nsl"]).unwrap_err()
                );
            }
        }
    }
}
