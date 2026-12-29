//! Tokenizer compression benchmark for NSL.
//!
//! Measures the metric that actually matters for pretraining cost: how many
//! bytes of raw corpus each token carries. Fewer tokens for the same corpus
//! means fewer sequence positions to train on, which is a direct multiplier on
//! both wall-clock and the effective context a model sees.
//!
//! `train` builds a tokenizer under a named configuration, `eval` scores one
//! against a held-out corpus, and `roundtrip` checks that decode(encode(x)) == x
//! — a property the current NSL tokenizer does not have.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use tokenizers::models::bpe::{BpeTrainer, BPE};
use tokenizers::models::TrainerWrapper;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::pre_tokenizers::sequence::Sequence as PreSequence;
use tokenizers::{
    DecoderWrapper, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer,
    PreTokenizerWrapper, SplitDelimiterBehavior, Tokenizer, Trainer,
};

// ---------------------------------------------------------------------------
// Pre-tokenizer regexes
// ---------------------------------------------------------------------------

/// The GPT-2 split pattern, which is what `ByteLevel::default()` applies.
/// Note `\s+(?!\S)`: a run of whitespace is split so that all but the final
/// character joins the *preceding* chunk, and digits are unbounded.
const RE_GPT2: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// The cl100k_base pattern (GPT-3.5/4). Caps number runs at 3 digits, allows a
/// leading non-space before a letter run, and handles trailing newlines better.
const RE_CL100K: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The o200k_base pattern (GPT-4o). Splits number runs at 3 digits and gives
/// contractions and punctuation runs more room than cl100k.
const RE_O200K: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"\p{N}{1,3}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*|",
    r"\s*[\r\n]+|",
    r"\s+(?!\S)|",
    r"\s+"
);

/// Code-oriented pattern (v3), matching `nsl_runtime::tokenizer_bpe::PreTokenizerKind::Code`:
///
/// 1. Single-digit splitting (`\p{N}`) eliminates multi-digit tokens by construction.
/// 2. Indentation runs (` +` and `\t+`) stay whole so BPE learns common indent
///    widths (4/8/12/16 spaces, tabs) without severing the final space onto the
///    next word or swallowing tabs into identifiers.
/// 3. Contractions, cl100k letter runs, and code punctuation with optional
///    trailing newlines keep identifier and punctuation merges clean.
const RE_CODE: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|",
    r"[^\r\n\t\p{L}\p{N}]?\p{L}+|",
    r"\p{N}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|",
    r"\s*[\r\n]+|",
    r" +|",
    r"\t+|",
    r"\s+"
);

/// As `code`, but a newline carries the indentation of the line it opens
/// (`[\r\n]+ *`). Under every GPT-style pattern a line break and the following
/// indent are forced into separate chunks, so each line of an indented file
/// costs at least two tokens before any content. This is only learnable when
/// the trainer sees whole documents rather than single lines.
const RE_CODE_NL: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|",
    r" ?[\p{L}_][\p{L}\p{N}_]*|",
    r"\p{N}{1,3}|",
    r" ?[^\s\p{L}\p{N}]+|",
    r"[\r\n]+ *|",
    r" +|",
    r"\s+"
);

/// As `code_nl`, but a run of punctuation also absorbs the line break and
/// indent that follow it, so a statement terminator plus the next line's
/// indentation (`);\n        `) can become a single token.
const RE_CODE_NL2: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|",
    r" ?[\p{L}_][\p{L}\p{N}_]*|",
    r"\p{N}{1,3}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n]* *|",
    r"[\r\n]+ *|",
    r" +|",
    r"\s+"
);

/// Whole physical lines. The loosest regex-expressible chunking that still
/// bounds encode cost; every merge within a line is permitted.
const RE_LINE: &str = r"[^\r\n]*[\r\n]*";

fn regex_for(name: &str) -> Option<&'static str> {
    match name {
        "gpt2" => Some(RE_GPT2),
        "cl100k" => Some(RE_CL100K),
        "o200k" => Some(RE_O200K),
        "code" => Some(RE_CODE),
        "code_nl" => Some(RE_CODE_NL),
        "code_nl2" => Some(RE_CODE_NL2),
        "line" => Some(RE_LINE),
        "none" => None,
        other => panic!("unknown pretokenizer regex '{other}'"),
    }
}

// ---------------------------------------------------------------------------
// Tokenizer construction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BuildConfig {
    /// One of: gpt2, cl100k, o200k, code, none.
    pretokenizer: String,
    vocab_size: usize,
    min_freq: u64,
    /// Whether to seed the alphabet with all 256 byte-level characters.
    /// Without this, any byte absent from the training corpus is unencodable.
    full_byte_alphabet: bool,
    /// Whether to attach a ByteLevel decoder. Without it, decode() returns the
    /// byte-level surrogate characters instead of the original text.
    with_decoder: bool,
    add_prefix_space: bool,
}

/// Assemble the pre-tokenizer. When a custom regex is used we split on it
/// first, then apply ByteLevel with its own regex disabled so it only performs
/// the bytes-to-visible-chars mapping.
fn build_pretokenizer(cfg: &BuildConfig) -> PreTokenizerWrapper {
    let byte_level = ByteLevel::new(cfg.add_prefix_space, /* trim_offsets */ true, /* use_regex */ false);

    match cfg.pretokenizer.as_str() {
        "gpt2" => PreTokenizerWrapper::ByteLevel(ByteLevel::new(cfg.add_prefix_space, true, true)),
        "none" => PreTokenizerWrapper::ByteLevel(byte_level),
        name => {
            let pattern = regex_for(name).expect("named regex");
            let split = Split::new(
                SplitPattern::Regex(pattern.to_string()),
                SplitDelimiterBehavior::Isolated,
                /* invert */ false,
            )
            .expect("valid split regex");
            PreTokenizerWrapper::Sequence(PreSequence::new(vec![
                PreTokenizerWrapper::Split(split),
                PreTokenizerWrapper::ByteLevel(byte_level),
            ]))
        }
    }
}

fn build_tokenizer(cfg: &BuildConfig) -> Tokenizer {
    let mut tokenizer = Tokenizer::new(tokenizers::ModelWrapper::BPE(BPE::default()));
    tokenizer.with_pre_tokenizer(Some(build_pretokenizer(cfg)));
    if cfg.with_decoder {
        tokenizer.with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevel::default())));
    }
    tokenizer
}

fn build_trainer(cfg: &BuildConfig) -> TrainerWrapper {
    let mut builder = BpeTrainer::builder()
        .vocab_size(cfg.vocab_size)
        .min_frequency(cfg.min_freq)
        .show_progress(false);
    if cfg.full_byte_alphabet {
        builder = builder.initial_alphabet(ByteLevel::alphabet().into_iter().collect());
    }
    TrainerWrapper::BpeTrainer(builder.build())
}

// ---------------------------------------------------------------------------
// Corpus
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct HeldoutDoc {
    path: String,
    bytes: usize,
    text: String,
}

fn load_heldout(path: &Path) -> Vec<HeldoutDoc> {
    let file = File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    BufReader::new(file)
        .lines()
        .map(|line| serde_json::from_str(&line.expect("read line")).expect("parse jsonl"))
        .collect()
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
struct EvalReport {
    name: String,
    vocab_size: usize,
    total_bytes: usize,
    total_tokens: usize,
    bytes_per_token: f64,
    /// Sequence positions needed per megabyte of corpus — the number that
    /// directly scales pretraining cost.
    tokens_per_mib: f64,
    by_ext: HashMap<String, ExtStat>,
    roundtrip_exact: usize,
    roundtrip_total: usize,
    /// Encode throughput. Tokenizing a pretraining corpus is a real cost, so a
    /// design that compresses better but encodes far slower is a tradeoff, not
    /// a free win.
    encode_mib_per_s: f64,
}

#[derive(Debug, Serialize, Default, Clone)]
struct ExtStat {
    docs: usize,
    bytes: usize,
    tokens: usize,
    bytes_per_token: f64,
}

fn evaluate(name: &str, tokenizer: &Tokenizer, docs: &[HeldoutDoc], check_roundtrip: bool) -> EvalReport {
    let texts: Vec<&str> = docs.iter().map(|d| d.text.as_str()).collect();
    let started = std::time::Instant::now();
    let encodings = tokenizer
        .encode_batch_fast(texts, false)
        .expect("encode batch");
    let encode_secs = started.elapsed().as_secs_f64();

    let mut by_ext: HashMap<String, ExtStat> = HashMap::new();
    let mut total_bytes = 0usize;
    let mut total_tokens = 0usize;
    let mut roundtrip_exact = 0usize;
    let mut roundtrip_total = 0usize;

    for (doc, enc) in docs.iter().zip(encodings.iter()) {
        let n_tokens = enc.get_ids().len();
        total_bytes += doc.bytes;
        total_tokens += n_tokens;

        let ext = Path::new(&doc.path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("none")
            .to_string();
        let slot = by_ext.entry(ext).or_default();
        slot.docs += 1;
        slot.bytes += doc.bytes;
        slot.tokens += n_tokens;

        if check_roundtrip {
            roundtrip_total += 1;
            if let Ok(decoded) = tokenizer.decode(enc.get_ids(), false) {
                if decoded == doc.text {
                    roundtrip_exact += 1;
                }
            }
        }
    }

    for slot in by_ext.values_mut() {
        slot.bytes_per_token = slot.bytes as f64 / slot.tokens.max(1) as f64;
    }

    let bytes_per_token = total_bytes as f64 / total_tokens.max(1) as f64;
    EvalReport {
        name: name.to_string(),
        vocab_size: tokenizer.get_vocab_size(true),
        total_bytes,
        total_tokens,
        bytes_per_token,
        tokens_per_mib: total_tokens as f64 / (total_bytes as f64 / (1024.0 * 1024.0)),
        by_ext,
        roundtrip_exact,
        roundtrip_total,
        encode_mib_per_s: (total_bytes as f64 / (1024.0 * 1024.0)) / encode_secs.max(1e-9),
    }
}

fn print_report(report: &EvalReport, baseline: Option<f64>) {
    println!("\n=== {} ===", report.name);
    println!("  vocab            {}", report.vocab_size);
    println!("  held-out bytes   {}", report.total_bytes);
    println!("  tokens           {}", report.total_tokens);
    println!("  BYTES/TOKEN      {:.4}", report.bytes_per_token);
    println!("  tokens per MiB   {:.0}", report.tokens_per_mib);
    println!("  encode           {:.1} MiB/s", report.encode_mib_per_s);
    if let Some(base) = baseline {
        let reduction = 100.0 * (1.0 - base / report.bytes_per_token);
        println!("  vs baseline      {:+.2}% tokens", -reduction);
    }
    if report.roundtrip_total > 0 {
        println!(
            "  roundtrip exact  {}/{}",
            report.roundtrip_exact, report.roundtrip_total
        );
    }
    let mut exts: Vec<_> = report.by_ext.iter().collect();
    exts.sort_by_key(|(_, stat)| std::cmp::Reverse(stat.bytes));
    for (ext, stat) in exts {
        println!(
            "    .{:<5} {:>4} docs  {:>9} B  {:>8} tok  {:.3} B/tok",
            ext, stat.docs, stat.bytes, stat.tokens, stat.bytes_per_token
        );
    }
}


// ---------------------------------------------------------------------------
// Two-stage training
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser)]
#[command(about = "Tokenizer compression benchmark for NSL")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Train one tokenizer configuration and save it.
    Train {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "gpt2")]
        pretokenizer: String,
        #[arg(long, default_value_t = 32768)]
        vocab_size: usize,
        #[arg(long, default_value_t = 2)]
        min_freq: u64,
        /// Longest token surface allowed, in original bytes. 0 disables the cap.
        #[arg(long, default_value_t = 0)]
        max_token_bytes: usize,
        /// Reserve a special token, repeatable. Pre-split before BPE and
        /// appended contiguously at tail IDs `[vocab_size - K .. vocab_size)`.
        #[arg(long = "special-token")]
        special_tokens: Vec<String>,
        #[arg(long, default_value_t = false)]
        no_byte_alphabet: bool,
        #[arg(long, default_value_t = false)]
        no_decoder: bool,
        #[arg(long, default_value_t = false)]
        add_prefix_space: bool,
        /// Feed whole documents to the trainer instead of single lines.
        #[arg(long, default_value_t = false)]
        whole_docs: bool,
    },
    /// Score a saved tokenizer against the held-out corpus.
    Eval {
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        heldout: PathBuf,
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value_t = false)]
        roundtrip: bool,
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
    /// Two-stage (word boundary, then relaxed) BPE training.
    Train2 {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Pre-tokenizer used for stage one (gpt2, cl100k, code, line).
        #[arg(long, alias = "pretokenizer", default_value = "cl100k")]
        stage1: String,
        /// Pre-tokenizer used for stage two and shipped with the tokenizer.
        #[arg(long, default_value = "line")]
        relaxed: String,
        #[arg(long, default_value_t = 49152)]
        vocab_size: usize,
        /// Vocabulary size at which the boundary is relaxed. At or above
        /// `vocab_size`, stage two never runs (single-stage BPE).
        #[arg(long, default_value_t = 24576)]
        transition: usize,
        #[arg(long, default_value_t = 2)]
        min_freq: u64,
        /// Longest token surface allowed, in bytes. 0 disables the cap.
        #[arg(long, default_value_t = 0)]
        max_token_bytes: usize,
        /// Reserve a special token, repeatable. Each one costs a slot out of
        /// `vocab_size` (the trainer learns `vocab_size - specials` merges),
        /// so the id space still fits the u16 token stream.
        #[arg(long = "special-token")]
        special_tokens: Vec<String>,
    },
    /// Encode a corpus into a flat u16 token stream for pretraining.
    Pretokenize {
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Emit this token's id after every document. Looked up in the
        /// vocabulary by surface and injected structurally, NOT spliced into
        /// the text as a literal: web corpora contain the surface itself, and
        /// a text splice would let a document forge its own boundary.
        #[arg(long)]
        doc_sep_token: Option<String>,
        /// Encoding backend. `auto` uses `fast` for line-split tokenizers and
        /// falls back to `hf` for word-bounded pre-tokenizers (such as v3
        /// `code`). `fast` = nsl-runtime's byte-domain encoder (strict).
        /// `hf` = the `tokenizers` crate reference encoder.
        #[arg(long, default_value = "auto")]
        backend: String,
    },
    /// Report the token-length profile of a trained vocabulary.
    VocabStats {
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        heldout: Option<PathBuf>,
    },
    /// Reproduce exactly what NSL's runtime builds today, and score it.
    NslBaseline {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long)]
        heldout: PathBuf,
        #[arg(long, default_value_t = 32768)]
        vocab_size: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

/// Split the packed corpus back into documents.
fn read_documents(corpus: &Path) -> Vec<String> {
    let raw = std::fs::read_to_string(corpus).unwrap_or_else(|e| panic!("read corpus: {e}"));
    raw.split(DOC_SEP_CHAR).map(|s| s.to_string()).collect()
}

/// `pretokenize --backend hf` — the `tokenizers`-crate path, kept verbatim as
/// the historical reference the fast backend is differentially gated against.
fn pretokenize_hf(tokenizer: &Path, corpus: &Path, out: &Path, doc_sep_token: Option<&str>) {
    let tok = Tokenizer::from_file(tokenizer).expect("load tokenizer");
    // Guard the largest ID, not the number of entries. The ids below are
    // written with `as u16`, which TRUNCATES silently, and a vocabulary
    // can be sparse -- fewer than 65536 entries while still holding an
    // id above 65535. Counting entries would let exactly that case
    // through and corrupt every token that wrapped.
    let max_id = tok
        .get_vocab(true)
        .values()
        .copied()
        .max()
        .expect("tokenizer has an empty vocabulary");
    assert!(
        max_id <= u16::MAX as u32,
        "token id {max_id} does not fit the u16 token stream format"
    );
    // Resolve the separator BEFORE encoding: a missing surface must
    // fail here, not silently produce a stream with no boundaries.
    let sep_id: Option<u16> = doc_sep_token.map(|t| {
        let id = tok.token_to_id(t).unwrap_or_else(|| {
            panic!(
                "document separator '{t}' is not in this tokenizer's vocabulary; \
                 train it with --special-token '{t}'"
            )
        });
        u16::try_from(id).unwrap_or_else(|_| panic!("separator id {id} exceeds u16"))
    });
    let docs = read_documents(corpus);
    let refs: Vec<&str> = docs.iter().map(|d| d.as_str()).collect();
    let started = std::time::Instant::now();
    let encs = tok.encode_batch_fast(refs, false).expect("encode");
    let mut bytes: Vec<u8> = Vec::new();
    let mut n_tokens = 0usize;
    for enc in &encs {
        for id in enc.get_ids() {
            bytes.extend_from_slice(&(*id as u16).to_le_bytes());
            n_tokens += 1;
        }
        if let Some(sep) = sep_id {
            bytes.extend_from_slice(&sep.to_le_bytes());
            n_tokens += 1;
        }
    }
    std::fs::write(out, &bytes).expect("write token stream");
    let corpus_bytes: usize = docs.iter().map(|d| d.len()).sum();
    println!(
        "{} tokens from {:.2} MB ({:.3} B/tok) in {:.1}s -> {} [hf]",
        n_tokens,
        corpus_bytes as f64 / 1e6,
        corpus_bytes as f64 / n_tokens as f64,
        started.elapsed().as_secs_f64(),
        out.display()
    );
}

/// `pretokenize --backend fast` — nsl-runtime's byte-domain encoder (item 16),
/// rayon-parallel over document chunks with one line-memo cache per worker
/// thread. Same-token parity with the hf path is pinned by
/// `crates/nsl-cli/tests/fast_encoder_parity_gate.rs` (edge cases + generated
/// corpus, every CI build) and by the full-corpus sha256 re-encode recorded
/// in models/benchmarks/.
///
/// Memory: the shard text once (borrowed doc slices, not owned copies), the
/// encoded u16 parts, and the per-thread caches — roughly a quarter of the
/// hf path's peak, which additionally holds every `Encoding` (ids + offsets
/// + words) for the whole shard at once. The extractor's 1 GB shard bound
/// still applies; this path just stops being the reason for it.
fn pretokenize_fast(tokenizer: &Path, corpus: &Path, out: &Path, doc_sep_token: Option<&str>) {
    use rayon::prelude::*;
    use nsl_runtime::tokenizer_fast::{EncodeCache, FastBpeEncoder};

    // The fast loader refuses any tokenizer it cannot reproduce
    // token-for-token, and any id space that does not fit u16.
    let enc = FastBpeEncoder::from_tokenizer_file(tokenizer).unwrap_or_else(|e| panic!("{e}"));
    // Resolve the separator BEFORE encoding. Restricted to added tokens by
    // design (see FastBpeEncoder::special_id): a separator reachable by
    // ordinary merges would make forged boundaries indistinguishable.
    let sep_id: Option<u16> = doc_sep_token.map(|t| {
        enc.special_id(t).unwrap_or_else(|| {
            panic!(
                "document separator '{t}' is not an added token of this tokenizer; \
                 train it with --special-token '{t}'"
            )
        })
    });

    let raw = std::fs::read_to_string(corpus).unwrap_or_else(|e| panic!("read corpus: {e}"));
    let docs: Vec<&str> = raw.split(DOC_SEP_CHAR).collect();
    let corpus_bytes: usize = raw.len() - (docs.len() - 1);
    let started = std::time::Instant::now();

    thread_local! {
        static CACHE: std::cell::RefCell<Option<EncodeCache>> =
            const { std::cell::RefCell::new(None) };
    }
    // Chunks keep rayon's scheduling overhead off individual small documents;
    // parts come back in order, so concatenation preserves the sequential
    // stream exactly (no encoder state crosses documents).
    const DOCS_PER_CHUNK: usize = 64;
    let parts: Vec<Vec<u8>> = docs
        .par_chunks(DOCS_PER_CHUNK)
        .map(|chunk| {
            CACHE.with(|slot| {
                let mut slot = slot.borrow_mut();
                let cache = slot.get_or_insert_with(|| EncodeCache::with_budget(256 << 20));
                let mut ids: Vec<u16> = Vec::new();
                for doc in chunk {
                    enc.encode_doc_into(doc, cache, &mut ids);
                    if let Some(sep) = sep_id {
                        ids.push(sep);
                    }
                }
                let mut bytes = Vec::with_capacity(ids.len() * 2);
                for &id in &ids {
                    bytes.extend_from_slice(&id.to_le_bytes());
                }
                bytes
            })
        })
        .collect();

    let total_bytes: usize = parts.iter().map(|p| p.len()).sum();
    let n_tokens = total_bytes / 2;
    let mut w = std::io::BufWriter::new(File::create(out).expect("create output"));
    for part in &parts {
        w.write_all(part).expect("write token stream");
    }
    use std::io::Write as _;
    w.flush().expect("flush token stream");

    println!(
        "{} tokens from {:.2} MB ({:.3} B/tok) in {:.1}s -> {} [fast]",
        n_tokens,
        corpus_bytes as f64 / 1e6,
        corpus_bytes as f64 / n_tokens as f64,
        started.elapsed().as_secs_f64(),
        out.display()
    );
}

/// `pretokenize --backend auto`: use the fast byte-domain encoder whenever
/// the tokenizer uses the shipped line-split pre-tokenizer, and fall back to
/// the `tokenizers` crate reference path for word-bounded pre-tokenizers
/// (such as v3 `code`). Structural errors (e.g., u16 id overflow) are NEVER
/// swallowed by the fallback.
fn pretokenize_auto(tokenizer: &Path, corpus: &Path, out: &Path, doc_sep_token: Option<&str>) {
    use nsl_runtime::tokenizer_fast::FastBpeEncoder;
    match FastBpeEncoder::from_tokenizer_file(tokenizer) {
        Ok(_) => pretokenize_fast(tokenizer, corpus, out, doc_sep_token),
        Err(msg) if msg.contains("refusing pre_tokenizer") => {
            pretokenize_hf(tokenizer, corpus, out, doc_sep_token)
        }
        Err(msg) => panic!("{msg}"),
    }
}

fn train_nsl_bpe(
    corpus: &Path,
    out: &Path,
    stage1_kind: nsl_runtime::tokenizer_bpe::PreTokenizerKind,
    vocab_size: usize,
    transition: usize,
    min_freq: u64,
    max_token_bytes: usize,
    special_tokens: &[String],
) {
    use nsl_runtime::tokenizer_bpe as bpe;

    let spec = bpe::TrainSpec {
        vocab_size,
        min_frequency: min_freq,
        transition,
        max_token_bytes,
        stage1: stage1_kind,
        special_tokens: special_tokens.to_vec(),
    };

    let started = std::time::Instant::now();
    let docs = read_documents(corpus);
    let trained = bpe::train_two_stage(docs, &spec);
    eprintln!(
        "trained: vocab {}, {} merges ({} before relaxation) in {:.1}s",
        trained.vocab.len(),
        trained.merges.len(),
        trained.stage1_merges,
        started.elapsed().as_secs_f64()
    );
    let tokenizer = bpe::assemble(&trained, &spec).expect("assemble");
    for t in special_tokens {
        let id = tokenizer.token_to_id(t).unwrap_or_else(|| {
            panic!("special token '{t}' is absent from the assembled vocabulary")
        });
        println!("special {t} = {id}");
    }
    let total = tokenizer.get_vocab_size(true);
    assert!(
        total <= u16::MAX as usize + 1,
        "vocab {total} (including {} specials) does not fit the u16 token stream",
        special_tokens.len()
    );
    tokenizer.save(out, false).expect("save tokenizer");
    println!("saved {}", out.display());
}

const DOC_SEP_CHAR: char = '\u{0}';

/// Apply a pre-tokenizer to a string, yielding the chunk strings the BPE
/// trainer will count. This mirrors what `Tokenizer::train_from_files` does
/// internally, but lets us choose the unit we feed.
fn pre_tokenize_to_words(pre: &PreTokenizerWrapper, text: &str) -> tokenizers::Result<Vec<String>> {
    let mut pts = PreTokenizedString::from(text);
    pre.pre_tokenize(&mut pts)?;
    Ok(pts
        .get_splits(OffsetReferential::Original, OffsetType::Byte)
        .into_iter()
        .map(|(s, _, _)| s.to_owned())
        .collect())
}

fn train_and_save(corpus: &Path, out: &Path, cfg: &BuildConfig, whole_docs: bool) -> Tokenizer {
    let mut tokenizer = build_tokenizer(cfg);
    let mut trainer = build_trainer(cfg);

    if whole_docs {
        // Feed entire documents so that merges may span line boundaries.
        // `train_from_files` reads one line at a time, which makes a newline
        // plus the following indentation structurally unlearnable.
        let docs = read_documents(corpus);
        let pre = build_pretokenizer(cfg);
        trainer
            .feed(docs.iter(), |text| pre_tokenize_to_words(&pre, text))
            .unwrap_or_else(|e| panic!("feed: {e}"));
        let mut model = tokenizers::ModelWrapper::BPE(BPE::default());
        let special = trainer
            .train(&mut model)
            .unwrap_or_else(|e| panic!("train: {e}"));
        tokenizer.with_model(model);
        tokenizer.add_special_tokens(&special);
    } else {
        tokenizer
            .train_from_files(&mut trainer, vec![corpus.display().to_string()])
            .unwrap_or_else(|e| panic!("train: {e}"));
    }

    tokenizer.save(out, false).unwrap_or_else(|e| panic!("save: {e}"));
    tokenizer
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Command::Train {
            corpus,
            out,
            pretokenizer,
            vocab_size,
            min_freq,
            max_token_bytes,
            special_tokens,
            no_byte_alphabet,
            no_decoder,
            add_prefix_space,
            whole_docs,
        } => {
            use nsl_runtime::tokenizer_bpe::PreTokenizerKind;
            let use_shipped = (max_token_bytes > 0 || !special_tokens.is_empty() || pretokenizer == "code")
                && !no_byte_alphabet
                && !no_decoder
                && !add_prefix_space;
            if use_shipped {
                let kind = PreTokenizerKind::parse(&pretokenizer).unwrap_or_else(|| {
                    panic!(
                        "unsupported pre-tokenizer '{pretokenizer}' for shipped BPE trainer; \
                         expected gpt2, cl100k, code, or line"
                    )
                });
                // Single-stage training: transition == vocab_size prevents stage-2 relaxation.
                train_nsl_bpe(
                    &corpus,
                    &out,
                    kind,
                    vocab_size,
                    vocab_size,
                    min_freq,
                    max_token_bytes,
                    &special_tokens,
                );
            } else {
                let cfg = BuildConfig {
                    pretokenizer,
                    vocab_size,
                    min_freq,
                    full_byte_alphabet: !no_byte_alphabet,
                    with_decoder: !no_decoder,
                    add_prefix_space,
                };
                let started = std::time::Instant::now();
                let tok = train_and_save(&corpus, &out, &cfg, whole_docs);
                println!(
                    "trained {} ({} merges reachable, vocab {}) in {:.1}s -> {}",
                    cfg.pretokenizer,
                    cfg.vocab_size,
                    tok.get_vocab_size(true),
                    started.elapsed().as_secs_f64(),
                    out.display()
                );
            }
        }
        Command::Eval {
            tokenizer,
            heldout,
            name,
            roundtrip,
            json_out,
        } => {
            let tok = Tokenizer::from_file(&tokenizer).expect("load tokenizer");
            let docs = load_heldout(&heldout);
            let label = name.unwrap_or_else(|| tokenizer.display().to_string());
            let report = evaluate(&label, &tok, &docs, roundtrip);
            print_report(&report, None);
            if let Some(path) = json_out {
                let mut f = File::create(&path).expect("create json out");
                f.write_all(serde_json::to_string_pretty(&report).unwrap().as_bytes())
                    .expect("write json");
            }
        }
        Command::Train2 {
            corpus,
            out,
            stage1,
            relaxed,
            vocab_size,
            transition,
            min_freq,
            max_token_bytes,
            special_tokens,
        } => {
            // Delegates to nsl-runtime's trainer so this benchmark measures the
            // shipped code path. The runtime relaxes to whole lines, so the
            // `relaxed` flag only selects between that and no relaxation.
            use nsl_runtime::tokenizer_bpe as bpe;

            let stage1_kind = bpe::PreTokenizerKind::parse(&stage1).unwrap_or_else(|| {
                panic!(
                    "unsupported stage-1 pre-tokenizer '{stage1}'; \
                     the shipped trainer offers gpt2, cl100k, code, line"
                )
            });
            assert_eq!(
                relaxed, "line",
                "the shipped trainer always relaxes to whole lines; pass --relaxed line"
            );

            train_nsl_bpe(
                &corpus,
                &out,
                stage1_kind,
                vocab_size,
                transition,
                min_freq,
                max_token_bytes,
                &special_tokens,
            );
        }
        Command::Pretokenize { tokenizer, corpus, out, doc_sep_token, backend } => {
            match backend.as_str() {
                "auto" => pretokenize_auto(&tokenizer, &corpus, &out, doc_sep_token.as_deref()),
                "fast" => pretokenize_fast(&tokenizer, &corpus, &out, doc_sep_token.as_deref()),
                "hf" => pretokenize_hf(&tokenizer, &corpus, &out, doc_sep_token.as_deref()),
                other => panic!("unknown --backend '{other}' (expected 'auto', 'fast', or 'hf')"),
            }
        }
        Command::VocabStats { tokenizer, heldout } => {
            let tok = Tokenizer::from_file(&tokenizer).expect("load tokenizer");
            let vocab = tok.get_vocab(true);
            let mut by_len: HashMap<usize, usize> = HashMap::new();
            let mut with_newline = 0usize;
            let mut longest: Vec<(usize, String)> = Vec::new();
            for surface in vocab.keys() {
                // Byte-level surfaces spell a newline as a visible surrogate.
                let n = surface.chars().count();
                *by_len.entry(n).or_default() += 1;
                if surface.contains('\u{010A}') || surface.contains('\n') {
                    with_newline += 1;
                }
                longest.push((n, surface.clone()));
            }
            longest.sort_by_key(|(n, _)| std::cmp::Reverse(*n));

            let total = vocab.len();
            println!("vocab {total}, tokens containing a newline: {with_newline} ({:.1}%)",
                     100.0 * with_newline as f64 / total as f64);
            let mut lens: Vec<_> = by_len.into_iter().collect();
            lens.sort();
            println!("  length histogram (chars -> count):");
            for (len, count) in &lens {
                if *count > 0 {
                    println!("    {len:>3}  {count:>6}  {:>5.1}%", 100.0 * *count as f64 / total as f64);
                }
            }
            println!("  10 longest tokens:");
            for (len, surface) in longest.iter().take(10) {
                println!("    {len:>3}  {:?}", surface);
            }

            if let Some(path) = heldout {
                // What share of held-out *text* is carried by long tokens?
                let docs = load_heldout(&path);
                let texts: Vec<&str> = docs.iter().map(|d| d.text.as_str()).collect();
                let encs = tok.encode_batch_fast(texts, false).expect("encode");
                let id_to_len: HashMap<u32, usize> =
                    vocab.iter().map(|(s, id)| (*id, s.chars().count())).collect();
                let mut used: HashMap<usize, usize> = HashMap::new();
                let mut n_tokens = 0usize;
                for enc in &encs {
                    for id in enc.get_ids() {
                        let len = id_to_len.get(id).copied().unwrap_or(0);
                        *used.entry(len.min(32)).or_default() += 1;
                        n_tokens += 1;
                    }
                }
                let mut rows: Vec<_> = used.into_iter().collect();
                rows.sort();
                println!("  held-out token usage by length (capped at 32):");
                let mut cum = 0usize;
                for (len, count) in rows {
                    cum += count;
                    println!("    {len:>3}  {count:>8}  {:>5.1}%  cum {:>5.1}%",
                             100.0 * count as f64 / n_tokens as f64,
                             100.0 * cum as f64 / n_tokens as f64);
                }
            }
        }
        Command::NslBaseline {
            corpus,
            heldout,
            vocab_size,
            out,
        } => {
            // Exactly what crates/nsl-runtime/src/tokenizer.rs nsl_bpe_train does:
            // BPE::default() + ByteLevel::default() pre-tokenizer, no decoder,
            // no post-processor, no initial alphabet.
            let cfg = BuildConfig {
                pretokenizer: "gpt2".into(),
                vocab_size,
                min_freq: 2,
                full_byte_alphabet: false,
                with_decoder: false,
                add_prefix_space: true,
            };
            let path = out.unwrap_or_else(|| PathBuf::from("nsl_baseline.json"));
            let tok = train_and_save(&corpus, &path, &cfg, false);
            let docs = load_heldout(&heldout);
            let report = evaluate("NSL baseline (as shipped)", &tok, &docs, true);
            print_report(&report, None);
        }
    }
}
