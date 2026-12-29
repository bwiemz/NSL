//! Tokenizer construction and two-stage BPE training.
//!
//! # Why this exists
//!
//! Standard BPE never learns a token that spans a pre-tokenizer boundary. In
//! source code that means a line break and the indentation opening the next
//! line are always at least two tokens, however often they co-occur — and
//! indentation is both a large fraction of a code corpus and almost perfectly
//! predictable. Under the GPT-2 split pattern the compiler's own sources cost
//! about 3.6 bytes per token; simply allowing merges to cross that boundary
//! raises it to about 4.4 on unseen projects and about 6.4 in domain.
//!
//! Relaxing the boundary all the way is not free: merges become able to
//! swallow whole idiomatic lines, which compresses the training distribution
//! far better than anything else and transfers markedly worse. So training
//! runs in two stages. Stage one uses a word-level pattern and learns ordinary
//! subword units; at [`TrainSpec::transition`] the boundary widens to whole
//! lines and the rest of the vocabulary is spent on cross-boundary units built
//! on top of a compositional inventory rather than instead of one.
//!
//! # A known approximation in stage two
//!
//! Stage two seeds each relaxed chunk by concatenating the stage-one encodings
//! of its words. That is cheap — it reuses work stage one already did instead of
//! re-merging from bytes — but it is not exactly the state the encoder reaches,
//! because BPE is not compositional across a boundary once merges may cross it.
//!
//! Concretely, the line `"    let"` splits into cl100k words `"ĠĠĠ"` and
//! `"Ġlet"`. Stage one may have learned `("ĠĠ", "Ġ") -> "ĠĠĠ"`, so the seed is
//! `["ĠĠĠ", ...]`. At encode time the merge list runs over the whole line, where
//! the lower-ranked `("Ġ", "Ġ") -> "ĠĠ"` fires first and yields `ĠĠ ĠĠ ...`
//! instead. Stage two therefore collects its pair statistics over a segmentation
//! the encoder does not always occupy.
//!
//! This costs compression rather than correctness: encoding stays deterministic
//! and round-trips, and the measured figures above come from scoring the saved
//! tokenizer through the real encoder, so they hold as reported. But it means
//! stage two is somewhat mis-optimised, and re-encoding each relaxed chunk from
//! bytes at the transition is the most likely source of further gain.
//!
//! # Invariants this module is responsible for
//!
//! * A [`Decoder`] is always attached. Without one `Tokenizer::decode` joins
//!   the raw byte-level surfaces with spaces, so decode(encode(x)) never
//!   returns x for any text at all.
//! * The alphabet is always seeded with all 256 byte-level characters, so no
//!   byte is unrepresentable merely because the training corpus lacked it.
//!   Un-seeded, a byte absent from training is silently dropped at encode time.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rustc_hash::{FxHashMap, FxHashSet};
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence as PreSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{
    AddedToken, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer,
    PreTokenizerWrapper, SplitDelimiterBehavior, Tokenizer,
};

// ---------------------------------------------------------------------------
// Pre-tokenizer designs
// ---------------------------------------------------------------------------

/// The cl100k_base pattern. Caps digit runs at three and keeps punctuation
/// runs with any trailing newlines.
const RE_CL100K: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|",
    r"[^\r\n\p{L}\p{N}]?\p{L}+|",
    r"\p{N}{1,3}|",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|",
    r"\s*[\r\n]+|",
    r"\s+(?!\S)|",
    r"\s+"
);

/// Code-oriented pattern (v3).
///
/// * Single-digit splitting (`\p{N}`) eliminates multi-digit tokens by
///   construction so numbers, hex literals, and line offsets stay cleanly
///   compositional.
/// * Indentation runs (` +` and `\t+`) stay intact inside single chunks so
///   BPE learns common indent widths (4/8/12/16 spaces, tabs) up to
///   `max_token_bytes` without severing the last space onto the next word.
/// * Contractions, letter runs (without swallowing tabs), and code
///   punctuation with optional trailing line breaks follow cl100k rules.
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

/// Whole physical lines: the loosest chunking that still bounds encode cost,
/// since every merge stays within one line.
const RE_LINE: &str = r"[^\r\n]*[\r\n]*";

/// How the corpus is cut up before merges are considered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizerKind {
    /// The GPT-2 word pattern. It has no regex constant here because
    /// `ByteLevel` applies it internally and the two are not separable.
    Gpt2,
    /// cl100k_base word pattern.
    Cl100k,
    /// Code-oriented v3 word pattern: single-digit `\p{N}`, preserved ` +`/`\t+`
    /// indentation runs, and cl100k letter/contraction/punctuation rules.
    Code,
    /// One chunk per physical line.
    Line,
}

impl PreTokenizerKind {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "gpt2" => Some(Self::Gpt2),
            "cl100k" => Some(Self::Cl100k),
            "code" => Some(Self::Code),
            "line" => Some(Self::Line),
            _ => None,
        }
    }

    fn regex(self) -> Option<&'static str> {
        match self {
            Self::Gpt2 => None,
            Self::Cl100k => Some(RE_CL100K),
            Self::Code => Some(RE_CODE),
            Self::Line => Some(RE_LINE),
        }
    }

    /// The full pre-tokenizer, including the byte-level mapping.
    pub fn pre_tokenizer(self) -> PreTokenizerWrapper {
        match self.regex() {
            // ByteLevel's own regex is not separable from its mapping.
            None => PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, true, true)),
            Some(pattern) => {
                let split = Split::new(
                    SplitPattern::Regex(pattern.to_string()),
                    SplitDelimiterBehavior::Isolated,
                    false,
                )
                .expect("built-in split pattern is valid");
                PreTokenizerWrapper::Sequence(PreSequence::new(vec![
                    PreTokenizerWrapper::Split(split),
                    // use_regex=false: the split above already chose the chunks,
                    // so ByteLevel is only performing the bytes-to-surrogates
                    // mapping here.
                    PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, true, false)),
                ]))
            }
        }
    }
}

/// Split `text` into the chunks this design produces, with the byte-level
/// mapping applied — i.e. exactly the strings BPE will merge over.
fn chunk_to_surfaces(pre: &PreTokenizerWrapper, text: &str) -> Vec<String> {
    let mut pts = PreTokenizedString::from(text);
    if pre.pre_tokenize(&mut pts).is_err() {
        return Vec::new();
    }
    pts.get_splits(OffsetReferential::Original, OffsetType::Byte)
        .into_iter()
        .map(|(s, _, _)| s.to_owned())
        .filter(|s| !s.is_empty())
        .collect()
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

/// Everything that determines the shape of the learned vocabulary.
#[derive(Debug, Clone)]
pub struct TrainSpec {
    pub vocab_size: usize,
    pub min_frequency: u64,
    /// Vocabulary size at which the boundary widens from `stage1` to whole
    /// lines. At or above `vocab_size` the boundary never widens, which
    /// reproduces ordinary BPE.
    pub transition: usize,
    /// Longest token surface permitted, in bytes; 0 disables the cap. Bounding
    /// token length is what keeps cross-boundary units useful rather than
    /// letting them become whole-line lookups.
    pub max_token_bytes: usize,
    pub stage1: PreTokenizerKind,
    pub special_tokens: Vec<String>,
}

impl Default for TrainSpec {
    fn default() -> Self {
        Self {
            vocab_size: 49152,
            min_frequency: 2,
            // 5/6 of the vocabulary is spent on ordinary subwords, the last
            // sixth on cross-boundary units. Measured on the compiler sources
            // plus twenty unrelated local projects, this keeps essentially all
            // of the compression that full relaxation buys while cutting the
            // in-domain/out-of-domain gap from 1.44x to 1.24x.
            transition: 40960,
            max_token_bytes: 0,
            stage1: PreTokenizerKind::Cl100k,
            special_tokens: Vec::new(),
        }
    }
}

pub type Pair = (u32, u32);

/// Incremental pair statistics with a lazily-invalidated priority queue.
///
/// `counts` is exact. The heap may hold superseded entries, which are dropped
/// on pop by re-checking against `counts`; `words_with` may name words that no
/// longer contain a pair, which costs a wasted scan but never a wrong answer.
struct Stats {
    counts: FxHashMap<Pair, i64>,
    words_with: FxHashMap<Pair, FxHashSet<u32>>,
    heap: BinaryHeap<(i64, Reverse<Pair>)>,
}

impl Stats {
    fn new() -> Self {
        Self {
            counts: FxHashMap::default(),
            words_with: FxHashMap::default(),
            heap: BinaryHeap::new(),
        }
    }

    fn bump(&mut self, pair: Pair, delta: i64, word: u32) {
        let entry = self.counts.entry(pair).or_insert(0);
        *entry += delta;
        let now = *entry;
        if now <= 0 {
            self.counts.remove(&pair);
        } else {
            self.heap.push((now, Reverse(pair)));
        }
        if delta > 0 {
            self.words_with.entry(pair).or_default().insert(word);
        }
    }

    fn pop_best(&mut self) -> Option<(Pair, i64)> {
        while let Some((count, Reverse(pair))) = self.heap.pop() {
            if self.counts.get(&pair) == Some(&count) {
                return Some((pair, count));
            }
        }
        None
    }

    fn forget(&mut self, pair: Pair) {
        self.counts.remove(&pair);
        self.words_with.remove(&pair);
    }
}

struct Learner {
    vocab: Vec<String>,
    lookup: FxHashMap<String, u32>,
    merges: Vec<Pair>,
    min_frequency: u64,
    max_token_bytes: usize,
}

impl Learner {
    fn new(alphabet: &[String], min_frequency: u64, max_token_bytes: usize) -> Self {
        let mut vocab = Vec::with_capacity(alphabet.len());
        let mut lookup = FxHashMap::default();
        for symbol in alphabet {
            if !lookup.contains_key(symbol) {
                lookup.insert(symbol.clone(), vocab.len() as u32);
                vocab.push(symbol.clone());
            }
        }
        Self {
            vocab,
            lookup,
            merges: Vec::new(),
            min_frequency,
            max_token_bytes,
        }
    }

    /// Rewrite one word, merging every non-overlapping occurrence of `pair`,
    /// patching pair counts only at the merge sites.
    fn merge_in_word(
        symbols: &[u32],
        pair: Pair,
        new_id: u32,
        count: u64,
        index: u32,
        stats: &mut Stats,
    ) -> Option<Vec<u32>> {
        if symbols.len() < 2 {
            return None;
        }
        let mut out: Vec<u32> = Vec::with_capacity(symbols.len());
        let mut merged_any = false;
        let mut i = 0;
        let delta = count as i64;

        while i < symbols.len() {
            if i + 1 < symbols.len() && symbols[i] == pair.0 && symbols[i + 1] == pair.1 {
                merged_any = true;
                if let Some(&prev) = out.last() {
                    stats.bump((prev, pair.0), -delta, index);
                    stats.bump((prev, new_id), delta, index);
                }
                if i + 2 < symbols.len() {
                    // Read from the original sequence. If the next position
                    // opens another occurrence, the pair added here is undone
                    // when that occurrence is handled on the following turn.
                    let next = symbols[i + 2];
                    stats.bump((pair.1, next), -delta, index);
                    stats.bump((new_id, next), delta, index);
                }
                out.push(new_id);
                i += 2;
            } else {
                out.push(symbols[i]);
                i += 1;
            }
        }

        merged_any.then_some(out)
    }

    fn run(&mut self, words: &mut [(Vec<u32>, u64)], target_vocab: usize) {
        let mut stats = Stats::new();
        for (index, (symbols, count)) in words.iter().enumerate() {
            for window in symbols.windows(2) {
                stats.bump((window[0], window[1]), *count as i64, index as u32);
            }
        }

        while self.vocab.len() < target_vocab {
            let Some((pair, count)) = stats.pop_best() else {
                break;
            };
            if count < self.min_frequency as i64 {
                break;
            }

            let left = &self.vocab[pair.0 as usize];
            let right = &self.vocab[pair.1 as usize];
            // One char of a byte-level surface is one byte of original text.
            // `len()` would count the mapping's UTF-8 width instead — a space is
            // U+0120, two bytes — so a cap of 8 would admit only 4 spaces of
            // indentation, which is exactly the case the cap exists to bound.
            let surface_bytes = left.chars().count() + right.chars().count();
            if self.max_token_bytes > 0 && surface_bytes > self.max_token_bytes {
                stats.forget(pair);
                continue;
            }
            let surface = format!("{left}{right}");
            if self.lookup.contains_key(&surface) {
                stats.forget(pair);
                continue;
            }

            let new_id = self.vocab.len() as u32;
            self.lookup.insert(surface.clone(), new_id);
            self.vocab.push(surface);
            self.merges.push(pair);

            let affected: Vec<u32> = stats
                .words_with
                .get(&pair)
                .map(|set| set.iter().copied().collect())
                .unwrap_or_default();
            for index in affected {
                let slot = &mut words[index as usize];
                if let Some(rewritten) =
                    Self::merge_in_word(&slot.0, pair, new_id, slot.1, index, &mut stats)
                {
                    slot.0 = rewritten;
                }
            }
            stats.forget(pair);
        }
    }
}

/// Result of training: a vocabulary and an ordered merge list.
pub struct TrainedBpe {
    pub vocab: Vec<String>,
    pub merges: Vec<(String, String)>,
    /// How many merges were learned before the boundary widened.
    pub stage1_merges: usize,
    /// Whether the relaxed (whole-chunk) stage actually ran AND learned merges.
    ///
    /// [`assemble`] needs this to pick the encode-time boundary, and it cannot
    /// re-derive it from the spec: the gate depends on how full the vocabulary
    /// was when stage one stopped, which only training knows. Recomputing a
    /// "close enough" predicate from `spec` is what produced the mismatch this
    /// field replaces — `assemble` compared the raw `spec.transition` against
    /// `spec.vocab_size` while training compared an effective transition against
    /// `vocab_size - special_tokens.len()`, so with special tokens reserved a
    /// purely word-bounded vocabulary could ship a `Line` pre-tokenizer.
    pub two_stage: bool,
}

/// Deduplicate non-empty special tokens while preserving their declared order.
fn unique_special_tokens(specials: &[String]) -> Vec<String> {
    let mut seen = FxHashSet::default();
    let mut out = Vec::with_capacity(specials.len());
    for s in specials {
        if !s.is_empty() && seen.insert(s.as_str()) {
            out.push(s.clone());
        }
    }
    out
}

/// Splits raw training text on any declared special-token surface (longest-first,
/// matching `tokenizers`' `AddedVocabulary` extraction order) and drops the
/// matched surfaces so BPE can never count or merge across/into special tokens.
struct SpecialSplitter<'a> {
    sorted: Vec<&'a str>,
    lead: [bool; 256],
}

impl<'a> SpecialSplitter<'a> {
    fn new(specials: &'a [String]) -> Self {
        let mut sorted: Vec<&'a str> = specials
            .iter()
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .collect();
        sorted.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        sorted.dedup();
        let mut lead = [false; 256];
        for sp in &sorted {
            lead[sp.as_bytes()[0] as usize] = true;
        }
        Self { sorted, lead }
    }

    fn split<'b>(&self, text: &'b str) -> Vec<&'b str> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.sorted.is_empty() {
            return vec![text];
        }
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        let mut seg_start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if self.lead[bytes[i] as usize]
                && let Some(&sp) = self
                    .sorted
                    .iter()
                    .find(|&&sp| bytes[i..].starts_with(sp.as_bytes()))
            {
                if i > seg_start {
                    out.push(&text[seg_start..i]);
                }
                i += sp.len();
                seg_start = i;
                continue;
            }
            i += 1;
        }
        if seg_start < bytes.len() {
            out.push(&text[seg_start..]);
        }
        out
    }
}

/// Train over an iterator of relaxed chunks — in practice, corpus lines with
/// their line endings retained, which is exactly what [`PreTokenizerKind::Line`]
/// produces at encode time.
pub fn train_two_stage<I, S>(chunks: I, spec: &TrainSpec) -> TrainedBpe
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let stage1_pre = spec.stage1.pre_tokenizer();
    let unique_specials = unique_special_tokens(&spec.special_tokens);
    let splitter = SpecialSplitter::new(&unique_specials);

    // Decompose each relaxed chunk into stage-one words. A relaxed chunk is by
    // construction a concatenation of its stage-one words, so stage two can
    // reuse their learned encodings instead of re-merging from bytes.
    let mut word_ids: FxHashMap<String, u32> = FxHashMap::default();
    let mut word_surfaces: Vec<String> = Vec::new();
    let mut word_counts: Vec<u64> = Vec::new();
    let mut chunk_counts: FxHashMap<Vec<u32>, u64> = FxHashMap::default();

    for chunk in chunks {
        // Pre-split on special tokens BEFORE line/word pre-tokenization so BPE
        // never observes special-token surfaces or merges them into regular
        // vocabulary entries (eliminating dead compound special merges and
        // ensuring all special tokens land contiguously at tail IDs).
        for segment in splitter.split(chunk.as_ref()) {
            // Split on original text, not on `relaxed_pre` output: that already
            // carries the byte-level mapping, and stage one must not encode twice.
            for piece in split_relaxed(segment) {
                let words = chunk_to_surfaces(&stage1_pre, piece);
                if words.is_empty() {
                    continue;
                }
                let mut ids = Vec::with_capacity(words.len());
                for word in words {
                    let id = *word_ids.entry(word.clone()).or_insert_with(|| {
                        let id = word_surfaces.len() as u32;
                        word_surfaces.push(word);
                        word_counts.push(0);
                        id
                    });
                    word_counts[id as usize] += 1;
                    ids.push(id);
                }
                *chunk_counts.entry(ids).or_insert(0) += 1;
            }
        }
    }

    let alphabet: Vec<String> = {
        let mut chars: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        chars.sort_unstable();
        chars.into_iter().map(|c| c.to_string()).collect()
    };

    let mut learner = Learner::new(&alphabet, spec.min_frequency, spec.max_token_bytes);
    let mut words: Vec<(Vec<u32>, u64)> = word_surfaces
        .iter()
        .enumerate()
        .map(|(id, surface)| {
            let symbols = surface
                .chars()
                .map(|c| {
                    *learner
                        .lookup
                        .get(&c.to_string())
                        .expect("byte-level alphabet covers every surface character")
                })
                .collect();
            (symbols, word_counts[id])
        })
        .collect();

    // Special tokens are appended contiguously at tail IDs
    // `[vocab_size - K .. vocab_size)` after learned BPE tokens, so cap learned
    // vocab at `vocab_size - K` up front.
    let learned_target = spec.vocab_size.saturating_sub(unique_specials.len());
    let transition = spec.transition.min(learned_target);
    if transition > learner.vocab.len() {
        learner.run(&mut words, transition);
    }
    let stage1_merges = learner.merges.len();

    // Gate on the transition, not on how full the vocabulary happens to be:
    // stage one can stop early on the frequency floor, and widening the
    // boundary to use up the remainder would silently turn a request for
    // ordinary BPE into two-stage training.
    let mut two_stage = false;
    if transition < learned_target && learner.vocab.len() < learned_target {
        let mut relaxed: Vec<(Vec<u32>, u64)> = chunk_counts
            .into_iter()
            .map(|(ids, count)| {
                let mut symbols = Vec::new();
                for id in ids {
                    symbols.extend_from_slice(&words[id as usize].0);
                }
                (symbols, count)
            })
            .collect();
        learner.run(&mut relaxed, learned_target);
        // Only report two-stage if the relaxed pass actually learned something.
        // If it added no merges the vocabulary is word-bounded after all, and
        // `assemble` should ship the narrower pre-tokenizer, which can only
        // segment more conservatively than the merges support.
        two_stage = learner.merges.len() > stage1_merges;
    }

    let merges = learner
        .merges
        .iter()
        .map(|(a, b)| {
            (
                learner.vocab[*a as usize].clone(),
                learner.vocab[*b as usize].clone(),
            )
        })
        .collect();

    TrainedBpe {
        vocab: learner.vocab,
        merges,
        stage1_merges,
        two_stage,
    }
}

/// Cut text into relaxed chunks without applying any byte-level mapping.
///
/// This must reproduce [`RE_LINE`] exactly — a run of non-break characters
/// followed by a *maximal* run of breaks, so consecutive blank lines form a
/// single chunk. Splitting at every break instead would hand stage two chunks
/// the encoder never produces, and it would optimise for a segmentation that
/// cannot occur.
///
/// Borrows from `text` and scans bytes rather than collecting a `Vec<char>`:
/// `train_from_file` passes an entire corpus as one string, where the `Vec<char>`
/// alone was 4 bytes per character on top of the corpus and the chunks. `\n` and
/// `\r` are single-byte and cannot occur inside a multi-byte UTF-8 sequence, so
/// every index below is a character boundary and the slicing cannot panic.
pub(crate) fn split_relaxed(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let is_break = |b: u8| b == b'\n' || b == b'\r';
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        while i < bytes.len() && !is_break(bytes[i]) {
            i += 1;
        }
        while i < bytes.len() && is_break(bytes[i]) {
            i += 1;
        }
        out.push(&text[start..i]);
    }
    out
}

/// Wrap a trained vocabulary in a `Tokenizer` that round-trips.
pub fn assemble(trained: &TrainedBpe, spec: &TrainSpec) -> Result<Tokenizer, String> {
    // Ship whichever boundary training actually optimised for, as REPORTED BY
    // training. Hardcoding `Line` here would mean a spec that never relaxed
    // still encoded without the word pattern, so word-learned merges could fire
    // across word boundaries at inference. Re-deriving the answer from `spec`
    // is not safe either: the stage-two gate also depends on how full the
    // vocabulary was when stage one stopped. Hence `trained.two_stage`.
    let encode_boundary = if trained.two_stage {
        PreTokenizerKind::Line
    } else {
        spec.stage1
    };
    let vocab: ahash::AHashMap<String, u32> = trained
        .vocab
        .iter()
        .enumerate()
        .map(|(id, surface)| (surface.clone(), id as u32))
        .collect();
    let model = BPE::builder()
        .vocab_and_merges(vocab, trained.merges.clone())
        .build()
        .map_err(|e| format!("assembling BPE model: {e}"))?;

    let mut tokenizer = Tokenizer::new(tokenizers::ModelWrapper::BPE(model));
    tokenizer.with_pre_tokenizer(Some(encode_boundary.pre_tokenizer()));
    // Without a decoder, `decode` joins the byte-level surfaces with spaces and
    // never reproduces the input.
    tokenizer.with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevel::default())));

    let added: Vec<AddedToken> = unique_special_tokens(&spec.special_tokens)
        .into_iter()
        .map(|t| AddedToken::from(t, true))
        .collect();
    if !added.is_empty() {
        tokenizer.add_special_tokens(&added);
    }
    Ok(tokenizer)
}

/// Train from a corpus file.
///
/// The whole file is passed as a single chunk so that [`split_relaxed`] performs
/// the chunking. Reading it line by line instead would hand training one chunk
/// per `\n`, and a run of blank lines is ONE relaxed chunk — so stage two would
/// collect statistics over a segmentation the encoder never produces. Corpus
/// `"a\n\nb\n"` splits as `["a\n\n", "b\n"]`, not `["a\n", "\n", "b\n"]`.
///
/// This holds the corpus in memory. That is the same order of cost as the word
/// map training builds regardless, but it does bound the corpus size.
pub fn train_from_file(path: &str, spec: &TrainSpec) -> Result<Tokenizer, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("reading '{path}': {e}"))?;
    let trained = train_two_stage([text], spec);
    assemble(&trained, spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\
fn forward(self, x: Tensor) -> Tensor:
    let h = self.norm(x)
    let y = self.attn(h)
    return x + y

fn backward(self, g: Tensor) -> Tensor:
    let d = self.attn_bwd(g)
    return d
";

    /// True when a token could not have been learned under the stage-one
    /// pattern, because that pattern would have cut it into several chunks.
    ///
    /// This is the precise definition of a cross-boundary token. Note that
    /// `Line` chunking puts the break at the *end* of a chunk, so a token
    /// reaching past a break into the next line is impossible by construction;
    /// what relaxation actually buys is joining a line's leading indentation to
    /// its first word, and its last word to the break.
    fn crosses_stage1_boundary(surface: &str, stage1: PreTokenizerKind) -> bool {
        use tokenizers::Decoder;
        let decoder = ByteLevel::default();
        let Ok(text) = decoder.decode(vec![surface.to_string()]) else {
            return false;
        };
        chunk_to_surfaces(&stage1.pre_tokenizer(), &text).len() > 1
    }

    fn count_crossing(tok: &Tokenizer, stage1: PreTokenizerKind) -> usize {
        tok.get_vocab(false)
            .into_keys()
            .filter(|s| crosses_stage1_boundary(s, stage1))
            .count()
    }

    fn train_sample(spec: TrainSpec) -> Tokenizer {
        let lines: Vec<String> = SAMPLE.lines().map(|l| format!("{l}\n")).collect();
        // Repeat so merges clear the frequency floor.
        let corpus: Vec<String> = std::iter::repeat(lines).take(40).flatten().collect();
        let trained = train_two_stage(corpus, &spec);
        assemble(&trained, &spec).expect("assemble")
    }

    #[test]
    fn roundtrips_exactly() {
        let tok = train_sample(TrainSpec {
            vocab_size: 600,
            transition: 400,
            ..TrainSpec::default()
        });
        for text in [SAMPLE, "fn f(x): return x", "\t\tmixed\ttabs\n", "héllo wörld"] {
            let enc = tok.encode(text, false).expect("encode");
            let dec = tok.decode(enc.get_ids(), false).expect("decode");
            assert_eq!(dec, text, "roundtrip failed for {text:?}");
        }
    }

    /// Every byte must be representable even if the corpus never contained it,
    /// otherwise encoding silently discards input.
    #[test]
    fn covers_all_byte_level_characters() {
        let tok = train_sample(TrainSpec {
            vocab_size: 400,
            transition: 400,
            ..TrainSpec::default()
        });
        let vocab = tok.get_vocab(true);
        let missing = ByteLevel::alphabet().into_iter().filter(|c| !vocab.contains_key(&c.to_string())).count();
        assert_eq!(missing, 0);

        let exotic = "\u{1F600}\u{0}\u{7f}\u{80}";
        let enc = tok.encode(exotic, false).expect("encode");
        assert_eq!(tok.decode(enc.get_ids(), false).expect("decode"), exotic);
    }

    /// A transition at or above the vocabulary size must never widen the
    /// boundary, so no token may contain a line break.
    #[test]
    fn transition_at_vocab_size_keeps_the_word_boundary() {
        let tok = train_sample(TrainSpec {
            vocab_size: 800,
            transition: 800,
            ..TrainSpec::default()
        });
        let offenders: Vec<String> = tok
            .get_vocab(false)
            .into_keys()
            .filter(|s| crosses_stage1_boundary(s, PreTokenizerKind::Cl100k))
            .take(15)
            .collect();
        assert_eq!(
            count_crossing(&tok, PreTokenizerKind::Cl100k),
            0,
            "word-bounded training must not learn a token crossing its own pattern; e.g. {offenders:?}"
        );
    }

    /// The encode-time boundary must agree with what training actually did, even
    /// when reserving special-token slots pulls the effective transition below
    /// the requested one.
    ///
    /// `assemble` used to re-derive the boundary from `spec.transition >=
    /// spec.vocab_size`, while training compared an effective transition against
    /// `vocab_size - special_tokens.len()`. With special tokens reserved and a
    /// transition inside that gap, the two disagreed: stage two never ran, so
    /// every merge was word-bounded, yet a `Line` pre-tokenizer shipped —
    /// letting word-learned merges fire across word boundaries at inference over
    /// a segmentation training never saw.
    #[test]
    fn encode_boundary_follows_training_when_special_tokens_are_reserved() {
        let specials: Vec<String> =
            ["<|a|>", "<|b|>", "<|c|>", "<|d|>", "<|e|>"].iter().map(|s| s.to_string()).collect();
        // transition sits between `vocab_size - specials.len()` and `vocab_size`,
        // so training clamps it to the learned target and stage two cannot run.
        let spec = TrainSpec {
            vocab_size: 800,
            transition: 798,
            special_tokens: specials,
            ..TrainSpec::default()
        };
        let lines: Vec<String> = SAMPLE.lines().map(|l| format!("{l}\n")).collect();
        let corpus: Vec<String> = std::iter::repeat(lines).take(40).flatten().collect();
        let trained = train_two_stage(corpus, &spec);
        assert!(
            !trained.two_stage,
            "stage two must not run when the transition is clamped to the learned target"
        );

        let tok = assemble(&trained, &spec).expect("assemble");
        assert_eq!(
            count_crossing(&tok, PreTokenizerKind::Cl100k),
            0,
            "no cross-boundary token can exist, so the shipped boundary must be word-bounded"
        );
        // The real check: the shipped pre-tokenizer segments as stage one did.
        let probe = "let x = 1\nlet y = 2\n";
        let shipped: Vec<String> = tok
            .encode(probe, false)
            .expect("encode")
            .get_tokens()
            .to_vec();
        for t in &shipped {
            assert!(
                !crosses_stage1_boundary(t, PreTokenizerKind::Cl100k),
                "token {t:?} crosses the stage-one pattern the vocabulary was learned under"
            );
        }
    }

    /// Relaxing the boundary is the whole point: it must actually produce
    /// cross-boundary tokens, and they must compress better.
    #[test]
    fn relaxed_boundary_learns_cross_line_tokens_and_compresses_better() {
        let bounded = train_sample(TrainSpec {
            vocab_size: 800,
            transition: 800,
            ..TrainSpec::default()
        });
        let relaxed = train_sample(TrainSpec {
            vocab_size: 800,
            transition: 300,
            ..TrainSpec::default()
        });

        assert!(
            count_crossing(&relaxed, PreTokenizerKind::Cl100k) > 0,
            "relaxed training learned no cross-boundary token"
        );

        let n_bounded = bounded.encode(SAMPLE, false).expect("encode").len();
        let n_relaxed = relaxed.encode(SAMPLE, false).expect("encode").len();
        assert!(
            n_relaxed < n_bounded,
            "relaxed boundary should need fewer tokens, got {n_relaxed} vs {n_bounded}"
        );
    }

    #[test]
    fn max_token_bytes_is_respected() {
        let spec = TrainSpec {
            vocab_size: 600,
            transition: 200,
            max_token_bytes: 6,
            ..TrainSpec::default()
        };
        let tok = train_sample(spec);
        for surface in tok.get_vocab(false).into_keys() {
            // One char of a byte-level surface is one byte of original text;
            // `len()` would measure the mapping's UTF-8 width instead.
            assert!(
                surface.chars().count() <= 6,
                "token {surface:?} covers more than 6 original bytes"
            );
        }
    }

    /// A cap of N must admit N *original bytes*. Under the old `len()`
    /// accounting a space cost 2 (U+0120 is two UTF-8 bytes), so a cap of 8
    /// admitted only 4 spaces — for exactly the whitespace runs the cap exists
    /// to bound.
    #[test]
    fn the_cap_counts_original_bytes_not_the_mapping_width() {
        let indent_heavy: Vec<String> =
            std::iter::repeat_n("        deeply(indented, call)\n".to_string(), 300).collect();
        let spec = TrainSpec {
            vocab_size: 500,
            transition: 300,
            max_token_bytes: 8,
            ..TrainSpec::default()
        };
        let trained = train_two_stage(indent_heavy, &spec);
        let tok = assemble(&trained, &spec).expect("assemble");

        let longest_run = tok
            .get_vocab(false)
            .into_keys()
            .filter(|s| s.chars().all(|c| c == '\u{0120}'))
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(0);
        assert!(
            longest_run > 4,
            "longest all-space token is {longest_run} chars; a cap of 8 original \
             bytes must allow more than the 4 that UTF-8-width accounting gave"
        );
        assert!(
            longest_run <= 8,
            "longest all-space token is {longest_run} chars, over the cap of 8"
        );
    }

    #[test]
    fn line_splitting_matches_the_shipped_pre_tokenizer() {
        // split_relaxed drives training; the Line pre-tokenizer drives encoding.
        // If they disagree, stage two optimises for chunks the encoder never
        // produces.
        let pre = PreTokenizerKind::Line.pre_tokenizer();
        for text in [
            "a\nb\n",
            "a\nb",
            "\n\n\n",
            "a\r\nb\r\n",
            "no newline",
            "",
            "a\r\rb",
            "\r\n\r\nx",
            "unicode \u{2014} em dash\nnext\n",
            "trailing\r",
        ] {
            let ours = split_relaxed(text);
            // The pre-tokenizer applies the byte-level mapping to its surfaces,
            // so compare against the mapped form of ours. Counts alone would
            // pass for an implementation that puts the boundaries in the wrong
            // places — attaching a `\r\n` to the following chunk rather than the
            // preceding one keeps the count identical — and the invariant being
            // guarded is that the segmentation matches, not that it has the
            // right length.
            // Mapping only, no splitting (use_regex=false), so each of our raw
            // chunks maps to exactly one surface.
            let mapper = PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, true, false));
            let ours_mapped: Vec<String> = ours
                .iter()
                .flat_map(|c| chunk_to_surfaces(&mapper, c))
                .collect();
            let theirs = chunk_to_surfaces(&pre, text);
            assert_eq!(
                ours_mapped, theirs,
                "segmentation differs for {text:?}: {ours:?}"
            );
        }
    }

    #[test]
    fn code_pretokenizer_splits_digits_singly_and_preserves_indentation() {
        use tokenizers::Decoder;
        assert_eq!(PreTokenizerKind::parse("code"), Some(PreTokenizerKind::Code));

        let pre = PreTokenizerKind::Code.pre_tokenizer();
        let decoder = ByteLevel::default();
        let decode_chunks = |s: &str| -> Vec<String> {
            chunk_to_surfaces(&pre, s)
                .into_iter()
                .map(|surf| decoder.decode(vec![surf]).expect("decode"))
                .collect()
        };

        // 4-space indent preserved whole, digits split singly.
        assert_eq!(
            decode_chunks("    let x = 12345\n"),
            vec!["    ", "let", " x", " =", " ", "1", "2", "3", "4", "5", "\n"]
        );
        // Single and multi-tab indents preserved whole (tabs never swallowed into words).
        assert_eq!(
            decode_chunks("\tlet a = 42\n\t\treturn a\n"),
            vec!["\t", "let", " a", " =", " ", "4", "2", "\n", "\t\t", "return", " a", "\n"]
        );
        // Hex / alphanumeric digits never merge with adjacent letters or digits.
        assert_eq!(
            decode_chunks("0x1a2b"),
            vec!["0", "x", "1", "a", "2", "b"]
        );

        // Training under PreTokenizerKind::Code must yield 0 multi-digit tokens
        // while still learning multi-space / multi-tab indentation runs.
        let mut corpus = Vec::new();
        for _ in 0..80 {
            corpus.push("    let val = 1234567890\n".to_string());
            corpus.push("        return val + 98765\n".to_string());
            corpus.push("\t\tlet y = 42 + 100\n".to_string());
        }
        let spec = TrainSpec {
            vocab_size: 400,
            transition: 400,
            max_token_bytes: 16,
            stage1: PreTokenizerKind::Code,
            ..TrainSpec::default()
        };
        let trained = train_two_stage(corpus, &spec);
        assert!(!trained.two_stage);
        let tok = assemble(&trained, &spec).expect("assemble");

        for surface in tok.get_vocab(false).into_keys() {
            let decoded = decoder.decode(vec![surface.clone()]).expect("decode");
            let digit_count = decoded.chars().filter(|c| c.is_numeric()).count();
            assert!(
                digit_count <= 1,
                "code pretokenizer learned multi-digit token {decoded:?} ({surface:?})"
            );
            assert!(surface.chars().count() <= 16);
        }
        let max_spaces = tok
            .get_vocab(false)
            .into_keys()
            .filter(|s| s.chars().all(|c| c == '\u{0120}'))
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(0);
        assert!(
            max_spaces >= 4,
            "code pretokenizer should learn 4+ space indent token, got max {max_spaces}"
        );
    }

    #[test]
    fn special_tokens_never_merge_and_land_contiguously_at_tail() {
        use tokenizers::Decoder;
        let specials: Vec<String> = [
            "<|endoftext|>",
            "<|pad|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|tool_call|>",
            "<|tool_result|>",
            "<|file_sep|>",
            "<|repo_name|>",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<|fim_pad|>",
            "<|think|>",
            "</think>",
            "<|code_start|>",
            "<|code_end|>",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();

        // Corpus heavily laden with literal special tokens adjacent to text & newlines
        // (the exact failure mode that produced 23 dead glitch tokens in v2).
        let mut corpus = Vec::new();
        for i in 0..80 {
            corpus.push(format!(
                "<|repo_name|>nsl/core\n<|file_sep|>src/mod_{i}.rs\n\
                 <|fim_prefix|>    fn compute_{i}(x: i32) -> i32 {{\n\
                 <|fim_suffix|>    }}\n<|fim_middle|>        return x + {i};\n\
                 <|im_start|>assistant\n<|think|>step {i} reasoning</think>\n\
                 <|code_start|>let z = {i} + 100;<|code_end|>\n\
                 <|tool_call|>{{\"n\":{i}}}<|tool_result|>ok<|im_end|>\n<|endoftext|>\n{SAMPLE}"
            ));
        }

        // Choose a vocab size that the corpus fills completely so we verify
        // exact `[vocab_size - K .. vocab_size)` placement.
        let vocab_size = 336usize;
        let k = specials.len();
        let learned_target = vocab_size - k;

        for (stage1, transition) in [
            (PreTokenizerKind::Code, vocab_size),
            (PreTokenizerKind::Cl100k, 290),
        ] {
            let spec = TrainSpec {
                vocab_size,
                transition,
                min_frequency: 2,
                max_token_bytes: 16,
                stage1,
                special_tokens: specials.clone(),
            };
            let trained = train_two_stage(corpus.iter().map(String::as_str), &spec);
            assert_eq!(
                trained.vocab.len(),
                learned_target,
                "learned vocab should cap at vocab_size - K"
            );
            let tok = assemble(&trained, &spec).expect("assemble");
            assert_eq!(tok.get_vocab_size(true), vocab_size);

            // 1. All K specials sit contiguously at `[vocab_size - K .. vocab_size)` in order.
            for (idx, sp) in specials.iter().enumerate() {
                let expected_id = (learned_target + idx) as u32;
                assert_eq!(
                    tok.token_to_id(sp),
                    Some(expected_id),
                    "special {sp:?} landed at {:?} instead of tail slot {expected_id}",
                    tok.token_to_id(sp)
                );
            }

            // 2. Zero learned vocab tokens equal or contain any special surface.
            let decoder = ByteLevel::default();
            for surface in tok.get_vocab(false).into_keys() {
                let decoded = decoder.decode(vec![surface.clone()]).expect("decode");
                for sp in &specials {
                    assert!(
                        !decoded.contains(sp.as_str()),
                        "regular vocab token {decoded:?} ({surface:?}) contains special {sp:?}"
                    );
                }
            }

            // 3. Roundtrip with embedded specials (decode with skip_special_tokens=false).
            let probe = "<|im_start|>user\n    fn f(x) { return 42; }<|im_end|>\n\
                         <|think|>plan</think><|fim_prefix|>a<|fim_suffix|>c<|fim_middle|>b";
            let enc = tok.encode(probe, false).expect("encode");
            assert!(enc.get_ids().contains(&((learned_target + 2) as u32))); // <|im_start|>
            assert!(enc.get_ids().contains(&((learned_target + 13) as u32))); // </think>
            let dec = tok.decode(enc.get_ids(), false).expect("decode");
            assert_eq!(dec, probe, "roundtrip with specials failed");
        }
    }
}

