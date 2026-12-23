# Section 7 — Tokenization

> **Status (2026-12).** Tokenizers are a library, not syntax. Earlier versions
> of this section specified a `tokenizer name(...):` block, a `Vocab<N>` type
> and compile-time vocabulary checks. The block was parsed and checked and
> nothing read it, so it was removed; the type and the checks never existed.
> The compiler refuses a `tokenizer` block and points here.

A tokenizer is an integer handle. `nsl.tokenize.tokenizer` wraps the functions
that take one; `bpe_train` and `tokenizer_encode_batch` are builtins and need
no import.

| Function | Result |
|---|---|
| `create_byte_tokenizer()` | A tokenizer with one token per byte (256 entries). |
| `bpe_train(path, vocab_size, min_freq, special_tokens)` | Trains byte-pair encoding on a text file. |
| `load(path)`, `save(tok, path)` | Read and write a HuggingFace `tokenizer.json`. |
| `encode(tok, text)` | The token ids, as a tensor. |
| `decode(tok, ids)` | The text. |
| `vocab_size(tok)` | The number of entries. |
| `tokenizer_encode_batch(tok, texts, padding, truncation, max_len)` | `[input_ids, attention_mask]`, two `[batch, length]` tensors. |

## Training a tokenizer

```nsl
from nsl.tokenize.tokenizer import encode, decode, vocab_size, save, load

let tok = bpe_train("corpus.txt", 300, 2, ["<pad>", "<eos>"])
let ids = encode(tok, "the cat")
print(decode(tok, ids))

save(tok, "tokenizer.json")
let again = load("tokenizer.json")
print(vocab_size(again))
```

`vocab_size` is an upper bound: a small corpus runs out of pairs that occur
`min_freq` times first. To train on a directory of source files instead of one
text file, use [`nsl tokenize`](../docs/wiki/CLI-Reference.md#nsl-tokenize).

## Encoding a batch

```nsl
from nsl.tokenize.tokenizer import create_byte_tokenizer

let tok = create_byte_tokenizer()
# padding=1 pads to at least max_len, truncation=1 cuts at max_len.
let batch = tokenizer_encode_batch(tok, ["short", "a longer line"], 1, 1, 8)
let input_ids = batch[0]
let attention_mask = batch[1]    # 1 for a token, 0 for padding
```

A tensor cannot be ragged, so short rows are always filled with zeros and the
mask says which entries are real.

## Large corpora

Tokenize once, write the ids to a file, and train from the file: a headerless
array of little-endian 16-bit ids is what `load_mmap(path, 3)` maps without
copying. See [Section 8](08-data-pipeline.nsl.md).
