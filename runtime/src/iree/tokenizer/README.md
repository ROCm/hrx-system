# IREE Tokenizer

A streaming [C library](tokenizer.h) for encoding text and decoding token
IDs with a trained vocabulary. It loads Hugging Face `tokenizer.json` and
OpenAI `.tiktoken` files and implements BPE, WordLevel, WordPiece, and
Unigram models.

The [quick start](#quick-start) covers both formats and includes C examples
for complete requests, chunked input, and token-at-a-time output.

## What This Is

The IREE tokenizer is a format-agnostic tokenization engine with a pull-based
streaming architecture. It accepts input and produces tokens incrementally,
with independent ownership for input storage, unresolved model state, and
output delivery.

The tokenizer object is immutable after construction and can be shared across
threads. Each encoder owns its progress, output credit, and workspace. Callers
provide fixed state and transform storage, plus an explicit allocator for
workspace that grows with unresolved input. Reset reuses that capacity, making
pooled encoders useful for repeated requests. Bounded allocators can enforce a
request's memory budget. Exhaustion fails explicitly without changing tokens.

### Key Properties

- **Streaming-first**: `encode(text)` is just `initialize() -> feed(text) ->
  finalize()`. Exact BPE and Unigram selection is independent of input chunk
  boundaries and output capacity.
- **Explicit memory ownership**: Fixed state and initial transform buffers are
  caller-provided. Unfinished segments, explicit BPE symbols, exact Unigram
  paths, and fused unknown spellings can outgrow inline storage; their workspace
  uses the encoder's allocator and survives reset. Deinitialization releases it.
- **Stable model offsets** use logical positions in transformed text,
  independent of buffer compaction or growth. Each unmerged BPE byte fallback
  covers one byte. Unigram assigns each fallback ID the span of the selected
  unknown piece. [Original-input coordinates](#offset-tracking) also require
  source maps from length-changing transformations.
- **HuggingFace formats**: Loads vocabulary, normalization, segmentation,
  model, decoder, and post-processing configuration from `tokenizer.json`.
- **Tiktoken formats** load ranked byte strings and reconstruct BPE merge
  pairs. The encoding supplies the split pattern and reserved IDs.
- **Input validation** includes checks on vocabulary IDs, merge ranks and
  allocation sizes. [Reference checks and fuzzing](#reference-checks-and-fuzzing)
  exercise the loaders and streaming pipeline.

## Running Benchmarks

Build for the intended runner. Compare the same model and input bytes on
the same CPU and target ISA. The examples select one row for ten requests.

```sh
build_tools/bin/iree-bazel-build --config=opt //runtime/src/iree/tokenizer/tools:comprehensive_benchmark
benchmark=bazel-bin/runtime/src/iree/tokenizer/tools/comprehensive_benchmark

# Hugging Face JSON
"$benchmark" --tokenizer_json=path/to/tokenizer.json \
  --ascii_text=path/to/prompts.txt \
  --benchmark_filter='^BM_ASCII_EncodeStreaming$' --benchmark_min_time=10x

# Tiktoken (encoding inferred from the filename or selected with --encoding)
"$benchmark" --tokenizer_json=path/to/cl100k_base.tiktoken \
  --ascii_text=path/to/prompts.txt \
  --benchmark_filter='^BM_ASCII_EncodeStreaming$' --benchmark_min_time=10x
```

Use `--benchmark_list_tests` to see the English, CJK and source code rows.
Each text defaults to a short seed repeated to about 256 KiB. Select a
real workload with `--ascii_text`, `--cjk_text` or `--code_text`.
The [reference runners](#reference-checks-and-fuzzing) can download models
and leave the files in a local directory for benchmarking.

The streaming and buffer-sweep rows process a continuous sequence. Each
`1KB` row starts independent requests of up to 1 KiB of text or 256 IDs.
Starting a new sequence at each boundary can change the result. Throughput
counts IDs and bytes of text. Encode counts input bytes and decode counts
emitted bytes. A failed row makes the process exit with an error.

The optional `--rotate` flag cycles through 64 copies of the selected
input at separate addresses. Whether they fit in cache depends on the
input size and the runner.

## Architecture

### Streaming Encode Pipeline

```
        UTF-8 input bytes
                │
                ├── raw added token ──────────────┐
                v                                 │
 ┌──────────────────────────────┐                 │
 │ Normalizer chain             │                 │
 │ (NFC, lowercase, strip, ...) │                 │
 └──────────────┬───────────────┘                 │
                ├── normalized added token ───────┤
                v                                 │
 ┌──────────────────────────────┐                 │
 │ Piece normalization          │                 │
 │ (prefix, space markers)      │                 │
 └──────────────┬───────────────┘                 │
                v                                 │
 ┌──────────────────────────────┐                 │
 │ Transform buffer             │                 │
 │ (contiguous text window)     │                 │
 └──────────────┬───────────────┘                 │
                v                                 │
 ┌──────────────────────────────┐                 │
 │ Segmenter                    │                 │
 │ (Metaspace, BERT,            │                 │
 │  whitespace, regex split)    │                 │
 └──────────────┬───────────────┘                 │
                │ segments (byte ranges)          │
                v                                 │
 ┌──────────────────────────────┐                 │
 │ Model                        │                 │
 │ (BPE, WordLevel, WordPiece,  │                 │
 │  Unigram)                    │                 │
 └──────────────┬───────────────┘                 │
                │ token IDs                       │
                ├─────────────────────────────────┘
                v
        Postprocessor template
                │
                v
        Token IDs + optional type IDs and offsets
```

The pipeline is **pull-based**. Output buffer capacity drives processing.
On `feed()`, the encoder drains pending segments before pulling more bytes
through the pipeline. Both kinds of added tokens bypass the model. Earlier
text drains first so each matched ID keeps its place in the sequence.

Raw matches delimit independent invocations of the declared normalizer.
Both kinds of matches delimit ordinary pieces. For example, a normalized
added token `two words` can match before Metaspace rewrites its space.
Metaspace can prefix every piece, just the piece opening the sequence, or
none. Feed boundaries and output capacity never restart that decision.
Only a tokenizer with piece normalization needs a separate window for
unmodified normalized bytes. Otherwise matching and segmentation share
the transform buffer.

In a pre-tokenizer sequence, each split applies independently to the
segments produced by the previous stage. For example, a digit split can
let a later word split process a long passage with no digits as it arrives.
The word splitter retains its position until the digit splitter closes the
segment. A break between feeds cannot finish a partial delimiter or restart
a pattern anchored at the beginning of a segment.

For a Hugging Face ByteLevel pre-tokenizer, the segmenter handles the
optional regex split. The BPE model indexes each ByteLevel spelling by its
input bytes at load time. For example, a prefix lookup follows a single
space byte for `Ġ` (U+0120). The vocabulary keeps the original spelling
for token lookup and decoding. The normalizer sees the original text.

### Streaming Decode Pipeline

Each vocabulary ID contributes a string. Absent IDs and skipped special tokens
contribute nothing. An empty spelling still counts as a string. Decoder stages
can remove strings (CTC), combine a run of byte tags into one string
(ByteFallback), or transform each string independently (Replace, Metaspace).
Each stage receives the string boundaries produced by the previous one, even
across short writes.

The tokenizer caches independent transforms in an immutable vocabulary table.
A terminal byte decoder classifies each transformed spelling. The same ID can
contribute different text or raw bytes at the start of a stream and in later
positions. The stream accumulates raw bytes across IDs to complete UTF-8 scalars.

Hugging Face `Fuse` joins the logical token strings. Transforms after that
boundary consume one continuing text stream. For example, `Replace(▁, " ")`,
`ByteFallback`, `Fuse`, `Strip(" ", 1, 0)` removes one leading space from the
utterance while preserving spaces between words. ByteLevel also establishes a
joined-string boundary. The native builder expresses the text stage with
`iree_tokenizer_builder_set_decode_transform`.

ByteLevel maps a complete string only if every character belongs to the GPT-2
byte alphabet. For example, `Ġhello` maps to ` hello`, while `Ġhello☺` stays
literal. After grouping or fusion the decoder may have to defer that decision.
An ASCII prefix in the range `!` through `~` streams immediately. Up to 4 KiB
of undecided UTF-8 fits in the caller's decode state. Exceeding that bound
returns `IREE_STATUS_OUT_OF_RANGE`. Complete vocabulary spellings need no
lookahead storage. Streaming decode never grows its storage.

The token decoder retains accepted input, and a bounded byte buffer retains its
output until the text transform accepts it. Finalization finishes the token
decoder, drains that buffer, and then finalizes the text transform. Output credit
can stop any stage without ending the logical string. A suffix strip therefore
removes the utterance's suffix, independently of feed boundaries.

An absent or null HuggingFace decoder joins tokens with ASCII spaces. An explicit
`Fuse` or empty `Sequence` concatenates them. Native builders with no decoder
create encode-only tokenizers.

### Data Flow

```
User                    Tokenizer                 Pipeline Stages
 │                          │                            │
 │  initialize(state,       │                            │
 │    buffer, capacity)     │                            │
 │─────────────────────────>│                            │
 │                          │                            │
 │  feed(state, chunk1)     │                            │
 │─────────────────────────>│  process input bytes       │
 │                          │───────────────────────────>│
 │                          │  [transform, split, model] │
 │                          │<───────────────────────────│
 │  (bytes accepted,        │                            │
 │   tokens written)        │                            │
 │<─────────────────────────│                            │
 │                          │                            │
 │  feed(state, chunk2)     │                            │
 │─────────────────────────>│            ...             │
 │  (more tokens)           │                            │
 │<─────────────────────────│                            │
 │                          │                            │
 │  finalize(state)         │  flush remaining           │
 │─────────────────────────>│───────────────────────────>│
 │  (final tokens)          │<───────────────────────────│
 │<─────────────────────────│                            │
 │                          │                            │
 │  deinitialize(state)     │                            │
 │─────────────────────────>│                            │
```

## Design Choices

### Cache and Locality Efficiency

- **Batched pull model.** The encoder can queue 64 segments between the
  segmenter and model. A decoder without predecoded tables batches vocabulary
  lookups (64 strings by default). Both amortize calls between stages.
- **Sliding transform window.** The segmenter and model borrow contiguous
  text. Up to half the allocation can be live. After both readers release
  at least half the buffer, the encoder moves the remaining suffix to the
  start. Each move copies at most as many bytes as were just released.
  Reading the same text in multiple batches requires no further copies.
- **Compact vocabulary.** Sealing packs the spelling bytes, ID-indexed
  records, optional scores, and spelling index into one allocation and
  releases the builder's spare capacity. Each index slot stores the ID and
  a hash fingerprint in one 32-bit word. A lookup compares the full spelling
  before returning an ID. Gaps in the ID range need no index slots.
- **BPE merge index.** Linear probing over 32-bit slots rejects most misses
  without touching a rule. On a hit, the rule's ordinal indexes the original
  operands, any explicit rank, and the resolved result ID.

### Algorithmic Efficiency

- **BPE** compiles canonical merge histories at model construction and uses
  them to validate token boundaries during complete-word backtracking.
  With word caching enabled, each encoder retains recent spellings and
  their complete token IDs across resets in about 24 KiB of fixed storage.
  Short single-token words fit in the index. Longer records share a ring.
  Oversized records and requests for byte offsets bypass the cache.
  A word larger than the backtrack stack can reuse it in overlapping windows.
  Before publishing a prefix, BPE checks that no possible next token can
  cause a merge across the boundary. When it cannot prove a boundary, it
  merges the remaining input explicitly.
  Explicit initial-symbol merging uses a rank-ordered heap with stable
  symbol indices and O(n log n) work per segment. Each merged token covers
  a run of initial symbols. The first and last slots record its length so
  a merge can find both neighboring runs without moving them. The workspace
  borrows fixed state storage for small segments. Its size bound includes
  extra ByteLevel and suffix symbols only when byte fallback is enabled.
  BPE waits for complete segments because merge-priority chains can
  affect the first token from arbitrarily far away.
- **Unigram**: F64 Viterbi paths retain one best predecessor per future end.
  Only prefixes shared by every surviving path can publish before a segment
  ends. Vocabulary width bounds the frontier and input lookahead; unresolved
  paths retain their own workspace. Selected unknown pieces are fused before
  vocabulary lookup or byte expansion.
- **Trie-based vocabulary.** A prefix walk can find all Unigram candidates
  starting at a given byte. The walk takes O(k) steps for a longest candidate
  of k bytes.
- **DFA regex.** The regex engine compiles patterns at load time. Matching
  follows transitions in the automaton without a recursive backtracking stack.

### Memory Consumption

Fixed storage is sized from the tokenizer configuration. Reusable workspace
grows only when unresolved input or model state exceeds inline space:

| Component | Size | Notes |
|-----------|------|-------|
| Encode state | Configuration-dependent | Pipeline stages, model frontier, and inline workspace |
| Unigram workspace | Input-dependent | Live ambiguous paths and fused unknown text; caller allocator |
| Initial transform buffer | Caller-selected | Recommended size capped at 16 KiB by default |
| Transform overflow | Input-dependent | Logical capacity is half the allocation, retained across resets |
| BPE symbol overflow | Input-dependent | Retained across complete segments and resets; no upfront reservation |
| Decode state | Configuration-dependent | Token decoder state, optional text transform, and a retained edge sized from the vocabulary |
| Tokenizer (shared) | Varies | Vocabulary + merge table + regex DFA |

The fixed slabs and decode state are independent of input length. Unigram's
retained path/output workspace depends on unresolved ambiguity. For example,
with `a` scored -1 and `aa` scored -1.5, an odd-length run begins with `a` and an
even-length run begins with `aa`: no fixed lookahead can settle its first token.
The encoder retains that evidence until the segment ends. Ordinary resolved
prefixes retire as input arrives, without retokenizing earlier text.

Transform and BPE symbol overflow grow through the caller's workspace allocator
without an independent memory quota. An allocator may impose a request budget;
its failure propagates without inventing a segment boundary or changing the
token sequence. BPE symbols retain 32-bit positions, and allocation sizes must
fit the host representation. Buffer growth temporarily retains both old and new
storage while copying live bytes.

### Composability with Streaming Workflows

Incremental input and output have independent ownership:

- **Speculative decoding**: Feed accepted tokens into the continuing decode
  state after verification. The state retains the committed prefix; it has no
  rollback operation for tentative tokens that have already been fed.
- **Streaming chat.** Feed each committed ID as it arrives. A decoder may
  retain partial UTF-8 or trailing text until another ID or end of input.
- **Chunked encoding.** Feed network packets or file reads in order. If a
  chunk ends inside a UTF-8 character, keep any bytes the encoder has yet to
  accept and prepend them to the next chunk.
- **Multi-turn context.** Use the same open stream for chunks of a single
  sequence. Reset starts a new sequence, including normalizer state such
  as a Metaspace prefix. Clearing `AT_INPUT_START` cannot undo a reset.

## Features

### Tokenization Models

- **BPE** (Byte-Pair Encoding): GPT-2, Llama, Gemma, Qwen, Mistral,
  DeepSeek, BLOOM, Whisper, etc.
- **WordLevel** selects one base vocabulary entry per complete segment and
  uses the model's unknown ID when that spelling is absent. Surya OCR uses
  this model with an isolated character split and added literals.
- **WordPiece** performs greedy subword matching for BERT and DistilBERT.
- **Unigram**: T5, XLM-RoBERTa, CamemBERT, etc.

### Normalizers

NFC, NFD, NFKC, NFKD, lowercase, strip, strip accents, BERT normalization,
precompiled (HuggingFace format), prepend, replace, regex replace, sequences
of the above.

The four Unicode forms use Unicode 17.0. Canonical ordering can move a
new mark ahead of one in the previous chunk, even when the earlier mark
was part of a precomposed character. The stream holds the unfinished
sequence in caller storage. More than 63 consecutive nonstarters after
decomposition return `RESOURCE_EXHAUSTED`. No joiners are inserted.

BERT's normalizer can surround CJK ideographs with spaces. Its text
cleanup and accent stripping use the Unicode 8.0 assignments from
Hugging Face's `unicode_categories` dependency. Unassigned characters
survive cleanup and can produce an unknown token. With accent stripping,
BERT orders the cleaned text using Unicode 17.0 NFD and removes nonspacing
marks. It keeps the last 30 surviving nonstarters in canonical order.
Discarded accents and already ordered runs have no length limit. A later
mark that must move ahead of an already emitted mark returns
`RESOURCE_EXHAUSTED`.

### Segmenters (Pre-tokenizers)

ByteLevel (GPT-2), Metaspace (SentencePiece), BERT (whitespace and punctuation),
whitespace, digits, punctuation, regex split, sequences of the above.
All five HuggingFace split behaviors (Removed, Isolated, MergedWithPrevious,
MergedWithNext, Contiguous) are supported.

`BertPreTokenizer` and `Punctuation` include ASCII symbols such as `+`
in addition to Unicode punctuation. For `1.0` files both use Unicode 8.
For `2.0`, BERT and the isolated and removed punctuation modes use Unicode
16. The other three punctuation modes keep the older assignments, as in
Hugging Face `tokenizers==1.0.0`. A regex split on `\p{P}` uses the
runtime's general Unicode categories.

`Digits` covers decimal digits, letter numbers, and other numbers. It uses
Unicode 17 for `1.0` files and Unicode 18 for `2.0` files. For example,
`٣Ⅳ²` forms one numeric run or three segments with `individual_digits`.

`WhitespaceSplit` drops Unicode whitespace and keeps each remaining run.
`Whitespace` also splits between Unicode 16 word characters and symbols,
so `a_!?` becomes `a_` and `!?`.

### Decoders

ByteLevel, ByteFallback, Metaspace, WordPiece (## strip), CTC, Replace, Strip,
sequences of the above.

ByteLevel maps a vocabulary spelling to bytes only if every character is in
the byte alphabet. Otherwise the whole spelling is literal. A UTF-8 character
can span several tokens. At end of input, an unfinished prefix such as
`E2 97` produces one replacement character (`�`).

ByteFallback preserves complete characters and replaces each invalid byte,
as in [SentencePiece](https://github.com/google/sentencepiece/blob/v0.2.1/src/sentencepiece_processor.cc#L784-L808).
For example, `<0x41><0xFF>` produces `A�`. The
[Hugging Face batch decoder](https://github.com/huggingface/tokenizers/blob/v0.23.3/tokenizers/src/decoders/byte_fallback.rs#L22-L55)
invalidates the entire run and produces `��`. Preserving the valid prefix
lets the streaming API publish `A` immediately. Both byte decoders retain
at most three bytes of an unfinished character.

### Post-processing

Template-based special token insertion (BOS, EOS, CLS, SEP) with
HuggingFace-compatible template pair support and type ID assignment.

### Format Loaders

The **[Hugging Face loader](format/huggingface/tokenizer_json.h)** accepts
[`tokenizer.json` versions `1.0` and `2.0`](https://huggingface.co/docs/tokenizers/v1.0.0/en/guides/tokenizer-json).
An omitted version means `1.0`. Both formats build the same native pipeline
directly from the file. The caller controls padding and truncation. The
loader leaves the file's batch defaults unapplied.

For example, a legacy ByteLevel pre-tokenizer can express three operations.
In `2.0` these are a `PrefixSpace` piece normalizer, a `Split` with the
GPT-2 regex, and `byte_level: true` on the BPE model. Metaspace has a
piece normalizer and an optional split before its replacement character.
Templates can inline lists of token IDs. WordPiece's
`max_input_chars_per_word: null` removes the word length limit without
reserving a per-character array in each stream.

`role_to_token` resolves `bos_token`, `eos_token`, `pad_token`,
`sep_token`, `cls_token`, `mask_token`, and `unk_token` by spelling.
The model separately selects the ID it emits for unknown input. An added
token's `special` flag controls visibility when skipping special tokens.
The loader preserves `control` independently.

Both ordinary and special added tokens can be literals. The loader indexes
each spelling before or after normalization as requested. Each index covers
every possible first byte and shares common prefixes in a compressed radix
tree. An open input window can borrow a viable spelling from the index while
waiting for enough bytes to choose the longest match. Each matching spelling
can contain up to 255 bytes after any normalization. If the winning entry has
no longer extension, word constraint, or whitespace stripping, adjacent copies
can share one match decision. The encoder checks their bytes in place and
emits as many IDs as fit in the current output.

`single_word` requires a non-word neighbor or the end of the span on
each side. For example, `cat` matches in `(cat)` but not in `_cat`,
`cats`, or `caté`. A raw token ends the current normalized span.
Feed boundaries and output capacity never end a span.

`lstrip` and `rstrip` absorb adjacent Unicode whitespace when a token
matches. For example, with all three flags set, `!  cat  !` leaves no
spaces around the token, while `!  cats` keeps both spaces. A split
input stream can leave a run undecided until the next spelling and its
right neighbor arrive. The encoder uses the existing transform workspace
to retain any consumed bytes it might need to replay. As with a long
segment, exhausting that space requires the caller's workspace allocator.

Schema `1.0` uses the Unicode 16 word class and skips the entire longest
spelling if its word check fails. Schema `2.0` can find a later match
inside that spelling. Its word class combines Unicode 18 Alphabetic with
Unicode 8 marks, decimal digits, and connector punctuation, plus the two
join controls. If two tokens normalize to the same spelling, the first
declaration wins. In `1.0`, a spelling may begin in whitespace already
claimed by the preceding token's `rstrip`. In `2.0` the next search
begins after that whitespace.

The **[tiktoken loader](format/tiktoken/tiktoken.h)** reads the BPE vocabulary
format used by GPT-4, GPT-4o, GPT-3, and Codex models. A `.tiktoken` file
contains only base64-encoded byte strings and integer ranks. To reconstruct
the merge pair for a multi-byte token at rank R, the loader splits it into
bytes and applies merges of rank less than R until two parts remain.
Predefined configs supply the regex pattern and special tokens for encodings
such as cl100k_base, o200k_base, r50k_base, and p50k_base.
Look up the config with `iree_tokenizer_tiktoken_config_by_name` or
supply your own pattern and reserved spellings.

#### Explicit BPE merge priorities

The standard Hugging Face `merges` list assigns a different rank to each
entry, starting at zero. Some BPE models, including SentencePiece models,
use the score of the resulting piece. When scores tie, the leftmost
eligible pair wins. A fixed ordering of two overlapping rules cannot
reproduce this choice in both directions.

To export these priorities to IREE, declare `"type": "BPE"` and use
`ranked_merges` in place of `merges`. This is an IREE extension to
`tokenizer.json`. Readers that require the standard list will reject it.

```json
{
  "model": {
    "type": "BPE",
    "vocab": {"a": 0, "b": 1, "ab": 2, "ba": 3},
    "ranked_merges": [["a", "b", 0], ["b", "a", 0]]
  }
}
```

Here `aba` produces `[2, 0]` and `bab` produces `[3, 1]` in either
order of the two rules. Each triple gives the left spelling, right spelling,
and an integer rank from 0 to 4294967294. Lower ranks win. Each pair may
appear once, and both spellings and their concatenation must belong to
`vocab`. Positions and competing pairs are reconsidered after every merge.

For score-based BPE, sort the distinct piece scores from highest to lowest
and number them starting at zero. Emit every eligible pair with the rank
of its result, including all eligible ways to form the same piece. Keep
the original token IDs and the model's normalization, segmentation, and
special token configuration. Leave `ignore_merges` off for greedy BPE.
The C vocabulary builder accepts the same priorities via
`iree_tokenizer_vocab_builder_add_merge_with_rank`.

### Offset Tracking

Model-level spans refer to logical bytes in the transform buffer. The
pipeline accepts storage for a run-length offset map but does not populate
it. For example, if a normalizer prepends `#` to `a`, the model can report
`[1, 2)` for `a` even though the input has only one byte.

Template tokens and normalized added tokens receive empty spans. A raw
added token leaves its offset slot untouched and its spelling is absent
from the transform buffer. Initialize the offset array before requesting
spans. In the ByteLevel example `x<|endoftext|>y`, the model sees `x`
and `y` at `[0, 1)` and `[1, 2)`. The correct IDs alone cannot tell a
caller where to highlight those tokens in the source.

To locate **raw added tokens** such as media placeholders, install
`iree_tokenizer_encode_state_observe_raw_tokens` before feeding the stream.
The callback reports the original spelling's byte offset and the position
of its emitted ID. Adjacent copies can arrive together. In the example
above, the callback locates `<|endoftext|>` at byte 1 even when a feed ends
inside its spelling. It needs no offset array and leaves tokenization
unchanged.

### Regex Engine

The regex compiler serves Hugging Face Split and Replace as well as custom
tiktoken patterns. It builds a deterministic finite automaton (DFA) once
during loading. Streaming execution has no external regex library dependency.

Each pattern has a 5,000-state DFA limit and a 32 MiB compilation budget.
The compiler checks how large nested repeats would become before expanding
them. It also counts allocation requests for temporary arena blocks and
the finished table together. Exceeding either limit fails the import with
`RESOURCE_EXHAUSTED`. A valid pattern near the byte limit can fit on one
architecture and exceed it on another. These limits apply at load time
and do not restrict the number of characters a pattern like `a+` can match.

Version `2.0` patterns identify their syntax with `fancy_regex` or `oniguruma`.
Both use the supported DFA subset, including absolute anchors `\A` and
`\z`. The loader rejects constructs such as Oniguruma line anchors
(`^` and `$`), Unicode `\w` and `\d`, and lazy or possessive repetition.
Case-insensitive groups fold ASCII letters.

## Directory Layout

```
tokenizer/
  tokenizer.h/c          Core API, construction, and encode state
  decode.c               Decode execution and streaming state
  decode_table.h/c       Predecoded vocabulary and first-token forms
  types.h                Shared types (token_id_t, offset_t, etc.)
  model.h/c              Model vtable interface
  normalizer.h/c         Normalizer vtable interface
  segmenter.h/c          Segmenter vtable interface
  decoder.h/c            Decoder vtable interface
  postprocessor.h/c      Template-based special token insertion
  special_tokens.h/c     Added token matching (pre/post normalization)

  model/                 Tokenization algorithms
    bpe.h/c              BPE with priority-queue merge
    word_level.h/c       WordLevel whole-segment lookup
    wordpiece.h/c        WordPiece greedy longest-match
    unigram.h/c          Unigram (Viterbi) model

  normalizer/            Codepoint transforms
    unicode.c, lowercase.c, strip.c, strip_accents.c,
    bert.c, precompiled.c, prepend.c, replace.c, regex_replace.c,
    sequence.c, passthrough.c

  segmenter/             Pre-tokenization (word boundaries)
    character.c (BERT, digits, punctuation), whitespace.c, metaspace.c,
    split.c, sequence.c, passthrough.c

  decoder/               Token-to-text transforms
    byte_level.c, byte_fallback.c, metaspace.c, wordpiece.c,
    ctc.c, replace.c, strip.c, sequence.c, join.c

  vocab/                 Vocabulary management
    vocab.h/c            Vocab lookup (id->string, string->id)
    vocab_builder.h/c    Incremental vocab construction
    vocab_hash.h/c       String-to-ID hash table
    vocab_merge_hash.h/c BPE merge pair hash table
    vocab_trie.h/c       Trie for longest-prefix matching

  regex/                 Self-contained regex engine
    compile.h/c          Pattern -> NFA -> DFA compilation
    exec.h/c             DFA execution
    internal/            Lexer, parser, NFA, DFA internals

  format/                Format loaders (tokenizer core is format-agnostic)
    huggingface/         HuggingFace tokenizer.json loader
      tokenizer_json.h/c   Top-level JSON parser
      model_json.h/c       BPE, WordLevel, WordPiece, and Unigram JSON
      normalizer_json.h/c  Normalizer chain JSON
      segmenter_json.h/c   Pre-tokenizer JSON
      decoder_json.h/c     Decoder chain JSON
      added_tokens_json.h/c  Special token JSON
      postprocessor_json.h/c Post-processor template JSON
    tiktoken/            OpenAI tiktoken .tiktoken loader
      tiktoken.h/c         Parser, vocab/merge reconstruction, assembly

  tools/                 Benchmarks and test infrastructure
    comprehensive_benchmark.cc  Google Benchmark suite
    iree-tokenize-main.cc       Streaming and batch C API driver for reference checks
    huggingface_smoketest.py    Correctness tests against HuggingFace
    tiktoken_smoketest.py       Correctness tests against tiktoken

  testing/               Test utilities
    scoped_resource.h    RAII wrappers for test cleanup
```

The `format/` directory contains only loaders: they parse a specific file
format and populate the tokenizer builder. The core tokenizer has no knowledge
of any file format. Future formats (SentencePiece protobuf, a custom mmap
format for zero-copy loading) would be additional subdirectories under
`format/`.

## Quick Start

Run an encode and a decode using the small checked-in ByteLevel model.
The test driver reads one JSON string, pair of strings, or token ID array per
line.

```sh
build_tools/bin/iree-bazel-build --config=asan //runtime/src/iree/tokenizer/tools:iree-tokenize
tokenize=bazel-bin/runtime/src/iree/tokenizer/tools/iree-tokenize
printf '%s\n' '"hello world"' '[98,105,110]' | "$tokenize" \
  --tokenizer=runtime/src/iree/tokenizer/testdata/bpe_bytelevel_minimal.json
```

```text
[98,105,110]
"hello world"
```

### One-shot encode and decode

Both loaders borrow the model bytes for the duration of the call. A service
can load once and share the immutable tokenizer across requests. This example
loads a model and processes one short input.

```c
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/format/tiktoken/tiktoken.h"
#include "iree/tokenizer/tokenizer.h"

iree_status_t round_trip(iree_string_view_t model_data,
                         iree_mutable_string_view_t text,
                         iree_host_size_t* out_text_length) {
  *out_text_length = 0;
  iree_allocator_t allocator = iree_allocator_system();
  iree_tokenizer_t* tokenizer = NULL;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_from_huggingface_json(model_data, allocator, &tokenizer));

  iree_tokenizer_token_id_t tokens[64];
  iree_host_size_t count = 0;
  iree_status_t status = iree_tokenizer_encode(
      tokenizer, IREE_SV("hello world"), IREE_TOKENIZER_ENCODE_FLAG_NONE,
      iree_tokenizer_make_token_output(tokens, NULL, NULL,
                                       IREE_ARRAYSIZE(tokens)),
      allocator, &count);
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_decode(
        tokenizer, iree_tokenizer_make_token_id_list(tokens, count),
        IREE_TOKENIZER_DECODE_FLAG_NONE, text, allocator, out_text_length);
  }
  iree_tokenizer_free(tokenizer);
  return status;
}
```

For `cl100k_base.tiktoken`, replace the JSON load above with this call.

```c
IREE_RETURN_IF_ERROR(iree_tokenizer_from_tiktoken(
    model_data, iree_tokenizer_tiktoken_config_cl100k_base(), allocator,
    &tokenizer));
```

Use the returned length. Decoded text is not NUL-terminated, and normalization
may have changed it. If the output is too small, the one-shot API returns
`IREE_STATUS_RESOURCE_EXHAUSTED`. Retry the whole request with a larger
destination. The batch APIs reuse scratch for independent requests and
batch encoding also accepts a pair of sequences.

Three independent choices affect special tokens.

| Operation | C flag | Driver option |
| --- | --- | --- |
| Insert template tokens during encoding | `IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS` | `--special=true` |
| Treat added spellings in the input as ordinary text | `IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING` | `--match_special=false` |
| Omit special IDs from decoded text | `IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS` | `--decode_special=false` |

For example, disabling template insertion still lets `<|endoftext|>` in
the input match its reserved ID.

To see how a template separates two inputs, request byte spans and type IDs.

```sh
printf '%s\n' '["world","🌹"]' | "$tokenize" \
  --tokenizer=runtime/src/iree/tokenizer/testdata/wordpiece_bert_pair_minimal.json \
  --offsets --type_ids
```

```json
{"ids":[101,2088,102,100,102],"offsets":[[0,0],[0,5],[0,0],[0,4],[0,0]],"type_ids":[0,0,0,1,1]}
```

Positions restart at byte zero for the second sequence. Its unknown token
(`100`) covers all four bytes of the emoji. The inserted tokens have empty
spans. Passing `["world",""]` still selects the pair template.

### Streaming Encode

Each stream borrows its tokenizer, storage and workspace allocator until
deinitialization. State storage must be aligned to `iree_max_align_t`.
For repeated requests, reset the encoder to reuse its allocated workspace.

The application supplies `read_more` and `publish_tokens`. Each read keeps
the unconsumed bytes in `chunk` and appends new bytes or signals end of input.
For example, if a read ends with the first byte of `é` and the encoder
consumes nothing, the next read must offer both bytes. The consumer copies
or processes the IDs before returning.

```c
iree_status_t read_more(iree_string_view_t* chunk, bool* eof);
iree_status_t publish_tokens(iree_tokenizer_token_id_list_t tokens);

iree_status_t encode_stream(const iree_tokenizer_t* tokenizer,
                            iree_allocator_t allocator) {
  // Size the initial transform buffer for 4 KiB reads.
  iree_host_size_t state_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size));
  iree_host_size_t buffer_size =
      iree_tokenizer_transform_buffer_recommended_size(4096);
  void* storage = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(allocator, state_size, &storage));
  void* buffer = NULL;
  iree_status_t status = iree_allocator_malloc(allocator, buffer_size, &buffer);
  iree_tokenizer_encode_state_t* state = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_encode_state_initialize(
        tokenizer, iree_make_byte_span(storage, state_size),
        iree_make_byte_span(buffer, buffer_size),
        iree_tokenizer_offset_run_list_empty(),
        IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START, allocator, &state);
  }

  iree_tokenizer_token_id_t ids[64];
  iree_tokenizer_token_output_t output =
      iree_tokenizer_make_token_output(ids, NULL, NULL, IREE_ARRAYSIZE(ids));
  iree_string_view_t chunk = iree_string_view_empty();
  bool eof = false;
  while (iree_status_is_ok(status) && !eof) {
    status = read_more(&chunk, &eof);
    while (iree_status_is_ok(status) && chunk.size) {
      iree_host_size_t consumed = 0, written = 0;
      status = iree_tokenizer_encode_state_feed(state, chunk, output, &consumed,
                                                &written);
      if (!iree_status_is_ok(status)) {
        break;
      }
      // With fresh output space, no progress means we need more input.
      if (!consumed && !written) {
        break;
      }
      chunk = iree_string_view_remove_prefix(chunk, consumed);
      if (written) {
        status =
            publish_tokens(iree_tokenizer_make_token_id_list(ids, written));
      }
    }
  }
  if (iree_status_is_ok(status) && chunk.size) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "incomplete input");
  }

  // Finish even an empty stream. A single final segment can fill many spans.
  if (iree_status_is_ok(status)) {
    do {
      iree_host_size_t written = 0;
      status = iree_tokenizer_encode_state_finalize(state, output, &written);
      if (iree_status_is_ok(status) && written) {
        status =
            publish_tokens(iree_tokenizer_make_token_id_list(ids, written));
      }
    } while (iree_status_is_ok(status) &&
             iree_tokenizer_encode_state_has_pending(state));
  }
  iree_tokenizer_encode_state_deinitialize(state);
  iree_allocator_free(allocator, buffer);
  iree_allocator_free(allocator, storage);
  return status;
}
```

### Streaming Decode (Token-at-a-Time)

Here `next_token` supplies one committed ID or signals end of input.
Keep the current ID until the decoder accepts it. An accepted ID can
produce zero bytes, and earlier IDs can produce bytes while the current
one remains unconsumed. `publish_text` must process or copy its span
before the next call reuses the buffer.

```c
iree_status_t next_token(iree_tokenizer_token_id_t* id, bool* eof);
iree_status_t publish_text(iree_string_view_t text);

iree_status_t decode_stream(const iree_tokenizer_t* tokenizer,
                            iree_allocator_t allocator) {
  iree_host_size_t state_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_decode_state_calculate_size(tokenizer, &state_size));
  void* storage = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(allocator, state_size, &storage));
  iree_tokenizer_decode_state_t* state = NULL;
  iree_status_t status = iree_tokenizer_decode_state_initialize(
      tokenizer, IREE_TOKENIZER_DECODE_FLAG_NONE,
      iree_make_byte_span(storage, state_size), &state);
  iree_host_size_t capacity = IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE;
  void* buffer = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(allocator, capacity, &buffer);
  }

  bool eof = false;
  while (iree_status_is_ok(status) && !eof) {
    iree_tokenizer_token_id_t id;
    status = next_token(&id, &eof);
    bool done = false;
    while (iree_status_is_ok(status) && !done) {
      iree_mutable_string_view_t output =
          iree_make_mutable_string_view((char*)buffer, capacity);
      iree_host_size_t consumed = 0, written = 0;
      if (!eof) {
        status = iree_tokenizer_decode_state_feed(
            state, iree_tokenizer_make_token_id_list(&id, 1), output, &consumed,
            &written);
        done = consumed != 0;
      } else {
        status = iree_tokenizer_decode_state_finalize(state, output, &written);
        done = iree_status_is_ok(status);
        if (iree_status_is_resource_exhausted(status)) {
          // The counted prefix is valid. Publish it and resume finalization.
          iree_status_free(status);
          status = iree_ok_status();
        }
      }
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (written) {
        status = publish_text(iree_make_string_view(output.data, written));
      } else if (!done) {
        // A single token or pending suffix may need more contiguous space.
        if (!iree_host_size_checked_mul(capacity, 2, &capacity)) {
          status = iree_make_status(IREE_STATUS_OUT_OF_RANGE, "text too large");
          break;
        }
        status = iree_allocator_realloc(allocator, capacity, &buffer);
      }
    }
  }
  iree_tokenizer_decode_state_deinitialize(state);
  iree_allocator_free(allocator, buffer);
  iree_allocator_free(allocator, storage);
  return status;
}
```

See also Loom's [prompt encoder](../../../../loom/src/loom/runtime/program/input.c)
and [response decoder](../../../../loom/src/loom/serve/service/text/decoder.c).
The [test driver](tools/iree-tokenize-main.cc) feeds a whole input span and
uses the same progress and finalization rules.

## Reference checks and fuzzing

Ordinary tests use local fixtures. Optional live comparisons use the driver
from the quick start and may download models and Python reference libraries.

```sh
uv run runtime/src/iree/tokenizer/tools/huggingface_smoketest.py \
  --iree-tokenize="$tokenize" --model=google-t5/t5-small \
  --save-tokenizers=/tmp/tokenizer-cache
uv run runtime/src/iree/tokenizer/tools/tiktoken_smoketest.py \
  --iree-tokenize="$tokenize" --encoding=r50k_base \
  --tokenizer-cache=/tmp/tokenizer-cache
```

To replay the [corpus](tools/testdata/tokenizer_corpus.json) offline, run
the same scripts with `python3` and `--mode=ci --tokenizer-cache=DIR`,
omitting `--save-tokenizers`. This needs only the standard library and
the local files (`google-t5_t5-small.json` and `r50k_base.tiktoken` above).
Both runners accept `input` with `golden_ids` or `decode_ids` with
`golden_text`. Set `skip_special_tokens` to false to check visible markers.

### Pinned comparisons

Replace `--model` or `--encoding` in the commands above with `--pinned`
to run the selected BPE, WordPiece, Unigram, and WordLevel pipelines.
The corpus records repository commits and file paths for the Hugging Face
models, SHA-256 digests for both formats, and reference package versions.
The runners check these pins whenever a listed model is used, including
when reading from a cache. Live mode checks the installed reference version.
Only tokenizer files are needed.

Use `--pinned --encoding=r50k_base --cross-validate` to check the same
requests with the ranked vocabulary and GPT-2 JSON. A pinned run requires
both files to have pins. `--json-output=PATH` records the pins, token counts,
and both outputs on failure. Mismatch counts are per output field and may
overlap.

An encode case can include `text_pair`, `golden_offsets`, and
`golden_type_ids`. In Hugging Face cases `add_special_tokens` controls
the template and `match_special_tokens` controls literal matching. Setting
the latter to false suppresses all added tokens in IREE. The Hugging Face
reference still matches ordinary added tokens such as Qwen's `<think>`.
The ranked vocabulary cases have no template, so `add_special_tokens`
also serves as their default matching policy.

Use `--offsets` in live mode to compare source spans on **every** encode.
Hugging Face character positions are converted to UTF-8 bytes separately
for each input. Pieces of one character can share a span. Tiktoken splits
the original bytes and can put a boundary inside a character. The driver
reports IREE's transformed positions directly and uses `null` for an
unwritten slot. Length-changing normalization and added tokens can therefore
fail a source-span comparison even when every ID matches. Offline runs with
`--offsets` require a saved span for every token.

### Comparing Hugging Face file versions

The opt-in `--upgrade` check loads each pinned file with Hugging Face
`tokenizers==1.0.0`, saves its official `2.0` conversion, and runs both
files through IREE against the same reference. It checks IDs, requested
type IDs, and text. This reference does not expose source spans, so the
check omits saved offsets and leaves the corpus unchanged.
Both comparisons use the newer reference's Unicode assignments. A difference
confined to the original file can be checked against the older reference
by running the same inputs without `--upgrade`.

```sh
tools=runtime/src/iree/tokenizer/tools
uv run --no-project --with tokenizers==1.0.0 python "$tools/huggingface_smoketest.py" \
  --pinned --upgrade --decode-outputs --iree-tokenize="$tokenize" \
  --save-tokenizers=/tmp/tokenizer-pairs --json-output=/tmp/pairs.json
```

Add `--tokenizer-cache=DIR` to read originals from a separate directory,
or `--fuzz` to generate inputs. The report pins both files. Converted
files have an `@2.0` suffix. To reduce a mismatch with the same reference,
run `uv run --no-project --with tokenizers==1.0.0 python "$tools/minimize.py"`
with the arguments below and `--tokenizer-cache=/tmp/tokenizer-pairs`.
Offline replay needs only the file that failed.

### Generated inputs

In live mode, `--decode-outputs` feeds each reference encoding to both
decoders twice, with special tokens hidden and visible. An encoder mismatch
still fails the run, and both decoders see identical input IDs. This covers
saved and generated texts without storing two more goldens per encode.

Both runners accept `--fuzz`. In addition to text and added-token
boundaries, `mixed_text` combines spellings, Unicode edge cases, and
matching policies. Hugging Face inputs include pairs, with template
insertion when the reference has tokens to add. `decode_ids` samples
ordinary IDs, byte fragments, and markers from the actual vocabulary.
It checks each sequence with markers both visible and hidden. These
sequences can end a byte run mid-character.

For repeated checks, use a fresh process and report per seed. This
example compares up to 48 inputs per generator and model in each round.
`--fuzz-generators mixed_text decode_ids` selects just the two families
above. Add `--decode-outputs` to check the reference encodings as well.

```sh
tools=runtime/src/iree/tokenizer/tools
reports=$(mktemp -d)
failed=0
for seed in 42 43 44; do
  for runner in huggingface tiktoken; do
    uv run "$tools/${runner}_smoketest.py" --pinned --fuzz \
      --iree-tokenize="$tokenize" --tokenizer-cache=/tmp/tokenizer-cache \
      --fuzz-seed="$seed" --fuzz-limit=48 \
      --json-output="$reports/$runner-$seed.json" || failed=1
  done
done
test "$failed" -eq 0
```

Each completed model reports comparison and token counts. With
`--json-output`, the console shows the first mismatch per model and
the report keeps them all. Missing replies, process failures, and
timeouts fail the run separately from mismatches. The Hugging Face
option `--fuzz-add-failures` appends unfiltered cases and requires a
working copy supplied with `--corpus=PATH`.

### Reducing a mismatch

Run either reference check with `--pinned --json-output=/tmp/report.json`.
Choose a model and failure name from the report. For a Hugging Face model,

```sh
tools=runtime/src/iree/tokenizer/tools
uv run "$tools/minimize.py" /tmp/report.json /tmp/replay.json \
  --iree-tokenize="$tokenize" --tokenizer-cache=/tmp/tokenizer-cache \
  --model="$model" --case="$case"
python3 "$tools/huggingface_smoketest.py" --pinned --mode=ci \
  --iree-tokenize="$tokenize" --tokenizer-cache=/tmp/tokenizer-cache \
  --corpus=/tmp/replay.json
```

For ranked vocabularies, use `tiktoken_smoketest.py` for replay. The
reducer checks the file digests and live reference version. It deletes
Unicode characters or token IDs while preserving the failing columns and
their first differing value, relative offset error, or unwritten slot. It
stops at a single-deletion minimum or the `--budget` limit. Both the
original and the reduced request must reproduce alone. The new file contains
one case with fresh goldens and the pins needed for offline replay.

Matching symptoms can have different causes. Check the original and the
reduced example against the fix, then keep the smallest regression at the
component that owns the behavior.

### Native fuzzing

The native [libFuzzer targets](BUILD.bazel) exercise individual components
and complete pipelines without downloads. To build them all, run
`build_tools/bin/iree-bazel-fuzz --compile-only //runtime/src/iree/tokenizer/...`.
The six integration targets build a small byte vocabulary by default.
[Their setup](testing/fuzzing_util.h) also accepts a model file and
optional offset tracking. For example, on a fuzzing host,

```sh
IREE_TOKENIZER_FUZZ_TOKENIZER_JSON=/tmp/tokenizer-cache/r50k_base.tiktoken \
IREE_TOKENIZER_FUZZ_TRACK_OFFSETS=1 \
build_tools/bin/iree-bazel-fuzz --mutation-time=5 \
  //runtime/src/iree/tokenizer:tokenizer_roundtrip_fuzz
```

The [round-trip target](tokenizer_roundtrip_fuzz.cc) compares one-shot
and streaming token IDs, type IDs, optional spans, and decoded bytes.
Two control bytes before the UTF-8 input select the policies, reset,
input chunk size, initial transform buffer size, and output credit. For example,
the bytes `89 00` in hex exercise a reset with template insertion,
an 8-byte starting buffer, one-byte input chunks, and zero then one
output slot. The final count excludes mutations rejected as invalid
UTF-8. The other integration targets also exercise malformed input.

The [decode target](tokenizer_decode_fuzz.cc) compares every streamed byte
against the one-shot decode of independently supplied IDs, with special
tokens both visible and hidden. Its input is a list of little-endian
32-bit IDs. An optional trailing byte selects the chunk size (upper five
bits plus one) and output space (lower three bits plus one). A second byte
can enable empty feeds and zero initial output space (bit 0, on by default)
or reduce each unsigned word modulo the vocabulary capacity (bit 1, off
by default). With the built-in vocabulary, IDs 264 and 265 form `◀o`.
Three bytes of output space split that text in the middle of the second ID.

The launcher stores the corpus and crash artifacts under the user's cache
directory or `IREE_FUZZ_CACHE`. Keep the model digest, environment, and
build revision with an artifact. With the same settings, replay and
minimize a failing schedule on a fuzzing host.

```sh
target=//runtime/src/iree/tokenizer:tokenizer_roundtrip_fuzz
build_tools/bin/iree-bazel-run --config=fuzzer "$target" -- "$artifact"
build_tools/bin/iree-bazel-run --config=fuzzer "$target" -- \
  -minimize_crash=1 -runs=1000 -exact_artifact_path=/tmp/reduced "$artifact"
```
