// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Regex-to-DFA compiler for tokenizer pre-tokenization patterns.
//
// This compiler transforms regex patterns (like those used in GPT-2, Llama 3,
// and Qwen2 tokenizers) into the binary DFA format defined in exec.h. The
// compilation follows a classic pipeline:
//
//   Pattern string → Lexer → Parser → AST → NFA → DFA → Binary
//
// Supported pattern syntax:
//   - UTF-8 literals, including U+0000 and four-digit \uXXXX escapes
//   - Any character: .
//   - Character classes: [abc], [a-z], [^abc]
//   - Escapes: \r, \n, \t, \f, \v, \a, \e, \0, \\, \[, etc.
//   - Shorthand classes: \d, \D, \w, \W, \s, \S
//   - Unicode categories: \p{L}, \p{N}, \p{P}, \p{M}, \p{S}, \p{Z}, \p{C}
//     Bracketed subcategories like [\p{Lu}] map to their general category.
//     Standalone subcategories are unsupported.
//   - Quantifiers: *, +, ?, {n}, {n,}, {n,m}
//   - Alternation: a|b|c
//   - Grouping: (...), (?:...)
//   - ASCII case folding: (?i:...)
//   - Anchors: ^, $
//   - Negative lookahead: (?!x), (?!\S) (restrictions below)
//
// Negative Lookahead Restrictions:
//   - Must end its branch. A following $ is allowed. At the end of a
//     repeated group, the condition also guards the next iteration.
//   - Paths reaching the same DFA row may require one distinct test.
//   - Supports: single ASCII literal, shorthand class (\s, \S, \d, etc.)
//   - A standalone greedy run (?:E)+(?!E) also compiles when E is a finite
//     sequence of ASCII literals and bounded repeats with a fixed positive
//     count of its final byte, ignoring ASCII case. The repeated and asserted
//     terms, bounds, and flags must agree. No runtime lookahead is emitted.
//   - Other compound conditions, including classes, are unsupported.
//   Valid:   (?:\r?\n)+(?!\r?\n) - a maximal run of LF or CRLF
//   Valid:   \s+(?!\S)     - whitespace not followed by non-whitespace
//   Valid:   word(?!s)     - "word" not followed by "s"
//   Invalid: a(?!b)c       - lookahead in middle of pattern
//   Invalid: a(?![bc])     - character class in lookahead
//
// NOT Supported (rare, complex, breaks DFA properties):
//   - Backreferences: \1, \2 (requires backtracking)
//   - Positive lookahead: (?=...) (complex state machine)
//   - Lookbehind: (?<=...), (?<!...) (requires backward scan)
//   - Negated Unicode: \P{...} (use [^\p{...}] instead)
//
// Compile and load a pattern once, then reuse its read-only DFA.
//
//   iree_allocator_t allocator = iree_allocator_system();
//   iree_tokenizer_regex_dfa_t dfa;
//   uint8_t* storage = NULL;
//   IREE_RETURN_IF_ERROR(iree_tokenizer_regex_compile_and_load(
//       iree_make_cstring_view("\\s+(?!\\S)|\\s+"),
//       IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_NONE, allocator, &dfa,
//       &storage, /*out_error=*/NULL));
//   // Use dfa...
//   iree_allocator_free(allocator, storage);

#ifndef IREE_TOKENIZER_UTIL_REGEX_COMPILE_H_
#define IREE_TOKENIZER_UTIL_REGEX_COMPILE_H_

#include "iree/base/api.h"
#include "iree/tokenizer/regex/exec.h"
#include "iree/tokenizer/regex/flags.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Compilation Errors
//===----------------------------------------------------------------------===//

// Detailed error information from compilation.
// Provides position information for error reporting/highlighting.
typedef struct iree_tokenizer_regex_compile_error_t {
  // Byte offset in the pattern (0 if the failure has no source location).
  iree_host_size_t position;
  // Span of problematic text (0 if unknown).
  iree_host_size_t length;
  // Non-empty static message on failure, NULL on success.
  const char* message;
} iree_tokenizer_regex_compile_error_t;

//===----------------------------------------------------------------------===//
// Compilation API
//===----------------------------------------------------------------------===//

// Compiles a regex pattern to binary DFA format.
//
// |pattern| is a complete UTF-8 pattern. A zero byte denotes U+0000.
// |flags| controls compilation behavior.
// |allocator| backs both the temporary arena and the output buffer.
// |out_dfa_data| receives the binary DFA data.
// |out_dfa_size| receives the size of the binary data.
// |out_error| receives error details on failure (optional, may be NULL).
//
// Each call allows up to 32 MiB of allocation requests and 5,000 DFA states.
// The compiler checks repeat expansion before building the intermediate graph
// and charges actual arena blocks and the final table against the byte budget.
// These limits apply to compilation, regardless of the length of input text.
//
// On success, release |out_dfa_data| with iree_allocator_free and the same
// |allocator|. On failure the output pointer is NULL and the size is zero.
// Syntax errors return IREE_STATUS_INVALID_ARGUMENT. Unsupported lookahead
// can return IREE_STATUS_UNIMPLEMENTED. Exceeding a construction limit
// returns IREE_STATUS_RESOURCE_EXHAUSTED.
iree_status_t iree_tokenizer_regex_compile(
    iree_string_view_t pattern, iree_tokenizer_regex_compile_flags_t flags,
    iree_allocator_t allocator, uint8_t** out_dfa_data,
    iree_host_size_t* out_dfa_size,
    iree_tokenizer_regex_compile_error_t* out_error);

// Compiles a regex and returns a view of the tables as they are serialized.
// The compiler establishes the same invariants that
// iree_tokenizer_regex_dfa_load checks when admitting an external binary.
//
// |pattern| is the regex pattern to compile.
// |flags| controls compilation behavior.
// |allocator| backs both the temporary arena and the DFA storage.
// |out_dfa| receives the loaded DFA handle.
// |out_dfa_storage| receives the underlying binary data (for cleanup).
// |out_error| receives error details on failure (optional, may be NULL).
//
// On success, |out_dfa| borrows |out_dfa_storage|. Free it with
// iree_allocator_free and |allocator| after the last use of |out_dfa|.
// Compilation limits and diagnostics match iree_tokenizer_regex_compile.
// On failure |out_dfa| is empty and |out_dfa_storage| is NULL.
iree_status_t iree_tokenizer_regex_compile_and_load(
    iree_string_view_t pattern, iree_tokenizer_regex_compile_flags_t flags,
    iree_allocator_t allocator, iree_tokenizer_regex_dfa_t* out_dfa,
    uint8_t** out_dfa_storage, iree_tokenizer_regex_compile_error_t* out_error);

// Combines the first of several consecutive isolated splits with a later
// split. Each split operates independently on every match and gap from the
// preceding split. On success, replace patterns[*out_partner] with the new
// matcher and remove patterns[0]. Intervening splits keep their order.
//
// Returns OK with *out_partner = 0 and empty outputs if equivalence cannot
// be proved or the combined table would exceed the compiler's limits. The
// inputs remain borrowed. The result has the same ownership as the output
// of iree_tokenizer_regex_compile_and_load.
iree_status_t iree_tokenizer_regex_try_combine_isolated(
    const iree_tokenizer_regex_dfa_t* const* patterns,
    iree_host_size_t pattern_count, iree_allocator_t allocator,
    iree_host_size_t* out_partner, iree_tokenizer_regex_dfa_t* out_dfa,
    uint8_t** out_dfa_storage);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_UTIL_REGEX_COMPILE_H_
