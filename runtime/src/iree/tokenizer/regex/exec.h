// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// DFA regex executor for tokenizer pre-tokenization.
//
// This is the minimal runtime component of the regex engine. It executes
// pre-compiled DFAs to find pattern matches in UTF-8 text. The executor is
// designed for streaming operation with O(1) state and zero heap allocation.
//
// Architecture:
//   The regex system is split into two libraries:
//   1. Executor (regex/exec.h) - Minimal runtime for executing pre-compiled DFA
//   2. Compiler (regex/compile.h) - Pattern string to DFA compilation
//
//   This separation allows embedding minimal runtime code when DFAs are
//   pre-compiled at build time, while still supporting on-demand compilation
//   from JSON tokenizer configs at runtime when needed.
//
// Supported Features:
//   - Literals: a, ab, abc
//   - Any character: .
//   - Character classes: [abc], [a-z], [^abc]
//   - Escapes: \r, \n, \t, \f, \v, \a, \e, \0, \\, \[, etc.
//   - Shorthand classes: \d, \D, \w, \W, \s, \S
//   - Unicode categories: \p{L}, \p{N}, \p{P}, \p{M}, \p{S}, \p{Z}, \p{C}
//   - Quantifiers: *, +, ?, {n}, {n,}, {n,m}
//   - Alternation: a|b|c
//   - Grouping: (...), (?:...)
//   - Negative lookahead: (?!x), (?!\S) (end of branch, single char/shorthand)
//   - Anchors: ^, $
//
// Not supported (rare, would break DFA properties):
//   - Backreferences: \1, \2 (requires backtracking)
//   - Positive lookahead: (?=...) (complex state machine)
//   - Lookbehind: (?<=...), (?<!...) (requires backward scan)
//   - Named groups: (?P<name>...) (capture not needed)
//   - Atomic groups: (?>...) (backtracking construct)
//   - Recursion: (?R) (requires stack)
//   - Negated Unicode: \P{...} (use [^\p{...}] instead)
//
// Shorthand Class Semantics:
//   - \d = [0-9] (ASCII digits only, not Unicode Nd category)
//   - \D = [^0-9] (anything except ASCII digits)
//   - \w = [a-zA-Z0-9_] (ASCII word chars only, not Unicode letters/digits)
//   - \W = [^a-zA-Z0-9_] (anything except ASCII word chars)
//   - \s = Unicode White_Space (including ASCII whitespace)
//   - \S = non-whitespace (complement of \s)
//
//   Use \p{N} and [\p{L}\p{N}_] for Unicode-aware digit/word matching.
//
// Matching Semantics:
//   - Matches start as early as possible; alternatives are leftmost-longest
//     unless mixed lookahead branches carry explicit alternation priorities
//   - With branch priorities, the earliest viable branch wins and extends
//     greedily while that branch remains live
//   - Search mode: The executor finds matches anywhere in input (not anchored)
//   - After failed partial match, search advances one decoded character from
//   the start
//   - Example: Pattern "ab" on "aab" finds match at position 1
//
// Streaming:
//   Streaming mode uses an internal rewind buffer to handle cross-chunk
//   backtracking. When a partial match starts in chunk A and fails in chunk B,
//   the executor can backtrack properly using buffered bytes from chunk A.
//
//   Cross-chunk replay is bounded by the retained buffer. If required bytes
//   have already been discarded, execution returns IREE_STATUS_OUT_OF_RANGE.
//   Finalization can use a caller-retained suffix to avoid discarding input
//   that is still available. One-shot execution retains the complete view.
//
// Why DFA:
//   - Direct byte/category lookup with optional per-state Unicode intervals
//   - Streamable execution with checkpoint/resume support
//   - Pre-compilable to compact binary format
//   - Fixed-size streaming state with bounded cross-chunk replay storage
//
// API Organization:
//
//   Step function (inline, lowest level):
//     iree_tokenizer_regex_dfa_step() - single transition lookup
//
//   Streaming executor (core API):
//     iree_tokenizer_regex_exec_initialize() - initialize state
//     iree_tokenizer_regex_exec_feed() - process chunk, emit matches
//     iree_tokenizer_regex_exec_finalize() - flush pending match
//
//   Convenience wrappers:
//     iree_tokenizer_regex_exec() - full-text execution
//
// Thread Safety:
//   - DFA loading: Thread-safe (read-only on input).
//   - DFA execution: Thread-safe for same DFA with different state/text.
//     Multiple threads can execute the same DFA concurrently as long as each
//     has its own exec_state_t.

#ifndef IREE_TOKENIZER_UTIL_REGEX_EXEC_H_
#define IREE_TOKENIZER_UTIL_REGEX_EXEC_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Binary Format Constants
//===----------------------------------------------------------------------===//

// Magic number for DFA binary format: "ITDF" (IREE Tokenizer DFA).
#define IREE_TOKENIZER_UTIL_REGEX_DFA_MAGIC                         \
  (((uint32_t)'I') | ((uint32_t)'T' << 8) | ((uint32_t)'D' << 16) | \
   ((uint32_t)'F' << 24))

// The compiler and loader use a single table format. The base address must
// be four-byte aligned for the zero-copy view.
#define IREE_TOKENIZER_UTIL_REGEX_DFA_VERSION 3

// Sentinel value for "no transition" in the transition table.
#define IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION 0xFFFFu

// Size of the rewind buffer for streaming backtracking.
// This determines how many bytes can be buffered for cross-chunk backtracking.
// Patterns requiring more backtracking than this will return OUT_OF_RANGE.
#define IREE_TOKENIZER_UTIL_REGEX_REWIND_BUFFER_SIZE 256

//===----------------------------------------------------------------------===//
// Unicode Pseudo-Bytes
//===----------------------------------------------------------------------===//

// Each row contains 128 ASCII columns followed by eight category columns.
// The latter use "pseudo-bytes" 0x80-0x87, all invalid as UTF-8 lead bytes.
//
// At runtime, the executor decodes UTF-8 codepoints, classifies them via
// iree_unicode_category(), and looks up transitions using the pseudo-byte.
// ASCII bytes (0x00-0x7F) are used directly.
//
// Example: For pattern \p{L}+, the DFA has transitions on PSEUDO_LETTER.
// When executing on "Hello", 'H' (0x48) uses direct lookup, but on "Héllo",
// the 'é' (U+00E9) is classified as Letter and uses PSEUDO_LETTER transition.

// The low three bits of a pseudo-byte select a major Unicode category by
// bit position in iree_unicode_category_t. NEL (U+0085) is the one non-ASCII
// control with White_Space. All other non-ASCII whitespace is a separator.
typedef enum iree_tokenizer_regex_pseudo_byte_e {
  IREE_TOKENIZER_UTIL_REGEX_PSEUDO_LETTER = 0x80,
  IREE_TOKENIZER_UTIL_REGEX_PSEUDO_MARK = 0x81,
  IREE_TOKENIZER_UTIL_REGEX_PSEUDO_NUMBER = 0x82,
  IREE_TOKENIZER_UTIL_REGEX_PSEUDO_PUNCT = 0x83,
  IREE_TOKENIZER_UTIL_REGEX_PSEUDO_SYMBOL = 0x84,
  IREE_TOKENIZER_UTIL_REGEX_PSEUDO_SEPARATOR = 0x85,
  IREE_TOKENIZER_UTIL_REGEX_PSEUDO_OTHER = 0x86,
  IREE_TOKENIZER_UTIL_REGEX_PSEUDO_NEL = 0x87,
  IREE_TOKENIZER_UTIL_REGEX_PSEUDO_COUNT = 8,
} iree_tokenizer_regex_pseudo_byte_t;

// Returns the set of category columns reachable in an inclusive non-ASCII
// interval. Includes malformed bytes where the decoder produces U+FFFD.
uint8_t iree_tokenizer_regex_range_categories(uint32_t first, uint32_t last);

// The matching exact predicates are constant throughout a range. Predicates
// from other branches can still depend on the scalar's category. Each entry
// gives the combined destination, including NO_TRANSITION for an exclusion.
typedef struct iree_tokenizer_regex_dfa_range_transition_t {
  // First scalar in the range.
  uint32_t start;
  // Last scalar in the range, inclusive.
  uint32_t end;
  // Destinations indexed by pseudo-byte minus 0x80.
  uint16_t targets[IREE_TOKENIZER_UTIL_REGEX_PSEUDO_COUNT];
} iree_tokenizer_regex_dfa_range_transition_t;
static_assert(sizeof(iree_tokenizer_regex_dfa_range_transition_t) == 24,
              "range transition must be 24 bytes");

//===----------------------------------------------------------------------===//
// DFA Header
//===----------------------------------------------------------------------===//

// DFA header flags.
typedef enum iree_tokenizer_regex_dfa_flag_bits_e {
  IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_NONE = 0,
  // Some edges match non-ASCII characters.
  IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_UNICODE = 1 << 0,
  // Only the initial state at absolute offset zero can begin a match.
  IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_ANCHORED = 1 << 1,
  // The rows are followed by an interval directory and intervals.
  IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_HAS_RANGES = 1 << 2,
} iree_tokenizer_regex_dfa_flag_bits_t;
typedef uint8_t iree_tokenizer_regex_dfa_flags_t;

// Binary DFA header. See iree_tokenizer_regex_dfa_layout for the shared
// section order. Each table is naturally aligned within the buffer.
typedef struct iree_tokenizer_regex_dfa_header_t {
  // IREE_TOKENIZER_UTIL_REGEX_DFA_MAGIC.
  uint32_t magic;
  // IREE_TOKENIZER_UTIL_REGEX_DFA_VERSION.
  uint16_t version;
  // Optional sections and pattern flags.
  iree_tokenizer_regex_dfa_flags_t flags;
  // Number of alternation priorities. Leftmost-longest patterns use one.
  uint8_t num_branches;
  // Number of rows in the transition table.
  uint16_t num_states;
  // Number of accepting states (for validation).
  uint16_t num_accepting;
  // Start state for position 0 (includes ^ paths).
  uint16_t start_state;
  // Start state for position > 0 (no ^).
  uint16_t unanchored_start_state;
} iree_tokenizer_regex_dfa_header_t;
static_assert(sizeof(iree_tokenizer_regex_dfa_header_t) == 16,
              "DFA header must be 16 bytes");

//===----------------------------------------------------------------------===//
// Lookahead Support
//===----------------------------------------------------------------------===//

// The executor tests a single literal or shorthand such as (?!\S).
// Compile-time simplification of maximal runs needs no lookahead table.
enum iree_tokenizer_regex_lookahead_type_e {
  IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NONE = 0,
  // Negative lookahead for single character: (?!x)
  IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_CHAR = 1,
  // Negative lookahead for shorthand class: (?!\S), (?!\s), (?!\d), etc.
  IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_SHORTHAND = 2,
  // Case-insensitive ASCII literal stored as a lowercase letter.
  IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_FOLDED_CHAR = 3,
};
typedef uint8_t iree_tokenizer_regex_lookahead_type_t;

// Shorthand class identifiers for LOOKAHEAD_NEG_SHORTHAND.
typedef enum iree_tokenizer_regex_shorthand_e {
  IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_s = 0,  // \s - whitespace
  IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_S = 1,  // \S - non-whitespace
  IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_d = 2,  // \d - digit
  IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_D = 3,  // \D - non-digit
  IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_w = 4,  // \w - word character
  IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_W = 5,  // \W - non-word character
} iree_tokenizer_regex_shorthand_t;

// Lower branch indices have priority. The sentinel sorts after every branch.
#define IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH UINT8_MAX
#define IREE_TOKENIZER_UTIL_REGEX_COLUMN_COUNT \
  (0x80 + IREE_TOKENIZER_UTIL_REGEX_PSEUDO_COUNT)

// A row combines all paths that survive the same input prefix. Each outcome
// needs only its earliest accepting branch. With one priority this gives
// leftmost-longest matching. Competing lookaheads preserve alternative order.
typedef struct iree_tokenizer_regex_dfa_row_t {
  // Dense destinations for ASCII bytes and non-ASCII category columns.
  uint16_t transitions[IREE_TOKENIZER_UTIL_REGEX_COLUMN_COUNT];
  // Earliest branch that can still accept, now or after consuming more input.
  uint8_t live_branch;
  // Earliest branch that accepts if the negative lookahead passes.
  uint8_t accept_branch;
  // Earliest unconditional acceptance, even if the lookahead fails.
  uint8_t fallback_branch;
  // Earliest acceptance at end of input, including paths through $.
  uint8_t end_branch;
  // Test of the next character, or NONE if pass and fallback agree.
  iree_tokenizer_regex_lookahead_type_t lookahead_type;
  // ASCII character or shorthand identifier selected by lookahead_type.
  uint8_t lookahead_data;
} iree_tokenizer_regex_dfa_row_t;
static_assert(sizeof(iree_tokenizer_regex_dfa_row_t) == 278,
              "DFA row must contain 136 destinations and a 6-byte decision");

// Validates progress when admitting a new pattern or an untrusted table.
// Returns a diagnostic for empty matches, or NULL. The ranges describe
// only the initial row.
const char* iree_tokenizer_regex_start_error(
    const iree_tokenizer_regex_dfa_row_t* start,
    const iree_tokenizer_regex_dfa_row_t* unanchored_start,
    const iree_tokenizer_regex_dfa_range_transition_t* ranges,
    uint32_t range_count);

//===----------------------------------------------------------------------===//
// Match Result
//===----------------------------------------------------------------------===//

// A single match result from DFA execution.
typedef struct iree_tokenizer_regex_match_t {
  // Byte offset of match start (inclusive).
  iree_host_size_t start;
  // Byte offset of match end (exclusive).
  iree_host_size_t end;
} iree_tokenizer_regex_match_t;

// Callback invoked with match results during DFA execution.
// |match| contains the byte offsets of the match within the input text.
// Return non-OK status to abort execution.
typedef iree_status_t (*iree_tokenizer_regex_match_callback_fn_t)(
    void* user_data, iree_tokenizer_regex_match_t match);

//===----------------------------------------------------------------------===//
// DFA Handle
//===----------------------------------------------------------------------===//

// Read-only view borrowing all tables from the loaded buffer.
typedef struct iree_tokenizer_regex_dfa_t {
  // Header at the start of the serialized data.
  const iree_tokenizer_regex_dfa_header_t* header;
  // Dense transitions and acceptance decisions indexed by state.
  const iree_tokenizer_regex_dfa_row_t* rows;
  // First range index per state, followed by the total count. NULL if empty.
  const uint32_t* range_indices;
  // Sorted, disjoint intervals within each state's slice. NULL if empty.
  const iree_tokenizer_regex_dfa_range_transition_t* ranges;
} iree_tokenizer_regex_dfa_t;

//===----------------------------------------------------------------------===//
// Streaming Execution State
//===----------------------------------------------------------------------===//

// An output callback may suspend after a match has become final. That
// match must be delivered before resuming the search in the suffix.
enum iree_tokenizer_regex_exec_phase_e {
  IREE_TOKENIZER_UTIL_REGEX_SEARCHING = 0,
  IREE_TOKENIZER_UTIL_REGEX_MATCHING,
  IREE_TOKENIZER_UTIL_REGEX_EMITTING,
};
typedef uint8_t iree_tokenizer_regex_exec_phase_t;

// The matcher owns offsets and decisions, never input bytes. Consumers that
// retain the uncommitted suffix need only this cursor.
typedef struct iree_tokenizer_regex_cursor_t {
  // Start position of current potential match.
  iree_host_size_t match_start;
  // Exclusive end of the best match so far, valid when a branch has accepted.
  iree_host_size_t match_end;
  // Row describing the current input prefix, including any pending lookahead.
  uint16_t dfa_state;
  // Priority of the best match so far, or NO_BRANCH.
  uint8_t best_branch;
  // Whether we are searching, extending a match, or delivering its result.
  iree_tokenizer_regex_exec_phase_t phase;
} iree_tokenizer_regex_cursor_t;

// Start a new search. Only absolute position zero permits paths through ^.
static inline void iree_tokenizer_regex_cursor_reset(
    iree_tokenizer_regex_cursor_t* cursor,
    const iree_tokenizer_regex_dfa_t* dfa, iree_host_size_t position) {
  cursor->dfa_state =
      position ? dfa->header->unanchored_start_state : dfa->header->start_state;
  cursor->match_start = position;
  cursor->best_branch = IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH;
  cursor->phase = IREE_TOKENIZER_UTIL_REGEX_SEARCHING;
}

static inline bool iree_tokenizer_regex_cursor_has_pending(
    const iree_tokenizer_regex_cursor_t* cursor) {
  return cursor->phase != IREE_TOKENIZER_UTIL_REGEX_SEARCHING;
}

// State for streaming DFA execution with transient input chunks.
//
// This allows feeding text in chunks while maintaining match state across
// calls. The state is O(1) size and can be stack-allocated.
//
// UTF-8 Requirement:
//   Callers must provide complete UTF-8 codepoints. Multi-byte sequences
//   must not be split across chunks. The tokenizer entry point enforces this
//   via its own UTF-8 carryover handling before invoking the regex executor.
//   Malformed sequences are consumed one byte at a time as Unicode replacement
//   characters so untrusted text cannot move execution outside a chunk.
//
// Usage:
//   iree_tokenizer_regex_exec_state_t state;
//   iree_tokenizer_regex_exec_initialize(&state, &dfa);
//   while (more_chunks) {
//     iree_tokenizer_regex_exec_feed(&dfa, &state, chunk, offset, stride, cb,
//     ud); offset += chunk.data_length;
//   }
//   iree_tokenizer_regex_exec_finalize(&dfa, &state, total_length,
//                                     iree_string_view_empty(), cb, ud);
//
// Cross-Chunk Backtracking:
//   The executor implements leftmost-longest matching, which requires trying
//   alternative match starts when the current path fails. When a partial match
//   begins in chunk A and fails in chunk B, the executor uses an internal
//   rewind buffer (IREE_TOKENIZER_UTIL_REGEX_REWIND_BUFFER_SIZE bytes).
//
//   Replay beyond the retained buffer returns IREE_STATUS_OUT_OF_RANGE.
//   Finalization may additionally use a caller-retained suffix.
typedef struct iree_tokenizer_regex_exec_state_t {
  // Decisions shared with callers that retain their own input.
  iree_tokenizer_regex_cursor_t cursor;

  // Rewind buffer for cross-chunk backtracking.
  //
  // When a partial match starts in chunk A and fails in chunk B, proper
  // search resumes one decoded character after the start. If match_start
  // is in a previous chunk, we need those bytes to backtrack correctly.
  //
  // At the end of each chunk, if we're in a partial match, we copy bytes from
  // match_start to the end of the chunk into this buffer. On backtrack failure,
  // we can then re-process from the buffer instead of silently skipping
  // matches.
  //
  // Required replay outside this buffer returns IREE_STATUS_OUT_OF_RANGE
  // unless the caller provides the missing input to finalization.
  uint8_t rewind_buffer[IREE_TOKENIZER_UTIL_REGEX_REWIND_BUFFER_SIZE];
  iree_host_size_t rewind_buffer_length;  // Valid bytes in buffer.
  iree_host_size_t rewind_buffer_start;   // Absolute offset of buffer[0].
} iree_tokenizer_regex_exec_state_t;

// A partial match or a suspended emission still owns its input prefix.
static inline bool iree_tokenizer_regex_exec_has_pending(
    const iree_tokenizer_regex_exec_state_t* state) {
  return iree_tokenizer_regex_cursor_has_pending(&state->cursor);
}

//===----------------------------------------------------------------------===//
// Stride (DFA execution acceleration)
//===----------------------------------------------------------------------===//

// Precomputed stride data, derived from the DFA transition table at load time.
// Enables the regex executor to take larger strides through ASCII input by
// skipping per-byte bookkeeping for boring states and scanning entire runs
// for self-loop states.
//
// A state is "boring" when it cannot accept and the highest-priority
// branch remains live. Entering it cannot commit a match.
//
// Single slab allocation using IREE_STRUCT_LAYOUT:
//   [iree_tokenizer_regex_stride_t header]
//   [boring_bitmap: ceil(num_states/8) bytes]
//   [self_loop_category: num_states bytes]
typedef struct iree_tokenizer_regex_stride_t {
  // Byte equivalence classes for ASCII (0x00-0x7F only).
  // Bytes with identical transition columns across ALL states get the same
  // category. Max 128 categories (one per ASCII byte in worst case, but
  // typically 8-15 for tokenizer patterns).
  uint8_t category_table[128];
  uint8_t category_count;  // Number of distinct categories.
  uint16_t num_states;

  // Offsets into trailing slab (from start of this struct).
  iree_host_size_t boring_bitmap_offset;       // -> uint8_t[ceil(num_states/8)]
  iree_host_size_t self_loop_category_offset;  // -> uint8_t[num_states]
} iree_tokenizer_regex_stride_t;

// Returns the boring bitmap from a stride struct.
static inline const uint8_t* iree_tokenizer_regex_stride_boring_bitmap(
    const iree_tokenizer_regex_stride_t* stride) {
  return (const uint8_t*)((uintptr_t)stride + stride->boring_bitmap_offset);
}

// Returns true if the given state is "boring" (safe for stride fast path).
static inline bool iree_tokenizer_regex_stride_is_boring(
    const iree_tokenizer_regex_stride_t* stride, uint16_t state) {
  const uint8_t* bitmap = iree_tokenizer_regex_stride_boring_bitmap(stride);
  return (bitmap[state / 8] & (1 << (state % 8))) != 0;
}

// Returns the self-loop category for a state, or 0xFF if no self-loop.
// A self-loop category C means: for all ASCII bytes in category C,
// the dense transition returns to the same state.
static inline uint8_t iree_tokenizer_regex_stride_self_loop_category(
    const iree_tokenizer_regex_stride_t* stride, uint16_t state) {
  const uint8_t* table =
      (const uint8_t*)((uintptr_t)stride + stride->self_loop_category_offset);
  return table[state];
}

// Allocates and computes stride acceleration data for a loaded DFA.
//
// Analyzes the DFA transition table to compute byte equivalence classes,
// boring state bitmap, and self-loop categories. The resulting stride is
// passed to exec_feed() to accelerate ASCII-heavy execution.
//
// |dfa| is the loaded DFA (must remain valid for the lifetime of the stride).
// |allocator| is used for the single slab allocation.
// |out_stride| receives the allocated stride (caller must free).
iree_status_t iree_tokenizer_regex_stride_allocate(
    const iree_tokenizer_regex_dfa_t* dfa, iree_allocator_t allocator,
    iree_tokenizer_regex_stride_t** out_stride);

// Frees stride resources.
void iree_tokenizer_regex_stride_free(iree_tokenizer_regex_stride_t* stride,
                                      iree_allocator_t allocator);

//===----------------------------------------------------------------------===//
// Split Behavior (for pre-tokenization)
//===----------------------------------------------------------------------===//

// How to handle matched delimiters when splitting text.
// These match HuggingFace tokenizers' SplitDelimiterBehavior.
typedef enum iree_tokenizer_regex_split_behavior_e {
  // Discard the matched delimiter entirely.
  // "a]b" with pattern "]" -> ["a", "b"]
  IREE_TOKENIZER_UTIL_REGEX_SPLIT_REMOVED = 0,
  // Emit the delimiter as its own separate segment.
  // "a]b" with pattern "]" -> ["a", "]", "b"]
  IREE_TOKENIZER_UTIL_REGEX_SPLIT_ISOLATED = 1,
  // Merge the delimiter with the previous segment.
  // "a]b" with pattern "]" -> ["a]", "b"]
  IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_PREVIOUS = 2,
  // Merge the delimiter with the next segment.
  // "a]b" with pattern "]" -> ["a", "]b"]
  IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_NEXT = 3,
  // Merge consecutive delimiters into a single segment.
  // "a]]b" with pattern "]" -> ["a", "]]", "b"]
  IREE_TOKENIZER_UTIL_REGEX_SPLIT_CONTIGUOUS = 4,
} iree_tokenizer_regex_split_behavior_t;

// Returns true if the split behavior creates BPE word boundaries.
//
// Word-splitting behaviors (REMOVED, ISOLATED, CONTIGUOUS) create segments that
// should be tokenized independently by the BPE model.
//
// Offset-tracking behaviors (MERGED_WITH_PREVIOUS, MERGED_WITH_NEXT) produce
// segments that are metadata for character-to-token mapping, NOT BPE
// boundaries. For these, the BPE model should see the full text as one unit.
//
// Note: When a ByteLevel transform follows a non-boundary Split in a Sequence,
// the ByteLevel conversion (space → Ġ) makes segments safe for independent
// tokenization because BPE was trained with Ġ at word starts.
static inline bool iree_tokenizer_regex_split_creates_bpe_boundaries(
    iree_tokenizer_regex_split_behavior_t behavior) {
  return behavior != IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_PREVIOUS &&
         behavior != IREE_TOKENIZER_UTIL_REGEX_SPLIT_MERGED_WITH_NEXT;
}

//===----------------------------------------------------------------------===//
// DFA Loading
//===----------------------------------------------------------------------===//

// Loads a DFA from binary data.
//
// This is a zero-copy operation - the DFA structure points directly into the
// binary data. The caller must ensure |data| remains valid for the lifetime
// of |out_dfa|.
//
// |data| is the 4-byte aligned binary DFA data (must remain valid).
// |out_dfa| receives the loaded DFA handle.
//
// Returns:
//   - IREE_STATUS_INVALID_ARGUMENT if data is too small or NULL.
//   - IREE_STATUS_FAILED_PRECONDITION if magic number is invalid.
//   - IREE_STATUS_UNIMPLEMENTED if version is unsupported.
iree_status_t iree_tokenizer_regex_dfa_load(
    iree_const_byte_span_t data, iree_tokenizer_regex_dfa_t* out_dfa);

// Validates a loaded DFA for internal consistency.
//
// The loader calls this after establishing the extent of every table:
// - Checks acceptance priorities and the number of accepting states
// - Checks all transitions reference valid states or NO_TRANSITION
// - Validates lookahead data if present
//
// Returns IREE_STATUS_DATA_LOSS if internal inconsistency detected.
iree_status_t iree_tokenizer_regex_dfa_validate(
    const iree_tokenizer_regex_dfa_t* dfa);

//===----------------------------------------------------------------------===//
// DFA Inspection
//===----------------------------------------------------------------------===//

// Returns the number of states in the DFA.
static inline uint16_t iree_tokenizer_regex_dfa_state_count(
    const iree_tokenizer_regex_dfa_t* dfa) {
  return dfa->header->num_states;
}

// Returns the DFA flags.
static inline iree_tokenizer_regex_dfa_flags_t iree_tokenizer_regex_dfa_flags(
    const iree_tokenizer_regex_dfa_t* dfa) {
  return dfa->header->flags;
}

// Returns the start state index.
static inline uint16_t iree_tokenizer_regex_dfa_start_state(
    const iree_tokenizer_regex_dfa_t* dfa) {
  return dfa->header->start_state;
}

// Returns true if the DFA uses Unicode pseudo-bytes.
static inline bool iree_tokenizer_regex_dfa_uses_unicode(
    const iree_tokenizer_regex_dfa_t* dfa) {
  return (dfa->header->flags & IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_UNICODE) != 0;
}

// End of input satisfies both $ and negative lookahead. A state can
// accept under some condition exactly when it can accept at end of input.
static inline bool iree_tokenizer_regex_dfa_is_accepting(
    const iree_tokenizer_regex_dfa_t* dfa, uint16_t state) {
  return dfa->rows[state].end_branch != IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH;
}

//===----------------------------------------------------------------------===//
// Step Function (lowest level)
//===----------------------------------------------------------------------===//

// Performs a single DFA transition.
//
// Checks exact codepoint range transitions first (for patterns like [一-龥]),
// then falls back to byte/pseudo-byte transitions.
//
// |byte| must be an ASCII byte or a category column (0x80-0x87) for
// |codepoint|. UTF-8 lead and continuation bytes are never column indices.
//
// Returns the next state or IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION.
static inline uint16_t iree_tokenizer_regex_dfa_step(
    const iree_tokenizer_regex_dfa_t* dfa, uint16_t current_state,
    uint32_t codepoint, uint8_t byte) {
  const uint8_t category = (uint8_t)(byte - 0x80);
  if (category < IREE_TOKENIZER_UTIL_REGEX_PSEUDO_COUNT && dfa->range_indices) {
    uint32_t lo = dfa->range_indices[current_state];
    uint32_t hi = dfa->range_indices[current_state + 1];
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo) / 2;
      const iree_tokenizer_regex_dfa_range_transition_t* range =
          &dfa->ranges[mid];
      if (codepoint < range->start) {
        hi = mid;
      } else if (codepoint > range->end) {
        lo = mid + 1;
      } else {
        return range->targets[category];
      }
    }
  }
  return dfa->rows[current_state].transitions[byte];
}

//===----------------------------------------------------------------------===//
// Streaming Executor
//===----------------------------------------------------------------------===//

// Scans the newly appended suffix of a caller-owned view, beginning at
// |scanned_prefix|. The view starts at |base_offset| in the stream and must
// include the entire pending match. No bytes are copied. Set |final| when
// the view ends the span. A callback failure suspends the confirmed match.
// Resume with that match's end as the next scan position to redeliver it
// before scanning the suffix.
iree_status_t iree_tokenizer_regex_cursor_advance(
    const iree_tokenizer_regex_dfa_t* dfa,
    iree_tokenizer_regex_cursor_t* cursor, iree_string_view_t input,
    iree_host_size_t base_offset, iree_host_size_t scanned_prefix, bool final,
    const iree_tokenizer_regex_stride_t* stride,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data);

// Initializes execution state for a new matching session.
//
// |state| is caller-owned storage for execution state (typically stack).
// |dfa| is the DFA to execute (must remain valid during execution).
void iree_tokenizer_regex_exec_initialize(
    iree_tokenizer_regex_exec_state_t* state,
    const iree_tokenizer_regex_dfa_t* dfa);

// Feeds a chunk of UTF-8 text to the executor, emitting matches as found.
//
// This implements leftmost-longest matching semantics:
// - Matches start as early as possible in the text
// - Among matches starting at the same position, the earliest viable tracked
//   branch wins and extends greedily; untracked DFAs choose the longest
// - After a match, scanning resumes from the end of the match
//
// Matches are emitted via |callback| with positions relative to the overall
// stream (using |base_offset| + local position).
//
// |dfa| is the DFA to execute.
// |state| is the execution state (from exec_init, persists across calls).
// |chunk| is UTF-8 text to process. Multi-byte sequences must not be split
//         across chunks (callers handle UTF-8 boundary buffering).
// |base_offset| is the byte offset of this chunk in the overall stream.
// |stride| is optional precomputed acceleration data (NULL to disable).
// |callback| is invoked for each complete match found (may be NULL).
// |user_data| is passed to the callback.
//
// A callback error stops the scan at a confirmed match. Reinitialize before
// feeding again, or finalize with the retained suffix to finish this input.
iree_status_t iree_tokenizer_regex_exec_feed(
    const iree_tokenizer_regex_dfa_t* dfa,
    iree_tokenizer_regex_exec_state_t* state, iree_string_view_t chunk,
    iree_host_size_t base_offset, const iree_tokenizer_regex_stride_t* stride,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data);

// Finalizes execution, flushing any pending match at end of input.
//
// Must be called after all chunks have been fed to ensure the final match
// (if any) is emitted. A callback that has run out of output space may
// resume by calling finalize again with the same input tail. After successful
// finalization the state must be reinitialized before reuse.
//
// |dfa| is the DFA that was executed.
// |state| is the execution state.
// |total_length| is the total length of all input fed (for match end position).
// |available_tail| optionally provides trailing bytes of already-fed input,
// ending at |total_length|. It remains caller-owned and is used only during
// this call. Providing it permits replay beyond the internal streaming buffer;
// an empty view uses only that buffer.
// |callback| is invoked for each remaining match (may be NULL).
// |user_data| is passed to the callback.
//
// Returns status from callback if it returns non-OK.
iree_status_t iree_tokenizer_regex_exec_finalize(
    const iree_tokenizer_regex_dfa_t* dfa,
    iree_tokenizer_regex_exec_state_t* state, iree_host_size_t total_length,
    iree_string_view_t available_tail,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data);

//===----------------------------------------------------------------------===//
// Convenience Wrappers
//===----------------------------------------------------------------------===//

// Executes the DFA on complete text, emitting matches via callback.
//
// The cursor borrows |text| through finalization, with no replay limit.
//
// |dfa| is the DFA to execute.
// |text| is the complete UTF-8 input text.
// |callback| is invoked for each match (may be NULL to just validate).
// |user_data| is passed to the callback.
//
// Returns status from callback if it returns non-OK.
iree_status_t iree_tokenizer_regex_exec(
    const iree_tokenizer_regex_dfa_t* dfa, iree_string_view_t text,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data);

// Counts matches without collecting them.
//
// More efficient than exec() with a counting callback when only the count
// is needed.
//
// |dfa| is the DFA to execute.
// |text| is the UTF-8 input text.
// |out_count| receives the number of matches found.
iree_status_t iree_tokenizer_regex_count_matches(
    const iree_tokenizer_regex_dfa_t* dfa, iree_string_view_t text,
    iree_host_size_t* out_count);

// Checks if the pattern matches anywhere in the text.
//
// Short-circuits on first match - more efficient than counting when you
// only need to know if any match exists.
//
// |dfa| is the DFA to execute.
// |text| is the UTF-8 input text.
// |out_has_match| receives true if at least one match was found.
iree_status_t iree_tokenizer_regex_has_match(
    const iree_tokenizer_regex_dfa_t* dfa, iree_string_view_t text,
    bool* out_has_match);

//===----------------------------------------------------------------------===//
// Binary Layout
//===----------------------------------------------------------------------===//

// The header and rows precede the optional interval tables. Their extent
// is bounded by the 16-bit state count even on a 32-bit host.
typedef struct iree_tokenizer_regex_dfa_layout_t {
  // First directory index, aligned for uint32_t access.
  iree_host_size_t range_indices;
  // Start of the interval array, or total size if there are no intervals.
  iree_host_size_t ranges;
} iree_tokenizer_regex_dfa_layout_t;

static inline iree_tokenizer_regex_dfa_layout_t iree_tokenizer_regex_dfa_layout(
    uint16_t num_states, iree_tokenizer_regex_dfa_flags_t flags) {
  iree_tokenizer_regex_dfa_layout_t layout;
  layout.range_indices =
      iree_host_align(sizeof(iree_tokenizer_regex_dfa_header_t) +
                          num_states * sizeof(iree_tokenizer_regex_dfa_row_t),
                      sizeof(uint32_t));
  layout.ranges = layout.range_indices;
  if (flags & IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_HAS_RANGES) {
    layout.ranges += (num_states + 1u) * sizeof(uint32_t);
  }
  return layout;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_UTIL_REGEX_EXEC_H_
