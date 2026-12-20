// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/tiktoken/tiktoken.h"

#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/base64.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/byte_level_alphabet.h"
#include "iree/tokenizer/decoder/byte_level.h"
#include "iree/tokenizer/model/bpe.h"
#include "iree/tokenizer/regex/compile.h"
#include "iree/tokenizer/segmenter/split.h"
#include "iree/tokenizer/special_tokens.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "iree/tokenizer/vocab/vocab_builder.h"

// One raw byte gives one ByteLevel character and one initial BPE part.
// Base64 decoding enforces this bound before a spelling enters the model.
#define IREE_TOKENIZER_TIKTOKEN_MAX_PARTS 256

//===----------------------------------------------------------------------===//
// Predefined Encoding Configs
//===----------------------------------------------------------------------===//

// cl100k_base regex pattern (GPT-4, GPT-3.5-turbo).
// Possessive quantifiers (++) are semantically identical to greedy quantifiers
// in a DFA engine (no backtracking), so we keep them for compatibility with the
// original tiktoken pattern.
static const char kCl100kPattern[] =
    "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}++|\\p{N}{1,3}| "
    "?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s++";

// o200k_base regex pattern (GPT-4o, GPT-4o-mini).
// Uses Unicode script categories for finer-grained word segmentation than
// cl100k_base, with separate handling for uppercase/titlecase vs lowercase.
static const char kO200kPattern[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "\\p{N}{1,3}| "
    "?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// GPT-2 regex pattern (r50k_base, p50k_base).
static const char kGPT2Pattern[] =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| "
    "?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

// cl100k_base: 5 special tokens.
static const iree_string_view_t kCl100kSpecialStrings[] = {
    IREE_SVL("<|endoftext|>"),   IREE_SVL("<|fim_prefix|>"),
    IREE_SVL("<|fim_middle|>"),  IREE_SVL("<|fim_suffix|>"),
    IREE_SVL("<|endofprompt|>"),
};
static const int32_t kCl100kSpecialIds[] = {100257, 100258, 100259, 100260,
                                            100276};

// o200k_base: 2 special tokens.
static const iree_string_view_t kO200kSpecialStrings[] = {
    IREE_SVL("<|endoftext|>"),
    IREE_SVL("<|endofprompt|>"),
};
static const int32_t kO200kSpecialIds[] = {199999, 200018};

// r50k_base: 1 special token.
static const iree_string_view_t kR50kSpecialStrings[] = {
    IREE_SVL("<|endoftext|>"),
};
static const int32_t kR50kSpecialIds[] = {50256};

// p50k_base: 1 special token.
// Note: <|endoftext|> lives at rank 50256 (the gap in the BPE rank sequence).
static const iree_string_view_t kP50kSpecialStrings[] = {
    IREE_SVL("<|endoftext|>"),
};
static const int32_t kP50kSpecialIds[] = {50256};

// p50k_edit: 4 special tokens (p50k_base + 3 FIM tokens).
static const iree_string_view_t kP50kEditSpecialStrings[] = {
    IREE_SVL("<|endoftext|>"),
    IREE_SVL("<|fim_prefix|>"),
    IREE_SVL("<|fim_middle|>"),
    IREE_SVL("<|fim_suffix|>"),
};
static const int32_t kP50kEditSpecialIds[] = {50256, 50281, 50282, 50283};

// o200k_harmony has 10 named spellings including endoftext and endofprompt.
// Leave the <|reserved_NNNNN|> placeholders out of the literal index.
// Callers needing those spellings can construct a custom config.
static const iree_string_view_t kO200kHarmonySpecialStrings[] = {
    IREE_SVL("<|startoftext|>"), IREE_SVL("<|endoftext|>"),
    IREE_SVL("<|return|>"),      IREE_SVL("<|constrain|>"),
    IREE_SVL("<|channel|>"),     IREE_SVL("<|start|>"),
    IREE_SVL("<|end|>"),         IREE_SVL("<|message|>"),
    IREE_SVL("<|call|>"),        IREE_SVL("<|endofprompt|>"),
};
static const int32_t kO200kHarmonySpecialIds[] = {
    199998, 199999, 200002, 200003, 200005,
    200006, 200007, 200008, 200012, 200018,
};

static const iree_tokenizer_tiktoken_config_t kCl100kConfig = {
    .pattern = {kCl100kPattern, sizeof(kCl100kPattern) - 1},
    .special_token_count = IREE_ARRAYSIZE(kCl100kSpecialStrings),
    .special_token_strings = kCl100kSpecialStrings,
    .special_token_ids = kCl100kSpecialIds,
};

static const iree_tokenizer_tiktoken_config_t kO200kConfig = {
    .pattern = {kO200kPattern, sizeof(kO200kPattern) - 1},
    .special_token_count = IREE_ARRAYSIZE(kO200kSpecialStrings),
    .special_token_strings = kO200kSpecialStrings,
    .special_token_ids = kO200kSpecialIds,
};

static const iree_tokenizer_tiktoken_config_t kR50kConfig = {
    .pattern = {kGPT2Pattern, sizeof(kGPT2Pattern) - 1},
    .special_token_count = IREE_ARRAYSIZE(kR50kSpecialStrings),
    .special_token_strings = kR50kSpecialStrings,
    .special_token_ids = kR50kSpecialIds,
};

static const iree_tokenizer_tiktoken_config_t kP50kConfig = {
    .pattern = {kGPT2Pattern, sizeof(kGPT2Pattern) - 1},
    .special_token_count = IREE_ARRAYSIZE(kP50kSpecialStrings),
    .special_token_strings = kP50kSpecialStrings,
    .special_token_ids = kP50kSpecialIds,
};

static const iree_tokenizer_tiktoken_config_t kP50kEditConfig = {
    .pattern = {kGPT2Pattern, sizeof(kGPT2Pattern) - 1},
    .special_token_count = IREE_ARRAYSIZE(kP50kEditSpecialStrings),
    .special_token_strings = kP50kEditSpecialStrings,
    .special_token_ids = kP50kEditSpecialIds,
};

static const iree_tokenizer_tiktoken_config_t kO200kHarmonyConfig = {
    .pattern = {kO200kPattern, sizeof(kO200kPattern) - 1},
    .special_token_count = IREE_ARRAYSIZE(kO200kHarmonySpecialStrings),
    .special_token_strings = kO200kHarmonySpecialStrings,
    .special_token_ids = kO200kHarmonySpecialIds,
};

const iree_tokenizer_tiktoken_config_t*
iree_tokenizer_tiktoken_config_cl100k_base(void) {
  return &kCl100kConfig;
}

const iree_tokenizer_tiktoken_config_t*
iree_tokenizer_tiktoken_config_o200k_base(void) {
  return &kO200kConfig;
}

const iree_tokenizer_tiktoken_config_t*
iree_tokenizer_tiktoken_config_r50k_base(void) {
  return &kR50kConfig;
}

const iree_tokenizer_tiktoken_config_t*
iree_tokenizer_tiktoken_config_p50k_base(void) {
  return &kP50kConfig;
}

const iree_tokenizer_tiktoken_config_t*
iree_tokenizer_tiktoken_config_p50k_edit(void) {
  return &kP50kEditConfig;
}

const iree_tokenizer_tiktoken_config_t* iree_tokenizer_tiktoken_config_gpt2(
    void) {
  return &kR50kConfig;
}

const iree_tokenizer_tiktoken_config_t*
iree_tokenizer_tiktoken_config_o200k_harmony(void) {
  return &kO200kHarmonyConfig;
}

const iree_tokenizer_tiktoken_config_t* iree_tokenizer_tiktoken_config_by_name(
    iree_string_view_t name) {
  // Ordered by expected frequency of use.
  if (iree_string_view_equal(name, IREE_SV("cl100k_base"))) {
    return &kCl100kConfig;
  } else if (iree_string_view_equal(name, IREE_SV("o200k_base"))) {
    return &kO200kConfig;
  } else if (iree_string_view_equal(name, IREE_SV("o200k_harmony"))) {
    return &kO200kHarmonyConfig;
  } else if (iree_string_view_equal(name, IREE_SV("r50k_base"))) {
    return &kR50kConfig;
  } else if (iree_string_view_equal(name, IREE_SV("gpt2"))) {
    return &kR50kConfig;
  } else if (iree_string_view_equal(name, IREE_SV("p50k_base"))) {
    return &kP50kConfig;
  } else if (iree_string_view_equal(name, IREE_SV("p50k_edit"))) {
    return &kP50kEditConfig;
  }
  return NULL;
}

//===----------------------------------------------------------------------===//
// Tiktoken File Parsing
//===----------------------------------------------------------------------===//

static bool iree_tokenizer_tiktoken_config_has_special_id(
    const iree_tokenizer_tiktoken_config_t* config, uint32_t token_id) {
  for (iree_host_size_t i = 0; i < config->special_token_count; ++i) {
    if (config->special_token_ids[i] >= 0 &&
        (uint32_t)config->special_token_ids[i] == token_id) {
      return true;
    }
  }
  return false;
}

// Each line supplies "<base64-encoded bytes> <rank>". Add the ByteLevel
// spelling under that ID and keep only the permutation of ranks 0-255.
// Once sealed, the vocabulary itself supplies the text for reconstruction.
static iree_status_t iree_tokenizer_tiktoken_parse_file(
    iree_string_view_t data, const iree_tokenizer_tiktoken_config_t* config,
    iree_allocator_t allocator, uint16_t byte_to_rank[256],
    uint32_t* out_rank_count, iree_tokenizer_vocab_builder_t** out_builder) {
  *out_rank_count = 0;
  *out_builder = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  if (iree_string_view_is_empty(data)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "empty tiktoken input");
  }

  uint8_t decode_buffer[IREE_TOKENIZER_TIKTOKEN_MAX_PARTS];
  char spelling[2 * IREE_TOKENIZER_TIKTOKEN_MAX_PARTS];
  memset(byte_to_rank, 0xFF, 256 * sizeof(*byte_to_rank));
  uint32_t next_rank = 0;
  iree_tokenizer_vocab_builder_t* builder = NULL;
  iree_host_size_t line_number = 0;
  iree_string_view_t remaining = data;
  iree_status_t status = iree_ok_status();

  while (remaining.size > 0 && iree_status_is_ok(status)) {
    ++line_number;

    // Split off the next line.
    iree_string_view_t line;
    iree_string_view_split(remaining, '\n', &line, &remaining);

    // Strip trailing \r for Windows line endings.
    iree_string_view_consume_suffix(&line, iree_make_string_view("\r", 1));

    // Skip empty lines.
    if (iree_string_view_is_empty(line)) {
      continue;
    }

    // Split on space: "<base64> <rank>".
    iree_string_view_t base64_part, rank_part;
    if (iree_string_view_split(line, ' ', &base64_part, &rank_part) < 0) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "line %" PRIhsz
                                ": missing space between base64 token and rank",
                                line_number);
      break;
    }

    if (iree_string_view_is_empty(base64_part)) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "line %" PRIhsz ": empty base64 token", line_number);
      break;
    }

    // Parse rank.
    uint32_t rank = 0;
    if (!iree_string_view_atoi_uint32_base(rank_part, 10, &rank)) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT, "line %" PRIhsz ": invalid rank '%.*s'",
          line_number, (int)iree_min(rank_part.size, 64), rank_part.data);
      break;
    }

    // Ranks must fit in the token ID domain.
    if (rank > (uint32_t)INT32_MAX) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "line %" PRIhsz ": rank %" PRIu32
                                " exceeds maximum token ID",
                                line_number, rank);
      break;
    }

    // Ranks must increase from the current dense extent. Missing ranks are
    // valid only when the configuration explicitly reserves every ID for a
    // special token (for example p50k_base's <|endoftext|> rank).
    if (rank < next_rank) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "line %" PRIhsz ": rank %" PRIu32
                                " is out of order (expected >= %" PRIu32 ")",
                                line_number, rank, next_rank);
      break;
    }
    if (rank > next_rank) {
      if (next_rank < 256) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "line %" PRIhsz
                                  ": missing single-byte rank %" PRIu32,
                                  line_number, next_rank);
        break;
      }
      const iree_host_size_t gap_count = (iree_host_size_t)rank - next_rank;
      if (gap_count > config->special_token_count) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "line %" PRIhsz ": rank gap of %" PRIhsz " exceeds the %" PRIhsz
            " configured special tokens",
            line_number, gap_count, config->special_token_count);
        break;
      }
      for (uint32_t gap_rank = next_rank; gap_rank < rank; ++gap_rank) {
        if (!iree_tokenizer_tiktoken_config_has_special_id(config, gap_rank)) {
          status =
              iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                               "line %" PRIhsz ": rank gap at token ID %" PRIu32
                               " is not reserved by the tiktoken config",
                               line_number, gap_rank);
          break;
        }
      }
      if (!iree_status_is_ok(status)) {
        break;
      }
    }

    iree_host_size_t decoded_length = 0;
    status = iree_base64_decode(
        base64_part, iree_make_byte_span(decode_buffer, sizeof(decode_buffer)),
        &decoded_length);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(status, "line %" PRIhsz, line_number);
      break;
    }

    if (rank < 256) {
      // The first 256 ranks are a permutation. In cl100k_base, for
      // example, rank 0 stands for '!' and a space has rank 220.
      if (decoded_length != 1) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "rank %" PRIu32
                                  " must encode one byte, got %" PRIhsz,
                                  rank, decoded_length);
        break;
      }
      const uint8_t byte = decode_buffer[0];
      if (byte_to_rank[byte] != UINT16_MAX) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "byte 0x%02X mapped by both rank %" PRIu16
                                  " and rank %" PRIu32,
                                  byte, byte_to_rank[byte], rank);
        break;
      }
      byte_to_rank[byte] = (uint16_t)rank;
    } else if (decoded_length < 2) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "merge rank %" PRIu32 " must encode at least two bytes", rank);
      break;
    }

    // Reserve only after validating the first entry. Standard rank files
    // average about 16 bytes per record. This hint grows with actual file
    // size and never with an untrusted rank. The builder can grow as needed.
    if (!builder) {
      const iree_host_size_t capacity_hint = iree_max(256, data.size / 16);
      status = iree_tokenizer_vocab_builder_allocate(capacity_hint, allocator,
                                                     &builder);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
    iree_host_size_t length = 0;
    for (iree_host_size_t i = 0; i < decoded_length; ++i) {
      length += iree_tokenizer_byte_level_encode_byte(decode_buffer[i],
                                                      spelling + length);
    }
    status = iree_tokenizer_vocab_builder_add_token_with_id(
        builder, (int32_t)rank, iree_make_string_view(spelling, length), 0.0,
        IREE_TOKENIZER_TOKEN_ATTR_NONE);
    next_rank = rank + 1;
  }

  if (iree_status_is_ok(status) && next_rank < 256) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "tiktoken file has %" PRIu32 " of 256 single-byte ranks", next_rank);
  }
  if (iree_status_is_ok(status)) {
    *out_rank_count = next_rank;
    *out_builder = builder;
  } else {
    iree_tokenizer_vocab_builder_free(builder);
  }
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)next_rank);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// BPE Merge Reconstruction
//===----------------------------------------------------------------------===//

// Live parts partition one immutable vocabulary spelling. The first starts
// at byte zero and each later one starts at the previous part's end.
typedef struct iree_tokenizer_tiktoken_part_t {
  // Model rank of this part.
  uint32_t rank;
  // Exclusive UTF-8 byte offset in the full spelling.
  uint32_t end;
  // Rank of this part joined with its right neighbor. UINT32_MAX means
  // absent. Zero means unexamined as all multi-byte ranks are >= 256.
  uint32_t pair_rank;
} iree_tokenizer_tiktoken_part_t;

// BPE training creates rank R by joining two lower-ranked parts. Replay
// those earlier merges on R's spelling until just the original pair remains.
// ByteLevel maps each input byte independently, so joining parts is a slice
// of the spelling already in the vocabulary.
static iree_status_t iree_tokenizer_tiktoken_reconstruct_merges(
    uint32_t rank_count, const uint16_t byte_to_rank[256],
    iree_tokenizer_vocab_builder_t* builder) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_tiktoken_part_t parts[IREE_TOKENIZER_TIKTOKEN_MAX_PARTS];
  iree_host_size_t merge_count = 0;
  iree_status_t status = iree_ok_status();
  for (uint32_t rank = 256; rank < rank_count && iree_status_is_ok(status);
       ++rank) {
    iree_string_view_t spelling =
        iree_tokenizer_vocab_builder_model_token_text(builder, (int32_t)rank);
    if (iree_string_view_is_empty(spelling)) {
      continue;  // Reserved special.
    }

    // The parser produced each character from one byte and established the
    // 2..MAX_PARTS bound. Special-only spellings never enter this loop.
    iree_host_size_t part_count = 0;
    iree_host_size_t end = 0;
    while (end < spelling.size) {
      const uint32_t codepoint = iree_unicode_utf8_decode(spelling, &end);
      const int32_t byte = iree_tokenizer_byte_level_decode_byte(codepoint);
      parts[part_count++] = (iree_tokenizer_tiktoken_part_t){
          .rank = byte_to_rank[byte], .end = (uint32_t)end};
    }

    while (part_count > 2) {
      // A strictly smaller rank wins. Scanning left to right breaks ties
      // between repeated occurrences of the same pair.
      uint32_t best_rank = rank;
      iree_host_size_t best = SIZE_MAX;
      uint32_t start = 0;
      for (iree_host_size_t i = 0; i + 1 < part_count; ++i) {
        if (!parts[i].pair_rank) {
          iree_string_view_t pair = iree_make_string_view(
              spelling.data + start, parts[i + 1].end - start);
          parts[i].pair_rank =
              (uint32_t)iree_tokenizer_vocab_builder_lookup_model_token(builder,
                                                                        pair);
        }
        if (parts[i].pair_rank < best_rank) {
          best_rank = parts[i].pair_rank;
          best = i;
        }
        start = parts[i].end;
      }
      if (best == SIZE_MAX) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "no earlier merge for rank %" PRIu32
                                  " with %" PRIhsz " parts remaining",
                                  rank, part_count);
        break;
      }

      // Keep the right endpoint of the joined pair. Only the two pairs
      // touching the new part can have a different spelling or rank.
      --part_count;
      memmove(&parts[best], &parts[best + 1],
              (part_count - best) * sizeof(*parts));
      parts[best].rank = best_rank;
      parts[best].pair_rank = 0;
      if (best > 0) {
        parts[best - 1].pair_rank = 0;
      }
    }
    if (iree_status_is_ok(status)) {
      status = iree_tokenizer_vocab_builder_add_merge(builder, parts[0].rank,
                                                      parts[1].rank);
      merge_count += iree_status_is_ok(status);
    }
  }
  (void)merge_count;
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)merge_count);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// Public API
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_parse_tiktoken(
    iree_string_view_t data, const iree_tokenizer_tiktoken_config_t* config,
    iree_tokenizer_builder_t* builder) {
  IREE_ASSERT_ARGUMENT(config);
  IREE_ASSERT_ARGUMENT(builder);
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_allocator_t allocator = builder->allocator;
  iree_status_t status = iree_ok_status();

  // Validate config.
  if (config->pattern.size == 0) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tiktoken config has empty regex pattern");
  }
  if (config->special_token_count > 0 &&
      (!config->special_token_strings || !config->special_token_ids)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "tiktoken config has special_token_count=%" PRIhsz
        " but NULL special_token_strings or special_token_ids",
        config->special_token_count);
  }

  uint16_t byte_to_rank[256];
  uint32_t rank_count = 0;
  iree_tokenizer_vocab_builder_t* vocab_builder = NULL;
  status = iree_tokenizer_tiktoken_parse_file(
      data, config, allocator, byte_to_rank, &rank_count, &vocab_builder);

  // A reserved ID decodes to the configured UTF-8 literal, even if the
  // spelling looks like ByteLevel text. An overlay on an existing rank
  // leaves its original spelling and ByteLevel interpretation intact.
  for (iree_host_size_t i = 0;
       i < config->special_token_count && iree_status_is_ok(status); ++i) {
    iree_string_view_t spelling = config->special_token_strings[i];
    if (!iree_unicode_utf8_validate(spelling)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "special token %" PRIhsz " is not UTF-8", i);
      break;
    }
    status = iree_tokenizer_vocab_builder_ensure_token(
        vocab_builder, config->special_token_ids[i], spelling, 0.0,
        IREE_TOKENIZER_TOKEN_ATTR_SPECIAL |
            IREE_TOKENIZER_TOKEN_ATTR_PREDECODED);
  }

  // Seal once so merge reconstruction and the final vocabulary share one
  // text-to-ID lookup index.
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_vocab_builder_seal_tokens(vocab_builder);
  }

  // Reconstruct merge rules against the sealed token set.
  if (iree_status_is_ok(status)) {
    // The file parser verified that ranks 0..255 permute the single bytes.
    iree_tokenizer_vocab_builder_set_byte_alphabet(vocab_builder);
    status = iree_tokenizer_tiktoken_reconstruct_merges(
        rank_count, byte_to_rank, vocab_builder);
  }

  // Build final vocab.
  iree_tokenizer_vocab_t* vocab = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_vocab_builder_build(vocab_builder, &vocab);
    if (iree_status_is_ok(status)) {
      vocab_builder = NULL;  // Consumed by build.
    }
  }
  if (iree_status_is_ok(status)) {
    iree_tokenizer_builder_set_vocab(builder, vocab);
  }

  // Ranks 0 through 255 cover every ByteLevel spelling. No atom needs
  // fallback, even if a later rank spells a literal "<0xHH>".
  iree_tokenizer_model_t* model = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_bpe_model_allocate(
        vocab,
        IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT |
            IREE_TOKENIZER_BPE_FLAG_NO_BYTE_FALLBACK |
            IREE_TOKENIZER_BPE_FLAG_ENABLE_WORD_CACHE,
        allocator, &model);
  }
  if (iree_status_is_ok(status)) {
    iree_tokenizer_builder_set_model(builder, model);
  }

  // Compile regex pattern and create segmenter.
  iree_tokenizer_segmenter_t* segmenter = NULL;
  if (iree_status_is_ok(status)) {
    iree_tokenizer_regex_dfa_t dfa;
    uint8_t* dfa_data = NULL;
    iree_tokenizer_regex_compile_error_t compile_error = {0};
    status = iree_tokenizer_regex_compile_and_load(
        config->pattern, IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_NONE, allocator,
        &dfa, &dfa_data, &compile_error);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          status,
          "failed to compile tiktoken regex pattern at position %zu: %s",
          compile_error.position, compile_error.message);
    } else {
      // ISOLATED behavior: regex matches become segments (same as GPT-2).
      status = iree_tokenizer_segmenter_split_allocate(
          dfa, dfa_data, IREE_TOKENIZER_UTIL_REGEX_SPLIT_ISOLATED,
          /*invert=*/false, allocator, &segmenter);
      if (!iree_status_is_ok(status)) {
        iree_allocator_free(allocator, dfa_data);
      }
    }
  }
  if (iree_status_is_ok(status)) {
    iree_tokenizer_builder_set_segmenter(builder, segmenter);
  }

  // Create ByteLevel decoder.
  iree_tokenizer_decoder_t* decoder = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_decoder_byte_level_allocate(allocator, &decoder);
  }
  if (iree_status_is_ok(status)) {
    iree_tokenizer_builder_set_decoder(builder, decoder);
  }

  // Build special tokens collection for pre-normalization matching.
  if (iree_status_is_ok(status) && config->special_token_count > 0) {
    iree_tokenizer_special_tokens_builder_t special_builder;
    iree_tokenizer_special_tokens_builder_initialize(allocator,
                                                     &special_builder);

    for (iree_host_size_t i = 0;
         i < config->special_token_count && iree_status_is_ok(status); ++i) {
      status = iree_tokenizer_special_tokens_builder_add(
          &special_builder, config->special_token_strings[i],
          config->special_token_ids[i], IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_NONE);
    }

    if (iree_status_is_ok(status)) {
      iree_tokenizer_special_tokens_t special_tokens;
      iree_tokenizer_special_tokens_initialize(&special_tokens);
      status = iree_tokenizer_special_tokens_builder_build(
          &special_builder, allocator, &special_tokens);
      if (iree_status_is_ok(status) &&
          !iree_tokenizer_special_tokens_is_empty(&special_tokens)) {
        iree_tokenizer_builder_set_special_tokens(builder, &special_tokens);
      }
    }

    iree_tokenizer_special_tokens_builder_deinitialize(&special_builder);
  }

  // Cleanup.
  if (!iree_status_is_ok(status)) {
    iree_tokenizer_vocab_builder_free(vocab_builder);
    // vocab, model, segmenter, decoder are cleaned up by builder deinitialize.
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_tokenizer_from_tiktoken(
    iree_string_view_t data, const iree_tokenizer_tiktoken_config_t* config,
    iree_allocator_t allocator, iree_tokenizer_t** out_tokenizer) {
  IREE_ASSERT_ARGUMENT(config);
  IREE_ASSERT_ARGUMENT(out_tokenizer);
  *out_tokenizer = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_tokenizer_builder_t builder;
  iree_tokenizer_builder_initialize(allocator, &builder);

  iree_status_t status = iree_tokenizer_parse_tiktoken(data, config, &builder);
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_builder_build(&builder, out_tokenizer);
  }

  iree_tokenizer_builder_deinitialize(&builder);
  IREE_TRACE_ZONE_END(z0);
  return status;
}
