// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// Target host mask-computation latency envelope (single-row 248k ByteLevel
// tokenizer under -c opt, without wall-clock CI gates on shared runners):
//   - Warm 16-slot LRU memo hit (1 / 64 threads): < 1 us / < 6 us
//   - Free / single-DFA string fast path:         < 100 us
//   - 3-way mixed string-union cold step:         < 1.2 ms
//   - 64-way string-union cold step (248k):       < 15 ms
//   - Object key-string / structural fast step:   < 50 us
//   - Cold general structural step:               < 500 us
//   - Bound tool_prefix / delimiter patch:        < 30 us
// Measured values are reported per-PR against Qwen3.8-27B (248,044 vocab).

#include "benchmark/benchmark.h"
#include "iree/base/api.h"
#include "iree/tokenizer/decoder/byte_level.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/model/bpe.h"
#include "iree/tokenizer/segmenter/whitespace.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "iree/tokenizer/vocab/vocab_builder.h"
#include "loom/runtime/program/vocab_mask_cache.h"
#include "loom/serve/service/text/grammar.h"

namespace {

constexpr int32_t kDefaultVocabSize = 248077;
constexpr int32_t kDefaultEosToken = 248000;

int32_t FindEosToken(const iree_tokenizer_t* tokenizer, int32_t vocab_size) {
  const iree_tokenizer_vocab_t* vocab = iree_tokenizer_vocab(tokenizer);
  for (const char* name : {"<|im_end|>", "<|endoftext|>", "</s>", "<eos>"}) {
    const int32_t id =
        iree_tokenizer_vocab_lookup(vocab, iree_make_cstring_view(name));
    if (id >= 0 && id < vocab_size) {
      return id;
    }
  }
  for (int32_t id = vocab_size - 1; id >= 0; --id) {
    if (iree_any_bit_set(iree_tokenizer_vocab_token_attrs(vocab, id),
                         IREE_TOKENIZER_TOKEN_ATTR_SPECIAL)) {
      return id;
    }
  }
  return vocab_size - 1;
}

struct BenchEnv {
  iree_tokenizer_t* tokenizer = nullptr;
  loom_runtime_vocab_mask_cache_t* cache = nullptr;
  int32_t vocab_size = kDefaultVocabSize;
  int32_t eos_token = kDefaultEosToken;
  bool real_tokenizer = false;

  BenchEnv() {
    const char* tok_path = std::getenv("LOOM_BENCH_TOKENIZER_JSON");
    if (tok_path && tok_path[0]) {
      std::ifstream ifs(tok_path, std::ios::binary);
      if (!ifs.good()) {
        std::fprintf(stderr, "failed to open LOOM_BENCH_TOKENIZER_JSON: %s\n",
                     tok_path);
        std::abort();
      }
      std::ostringstream oss;
      oss << ifs.rdbuf();
      const std::string json = oss.str();
      iree_tokenizer_builder_t b;
      iree_tokenizer_builder_initialize(iree_allocator_system(), &b);
      IREE_CHECK_OK(iree_tokenizer_parse_huggingface_json(
          iree_make_string_view(json.data(), json.size()), &b));
      IREE_CHECK_OK(iree_tokenizer_builder_build(&b, &tokenizer));
      vocab_size = static_cast<int32_t>(
          iree_tokenizer_vocab_capacity(iree_tokenizer_vocab(tokenizer)));
      eos_token = FindEosToken(tokenizer, vocab_size);
      real_tokenizer = true;
    } else {
      iree_tokenizer_vocab_builder_t* vb = nullptr;
      IREE_CHECK_OK(iree_tokenizer_vocab_builder_allocate(
          kDefaultVocabSize, iree_allocator_system(), &vb));
      const char* structural[] = {
          "{",           "}",    "[",           "]",        "\"",
          ":",           ",",    " ",           "\n",       "\t",
          "0",           "1",    "-",           "true",     "false",
          "null",        "\\\"", " {",          " }",       " :",
          " ,",          " \"",  "<tool_call>", "</think>", "</think> ",
          "</think>Here"};
      for (int32_t id = 0; id < kDefaultVocabSize; ++id) {
        if (id >= kDefaultEosToken) {
          std::string sp = "<|sp_" + std::to_string(id) + "|>";
          IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token_with_id(
              vb, id, iree_make_string_view(sp.data(), sp.size()), 0.0f,
              IREE_TOKENIZER_TOKEN_ATTR_SPECIAL));
        } else if (id < static_cast<int32_t>(IREE_ARRAYSIZE(structural))) {
          IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token_with_id(
              vb, id, iree_make_cstring_view(structural[id]), 0.0f,
              IREE_TOKENIZER_TOKEN_ATTR_NONE));
        } else if (id % 50 == 0) {
          // ~2% mixed quote/escape boundary tokens.
          std::string tok = "k" + std::to_string(id) + "\":";
          IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token_with_id(
              vb, id, iree_make_string_view(tok.data(), tok.size()), 0.0f,
              IREE_TOKENIZER_TOKEN_ATTR_NONE));
        } else if (id % 50 == 1) {
          // ~2% '<'-prefixed XML/tag-like tokens.
          std::string tok = "<tag_" + std::to_string(id) + ">";
          IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token_with_id(
              vb, id, iree_make_string_view(tok.data(), tok.size()), 0.0f,
              IREE_TOKENIZER_TOKEN_ATTR_NONE));
        } else if (id % 100 < 42) {
          // ~42% space-prefixed BPE tokens distributed across letters, digits,
          // multi-space indentation, and structural starters.
          const char* leads[] = {" a",  " b", " c",   " d",  " e", " f",
                                 " g",  " h", " i",   " m",  " n", " o",
                                 " p",  " s", " t",   " w",  " 1", " 2",
                                 " \"", " {", "   a", "   t"};
          const char* pfx = leads[id % IREE_ARRAYSIZE(leads)];
          std::string tok = std::string(pfx) + std::to_string(id);
          IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token_with_id(
              vb, id, iree_make_string_view(tok.data(), tok.size()), 0.0f,
              IREE_TOKENIZER_TOKEN_ATTR_NONE));
        } else if (id % 4 == 0) {
          // UTF-8 CJK / accented tokens.
          std::string tok = "\xE4\xB8\xAD" + std::to_string(id);
          IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token_with_id(
              vb, id, iree_make_string_view(tok.data(), tok.size()), 0.0f,
              IREE_TOKENIZER_TOKEN_ATTR_NONE));
        } else {
          std::string tok = "w" + std::to_string(id);
          IREE_CHECK_OK(iree_tokenizer_vocab_builder_add_token_with_id(
              vb, id, iree_make_string_view(tok.data(), tok.size()), 0.0f,
              IREE_TOKENIZER_TOKEN_ATTR_NONE));
        }
      }
      iree_tokenizer_vocab_t* vocab = nullptr;
      IREE_CHECK_OK(iree_tokenizer_vocab_builder_build(vb, &vocab));

      iree_tokenizer_builder_t b;
      iree_tokenizer_builder_initialize(iree_allocator_system(), &b);
      iree_tokenizer_segmenter_t* seg = nullptr;
      IREE_CHECK_OK(iree_tokenizer_segmenter_whitespace_allocate(
          /*split_words=*/false, iree_allocator_system(), &seg));
      iree_tokenizer_builder_set_segmenter(&b, seg);
      iree_tokenizer_model_t* model = nullptr;
      IREE_CHECK_OK(iree_tokenizer_bpe_model_allocate(
          vocab, IREE_TOKENIZER_BPE_FLAG_IGNORE_MERGES, iree_allocator_system(),
          &model));
      iree_tokenizer_builder_set_model(&b, model);
      iree_tokenizer_builder_set_vocab(&b, vocab);
      iree_tokenizer_decoder_t* dec = nullptr;
      IREE_CHECK_OK(iree_tokenizer_decoder_byte_level_allocate(
          iree_allocator_system(), &dec));
      iree_tokenizer_builder_set_decoder(&b, dec);
      IREE_CHECK_OK(iree_tokenizer_builder_build(&b, &tokenizer));
    }
    IREE_CHECK_OK(loom_runtime_vocab_mask_cache_create(
        tokenizer, iree_allocator_system(), &cache));
  }

  ~BenchEnv() {
    loom_runtime_vocab_mask_cache_free(cache);
    iree_tokenizer_free(tokenizer);
  }
};

const BenchEnv& GlobalEnv() {
  static const BenchEnv env;
  return env;
}

void ReportPercentiles(benchmark::State& state, std::vector<double>& samples_us,
                       const BenchEnv& env) {
  std::sort(samples_us.begin(), samples_us.end());
  const double p99 =
      samples_us.empty() ? 0.0 : samples_us[samples_us.size() * 99 / 100];
  state.counters["cache_kib"] =
      static_cast<double>(
          loom_runtime_vocab_mask_cache_memory_bytes(env.cache)) /
      1024.0;
  state.counters["p99_us"] = p99;
  state.counters["real_tok"] = env.real_tokenizer ? 1.0 : 0.0;
}

void RunColdJsonObjectPrefix(benchmark::State& state,
                             iree_string_view_t prefix) {
  const auto& env = GlobalEnv();
  std::vector<double> samples_us;
  samples_us.reserve(256);
  for (auto _ : state) {
    state.PauseTiming();
    loom_serve_text_grammar_t* g = nullptr;
    IREE_CHECK_OK(loom_serve_text_grammar_create_json_object(
        env.cache, env.vocab_size, env.eos_token, iree_allocator_system(), &g));
    IREE_CHECK_OK(loom_serve_text_grammar_advance_bytes(g, prefix, false));
    state.ResumeTiming();

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t* mask = loom_serve_text_grammar_compute_mask(g);
    benchmark::DoNotOptimize(mask);
    const auto t1 = std::chrono::steady_clock::now();
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(t1 - t0).count());

    state.PauseTiming();
    loom_serve_text_grammar_free(g);
    state.ResumeTiming();
  }
  ReportPercentiles(state, samples_us, env);
}

void BM_JsonObjectColdFreeString248k(benchmark::State& state) {
  RunColdJsonObjectPrefix(state, IREE_SV("{\"key\":\"prefix"));
}

void BM_JsonObjectColdKeyString248k(benchmark::State& state) {
  RunColdJsonObjectPrefix(state, IREE_SV("{\"prefix"));
}

void BM_JsonObjectStructuralKey248k(benchmark::State& state) {
  RunColdJsonObjectPrefix(state, IREE_SV("{\"a\":1,"));
}

void BM_JsonObjectValueStart248k(benchmark::State& state) {
  RunColdJsonObjectPrefix(state, IREE_SV("{\"a\":"));
}

void BM_JsonObjectAfterValue248k(benchmark::State& state) {
  RunColdJsonObjectPrefix(state, IREE_SV("{\"a\":1"));
}

void BM_JsonObjectWarmStructural248k(benchmark::State& state) {
  const auto& env = GlobalEnv();
  loom_serve_text_grammar_t* g = nullptr;
  IREE_CHECK_OK(loom_serve_text_grammar_create_json_object(
      env.cache, env.vocab_size, env.eos_token, iree_allocator_system(), &g));
  IREE_CHECK_OK(
      loom_serve_text_grammar_advance_bytes(g, IREE_SV("{\"a\":"), false));
  benchmark::DoNotOptimize(loom_serve_text_grammar_compute_mask(g));
  for (auto _ : state) {
    const uint32_t* mask = loom_serve_text_grammar_compute_mask(g);
    benchmark::DoNotOptimize(mask);
  }
  loom_serve_text_grammar_free(g);
}

void BM_JsonObjectFastPathFreeString248k(benchmark::State& state) {
  const auto& env = GlobalEnv();
  loom_serve_text_grammar_t* g = nullptr;
  IREE_CHECK_OK(loom_serve_text_grammar_create_json_object(
      env.cache, env.vocab_size, env.eos_token, iree_allocator_system(), &g));
  IREE_CHECK_OK(loom_serve_text_grammar_advance_bytes(
      g, IREE_SV("{\"key\":\"prefix"), false));
  for (auto _ : state) {
    const uint32_t* mask = loom_serve_text_grammar_compute_mask(g);
    benchmark::DoNotOptimize(mask);
  }
  loom_serve_text_grammar_free(g);
}

void BM_JsonObjectBatch8RowsStructural248k(benchmark::State& state) {
  const auto& env = GlobalEnv();
  const char* prefixes[8] = {"{",      "{\"a\":",  "{\"a\":1",   "{\"a\":1,",
                             "{\"k\"", "{\"a\":[", "{\"a\":[1,", "{\"a\":{}"};
  std::vector<double> samples_us;
  samples_us.reserve(128);
  for (auto _ : state) {
    state.PauseTiming();
    loom_serve_text_grammar_t* gs[8] = {};
    for (int i = 0; i < 8; ++i) {
      IREE_CHECK_OK(loom_serve_text_grammar_create_json_object(
          env.cache, env.vocab_size, env.eos_token, iree_allocator_system(),
          &gs[i]));
      IREE_CHECK_OK(loom_serve_text_grammar_advance_bytes(
          gs[i], iree_make_cstring_view(prefixes[i]), false));
    }
    state.ResumeTiming();

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 8; ++i) {
      const uint32_t* mask = loom_serve_text_grammar_compute_mask(gs[i]);
      benchmark::DoNotOptimize(mask);
    }
    const auto t1 = std::chrono::steady_clock::now();
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(t1 - t0).count());

    state.PauseTiming();
    for (int i = 0; i < 8; ++i) {
      loom_serve_text_grammar_free(gs[i]);
    }
    state.ResumeTiming();
  }
  ReportPercentiles(state, samples_us, env);
}

void BM_JsonSchemaObjectStep248k(benchmark::State& state) {
  const auto& env = GlobalEnv();
  const iree_string_view_t kSchema = IREE_SV(
      R"({"type":"object","properties":{"id":{"type":"integer","minimum":1,"maximum":99999},"name":{"type":"string","minLength":1,"maxLength":64},"tags":{"type":"array","items":{"type":"string"}}},"required":["id","name"],"additionalProperties":false})");
  std::vector<double> samples_us;
  samples_us.reserve(128);
  for (auto _ : state) {
    state.PauseTiming();
    loom_serve_text_grammar_t* g = nullptr;
    bool cap_exceeded = false;
    IREE_CHECK_OK(loom_serve_text_grammar_create_json_schema(
        env.cache, env.vocab_size, env.eos_token, kSchema, true,
        iree_allocator_system(), &cap_exceeded, &g));
    IREE_CHECK_OK(loom_serve_text_grammar_advance_bytes(
        g, IREE_SV("{\"id\":42,"), false));
    state.ResumeTiming();

    const auto s0 = std::chrono::steady_clock::now();
    const uint32_t* mask = loom_serve_text_grammar_compute_mask(g);
    benchmark::DoNotOptimize(mask);
    const auto s1 = std::chrono::steady_clock::now();
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(s1 - s0).count());

    state.PauseTiming();
    loom_serve_text_grammar_free(g);
    state.ResumeTiming();
  }
  ReportPercentiles(state, samples_us, env);
}

void BM_JsonSchemaFreeString248k(benchmark::State& state) {
  const auto& env = GlobalEnv();
  const iree_string_view_t kSchema = IREE_SV(
      R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false})");
  std::vector<double> samples_us;
  samples_us.reserve(128);
  for (auto _ : state) {
    state.PauseTiming();
    loom_serve_text_grammar_t* g = nullptr;
    bool cap_exceeded = false;
    IREE_CHECK_OK(loom_serve_text_grammar_create_json_schema(
        env.cache, env.vocab_size, env.eos_token, kSchema, true,
        iree_allocator_system(), &cap_exceeded, &g));
    IREE_CHECK_OK(loom_serve_text_grammar_advance_bytes(
        g, IREE_SV("{\"text\":\"prefix"), false));
    state.ResumeTiming();

    const auto s0 = std::chrono::steady_clock::now();
    const uint32_t* mask = loom_serve_text_grammar_compute_mask(g);
    benchmark::DoNotOptimize(mask);
    const auto s1 = std::chrono::steady_clock::now();
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(s1 - s0).count());

    state.PauseTiming();
    loom_serve_text_grammar_free(g);
    state.ResumeTiming();
  }
  ReportPercentiles(state, samples_us, env);
}

void RunColdJsonSchemaPrefix(benchmark::State& state,
                             iree_string_view_t schema_json,
                             iree_string_view_t prefix) {
  const auto& env = GlobalEnv();
  std::vector<double> samples_us;
  samples_us.reserve(128);
  for (auto _ : state) {
    state.PauseTiming();
    loom_serve_text_grammar_t* g = nullptr;
    bool cap_exceeded = false;
    IREE_CHECK_OK(loom_serve_text_grammar_create_json_schema(
        env.cache, env.vocab_size, env.eos_token, schema_json, true,
        iree_allocator_system(), &cap_exceeded, &g));
    IREE_CHECK_OK(loom_serve_text_grammar_advance_bytes(g, prefix, false));
    state.ResumeTiming();

    const auto s0 = std::chrono::steady_clock::now();
    const uint32_t* mask = loom_serve_text_grammar_compute_mask(g);
    benchmark::DoNotOptimize(mask);
    const auto s1 = std::chrono::steady_clock::now();
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(s1 - s0).count());

    state.PauseTiming();
    loom_serve_text_grammar_free(g);
    state.ResumeTiming();
  }
  ReportPercentiles(state, samples_us, env);
}

void BM_JsonSchemaBoundedString248k(benchmark::State& state) {
  RunColdJsonSchemaPrefix(
      state,
      IREE_SV(
          R"({"type":"object","properties":{"text":{"type":"string","minLength":2,"maxLength":64}},"required":["text"],"additionalProperties":false})"),
      IREE_SV("{\"text\":\"prefix"));
}

void BM_JsonSchemaDateTimeFormat248k(benchmark::State& state) {
  RunColdJsonSchemaPrefix(
      state,
      IREE_SV(
          R"({"type":"object","properties":{"ts":{"type":"string","format":"date-time"}},"required":["ts"],"additionalProperties":false})"),
      IREE_SV("{\"ts\":\"2024-02-29"));
}

void BM_JsonSchemaStringUnion3Way248k(benchmark::State& state) {
  RunColdJsonSchemaPrefix(
      state,
      IREE_SV(
          R"({"type":"object","properties":{"v":{"anyOf":[{"type":"string","format":"date-time"},{"type":"string","pattern":"[a-z]{2}[0-9]+"},{"type":"string","minLength":2,"maxLength":16}]}},"required":["v"],"additionalProperties":false})"),
      IREE_SV("{\"v\":\"20"));
}

std::string MakeSuffixUnion64Schema() {
  std::string branches;
  for (int i = 0; i < 64; ++i) {
    if (i) {
      branches += ",";
    }
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d", i);
    branches +=
        R"({"type":"string","pattern":".*-s)" + std::string(buf) + R"($"})";
  }
  return R"({"type":"object","properties":{"v":{"anyOf":[)" + branches +
         R"(]}},"required":["v"],"additionalProperties":false})";
}

std::string MakeSameLeadUnion64Schema() {
  std::string branches;
  for (int i = 0; i < 64; ++i) {
    if (i) {
      branches += ",";
    }
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d", i);
    branches += R"({"type":"string","pattern":"^[a-z])" + std::string(buf) +
                R"(-[a-z]+$"})";
  }
  return R"({"type":"object","properties":{"v":{"anyOf":[)" + branches +
         R"(]}},"required":["v"],"additionalProperties":false})";
}

void BM_JsonSchemaStringUnion64WayCold248k(benchmark::State& state) {
  static const std::string* schema = new std::string(MakeSuffixUnion64Schema());
  RunColdJsonSchemaPrefix(state,
                          iree_make_string_view(schema->data(), schema->size()),
                          IREE_SV("{\"v\":\"hello "));
}

void BM_JsonSchemaStringUnion64WayWarm248k(benchmark::State& state) {
  const auto& env = GlobalEnv();
  const std::string schema = MakeSuffixUnion64Schema();
  loom_serve_text_grammar_t* g = nullptr;
  bool cap_exceeded = false;
  IREE_CHECK_OK(loom_serve_text_grammar_create_json_schema(
      env.cache, env.vocab_size, env.eos_token,
      iree_make_string_view(schema.data(), schema.size()), true,
      iree_allocator_system(), &cap_exceeded, &g));
  IREE_CHECK_OK(loom_serve_text_grammar_advance_bytes(
      g, IREE_SV("{\"v\":\"hello "), false));
  benchmark::DoNotOptimize(loom_serve_text_grammar_compute_mask(g));
  for (auto _ : state) {
    const uint32_t* mask = loom_serve_text_grammar_compute_mask(g);
    benchmark::DoNotOptimize(mask);
  }
  loom_serve_text_grammar_free(g);
}

void BM_JsonSchemaStringUnion64WaySameLeadCold248k(benchmark::State& state) {
  static const std::string* schema =
      new std::string(MakeSameLeadUnion64Schema());
  RunColdJsonSchemaPrefix(state,
                          iree_make_string_view(schema->data(), schema->size()),
                          IREE_SV("{\"v\":\""));
}

void BM_JsonSchemaCompileAdversarialDfa(benchmark::State& state) {
  const auto& env = GlobalEnv();
  const iree_string_view_t kSchema =
      IREE_SV(R"({"type":"string","pattern":"^(a|b)*a(a|b){9}$"})");
  for (auto _ : state) {
    loom_serve_text_grammar_t* g = nullptr;
    bool cap_exceeded = false;
    IREE_CHECK_OK(loom_serve_text_grammar_create_json_schema(
        env.cache, env.vocab_size, env.eos_token, kSchema, true,
        iree_allocator_system(), &cap_exceeded, &g));
    benchmark::DoNotOptimize(g);
    loom_serve_text_grammar_free(g);
  }
}

void BM_JsonSchemaToolPrefix248k(benchmark::State& state) {
  const auto& env = GlobalEnv();
  const iree_string_view_t kSchema = IREE_SV(
      R"({"type":"object","properties":{"id":{"type":"integer"},"name":{"type":"string"}},"required":["id"],"additionalProperties":false})");
  uint32_t* normal_mask = nullptr;
  uint32_t* first_mask = nullptr;
  IREE_CHECK_OK(loom_serve_text_grammar_build_tool_prefix_pos0_mask(
      env.cache, env.vocab_size, env.eos_token, IREE_SV("<tool_call>"),
      /*is_first_token=*/false, iree_allocator_system(), &normal_mask));
  if (env.cache->position_sensitive) {
    IREE_CHECK_OK(loom_serve_text_grammar_build_tool_prefix_pos0_mask(
        env.cache, env.vocab_size, env.eos_token, IREE_SV("<tool_call>"),
        /*is_first_token=*/true, iree_allocator_system(), &first_mask));
  } else {
    first_mask = normal_mask;
  }
  std::vector<double> samples_us;
  samples_us.reserve(128);
  for (auto _ : state) {
    state.PauseTiming();
    loom_serve_text_grammar_t* g = nullptr;
    bool cap_exceeded = false;
    IREE_CHECK_OK(loom_serve_text_grammar_create_json_schema(
        env.cache, env.vocab_size, env.eos_token, kSchema, true,
        iree_allocator_system(), &cap_exceeded, &g));
    IREE_CHECK_OK(loom_serve_text_grammar_set_tool_prefix(
        g, IREE_SV("<tool_call>"), /*allow_json=*/true));
    loom_serve_text_grammar_bind_tool_prefix_pos0_masks(g, normal_mask,
                                                        first_mask);
    state.ResumeTiming();

    const auto s0 = std::chrono::steady_clock::now();
    const uint32_t* mask = loom_serve_text_grammar_compute_mask(g);
    benchmark::DoNotOptimize(mask);
    const auto s1 = std::chrono::steady_clock::now();
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(s1 - s0).count());

    state.PauseTiming();
    loom_serve_text_grammar_free(g);
    state.ResumeTiming();
  }
  if (first_mask && first_mask != normal_mask) {
    iree_allocator_free(iree_allocator_system(), first_mask);
  }
  iree_allocator_free(iree_allocator_system(), normal_mask);
  ReportPercentiles(state, samples_us, env);
}

void BM_ReasoningDelimiterPatch248k(benchmark::State& state) {
  const auto& env = GlobalEnv();
  const iree_host_size_t mask_words =
      ((iree_host_size_t)env.vocab_size + 31u) / 32u;
  uint32_t* static_mask = nullptr;
  IREE_CHECK_OK(loom_serve_text_grammar_build_delimiter_mask(
      env.cache, env.vocab_size, env.eos_token, IREE_SV("</think>"),
      iree_allocator_system(), &static_mask));
  uint32_t* dyn_mask =
      static_cast<uint32_t*>(std::malloc(mask_words * sizeof(uint32_t)));
  std::vector<double> samples_us;
  samples_us.reserve(256);
  for (auto _ : state) {
    const auto s0 = std::chrono::steady_clock::now();
    std::memcpy(dyn_mask, static_mask, mask_words * sizeof(uint32_t));
    loom_serve_text_grammar_patch_delimiter_mask(
        env.cache, env.vocab_size, env.eos_token, IREE_SV("</think>"),
        IREE_SV("reasoning </thi"), false, dyn_mask);
    benchmark::DoNotOptimize(dyn_mask);
    const auto s1 = std::chrono::steady_clock::now();
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(s1 - s0).count());
  }
  std::free(dyn_mask);
  iree_allocator_free(iree_allocator_system(), static_mask);
  ReportPercentiles(state, samples_us, env);
}

BENCHMARK(BM_JsonObjectColdFreeString248k)->Iterations(100);
BENCHMARK(BM_JsonObjectColdKeyString248k)->Iterations(100);
BENCHMARK(BM_JsonObjectStructuralKey248k)->Iterations(100);
BENCHMARK(BM_JsonObjectValueStart248k)->Iterations(100);
BENCHMARK(BM_JsonObjectAfterValue248k)->Iterations(100);
BENCHMARK(BM_JsonObjectWarmStructural248k);
BENCHMARK(BM_JsonObjectFastPathFreeString248k);
BENCHMARK(BM_JsonObjectBatch8RowsStructural248k)->Iterations(50);
BENCHMARK(BM_JsonSchemaObjectStep248k)->Iterations(100);
BENCHMARK(BM_JsonSchemaFreeString248k)->Iterations(100);
BENCHMARK(BM_JsonSchemaBoundedString248k)->Iterations(100);
BENCHMARK(BM_JsonSchemaDateTimeFormat248k)->Iterations(100);
BENCHMARK(BM_JsonSchemaStringUnion3Way248k)->Iterations(100);
BENCHMARK(BM_JsonSchemaStringUnion64WayCold248k)->Iterations(50);
BENCHMARK(BM_JsonSchemaStringUnion64WayWarm248k);
BENCHMARK(BM_JsonSchemaStringUnion64WaySameLeadCold248k)->Iterations(50);
BENCHMARK(BM_JsonSchemaCompileAdversarialDfa)->Iterations(100);
BENCHMARK(BM_JsonSchemaToolPrefix248k)->Iterations(100);
BENCHMARK(BM_ReasoningDelimiterPatch248k)->Iterations(100);

}  // namespace
