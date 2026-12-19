// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Google Benchmark suite for Hugging Face tokenizer.json and .tiktoken files.
// Measures encode and decode throughput on English, CJK and source code,
// separating whole inputs from independent 1 KiB requests.
//
// See ../README.md for optimized build and run examples. Use --help for
// input selection, cache rotation and the units reported by each row.

#include <algorithm>
#include <string>
#include <vector>

#include "benchmark/benchmark.h"
#include "iree/base/api.h"
#include "iree/base/internal/unicode.h"
#include "iree/base/tooling/flags.h"
#include "iree/io/file_contents.h"
#include "iree/tokenizer/testing/model_file.h"
#include "iree/tokenizer/tokenizer.h"

IREE_FLAG(string, tokenizer_json, "",
          "Path to a tokenizer.json or .tiktoken file.");
IREE_FLAG(string, encoding, "",
          "Tiktoken encoding (defaults to the filename stem).");
IREE_FLAG(string, ascii_text, "", "Path to the English text corpus.");
IREE_FLAG(string, cjk_text, "", "Path to the CJK text corpus.");
IREE_FLAG(string, code_text, "", "Path to the source code corpus.");
IREE_FLAG(bool, rotate, false,
          "Cycle through 64 copies of the current row's input.");

namespace {

// Default texts repeat whole seeds to about 256 KiB. Keeping the last
// copy intact avoids cutting a UTF-8 character. For representative
// measurements, override the corresponding text with a real workload.
static constexpr size_t kDefaultRepeatTargetSize = 256 * 1024;

// clang-format off
static const char kAsciiSeed[] =
R"seed(The quick brown fox jumps over the lazy dog near the riverbank. In the distance,
mountains rose above the misty valley, their peaks dusted with fresh snow from
the overnight storm. A gentle breeze carried the scent of pine and wildflowers.

"Have you considered," asked the professor, "that language models process text
in fundamentally different ways than humans do?" She paused for a moment before
continuing. "Tokenization is the critical first step."

Technical specs: CPU freq 3.2GHz, memory bandwidth 51.2GB/s, latency p50=12ms
p99=45ms. Error rates: 0.003% (HTTP 500), 0.1% (timeout). Configuration:
max_batch_size=64, num_workers=8, learning_rate=1e-4, dropout=0.1.

function processInput(data: Record<string, unknown>): Promise<Result> {
  const validated = schema.parse(data);
  return db.transaction(async (tx) => {
    await tx.insert(records).values(validated);
    return { status: 'ok', count: validated.length };
  });
}

Mixed: @user #hashtag $9.99 100EUR 50GBP 1000JPY (C)2024 brand(R) product(TM)
Paths: /usr/local/bin/python3 C:\Users\admin ~/.config/settings.json
Email: user@example.com | Website: https://example.com/api/v2?key=abc&fmt=json
The 2024 report showed 47.3% growth in Q4, compared to -2.1% in Q3.
)seed";

static const char kCjkSeed[] =
R"seed(吾輩は猫である。名前はまだない。どこで生まれたか頓と見当がつかぬ。何でも薄暗い
じめじめした所でニャーニャー泣いていた事だけは記憶している。吾輩はここで始めて
人間というものを見た。しかもあとで聞くとそれは書生という人間中で一番獰悪な種族
であったそうだ。

プログラミング言語の歴史は1940年代に始まった。最初のプログラミング言語は機械語
であり、高水準言語の登場により人間が理解しやすい形式でプログラムを記述できるよう
になった。現代のソフトウェア開発では多くの言語が使われている。

中华人民共和国是工人阶级领导的、以工农联盟为基础的人民民主专政的社会主义国家。
社会主义制度是中华人民共和国的根本制度。禁止任何组织或者个人破坏社会主义制度。

대한민국은 민주공화국이다. 대한민국의 주권은 국민에게 있고, 모든 권력은
국민으로부터 나온다. 대한민국의 영토는 한반도와 그 부속도서로 한다.

東京特許許可局局長今日急遽休暇許可却下。すもももももももものうち。
カタカナ：コンピュータサイエンス、アルゴリズム、データベース。
数字混合：令和6年12月25日、価格は9800円（税込10780円）です。
)seed";

static const char kCodeSeed[] =
R"seed(static iree_status_t hash_table_insert(hash_table_t* table, const char* key,
                                       size_t key_length, void* value) {
  if (IREE_UNLIKELY(!table || !key)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "table and key must be non-NULL");
  }
  uint32_t hash = 5381;
  for (size_t i = 0; i < key_length; ++i) {
    hash = ((hash << 5) + hash) + (unsigned char)key[i];
  }
  size_t index = hash % table->capacity;
  for (size_t probe = 0; probe < table->capacity; ++probe) {
    entry_t* entry = &table->entries[index];
    if (entry->key == NULL) {
      *entry = entry_t{
          .key = key, .key_length = key_length,
          .hash = hash, .value = value,
      };
      table->count++;
      return iree_ok_status();
    }
    if (entry->hash == hash && entry->key_length == key_length &&
        memcmp(entry->key, key, key_length) == 0) {
      entry->value = value;
      return iree_ok_status();
    }
    index = (index + 1) % table->capacity;
  }
  return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "table full");
}

#define MAX_BUFFER_SIZE 4096
typedef struct {
  char data[MAX_BUFFER_SIZE];
  size_t length;
  size_t capacity;
  int32_t flags;
} string_buffer_t;

// Initialize a buffer with the given capacity.
void string_buffer_init(string_buffer_t* buffer, size_t capacity) {
  buffer->length = 0;
  buffer->capacity = capacity < MAX_BUFFER_SIZE ? capacity : MAX_BUFFER_SIZE;
  buffer->flags = 0;
  memset(buffer->data, 0, buffer->capacity);
}
)seed";
// clang-format on

// Benchmark callbacks run serially and reuse this storage across requests.
struct Workspace {
  // Immutable model shared by the selected rows.
  iree_tokenizer_t* tokenizer = nullptr;
  // Storage for one active encoder or decoder.
  std::vector<uint8_t> storage;
  // Initial encoder ring, resized outside timing for buffer sweeps.
  std::vector<uint8_t> transform;
  // Google Benchmark records skipped rows but does not fail the process.
  bool failed = false;

  iree_status_t Load() {
    if (!storage.empty()) {
      return iree_ok_status();
    }
    if (!FLAG_tokenizer_json[0]) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "expected --tokenizer_json=<file>");
    }
    if (!tokenizer) {
      IREE_RETURN_IF_ERROR(iree_tokenizer_test_load_file(
          FLAG_tokenizer_json, FLAG_encoding, &tokenizer));
    }
    iree_host_size_t encode_size, decode_size;
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_encode_state_calculate_size(tokenizer, &encode_size));
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_decode_state_calculate_size(tokenizer, &decode_size));
    storage.resize(std::max(encode_size, decode_size));
    return iree_ok_status();
  }

  iree_status_t InitializeEncoder(iree_tokenizer_encode_state_t** out) {
    return iree_tokenizer_encode_state_initialize(
        tokenizer, {storage.data(), storage.size()},
        {transform.data(), transform.size()},
        iree_tokenizer_offset_run_list_empty(),
        IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START, iree_allocator_system(),
        out);
  }

  bool Check(benchmark::State& state, iree_status_t status) {
    if (iree_status_is_ok(status)) {
      return true;
    }
    state.SkipWithError(iree::Status::ToString(status));
    iree_status_free(status);
    failed = true;
    return false;
  }

  ~Workspace() { iree_tokenizer_free(tokenizer); }
};

using Ids = std::vector<iree_tokenizer_token_id_t>;

// Streaming reuses the caller's fixed buffers but initializes and
// deinitializes a stream for each request. Any overflow allocated while
// encoding that request is part of the measured cost. The first, untimed
// pass determines the ID count used to size the output of measured passes.
iree_status_t EncodeStreaming(Workspace& work, iree_string_view_t text,
                              Ids& ids, size_t& count) {
  iree_tokenizer_encode_state_t* state = nullptr;
  IREE_RETURN_IF_ERROR(work.InitializeEncoder(&state));
  count = 0;
  iree_status_t status = iree_ok_status();
  bool done = false;
  while (iree_status_is_ok(status) && !done) {
    if (count == ids.size()) {
      ids.resize(std::max<size_t>(256, count * 2));
    }
    auto output = iree_tokenizer_make_token_output(ids.data() + count, nullptr,
                                                   nullptr, ids.size() - count);
    iree_host_size_t consumed = 0, written = 0;
    if (text.size) {
      status = iree_tokenizer_encode_state_feed(state, text, output, &consumed,
                                                &written);
      text = iree_string_view_remove_prefix(text, consumed);
    } else {
      status = iree_tokenizer_encode_state_finalize(state, output, &written);
      done = !iree_tokenizer_encode_state_has_pending(state);
    }
    if (iree_status_is_ok(status) && !done && !consumed && !written) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "encoder stalled with %" PRIhsz " bytes left",
                                text.size);
    }
    count += written;
  }
  iree_tokenizer_encode_state_deinitialize(state);
  return status;
}

// Grow the backing storage as needed. A sweep still limits each feed and
// finalize call to its advertised window, even at a long token or at EOF.
iree_status_t DecodeStreaming(Workspace& work, const Ids& ids, size_t window,
                              std::vector<char>& text, size_t& count) {
  iree_tokenizer_decode_state_t* state = nullptr;
  IREE_RETURN_IF_ERROR(iree_tokenizer_decode_state_initialize(
      work.tokenizer, IREE_TOKENIZER_DECODE_FLAG_NONE,
      {work.storage.data(), work.storage.size()}, &state));
  auto tokens = iree_tokenizer_make_token_id_list(ids.data(), ids.size());
  count = 0;
  iree_status_t status = iree_ok_status();
  bool done = false;
  while (iree_status_is_ok(status) && !done) {
    size_t available = std::min(window, text.size() - count);
    auto output = iree_make_mutable_string_view(text.data() + count, available);
    iree_host_size_t consumed = 0, written = 0;
    if (tokens.count) {
      status = iree_tokenizer_decode_state_feed(state, tokens, output,
                                                &consumed, &written);
      tokens.values += consumed;
      tokens.count -= consumed;
    } else {
      status = iree_tokenizer_decode_state_finalize(state, output, &written);
      if (iree_status_is_resource_exhausted(status) &&
          (written || available < window)) {
        iree_status_free(status);
        status = iree_ok_status();
      } else {
        done = true;
      }
    }
    count += written;
    if (iree_status_is_ok(status) && !done && !consumed && !written) {
      if (available == window) {
        status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "decoder stalled at token %zu with a "
                                  "%zu-byte window",
                                  ids.size() - tokens.count, window);
      } else {
        text.resize(text.size() * 2);
      }
    }
  }
  iree_tokenizer_decode_state_deinitialize(state);
  return status;
}

struct Corpus {
  // A file overrides the built-in sample for this family.
  const char* path;
  // UTF-8 sample repeated in whole copies up to the default input size.
  const char* seed;
  // Original bytes loaded on the first selected row.
  std::string text = {};
  // Whole-request IDs, also used as decode input.
  Ids tokens = {};

  iree_status_t Prepare(Workspace& work) {
    if (!tokens.empty()) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(work.Load());
    if (*path) {
      iree_io_file_contents_t* contents = nullptr;
      IREE_RETURN_IF_ERROR(iree_io_file_contents_map(
          iree_make_cstring_view(path), IREE_IO_FILE_ACCESS_READ,
          iree_allocator_system(), &contents));
      text.assign(reinterpret_cast<const char*>(contents->const_buffer.data),
                  contents->const_buffer.data_length);
      iree_io_file_contents_free(contents);
    } else {
      while (text.size() < kDefaultRepeatTargetSize) {
        text.append(seed);
      }
    }
    if (text.empty()) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "empty benchmark input: %s", path);
    }
    work.transform.resize(
        iree_tokenizer_transform_buffer_recommended_size(text.size()));
    size_t count = 0;
    Ids ids;
    IREE_RETURN_IF_ERROR(EncodeStreaming(
        work, iree_make_string_view(text.data(), text.size()), ids, count));
    if (!count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "input produced no tokens");
    }
    ids.resize(count);
    tokens = std::move(ids);
    return iree_ok_status();
  }
};

enum class Mode { Streaming, OneShot, Chunked, BufferSweep };

// Without rotation every iteration reads the same addresses. Rotation
// increases the input working set without changing its contents. Only the
// active row's input is replicated. Decode copies IDs from a single encode.
template <typename T>
class Rotation {
 public:
  explicit Rotation(const T& input)
      : input_(input), copies_(FLAG_rotate ? 63 : 0, input) {}

  const T& Next() {
    if (index_ == copies_.size()) {
      index_ = 0;
      return input_;
    }
    return copies_[index_++];
  }

 private:
  // The original counts as one of the input copies.
  const T& input_;
  // Additional inputs at distinct addresses for --rotate.
  std::vector<T> copies_;
  // Index of the next copy, or copies_.size() for the original.
  size_t index_ = 0;
};

void BenchmarkEncode(benchmark::State& state, Workspace& work, Corpus& corpus,
                     Mode mode) {
  size_t transform_size =
      mode == Mode::BufferSweep
          ? state.range(0)
          : iree_tokenizer_transform_buffer_recommended_size(
                corpus.text.size());
  work.transform.resize(transform_size);
  Rotation<std::string> inputs(corpus.text);
  // A chunk can split a long merge. Give independent requests at least one
  // slot per input byte. Keep spare credit for consuming a tokenless suffix.
  Ids ids(std::max<size_t>(corpus.tokens.size(), 1024) + 1);
  size_t count = 0, chunks = 0;
  for (auto _ : state) {
    const auto& input = inputs.Next();
    auto text = iree_make_string_view(input.data(), input.size());
    if (mode == Mode::Streaming || mode == Mode::BufferSweep) {
      if (!work.Check(state, EncodeStreaming(work, text, ids, count))) {
        break;
      }
    } else {
      count = chunks = 0;
      while (text.size) {
        size_t length = text.size;
        if (mode == Mode::Chunked && length > 1024) {
          // Each chunk is a separate one-shot encode. Leave any trailing
          // partial code point at the start of the next request.
          length =
              1024 - iree_unicode_utf8_incomplete_tail_length(text.data, 1024);
        }
        iree_host_size_t written = 0;
        auto status = iree_tokenizer_encode(
            work.tokenizer, iree_make_string_view(text.data, length),
            IREE_TOKENIZER_ENCODE_FLAG_NONE,
            iree_tokenizer_make_token_output(ids.data(), nullptr, nullptr,
                                             ids.size()),
            iree_allocator_system(), &written);
        if (!work.Check(state, status)) {
          break;
        }
        text = iree_string_view_remove_prefix(text, length);
        count += written;
        ++chunks;
      }
      if (state.skipped()) {
        break;
      }
    }
  }
  if (state.skipped()) {
    return;
  }
  if (mode != Mode::Chunked &&
      (count != corpus.tokens.size() ||
       !std::equal(corpus.tokens.begin(), corpus.tokens.end(), ids.begin()))) {
    work.Check(state,
               iree_make_status(IREE_STATUS_DATA_LOSS,
                                "IDs differ from whole-input streaming"));
    return;
  }
  state.SetBytesProcessed(state.iterations() * corpus.text.size());
  state.SetItemsProcessed(state.iterations() * count);
  state.counters["tokens"] = count;
  if (mode == Mode::Chunked) {
    state.counters["chunks"] = chunks;
  } else if (mode == Mode::BufferSweep) {
    state.counters["buffer_kb"] = transform_size / 1024.0;
  } else {
    state.counters["bytes/token"] =
        static_cast<double>(corpus.text.size()) / count;
  }
}

void BenchmarkDecode(benchmark::State& state, Workspace& work, Corpus& corpus,
                     Mode mode) {
  size_t window = mode == Mode::BufferSweep ? state.range(0) : SIZE_MAX;
  Rotation<Ids> inputs(corpus.tokens);
  // Normalization and decoding can expand or contract the input. Size the
  // output from an untimed full decode, then check whole-request equivalence.
  std::vector<char> reference(corpus.text.size());
  size_t expected = 0;
  if (!work.Check(state, DecodeStreaming(work, corpus.tokens, SIZE_MAX,
                                         reference, expected))) {
    return;
  }
  std::vector<char> text(reference.size());
  size_t count = 0;
  for (auto _ : state) {
    const auto& ids = inputs.Next();
    if (mode == Mode::Streaming || mode == Mode::BufferSweep) {
      if (!work.Check(state, DecodeStreaming(work, ids, window, text, count))) {
        break;
      }
    } else {
      count = 0;
      // 1 KiB of IDs is 256 tokens. Each chunk initializes fresh state and
      // can split a byte sequence or change the first token's decoded form.
      size_t chunk = mode == Mode::Chunked ? 256 : ids.size();
      for (size_t i = 0; i < ids.size(); i += chunk) {
        iree_host_size_t written = 0;
        auto status = iree_tokenizer_decode(
            work.tokenizer,
            iree_tokenizer_make_token_id_list(ids.data() + i,
                                              std::min(chunk, ids.size() - i)),
            IREE_TOKENIZER_DECODE_FLAG_NONE, {text.data(), text.size()},
            iree_allocator_system(), &written);
        if (!work.Check(state, status)) {
          break;
        }
        count += written;
      }
      if (state.skipped()) {
        break;
      }
    }
  }
  if (state.skipped()) {
    return;
  }
  if (mode != Mode::Chunked &&
      (count != expected ||
       !std::equal(reference.begin(), reference.begin() + expected,
                   text.begin()))) {
    work.Check(state,
               iree_make_status(IREE_STATUS_DATA_LOSS,
                                "text differs from whole-input streaming"));
    return;
  }
  state.SetBytesProcessed(state.iterations() * count);
  state.SetItemsProcessed(state.iterations() * corpus.tokens.size());
  state.counters["tokens"] = corpus.tokens.size();
  state.counters["output_bytes"] = count;
  if (mode == Mode::Chunked) {
    state.counters["chunks"] = (corpus.tokens.size() + 255) / 256;
  } else if (mode == Mode::BufferSweep) {
    state.counters["chunk_kb"] = window / 1024.0;
  }
}

void RegisterCorpus(const char* name, Corpus& corpus, Workspace& work,
                    bool sweep_decode = false) {
  const std::string prefix = std::string("BM_") + name + "_";
  auto add = [&](const char* suffix, auto run, Mode mode) {
    return benchmark::RegisterBenchmark(
               (prefix + suffix).c_str(),
               [&, run, mode](benchmark::State& state) {
                 if (work.Check(state, corpus.Prepare(work))) {
                   run(state, work, corpus, mode);
                 }
               })
        ->Unit(benchmark::kMillisecond);
  };
  add("EncodeStreaming", BenchmarkEncode, Mode::Streaming);
  add("EncodeOneShot", BenchmarkEncode, Mode::OneShot);
  add("Encode1KB", BenchmarkEncode, Mode::Chunked);
  // Sweep the initial transform allocation. Logical capacity is half its size.
  add("EncodeBufferSweep", BenchmarkEncode, Mode::BufferSweep)
      ->RangeMultiplier(2)
      ->Range(4096, 65536);
  add("DecodeStreaming", BenchmarkDecode, Mode::Streaming);
  add("DecodeOneShot", BenchmarkDecode, Mode::OneShot);
  add("Decode1KB", BenchmarkDecode, Mode::Chunked);
  if (sweep_decode) {
    // A smaller window can require more feeds or fail to fit a whole token.
    add("DecodeBufferSweep", BenchmarkDecode, Mode::BufferSweep)
        ->RangeMultiplier(4)
        ->Range(64, 1048576);
  }
}

}  // namespace

int main(int argc, char** argv) {
  iree_flags_set_usage("comprehensive_benchmark", R"help(
Measure encode and decode throughput for a local tokenizer.json or
.tiktoken file. Use an optimized build (--config=opt) for timing.

  comprehensive_benchmark --tokenizer_json=gpt2.json --ascii_text=prompts.txt \
    --benchmark_filter='^BM_ASCII_EncodeStreaming$' --benchmark_min_time=10x

The three text inputs default to repeated samples of about 256 KiB each.
--rotate reads 64 copies of the selected input at different addresses.
Whether that exceeds the last-level cache depends on the input and host.

Streaming reuses caller buffers. OneShot allocates state per request.
1KB starts a fresh request every 1 KiB of text or 256 IDs. BufferSweep
varies the initial encode ring or the decode output window in bytes.
Time covers a pass over the input. Items/s counts token IDs. Bytes/s
counts input text for encode and emitted text for decode.

Use --benchmark_list_tests to list rows, --benchmark_repetitions=N for
repeated measurements and --benchmark_out=results.json to save them.
)help");
  // Parse tokenizer flags first and leave Google Benchmark its arguments.
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_UNDEFINED_OK |
                               IREE_FLAGS_PARSE_MODE_CONTINUE_AFTER_HELP,
                           &argc, &argv);
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return EXIT_FAILURE;
  }

  Workspace work;
  Corpus ascii{FLAG_ascii_text, kAsciiSeed};
  Corpus cjk{FLAG_cjk_text, kCjkSeed};
  Corpus code{FLAG_code_text, kCodeSeed};
  RegisterCorpus("ASCII", ascii, work, /*sweep_decode=*/true);
  RegisterCorpus("CJK", cjk, work);
  RegisterCorpus("Code", code, work);
  benchmark::RegisterBenchmark("BM_StateInitDeinit", [&](benchmark::State&
                                                             state) {
    if (!work.Check(state, work.Load())) {
      return;
    }
    work.transform.resize(IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE);
    for (auto _ : state) {
      iree_tokenizer_encode_state_t* encoder = nullptr;
      if (!work.Check(state, work.InitializeEncoder(&encoder))) {
        break;
      }
      iree_tokenizer_encode_state_deinitialize(encoder);
    }
  })->Unit(benchmark::kNanosecond);

  // Google Benchmark calls no bodies when listing names or matching no rows.
  size_t rows = benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return rows && !work.failed ? EXIT_SUCCESS : EXIT_FAILURE;
}
