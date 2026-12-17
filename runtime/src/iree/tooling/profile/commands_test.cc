// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tooling/profile/commands.h"

#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"
#include "iree/tooling/profile/test_fixture.h"

namespace {

static iree_profile_command_options_t DefaultOptions() {
  iree_profile_command_options_t options;
  memset(&options, 0, sizeof(options));
  options.format = IREE_SV("text");
  options.filter = IREE_SV("*");
  options.output_path = IREE_SV("-");
  options.id = -1;
  options.host_allocator = iree_allocator_system();
  return options;
}

TEST(ProfileCommandValidationTest, AcceptsReportFormats) {
  iree_profile_command_options_t options = DefaultOptions();

  IREE_ASSERT_OK(iree_profile_command_validate_options(
      iree_profile_summary_command(), &options));

  IREE_ASSERT_OK(iree_profile_command_validate_options(
      iree_profile_statistics_command(), &options));

  options.format = IREE_SV("jsonl");
  IREE_ASSERT_OK(iree_profile_command_validate_options(
      iree_profile_summary_command(), &options));
  IREE_ASSERT_OK(iree_profile_command_validate_options(
      iree_profile_statistics_command(), &options));
}

TEST(ProfileCommandValidationTest, ExportUsesInterchangeFormat) {
  iree_profile_command_options_t options = DefaultOptions();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_profile_command_validate_options(
                            iree_profile_export_command(), &options));

  options.format = IREE_SV("ireeperf-jsonl");
  options.output_path = IREE_SV("profile.ireeperf.jsonl");
  IREE_ASSERT_OK(iree_profile_command_validate_options(
      iree_profile_export_command(), &options));
}

TEST(ProfileCommandValidationTest, RejectsOptionsUnusedByCommand) {
  iree_profile_command_options_t options = DefaultOptions();
  options.filter = IREE_SV("copy");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_profile_command_validate_options(
                            iree_profile_summary_command(), &options));

  options = DefaultOptions();
  options.output_path = IREE_SV("profile.ireeperf.jsonl");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_profile_command_validate_options(
                            iree_profile_cat_command(), &options));

  options = DefaultOptions();
  options.rocm_library_path = IREE_SV("/opt/rocm/lib");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_profile_command_validate_options(
                            iree_profile_dispatch_command(), &options));
}

TEST(ProfileCommandValidationTest, DetailRowsRequireJsonl) {
  iree_profile_command_options_t options = DefaultOptions();
  options.emit_dispatch_events = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_profile_command_validate_options(
                            iree_profile_dispatch_command(), &options));

  options.format = IREE_SV("jsonl");
  IREE_ASSERT_OK(iree_profile_command_validate_options(
      iree_profile_dispatch_command(), &options));

  options = DefaultOptions();
  options.emit_counter_samples = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_profile_command_validate_options(
                            iree_profile_counter_command(), &options));

  options.format = IREE_SV("jsonl");
  IREE_ASSERT_OK(iree_profile_command_validate_options(
      iree_profile_counter_command(), &options));
}

TEST(ProfileCommandValidationTest, RejectsDetailRowsOnWrongCommandFamily) {
  iree_profile_command_options_t options = DefaultOptions();
  options.format = IREE_SV("jsonl");
  options.emit_dispatch_events = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_profile_command_validate_options(
                            iree_profile_counter_command(), &options));

  options = DefaultOptions();
  options.format = IREE_SV("jsonl");
  options.emit_counter_samples = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_profile_command_validate_options(
                            iree_profile_dispatch_command(), &options));
}

TEST(ProfileCommandValidationTest, FindCommandUsesProvidedRegistry) {
  const iree_profile_command_t* const commands[] = {
      iree_profile_summary_command(),
      iree_profile_cat_command(),
  };

  EXPECT_EQ(iree_profile_summary_command(),
            iree_profile_find_command(commands, IREE_ARRAYSIZE(commands),
                                      IREE_SV("summary")));
  EXPECT_EQ(nullptr, iree_profile_find_command(
                         commands, IREE_ARRAYSIZE(commands), IREE_SV("att")));
}

static void CheckPackedReport(const iree_profile_command_t* command,
                              std::initializer_list<const char*> fields) {
  iree::testing::TempFilePath profile("packed", ".ireeprof");
  iree::testing::TempFilePath report(command->name, ".jsonl");
  const bool exporting = command == iree_profile_export_command();
  auto options = DefaultOptions();
  options.format = exporting ? IREE_SV("ireeperf-jsonl") : IREE_SV("jsonl");
  if (exporting) {
    options.output_path = report.path_view();
  }
  options.emit_counter_samples = command == iree_profile_counter_command();
  IREE_ASSERT_OK(iree_profile_command_validate_options(command, &options));

  // Each extra byte in the session name shifts all subsequent payloads by
  // one byte. None of these reports includes the name.
  std::string reference;
  for (size_t name_length = 1; name_length <= sizeof(uint64_t); ++name_length) {
    SCOPED_TRACE(name_length);
    IREE_ASSERT_OK(iree_profile_write_test_fixture(
        profile.path_view(), iree_make_string_view("xxxxxxxx", name_length),
        /*include_dispatch_events=*/true, /*unaligned_device_clock=*/false,
        /*duplicate_local_ids=*/false));

    // Export opens its own output file. Other commands borrow a stream.
    FILE* file = exporting ? stdout : fopen(report.path().c_str(), "wb");
    ASSERT_NE(file, nullptr);
    const iree_profile_command_invocation_t invocation = {profile.path_view(),
                                                          file, &options};
    IREE_EXPECT_OK(command->run(&invocation));
    if (!exporting) {
      EXPECT_EQ(0, ferror(file));
      ASSERT_EQ(0, fclose(file));
    }

    std::ifstream input(report.path(), std::ios::binary);
    ASSERT_TRUE(input.good());
    std::string actual(std::istreambuf_iterator<char>(input), {});
    if (name_length == 1) {
      for (const char* field : fields) {
        EXPECT_THAT(actual, ::testing::HasSubstr(field));
      }
      reference = actual;
    } else {
      EXPECT_EQ(reference, actual);
    }
  }
  EXPECT_TRUE(profile.Remove());
  EXPECT_TRUE(report.Remove());
}

TEST(ProfileCommandTest, PackedStatistics) {
  CheckPackedReport(iree_profile_statistics_command(),
                    {R"("row_type":"dispatch_function")",
                     R"("row_type":"queue_host_operation")",
                     R"("row_type":"queue_device_operation")",
                     R"("row_type":"host_execution_function")",
                     R"("row_type":"memory_lifecycle")"});
}

TEST(ProfileCommandTest, PackedCounters) {
  CheckPackedReport(
      iree_profile_counter_command(),
      {R"("values":[4328719365,17])", R"("stddev":1099511627776.000,)"});
}

TEST(ProfileCommandTest, PackedDispatch) {
  // Device durations are 40 and 4 ticks at 10 ns/tick. Host durations are
  // 30 and 10 ns. Each pair's sample deviation is its range divided by sqrt(2).
  CheckPackedReport(iree_profile_dispatch_command(),
                    {R"("avg_ticks":22.000,"stddev_ticks":25.456,)",
                     R"("avg_ns":220.000,"stddev_ns":254.558,)",
                     R"("avg_ns":20.000,"stddev_ns":14.142,)"});
}

TEST(ProfileCommandTest, PackedExport) {
  // The null value below carries the signaling NaN 0x7FF0000000000042.
  CheckPackedReport(
      iree_profile_export_command(),
      {R"("record_type":"clock_correlation")", R"("values":[4328719365,17])",
       R"("value":1.0000000000000002,)", R"("value":-0.0,)",
       R"("value":null,"value_bits":9218868437227405378)"});
}

}  // namespace
