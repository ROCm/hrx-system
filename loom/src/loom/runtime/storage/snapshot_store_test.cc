// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/storage/snapshot.h"
#include "loom/runtime/storage/spill_file.h"

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kUnlimited = UINT64_MAX;

class SnapshotStoreTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    directory_ = fs::path(::testing::TempDir()) /
                 (std::string("snapshot_store_") + info->name() + "_" +
                  std::to_string(loom_runtime_spill_process_id()));
    fs::remove_all(directory_);
    fs::create_directories(directory_);
  }

  void TearDown() override {
    for (loom_runtime_snapshot_t* snapshot : snapshots_) {
      loom_runtime_snapshot_release(snapshot);
    }
    for (loom_runtime_snapshot_store_t* store : stores_) {
      loom_runtime_snapshot_store_destroy(store);
    }
    fs::remove_all(directory_);
  }

  loom_runtime_snapshot_store_t* CreateStore(uint64_t budget,
                                             const char* name = "model",
                                             uint32_t shard = 0,
                                             uint64_t disk_budget = 0,
                                             uint64_t identity = 7) {
    const std::string directory = directory_.generic_string();
    loom_runtime_snapshot_store_options_t options = {};
    options.directory =
        iree_make_string_view(directory.data(), directory.size());
    options.prefix = iree_make_cstring_view(name);
    options.shard = shard;
    options.identity = identity;
    options.ram_budget_bytes = budget;
    options.disk_budget_bytes = disk_budget;
    loom_runtime_snapshot_store_t* store = nullptr;
    IREE_CHECK_OK(loom_runtime_snapshot_store_create(
        &options, iree_allocator_system(), &store));
    stores_.push_back(store);
    return store;
  }

  std::vector<uint8_t> Payload(size_t length, uint8_t seed) const {
    std::vector<uint8_t> data(length);
    for (size_t i = 0; i < length; ++i) {
      data[i] = static_cast<uint8_t>(seed + i * 13);
    }
    return data;
  }

  loom_runtime_snapshot_t* Park(loom_runtime_snapshot_store_t* store,
                                size_t length, uint8_t seed,
                                const char* tag = nullptr) {
    const std::vector<uint8_t> data = Payload(length, seed);
    loom_runtime_snapshot_t* snapshot = nullptr;
    IREE_CHECK_OK(loom_runtime_snapshot_create_from_bytes(
        data.data(), data.size(), iree_allocator_system(), &snapshot));
    if (tag) {
      IREE_CHECK_OK(loom_runtime_snapshot_set_tag(
          snapshot, iree_make_const_byte_span(tag, strlen(tag))));
    }
    snapshots_.push_back(snapshot);
    loom_runtime_snapshot_park(store, snapshot);
    loom_runtime_snapshot_store_flush(store);
    return snapshot;
  }

  void Release(loom_runtime_snapshot_t* snapshot) {
    for (auto& tracked : snapshots_) {
      if (tracked == snapshot) {
        tracked = nullptr;
      }
    }
    loom_runtime_snapshot_release(snapshot);
  }

  size_t FileCount() const { return Files().size(); }

  std::vector<fs::path> Files() const {
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(directory_)) {
      if (entry.path().extension() == ".kvspill") {
        files.push_back(entry.path());
      }
    }
    return files;
  }

  void Destroy(loom_runtime_snapshot_store_t* store) {
    for (auto& tracked : stores_) {
      if (tracked == store) {
        tracked = nullptr;
      }
    }
    loom_runtime_snapshot_store_destroy(store);
  }

  static std::string Tag(const loom_runtime_snapshot_t* snapshot) {
    const iree_const_byte_span_t tag = loom_runtime_snapshot_tag(snapshot);
    return std::string(reinterpret_cast<const char*>(tag.data),
                       tag.data_length);
  }

  fs::path directory_;
  std::vector<loom_runtime_snapshot_t*> snapshots_;
  std::vector<loom_runtime_snapshot_store_t*> stores_;
};

TEST_F(SnapshotStoreTest, FifoSpillsOldestParkFirst) {
  loom_runtime_snapshot_store_t* store = CreateStore(100);
  loom_runtime_snapshot_t* a = Park(store, 40, 1);
  loom_runtime_snapshot_t* b = Park(store, 40, 2);
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(a));
  loom_runtime_snapshot_t* c = Park(store, 40, 3);
  EXPECT_FALSE(loom_runtime_snapshot_is_resident(a));
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(b));
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(c));
  loom_runtime_snapshot_t* d = Park(store, 40, 4);
  EXPECT_FALSE(loom_runtime_snapshot_is_resident(b));
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(c));
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(d));
}

TEST_F(SnapshotStoreTest, AccountingIsExactAndBudgetHoldsAfterEveryPark) {
  loom_runtime_snapshot_store_t* store = CreateStore(100);
  const size_t sizes[] = {30, 50, 10, 80, 20, 60};
  uint64_t expected_ram = 0, expected_disk = 0;
  for (size_t i = 0; i < std::size(sizes); ++i) {
    Park(store, sizes[i], static_cast<uint8_t>(i));
    const loom_runtime_snapshot_store_stats_t stats =
        loom_runtime_snapshot_store_stats(store);
    EXPECT_LE(stats.ram_bytes, 100u);
    EXPECT_EQ(stats.ram_bytes + stats.disk_bytes,
              expected_ram + expected_disk + sizes[i]);
    EXPECT_EQ(stats.ram_count + stats.disk_count, i + 1);
    expected_ram = stats.ram_bytes;
    expected_disk = stats.disk_bytes;
  }
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.ram_bytes + stats.disk_bytes, 250u);
  EXPECT_EQ(stats.disk_count, stats.spills);
  EXPECT_EQ(FileCount(), stats.disk_count);
  EXPECT_EQ(stats.spill_failures, 0u);
}

TEST_F(SnapshotStoreTest, UnlimitedBudgetWritesNothing) {
  loom_runtime_snapshot_store_t* store = CreateStore(kUnlimited);
  for (uint8_t i = 0; i < 8; ++i) {
    Park(store, 1000, i);
  }
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.spills, 0u);
  EXPECT_EQ(stats.disk_count, 0u);
  EXPECT_EQ(stats.ram_count, 8u);
  EXPECT_EQ(stats.ram_bytes, 8000u);
  EXPECT_EQ(FileCount(), 0u);
}

TEST_F(SnapshotStoreTest, ZeroBudgetWritesEveryPark) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  for (uint8_t i = 0; i < 5; ++i) {
    loom_runtime_snapshot_t* snapshot = Park(store, 100, i);
    EXPECT_FALSE(loom_runtime_snapshot_is_resident(snapshot));
  }
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.ram_bytes, 0u);
  EXPECT_EQ(stats.disk_count, 5u);
  EXPECT_EQ(stats.spills, 5u);
  EXPECT_EQ(FileCount(), 5u);
}

TEST_F(SnapshotStoreTest, OversizeSnapshotGoesStraightToDiskLeavingOthers) {
  loom_runtime_snapshot_store_t* store = CreateStore(100);
  loom_runtime_snapshot_t* small = Park(store, 60, 1);
  loom_runtime_snapshot_t* large = Park(store, 500, 2);
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(small));
  EXPECT_FALSE(loom_runtime_snapshot_is_resident(large));
  EXPECT_EQ(loom_runtime_snapshot_size(large), 500u);
}

TEST_F(SnapshotStoreTest, LoadRestoresExactBytesAndCountsTheRestore) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  loom_runtime_snapshot_t* snapshot = Park(store, 777, 9);
  ASSERT_FALSE(loom_runtime_snapshot_is_resident(snapshot));
  IREE_ASSERT_OK(loom_runtime_snapshot_load(snapshot));
  ASSERT_TRUE(loom_runtime_snapshot_is_resident(snapshot));
  const std::vector<uint8_t> expected = Payload(777, 9);
  EXPECT_EQ(std::vector<uint8_t>(loom_runtime_snapshot_data(snapshot),
                                 loom_runtime_snapshot_data(snapshot) + 777),
            expected);
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.restores, 1u);
}

TEST_F(SnapshotStoreTest, LoadingResidentSnapshotIsFree) {
  loom_runtime_snapshot_store_t* store = CreateStore(kUnlimited);
  loom_runtime_snapshot_t* snapshot = Park(store, 10, 1);
  IREE_ASSERT_OK(loom_runtime_snapshot_load(snapshot));
  EXPECT_EQ(loom_runtime_snapshot_store_stats(store).restores, 0u);
}

TEST_F(SnapshotStoreTest, WokenSnapshotReentersAsNewestAndPushesOlderOut) {
  loom_runtime_snapshot_store_t* store = CreateStore(80);
  loom_runtime_snapshot_t* a = Park(store, 40, 1);
  loom_runtime_snapshot_t* b = Park(store, 40, 2);
  loom_runtime_snapshot_t* c = Park(store, 40, 3);
  ASSERT_FALSE(loom_runtime_snapshot_is_resident(a));
  IREE_ASSERT_OK(loom_runtime_snapshot_load(a));
  loom_runtime_snapshot_store_flush(store);
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(a));
  EXPECT_FALSE(loom_runtime_snapshot_is_resident(b));
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(c));
  loom_runtime_snapshot_t* d = Park(store, 40, 4);
  EXPECT_FALSE(loom_runtime_snapshot_is_resident(c));
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(a));
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(d));
  EXPECT_LE(loom_runtime_snapshot_store_stats(store).ram_bytes, 80u);
}

TEST_F(SnapshotStoreTest, WokenSnapshotLargerThanBudgetStaysUntilReleased) {
  loom_runtime_snapshot_store_t* store = CreateStore(50);
  loom_runtime_snapshot_t* small = Park(store, 30, 1);
  loom_runtime_snapshot_t* large = Park(store, 200, 2);
  IREE_ASSERT_OK(loom_runtime_snapshot_load(large));
  loom_runtime_snapshot_store_flush(store);
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(large));
  EXPECT_FALSE(loom_runtime_snapshot_is_resident(small));
  Release(large);
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.ram_bytes, 0u);
  EXPECT_EQ(stats.disk_count, 1u);
}

TEST_F(SnapshotStoreTest, CorruptFileFailsOnlyThatWake) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  loom_runtime_snapshot_t* a = Park(store, 256, 1);
  loom_runtime_snapshot_t* b = Park(store, 256, 2);
  std::vector<fs::path> files = Files();
  ASSERT_EQ(files.size(), 2u);
  std::sort(files.begin(), files.end());
  {
    std::fstream file(files[0],
                      std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(-4, std::ios::end);
    file.put('\x7f');
  }
  const loom_runtime_snapshot_store_stats_t before =
      loom_runtime_snapshot_store_stats(store);
  size_t failures = 0;
  for (loom_runtime_snapshot_t* snapshot : {a, b}) {
    iree_status_t status = loom_runtime_snapshot_load(snapshot);
    if (!iree_status_is_ok(status)) {
      EXPECT_TRUE(iree_status_is_data_loss(status));
      EXPECT_FALSE(loom_runtime_snapshot_is_resident(snapshot));
      ++failures;
      iree_status_ignore(status);
    } else {
      EXPECT_TRUE(loom_runtime_snapshot_is_resident(snapshot));
    }
  }
  EXPECT_EQ(failures, 1u);
  const loom_runtime_snapshot_store_stats_t after =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(after.disk_count, before.disk_count - 1);
  EXPECT_EQ(after.restores, before.restores + 1);
}

TEST_F(SnapshotStoreTest, TruncatedFileFailsOnlyItsOwnerAndStoreKeepsWorking) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  std::vector<loom_runtime_snapshot_t*> parked;
  for (uint8_t i = 0; i < 8; ++i) {
    parked.push_back(Park(store, 512, i));
  }
  const std::vector<fs::path> files = Files();
  ASSERT_EQ(files.size(), parked.size());
  loom_runtime_snapshot_t* victim = parked[3];
  for (const fs::path& file : files) {
    if (file.filename().generic_string().find(".g4.") != std::string::npos) {
      fs::resize_file(file, fs::file_size(file) / 2);
    }
  }

  iree_status_t failure = loom_runtime_snapshot_load(victim);
  EXPECT_TRUE(iree_status_is_data_loss(failure));
  EXPECT_NE(iree::Status(std::move(failure)).ToString().find(".g4."),
            std::string::npos);
  EXPECT_FALSE(loom_runtime_snapshot_is_resident(victim));

  for (size_t i = 0; i < parked.size(); ++i) {
    if (parked[i] == victim) {
      continue;
    }
    IREE_ASSERT_OK(loom_runtime_snapshot_load(parked[i]));
    EXPECT_EQ(std::vector<uint8_t>(loom_runtime_snapshot_data(parked[i]),
                                   loom_runtime_snapshot_data(parked[i]) + 512),
              Payload(512, static_cast<uint8_t>(i)));
  }
  iree_status_t again = loom_runtime_snapshot_load(victim);
  EXPECT_TRUE(iree_status_is_data_loss(again));
  iree_status_ignore(again);

  loom_runtime_snapshot_t* fresh = Park(store, 512, 99);
  EXPECT_FALSE(loom_runtime_snapshot_is_resident(fresh));
  IREE_ASSERT_OK(loom_runtime_snapshot_load(fresh));

  for (loom_runtime_snapshot_t* snapshot : parked) {
    if (snapshot != victim) {
      Release(snapshot);
    }
  }
  Release(victim);
  Release(fresh);
  loom_runtime_snapshot_store_flush(store);
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.ram_count + stats.disk_count, 0u);
  EXPECT_EQ(FileCount(), 0u);
}

TEST_F(SnapshotStoreTest, ConcurrentVerifiesAndParksKeepTheStoreConsistent) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  loom_runtime_snapshot_t* shared = Park(store, 4096, 5);
  std::atomic<int> failures{0};
  auto verify = [&] {
    for (int i = 0; i < 3000; ++i) {
      iree_status_t status = loom_runtime_snapshot_load(shared);
      failures += !iree_status_is_ok(status);
      iree_status_ignore(status);
    }
  };
  auto churn = [&] {
    for (int i = 0; i < 3000; ++i) {
      const std::vector<uint8_t> data = Payload(1024, static_cast<uint8_t>(i));
      loom_runtime_snapshot_t* temporary = nullptr;
      iree_status_t status = loom_runtime_snapshot_create_from_bytes(
          data.data(), data.size(), iree_allocator_system(), &temporary);
      if (!iree_status_is_ok(status)) {
        ++failures;
        iree_status_ignore(status);
        continue;
      }
      loom_runtime_snapshot_park(store, temporary);
      loom_runtime_snapshot_release(temporary);
    }
  };
  std::thread first(verify), second(verify), third(churn);
  first.join();
  second.join();
  third.join();
  EXPECT_EQ(failures.load(), 0);
  IREE_ASSERT_OK(loom_runtime_snapshot_load(shared));
  EXPECT_EQ(std::vector<uint8_t>(loom_runtime_snapshot_data(shared),
                                 loom_runtime_snapshot_data(shared) + 4096),
            Payload(4096, 5));
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.ram_count + stats.disk_count, 1u);
  EXPECT_EQ(stats.ram_bytes + stats.disk_bytes, 4096u);
}

TEST_F(SnapshotStoreTest, PrefetchReadsOffTheCallerAndPinsTheWake) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  std::atomic<int> wakes{0};
  loom_runtime_snapshot_t* a = Park(store, 300, 1);
  ASSERT_FALSE(loom_runtime_snapshot_is_resident(a));
  loom_runtime_snapshot_store_set_observer(
      store, {[](void* user_data) {
                static_cast<std::atomic<int>*>(user_data)->fetch_add(1);
              },
              &wakes});
  bool resident = true;
  IREE_ASSERT_OK(loom_runtime_snapshot_prefetch(a, &resident));
  loom_runtime_snapshot_store_flush(store);
  EXPECT_EQ(wakes.load(), 1);
  IREE_ASSERT_OK(loom_runtime_snapshot_prefetch(a, &resident));
  EXPECT_TRUE(resident);
  Park(store, 300, 2);
  Park(store, 300, 3);
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(a));
  EXPECT_EQ(std::vector<uint8_t>(loom_runtime_snapshot_data(a),
                                 loom_runtime_snapshot_data(a) + 300),
            Payload(300, 1));
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.restores, 1u);
  EXPECT_EQ(stats.ram_bytes, 300u);
  EXPECT_EQ(stats.disk_count, 2u);
  EXPECT_EQ(FileCount(), 2u);
}

TEST_F(SnapshotStoreTest, APrefetchReadRunsAheadOfQueuedWrites) {
  constexpr size_t kLarge = 4 << 20;
  loom_runtime_snapshot_store_t* store = CreateStore(9 * kLarge + (64 << 10));
  const std::vector<uint8_t> small = Payload(4096, 1);
  loom_runtime_snapshot_t* woken = nullptr;
  IREE_ASSERT_OK(loom_runtime_snapshot_store_create_from_bytes(
      store, false, small.data(), small.size(), iree_allocator_system(),
      &woken));
  snapshots_.push_back(woken);
  IREE_ASSERT_OK(
      loom_runtime_snapshot_set_tag(woken, {(const uint8_t*)"w", 1}));
  loom_runtime_snapshot_park(store, woken);
  IREE_ASSERT_OK(loom_runtime_snapshot_persist(woken));
  ASSERT_FALSE(loom_runtime_snapshot_is_resident(woken));

  const std::string directory = directory_.generic_string();
  iree_string_builder_t builder;
  iree_string_builder_initialize(iree_allocator_system(), &builder);
  IREE_ASSERT_OK(loom_runtime_spill_file_format_path(
      iree_make_string_view(directory.data(), directory.size()),
      IREE_SV("model"), 0, 2, &builder));
  const std::string stalled =
      std::string(iree_string_builder_buffer(&builder)) + ".tmp";
  iree_string_builder_deinitialize(&builder);
  ASSERT_EQ(mkfifo(stalled.c_str(), 0600), 0);

  for (uint8_t i = 0; i < 9; ++i) {
    const std::vector<uint8_t> data = Payload(kLarge, (uint8_t)(i + 2));
    loom_runtime_snapshot_t* snapshot = nullptr;
    IREE_ASSERT_OK(loom_runtime_snapshot_store_create_from_bytes(
        store, false, data.data(), data.size(), iree_allocator_system(),
        &snapshot));
    snapshots_.push_back(snapshot);
    loom_runtime_snapshot_park(store, snapshot);
  }
  struct Observation {
    fs::path directory;
    loom_runtime_snapshot_t* woken;
    std::atomic<int> files_at_wake{-1};
  } observation{directory_, woken};
  loom_runtime_snapshot_store_set_observer(
      store, {[](void* user_data) {
                auto* observation = static_cast<Observation*>(user_data);
                if (observation->files_at_wake.load() >= 0 ||
                    !loom_runtime_snapshot_data(observation->woken)) {
                  return;
                }
                int files = 0;
                for (const auto& entry :
                     fs::directory_iterator(observation->directory)) {
                  files += entry.path().extension() == ".kvspill";
                }
                observation->files_at_wake.store(files);
              },
              &observation});
  bool resident = true;
  IREE_ASSERT_OK(loom_runtime_snapshot_prefetch(woken, &resident));
  EXPECT_FALSE(resident);
  std::thread drain([&] {
    FILE* file = fopen(stalled.c_str(), "rb");
    if (file) {
      char buffer[4096];
      while (fread(buffer, 1, sizeof(buffer), file) > 0) {
      }
      fclose(file);
    }
  });
  drain.join();
  loom_runtime_snapshot_store_flush(store);
  loom_runtime_snapshot_store_set_observer(store, {});
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.spills, 2u);
  EXPECT_EQ(observation.files_at_wake.load(), 1);
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(woken));
  EXPECT_EQ(std::vector<uint8_t>(loom_runtime_snapshot_data(woken),
                                 loom_runtime_snapshot_data(woken) + 4096),
            small);
  EXPECT_LE(stats.host_peak_bytes, stats.ram_budget_bytes);
}

TEST_F(SnapshotStoreTest, PrefetchReportsAFailedReadOnceThenRetries) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  loom_runtime_snapshot_t* a = Park(store, 256, 1);
  for (const fs::path& file : Files()) {
    fs::resize_file(file, fs::file_size(file) / 2);
  }
  for (int attempt = 0; attempt < 2; ++attempt) {
    bool resident = true;
    IREE_ASSERT_OK(loom_runtime_snapshot_prefetch(a, &resident));
    EXPECT_FALSE(resident);
    loom_runtime_snapshot_store_flush(store);
    iree_status_t status = loom_runtime_snapshot_prefetch(a, &resident);
    EXPECT_TRUE(iree_status_is_data_loss(status));
    iree_status_ignore(status);
    EXPECT_FALSE(loom_runtime_snapshot_is_resident(a));
  }
  EXPECT_EQ(loom_runtime_snapshot_store_stats(store).disk_count, 1u);
}

TEST_F(SnapshotStoreTest, LoadDuringABackgroundWriteKeepsThePayload) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  for (uint8_t i = 0; i < 16; ++i) {
    const std::vector<uint8_t> data = Payload(1 << 16, i);
    loom_runtime_snapshot_t* snapshot = nullptr;
    IREE_ASSERT_OK(loom_runtime_snapshot_create_from_bytes(
        data.data(), data.size(), iree_allocator_system(), &snapshot));
    snapshots_.push_back(snapshot);
    loom_runtime_snapshot_park(store, snapshot);
    IREE_ASSERT_OK(loom_runtime_snapshot_load(snapshot));
    EXPECT_EQ(std::vector<uint8_t>(
                  loom_runtime_snapshot_data(snapshot),
                  loom_runtime_snapshot_data(snapshot) + data.size()),
              data);
  }
  loom_runtime_snapshot_store_flush(store);
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.ram_count + stats.disk_count, 16u);
  EXPECT_EQ(stats.disk_count, static_cast<uint64_t>(FileCount()));
}

TEST_F(SnapshotStoreTest, ReleaseDuringABackgroundWriteLeavesNoFile) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  for (uint8_t i = 0; i < 16; ++i) {
    const std::vector<uint8_t> data = Payload(1 << 16, i);
    loom_runtime_snapshot_t* snapshot = nullptr;
    IREE_ASSERT_OK(loom_runtime_snapshot_create_from_bytes(
        data.data(), data.size(), iree_allocator_system(), &snapshot));
    loom_runtime_snapshot_park(store, snapshot);
    loom_runtime_snapshot_release(snapshot);
  }
  loom_runtime_snapshot_store_flush(store);
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.ram_count + stats.disk_count, 0u);
  EXPECT_EQ(stats.ram_bytes + stats.disk_bytes, 0u);
  EXPECT_EQ(FileCount(), 0u);
}

TEST_F(SnapshotStoreTest, DestroyAbandonsQueuedWrites) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  for (uint8_t i = 0; i < 16; ++i) {
    const std::vector<uint8_t> data = Payload(1 << 16, i);
    loom_runtime_snapshot_t* snapshot = nullptr;
    IREE_ASSERT_OK(loom_runtime_snapshot_create_from_bytes(
        data.data(), data.size(), iree_allocator_system(), &snapshot));
    snapshots_.push_back(snapshot);
    loom_runtime_snapshot_park(store, snapshot);
  }
  loom_runtime_snapshot_store_destroy(store);
  stores_.clear();
  EXPECT_EQ(FileCount(), 0u);
  for (loom_runtime_snapshot_t* snapshot : snapshots_) {
    iree_status_t status = loom_runtime_snapshot_load(snapshot);
    EXPECT_TRUE(iree_status_is_ok(status) ||
                iree_status_is_failed_precondition(status));
    iree_status_ignore(status);
  }
}

TEST_F(SnapshotStoreTest, MissingFileFailsCleanlyAndLeavesOthersIntact) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  loom_runtime_snapshot_t* a = Park(store, 64, 1);
  loom_runtime_snapshot_t* b = Park(store, 64, 2);
  for (const fs::path& file : Files()) {
    fs::remove(file);
    break;
  }
  size_t failures = 0;
  for (loom_runtime_snapshot_t* snapshot : {a, b}) {
    iree_status_t status = loom_runtime_snapshot_load(snapshot);
    failures += !iree_status_is_ok(status);
    iree_status_ignore(status);
  }
  EXPECT_EQ(failures, 1u);
  EXPECT_EQ(loom_runtime_snapshot_store_stats(store).restores, 1u);
}

TEST_F(SnapshotStoreTest, ReleaseRemovesFileAndAccounting) {
  loom_runtime_snapshot_store_t* store = CreateStore(100);
  loom_runtime_snapshot_t* a = Park(store, 80, 1);
  loom_runtime_snapshot_t* b = Park(store, 80, 2);
  ASSERT_EQ(FileCount(), 1u);
  Release(a);
  EXPECT_EQ(FileCount(), 0u);
  loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.disk_count, 0u);
  EXPECT_EQ(stats.disk_bytes, 0u);
  Release(b);
  stats = loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.ram_count, 0u);
  EXPECT_EQ(stats.ram_bytes, 0u);
}

TEST_F(SnapshotStoreTest, DestroyRemovesFilesOfSpilledSnapshots) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  loom_runtime_snapshot_t* snapshot = Park(store, 64, 1);
  ASSERT_EQ(FileCount(), 1u);
  loom_runtime_snapshot_store_destroy(store);
  stores_.clear();
  EXPECT_EQ(FileCount(), 0u);
  iree_status_t status = loom_runtime_snapshot_load(snapshot);
  EXPECT_TRUE(iree_status_is_failed_precondition(status));
  iree_status_ignore(status);
}

TEST_F(SnapshotStoreTest, ShardsSharingADirectoryNeverCollide) {
  loom_runtime_snapshot_store_t* shard0 = CreateStore(0, "model", 0);
  loom_runtime_snapshot_store_t* shard1 = CreateStore(0, "model", 1);
  loom_runtime_snapshot_t* a = Park(shard0, 128, 1);
  loom_runtime_snapshot_t* b = Park(shard1, 128, 2);
  EXPECT_EQ(FileCount(), 2u);
  IREE_ASSERT_OK(loom_runtime_snapshot_load(a));
  IREE_ASSERT_OK(loom_runtime_snapshot_load(b));
  EXPECT_EQ(std::vector<uint8_t>(loom_runtime_snapshot_data(a),
                                 loom_runtime_snapshot_data(a) + 128),
            Payload(128, 1));
  EXPECT_EQ(std::vector<uint8_t>(loom_runtime_snapshot_data(b),
                                 loom_runtime_snapshot_data(b) + 128),
            Payload(128, 2));
}

TEST_F(SnapshotStoreTest,
       PersistedSnapshotsAreRecoveredOldestFirstAfterRestart) {
  loom_runtime_snapshot_store_t* store = CreateStore(kUnlimited);
  loom_runtime_snapshot_t* first = Park(store, 96, 1, "first");
  loom_runtime_snapshot_t* second = Park(store, 64, 2, "second");
  loom_runtime_snapshot_t* untagged = Park(store, 32, 3);
  EXPECT_EQ(FileCount(), 0u);
  IREE_ASSERT_OK(loom_runtime_snapshot_persist(first));
  IREE_ASSERT_OK(loom_runtime_snapshot_persist(second));
  IREE_ASSERT_OK(loom_runtime_snapshot_persist(untagged));
  EXPECT_EQ(FileCount(), 2u);
  Release(first);
  Release(second);
  Release(untagged);
  Destroy(store);
  EXPECT_EQ(FileCount(), 2u);

  store = CreateStore(kUnlimited);
  loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.disk_count, 2u);
  EXPECT_EQ(stats.disk_bytes, 160u);
  loom_runtime_snapshot_t* a = loom_runtime_snapshot_store_recover(store);
  loom_runtime_snapshot_t* b = loom_runtime_snapshot_store_recover(store);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  snapshots_.push_back(a);
  snapshots_.push_back(b);
  EXPECT_EQ(loom_runtime_snapshot_store_recover(store), nullptr);
  EXPECT_EQ(Tag(a), "first");
  EXPECT_EQ(Tag(b), "second");
  IREE_ASSERT_OK(loom_runtime_snapshot_load(a));
  EXPECT_EQ(std::vector<uint8_t>(loom_runtime_snapshot_data(a),
                                 loom_runtime_snapshot_data(a) + 96),
            Payload(96, 1));
  Release(a);
  Release(b);
  EXPECT_EQ(FileCount(), 0u);
}

TEST_F(SnapshotStoreTest, UnrecoveredFilesSurviveTheStore) {
  loom_runtime_snapshot_store_t* store = CreateStore(0);
  loom_runtime_snapshot_t* snapshot = Park(store, 64, 1, "kept");
  IREE_ASSERT_OK(loom_runtime_snapshot_persist(snapshot));
  Release(snapshot);
  Destroy(store);
  Destroy(CreateStore(0));
  EXPECT_EQ(FileCount(), 1u);
}

TEST_F(SnapshotStoreTest, AnotherIdentityRemovesTheFilesAtCreation) {
  loom_runtime_snapshot_store_t* store = CreateStore(0, "model", 0, 0, 7);
  loom_runtime_snapshot_t* snapshot = Park(store, 64, 1, "old");
  IREE_ASSERT_OK(loom_runtime_snapshot_persist(snapshot));
  Release(snapshot);
  Destroy(store);
  ASSERT_EQ(FileCount(), 1u);
  store = CreateStore(0, "model", 0, 0, 8);
  EXPECT_EQ(FileCount(), 0u);
  EXPECT_EQ(loom_runtime_snapshot_store_recover(store), nullptr);
}

TEST_F(SnapshotStoreTest, TwoPrefixesKeepTheirOwnFilesAcrossRestart) {
  loom_runtime_snapshot_store_t* a = CreateStore(0, "alpha");
  loom_runtime_snapshot_store_t* b = CreateStore(0, "beta");
  loom_runtime_snapshot_t* x = Park(a, 64, 1, "x");
  loom_runtime_snapshot_t* y = Park(b, 64, 2, "y");
  IREE_ASSERT_OK(loom_runtime_snapshot_persist(x));
  IREE_ASSERT_OK(loom_runtime_snapshot_persist(y));
  Release(x);
  Release(y);
  Destroy(a);
  Destroy(b);
  b = CreateStore(0, "beta");
  loom_runtime_snapshot_t* recovered = loom_runtime_snapshot_store_recover(b);
  ASSERT_NE(recovered, nullptr);
  snapshots_.push_back(recovered);
  EXPECT_EQ(Tag(recovered), "y");
  EXPECT_EQ(loom_runtime_snapshot_store_recover(b), nullptr);
  EXPECT_EQ(FileCount(), 2u);
}

TEST_F(SnapshotStoreTest, OneStoreOwnsAPrefixAndShard) {
  CreateStore(0, "model", 0);
  const std::string directory = directory_.generic_string();
  loom_runtime_snapshot_store_options_t options = {};
  options.directory = iree_make_string_view(directory.data(), directory.size());
  options.prefix = IREE_SV("model");
  loom_runtime_snapshot_store_t* store = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ALREADY_EXISTS,
                        loom_runtime_snapshot_store_create(
                            &options, iree_allocator_system(), &store));
  EXPECT_EQ(store, nullptr);
  options.prefix = IREE_SV("../model");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_runtime_snapshot_store_create(
                            &options, iree_allocator_system(), &store));
}

TEST_F(SnapshotStoreTest,
       DiskBudgetRemovesTheOldestFilesWhoseOwnersFindThemLost) {
  loom_runtime_snapshot_store_t* store = CreateStore(0, "model", 0, 200);
  loom_runtime_snapshot_t* a = Park(store, 80, 1);
  loom_runtime_snapshot_t* b = Park(store, 80, 2);
  EXPECT_EQ(FileCount(), 2u);
  loom_runtime_snapshot_t* c = Park(store, 80, 3);
  loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.disk_count, 2u);
  EXPECT_EQ(stats.disk_bytes, 160u);
  EXPECT_EQ(stats.discards, 1u);
  EXPECT_EQ(stats.disk_budget_bytes, 200u);
  EXPECT_EQ(FileCount(), 2u);
  bool resident = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        loom_runtime_snapshot_prefetch(a, &resident));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND, loom_runtime_snapshot_load(a));
  IREE_ASSERT_OK(loom_runtime_snapshot_load(b));
  IREE_ASSERT_OK(loom_runtime_snapshot_load(c));
  Release(a);
  stats = loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.disk_count + stats.ram_count, 2u);
}

TEST_F(SnapshotStoreTest, TheDiskBudgetNeverRemovesALiveSnapshot) {
  loom_runtime_snapshot_store_t* store = CreateStore(0, "model", 0, 200);
  loom_runtime_snapshot_t* live = Park(store, 80, 1);
  loom_runtime_snapshot_set_live(live, true);
  loom_runtime_snapshot_t* idle = Park(store, 80, 2);
  loom_runtime_snapshot_t* newest = Park(store, 80, 3);
  loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.discards, 1u);
  EXPECT_EQ(stats.disk_bytes, 160u);
  IREE_ASSERT_OK(loom_runtime_snapshot_load(live));
  EXPECT_EQ(std::vector<uint8_t>(loom_runtime_snapshot_data(live),
                                 loom_runtime_snapshot_data(live) + 80),
            Payload(80, 1));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        loom_runtime_snapshot_load(idle));
  IREE_ASSERT_OK(loom_runtime_snapshot_load(newest));
}

TEST_F(SnapshotStoreTest, ALiveSnapshotTheDiskCannotHoldStaysInRam) {
  loom_runtime_snapshot_store_t* store = CreateStore(0, "model", 0, 100);
  loom_runtime_snapshot_t* live = Park(store, 80, 1);
  loom_runtime_snapshot_set_live(live, true);
  loom_runtime_snapshot_t* next = Park(store, 80, 2);
  EXPECT_FALSE(loom_runtime_snapshot_is_resident(live));
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(next));
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.discards, 0u);
  EXPECT_EQ(stats.spill_failures, 1u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        loom_runtime_snapshot_load(live));
  Release(next);
  IREE_ASSERT_OK(loom_runtime_snapshot_load(live));
}

TEST_F(SnapshotStoreTest, ASnapshotLargerThanTheDiskBudgetStaysInRam) {
  loom_runtime_snapshot_store_t* store = CreateStore(0, "model", 0, 50);
  loom_runtime_snapshot_t* snapshot = Park(store, 80, 1);
  EXPECT_EQ(FileCount(), 0u);
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(snapshot));
  EXPECT_EQ(loom_runtime_snapshot_store_stats(store).spill_failures, 1u);
}

TEST_F(SnapshotStoreTest, CreateRejectsMissingDirectory) {
  const std::string missing = (directory_ / "absent").generic_string();
  loom_runtime_snapshot_store_options_t options = {};
  options.directory = iree_make_string_view(missing.data(), missing.size());
  options.prefix = IREE_SV("model");
  loom_runtime_snapshot_store_t* store = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        loom_runtime_snapshot_store_create(
                            &options, iree_allocator_system(), &store));
  EXPECT_EQ(store, nullptr);
}

TEST_F(SnapshotStoreTest, StatsReportBudgetAndHostMemoryItWasDerivedFrom) {
  const std::string directory = directory_.generic_string();
  loom_runtime_snapshot_store_options_t options = {};
  options.directory = iree_make_string_view(directory.data(), directory.size());
  options.prefix = IREE_SV("model");
  options.ram_budget_bytes = 250;
  options.host_memory_bytes = 1000;
  loom_runtime_snapshot_store_t* store = nullptr;
  IREE_ASSERT_OK(loom_runtime_snapshot_store_create(
      &options, iree_allocator_system(), &store));
  stores_.push_back(store);
  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.ram_budget_bytes, 250u);
  EXPECT_EQ(stats.host_memory_bytes, 1000u);
}

// Counts the live bytes of allocations at least |threshold| long, which in
// these tests are exactly the snapshot payloads and read buffers.
class PayloadAllocator {
 public:
  explicit PayloadAllocator(size_t threshold) : threshold_(threshold) {}

  iree_allocator_t allocator() { return {this, &PayloadAllocator::Control}; }

  uint64_t live() const { return live_.load(); }
  uint64_t peak() const { return peak_.load(); }

 private:
  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* params, void** inout_ptr) {
    auto* allocator = static_cast<PayloadAllocator*>(self);
    const iree_allocator_t system = iree_allocator_system();
    void* old_ptr = *inout_ptr;
    if (command == IREE_ALLOCATOR_COMMAND_FREE ||
        command == IREE_ALLOCATOR_COMMAND_REALLOC) {
      allocator->Forget(old_ptr);
    }
    IREE_RETURN_IF_ERROR(system.ctl(system.self, command, params, inout_ptr));
    if (command != IREE_ALLOCATOR_COMMAND_FREE &&
        command != IREE_ALLOCATOR_COMMAND_TRIM) {
      allocator->Remember(
          *inout_ptr, static_cast<const iree_allocator_alloc_params_t*>(params)
                          ->byte_length);
    }
    return iree_ok_status();
  }

  void Remember(void* ptr, size_t length) {
    if (length < threshold_) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    sizes_[ptr] = length;
    const uint64_t live = live_.fetch_add(length) + length;
    uint64_t peak = peak_.load();
    while (live > peak && !peak_.compare_exchange_weak(peak, live)) {
    }
  }

  void Forget(void* ptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = sizes_.find(ptr);
    if (it != sizes_.end()) {
      live_.fetch_sub(it->second);
      sizes_.erase(it);
    }
  }

  const size_t threshold_;
  std::mutex mutex_;
  std::unordered_map<void*, size_t> sizes_;
  std::atomic<uint64_t> live_{0};
  std::atomic<uint64_t> peak_{0};
};

class SnapshotBudgetTest : public SnapshotStoreTest {
 protected:
  static constexpr size_t kUnit = 64 * 1024;

  // Outlives TearDown, which releases payloads it allocated.
  PayloadAllocator payloads{kUnit};

  std::string PartialPath(uint64_t generation) const {
    const std::string directory = directory_.generic_string();
    iree_string_builder_t builder;
    iree_string_builder_initialize(iree_allocator_system(), &builder);
    IREE_CHECK_OK(loom_runtime_spill_file_format_path(
        iree_make_string_view(directory.data(), directory.size()),
        IREE_SV("model"), 0, generation, &builder));
    std::string path =
        std::string(iree_string_builder_buffer(&builder)) + ".tmp";
    iree_string_builder_deinitialize(&builder);
    return path;
  }

  // Charges and parks a snapshot of |units| units, or returns nullptr when
  // the budget defers it.
  loom_runtime_snapshot_t* TryPark(loom_runtime_snapshot_store_t* store,
                                   iree_allocator_t allocator, size_t units,
                                   uint8_t seed, bool live) {
    const std::vector<uint8_t> data = Payload(units * kUnit, seed);
    loom_runtime_snapshot_t* snapshot = nullptr;
    iree_status_t status = loom_runtime_snapshot_store_create_from_bytes(
        store, false, data.data(), data.size(), allocator, &snapshot);
    if (iree_status_is_resource_exhausted(status)) {
      iree_status_free(status);
      return nullptr;
    }
    IREE_CHECK_OK(status);
    snapshots_.push_back(snapshot);
    loom_runtime_snapshot_set_live(snapshot, live);
    loom_runtime_snapshot_park(store, snapshot);
    return snapshot;
  }

  // Lets a disk write stalled on the FIFO at |path| complete.
  static std::thread Drain(const std::string& path) {
    return std::thread([path] {
      FILE* file = fopen(path.c_str(), "rb");
      if (file) {
        char buffer[4096];
        while (fread(buffer, 1, sizeof(buffer), file) > 0) {
        }
        fclose(file);
      }
    });
  }

  void ExpectPayload(loom_runtime_snapshot_t* snapshot, size_t units,
                     uint8_t seed) {
    IREE_ASSERT_OK(loom_runtime_snapshot_load(snapshot));
    EXPECT_EQ(std::vector<uint8_t>(
                  loom_runtime_snapshot_data(snapshot),
                  loom_runtime_snapshot_data(snapshot) + units * kUnit),
              Payload(units * kUnit, seed));
  }
};

TEST_F(SnapshotBudgetTest, HostBytesNeverExceedTheBudgetWhileTheDiskStalls) {
  constexpr uint64_t kBudget = 8 * kUnit;
  loom_runtime_snapshot_store_t* store = CreateStore(kBudget);
  const std::string stalled = PartialPath(1);
  ASSERT_EQ(mkfifo(stalled.c_str(), 0600), 0);

  std::atomic<bool> sampling{true};
  std::atomic<uint64_t> charged_peak{0};
  std::thread sampler([&] {
    while (sampling.load()) {
      const uint64_t held = loom_runtime_snapshot_store_stats(store).host_bytes;
      charged_peak.store(std::max(charged_peak.load(), held));
    }
  });
  struct Join {
    std::atomic<bool>& sampling;
    std::thread& sampler;
    ~Join() {
      sampling.store(false);
      if (sampler.joinable()) {
        sampler.join();
      }
    }
  } join{sampling, sampler};

  struct Parked {
    loom_runtime_snapshot_t* snapshot;
    size_t units;
    uint8_t seed;
  };
  std::vector<Parked> parked;
  loom_runtime_snapshot_t* first =
      TryPark(store, payloads.allocator(), 2, 0, false);
  ASSERT_NE(first, nullptr);
  uint64_t deferred = 0;
  for (uint8_t i = 1; i < 48; ++i) {
    const size_t units = 1 + i % 3;
    const bool live = i % 3 == 0;
    loom_runtime_snapshot_t* snapshot =
        TryPark(store, payloads.allocator(), units, i, live);
    if (snapshot) {
      parked.push_back({snapshot, units, i});
    } else {
      ++deferred;
    }
    if (i % 5 == 0 && !parked.empty()) {
      bool resident = false;
      iree_status_ignore(
          loom_runtime_snapshot_prefetch(parked.front().snapshot, &resident));
    }
    EXPECT_LE(payloads.live(), kBudget);
  }
  EXPECT_GT(deferred, 0u);

  std::thread drain = Drain(stalled);
  for (uint8_t i = 48; i < 96; ++i) {
    const size_t units = 1 + i % 3;
    const bool live = i % 3 == 0;
    loom_runtime_snapshot_t* snapshot = nullptr;
    for (int attempt = 0; attempt < 10000 && !snapshot; ++attempt) {
      snapshot = TryPark(store, payloads.allocator(), units, i, live);
      if (!snapshot) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    ASSERT_NE(snapshot, nullptr);
    parked.push_back({snapshot, units, i});
    EXPECT_LE(payloads.live(), kBudget);
  }
  drain.join();
  Release(first);
  loom_runtime_snapshot_store_flush(store);
  for (const Parked& entry : parked) {
    ExpectPayload(entry.snapshot, entry.units, entry.seed);
    EXPECT_LE(payloads.live(), kBudget);
  }
  sampling.store(false);
  sampler.join();

  const loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_LE(payloads.peak(), kBudget);
  EXPECT_LE(charged_peak.load(), kBudget);
  EXPECT_LE(stats.host_peak_bytes, kBudget);
  EXPECT_EQ(stats.host_bytes, payloads.live());
  EXPECT_EQ(stats.overruns, 0u);
  EXPECT_EQ(stats.discards, 0u);
  EXPECT_GE(stats.deferrals, deferred);
}

TEST_F(SnapshotBudgetTest, AFullDiskDefersCapturesAndKeepsEveryLiveSnapshot) {
  constexpr uint64_t kBudget = 6 * kUnit;
  loom_runtime_snapshot_store_t* store =
      CreateStore(kBudget, "model", 0, 4 * kUnit);
  std::vector<loom_runtime_snapshot_t*> live;
  uint64_t deferred = 0;
  for (uint8_t i = 0; i < 24; ++i) {
    loom_runtime_snapshot_t* snapshot =
        TryPark(store, payloads.allocator(), 2, i, true);
    if (snapshot) {
      live.push_back(snapshot);
    } else {
      ++deferred;
    }
    loom_runtime_snapshot_store_flush(store);
    EXPECT_LE(payloads.live(), kBudget);
  }
  EXPECT_GT(deferred, 0u);
  loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_LE(stats.host_peak_bytes, kBudget);
  EXPECT_LE(payloads.peak(), kBudget);
  EXPECT_EQ(stats.discards, 0u);
  EXPECT_GT(stats.spill_failures, 0u);
  EXPECT_EQ(stats.ram_bytes + stats.disk_bytes, live.size() * 2 * kUnit);
  for (size_t i = 0; i < live.size(); ++i) {
    if (loom_runtime_snapshot_is_resident(live[i])) {
      EXPECT_EQ(
          std::vector<uint8_t>(loom_runtime_snapshot_data(live[i]),
                               loom_runtime_snapshot_data(live[i]) + 2 * kUnit),
          Payload(2 * kUnit, static_cast<uint8_t>(i)));
    }
  }
  bool resident = true;
  IREE_ASSERT_OK(loom_runtime_snapshot_prefetch(live.front(), &resident));
  loom_runtime_snapshot_store_flush(store);
  EXPECT_FALSE(resident);
  EXPECT_LE(payloads.peak(), kBudget);
  for (size_t i = 1; i < live.size(); ++i) {
    if (loom_runtime_snapshot_is_resident(live[i])) {
      Release(live[i]);
      live[i] = nullptr;
      break;
    }
  }
  loom_runtime_snapshot_store_flush(store);
  IREE_ASSERT_OK(loom_runtime_snapshot_prefetch(live.front(), &resident));
  EXPECT_TRUE(resident);
  for (size_t i = 0; i < live.size(); ++i) {
    if (live[i] && loom_runtime_snapshot_is_resident(live[i])) {
      ExpectPayload(live[i], 2, static_cast<uint8_t>(i));
    }
  }
  EXPECT_LE(payloads.peak(), kBudget);
  EXPECT_EQ(loom_runtime_snapshot_store_stats(store).host_bytes,
            payloads.live());
}

TEST_F(SnapshotBudgetTest, ARequiredCaptureIsChargedCountedAndPaidBack) {
  constexpr uint64_t kBudget = 4 * kUnit;
  loom_runtime_snapshot_store_t* store = CreateStore(kBudget);
  const std::string stalled = PartialPath(1);
  ASSERT_EQ(mkfifo(stalled.c_str(), 0600), 0);
  loom_runtime_snapshot_t* first =
      TryPark(store, payloads.allocator(), 2, 1, false);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(TryPark(store, payloads.allocator(), 2, 2, false), nullptr);
  EXPECT_EQ(TryPark(store, payloads.allocator(), 2, 3, false), nullptr);
  const std::vector<uint8_t> data = Payload(2 * kUnit, 4);
  loom_runtime_snapshot_t* required = nullptr;
  IREE_ASSERT_OK(loom_runtime_snapshot_store_create_from_bytes(
      store, true, data.data(), data.size(), payloads.allocator(), &required));
  snapshots_.push_back(required);
  loom_runtime_snapshot_set_live(required, true);
  loom_runtime_snapshot_store_stats_t stats =
      loom_runtime_snapshot_store_stats(store);
  EXPECT_EQ(stats.overruns, 1u);
  EXPECT_EQ(stats.host_bytes, 6 * kUnit);
  loom_runtime_snapshot_park(store, required);
  std::thread drain = Drain(stalled);
  drain.join();
  loom_runtime_snapshot_store_flush(store);
  Release(first);
  stats = loom_runtime_snapshot_store_stats(store);
  EXPECT_LE(stats.host_bytes, kBudget);
  EXPECT_EQ(stats.host_bytes, payloads.live());
  EXPECT_TRUE(loom_runtime_snapshot_is_resident(required));
  ExpectPayload(required, 2, 4);
}

TEST_F(SnapshotBudgetTest, ReleasingAnUnparkedCaptureReturnsItsCharge) {
  loom_runtime_snapshot_store_t* store = CreateStore(4 * kUnit);
  const std::vector<uint8_t> data = Payload(3 * kUnit, 1);
  loom_runtime_snapshot_t* snapshot = nullptr;
  IREE_ASSERT_OK(loom_runtime_snapshot_store_create_from_bytes(
      store, false, data.data(), data.size(), iree_allocator_system(),
      &snapshot));
  EXPECT_EQ(loom_runtime_snapshot_store_stats(store).host_bytes, 3 * kUnit);
  EXPECT_FALSE(loom_runtime_snapshot_store_admits(store, 2 * kUnit));
  loom_runtime_snapshot_release(snapshot);
  EXPECT_EQ(loom_runtime_snapshot_store_stats(store).host_bytes, 0u);
  EXPECT_TRUE(loom_runtime_snapshot_store_admits(store, 2 * kUnit));
}

}  // namespace
