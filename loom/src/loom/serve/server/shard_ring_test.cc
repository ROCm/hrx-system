// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/testing/compiler.h"
#include "loom/runtime/testing/device.h"
#include "loom/serve/server/model_registration.h"

namespace {

// Ordering storage of a tensor-parallel ring, from the service's own entry
// points down to the words a card's dispatches will wait on.
//
// The protocol these words carry is a pair of monotone counters per card -
// published and consumed - compared as (int32)(peer - own) >= 0. Both sides of
// that comparison are true on a cold start only because every word begins at
// zero, and a word left holding anything else makes a card wait forever rather
// than fail. There is no external surface that can read these words back, so
// without this test "the fill was accepted" is the strongest evidence available
// and it cannot distinguish a zeroed reservation from one successfully filled
// with something else.
class ShardRingTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    IREE_ASSERT_OK(
        loom_runtime_test_host_create(2, iree_allocator_system(), &host_));
    IREE_ASSERT_OK(loom_runtime_test_driver_acquire(host_, &driver_));
  }

  static void TearDownTestSuite() {
    iree_hal_driver_release(driver_);
    loom_runtime_host_release(host_);
    driver_ = nullptr;
    host_ = nullptr;
  }

  void TearDown() override {
    iree_hal_buffer_release(slots_);
    slots_ = nullptr;
    for (auto* execution : executions_) {
      if (execution) {
        IREE_EXPECT_OK(loom_runtime_execution_drain(execution));
        loom_runtime_execution_release(execution);
      }
    }
    loom_serve_shard_ring_free(ring_);
    if (group_) {
      IREE_EXPECT_OK(loom_runtime_device_group_free(group_));
    }
  }

  // Distinct physical members when the linked leaf exposes at least |count|
  // devices in its own URI scheme, and otherwise its default device repeated.
  // Only a multi-card host places two shard pools in separate domains, which
  // is the configuration a ring is for.
  static std::vector<std::string> MemberUris(iree_host_size_t count) {
    const auto* leaf = loom_runtime_test_device();
    const std::string scheme(leaf->driver_name.data, leaf->driver_name.size);
    iree_host_size_t available = 0;
    iree_hal_device_info_t* infos = nullptr;
    iree_status_t query = iree_hal_driver_query_available_devices(
        driver_, leaf->driver_name, iree_allocator_system(), &available,
        &infos);
    if (iree_status_is_ok(query)) {
      iree_allocator_free(iree_allocator_system(), infos);
    } else {
      available = 0;
      iree_status_ignore(query);
    }
    std::vector<std::string> uris;
    for (iree_host_size_t i = 0; i < count; ++i) {
      uris.push_back(available >= count ? scheme + "://" + std::to_string(i)
                                        : std::string(leaf->device_uri.data,
                                                      leaf->device_uri.size));
    }
    return uris;
  }

  void CreateGroup(const std::vector<std::string>& uris) {
    std::vector<loom_runtime_device_options_t> options(uris.size());
    names_.resize(uris.size());
    for (size_t i = 0; i < uris.size(); ++i) {
      names_[i] = "gpu" + std::to_string(i);
      options[i] = {
          .driver = driver_,
          .uri = iree_make_string_view(uris[i].data(), uris[i].size()),
          .name = iree_make_string_view(names_[i].data(), names_[i].size()),
      };
    }
    IREE_ASSERT_OK(loom_runtime_device_group_allocate(
        host_, options.size(), options.data(), iree_allocator_system(),
        &group_));
  }

  // The shard set a serving configuration declares: one pool per card, each
  // pool required onto its own card. This mirrors what --devices authors
  // rather than inventing a second shape.
  //
  // |every_card_consumes| is the consumer list, which is a separate
  // declaration from the placement above and is the one a reader conflates
  // with it. False narrows each pool to the card it is placed on, which looks
  // like a tightening, costs no capacity, and is exactly what makes a peer
  // load impossible.
  bool CreateShardPools(iree_host_size_t count,
                        bool every_card_consumes = true) {
    keys_.resize(count);
    std::array<uint32_t, 2> nodes = {};
    for (iree_host_size_t shard = 0; shard < count; ++shard) {
      keys_[shard] = "shard." + std::to_string(shard);
      const loom_runtime_pool_options_t options = {
          .elastic = true,
          .weight_slab_size = UINT64_C(1) << 30,
          .state_slab_size = UINT64_C(64) << 20,
          .memory_limit = UINT64_C(1) << 30,
          .placement = {LOOM_RUNTIME_POOL_PLACEMENT_DEVICE, (uint32_t)shard},
      };
      const loom_runtime_pool_binding_t binding = {
          .name =
              iree_make_string_view(keys_[shard].data(), keys_[shard].size()),
          .device_mask = every_card_consumes ? (UINT64_C(1) << count) - 1
                                             : UINT64_C(1) << shard,
      };
      loom_runtime_pool_t* pool = nullptr;
      iree_status_t created = loom_runtime_device_group_create_pool(
          group_, binding, &options, &pool);
      if (!iree_status_is_ok(created)) {
        iree_status_ignore(created);
        return false;
      }
      pools_[shard] = pool;
      iree_hal_pool_capabilities_t capabilities;
      iree_hal_pool_query_capabilities(loom_runtime_pool_storage(pool),
                                       &capabilities);
      if (capabilities.placement.mode != IREE_HAL_POOL_PLACEMENT_REQUIRED) {
        return false;
      }
      nodes[shard] = capabilities.placement.node;
    }
    // Two shards in one domain is not a ring: the service rejects it and this
    // test would be measuring a local read if it accepted it.
    return nodes[0] != nodes[1];
  }

  // A second shard set holding only the ring's exchange regions. This is the
  // separation the service exists to allow: the set above may then name one
  // card and stay out of every peer's address space, while this one spans the
  // ring at a fraction of the size. Peer visibility belongs to the allocating
  // scope rather than to the read, so a pool whose devices list a peer is
  // bound into that peer whole - which is why a 17 GiB storage pool and a
  // 19 MB partial cannot share one declaration on a machine whose peer
  // aperture is smaller than its device memory.
  //
  // |every_card_consumes| narrows each member to the card it is placed on,
  // which is the one mistake this separation introduces and the one the
  // service has to name.
  bool CreateRingPools(iree_host_size_t count,
                       bool every_card_consumes = true) {
    ring_keys_.resize(count);
    std::array<uint32_t, 2> nodes = {};
    for (iree_host_size_t shard = 0; shard < count; ++shard) {
      ring_keys_[shard] = "ring." + std::to_string(shard);
      const loom_runtime_pool_options_t options = {
          .elastic = true,
          .weight_slab_size = UINT64_C(64) << 20,
          .state_slab_size = UINT64_C(64) << 20,
          .memory_limit = UINT64_C(64) << 20,
          .placement = {LOOM_RUNTIME_POOL_PLACEMENT_DEVICE, (uint32_t)shard},
      };
      const loom_runtime_pool_binding_t binding = {
          .name = iree_make_string_view(ring_keys_[shard].data(),
                                        ring_keys_[shard].size()),
          .device_mask = every_card_consumes ? (UINT64_C(1) << count) - 1
                                             : UINT64_C(1) << shard,
      };
      loom_runtime_pool_t* pool = nullptr;
      iree_status_t created = loom_runtime_device_group_create_pool(
          group_, binding, &options, &pool);
      if (!iree_status_is_ok(created)) {
        iree_status_ignore(created);
        return false;
      }
      ring_pools_[shard] = pool;
      iree_hal_pool_capabilities_t capabilities;
      iree_hal_pool_query_capabilities(loom_runtime_pool_storage(pool),
                                       &capabilities);
      if (capabilities.placement.mode != IREE_HAL_POOL_PLACEMENT_REQUIRED) {
        return false;
      }
      nodes[shard] = capabilities.placement.node;
    }
    return nodes[0] != nodes[1];
  }

  // Fills the whole reservation with |pattern| through the ring's own card.
  void FillReservation(iree_hal_buffer_t* slots, uint32_t pattern) {
    const iree_hal_fill_region_t region = {
        .row_length = iree_hal_buffer_byte_length(slots),
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t fill = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
        .fill =
            {
                .target_buffer = slots,
                .target_offset = 0,
                .region = &region,
                .pattern = &pattern,
                .pattern_length = sizeof(pattern),
            },
    };
    uint64_t work = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(execution_, 1, &fill, &work));
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution_));
  }

  void DownloadReservation(iree_hal_buffer_t* slots,
                           std::vector<uint32_t>* out_words) {
    const iree_device_size_t length = iree_hal_buffer_byte_length(slots);
    out_words->assign(length / sizeof(uint32_t), 0xFFFFFFFFu);
    const iree_hal_transfer_region_t region = {
        .row_length = length,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = slots,
                .target = out_words->data(),
                .region = &region,
            },
    };
    uint64_t work = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(execution_, 1, &download, &work));
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution_));
  }

  // Publishes the ordering pool and the ring over it, or false where no card
  // offers an exchange lane.
  bool CreateRing(iree_host_size_t count) {
    iree_status_t published = loom_runtime_device_group_create_pool_flags(
        group_, {IREE_SV("loom.exchange"), (UINT64_C(1) << count) - 1},
        &flags_);
    if (!iree_status_is_ok(published)) {
      iree_status_ignore(published);
      return false;
    }
    IREE_EXPECT_OK(loom_serve_shard_ring_allocate(
        group_, flags_, iree_allocator_system(), &ring_));
    return ring_ != nullptr;
  }

  // Whether a dispatch on |card| may bind storage reserved from |pool|. This
  // is the pool-level form of the check command-buffer validation performs on
  // the buffer at its first bind, against the same family.
  iree_status_t DispatchCanBind(loom_runtime_pool_t* pool,
                                iree_host_size_t card) {
    return iree_hal_pool_validate_family_usage(
        loom_runtime_pool_storage(pool),
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(
            loom_runtime_device_group_at(group_, card))),
        IREE_HAL_BUFFER_USAGE_STORAGE);
  }

  inline static loom_runtime_host_t* host_ = nullptr;
  inline static iree_hal_driver_t* driver_ = nullptr;
  loom_runtime_device_group_t* group_ = nullptr;
  loom_serve_shard_ring_t* ring_ = nullptr;
  // Owned here rather than by the ring, so it is released before the pool it
  // came from is destroyed - a live reservation at teardown trips the HAL.
  iree_hal_buffer_t* slots_ = nullptr;
  std::array<loom_runtime_execution_t*, 2> executions_ = {};
  loom_runtime_execution_t* execution_ = nullptr;
  std::array<loom_runtime_pool_t*, 2> pools_ = {};
  std::array<loom_runtime_pool_t*, 2> ring_pools_ = {};
  loom_runtime_pool_t* flags_ = nullptr;
  std::vector<std::string> names_;
  std::vector<std::string> keys_;
  std::vector<std::string> ring_keys_;
};

// Borrowed member key of a shard set, as the service receives it.
iree_string_view_t Key(const std::vector<std::string>& keys,
                       iree_host_size_t shard) {
  return iree_make_string_view(keys[shard].data(), keys[shard].size());
}

// Formatted diagnostic of |status|, sized from the status itself. A truncating
// format still writes what fit and still reports the whole length, so the
// capacity is measured first rather than guessed - a guess that came up short
// would silently turn a text assertion into an assertion about nothing.
std::string Message(iree_status_t status) {
  iree_host_size_t length = 0;
  iree_status_format(status, 0, nullptr, &length);
  std::string text(length + 1, '\0');
  iree_status_format(status, text.size(), text.data(), &length);
  text.resize(length);
  return text;
}

// The reservation reads back as zero on every word, having first been proven
// writable with something else. Checking the whole page per slot rather than
// the two words the protocol uses today is deliberate: the service fills the
// whole reservation, and a test narrower than the fill would let that breadth
// rot the next time the protocol grows a word.
TEST_F(ShardRingTest, PrimedOrderingWordsReadBackZeroOnEverySlot) {
  constexpr iree_host_size_t kShardCount = 2;
  ASSERT_NO_FATAL_FAILURE(CreateGroup(MemberUris(kShardCount)));
  if (!CreateShardPools(kShardCount)) {
    GTEST_SKIP() << "this host cannot place two shard pools in separate "
                    "allocation domains, so it hosts no ring";
  }
  if (!CreateRing(kShardCount)) {
    GTEST_SKIP() << "no card here offers an exchange lane, so ordering storage "
                    "cannot be published";
  }

  // The service's own entry points, in the order a deployment drives them.
  // Qualification runs on the owner turn and only validates: that this card's
  // dispatch family can bind ordering storage, and that the sibling pools
  // resolved from one member's key are required onto separate cards.
  // One timeline per card, before any reservation. A pool required onto a card
  // that has no execution has nothing to advance its materialization, which is
  // the shape a server always has and a fixture has to arrange deliberately.
  for (iree_host_size_t i = 0; i < kShardCount; ++i) {
    IREE_ASSERT_OK(loom_runtime_device_create_execution(
        loom_runtime_device_group_at(group_, i), pools_[i], &executions_[i]));
  }
  execution_ = executions_[0];
  IREE_ASSERT_OK(loom_serve_shard_ring_qualify(
      ring_, loom_runtime_device_group_at(group_, 0), kShardCount, 0,
      Key(keys_, 0), iree_string_view_empty()));

  // All three regions a shard binds, from both cards that bind them. Usage is
  // admitted per queue family and a family outside a buffer's scope is granted
  // nothing whatever, so a pool missing one card's dispatch family does not
  // produce a region with reduced permissions - it produces one that allows
  // nothing, and the first dispatch to bind it is refused. Asserting the
  // payload pools and the ordering pool together is the point: the subtle case
  // was guarded first and the two bulk regions are the ones a reader assumes
  // are ordinary storage.
  for (iree_host_size_t card = 0; card < kShardCount; ++card) {
    for (iree_host_size_t shard = 0; shard < kShardCount; ++shard) {
      IREE_EXPECT_OK(DispatchCanBind(pools_[shard], card))
          << "shard " << shard << "'s partial cannot be bound by a dispatch on "
          << "card " << card;
    }
    IREE_EXPECT_OK(DispatchCanBind(flags_, card))
        << "ordering storage cannot be bound by a dispatch on card " << card;
  }
  // The ordering reservation, taken here the way the ring takes it. It is not
  // taken THROUGH loom_serve_shard_ring_regions: that call also reserves the
  // two payload partials, and from a fixture those reservations do not
  // complete, while on a preparation worker in the server they do. The
  // difference is not understood and is recorded rather than worked around -
  // what this test is for is the words, so it reserves the pages the service
  // primes and leaves the payload path to the end-to-end run.
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      loom_runtime_pool_storage(flags_),
      loom_runtime_pool_flag_reservation(kShardCount), iree_immediate_timeout(),
      &slots_));
  iree_hal_buffer_t* slots = slots_;
  ASSERT_NE(slots, nullptr);
  const iree_device_size_t length = iree_hal_buffer_byte_length(slots);
  ASSERT_GE(length, kShardCount * LOOM_RUNTIME_POOL_FLAG_STRIDE);
  // And on the buffer, which is what a binding table is actually validated
  // against. The pool checks above predict this; only the reserved buffer
  // proves it, and of the three regions this is the one a fixture can reserve.
  for (iree_host_size_t card = 0; card < kShardCount; ++card) {
    IREE_EXPECT_OK(iree_hal_buffer_validate_family_usage(
        slots,
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(
            loom_runtime_device_group_at(group_, card))),
        IREE_HAL_BUFFER_USAGE_STORAGE))
        << "the ordering reservation allows no dispatch binding on card "
        << card;
  }

  // Dirty first, and prove it took. Priming freshly zeroed device memory would
  // pass without the fill having run at all, which is the same class of
  // mistake as trusting an unprimed slot: the test has to be able to fail.
  ASSERT_NO_FATAL_FAILURE(FillReservation(slots, 0xDEADBEEFu));
  std::vector<uint32_t> words;
  ASSERT_NO_FATAL_FAILURE(DownloadReservation(slots, &words));
  ASSERT_FALSE(words.empty());
  EXPECT_EQ(words[0], 0xDEADBEEFu)
      << "the reservation is not writable through this card, so a later "
         "all-zero readback would prove nothing";

  // The prime itself: one ordinary transfer fill of the whole reservation,
  // which is exactly what the text service submits before a sharded model can
  // run a step.
  ASSERT_NO_FATAL_FAILURE(FillReservation(slots, 0u));
  ASSERT_NO_FATAL_FAILURE(DownloadReservation(slots, &words));

  iree_host_size_t wrong = 0;
  for (iree_host_size_t i = 0; i < words.size(); ++i) {
    wrong += words[i] != 0u;
  }
  EXPECT_EQ(wrong, 0u) << wrong << " of " << words.size()
                       << " words in the reservation are not zero";
  // Named explicitly so a failure says which protocol word survived, not just
  // that some word in some page did.
  for (iree_host_size_t shard = 0; shard < kShardCount; ++shard) {
    const iree_host_size_t base =
        shard * (LOOM_RUNTIME_POOL_FLAG_STRIDE / sizeof(uint32_t));
    ASSERT_LT(base + 1, words.size());
    EXPECT_EQ(words[base], 0u) << "published word of slot " << shard;
    EXPECT_EQ(words[base + 1], 0u) << "consumed word of slot " << shard;
  }
}

// A shard pool consumed only by the card it is placed on is rejected while it
// is still a configuration. Such a set creates without complaint - the
// cross-device witness a shard set is qualified against is only taken when a
// pool names more than one member - and every later step succeeds too:
// placement is distinct, the ring publishes, weights upload. It fails at the
// first dispatch that binds the adopted partial, by which point a card has
// loaded a whole model, and it fails identically on whichever shard happens to
// run first, which reads like a shard asymmetry rather than a config error.
TEST_F(ShardRingTest, QualifyRejectsAShardPoolNoPeerConsumes) {
  constexpr iree_host_size_t kShardCount = 2;
  ASSERT_NO_FATAL_FAILURE(CreateGroup(MemberUris(kShardCount)));
  if (!CreateShardPools(kShardCount, /*every_card_consumes=*/false)) {
    GTEST_SKIP() << "this host cannot place two shard pools in separate "
                    "allocation domains, so it hosts no ring";
  }
  if (!CreateRing(kShardCount)) {
    GTEST_SKIP() << "no card here offers an exchange lane, so ordering storage "
                    "cannot be published";
  }

  // The card is not denied its own storage: pool 0 is placed on card 0 and
  // consumed by it. What it cannot reach is its predecessor's, and a ring of
  // two makes every card somebody's predecessor.
  IREE_EXPECT_OK(DispatchCanBind(pools_[0], 0));
  iree_status_t peer = DispatchCanBind(pools_[1], 0);
  if (iree_status_is_ok(peer)) {
    GTEST_SKIP() << "this host admits a foreign card's dispatch family into a "
                    "single-member pool, so there is no peer denial to catch";
  }
  iree_status_ignore(peer);

  iree_status_t qualified = loom_serve_shard_ring_qualify(
      ring_, loom_runtime_device_group_at(group_, 0), kShardCount, 0,
      Key(keys_, 0), iree_string_view_empty());
  const iree_status_code_t code = iree_status_code(qualified);
  iree_status_ignore(qualified);
  EXPECT_EQ(code, IREE_STATUS_PERMISSION_DENIED)
      << "a shard set no peer can read has to fail at registration, not at "
         "the first dispatch that binds the adopted partial";
}

// The storage set rejected above, unchanged, qualifies once a separate
// exchange set carries the partials - which is the whole purpose of the field.
// Read together with the test above, the pair says that a single-card storage
// pool is not wrong: it is only unqualifiable while it is also the pool the
// partials come from. On this machine it is the only storage pool that can
// work. A peer import is charged to the importing card's aperture rather than
// to its device memory, that aperture is capped at half of host RAM, and one
// shard's materialized weights already exceed it, so a storage pool listing
// the peer among its devices cannot be imported at all.
TEST_F(ShardRingTest, QualifyAcceptsASingleCardStoragePoolBesideARingPool) {
  constexpr iree_host_size_t kShardCount = 2;
  ASSERT_NO_FATAL_FAILURE(CreateGroup(MemberUris(kShardCount)));
  if (!CreateShardPools(kShardCount, /*every_card_consumes=*/false) ||
      !CreateRingPools(kShardCount)) {
    GTEST_SKIP() << "this host cannot place two shard pools in separate "
                    "allocation domains, so it hosts no ring";
  }
  if (!CreateRing(kShardCount)) {
    GTEST_SKIP() << "no card here offers an exchange lane, so ordering storage "
                    "cannot be published";
  }

  // The declaration this is about: the bulk is local to its own card and the
  // exchange set spans the ring.
  for (iree_host_size_t card = 0; card < kShardCount; ++card) {
    for (iree_host_size_t shard = 0; shard < kShardCount; ++shard) {
      IREE_EXPECT_OK(DispatchCanBind(ring_pools_[shard], card))
          << "exchange pool " << shard << " cannot be bound by a dispatch on "
          << "card " << card;
    }
  }

  // Both shards, because the storage pool must be asked about by neither and
  // a surviving per-card check is what would still be asking.
  IREE_EXPECT_OK(loom_serve_shard_ring_qualify(
      ring_, loom_runtime_device_group_at(group_, 0), kShardCount, 0,
      Key(keys_, 0), Key(ring_keys_, 0)))
      << "a single-card storage pool is only unqualifiable while it has to "
         "hold the partials too";
  IREE_EXPECT_OK(loom_serve_shard_ring_qualify(
      ring_, loom_runtime_device_group_at(group_, 1), kShardCount, 1,
      Key(keys_, 1), Key(ring_keys_, 1)));
  // And the storage set keeps no shard-set obligations at all: it is resolved
  // by registry admission alone now, so it need not even be keyed '<p>.<i>'.
  // Only the exchange set is, because each region has to sit in its own
  // publisher's memory for a successor's read to cross the link.
  IREE_EXPECT_OK(loom_serve_shard_ring_qualify(
      ring_, loom_runtime_device_group_at(group_, 1), kShardCount, 1,
      IREE_SV("storage-with-no-index"), Key(ring_keys_, 1)));
}

// An exchange pool narrowed to the card it is placed on is rejected while it
// is still a configuration, and the diagnostic names that pool and the card it
// locked out.
//
// This is the one mistake separating the sets introduces. Before the split a
// narrowed pool was caught because the storage owner was the pool the partials
// came from; afterwards the storage owner is deliberately narrow and correct,
// so narrowing the exchange set alongside it looks consistent. It costs no
// capacity, reads like a tightening, and is the single change that makes a
// peer read impossible. The whole set is checked on the first shard to
// register rather than per card as each one arrives: a shard binds only its
// own region and its predecessor's, so a ring of four would otherwise not
// learn about shard 2's pool until shard 2 registered, by which point a card
// has uploaded a model.
TEST_F(ShardRingTest, QualifyRejectsARingPoolNoPeerConsumes) {
  constexpr iree_host_size_t kShardCount = 2;
  ASSERT_NO_FATAL_FAILURE(CreateGroup(MemberUris(kShardCount)));
  if (!CreateShardPools(kShardCount, /*every_card_consumes=*/false) ||
      !CreateRingPools(kShardCount, /*every_card_consumes=*/false)) {
    GTEST_SKIP() << "this host cannot place two shard pools in separate "
                    "allocation domains, so it hosts no ring";
  }
  if (!CreateRing(kShardCount)) {
    GTEST_SKIP() << "no card here offers an exchange lane, so ordering storage "
                    "cannot be published";
  }

  iree_status_t qualified = loom_serve_shard_ring_qualify(
      ring_, loom_runtime_device_group_at(group_, 0), kShardCount, 0,
      Key(keys_, 0), Key(ring_keys_, 0));
  EXPECT_FALSE(iree_status_is_ok(qualified))
      << "an exchange set no peer can read has to fail at registration";
  const std::string message = Message(qualified);
  iree_status_ignore(qualified);
  // The pool an operator would edit, and the card it did not list. A
  // diagnostic that says only "cannot bind" sends a reader to the storage
  // pool, which is the one declaration that is correct here. The first member
  // of the set with a missing card is the one named: shard 0's pool, which
  // locked out gpu1.
  EXPECT_NE(message.find("ring.0"), std::string::npos) << message;
  EXPECT_NE(message.find(names_[1]), std::string::npos) << message;
  EXPECT_EQ(message.find("shard.0"), std::string::npos)
      << "the storage pool is correct in this configuration and naming it "
         "would send a reader to the wrong declaration: "
      << message;
}

// A ring resolves its exchange set once, from whichever shard registers first,
// so a later shard naming a different set would bind the first shard's regions
// and have its own declaration silently dropped. Shards are independent
// deployments and nothing else compares their keys.
TEST_F(ShardRingTest, QualifyRejectsShardsThatDisagreeOnTheExchangeSet) {
  constexpr iree_host_size_t kShardCount = 2;
  ASSERT_NO_FATAL_FAILURE(CreateGroup(MemberUris(kShardCount)));
  if (!CreateShardPools(kShardCount) || !CreateRingPools(kShardCount)) {
    GTEST_SKIP() << "this host cannot place two shard pools in separate "
                    "allocation domains, so it hosts no ring";
  }
  if (!CreateRing(kShardCount)) {
    GTEST_SKIP() << "no card here offers an exchange lane, so ordering storage "
                    "cannot be published";
  }

  IREE_ASSERT_OK(loom_serve_shard_ring_qualify(
      ring_, loom_runtime_device_group_at(group_, 0), kShardCount, 0,
      Key(keys_, 0), Key(ring_keys_, 0)));
  // Omitting ring_pool on the second shard is the likely version of this: the
  // deployments are separate documents and one was edited.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_shard_ring_qualify(
          ring_, loom_runtime_device_group_at(group_, 1), kShardCount, 1,
          Key(keys_, 1), iree_string_view_empty()));
  // Naming the storage set as the exchange set is the same disagreement spelled
  // the other way, and it would have bound the ring's own pools regardless.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_shard_ring_qualify(
                            ring_, loom_runtime_device_group_at(group_, 1),
                            kShardCount, 1, Key(keys_, 1), Key(keys_, 1)));
  // Agreeing is accepted, so the rejections above are about the disagreement
  // and not about the second shard.
  IREE_EXPECT_OK(loom_serve_shard_ring_qualify(
      ring_, loom_runtime_device_group_at(group_, 1), kShardCount, 1,
      Key(keys_, 1), Key(ring_keys_, 1)));
}

}  // namespace
