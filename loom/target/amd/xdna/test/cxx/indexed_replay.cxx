// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <loomcxx/check.h>
#include <loomcxx/pipeline.h>

// Each worker chooses its input, repeat length and output before DMA starts.
namespace buffer = loom::buffer;
namespace channel = loom::channel;
namespace check = loom::check;
namespace dma = loom::kernel::async;
namespace pipeline = loom::pipeline;
namespace view = loom::view;
using Buffer = loom::type::buffer<unsigned>;
using Index = loom::type::index;
using Indices = loom::type::indices<2>;
constexpr auto load = dma::direction::global_to_workgroup;
constexpr auto store = dma::direction::workgroup_to_global;
constexpr auto scope = loom::cache::scope::workgroup;
constexpr auto regular = loom::cache::temporal::regular;
constexpr unsigned passes = 17;

template <int Size>
using Records =
    loom::type::channel<loom::type::tile<loom::type::shape<Size>, unsigned>>;

template <int Size, int Depth = 1>
static LOOM_INLINE auto slots(loom::type::pool pool) {
  auto* data = buffer::alloca<unsigned, loom::memory_space::workgroup, 64>(
      Index{Size * Depth}, pool);
  return channel::bind<channel::discipline::fifo>(
      buffer::view<Depth, Size>(data, {}), Index{Depth});
}

template <unsigned Rows>
[[loom::pipeline]]
static void select(Index row, [[loom::launch]] Records<1> choice,
                   Records<2> reads, Records<2> writes, Records<1> length) {
  [[loom::strand(Indices{Index{0}, row}, Indices{Index{1}, Index{1}},
                 Indices{Index{1}, Index{1}})]] {
    auto c = channel::acquire(choice);
    auto n = view::load(c.payload, 0);
    auto a = channel::reserve(reads);
    auto b = channel::reserve(writes);
    auto count = channel::reserve(length);
    view::store(8 * Rows * n, a.payload, 0);
    view::store(32 * n, a.payload, 1);
    view::store(8 * Rows * n, b.payload, 0);
    view::store(32 * (4 - n), b.payload, 1);
    view::store(Rows * n, count.payload, 0);
    channel::publish(a.write);
    channel::publish(b.write);
    channel::publish(count.write);
    channel::release(c.read);
  }
}

template <unsigned Rows, bool Read, bool Reuse = false>
[[loom::pipeline]]
static void transfer(Index row, Index origin, [[loom::launch]] Buffer data,
                     Records<2> address, Records<8> tiles) {
  [[loom::strand(Indices{Index{0}, row}, Indices{Index{1}, Index{1}},
                 Indices{Index{1}, Index{1}})]] {
    auto selected = channel::acquire(address);
    for (unsigned p = 0; p < (Read ? passes : 1); ++p) {
      auto words = view::load(selected.payload, 0);
      auto offset = view::load(selected.payload, 1);
      loom::assume(loom::predicate::range(words, 8 * Rows, 32 * Rows) &&
                   loom::predicate::multiple_of(words, 8 * Rows));
      loom::assume(loom::predicate::range(offset, 0, 128) &&
                   loom::predicate::multiple_of(offset, 32));
      // Four workers own adjacent 256-byte slices of each 1 KiB row.
      for (unsigned r = 0; r < Rows; ++r) {
        for (unsigned i = 0; i < words / Rows; i += 8) {
          auto byte =
              loom::offset::cast(offset) + loom::offset::cast(1024 * r + 4 * i);
          loom::assume(
              loom::predicate::range(byte, 0, 1024 * (Rows - 1) + 224));
          auto block =
              buffer::view<8>(data, loom::offset::cast(origin) + byte, {});
          if constexpr (Read) {
            auto slot = channel::reserve(tiles);
            auto copy = dma::copy<load, scope,
                                  Reuse ? loom::cache::temporal::high_temporal
                                        : regular>(block, slot.payload);
            dma::wait<0>(dma::group(copy));
            channel::publish(slot.write);
          } else {
            auto slot = channel::acquire(tiles);
            auto copy = dma::copy<store, scope, regular>(slot.payload, block);
            dma::wait<0>(dma::group(copy));
            channel::release(slot.read);
          }
        }
      }
    }
    channel::release(selected.read);
  }
}

template <unsigned Rows>
static void repeat(Records<1> length, Records<8> input, Records<8> output) {
  auto count = channel::acquire(length);
  unsigned n = view::load(count.payload, 0);
  channel::release(count.read);
  loom::assume(loom::predicate::range(n, Rows, 4 * Rows));
  unsigned sum = 0;
  unsigned visits = passes * n;
  for (unsigned i = 0; i < visits; ++i) {
    auto slot = channel::acquire(input);
    sum += (1 + i) * view::load(slot.payload, 0);
    channel::release(slot.read);
  }
  for (unsigned i = 0; i < n; ++i) {
    auto slot = channel::reserve(output);
    for (unsigned j = 0; j < 8; ++j) {
      view::store(sum + 8 * i + j, slot.payload, j);
    }
    channel::publish(slot.write);
  }
}

template <unsigned Rows, bool Dense>
[[loom::pipeline]]
static void stream(Index row, Index origin, [[loom::launch]] Buffer input,
                   Buffer output, Records<2> reads, Records<2> writes,
                   Records<1> length) {
  auto pool =
      pipeline::memory<loom::memory_space::workgroup>(Indices{Index{0}, row});
  auto x = slots<8, 2>(pool);
  auto y = slots<8, 2>(pool);
  auto spacing = Index{Dense ? 0 : 1};
  pipeline::compose<transfer<Rows, true, Dense>>(row - spacing, origin, input,
                                                 reads, x);
  [[loom::strand(Indices{Index{0}, row}, Indices{Index{1}, Index{1}},
                 Indices{Index{1}, Index{1}})]] {
    repeat<Rows>(length, x, y);
  }
  pipeline::compose<transfer<Rows, false>>(row + spacing, origin, output,
                                           writes, y);
}

template <unsigned Rows, bool Dense>
[[loom::pipeline]]
static void worker(Index lane, Index row, [[loom::launch]] Buffer sizes,
                   Buffer input, Buffer output) {
  auto pool =
      pipeline::memory<loom::memory_space::workgroup>(Indices{Index{0}, row});
  auto choice = slots<1>(pool);
  auto reads = slots<2>(pool);
  auto writes = slots<2>(pool);
  auto length = slots<1>(pool);
  [[loom::strand(Indices{Index{0}, row}, Indices{Index{1}, Index{1}},
                 Indices{Index{1}, Index{1}})]] {
    auto slot = channel::reserve(choice);
    auto block =
        buffer::view<1>(sizes, loom::offset::cast(lane * Index{4}), {});
    dma::wait<0>(
        dma::group(dma::copy<load, scope, regular>(block, slot.payload)));
    channel::publish(slot.write);
  }
  [[loom::serial]] {
    pipeline::compose<select<Rows>>(row, choice, reads, writes, length);
    pipeline::compose<stream<Rows, Dense>>(row, lane * Index{256}, input,
                                           output, reads, writes, length);
  }
}

// With controller-selected DMA, four compute workers share one column.
template <unsigned Rows>
[[loom::pipeline("kernel")]]
void replay([[loom::launch]] Buffer sizes, Buffer input, Buffer output) {
  auto n = buffer::assume::alignment<64>(buffer::assume::noalias(sizes));
  auto x = buffer::assume::alignment<64>(buffer::assume::noalias(input));
  auto y = buffer::assume::alignment<64>(buffer::assume::noalias(output));
  [[loom::unroll]] for (Index i{0}; i < Index{4}; i = i + Index{1}) {
    pipeline::compose<worker<Rows, true>>(i, i + Index{2}, n, x, y);
  }
}

// Leave the two neighbors free to run transfer loops. With a regular cache
// policy the AIE4 shim repeats one descriptor without staging the input.
template <unsigned Rows>
[[loom::pipeline("kernel")]]
void neighbors([[loom::launch]] Buffer sizes, Buffer input, Buffer output) {
  auto n = buffer::assume::alignment<64>(buffer::assume::noalias(sizes));
  auto x = buffer::assume::alignment<64>(buffer::assume::noalias(input));
  auto y = buffer::assume::alignment<64>(buffer::assume::noalias(output));
  pipeline::compose<worker<Rows, false>>(Index{0}, Index{3}, n, x, y);
}

template <unsigned Rows>
void prepare(Buffer sizes, Buffer input) {
  auto n = buffer::view<4>(sizes, {});
  auto x = buffer::view<256 * Rows>(input, {});
  for (unsigned i = 0; i < 4; ++i) {
    view::store(1 + (2 + i) % 4, n, i);
  }
  for (unsigned i = 0; i < 256 * Rows; ++i) {
    view::store(i, x, i);
  }
}

template <unsigned Workers, unsigned Rows>
void reference(Buffer sizes, Buffer input, Buffer output) {
  auto n = buffer::view<4>(sizes, {});
  auto x = buffer::view<256 * Rows>(input, {});
  auto y = buffer::view<256 * Rows>(output, {});
  for (unsigned i = 0; i < Workers; ++i) {
    auto count = view::load(n, i);
    loom::assume(loom::predicate::range(count, 1, 4));
    unsigned sum = 0;
    for (unsigned r = 0; r < Rows; ++r) {
      for (unsigned j = 0; j < count; ++j) {
        auto factor = (1 + r * count + j) * passes +
                      Rows * count * (passes - 1) * passes / 2;
        sum += factor * view::load(x, 256 * r + 64 * i + 8 * (count + j));
      }
    }
    for (unsigned r = 0; r < Rows; ++r) {
      for (unsigned j = 0; j < 8 * count; ++j) {
        view::store(sum + 8 * r * count + j, y,
                    256 * r + 64 * i + 8 * (4 - count) + j);
      }
    }
  }
}

LOOM_CHECK_SCENARIO(independent_selections) {
  check::require("hal.target.family", "family", "amd.xdna.aie4");
  check::trial<1>([](check::ordinal, check::entropy) {
    const auto n = check::fill<4, unsigned>(0);
    const auto x = check::fill<256, unsigned>(0);
    const auto y = check::fill<256, unsigned>(~0u);
    check::generate<prepare<1>>(n, x);
    check::compare<replay<1>, reference<4, 1>>(
        n, x, y, [&] { check::expect_bitwise(y, y); });
  });
}

LOOM_CHECK_SCENARIO(independent_pitched_selections) {
  check::require("hal.target.family", "family", "amd.xdna.aie4");
  check::trial<1>([](check::ordinal, check::entropy) {
    const auto n = check::fill<4, unsigned>(0);
    const auto x = check::fill<512 * 256, unsigned>(0);
    const auto y = check::fill<512 * 256, unsigned>(~0u);
    check::generate<prepare<512>>(n, x);
    check::compare<replay<512>, reference<4, 512>>(
        n, x, y, [&] { check::expect_bitwise(y, y); });
  });
}

LOOM_CHECK_SCENARIO(neighbor_transfers) {
  check::trial<1>([](check::ordinal, check::entropy) {
    const auto n = check::fill<4, unsigned>(0);
    const auto x = check::fill<256, unsigned>(0);
    const auto y = check::fill<256, unsigned>(~0u);
    check::generate<prepare<1>>(n, x);
    check::compare<neighbors<1>, reference<1, 1>>(
        n, x, y, [&] { check::expect_bitwise(y, y); });
  });
}

LOOM_CHECK_SCENARIO(pitched_neighbor_transfers) {
  check::trial<1>([](check::ordinal, check::entropy) {
    const auto n = check::fill<4, unsigned>(0);
    const auto x = check::fill<512 * 256, unsigned>(0);
    const auto y = check::fill<512 * 256, unsigned>(~0u);
    check::generate<prepare<512>>(n, x);
    check::compare<neighbors<512>, reference<1, 512>>(
        n, x, y, [&] { check::expect_bitwise(y, y); });
  });
}
