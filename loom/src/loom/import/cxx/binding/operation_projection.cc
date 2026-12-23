// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/import/cxx/binding/operation_projection.h"

#include <algorithm>
#include <array>
#include <iterator>

#include "loom/import/cxx/source/attributes.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/channel/ops.h"
#include "loom/ops/check/ops.h"
#include "loom/ops/command/ops.h"
#include "loom/ops/encoding/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/pipeline/ops.h"
#include "loom/ops/ref/ops.h"
#include "loom/ops/target/ops.h"
#include "loom/ops/template/ops.h"
#include "loom/ops/tile/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"

namespace loom::cxx_import {
namespace {

using Address = AddressIntrinsic::Operation;
using Async = AsyncIntrinsic::Operation;
using Atomic = AtomicIntrinsic::Operation;
using Buffer = BufferIntrinsic::Operation;
using Channel = ChannelIntrinsic::Operation;
using Check = CheckIntrinsic::Operation;
using CommandParameter = CommandParameterIntrinsic::Operation;
using Fragment = FragmentIntrinsic::Operation;
using KernelCollective = KernelCollectiveIntrinsic::Operation;
using Object = ObjectIntrinsic::Operation;
using Refinement = RefinementIntrinsic::Carrier;
using Shaped = ShapedIntrinsic::Member;
using VectorArithmetic = VectorArithmeticIntrinsic::Family;
using VectorMemory = VectorMemoryIntrinsic::Operation;
using View = ViewIntrinsic::Operation;

struct RegisteredOperation {
  // Native operation already identified by the context's name table.
  loom_op_kind_t kind;
  // C++ signature and selector contract for this operation.
  OperationProjection projection;
};

// Collective members already carry their native kinds for semantic queries.
constexpr RegisteredOperation collective(KernelCollective member) {
  return {static_cast<loom_op_kind_t>(member), member};
}

constexpr RegisteredOperation kRegisteredOperations[] = {
    {LOOM_OP_BUFFER_ALLOCA, Buffer::Alloca},
    {LOOM_OP_BUFFER_ALLOCA_INIT, Buffer::AllocaInit},
    {LOOM_OP_BUFFER_ASSUME_ALIGNMENT, Buffer::AssumeAlignment},
    {LOOM_OP_BUFFER_ASSUME_MEMORY_SPACE, Buffer::AssumeMemorySpace},
    {LOOM_OP_BUFFER_ASSUME_NOALIAS, Buffer::AssumeNoalias},
    {LOOM_OP_BUFFER_COMPARE, Buffer::CompareBytes},
    {LOOM_OP_BUFFER_COMPARE_ADDRESS, Buffer::CompareAddress},
    {LOOM_OP_BUFFER_COMPARE_NULL, Buffer::CompareNull},
    {LOOM_OP_BUFFER_CONSTANT, Buffer::Constant},
    {LOOM_OP_BUFFER_COPY, Buffer::Copy},
    {LOOM_OP_BUFFER_DISTANCE, Buffer::Distance},
    {LOOM_OP_BUFFER_FENCE, FixedOperation::Fence},
    {LOOM_OP_BUFFER_FILL, Buffer::Fill},
    {LOOM_OP_BUFFER_LENGTH, Buffer::Length},
    {LOOM_OP_BUFFER_NULL, Buffer::Null},
    {LOOM_OP_BUFFER_VIEW, View::BufferView},
    {LOOM_OP_CHANNEL_ACCEPT, Channel::Accept},
    {LOOM_OP_CHANNEL_ACQUIRE, Channel::Acquire},
    {LOOM_OP_CHANNEL_BIND, Channel::Bind},
    {LOOM_OP_CHANNEL_COPY, Channel::Copy},
    {LOOM_OP_CHANNEL_FANOUT, Channel::Fanout},
    {LOOM_OP_CHANNEL_PUBLISH, Channel::Publish},
    {LOOM_OP_CHANNEL_RELEASE, Channel::Release},
    {LOOM_OP_CHANNEL_RESERVE, Channel::Reserve},
    {LOOM_OP_CHANNEL_SELECT, Channel::Select},
    {LOOM_OP_CHANNEL_WAIT, Channel::Wait},
    {LOOM_OP_CHECK_COMPARE, Check::Compare},
    {LOOM_OP_CHECK_ENTROPY_FORK, Check::EntropyFork},
    {LOOM_OP_CHECK_ENTROPY_READ, Check::EntropyRead},
    {LOOM_OP_CHECK_EXPECT_APPROXIMATE, Check::Approximate},
    {LOOM_OP_CHECK_EXPECT_BITWISE, Check::Bitwise},
    {LOOM_OP_CHECK_EXPECT_CLOSE_SIGNED, Check::CloseSigned},
    {LOOM_OP_CHECK_EXPECT_CLOSE_UNSIGNED, Check::CloseUnsigned},
    {LOOM_OP_CHECK_EXPECT_EQUAL, Check::Equal},
    {LOOM_OP_CHECK_EXPECT_EVENT, Check::Event},
    {LOOM_OP_CHECK_GENERATE, Check::Generate},
    {LOOM_OP_CHECK_GENERATE_FILL, Check::Fill},
    {LOOM_OP_CHECK_GENERATE_IOTA, Check::Iota},
    {LOOM_OP_CHECK_INVOKE, Check::Invoke},
    {LOOM_OP_CHECK_REQUIRES, Check::Requires},
    {LOOM_OP_CHECK_TENSOR_VIEW, Check::Slice},
    {LOOM_OP_CHECK_TRIAL, Check::Trial},
    {LOOM_OP_COMMAND_LAUNCH, FixedOperation::CommandLaunch},
    {LOOM_OP_COMMAND_PARAMETER, CommandParameter::Parameter},
    {LOOM_OP_COMMAND_PARAMETER_BASE, CommandParameter::Base},
    {LOOM_OP_ENCODING_DEFINE, FixedOperation::Encoding},
    {LOOM_OP_ENCODING_LAYOUT_DENSE, View::LayoutDense},
    {LOOM_OP_ENCODING_LAYOUT_STRIDED, View::LayoutStrided},
    {LOOM_OP_INDEX_ADD, Address::Add},
    {LOOM_OP_INDEX_ANDI, Address::And},
    {LOOM_OP_INDEX_CAST, Address::Cast},
    {LOOM_OP_INDEX_CMP, Address::Compare},
    {LOOM_OP_INDEX_CTLZI, Address::CountLeadingZeros},
    {LOOM_OP_INDEX_CTPOPI, Address::CountPopulation},
    {LOOM_OP_INDEX_CTTZI, Address::CountTrailingZeros},
    {LOOM_OP_INDEX_DIV, Address::Div},
    {LOOM_OP_INDEX_DIVREM, Address::DivRem},
    {LOOM_OP_INDEX_MADD, Address::Madd},
    {LOOM_OP_INDEX_MAX, Address::Max},
    {LOOM_OP_INDEX_MIN, Address::Min},
    {LOOM_OP_INDEX_MUL, Address::Mul},
    {LOOM_OP_INDEX_ORI, Address::Or},
    {LOOM_OP_INDEX_REM, Address::Rem},
    {LOOM_OP_INDEX_ROTLI, Address::RotateLeft},
    {LOOM_OP_INDEX_ROTRI, Address::RotateRight},
    {LOOM_OP_INDEX_SCALE, Address::Scale},
    {LOOM_OP_INDEX_SHLI, Address::ShiftLeft},
    {LOOM_OP_INDEX_SHRSI, Address::ShiftRightSigned},
    {LOOM_OP_INDEX_SHRUI, Address::ShiftRightUnsigned},
    {LOOM_OP_INDEX_SUB, Address::Sub},
    {LOOM_OP_INDEX_XORI, Address::Xor},
    {LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER, Async::ClusterGather},
    {LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER_MASK, Async::ClusterGatherMask},
    {LOOM_OP_KERNEL_ASYNC_COPY, Async::Copy},
    {LOOM_OP_KERNEL_ASYNC_COPY_MASK, Async::CopyMask},
    {LOOM_OP_KERNEL_ASYNC_GATHER, Async::Gather},
    {LOOM_OP_KERNEL_ASYNC_GATHER_MASK, Async::GatherMask},
    {LOOM_OP_KERNEL_ASYNC_GROUP, Async::Group},
    {LOOM_OP_KERNEL_ASYNC_WAIT, Async::Wait},
    {LOOM_OP_KERNEL_BARRIER, FixedOperation::Barrier},
    {LOOM_OP_KERNEL_LAUNCH, FixedOperation::KernelLaunch},
    collective(KernelCollective::ActiveMask),
    collective(KernelCollective::Broadcast),
    collective(KernelCollective::BroadcastFirst),
    collective(KernelCollective::Count),
    collective(KernelCollective::Id),
    collective(KernelCollective::LaneId),
    collective(KernelCollective::SubgroupReduce),
    collective(KernelCollective::SubgroupScan),
    {LOOM_OP_KERNEL_SUBGROUP_SHUFFLE, FixedOperation::SubgroupShuffle},
    collective(KernelCollective::Size),
    collective(KernelCollective::All),
    collective(KernelCollective::Any),
    collective(KernelCollective::Ballot),
    collective(KernelCollective::WorkgroupReduce),
    collective(KernelCollective::WorkgroupScan),
    {LOOM_OP_PIPELINE_COMPOSE, FixedOperation::PipelineCompose},
    {LOOM_OP_PIPELINE_MEMORY, FixedOperation::PipelineMemory},
    {LOOM_OP_REF_BORROW, Object::Borrow},
    {LOOM_OP_REF_COMPARE_EQ, Object::CompareEqual},
    {LOOM_OP_REF_COMPARE_NULL, Object::CompareNull},
    {LOOM_OP_REF_DUPLICATE, Object::Duplicate},
    {LOOM_OP_REF_NULL, Object::Null},
    {LOOM_OP_REF_RELEASE, Object::Release},
    {LOOM_OP_TARGET_EXECUTION_UNIT_COUNT,
     FixedOperation::TargetExecutionUnitCount},
    {LOOM_OP_TARGET_SUBGROUP_SIZE, FixedOperation::Target},
    {LOOM_OP_TEMPLATE_APPLY, FixedOperation::TemplateApply},
    {LOOM_OP_TILE_REFINE, Refinement::Tile},
    {LOOM_OP_VECTOR_ABSF, Shaped::AbsoluteFloat},
    {LOOM_OP_VECTOR_ABSI, Shaped::AbsoluteInteger},
    {LOOM_OP_VECTOR_BITCAST, Shaped::Bitcast},
    {LOOM_OP_VECTOR_BITPACK, Shaped::BitPack},
    {LOOM_OP_VECTOR_BITUNPACKS, Shaped::BitUnpackSigned},
    {LOOM_OP_VECTOR_BITUNPACKU, Shaped::BitUnpackUnsigned},
    {LOOM_OP_VECTOR_CMPF, Shaped::CompareFloat},
    {LOOM_OP_VECTOR_CMPI, Shaped::CompareInteger},
    {LOOM_OP_VECTOR_CONCAT, Shaped::Concat},
    {LOOM_OP_VECTOR_DECODE, FixedOperation::Decode},
    {LOOM_OP_VECTOR_DOT2F, Shaped::Dot2f},
    {LOOM_OP_VECTOR_DOT4I, Shaped::Dot4i},
    {LOOM_OP_VECTOR_DOTF, Shaped::Dotf},
    {LOOM_OP_VECTOR_EXPF, Shaped::ExponentialFloat},
    {LOOM_OP_VECTOR_EXTRACT, Shaped::Extract},
    {LOOM_OP_VECTOR_FRAGMENT, Fragment::Attach},
    {LOOM_OP_VECTOR_FRAGMENT_LOAD, Fragment::Load},
    {LOOM_OP_VECTOR_FRAGMENT_REPACK, Fragment::Repack},
    {LOOM_OP_VECTOR_FRAGMENT_STORE, Fragment::Store},
    {LOOM_OP_VECTOR_FMAF, Shaped::FusedMultiplyAdd},
    {LOOM_OP_VECTOR_GATHER, VectorMemory::Gather},
    {LOOM_OP_VECTOR_GATHER_MASK, VectorMemory::GatherMask},
    {LOOM_OP_VECTOR_INTERLEAVE, Shaped::Interleave},
    {LOOM_OP_VECTOR_IOTA, Shaped::Iota},
    {LOOM_OP_VECTOR_LOAD, VectorMemory::Load},
    {LOOM_OP_VECTOR_LOAD_EXPAND, VectorMemory::LoadExpand},
    {LOOM_OP_VECTOR_LOAD_MASK, VectorMemory::LoadMask},
    {LOOM_OP_VECTOR_MAXIMUMF, Shaped::MaximumFloat},
    {LOOM_OP_VECTOR_MAXNUMF, Shaped::MaxNumber},
    {LOOM_OP_VECTOR_MAXSI, Shaped::MaxSigned},
    {LOOM_OP_VECTOR_MAXUI, Shaped::MaxUnsigned},
    {LOOM_OP_VECTOR_MINIMUMF, Shaped::MinimumFloat},
    {LOOM_OP_VECTOR_MINNUMF, Shaped::MinNumber},
    {LOOM_OP_VECTOR_MINSI, Shaped::MinSigned},
    {LOOM_OP_VECTOR_MINUI, Shaped::MinUnsigned},
    {LOOM_OP_VECTOR_MMA, Fragment::Mma},
    {LOOM_OP_VECTOR_REDUCE, Shaped::Reduce},
    {LOOM_OP_VECTOR_REFINE, Refinement::Vector},
    {LOOM_OP_VECTOR_SCATTER, VectorMemory::Scatter},
    {LOOM_OP_VECTOR_SCATTER_MASK, VectorMemory::ScatterMask},
    {LOOM_OP_VECTOR_SELECT, Shaped::Select},
    {LOOM_OP_VECTOR_SILUF, Shaped::SiluFloat},
    {LOOM_OP_VECTOR_SLICE, Shaped::Slice},
    {LOOM_OP_VECTOR_SPLAT, Shaped::Splat},
    {LOOM_OP_VECTOR_STORE, VectorMemory::Store},
    {LOOM_OP_VECTOR_STORE_COMPRESS, VectorMemory::StoreCompress},
    {LOOM_OP_VECTOR_STORE_MASK, VectorMemory::StoreMask},
    {LOOM_OP_VECTOR_TABLE_LOOKUP, Shaped::TableLookup},
    {LOOM_OP_VECTOR_TRANSPOSE, Shaped::Transpose},
    {LOOM_OP_VIEW_ALLOCA, View::Alloca},
    {LOOM_OP_VIEW_ASSUME_ALIGNMENT, View::AssumeAlignment},
    {LOOM_OP_VIEW_ATOMIC_CMPXCHG, Atomic::CompareExchange},
    {LOOM_OP_VIEW_ATOMIC_LOAD, Atomic::Load},
    {LOOM_OP_VIEW_ATOMIC_REDUCE, Atomic::Reduce},
    {LOOM_OP_VIEW_ATOMIC_RMW, Atomic::Rmw},
    {LOOM_OP_VIEW_ATOMIC_STORE, Atomic::Store},
    {LOOM_OP_VIEW_BITCAST, View::Bitcast},
    {LOOM_OP_VIEW_LOAD, View::Load},
    {LOOM_OP_VIEW_REFINE, Refinement::View},
    {LOOM_OP_VIEW_STORE, View::Store},
    {LOOM_OP_VIEW_SUBVIEW, View::Subview},
};

// Pack the dialects into one ordinal table. Unprojected dialects have empty
// ranges, and unprojected ordinals within a range have empty slots.
constexpr auto kOffsets = [] {
  std::array<uint16_t, LOOM_DIALECT_BUILTIN_COUNT_ + 1> offsets{};
  for (const auto& entry : kRegisteredOperations) {
    auto& count = offsets[(entry.kind >> 8) + 1];
    const uint16_t end = static_cast<uint8_t>(entry.kind) + 1;
    count = std::max(count, end);
  }
  for (size_t i = 1; i < offsets.size(); ++i) {
    offsets[i] += offsets[i - 1];
  }
  return offsets;
}();

constexpr auto kProjections = [] {
  std::array<OperationProjection, kOffsets.back()> slots{};
  for (const auto& entry : kRegisteredOperations) {
    slots[kOffsets[entry.kind >> 8] + static_cast<uint8_t>(entry.kind)] =
        entry.projection;
  }
  return slots;
}();

static_assert(std::count_if(kProjections.begin(), kProjections.end(),
                            [](const OperationProjection& slot) {
                              return !std::holds_alternative<std::monostate>(
                                  slot);
                            }) == std::size(kRegisteredOperations),
              "C++ projections must claim distinct registered operation kinds");

struct SourceOperation {
  // Facade spelling with no corresponding native operation.
  std::string_view name;
  // Source adaptation or family specialized by the operand types.
  OperationProjection projection;
};

constexpr SourceOperation kSourceOperations[] = {
    {"buffer.cast", Buffer::Cast},
    {"buffer.root", Buffer::Root},
    {"low.assembly", FixedOperation::Assembly},
    {kNumericConvertOperation, FixedOperation::NumericConversion},
    {"vector.add", VectorArithmetic::Add},
    {"vector.and", VectorArithmetic::And},
    {"vector.complement", VectorArithmetic::Complement},
    {"vector.div", VectorArithmetic::Div},
    {"vector.mul", VectorArithmetic::Mul},
    {"vector.neg", VectorArithmetic::Neg},
    {"vector.or", VectorArithmetic::Or},
    {"vector.rem", VectorArithmetic::Rem},
    {"vector.shl", VectorArithmetic::Shl},
    {"vector.shr", VectorArithmetic::Shr},
    {"vector.sub", VectorArithmetic::Sub},
    {"vector.xor", VectorArithmetic::Xor},
    {"view.as_const", View::AsConst},
    {kViewDimOperation, View::Dim},
    {kViewElementOperation, View::Element},
};

static_assert(
    [] {
      for (size_t i = 1; i < std::size(kSourceOperations); ++i) {
        if (kSourceOperations[i - 1].name >= kSourceOperations[i].name) {
          return false;
        }
      }
      return true;
    }(),
    "C++ operation names must be sorted and unique");

}  // namespace

OperationProjection project_registered_operation(loom_op_kind_t kind) {
  const auto dialect = loom_op_dialect_id(kind);
  const size_t index = kOffsets[dialect] + loom_op_dialect_index(kind);
  return index < kOffsets[dialect + 1] ? kProjections[index]
                                       : OperationProjection{};
}

OperationProjection project_source_operation(std::string_view name) {
  const auto* entry = std::lower_bound(
      std::begin(kSourceOperations), std::end(kSourceOperations), name,
      [](const SourceOperation& op, std::string_view name) {
        return op.name < name;
      });
  return entry != std::end(kSourceOperations) && entry->name == name
             ? entry->projection
             : OperationProjection{};
}

}  // namespace loom::cxx_import
