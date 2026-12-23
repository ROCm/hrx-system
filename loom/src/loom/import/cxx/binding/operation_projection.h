// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_IMPORT_CXX_BINDING_OPERATION_PROJECTION_H_
#define LOOM_IMPORT_CXX_BINDING_OPERATION_PROJECTION_H_

#include <cstdint>
#include <string_view>
#include <variant>

#include "loom/import/cxx/binding/async.h"
#include "loom/import/cxx/binding/atomic.h"
#include "loom/import/cxx/binding/buffer.h"
#include "loom/import/cxx/binding/channel.h"
#include "loom/import/cxx/binding/check.h"
#include "loom/import/cxx/binding/command.h"
#include "loom/import/cxx/binding/fragment.h"
#include "loom/import/cxx/binding/index_values.h"
#include "loom/import/cxx/binding/kernel.h"
#include "loom/import/cxx/binding/object.h"
#include "loom/import/cxx/binding/refinement.h"
#include "loom/import/cxx/binding/shaped.h"
#include "loom/import/cxx/binding/vector_arithmetic.h"
#include "loom/import/cxx/binding/vector_memory.h"
#include "loom/import/cxx/binding/view.h"
#include "loom/ir/ir.h"

namespace loom::cxx_import {

// Binding families with a single source operation. A specialized signature
// can still select different forms of that operation.
enum class FixedOperation : uint8_t {
  Assembly,
  Barrier,
  CommandLaunch,
  Decode,
  Encoding,
  Fence,
  KernelLaunch,
  NumericConversion,
  PipelineCompose,
  PipelineMemory,
  SubgroupShuffle,
  Target,
  TargetExecutionUnitCount,
  TemplateApply,
};

// Selects the owner and its member before source types or template arguments
// are available. An empty projection leaves the operation unclaimed.
using OperationProjection = std::variant<
    std::monostate, FixedOperation, AddressIntrinsic::Operation,
    AsyncIntrinsic::Operation, AtomicIntrinsic::Operation,
    BufferIntrinsic::Operation, ChannelIntrinsic::Operation,
    CheckIntrinsic::Operation, CommandParameterIntrinsic::Operation,
    FragmentIntrinsic::Operation, KernelCollectiveIntrinsic::Operation,
    ObjectIntrinsic::Operation, RefinementIntrinsic::Carrier,
    ShapedIntrinsic::Member, VectorArithmeticIntrinsic::Family,
    VectorMemoryIntrinsic::Operation, ViewIntrinsic::Operation>;

// Projects a kind from the finalized context. Scalar operations have their own
// generated bindings shared with builtin math.
OperationProjection project_registered_operation(loom_op_kind_t kind);

// Projects a C++ spelling with no registered opcode of its own.
OperationProjection project_source_operation(std::string_view name);

}  // namespace loom::cxx_import

#endif  // LOOM_IMPORT_CXX_BINDING_OPERATION_PROJECTION_H_
