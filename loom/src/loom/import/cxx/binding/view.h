// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_IMPORT_CXX_BINDING_VIEW_H_
#define LOOM_IMPORT_CXX_BINDING_VIEW_H_

#include <cxx/attributes.h>
#include <cxx/symbols_fwd.h>
#include <cxx/types_fwd.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "loom/import/cxx/source/source.h"
#include "loom/import/cxx/value/representation.h"
#include "loom/import/cxx/value/types.h"
#include "loom/ops/op_defs.h"

namespace loom::cxx_import {

class Storage;

// A static axis supplies its extent directly. A dynamic axis selects one of
// the leading index components in the source view's transport partition.
struct ViewDimension {
  // Fixed extent, or -1 for an axis supplied by the caller.
  int64_t extent = -1;
  // Transport component when extent is dynamic.
  uint8_t component = 0;

  static ViewDimension resolve(cxx::TranslationUnit& unit,
                               Diagnostics& diagnostics, Types& types,
                               cxx::FunctionSymbol* function,
                               const ViewPartition& view, cxx::AST* owner);
  bool operator==(const ViewDimension&) const = default;
};

// One concrete specialization of a typed encoding or view operation. Template
// declarations establish the public operation spelling; concrete source types
// establish the exact rank, extent, element, and constness contract retained
// here. Calls consume that contract without reexamining source declarations.
class ViewIntrinsic {
 public:
  // Returns whether |name| belongs to this binding family.
  static bool supports(std::string_view name);

  // Resolves a concrete specialization. Unknown operation names return no
  // value; malformed recognized declarations diagnose at |owner|.
  static std::optional<ViewIntrinsic> resolve(cxx::TranslationUnit& unit,
                                              Diagnostics& diagnostics,
                                              Types& types,
                                              cxx::FunctionSymbol* function,
                                              const cxx::Attribute& attribute,
                                              cxx::AST* owner);

  // Emits the admitted operation. Value absence is the result of a handled
  // void store, not an unrecognized intrinsic.
  std::optional<Value> call(std::span<const Value> arguments, Types& types,
                            ValueArena& arena, Storage& storage,
                            cxx::AST* owner, loom_builder_t* builder,
                            loom_location_id_t location) const;

  // Returns whether this binding names the synthetic source element lvalue.
  bool is_element() const { return operation_ == Operation::Element; }

  // Loads a complete element or one immediately selected subobject. The
  // selected component interval follows the element's ordinary flattened
  // value projection and therefore maps directly to columnar view storage.
  Value load_element(Value source, std::span<const Value> indices,
                     const Partition& result, size_t component_offset,
                     ValueArena& arena, loom_builder_t* builder,
                     loom_location_id_t location) const;

  // Stores a complete element or one immediately selected subobject.
  void store_element(Value value, Value destination,
                     std::span<const Value> indices, size_t component_offset,
                     loom_builder_t* builder,
                     loom_location_id_t location) const;

  // Returns whether every column in the selected element interval is mutable.
  bool element_writable(size_t component_offset, size_t component_count) const;

  // Compares the complete concrete contract for one canonical declaration.
  bool equivalent(const ViewIntrinsic& other) const;

 private:
  enum class Operation {
    LayoutDense,
    LayoutStrided,
    Alloca,
    BufferView,
    Subview,
    AssumeAlignment,
    AsConst,
    Bitcast,
    Dim,
    Element,
    Load,
    Store,
  };

  static std::optional<Operation> parse_operation(std::string_view name);

  Value build_load(Value source, std::span<const Value> indices,
                   size_t index_argument_offset, const Partition& result,
                   size_t component_offset, ValueArena& arena,
                   loom_builder_t* builder, loom_location_id_t location) const;
  void build_store(Value value, Value destination,
                   std::span<const Value> indices, size_t index_argument_offset,
                   size_t component_offset, loom_builder_t* builder,
                   loom_location_id_t location) const;

  explicit ViewIntrinsic(Operation operation) : operation_(operation) {}

  // Selected operation kind.
  Operation operation_;
  // Concrete source return type used to bind dependent result identities.
  const cxx::Type* result_source_type_ = nullptr;
  // Admitted encoding result for layout factories.
  const EncodingPartition* result_encoding_ = nullptr;
  // Typed zero-origin buffer source for buffer.view, null for C++ pointers.
  const BufferPartition* source_buffer_ = nullptr;
  // Whether a typed buffer.view carries an explicit physical byte offset.
  bool has_buffer_byte_offset_ = false;
  // Allocation's backing memory domain, admitted from its source selector.
  loom_value_fact_memory_space_t memory_space_ =
      LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE;
  // Minimum byte alignment of allocated storage or an existing view address.
  int64_t alignment_bytes_ = 1;
  // Whether the allocation borrows an explicit backing pool.
  bool has_pool_ = false;
  // Admitted source view for subview, element, load, and store operations.
  const ViewPartition* source_view_ = nullptr;
  // Source selector for view.dim.
  ViewDimension dimension_;
  // Admitted dependent result view for allocation, construction, and slicing.
  const ViewPartition* result_view_ = nullptr;
  // Source arguments whose fixed-width integer values are unsigned.
  uint32_t unsigned_argument_mask_ = 0;
  // Flattened dimension components whose integer values are unsigned.
  uint16_t unsigned_dimension_mask_ = 0;
  // Flattened subview origin components whose integer values are unsigned.
  uint16_t unsigned_origin_mask_ = 0;
  // Source representation retained at admission for one element value.
  const Partition* element_partition_ = nullptr;
  // Whether a primitive element accepts source writes. Columnar elements
  // retain this independently on each ViewColumn.
  bool element_writable_ = false;
  // Inferred and explicitly selected semantics for one memory observation.
  loom_memory_access_flags_t memory_flags_ = 0;
};

}  // namespace loom::cxx_import

#endif  // LOOM_IMPORT_CXX_BINDING_VIEW_H_
