// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tooling/target/vm/check/object_lifetime.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "iree/base/api.h"
#include "iree/vm/bytecode/module.h"
#include "iree/vm/module_test_util.h"
#include "iree/vm/sync.h"
#include "loom/tools/loom-check/compile.h"
#include "loomc/iree.h"

namespace {

struct Event {
  // Native operation or lifecycle boundary, with static storage duration.
  const char* name;
  // Object identity, or live-object count for a lifecycle boundary.
  int32_t value;
};

struct Trace {
  // Ordered native observations, independent of compiler allocation choices.
  std::vector<Event> events;
  // Objects created but not yet destroyed by their actual final-release
  // callback.
  int32_t live_count = 0;
};

struct Object {
  // Intrusive VM prefix required by the native object contract.
  iree_vm_ref_object_t ref_object;
  // Observer that outlives the invocation, process, and provider.
  Trace* trace;
  // Payload read through the object, exposing stale access to ASAN.
  int32_t identity;
};

void DestroyObject(void* pointer) {
  auto* object = static_cast<Object*>(pointer);
  object->trace->events.push_back({"destroy", object->identity});
  --object->trace->live_count;
  delete object;
}

extern const iree_vm_ref_type_table_t kObjectTypes;
const iree_vm_ref_type_descriptor_t kObjectType = {DestroyObject, &kObjectTypes,
                                                   IREE_SV("object")};
const iree_vm_ref_type_t kRefTypes[] = {&kObjectType};
const iree_vm_ref_type_table_t kObjectTypes = {
    sizeof(kObjectTypes),
    IREE_VM_REF_TYPE_TABLE_FLAG_NONE,
    IREE_SV("lifetime"),
    {kRefTypes, IREE_ARRAYSIZE(kRefTypes)}};

using NativeCall = iree_vm_module_function_start_params_t;

iree_status_t ObserveObject(Trace* trace, const char* event,
                            iree_vm_ref_t value) {
  void* pointer = nullptr;
  IREE_RETURN_IF_ERROR(
      iree_vm_ptr_from_ref_borrowed(value, &kObjectType, &pointer));
  auto* object = static_cast<Object*>(pointer);
  trace->events.push_back({event, object ? object->identity : -1});
  return iree_ok_status();
}

iree_status_t Consume(Trace* trace, const NativeCall* params) {
  iree_vm_ref_t owner = iree_vm_ref_null();
  iree_vm_call_ref_argument_load_move(&params->call, 0, &owner);
  iree_status_t status = ObserveObject(trace, "consume", owner);
  iree_vm_ref_reset(&owner);
  return status;
}

iree_status_t ConsumeRead(Trace* trace, const NativeCall* params) {
  IREE_RETURN_IF_ERROR(Consume(trace, params));
  iree_vm_ref_t pointer = iree_vm_ref_null();
  iree_vm_call_ref_argument_load_borrow(&params->call, 1, &pointer);
  return ObserveObject(trace, "read", pointer);
}

iree_vm_ref_t CreateObject(Trace* trace, int32_t identity) {
  auto* object = new Object;
  iree_vm_ref_object_initialize(&object->ref_object);
  object->trace = trace;
  object->identity = identity;
  ++trace->live_count;
  trace->events.push_back({"create", object->identity});
  void* pointer = object;
  return iree_vm_ref_from_ptr_move(&pointer, &kObjectType);
}

iree_status_t Create(Trace* trace, const NativeCall* params) {
  iree_vm_ref_t owner = CreateObject(
      trace,
      static_cast<int32_t>(iree_vm_call_value_argument_load(&params->call, 0)));
  iree_vm_ref_t borrow =
      iree_vm_ref_from_ptr_borrowed(owner.object, &kObjectType);
  // Publish the borrowed result while the native owner is still live. The
  // actual call boundary acquires its guard; the fixture keeps no extra owner.
  iree_vm_call_ref_result_store_move(&params->call, 1, &borrow);
  iree_vm_call_ref_result_store_move(&params->call, 0, &owner);
  return iree_ok_status();
}

iree_status_t CreateFail(Trace* trace, const NativeCall* params) {
  iree_vm_ref_t owner = CreateObject(
      trace,
      static_cast<int32_t>(iree_vm_call_value_argument_load(&params->call, 0)));
  iree_vm_call_ref_result_store_move(&params->call, 0, &owner);
  trace->events.push_back({"fail", trace->live_count});
  // The second result is intentionally unpublished when the provider fails.
  return iree_make_status(IREE_STATUS_ABORTED, "partial native result failure");
}

iree_status_t CreateNull(Trace*, const NativeCall* params) {
  iree_vm_ref_t value = iree_vm_ref_null();
  iree_vm_call_ref_result_store_move(&params->call, 0, &value);
  iree_vm_call_ref_result_store_move(&params->call, 1, &value);
  return iree_ok_status();
}

iree_status_t Fail(Trace* trace, const NativeCall*) {
  trace->events.push_back({"fail", trace->live_count});
  return iree_make_status(IREE_STATUS_ABORTED, "native lifetime test failure");
}

iree_status_t Observe(Trace* trace, const NativeCall*) {
  trace->events.push_back({"live", trace->live_count});
  return iree_ok_status();
}

iree_status_t RecordEvent(Trace* trace, const NativeCall* params) {
  trace->events.push_back(
      {"event", static_cast<int32_t>(
                    iree_vm_call_value_argument_load(&params->call, 0))});
  return iree_ok_status();
}

iree_status_t Read(Trace* trace, const NativeCall* params) {
  iree_vm_ref_t borrow = iree_vm_ref_null();
  iree_vm_call_ref_argument_load_borrow(&params->call, 0, &borrow);
  return ObserveObject(trace, "read", borrow);
}

iree_status_t ReadPair(Trace* trace, const NativeCall* params) {
  iree_vm_ref_t left = iree_vm_ref_null();
  iree_vm_ref_t right = iree_vm_ref_null();
  iree_vm_call_ref_argument_load_borrow(&params->call, 0, &left);
  iree_vm_call_ref_argument_load_borrow(&params->call, 1, &right);
  IREE_RETURN_IF_ERROR(ObserveObject(trace, "read", left));
  return ObserveObject(trace, "read", right);
}

iree_status_t Count(Trace* trace, const NativeCall* params) {
  iree_vm_ref_t borrow = iree_vm_ref_null();
  iree_vm_call_ref_argument_load_borrow(&params->call, 0, &borrow);
  void* pointer = nullptr;
  IREE_RETURN_IF_ERROR(
      iree_vm_ptr_from_ref_borrowed(borrow, &kObjectType, &pointer));
  auto* object = static_cast<Object*>(pointer);
  trace->events.push_back(
      {"references",
       object ? iree_atomic_ref_count_load(&object->ref_object.ref_count) : 0});
  return iree_ok_status();
}

iree_status_t VisitSpans(Trace* trace, const NativeCall* params, bool write,
                         uint16_t first_span = 2) {
  const uint64_t count = iree_vm_call_value_argument_load(&params->call, 0);
  const auto objects =
      iree_vm_call_span_argument_load(&params->call, first_span);
  const auto values =
      iree_vm_call_span_argument_load(&params->call, first_span + 2);
  if (count != objects.count || count != values.count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "span counts differ");
  }
  const auto* refs = static_cast<const iree_vm_ref_t*>(objects.data);
  auto* bytes = static_cast<uint8_t*>(values.data);
  uint64_t sum = 0;
  int32_t maximum_references = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    void* pointer = nullptr;
    status = iree_vm_ptr_from_ref_borrowed(refs[i], &kObjectType, &pointer);
    if (iree_status_is_ok(status)) {
      const auto* object = static_cast<const Object*>(pointer);
      if (object) {
        maximum_references =
            std::max(maximum_references,
                     iree_atomic_ref_count_load(&object->ref_object.ref_count));
      }
      const uint64_t value = (object ? object->identity : 0) +
                             iree_unaligned_load_le_u64(bytes + i * 8);
      sum += value;
      if (write) {
        iree_unaligned_store_le_u64(bytes + i * 8, value);
      }
    }
  }
  if (iree_status_is_ok(status)) {
    trace->events.push_back({"span_count", static_cast<int32_t>(count)});
    trace->events.push_back({"maximum_references", maximum_references});
    iree_vm_call_value_result_store(&params->call, 0, sum);
  }
  return status;
}

iree_status_t ReadSpans(Trace* trace, const NativeCall* params) {
  return VisitSpans(trace, params, false);
}

iree_status_t WriteSpans(Trace* trace, const NativeCall* params) {
  return VisitSpans(trace, params, true);
}

iree_status_t ReadWideSpans(Trace* trace, const NativeCall* params) {
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 1; i < 15 && iree_status_is_ok(status); ++i) {
    if (iree_vm_call_value_argument_load(&params->call, i) != i) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "fixed argument was overwritten");
    }
  }
  IREE_RETURN_IF_ERROR(status);
  return VisitSpans(trace, params, false, 16);
}

struct ScalarSpanCase {
  // Declared native element type.
  iree_vm_scalar_type_t kind;
  // Exact packed width expected by this consumer.
  uint8_t byte_width;
  // Bits written by the source program into each element.
  uint64_t bits;
};
constexpr ScalarSpanCase kScalarSpanCases[] = {
    {IREE_VM_SCALAR_TYPE_I8, 1, 0xE9},
    {IREE_VM_SCALAR_TYPE_I16, 2, 0xCFC7},
    {IREE_VM_SCALAR_TYPE_I32, 4, 0xFFDC3532},
    {IREE_VM_SCALAR_TYPE_I64, 8, 12345},
    {IREE_VM_SCALAR_TYPE_F8E4M3FN, 1, 0x3C},
    {IREE_VM_SCALAR_TYPE_F8E5M2, 1, 0x3E},
    {IREE_VM_SCALAR_TYPE_F16, 2, 0x3E00},
    {IREE_VM_SCALAR_TYPE_BF16, 2, 0x3FC0},
    {IREE_VM_SCALAR_TYPE_F32, 4, 0x3FC00000},
    {IREE_VM_SCALAR_TYPE_F64, 8, 0x3FF8000000000000},
    {IREE_VM_SCALAR_TYPE_I64, 8, 739},
    {IREE_VM_SCALAR_TYPE_I64, 8, 90210},
};

iree_status_t ReadScalarSpans(Trace* trace, const NativeCall* params) {
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0;
       i < IREE_ARRAYSIZE(kScalarSpanCases) && iree_status_is_ok(status); ++i) {
    const auto span = iree_vm_call_span_argument_load(&params->call, i * 2);
    if (span.count != 2) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "scalar span count differs");
    }
    const auto& expected = kScalarSpanCases[i];
    const auto* bytes = static_cast<const uint8_t*>(span.data);
    for (uint16_t element = 0;
         element < span.count && iree_status_is_ok(status); ++element) {
      for (uint16_t byte = 0;
           byte < expected.byte_width && iree_status_is_ok(status); ++byte) {
        if (bytes[element * expected.byte_width + byte] !=
            static_cast<uint8_t>(expected.bits >> (byte * 8))) {
          status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "scalar span bytes differ");
        }
      }
    }
  }
  IREE_RETURN_IF_ERROR(status);
  trace->events.push_back({"scalar_spans", IREE_ARRAYSIZE(kScalarSpanCases)});
  return iree_ok_status();
}

const iree_vm_module_signature_type_t kOwnedFields[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};
const iree_vm_module_signature_type_t kBorrowedFields[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_PTR, 0}};
const iree_vm_module_signature_type_t kPairFields[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_PTR, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_PTR, 0}};
const iree_vm_module_signature_type_t kFactoryFields[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_PTR, 0}};
const iree_vm_module_signature_type_t kIdentityFields[] = {
    {IREE_VM_SCALAR_TYPE_I32, 0}};
const iree_vm_module_signature_type_t kOwnerSpanFields[] = {
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN |
         IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN_READ_ONLY |
         IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF,
     0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN |
         IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN_READ_ONLY |
         static_cast<uint16_t>(IREE_VM_SCALAR_TYPE_I64),
     0}};
const iree_vm_module_signature_type_t kSpanFields[] = {
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN |
         IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN_READ_ONLY |
         IREE_VM_MODULE_SIGNATURE_TYPE_KIND_PTR,
     0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN |
         IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN_READ_ONLY |
         static_cast<uint16_t>(IREE_VM_SCALAR_TYPE_I64),
     0}};
const iree_vm_module_signature_type_t kWritableSpanFields[] = {
    kSpanFields[0],
    kSpanFields[1],
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN |
         static_cast<uint16_t>(IREE_VM_SCALAR_TYPE_I64),
     0}};
const auto kWideSpanFields = [] {
  std::array<iree_vm_module_signature_type_t, 17> fields = {};
  for (size_t i = 0; i < 15; ++i) {
    fields[i] = {IREE_VM_SCALAR_TYPE_I64, 0};
  }
  fields[15] = kSpanFields[1];
  fields[16] = kSpanFields[2];
  return fields;
}();
const auto kScalarSpanFields = [] {
  std::array<iree_vm_module_signature_type_t, IREE_ARRAYSIZE(kScalarSpanCases)>
      fields = {};
  for (size_t i = 0; i < fields.size(); ++i) {
    fields[i] = {static_cast<uint16_t>(
                     IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN |
                     IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN_READ_ONLY |
                     kScalarSpanCases[i].kind),
                 0};
  }
  return fields;
}();
const iree_vm_module_signature_type_t kSumFields[] = {
    {IREE_VM_SCALAR_TYPE_I64, 0}};
const iree_vm_module_callable_type_declaration_t kCallableTypes[] = {
    {{{}, {}}, 0, 0, 0},
    {{{}, {kFactoryFields, 2, 0, 2, 0}}, 0, 0, 0},
    {{{kIdentityFields, 1, 1, 0, 0}, {}}, 0, 0, 0},
    {{{kIdentityFields, 1, 1, 0, 0}, {kFactoryFields, 2, 0, 2, 0}}, 0, 0, 0},
    {{{kOwnedFields, 1, 0, 1, 0}, {}}, 0, 0, 0},
    {{{kBorrowedFields, 1, 0, 1, 0}, {}}, 0, 0, 0},
    {{{kFactoryFields, 2, 0, 2, 0}, {}}, 0, 0, 0},
    {{{kPairFields, 2, 0, 2, 0}, {}}, 0, 0, 0},
    {{{kOwnerSpanFields, 3, 6, 0, 0}, {kSumFields, 1, 1, 0, 0}}, 0, 0, 0},
    {{{kWritableSpanFields, 3, 6, 0, 0}, {kSumFields, 1, 1, 0, 0}}, 0, 0, 0},
    {{{kSpanFields, 3, 6, 0, 0}, {kSumFields, 1, 1, 0, 0}}, 0, 0, 0},
    {{{kScalarSpanFields.data(), 12, 24, 0, 0}, {}}, 0, 0, 0},
    {{{kWideSpanFields.data(), 17, 20, 0, 0}, {kSumFields, 1, 1, 0, 0}},
     0,
     0,
     0}};
const iree_vm_module_export_declaration_t kExports[] = {
    {IREE_SV("consume"), 4, 0, 0},
    {IREE_SV("consume_read"), 6, 9, 0},
    {IREE_SV("count"), 5, 8, 0},
    {IREE_SV("create"), 3, 1, 0},
    {IREE_SV("create_fail"), 3, 2, 0},
    {IREE_SV("create_null"), 1, 3, 0},
    {IREE_SV("event"), 2, 10, 0},
    {IREE_SV("fail"), 0, 4, 0},
    {IREE_SV("observe"), 0, 5, 0},
    {IREE_SV("read"), 5, 6, 0},
    {IREE_SV("read_owners"), 8, 11, 0},
    {IREE_SV("read_pair"), 7, 7, 0},
    {IREE_SV("read_spans"), 10, 11, 0},
    {IREE_SV("read_wide_spans"), 12, 13, 0},
    {IREE_SV("scalar_spans"), 11, 14, 0},
    {IREE_SV("write_spans"), 9, 12, 0}};
using NativeFunction = iree_status_t (*)(Trace*, const NativeCall*);
constexpr NativeFunction kFunctions[] = {
    Consume,     Create,    CreateFail, CreateNull,    Fail,
    Observe,     Read,      ReadPair,   Count,         ConsumeRead,
    RecordEvent, ReadSpans, WriteSpans, ReadWideSpans, ReadScalarSpans};

struct ObjectModule {
  // TableModule and its contained VM module both occupy offset zero.
  iree::vm::testing::TableModule table;
  // Observer borrowed for the complete provider lifetime.
  Trace* trace;

  static iree_status_t Start(iree_vm_module_t* module, const NativeCall* params,
                             iree_vm_execution_outcome_t* outcome) {
    auto* self = reinterpret_cast<ObjectModule*>(module);
    IREE_RETURN_IF_ERROR(
        kFunctions[params->function_ordinal](self->trace, params));
    *outcome = IREE_VM_EXECUTION_OUTCOME_COMPLETED;
    return iree_ok_status();
  }
};
static_assert(std::is_standard_layout_v<ObjectModule>);
static_assert(offsetof(ObjectModule, table) == 0);

// Owns runtime handles across partial setup, terminal failure, and normal exit.
struct Execution {
  // Construction registry borrowing the static native type table.
  iree_vm_environment_t* environment = nullptr;
  // Bytecode module borrowing the compiler artifact until execution completes.
  iree_vm_module_t* module = nullptr;
  // Linked executable and native module ownership.
  iree_vm_program_t* program = nullptr;
  // Process state, released before the invocation storage is retired.
  iree_vm_process_t* process = nullptr;
  // Initialized invocation, or null when initialization did not succeed.
  iree_vm_invocation_t* invocation = nullptr;
  // Host-provided storage for real VM frames, including overflow packets.
  alignas(iree_max_align_t) std::array<uint8_t, 64 * 1024> storage = {};

  ~Execution() {
    iree_vm_process_release(process);
    if (invocation) {
      iree_vm_invocation_deinitialize(invocation);
    }
    iree_vm_program_release(program);
    iree_vm_module_release(module);
    iree_vm_environment_free(environment);
  }

  iree_status_t Initialize(iree_const_byte_span_t contents,
                           iree_vm_module_t* provider,
                           iree_allocator_t allocator) {
    IREE_RETURN_IF_ERROR(iree_vm_environment_allocate(allocator, &environment));
    IREE_RETURN_IF_ERROR(iree_vm_environment_register_ref_type_table(
        environment, &kObjectTypes));
    IREE_RETURN_IF_ERROR(iree_vm_bytecode_module_create(
        environment, IREE_SV("client"), {contents, iree_allocator_null()},
        allocator, &module));
    iree_vm_module_t* libraries[] = {provider};
    IREE_RETURN_IF_ERROR(iree_vm_program_create(
        {module, iree_vm_module_span_from_array(libraries)}, allocator,
        &program));
    IREE_RETURN_IF_ERROR(iree_vm_invocation_initialize(
        iree_make_byte_span(storage.data(), storage.size()), &invocation));
    iree_vm_error_t* raised = nullptr;
    IREE_RETURN_IF_ERROR(iree_vm_process_create(program, invocation,
                                                iree_vm_variant_span_empty(),
                                                allocator, &process, &raised));
    return raised ? iree_vm_error_consume_status(raised) : iree_ok_status();
  }
};

iree_status_t Execute(iree_const_byte_span_t contents, bool borrowed_argument,
                      iree_allocator_t allocator,
                      iree_string_builder_t* output) {
  Trace trace;
  {
    ObjectModule provider;
    provider.trace = &trace;
    provider.table.vtable().function_start = ObjectModule::Start;
    IREE_RETURN_IF_ERROR(provider.table.Publish(
        iree::vm::testing::TableModuleDefinition(IREE_SV("lifetime"),
                                                 IREE_ARRAYSIZE(kFunctions))
            .WithRefTypes(kRefTypes)
            .WithCallableTypes(kCallableTypes)
            .WithExports(kExports)));
    Execution execution;
    IREE_RETURN_IF_ERROR(
        execution.Initialize(contents, provider.table.module(), allocator));
    iree_vm_function_t function;
    IREE_RETURN_IF_ERROR(iree_vm_process_lookup_function(
        execution.process, IREE_SV("client"), IREE_SV("run"), &function));
    // The host owner covers the complete synchronous invocation, as it would
    // when passing a native frame or tokenizer to compiled methods.
    iree_vm_ref_t owner =
        borrowed_argument ? CreateObject(&trace, 1) : iree_vm_ref_null();
    iree_vm_variant_t arguments[] = {iree_vm_variant_from_ref_borrowed(owner)};
    iree_vm_error_t* raised = nullptr;
    iree_status_t status = iree_vm_invoke(
        execution.invocation, function,
        borrowed_argument ? iree_vm_variant_span_from_array(arguments)
                          : iree_vm_variant_span_empty(),
        iree_vm_variant_span_empty(), &raised);
    if (iree_status_is_ok(status) && raised) {
      status = iree_vm_error_consume_status(raised);
    }
    trace.events.push_back(
        {iree_status_code_string(iree_status_code(status)), trace.live_count});
    iree_status_ignore(status);
    iree_vm_ref_reset(&owner);
  }
  trace.events.push_back({"retired", trace.live_count});
  iree_status_t status = iree_ok_status();
  for (size_t i = 0; i < trace.events.size() && iree_status_is_ok(status);
       ++i) {
    const Event& event = trace.events[i];
    status = iree_string_builder_append_format(output, "%s %d\n", event.name,
                                               event.value);
  }
  return status;
}

bool Match(const loom_check_emit_provider_t*, iree_string_view_t name) {
  return iree_string_view_equal(name, IREE_SV("vm-object-lifetime"));
}

iree_status_t Emit(const loom_check_emit_provider_t*,
                   const loom_check_emit_provider_request_t* request) {
  const iree_string_view_t target_options =
      iree_string_view_trim(request->target_options);
  const bool borrowed_argument =
      iree_string_view_equal(target_options, IREE_SV("borrowed-argument"));
  if (!iree_string_view_is_empty(target_options) && !borrowed_argument) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "vm-object-lifetime runs @run with optional borrowed-argument");
  }
  loomc_target_profile_t* target_profile = nullptr;
  IREE_RETURN_IF_ERROR(loom_check_compile_session_select_target_profile(
      request->environment->compile_session, IREE_SV("vm:core"),
      &target_profile));
  const loom_check_compile_artifact_options_t options = {
      .artifact_format = IREE_SV("vm"),
      .root = IREE_SV("run"),
      .target_profile = target_profile,
      .lower_source_to_low = true,
      .control_flow_lowering = LOOMC_TARGET_CONTROL_FLOW_LOWERING_CFG,
  };
  loomc_result_t* result = nullptr;
  iree_status_t status =
      loom_check_compile_artifact(request, &options, &result);
  loomc_target_profile_release(target_profile);
  const loomc_artifact_t* artifact = nullptr;
  if (iree_status_is_ok(status) && result) {
    status = loom_check_compile_select_artifact(
        result, LOOMC_ARTIFACT_KIND_EXECUTABLE, options.artifact_format,
        &artifact);
  }
  loomc_source_t* source = nullptr;
  if (iree_status_is_ok(status) && artifact) {
    status = iree_status_from_loomc(loomc_artifact_create_source(
        artifact, LOOMC_SOURCE_FORMAT_UNKNOWN,
        loomc_allocator_from_iree(request->host_allocator), &source));
  }
  loomc_result_release(result);
  if (iree_status_is_ok(status) && source) {
    const loomc_byte_span_t contents = loomc_source_contents(source);
    status =
        Execute(iree_make_const_byte_span(contents.data, contents.data_length),
                borrowed_argument, request->host_allocator,
                &request->result->actual_output);
  }
  loomc_source_release(source);
  return status;
}

iree_status_t AppendNames(const loom_check_emit_provider_t*,
                          iree_string_builder_t* output) {
  return iree_string_builder_append_cstring(output, "vm-object-lifetime");
}

const loom_check_emit_provider_t kEmitProvider = {
    .name = IREE_SVL("vm-object-lifetime"),
    .match = Match,
    .execute = Emit,
    .append_names = AppendNames,
};
const loom_check_emit_provider_t* const kEmitProviders[] = {&kEmitProvider};

}  // namespace

const loom_check_provider_t loom_vm_object_lifetime_check_provider = {
    .name = IREE_SVL("vm-object-lifetime"),
    .emit_providers = kEmitProviders,
    .emit_provider_count = IREE_ARRAYSIZE(kEmitProviders),
};
