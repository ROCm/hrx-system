// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Dense target-low descriptor table ABI.
//
// The low descriptor table is the compact runtime form consumed by target-low
// verification, scheduling, allocation feedback, and final target emitters.
// Generator inputs can be rich and target-specific; this ABI is intentionally
// flat, pointer-light, and shardable so selected target packages can link only
// the descriptor sets they need.

#ifndef LOOM_CODEGEN_LOW_DESCRIPTORS_H_
#define LOOM_CODEGEN_LOW_DESCRIPTORS_H_

#include "iree/base/api.h"
#include "iree/base/string_builder.h"
#include "loom/ir/ir.h"
#include "loom/ir/scalar_type.h"
#include "loom/target/types.h"
#include "loom/util/string_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

// ABI version for descriptor sets consumed by this header.
#define LOOM_LOW_DESCRIPTOR_SET_ABI_VERSION 74u

// Sentinel for absent target-family or descriptor-set stable IDs.
#define LOOM_LOW_STABLE_ID_NONE UINT64_C(0)

// Sentinel for absent 16-bit table identifiers.
#define LOOM_LOW_ID_NONE UINT16_MAX

// Sentinel for descriptor sets that are not part of a target-owned dense table.
#define LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE UINT16_MAX

// Sentinel for absent descriptor ordinals.
#define LOOM_LOW_DESCRIPTOR_ORDINAL_NONE UINT32_MAX

// Sentinel for absent asm-form ordinals. Descriptor sets contain at most
// UINT16_MAX asm forms so canonical ordinals remain compact.
#define LOOM_LOW_ASM_FORM_ORDINAL_NONE UINT16_MAX

// Sentinel for asm forms whose results all use ordinary carrier inference.
#define LOOM_LOW_ASM_RESULT_TYPE_START_NONE UINT16_MAX

// Sentinel used before verification; verified descriptors must name a class.
#define LOOM_LOW_SCHEDULE_CLASS_NONE UINT16_MAX

// Sentinel for absent register classes.
#define LOOM_LOW_REG_CLASS_NONE UINT16_MAX

// Sentinel for absent register parts.
#define LOOM_LOW_REGISTER_PART_NONE UINT16_MAX

// Sentinel for absent enum immediate domains.
#define LOOM_LOW_ENUM_DOMAIN_NONE UINT16_MAX

// Sentinel for absent resources.
#define LOOM_LOW_RESOURCE_NONE UINT16_MAX

// Sentinel for absent timing events.
#define LOOM_LOW_TIMING_EVENT_NONE UINT16_MAX

typedef uint8_t loom_low_operand_role_t;

// Logical handle effects of target instructions. Consuming transfers and
// releases use structural Low operations with ordinary ownership descriptors.
typedef uint8_t loom_low_ownership_effect_t;
enum loom_low_ownership_effect_e {
  LOOM_LOW_OWNERSHIP_NONE = 0,
  LOOM_LOW_OWNERSHIP_BORROW = 1,
  LOOM_LOW_OWNERSHIP_RETAIN = 2,
  LOOM_LOW_OWNERSHIP_OWNED = 3,
  LOOM_LOW_OWNERSHIP_BORROWED = 4,
  // Nonconsuming copy into independent storage, preserving borrowed state.
  LOOM_LOW_OWNERSHIP_COPY = 5,
};

enum loom_low_operand_role_e {
  // Unknown or uninitialized operand role.
  LOOM_LOW_OPERAND_ROLE_UNKNOWN = 0,
  // SSA result defined by the descriptor.
  LOOM_LOW_OPERAND_ROLE_RESULT = 1,
  // SSA operand consumed by the descriptor.
  LOOM_LOW_OPERAND_ROLE_OPERAND = 2,
  // Non-SSA read/write role; verified low packets use separate rows.
  LOOM_LOW_OPERAND_ROLE_OPERAND_RESULT = 3,
  // Predicate or mask operand controlling execution.
  LOOM_LOW_OPERAND_ROLE_PREDICATE = 4,
  // Memory-address, resource, or descriptor operand.
  LOOM_LOW_OPERAND_ROLE_RESOURCE = 5,
  // Target-owned implicit architectural operand.
  LOOM_LOW_OPERAND_ROLE_IMPLICIT = 6,
};

// Canonical source binding compiled from descriptor operand field names.
// Dynamic contract adapters use this instead of inspecting target-owned text.
typedef uint8_t loom_low_operand_source_binding_t;

enum loom_low_operand_source_binding_e {
  // The operand has no canonical dynamic source binding.
  LOOM_LOW_OPERAND_SOURCE_BINDING_NONE = 0,
  // Left-hand contraction input.
  LOOM_LOW_OPERAND_SOURCE_BINDING_LHS = 1,
  // Right-hand contraction input.
  LOOM_LOW_OPERAND_SOURCE_BINDING_RHS = 2,
  // Contraction accumulator input.
  LOOM_LOW_OPERAND_SOURCE_BINDING_ACCUMULATOR = 3,
  // Sparse contraction metadata or index input.
  LOOM_LOW_OPERAND_SOURCE_BINDING_SPARSE_METADATA = 4,
  // Scale associated with the left-hand contraction input.
  LOOM_LOW_OPERAND_SOURCE_BINDING_LHS_SCALE = 5,
  // Scale associated with the right-hand contraction input.
  LOOM_LOW_OPERAND_SOURCE_BINDING_RHS_SCALE = 6,
};

typedef enum loom_low_operand_address_map_kind_e {
  // Operand can directly address any unit assigned by its register class.
  LOOM_LOW_OPERAND_ADDRESS_MAP_DIRECT = 0,
  // Operand directly encodes only the low |addressable_unit_count| units. A
  // nonzero address-state slot also requires that slot's low window.
  LOOM_LOW_OPERAND_ADDRESS_MAP_LOW_SUBSET = 1,
  // Operand encodes a low window selected by target-owned address state.
  LOOM_LOW_OPERAND_ADDRESS_MAP_TARGET_STATE = 2,
} loom_low_operand_address_map_kind_t;

// Bitset of descriptor operand flags.
typedef uint16_t loom_low_operand_flags_t;

// Operand is omitted from the target assembly spelling but participates in low
// semantics. Rows with role IMPLICIT are also omitted from low packet operands.
#define LOOM_LOW_OPERAND_FLAG_IMPLICIT ((uint16_t)1u << 0)
// Operand shares packet storage identity with another operand through a tie.
#define LOOM_LOW_OPERAND_FLAG_TIED ((uint16_t)1u << 1)
// Result storage begins in the packet Pre phase before untied input reads end.
#define LOOM_LOW_OPERAND_FLAG_EARLY_CLOBBER ((uint16_t)1u << 2)
// Operand is optional for some descriptor forms.
#define LOOM_LOW_OPERAND_FLAG_OPTIONAL ((uint16_t)1u << 3)
// Operand reads target architectural state named by its register class.
#define LOOM_LOW_OPERAND_FLAG_STATE_READ ((uint16_t)1u << 4)
// Operand writes target architectural state named by its register class.
#define LOOM_LOW_OPERAND_FLAG_STATE_WRITE ((uint16_t)1u << 5)
// Operand reads implicit state that constrains scheduling but is not a hidden
// value dependency for generic CSE identity.
#define LOOM_LOW_OPERAND_FLAG_SCHEDULE_ONLY_STATE ((uint16_t)1u << 6)
// Result may be safely rematerialized near each use. The descriptor generator
// derives this projection after validating the result constraint, packet
// effects, descriptor flags, and target-state behavior.
#define LOOM_LOW_OPERAND_FLAG_REMATERIALIZABLE ((uint16_t)1u << 7)
// Operand participates in a tied partial-write chain. The packet preserves the
// disjoint register parts supplied by the tied input without reading them for
// execution, and writes only the result's declared register part. The source
// establishes issue order and storage identity but not completion dependence.
// A named source part must be defined. An unnamed source part preserves the
// available unwritten parts without requiring any of them to be defined.
#define LOOM_LOW_OPERAND_FLAG_STORAGE_CONTINUATION ((uint16_t)1u << 8)
// Operand row describes zero or more trailing packet operands. Variadic rows
// are explicit packet operands and must terminate the descriptor operand list.
#define LOOM_LOW_OPERAND_FLAG_VARIADIC ((uint16_t)1u << 9)
// State only masks independent lane execution. Widening the mask preserves
// results in previously active lanes; added lanes cannot influence those
// results. Unlike SCHEDULE_ONLY_STATE, this excludes rounding modes and
// cross-lane value dependencies.
#define LOOM_LOW_OPERAND_FLAG_EXECUTION_MASK ((uint16_t)1u << 10)
// State write only removes lanes from its incoming execution mask. The same
// descriptor also reads that mask. This licenses widening lane-local work
// across this write, not across arbitrary mask replacement or restoration.
#define LOOM_LOW_OPERAND_FLAG_NARROWS_EXECUTION_MASK ((uint16_t)1u << 11)
// Implicit state update commutes with every other marked update to the same
// architectural register, for all legal inputs and incoming state. This does
// not permit removing, duplicating, or speculating execution. Reads and
// unmarked writes still observe source order; native write events remain.
#define LOOM_LOW_OPERAND_FLAG_COMMUTATIVE_STATE_UPDATE ((uint16_t)1u << 12)
// Implicit write whose value has no hidden reader in the complete descriptor
// namespace, including register aliases. The generator derives this property;
// explicit readers name SSA state results instead. Value reuse may ignore the
// discarded write, while scheduling retains its STATE_WRITE hazard.
#define LOOM_LOW_OPERAND_FLAG_UNOBSERVED_STATE_WRITE ((uint16_t)1u << 13)

// Bitset of register-class alternative flags.
typedef uint8_t loom_low_reg_class_alt_flags_t;

// Register-class alternative is preferred by target lowering.
#define LOOM_LOW_REG_CLASS_ALT_FLAG_PREFERRED ((uint8_t)1u << 0)
// Alternative represents an immediate or literal instead of a register class.
#define LOOM_LOW_REG_CLASS_ALT_FLAG_IMMEDIATE ((uint8_t)1u << 1)
// Alternative is legal only after physical register assignment.
#define LOOM_LOW_REG_CLASS_ALT_FLAG_PHYSICAL_ONLY ((uint8_t)1u << 2)
// Input storage remains live through result writes in the alternative's
// selected execution mode. Other register alternatives retain ordinary timing.
#define LOOM_LOW_REG_CLASS_ALT_FLAG_LATE_READ ((uint8_t)1u << 3)

// Bitset of register-class flags.
typedef uint16_t loom_low_reg_class_flags_t;

// Register-part definedness mask within one allocation unit.
typedef uint32_t loom_low_register_part_mask_t;

// Register class is virtual-only and has no physical register inventory.
#define LOOM_LOW_REG_CLASS_FLAG_VIRTUAL_ONLY ((uint16_t)1u << 0)
// Register class represents target-visible physical storage and participates
// in physical allocation. This does not constrain whether values carry a
// semantic value type.
#define LOOM_LOW_REG_CLASS_FLAG_PHYSICAL ((uint16_t)1u << 1)
// Register class contains reference-counted or GC-visible references. A
// spillable reference class requires target storage transfers that preserve
// ownership; otherwise the class also declares UNSPILLABLE.
#define LOOM_LOW_REG_CLASS_FLAG_REFERENCE ((uint16_t)1u << 2)
// Register class cannot be represented in spill storage.
#define LOOM_LOW_REG_CLASS_FLAG_UNSPILLABLE ((uint16_t)1u << 3)
// Class storage is selected from an explicit physical-register candidate
// slice. Ordinary classes use descriptor-set physical register IDs; classes
// with CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES use candidate ordinal bases.
// Each direct candidate owns an arbitrary set of atomic storage units used for
// overlap checks.
#define LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS ((uint16_t)1u << 4)
// Values spanning multiple units require an even base register ordinal.
#define LOOM_LOW_REG_CLASS_FLAG_EVEN_ALIGNED_TUPLES ((uint16_t)1u << 5)
// Locations in an explicit physical class use contiguous candidate ordinal
// ranges, including one-unit ranges. Classes without this flag use direct
// physical IDs and declared aggregate-register views.
#define LOOM_LOW_REG_CLASS_FLAG_CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES \
  ((uint16_t)1u << 6)
// Distinct locations in this exact class are disjoint physical units whose
// complete contents can exchange in one synchronous native instruction without
// temporary storage or writes to other storage or architectural state. Aliased
// views do not inherit this capability.
#define LOOM_LOW_REG_CLASS_FLAG_EXCHANGE ((uint16_t)1u << 7)
// Ordinary writes preserve inactive execution lanes. Values observed after
// leaving a loop retain those lanes while other lanes continue iterating;
// expanded-execution writes must respect that cyclic storage lifetime.
#define LOOM_LOW_REG_CLASS_FLAG_LANE_MASKED ((uint16_t)1u << 8)
// Architectural state selecting the active lanes of LANE_MASKED storage.
// A state write can activate different lanes unless it only narrows the mask.
#define LOOM_LOW_REG_CLASS_FLAG_EXECUTION_MASK ((uint16_t)1u << 9)
// Disjoint physical units in this exact class admit a synchronous sequence of
// exchanges when no temporary is available. The target preserves all other
// storage and restores any live exchange condition before the next transfer.
#define LOOM_LOW_REG_CLASS_FLAG_COMPOSED_EXCHANGE ((uint16_t)1u << 10)
// Keep this class in registers through scheduling and allocation repair.
// Native transfers are available if those repairs exhaust the class.
#define LOOM_LOW_REG_CLASS_FLAG_DEFERRED_SPILL ((uint16_t)1u << 11)
// Classes whose capacity constrains scheduling even when spills are possible.
#define LOOM_LOW_REG_CLASS_FLAGS_REGISTER_FIRST \
  (LOOM_LOW_REG_CLASS_FLAG_UNSPILLABLE | LOOM_LOW_REG_CLASS_FLAG_DEFERRED_SPILL)

typedef enum loom_low_spill_slot_space_e {
  // Unknown or uninitialized spill storage space.
  LOOM_LOW_SPILL_SLOT_SPACE_UNKNOWN = 0,
  // CPU stack-frame storage.
  LOOM_LOW_SPILL_SLOT_SPACE_STACK = 1,
  // GPU per-lane scratch storage.
  LOOM_LOW_SPILL_SLOT_SPACE_SCRATCH = 2,
  // Target-private per-invocation storage.
  LOOM_LOW_SPILL_SLOT_SPACE_PRIVATE = 3,
  // GPU local data share or workgroup storage.
  LOOM_LOW_SPILL_SLOT_SPACE_LDS = 4,
} loom_low_spill_slot_space_t;

typedef enum loom_low_immediate_kind_e {
  // Unknown or uninitialized immediate kind.
  LOOM_LOW_IMMEDIATE_KIND_UNKNOWN = 0,
  // Signed integer immediate.
  LOOM_LOW_IMMEDIATE_KIND_SIGNED = 1,
  // Unsigned integer immediate.
  LOOM_LOW_IMMEDIATE_KIND_UNSIGNED = 2,
  // Symbol, function, block, or descriptor ordinal immediate.
  LOOM_LOW_IMMEDIATE_KIND_ORDINAL = 3,
  // Target-specific enum immediate.
  LOOM_LOW_IMMEDIATE_KIND_ENUM = 4,
  // A module symbol whose encoding is assigned when the artifact is linked.
  LOOM_LOW_IMMEDIATE_KIND_SYMBOL = 5,
} loom_low_immediate_kind_t;

// Bitset of immediate flags.
typedef uint16_t loom_low_immediate_flags_t;

// An ordinal also accepts a symbolic relocation in place of its literal value.
#define LOOM_LOW_IMMEDIATE_FLAG_SYMBOLIC ((uint16_t)1u << 0)
// Immediate value is encoded relative to the current packet or block.
#define LOOM_LOW_IMMEDIATE_FLAG_RELATIVE ((uint16_t)1u << 1)
// Immediate may be omitted from packet attributes and uses default_value.
#define LOOM_LOW_IMMEDIATE_FLAG_DEFAULT_VALUE ((uint16_t)1u << 2)
// Symbolic form names a module-local global.rodata.def payload.
#define LOOM_LOW_IMMEDIATE_FLAG_READ_ONLY_DATA ((uint16_t)1u << 3)
// Symbolic form names a module-local data declaration or definition.
#define LOOM_LOW_IMMEDIATE_FLAG_DATA_SYMBOL ((uint16_t)1u << 4)

typedef enum loom_low_effect_kind_e {
  // Unknown or uninitialized effect kind.
  LOOM_LOW_EFFECT_KIND_UNKNOWN = 0,
  // Descriptor reads memory or an external resource.
  LOOM_LOW_EFFECT_KIND_READ = 1,
  // Descriptor writes memory or an external resource.
  LOOM_LOW_EFFECT_KIND_WRITE = 2,
  // Descriptor may call outside the current low region.
  LOOM_LOW_EFFECT_KIND_CALL = 3,
  // Descriptor orders memory or protocol dependencies. This is a compiler
  // scheduling constraint, not an instruction classification or execution
  // scope.
  LOOM_LOW_EFFECT_KIND_BARRIER = 4,
  // Descriptor observes or mutates a target counter.
  LOOM_LOW_EFFECT_KIND_COUNTER = 5,
  // Descriptor has convergent execution semantics.
  LOOM_LOW_EFFECT_KIND_CONVERGENT = 6,
  // Descriptor changes control flow.
  LOOM_LOW_EFFECT_KIND_CONTROL = 7,
} loom_low_effect_kind_t;

typedef enum loom_low_memory_space_e {
  // Effect has no memory-space attachment.
  LOOM_LOW_MEMORY_SPACE_NONE = 0,
  // Generic or target-default memory space.
  LOOM_LOW_MEMORY_SPACE_GENERIC = 1,
  // Device or process global memory.
  LOOM_LOW_MEMORY_SPACE_GLOBAL = 2,
  // Workgroup, shared, or LDS memory.
  LOOM_LOW_MEMORY_SPACE_WORKGROUP = 3,
  // Stack, frame, or spill memory.
  LOOM_LOW_MEMORY_SPACE_STACK = 4,
  // Wasm linear memory.
  LOOM_LOW_MEMORY_SPACE_WASM_MEMORY = 6,
} loom_low_memory_space_t;

// Bitset of effect flags.
typedef uint16_t loom_low_effect_flags_t;

// Effect preserves its source-relative order during scheduling. Each execution
// of an ordered memory effect is also independently observable. Issue ordering
// does not imply completion of preceding asynchronous memory effects.
#define LOOM_LOW_EFFECT_FLAG_ORDERED ((uint16_t)1u << 0)
// Effect participates in alias-like dependency construction.
#define LOOM_LOW_EFFECT_FLAG_DEPENDENCY ((uint16_t)1u << 1)
// The packet accepts the non-temporal modifier on this memory access.
#define LOOM_LOW_EFFECT_FLAG_SUPPORTS_NON_TEMPORAL ((uint16_t)1u << 2)
// A barrier orders execution without clobbering architectural registers.
// Register writes and clobbers declared by the packet still apply.
#define LOOM_LOW_EFFECT_FLAG_PRESERVES_REGISTER_STATE ((uint16_t)1u << 3)

typedef enum loom_low_storage_lease_kind_e {
  // Unknown or uninitialized lease kind.
  LOOM_LOW_STORAGE_LEASE_UNKNOWN = 0,
  // Packet may read an operand's physical storage after issue.
  LOOM_LOW_STORAGE_LEASE_SOURCE_READ = 1,
  // Packet owns a result's physical storage until the result retires.
  LOOM_LOW_STORAGE_LEASE_RESULT_WRITE = 2,
} loom_low_storage_lease_kind_t;

typedef enum loom_low_storage_lease_attachment_e {
  // Unknown or uninitialized lease attachment.
  LOOM_LOW_STORAGE_LEASE_ATTACHMENT_UNKNOWN = 0,
  // Lease attaches to a packet operand.
  LOOM_LOW_STORAGE_LEASE_ATTACHMENT_OPERAND = 1,
  // Lease attaches to a packet result.
  LOOM_LOW_STORAGE_LEASE_ATTACHMENT_RESULT = 2,
} loom_low_storage_lease_attachment_t;

typedef enum loom_low_storage_lease_release_scope_e {
  // Unknown or uninitialized release scope.
  LOOM_LOW_STORAGE_LEASE_RELEASE_SCOPE_UNKNOWN = 0,
  // Release is controlled by a target progress class.
  LOOM_LOW_STORAGE_LEASE_RELEASE_SCOPE_PROGRESS_CLASS = 1,
} loom_low_storage_lease_release_scope_t;

enum loom_low_storage_lease_flag_bits_e {
  // The lease becomes active when its packet issues.
  LOOM_LOW_STORAGE_LEASE_FLAG_STARTS_AT_ISSUE = 1u << 0,
  // The lease must be released before leaving its block.
  LOOM_LOW_STORAGE_LEASE_FLAG_RELEASE_BEFORE_BOUNDARY = 1u << 1,
  // The lease may be represented as carried state across block edges.
  LOOM_LOW_STORAGE_LEASE_FLAG_MAY_CARRY_ACROSS_BOUNDARY = 1u << 2,
  // The allocator may opportunistically release the lease to reduce pressure.
  LOOM_LOW_STORAGE_LEASE_FLAG_RELEASE_FOR_PRESSURE = 1u << 3,
  // The progress counter retires marked events in the same release class
  // and group in issue order. Waiting for one can leave later events pending.
  // This guides placement and grants no permission to reuse storage.
  LOOM_LOW_STORAGE_LEASE_FLAG_ORDERED = 1u << 4,
  // Complete set of declared storage lease flags.
  LOOM_LOW_STORAGE_LEASE_FLAG_ALL =
      LOOM_LOW_STORAGE_LEASE_FLAG_STARTS_AT_ISSUE |
      LOOM_LOW_STORAGE_LEASE_FLAG_RELEASE_BEFORE_BOUNDARY |
      LOOM_LOW_STORAGE_LEASE_FLAG_MAY_CARRY_ACROSS_BOUNDARY |
      LOOM_LOW_STORAGE_LEASE_FLAG_RELEASE_FOR_PRESSURE |
      LOOM_LOW_STORAGE_LEASE_FLAG_ORDERED,
};
typedef uint16_t loom_low_storage_lease_flags_t;

typedef enum loom_low_constraint_kind_e {
  // Unknown or uninitialized constraint kind.
  LOOM_LOW_CONSTRAINT_KIND_UNKNOWN = 0,
  // Two descriptor operands must use the same assigned register.
  LOOM_LOW_CONSTRAINT_KIND_TIED = 1,
  // Exchanging the two raw operand values preserves results and effects with
  // all attributes unchanged. Receiving register constraints still apply.
  LOOM_LOW_CONSTRAINT_KIND_COMMUTABLE = 2,
  // Operand is destructively updated.
  LOOM_LOW_CONSTRAINT_KIND_DESTRUCTIVE = 3,
  // Result storage begins before the packet has consumed all untied inputs.
  LOOM_LOW_CONSTRAINT_KIND_EARLY_CLOBBER = 4,
  // Descriptor result may be rematerialized instead of spilled. An optional
  // packet operand names the producer edge included in its replay recipe.
  LOOM_LOW_CONSTRAINT_KIND_REMATERIALIZABLE = 5,
  // Descriptor may participate in algebraic folding.
  LOOM_LOW_CONSTRAINT_KIND_FOLDABLE = 6,
  // Two descriptor values select the same candidate ordinal from distinct
  // explicit physical-register classes.
  LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_ORDINAL = 7,
  // Two register values carry the same semantic value type. Their carrier
  // classes and storage remain independent.
  LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_VALUE_TYPE = 8,
  // Two register values use the same carrier class. Their tuple sizes,
  // semantic value types, and assigned storage remain independent.
  LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_CLASS = 9,
  // The result and input have matching types. Default authoring and lowering
  // reuse the input's storage, but explicitly independent results may use a
  // separate register. Physical aliasing is not required.
  LOOM_LOW_CONSTRAINT_KIND_PREFER_TIED = 10,
} loom_low_constraint_kind_t;

// Bitset of descriptor constraint flags.
typedef uint16_t loom_low_constraint_flags_t;

typedef enum loom_low_operand_form_match_kind_e {
  // Unknown or uninitialized operand-form predicate.
  LOOM_LOW_OPERAND_FORM_MATCH_UNKNOWN = 0,
  // Operand facts prove every scalar element/register unit equals match_i64.
  LOOM_LOW_OPERAND_FORM_MATCH_ALL_EQUAL_I64 = 1,
  // Operand facts prove every scalar element/register unit is the same exact
  // i64 value. The selected value is carried into the replacement form.
  LOOM_LOW_OPERAND_FORM_MATCH_ALL_EQUAL_EXACT_I64 = 2,
  // The source register class is accepted by the replacement operand whose
  // descriptor-local index is match_i64. Generated only when static operand
  // compatibility cannot prove the remap accepts every source class.
  LOOM_LOW_OPERAND_FORM_MATCH_ACCEPTED_REGISTER_CLASS = 3,
  // All units have the same exact i32 payload. Interpret its bits as signed
  // before checking the replacement immediate's range.
  LOOM_LOW_OPERAND_FORM_MATCH_ALL_EQUAL_EXACT_I32 = 4,
} loom_low_operand_form_match_kind_t;

typedef enum loom_low_operand_form_immediate_action_e {
  // Operand-form does not rewrite descriptor immediate attributes.
  LOOM_LOW_OPERAND_FORM_IMMEDIATE_NONE = 0,
  // Matched operand value becomes a replacement-only immediate field.
  LOOM_LOW_OPERAND_FORM_IMMEDIATE_SET_MATCHED_I64 = 1,
  // Matched operand value is added to a source/replacement immediate field.
  LOOM_LOW_OPERAND_FORM_IMMEDIATE_ADD_MATCHED_I64 = 2,
} loom_low_operand_form_immediate_action_t;

enum loom_low_latency_kind_e {
  // Unknown or uninitialized latency kind.
  LOOM_LOW_LATENCY_KIND_UNKNOWN = 0,
  // Latency is exact for this target model.
  LOOM_LOW_LATENCY_KIND_EXACT = 1,
  // Latency is calibrated but may vary by microarchitecture or operands.
  LOOM_LOW_LATENCY_KIND_ESTIMATE = 2,
  // Latency is intentionally variable or data dependent.
  LOOM_LOW_LATENCY_KIND_VARIABLE = 3,
};
typedef uint8_t loom_low_latency_kind_t;

enum loom_low_model_quality_e {
  // Unknown or uninitialized schedule model quality.
  LOOM_LOW_MODEL_QUALITY_UNKNOWN = 0,
  // Schedule model is exact enough to enforce.
  LOOM_LOW_MODEL_QUALITY_EXACT = 1,
  // Schedule model is calibrated from measurements.
  LOOM_LOW_MODEL_QUALITY_CALIBRATED = 2,
  // Schedule model is an estimate suitable for diagnostics and search.
  LOOM_LOW_MODEL_QUALITY_ESTIMATED = 3,
  // Schedule model is an explicit fallback.
  LOOM_LOW_MODEL_QUALITY_FALLBACK = 4,
};
typedef uint8_t loom_low_model_quality_t;

enum loom_low_issue_use_kind_e {
  // Resource capacity is consumed and accumulates with other required uses.
  LOOM_LOW_ISSUE_USE_KIND_REQUIRED = 0,
  // Resource capacity excludes required uses while overlapping reservations
  // share the same reserved capacity.
  LOOM_LOW_ISSUE_USE_KIND_RESERVED = 1,
};
typedef uint8_t loom_low_issue_use_kind_t;

// Bitset of schedule-class flags.
typedef uint16_t loom_low_schedule_class_flags_t;

// Schedule class may read memory.
#define LOOM_LOW_SCHEDULE_CLASS_FLAG_MAY_LOAD ((uint16_t)1u << 0)
// Schedule class may write memory.
#define LOOM_LOW_SCHEDULE_CLASS_FLAG_MAY_STORE ((uint16_t)1u << 1)
// Schedule class may call out of the current low region.
#define LOOM_LOW_SCHEDULE_CLASS_FLAG_MAY_CALL ((uint16_t)1u << 2)
// Schedule class changes control flow.
#define LOOM_LOW_SCHEDULE_CLASS_FLAG_CONTROL ((uint16_t)1u << 3)
// Generated proof that a nonempty class has at most one issue-use row per
// resource contention group at any relative cycle. A single class can use each
// row's demand directly; simultaneous classes still require collective
// admission.
#define LOOM_LOW_SCHEDULE_CLASS_FLAG_DISJOINT_ISSUE_USES ((uint16_t)1u << 4)

typedef enum loom_low_resource_kind_e {
  // Unknown or uninitialized resource kind.
  LOOM_LOW_RESOURCE_KIND_UNKNOWN = 0,
  // Scalar arithmetic or interpreter ALU resource.
  LOOM_LOW_RESOURCE_KIND_SCALAR_ALU = 1,
  // Vector arithmetic resource.
  LOOM_LOW_RESOURCE_KIND_VECTOR_ALU = 2,
  // Matrix or tensor-core-like resource.
  LOOM_LOW_RESOURCE_KIND_MATRIX = 3,
  // Load pipeline or address-generation resource.
  LOOM_LOW_RESOURCE_KIND_LOAD = 4,
  // Store pipeline or address-generation resource.
  LOOM_LOW_RESOURCE_KIND_STORE = 5,
  // Branch, call, or control resource.
  LOOM_LOW_RESOURCE_KIND_CONTROL = 6,
  // Address generation resource feeding load/store pipelines.
  LOOM_LOW_RESOURCE_KIND_ADDRESS = 7,
  // Target pipeline resource without a semantic instruction classification.
  LOOM_LOW_RESOURCE_KIND_PIPELINE = 8,
} loom_low_resource_kind_t;

// Bitset of resource flags.
typedef uint16_t loom_low_resource_flags_t;

// Instructions issuing on this resource advance a target vector-issue stream.
#define LOOM_LOW_RESOURCE_FLAG_VECTOR_ISSUE ((uint16_t)1u << 0)
// Instructions issuing on this resource establish matrix/vector coexecution
// operand-retention state.
#define LOOM_LOW_RESOURCE_FLAG_MATRIX_COEXECUTION_SOURCE ((uint16_t)1u << 1)

typedef enum loom_low_hazard_kind_e {
  // Unknown or uninitialized hazard kind.
  LOOM_LOW_HAZARD_KIND_UNKNOWN = 0,
  // Consumer must be at least a fixed distance after producer.
  LOOM_LOW_HAZARD_KIND_MIN_DISTANCE = 1,
  // Consumer requires a target counter wait.
  LOOM_LOW_HAZARD_KIND_WAIT_COUNTER = 2,
  // Producer/consumer can use a bypass path.
  LOOM_LOW_HAZARD_KIND_BYPASS = 3,
  // Producer/consumer can or must fuse.
  LOOM_LOW_HAZARD_KIND_FUSION = 4,
} loom_low_hazard_kind_t;

typedef enum loom_low_hazard_reference_kind_e {
  // Unknown or uninitialized hazard reference kind.
  LOOM_LOW_HAZARD_REFERENCE_KIND_UNKNOWN = 0,
  // Hazard reference id names a resource table row.
  LOOM_LOW_HAZARD_REFERENCE_KIND_RESOURCE = 1,
  // Hazard reference id names a target counter.
  LOOM_LOW_HAZARD_REFERENCE_KIND_COUNTER = 2,
  // Hazard reference id is target-owned and interpreted by an overlay.
  LOOM_LOW_HAZARD_REFERENCE_KIND_TARGET = 3,
} loom_low_hazard_reference_kind_t;

// Bitset of hazard flags.
typedef uint16_t loom_low_hazard_flags_t;

// Bitset of descriptor flags.
typedef uint16_t loom_low_descriptor_flags_t;

// Descriptor has target-visible side effects.
#define LOOM_LOW_DESCRIPTOR_FLAG_SIDE_EFFECTING ((uint16_t)1u << 0)
// Descriptor is a terminator for the containing low block.
#define LOOM_LOW_DESCRIPTOR_FLAG_TERMINATOR ((uint16_t)1u << 1)
// Descriptor may be safely removed when all results are dead.
#define LOOM_LOW_DESCRIPTOR_FLAG_DEAD_REMOVABLE ((uint16_t)1u << 2)
// Descriptor is a Loom pseudo packet that requires target lowering.
#define LOOM_LOW_DESCRIPTOR_FLAG_PSEUDO ((uint16_t)1u << 3)
// Descriptor fences source-order scheduling in addition to its barrier effect.
// Barrier effects alone order memory and protocol dependencies; this flag also
// prevents independent instructions from crossing the descriptor in source
// order.
#define LOOM_LOW_DESCRIPTOR_FLAG_BARRIER ((uint16_t)1u << 4)
// Descriptor has at least one result whose storage begins in the packet Pre
// phase before untied input reads end.
#define LOOM_LOW_DESCRIPTOR_FLAG_EARLY_CLOBBER ((uint16_t)1u << 5)
// Descriptor ends in a variadic packet operand row.
#define LOOM_LOW_DESCRIPTOR_FLAG_VARIADIC_OPERANDS ((uint16_t)1u << 6)
// Descriptor may encode one allocator-planned, bit-preserving register move.
#define LOOM_LOW_DESCRIPTOR_FLAG_ALLOCATION_MOVE ((uint16_t)1u << 7)
// Each execution produces a result with a distinct identity. Prevents CSE but
// permits dead-result elimination.
#define LOOM_LOW_DESCRIPTOR_FLAG_UNIQUE_IDENTITY ((uint16_t)1u << 8)
// Descriptor has enum immediates whose named input values require resolution.
#define LOOM_LOW_DESCRIPTOR_FLAG_ENUM_IMMEDIATES ((uint16_t)1u << 9)
// Total, effect-free execution for every bit pattern of the explicit inputs.
// No traps, memory accesses, architectural state writes, or collective lane
// behavior are permitted. Implicit execution-mask reads still constrain where
// this operation can move; this flag alone does not authorize state crossings.
#define LOOM_LOW_DESCRIPTOR_FLAG_SAFE_TO_SPECULATE ((uint16_t)1u << 10)
// The sole effect is deterministic replacement of one whole architectural
// state register from explicit SSA inputs and immediates. There are no implicit
// state reads, traps, memory or collective effects. An optional SSA result is
// the assigned state. Repeating an identical assignment without an intervening
// clobber is redundant; the first assignment remains an architectural effect.
#define LOOM_LOW_DESCRIPTOR_FLAG_STATE_ASSIGNMENT ((uint16_t)1u << 11)
// At least one input register alternative may read through result writes.
#define LOOM_LOW_DESCRIPTOR_FLAG_LATE_READ ((uint16_t)1u << 12)
// At least one result must occupy the same physical storage as an input.
#define LOOM_LOW_DESCRIPTOR_FLAG_TIED_RESULTS ((uint16_t)1u << 13)
// Every architectural state write is an implicit, whole-register,
// commutative, idempotent update coupled to live SSA results. Repeating an
// identical packet under the same implicit-state read epochs adds no state.
// The packet remains dead-removable when all SSA results are unused.
#define LOOM_LOW_DESCRIPTOR_FLAG_IDEMPOTENT_STATE_UPDATE ((uint16_t)1u << 14)
// At least one symbolic immediate references module-local read-only data.
#define LOOM_LOW_DESCRIPTOR_FLAG_READ_ONLY_DATA_IMMEDIATES ((uint16_t)1u << 15)

// Target-neutral semantic classes attached to generated low descriptors.
// Multiple classes may be present when a packet contributes to several
// aggregates, such as a buffer load also contributing global-memory work.
typedef uint32_t loom_low_instruction_class_flags_t;

// Descriptor is intentionally outside the classified instruction families.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_OTHER ((uint32_t)1u << 0)
// Descriptor contributes scalar ALU work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_SCALAR_ALU ((uint32_t)1u << 1)
// Descriptor contributes vector ALU work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_VECTOR_ALU ((uint32_t)1u << 2)
// Descriptor contributes matrix or tensor-core-like work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_MATRIX ((uint32_t)1u << 3)
// Descriptor contributes MFMA-family matrix work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_MFMA ((uint32_t)1u << 4)
// Descriptor contributes scaled MFMA-family matrix work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_SMFMAC ((uint32_t)1u << 5)
// Descriptor contributes WMMA-family matrix work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_WMMA ((uint32_t)1u << 6)
// Descriptor contributes scaled WMMA-family matrix work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_SWMMAC ((uint32_t)1u << 7)
// Descriptor contributes dot-product work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_DOT ((uint32_t)1u << 8)
// Descriptor contributes global-memory work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_GLOBAL_MEMORY ((uint32_t)1u << 9)
// Descriptor is a raw global-load-family memory instruction.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_GLOBAL_LOAD ((uint32_t)1u << 10)
// Descriptor is a raw global-store-family memory instruction.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_GLOBAL_STORE ((uint32_t)1u << 11)
// Descriptor is a resource-buffer-load-family memory instruction.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_BUFFER_LOAD ((uint32_t)1u << 12)
// Descriptor is a resource-buffer-store-family memory instruction.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_BUFFER_STORE ((uint32_t)1u << 13)
// Descriptor is a flat-memory-family instruction.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_FLAT_MEMORY ((uint32_t)1u << 14)
// Descriptor contributes local, shared, or workgroup-memory work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_LOCAL_MEMORY ((uint32_t)1u << 15)
// Descriptor contributes scalar-memory work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_SCALAR_MEMORY ((uint32_t)1u << 16)
// Descriptor contributes private or stack-memory work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_PRIVATE_MEMORY ((uint32_t)1u << 17)
// Descriptor contributes memory work without a more specific family.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_GENERIC_MEMORY ((uint32_t)1u << 18)
// Descriptor contributes atomic-memory work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_ATOMIC ((uint32_t)1u << 19)
// Descriptor contributes a branch, return, or call control transfer.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_BRANCH ((uint32_t)1u << 20)
// Descriptor participates in an execution barrier: a collective rendezvous
// (including separate arrival or wait packets) or command-stream execution
// ordering. Memory fences and compiler scheduling constraints alone do not
// establish this class.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_EXECUTION_BARRIER ((uint32_t)1u << 21)
// Descriptor contributes control-flow or other control work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_CONTROL ((uint32_t)1u << 22)
// Descriptor contributes numeric conversion work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_CONVERSION ((uint32_t)1u << 23)
// Descriptor contributes cache maintenance or prefetch work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_CACHE ((uint32_t)1u << 24)
// Descriptor contributes register-move or repair work.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_REGISTER_MOVE ((uint32_t)1u << 25)
// Descriptor moves device memory directly to workgroup memory through a DMA
// path that also advances a target vector issue stream.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_LDSDMA ((uint32_t)1u << 26)
// Descriptor transfers a register payload into part of a staging bank.
// Completing the transfer releases payload storage before the bank is full.
#define LOOM_LOW_INSTRUCTION_CLASS_FLAG_REGISTER_STAGE ((uint32_t)1u << 27)

typedef struct loom_low_reg_class_t {
  // String-pool reference for the stable register-class name, or
  // LOOM_STRING_REF_NONE for a storage slot absent from this view.
  // Absent slots have all other fields zero.
  loom_string_ref_t name_string_ref;
  // Target bank identifier used by allocators and pressure reporting.
  uint16_t target_bank_id;
  // Register-class behavioral flags.
  loom_low_reg_class_flags_t flags;
  // Number of bits in one allocation unit.
  uint16_t alloc_unit_bits;
  // Allocatable units in this class, or zero when virtual/unbounded.
  uint16_t allocatable_count;
  // Storage-kind metadata selected by EXPLICIT_PHYSICAL_REGISTERS.
  union {
    // Linear-storage metadata.
    struct {
      // First non-allocatable physical location available only to ABI-fixed
      // values.
      uint16_t fixed_location_base;
      // Number of contiguous ABI-fixed physical locations at
      // |fixed_location_base|, or zero when none exist.
      uint16_t fixed_location_count;
    } fixed_locations;
    // Explicit-register metadata.
    struct {
      // Dense one-based identity shared by classes with an identical physical
      // allocation domain, or zero when class-local.
      uint16_t pressure_set_id;
      // Number of atomic storage units occupied by every candidate.
      uint16_t atomic_unit_count;
    } explicit_registers;
  } storage;
  // First descriptor-set physical-register candidate ID. Explicit physical
  // classes use |allocatable_count| rows beginning here; linear classes leave
  // this zero.
  uint32_t physical_register_candidate_start;
  // Direct physical-register ID to semantic candidate-ordinal lookup. Linear
  // classes have an empty range; holes in explicit classes contain UINT16_MAX.
  struct {
    // First row in the descriptor set's packed reverse candidate table.
    uint32_t ordinal_start;
    // Physical-register ID represented by the first row.
    uint16_t register_base;
    // Number of physical-register IDs covered by this range.
    uint16_t register_count;
  } candidate_lookup;
  // Dense one-based alias-set identifier shared by overlapping register
  // classes in a linear storage namespace, or zero when disjoint.
  uint16_t alias_set_id;
  // Memory bits occupied by each spilled allocation unit. This may exceed
  // |alloc_unit_bits| when native transfers widen a register's payload.
  uint16_t spill_unit_bits;
  // Bits defined by ordinary full-register writes for one allocation unit.
  loom_low_register_part_mask_t full_register_part_mask;
  // Storage space used when values from this class are spilled.
  uint8_t spill_slot_space;
  // Log2 minimum slot alignment in the low nibble and maximum natural tuple
  // alignment in the high nibble. Both describe byte alignment. Tuple slots
  // align for up to four units, clamped to these target-owned limits.
  uint8_t spill_alignment_log2;
  // COMPOSED_EXCHANGE: singleton physical class whose state the target may
  // overwrite when dead, or LOOM_LOW_REG_CLASS_NONE.
  uint16_t exchange_condition_class;
} loom_low_reg_class_t;

static_assert(sizeof(loom_low_reg_class_t) == 40,
              "register classes must remain compact table rows");

// Returns the shared pressure-domain identity, or zero when class-local.
// Linear aliases reuse their existing identity; explicit-register classes use
// the generated identity for their complete physical allocation domain.
static inline uint16_t loom_low_reg_class_pressure_set_id(
    const loom_low_reg_class_t* reg_class) {
  if (reg_class->alias_set_id != 0) {
    return reg_class->alias_set_id;
  }
  return iree_all_bits_set(reg_class->flags,
                           LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS)
             ? reg_class->storage.explicit_registers.pressure_set_id
             : 0;
}

// Returns the class's required base alignment in register units. Individual
// instruction operands may impose stronger constraints through their register
// alternatives. A tuple's width alone does not impose hardware alignment.
static inline uint32_t loom_low_reg_class_unit_alignment(
    const loom_low_reg_class_t* reg_class, uint32_t unit_count) {
  return unit_count > 1 &&
                 iree_any_bit_set(reg_class->flags,
                                  LOOM_LOW_REG_CLASS_FLAG_EVEN_ALIGNED_TUPLES)
             ? 2u
             : 1u;
}

// Returns the preferred packing alignment, not an allocation legality rule.
// Power-of-two spans prefer packet-width alignment; other spans use the class
// requirement. Concrete operand requirements remain authoritative.
static inline uint32_t loom_low_reg_class_preferred_unit_alignment(
    const loom_low_reg_class_t* reg_class, uint32_t unit_count) {
  if (unit_count <= 1) {
    return 1u;
  }
  if ((unit_count & (unit_count - 1u)) == 0) {
    return unit_count;
  }
  return loom_low_reg_class_unit_alignment(reg_class, unit_count);
}

// One named physical register and the atomic storage units it occupies.
// Physical-register IDs are dense descriptor-set-local row ordinals.
typedef struct loom_low_physical_register_t {
  // String-pool reference for the stable physical-register name.
  loom_string_ref_t name_string_ref;
  // First row in the descriptor set's packed atomic-unit table.
  uint32_t atomic_unit_start;
  // Number of sorted unique atomic storage units occupied by this register.
  uint16_t atomic_unit_count;
  // Reserved for future physical-register flags.
  uint16_t reserved;
  // Direct register-class lookup into the packed physical view ordinal table.
  struct {
    // First row in the descriptor set's packed view ordinal table.
    uint32_t ordinal_start;
    // Register-class ID represented by the first row.
    uint16_t class_base;
    // Number of register-class IDs in the interval, including absent views.
    uint16_t class_count;
  } view_lookup;
} loom_low_physical_register_t;

// Ordered decomposition of an aggregate physical register into logical units
// of one explicit physical register class.
typedef struct loom_low_physical_register_view_t {
  // Aggregate physical-register row represented by this view.
  uint16_t physical_register_id;
  // Explicit physical register class of each logical unit.
  uint16_t reg_class_id;
  // First row in the packed unit candidate-ordinal table.
  uint32_t unit_candidate_ordinal_start;
  // Number of ordered logical units in the aggregate register.
  uint16_t unit_count;
  // Lowest unit rank in the class's aggregate-preserving allocation order.
  // This orders placement preferences, not operand encodings or budgets.
  uint16_t packing_rank;
} loom_low_physical_register_view_t;

enum loom_low_register_packing_resource_flag_bits_e {
  // Every member class is unspillable, so immediate capacity growth cannot
  // be repaired by spilling another member of the shared resource.
  LOOM_LOW_REGISTER_PACKING_RESOURCE_FLAG_UNSPILLABLE = 1u << 0,
  // A member consumes indivisible groups of multiple register units. Its
  // completion can require group placement beyond aggregate live-unit count.
  LOOM_LOW_REGISTER_PACKING_RESOURCE_FLAG_HAS_AGGREGATE_MEMBER = 1u << 1,
};
typedef uint32_t loom_low_register_packing_resource_flags_t;

// One instantaneous shared physical-capacity constraint over register classes.
// Scheduling scores this independently of whole-function residency high-water
// resources so capacity returns as soon as live values die.
typedef struct loom_low_register_packing_resource_t {
  // String-pool reference for the stable resource name.
  loom_string_ref_t name_string_ref;
  // Maximum simultaneously occupied resource units.
  uint32_t capacity;
  // Immutable member properties derived during descriptor generation.
  loom_low_register_packing_resource_flags_t flags;
  // First row in the descriptor set's packed member table.
  uint16_t member_start;
  // Number of register-class contribution rows.
  uint16_t member_count;
  // Member-table row whose candidate domain spans the complete capacity.
  uint16_t capacity_member_index;
} loom_low_register_packing_resource_t;

// One register-class contribution to a shared packing resource.
typedef struct loom_low_register_packing_resource_member_t {
  // Descriptor-set register class contributing pressure.
  uint16_t reg_class_id;
  // Live register units rounded up into one contribution group.
  uint16_t register_unit_count;
  // Packing-resource units consumed by one contribution group.
  uint16_t resource_unit_count;
} loom_low_register_packing_resource_member_t;

// Returns the first ABI-fixed location, or zero for explicit storage.
static inline uint16_t loom_low_reg_class_fixed_location_base(
    const loom_low_reg_class_t* reg_class) {
  return iree_any_bit_set(reg_class->flags,
                          LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS)
             ? 0
             : reg_class->storage.fixed_locations.fixed_location_base;
}

// Returns the ABI-fixed location count, or zero for explicit storage.
static inline uint16_t loom_low_reg_class_fixed_location_count(
    const loom_low_reg_class_t* reg_class) {
  return iree_any_bit_set(reg_class->flags,
                          LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS)
             ? 0
             : reg_class->storage.fixed_locations.fixed_location_count;
}

// Returns true when the non-empty physical range is wholly contained in the
// register class's non-allocatable ABI-fixed location window.
static inline bool loom_low_reg_class_fixed_location_range_contains(
    const loom_low_reg_class_t* reg_class, uint32_t location_base,
    uint32_t location_count) {
  const uint16_t fixed_location_base =
      loom_low_reg_class_fixed_location_base(reg_class);
  const uint16_t fixed_location_count =
      loom_low_reg_class_fixed_location_count(reg_class);
  const uint64_t fixed_location_end =
      (uint64_t)fixed_location_base + fixed_location_count;
  const uint64_t location_end = (uint64_t)location_base + location_count;
  return location_count != 0 && fixed_location_count != 0 &&
         location_base >= fixed_location_base &&
         location_end <= fixed_location_end;
}

typedef struct loom_low_register_part_t {
  // String-pool reference for the stable register-part name.
  loom_string_ref_t name_string_ref;
  // Register-class table identifier this part belongs to.
  uint16_t reg_class_id;
  // Reserved for future register-part flags.
  uint16_t reserved;
  // Bits read or written by this part within one allocation unit.
  loom_low_register_part_mask_t mask;
} loom_low_register_part_t;

typedef struct loom_low_reg_class_alt_t {
  // Register-class table identifier, or LOOM_LOW_REG_CLASS_NONE for literals.
  uint16_t reg_class_id;
  // Register part accessed when this alternative is selected, or NONE for the
  // full register.
  uint16_t register_part_id;
  // Alternative flags such as preferred, immediate, or physical-only.
  loom_low_reg_class_alt_flags_t flags;
  // Log2 of this operand's required base alignment in allocation units. Zero
  // permits any base. Literals and explicit physical-register IDs use zero;
  // explicit classes express legality through their declared register views.
  uint8_t unit_alignment_log2;
  // Selected subgroup width requiring late reads, or zero for every mode.
  // Only meaningful with LATE_READ; ordinary alternatives store zero.
  uint16_t late_read_subgroup_size;
} loom_low_reg_class_alt_t;

static_assert(sizeof(loom_low_reg_class_alt_t) == 8,
              "low register-class alternative rows must remain compact");

typedef struct loom_low_operand_t {
  // String-pool reference for the descriptor field name.
  loom_string_ref_t field_name_string_ref;
  // Target-owned encoding field identifier, or zero when this operand does not
  // directly populate a binary encoding field.
  uint16_t encoding_field_id;
  // Result or packet operand index supplying this value, or LOOM_LOW_ID_NONE
  // for target-owned implicit state.
  uint16_t source_value_index;
  // Semantic role this operand row plays.
  loom_low_operand_role_t role;
  // Canonical source binding for dynamic contract adapters.
  loom_low_operand_source_binding_t source_binding;
  // Target-owned physical-register adapter identifier, or zero when native
  // encoding uses the physical register's direct hardware encoding.
  uint16_t encoding_adapter_id;
  // Operand flags used by verifier, allocator, and emitter.
  loom_low_operand_flags_t flags;
  // First register-class alternative row for this operand.
  uint16_t reg_class_alt_start;
  // Number of register-class alternatives accepted by this operand.
  uint16_t reg_class_alt_count;
  // Number of allocation units consumed or produced.
  uint16_t unit_count;
  // Operand register-address mapping.
  loom_low_operand_address_map_kind_t address_map_kind;
  // Directly addressable low units for bounded address maps, or zero when the
  // map directly addresses the selected register class.
  uint16_t addressable_unit_count;
  // Target-owned state slot controlling the encoded address window. For a
  // target-state map it selects the assigned window; for a low-subset map it
  // requires the low window. Zero means the operand does not participate in
  // target address state.
  uint16_t address_state_slot;
  // Target-owned data-format identifier.
  uint16_t data_format_id;
  // Scheduling stage where the operand is read.
  uint16_t read_stage;
  // Scheduling stage where the operand result becomes ready.
  uint16_t ready_stage;
  // Target timing event observed when this operand is read, or NONE.
  uint16_t read_event_id;
  // Target timing event observed when this operand is written, or NONE.
  uint16_t write_event_id;
  // One-based packet operand whose producer joins this result's
  // rematerialization recipe, or zero when replay begins at this packet.
  uint16_t rematerialization_source_operand_plus_one;
} loom_low_operand_t;

static_assert(sizeof(loom_low_operand_t) == 40,
              "low descriptor operand rows must remain compact");
static_assert(offsetof(loom_low_operand_t, source_value_index) == 6,
              "source value index must occupy the existing layout padding");
static_assert(offsetof(loom_low_operand_t, role) == 8,
              "operand role must not move following descriptor fields");
static_assert(offsetof(loom_low_operand_t, source_binding) == 9,
              "source binding must occupy operand role padding");
static_assert(offsetof(loom_low_operand_t, flags) == 12,
              "source binding must not move operand flags");
static_assert(
    offsetof(loom_low_operand_t, rematerialization_source_operand_plus_one) ==
        38,
    "rematerialization source must occupy the operand row tail padding");

// Interpretation and encoding of one declared immediate. Table order follows
// the descriptor declaration; canonical packet dictionaries follow field name
// order. Generated field accessors bind the two through immediate_fields.h.
typedef struct loom_low_immediate_t {
  // String-pool reference for the immediate field name.
  loom_string_ref_t field_name_string_ref;
  // First encoding-slice row used to derive binary fields from this immediate.
  uint32_t encoding_slice_start;
  // Target-owned encoding field identifier, or zero when this immediate does
  // not directly populate a binary encoding field.
  uint16_t encoding_field_id;
  // Number of encoding-slice rows for this immediate.
  uint16_t encoding_slice_count;
  // Immediate interpretation used by verifier and emitter. Enum immediates
  // carry semantic i64 values in verified IR; construction resolves names.
  loom_low_immediate_kind_t kind;
  // Immediate flags such as symbolic or relative.
  loom_low_immediate_flags_t flags;
  // Encoded immediate width in bits.
  uint16_t bit_width;
  // One plus the physical bit offset when this immediate owns an encoding
  // subfield; zero when it owns the entire encoding field.
  uint8_t encoding_subfield_offset;
  // Positive semantic value granularity. Numeric values must be multiples of
  // this step in addition to satisfying their kind-specific range.
  uint64_t value_step;
  // Enum-domain table identifier for ENUM immediates.
  uint16_t enum_domain_id;
  // Reserved for generator-owned immediate encoding variants.
  uint16_t encoding_id;
  // One bit at this field's position in canonical dictionary key order.
  // Generated descriptors have at most 32 immediates. A schedule's presence
  // mask maps this identity to a sparse dictionary position without names.
  uint32_t attribute_mask;
  // Inclusive signed minimum when kind is signed.
  int64_t signed_min;
  // Inclusive unsigned maximum when kind is unsigned or ordinal.
  uint64_t unsigned_max;
  // Value used when a packet omits this immediate attribute.
  int64_t default_value;
} loom_low_immediate_t;

static_assert(sizeof(loom_low_immediate_t) <= 64,
              "immediate rows must fit within one cache line");

typedef struct loom_low_immediate_encoding_slice_t {
  // Target-owned encoding field populated by this slice.
  uint16_t encoding_field_id;
  // Bit offset in the logical immediate value.
  uint8_t source_bit_offset;
  // Number of bits copied from the logical immediate value.
  uint8_t bit_count;
} loom_low_immediate_encoding_slice_t;

typedef struct loom_low_encoding_field_value_t {
  // Target-owned encoding field identifier.
  uint16_t encoding_field_id;
  // Reserved for future target-owned field flags.
  uint16_t reserved;
  // Constant value assigned to the encoding field for this descriptor.
  uint64_t value;
} loom_low_encoding_field_value_t;

typedef struct loom_low_enum_domain_t {
  // String-pool reference for the stable enum-domain name.
  loom_string_ref_t name_string_ref;
  // First enum-value row for this domain.
  uint32_t value_start;
  // Number of enum-value rows for this domain.
  uint16_t value_count;
  // Reserved for future enum-domain flags.
  uint16_t reserved;
} loom_low_enum_domain_t;

typedef struct loom_low_enum_value_t {
  // String-pool reference for the stable enum token.
  loom_string_ref_t token_string_ref;
  // Numeric value encoded for this token.
  int64_t value;
} loom_low_enum_value_t;

typedef struct loom_low_effect_t {
  // Effect kind used by dependency and legality construction.
  loom_low_effect_kind_t kind;
  // Memory space touched, or NONE for an attachment-free external resource.
  loom_low_memory_space_t memory_space;
  // Target-owned scope identifier for ordering and visibility.
  uint16_t scope_id;
  // Effect flags used by scheduling and verification.
  loom_low_effect_flags_t flags;
  // Target counter identifier for counter effects, or a target-owned
  // completion-counter override for memory effects.
  uint16_t counter_id;
  // Access width in bits, or zero when not width-specific.
  uint16_t width_bits;
  // Event published when this effect orders a later consumer, or NONE.
  uint16_t producer_event_id;
  // Event consumed when this effect follows an earlier producer, or NONE.
  uint16_t consumer_event_id;
} loom_low_effect_t;

// Returns true when |effect| describes a read or write with a memory-space
// attachment. Attachment-free reads and writes describe external resources.
static inline bool loom_low_effect_is_memory_access(
    const loom_low_effect_t* effect) {
  return effect->memory_space != LOOM_LOW_MEMORY_SPACE_NONE &&
         (effect->kind == LOOM_LOW_EFFECT_KIND_READ ||
          effect->kind == LOOM_LOW_EFFECT_KIND_WRITE);
}

// Summary of descriptor memory effect widths.
typedef struct loom_low_descriptor_memory_effect_summary_t {
  // Byte width of memory-attached read effects with byte-aligned known widths.
  uint32_t read_byte_count;
  // Byte width of memory-attached write effects with byte-aligned known widths.
  uint32_t write_byte_count;
  // Number of memory-attached read effects without known byte-aligned widths.
  uint16_t read_unknown_width_count;
  // Number of memory-attached write effects without known byte-aligned widths.
  uint16_t write_unknown_width_count;
} loom_low_descriptor_memory_effect_summary_t;

typedef struct loom_low_descriptor_storage_lease_t {
  // Target-visible lease kind.
  loom_low_storage_lease_kind_t kind;
  // Scheduled-node attachment kind.
  loom_low_storage_lease_attachment_t attachment;
  // Packet operand or result index within the scheduled node.
  uint16_t attachment_index;
  // First allocation unit leased within the attached value.
  uint32_t unit_offset;
  // Number of allocation units leased.
  uint32_t unit_count;
  // Target progress model used to release the lease.
  loom_low_storage_lease_release_scope_t release_scope;
  // Target-owned release class identifier.
  uint16_t release_class_id;
  // String-pool reference for the stable release-class name.
  loom_string_ref_t release_class_name_string_ref;
  // Target-owned residual action identifier used when allocation requests a
  // release.
  uint16_t release_action_id;
  // String-pool reference for the stable residual action name.
  loom_string_ref_t release_action_name_string_ref;
  // Target-owned hazard reason identifier used for release diagnostics.
  uint16_t release_reason_id;
  // String-pool reference for the stable release reason name.
  loom_string_ref_t release_reason_name_string_ref;
  // Lease flags.
  loom_low_storage_lease_flags_t flags;
} loom_low_descriptor_storage_lease_t;

typedef struct loom_low_constraint_t {
  // Constraint kind used by verification and allocation.
  loom_low_constraint_kind_t kind;
  // First descriptor operand index participating in the constraint.
  uint16_t lhs_operand_index;
  // Second descriptor operand index, or LOOM_LOW_ID_NONE when unary.
  uint16_t rhs_operand_index;
  // Constraint flags for target-owned refinements.
  loom_low_constraint_flags_t flags;
} loom_low_constraint_t;

typedef struct loom_low_issue_use_t {
  // Resource identifier consumed by this issue-use row.
  uint16_t resource_id;
  // Number of cycles the resource is occupied.
  uint16_t cycles;
  // Number of resource units consumed per cycle.
  uint16_t units;
  // Pipeline stage associated with this use.
  uint16_t stage;
  // Capacity-composition rule for this resource use.
  loom_low_issue_use_kind_t kind;
} loom_low_issue_use_t;

typedef struct loom_low_pressure_delta_t {
  // Register class whose pressure changes.
  uint16_t reg_class_id;
  // Signed pressure delta in allocation units.
  int16_t delta;
} loom_low_pressure_delta_t;

typedef struct loom_low_resource_t {
  // String-pool reference for the stable resource name.
  loom_string_ref_t name_string_ref;
  // Number of resource units available per cycle.
  uint16_t capacity_per_cycle;
  // Resource flags for target-owned refinements.
  loom_low_resource_flags_t flags;
  // Abstract resource kind used by generic diagnostics.
  loom_low_resource_kind_t kind;
  // Contention group identifier for related resources.
  uint16_t contention_group_id;
  // Generated occupancy-ring layout. Resources in the same contention group
  // share a ring; its power-of-two length covers retained issue history plus
  // every referenced stage and duration. Unused resources consume no slots.
  struct {
    // First occupancy slot in the descriptor set's calendar storage.
    uint32_t slot_start;
    // Ring length minus one, used to index absolute issue cycles.
    uint32_t slot_mask;
    // Required stage-zero units common to every schedule class, including
    // uses of aliases in this contention group. Zero means no common demand.
    uint16_t minimum_issue_units;
    // Dense capacity owner for this resource and all its contention aliases.
    uint16_t group_ordinal;
  } calendar;
} loom_low_resource_t;

// Named target event used as an endpoint in dependency timing rules.
typedef struct loom_low_timing_event_t {
  // String-pool reference for the stable timing-event name.
  loom_string_ref_t name_string_ref;
  // First outgoing row in the complete event-separation table, or zero when
  // this event has no outgoing rules.
  uint32_t separation_start;
  // Number of contiguous outgoing rows, including zero and negative rules.
  uint16_t separation_count;
  // Reserved; must be zero.
  uint16_t reserved;
  // Largest positive outgoing separation, or zero when none require a delay.
  uint32_t maximum_issue_separation_cycles;
} loom_low_timing_event_t;

// Signed minimum separation between two target timing events. The producer is
// the event whose [separation_start, separation_count) range contains the row.
typedef struct loom_low_event_separation_t {
  // Minimum consumer issue cycle relative to producer issue.
  int32_t minimum_issue_separation_cycles;
  // Consumer timing-event identifier.
  uint16_t consumer_event_id;
  // Quality of this event-pair timing fact.
  loom_low_model_quality_t model_quality;
  // Reserved; must be zero.
  uint8_t reserved;
} loom_low_event_separation_t;

static_assert(sizeof(loom_low_event_separation_t) == 8,
              "timing-event separation rows must remain compact");

typedef struct loom_low_hazard_t {
  // Hazard kind used by schedule policy and verification.
  loom_low_hazard_kind_t kind;
  // Interpretation of reference_id.
  loom_low_hazard_reference_kind_t reference_kind;
  // Resource, counter, or target-owned hazard identifier.
  uint16_t reference_id;
  // Producer pipeline stage participating in the hazard.
  uint16_t producer_stage;
  // Consumer pipeline stage participating in the hazard.
  uint16_t consumer_stage;
  // Required producer/consumer distance for minimum-distance hazards, or the
  // candidate issue cost of resolving a wait-counter hazard.
  uint16_t distance;
  // Hazard flags for target-owned refinements.
  loom_low_hazard_flags_t flags;
} loom_low_hazard_t;

typedef struct loom_low_schedule_class_t {
  // Latency in cycles when latency_kind is exact or estimated.
  uint16_t latency_cycles;
  // Scheduler dependency distance in cycles, or zero to use latency_cycles.
  // This permits target models to keep hardware dependency latency separate
  // from a conservative readiness distance used only for instruction order.
  uint16_t schedule_distance_cycles;
  // Default signed issue separation for dependencies without an event-pair
  // timing rule. This is independent of result latency.
  int32_t minimum_issue_separation_cycles;
  // Schedule-class behavior and generated resource-use proofs.
  loom_low_schedule_class_flags_t flags;
  // Additive resource demand per instruction, rounded up to whole cycles.
  // Required unit-cycles sum across contention-group aliases; the maximum
  // demand/capacity ratio across independent resources supplies the bound.
  // Reservations can overlap across instructions and are not additive demand.
  // Stage placement, dependency latency, and hazards are excluded.
  uint16_t minimum_issue_cycles;
  // First issue-use row for this schedule class.
  uint16_t issue_use_start;
  // First hazard row for this schedule class.
  uint16_t hazard_start;
  // First pressure-delta row for this schedule class.
  uint16_t pressure_delta_start;
  // Latency interpretation for scheduling and diagnostics.
  loom_low_latency_kind_t latency_kind;
  // Quality of the schedule model data.
  loom_low_model_quality_t model_quality;
  // Number of issue-use rows for this schedule class.
  uint8_t issue_use_count;
  // Number of hazard rows for this schedule class.
  uint8_t hazard_count;
  // Number of pressure-delta rows for this schedule class.
  uint8_t pressure_delta_count;
} loom_low_schedule_class_t;

static_assert(sizeof(loom_low_schedule_class_t) == 24,
              "schedule classes must remain compact table rows");

// Returns the scheduler dependency distance for |schedule_class|.
// A zero override preserves the historical latency_cycles behavior.
static inline uint16_t loom_low_schedule_class_schedule_distance_cycles(
    const loom_low_schedule_class_t* schedule_class) {
  if (schedule_class == NULL) {
    return 0;
  }
  return schedule_class->schedule_distance_cycles != 0
             ? schedule_class->schedule_distance_cycles
             : schedule_class->latency_cycles;
}

enum loom_low_descriptor_op_kind_e {
  // Descriptor packets use the general low.op representation.
  LOOM_LOW_DESCRIPTOR_OP_KIND_OP = 0,
  // Descriptor packets use the operandless, single-result low.const form.
  LOOM_LOW_DESCRIPTOR_OP_KIND_CONST = 1,
  // Descriptor packets use low.op.cond_br with two semantic CFG successors.
  LOOM_LOW_DESCRIPTOR_OP_KIND_COND_BR = 2,
};
typedef uint8_t loom_low_descriptor_op_kind_t;

// Canonical spelling metadata shared by descriptors with the same authored
// identity. Durable stable IDs remain ordinal-indexed companion data so the
// hot structural row does not pay another catalog indirection.
typedef struct loom_low_descriptor_identity_t {
  // String-pool reference for the stable descriptor key.
  loom_string_ref_t key_string_ref;
  // String-pool reference for the primary semantic tag.
  loom_string_ref_t semantic_tag_string_ref;
} loom_low_descriptor_identity_t;

static_assert(sizeof(loom_low_descriptor_identity_t) == 8,
              "descriptor identities must remain compact table rows");

typedef struct loom_low_descriptor_t {
  // String-pool reference for the target mnemonic or packet name.
  loom_string_ref_t mnemonic_string_ref;
  // Index into the descriptor set's shared identity catalog.
  uint16_t identity_ordinal;
  // First index in the set's operand_indices for this descriptor.
  uint16_t operand_start;
  // Total number of operand/result rows for this descriptor.
  uint8_t operand_count;
  // Number of leading operand rows that define results.
  uint8_t result_count;
  // Target-owned encoding identifier.
  uint16_t encoding_id;
  // Index into the set's shared descriptor_layouts table.
  uint16_t layout_index;
  // Descriptor flags used by verifier, scheduler, and optimizer.
  loom_low_descriptor_flags_t flags;
} loom_low_descriptor_t;

static_assert(sizeof(loom_low_descriptor_t) == 16,
              "loom_low_descriptor_t must be 16 bytes");

// Bitset of generated descriptor-layout properties.
typedef uint8_t loom_low_descriptor_layout_flags_t;

// At least one operand has architectural state relevant to value reuse.
// Schedule-only state, discarded writes, and reads explicit in SSA are
// excluded.
#define LOOM_LOW_DESCRIPTOR_LAYOUT_FLAG_VALUE_STATE ((uint8_t)1u << 0)

// The selected descriptor view includes equivalent issue forms for this row.
#define LOOM_LOW_DESCRIPTOR_LAYOUT_FLAG_SCHEDULE_ALTERNATIVES ((uint8_t)1u << 1)

// A pure, unary reinterpretation whose Low operand and result types fully
// identify both views. Two such conversions back to the original type cancel.
#define LOOM_LOW_DESCRIPTOR_LAYOUT_FLAG_TYPED_BITCAST ((uint8_t)1u << 2)

// Immutable structural spans shared by instruction identities and target views.
// Operand binding and encoding-ID queries stay in the descriptor row;
// consumers of these spans use the descriptor's layout_index. Stable IDs use
// the ordinal-indexed companion array, while key and semantic-tag queries use
// the shared identity catalog. Empty spans have start zero so unused offsets
// do not distinguish otherwise identical layouts.
typedef struct loom_low_descriptor_layout_t {
  // First feature-mask word required by this descriptor.
  uint16_t feature_mask_word_start;
  // First target-owned fixed encoding field value for this descriptor.
  uint16_t encoding_field_value_start;
  // First immediate row for this descriptor.
  uint16_t immediate_start;
  // First effect row for this descriptor.
  uint16_t effect_start;
  // First constraint row for this descriptor.
  uint16_t constraint_start;
  // First storage-lease row for this descriptor.
  uint16_t storage_lease_start;
  // First operand-form row for descriptor-family packet selection.
  uint16_t operand_form_start;
  // Target-owned encoding format identifier. Zero means no target-specific
  // format selector is required by generic descriptor consumers.
  uint16_t encoding_format_id;
  // Number of feature-mask words required by this descriptor.
  uint8_t feature_mask_word_count;
  // Number of target-owned fixed encoding field values for this descriptor.
  uint8_t encoding_field_value_count;
  // Number of immediate rows for this descriptor.
  uint8_t immediate_count;
  // Number of effect rows for this descriptor.
  uint8_t effect_count;
  // Number of constraint rows for this descriptor.
  uint8_t constraint_count;
  // Number of storage-lease rows for this descriptor.
  uint8_t storage_lease_count;
  // Number of operand-form rows for this descriptor.
  uint8_t operand_form_count;
  // Minimum packet operand count. Fixed descriptors accept exactly this count;
  // variadic descriptors accept this count or greater.
  uint8_t minimum_packet_operand_count;
  // Canonical low IR operation used to represent this descriptor packet.
  loom_low_descriptor_op_kind_t op_kind;
  // Generated summary properties of the descriptor's operand/effect layout.
  loom_low_descriptor_layout_flags_t flags;
} loom_low_descriptor_layout_t;

static_assert(sizeof(loom_low_descriptor_layout_t) == 26,
              "loom_low_descriptor_layout_t must be 26 bytes");

// Descriptor facts owned by one descriptor-set view. Rows correspond exactly
// to the structural rows in loom_low_descriptor_set_t::descriptors. Keeping
// these facts separate lets target variants share structural descriptor tables
// while retaining their own scheduling and assembly contracts.
typedef struct loom_low_descriptor_view_t {
  // Generated target-neutral semantic instruction classes.
  loom_low_instruction_class_flags_t instruction_class_flags;
  // Family-canonical schedule-class ID. The selected descriptor set resolves
  // its physical row.
  uint16_t schedule_class_id;
  // Unique canonical asm form ordinal for descriptor-driven text emission, or
  // LOOM_LOW_ASM_FORM_ORDINAL_NONE when no unambiguous form exists.
  uint16_t canonical_asm_form_ordinal;
} loom_low_descriptor_view_t;

static_assert(sizeof(loom_low_descriptor_view_t) == 8,
              "loom_low_descriptor_view_t must be 8 bytes");

typedef struct loom_low_operand_form_match_t {
  // Descriptor-local operand index whose value or register class selects this
  // form.
  uint16_t source_operand_index;
  // Packet operand position corresponding to source_operand_index.
  uint16_t source_packet_operand_index;
  // Predicate kind used to test the source operand facts or register class.
  loom_low_operand_form_match_kind_t match_kind;
  // Exact value for ALL_EQUAL_I64, or replacement descriptor-local operand
  // index for ACCEPTED_REGISTER_CLASS. Unused by the exact payload matches.
  int64_t match_i64;
} loom_low_operand_form_match_t;

typedef struct loom_low_operand_form_t {
  // Descriptor ordinal selected when every source operand predicate matches.
  uint32_t replacement_descriptor_ordinal;
  // First source packet-operand index used by the replacement descriptor.
  uint32_t operand_map_start;
  // First predicate row in operand_form_matches.
  uint32_t match_start;
  // Descriptor-local source immediate field read by immediate_action, or
  // LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE when unused.
  uint16_t source_immediate_index;
  // Descriptor-local replacement immediate populated from the matched operand,
  // or LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE when immediate_action is NONE.
  uint16_t replacement_immediate_index;
  // Form-local predicate index whose matched value feeds immediate_action, or
  // LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE when immediate_action is NONE.
  uint16_t immediate_match_index;
  // Number of packet operand positions in operand_form_operand_indices.
  uint16_t operand_map_count;
  // How matched operand facts update replacement descriptor immediates.
  loom_low_operand_form_immediate_action_t immediate_action;
  // Number of predicate rows in operand_form_matches.
  uint16_t match_count;
} loom_low_operand_form_t;

// Encoding-equivalent physical form available to the target scheduler. Rows
// are grouped by source descriptor ordinal and retain authored priority order.
typedef struct loom_low_schedule_alternative_t {
  // Semantic descriptor selected during source-to-Low lowering.
  uint32_t source_descriptor_ordinal;
  // Encoding-equivalent descriptor the scheduler may select instead.
  uint32_t alternative_descriptor_ordinal;
} loom_low_schedule_alternative_t;

static_assert(sizeof(loom_low_schedule_alternative_t) == 8,
              "loom_low_schedule_alternative_t must be 8 bytes");

typedef struct loom_low_asm_immediate_t {
  // Descriptor-local immediate index printed or parsed by this asm field.
  uint16_t immediate_index;
  // Optional string-pool reference for a named immediate spelling.
  loom_string_ref_t name_string_ref;
} loom_low_asm_immediate_t;

typedef enum loom_low_native_asm_value_kind_e {
  // Unknown or uninitialized native assembly value kind.
  LOOM_LOW_NATIVE_ASM_VALUE_KIND_UNKNOWN = 0,
  // Literal native assembly token.
  LOOM_LOW_NATIVE_ASM_VALUE_KIND_LITERAL = 1,
  // Descriptor-local result operand.
  LOOM_LOW_NATIVE_ASM_VALUE_KIND_RESULT = 2,
  // Descriptor-local packet operand.
  LOOM_LOW_NATIVE_ASM_VALUE_KIND_OPERAND = 3,
  // Descriptor-local immediate printed as signed decimal.
  LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_I64 = 4,
  // Descriptor-local immediate printed as zero-padded unsigned hex.
  LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_UNSIGNED_HEX = 5,
  // Descriptor-local immediate printed by a target-owned native format.
  LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_TARGET_FORMAT = 6,
  // Descriptor operand printed with its target register-part spelling.
  LOOM_LOW_NATIVE_ASM_VALUE_KIND_REGISTER_PART = 7,
  // Fixed native assembly modifier separated by whitespace.
  LOOM_LOW_NATIVE_ASM_VALUE_KIND_MODIFIER_LITERAL = 8,
  // Descriptor-local packet operand printed with a unary minus prefix.
  LOOM_LOW_NATIVE_ASM_VALUE_KIND_NEGATED_OPERAND = 9,
} loom_low_native_asm_value_kind_t;

typedef struct loom_low_native_asm_value_t {
  // Value kind selecting the descriptor field or literal spelling.
  loom_low_native_asm_value_kind_t kind;
  // Descriptor-local operand or immediate index for indexed value kinds.
  uint16_t index;
  // Immediate bit width for width-sensitive native spellings.
  uint8_t bit_width;
  // Target-owned format ID for IMMEDIATE_TARGET_FORMAT values.
  uint8_t target_format_id;
  // String-pool reference for literal native assembly tokens.
  loom_string_ref_t literal_string_ref;
} loom_low_native_asm_value_t;

enum loom_low_asm_result_type_kind_e {
  // Infer the carrier from the descriptor, without a semantic payload.
  LOOM_LOW_ASM_RESULT_TYPE_KIND_NONE = 0,
  // Scalar semantic result type.
  LOOM_LOW_ASM_RESULT_TYPE_KIND_SCALAR = 1,
  // Static rank-1 vector semantic result type.
  LOOM_LOW_ASM_RESULT_TYPE_KIND_VECTOR = 2,
  // Inherit the complete input register type without default IR ownership.
  LOOM_LOW_ASM_RESULT_TYPE_KIND_OPERAND = 3,
  // Inherit the complete input type and consume its IR ownership by default.
  LOOM_LOW_ASM_RESULT_TYPE_KIND_TIED_OPERAND = 4,
};
typedef uint8_t loom_low_asm_result_type_kind_t;

// Generation-owned type and default ownership recipe for one packet result.
// Operand kinds preserve the complete register type, not just its payload.
typedef struct loom_low_asm_result_type_t {
  // Selects carrier-only, semantic payload, or complete operand inference.
  loom_low_asm_result_type_kind_t kind;
  // Scalar or vector element type; zero for operand and absent recipes.
  loom_scalar_type_t element_type;
  // Kind-specific recipe payload.
  union {
    // Static vector lane count; zero for scalar and absent recipes.
    uint16_t vector_lane_count;
    // Canonical packet input index for OPERAND and TIED_OPERAND recipes.
    uint16_t operand_index;
  };
} loom_low_asm_result_type_t;

static_assert(sizeof(loom_low_asm_result_type_t) == 4,
              "loom_low_asm_result_type_t must be 4 bytes");

enum loom_low_asm_operand_segment_delimiter_e {
  // Unknown or uninitialized operand segment delimiter.
  LOOM_LOW_ASM_OPERAND_SEGMENT_DELIMITER_UNKNOWN = 0,
  // Angle brackets: `<...>`.
  LOOM_LOW_ASM_OPERAND_SEGMENT_DELIMITER_ANGLE = 1,
  // Square brackets: `[...]`.
  LOOM_LOW_ASM_OPERAND_SEGMENT_DELIMITER_SQUARE = 2,
  // Parentheses: `(...)`.
  LOOM_LOW_ASM_OPERAND_SEGMENT_DELIMITER_PAREN = 3,
};
typedef uint8_t loom_low_asm_operand_segment_delimiter_t;

// Bitset of compact Low asm operand segment flags.
typedef uint8_t loom_low_asm_operand_segment_flags_t;

// The final operand row in the segment repeats over the remaining packet
// operand suffix and may have zero instances.
#define LOOM_LOW_ASM_OPERAND_SEGMENT_FLAG_VARIADIC ((uint8_t)1u << 0)

typedef struct loom_low_asm_operand_segment_t {
  // Number of descriptor operand rows in the segment. A variadic final row is
  // included once in this count as its schema template.
  uint16_t operand_count;
  // Delimiter pair enclosing the segment.
  loom_low_asm_operand_segment_delimiter_t delimiter;
  // Segment flags controlling packet operand cardinality.
  loom_low_asm_operand_segment_flags_t flags;
} loom_low_asm_operand_segment_t;

static_assert(sizeof(loom_low_asm_operand_segment_t) == 4,
              "loom_low_asm_operand_segment_t must be 4 bytes");

enum loom_low_asm_layout_flag_bits_e {
  // An explicit immediate alias or default selects named Low asm syntax.
  LOOM_LOW_ASM_LAYOUT_FLAG_NAMED_IMMEDIATES = 1u << 0,
  // Native immediate projections own spelling instead of generic suffixes.
  LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_IMMEDIATE_SYNTAX = 1u << 1,
  // The named dictionary contains a field without a descriptor default.
  // Positional fields are excluded when the form has a positional prefix.
  LOOM_LOW_ASM_LAYOUT_FLAG_REQUIRED_NAMED_IMMEDIATES = 1u << 2,
  // Native assembly uses the owning descriptor's mnemonic.
  LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_DESCRIPTOR = 1u << 3,
  // Native assembly trims a byte suffix from the Low form mnemonic.
  LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_FORM_PREFIX = 1u << 4,
};
typedef uint8_t loom_low_asm_layout_flags_t;

// Interned formatting and native-spelling recipes shared by assembly forms.
// Low assembly values follow canonical packet order. Descriptor rows own their
// result counts and input coordinates; no separate assembly projection exists.
// Views share layouts when their recipes, spans and formatting flags agree.
typedef struct loom_low_asm_layout_t {
  // First result-indexed recipe, or START_NONE for carrier-only inference.
  // The descriptor's result_count determines the span length.
  uint16_t result_type_start;
  // First default IR ownership row in asm_tied_results.
  uint16_t tied_result_start;
  // First delimited input operand segment row.
  uint16_t operand_segment_start;
  // First row of the complete descriptor-local immediate order: explicit
  // assembly fields followed by unmentioned fields in descriptor order.
  // The descriptor's immediate_count determines the complete span length.
  uint16_t immediate_start;
  // First native assembly value row for this asm form.
  uint16_t native_assembly_value_start;
  // Number of default IR ownership rows, in descriptor constraint order.
  uint8_t tied_result_count;
  // Number of delimited input operand segments for this asm form.
  uint8_t operand_segment_count;
  // Number of explicit spelling rows before the implicit descriptor suffix.
  uint8_t explicit_immediate_count;
  // Number of native assembly value rows for this asm form.
  uint8_t native_assembly_value_count;
  // Explicit native mnemonic-pool index plus one, or the form suffix byte
  // count removed when NATIVE_MNEMONIC_FORM_PREFIX is set. Zero selects the
  // ordinary form or descriptor mnemonic without an explicit pool row.
  uint8_t native_mnemonic_data;
  // Generation-owned syntax facts derived from the form and its descriptor.
  loom_low_asm_layout_flags_t flags;
} loom_low_asm_layout_t;

static_assert(sizeof(loom_low_asm_layout_t) == 16,
              "loom_low_asm_layout_t must be 16 bytes");

// Low assembly identity remains separate from its shared formatting layout so
// mnemonic lookup and packet selection do not load formatting spans.
typedef struct loom_low_asm_form_t {
  // String-pool reference for the unqualified asm mnemonic.
  loom_string_ref_t mnemonic_string_ref;
  // Descriptor ordinal selected by this asm form.
  uint16_t descriptor_ordinal;
  // Index into the descriptor set's shared asm_layouts table.
  uint16_t layout_index;
} loom_low_asm_form_t;

static_assert(sizeof(loom_low_asm_form_t) == 8,
              "loom_low_asm_form_t must be 8 bytes");

typedef enum loom_low_descriptor_set_flag_bits_e {
  // Emitters consume the shared schedule without downstream reordering and
  // support native instruction-order constraints.
  LOOM_LOW_DESCRIPTOR_SET_FLAG_NATIVE_SCHEDULING = 1u << 0,
  // Function bodies use structured regions instead of explicit CFG blocks.
  // Source legality establishes this before lowering; authored Low is checked
  // at its input boundary. Emitters consume the established representation.
  LOOM_LOW_DESCRIPTOR_SET_FLAG_REQUIRES_STRUCTURED_CONTROL_FLOW = 1u << 1,
  // At least one descriptor has a result-coupled idempotent state update.
  // Low CSE uses this generated summary to avoid content-identity tracking for
  // targets that cannot benefit from it.
  LOOM_LOW_DESCRIPTOR_SET_FLAG_IDEMPOTENT_STATE_UPDATES = 1u << 2,
  // The emitter needs each function's referenced data for local placement,
  // and this descriptor set has at least one instruction that references it.
  LOOM_LOW_DESCRIPTOR_SET_FLAG_FUNCTION_DATA_LAYOUT = 1u << 3,
} loom_low_descriptor_set_flag_bits_t;
typedef uint8_t loom_low_descriptor_set_flags_t;

typedef enum loom_low_schedule_model_flag_bits_e {
  // Selected effect endpoints have at least one positive issue separation.
  // Operand-only timing does not require cross-block effect traversal.
  LOOM_LOW_SCHEDULE_MODEL_FLAG_POSITIVE_EFFECT_SEPARATIONS = 1u << 0,
} loom_low_schedule_model_flag_bits_t;
typedef uint8_t loom_low_schedule_model_flags_t;

// Immutable machine scheduling behavior selected for one Low function.
//
// Descriptor views retain canonical schedule-class IDs. The optional row map
// projects those semantic IDs into a compact pool of physical behavior rows.
// Resources and subordinate rows belong to the same model and use model-local
// indices. Pointers precede scalar counts to keep generated model records
// compact and shareable across descriptor-set views.
typedef struct loom_low_schedule_model_t {
  // Physical schedule-class behavior rows.
  const loom_low_schedule_class_t* schedule_classes;
  // Optional physical row IDs indexed by canonical schedule-class ID. A NULL
  // pointer means canonical IDs index |schedule_classes| directly.
  const uint16_t* schedule_class_row_ids;
  // Dense named timing events referenced by operands and effects.
  const loom_low_timing_event_t* timing_events;
  // Producer-grouped, consumer-sorted event-pair minimum issue separations.
  const loom_low_event_separation_t* event_separations;
  // Dense issue-use rows referenced by schedule classes.
  const loom_low_issue_use_t* issue_uses;
  // Dense target resources referenced by issue-use rows.
  const loom_low_resource_t* resources;
  // Dense hazard rows referenced by schedule classes.
  const loom_low_hazard_t* hazards;
  // Dense pressure-delta rows referenced by schedule classes.
  const loom_low_pressure_delta_t* pressure_deltas;
  // Number of timing-event rows.
  uint16_t timing_event_count;
  // Number of event-separation rows.
  uint32_t event_separation_count;
  // Number of issue-use rows.
  uint16_t issue_use_count;
  // Number of target resources.
  uint16_t resource_count;
  // Total occupancy slots for the generated resource calendars.
  uint32_t resource_calendar_slot_count;
  // Maximum earlier issue distance retained by the resource calendars.
  uint32_t resource_calendar_lookback_cycles;
  // Number of hazard rows.
  uint16_t hazard_count;
  // Number of pressure-delta rows.
  uint16_t pressure_delta_count;
  // Number of physical schedule-class behavior rows.
  uint16_t schedule_class_row_count;
  // Machine-model properties derived while generating the tables.
  loom_low_schedule_model_flags_t flags;
} loom_low_schedule_model_t;

// Stable machine schedule-model identity resolved once at target binding.
typedef struct loom_low_schedule_model_entry_t {
  // Durable identity derived from the authored model key.
  uint64_t stable_id;
  // Immutable scheduling tables selected by this identity.
  const loom_low_schedule_model_t* model;
} loom_low_schedule_model_entry_t;

typedef struct loom_low_descriptor_set_t {
  // Descriptor table ABI version.
  uint32_t abi_version;
  // Generator or hand-authored schema version.
  uint32_t generator_version;
  // Representation capabilities of the selected view.
  loom_low_descriptor_set_flags_t flags;
  // Durable descriptor-set identity derived from the descriptor-set key.
  uint64_t stable_id;
  // Durable target-family identity derived from the target-family key, or NONE.
  uint64_t target_stable_id;
  // Native target-contract identities supported by this representation
  // contract in addition to its own stable identity.
  const uint64_t* supported_target_contract_stable_ids;
  // Number of identities in |supported_target_contract_stable_ids|.
  uint16_t supported_target_contract_count;
  // Dense ordinal of the target-owned tables backing this view, or NONE when
  // the view has no target-owned tables. Views over the same generated storage
  // share this ordinal while retaining distinct stable identities and counts.
  uint16_t descriptor_set_ordinal;
  // String-pool reference for the descriptor-set key.
  loom_string_ref_t key_string_ref;
  // String-pool reference for the target-family key.
  loom_string_ref_t target_key_string_ref;
  // String-pool reference for the feature namespace key.
  loom_string_ref_t feature_key_string_ref;
  // Shared descriptor identity slots indexed by each descriptor's identity
  // ordinal. Generated catalogs fit in the uint16_t ordinal domain. Slots not
  // referenced by a linked target family may be empty.
  const loom_low_descriptor_identity_t* descriptor_identities;
  // Durable stable IDs indexed directly by descriptor ordinal.
  const uint64_t* descriptor_stable_ids;
  // Structural descriptor rows indexed by descriptor ordinal.
  const loom_low_descriptor_t* descriptors;
  // Interned structural layouts referenced by descriptor layout indices.
  const loom_low_descriptor_layout_t* descriptor_layouts;
  // Exclusive upper bound of addressable descriptor identity ordinals.
  uint32_t descriptor_identity_count;
  // Number of rows in the shared descriptor_layouts table.
  uint32_t descriptor_layout_count;
  // View-specific descriptor rows indexed by descriptor ordinal.
  const loom_low_descriptor_view_t* descriptor_views;
  // Optional bitset selecting descriptor ordinals in this view. A NULL pointer
  // selects every ordinal below |descriptor_ordinal_count|.
  const uint64_t* descriptor_membership_words;
  // Number of descriptors selected by this view.
  uint32_t descriptor_count;
  // Exclusive upper bound of descriptor ordinals addressable by this view.
  uint32_t descriptor_ordinal_count;
  // Compact descriptor ordinals ordered by the referenced row's stable_id.
  // Generated backing storage is limited to the uint16_t ordinal domain.
  // Shared storage may include descriptors outside the view; lookup filters
  // those ordinals through |descriptor_membership_words|. Generation rejects
  // distinct keys with the same stable identity.
  const uint16_t* descriptor_refs;
  // Number of descriptor ordinal references in backing storage.
  uint32_t descriptor_ref_count;
  // Sparse encoding-equivalent physical forms available during scheduling.
  const loom_low_schedule_alternative_t* schedule_alternatives;
  // Number of rows in |schedule_alternatives|.
  uint32_t schedule_alternative_count;
  // Sorted asm forms keyed by unqualified mnemonic.
  const loom_low_asm_form_t* asm_forms;
  // Number of asm form rows owned by this set.
  uint32_t asm_form_count;
  // Number of refs in |asm_native_mnemonic_string_refs|.
  uint8_t asm_native_mnemonic_count;
  // Distinct non-derived native assembly mnemonic refs selected by layouts.
  const loom_string_ref_t* asm_native_mnemonic_string_refs;
  // Interned formatting layouts shared by this storage provider's forms/views.
  const loom_low_asm_layout_t* asm_layouts;
  // Number of rows in the shared asm_layouts table.
  uint32_t asm_layout_count;
  // Default ownership rows with canonical packet indices and no type changes.
  // Builders copy these read-only spans into operation-owned storage.
  const loom_tied_result_t* asm_tied_results;
  // Number of default ownership rows owned by this set.
  uint32_t asm_tied_result_count;
  // Packed delimited operand segments referenced by asm forms.
  const loom_low_asm_operand_segment_t* asm_operand_segments;
  // Number of operand segment rows owned by this set.
  uint32_t asm_operand_segment_count;
  // Packed result type and ownership recipes referenced by asm forms.
  const loom_low_asm_result_type_t* asm_result_types;
  // Number of result recipes owned by this set.
  uint32_t asm_result_type_count;
  // Packed immediate spelling rows referenced by asm forms.
  const loom_low_asm_immediate_t* asm_immediates;
  // Number of immediate spelling rows owned by this set.
  uint32_t asm_immediate_count;
  // Packed native assembly value rows referenced by asm forms.
  const loom_low_native_asm_value_t* native_asm_values;
  // Number of native assembly value rows owned by this set.
  uint32_t native_asm_value_count;
  // Shared operand/result rows referenced by operand_indices.
  const loom_low_operand_t* operands;
  // Optional descriptor-indexed ownership span starts plus one. Zero denotes
  // no handle effects; absent for sets with no handle instructions.
  const uint16_t* ownership_offsets;
  // Effect bytes in SSA result order followed by SSA operand order. Spans are
  // interned and omit implicit machine operands; no per-operation allocation.
  const loom_low_ownership_effect_t* ownership_effects;
  // Number of operand/result rows owned by this set.
  uint32_t operand_count;
  // Maximum operand count of one native descriptor, including implicit state.
  uint16_t maximum_descriptor_operand_count;
  // Descriptor-local sequences of indices into operands, including results.
  const uint16_t* operand_indices;
  // Number of indices owned by this set's shared storage provider.
  uint32_t operand_index_count;
  // Dense immediate rows referenced by descriptors.
  const loom_low_immediate_t* immediates;
  // Number of immediate rows owned by this set.
  uint32_t immediate_count;
  // Dense immediate encoding-slice rows referenced by immediates.
  const loom_low_immediate_encoding_slice_t* immediate_encoding_slices;
  // Number of immediate encoding-slice rows owned by this set.
  uint32_t immediate_encoding_slice_count;
  // Dense enum-domain rows referenced by ENUM immediates.
  const loom_low_enum_domain_t* enum_domains;
  // Number of enum-domain rows owned by this set.
  uint32_t enum_domain_count;
  // Dense enum-value rows referenced by enum domains.
  const loom_low_enum_value_t* enum_values;
  // Number of enum-value rows owned by this set.
  uint32_t enum_value_count;
  // Dense effect rows referenced by descriptors.
  const loom_low_effect_t* effects;
  // Number of effect rows owned by this set.
  uint32_t effect_count;
  // Dense constraint rows referenced by descriptors.
  const loom_low_constraint_t* constraints;
  // Number of constraint rows owned by this set.
  uint32_t constraint_count;
  // Dense storage-lease rows referenced by descriptors.
  const loom_low_descriptor_storage_lease_t* storage_leases;
  // Number of storage-lease rows owned by this set.
  uint32_t storage_lease_count;
  // Dense operand-form rows referenced by descriptors.
  const loom_low_operand_form_t* operand_forms;
  // Number of operand-form rows owned by this set.
  uint32_t operand_form_count;
  // Dense operand-form predicate rows referenced by operand forms.
  const loom_low_operand_form_match_t* operand_form_matches;
  // Number of operand-form predicate rows owned by this set.
  uint32_t operand_form_match_count;
  // Packed source packet-operand positions referenced by operand forms.
  const uint16_t* operand_form_operand_indices;
  // Number of operand-form operand-index rows owned by this set.
  uint32_t operand_form_operand_index_count;
  // Register-class slots at shared storage indices. A view retains absent
  // slots so shared operand rows keep their indices; active descriptors only
  // reference classes present in the view.
  const loom_low_reg_class_t* reg_classes;
  // Number of register-class slots, including slots absent from this view.
  uint32_t reg_class_count;
  // Dense named physical registers referenced by explicit register classes.
  const loom_low_physical_register_t* physical_registers;
  // Number of physical-register rows owned by this set.
  uint32_t physical_register_count;
  // Packed physical-register IDs referenced by register-class slices.
  const uint16_t* physical_register_candidate_ids;
  // Class-local candidate ordinals in aggregate-preserving allocation order.
  // Uses the same ranges as |physical_register_candidate_ids|. Semantic
  // candidate ordinals still define operand windows and pressure extents.
  const uint16_t* physical_register_allocation_ordinals;
  // Number of packed physical-register candidate IDs owned by this set.
  uint32_t physical_register_candidate_count;
  // Packed reverse candidate ordinals indexed by register-class lookup ranges.
  // UINT16_MAX marks a physical register that is not a candidate in the class.
  const uint16_t* physical_register_candidate_ordinals;
  // Number of rows in the packed reverse candidate table.
  uint32_t physical_register_candidate_ordinal_count;
  // Packed atomic storage-unit IDs referenced by physical-register rows.
  const uint16_t* physical_register_atomic_units;
  // Number of packed atomic storage-unit IDs owned by this set.
  uint32_t physical_register_atomic_unit_count;
  // Exclusive upper bound of atomic storage-unit IDs, independent of how many
  // aliases reference each unit in the packed table.
  uint32_t physical_register_unit_count;
  // View ordinals indexed by each physical register's class-ID interval.
  // UINT32_MAX denotes a class with no view for that physical register.
  const uint32_t* physical_register_view_ordinals;
  // Number of rows in the packed physical view ordinal table.
  uint32_t physical_register_view_ordinal_count;
  // Sorted aggregate physical-register views.
  const loom_low_physical_register_view_t* physical_register_views;
  // Number of aggregate physical-register view rows owned by this set.
  uint32_t physical_register_view_count;
  // Packed register-class candidate ordinals naming each ordered view unit.
  const uint16_t* physical_register_view_unit_candidate_ordinals;
  // Number of packed candidate ordinals owned by physical-register views.
  uint32_t physical_register_view_unit_candidate_ordinal_count;
  // Dense instantaneous shared register-packing resources.
  const loom_low_register_packing_resource_t* register_packing_resources;
  // Number of register-packing resources owned by this set.
  uint32_t register_packing_resource_count;
  // Packed register-class contribution rows referenced by packing resources.
  const loom_low_register_packing_resource_member_t*
      register_packing_resource_members;
  // Number of register-packing resource member rows owned by this set.
  uint32_t register_packing_resource_member_count;
  // Dense register parts referenced by descriptor operands.
  const loom_low_register_part_t* register_parts;
  // Number of register parts owned by this set.
  uint32_t register_part_count;
  // Dense register-class alternative rows referenced by operands.
  const loom_low_reg_class_alt_t* reg_class_alts;
  // Stable schedule-class names indexed by canonical schedule-class ID.
  const loom_string_ref_t* schedule_class_name_string_refs;
  // Machine schedule models ordered by stable identity.
  const loom_low_schedule_model_entry_t* schedule_models;
  // Number of register-class alternative rows owned by this set.
  uint32_t reg_class_alt_count;
  // Number of canonical schedule-class IDs addressable by descriptor views.
  uint16_t schedule_class_count;
  // Number of rows in |schedule_models|.
  uint16_t schedule_model_count;
  // Dense feature-mask words referenced by descriptors.
  const uint64_t* feature_mask_words;
  // Number of feature-mask words owned by this set.
  uint32_t feature_mask_word_count;
  // Dense target-owned fixed encoding field values referenced by descriptors.
  const loom_low_encoding_field_value_t* encoding_field_values;
  // Number of fixed encoding field values owned by this set.
  uint32_t encoding_field_value_count;
  // Immutable spelling banks, outside the hot table prefix. Both base pointers
  // share a 16-byte aligned slot; byte counts are used only for verification.
  iree_alignas(16) loom_string_pool_t string_pool;
} loom_low_descriptor_set_t;

// Returns the shared identity metadata for a verified descriptor row.
static IREE_ATTRIBUTE_ALWAYS_INLINE const loom_low_descriptor_identity_t*
loom_low_descriptor_identity(const loom_low_descriptor_set_t* descriptor_set,
                             const loom_low_descriptor_t* descriptor) {
  return &descriptor_set->descriptor_identities[descriptor->identity_ordinal];
}

// Returns the durable stable ID for a verified descriptor row.
static IREE_ATTRIBUTE_ALWAYS_INLINE uint64_t
loom_low_descriptor_stable_id(const loom_low_descriptor_set_t* descriptor_set,
                              const loom_low_descriptor_t* descriptor) {
  const uint32_t descriptor_ordinal =
      (uint32_t)(descriptor - descriptor_set->descriptors);
  return descriptor_set->descriptor_stable_ids[descriptor_ordinal];
}

// Returns the durable stable ID for a verified descriptor ordinal.
static IREE_ATTRIBUTE_ALWAYS_INLINE uint64_t loom_low_descriptor_stable_id_at(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t descriptor_ordinal) {
  return descriptor_set->descriptor_stable_ids[descriptor_ordinal];
}

// Returns the stable key reference for a verified descriptor row.
static IREE_ATTRIBUTE_ALWAYS_INLINE loom_string_ref_t
loom_low_descriptor_key_string_ref(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor) {
  return loom_low_descriptor_identity(descriptor_set, descriptor)
      ->key_string_ref;
}

// Returns the semantic-tag reference for a verified descriptor row.
static IREE_ATTRIBUTE_ALWAYS_INLINE loom_string_ref_t
loom_low_descriptor_semantic_tag_string_ref(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor) {
  return loom_low_descriptor_identity(descriptor_set, descriptor)
      ->semantic_tag_string_ref;
}

// Resolves the native assembly mnemonic selected by a verified asm form and
// layout. Ordinary forms use their own mnemonic. Generated layouts instead
// select the descriptor mnemonic, a byte prefix of the form mnemonic, or a
// compact explicit-mnemonic pool row when those spellings differ.
static IREE_ATTRIBUTE_ALWAYS_INLINE loom_string_ref_t
loom_low_asm_form_native_mnemonic_string_ref(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor, const loom_low_asm_form_t* form,
    const loom_low_asm_layout_t* layout) {
  if (layout->native_mnemonic_data == 0) {
    return iree_any_bit_set(layout->flags,
                            LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_DESCRIPTOR)
               ? descriptor->mnemonic_string_ref
               : form->mnemonic_string_ref;
  }
  if (iree_any_bit_set(layout->flags,
                       LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_FORM_PREFIX)) {
    const uint32_t native_length =
        (form->mnemonic_string_ref >> 24) - layout->native_mnemonic_data;
    return (form->mnemonic_string_ref & UINT32_C(0x00FFFFFF)) |
           (native_length << 24);
  }
  return descriptor_set
      ->asm_native_mnemonic_string_refs[layout->native_mnemonic_data - 1];
}

// Returns a verified descriptor's operand by descriptor-local index. Rows are
// immutable and shared; the local index, not the row address, identifies a use.
static IREE_ATTRIBUTE_ALWAYS_INLINE const loom_low_operand_t*
loom_low_descriptor_operand(const loom_low_descriptor_set_t* descriptor_set,
                            const loom_low_descriptor_t* descriptor,
                            uint16_t operand_index) {
  const uint16_t row_index =
      descriptor_set
          ->operand_indices[descriptor->operand_start + operand_index];
  return &descriptor_set->operands[row_index];
}

// Returns the operand alternative for |reg_class_id|, or NULL when the
// operand does not accept that register class.
static IREE_ATTRIBUTE_ALWAYS_INLINE const loom_low_reg_class_alt_t*
loom_low_operand_reg_class_alt(const loom_low_descriptor_set_t* descriptor_set,
                               const loom_low_operand_t* operand,
                               uint16_t reg_class_id) {
  for (uint16_t i = 0; i < operand->reg_class_alt_count; ++i) {
    const loom_low_reg_class_alt_t* alternative =
        &descriptor_set
             ->reg_class_alts[operand->reg_class_alt_start + (uint32_t)i];
    if (alternative->reg_class_id == reg_class_id) {
      return alternative;
    }
  }
  return NULL;
}

// Returns whether |descriptor_ordinal| is available in |descriptor_set|.
static IREE_ATTRIBUTE_ALWAYS_INLINE bool loom_low_descriptor_set_has_descriptor(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t descriptor_ordinal) {
  if (descriptor_ordinal >= descriptor_set->descriptor_ordinal_count) {
    return false;
  }
  if (descriptor_set->descriptor_membership_words == NULL) {
    return true;
  }
  const uint64_t word =
      descriptor_set->descriptor_membership_words[descriptor_ordinal / 64u];
  return (word & (UINT64_C(1) << (descriptor_ordinal % 64u))) != 0;
}

// Returns the shared structural layout for a verified descriptor in this set.
static IREE_ATTRIBUTE_ALWAYS_INLINE const loom_low_descriptor_layout_t*
loom_low_descriptor_layout(const loom_low_descriptor_set_t* descriptor_set,
                           const loom_low_descriptor_t* descriptor) {
  return &descriptor_set->descriptor_layouts[descriptor->layout_index];
}

// Returns the view-owned facts for |descriptor_ordinal|. The ordinal must be a
// verified row in |descriptor_set|.
static IREE_ATTRIBUTE_ALWAYS_INLINE const loom_low_descriptor_view_t*
loom_low_descriptor_set_descriptor_view_at(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t descriptor_ordinal) {
  return &descriptor_set->descriptor_views[descriptor_ordinal];
}

// Returns the view-owned facts corresponding to |descriptor|. The descriptor
// must be a row in |descriptor_set->descriptors|.
static IREE_ATTRIBUTE_ALWAYS_INLINE const loom_low_descriptor_view_t*
loom_low_descriptor_set_descriptor_view(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor) {
  const uint32_t descriptor_ordinal =
      (uint32_t)(descriptor - descriptor_set->descriptors);
  return loom_low_descriptor_set_descriptor_view_at(descriptor_set,
                                                    descriptor_ordinal);
}

// Resolves a canonical schedule-class ID into a model's physical row pool.
static IREE_ATTRIBUTE_ALWAYS_INLINE uint16_t
loom_low_schedule_model_schedule_class_row_id(
    const loom_low_schedule_model_t* schedule_model, uint16_t canonical_id) {
  return schedule_model->schedule_class_row_ids == NULL
             ? canonical_id
             : schedule_model->schedule_class_row_ids[canonical_id];
}

// Returns the schedule behavior selected by |schedule_model| for a verified
// descriptor view.
static IREE_ATTRIBUTE_ALWAYS_INLINE const loom_low_schedule_class_t*
loom_low_schedule_model_schedule_class(
    const loom_low_schedule_model_t* schedule_model,
    const loom_low_descriptor_view_t* descriptor_view) {
  const uint16_t row_id = loom_low_schedule_model_schedule_class_row_id(
      schedule_model, descriptor_view->schedule_class_id);
  return &schedule_model->schedule_classes[row_id];
}

// Returns the stable semantic name for |canonical_id|.
static IREE_ATTRIBUTE_ALWAYS_INLINE loom_string_ref_t
loom_low_descriptor_set_schedule_class_name_string_ref(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t canonical_id) {
  return descriptor_set->schedule_class_name_string_refs[canonical_id];
}

// Returns the target-storage identity key for |reg_class_id|. Explicit
// physical-register classes share key zero and their global atomic-unit IDs
// disambiguate storage. Linear classes in the same non-zero alias set share a
// key; all other linear classes use a disjoint class-local key.
static inline uint32_t loom_low_reg_class_storage_key(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t reg_class_id) {
  if (descriptor_set && reg_class_id < descriptor_set->reg_class_count) {
    const loom_low_reg_class_t* reg_class =
        &descriptor_set->reg_classes[reg_class_id];
    if (iree_any_bit_set(reg_class->flags,
                         LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS)) {
      return 0;
    }
    if (reg_class->alias_set_id != 0) {
      return reg_class->alias_set_id;
    }
  }
  return UINT32_C(0x10000) + reg_class_id;
}

// Returns true when |reg_class| allocates whole registers from an explicit
// descriptor-set candidate list instead of a contiguous numeric range.
static inline bool loom_low_reg_class_uses_explicit_physical_registers(
    const loom_low_reg_class_t* reg_class) {
  return reg_class &&
         iree_any_bit_set(reg_class->flags,
                          LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS);
}

// Returns true when locations use contiguous explicit candidate ordinals
// instead of direct physical IDs and declared aggregate-register views.
static inline bool
loom_low_reg_class_uses_contiguous_physical_register_candidates(
    const loom_low_reg_class_t* reg_class) {
  return reg_class &&
         iree_all_bits_set(
             reg_class->flags,
             LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS |
                 LOOM_LOW_REG_CLASS_FLAG_CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES);
}

// Returns a physical-register row, or NULL when |physical_register_id| is out
// of range.
const loom_low_physical_register_t*
loom_low_descriptor_set_physical_register_at(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t physical_register_id);

// Returns the physical-register ID at |candidate_ordinal| in |reg_class_id|.
// Descriptor sets produced by the generator guarantee that both indices are
// valid.
uint16_t loom_low_descriptor_set_physical_register_candidate(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t reg_class_id,
    uint16_t candidate_ordinal);

// Finds |physical_register_id| in an explicit register class. The returned
// ordinal is the allocator preference and pressure order for the class.
bool loom_low_descriptor_set_find_physical_register_candidate(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t reg_class_id,
    uint32_t physical_register_id, uint16_t* out_candidate_ordinal);

// Returns the sorted atomic-unit slice occupied by |physical_register_id|.
// The returned pointer is borrowed from |descriptor_set|.
const uint16_t* loom_low_descriptor_set_physical_register_atomic_units(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t physical_register_id, uint16_t* out_atomic_unit_count);

// Finds the ordered |unit_count|-unit view of |physical_register_id| as
// |reg_class_id|. Returns NULL when no such aggregate view exists.
const loom_low_physical_register_view_t*
loom_low_descriptor_set_find_physical_register_view(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t reg_class_id,
    uint32_t physical_register_id, uint32_t unit_count);

// Returns the packed ordered candidate ordinals referenced by |view|.
const uint16_t*
loom_low_descriptor_set_physical_register_view_unit_candidate_ordinals(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_physical_register_view_t* view);

// Returns the stable name of |timing_event_id|, or an empty view for NONE.
iree_string_view_t loom_low_schedule_model_timing_event_name(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_schedule_model_t* schedule_model, uint16_t timing_event_id);

// Finds the signed separation rule for an event pair, or NULL when the target
// model uses its schedule-class default for the dependency.
const loom_low_event_separation_t*
loom_low_schedule_model_lookup_event_separation(
    const loom_low_schedule_model_t* schedule_model, uint16_t producer_event_id,
    uint16_t consumer_event_id);

// Returns a borrowed descriptor set linked into a target package. Providers
// must be stable and return the same non-NULL descriptor set for each call.
typedef const loom_low_descriptor_set_t* (*loom_low_descriptor_set_provider_t)(
    void);

// Borrowed descriptor-set registry available to low verification/emission runs.
// Entries may be in any order. Registries may provide descriptor sets directly
// or through provider functions; provider tables let package-level registries
// stay static and grow without embedding a fixed-capacity materialization
// buffer.
typedef struct loom_low_descriptor_registry_t {
  // Borrowed descriptor-set pointers linked into the current compiler binary.
  const loom_low_descriptor_set_t* const* descriptor_sets;
  // Number of descriptor-set pointers in |descriptor_sets|.
  iree_host_size_t descriptor_set_count;
  // Borrowed descriptor-set provider functions linked into the current binary.
  const loom_low_descriptor_set_provider_t* descriptor_set_providers;
  // Number of provider functions in |descriptor_set_providers|.
  iree_host_size_t descriptor_set_provider_count;
} loom_low_descriptor_registry_t;

// Returns the total number of descriptor-set slots in |registry|, including
// direct descriptor-set pointers and provider-backed sets. NULL registries have
// zero slots.
iree_host_size_t loom_low_descriptor_registry_descriptor_set_count(
    const loom_low_descriptor_registry_t* registry);

// Returns the descriptor set at |index|, or NULL if |registry| is NULL, |index|
// is out of range, or a provider row is NULL/returns NULL.
const loom_low_descriptor_set_t* loom_low_descriptor_registry_descriptor_set_at(
    const loom_low_descriptor_registry_t* registry, iree_host_size_t index);

// Looks up |key| in |registry|, or returns NULL when no set matches. The
// registry table is target-owned static data; production lookup trusts its row
// ordering and returns the first matching entry.
const loom_low_descriptor_set_t* loom_low_descriptor_registry_lookup(
    const loom_low_descriptor_registry_t* registry, iree_string_view_t key);

// Looks up |identity| in |registry|, or returns NULL when no set matches both
// its stable ID and spelling. Use this at textual target-contract boundaries;
// trusted compiled identities can use the ID-only lookup below.
const loom_low_descriptor_set_t*
loom_low_descriptor_registry_lookup_contract_set(
    const loom_low_descriptor_registry_t* registry,
    loom_target_contract_set_t identity);

// Looks up |stable_id| in |registry|, or returns NULL when no set matches. The
// registry table is target-owned static data; production lookup trusts its row
// ordering and returns the first matching entry.
const loom_low_descriptor_set_t* loom_low_descriptor_registry_lookup_by_id(
    const loom_low_descriptor_registry_t* registry, uint64_t stable_id);

// Returns the static view for |string_ref|. A NONE reference returns an empty
// string. The descriptor set and reference must have passed descriptor-table
// verification.
iree_string_view_t loom_low_descriptor_set_string(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_string_ref_t string_ref);

// Returns whether this input's selected register alternative remains live
// through result writes. |subgroup_size| is the function's effective execution
// width, or zero for a representation without subgroup execution. The operand
// and register class are from a verified packet.
bool loom_low_operand_reads_after_write(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_operand_t* operand, uint16_t reg_class_id,
    uint32_t subgroup_size);

// Resolves an external register class ID in this view. A reserved slot or a
// class available only in another view has no row here.
static inline const loom_low_reg_class_t*
loom_low_descriptor_set_register_class_at(
    const loom_low_descriptor_set_t* descriptor_set, uint16_t reg_class_id) {
  if (reg_class_id >= descriptor_set->reg_class_count) {
    return NULL;
  }
  const loom_low_reg_class_t* row = &descriptor_set->reg_classes[reg_class_id];
  return row->name_string_ref != LOOM_STRING_REF_NONE ? row : NULL;
}

// Looks up a descriptor-set-local register class by name.
// |out_descriptor_register_class| may be NULL when only the ID is needed.
bool loom_low_descriptor_set_lookup_register_class(
    const loom_low_descriptor_set_t* descriptor_set,
    iree_string_view_t register_class_name,
    uint16_t* out_descriptor_register_class_id,
    const loom_low_reg_class_t** out_descriptor_register_class);

// Returns a descriptor row by ordinal, or NULL when |descriptor_ordinal| is out
// of bounds.
const loom_low_descriptor_t* loom_low_descriptor_set_descriptor_at(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t descriptor_ordinal);

// Summarizes byte-aligned memory effect widths for |descriptor|.
loom_low_descriptor_memory_effect_summary_t
loom_low_descriptor_memory_effect_summary(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor);

// Returns the descriptor-set-local ordinal for |descriptor|, or
// LOOM_LOW_DESCRIPTOR_ORDINAL_NONE when |descriptor| is not a row in
// |descriptor_set|.
uint32_t loom_low_descriptor_set_descriptor_ordinal(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor);

// Returns the durable descriptor identity derived from a descriptor key.
uint64_t loom_low_descriptor_stable_id_from_key(iree_string_view_t key);

// Finds a named machine schedule model by durable identity, or NULL when this
// descriptor-set view does not provide it.
const loom_low_schedule_model_t*
loom_low_descriptor_set_lookup_schedule_model_by_id(
    const loom_low_descriptor_set_t* descriptor_set, uint64_t stable_id);

// Returns whether |descriptor_set| can represent low IR for the native target
// descriptor contract identified by |target_contract_stable_id|.
//
// Every descriptor set supports its own key. Portable representation
// contracts additionally carry a generated, directional set of native target
// contracts whose encodings and semantics they conservatively represent.
bool loom_low_descriptor_set_supports_target_contract_id(
    const loom_low_descriptor_set_t* descriptor_set,
    uint64_t target_contract_stable_id);

// Returns true if |lhs_operand_index| and |rhs_operand_index| form a tied
// result/packet-operand pair in |descriptor|. Callers must pass a verified
// descriptor row and descriptor-local operand indices.
bool loom_low_descriptor_operands_are_tied(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor, uint16_t lhs_operand_index,
    uint16_t rhs_operand_index);

// Returns an asm form row by ordinal, or NULL when |asm_form_ordinal| is out of
// bounds.
const loom_low_asm_form_t* loom_low_descriptor_set_asm_form_at(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t asm_form_ordinal);

// Resolves the unique canonical asm form for |descriptor_ordinal|, or returns
// LOOM_LOW_ASM_FORM_ORDINAL_NONE when the descriptor intentionally has no
// unique canonical form.
uint32_t loom_low_descriptor_set_lookup_canonical_asm_form(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t descriptor_ordinal);

// Returns the stable diagnostic spelling for an operand role.
iree_string_view_t loom_low_operand_role_name(loom_low_operand_role_t role);

// Returns true if |role| names a packet operand consumed by a low descriptor.
// Result rows and rows with role IMPLICIT are not packet operands.
bool loom_low_operand_role_is_packet_operand(loom_low_operand_role_t role);

// Returns true if |descriptor_operand_index| names a low packet operand. Rows
// flagged IMPLICIT still count as packet operands because they remain part of
// the low op operand stream.
bool loom_low_descriptor_operand_maps_to_packet_operand(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor, uint16_t descriptor_operand_index);

// Returns true when |descriptor| ends in a variadic packet operand row.
static inline bool loom_low_descriptor_has_variadic_operands(
    const loom_low_descriptor_t* descriptor) {
  return iree_any_bit_set(descriptor->flags,
                          LOOM_LOW_DESCRIPTOR_FLAG_VARIADIC_OPERANDS);
}

// Returns the first low packet resource operand omitted from target assembly,
// or NULL when |descriptor| has no implicit resource operand.
const loom_low_operand_t* loom_low_descriptor_implicit_resource_operand(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor);

// Returns the first low packet operand index for |descriptor_operand_index|.
// The descriptor operand must map to a low packet operand.
uint16_t loom_low_descriptor_operand_packet_index(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor, uint16_t descriptor_operand_index);

// Returns the stable diagnostic spelling for an operand address map.
iree_string_view_t loom_low_operand_address_map_kind_name(
    loom_low_operand_address_map_kind_t kind);

// Returns true if |kind| names a known operand address map.
static inline bool loom_low_operand_address_map_kind_is_valid(
    loom_low_operand_address_map_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_OPERAND_ADDRESS_MAP_DIRECT:
    case LOOM_LOW_OPERAND_ADDRESS_MAP_LOW_SUBSET:
    case LOOM_LOW_OPERAND_ADDRESS_MAP_TARGET_STATE:
      return true;
    default:
      return false;
  }
}

// Returns true when |kind| uses an operand-local low-address window.
static inline bool loom_low_operand_address_map_kind_has_low_window(
    loom_low_operand_address_map_kind_t kind) {
  return kind == LOOM_LOW_OPERAND_ADDRESS_MAP_LOW_SUBSET ||
         kind == LOOM_LOW_OPERAND_ADDRESS_MAP_TARGET_STATE;
}

// Returns true when |operand| must fit a target-encodable low-register window
// before final emission.
static inline bool loom_low_operand_requires_low_window_assignment(
    const loom_low_operand_t* operand) {
  return loom_low_operand_address_map_kind_has_low_window(
      operand->address_map_kind);
}

// Returns the stable diagnostic spelling for an immediate kind.
iree_string_view_t loom_low_immediate_kind_name(loom_low_immediate_kind_t kind);

// Returns the stable diagnostic spelling for an effect kind.
iree_string_view_t loom_low_effect_kind_name(loom_low_effect_kind_t kind);

// Returns the stable diagnostic spelling for a memory space.
iree_string_view_t loom_low_memory_space_name(
    loom_low_memory_space_t memory_space);

// Returns the stable diagnostic spelling for a spill slot space.
iree_string_view_t loom_low_spill_slot_space_name(
    loom_low_spill_slot_space_t space);

// Returns true if |space| is a known spill slot space.
bool loom_low_spill_slot_space_is_valid(loom_low_spill_slot_space_t space);

// Returns the stable diagnostic spelling for a constraint kind.
iree_string_view_t loom_low_constraint_kind_name(
    loom_low_constraint_kind_t kind);

// Returns the stable diagnostic spelling for a latency kind.
iree_string_view_t loom_low_latency_kind_name(loom_low_latency_kind_t kind);

// Returns the stable diagnostic spelling for a model-quality kind.
iree_string_view_t loom_low_model_quality_name(
    loom_low_model_quality_t quality);

// Returns the stable diagnostic spelling for an issue-use kind.
iree_string_view_t loom_low_issue_use_kind_name(loom_low_issue_use_kind_t kind);

// Returns the stable diagnostic spelling for a scheduler resource kind.
iree_string_view_t loom_low_resource_kind_name(loom_low_resource_kind_t kind);

// Returns the stable diagnostic spelling for a scheduler hazard kind.
iree_string_view_t loom_low_hazard_kind_name(loom_low_hazard_kind_t kind);

// Returns the stable diagnostic spelling for a scheduler hazard reference kind.
iree_string_view_t loom_low_hazard_reference_kind_name(
    loom_low_hazard_reference_kind_t kind);

// Resolves a symbolic descriptor key to an ordinal in |descriptor_set|, or
// returns LOOM_LOW_DESCRIPTOR_ORDINAL_NONE when no visible descriptor matches.
// Exact spelling is checked after stable-ID lookup so arbitrary textual input
// cannot alias a registered descriptor through a hash collision.
uint32_t loom_low_descriptor_set_lookup_descriptor(
    const loom_low_descriptor_set_t* descriptor_set, iree_string_view_t key);

// Resolves an existing stable descriptor identity to a visible ordinal in
// |descriptor_set|, or LOOM_LOW_DESCRIPTOR_ORDINAL_NONE when absent. Generated
// references and descriptors retain these identities across different views;
// descriptor storage ordinals are specific to each set.
uint32_t loom_low_descriptor_set_lookup_descriptor_by_id(
    const loom_low_descriptor_set_t* descriptor_set, uint64_t stable_id);

// Resolves an unqualified asm mnemonic to an asm form ordinal in
// |descriptor_set|, or returns LOOM_LOW_ASM_FORM_ORDINAL_NONE when no mnemonic
// matches. Descriptor sets verify that asm mnemonics are sorted and
// unambiguous.
uint32_t loom_low_descriptor_set_lookup_asm_form(
    const loom_low_descriptor_set_t* descriptor_set,
    iree_string_view_t mnemonic);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_CODEGEN_LOW_DESCRIPTORS_H_
