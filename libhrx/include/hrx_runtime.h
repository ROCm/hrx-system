// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef HRX_RUNTIME_H_
#define HRX_RUNTIME_H_

#include "hrx_memory.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Opaque handle types
//===----------------------------------------------------------------------===//

typedef struct hrx_semaphore_s* hrx_semaphore_t;
typedef struct hrx_fence_s* hrx_fence_t;
typedef struct hrx_buffer_view_s* hrx_buffer_view_t;
typedef const struct hrx_executable_target_s* hrx_executable_target_t;
typedef struct hrx_executable_s* hrx_executable_t;
typedef struct hrx_event_s* hrx_event_t;
typedef struct hrx_graph_exec_s* hrx_graph_exec_t;

//===----------------------------------------------------------------------===//
// Dispatch flags
//===----------------------------------------------------------------------===//

// Argument layout and execution options for queue, stream, and graph kernels.
typedef enum hrx_dispatch_flags_t {
  // Pack by-value arguments densely in |constants| and pass buffer references
  // in |bindings|. Match the export's |constant_byte_length| and
  // |binding_count| exactly.
  HRX_DISPATCH_FLAG_NONE = 0,
  // On supporting targets, pack all explicit arguments, including device
  // addresses, at their native offsets in |constants|. Pass zero bindings.
  // Keep the addressed allocations live through completion of every launch,
  // including graph replays. See hrx_queue_dispatch() for AMD GPU layout rules.
  HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS = 1 << 0,
  // Allow a cheap dispatch to run on the submitting thread. This hint works
  // with either argument layout and does not guarantee completion on return.
  HRX_DISPATCH_FLAG_ALLOW_INLINE_EXECUTION = 1 << 1,
  // Require cooperative grid synchronization. The exact queue executing the
  // dispatch must advertise HRX_QUEUE_FEATURE_COOPERATIVE_DISPATCH. Graphs
  // retain this requirement through instantiation, updates, and launch.
  HRX_DISPATCH_FLAG_COOPERATIVE = 1 << 2,
} hrx_dispatch_flags_t;

//===----------------------------------------------------------------------===//
// Composite types
//===----------------------------------------------------------------------===//

typedef struct hrx_timeline_point_t {
  // Caller-owned timeline semaphore.
  hrx_semaphore_t semaphore;
  // Exact value published on the timeline.
  uint64_t value;
} hrx_timeline_point_t;

typedef struct hrx_semaphore_list_t {
  // Borrowed array of |count| semaphore handles.
  hrx_semaphore_t* semaphores;
  // Borrowed array of |count| correlated timeline values.
  uint64_t* values;
  // Number of correlated semaphore/value entries.
  size_t count;
} hrx_semaphore_list_t;

typedef struct hrx_transfer_strides_t {
  // Byte displacement between consecutive rows.
  uint64_t row_stride;
  // Byte displacement between consecutive slices.
  uint64_t slice_stride;
} hrx_transfer_strides_t;

// Useful bytes within independently bounded source and destination windows.
// Byte x in row y of slice z is addressed as the supplied endpoint origin plus
// z*slice_stride + y*row_stride + x. Strides are explicit byte displacements;
// zero does not mean packed. A count of one ignores that dimension's stride,
// and any zero extent makes the operation empty. Padding is never copied.
//
// Geometry is captured before the call returns. Writes must not overlap other
// writes or source reads, as with memcpy; repeated source reads are permitted.
// Overlap between bounding windows alone does not imply useful-byte overlap.
typedef struct hrx_transfer_region_t {
  // Contiguous useful bytes copied in each row.
  uint64_t row_length;
  // Number of rows in each slice.
  uint64_t row_count;
  // Number of slices.
  uint64_t slice_count;
  // Byte displacements from the supplied source origin.
  hrx_transfer_strides_t source_strides;
  // Byte displacements from the supplied destination origin.
  hrx_transfer_strides_t target_strides;
} hrx_transfer_region_t;

// Useful bytes filled within a destination window. Addressing and empty extents
// follow hrx_transfer_region_t. The 1/2/4-byte pattern restarts in each row;
// the origin, row length, and used strides must be multiples of its size.
typedef struct hrx_fill_region_t {
  // Contiguous useful bytes filled in each row.
  uint64_t row_length;
  // Number of rows in each slice.
  uint64_t row_count;
  // Number of slices.
  uint64_t slice_count;
  // Byte displacements from the supplied destination origin.
  hrx_transfer_strides_t target_strides;
} hrx_fill_region_t;

typedef enum hrx_transfer_operation_type_t {
  HRX_TRANSFER_OPERATION_TYPE_FILL = 0,
  HRX_TRANSFER_OPERATION_TYPE_UPDATE = 1,
  HRX_TRANSFER_OPERATION_TYPE_COPY = 2,
  HRX_TRANSFER_OPERATION_TYPE_UPLOAD = 3,
  HRX_TRANSFER_OPERATION_TYPE_DOWNLOAD = 4,
} hrx_transfer_operation_type_t;

// One independently executable operation in a transfer transaction.
// Every operation requires a region. A zero extent ignores all payload
// fields. Geometry, patterns, and useful update bytes are captured on return.
typedef struct hrx_transfer_operation_t {
  // Selects the corresponding member of the union.
  hrx_transfer_operation_type_t type;
  union {
    struct {
      // Buffer receiving the repeated pattern.
      hrx_buffer_t target_buffer;
      // Byte offset of the first row.
      size_t target_offset;
      // Destination rows and slices.
      const hrx_fill_region_t* region;
      // Pattern restarted at the beginning of each row.
      const void* pattern;
      // Pattern length in bytes (1, 2, or 4).
      size_t pattern_size;
    } fill;
    struct {
      // Host bytes captured before return.
      const void* source;
      // Accessible size of the source window in bytes, including padding.
      size_t source_size;
      // Buffer receiving the captured bytes.
      hrx_buffer_t target_buffer;
      // Byte offset of the first destination row.
      size_t target_offset;
      // Source and destination rows and slices.
      const hrx_transfer_region_t* region;
    } update;
    struct {
      // Buffer read at execution time.
      hrx_buffer_t source_buffer;
      // Byte offset of the first source row.
      size_t source_offset;
      // Buffer receiving the copied bytes.
      hrx_buffer_t target_buffer;
      // Byte offset of the first destination row.
      size_t target_offset;
      // Source and destination rows and slices.
      const hrx_transfer_region_t* region;
    } copy;
    struct {
      // Borrowed host bytes, readable now and immutable until retirement.
      const void* source;
      // Buffer receiving the uploaded bytes.
      hrx_buffer_t target_buffer;
      // Byte offset of the first destination row.
      size_t target_offset;
      // Source and destination rows and slices.
      const hrx_transfer_region_t* region;
    } upload;
    struct {
      // Buffer read at execution time.
      hrx_buffer_t source_buffer;
      // Byte offset of the first source row.
      size_t source_offset;
      // Borrowed host bytes, writable now and unavailable until retirement.
      void* target;
      // Source and destination rows and slices.
      const hrx_transfer_region_t* region;
    } download;
  };
} hrx_transfer_operation_t;

// Optional behavior selected while loading a native executable.
typedef uint32_t hrx_executable_load_flags_t;
#define HRX_EXECUTABLE_LOAD_FLAG_NONE 0u
#define HRX_EXECUTABLE_LOAD_FLAG_ALLOW_OPTIMIZATION (1u << 0)
#define HRX_EXECUTABLE_LOAD_FLAG_ENABLE_DEBUGGING (1u << 1)
#define HRX_EXECUTABLE_LOAD_FLAG_DISABLE_VERIFICATION (1u << 2)

// One queue-compatible native executable target advertised by a device.
typedef uint32_t hrx_executable_target_kind_t;
#define HRX_EXECUTABLE_TARGET_KIND_EXACT 0u
#define HRX_EXECUTABLE_TARGET_KIND_GENERIC 1u
#define HRX_EXECUTABLE_TARGET_KIND_VIRTUAL 2u
#define HRX_EXECUTABLE_TARGET_KIND_SIMULATOR 3u
#define HRX_EXECUTABLE_TARGET_KIND_COMPOSITE 4u

// Target kinds accepted by hrx_queue_select_executable_target().
typedef uint32_t hrx_executable_target_kind_flags_t;
#define HRX_EXECUTABLE_TARGET_KIND_FLAG_NONE 0u
#define HRX_EXECUTABLE_TARGET_KIND_FLAG_EXACT \
  (1u << HRX_EXECUTABLE_TARGET_KIND_EXACT)
#define HRX_EXECUTABLE_TARGET_KIND_FLAG_GENERIC \
  (1u << HRX_EXECUTABLE_TARGET_KIND_GENERIC)
#define HRX_EXECUTABLE_TARGET_KIND_FLAG_VIRTUAL \
  (1u << HRX_EXECUTABLE_TARGET_KIND_VIRTUAL)
#define HRX_EXECUTABLE_TARGET_KIND_FLAG_SIMULATOR \
  (1u << HRX_EXECUTABLE_TARGET_KIND_SIMULATOR)
#define HRX_EXECUTABLE_TARGET_KIND_FLAG_COMPOSITE \
  (1u << HRX_EXECUTABLE_TARGET_KIND_COMPOSITE)

typedef struct hrx_executable_target_info_t {
  // Opaque target borrowed from the queue's device for the device lifetime.
  hrx_executable_target_t target;
  // Canonical family-owned target identity.
  hrx_string_view_t target_key;
} hrx_executable_target_info_t;

typedef struct hrx_executable_load_options_t {
  // Optional loading behavior.
  hrx_executable_load_flags_t flags;
  // Number of executable-level specialization constants.
  size_t constant_count;
  // Compiler-defined specialization constants borrowed through the load call.
  const uint32_t* constants;
} hrx_executable_load_options_t;

// Behavior flags reported for an exported kernel.
typedef uint64_t hrx_executable_export_flags_t;
#define HRX_EXECUTABLE_EXPORT_FLAG_NONE UINT64_C(0)
#define HRX_EXECUTABLE_EXPORT_FLAG_SEQUENTIAL (UINT64_C(1) << 0)
#define HRX_EXECUTABLE_EXPORT_FLAG_WORKGROUP_SIZE_DYNAMIC (UINT64_C(1) << 1)
#define HRX_EXECUTABLE_EXPORT_FLAG_REQUIRES_UNIFORM_WORKGROUPS \
  (UINT64_C(1) << 2)

// Resource fields available in hrx_executable_resource_usage_t.
typedef uint32_t hrx_executable_resource_flags_t;
#define HRX_EXECUTABLE_RESOURCE_FLAG_NONE 0u
#define HRX_EXECUTABLE_RESOURCE_FLAG_WORKGROUP_LOCAL_MEMORY (1u << 0)
#define HRX_EXECUTABLE_RESOURCE_FLAG_PRIVATE_MEMORY (1u << 1)
#define HRX_EXECUTABLE_RESOURCE_FLAG_INVOCATION_REGISTERS (1u << 2)

typedef struct hrx_executable_resource_usage_t {
  // Resource fields populated for this export.
  hrx_executable_resource_flags_t provided_flags;
  // Fixed workgroup-local memory required per workgroup, in bytes.
  uint32_t fixed_workgroup_local_memory_size;
  // Fixed private memory required per invocation, in bytes.
  uint32_t fixed_private_memory_size;
  // Number of 32-bit register units used per invocation.
  uint32_t invocation_register_count;
} hrx_executable_resource_usage_t;

// Semantic role of one explicit kernel parameter.
typedef uint8_t hrx_executable_parameter_type_t;
#define HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT 0u
#define HRX_EXECUTABLE_PARAMETER_TYPE_BINDING 1u
#define HRX_EXECUTABLE_PARAMETER_TYPE_BUFFER_POINTER 2u

// Facts available for one explicit kernel parameter.
typedef uint8_t hrx_executable_parameter_flags_t;
#define HRX_EXECUTABLE_PARAMETER_FLAG_NONE 0u
#define HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET (1u << 0)

// Compact source-order description of one explicit kernel parameter.
typedef struct hrx_executable_parameter_t {
  // Unpadded parameter width in bytes.
  uint16_t size;
  // Dense constant byte offset or binding ordinal, selected by |type|.
  uint16_t dense_offset;
  // Native argument byte offset when NATIVE_OFFSET is present in |flags|.
  uint16_t native_offset;
  // Parameter semantic role.
  hrx_executable_parameter_type_t type;
  // Available parameter facts.
  hrx_executable_parameter_flags_t flags;
} hrx_executable_parameter_t;

// Summary facts available for one source-order parameter layout.
typedef uint32_t hrx_executable_parameter_layout_flags_t;
#define HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NONE 0u
#define HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE (1u << 0)

// Metadata for an exported kernel.
typedef struct hrx_executable_export_info_t {
  // Name borrowed until final executable release.
  hrx_string_view_t name;
  // Function behavior flags.
  hrx_executable_export_flags_t flags;
  // Compact parameter rows in explicit source order. NULL with a nonzero
  // |parameter_count| indicates that parameter reflection is unavailable.
  const hrx_executable_parameter_t* parameters;
  // Summary facts about |parameters|. Empty layouts have complete offsets.
  hrx_executable_parameter_layout_flags_t parameter_layout_flags;
  // Size in bytes of |constants| for the dense argument layout.
  uint32_t constant_byte_length;
  // Number of buffer references in |bindings| for the dense argument layout.
  uint32_t binding_count;
  // Number of logical parameters, excluding runtime-supplied arguments.
  uint32_t parameter_count;
  // Maximum invocations accepted in one workgroup, or zero when unspecified.
  uint32_t maximum_workgroup_invocations;
  // Static or minimum workgroup dimensions.
  uint32_t workgroup_size[3];
  // Immutable resource usage for the loaded export.
  hrx_executable_resource_usage_t resource_usage;
} hrx_executable_export_info_t;

typedef struct hrx_executable_global_info_t {
  // Executable-local global name borrowed through final executable release.
  hrx_string_view_t name;
  // Total global storage length in bytes.
  uint64_t byte_length;
} hrx_executable_global_info_t;

//===----------------------------------------------------------------------===//
// Exact queues
//
// A queue identifies one execution queue within a device, not a selection mask
// or a virtual stream. Queue references do not retain their parent device.
// Release acquired/retained queue references before releasing the device or its
// containing group. Completion is established with semaphores; releasing a
// queue is not a submission wait.
//===----------------------------------------------------------------------===//

typedef uint32_t hrx_queue_role_flags_t;
#define HRX_QUEUE_ROLE_DISPATCH (1u << 0)
#define HRX_QUEUE_ROLE_TRANSFER (1u << 1)
#define HRX_QUEUE_ROLE_HOST_CALL (1u << 2)
#define HRX_QUEUE_ROLE_PROFILING (1u << 4)
#define HRX_QUEUE_ROLE_ATOMIC (1u << 5)

typedef enum hrx_queue_placement_t {
  // Implementation-selected command storage, with no required locality.
  HRX_QUEUE_PLACEMENT_DEFAULT = 0,
  // Command storage local to the host.
  HRX_QUEUE_PLACEMENT_HOST_LOCAL = 1,
  // Command storage local to the execution device.
  HRX_QUEUE_PLACEMENT_DEVICE_LOCAL = 2,
} hrx_queue_placement_t;

typedef uint32_t hrx_queue_placement_capabilities_t;
#define HRX_QUEUE_PLACEMENT_CAPABILITY_HOST_LOCAL \
  (1u << HRX_QUEUE_PLACEMENT_HOST_LOCAL)
#define HRX_QUEUE_PLACEMENT_CAPABILITY_DEVICE_LOCAL \
  (1u << HRX_QUEUE_PLACEMENT_DEVICE_LOCAL)

typedef uint64_t hrx_queue_feature_flags_t;
#define HRX_QUEUE_FEATURE_NONE UINT64_C(0)
#define HRX_QUEUE_FEATURE_COOPERATIVE_DISPATCH (UINT64_C(1) << 0)

typedef struct hrx_queue_execution_resource_list_t {
  // Number of ordinals. Zero selects all resources in the family.
  size_t count;
  // Sorted, unique family-local resource ordinals; borrowed during acquisition.
  const uint32_t* ordinals;
} hrx_queue_execution_resource_list_t;

// Exact immutable queue properties. Zero initialization requests normal
// priority, implementation-selected placement, no features, and all resources.
// Placement affects queue command storage, not buffers or executables. An
// unsupported explicit request fails; acquisition never silently changes it.
typedef struct hrx_queue_params_t {
  // Exact scheduling priority; zero is normal, larger values are higher.
  int32_t priority;
  // Required command-storage locality, or DEFAULT for implementation policy.
  hrx_queue_placement_t placement;
  // Required specialized execution features.
  hrx_queue_feature_flags_t features;
  // Exact execution-resource selection. Storage is captured during acquisition.
  hrx_queue_execution_resource_list_t execution_resources;
} hrx_queue_params_t;

typedef uint32_t hrx_queue_acquire_flags_t;
#define HRX_QUEUE_ACQUIRE_FLAG_NONE UINT32_C(0)
// Waits only for already-released native queue generations to return family
// capacity. Live caller-owned queues still produce exact resource exhaustion.
#define HRX_QUEUE_ACQUIRE_FLAG_WAIT_FOR_RETIRING_CAPACITY (UINT32_C(1) << 0)

typedef struct hrx_queue_family_info_t {
  // Number of device-owned queues available through hrx_device_get_queue.
  uint32_t provisioned_queue_count;
  // Admission ceiling for simultaneously live queues in this family,
  // including provisioned and dynamically acquired queues. A greater value
  // than the provisioned count permits dynamic acquisition. This is not
  // remaining capacity or hardware residency; another required resource can
  // make an acquisition fail before the ceiling is reached.
  uint32_t maximum_queue_count;
  // Operations supported by queues in this family.
  hrx_queue_role_flags_t roles;
  // Supported explicit command-storage localities. DEFAULT is always valid.
  hrx_queue_placement_capabilities_t placements;
  // Specialized execution features available during acquisition.
  hrx_queue_feature_flags_t features;
  // Number of entries in priorities.
  size_t priority_count;
  // Sorted accepted priorities, borrowed for the device lifetime.
  const int32_t* priorities;
  // Number of family-local raw execution units.
  uint32_t execution_unit_count;
  // Number of independently selectable resources, addressed by ordinal.
  size_t execution_resource_count;
  // Number of resource constraint groups, addressed by ordinal.
  size_t execution_resource_group_count;
} hrx_queue_family_info_t;

typedef struct hrx_queue_execution_resource_info_t {
  // Constraint group containing this resource.
  uint32_t group_ordinal;
  // First family-local raw execution unit covered by this resource.
  uint32_t first_execution_unit_ordinal;
  // Number of raw execution units covered by this resource.
  uint32_t execution_unit_count;
} hrx_queue_execution_resource_info_t;

typedef struct hrx_queue_execution_resource_group_info_t {
  // Minimum number selected from this group in any nonempty resource list.
  uint32_t minimum_selected_resource_count;
} hrx_queue_execution_resource_group_info_t;

// Returns the immutable family count, or zero for NULL. Family and provisioned
// queue ordinals are stable for the lifetime of the device.
HRX_API size_t hrx_device_queue_family_count(hrx_device_t device);
HRX_API hrx_status_t
hrx_device_query_queue_family(hrx_device_t device, uint32_t family_ordinal,
                              hrx_queue_family_info_t* out_info);
HRX_API hrx_status_t hrx_device_query_queue_execution_resource(
    hrx_device_t device, uint32_t family_ordinal, uint32_t resource_ordinal,
    hrx_queue_execution_resource_info_t* out_info);
HRX_API hrx_status_t hrx_device_query_queue_execution_resource_group(
    hrx_device_t device, uint32_t family_ordinal, uint32_t group_ordinal,
    hrx_queue_execution_resource_group_info_t* out_info);

// Returns a borrowed provisioned queue, or NULL for invalid coordinates. The
// device owns this reference; retain it before passing it to an owning handle.
// Dynamically acquired queues are not added to the provisioned inventory.
HRX_API hrx_queue_t hrx_device_get_queue(hrx_device_t device,
                                         uint32_t family_ordinal,
                                         uint32_t queue_ordinal);

// Acquires one distinct queue with exactly the requested properties. NULL
// params is equivalent to zero initialization. There is no implicit sharing
// when native resources are exhausted and this call never waits for capacity
// released by an earlier queue generation. Release the returned owning
// reference.
HRX_API hrx_status_t hrx_queue_acquire(hrx_device_t device,
                                       uint32_t family_ordinal,
                                       const hrx_queue_params_t* params,
                                       hrx_queue_t* out_queue);
// Acquires one distinct queue with the same property contract as
// hrx_queue_acquire. WAIT_FOR_RETIRING_CAPACITY permits the call to wait only
// for a queue generation that has already been released but whose asynchronous
// native retirement still consumes family capacity. It neither waits for nor
// reclaims a live caller-owned queue.
HRX_API hrx_status_t hrx_queue_acquire_with_flags(
    hrx_device_t device, uint32_t family_ordinal,
    const hrx_queue_params_t* params, hrx_queue_acquire_flags_t flags,
    hrx_queue_t* out_queue);
HRX_API void hrx_queue_retain(hrx_queue_t queue);
HRX_API void hrx_queue_release(hrx_queue_t queue);

// Returns the borrowed parent device, or NULL for NULL.
HRX_API hrx_device_t hrx_queue_get_device(hrx_queue_t queue);
// Returns the family ordinal, or UINT32_MAX for NULL.
HRX_API uint32_t hrx_queue_get_family_ordinal(hrx_queue_t queue);
// Returns achieved properties. Resource ordinals are borrowed from the queue
// and remain valid while the caller holds a queue reference and its device.
HRX_API hrx_status_t hrx_queue_query_params(hrx_queue_t queue,
                                            hrx_queue_params_t* out_params);

//===----------------------------------------------------------------------===//
// Semaphores (timeline synchronization primitives)
//===----------------------------------------------------------------------===//

HRX_API hrx_status_t hrx_semaphore_create(hrx_device_t device,
                                          uint64_t initial_value,
                                          hrx_semaphore_t* semaphore);

HRX_API void hrx_semaphore_retain(hrx_semaphore_t semaphore);
HRX_API void hrx_semaphore_release(hrx_semaphore_t semaphore);

HRX_API hrx_status_t hrx_semaphore_query(hrx_semaphore_t semaphore,
                                         uint64_t* value);

// Waits for |value| with the explicit host observation policy |flags|.
// |timeout_ns| is relative: 0 polls and UINT64_MAX waits indefinitely.
// NONE uses blocking notifications; ACTIVE may use the calling CPU until
// completion or timeout. Device-worker policy is unaffected.
HRX_API hrx_status_t hrx_semaphore_wait(hrx_semaphore_t semaphore,
                                        uint64_t value, uint64_t timeout_ns,
                                        hrx_wait_flags_t flags);

HRX_API hrx_status_t hrx_semaphore_signal(hrx_semaphore_t semaphore,
                                          uint64_t value);

// Atomically captures final allocation releases already issued by this native
// source and publishes |signal| after their death frontiers and provider
// returns reach terminal completion. Allocations still retained at capture and
// releases issued later are excluded. Host-accessible sources use the same
// provider-completion contract as device-local sources.
//
// This operation never blocks and may publish inline. Synchronous rejection
// leaves the timeline untouched. After acceptance, native cleanup failure
// fails the timeline; semaphore failure is sticky, so a failed semaphore cannot
// carry an independent later capture. The caller keeps the HRX semaphore handle
// alive until the point is reached or failed and may wait with
// hrx_semaphore_wait(). Caches and suballocators reject the operation.
HRX_API hrx_status_t hrx_slab_pool_signal_releases(hrx_mem_pool_t source_pool,
                                                   hrx_timeline_point_t signal);

//===----------------------------------------------------------------------===//
// Streams (ordered batching on an explicit queue)
//
// Each stream owns a timeline and a pending batch. Streams may share a
// queue deliberately; dependencies between streams remain explicit, and queue
// sharing does not promise concurrent execution. Stream mutation requires
// external synchronization. Direct queue calls use their own completion point
// and join stream ordering through hrx_stream_wait_on(); only stream operations
// publish the stream-owned timeline.
//===----------------------------------------------------------------------===//

// Retains |queue| and its parent device for the stream's lifetime. Creation
// acquires no native queue. A potentially blocking wait can reserve an
// independent queue matching the primary. Ordinary operations
// then use that lane until its canonical tail is observed complete. Explicitly
// compatible alternate-queue operations remain ordered on the same timeline
// and extend the tail that reserves the lane.
HRX_API hrx_status_t hrx_stream_create(hrx_queue_t queue, uint32_t flags,
                                       hrx_stream_t* out_stream);

HRX_API void hrx_stream_retain(hrx_stream_t stream);
// Final release flushes and joins the last accepted stream point before
// releasing its queue. Failures go to the configured device event sink.
HRX_API void hrx_stream_release(hrx_stream_t stream);

// Borrows the stream's immutable primary queue. Returns NULL for a NULL
// stream. Use hrx_stream_queue_follow() to respect independent waits.
HRX_API hrx_queue_t hrx_stream_get_queue(hrx_stream_t stream);

typedef enum hrx_stream_queue_mode_t {
  // Follow the stream's independent queue while reserved, else its primary.
  HRX_STREAM_QUEUE_FOLLOW = 0,
  // Use the specified queue even when the stream has reserved another.
  HRX_STREAM_QUEUE_EXACT = 1,
  // Use the specified queue unless the stream needs its independent queue.
  HRX_STREAM_QUEUE_PREFER = 2,
} hrx_stream_queue_mode_t;

// Placement of one immediate submission. A zero-initialized selection follows
// the stream. All modes order the operation on the same stream timeline and
// leave the primary unchanged. Exact placement makes the caller responsible
// for progress: a shared queue must remain able to run producers of its waits.
typedef struct hrx_stream_queue_selection_t {
  // How to honor the stream's independent queue reservation.
  hrx_stream_queue_mode_t mode;
  // Borrowed through submission. NULL for FOLLOW, required otherwise.
  hrx_queue_t queue;
} hrx_stream_queue_selection_t;

static inline hrx_stream_queue_selection_t hrx_stream_queue_follow(void) {
  hrx_stream_queue_selection_t selection = {HRX_STREAM_QUEUE_FOLLOW, NULL};
  return selection;
}

static inline hrx_stream_queue_selection_t hrx_stream_queue_exact(
    hrx_queue_t queue) {
  hrx_stream_queue_selection_t selection = {HRX_STREAM_QUEUE_EXACT, queue};
  return selection;
}

static inline hrx_stream_queue_selection_t hrx_stream_queue_prefer(
    hrx_queue_t queue) {
  hrx_stream_queue_selection_t selection = {HRX_STREAM_QUEUE_PREFER, queue};
  return selection;
}

// Flushes pending work and waits for the stream to complete using |flags|.
// The observation policy applies only to this host wait.
// When HRX_PROFILE_FILE is enabled, also drains completed device profile
// records to the capture file. This does not wait for unrelated streams.
HRX_API hrx_status_t hrx_stream_synchronize(hrx_stream_t stream,
                                            hrx_wait_flags_t flags);

// Waits for the stream's current timeline position without flushing pending
// work. Use hrx_stream_synchronize() to flush and then wait. |flags| selects
// the observation policy for this host wait, independently of device workers.
// Also drains completed profile records when HRX_PROFILE_FILE is enabled.
HRX_API hrx_status_t hrx_stream_wait(hrx_stream_t stream,
                                     hrx_wait_flags_t flags);

HRX_API hrx_status_t hrx_stream_query(hrx_stream_t stream, bool* complete);

// Submits and consumes the pending batch. Queue rejection leaves the stream
// reusable at its preceding point. If publication fails after acceptance,
// the stream becomes terminal. Its last point still tracks device completion.
// Blocking waits drain that point before returning the error.
HRX_API hrx_status_t hrx_stream_flush(hrx_stream_t stream);

// Borrows the stream-owned timeline for observation. Callers must not signal
// or fail it; out-of-band work uses its own semaphore and hrx_stream_wait_on().
HRX_API hrx_status_t hrx_stream_get_semaphore(hrx_stream_t stream,
                                              hrx_semaphore_t* semaphore);

// Returns the device that owns this stream. The returned pointer is borrowed
// and remains valid while |stream| is retained. Call hrx_device_retain() if a
// longer-lived reference is needed.
HRX_API hrx_status_t hrx_stream_get_device(hrx_stream_t stream,
                                           hrx_device_t* device);

// Returns the last accepted stream point. The semaphore is borrowed and is
// valid while |stream| is retained; retain it to keep the point independently.
HRX_API hrx_status_t hrx_stream_get_timeline_position(
    hrx_stream_t stream, hrx_timeline_point_t* position);

// Flushes pending work and advances the stream after every supplied point with
// one accepted queue dependency. Duplicate semaphores are joined at their
// greatest value. The point storage and semaphore handles are borrowed through
// the call; the accepted queue operation retains its native dependencies.
HRX_API hrx_status_t hrx_stream_wait_on_many(
    hrx_stream_t stream, const hrx_timeline_point_t* positions,
    size_t position_count);

HRX_API hrx_status_t hrx_stream_wait_on(hrx_stream_t stream,
                                        hrx_timeline_point_t position);

//===----------------------------------------------------------------------===//
// Buffer
//===----------------------------------------------------------------------===//

// Allocates on the stream's queue after its preceding work. This convenience
// call waits for backing to become available before returning the buffer.
// Failure to obtain backing after queue acceptance is terminal for the stream
// and propagates to work waiting on its timeline. Callers can allocate
// independently of any stream with hrx_mem_pool_allocate_buffer().
HRX_API hrx_status_t hrx_buffer_allocate(hrx_stream_t stream, size_t size,
                                         hrx_memory_type_t mem_type,
                                         hrx_buffer_usage_t usage,
                                         hrx_buffer_t* buffer);

//===----------------------------------------------------------------------===//
// Synchronous data transfer
//
// These execute on the supplied transfer-capable queue and block until that
// transfer completes. They do not join any stream's timeline. For async
// transfers, use stream operations (hrx_stream_copy_buffer_linear, etc).
//===----------------------------------------------------------------------===//

HRX_API hrx_status_t hrx_synchronous_h2d(hrx_queue_t queue,
                                         const void* host_src, hrx_buffer_t dst,
                                         size_t dst_offset,
                                         const hrx_transfer_region_t* region);

HRX_API hrx_status_t hrx_synchronous_d2h(hrx_queue_t queue, hrx_buffer_t src,
                                         size_t src_offset, void* host_dst,
                                         const hrx_transfer_region_t* region);

HRX_API hrx_status_t hrx_synchronous_h2d_linear(hrx_queue_t queue,
                                                const void* host_src,
                                                hrx_buffer_t dst,
                                                size_t dst_offset, size_t size);

HRX_API hrx_status_t hrx_synchronous_d2h_linear(hrx_queue_t queue,
                                                hrx_buffer_t src,
                                                size_t src_offset,
                                                void* host_dst, size_t size);

//===----------------------------------------------------------------------===//
// Execution and memory barriers
//===----------------------------------------------------------------------===//

// Concrete logical buffer range; the buffer owner remains live through use.
typedef struct hrx_buffer_ref_t {
  // Borrowed buffer handle.
  hrx_buffer_t buffer;
  // First byte relative to the buffer.
  size_t offset;
  // Accessible byte count from offset; geometry may leave padding untouched.
  size_t length;
} hrx_buffer_ref_t;

typedef uint32_t hrx_execution_stage_t;
#define HRX_EXECUTION_STAGE_COMMAND_ISSUE (1u << 0)
#define HRX_EXECUTION_STAGE_COMMAND_PROCESS (1u << 1)
#define HRX_EXECUTION_STAGE_DISPATCH (1u << 2)
#define HRX_EXECUTION_STAGE_TRANSFER (1u << 3)
#define HRX_EXECUTION_STAGE_COMMAND_RETIRE (1u << 4)
#define HRX_EXECUTION_STAGE_HOST (1u << 5)
#define HRX_EXECUTION_STAGE_ATOMIC (1u << 6)

typedef uint32_t hrx_access_scope_t;
#define HRX_ACCESS_SCOPE_INDIRECT_COMMAND_READ (1u << 0)
#define HRX_ACCESS_SCOPE_CONSTANT_READ (1u << 1)
#define HRX_ACCESS_SCOPE_DISPATCH_READ (1u << 2)
#define HRX_ACCESS_SCOPE_DISPATCH_WRITE (1u << 3)
#define HRX_ACCESS_SCOPE_TRANSFER_READ (1u << 4)
#define HRX_ACCESS_SCOPE_TRANSFER_WRITE (1u << 5)
#define HRX_ACCESS_SCOPE_HOST_READ (1u << 6)
#define HRX_ACCESS_SCOPE_HOST_WRITE (1u << 7)
#define HRX_ACCESS_SCOPE_MEMORY_READ (1u << 8)
#define HRX_ACCESS_SCOPE_MEMORY_WRITE (1u << 9)
#define HRX_ACCESS_SCOPE_ATOMIC_READ (1u << 10)
#define HRX_ACCESS_SCOPE_ATOMIC_WRITE (1u << 11)

// Explicit minimum system visibility, independent of prepared pool queries.
typedef uint64_t hrx_barrier_flags_t;
#define HRX_BARRIER_FLAG_NONE UINT64_C(0)
#define HRX_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE (UINT64_C(1) << 0)
#define HRX_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE (UINT64_C(1) << 1)

typedef struct hrx_memory_barrier_t {
  // Earlier accesses included in the dependency.
  hrx_access_scope_t source_scope;
  // Later accesses included in the dependency.
  hrx_access_scope_t target_scope;
} hrx_memory_barrier_t;

typedef struct hrx_buffer_barrier_t {
  // Earlier accesses to the logical range.
  hrx_access_scope_t source_scope;
  // Later accesses to the logical range.
  hrx_access_scope_t target_scope;
  // Concrete range retained under the enclosing operation's resource policy.
  hrx_buffer_ref_t buffer_ref;
  // Borrowed prepared resource actions, or NULL for a local access dependency.
  const hrx_memory_transition_recipe_t* recipe;
} hrx_buffer_barrier_t;

// One local dependency. Prepared effects can be combined across buffers at
// this boundary; required resource recipes accompany their concrete ranges.
// An empty effect does not remove stage/access ordering. Program-only effects
// cannot execute on a queue, and host actions require a family supporting them.
typedef struct hrx_barrier_t {
  // Earlier local stages; zero contributes no source execution dependency.
  hrx_execution_stage_t source_stage_mask;
  // Later local stages; zero contributes no target execution dependency.
  hrx_execution_stage_t target_stage_mask;
  // Explicit minimum global cache semantics.
  hrx_barrier_flags_t flags;
  // Combined prepared local visibility actions.
  hrx_memory_effects_t effects;
  // Number of global access dependencies.
  size_t memory_barrier_count;
  // Borrowed global access dependencies, captured during the call.
  const hrx_memory_barrier_t* memory_barriers;
  // Number of ranged access dependencies.
  size_t buffer_barrier_count;
  // Borrowed ranges and recipes, captured during the call.
  const hrx_buffer_barrier_t* buffer_barriers;
} hrx_barrier_t;

typedef struct hrx_barrier_list_t {
  // Number of records. Zero explicitly requests no extra payload barriers.
  size_t count;
  // Borrowed records; may be NULL when count is zero.
  const hrx_barrier_t* values;
} hrx_barrier_list_t;

// Waits -> before barriers -> operation -> after barriers -> signals.
// A NULL wrapper or boundary retains conservative system visibility. A supplied
// list replaces that boundary's defaults; an empty list requests no extra
// payload barriers. Mandatory native control publication stays intact.
// Barriers do not establish dependencies between submissions, publish unrelated
// host mappings, or make an unsupported topology relationship usable.
typedef struct hrx_queue_barriers_t {
  // After waits and before the operation; NULL retains safe defaults.
  const hrx_barrier_list_t* before;
  // After the complete operation and before signals; NULL retains defaults.
  const hrx_barrier_list_t* after;
} hrx_queue_barriers_t;

// Borrows an immutable system acquire at command issue and system release at
// retirement. Stream recordings and the HIP binding use these boundaries.
// Copy the pair to replace either boundary independently.
HRX_API const hrx_queue_barriers_t* hrx_queue_barriers_system_acquire_release(
    void);

//===----------------------------------------------------------------------===//
// Stream operations (batched via pending command buffer)
//===----------------------------------------------------------------------===//

// Captures the pattern and geometry before return; fills only useful bytes.
HRX_API hrx_status_t hrx_stream_fill_buffer(hrx_stream_t stream,
                                            hrx_buffer_t buffer, size_t offset,
                                            const void* pattern,
                                            size_t pattern_size,
                                            const hrx_fill_region_t* region);

// Captures geometry before return; buffer contents are consumed at execution.
HRX_API hrx_status_t hrx_stream_copy_buffer(
    hrx_stream_t stream, hrx_buffer_t src, size_t src_offset, hrx_buffer_t dst,
    size_t dst_offset, const hrx_transfer_region_t* region);

// Captures useful host bytes before return. |host_data_size| bounds the entire
// source window, including padding. Updates fitting command storage join the
// pending batch; larger updates use one canonical direct stream transition.
HRX_API hrx_status_t hrx_stream_update_buffer(
    hrx_stream_t stream, const void* host_data, size_t host_data_size,
    hrx_buffer_t dst, size_t dst_offset, const hrx_transfer_region_t* region);

HRX_API hrx_status_t hrx_stream_fill_buffer_linear(hrx_stream_t stream,
                                                   hrx_buffer_t buffer,
                                                   size_t offset, size_t size,
                                                   const void* pattern,
                                                   size_t pattern_size);

HRX_API hrx_status_t hrx_stream_copy_buffer_linear(
    hrx_stream_t stream, hrx_buffer_t src, size_t src_offset, hrx_buffer_t dst,
    size_t dst_offset, size_t size);

HRX_API hrx_status_t hrx_stream_update_buffer_linear(hrx_stream_t stream,
                                                     const void* host_data,
                                                     size_t host_data_size,
                                                     hrx_buffer_t dst,
                                                     size_t dst_offset);

//===----------------------------------------------------------------------===//
// Direct queue operations
//
// Every operation executes on the exact supplied queue. Wait/signal lists
// establish dependencies; submission order alone does not. These calls do not
// join any stream timeline, select another queue, or implicitly flush a stream.
//===----------------------------------------------------------------------===//

// Allocates the entire batch from the explicit pool after waits, without a
// host join. At least one signal is required. Returned handles retain their
// group and borrow |pool|, which the caller keeps alive until all allocations,
// buffer handles, and uses have retired. Addresses and contents become usable
// at the allocation signal. Record dependent work with those prerequisites,
// and wait before host address/mapping access. Synchronous failure schedules
// nothing and clears all output handles; asynchronous failure fails signals.
HRX_API hrx_status_t hrx_queue_alloca(
    hrx_queue_t queue, const hrx_semaphore_list_t* waits,
    const hrx_semaphore_list_t* signals, hrx_mem_pool_t pool,
    size_t request_count, const hrx_pool_reservation_request_t* requests,
    hrx_buffer_t* out_buffers);

// Ends the allocation epochs for roots from one pool after waits. Signals
// include target-visible release and return to the pool with causal history.
// Handles are borrowed and not consumed. Synchronous failure leaves every
// epoch live. The caller retains owners until the operation is terminal.
HRX_API hrx_status_t hrx_queue_dealloca(hrx_queue_t queue,
                                        const hrx_semaphore_list_t* waits,
                                        const hrx_semaphore_list_t* signals,
                                        size_t buffer_count,
                                        const hrx_buffer_t* buffers);

// Enqueues one transaction. Operations are unordered siblings. Overlapping
// useful bytes may only be read. Zero operations or all empty regions still
// order waits, barriers, and signals. Rejection schedules none of the batch.
//
// Waits order buffer accesses. Host ranges of nonempty uploads and downloads
// are borrowed from the start of the call and require at least one signal.
// Successful completion of the batch retires all borrows, including download
// writes. Independently failing a semaphore does not establish retirement.
HRX_API hrx_status_t
hrx_queue_transfer(hrx_queue_t queue, const hrx_semaphore_list_t* waits,
                   const hrx_semaphore_list_t* signals, size_t operation_count,
                   const hrx_transfer_operation_t* operations,
                   const hrx_queue_barriers_t* barriers);

// Submits pending work, then one hrx_queue_transfer transaction with the
// stream's predecessor and next signal. Following events cover the batch.
// An alternate must match the device and priority and support transfers. Queues
// in the primary family preserve its execution parameters. A different
// transfer family has its own placement, features, and execution resources.
// Every buffer must be accessible to the effective queue family.
//
// Invalid transfer handles and ranges leave pending work intact. Backend
// rejection can leave an earlier batch submitted and consumes no point for
// this batch.
// A publication failure after acceptance preserves the point, makes the
// stream terminal, and joins accepted host borrows before returning.
HRX_API hrx_status_t hrx_stream_submit_transfer(
    hrx_stream_t stream, hrx_stream_queue_selection_t selection,
    size_t operation_count, const hrx_transfer_operation_t* operations,
    const hrx_queue_barriers_t* barriers);

HRX_API hrx_status_t hrx_queue_fill(
    hrx_queue_t queue, const hrx_semaphore_list_t* wait_semaphores,
    const hrx_semaphore_list_t* signal_semaphores, hrx_buffer_t buffer,
    size_t offset, const void* pattern, size_t pattern_size,
    const hrx_fill_region_t* region, const hrx_queue_barriers_t* barriers);

HRX_API hrx_status_t hrx_queue_copy(
    hrx_queue_t queue, const hrx_semaphore_list_t* wait_semaphores,
    const hrx_semaphore_list_t* signal_semaphores, hrx_buffer_t src,
    size_t src_offset, hrx_buffer_t dst, size_t dst_offset,
    const hrx_transfer_region_t* region, const hrx_queue_barriers_t* barriers);

HRX_API hrx_status_t hrx_queue_fill_linear(
    hrx_queue_t queue, const hrx_semaphore_list_t* wait_semaphores,
    const hrx_semaphore_list_t* signal_semaphores, hrx_buffer_t buffer,
    size_t offset, size_t size, const void* pattern, size_t pattern_size,
    const hrx_queue_barriers_t* barriers);

HRX_API hrx_status_t hrx_queue_copy_linear(
    hrx_queue_t queue, const hrx_semaphore_list_t* wait_semaphores,
    const hrx_semaphore_list_t* signal_semaphores, hrx_buffer_t src,
    size_t src_offset, hrx_buffer_t dst, size_t dst_offset, size_t size,
    const hrx_queue_barriers_t* barriers);

HRX_API hrx_status_t hrx_queue_barrier(
    hrx_queue_t queue, const hrx_semaphore_list_t* wait_semaphores,
    const hrx_semaphore_list_t* signal_semaphores,
    const hrx_queue_barriers_t* barriers);

// Workgroup geometry for a kernel launch. Any fixed subgroup size is a
// property of the selected executable export.
typedef struct hrx_dispatch_config_t {
  // Number of workgroups along each grid axis (X, Y, Z).
  // Ignored when |workitem_count| selects an exact workitem extent.
  uint32_t workgroup_count[3];
  // Number of workitems along each workgroup axis (X, Y, Z).
  uint32_t workgroup_size[3];
  // Exact workitem extent along each grid axis (X, Y, Z). Leave all three
  // dimensions zero to use |workgroup_count|; otherwise every dimension must
  // be nonzero and the final workgroup may be only partially populated.
  uint32_t workitem_count[3];
  // Additional dynamically sized workgroup-local storage in bytes. This is
  // added to any fixed workgroup-local storage declared by the executable.
  uint32_t dynamic_workgroup_local_memory_bytes;
} hrx_dispatch_config_t;

// Exact launch configuration used to query concurrent queue residency.
typedef struct hrx_dispatch_concurrency_params_t {
  // Exact non-zero workgroup dimensions being queried.
  uint32_t workgroup_size[3];
  // Additional workgroup-local storage required per workgroup, in bytes.
  uint32_t dynamic_workgroup_local_memory_bytes;
} hrx_dispatch_concurrency_params_t;

// Concurrent residency available to one dispatch on an exact queue.
typedef struct hrx_dispatch_concurrency_t {
  // Number of homogeneous scheduling domains available to the dispatch.
  uint32_t scheduling_domain_count;
  // Maximum concurrently resident workgroups in each scheduling domain.
  // May be zero when the configuration is valid but cannot become resident.
  uint32_t maximum_concurrent_workgroup_count_per_domain;
} hrx_dispatch_concurrency_t;

// Synchronously queries architectural concurrency for one loaded export on an
// exact queue. The query enqueues no work, reserves no resources, and does not
// account for other work executing concurrently. Scheduling domains have no
// stable identity and cannot be selected by callers. |out_concurrency| is
// unchanged on failure.
HRX_API hrx_status_t hrx_queue_query_dispatch_concurrency(
    hrx_queue_t queue, hrx_executable_t executable, uint32_t export_ordinal,
    const hrx_dispatch_concurrency_params_t* params,
    hrx_dispatch_concurrency_t* out_concurrency);

// Enqueues a kernel using the argument layout selected by hrx_dispatch_flags_t.
// The constant bytes and binding list are captured before return.
//
// With HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS on the native AMD GPU driver,
// |constants_size| must be at least the largest `.offset + .size` among the
// explicit arguments in the code object (zero if there are none). This
// length check cannot detect misplaced arguments. The host buffer needs no
// special alignment or trailing padding. HRX aligns its own storage, preserves
// supplied padding, zeroes the omitted tail, and writes runtime-owned hidden
// arguments even if their bytes were supplied. Bytes beyond
// `.kernarg_segment_size` are ignored.
HRX_API hrx_status_t hrx_queue_dispatch(
    hrx_queue_t queue, const hrx_semaphore_list_t* wait_semaphores,
    const hrx_semaphore_list_t* signal_semaphores, hrx_executable_t executable,
    uint32_t export_ordinal, const hrx_dispatch_config_t* config,
    const void* constants, size_t constants_size,
    const hrx_buffer_ref_t* bindings, size_t binding_count,
    const hrx_queue_barriers_t* barriers, uint32_t flags);

// Records a stream dispatch with the argument and lifetime rules of
// hrx_queue_dispatch().
HRX_API hrx_status_t hrx_stream_dispatch(
    hrx_stream_t stream, hrx_executable_t executable, uint32_t export_ordinal,
    const hrx_dispatch_config_t* config, const void* constants,
    size_t constants_size, const hrx_buffer_ref_t* bindings,
    size_t binding_count, uint32_t flags);

// Submits pending work, then one direct dispatch on the stream timeline.
// Arguments and barriers have the same meaning as in hrx_queue_dispatch().
// A supplied queue must match the primary's device, family, priority, ring
// placement, and execution resources, and support all its features. The
// effective queue must satisfy the dispatch even when PREFER follows an
// independent queue. Use EXACT for features unique to an alternate.
HRX_API hrx_status_t hrx_stream_submit_dispatch(
    hrx_stream_t stream, hrx_stream_queue_selection_t selection,
    hrx_executable_t executable, uint32_t export_ordinal,
    const hrx_dispatch_config_t* config, const void* constants,
    size_t constants_size, const hrx_buffer_ref_t* bindings,
    size_t binding_count, const hrx_queue_barriers_t* barriers, uint32_t flags);

// Host callback in queue execution order.
typedef hrx_status_t (*hrx_host_call_fn_t)(void* user_data);

HRX_API hrx_status_t hrx_queue_host_call(
    hrx_queue_t queue, const hrx_semaphore_list_t* wait_semaphores,
    const hrx_semaphore_list_t* signal_semaphores, hrx_host_call_fn_t callback,
    void* user_data);

// Adds a local dependency to the pending batch without submitting or waiting.
// NULL requests a full local read/write dependency. Explicit descriptors and
// their borrowed ranges and recipes are captured during the call.
HRX_API hrx_status_t hrx_stream_barrier(hrx_stream_t stream,
                                        const hrx_barrier_t* barrier);

// Ends the batch with |barrier| and submits it on the stream timeline. With
// earlier recorded commands the barrier travels in their submission. On an
// empty batch it is a direct queue operation. NULL requests the same full
// local read/write dependency as hrx_stream_barrier. Descriptor storage is
// borrowed through this call. Use hrx_stream_wait to observe completion.
HRX_API hrx_status_t hrx_stream_flush_with_barrier(
    hrx_stream_t stream, const hrx_barrier_t* barrier);

//===----------------------------------------------------------------------===//
// Direct executables
//
// Load native executable packages and inspect export metadata for direct
// dispatch. Loading is bound to the exact queue family and device target
// selected by the caller.
//===----------------------------------------------------------------------===//

// Selects the unique target of an accepted kind for |queue|'s physical-device
// set. The target and key are borrowed from the queue's device. No match
// returns HRX_STATUS_NOT_FOUND and equal-ranked matches return
// HRX_STATUS_FAILED_PRECONDITION.
HRX_API hrx_status_t hrx_queue_select_executable_target(
    hrx_queue_t queue, hrx_string_view_t family,
    hrx_executable_target_kind_flags_t kind_flags,
    hrx_executable_target_info_t* out_info);

// Loads one executable for an exact target selected from |queue|'s device.
// |target| must remain live through the call and must cover the queue family's
// physical-device affinity. The executable data and options are captured before
// return.
HRX_API hrx_status_t
hrx_executable_load_data(hrx_queue_t queue, hrx_executable_target_t target,
                         hrx_const_byte_span_t executable_data,
                         const hrx_executable_load_options_t* options,
                         hrx_executable_t* out_executable);

HRX_API void hrx_executable_retain(hrx_executable_t executable);
HRX_API void hrx_executable_release(hrx_executable_t executable);

HRX_API hrx_status_t hrx_executable_export_count(hrx_executable_t executable,
                                                 size_t* count);

// Returns immutable metadata borrowed until final |executable| release.
HRX_API hrx_status_t
hrx_executable_export_info(hrx_executable_t executable, uint32_t export_ordinal,
                           const hrx_executable_export_info_t** out_info);

HRX_API hrx_status_t hrx_executable_lookup_export_by_name(
    hrx_executable_t executable, const char* name, uint32_t* export_ordinal);

// Resolves one executable global and returns an owning HRX buffer reference.
// When no global matches, |out_found| is false, |out_info| is zeroed, and
// |out_buffer| is NULL. The caller releases a returned buffer normally.
HRX_API hrx_status_t hrx_executable_try_lookup_global(
    hrx_executable_t executable, hrx_string_view_t name, bool* out_found,
    hrx_executable_global_info_t* out_info, hrx_buffer_t* out_buffer);

//===----------------------------------------------------------------------===//
// Fences
//===----------------------------------------------------------------------===//

// Creates a fence holding up to |capacity| unique timeline semaphores. Inserted
// semaphores and their device groups remain alive until the fence is released.
// Mutation requires exclusive access and no outstanding use of the fence.
HRX_API hrx_status_t hrx_fence_create(size_t capacity, hrx_fence_t* fence);

HRX_API hrx_status_t hrx_fence_create_at(hrx_semaphore_t semaphore,
                                         uint64_t value, hrx_fence_t* fence);

HRX_API void hrx_fence_retain(hrx_fence_t fence);
HRX_API void hrx_fence_release(hrx_fence_t fence);

HRX_API hrx_status_t hrx_fence_insert(hrx_fence_t fence,
                                      hrx_semaphore_t semaphore,
                                      uint64_t value);

// Inserts each timepoint from |from_fence|, retaining its owner independently.
// If capacity is exceeded, timepoints inserted before the failure remain.
HRX_API hrx_status_t hrx_fence_extend(hrx_fence_t into_fence,
                                      hrx_fence_t from_fence);

HRX_API hrx_status_t hrx_fence_signal(hrx_fence_t fence);

// Waits for every point in |fence| with host observation policy |flags|.
// |timeout_ns| is relative: 0 polls and UINT64_MAX waits indefinitely.
// One timeout covers the entire fence, including points on different devices.
HRX_API hrx_status_t hrx_fence_wait(hrx_fence_t fence, uint64_t timeout_ns,
                                    hrx_wait_flags_t flags);

//===----------------------------------------------------------------------===//
// Buffer views
//===----------------------------------------------------------------------===//

typedef uint32_t hrx_element_type_t;
#define HRX_ELEMENT_TYPE_NONE 0x00000000u
#define HRX_ELEMENT_TYPE_OPAQUE_8 0x00000008u
#define HRX_ELEMENT_TYPE_BOOL_8 0x13000008u
#define HRX_ELEMENT_TYPE_INT_16 0x10000010u
#define HRX_ELEMENT_TYPE_UINT_8 0x12000008u
#define HRX_ELEMENT_TYPE_INT_32 0x10000020u
#define HRX_ELEMENT_TYPE_INT_64 0x10000040u
#define HRX_ELEMENT_TYPE_SINT_8 0x11000008u
#define HRX_ELEMENT_TYPE_SINT_16 0x11000010u
#define HRX_ELEMENT_TYPE_SINT_32 0x11000020u
#define HRX_ELEMENT_TYPE_SINT_64 0x11000040u
#define HRX_ELEMENT_TYPE_FLOAT_16 0x21000010u
#define HRX_ELEMENT_TYPE_FLOAT_32 0x21000020u
#define HRX_ELEMENT_TYPE_FLOAT_64 0x21000040u
#define HRX_ELEMENT_TYPE_BFLOAT_16 0x22000010u

typedef uint32_t hrx_encoding_type_t;
#define HRX_ENCODING_TYPE_OPAQUE 0u
#define HRX_ENCODING_TYPE_DENSE_ROW_MAJOR 1u

// Creates shape and encoding metadata retaining |buffer|. The caller may
// release its buffer reference after creating the view, but must keep the
// allocation pool alive and order uses before any explicit deallocation.
HRX_API hrx_status_t hrx_buffer_view_create(hrx_buffer_t buffer,
                                            size_t shape_rank,
                                            const int64_t* shape,
                                            hrx_element_type_t element_type,
                                            hrx_encoding_type_t encoding_type,
                                            hrx_buffer_view_t* buffer_view);

HRX_API void hrx_buffer_view_retain(hrx_buffer_view_t buffer_view);

HRX_API void hrx_buffer_view_release(hrx_buffer_view_t buffer_view);

HRX_API hrx_status_t hrx_buffer_view_rank(hrx_buffer_view_t buffer_view,
                                          size_t* rank);

HRX_API hrx_status_t hrx_buffer_view_dim(hrx_buffer_view_t buffer_view,
                                         size_t dim, int64_t* value);

typedef uint64_t hrx_queue_map_flags_t;
#define HRX_QUEUE_MAP_FLAG_NONE 0ull
#define HRX_QUEUE_MAP_FLAG_BORROW_BUFFERS (1ull << 0)

// Submits the entire descriptor vector with the supplied dependencies. Arrays
// are captured before returning. Native changes complete before signals become
// satisfied; queue submission order alone does not establish ordering. An empty
// batch is a dependency edge. Backing must remain live while installed; both
// prior and desired backing remain live through terminal completion. Each edit
// covers one homogeneous prior-source and desired-source range. The caller
// splits edits at its existing source boundaries; HRX keeps no mapping ledger.
// BORROW_BUFFERS also omits the optional HAL wrapper retention through
// completion. Captured target references keep their address range live; neither
// mode retains backing after completion or extends an ended allocation epoch.
HRX_API hrx_status_t hrx_queue_map(
    hrx_queue_t queue, const hrx_semaphore_list_t* wait_semaphores,
    const hrx_semaphore_list_t* signal_semaphores, size_t mapping_count,
    const hrx_memory_mapping_t* mappings, hrx_queue_map_flags_t flags);

// Events (stream synchronization points)
//===----------------------------------------------------------------------===//

typedef enum hrx_event_flags_t {
  HRX_EVENT_FLAG_NONE = 0,
  HRX_EVENT_FLAG_DISABLE_TIMING = 1 << 1,
  HRX_EVENT_FLAG_INTERPROCESS = 1 << 2,
} hrx_event_flags_t;

HRX_API hrx_status_t hrx_event_create(hrx_device_t device,
                                      hrx_event_flags_t flags,
                                      hrx_event_t* out_event);
HRX_API void hrx_event_retain(hrx_event_t event);
HRX_API void hrx_event_release(hrx_event_t event);
// Records the completion point after prior work in |stream|. Re-recording
// replaces the point observed by future queries and waits; already-enqueued
// waits keep their original point. Recording alone does not order this stream
// after earlier recordings on other streams; use hrx_stream_wait_event for
// that dependency. Untimed records add no queue operation beyond submitting
// pending stream commands. The event retains its point independently of the
// stream's lifetime; mutation requires external serialization. Rejection before
// acceptance preserves the prior point. Publication failure after acceptance
// preserves the accepted point.
// Timing-enabled records enqueue a timestamp on the recording stream's queue.
// A queue family without a timestamp clock rejects timed recording; disable
// timing for synchronization-only events on such queues.
HRX_API hrx_status_t hrx_event_record(hrx_event_t event, hrx_stream_t stream);
HRX_API hrx_status_t hrx_event_query(hrx_event_t event, bool* complete);
// Waits for the recorded event using host observation policy |flags| and drains
// completed device profile records when HRX_PROFILE_FILE is enabled, without
// waiting for unrelated streams. Unrecorded events are already complete.
HRX_API hrx_status_t hrx_event_synchronize(hrx_event_t event,
                                           hrx_wait_flags_t flags);
// Measures the signed interval between completed queue timestamps. Both events
// must have timing enabled and be recorded in the same queue family. Reversing
// their execution order yields a negative interval. The result uses the clock's
// shortest signed modular difference, so intervals must be less than half its
// wrap period. Returns UNAVAILABLE while either record is pending and leaves
// |ms| unchanged on any failure.
HRX_API hrx_status_t hrx_event_elapsed_time(hrx_event_t start, hrx_event_t stop,
                                            float* ms);
HRX_API hrx_status_t hrx_stream_wait_event(hrx_stream_t stream,
                                           hrx_event_t event);

//===----------------------------------------------------------------------===//
// Device memory/peer info
//===----------------------------------------------------------------------===//

HRX_API hrx_status_t hrx_device_memory_info(hrx_device_t device,
                                            size_t* free_bytes,
                                            size_t* total_bytes);
HRX_API hrx_status_t hrx_device_can_access_peer(hrx_device_t device_a,
                                                hrx_device_t device_b,
                                                bool* can_access);

//===----------------------------------------------------------------------===//
// Host memory registration / buffer lookup
//===----------------------------------------------------------------------===//

HRX_API hrx_status_t hrx_host_memory_register(hrx_device_t device,
                                              void* host_ptr, size_t size,
                                              uint32_t flags);
HRX_API hrx_status_t hrx_host_memory_unregister(hrx_device_t device,
                                                void* host_ptr);
// Returns a borrowed buffer and byte offset for a registered address. The
// caller must keep the registration live during lookup and retain the returned
// buffer explicitly if its metadata must survive unregistering the address.
HRX_API hrx_status_t hrx_buffer_lookup(hrx_device_t device,
                                       const void* device_ptr,
                                       hrx_buffer_t* buffer, size_t* offset);

//===----------------------------------------------------------------------===//
// Async host/device transfers
//===----------------------------------------------------------------------===//

// Enqueues useful host bytes after prior stream work. |host_src| remains live
// and unmodified through completion; the geometry is captured before return.
HRX_API hrx_status_t hrx_stream_copy_h2d(hrx_stream_t stream,
                                         const void* host_src, hrx_buffer_t dst,
                                         size_t dst_offset,
                                         const hrx_transfer_region_t* region);

// Enqueues a download after prior stream work. |host_dst| remains live and
// inaccessible through completion; padding remains unchanged. The geometry is
// captured before return, and completion includes the host writes.
HRX_API hrx_status_t hrx_stream_copy_d2h(hrx_stream_t stream, hrx_buffer_t src,
                                         size_t src_offset, void* host_dst,
                                         const hrx_transfer_region_t* region);

// Enqueues a host-to-device transfer after prior work in |stream|. |host_src|
// remains live and unmodified until the stream reaches the transfer's timeline
// point. The stream must be non-NULL. For a blocking transfer on an explicit
// queue, use hrx_synchronous_h2d_linear.
HRX_API hrx_status_t hrx_stream_copy_h2d_linear(hrx_stream_t stream,
                                                const void* host_src,
                                                hrx_buffer_t dst,
                                                size_t dst_offset, size_t size);

// Enqueues a device-to-host transfer after prior work in |stream|. |host_dst|
// remains live and inaccessible until the stream reaches the transfer's
// timeline point. The stream must be non-NULL. For a blocking transfer on an
// explicit queue, use hrx_synchronous_d2h_linear.
HRX_API hrx_status_t hrx_stream_copy_d2h_linear(hrx_stream_t stream,
                                                hrx_buffer_t src,
                                                size_t src_offset,
                                                void* host_dst, size_t size);

//===----------------------------------------------------------------------===//
// Graphs (CUDA/HIP-style execution graphs)
//===----------------------------------------------------------------------===//

typedef enum hrx_graph_node_type_t {
  HRX_GRAPH_NODE_EMPTY = 0,
  HRX_GRAPH_NODE_KERNEL = 1,
  HRX_GRAPH_NODE_MEMCPY = 2,
  HRX_GRAPH_NODE_MEMSET = 3,
  HRX_GRAPH_NODE_HOST_CALL = 4,
  HRX_GRAPH_NODE_GRAPH = 5,
  HRX_GRAPH_NODE_ATOMIC_BATCH = 6,
} hrx_graph_node_type_t;

typedef struct hrx_graph_kernel_node_attrs_t {
  // Executable whose native resources are retained by the graph.
  hrx_executable_t executable;
  // Export ordinal within |executable|.
  uint32_t export_ordinal;
  // Workgroup geometry for the dispatch.
  hrx_dispatch_config_t config;
  // Argument bytes as described by hrx_queue_dispatch(), copied when the node
  // is added. Allocations addressed by embedded pointers are not retained.
  const void* constants;
  // Number of bytes in |constants|.
  size_t constants_size;
  // Buffer references copied and their native handles retained when the node
  // is added. The caller owns their pools and allocation epochs.
  const hrx_buffer_ref_t* bindings;
  // Number of entries in |bindings|.
  size_t binding_count;
  // hrx_dispatch_flags_t controlling argument interpretation and execution.
  // An empty binding list does not imply custom arguments.
  uint32_t flags;
} hrx_graph_kernel_node_attrs_t;

// Native handle-based buffer copy. Geometry is captured when the node is added;
// each reference independently bounds its addressed span. The graph retains
// the native buffer handles; the caller keeps their pools and allocation
// epochs live for every launch.
typedef struct hrx_graph_copy_buffer_node_attrs_t {
  // Accessible source byte window, including any inter-row padding.
  hrx_buffer_ref_t src;
  // Accessible destination byte window, independent of the source window.
  hrx_buffer_ref_t dst;
  // Useful byte extent and independent endpoint strides, copied into the node.
  hrx_transfer_region_t region;
} hrx_graph_copy_buffer_node_attrs_t;

// Native handle-based buffer fill. |pattern_size| must be 1, 2, or 4 and the
// destination offset, row length, and used strides must be multiples of it.
// Pattern bytes are copied into the graph node during recording.
typedef struct hrx_graph_fill_buffer_node_attrs_t {
  // Accessible destination byte window, including any inter-row padding.
  hrx_buffer_ref_t dst;
  // Repeated pattern, using the first |pattern_size| bytes.
  uint32_t pattern;
  // Number of pattern bytes: 1, 2, or 4.
  size_t pattern_size;
  // Useful byte extent and destination strides, copied into the node.
  hrx_fill_region_t region;
} hrx_graph_fill_buffer_node_attrs_t;

typedef struct hrx_graph_host_call_node_attrs_t {
  hrx_host_call_fn_t fn;
  void* user_data;
} hrx_graph_host_call_node_attrs_t;

// Creates a mutable graph template. Mutation requires external serialization
// with graph queries, instantiation, and updates that consume the template.
HRX_API hrx_status_t hrx_graph_create(hrx_device_t device, uint32_t flags,
                                      hrx_graph_t* out_graph);
HRX_API void hrx_graph_retain(hrx_graph_t graph);
HRX_API void hrx_graph_release(hrx_graph_t graph);

HRX_API hrx_status_t hrx_graph_add_empty_node(hrx_graph_t graph,
                                              const hrx_graph_node_t* deps,
                                              size_t dep_count,
                                              hrx_graph_node_t* out_node);
HRX_API hrx_status_t hrx_graph_add_kernel_node(
    hrx_graph_t graph, const hrx_graph_node_t* deps, size_t dep_count,
    const hrx_graph_kernel_node_attrs_t* attrs, hrx_graph_node_t* out_node);
HRX_API hrx_status_t hrx_graph_add_copy_buffer_node(
    hrx_graph_t graph, const hrx_graph_node_t* deps, size_t dep_count,
    const hrx_graph_copy_buffer_node_attrs_t* attrs,
    hrx_graph_node_t* out_node);
HRX_API hrx_status_t hrx_graph_add_fill_buffer_node(
    hrx_graph_t graph, const hrx_graph_node_t* deps, size_t dep_count,
    const hrx_graph_fill_buffer_node_attrs_t* attrs,
    hrx_graph_node_t* out_node);
HRX_API hrx_status_t hrx_graph_add_host_call_node(
    hrx_graph_t graph, const hrx_graph_node_t* deps, size_t dep_count,
    const hrx_graph_host_call_node_attrs_t* attrs, hrx_graph_node_t* out_node);
HRX_API hrx_status_t hrx_graph_add_dependencies(
    hrx_graph_t graph, const hrx_graph_node_t* from_nodes,
    const hrx_graph_node_t* to_nodes, size_t count);
HRX_API hrx_status_t hrx_graph_size(hrx_graph_t graph, size_t* out_count);
HRX_API hrx_status_t hrx_graph_get_nodes(hrx_graph_t graph,
                                         hrx_graph_node_t* nodes,
                                         size_t* inout_count);
// Instantiates recordings for |queue|'s family on the graph's device. The queue
// is borrowed only during this call; the executable may launch on any stream
// from that exact family. Instantiation never acquires an execution queue.
HRX_API hrx_status_t hrx_graph_instantiate(hrx_graph_t graph, hrx_queue_t queue,
                                           uint32_t flags,
                                           hrx_graph_exec_t* out_exec);
HRX_API void hrx_graph_exec_retain(hrx_graph_exec_t exec);
// Final release joins work from a partially accepted launch that has no
// stream completion point. Fully submitted launches retire on their streams.
HRX_API void hrx_graph_exec_release(hrx_graph_exec_t exec);
// Enqueues the graph after prior work on |stream|. Stream completion includes
// every graph workstream. Replays of the same executable are ordered, including
// launches on different streams. Distinct executables may run concurrently.
// A pending launch that may block a later producer requires independent queue
// capacity on a different replay stream, even after an update removes the
// wait. Once that launch completes, it requires no additional capacity.
// Each block uses the stream's current exact queue. A family mismatch or
// insufficient queue capacity rejects the launch before pending work is
// flushed or any graph block is submitted.
// Calls targeting one stream require external serialization. Rejection before
// the first block leaves the executable reusable. An error after acceptance
// makes both the executable and stream terminal. A rejected final signal leaves
// the preceding stream point intact. Keep application-owned resources alive
// through final executable release and completion of the last stream point.
HRX_API hrx_status_t hrx_graph_exec_launch(hrx_graph_exec_t exec,
                                           hrx_stream_t stream);
// Replaces the graph used by subsequent launches of |exec|. The replacement
// must belong to the same device and be valid for its recording family. It may
// have different nodes and dependencies. Mutation of the source graph requires
// external serialization with this call, as with graph instantiation.
//
// Preparation is synchronous and may allocate and record commands. It does not
// wait for earlier launches; launches can keep using the installed recording
// during preparation. Publication is atomic with launch: each launch uses one
// complete recording. Failure leaves the installed recording unchanged.
//
// Replays remain ordered after the executable's last accepted launch, including
// across streams and updates to empty graphs. Updating does not signal a stream
// or create a new timeline. Concurrent updates to one executable are
// serialized; updates to different executables are independent.
//
// Recorded argument bytes and explicit HAL resources are captured. Application
// callback state, allocation pools, allocation epochs, and pointers embedded in
// arguments remain the application's responsibility through completion.
HRX_API hrx_status_t hrx_graph_exec_update(hrx_graph_exec_t exec,
                                           hrx_graph_t graph);

typedef enum hrx_capture_mode_t {
  HRX_CAPTURE_MODE_GLOBAL = 0,
  HRX_CAPTURE_MODE_THREAD_LOCAL = 1,
  HRX_CAPTURE_MODE_RELAXED = 2,
} hrx_capture_mode_t;

typedef enum hrx_capture_status_t {
  HRX_CAPTURE_STATUS_NONE = 0,
  HRX_CAPTURE_STATUS_ACTIVE = 1,
  HRX_CAPTURE_STATUS_INVALIDATED = 2,
} hrx_capture_status_t;

HRX_API hrx_status_t hrx_stream_begin_capture(hrx_stream_t stream,
                                              hrx_capture_mode_t mode);
HRX_API hrx_status_t hrx_stream_end_capture(hrx_stream_t stream,
                                            hrx_graph_t* out_graph);
HRX_API hrx_capture_status_t hrx_stream_capture_status(hrx_stream_t stream);
HRX_API bool hrx_stream_is_capturing(hrx_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // HRX_RUNTIME_H_
