// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Immutable physical-array facts shared by AMD XDNA device profiles.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_FACTS_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_FACTS_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Independent AIE instruction-set identity selected by an array family.
typedef enum loom_xdna_architecture_e {
  // Values are a stable native ABI; existing enumerators never renumber.
  LOOM_XDNA_ARCHITECTURE_AIE2 = 2,
  LOOM_XDNA_ARCHITECTURE_AIE2P = 3,
  LOOM_XDNA_ARCHITECTURE_AIE4 = 4,
} loom_xdna_architecture_t;

// Physical tile role.
typedef enum loom_xdna_tile_kind_e {
  LOOM_XDNA_TILE_KIND_SHIM_NOC = 1,
  LOOM_XDNA_TILE_KIND_MEMORY = 2,
  LOOM_XDNA_TILE_KIND_COMPUTE = 3,
} loom_xdna_tile_kind_t;

// Independently addressed configuration-register module.
typedef enum loom_xdna_register_module_e {
  LOOM_XDNA_REGISTER_MODULE_CORE = 1,
  LOOM_XDNA_REGISTER_MODULE_COMPUTE_MEMORY = 2,
  LOOM_XDNA_REGISTER_MODULE_MEMORY_TILE = 3,
  LOOM_XDNA_REGISTER_MODULE_SHIM_NOC = 4,
  LOOM_XDNA_REGISTER_MODULE_SHIM_PL = 5,
} loom_xdna_register_module_t;

#define LOOM_XDNA_REGISTER_MODULE_BIT(module) (1u << ((module) - 1u))

// Independent source classes supporting generated physical facts.
typedef enum loom_xdna_provenance_bit_e {
  LOOM_XDNA_PROVENANCE_AIE_RT = 1u << 0,
  LOOM_XDNA_PROVENANCE_REGISTER_DATABASE = 1u << 1,
  LOOM_XDNA_PROVENANCE_MLIR_AIE = 1u << 2,
  LOOM_XDNA_PROVENANCE_XDNA_DRIVER = 1u << 3,
  LOOM_XDNA_PROVENANCE_HARDWARE = 1u << 4,
} loom_xdna_provenance_bit_t;
typedef uint32_t loom_xdna_provenance_bits_t;

// Direction relative to the programmable stream switch.
typedef enum loom_xdna_stream_direction_e {
  LOOM_XDNA_STREAM_DIRECTION_MASTER = 1,
  LOOM_XDNA_STREAM_DIRECTION_SLAVE = 2,
} loom_xdna_stream_direction_t;

// Architectural stream-switch port class.
typedef enum loom_xdna_stream_port_e {
  LOOM_XDNA_STREAM_PORT_CORE = 1,
  LOOM_XDNA_STREAM_PORT_DMA = 2,
  LOOM_XDNA_STREAM_PORT_TILE_CONTROL = 3,
  LOOM_XDNA_STREAM_PORT_FIFO = 4,
  LOOM_XDNA_STREAM_PORT_SOUTH = 5,
  LOOM_XDNA_STREAM_PORT_WEST = 6,
  LOOM_XDNA_STREAM_PORT_NORTH = 7,
  LOOM_XDNA_STREAM_PORT_EAST = 8,
  LOOM_XDNA_STREAM_PORT_TRACE = 9,
} loom_xdna_stream_port_t;

// Tile-local memory interpretation used by placement resolution.
typedef enum loom_xdna_memory_space_e {
  LOOM_XDNA_MEMORY_SPACE_PROGRAM = 1,
  LOOM_XDNA_MEMORY_SPACE_DATA = 2,
} loom_xdna_memory_space_t;

// Physical array coordinate.
typedef struct loom_xdna_tile_coordinate_t {
  // Physical column ordinal.
  uint16_t column;
  // Physical row ordinal.
  uint16_t row;
} loom_xdna_tile_coordinate_t;

// One tile-relative load aperture mapped to canonical owner storage.
typedef struct loom_xdna_address_window_t {
  // Stable diagnostic window name.
  const char* name;
  // First address in the tile-relative load aperture.
  uint32_t base;
  // Addressable bytes in the aperture.
  uint32_t capacity;
  // First accessor-relative lock selector for the owner memory module.
  uint16_t lock_selector_base;
  // Signed column displacement from accessor to owner.
  int8_t owner_column_delta;
  // Signed row displacement from accessor to owner.
  int8_t owner_row_delta;
  // Required physical kind of the owner tile.
  loom_xdna_tile_kind_t owner_kind;
} loom_xdna_address_window_t;

// Allocation geometry and load apertures for one tile kind.
typedef struct loom_xdna_tile_memory_facts_t {
  // Tile-relative configuration offset of byte zero of data SRAM.
  uint32_t data_configuration_offset;
  // Allocatable bytes in data SRAM.
  uint32_t local_capacity;
  // Address of data SRAM byte zero seen by the core or memory-tile DMA.
  uint32_t local_load_base;
  // Core address of program memory byte zero.
  uint32_t program_base;
  // Bytes available for code, including linked helpers and alignment padding.
  uint32_t program_capacity;
  // Tile-relative configuration offset of byte zero of program memory.
  uint32_t program_configuration_offset;
  // First load-window row in the owning array family.
  uint16_t window_start;
  // Number of load-window rows.
  uint8_t window_count;
  // Number of independently addressable local-memory banks.
  uint8_t bank_count;
  // Byte alignment of one full-width vector SRAM access.
  uint8_t vector_alignment;
  // Byte alignment of a native accumulator SRAM access.
  uint8_t accumulator_alignment;
} loom_xdna_tile_memory_facts_t;

// DMA transfer direction relative to local memory.
typedef enum loom_xdna_dma_direction_e {
  LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM = 1,
  LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY = 2,
} loom_xdna_dma_direction_t;

// DMA feature bits shared by each tile engine.
typedef enum loom_xdna_dma_feature_bit_e {
  LOOM_XDNA_DMA_FEATURE_COMPRESSION = 1u << 0,
  LOOM_XDNA_DMA_FEATURE_PADDING = 1u << 1,
  LOOM_XDNA_DMA_FEATURE_OUT_OF_ORDER = 1u << 2,
  LOOM_XDNA_DMA_FEATURE_TOKENS = 1u << 3,
  LOOM_XDNA_DMA_FEATURE_TLAST_SUPPRESSION = 1u << 4,
  // Dimension zero visits consecutive words without a step field.
  LOOM_XDNA_DMA_FEATURE_UNIT_INNER_STEP = 1u << 5,
  // Step fields encode the actual distance instead of distance minus one.
  LOOM_XDNA_DMA_FEATURE_LITERAL_STEP = 1u << 6,
} loom_xdna_dma_feature_bit_t;
typedef uint8_t loom_xdna_dma_feature_bits_t;

// One physical channel in a tile-local DMA direction.
typedef struct loom_xdna_dma_channel_t {
  // Engines in the opposite direction reachable by a direct switch circuit.
  uint32_t loopbacks;
  // Switch channel in the tile's DMA port or shim mux.
  uint8_t stream_channel;
} loom_xdna_dma_channel_t;

// Resource and field-width limits for one tile DMA engine.
typedef struct loom_xdna_dma_facts_t {
  // Exclusive maximum byte address accepted by the DMA engine.
  uint64_t address_maximum;
  // Largest value accepted by the encoded transfer-length register field.
  uint32_t maximum_encoded_transfer_length;
  // Number of buffer descriptors.
  uint16_t buffer_descriptor_count;
  // Maximum actual execution count for one queued DMA task.
  uint16_t maximum_task_repeat_count;
  // Data port on the stream switch. SOUTH connects through the shim mux.
  loom_xdna_stream_port_t stream_port;
  // Direction-local engine counts in MM2S, S2MM order.
  uint8_t channel_counts[2];
  // Physical channel facts indexed by direction minus one, then engine.
  const loom_xdna_dma_channel_t* channels[2];
  // Number of address dimensions.
  uint8_t address_dimension_count;
  // Required byte-address alignment.
  uint8_t address_alignment;
  // Right shift applied to byte addresses before register-field encoding.
  uint8_t address_encoding_shift;
  // Number of bytes represented by one encoded transfer-length unit.
  uint8_t transfer_length_granularity;
  // Value subtracted after scaling a transfer length to encoded units.
  uint8_t transfer_length_offset;
  // Encoded step-size field width.
  uint8_t step_size_bits;
  // Encoded wrap field width.
  uint8_t wrap_bits;
  // Encoded iteration field width.
  uint8_t iteration_bits;
  // Maximum queued start tasks per channel.
  uint8_t task_queue_depth;
  // Supported DMA behavior bits.
  loom_xdna_dma_feature_bits_t feature_bits;
} loom_xdna_dma_facts_t;

// Number of executions of a single descriptor that fit in an empty queue
// without a completion wait or a refill from a running worker.
static inline uint32_t loom_xdna_dma_queued_repetitions(
    const loom_xdna_dma_facts_t* dma) {
  return (uint32_t)dma->maximum_task_repeat_count * dma->task_queue_depth;
}

// Aggregate resources across all physical tiles of one kind.
typedef struct loom_xdna_tile_resource_totals_t {
  // Number of physical tiles of this kind in the selected partition.
  uint32_t physical_tile_count;
  // Total number of hardware locks across the tiles.
  uint32_t lock_count;
  // Total DMA channels in each transfer direction across the tiles.
  uint32_t dma_channel_counts[2];
  // Total DMA buffer descriptors across the tiles.
  uint32_t dma_buffer_descriptor_count;
} loom_xdna_tile_resource_totals_t;

// All physical resources shared by tiles of one kind.
typedef struct loom_xdna_tile_facts_t {
  // Physical tile role.
  loom_xdna_tile_kind_t kind;
  // First physical row with this role.
  uint8_t first_row;
  // Number of consecutive physical rows with this role.
  uint8_t row_count;
  // Number of hardware locks.
  uint8_t lock_count;
  // Minimum signed lock value.
  int8_t lock_value_minimum;
  // Maximum signed lock value.
  int8_t lock_value_maximum;
  // Implemented packet arbiters; the register encoding can name more.
  uint8_t packet_arbiter_count;
  // Independent destination selections within each packet arbiter.
  uint8_t packet_master_select_count;
  // Bit set of configuration-register modules present on the tile.
  uint8_t register_module_bits;
  // Local and program memory geometry.
  loom_xdna_tile_memory_facts_t memory;
  // DMA engine resources and limits.
  loom_xdna_dma_facts_t dma;
} loom_xdna_tile_facts_t;

// Event identifier domain implemented by one register module.
typedef struct loom_xdna_event_module_facts_t {
  // Register module producing or consuming the events.
  loom_xdna_register_module_t module;
  // Complete event-ID cardinality.
  uint16_t event_count;
  // Number of event IDs with a stable semantic name.
  uint16_t named_event_count;
} loom_xdna_event_module_facts_t;

// One semantically named event identifier inside a module domain.
typedef struct loom_xdna_event_id_facts_t {
  // Stable semantic event name without the module prefix.
  const char* name;
  // Register module owning the event identifier domain.
  loom_xdna_register_module_t module;
  // Numeric event identifier within that module's domain.
  uint16_t event_id;
} loom_xdna_event_id_facts_t;

// Contiguous channel range in one switch direction's ordinal space.
typedef struct loom_xdna_stream_port_range_t {
  // Tile role implementing the range.
  loom_xdna_tile_kind_t tile_kind;
  // Stream-switch direction.
  loom_xdna_stream_direction_t direction;
  // Architectural port class.
  loom_xdna_stream_port_t port;
  // First programmable switch ordinal.
  uint8_t ordinal;
  // Number of port channels.
  uint8_t count;
  // First channel's master-ordinal mask in the family's stream_connections.
  // Only slave ranges have connection masks; master ranges store zero here.
  uint16_t connection_offset;
} loom_xdna_stream_port_range_t;

// One physical row of tiles, indexed by the row in an array coordinate.
typedef struct loom_xdna_tile_row_t {
  // Index of this row's resource description in the family's tiles.
  uint8_t tile_index;
  // First configuration address row occupied by one tile in this row.
  uint8_t first_address_row;
  // First DMA engine in this physical row within a column, MM2S then S2MM.
  uint16_t dma_channel_starts[2];
} loom_xdna_tile_row_t;

// Complete materialized physical-array facts shared by device profiles.
// Multiple families may coexist in one build, keyed by architecture identity.
typedef struct loom_xdna_array_family_t {
  // Stable semantic family key.
  const char* key;
  // Incompatible family-table revision.
  uint32_t revision;
  // Selected instruction-set identity.
  loom_xdna_architecture_t architecture;
  // Physical column count.
  uint16_t column_count;
  // Physical row count.
  uint16_t row_count;
  // Physical column represented by family-relative column zero.
  uint16_t physical_column_origin;
  // Configuration address rows occupied by one column.
  uint16_t address_row_count;
  // Number of data channels in a whole column, MM2S then S2MM.
  uint16_t dma_channels_per_column[2];
  // Column shift in absolute register addresses.
  uint8_t column_shift;
  // Row shift in absolute register addresses.
  uint8_t row_shift;
  // Native address-generation granularity in bits.
  uint8_t address_generation_granularity_bits;
  // Independent sources supporting the family.
  loom_xdna_provenance_bits_t provenance_bits;
  // Maps each physical row to its tile kind and configuration aperture.
  const loom_xdna_tile_row_t* rows;
  // Last address row of the same tile, indexed by configuration address row.
  const uint8_t* last_address_rows;
  // Flattened load-aperture rows.
  const loom_xdna_address_window_t* address_windows;
  // Number of load-aperture rows.
  uint16_t address_window_count;
  // Tile-role rows.
  const loom_xdna_tile_facts_t* tiles;
  // Number of tile-role rows.
  uint8_t tile_count;
  // Event-module rows.
  const loom_xdna_event_module_facts_t* events;
  // Number of event-module rows.
  uint8_t event_count;
  // Named event identifiers sorted by module and event ID, when recorded.
  const loom_xdna_event_id_facts_t* event_ids;
  // Number of named event-identifier rows; zero means names were not recorded.
  uint16_t event_id_count;
  // Stream-port range rows.
  const loom_xdna_stream_port_range_t* stream_ports;
  // Number of stream-port range rows.
  uint8_t stream_port_count;
  // Legal master-ordinal masks indexed by each slave range and channel.
  const uint32_t* stream_connections;
  // Direction-major (MM2S, S2MM) shim DMA mux/demux field identifiers indexed
  // by south stream channel. Null when the family has no shim DMA mux.
  const uint16_t* shim_dma_mux_fields;
  // Number of channels indexed per direction in |shim_dma_mux_fields|.
  uint8_t shim_dma_mux_channel_count;
  // Pinned aie-rt source revision.
  const char* aie_rt_source_commit;
  // Pinned MLIR-AIE target-model source revision.
  const char* mlir_aie_source_commit;
  // Pinned independent register-database revision.
  const char* register_database_version;
} loom_xdna_array_family_t;

// Returns whether |coordinate| is within the family's placeable geometry.
static inline bool loom_xdna_array_coordinate_admitted(
    const loom_xdna_array_family_t* family,
    loom_xdna_tile_coordinate_t coordinate) {
  return family != NULL && coordinate.column < family->column_count &&
         coordinate.row < family->row_count;
}

// Maps a tile-relative byte offset to a partition-relative array address.
// Physical planning has admitted the tile and the offset in its aperture.
static inline uint64_t loom_xdna_array_tile_address(
    const loom_xdna_array_family_t* family,
    loom_xdna_tile_coordinate_t coordinate, uint32_t byte_offset) {
  const uint64_t column =
      (uint64_t)coordinate.column + family->physical_column_origin;
  const uint64_t row = family->rows[coordinate.row].first_address_row;
  return (column << family->column_shift) + (row << family->row_shift) +
         byte_offset;
}

// Number of bytes from |address| to the end of its configuration aperture.
// Zero denotes an unoccupied address row or a column outside the partition.
// The aperture may span several address rows and include reserved addresses.
uint64_t loom_xdna_array_tile_address_extent(
    const loom_xdna_array_family_t* family, uint16_t column_count,
    uint32_t address);

// Returns the number of coordinates in the family's dense physical tile
// table. Array dimensions are uint16_t, so their product fits host size on
// every supported host when widened before multiplication.
static inline iree_host_size_t loom_xdna_array_physical_tile_count(
    const loom_xdna_array_family_t* family) {
  return (iree_host_size_t)family->column_count * family->row_count;
}

// Returns the column-major dense-table index of an admitted physical
// coordinate. Callers establish coordinate admission before indexing.
static inline iree_host_size_t loom_xdna_array_physical_tile_index(
    const loom_xdna_array_family_t* family,
    loom_xdna_tile_coordinate_t coordinate) {
  return (iree_host_size_t)coordinate.column * family->row_count +
         coordinate.row;
}

// Dense index of an assigned DMA channel among all channels of its direction.
static inline iree_host_size_t loom_xdna_array_dma_channel_index(
    const loom_xdna_array_family_t* family,
    loom_xdna_tile_coordinate_t coordinate, loom_xdna_dma_direction_t direction,
    uint8_t channel) {
  return (iree_host_size_t)coordinate.column *
             family->dma_channels_per_column[direction - 1] +
         family->rows[coordinate.row].dma_channel_starts[direction - 1] +
         channel;
}

// Immutable NPU1 partitions indexed by admitted width minus one. All widths
// share the tile, switch, and DMA tables referenced by the planner.
extern const loom_xdna_array_family_t loom_xdna_npu1_partitions[];

// Returns the complete immutable NPU1 physical-array family.
const loom_xdna_array_family_t* loom_xdna_npu1_array_family(void);

// Immutable NPU2 partitions indexed by admitted width minus one. All widths
// share the tile, switch, and DMA tables referenced by the planner.
extern const loom_xdna_array_family_t loom_xdna_npu2_partitions[];

// Returns the complete immutable NPU2 physical-array family.
const loom_xdna_array_family_t* loom_xdna_npu2_array_family(void);

// Returns the complete immutable array family registered for |architecture|,
// or NULL when that architecture has no materialized family in this build.
const loom_xdna_array_family_t* loom_xdna_array_family_for_architecture(
    loom_xdna_architecture_t architecture);

// Returns the tile facts at an admitted physical coordinate. Generated family
// rows cover every physical row exactly once.
const loom_xdna_tile_facts_t* loom_xdna_array_tile_facts(
    const loom_xdna_array_family_t* family,
    loom_xdna_tile_coordinate_t coordinate);

// Returns the unique generated facts for an admitted physical tile kind.
const loom_xdna_tile_facts_t* loom_xdna_array_tile_kind_facts(
    const loom_xdna_array_family_t* family, loom_xdna_tile_kind_t tile_kind);

// Aggregate resources available to |tile_kind| within the selected columns.
loom_xdna_tile_resource_totals_t loom_xdna_array_resource_totals(
    const loom_xdna_array_family_t* family, loom_xdna_tile_kind_t tile_kind);

// Returns the named event facts for |module| and numeric event ID, or NULL.
const loom_xdna_event_id_facts_t* loom_xdna_array_named_event_by_id(
    const loom_xdna_array_family_t* family, loom_xdna_register_module_t module,
    uint16_t event_id);

// Returns the named event facts for |module| and semantic name, or NULL.
const loom_xdna_event_id_facts_t* loom_xdna_array_named_event_by_name(
    const loom_xdna_array_family_t* family, loom_xdna_register_module_t module,
    iree_string_view_t name);

// Returns the programmable ordinal range for an architectural stream port,
// or NULL when the generated family does not expose it.
const loom_xdna_stream_port_range_t* loom_xdna_array_stream_port_range_lookup(
    const loom_xdna_array_family_t* family, loom_xdna_tile_kind_t tile_kind,
    loom_xdna_stream_direction_t direction, loom_xdna_stream_port_t port);

// Returns the programmable ordinal range for an architectural stream port
// present in the generated family. Routing and register emission use only
// generated port kinds for the selected tile and direction.
const loom_xdna_stream_port_range_t* loom_xdna_array_stream_port_range(
    const loom_xdna_array_family_t* family, loom_xdna_tile_kind_t tile_kind,
    loom_xdna_stream_direction_t direction, loom_xdna_stream_port_t port);

// Returns legal destination channels for an admitted source channel. Both
// ranges belong to the same tile kind, with slave and master directions.
uint32_t loom_xdna_array_stream_destination_channels(
    const loom_xdna_array_family_t* family,
    const loom_xdna_stream_port_range_t* source, uint8_t source_channel,
    const loom_xdna_stream_port_range_t* destination);

// Returns the immutable data-memory aperture mapping |owner| into |accessor|,
// or NULL when the owner is not directly visible. Coordinates are already
// admitted by the selecting owner. The result carries both load-address and
// lock-selector bases; consumers retain it instead of selecting the same
// relationship again. Storage extent and capacity are admitted separately.
const loom_xdna_address_window_t* loom_xdna_array_load_window(
    const loom_xdna_array_family_t* family,
    loom_xdna_tile_coordinate_t accessor, loom_xdna_tile_coordinate_t owner);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_FACTS_H_
