# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Complete NPU1/Phoenix array facts used by AIE2 devices.

Compiler-usable geometry is four placeable columns at physical indices 1..4.
The raw five-column firmware metadata (physical column 0 is a ShimPL tile with
no shim DMA) is kept separate in device-profile metadata; this family never
places or addresses physical column 0. AIE2P-only BFP/block-format, constant
memtile pad-value, 512-bit vector alignment, 512B shim-burst, and ShimPL tile
facts are intentionally absent.
"""

from __future__ import annotations

from dataclasses import replace

from loom.target.arch.amd.xdna.array.model import (
    AddressWindow,
    Architecture,
    ArrayFamily,
    DmaEngineFacts,
    EventIdFacts,
    EventModuleFacts,
    Provenance,
    RegisterAccess,
    RegisterDimension,
    RegisterField,
    RegisterModule,
    RegisterPattern,
    StreamDirection,
    StreamPort,
    StreamPortRange,
    TileFacts,
    TileKind,
    TileMemoryFacts,
    tile_facts_at,
    validate_array_family,
)
from loom.target.arch.amd.xdna.array.model import (
    event_id as array_event_id,
)
from loom.target.arch.amd.xdna.array.model import (
    event_name as array_event_name,
)
from loom.target.arch.amd.xdna.array.model import (
    is_legal_stream_connection as array_is_legal_stream_connection,
)
from loom.target.arch.amd.xdna.array.model import (
    stream_destination_channels as array_stream_destination_channels,
)
from loom.target.arch.amd.xdna.array.model import (
    stream_port_ordinal as array_stream_port_ordinal,
)
from loom.target.arch.amd.xdna.array.model import (
    stream_port_range as array_stream_port_range,
)

# Pinned upstream sources used to reconstruct and independently compare this
# table. These identify the source revisions; they are not hashes of this file.
AIE_RT_SOURCE_COMMIT = "9d399e9f7535c6fff5c8ee2f6696a8ee1d4c00d3"
MLIR_AIE_SOURCE_COMMIT = "2218e863a762bef0359576eb582428036e805914"
AIE_CODEGEN_SOURCE_COMMIT = "af583060fa0b6554443370b5c8a4c9b4a28fe4db"
XDNA_DRIVER_SOURCE_COMMIT = "cf4d4a4078fc179c585b11baeb2fc028a28e5be3"
REGISTER_DATABASE_VERSION = "AM025-2024-11-13-1.1"

_ARRAY_PROVENANCE = (
    Provenance.AIE_RT
    | Provenance.MLIR_AIE
    | Provenance.XDNA_DRIVER
    | Provenance.HARDWARE
)
_REGISTER_PROVENANCE = Provenance.AIE_RT | Provenance.REGISTER_DATABASE

# Raw firmware metadata kept distinct from compiler placement geometry. Physical
# column 0 is a ShimPL tile without shim DMA and is never placeable.
RAW_FIRMWARE_COLUMN_COUNT = 5
RAW_FIRMWARE_COLUMN_ORIGIN = 0
RAW_FIRMWARE_COLUMN_MASK = 0x1F
PHYSICAL_COLUMN_ORIGIN = 1
AVAILABLE_COLUMN_MASK = 0xF
# The compiler-visible NPU1 array has no ShimPL tile. Physical column 0 row 0
# is the raw ShimPL tile (rejected by tile helpers); row 0 on physical columns
# 1..4 is ShimNOC, which carries both SHIM_NOC and SHIM_PL register modules.
HAS_SHIM_PL_TILE = False

# AIE2 differs from AIE2P in shim burst, memtile padding, and vector alignment.
SHIM_BURST_ENCODINGS = (
    (0, 64),
    (1, 128),
    (2, 256),
)
MEMTILE_PADDING_SUPPORTED = False
MEMTILE_BLOCK_FORMATS = ()
COMPUTE_VECTOR_ALIGNMENT_BITS = 256
COMPUTE_ACCUMULATOR_ALIGNMENT_BITS = 256

# Named event-ID records from AIE-RT
# commit 9d399e9f7535c6fff5c8ee2f6696a8ee1d4c00d3
# driver/src/events/xaie_events_aieml.h. Each line is `id|NAME`.
_NPU1_EVENT_RECORD_CORE = """\
0|NONE
1|TRUE
2|GROUP_0
3|TIMER_SYNC
4|TIMER_VALUE_REACHED
5|PERF_CNT_0
6|PERF_CNT_1
7|PERF_CNT_2
8|PERF_CNT_3
9|COMBO_EVENT_0
10|COMBO_EVENT_1
11|COMBO_EVENT_2
12|COMBO_EVENT_3
13|EDGE_DETECTION_EVENT_0
14|EDGE_DETECTION_EVENT_1
15|GROUP_PC_EVENT
16|PC_0
17|PC_1
18|PC_2
19|PC_3
20|PC_RANGE_0_1
21|PC_RANGE_2_3
22|GROUP_STALL
23|MEMORY_STALL
24|STREAM_STALL
25|CASCADE_STALL
26|LOCK_STALL
27|DEBUG_HALTED
28|ACTIVE
29|DISABLED
30|ECC_ERROR_STALL
31|ECC_SCRUBBING_STALL
32|GROUP_PROGRAM_FLOW
33|INSTR_EVENT_0
34|INSTR_EVENT_1
35|INSTR_CALL
36|INSTR_RETURN
37|INSTR_VECTOR
38|INSTR_LOAD
39|INSTR_STORE
40|INSTR_STREAM_GET
41|INSTR_STREAM_PUT
42|INSTR_CASCADE_GET
43|INSTR_CASCADE_PUT
44|INSTR_LOCK_ACQUIRE_REQ
45|INSTR_LOCK_RELEASE_REQ
46|GROUP_ERRORS_0
47|GROUP_ERRORS_1
48|SRS_OVERFLOW
49|UPS_OVERFLOW
50|FP_HUGE
51|INT_FP_0
52|FP_INVALID
53|FP_INF
55|PM_REG_ACCESS_FAILURE
56|STREAM_PKT_PARITY_ERROR
57|CONTROL_PKT_ERROR
58|AXI_MM_SLAVE_ERROR
59|INSTR_DECOMPRSN_ERROR
60|DM_ADDRESS_OUT_OF_RANGE
61|PM_ECC_ERROR_SCRUB_CORRECTED
62|PM_ECC_ERROR_SCRUB_2BIT
63|PM_ECC_ERROR_1BIT
64|PM_ECC_ERROR_2BIT
65|PM_ADDRESS_OUT_OF_RANGE
66|DM_ACCESS_TO_UNAVAILABLE
67|LOCK_ACCESS_TO_UNAVAILABLE
68|INSTR_WARNING
69|INSTR_ERROR
70|DECOMPRESSION_UNDERFLOW
71|STREAM_SWITCH_PORT_PARITY_ERROR
72|PROCESSOR_BUS_ERROR
73|GROUP_STREAM_SWITCH
74|PORT_IDLE_0
75|PORT_RUNNING_0
76|PORT_STALLED_0
77|PORT_TLAST_0
78|PORT_IDLE_1
79|PORT_RUNNING_1
80|PORT_STALLED_1
81|PORT_TLAST_1
82|PORT_IDLE_2
83|PORT_RUNNING_2
84|PORT_STALLED_2
85|PORT_TLAST_2
86|PORT_IDLE_3
87|PORT_RUNNING_3
88|PORT_STALLED_3
89|PORT_TLAST_3
90|PORT_IDLE_4
91|PORT_RUNNING_4
92|PORT_STALLED_4
93|PORT_TLAST_4
94|PORT_IDLE_5
95|PORT_RUNNING_5
96|PORT_STALLED_5
97|PORT_TLAST_5
98|PORT_IDLE_6
99|PORT_RUNNING_6
100|PORT_STALLED_6
101|PORT_TLAST_6
102|PORT_IDLE_7
103|PORT_RUNNING_7
104|PORT_STALLED_7
105|PORT_TLAST_7
106|GROUP_BROADCAST
107|BROADCAST_0
108|BROADCAST_1
109|BROADCAST_2
110|BROADCAST_3
111|BROADCAST_4
112|BROADCAST_5
113|BROADCAST_6
114|BROADCAST_7
115|BROADCAST_8
116|BROADCAST_9
117|BROADCAST_10
118|BROADCAST_11
119|BROADCAST_12
120|BROADCAST_13
121|BROADCAST_14
122|BROADCAST_15
123|GROUP_USER_EVENT
124|USER_EVENT_0
125|USER_EVENT_1
126|USER_EVENT_2
127|USER_EVENT_3
"""

_NPU1_EVENT_RECORD_COMPUTE_MEMORY = """\
0|NONE
1|TRUE
2|GROUP_0
3|TIMER_SYNC
4|TIMER_VALUE_REACHED
5|PERF_CNT_0
6|PERF_CNT_1
7|COMBO_EVENT_0
8|COMBO_EVENT_1
9|COMBO_EVENT_2
10|COMBO_EVENT_3
11|EDGE_DETECTION_EVENT_0
12|EDGE_DETECTION_EVENT_1
15|GROUP_WATCHPOINT
16|WATCHPOINT_0
17|WATCHPOINT_1
18|GROUP_DMA_ACTIVITY
19|DMA_S2MM_0_START_TASK
20|DMA_S2MM_1_START_TASK
21|DMA_MM2S_0_START_TASK
22|DMA_MM2S_1_START_TASK
23|DMA_S2MM_0_FINISHED_BD
24|DMA_S2MM_1_FINISHED_BD
25|DMA_MM2S_0_FINISHED_BD
26|DMA_MM2S_1_FINISHED_BD
27|DMA_S2MM_0_FINISHED_TASK
28|DMA_S2MM_1_FINISHED_TASK
29|DMA_MM2S_0_FINISHED_TASK
30|DMA_MM2S_1_FINISHED_TASK
31|DMA_S2MM_0_STALLED_LOCK
32|DMA_S2MM_1_STALLED_LOCK
33|DMA_MM2S_0_STALLED_LOCK
34|DMA_MM2S_1_STALLED_LOCK
35|DMA_S2MM_0_STREAM_STARVATION
36|DMA_S2MM_1_STREAM_STARVATION
37|DMA_MM2S_0_STREAM_BACKPRESSURE
38|DMA_MM2S_1_STREAM_BACKPRESSURE
39|DMA_S2MM_0_MEMORY_BACKPRESSURE
40|DMA_S2MM_1_MEMORY_BACKPRESSURE
41|DMA_MM2S_0_MEMORY_STARVATION
42|DMA_MM2S_1_MEMORY_STARVATION
43|GROUP_LOCK
44|LOCK_SEL0_ACQ_EQ
45|LOCK_SEL0_ACQ_GE
46|LOCK_0_REL
47|LOCK_SEL0_EQUAL_TO_VALUE
48|LOCK_SEL1_ACQ_EQ
49|LOCK_SEL1_ACQ_GE
50|LOCK_1_REL
51|LOCK_SEL1_EQUAL_TO_VALUE
52|LOCK_SEL2_ACQ_EQ
53|LOCK_SEL2_ACQ_GE
54|LOCK_2_REL
55|LOCK_SEL2_EQUAL_TO_VALUE
56|LOCK_SEL3_ACQ_EQ
57|LOCK_SEL3_ACQ_GE
58|LOCK_3_REL
59|LOCK_SEL3_EQUAL_TO_VALUE
60|LOCK_SEL4_ACQ_EQ
61|LOCK_SEL4_ACQ_GE
62|LOCK_4_REL
63|LOCK_SEL4_EQUAL_TO_VALUE
64|LOCK_SEL5_ACQ_EQ
65|LOCK_SEL5_ACQ_GE
66|LOCK_5_REL
67|LOCK_SEL5_EQUAL_TO_VALUE
68|LOCK_SEL6_ACQ_EQ
69|LOCK_SEL6_ACQ_GE
70|LOCK_6_REL
71|LOCK_SEL6_EQUAL_TO_VALUE
72|LOCK_SEL7_ACQ_EQ
73|LOCK_SEL7_ACQ_GE
74|LOCK_7_REL
75|LOCK_SEL7_EQUAL_TO_VALUE
76|GROUP_MEMORY_CONFLICT
77|CONFLICT_DM_BANK_0
78|CONFLICT_DM_BANK_1
79|CONFLICT_DM_BANK_2
80|CONFLICT_DM_BANK_3
81|CONFLICT_DM_BANK_4
82|CONFLICT_DM_BANK_5
83|CONFLICT_DM_BANK_6
84|CONFLICT_DM_BANK_7
86|GROUP_ERRORS
87|DM_ECC_ERROR_SCRUB_CORRECTED
88|DM_ECC_ERROR_SCRUB_2BIT
89|DM_ECC_ERROR_1BIT
90|DM_ECC_ERROR_2BIT
91|DM_PARITY_ERROR_BANK_2
92|DM_PARITY_ERROR_BANK_3
93|DM_PARITY_ERROR_BANK_4
94|DM_PARITY_ERROR_BANK_5
95|DM_PARITY_ERROR_BANK_6
96|DM_PARITY_ERROR_BANK_7
97|DMA_S2MM_0_ERROR
98|DMA_S2MM_1_ERROR
99|DMA_MM2S_0_ERROR
100|DMA_MM2S_1_ERROR
101|LOCK_ERROR
102|DMA_TASK_TOKEN_STALL
106|GROUP_BROADCAST
107|BROADCAST_0
108|BROADCAST_1
109|BROADCAST_2
110|BROADCAST_3
111|BROADCAST_4
112|BROADCAST_5
113|BROADCAST_6
114|BROADCAST_7
115|BROADCAST_8
116|BROADCAST_9
117|BROADCAST_10
118|BROADCAST_11
119|BROADCAST_12
120|BROADCAST_13
121|BROADCAST_14
122|BROADCAST_15
123|GROUP_USER_EVENT
124|USER_EVENT_0
125|USER_EVENT_1
126|USER_EVENT_2
127|USER_EVENT_3
"""

_NPU1_EVENT_RECORD_MEMORY_TILE = """\
0|NONE
1|TRUE
2|GROUP_0
3|TIMER_SYNC
4|TIMER_VALUE_REACHED
5|PERF_CNT0_EVENT
6|PERF_CNT1_EVENT
7|PERF_CNT2_EVENT
8|PERF_CNT3_EVENT
9|COMBO_EVENT_0
10|COMBO_EVENT_1
11|COMBO_EVENT_2
12|COMBO_EVENT_3
13|EDGE_DETECTION_EVENT_0
14|EDGE_DETECTION_EVENT_1
15|GROUP_WATCHPOINT
16|WATCHPOINT_0
17|WATCHPOINT_1
18|WATCHPOINT_2
19|WATCHPOINT_3
20|GROUP_DMA_ACTIVITY
21|DMA_S2MM_SEL0_START_TASK
22|DMA_S2MM_SEL1_START_TASK
23|DMA_MM2S_SEL0_START_TASK
24|DMA_MM2S_SEL1_START_TASK
25|DMA_S2MM_SEL0_FINISHED_BD
26|DMA_S2MM_SEL1_FINISHED_BD
27|DMA_MM2S_SEL0_FINISHED_BD
28|DMA_MM2S_SEL1_FINISHED_BD
29|DMA_S2MM_SEL0_FINISHED_TASK
30|DMA_S2MM_SEL1_FINISHED_TASK
31|DMA_MM2S_SEL0_FINISHED_TASK
32|DMA_MM2S_SEL1_FINISHED_TASK
33|DMA_S2MM_SEL0_STALLED_LOCK
34|DMA_S2MM_SEL1_STALLED_LOCK
35|DMA_MM2S_SEL0_STALLED_LOCK
36|DMA_MM2S_SEL1_STALLED_LOCK
37|DMA_S2MM_SEL0_STREAM_STARVATION
38|DMA_S2MM_SEL1_STREAM_STARVATION
39|DMA_MM2S_SEL0_STREAM_BACKPRESSURE
40|DMA_MM2S_SEL1_STREAM_BACKPRESSURE
41|DMA_S2MM_SEL0_MEMORY_BACKPRESSURE
42|DMA_S2MM_SEL1_MEMORY_BACKPRESSURE
43|DMA_MM2S_SEL0_MEMORY_STARVATION
44|DMA_MM2S_SEL1_MEMORY_STARVATION
45|GROUP_LOCK
46|LOCK_SEL0_ACQ_EQ
47|LOCK_SEL0_ACQ_GE
48|LOCK_SEL0_REL
49|LOCK_SEL0_EQUAL_TO_VALUE
50|LOCK_SEL1_ACQ_EQ
51|LOCK_SEL1_ACQ_GE
52|LOCK_SEL1_REL
53|LOCK_SEL1_EQUAL_TO_VALUE
54|LOCK_SEL2_ACQ_EQ
55|LOCK_SEL2_ACQ_GE
56|LOCK_SEL2_REL
57|LOCK_SEL2_EQUAL_TO_VALUE
58|LOCK_SEL3_ACQ_EQ
59|LOCK_SEL3_ACQ_GE
60|LOCK_SEL3_REL
61|LOCK_SEL3_EQUAL_TO_VALUE
62|LOCK_SEL4_ACQ_EQ
63|LOCK_SEL4_ACQ_GE
64|LOCK_SEL4_REL
65|LOCK_SEL4_EQUAL_TO_VALUE
66|LOCK_SEL5_ACQ_EQ
67|LOCK_SEL5_ACQ_GE
68|LOCK_SEL5_REL
69|LOCK_SEL5_EQUAL_TO_VALUE
70|LOCK_SEL6_ACQ_EQ
71|LOCK_SEL6_ACQ_GE
72|LOCK_SEL6_REL
73|LOCK_SEL6_EQUAL_TO_VALUE
74|LOCK_SEL7_ACQ_EQ
75|LOCK_SEL7_ACQ_GE
76|LOCK_SEL7_REL
77|LOCK_SEL7_EQUAL_TO_VALUE
78|GROUP_STREAM_SWITCH
79|PORT_IDLE_0
80|PORT_RUNNING_0
81|PORT_STALLED_0
82|PORT_TLAST_0
83|PORT_IDLE_1
84|PORT_RUNNING_1
85|PORT_STALLED_1
86|PORT_TLAST_1
87|PORT_IDLE_2
88|PORT_RUNNING_2
89|PORT_STALLED_2
90|PORT_TLAST_2
91|PORT_IDLE_3
92|PORT_RUNNING_3
93|PORT_STALLED_3
94|PORT_TLAST_3
95|PORT_IDLE_4
96|PORT_RUNNING_4
97|PORT_STALLED_4
98|PORT_TLAST_4
99|PORT_IDLE_5
100|PORT_RUNNING_5
101|PORT_STALLED_5
102|PORT_TLAST_5
103|PORT_IDLE_6
104|PORT_RUNNING_6
105|PORT_STALLED_6
106|PORT_TLAST_6
107|PORT_IDLE_7
108|PORT_RUNNING_7
109|PORT_STALLED_7
110|PORT_TLAST_7
111|GROUP_MEMORY_CONFLICT
112|CONFLICT_DM_BANK_0
113|CONFLICT_DM_BANK_1
114|CONFLICT_DM_BANK_2
115|CONFLICT_DM_BANK_3
116|CONFLICT_DM_BANK_4
117|CONFLICT_DM_BANK_5
118|CONFLICT_DM_BANK_6
119|CONFLICT_DM_BANK_7
120|CONFLICT_DM_BANK_8
121|CONFLICT_DM_BANK_9
122|CONFLICT_DM_BANK_10
123|CONFLICT_DM_BANK_11
124|CONFLICT_DM_BANK_12
125|CONFLICT_DM_BANK_13
126|CONFLICT_DM_BANK_14
127|CONFLICT_DM_BANK_15
128|GROUP_ERRORS
129|DM_ECC_ERROR_SCRUB_CORRECTED
130|DM_ECC_ERROR_SCRUB_2BIT
131|DM_ECC_ERROR_1BIT
132|DM_ECC_ERROR_2BIT
133|DMA_S2MM_ERROR
134|DMA_MM2S_ERROR
135|STREAM_SWITCH_PARITY_ERROR
136|STREAM_PKT_ERROR
137|CONTROL_PKT_ERROR
138|AXI_MM_SLAVE_ERROR
139|LOCK_ERROR
140|DMA_TASK_TOKEN_STALL
141|GROUP_BROADCAST
142|BROADCAST_0
143|BROADCAST_1
144|BROADCAST_2
145|BROADCAST_3
146|BROADCAST_4
147|BROADCAST_5
148|BROADCAST_6
149|BROADCAST_7
150|BROADCAST_8
151|BROADCAST_9
152|BROADCAST_10
153|BROADCAST_11
154|BROADCAST_12
155|BROADCAST_13
156|BROADCAST_14
157|BROADCAST_15
158|GROUP_USER_EVENT
159|USER_EVENT_0
160|USER_EVENT_1
"""

_NPU1_EVENT_RECORD_SHIM_PL = """\
0|NONE
1|TRUE
2|GROUP_0
3|TIMER_SYNC
4|TIMER_VALUE_REACHED
5|PERF_CNT_0
6|PERF_CNT_1
7|COMBO_EVENT_0
8|COMBO_EVENT_1
9|COMBO_EVENT_2
10|COMBO_EVENT_3
11|EDGE_DETECTION_EVENT_0
12|EDGE_DETECTION_EVENT_1
13|GROUP_DMA_ACTIVITY
14|DMA_S2MM_0_START_TASK
15|DMA_S2MM_1_START_TASK
16|DMA_MM2S_0_START_TASK
17|DMA_MM2S_1_START_TASK
18|DMA_S2MM_0_FINISHED_BD
19|DMA_S2MM_1_FINISHED_BD
20|DMA_MM2S_0_FINISHED_BD
21|DMA_MM2S_1_FINISHED_BD
22|DMA_S2MM_0_FINISHED_TASK
23|DMA_S2MM_1_FINISHED_TASK
24|DMA_MM2S_0_FINISHED_TASK
25|DMA_MM2S_1_FINISHED_TASK
26|DMA_S2MM_0_STALLED_LOCK
27|DMA_S2MM_1_STALLED_LOCK
28|DMA_MM2S_0_STALLED_LOCK
29|DMA_MM2S_1_STALLED_LOCK
30|DMA_S2MM_0_STREAM_STARVATION
31|DMA_S2MM_1_STREAM_STARVATION
32|DMA_MM2S_0_STREAM_BACKPRESSURE
33|DMA_MM2S_1_STREAM_BACKPRESSURE
34|DMA_S2MM_0_MEMORY_BACKPRESSURE
35|DMA_S2MM_1_MEMORY_BACKPRESSURE
36|DMA_MM2S_0_MEMORY_STARVATION
37|DMA_MM2S_1_MEMORY_STARVATION
38|GROUP_LOCK
39|LOCK_0_ACQ_EQ
40|LOCK_0_ACQ_GE
41|LOCK_0_REL
42|LOCK_0_EQUAL_TO_VALUE
43|LOCK_1_ACQ_EQ
44|LOCK_1_ACQ_GE
45|LOCK_1_REL
46|LOCK_1_EQUAL_TO_VALUE
47|LOCK_2_ACQ_EQ
48|LOCK_2_ACQ_GE
49|LOCK_2_REL
50|LOCK_2_EQUAL_TO_VALUE
51|LOCK_3_ACQ_EQ
52|LOCK_3_ACQ_GE
53|LOCK_3_REL
54|LOCK_3_EQUAL_TO_VALUE
55|LOCK_4_ACQ_EQ
56|LOCK_4_ACQ_GE
57|LOCK_4_REL
58|LOCK_4_EQUAL_TO_VALUE
59|LOCK_5_ACQ_EQ
60|LOCK_5_ACQ_GE
61|LOCK_5_REL
62|LOCK_5_EQUAL_TO_VALUE
63|GROUP_ERRORS
64|AXI_MM_SLAVE_ERROR
65|CONTROL_PKT_ERROR
66|STREAM_SWITCH_PARITY_ERROR
67|AXI_MM_DECODE_NSU_ERROR
68|AXI_MM_SLAVE_NSU_ERROR
69|AXI_MM_UNSUPPORTED_TRAFFIC
70|AXI_MM_UNSECURE_ACCESS_IN_SECURE_MODE
71|AXI_MM_BYTE_STROBE_ERROR
72|DMA_S2MM_ERROR
73|DMA_MM2S_ERROR
74|LOCK_ERROR
75|DMA_TASK_TOKEN_STALL
76|GROUP_STREAM_SWITCH
77|PORT_IDLE_0
78|PORT_RUNNING_0
79|PORT_STALLED_0
80|PORT_TLAST_0
81|PORT_IDLE_1
82|PORT_RUNNING_1
83|PORT_STALLED_1
84|PORT_TLAST_1
85|PORT_IDLE_2
86|PORT_RUNNING_2
87|PORT_STALLED_2
88|PORT_TLAST_2
89|PORT_IDLE_3
90|PORT_RUNNING_3
91|PORT_STALLED_3
92|PORT_TLAST_3
93|PORT_IDLE_4
94|PORT_RUNNING_4
95|PORT_STALLED_4
96|PORT_TLAST_4
97|PORT_IDLE_5
98|PORT_RUNNING_5
99|PORT_STALLED_5
100|PORT_TLAST_5
101|PORT_IDLE_6
102|PORT_RUNNING_6
103|PORT_STALLED_6
104|PORT_TLAST_6
105|PORT_IDLE_7
106|PORT_RUNNING_7
107|PORT_STALLED_7
108|PORT_TLAST_7
109|GROUP_BROADCAST_A
110|BROADCAST_A_0
111|BROADCAST_A_1
112|BROADCAST_A_2
113|BROADCAST_A_3
114|BROADCAST_A_4
115|BROADCAST_A_5
116|BROADCAST_A_6
117|BROADCAST_A_7
118|BROADCAST_A_8
119|BROADCAST_A_9
120|BROADCAST_A_10
121|BROADCAST_A_11
122|BROADCAST_A_12
123|BROADCAST_A_13
124|BROADCAST_A_14
125|BROADCAST_A_15
126|USER_EVENT_0
127|USER_EVENT_1
"""


def _parse_event_records(records: str) -> tuple[EventIdFacts, ...]:
    result: list[EventIdFacts] = []
    for line in records.splitlines():
        event_id_text, name = line.split("|", 1)
        result.append(EventIdFacts(int(event_id_text), name))
    return tuple(result)


_NPU1_NAMED_EVENTS = {
    RegisterModule.CORE: _parse_event_records(_NPU1_EVENT_RECORD_CORE),
    RegisterModule.COMPUTE_MEMORY: _parse_event_records(
        _NPU1_EVENT_RECORD_COMPUTE_MEMORY
    ),
    RegisterModule.MEMORY_TILE: _parse_event_records(_NPU1_EVENT_RECORD_MEMORY_TILE),
    RegisterModule.SHIM_PL: _parse_event_records(_NPU1_EVENT_RECORD_SHIM_PL),
}


def _field(
    name: str,
    least_significant_bit: int,
    bit_width: int = 1,
    *,
    signed: bool = False,
    access: RegisterAccess = RegisterAccess.READ_WRITE,
) -> RegisterField:
    return RegisterField(name, least_significant_bit, bit_width, signed, access)


def _pattern(
    key: str,
    module: RegisterModule,
    base_offset: int,
    fields: tuple[RegisterField, ...],
    *dimensions: RegisterDimension,
) -> RegisterPattern:
    return RegisterPattern(
        key=key,
        module=module,
        base_offset=base_offset,
        dimensions=dimensions,
        fields=fields,
        provenance=_REGISTER_PROVENANCE,
    )


def _dma_buffer_descriptor_patterns(
    *,
    key: str,
    module: RegisterModule,
    base_offset: int,
    buffer_descriptor_count: int,
    words: tuple[tuple[RegisterField, ...], ...],
) -> tuple[RegisterPattern, ...]:
    dimension = RegisterDimension("buffer_descriptor", buffer_descriptor_count, 0x20)
    return tuple(
        _pattern(
            f"{key}.word{word_ordinal}",
            module,
            base_offset + word_ordinal * 4,
            fields,
            dimension,
        )
        for word_ordinal, fields in enumerate(words)
    )


_COMPUTE_DMA_TRANSFER_LENGTH_FIELD = _field("buffer_length", 0, 14)
_MEMORY_DMA_TRANSFER_LENGTH_FIELD = _field("buffer_length", 0, 17)
_SHIM_DMA_TRANSFER_LENGTH_FIELD = _field("buffer_length", 0, 32)


_COMPUTE_DMA_BD_PATTERNS = _dma_buffer_descriptor_patterns(
    key="compute_memory.dma.bd",
    module=RegisterModule.COMPUTE_MEMORY,
    base_offset=0x1D000,
    buffer_descriptor_count=16,
    words=(
        (
            _field("base_address", 14, 14),
            _COMPUTE_DMA_TRANSFER_LENGTH_FIELD,
        ),
        (
            _field("enable_compression", 31),
            _field("enable_packet", 30),
            _field("out_of_order_bd_id", 24, 6),
            _field("packet_id", 19, 5),
            _field("packet_type", 16, 3),
        ),
        (
            _field("d1_step_size", 13, 13),
            _field("d0_step_size", 0, 13),
        ),
        (
            _field("d1_wrap", 21, 8),
            _field("d0_wrap", 13, 8),
            _field("d2_step_size", 0, 13),
        ),
        (
            _field("iteration_current", 19, 6),
            _field("iteration_wrap", 13, 6),
            _field("iteration_step_size", 0, 13),
        ),
        (
            _field("tlast_suppress", 31),
            _field("next_bd", 27, 4),
            _field("use_next_bd", 26),
            _field("valid_bd", 25),
            _field("lock_release_value", 18, 7, signed=True),
            _field("lock_release_id", 13, 4),
            _field("lock_acquire_enable", 12),
            _field("lock_acquire_value", 5, 7, signed=True),
            _field("lock_acquire_id", 0, 4),
        ),
    ),
)

_MEMORY_DMA_BD_PATTERNS = _dma_buffer_descriptor_patterns(
    key="memory_tile.dma.bd",
    module=RegisterModule.MEMORY_TILE,
    base_offset=0xA0000,
    buffer_descriptor_count=48,
    words=(
        (
            _field("enable_packet", 31),
            _field("packet_type", 28, 3),
            _field("packet_id", 23, 5),
            _field("out_of_order_bd_id", 17, 6),
            _MEMORY_DMA_TRANSFER_LENGTH_FIELD,
        ),
        (
            _field("d0_zero_before", 26, 6),
            _field("next_bd", 20, 6),
            _field("use_next_bd", 19),
            _field("base_address", 0, 19),
        ),
        (
            _field("tlast_suppress", 31),
            _field("d0_wrap", 17, 10),
            _field("d0_step_size", 0, 17),
        ),
        (
            _field("d1_zero_before", 27, 5),
            _field("d1_wrap", 17, 10),
            _field("d1_step_size", 0, 17),
        ),
        (
            _field("enable_compression", 31),
            _field("d2_zero_before", 27, 4),
            _field("d2_wrap", 17, 10),
            _field("d2_step_size", 0, 17),
        ),
        (
            _field("d2_zero_after", 28, 4),
            _field("d1_zero_after", 23, 5),
            _field("d0_zero_after", 17, 6),
            _field("d3_step_size", 0, 17),
        ),
        (
            _field("iteration_current", 23, 6),
            _field("iteration_wrap", 17, 6),
            _field("iteration_step_size", 0, 17),
        ),
        (
            _field("valid_bd", 31),
            _field("lock_release_value", 24, 7, signed=True),
            _field("lock_release_id", 16, 8),
            _field("lock_acquire_enable", 15),
            _field("lock_acquire_value", 8, 7, signed=True),
            _field("lock_acquire_id", 0, 8),
        ),
    ),
)

_SHIM_DMA_BD_PATTERNS = _dma_buffer_descriptor_patterns(
    key="shim_noc.dma.bd",
    module=RegisterModule.SHIM_NOC,
    base_offset=0x1D000,
    buffer_descriptor_count=16,
    words=(
        (_SHIM_DMA_TRANSFER_LENGTH_FIELD,),
        (_field("base_address_low", 2, 30),),
        (
            _field("enable_packet", 30),
            _field("out_of_order_bd_id", 24, 6),
            _field("packet_id", 19, 5),
            _field("packet_type", 16, 3),
            _field("base_address_high", 0, 16),
        ),
        (
            _field("secure_access", 30),
            _field("d0_wrap", 20, 10),
            _field("d0_step_size", 0, 20),
        ),
        (
            _field("burst_length", 30, 2),
            _field("d1_wrap", 20, 10),
            _field("d1_step_size", 0, 20),
        ),
        (
            _field("smid", 28, 4),
            _field("axi_cache", 24, 4),
            _field("axi_qos", 20, 4),
            _field("d2_step_size", 0, 20),
        ),
        (
            _field("iteration_current", 26, 6),
            _field("iteration_wrap", 20, 6),
            _field("iteration_step_size", 0, 20),
        ),
        (
            _field("tlast_suppress", 31),
            _field("next_bd", 27, 4),
            _field("use_next_bd", 26),
            _field("valid_bd", 25),
            _field("lock_release_value", 18, 7, signed=True),
            _field("lock_release_id", 13, 4),
            _field("lock_acquire_enable", 12),
            _field("lock_acquire_value", 5, 7, signed=True),
            _field("lock_acquire_id", 0, 4),
        ),
    ),
)


def _dma_channel_patterns(
    *,
    key: str,
    module: RegisterModule,
    s2mm_base: int,
    mm2s_base: int,
    s2mm_status: int,
    mm2s_status: int,
    queue_name: str,
    channel_count: int,
    bd_id_bits: int,
    shim: bool = False,
) -> tuple[RegisterPattern, ...]:
    channel = RegisterDimension("channel", channel_count, 0x8)
    s2mm_fields = (
        _field("fot_mode", 16, 2),
        _field("controller_id", 8, 8),
        _field("enable_out_of_order", 3),
        *(
            (_field("pause_stream", 2), _field("pause_memory", 1))
            if shim
            else (_field("decompression_enable", 4), _field("reset", 1))
        ),
    )
    mm2s_fields = (
        _field("controller_id", 8, 8),
        *(
            (_field("pause_stream", 2), _field("pause_memory", 1))
            if shim
            else (_field("compression_enable", 4), _field("reset", 1))
        ),
    )
    queue_fields = (
        _field("enable_token_issue", 31, access=RegisterAccess.WRITE_ONLY),
        _field("repeat_count", 16, 8, access=RegisterAccess.WRITE_ONLY),
        _field("start_bd_id", 0, bd_id_bits, access=RegisterAccess.WRITE_ONLY),
    )
    # AIE2P's DMA wait-for-done contract observes every outstanding-task state,
    # including stalls while the channel-running bit is clear.
    status_fields = (
        _field("task_queue_size", 20, 3, access=RegisterAccess.READ_ONLY),
        _field("channel_running", 19, access=RegisterAccess.READ_ONLY),
        _field("stalled_lock_acquire", 2, access=RegisterAccess.READ_ONLY),
        _field("stalled_lock_release", 3, access=RegisterAccess.READ_ONLY),
    )
    s2mm_status_fields = (
        *status_fields,
        _field("stalled_stream_starvation", 4, access=RegisterAccess.READ_ONLY),
        _field("stalled_token_or_count_fifo", 5, access=RegisterAccess.READ_ONLY),
    )
    mm2s_status_fields = (
        *status_fields,
        _field("stalled_stream_backpressure", 4, access=RegisterAccess.READ_ONLY),
        _field("stalled_completion_token", 5, access=RegisterAccess.READ_ONLY),
    )
    status_channel = RegisterDimension("channel", channel_count, 4)
    return (
        _pattern(f"{key}.s2mm.control", module, s2mm_base, s2mm_fields, channel),
        _pattern(
            f"{key}.s2mm.{queue_name}",
            module,
            s2mm_base + 4,
            queue_fields,
            channel,
        ),
        _pattern(f"{key}.mm2s.control", module, mm2s_base, mm2s_fields, channel),
        _pattern(
            f"{key}.mm2s.{queue_name}",
            module,
            mm2s_base + 4,
            queue_fields,
            channel,
        ),
        _pattern(
            f"{key}.s2mm.status",
            module,
            s2mm_status,
            s2mm_status_fields,
            status_channel,
        ),
        _pattern(
            f"{key}.mm2s.status",
            module,
            mm2s_status,
            mm2s_status_fields,
            status_channel,
        ),
    )


_DMA_CHANNEL_PATTERNS = (
    *_dma_channel_patterns(
        key="compute_memory.dma.channel",
        module=RegisterModule.COMPUTE_MEMORY,
        s2mm_base=0x1DE00,
        mm2s_base=0x1DE10,
        s2mm_status=0x1DF00,
        mm2s_status=0x1DF10,
        queue_name="start_queue",
        channel_count=2,
        bd_id_bits=4,
    ),
    *_dma_channel_patterns(
        key="memory_tile.dma.channel",
        module=RegisterModule.MEMORY_TILE,
        s2mm_base=0xA0600,
        mm2s_base=0xA0630,
        s2mm_status=0xA0660,
        mm2s_status=0xA0680,
        queue_name="start_queue",
        channel_count=6,
        bd_id_bits=6,
    ),
    *_dma_channel_patterns(
        key="shim_noc.dma.channel",
        module=RegisterModule.SHIM_NOC,
        s2mm_base=0x1D200,
        mm2s_base=0x1D210,
        s2mm_status=0x1D220,
        mm2s_status=0x1D228,
        queue_name="task_queue",
        channel_count=2,
        bd_id_bits=4,
        shim=True,
    ),
)


def _stream_register_patterns(
    *,
    key: str,
    module: RegisterModule,
    base_offset: int,
    master_count: int,
    slave_count: int,
) -> tuple[RegisterPattern, ...]:
    return (
        _pattern(
            f"{key}.stream.master_config",
            module,
            base_offset,
            (
                _field("enable", 31),
                _field("packet_enable", 30),
                _field("drop_header", 7),
                _field("configuration", 0, 7),
            ),
            RegisterDimension("master_port", master_count, 4),
        ),
        _pattern(
            f"{key}.stream.slave_config",
            module,
            base_offset + 0x100,
            (_field("enable", 31), _field("packet_enable", 30)),
            RegisterDimension("slave_port", slave_count, 4),
        ),
        _pattern(
            f"{key}.stream.slave_slot",
            module,
            base_offset + 0x200,
            (
                _field("packet_id", 24, 5),
                _field("packet_mask", 16, 5),
                _field("enable", 8),
                _field("master_select", 4, 2),
                _field("arbiter", 0, 3),
            ),
            RegisterDimension("slave_port", slave_count, 0x10),
            RegisterDimension("slot", 4, 4),
        ),
        *(
            _pattern(
                f"{key}.stream.event_port_selection{word}",
                module,
                base_offset + 0xF00 + word * 4,
                tuple(
                    field
                    for slot in range(4)
                    for field in (
                        _field(f"port{word * 4 + slot}_master", slot * 8 + 5),
                        _field(f"port{word * 4 + slot}_id", slot * 8, 5),
                    )
                ),
            )
            for word in range(2)
        ),
    )


_STREAM_REGISTER_PATTERNS = (
    *_stream_register_patterns(
        key="core",
        module=RegisterModule.CORE,
        base_offset=0x3F000,
        master_count=23,
        slave_count=25,
    ),
    *_stream_register_patterns(
        key="memory_tile",
        module=RegisterModule.MEMORY_TILE,
        base_offset=0xB0000,
        master_count=17,
        slave_count=18,
    ),
    *_stream_register_patterns(
        key="shim_noc",
        module=RegisterModule.SHIM_PL,
        base_offset=0x3F000,
        master_count=22,
        slave_count=23,
    ),
)


def _event_register_patterns(
    *,
    key: str,
    module: RegisterModule,
    base_offset: int,
    event_bits: int,
    broadcast_switch_count: int,
) -> tuple[RegisterPattern, ...]:
    # The pinned aie-rt module definitions and AM025 register database share
    # this layout. Memory tiles have 8-bit events; the other modules use 7.
    # Only the core trace unit supports PC and instruction-execution modes.
    return (
        _pattern(
            f"{key}.timer_control",
            module,
            base_offset,
            (
                _field("reset", 31, access=RegisterAccess.WRITE_ONLY),
                _field("reset_event", 8, event_bits),
            ),
        ),
        _pattern(
            f"{key}.event_generate",
            module,
            base_offset + 0x08,
            (_field("event", 0, event_bits, access=RegisterAccess.WRITE_ONLY),),
        ),
        _pattern(
            f"{key}.event_broadcast",
            module,
            base_offset + 0x10,
            (_field("event", 0, event_bits),),
            RegisterDimension("broadcast_channel", 16, 4),
        ),
        *(
            _pattern(
                f"{key}.event_broadcast.{direction}.{action}",
                module,
                base_offset + 0x50 + direction_index * 0x10 + action_offset,
                (_field("channels", 0, 16, access=access),),
                RegisterDimension("broadcast_switch", broadcast_switch_count, 0x40),
            )
            for direction_index, direction in enumerate(
                ("south", "west", "north", "east")
            )
            for action, action_offset, access in (
                ("set", 0, RegisterAccess.WRITE_ONLY),
                ("clear", 4, RegisterAccess.WRITE_ONLY),
                ("value", 8, RegisterAccess.READ_ONLY),
            )
        ),
        _pattern(
            f"{key}.trace_control0",
            module,
            base_offset + 0xD0,
            (
                _field("stop_event", 24, event_bits),
                _field("start_event", 16, event_bits),
                *((_field("mode", 0, 2),) if module is RegisterModule.CORE else ()),
            ),
        ),
        _pattern(
            f"{key}.trace_control1",
            module,
            base_offset + 0xD4,
            (_field("packet_type", 12, 3), _field("packet_id", 0, 5)),
        ),
        _pattern(
            f"{key}.trace_status",
            module,
            base_offset + 0xD8,
            (
                _field("state", 8, 2, access=RegisterAccess.READ_ONLY),
                _field("mode", 0, 3, access=RegisterAccess.READ_ONLY),
            ),
        ),
        *(
            _pattern(
                f"{key}.trace_event{word}",
                module,
                base_offset + 0xE0 + word * 4,
                tuple(
                    _field(f"event{word * 4 + slot}", slot * 8, event_bits)
                    for slot in range(4)
                ),
            )
            for word in range(2)
        ),
        *(
            _pattern(
                f"{key}.timer_{name}",
                module,
                base_offset + offset,
                (_field("value", 0, 32, access=access),),
            )
            for name, offset, access in (
                ("trigger_low", 0xF0, RegisterAccess.READ_WRITE),
                ("trigger_high", 0xF4, RegisterAccess.READ_WRITE),
                ("low", 0xF8, RegisterAccess.READ_ONLY),
                ("high", 0xFC, RegisterAccess.READ_ONLY),
            )
        ),
        _pattern(
            f"{key}.combo_event_inputs",
            module,
            base_offset + 0x400,
            tuple(
                _field(f"event_{name}", index * 8, event_bits)
                for index, name in enumerate(("a", "b", "c", "d"))
            ),
        ),
        _pattern(
            f"{key}.combo_event_control",
            module,
            base_offset + 0x404,
            tuple(_field(f"combo{index}", index * 8, 2) for index in range(3)),
        ),
        _pattern(
            f"{key}.edge_event_control",
            module,
            base_offset + 0x408,
            tuple(
                field
                for index in range(2)
                for field in (
                    _field(f"event{index}", index * 16, event_bits),
                    _field(f"rising{index}", index * 16 + 9),
                    _field(f"falling{index}", index * 16 + 10),
                )
            ),
        ),
    )


_EVENT_REGISTER_PATTERNS = (
    *_event_register_patterns(
        key="core",
        module=RegisterModule.CORE,
        base_offset=0x34000,
        event_bits=7,
        broadcast_switch_count=1,
    ),
    *_event_register_patterns(
        key="compute_memory",
        module=RegisterModule.COMPUTE_MEMORY,
        base_offset=0x14000,
        event_bits=7,
        broadcast_switch_count=1,
    ),
    *_event_register_patterns(
        key="memory_tile",
        module=RegisterModule.MEMORY_TILE,
        base_offset=0x94000,
        event_bits=8,
        broadcast_switch_count=2,
    ),
    *_event_register_patterns(
        key="shim_pl",
        module=RegisterModule.SHIM_PL,
        base_offset=0x34000,
        event_bits=7,
        broadcast_switch_count=2,
    ),
)


def _lock_pattern(
    key: str,
    module: RegisterModule,
    base_offset: int,
    count: int,
) -> RegisterPattern:
    return _pattern(
        f"{key}.lock.value",
        module,
        base_offset,
        (_field("value", 0, 6),),
        RegisterDimension("lock", count, 0x10),
    )


_FIXED_REGISTER_PATTERNS = (
    _lock_pattern("compute_memory", RegisterModule.COMPUTE_MEMORY, 0x1F000, 16),
    _lock_pattern("memory_tile", RegisterModule.MEMORY_TILE, 0xC0000, 64),
    _lock_pattern("shim_noc", RegisterModule.SHIM_NOC, 0x14000, 16),
    # Reads request an atomic semaphore operation; the result reports success.
    # Delta is the seven-bit two's-complement address encoding. Negative
    # acquisitions subtract credits when enough are available.
    *(
        _pattern(
            f"memory_tile.lock.{operation}",
            RegisterModule.MEMORY_TILE,
            base,
            (_field("success", 0, access=RegisterAccess.READ_ONLY),),
            RegisterDimension("lock", 64, 0x400),
            RegisterDimension("delta", 128, 4),
        )
        for operation, base in (("release", 0xD0000), ("acquire", 0xD0200))
    ),
    _pattern(
        "core.control",
        RegisterModule.CORE,
        0x32000,
        (_field("reset", 1), _field("enable", 0)),
    ),
    *(
        _pattern(
            f"{key}.tile_control.status",
            module,
            address,
            (
                _field("first_header_parity_error", 0, access=RegisterAccess.READ_ONLY),
                _field(
                    "second_header_parity_error", 1, access=RegisterAccess.READ_ONLY
                ),
                _field("slave_error", 2, access=RegisterAccess.READ_ONLY),
                _field("tlast_error", 3, access=RegisterAccess.READ_ONLY),
            ),
        )
        for key, module, address in (
            ("core", RegisterModule.CORE, 0x3FF30),
            ("memory_tile", RegisterModule.MEMORY_TILE, 0xB0F30),
        )
    ),
    _pattern(
        "shim_noc.mux_config",
        RegisterModule.SHIM_NOC,
        0x1F000,
        (
            _field("south7", 14, 2),
            _field("south6", 12, 2),
            _field("south3", 10, 2),
            _field("south2", 8, 2),
        ),
    ),
    _pattern(
        "shim_noc.demux_config",
        RegisterModule.SHIM_NOC,
        0x1F004,
        (
            _field("south5", 10, 2),
            _field("south4", 8, 2),
            _field("south3", 6, 2),
            _field("south2", 4, 2),
        ),
    ),
)


def _stream_ranges(
    tile_kind: TileKind,
    direction: StreamDirection,
    rows: tuple[tuple[StreamPort, int], ...],
) -> tuple[StreamPortRange, ...]:
    ordinal = 0
    result: list[StreamPortRange] = []
    for port, count in rows:
        result.append(StreamPortRange(tile_kind, direction, port, ordinal, count))
        ordinal += count
    return tuple(result)


_STREAM_PORTS = (
    *_stream_ranges(
        TileKind.COMPUTE,
        StreamDirection.MASTER,
        (
            (StreamPort.CORE, 1),
            (StreamPort.DMA, 2),
            (StreamPort.TILE_CONTROL, 1),
            (StreamPort.FIFO, 1),
            (StreamPort.SOUTH, 4),
            (StreamPort.WEST, 4),
            (StreamPort.NORTH, 6),
            (StreamPort.EAST, 4),
        ),
    ),
    *_stream_ranges(
        TileKind.COMPUTE,
        StreamDirection.SLAVE,
        (
            (StreamPort.CORE, 1),
            (StreamPort.DMA, 2),
            (StreamPort.TILE_CONTROL, 1),
            (StreamPort.FIFO, 1),
            (StreamPort.SOUTH, 6),
            (StreamPort.WEST, 4),
            (StreamPort.NORTH, 4),
            (StreamPort.EAST, 4),
            (StreamPort.TRACE, 2),
        ),
    ),
    *_stream_ranges(
        TileKind.MEMORY,
        StreamDirection.MASTER,
        (
            (StreamPort.DMA, 6),
            (StreamPort.TILE_CONTROL, 1),
            (StreamPort.SOUTH, 4),
            (StreamPort.NORTH, 6),
        ),
    ),
    *_stream_ranges(
        TileKind.MEMORY,
        StreamDirection.SLAVE,
        (
            (StreamPort.DMA, 6),
            (StreamPort.TILE_CONTROL, 1),
            (StreamPort.SOUTH, 6),
            (StreamPort.NORTH, 4),
            (StreamPort.TRACE, 1),
        ),
    ),
    *_stream_ranges(
        TileKind.SHIM_NOC,
        StreamDirection.MASTER,
        (
            (StreamPort.TILE_CONTROL, 1),
            (StreamPort.FIFO, 1),
            (StreamPort.SOUTH, 6),
            (StreamPort.WEST, 4),
            (StreamPort.NORTH, 6),
            (StreamPort.EAST, 4),
        ),
    ),
    *_stream_ranges(
        TileKind.SHIM_NOC,
        StreamDirection.SLAVE,
        (
            (StreamPort.TILE_CONTROL, 1),
            (StreamPort.FIFO, 1),
            (StreamPort.SOUTH, 8),
            (StreamPort.WEST, 4),
            (StreamPort.NORTH, 4),
            (StreamPort.EAST, 4),
            (StreamPort.TRACE, 1),
        ),
    ),
)


def _stream_connection(
    kind: TileKind,
    source: StreamPort,
    source_channel: int,
    destination: StreamPort,
    destination_channel: int,
) -> bool:
    """Physical connections from aie-rt's AIE-ML port validity contract."""
    vertical = (StreamPort.NORTH, StreamPort.SOUTH)
    cardinal = (*vertical, StreamPort.WEST, StreamPort.EAST)
    if source is StreamPort.TRACE:
        if kind is TileKind.MEMORY:
            return destination is StreamPort.SOUTH or (
                destination is StreamPort.DMA and destination_channel == 5
            )
        if destination in (StreamPort.FIFO, StreamPort.SOUTH):
            return True
        return destination_channel == 0 and destination in (
            (StreamPort.DMA,)
            if kind is TileKind.COMPUTE
            else (StreamPort.WEST, StreamPort.EAST)
        )
    if source is StreamPort.CORE:
        return destination is not StreamPort.CORE
    if source is StreamPort.DMA:
        return (
            destination is not StreamPort.DMA or source_channel == destination_channel
        )
    if source is StreamPort.TILE_CONTROL:
        if destination is StreamPort.TILE_CONTROL:
            return False
        if destination is StreamPort.DMA:
            return kind is TileKind.MEMORY and destination_channel == 5
        return True
    if kind is TileKind.MEMORY and source in vertical and destination in vertical:
        return source_channel == destination_channel
    if (
        source in cardinal
        and source is destination
        and not (kind is TileKind.SHIM_NOC and source is StreamPort.SOUTH)
    ):
        return source_channel == destination_channel
    return True


_STREAM_PORTS = tuple(
    replace(
        source,
        connections=tuple(
            sum(
                1 << (destination.ordinal + destination_channel)
                for destination in _STREAM_PORTS
                if destination.tile_kind is source.tile_kind
                and destination.direction is StreamDirection.MASTER
                for destination_channel in range(destination.count)
                if _stream_connection(
                    source.tile_kind,
                    source.port,
                    source_channel,
                    destination.port,
                    destination_channel,
                )
            )
            for source_channel in range(source.count)
        ),
    )
    if source.direction is StreamDirection.SLAVE
    else source
    for source in _STREAM_PORTS
)


NPU1_ARRAY_FAMILY = ArrayFamily(
    key="amd.xdna.npu1",
    revision=1,
    architecture=Architecture.AIE2,
    column_count=4,
    row_count=6,
    physical_column_origin=PHYSICAL_COLUMN_ORIGIN,
    column_shift=25,
    row_shift=20,
    core_data_address_bits=20,
    address_generation_granularity_bits=32,
    tiles=(
        TileFacts(
            kind=TileKind.SHIM_NOC,
            first_row=0,
            row_count=1,
            address_row_span=1,
            memory=TileMemoryFacts(
                data_configuration_offset=0,
                local_capacity=0,
                local_load_base=0,
                bank_count=0,
                program_base=0,
                program_capacity=0,
                program_configuration_offset=0,
                load_windows=(),
            ),
            lock_count=16,
            lock_value_minimum=-64,
            lock_value_maximum=63,
            packet_arbiter_count=6,
            packet_master_select_count=4,
            register_modules=(RegisterModule.SHIM_NOC, RegisterModule.SHIM_PL),
            dma=DmaEngineFacts(
                buffer_descriptor_count=16,
                maximum_task_repeat_count=256,
                stream_port=StreamPort.SOUTH,
                memory_to_stream_channels=(3, 7),
                stream_to_memory_channels=(2, 3),
                address_dimension_count=3,
                address_maximum=0x1000000000000,
                address_alignment=4,
                address_encoding_shift=0,
                transfer_length_granularity=4,
                transfer_length_offset=0,
                transfer_length_field=_SHIM_DMA_TRANSFER_LENGTH_FIELD,
                step_size_bits=20,
                wrap_bits=10,
                iteration_bits=6,
                task_queue_depth=4,
                supports_compression=False,
                supports_padding=False,
                supports_out_of_order=True,
                supports_tokens=True,
                supports_tlast_suppression=True,
            ),
        ),
        TileFacts(
            kind=TileKind.MEMORY,
            first_row=1,
            row_count=1,
            address_row_span=1,
            memory=TileMemoryFacts(
                data_configuration_offset=0,
                local_capacity=512 * 1024,
                local_load_base=0x80000,
                bank_count=8,
                program_base=0,
                program_capacity=0,
                program_configuration_offset=0,
                load_windows=(
                    AddressWindow(
                        "west", 0x00000, 512 * 1024, 0, -1, 0, TileKind.MEMORY
                    ),
                    AddressWindow(
                        "self", 0x80000, 512 * 1024, 64, 0, 0, TileKind.MEMORY
                    ),
                    AddressWindow(
                        "east", 0x100000, 512 * 1024, 128, 1, 0, TileKind.MEMORY
                    ),
                ),
            ),
            lock_count=64,
            lock_value_minimum=-64,
            lock_value_maximum=63,
            packet_arbiter_count=6,
            packet_master_select_count=4,
            register_modules=(RegisterModule.MEMORY_TILE,),
            dma=DmaEngineFacts(
                buffer_descriptor_count=48,
                maximum_task_repeat_count=256,
                stream_port=StreamPort.DMA,
                memory_to_stream_channels=tuple(range(6)),
                stream_to_memory_channels=tuple(range(6)),
                address_dimension_count=4,
                address_maximum=0x180000,
                address_alignment=4,
                address_encoding_shift=2,
                transfer_length_granularity=4,
                transfer_length_offset=0,
                transfer_length_field=_MEMORY_DMA_TRANSFER_LENGTH_FIELD,
                step_size_bits=17,
                wrap_bits=10,
                iteration_bits=6,
                task_queue_depth=4,
                supports_compression=True,
                supports_padding=False,
                supports_out_of_order=True,
                supports_tokens=True,
                supports_tlast_suppression=True,
            ),
        ),
        TileFacts(
            kind=TileKind.COMPUTE,
            first_row=2,
            row_count=4,
            address_row_span=1,
            memory=TileMemoryFacts(
                data_configuration_offset=0,
                local_capacity=64 * 1024,
                local_load_base=0x70000,
                bank_count=4,
                vector_alignment=32,
                accumulator_alignment=32,
                program_base=0,
                program_capacity=16 * 1024,
                program_configuration_offset=0x20000,
                load_windows=(
                    AddressWindow(
                        "south", 0x40000, 64 * 1024, 0, 0, -1, TileKind.COMPUTE
                    ),
                    AddressWindow(
                        "west", 0x50000, 64 * 1024, 16, -1, 0, TileKind.COMPUTE
                    ),
                    AddressWindow(
                        "north", 0x60000, 64 * 1024, 32, 0, 1, TileKind.COMPUTE
                    ),
                    AddressWindow(
                        "self", 0x70000, 64 * 1024, 48, 0, 0, TileKind.COMPUTE
                    ),
                ),
            ),
            lock_count=16,
            lock_value_minimum=-64,
            lock_value_maximum=63,
            packet_arbiter_count=6,
            packet_master_select_count=4,
            register_modules=(RegisterModule.CORE, RegisterModule.COMPUTE_MEMORY),
            dma=DmaEngineFacts(
                buffer_descriptor_count=16,
                maximum_task_repeat_count=256,
                stream_port=StreamPort.DMA,
                memory_to_stream_channels=(0, 1),
                stream_to_memory_channels=(0, 1),
                address_dimension_count=3,
                address_maximum=0x20000,
                address_alignment=4,
                address_encoding_shift=2,
                transfer_length_granularity=4,
                transfer_length_offset=0,
                transfer_length_field=_COMPUTE_DMA_TRANSFER_LENGTH_FIELD,
                step_size_bits=13,
                wrap_bits=8,
                iteration_bits=6,
                task_queue_depth=4,
                supports_compression=True,
                supports_padding=False,
                supports_out_of_order=True,
                supports_tokens=True,
                supports_tlast_suppression=True,
            ),
        ),
    ),
    events=(
        EventModuleFacts(
            RegisterModule.CORE,
            128,
            127,
            _NPU1_NAMED_EVENTS[RegisterModule.CORE],
        ),
        EventModuleFacts(
            RegisterModule.COMPUTE_MEMORY,
            128,
            122,
            _NPU1_NAMED_EVENTS[RegisterModule.COMPUTE_MEMORY],
        ),
        EventModuleFacts(
            RegisterModule.MEMORY_TILE,
            161,
            161,
            _NPU1_NAMED_EVENTS[RegisterModule.MEMORY_TILE],
        ),
        EventModuleFacts(
            RegisterModule.SHIM_PL,
            128,
            128,
            _NPU1_NAMED_EVENTS[RegisterModule.SHIM_PL],
        ),
    ),
    stream_ports=_STREAM_PORTS,
    registers=(
        *_COMPUTE_DMA_BD_PATTERNS,
        *_MEMORY_DMA_BD_PATTERNS,
        *_SHIM_DMA_BD_PATTERNS,
        *_DMA_CHANNEL_PATTERNS,
        *_STREAM_REGISTER_PATTERNS,
        *_EVENT_REGISTER_PATTERNS,
        *_FIXED_REGISTER_PATTERNS,
    ),
    provenance=_ARRAY_PROVENANCE,
)

validate_array_family(NPU1_ARRAY_FAMILY)


def npu1_physical_column(relative_column: int) -> int:
    """Maps a family-relative column 0..3 to physical column 1..4."""
    if not 0 <= relative_column < NPU1_ARRAY_FAMILY.column_count:
        raise ValueError(
            f"NPU1 relative column {relative_column} is outside 0.."
            f"{NPU1_ARRAY_FAMILY.column_count - 1}"
        )
    return relative_column + PHYSICAL_COLUMN_ORIGIN


def npu1_relative_column(physical_column: int) -> int:
    """Maps physical column 1..4 to relative column; rejects ShimPL column 0."""
    if physical_column == 0:
        raise ValueError(
            "NPU1 physical column 0 is the raw ShimPL tile and is not placeable"
        )
    relative = physical_column - PHYSICAL_COLUMN_ORIGIN
    if not 0 <= relative < NPU1_ARRAY_FAMILY.column_count:
        raise ValueError(
            f"NPU1 physical column {physical_column} is outside the compiler "
            f"array columns {PHYSICAL_COLUMN_ORIGIN}.."
            f"{PHYSICAL_COLUMN_ORIGIN + NPU1_ARRAY_FAMILY.column_count - 1}"
        )
    return relative


def npu1_tile_kind_at_relative(relative_column: int, row: int) -> TileKind:
    """Returns tile kind at a family-relative coordinate (no ShimPL tile)."""
    return tile_facts_at(NPU1_ARRAY_FAMILY, relative_column, row).kind


def npu1_tile_kind_at_physical(physical_column: int, row: int) -> TileKind:
    """Returns tile kind at an absolute physical coordinate (columns 1..4)."""
    return npu1_tile_kind_at_relative(npu1_relative_column(physical_column), row)


def _validate_tile_offset(row: int, byte_offset: int) -> None:
    if row < 0 or row >= NPU1_ARRAY_FAMILY.row_count:
        raise ValueError(
            f"NPU1 row {row} is outside 0..{NPU1_ARRAY_FAMILY.row_count - 1}"
        )
    if byte_offset < 0 or byte_offset >= 1 << NPU1_ARRAY_FAMILY.row_shift:
        raise ValueError(f"NPU1 tile offset 0x{byte_offset:x} exceeds row aperture")


def npu1_tile_address(relative_column: int, row: int, byte_offset: int = 0) -> int:
    """Forms the absolute tile address for a family-relative column."""
    physical_column = npu1_physical_column(relative_column)
    npu1_tile_kind_at_relative(relative_column, row)
    _validate_tile_offset(row, byte_offset)
    if physical_column != relative_column + NPU1_ARRAY_FAMILY.physical_column_origin:
        raise ValueError("NPU1 physical column origin disagrees with array family")
    return (
        (physical_column << NPU1_ARRAY_FAMILY.column_shift)
        + (row << NPU1_ARRAY_FAMILY.row_shift)
        + byte_offset
    )


def npu1_physical_tile_address(
    physical_column: int, row: int, byte_offset: int = 0
) -> int:
    """Forms the absolute tile address for a physical column 1..4."""
    return npu1_tile_address(npu1_relative_column(physical_column), row, byte_offset)


def npu1_stream_port_range(
    tile_kind: TileKind, direction: StreamDirection, port: StreamPort
) -> StreamPortRange:
    return array_stream_port_range(NPU1_ARRAY_FAMILY, tile_kind, direction, port)


def npu1_stream_port_ordinal(
    tile_kind: TileKind,
    direction: StreamDirection,
    port: StreamPort,
    channel: int,
) -> int:
    return array_stream_port_ordinal(
        NPU1_ARRAY_FAMILY, tile_kind, direction, port, channel
    )


def npu1_stream_destination_channels(
    tile_kind: TileKind,
    source_port: StreamPort,
    source_channel: int,
    destination_port: StreamPort,
) -> int:
    return array_stream_destination_channels(
        NPU1_ARRAY_FAMILY,
        tile_kind,
        source_port,
        source_channel,
        destination_port,
    )


def npu1_stream_connection_legal(
    tile_kind: TileKind,
    source_port: StreamPort,
    source_channel: int,
    destination_port: StreamPort,
    destination_channel: int,
) -> bool:
    return array_is_legal_stream_connection(
        NPU1_ARRAY_FAMILY,
        tile_kind,
        source_port,
        source_channel,
        destination_port,
        destination_channel,
    )


def npu1_validate_stream_connection(
    tile_kind: TileKind,
    source_port: StreamPort,
    source_channel: int,
    destination_port: StreamPort,
    destination_channel: int,
) -> None:
    """Rejects a stream connection forbidden by AIEML port validity rules."""
    if not npu1_stream_connection_legal(
        tile_kind,
        source_port,
        source_channel,
        destination_port,
        destination_channel,
    ):
        raise ValueError(
            f"illegal NPU1 {tile_kind.value} stream connection "
            f"{source_port.value}{source_channel} -> "
            f"{destination_port.value}{destination_channel}"
        )


def npu1_route_hop_legal(
    relative_column: int,
    row: int,
    source_port: StreamPort,
    source_channel: int,
    destination_port: StreamPort,
    destination_channel: int,
) -> bool:
    """Checks a switch hop against tile legality and physical connectivity."""
    return npu1_stream_connection_legal(
        npu1_tile_kind_at_relative(relative_column, row),
        source_port,
        source_channel,
        destination_port,
        destination_channel,
    )


def npu1_event_id(module: RegisterModule, name: str) -> int:
    return array_event_id(NPU1_ARRAY_FAMILY, module, name)


def npu1_event_name(module: RegisterModule, event_id: int) -> str:
    return array_event_name(NPU1_ARRAY_FAMILY, module, event_id)
