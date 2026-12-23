# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Owned complete AIE2 itinerary facts.

Records normalize the scheduling semantics of the handwritten AIE2
``AIE2Schedule.td`` model at the pinned LLVM-AIE revision. LLVM-AIE is an
extraction and differential-testing oracle only; normal Loom builds have no
dependency on its source tree, TableGen, or compiler binaries.

AIE2 keeps its handwritten scheduling model separate from AIE2P's generated
4010-itinerary table: 26 functional-unit definitions (25 registered in
``AIE2Itineraries``; ``EXEC_TRACE_UNIT`` is defined but no stage uses it), the
``MOV_Bypass``/``VEC_Bypass`` forwarding classes, and 276 itineraries.
``II_VNEGADD`` and ``II_VNEGADDf`` are declared in the source without
``InstrItinData`` records or instruction forms and are intentionally absent.
Operand-cycle lists are preserved exactly as written in the source, including
trailing entries beyond an instruction's static operand count.
"""

from __future__ import annotations

from loom.target.arch.amd.xdna.aie.itineraries import (
    stages_from_record,
    timing_from_records,
)
from loom.target.arch.amd.xdna.aie.schedule import (
    Itinerary,
    ScheduleTable,
    validate_schedule_table,
)

# Exact LLVM-AIE revision used as the extraction oracle for the owned records.
LLVM_AIE_SCHEDULE_SOURCE_COMMIT = "a4c2bbf4fdaff89a184e392cc5132ce492a3235c"

_RESOURCE_RECORDS = """\
CM_RM_PORT
CM_WA_PORT
CM_WM_PORT
DC_WM_PORT
DJ_WM_PORT
DN_WM_PORT
DONE_UNIT
EMPTY_FU
EXEC_TRACE_UNIT
LOAD_UNIT_A
M_WM_PORT
PART_WORD_STORE
PROC_BUS
P_RM_PORT
P_WM_PORT
RS_WM_PORT
R_RV_PORT
R_WA_PORT
R_WX_PORT
SEMAPHORE
STORE_UNIT
UPPER_SRS
UPS_UNIT
W_RS_PORT
W_WA_PORT
W_WM_PORT
"""
_RESOURCE_NAMES = tuple(_RESOURCE_RECORDS.splitlines())

_BYPASS_RECORDS = """\
MOV_Bypass
NoBypass
VEC_Bypass
"""
_BYPASS_NAMES = tuple(_BYPASS_RECORDS.splitlines())

_PAYLOAD_RECORDS = """\
1,1,1|-|18:1:-1:0|-|1
1,1|-|7:0:1:0;19:4:-1:0|-|1
1,1,1|-|7:0:1:0;19:4:-1:0|-|1
1,1,1,1,1|-|18:1:-1:0|-|1
1,1,1,1|-|18:1:-1:0|-|1
1,1,1|-|14:1:0:0;10:1:0:0;4:1:0:0;5:1:0:0;3:1:0:0;15:1:-1:0|-|1
1,1,1|-|15:1:0:0;3:1:-1:0|-|1
1,1,1|-|15:1:0:0;4:1:-1:0|-|1
1,1,1|-|15:1:0:0;5:1:-1:0|-|1
1,1,1|-|15:1:0:0;10:1:-1:0|-|1
1,1,1|-|15:1:0:0;14:1:-1:0|-|1
1,1,1|-|15:1:-1:0|-|1
-|-|7:0:3:0;6:3:-1:0|-|1
1,1|-|-|-|1
1,4|-|-|-|1
1,4|-|13:1:-1:0|-|1
1,1,1,1|-|13:1:-1:0|-|1
1|-|13:1:-1:0|-|1
7,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;14:1:0:0;10:1:0:0;4:1:0:0;5:1:0:0;3:1:0:0;17:1:-1:0|5|1
7,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0|5|1
7,1,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0|5|1
7,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;3:1:-1:0|5|1
7,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;4:1:-1:0|5|1
7,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;5:1:-1:0|5|1
7,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;10:1:-1:0|5|1
7,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;14:1:-1:0|5|1
7,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0|5|1
7,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;14:1:0:0;10:1:0:0;4:1:0:0;5:1:0:0;3:1:0:0;17:1:-1:0|5|1
7,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;3:1:-1:0|5|1
7,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;4:1:-1:0|5|1
7,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;5:1:-1:0|5|1
7,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;10:1:-1:0|5|1
7,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;14:1:-1:0|5|1
7,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;17:1:-1:0|5|1
7,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;14:1:0:0;10:1:0:0;4:1:0:0;5:1:0:0;3:1:0:0;17:1:-1:0|5|1
7,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;3:1:-1:0|5|1
7,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;4:1:-1:0|5|1
7,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;5:1:-1:0|5|1
7,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;10:1:-1:0|5|1
7,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;14:1:-1:0|5|1
7,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;17:1:-1:0|5|1
7,1,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;14:1:0:0;10:1:0:0;4:1:0:0;5:1:0:0;3:1:0:0;17:1:-1:0|5|1
7,1,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;3:1:-1:0|5|1
7,1,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;4:1:-1:0|5|1
7,1,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;5:1:-1:0|5|1
7,1,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;10:1:-1:0|5|1
7,1,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;14:1:-1:0|5|1
7,1,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;17:1:-1:0|5|1
7,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0|5|1
7,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;17:1:-1:0|5|1
7,1,1|-|12:1:-1:0;9:1:-1:0;7:0:4:0;17:1:-1:0|5|1
1,1|-|14:1:0:0;10:1:0:0;4:1:0:0;5:1:0:0;3:1:0:0;15:1:-1:0|-|1
1,1|-|14:1:0:0;10:1:0:0;4:1:0:0;5:1:0:0;3:1:0:0;17:1:-1:0|-|1
1,1|-|3:1:-1:0|-|1
1,1|-|4:1:-1:0|-|1
1,1|-|5:1:-1:0|-|1
1,1|-|10:1:-1:0|-|1
1,1|-|14:1:-1:0|-|1
1,1|-|17:1:-1:0|-|1
1,1|-|18:1:-1:0|-|1
1,1,1,1,1|-|13:1:0:0;16:1:-1:0;19:5:0:1|-|1
1,1,1,1,3|-|13:1:0:0;16:1:-1:0;19:5:0:1|-|1
1,1,1,1,1,3|-|13:1:0:0;16:1:-1:0;19:5:0:1|-|1
1,1|-|15:1:0:0;3:1:-1:0|-|1
1,1|-|15:1:0:0;4:1:-1:0|-|1
1,1|-|15:1:0:0;5:1:-1:0|-|1
1,1|-|15:1:0:0;10:1:-1:0|-|1
1,1|-|15:1:0:0;14:1:-1:0|-|1
1,1,1|-|16:1:-1:0;19:5:0:1|-|1
1,1,3|-|16:1:-1:0;19:5:0:1|-|1
1,1,1,3|-|16:1:-1:0;19:5:0:1|-|1
1,1|-|15:1:-1:0|-|1
1,1|-|13:1:0:0;15:1:0:0;14:1:0:0;10:1:0:0;4:1:0:0;5:1:0:0;3:1:-1:0|-|1
1,1|-|13:1:0:0;15:1:0:0;3:1:-1:0|-|1
1,1|-|13:1:0:0;15:1:0:0;4:1:-1:0|-|1
1,1|-|13:1:0:0;15:1:0:0;5:1:-1:0|-|1
1,1|-|13:1:0:0;15:1:0:0;10:1:-1:0|-|1
1,1|-|13:1:0:0;15:1:0:0;14:1:-1:0|-|1
1,1|-|13:1:0:0;15:1:-1:0|-|1
7,8|-|19:7:0:1;7:0:6:0;17:1:-1:0|-|1
2,1|-|13:1:-1:0;15:1:-1:0|-|1
3,1|-|13:1:-1:0;7:0:1:0;15:1:-1:0|-|1
4,1|-|13:1:-1:0;7:0:2:0;15:1:-1:0|-|1
5,1|-|13:1:-1:0;7:0:3:0;15:1:-1:0|-|1
6,1|-|13:1:-1:0;7:0:4:0;15:1:-1:0|-|1
7,1|-|13:1:-1:0;7:0:5:0;15:1:-1:0|-|1
2,1,1|-|7:0:1:0;18:1:-1:0|-|1
-|-|-|-|1
1,1,1|-|-|-|1
1,1,1,1|-|-|-|1
1,1,1,1,1|-|-|-|1
1,1,1|-|11:1:0:1;16:1:0:0;13:1:-1:0;20:1:-1:0|5|1
7,1,1|-|11:7:0:0;7:0:1:0;9:1:-1:0;7:0:4:0;17:1:0:0;16:1:-1:0;20:1:-1:0|5,11|1
1,1,7,1,1|-|11:7:0:0;7:0:1:0;9:1:-1:0;7:0:4:0;17:1:0:0;16:1:-1:0;20:1:-1:0|5,11|1
1,1,1,7,1,1|-|11:7:0:0;7:0:1:0;9:1:-1:0;7:0:4:0;17:1:0:0;16:1:-1:0;20:1:-1:0|5,11|1
1,7,1,1|-|11:7:0:0;7:0:1:0;9:1:-1:0;7:0:4:0;17:1:0:0;16:1:-1:0;20:1:-1:0|5,11|1
1,1,1,1,1|-|11:1:0:1;7:0:1:0;20:1:-1:0|5|1
1,1,1,1,1,1|-|11:1:0:1;7:0:1:0;20:1:-1:0|5|1
1,1|-|16:1:0:0;13:1:-1:0;19:2:0:1|-|1
1,3|-|16:1:0:0;13:1:-1:0;19:2:0:1|-|1
1,1,3|-|16:1:0:0;13:1:-1:0;19:2:0:1|-|1
1,1,1,1|-|11:1:0:1;7:0:1:0;20:1:-1:0|5|1
1,1,1,1|-|11:1:0:1;16:1:0:0;13:1:-1:0;20:1:-1:0|5|1
1,1,1,1,1|-|11:1:0:1;16:1:0:0;13:1:-1:0;20:1:-1:0|5|1
1,1,1,1,1,1|-|11:1:0:1;16:1:0:0;13:1:-1:0;20:1:-1:0|5|1
1,1,1|-|11:1:0:1;7:0:1:0;20:1:-1:0|5|1
1,1|-|12:1:0:0;16:1:0:0;13:1:-1:0;20:1:-1:0|5|1
2,2,1,1|0,1,0|7:0:1:0;25:1:0:0;15:1:-1:0|-|1
5,3,3,1|2,2,2,1|16:1:-1:0;7:0:1:0;0:1:-1:0;7:0:1:0;1:1:-1:0|-|1
6,3,3,1,7,7|-|16:1:-1:0;7:0:1:0;0:1:-1:0;7:0:2:0;1:1:-1:0|-|1
2,1,1|0,0,0|7:0:1:0;25:1:-1:0|-|1
5,3,3,1,1,1|2,2,2,1,1,1|16:1:-1:0;7:0:1:0;0:1:-1:0;7:0:1:0;1:1:-1:0|-|1
6,3,3,1,1,1,7,7|-|16:1:-1:0;7:0:1:0;0:1:-1:0;7:0:2:0;1:1:-1:0|-|1
2,1,1,1|0,0,0,1|7:0:1:0;25:1:-1:0|-|1
2,1|0,1|7:0:1:0;25:1:-1:0|-|1
2,1,1|0,1,1|7:0:1:0;25:1:0:0;2:1:0:0|-|1
2,2,1|0,1,0|7:0:1:0;25:1:0:0;15:1:-1:0|-|1
5|2|7:0:4:0;1:1:-1:0|-|1
6,7,7|-|7:0:5:0;1:1:-1:0|-|1
2,1,1,1|1,0,0|7:0:1:0;15:1:-1:0|-|1
2,1,1,1,1|-|0:1:-1:0;24:1:-1:0|-|1
2,1|-|7:0:1:0;2:1:-1:0|-|1
2,1|1,0|7:0:1:0;2:1:-1:0|-|1
2,1|1,0|7:0:1:0;15:1:-1:0|-|1
2,1,1|0,0,1|7:0:1:0;25:1:-1:0|-|1
2,1,1,1|1,0,1|7:0:1:0;15:1:0:0;14:1:0:0;10:1:0:0;4:1:0:0;5:1:0:0;3:1:-1:0|-|1
2,1,1,1|1,0,1|7:0:1:0;15:1:0:0;3:1:-1:0|-|1
2,1,1,1|1,0,1|7:0:1:0;15:1:0:0;4:1:-1:0|-|1
2,1,1,1|1,0,1|7:0:1:0;15:1:0:0;5:1:-1:0|-|1
2,1,1,1|1,0,1|7:0:1:0;15:1:0:0;10:1:-1:0|-|1
2,1,1,1|1,0,1|7:0:1:0;15:1:0:0;14:1:-1:0|-|1
2,1,1,1|1,0,1|7:0:1:0;15:1:-1:0|-|1
2,1,1,2,1|-|0:1:-1:0;24:1:-1:0|-|1
2,1,1,2,1|-|23:1:-1:0;24:1:-1:0|-|1
2,1,1,1|0,0,1,1|7:0:1:0;25:1:-1:0|-|1
7,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;2:1:-1:0|5|1
9,1,1,7,1,1,8,8,7|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;22:1:-1:0;7:0:1:0;2:1:-1:0|5|1
7,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;24:1:-1:0|5|1
7,1,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;2:1:-1:0|5|1
9,1,1,1,7,1,1,8,8,7|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;22:1:-1:0;7:0:1:0;2:1:-1:0|5|1
7,1,1,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;24:1:-1:0|5|1
7,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;2:1:-1:0|5|1
7,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;2:1:-1:0|5|1
9,1,7,1,1,8,8,7|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;22:1:-1:0;7:0:1:0;2:1:-1:0|5|1
7,1,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;24:1:-1:0|5|1
9,7,1,1,8,8,7|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;22:1:-1:0;7:0:1:0;2:1:-1:0|5|1
7,1,1|-|11:1:0:1;7:0:1:0;9:1:-1:0;7:0:4:0;24:1:-1:0|5|1
7,1,1|-|11:1:0:1|5|1
7,1,1,1,1|-|11:1:0:1|5|1
7,1,1,1,1,1|-|11:1:0:1|5|1
7,1|-|11:1:0:1;23:1:-1:0;9:1:-1:0|5|1
1,1,6|-|11:1:0:1|5|1
1,7,1,5,6|-|11:1:0:1|5|1
1,7,1,5,6,6|-|11:1:0:1|5|1
1,1,6,6|-|11:1:0:1|5|1
7,1,1,1|-|11:1:0:1|5|1
1,7,1,6,5,6|-|11:1:0:1|5|1
1,7,1,6,5,6,6|-|11:1:0:1|5|1
1,1,6,6,6|-|11:1:0:1|5|1
7,1,1,7|-|11:1:0:1|5|1
7,1,1,1,1,7|-|11:1:0:1|5|1
7,1,1,1,1,1,7|-|11:1:0:1|5|1
7,1,1,1,7|-|11:1:0:1|5|1
5,3,1,1,1|2,2,1,1|16:1:-1:0;7:0:3:0;1:1:-1:0|-|1
6,3,1,1,1,7,7|-|16:1:-1:0;7:0:4:0;1:1:-1:0|-|1
2,2,1,1,1|0,1,0,0|7:0:1:0;25:1:0:0;15:1:-1:0|-|1
7,5|-|7:0:1:0;19:6:0:1;7:0:5:0;24:1:0:0;2:1:-1:0|-|1
1,1|-|23:1:-1:0;19:6:0:1|-|1
2,1|-|0:1:-1:0;2:1:-1:0|-|1
5,3|2,1|7:0:4:0;1:1:-1:0|-|1
2,1|1,1|0:1:-1:0;25:1:0:0;2:1:-1:0|-|1
2,1|1,1|0:1:-1:0;2:1:-1:0|-|1
2,1|1,1|7:0:1:0;2:1:-1:0|-|1
2,1|1,1|7:0:1:0;25:1:-1:0|-|1
2,1|1,0|7:0:1:0;25:1:-1:0|-|1
2,1|1,1|0:1:-1:0;25:1:-1:0|-|1
2,1|0,1|0:1:-1:0;25:1:-1:0|-|1
2,1|0,0|7:0:1:0;25:1:-1:0|-|1
5,1,1,1|2,1,1|16:1:-1:0;7:0:3:0;1:1:-1:0|-|1
6,1,1,1,7,7|-|16:1:-1:0;7:0:4:0;1:1:-1:0|-|1
5,3,1|2,2,1|16:1:-1:0;7:0:3:0;1:1:-1:0|-|1
6,3,1,7,7|-|16:1:-1:0;7:0:4:0;1:1:-1:0|-|1
2,1,1,1|-|23:1:-1:0;24:1:-1:0|-|1
2,1,1|0,1,0|7:0:1:0;25:1:-1:0|-|1
2,1,1,1,1|0,0,1,0,1|7:0:1:0;25:1:-1:0|-|1
2,1,1,1|0,0,0,1|7:0:1:0;25:1:0:0;2:1:0:0|-|1
4,1,1,3,1,1,1|-|0:1:0:0;21:1:-1:0;7:0:2:0;24:1:-1:0|-|1
4,1,1,3,1,1,1|-|0:1:0:0;21:1:-1:0;7:0:2:0;25:1:-1:0|-|1
1,1,1,1,1|-|11:1:0:1;0:1:-1:0;20:1:-1:0|5|1
1,1,1,1,1,1,1,1|-|0:1:-1:0;20:1:-1:0;11:1:0:1;7:0:1:0|7|1
1,1,1,1,1,1,1|-|11:1:0:1;23:1:-1:0;20:1:-1:0|5|1
1,1,1,1,1,1,3,1,1,1|-|0:1:0:0;21:1:-1:0;7:0:1:0;11:1:0:1;7:0:1:0;20:1:-1:0|7|1
1,1,1,1,1|-|11:1:0:1;23:1:-1:0;20:1:-1:0|5|1
1,1,1,1,1,1|-|11:1:0:1;0:1:-1:0;20:1:-1:0|5|1
1,1,1,1,1,1,1,1,1|-|0:1:-1:0;20:1:-1:0;11:1:0:1;7:0:1:0|7|1
1,1,1,1,1,1,1,1|-|11:1:0:1;23:1:-1:0;20:1:-1:0|5|1
1,1,1,1,1,1,1,3,1,1,1|-|0:1:0:0;21:1:-1:0;7:0:1:0;11:1:0:1;7:0:1:0;20:1:-1:0|7|1
1,1,1,1,1,1|-|11:1:0:1;23:1:-1:0;20:1:-1:0|5|1
1,1,1|-|11:1:0:1;0:1:-1:0;20:1:-1:0|5|1
1,1,1,1,1,1|-|0:1:-1:0;20:1:-1:0;11:1:0:1;7:0:1:0|7|1
1,1,1,1,1,1,1|-|0:1:-1:0;20:1:-1:0;11:1:0:1;7:0:1:0|7|1
1,1,1,1|-|11:1:0:1;0:1:-1:0;20:1:-1:0|5|1
1,1,1,1,1,3,1,1,1|-|0:1:0:0;21:1:-1:0;7:0:1:0;11:1:0:1;7:0:1:0;20:1:-1:0|7|1
1,1,1,1|-|11:1:0:1;23:1:-1:0;20:1:-1:0|5|1
1,1,1,1,3,1,1,1|-|0:1:0:0;21:1:-1:0;7:0:1:0;11:1:0:1;7:0:1:0;20:1:-1:0|7|1
1,1,1|-|11:1:0:1;23:1:-1:0;20:1:-1:0|5|1
7,7,7|-|7:0:6:0;23:1:-1:0|-|1
3,1,1,1,1,1|-|22:1:-1:0;7:0:1:0;2:1:-1:0|-|1
"""

_ITINERARY_GROUP_RECORDS = """\
II_ABS,II_CLB,II_CLZ,II_EQZ,II_EXTENDs16,II_EXTENDs8,II_EXTENDu16,II_EXTENDu8,II_NEZ
II_ACQ,II_REL
II_ACQ_COND,II_REL_COND
II_ADC,II_DIVS,II_SBC
II_ADD,II_AND,II_ASHL,II_EQ,II_GE,II_GEU,II_LSHL,II_LT,II_LTU,II_NE,II_OR,II_SELEQZ,II_SELNEZ,II_SUB,II_XOR
II_ADD_NC
II_ADD_NC_DC
II_ADD_NC_DJ
II_ADD_NC_DN
II_ADD_NC_M
II_ADD_NC_P
II_ADD_NC_RS
II_DONE
II_EVENT,II_J,II_JNZ,II_JZ,II_MOV_CNTR,II_RET
II_JL
II_JL_IND
II_JNZD
II_J_IND
II_LDA
II_LDA_2D_Q
II_LDA_3D_Q
II_LDA_DC
II_LDA_DJ
II_LDA_DN
II_LDA_M
II_LDA_P
II_LDA_POSTINC_Q
II_LDA_POST_1D
II_LDA_POST_1D_DC
II_LDA_POST_1D_DJ
II_LDA_POST_1D_DN
II_LDA_POST_1D_M
II_LDA_POST_1D_P
II_LDA_POST_1D_R
II_LDA_POST_2D
II_LDA_POST_2D_DC
II_LDA_POST_2D_DJ
II_LDA_POST_2D_DN
II_LDA_POST_2D_M
II_LDA_POST_2D_P
II_LDA_POST_2D_R
II_LDA_POST_3D
II_LDA_POST_3D_DC
II_LDA_POST_3D_DJ
II_LDA_POST_3D_DN
II_LDA_POST_3D_M
II_LDA_POST_3D_P
II_LDA_POST_3D_R
II_LDA_Q
II_LDA_R
II_LDA_TM
II_MOV
II_MOVA
II_MOVA_DC
II_MOVA_DJ
II_MOVA_DN
II_MOVA_M
II_MOVA_P
II_MOVA_R
II_MOVX
II_MOV_CPH_B
II_MOV_CPH_NB
II_MOV_CPH_NB_TLAST_REG
II_MOV_DC
II_MOV_DJ
II_MOV_DN
II_MOV_M
II_MOV_P
II_MOV_PH_B
II_MOV_PH_NB
II_MOV_PH_NB_TLAST_REG
II_MOV_RS
II_MOV_SCL
II_MOV_SCL_DC
II_MOV_SCL_DJ
II_MOV_SCL_DN
II_MOV_SCL_M
II_MOV_SCL_P
II_MOV_SCL_RS
II_MOV_SS
II_MOVd1
II_MOVd2
II_MOVd3
II_MOVd4
II_MOVd5
II_MOVd6
II_MUL
II_NOP
II_PADD
II_PADD_2D
II_PADD_3D
II_ST
II_STHB
II_STHB_2D
II_STHB_3D
II_STHB_POST_1D
II_ST_2D_Q
II_ST_3D_Q
II_ST_MS
II_ST_MS_NB
II_ST_MS_NB_TLAST_REG
II_ST_POSTINC_Q
II_ST_POST_1D
II_ST_POST_2D
II_ST_POST_3D
II_ST_Q
II_ST_TM
II_VABS_GTZ
II_VACC
II_VACCf
II_VADD,II_VBLOG,II_VSUB
II_VADDMAC
II_VADDMACf
II_VADDSUB,II_VSEL,II_VSHIFT
II_VBCST,II_VMOV_W_WML_Q,II_VMOV_W_WML_WMH
II_VBCSTSHFL
II_VBNEG_LTZ,II_VNEG_GTZ
II_VCLR
II_VCLRf
II_VCMP
II_VCONV
II_VCONVfp32bf16
II_VCONVfp32bf16_WL,II_VMOV_W_CM_WML,II_VMOV_X_BM_XM
II_VEQZ
II_VEXTBCST,II_VPUSH_HI
II_VEXTRACT
II_VEXTRACT_DC
II_VEXTRACT_DJ
II_VEXTRACT_DN
II_VEXTRACT_M
II_VEXTRACT_P
II_VEXTRACT_RS
II_VFLOORs32bf16_AM
II_VFLOORs32bf16_W
II_VINSERT
II_VLDA_2D_AM,II_VLDA_2D_CONV
II_VLDA_2D_UPS
II_VLDA_2D_W
II_VLDA_3D_AM,II_VLDA_3D_CONV
II_VLDA_3D_UPS
II_VLDA_3D_W
II_VLDA_AM,II_VLDA_CONV
II_VLDA_POSTINC_AM,II_VLDA_POSTINC_CONV
II_VLDA_POSTINC_UPS
II_VLDA_POSTINC_W
II_VLDA_UPS
II_VLDA_W
II_VLDB,II_VLDB_PTR
II_VLDB_2D,II_VLDB_PTR_2D
II_VLDB_3D,II_VLDB_PTR_3D
II_VLDB_4X
II_VLDB_COMPR_FILL
II_VLDB_COMPR_PEEK
II_VLDB_COMPR_POP
II_VLDB_COMPR_RESET,II_VLDB_SPARSE_FILL
II_VLDB_POSTINC,II_VLDB_PTR_POSTINC
II_VLDB_SPARSE_PEEK
II_VLDB_SPARSE_POP
II_VLDB_SPARSE_RESET
II_VLDB_UNPACK
II_VLDB_UNPACK_2D
II_VLDB_UNPACK_3D
II_VLDB_UNPACK_POSTINC
II_VMAC,II_VMSC,II_VNEGMAC,II_VNEGMSC
II_VMACf,II_VMSCf
II_VMAXDIFF_LT,II_VMAX_LT,II_VMIN_GE,II_VSUB_CMP
II_VMOV_CASCADE_READ
II_VMOV_CASCADE_WRITE
II_VMOV_CM
II_VMOV_D
II_VMOV_W,II_VMOV_X
II_VMOV_W_CM_CM,II_VMOV_X_BM_BM
II_VMOV_W_CM_WMH
II_VMOV_W_Q_WMH,II_VMOV_W_WMH_Q,II_VMOV_W_WMH_WMH
II_VMOV_W_Q_WML,II_VMOV_W_WMH_WML
II_VMOV_W_WMH_CM
II_VMOV_W_WML_CM,II_VMOV_X_XM_BM
II_VMOV_W_WML_WML,II_VMOV_X_XM_XM
II_VMUL,II_VNEGMUL
II_VMULf,II_VNEGMULf
II_VNEG
II_VNEGf
II_VPACK
II_VPUSH_LO
II_VSHIFT_ALIGN
II_VSHUFFLE
II_VSRS
II_VSRSM
II_VST_2D_AM
II_VST_2D_CONV
II_VST_2D_PACK
II_VST_2D_SRS
II_VST_2D_W,II_VST_PACK
II_VST_3D_AM
II_VST_3D_CONV
II_VST_3D_PACK
II_VST_3D_SRS
II_VST_3D_W,II_VST_PACK_POSTINC
II_VST_AM
II_VST_CONV
II_VST_CONV_POSTINC
II_VST_POSTINC_AM
II_VST_POSTINC_SRS
II_VST_POSTINC_W
II_VST_SRS
II_VST_W
II_VUNPACK
II_VUPS
"""


def _parse_itineraries() -> tuple[Itinerary, ...]:
    payload_records = _PAYLOAD_RECORDS.splitlines()
    group_records = _ITINERARY_GROUP_RECORDS.splitlines()
    if len(payload_records) != len(group_records):
        raise ValueError("AIE2 schedule payload and name-group counts differ")
    itineraries = []
    for payload_record, group_record in zip(
        payload_records, group_records, strict=True
    ):
        operands, bypasses, pipeline, memory, micro_ops = payload_record.split("|")
        stages = stages_from_record(pipeline, _RESOURCE_NAMES)
        timing = timing_from_records(
            operands, bypasses, memory, micro_ops, _BYPASS_NAMES
        )
        itineraries.extend(
            Itinerary(name, stages, *timing) for name in group_record.split(",")
        )
    return tuple(sorted(itineraries, key=lambda row: row.name))


CORE_SCHEDULE_TABLE = ScheduleTable(
    oracle_source_commit=LLVM_AIE_SCHEDULE_SOURCE_COMMIT,
    resources=_RESOURCE_NAMES,
    bypasses=_BYPASS_NAMES,
    itineraries=_parse_itineraries(),
)

validate_schedule_table(CORE_SCHEDULE_TABLE)
