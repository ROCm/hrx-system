# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Owned AIE2 (Phoenix/NPU1) register, adapter, stack, and ABI facts.

The compact records normalize the physical llvm-aie AIE2 register model at the
revision pinned by :mod:`core_encoding_data` (a4c2bbf4fdaff89a184e392cc5132ce492a3235c).
LLVM-AIE is an extraction and differential-testing oracle only; normal Loom
builds have no dependency on LLVM, its TableGen runtime, or its source tree.

AIE2 is kept separate from AIE2P: 32 scalar registers, p0-p7 pointers,
m/dn/dj/dc modifiers, s0-s3 shifts, q0-q3 masks with ql/qh halves, w/x/y vector
banks, 256-bit am*/512-bit bm*/1024-bit cm* accumulators, and the AIE2 control
and status registers. AIE2P-only state is intentionally absent: no BFP/MX
exponent registers or e*/qex*/qey* sparse-expansion state, no FIFO bank,
no 2048-bit DM accumulators (`DMb`/`DMh` definitions in the AIE2 TableGen are
unreferenced legacy defs and are excluded), no pe2_ads, no l8-l15 predicate
extension (AIE2 has l0-l7 only), and no AIE2P-only control/status aliases
(`crF2BMask`, `crFPCnv*`, `crFPNlfMask`, `srFifo_*`, `srF2BFlags`, `srsSign*`,
`upsSign*`, `packSign*`, `vaddSign*`, `unpackSign*`). Unknown forms are absent
rather than aliased onto another generation.
"""

from __future__ import annotations

from dataclasses import dataclass

from loom.target.arch.amd.xdna.aie.machine import (
    MachineTable,
    PhysicalRegister,
    RegisterAdapter,
    RegisterClass,
    implicit_register_operands,
    pack_register_encodings,
    validate_machine_table,
)
from loom.target.arch.amd.xdna.aie.machine_records import (
    immediates_from_records,
    machine_forms_from_records,
    register_adapters_from_records,
    register_classes_from_records,
    subregisters_from_record,
)
from loom.target.arch.amd.xdna.aie2.core_encoding_data import (
    CORE_ENCODING_TABLE,
)
from loom.target.arch.amd.xdna.aie2.core_machine_form_data import (
    CORE_MACHINE_FORM_RECORDS,
)

# Source provenance for the AIE2 register/ABI facts below.
LLVM_AIE_REGISTER_SOURCE_COMMIT = "a4c2bbf4fdaff89a184e392cc5132ce492a3235c"

# AIE2 register banks have 256-bit vector/accumulator alignment (AIE2P is 512).
MAX_VECTOR_ALIGNMENT_BITS = 256

_ATOMIC_UNIT_NAME_RECORDS = """\
CORE_ID
DP
LC
LE
LS
SP
amhh0
amhh1
amhh2
amhh3
amhh4
amhh5
amhh6
amhh7
amhh8
amhl0
amhl1
amhl2
amhl3
amhl4
amhl5
amhl6
amhl7
amhl8
amlh0
amlh1
amlh2
amlh3
amlh4
amlh5
amlh6
amlh7
amlh8
amll0
amll1
amll2
amll3
amll4
amll5
amll6
amll7
amll8
crF2FMask
crF2IMask
crFPMask
crMCDEn
crPackSign
crRnd
crSCDEn
crSRSSign
crSat
crUPSSign
crUnpackSign
crVaddSign
dc0
dc1
dc2
dc3
dc4
dc5
dc6
dc7
dj0
dj1
dj2
dj3
dj4
dj5
dj6
dj7
dn0
dn1
dn2
dn3
dn4
dn5
dn6
dn7
lr
m0
m1
m2
m3
m4
m5
m6
m7
p0
p1
p2
p3
p4
p5
p6
p7
qh0
qh1
qh2
qh3
ql0
ql1
ql2
ql3
r0
r1
r10
r11
r12
r13
r14
r15
r16
r17
r18
r19
r2
r20
r21
r22
r23
r24
r25
r26
r27
r28
r29
r3
r30
r31
r4
r5
r6
r7
r8
r9
s0
s1
s2
s3
srCarry
srCompr_uf
srF2FFlags
srF2IFlags
srFPFlags
srMS0
srSRS_of
srSS0
srSparse_of
srUPS_of
tile_cntr
wh0
wh1
wh10
wh11
wh2
wh3
wh4
wh5
wh6
wh7
wh8
wh9
wl0
wl1
wl10
wl11
wl2
wl3
wl4
wl5
wl6
wl7
wl8
wl9
"""

_PHYSICAL_REGISTER_RECORDS = """\
CORE_ID|CORE_ID|55|0|
DP|dp|23|1|
LC|lc|87|2|
LE|le|71|3|
LS|ls|7|4|
SP|sp|103|5|
amhh0|amhh0|3|6|
amhh1|amhh1|7|7|
amhh2|amhh2|11|8|
amhh3|amhh3|15|9|
amhh4|amhh4|19|10|
amhh5|amhh5|23|11|
amhh6|amhh6|27|12|
amhh7|amhh7|31|13|
amhh8|amhh8|35|14|
amhl0|amhl0|2|15|
amhl1|amhl1|6|16|
amhl2|amhl2|10|17|
amhl3|amhl3|14|18|
amhl4|amhl4|18|19|
amhl5|amhl5|22|20|
amhl6|amhl6|26|21|
amhl7|amhl7|30|22|
amhl8|amhl8|34|23|
amlh0|amlh0|1|24|
amlh1|amlh1|5|25|
amlh2|amlh2|9|26|
amlh3|amlh3|13|27|
amlh4|amlh4|17|28|
amlh5|amlh5|21|29|
amlh6|amlh6|25|30|
amlh7|amlh7|29|31|
amlh8|amlh8|33|32|
amll0|amll0|0|33|
amll1|amll1|4|34|
amll2|amll2|8|35|
amll3|amll3|12|36|
amll4|amll4|16|37|
amll5|amll5|20|38|
amll6|amll6|24|39|
amll7|amll7|28|40|
amll8|amll8|32|41|
bmh0|bmh0|1|6,15|amhl0:sub_256_lo,amhh0:sub_256_hi
bmh1|bmh1|3|7,16|amhl1:sub_256_lo,amhh1:sub_256_hi
bmh2|bmh2|5|8,17|amhl2:sub_256_lo,amhh2:sub_256_hi
bmh3|bmh3|7|9,18|amhl3:sub_256_lo,amhh3:sub_256_hi
bmh4|bmh4|9|10,19|amhl4:sub_256_lo,amhh4:sub_256_hi
bmh5|bmh5|11|11,20|amhl5:sub_256_lo,amhh5:sub_256_hi
bmh6|bmh6|13|12,21|amhl6:sub_256_lo,amhh6:sub_256_hi
bmh7|bmh7|15|13,22|amhl7:sub_256_lo,amhh7:sub_256_hi
bmh8|bmh8|17|14,23|amhl8:sub_256_lo,amhh8:sub_256_hi
bml0|bml0|0|24,33|amll0:sub_256_lo,amlh0:sub_256_hi
bml1|bml1|2|25,34|amll1:sub_256_lo,amlh1:sub_256_hi
bml2|bml2|4|26,35|amll2:sub_256_lo,amlh2:sub_256_hi
bml3|bml3|6|27,36|amll3:sub_256_lo,amlh3:sub_256_hi
bml4|bml4|8|28,37|amll4:sub_256_lo,amlh4:sub_256_hi
bml5|bml5|10|29,38|amll5:sub_256_lo,amlh5:sub_256_hi
bml6|bml6|12|30,39|amll6:sub_256_lo,amlh6:sub_256_hi
bml7|bml7|14|31,40|amll7:sub_256_lo,amlh7:sub_256_hi
bml8|bml8|16|32,41|amll8:sub_256_lo,amlh8:sub_256_hi
cm0|cm0|0|6,15,24,33|bml0:sub_512_lo,bmh0:sub_512_hi
cm1|cm1|1|7,16,25,34|bml1:sub_512_lo,bmh1:sub_512_hi
cm2|cm2|2|8,17,26,35|bml2:sub_512_lo,bmh2:sub_512_hi
cm3|cm3|3|9,18,27,36|bml3:sub_512_lo,bmh3:sub_512_hi
cm4|cm4|4|10,19,28,37|bml4:sub_512_lo,bmh4:sub_512_hi
cm5|cm5|5|11,20,29,38|bml5:sub_512_lo,bmh5:sub_512_hi
cm6|cm6|6|12,21,30,39|bml6:sub_512_lo,bmh6:sub_512_hi
cm7|cm7|7|13,22,31,40|bml7:sub_512_lo,bmh7:sub_512_hi
cm8|cm8|8|14,23,32,41|bml8:sub_512_lo,bmh8:sub_512_hi
crF2FMask|crF2FMask|1|42|
crF2IMask|crF2IMask|2|43|
crFPMask|crFPMask|3|44|
crMCDEn|crMCDEn|4|45|
crPackSign|crPackSign|5|46|
crRnd|crRnd|6|47|
crSCDEn|crSCDEn|7|48|
crSRSSign|crSRSSign|8|49|
crSat|crSat|9|50|
crUPSSign|crUPSSign|10|51|
crUnpackSign|crUnpackSign|11|52|
crVaddSign|crVaddSign|0|53|
d0|d0|0|54,62,70,79|m0:sub_mod,dn0:sub_dim_size,dj0:sub_dim_stride,dc0:sub_dim_count
d0_3d|d0|0|54,58,62,66,70,74,79,83|d0:sub_lo_dim,d4:sub_hi_dim
d1|d1|1|55,63,71,80|m1:sub_mod,dn1:sub_dim_size,dj1:sub_dim_stride,dc1:sub_dim_count
d1_3d|d1|1|55,59,63,67,71,75,80,84|d1:sub_lo_dim,d5:sub_hi_dim
d2|d2|2|56,64,72,81|m2:sub_mod,dn2:sub_dim_size,dj2:sub_dim_stride,dc2:sub_dim_count
d2_3d|d2|2|56,60,64,68,72,76,81,85|d2:sub_lo_dim,d6:sub_hi_dim
d3|d3|3|57,65,73,82|m3:sub_mod,dn3:sub_dim_size,dj3:sub_dim_stride,dc3:sub_dim_count
d3_3d|d3|3|57,61,65,69,73,77,82,86|d3:sub_lo_dim,d7:sub_hi_dim
d4|d4|4|58,66,74,83|m4:sub_mod,dn4:sub_dim_size,dj4:sub_dim_stride,dc4:sub_dim_count
d5|d5|5|59,67,75,84|m5:sub_mod,dn5:sub_dim_size,dj5:sub_dim_stride,dc5:sub_dim_count
d6|d6|6|60,68,76,85|m6:sub_mod,dn6:sub_dim_size,dj6:sub_dim_stride,dc6:sub_dim_count
d7|d7|7|61,69,77,86|m7:sub_mod,dn7:sub_dim_size,dj7:sub_dim_stride,dc7:sub_dim_count
dc0|dc0|0|54|
dc1|dc1|1|55|
dc2|dc2|2|56|
dc3|dc3|3|57|
dc4|dc4|4|58|
dc5|dc5|5|59|
dc6|dc6|6|60|
dc7|dc7|7|61|
dj0|dj0|0|62|
dj1|dj1|1|63|
dj2|dj2|2|64|
dj3|dj3|3|65|
dj4|dj4|4|66|
dj5|dj5|5|67|
dj6|dj6|6|68|
dj7|dj7|7|69|
dn0|dn0|0|70|
dn1|dn1|1|71|
dn2|dn2|2|72|
dn3|dn3|3|73|
dn4|dn4|4|74|
dn5|dn5|5|75|
dn6|dn6|6|76|
dn7|dn7|7|77|
l0|r17:r16|0|111,112|r16:sub_l_even,r17:sub_l_odd
l1|r19:r18|1|113,114|r18:sub_l_even,r19:sub_l_odd
l2|r21:r20|2|116,117|r20:sub_l_even,r21:sub_l_odd
l3|r23:r22|3|118,119|r22:sub_l_even,r23:sub_l_odd
l4|r25:r24|4|120,121|r24:sub_l_even,r25:sub_l_odd
l5|r27:r26|5|122,123|r26:sub_l_even,r27:sub_l_odd
l6|r29:r28|6|124,125|r28:sub_l_even,r29:sub_l_odd
l7|r31:r30|7|127,128|r30:sub_l_even,r31:sub_l_odd
lr|lr|39|78|
m0|m0|0|79|
m1|m1|1|80|
m2|m2|2|81|
m3|m3|3|82|
m4|m4|4|83|
m5|m5|5|84|
m6|m6|6|85|
m7|m7|7|86|
p0|p0|0|87|
p1|p1|1|88|
p2|p2|2|89|
p3|p3|3|90|
p4|p4|4|91|
p5|p5|5|92|
p6|p6|6|93|
p7|p7|7|94|
q0|q0|0|95,99|ql0:sub_lo_mask,qh0:sub_hi_mask
q1|q1|1|96,100|ql1:sub_lo_mask,qh1:sub_hi_mask
q2|q2|2|97,101|ql2:sub_lo_mask,qh2:sub_hi_mask
q3|q3|3|98,102|ql3:sub_lo_mask,qh3:sub_hi_mask
qh0|qh0|0|95|
qh1|qh1|1|96|
qh2|qh2|2|97|
qh3|qh3|3|98|
ql0|ql0|0|99|
ql1|ql1|1|100|
ql2|ql2|2|101|
ql3|ql3|3|102|
qwh0|qwh0|0|95,150|qh0:sub_q,wh0:sub_w
qwh1|qwh1|1|96,151|qh1:sub_q,wh1:sub_w
qwh2|qwh2|2|97,154|qh2:sub_q,wh2:sub_w
qwh3|qwh3|3|98,155|qh3:sub_q,wh3:sub_w
qwl0|qwl0|0|99,162|ql0:sub_q,wl0:sub_w
qwl1|qwl1|1|100,163|ql1:sub_q,wl1:sub_w
qwl2|qwl2|2|101,166|ql2:sub_q,wl2:sub_w
qwl3|qwl3|3|102,167|ql3:sub_q,wl3:sub_w
qx0|qx0|0|95,99,150,162|x0:sub_sparse_x,q0:sub_sparse_q
qx1|qx1|1|96,100,151,163|x1:sub_sparse_x,q1:sub_sparse_q
qx2|qx2|2|97,101,154,166|x2:sub_sparse_x,q2:sub_sparse_q
qx3|qx3|3|98,102,155,167|x3:sub_sparse_x,q3:sub_sparse_q
r0|r0|0|103|
r1|r1|1|104|
r10|r10|10|105|
r11|r11|11|106|
r12|r12|12|107|
r13|r13|13|108|
r14|r14|14|109|
r15|r15|15|110|
r16|r16|16|111|
r17|r17|17|112|
r18|r18|18|113|
r19|r19|19|114|
r2|r2|2|115|
r20|r20|20|116|
r21|r21|21|117|
r22|r22|22|118|
r23|r23|23|119|
r24|r24|24|120|
r25|r25|25|121|
r26|r26|26|122|
r27|r27|27|123|
r28|r28|28|124|
r29|r29|29|125|
r3|r3|3|126|
r30|r30|30|127|
r31|r31|31|128|
r4|r4|4|129|
r5|r5|5|130|
r6|r6|6|131|
r7|r7|7|132|
r8|r8|8|133|
r9|r9|9|134|
s0|s0|0|135|
s1|s1|1|136|
s2|s2|2|137|
s3|s3|3|138|
srCarry|srCarry|0|139|
srCompr_uf|srCompr_uf|1|140|
srF2FFlags|srF2FFlags|2|141|
srF2IFlags|srF2IFlags|3|142|
srFPFlags|srFPFlags|4|143|
srMS0|srMS0|5|144|
srSRS_of|srSRS_of|6|145|
srSS0|srSS0|7|146|
srSparse_of|srSparse_of|8|147|
srUPS_of|srUPS_of|9|148|
tile_cntr|tile_cntr|0|149|
wh0|wh0|1|150|
wh1|wh1|3|151|
wh10|wh10|21|152|
wh11|wh11|23|153|
wh2|wh2|5|154|
wh3|wh3|7|155|
wh4|wh4|9|156|
wh5|wh5|11|157|
wh6|wh6|13|158|
wh7|wh7|15|159|
wh8|wh8|17|160|
wh9|wh9|19|161|
wl0|wl0|0|162|
wl1|wl1|2|163|
wl10|wl10|20|164|
wl11|wl11|22|165|
wl2|wl2|4|166|
wl3|wl3|6|167|
wl4|wl4|8|168|
wl5|wl5|10|169|
wl6|wl6|12|170|
wl7|wl7|14|171|
wl8|wl8|16|172|
wl9|wl9|18|173|
x0|x0|0|150,162|wl0:sub_256_lo,wh0:sub_256_hi
x1|x1|1|151,163|wl1:sub_256_lo,wh1:sub_256_hi
x10|x10|10|152,164|wl10:sub_256_lo,wh10:sub_256_hi
x11|x11|11|153,165|wl11:sub_256_lo,wh11:sub_256_hi
x2|x2|2|154,166|wl2:sub_256_lo,wh2:sub_256_hi
x3|x3|3|155,167|wl3:sub_256_lo,wh3:sub_256_hi
x4|x4|4|156,168|wl4:sub_256_lo,wh4:sub_256_hi
x5|x5|5|157,169|wl5:sub_256_lo,wh5:sub_256_hi
x6|x6|6|158,170|wl6:sub_256_lo,wh6:sub_256_hi
x7|x7|7|159,171|wl7:sub_256_lo,wh7:sub_256_hi
x8|x8|8|160,172|wl8:sub_256_lo,wh8:sub_256_hi
x9|x9|9|161,173|wl9:sub_256_lo,wh9:sub_256_hi
y2|y2|0|156,157,168,169|x4:sub_512_lo,x5:sub_512_hi
y3|y3|1|158,159,170,171|x6:sub_512_lo,x7:sub_512_hi
y4|y4|2|160,161,172,173|x8:sub_512_lo,x9:sub_512_hi
y5|y5|3|152,153,164,165|x10:sub_512_lo,x11:sub_512_hi
"""

_REGISTER_LAYOUT_RECORDS = (
    (20, 32, 32, 32),
    (32, 32, 32, 32),
    (64, 64, 64, 32),
    (80, 32, 128, 32),
    (128, 128, 128, 128),
    (160, 32, 256, 32),
    (256, 256, 256, 256),
    (512, 512, 512, 256),
    (640, 640, 640, 256),
    (1024, 1024, 1024, 256),
)

_VALUE_TYPE_GROUPS = (
    ("i20",),
    ("i32",),
    ("i64", "v8i8", "v4i16", "v4bf16", "v2i32"),
    ("v128i8", "v64i16", "v64bf16", "v32i32", "v32f32"),
    ("v16i64",),
    ("v16i8", "v8i16", "v8bf16", "v4i32", "v4f32", "i128"),
    ("v32i8", "v16i16", "v16bf16", "v8f32", "v8i32"),
    ("v4i64",),
    ("v64i8", "v32i16", "v32bf16", "v16i32", "v16f32"),
    ("v8i1", "v16i1", "bf16", "i20", "v2bf16", "i32", "f32", "v4i8", "v2i16"),
    ("v8i64", "v16f32"),
)

_REGISTER_CLASS_RECORDS = """\
ACC1024|9|4|7|cm0,cm1,cm2,cm3,cm4,cm5,cm6,cm7,cm8
ACC256|6|7|7|amhh0,amhh1,amhh2,amhh3,amhh4,amhh5,amhh6,amhh7,amhh8,amhl0,amhl1,amhl2,amhl3,amhl4,amhl5,amhl6,amhl7,amhl8,amlh0,amlh1,amlh2,amlh3,amlh4,amlh5,amlh6,amlh7,amlh8,amll0,amll1,amll2,amll3,amll4,amll5,amll6,amll7,amll8
ACC512|7|10|7|bmh0,bmh1,bmh2,bmh3,bmh4,bmh5,bmh6,bmh7,bmh8,bml0,bml1,bml2,bml3,bml4,bml5,bml6,bml7,bml8
SPARSEVEC640|8|1|3|qx0,qx2,qx1,qx3
VEC1024|9|3|7|y2,y3,y4,y5
VEC128|4|5|7|q0,q2,q1,q3
VEC256|6|6|7|wh0,wh2,wh4,wh6,wh8,wh10,wh1,wh3,wh5,wh7,wh9,wh11,wl0,wl2,wl4,wl6,wl8,wl10,wl1,wl3,wl5,wl7,wl9,wl11
VEC512|7|8|7|x0,x2,x4,x6,x8,x10,x1,x3,x5,x7,x9,x11
eAMHH|6|7|7|amhh0,amhh1,amhh2,amhh3,amhh4,amhh5,amhh6,amhh7,amhh8
eAMHL|6|7|7|amhl0,amhl1,amhl2,amhl3,amhl4,amhl5,amhl6,amhl7,amhl8
eAMLH|6|7|7|amlh0,amlh1,amlh2,amlh3,amlh4,amlh5,amlh6,amlh7,amlh8
eAMLL|6|7|7|amll0,amll1,amll2,amll3,amll4,amll5,amll6,amll7,amll8
eBMH|7|10|7|bmh0,bmh1,bmh2,bmh3,bmh4,bmh5,bmh6,bmh7,bmh8
eBML|7|10|7|bml0,bml1,bml2,bml3,bml4,bml5,bml6,bml7,bml8
eBMSH|7|10|7|bmh0,bmh1,bmh2,bmh3,bmh4,bmh5,bmh6,bmh7
eBMSL|7|10|7|bml0,bml1,bml2,bml3,bml4,bml5,bml6,bml7
eCM|9|4|7|cm0,cm1,cm2,cm3,cm4,cm5,cm6,cm7,cm8
eD|3|0|7|d0,d1,d2,d3,d4,d5,d6,d7
eDC|0|0|7|dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7
eDCH|0|0|7|dc4,dc5,dc6,dc7
eDCL|0|0|7|dc0,dc1,dc2,dc3
eDC_as_32Bit|1|9|7|dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7
eDJ|0|0|7|dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7
eDJH|0|0|7|dj4,dj5,dj6,dj7
eDJL|0|0|7|dj0,dj1,dj2,dj3
eDJ_as_32Bit|1|9|7|dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7
eDN|0|0|7|dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7
eDN0|0|0|7|dn0
eDNH|0|0|7|dn4,dn5,dn6,dn7
eDNL|0|0|7|dn0,dn1,dn2,dn3
eDN_as_32Bit|1|9|7|dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7
eDS|5|0|7|d0_3d,d1_3d,d2_3d,d3_3d
eL|2|2|7|l0,l1,l2,l3,l4,l5,l6,l7
eM|0|0|7|m0,m1,m2,m3,m4,m5,m6,m7
eM_as_32Bit|1|9|7|m0,m1,m2,m3,m4,m5,m6,m7
eP|0|0|7|p0,p1,p2,p3,p4,p5,p6,p7
eP_TC|0|0|7|p0,p1,p2,p3,p4,p5
eP_as_32Bit|1|9|7|p0,p1,p2,p3,p4,p5,p6,p7
ePmDm|0|0|3|p0,p1,p2,p3,p4,p5,p6,p7,dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7,dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7,m0,m1,m2,m3,m4,m5,m6,m7
eQQEs|4|5|7|q0,q2
eQQOs|4|5|7|q1,q3
eQQXEs|8|1|3|qx0,qx2
eQQXOs|8|1|3|qx1,qx3
eQXHEs|1|9|6|qwh0,qwh2
eQXHOs|1|9|6|qwh1,qwh3
eQXLEs|1|9|6|qwl0,qwl2
eQXLOs|1|9|6|qwl1,qwl3
eR|1|9|7|r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31
eR26|1|9|7|r26
eR27|1|9|7|r27
eR28|1|9|7|r28
eR29|1|9|7|r29
eR31|1|9|7|r31
eRCR|1|9|3|crSat,crRnd,crFPMask,crF2IMask,crF2FMask,crSRSSign,crUPSSign,crPackSign,crUnpackSign,crVaddSign,crSCDEn,crMCDEn,r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31
eRLC|1|9|3|r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31,LC
eRS4|1|9|7|r16,r17,r18,r19
eRS8|1|9|7|r16,r17,r18,r19,r20,r21,r22,r23
eS|1|9|7|s0,s1,s2,s3
eSpecial20|0|0|7|LS,DP,lr,LE,SP,CORE_ID
eSpecial20_as_32Bit|1|9|7|LS,DP,lr,LE,SP
eWH|6|6|7|wh0,wh2,wh4,wh6,wh8,wh10,wh1,wh3,wh5,wh7,wh9,wh11
eWHE|6|6|7|wh0,wh2,wh4,wh6,wh8,wh10
eWHO|6|6|7|wh1,wh3,wh5,wh7,wh9,wh11
eWL|6|6|7|wl0,wl2,wl4,wl6,wl8,wl10,wl1,wl3,wl5,wl7,wl9,wl11
eWLE|6|6|7|wl0,wl2,wl4,wl6,wl8,wl10
eWLO|6|6|7|wl1,wl3,wl5,wl7,wl9,wl11
eXE|7|8|7|x0,x2,x4,x6,x8,x10
eXO|7|8|7|x1,x3,x5,x7,x9,x11
eYs|9|3|7|y2,y3,y4,y5
mAMm|6|7|7|amhh0,amhh1,amhh2,amhh3,amhh4,amhh5,amhh6,amhh7,amhh8,amhl0,amhl1,amhl2,amhl3,amhl4,amhl5,amhl6,amhl7,amhl8,amlh0,amlh1,amlh2,amlh3,amlh4,amlh5,amlh6,amlh7,amlh8,amll0,amll1,amll2,amll3,amll4,amll5,amll6,amll7,amll8
mAMs|6|7|7|amhh0,amhh1,amhh2,amhh3,amhh4,amhh5,amhh6,amhh7,amhh8,amhl0,amhl1,amhl2,amhl3,amhl4,amhl5,amhl6,amhl7,amhl8,amlh0,amlh1,amlh2,amlh3,amlh4,amlh5,amlh6,amlh7,amlh8,amll0,amll1,amll2,amll3,amll4,amll5,amll6,amll7,amll8
mAluCg|1|9|3|r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31,LC
mBMSm|7|10|7|bmh0,bmh1,bmh2,bmh3,bmh4,bmh5,bmh6,bmh7,bml0,bml1,bml2,bml3,bml4,bml5,bml6,bml7
mBMa|7|10|7|bmh0,bmh1,bmh2,bmh3,bmh4,bmh5,bmh6,bmh7,bmh8,bml0,bml1,bml2,bml3,bml4,bml5,bml6,bml7,bml8
mBMm|7|10|7|bmh0,bmh1,bmh2,bmh3,bmh4,bmh5,bmh6,bmh7,bmh8,bml0,bml1,bml2,bml3,bml4,bml5,bml6,bml7,bml8
mBMs|7|10|7|bmh0,bmh1,bmh2,bmh3,bmh4,bmh5,bmh6,bmh7,bmh8,bml0,bml1,bml2,bml3,bml4,bml5,bml6,bml7,bml8
mCMa|9|4|7|cm0,cm1,cm2,cm3,cm4,cm5,cm6,cm7,cm8
mCMm|9|4|7|cm0,cm1,cm2,cm3,cm4,cm5,cm6,cm7,cm8
mCMs|9|4|7|cm0,cm1,cm2,cm3,cm4,cm5,cm6,cm7,cm8
mCRm|1|1|7|crSat,crRnd,crFPMask,crF2IMask,crF2FMask,crSRSSign,crUPSSign,crPackSign,crUnpackSign,crVaddSign,crSCDEn,crMCDEn
mDm|0|0|7|dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7,dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7,m0,m1,m2,m3,m4,m5,m6,m7
mDm_as_32Bit|1|9|7|dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7,dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7,m0,m1,m2,m3,m4,m5,m6,m7
mLdaCg|1|9|3|p0,p1,p2,p3,p4,p5,p6,p7,r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31,dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7,dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7,m0,m1,m2,m3,m4,m5,m6,m7,LC
mLdaScl|1|9|3|p0,p1,p2,p3,p4,p5,p6,p7,r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31,dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7,dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7,m0,m1,m2,m3,m4,m5,m6,m7,lr
mMvAMWQDst|6|6|2|amhh0,amhh1,amhh2,amhh3,amhh4,amhh5,amhh6,amhh7,amhh8,amhl0,amhl1,amhl2,amhl3,amhl4,amhl5,amhl6,amhl7,amhl8,amlh0,amlh1,amlh2,amlh3,amlh4,amlh5,amlh6,amlh7,amlh8,amll0,amll1,amll2,amll3,amll4,amll5,amll6,amll7,amll8,wh0,wh2,wh4,wh6,wh8,wh10,wh1,wh3,wh5,wh7,wh9,wh11,wl0,wl2,wl4,wl6,wl8,wl10,wl1,wl3,wl5,wl7,wl9,wl11,q0,q2,q1,q3
mMvAMWQSrc|6|6|2|amhh0,amhh1,amhh2,amhh3,amhh4,amhh5,amhh6,amhh7,amhh8,amhl0,amhl1,amhl2,amhl3,amhl4,amhl5,amhl6,amhl7,amhl8,amlh0,amlh1,amlh2,amlh3,amlh4,amlh5,amlh6,amlh7,amlh8,amll0,amll1,amll2,amll3,amll4,amll5,amll6,amll7,amll8,wh0,wh2,wh4,wh6,wh8,wh10,wh1,wh3,wh5,wh7,wh9,wh11,wl0,wl2,wl4,wl6,wl8,wl10,wl1,wl3,wl5,wl7,wl9,wl11,q0,q2,q1,q3
mMvBMXDst|7|8|2|bmh0,bmh1,bmh2,bmh3,bmh4,bmh5,bmh6,bmh7,bmh8,bml0,bml1,bml2,bml3,bml4,bml5,bml6,bml7,bml8,x0,x2,x4,x6,x8,x10,x1,x3,x5,x7,x9,x11
mMvBMXSrc|7|8|2|bmh0,bmh1,bmh2,bmh3,bmh4,bmh5,bmh6,bmh7,bmh8,bml0,bml1,bml2,bml3,bml4,bml5,bml6,bml7,bml8,x0,x2,x4,x6,x8,x10,x1,x3,x5,x7,x9,x11
mMvSclDst|1|9|3|r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31,dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7,dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7,m0,m1,m2,m3,m4,m5,m6,m7,p0,p1,p2,p3,p4,p5,p6,p7,s0,s1,s2,s3,LE,LS,lr,SP,crSat,crRnd,crFPMask,crF2IMask,crF2FMask,crSRSSign,crUPSSign,crPackSign,crUnpackSign,crVaddSign,crSCDEn,crMCDEn,srCarry,srSS0,srMS0,srSRS_of,srUPS_of,srCompr_uf,srSparse_of,srFPFlags,srF2IFlags,srF2FFlags,DP,LC
mMvSclDstCg|1|9|3|r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31,dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7,dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7,m0,m1,m2,m3,m4,m5,m6,m7,p0,p1,p2,p3,p4,p5,p6,p7,s0,s1,s2,s3,LE,LS,lr,SP,crSat,crRnd,crFPMask,crF2IMask,crF2FMask,crSRSSign,crUPSSign,crPackSign,crUnpackSign,crVaddSign,crSCDEn,crMCDEn,srCarry,srSS0,srMS0,srSRS_of,srUPS_of,srCompr_uf,srSparse_of,srFPFlags,srF2IFlags,srF2FFlags,DP,LC
mMvSclSrc|1|9|3|r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31,dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7,dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7,m0,m1,m2,m3,m4,m5,m6,m7,p0,p1,p2,p3,p4,p5,p6,p7,s0,s1,s2,s3,LE,LS,lr,SP,crSat,crRnd,crFPMask,crF2IMask,crF2FMask,crSRSSign,crUPSSign,crPackSign,crUnpackSign,crVaddSign,crSCDEn,crMCDEn,srCarry,srSS0,srMS0,srSRS_of,srUPS_of,srCompr_uf,srSparse_of,srFPFlags,srF2IFlags,srF2FFlags,DP,LC,CORE_ID
mQQXw|8|1|3|qx0,qx2,qx1,qx3
mQQa|4|5|7|q0,q2,q1,q3
mQQm|4|5|7|q0,q2,q1,q3
mQQs|4|5|7|q0,q2,q1,q3
mQXHLb|1|9|6|qwh0,qwh2,qwh1,qwh3,qwl0,qwl2,qwl1,qwl3
mQXHb|1|9|6|qwh0,qwh2,qwh1,qwh3
mQXLb|1|9|6|qwl0,qwl2,qwl1,qwl3
mSRm|1|1|7|srCarry,srSS0,srMS0,srSRS_of,srUPS_of,srCompr_uf,srSparse_of,srFPFlags,srF2IFlags,srF2FFlags
mSclMS|1|9|3|r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31,dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7,dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7,m0,m1,m2,m3,m4,m5,m6,m7,p0,p1,p2,p3,p4,p5,p6,p7
mSclMS_fp_taken|1|9|3|r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31,dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7,dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7,m0,m1,m2,m3,m4,m5,m6,m7,p0,p1,p2,p3,p4,p5,p6
mSclSt|1|9|3|p0,p1,p2,p3,p4,p5,p6,p7,r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31,dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7,dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7,m0,m1,m2,m3,m4,m5,m6,m7,lr
mShflDst|7|8|3|x0,x2,x4,x6,x8,x10,x1,x3,x5,x7,x9,x11,bmh0,bmh1,bmh2,bmh3,bmh4,bmh5,bmh6,bmh7,bml0,bml1,bml2,bml3,bml4,bml5,bml6,bml7
mSm|1|9|7|s0,s1,s2,s3
mSs|1|9|7|s0,s1,s2,s3
mWa|6|6|7|wh0,wh2,wh4,wh6,wh8,wh10,wh1,wh3,wh5,wh7,wh9,wh11,wl0,wl2,wl4,wl6,wl8,wl10,wl1,wl3,wl5,wl7,wl9,wl11
mWb|6|6|7|wh0,wh2,wh4,wh6,wh8,wh10,wh1,wh3,wh5,wh7,wh9,wh11,wl0,wl2,wl4,wl6,wl8,wl10,wl1,wl3,wl5,wl7,wl9,wl11
mWm|6|6|7|wh0,wh2,wh4,wh6,wh8,wh10,wh1,wh3,wh5,wh7,wh9,wh11,wl0,wl2,wl4,wl6,wl8,wl10,wl1,wl3,wl5,wl7,wl9,wl11
mWm_1|6|6|7|wh0,wh2,wh4,wh6,wh8,wh10,wh1,wh3,wh5,wh7,wh9,wh11,wl0,wl2,wl4,wl6,wl8,wl10,wl1,wl3,wl5,wl7,wl9,wl11
mWs|6|6|7|wh0,wh2,wh4,wh6,wh8,wh10,wh1,wh3,wh5,wh7,wh9,wh11,wl0,wl2,wl4,wl6,wl8,wl10,wl1,wl3,wl5,wl7,wl9,wl11
mXa|7|8|7|x0,x2,x4,x6,x8,x10,x1,x3,x5,x7,x9,x11
mXm|7|8|7|x0,x2,x4,x6,x8,x10,x1,x3,x5,x7,x9,x11
mXn|7|8|7|x0,x2,x4,x6,x8,x10,x1,x3,x5,x7,x9,x11
mXs|7|8|7|x0,x2,x4,x6,x8,x10,x1,x3,x5,x7,x9,x11
mXv|7|8|7|x0,x2,x4,x6,x8,x10,x1,x3,x5,x7,x9,x11
mXw|7|8|7|x0,x2,x4,x6,x8,x10,x1,x3,x5,x7,x9,x11
spill_eDC_to_eR|1|9|3|dc0,dc1,dc2,dc3,dc4,dc5,dc6,dc7,r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31
spill_eDJ_to_eR|1|9|3|dj0,dj1,dj2,dj3,dj4,dj5,dj6,dj7,r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7
spill_eDN_to_eR|1|9|3|dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7,r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31
spill_eM_to_eR|1|9|3|m0,m1,m2,m3,m4,m5,m6,m7,r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31,dn0,dn1,dn2,dn3,dn4,dn5,dn6,dn7
spill_eP_to_eR|1|9|3|p0,p1,p2,p3,p4,p5,p6,p7,r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31
spill_eS_to_eR|1|9|3|s0,s1,s2,s3,r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31
"""

_REGISTER_ENCODING_MAP_RECORDS = (
    "r0:0,r1:2,r2:4,r3:6,r4:8,r5:10,r6:12,r7:14,r8:16,r9:18,r10:20,r11:22,r12:24,r13:26,r14:28,r15:30,r16:32,r17:34,r18:36,r19:38,r20:40,r21:42,r22:44,r23:46,r24:48,r25:50,r26:52,r27:54,r28:56,r29:58,r30:60,r31:62,LC:1",
    "p0:13,p1:29,p2:45,p3:61,p4:77,p5:93,p6:109,p7:125,r0:0,r1:4,r2:8,r3:12,r4:16,r5:20,r6:24,r7:28,r8:32,r9:36,r10:40,r11:44,r12:48,r13:52,r14:56,r15:60,r16:64,r17:68,r18:72,r19:76,r20:80,r21:84,r22:88,r23:92,r24:96,r25:100,r26:104,r27:108,r28:112,r29:116,r30:120,r31:124,dc0:98,dc1:102,dc2:106,dc3:110,dc4:114,dc5:118,dc6:122,dc7:126,dj0:66,dj1:70,dj2:74,dj3:78,dj4:82,dj5:86,dj6:90,dj7:94,dn0:34,dn1:38,dn2:42,dn3:46,dn4:50,dn5:54,dn6:58,dn7:62,m0:2,m1:6,m2:10,m3:14,m4:18,m5:22,m6:26,m7:30,LC:21",
    "p0:13,p1:29,p2:45,p3:61,p4:77,p5:93,p6:109,p7:125,r0:0,r1:4,r2:8,r3:12,r4:16,r5:20,r6:24,r7:28,r8:32,r9:36,r10:40,r11:44,r12:48,r13:52,r14:56,r15:60,r16:64,r17:68,r18:72,r19:76,r20:80,r21:84,r22:88,r23:92,r24:96,r25:100,r26:104,r27:108,r28:112,r29:116,r30:120,r31:124,dc0:98,dc1:102,dc2:106,dc3:110,dc4:114,dc5:118,dc6:122,dc7:126,dj0:66,dj1:70,dj2:74,dj3:78,dj4:82,dj5:86,dj6:90,dj7:94,dn0:34,dn1:38,dn2:42,dn3:46,dn4:50,dn5:54,dn6:58,dn7:62,m0:2,m1:6,m2:10,m3:14,m4:18,m5:22,m6:26,m7:30,lr:5",
    "bmh0:3,bmh1:7,bmh2:11,bmh3:15,bmh4:19,bmh5:23,bmh6:27,bmh7:31,bmh8:35,bml0:1,bml1:5,bml2:9,bml3:13,bml4:17,bml5:21,bml6:25,bml7:29,bml8:33,x0:0,x2:8,x4:16,x6:24,x8:32,x10:40,x1:4,x3:12,x5:20,x7:28,x9:36,x11:44",
    "amhh0:7,amhh1:15,amhh2:23,amhh3:31,amhh4:39,amhh5:47,amhh6:55,amhh7:63,amhh8:71,amhl0:5,amhl1:13,amhl2:21,amhl3:29,amhl4:37,amhl5:45,amhl6:53,amhl7:61,amhl8:69,amlh0:3,amlh1:11,amlh2:19,amlh3:27,amlh4:35,amlh5:43,amlh6:51,amlh7:59,amlh8:67,amll0:1,amll1:9,amll2:17,amll3:25,amll4:33,amll5:41,amll6:49,amll7:57,amll8:65,wh0:64,wh2:68,wh4:72,wh6:76,wh8:80,wh10:84,wh1:96,wh3:100,wh5:104,wh7:108,wh9:112,wh11:116,wl0:0,wl2:4,wl4:8,wl6:12,wl8:16,wl10:20,wl1:32,wl3:36,wl5:40,wl7:44,wl9:48,wl11:52,q0:2,q2:66,q1:34,q3:98",
    "amhh0:25,amhh1:57,amhh2:89,amhh3:121,amhh4:153,amhh5:185,amhh6:217,amhh7:249,amhh8:281,amhl0:17,amhl1:49,amhl2:81,amhl3:113,amhl4:145,amhl5:177,amhl6:209,amhl7:241,amhl8:273,amlh0:9,amlh1:41,amlh2:73,amlh3:105,amlh4:137,amlh5:169,amlh6:201,amlh7:233,amlh8:265,amll0:1,amll1:33,amll2:65,amll3:97,amll4:129,amll5:161,amll6:193,amll7:225,amll8:257,wh0:400,wh2:401,wh4:402,wh6:403,wh8:404,wh10:405,wh1:408,wh3:409,wh5:410,wh7:411,wh9:412,wh11:413,wl0:384,wl2:385,wl4:386,wl6:387,wl8:388,wl10:389,wl1:392,wl3:393,wl5:394,wl7:395,wl9:396,wl11:397,q0:448,q2:480,q1:464,q3:496",
    "bmh0:16,bmh1:48,bmh2:80,bmh3:112,bmh4:144,bmh5:176,bmh6:208,bmh7:240,bmh8:272,bml0:0,bml1:32,bml2:64,bml3:96,bml4:128,bml5:160,bml6:192,bml7:224,bml8:256,x0:384,x2:386,x4:388,x6:390,x8:392,x10:394,x1:385,x3:387,x5:389,x7:391,x9:393,x11:395",
    "r0:0,r1:4,r2:8,r3:12,r4:16,r5:20,r6:24,r7:28,r8:32,r9:36,r10:40,r11:44,r12:48,r13:52,r14:56,r15:60,r16:64,r17:68,r18:72,r19:76,r20:80,r21:84,r22:88,r23:92,r24:96,r25:100,r26:104,r27:108,r28:112,r29:116,r30:120,r31:124,dc0:98,dc1:102,dc2:106,dc3:110,dc4:114,dc5:118,dc6:122,dc7:126,dj0:66,dj1:70,dj2:74,dj3:78,dj4:82,dj5:86,dj6:90,dj7:94,dn0:34,dn1:38,dn2:42,dn3:46,dn4:50,dn5:54,dn6:58,dn7:62,m0:2,m1:6,m2:10,m3:14,m4:18,m5:22,m6:26,m7:30,p0:3,p1:19,p2:35,p3:51,p4:67,p5:83,p6:99,p7:115,s0:11,s1:43,s2:75,s3:107,LE:71,LS:7,lr:39,SP:103,crSat:73,crRnd:49,crFPMask:25,crF2IMask:17,crF2FMask:9,crSRSSign:65,crUPSSign:81,crPackSign:41,crUnpackSign:89,crVaddSign:1,crSCDEn:57,crMCDEn:33,srCarry:5,srSS0:61,srMS0:45,srSRS_of:53,srUPS_of:77,srCompr_uf:13,srSparse_of:69,srFPFlags:37,srF2IFlags:29,srF2FFlags:21,DP:23,LC:87",
    "r0:0,r1:4,r2:8,r3:12,r4:16,r5:20,r6:24,r7:28,r8:32,r9:36,r10:40,r11:44,r12:48,r13:52,r14:56,r15:60,r16:64,r17:68,r18:72,r19:76,r20:80,r21:84,r22:88,r23:92,r24:96,r25:100,r26:104,r27:108,r28:112,r29:116,r30:120,r31:124,dc0:98,dc1:102,dc2:106,dc3:110,dc4:114,dc5:118,dc6:122,dc7:126,dj0:66,dj1:70,dj2:74,dj3:78,dj4:82,dj5:86,dj6:90,dj7:94,dn0:34,dn1:38,dn2:42,dn3:46,dn4:50,dn5:54,dn6:58,dn7:62,m0:2,m1:6,m2:10,m3:14,m4:18,m5:22,m6:26,m7:30,p0:3,p1:19,p2:35,p3:51,p4:67,p5:83,p6:99,p7:115,s0:11,s1:43,s2:75,s3:107,LE:71,LS:7,lr:39,SP:103,crSat:73,crRnd:49,crFPMask:25,crF2IMask:17,crF2FMask:9,crSRSSign:65,crUPSSign:81,crPackSign:41,crUnpackSign:89,crVaddSign:1,crSCDEn:57,crMCDEn:33,srCarry:5,srSS0:61,srMS0:45,srSRS_of:53,srUPS_of:77,srCompr_uf:13,srSparse_of:69,srFPFlags:37,srF2IFlags:29,srF2FFlags:21,DP:23,LC:87,CORE_ID:55",
    "qwh0:0,qwh2:4,qwh1:2,qwh3:6,qwl0:1,qwl2:5,qwl1:3,qwl3:7",
    "r16:0,r17:1,r18:2,r19:3",
    "r0:0,r1:4,r2:8,r3:12,r4:16,r5:20,r6:24,r7:28,r8:32,r9:36,r10:40,r11:44,r12:48,r13:52,r14:56,r15:60,r16:64,r17:68,r18:72,r19:76,r20:80,r21:84,r22:88,r23:92,r24:96,r25:100,r26:104,r27:108,r28:112,r29:116,r30:120,r31:124,dc0:98,dc1:102,dc2:106,dc3:110,dc4:114,dc5:118,dc6:122,dc7:126,dj0:66,dj1:70,dj2:74,dj3:78,dj4:82,dj5:86,dj6:90,dj7:94,dn0:34,dn1:38,dn2:42,dn3:46,dn4:50,dn5:54,dn6:58,dn7:62,m0:2,m1:6,m2:10,m3:14,m4:18,m5:22,m6:26,m7:30,p0:13,p1:29,p2:45,p3:61,p4:77,p5:93,p6:109,p7:125",
    "x0:0,x2:4,x4:8,x6:12,x8:16,x10:20,x1:2,x3:6,x5:10,x7:14,x9:18,x11:22,bmh0:17,bmh1:19,bmh2:21,bmh3:23,bmh4:25,bmh5:27,bmh6:29,bmh7:31,bml0:1,bml1:3,bml2:5,bml3:7,bml4:9,bml5:11,bml6:13,bml7:15",
    "wh0:16,wh2:17,wh4:18,wh6:19,wh8:20,wh10:21,wh1:24,wh3:25,wh5:26,wh7:27,wh9:28,wh11:29,wl0:0,wl2:1,wl4:2,wl6:3,wl8:4,wl10:5,wl1:8,wl3:9,wl5:10,wl7:11,wl9:12,wl11:13",
)

_REGISTER_ADAPTER_RECORDS = """\
OP_mAluCg|mAluCg|0|
OP_mLdaCg|mLdaCg|1|
OP_mLdaScl|mLdaScl|2|
OP_mMcdSrc|mMvBMXDst|3|
OP_mMvAMWQDst|mMvAMWQDst|4|
OP_mMvAMWQSrc|mMvAMWQSrc|5|
OP_mMvBMXDst|mMvBMXDst|3|
OP_mMvBMXSrc|mMvBMXSrc|6|
OP_mMvSclDst|mMvSclDst|7|
OP_mMvSclDstCg|mMvSclDstCg|7|
OP_mMvSclSrc|mMvSclSrc|8|
OP_mQXHLb|mQXHLb|9|
OP_mRS4m|eRS4|10|
OP_mScdDst|mMvBMXDst|3|
OP_mSclMS|mSclMS|11|
OP_mSclSt|mSclSt|2|
OP_mShflDst|mShflDst|12|
OP_mWm_1|mWm_1|13|
"""

_IMMEDIATE_ENCODING_RECORDS = """\
addr20|20|20|1|4
cpmaddr|20|20|1|4
imm10|10|10|1|0
imm10x4|12|10|4|1
imm12x16_neg|17|12|16|3
imm12x32|17|12|32|1
imm12x32_neg|18|12|32|3
imm12x4|14|12|4|1
imm13x32|18|13|32|1
imm2|2|2|1|0
imm20|20|20|1|0
imm3|3|3|1|0
imm3x32|8|3|32|1
imm4|4|4|1|0
imm4x32|9|4|32|1
imm5|5|5|1|0
imm6|6|6|1|0
imm6x16|10|6|16|1
imm6x32|11|6|32|1
imm6x4|8|6|4|1
imm7x16|11|7|16|1
imm7x32|12|7|32|1
imm7x4|9|7|4|1
imm9x4|11|9|4|1
simm10|10|10|1|1
simm11|11|11|1|1
simm3|3|3|1|1
simm32|32|32|1|1
simm4|4|4|1|1
simm6|6|6|1|1
simm7|7|7|1|1
t02u|2|2|1|0
"""


# --- Dimensions and composite stack payload fields ---

_DIMENSION_COMPONENTS = (
    ("count", "sub_dim_count", "eDC"),
    ("size", "sub_dim_size", "eDN"),
    ("stride", "sub_dim_stride", "eDJ"),
    ("wrap", "sub_mod", "eM"),
)

# Native 3D addressing uses eight scalar fields (inner and outer wrap/size/
# stride/count). The outer wrap register is physically part of eDS and is
# included in AIE2 spill expansion (matching AIE2InstrInfo).
DIMENSION_FIELDS = {
    "eD": tuple((name, (index,), kind) for name, index, kind in _DIMENSION_COMPONENTS),
    "eDS": tuple(
        (f"{dimension}.{name}", (dimension_index, index), kind)
        for dimension, dimension_index in (
            ("inner", "sub_lo_dim"),
            ("outer", "sub_hi_dim"),
        )
        for name, index, kind in _DIMENSION_COMPONENTS
    ),
}

STACK_COMPOSITE_FIELDS = {
    "eL": (
        ("low32", ("sub_l_even",), ("OP_mLdaScl", "OP_mSclSt")),
        ("high32", ("sub_l_odd",), ("OP_mLdaScl", "OP_mSclSt")),
    ),
}

_DIMENSION_ADAPTER_NAMES = (
    "OP_mLdaCg",
    "OP_mLdaScl",
    "OP_mSclSt",
    "OP_mMvSclSrc",
    "OP_mMvSclDst",
    "OP_mMvSclDstCg",
)

# --- Exact spill pseudo expansion trees and stack layouts ---

# Leaf register classes are split exactly as AIE2InstrInfo.cpp
# getSpillPseudoExpandInfoByOpcode describes. Paths are expressed in the
# physical subregister hierarchy (LLVM composed index names such as
# sub_hi_dim_then_sub_mod become ("sub_hi_dim", "sub_mod"), and the qx x-half
# becomes ("sub_sparse_x", "sub_256_lo"/"sub_256_hi")).
SPILL_EXPANSIONS = {
    "VLDA_L_SPILL": (
        ("LDA_dms_spill", ("sub_l_even",)),
        ("LDA_dms_spill", ("sub_l_odd",)),
    ),
    "VLDA_X_SPILL": (
        ("VLDA_dmw_lda_w_ag_spill", ("sub_256_lo",)),
        ("VLDA_dmw_lda_w_ag_spill", ("sub_256_hi",)),
    ),
    "VLDA_QX_SPILL": (
        ("VLDA_dmw_lda_w_ag_spill", ("sub_sparse_x", "sub_256_lo")),
        ("VLDA_dmw_lda_w_ag_spill", ("sub_sparse_x", "sub_256_hi")),
        ("LDA_dmv_lda_q_ag_spill", ("sub_sparse_q",)),
    ),
    "VLDA_Y_SPILL": (
        ("VLDA_X_SPILL", ("sub_512_lo",)),
        ("VLDA_X_SPILL", ("sub_512_hi",)),
    ),
    "VST_L_SPILL": (
        ("ST_dms_spill", ("sub_l_even",)),
        ("ST_dms_spill", ("sub_l_odd",)),
    ),
    "VST_X_SPILL": (
        ("VST_dmw_sts_w_ag_spill", ("sub_256_lo",)),
        ("VST_dmw_sts_w_ag_spill", ("sub_256_hi",)),
    ),
    "VST_QX_SPILL": (
        ("VST_dmw_sts_w_ag_spill", ("sub_sparse_x", "sub_256_lo")),
        ("VST_dmw_sts_w_ag_spill", ("sub_sparse_x", "sub_256_hi")),
        ("ST_dmv_sts_q_ag_spill", ("sub_sparse_q",)),
    ),
    "VST_Y_SPILL": (
        ("VST_X_SPILL", ("sub_512_lo",)),
        ("VST_X_SPILL", ("sub_512_hi",)),
    ),
    "VLDA_BM_SPILL": (
        ("VLDA_dmw_lda_am_ag_spill", ("sub_256_lo",)),
        ("VLDA_dmw_lda_am_ag_spill", ("sub_256_hi",)),
    ),
    "VLDA_CM_SPILL": (
        ("VLDA_BM_SPILL", ("sub_512_lo",)),
        ("VLDA_BM_SPILL", ("sub_512_hi",)),
    ),
    "VST_BM_SPILL": (
        ("VST_dmw_sts_am_ag_spill", ("sub_256_lo",)),
        ("VST_dmw_sts_am_ag_spill", ("sub_256_hi",)),
    ),
    "VST_CM_SPILL": (
        ("VST_BM_SPILL", ("sub_512_lo",)),
        ("VST_BM_SPILL", ("sub_512_hi",)),
    ),
    "LDA_D_SPILL": (
        ("LDA_dms_spill", ("sub_mod",)),
        ("LDA_dms_spill", ("sub_dim_size",)),
        ("LDA_dms_spill", ("sub_dim_stride",)),
        ("LDA_dms_spill", ("sub_dim_count",)),
    ),
    "ST_D_SPILL": (
        ("ST_dms_spill", ("sub_mod",)),
        ("ST_dms_spill", ("sub_dim_size",)),
        ("ST_dms_spill", ("sub_dim_stride",)),
        ("ST_dms_spill", ("sub_dim_count",)),
    ),
    "LDA_DS_SPILL": (
        ("LDA_dms_spill", ("sub_lo_dim", "sub_mod")),
        ("LDA_dms_spill", ("sub_lo_dim", "sub_dim_size")),
        ("LDA_dms_spill", ("sub_lo_dim", "sub_dim_stride")),
        ("LDA_dms_spill", ("sub_lo_dim", "sub_dim_count")),
        ("LDA_dms_spill", ("sub_hi_dim", "sub_mod")),
        ("LDA_dms_spill", ("sub_hi_dim", "sub_dim_size")),
        ("LDA_dms_spill", ("sub_hi_dim", "sub_dim_stride")),
        ("LDA_dms_spill", ("sub_hi_dim", "sub_dim_count")),
    ),
    "ST_DS_SPILL": (
        ("ST_dms_spill", ("sub_lo_dim", "sub_mod")),
        ("ST_dms_spill", ("sub_lo_dim", "sub_dim_size")),
        ("ST_dms_spill", ("sub_lo_dim", "sub_dim_stride")),
        ("ST_dms_spill", ("sub_lo_dim", "sub_dim_count")),
        ("ST_dms_spill", ("sub_hi_dim", "sub_mod")),
        ("ST_dms_spill", ("sub_hi_dim", "sub_dim_size")),
        ("ST_dms_spill", ("sub_hi_dim", "sub_dim_stride")),
        ("ST_dms_spill", ("sub_hi_dim", "sub_dim_count")),
    ),
}

_SCALAR_SPILL_LOAD = "LDA_dms_spill"
_SCALAR_SPILL_STORE = "ST_dms_spill"
_VECTOR_W_SPILL_LOAD = "VLDA_dmw_lda_w_ag_spill"
_VECTOR_W_SPILL_STORE = "VST_dmw_sts_w_ag_spill"
_VECTOR_Q_SPILL_LOAD = "LDA_dmv_lda_q_ag_spill"
_VECTOR_Q_SPILL_STORE = "ST_dmv_sts_q_ag_spill"
_ACCUMULATOR_AM_SPILL_LOAD = "VLDA_dmw_lda_am_ag_spill"
_ACCUMULATOR_AM_SPILL_STORE = "VST_dmw_sts_am_ag_spill"


@dataclass(frozen=True, slots=True)
class SpillComponent:
    """One leaf frame-relative transfer in a native spill recipe."""

    name: str
    load_opcode: str
    store_opcode: str
    byte_length: int
    byte_offset: int
    subregisters: tuple[str, ...] = ()
    load_adapter: str | None = None
    store_adapter: str | None = None


@dataclass(frozen=True, slots=True)
class SpillRecipe:
    """Complete native stack layout for one AIE2 allocation bank."""

    name: str
    register_class: str
    byte_length: int
    byte_alignment: int
    load_form: str
    store_form: str
    immediate_name: str
    components: tuple[SpillComponent, ...]
    source_classes: tuple[str, ...]
    bounce_register_class: str | None = None

    @property
    def spillable_classes(self) -> tuple[str, ...]:
        return self.source_classes


# Class membership follows AIE2InstrInfo.cpp storeRegToStackSlot selection
# order: scalar mSclSt/mLdaScl first, then eL, VEC256, VEC128, VEC512,
# SPARSEVEC640, VEC1024, ACC256, ACC512, ACC1024, eD, eDS, and eS via a GPR
# bounce. Classes that combine reserved/special registers or unspillable
# multi-bank operand views are intentionally absent.
_SPILL_SOURCE_CLASSES = {
    "scalar": (
        "eDC",
        "eDCH",
        "eDCL",
        "eDC_as_32Bit",
        "eDJ",
        "eDJH",
        "eDJL",
        "eDJ_as_32Bit",
        "eDN",
        "eDN0",
        "eDNH",
        "eDNL",
        "eDN_as_32Bit",
        "eM",
        "eM_as_32Bit",
        "eP",
        "eP_TC",
        "eP_as_32Bit",
        "ePmDm",
        "eR",
        "eR26",
        "eR27",
        "eR28",
        "eR29",
        "eR31",
        "eRS4",
        "eRS8",
        "mDm",
        "mDm_as_32Bit",
        "mLdaScl",
        "mSclMS",
        "mSclMS_fp_taken",
        "mSclSt",
        "spill_eDC_to_eR",
        "spill_eDJ_to_eR",
        "spill_eDN_to_eR",
        "spill_eM_to_eR",
        "spill_eP_to_eR",
    ),
    "eL": ("eL",),
    "VEC256": (
        "VEC256",
        "eWH",
        "eWHE",
        "eWHO",
        "eWL",
        "eWLE",
        "eWLO",
        "mWa",
        "mWb",
        "mWm",
        "mWm_1",
        "mWs",
    ),
    "VEC128": ("VEC128", "eQQEs", "eQQOs", "mQQa", "mQQm", "mQQs"),
    "VEC512": (
        "VEC512",
        "eXE",
        "eXO",
        "mXa",
        "mXm",
        "mXn",
        "mXs",
        "mXv",
        "mXw",
    ),
    "SPARSEVEC640": ("SPARSEVEC640", "eQQXEs", "eQQXOs", "mQQXw"),
    "VEC1024": ("VEC1024", "eYs"),
    "ACC256": (
        "ACC256",
        "eAMHH",
        "eAMHL",
        "eAMLH",
        "eAMLL",
        "mAMm",
        "mAMs",
    ),
    "ACC512": (
        "ACC512",
        "eBMH",
        "eBML",
        "eBMSH",
        "eBMSL",
        "mBMSm",
        "mBMa",
        "mBMm",
        "mBMs",
    ),
    "ACC1024": ("ACC1024", "eCM", "mCMa", "mCMm", "mCMs"),
    "eD": ("eD",),
    "eDS": ("eDS",),
    "eS": ("eS", "mSm", "mSs", "spill_eS_to_eR"),
}


def _scalar_component(
    name: str,
    offset: int,
    *,
    subregisters: tuple[str, ...] = (),
    register_class: str | None = None,
    adapter_prefix: str | None = None,
) -> SpillComponent:
    load_adapter = store_adapter = None
    if adapter_prefix is not None:
        load_adapter = f"LOOM_{adapter_prefix}_OP_mLdaScl"
        store_adapter = f"LOOM_{adapter_prefix}_OP_mSclSt"
    elif register_class is None:
        load_adapter = "OP_mLdaScl"
        store_adapter = "OP_mSclSt"
    return SpillComponent(
        name=name,
        load_opcode=_SCALAR_SPILL_LOAD,
        store_opcode=_SCALAR_SPILL_STORE,
        byte_length=4,
        byte_offset=offset,
        subregisters=subregisters,
        load_adapter=load_adapter,
        store_adapter=store_adapter,
    )


def _spill_recipes() -> tuple[SpillRecipe, ...]:
    return (
        SpillRecipe(
            "scalar",
            "eR",
            4,
            4,
            _SCALAR_SPILL_LOAD,
            _SCALAR_SPILL_STORE,
            "imm12x4",
            (_scalar_component("", 0),),
            _SPILL_SOURCE_CLASSES["scalar"],
        ),
        SpillRecipe(
            "eS",
            "eS",
            4,
            4,
            _SCALAR_SPILL_LOAD,
            _SCALAR_SPILL_STORE,
            "imm12x4",
            (_scalar_component("", 0),),
            _SPILL_SOURCE_CLASSES["eS"],
            bounce_register_class="eR",
        ),
        SpillRecipe(
            "eL",
            "eL",
            8,
            4,
            "VLDA_L_SPILL",
            "VST_L_SPILL",
            "imm12x4",
            (
                _scalar_component(
                    "low32",
                    0,
                    subregisters=("sub_l_even",),
                    adapter_prefix="eL_low32",
                ),
                _scalar_component(
                    "high32",
                    4,
                    subregisters=("sub_l_odd",),
                    adapter_prefix="eL_high32",
                ),
            ),
            _SPILL_SOURCE_CLASSES["eL"],
        ),
        SpillRecipe(
            "VEC128",
            "VEC128",
            16,
            16,
            _VECTOR_Q_SPILL_LOAD,
            _VECTOR_Q_SPILL_STORE,
            "imm12x16_neg",
            (SpillComponent("", _VECTOR_Q_SPILL_LOAD, _VECTOR_Q_SPILL_STORE, 16, 0),),
            _SPILL_SOURCE_CLASSES["VEC128"],
        ),
        SpillRecipe(
            "VEC256",
            "VEC256",
            32,
            32,
            _VECTOR_W_SPILL_LOAD,
            _VECTOR_W_SPILL_STORE,
            "imm12x32_neg",
            (SpillComponent("", _VECTOR_W_SPILL_LOAD, _VECTOR_W_SPILL_STORE, 32, 0),),
            _SPILL_SOURCE_CLASSES["VEC256"],
        ),
        SpillRecipe(
            "VEC512",
            "VEC512",
            64,
            32,
            "VLDA_X_SPILL",
            "VST_X_SPILL",
            "imm12x32_neg",
            (
                SpillComponent(
                    "low256",
                    _VECTOR_W_SPILL_LOAD,
                    _VECTOR_W_SPILL_STORE,
                    32,
                    0,
                    ("sub_256_lo",),
                ),
                SpillComponent(
                    "high256",
                    _VECTOR_W_SPILL_LOAD,
                    _VECTOR_W_SPILL_STORE,
                    32,
                    32,
                    ("sub_256_hi",),
                ),
            ),
            _SPILL_SOURCE_CLASSES["VEC512"],
        ),
        SpillRecipe(
            "SPARSEVEC640",
            "SPARSEVEC640",
            80,
            32,
            "VLDA_QX_SPILL",
            "VST_QX_SPILL",
            "imm12x32_neg",
            (
                SpillComponent(
                    "x.low256",
                    _VECTOR_W_SPILL_LOAD,
                    _VECTOR_W_SPILL_STORE,
                    32,
                    0,
                    ("sub_sparse_x", "sub_256_lo"),
                ),
                SpillComponent(
                    "x.high256",
                    _VECTOR_W_SPILL_LOAD,
                    _VECTOR_W_SPILL_STORE,
                    32,
                    32,
                    ("sub_sparse_x", "sub_256_hi"),
                ),
                SpillComponent(
                    "q",
                    _VECTOR_Q_SPILL_LOAD,
                    _VECTOR_Q_SPILL_STORE,
                    16,
                    64,
                    ("sub_sparse_q",),
                ),
            ),
            _SPILL_SOURCE_CLASSES["SPARSEVEC640"],
        ),
        SpillRecipe(
            "VEC1024",
            "VEC1024",
            128,
            32,
            "VLDA_Y_SPILL",
            "VST_Y_SPILL",
            "imm12x32_neg",
            (
                SpillComponent(
                    "x0.low256",
                    _VECTOR_W_SPILL_LOAD,
                    _VECTOR_W_SPILL_STORE,
                    32,
                    0,
                    ("sub_512_lo", "sub_256_lo"),
                ),
                SpillComponent(
                    "x0.high256",
                    _VECTOR_W_SPILL_LOAD,
                    _VECTOR_W_SPILL_STORE,
                    32,
                    32,
                    ("sub_512_lo", "sub_256_hi"),
                ),
                SpillComponent(
                    "x1.low256",
                    _VECTOR_W_SPILL_LOAD,
                    _VECTOR_W_SPILL_STORE,
                    32,
                    64,
                    ("sub_512_hi", "sub_256_lo"),
                ),
                SpillComponent(
                    "x1.high256",
                    _VECTOR_W_SPILL_LOAD,
                    _VECTOR_W_SPILL_STORE,
                    32,
                    96,
                    ("sub_512_hi", "sub_256_hi"),
                ),
            ),
            _SPILL_SOURCE_CLASSES["VEC1024"],
        ),
        SpillRecipe(
            "ACC256",
            "ACC256",
            32,
            32,
            _ACCUMULATOR_AM_SPILL_LOAD,
            _ACCUMULATOR_AM_SPILL_STORE,
            "imm12x32_neg",
            (
                SpillComponent(
                    "",
                    _ACCUMULATOR_AM_SPILL_LOAD,
                    _ACCUMULATOR_AM_SPILL_STORE,
                    32,
                    0,
                ),
            ),
            _SPILL_SOURCE_CLASSES["ACC256"],
        ),
        SpillRecipe(
            "ACC512",
            "ACC512",
            64,
            32,
            "VLDA_BM_SPILL",
            "VST_BM_SPILL",
            "imm12x32_neg",
            (
                SpillComponent(
                    "low256",
                    _ACCUMULATOR_AM_SPILL_LOAD,
                    _ACCUMULATOR_AM_SPILL_STORE,
                    32,
                    0,
                    ("sub_256_lo",),
                ),
                SpillComponent(
                    "high256",
                    _ACCUMULATOR_AM_SPILL_LOAD,
                    _ACCUMULATOR_AM_SPILL_STORE,
                    32,
                    32,
                    ("sub_256_hi",),
                ),
            ),
            _SPILL_SOURCE_CLASSES["ACC512"],
        ),
        SpillRecipe(
            "ACC1024",
            "ACC1024",
            128,
            32,
            "VLDA_CM_SPILL",
            "VST_CM_SPILL",
            "imm12x32_neg",
            (
                SpillComponent(
                    "low512.low256",
                    _ACCUMULATOR_AM_SPILL_LOAD,
                    _ACCUMULATOR_AM_SPILL_STORE,
                    32,
                    0,
                    ("sub_512_lo", "sub_256_lo"),
                ),
                SpillComponent(
                    "low512.high256",
                    _ACCUMULATOR_AM_SPILL_LOAD,
                    _ACCUMULATOR_AM_SPILL_STORE,
                    32,
                    32,
                    ("sub_512_lo", "sub_256_hi"),
                ),
                SpillComponent(
                    "high512.low256",
                    _ACCUMULATOR_AM_SPILL_LOAD,
                    _ACCUMULATOR_AM_SPILL_STORE,
                    32,
                    64,
                    ("sub_512_hi", "sub_256_lo"),
                ),
                SpillComponent(
                    "high512.high256",
                    _ACCUMULATOR_AM_SPILL_LOAD,
                    _ACCUMULATOR_AM_SPILL_STORE,
                    32,
                    96,
                    ("sub_512_hi", "sub_256_hi"),
                ),
            ),
            _SPILL_SOURCE_CLASSES["ACC1024"],
        ),
        SpillRecipe(
            "eD",
            "eD",
            16,
            4,
            "LDA_D_SPILL",
            "ST_D_SPILL",
            "imm12x4",
            (
                _scalar_component(
                    "wrap",
                    0,
                    subregisters=("sub_mod",),
                    adapter_prefix="eD_wrap",
                ),
                _scalar_component(
                    "size",
                    4,
                    subregisters=("sub_dim_size",),
                    adapter_prefix="eD_size",
                ),
                _scalar_component(
                    "stride",
                    8,
                    subregisters=("sub_dim_stride",),
                    adapter_prefix="eD_stride",
                ),
                _scalar_component(
                    "count",
                    12,
                    subregisters=("sub_dim_count",),
                    adapter_prefix="eD_count",
                ),
            ),
            _SPILL_SOURCE_CLASSES["eD"],
        ),
        SpillRecipe(
            "eDS",
            "eDS",
            32,
            4,
            "LDA_DS_SPILL",
            "ST_DS_SPILL",
            "imm12x4",
            tuple(
                _scalar_component(
                    f"{dimension}.{name}",
                    base_offset + fields_offset,
                    subregisters=(dimension_index, index),
                    adapter_prefix=f"eDS_{dimension}.{name}",
                )
                for dimension, dimension_index, base_offset in (
                    ("inner", "sub_lo_dim", 0),
                    ("outer", "sub_hi_dim", 16),
                )
                for name, index, fields_offset in (
                    ("wrap", "sub_mod", 0),
                    ("size", "sub_dim_size", 4),
                    ("stride", "sub_dim_stride", 8),
                    ("count", "sub_dim_count", 12),
                )
            ),
            _SPILL_SOURCE_CLASSES["eDS"],
        ),
    )


SPILL_RECIPES = _spill_recipes()
SPILL_RECIPE_BY_CLASS = {
    class_name: recipe
    for recipe in SPILL_RECIPES
    for class_name in recipe.source_classes
}
if len(SPILL_RECIPE_BY_CLASS) != sum(
    len(recipe.source_classes) for recipe in SPILL_RECIPES
):
    raise ValueError("duplicate AIE2 spill source class assignment")
SPILL_RECIPE_BY_NAME = {recipe.name: recipe for recipe in SPILL_RECIPES}
# Compatibility aliases for consumers that name the stack layout family.
StackComponent = SpillComponent
StackRecipe = SpillRecipe
STACK_RECIPES = SPILL_RECIPES
STACK_SPILLABLE_CLASSES = frozenset(SPILL_RECIPE_BY_CLASS)

# --- Calling convention, reserved state, and stack ABI facts ---

# AIE2CallingConv.td / AIE2FrameLowering.cpp / AIE2RegisterInfo.cpp.
STACK_ALIGNMENT_BYTES = 32
STACK_GROWS_UP = True
STACK_POINTER_REGISTER = "SP"
FRAME_POINTER_REGISTER = "p7"
LINK_REGISTER = "lr"
RETURN_ADDRESS_REGISTER = "lr"
CORE_ID_REGISTER = "CORE_ID"

# SP adjustment pseudo selection in AIE2FrameLowering::adjustSPReg:
# isInt<12+5> -> PADD_sp_imm_pseudo, isInt<13+5> -> PADDA_sp_imm.
STACK_POINTER_IMMEDIATE_BITS = 17
STACK_POINTER_EXTENDED_IMMEDIATE_BITS = 18
STACK_POINTER_ADJUST_FORMS = ("PADD_sp_imm_pseudo", "PADDA_sp_imm")
assert len(STACK_POINTER_ADJUST_FORMS) == 2

# AIE2CallingConv.td argument and return bank lists, in source order.
CALL_ARGUMENT_GPRS = ("r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7")
CALL_ARGUMENT_POINTERS = ("p0", "p1", "p2", "p3", "p4", "p5")
CALL_ARGUMENT_L_REGISTERS = ("l0", "l1", "l2", "l3", "l4", "l5", "l6", "l7")
CALL_ARGUMENT_VECTOR_REGISTERS = {
    "w": (
        "wl0",
        "wl2",
        "wl4",
        "wl6",
        "wl8",
        "wl10",
        "wl1",
        "wl3",
        "wl5",
        "wl7",
        "wl9",
        "wl11",
        "wh0",
        "wh2",
        "wh4",
        "wh6",
        "wh8",
        "wh10",
        "wh1",
        "wh3",
        "wh5",
        "wh7",
        "wh9",
        "wh11",
    ),
    "x": ("x0", "x2", "x4", "x6", "x8", "x10", "x1", "x3", "x5", "x7", "x9", "x11"),
    "y": ("y2", "y3", "y4", "y5"),
    "am": tuple(
        f"am{part}{index}" for part in ("ll", "hl", "lh", "hh") for index in range(9)
    ),
    "bm": tuple(f"bm{part}{index}" for part in ("l", "h") for index in range(9)),
    "cm": tuple(f"cm{index}" for index in range(9)),
    "q": ("q0", "q2", "q1", "q3"),
}
ARGUMENT_RETURN_GPRS = ("r0", "r1")
ARGUMENT_RETURN_POINTERS = ("p0", "p1")

# CSR_AIE2: lr is included in the TableGen preserved mask with the general
# callee-saved bank in source order.
CALLEE_SAVED_REGISTERS = (
    "lr",
    "r16",
    "r17",
    "r18",
    "r19",
    "r20",
    "r21",
    "r22",
    "r23",
    "p6",
    "p7",
)
# The human ABI comment in AIE2CallingConv.td lists only the non-link saved
# registers; keep the TableGen CSR order above as the authoritative mask and
# expose the explicit comment list for callers/tests.
ABI_COMMENT_CALLEE_SAVED_REGISTERS = (
    "r16",
    "r17",
    "r18",
    "r19",
    "r20",
    "r21",
    "r22",
    "r23",
    "p6",
    "p7",
)

# Reserved and status facts from AIE2RegisterInfo.cpp.
RESERVED_STICKY_STATUS_REGISTERS = (
    "srCompr_uf",
    "srSparse_of",
    "srF2FFlags",
    "srF2IFlags",
    "srFPFlags",
    "srSRS_of",
    "srUPS_of",
)
CONTROL_REGISTER_NAMES_BY_INDEX = (
    "crVaddSign",
    "crF2FMask",
    "crF2IMask",
    "crFPMask",
    "crMCDEn",
    "crPackSign",
    "crRnd",
    "crSCDEn",
    "crSRSSign",
    "crSat",
    "crUPSSign",
    "crUnpackSign",
)
ALWAYS_RESERVED_REGISTERS = (
    "SP",
    "lr",
    "tile_cntr",
    *(
        "crSat",
        "crRnd",
        "crFPMask",
        "crF2IMask",
        "crF2FMask",
        "crSRSSign",
        "crUPSSign",
        "crPackSign",
        "crUnpackSign",
        "crVaddSign",
        "crSCDEn",
        "crMCDEn",
    ),
    *(
        "srCarry",
        "srSS0",
        "srMS0",
        "srSRS_of",
        "srUPS_of",
        "srCompr_uf",
        "srSparse_of",
        "srFPFlags",
        "srF2IFlags",
        "srF2FFlags",
    ),
    "CORE_ID",
    "LC",
    "LS",
    "LE",
)

# CC_AIE2_Stack slot byte sizes and alignment from AIE2CallingConv.td.
STACK_ARGUMENT_LAYOUTS = {
    "scalar": (4, 4),
    "v32": (4, 4),
    "v64": (8, 4),
    "v128": (16, 16),
    "i128": (16, 16),
    "v256": (32, 32),
    "v512": (64, 32),
    "v1024": (128, 32),
    "acc256": (32, 32),
    "acc512": (64, 32),
    "acc1024": (128, 32),
}

# --- Physical register/class construction ---


def _parse_physical_registers() -> tuple[PhysicalRegister, ...]:
    result = []
    for record in _PHYSICAL_REGISTER_RECORDS.splitlines():
        name, assembly_name, hardware_encoding, units, subregisters = record.split("|")
        subregister_pairs = subregisters_from_record(subregisters)
        result.append(
            PhysicalRegister(
                name=name,
                assembly_name=assembly_name,
                hardware_encoding=int(hardware_encoding),
                atomic_units=tuple(int(unit) for unit in units.split(",")),
                subregisters=tuple(pair[0] for pair in subregister_pairs),
                subregister_indices=tuple(pair[1] for pair in subregister_pairs),
            )
        )
    return tuple(result)


def _derive_storage_field_adapters(
    source_adapters: tuple[RegisterAdapter, ...],
    register_classes: tuple[RegisterClass, ...],
    physical_registers: tuple[PhysicalRegister, ...],
) -> tuple[RegisterAdapter, ...]:
    """Projects composite payload fields into their native scalar fields."""

    classes = {row.name: row for row in register_classes}
    registers = {row.name: row for row in physical_registers}
    adapters = {
        row.name: dict(row.effective_register_encodings) for row in source_adapters
    }
    result = []
    fields: dict[str, tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]] = {
        **STACK_COMPOSITE_FIELDS,
        **{
            name: tuple(
                (component, path, _DIMENSION_ADAPTER_NAMES)
                for component, path, _kind in rows
            )
            for name, rows in DIMENSION_FIELDS.items()
        },
    }
    for register_class, components in fields.items():
        for component, path, adapter_names in components:
            projected: list[tuple[str, str]] = []
            for candidate in classes[register_class].candidates:
                selected = candidate
                for step in path:
                    register = registers[selected]
                    try:
                        index = register.subregister_indices.index(step)
                    except ValueError as exc:
                        raise ValueError(
                            f"{candidate}: component path {path} has no {step}"
                        ) from exc
                    selected = register.subregisters[index]
                projected.append((candidate, selected))
            for adapter_name in adapter_names:
                encodings = adapters[adapter_name]
                result.append(
                    RegisterAdapter(
                        name=f"LOOM_{register_class}_{component}_{adapter_name}",
                        register_class=register_class,
                        register_encodings=tuple(
                            (name, encodings[selected]) for name, selected in projected
                        ),
                    )
                )
    return tuple(result)


_PHYSICAL_REGISTERS = _parse_physical_registers()
_SOURCE_REGISTER_CLASSES = register_classes_from_records(
    _REGISTER_CLASS_RECORDS, _REGISTER_LAYOUT_RECORDS, _VALUE_TYPE_GROUPS
)
_SOURCE_REGISTER_ADAPTERS = register_adapters_from_records(
    _REGISTER_ADAPTER_RECORDS, _REGISTER_ENCODING_MAP_RECORDS
)
_REGISTER_ADAPTERS = (
    *_SOURCE_REGISTER_ADAPTERS,
    *_derive_storage_field_adapters(
        _SOURCE_REGISTER_ADAPTERS,
        _SOURCE_REGISTER_CLASSES,
        _PHYSICAL_REGISTERS,
    ),
)
_IMMEDIATES = immediates_from_records(_IMMEDIATE_ENCODING_RECORDS)

CORE_MACHINE_TABLE = MachineTable(
    atomic_unit_names=tuple(_ATOMIC_UNIT_NAME_RECORDS.splitlines()),
    physical_registers=_PHYSICAL_REGISTERS,
    register_classes=_SOURCE_REGISTER_CLASSES,
    register_adapters=_REGISTER_ADAPTERS,
    immediates=_IMMEDIATES,
    forms=machine_forms_from_records(
        CORE_MACHINE_FORM_RECORDS,
        _SOURCE_REGISTER_CLASSES,
        _REGISTER_ADAPTERS,
        _IMMEDIATES,
    ),
)

validate_machine_table(CORE_MACHINE_TABLE, CORE_ENCODING_TABLE)
CORE_REGISTER_ENCODINGS = pack_register_encodings(CORE_MACHINE_TABLE)
CORE_IMPLICIT_OPERANDS = implicit_register_operands(CORE_MACHINE_TABLE)
