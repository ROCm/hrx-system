// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// A single self-contained controller job. Tile code is linked at PC zero.
// All register addresses are relative to the first logical column.
.section .xdna.command,"a",@progbits
.balign 16
.Lpage:
  .long 0xffff, 0, .Lend - .Lpage, 0
.Ljob:
  .long 0, .Leof - .Ljob

.macro write address, value
  .long 0x05, \address, \value
.endm
.macro reset_core
  .long 0x03, 0x6a3000, 3, 2
  .long 0x03, 0x6a3000, 2, 0
.endm
.macro route source, destination, port
  write \destination, (0x80000000 | \port)
  write \source, 0x80000000
.endm
.macro copy descriptor
  .long 0x09 | ((\descriptor - .Ljob) << 16)
.endm
.macro drain status
  // Wait for queued tasks, active transfers and all stall bits to clear.
  .long 0x14, \status, 0x01f8003c, 0
.endm

  reset_core
  // Shim to compute and back through the memory tile's stream switch.
  route 0x008040, 0x008020, 0
  route 0x12005c, 0x120020, 14
  route 0x6b4114, 0x6b4008, 5
  route 0x6b4104, 0x6b4018, 1
  route 0x12006c, 0x120014, 22
  route 0x008064, 0x008000, 18
  write 0x018540, 0
  write 0x018550, 0
  write 0x6ace00, 0
  write 0x6ace10, 0
  copy .Lprogram
  copy .Lshim0
  copy .Lshim1
  copy .Lshim2
  copy .Ltile0
  copy .Ltile1
  copy .Ltile2

  // Arm both input receivers first. Join both ends before enabling the core.
  write 0x6ace04, 0
  write 0x6ace04, 1
  write 0x018554, 0
  write 0x018554, 1
  drain 0x6acf00
  drain 0x018580
  .long 0x03, 0x6a3000, 1, 1
  .long 0x14, 0x6a3004, 0x00100000, 0x00100000  // DONE

  write 0x018544, 2
  write 0x6ace14, 2
  drain 0x018570
  drain 0x6acf10
  reset_core
  .long 7  // END_JOB
.Leof:
  .long 0xff

// Synchronous UC_DMA_BDs transfer the inline words after each descriptor.
.balign 16
.Lprogram:
  .long 0x40000 | ((.Ltext_end - .Ltext) / 4), 16, 0x680000, 0
.Ltext:
  .incbin "tile.bin"
.Ltext_end:

.irp i, 0, 1, 2
  .balign 16
.Lshim\i:
  .long 0x40009, 16, 0x018000 + 0x30 * \i, 0
.Laddress\i:
  .long 0, 0, 16, 0x03000000
  .zero 20
.endr

.irp i, 0, 1, 2
  .balign 16
.Ltile\i:
  .long 0x40006, 16, 0x6ac000 + 0x20 * \i, 0
  .long (((0x1000 + 0x100 * \i) / 4) << 16) | 16
  .zero 20
.endr
.Lend:

// Native XDNA ELF v3. This non-allocating segment describes how to load
// PT_LOAD into private command storage and bind three external ranges.
.section .xdna.metadata,"",@progbits
  .ascii "XDNA"
  .short 3, 2                       // Metadata v3, controller v1.
  .long 6, 1                        // AIE4, profile revision 1.
  .quad 0x4149453400000001          // Common AIE4 core ISA.
  .quad 0x4345525400000001          // Primary controller ABI.
  .short 1, 6                       // Columns and rows.
  .long 1, 1, 1, 3, 3, 1, .Lname_end - .Lname

  .long 1, 0                        // Mutable COMMAND allocation.
  .quad 8192, 8192
  .long 1, 1                        // One load at program header 1.
  .long 0                           // Entry uses allocation 0.
  .long 0, .Lname_end - .Lname, 0, 1, 0, 3, 0, 0, 0, 3, 0, 1
.irp access, 1, 1, 2
  .short 1, 1, \access, 1           // Global buffer, device visible.
  .quad 64, 4, 0, -1
.endr
.irp i, 0, 1, 2
  .long 0, \i, .Laddress\i - .Lpage, 3  // SHIM_ADDRESS_57
  .quad 0, 0, (1 << 57) - 1, 4
.endr
  .long 0, 0, 8192, 0, 0, 0        // One full-page invocation.
.Lname:
  .incbin "name.bin"
.Lname_end:
