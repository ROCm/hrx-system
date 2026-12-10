# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 physical operands, implicit effects and typed machine forms.

Forms follow the order of the corresponding instruction encodings. A
non-encoded FIFO position or tied use still has a physical register class.
Only operands with a custom field encoding require a register adapter.
"""

from loom.target.arch.amd.xdna.aie.machine import (
    MachineTable,
    implicit_register_operands,
    pack_register_encodings,
    validate_machine_table,
)
from loom.target.arch.amd.xdna.aie.machine_records import (
    immediates_from_records,
    machine_forms_from_records,
    register_adapters_from_records,
    register_classes_from_records,
)
from loom.target.arch.amd.xdna.aie4 import core_operand_data
from loom.target.arch.amd.xdna.aie4.core_encoding_data import CORE_ENCODING_TABLE
from loom.target.arch.amd.xdna.aie4.core_machine_form_data import CORE_FORM_RECORDS
from loom.target.arch.amd.xdna.aie4.core_memory_form_data import MEMORY_FORM_RECORDS
from loom.target.arch.amd.xdna.aie4.core_registers import register_file


def _machine_table() -> MachineTable:
    units, registers = register_file()
    classes = register_classes_from_records(
        core_operand_data.CLASS_RECORDS,
        core_operand_data.REGISTER_LAYOUTS,
        core_operand_data.VALUE_TYPES,
    )
    adapters = register_adapters_from_records(
        core_operand_data.ADAPTER_RECORDS, core_operand_data.ENCODING_MAPS
    )
    immediates = immediates_from_records(core_operand_data.IMMEDIATE_RECORDS)
    return MachineTable(
        atomic_unit_names=units,
        physical_registers=registers,
        register_classes=classes,
        register_adapters=adapters,
        immediates=immediates,
        forms=machine_forms_from_records(
            CORE_FORM_RECORDS + MEMORY_FORM_RECORDS, classes, adapters, immediates
        ),
    )


CORE_MACHINE_TABLE = _machine_table()
validate_machine_table(CORE_MACHINE_TABLE, CORE_ENCODING_TABLE)
CORE_REGISTER_ENCODINGS = pack_register_encodings(CORE_MACHINE_TABLE)
CORE_IMPLICIT_OPERANDS = implicit_register_operands(CORE_MACHINE_TABLE)
