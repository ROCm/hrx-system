# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Loads the canonical Loom declaration model for generated artifacts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from loom.dsl import EncodingFamilyDef, EnumDef, Op, ParameterizedAttrDef


@dataclass(frozen=True)
class DialectGeneration:
    """Canonical declaration inputs owned by one dialect."""

    dialect: Any
    ops: list[Op]
    table_shards: Sequence[tuple[Any, Sequence[Op]]] | None
    parameterized_attrs: Sequence[ParameterizedAttrDef] = ()
    encoding_families: Sequence[EncodingFamilyDef] = ()
    types: Sequence[Any] = ()
    # Declarations used by structural contracts but emitted by another owner.
    referenced_ops: Sequence[Op] = ()


@dataclass(frozen=True)
class GenerationModel:
    """Complete op/type model consumed by Loom generators."""

    dialects: list[DialectGeneration]
    types: list[Any]
    # Model-owned enums emitted into standalone public C headers.
    generated_enums: tuple[EnumDef, ...] = ()


DialectGenerationLoader = Callable[[], DialectGeneration]


def _load_test_generation() -> DialectGeneration:
    from loom.dialect.test import (
        ALL_TEST_OPS,
        ALL_TEST_PARAMETERIZED_ATTRS,
        ALL_TEST_TYPES,
        test_ops,
    )

    return DialectGeneration(
        test_ops,
        list(ALL_TEST_OPS),
        None,
        ALL_TEST_PARAMETERIZED_ATTRS,
        types=ALL_TEST_TYPES,
    )


def _load_scalar_generation() -> DialectGeneration:
    from loom.dialect.scalar import ALL_SCALAR_OPS, SCALAR_OP_CATEGORY_GROUPS, scalar_ops

    return DialectGeneration(scalar_ops, list(ALL_SCALAR_OPS), SCALAR_OP_CATEGORY_GROUPS)


def _load_func_generation() -> DialectGeneration:
    from loom.dialect.func import ALL_FUNC_OPS, ALL_FUNC_PARAMETERIZED_ATTRS, func_ops

    return DialectGeneration(func_ops, list(ALL_FUNC_OPS), None, ALL_FUNC_PARAMETERIZED_ATTRS)


def _load_encoding_generation() -> DialectGeneration:
    from loom.dialect.encoding import (
        ALL_ENCODING_FAMILIES,
        ALL_ENCODING_OPS,
        ALL_ENCODING_PARAMETERIZED_ATTRS,
        encoding_ops,
    )

    return DialectGeneration(
        encoding_ops,
        list(ALL_ENCODING_OPS),
        None,
        parameterized_attrs=ALL_ENCODING_PARAMETERIZED_ATTRS,
        encoding_families=ALL_ENCODING_FAMILIES,
    )


def _load_pool_generation() -> DialectGeneration:
    from loom.dialect.pool import ALL_POOL_OPS, pool_ops

    return DialectGeneration(pool_ops, list(ALL_POOL_OPS), None)


def _load_global_generation() -> DialectGeneration:
    from loom.dialect.globals import ALL_GLOBAL_OPS, global_ops

    return DialectGeneration(global_ops, list(ALL_GLOBAL_OPS), None)


def _load_scf_generation() -> DialectGeneration:
    from loom.dialect.scf import ALL_SCF_OPS, scf_ops

    return DialectGeneration(scf_ops, list(ALL_SCF_OPS), None)


def _load_cfg_generation() -> DialectGeneration:
    from loom.dialect.cfg import ALL_CFG_OPS, cfg_ops

    return DialectGeneration(cfg_ops, list(ALL_CFG_OPS), None)


def _load_check_generation() -> DialectGeneration:
    from loom.dialect.check import ALL_CHECK_OPS, check_ops

    return DialectGeneration(check_ops, list(ALL_CHECK_OPS), None)


def _load_command_generation() -> DialectGeneration:
    from loom.dialect.command import ALL_COMMAND_OPS, command_ops

    return DialectGeneration(command_ops, list(ALL_COMMAND_OPS), None)


def _load_group_generation() -> DialectGeneration:
    from loom.dialect.group import ALL_GROUP_OPS, group_ops

    return DialectGeneration(group_ops, list(ALL_GROUP_OPS), None)


def _load_tile_generation() -> DialectGeneration:
    from loom.dialect.tile import ALL_TILE_OPS, tile_ops

    return DialectGeneration(tile_ops, list(ALL_TILE_OPS), None)


def _load_tensor_generation() -> DialectGeneration:
    from loom.dialect.tensor import ALL_TENSOR_OPS, tensor_ops

    return DialectGeneration(tensor_ops, list(ALL_TENSOR_OPS), None)


def _load_pipeline_generation() -> DialectGeneration:
    from loom.dialect.pipeline import ALL_PIPELINE_OPS, pipeline_ops

    return DialectGeneration(pipeline_ops, list(ALL_PIPELINE_OPS), None)


def _load_channel_generation() -> DialectGeneration:
    from loom.dialect.channel import ALL_CHANNEL_OPS, channel_ops

    return DialectGeneration(channel_ops, list(ALL_CHANNEL_OPS), None)


def _load_buffer_generation() -> DialectGeneration:
    from loom.dialect.buffer import ALL_BUFFER_OPS, buffer_ops

    return DialectGeneration(buffer_ops, list(ALL_BUFFER_OPS), None)


def _load_view_generation() -> DialectGeneration:
    from loom.dialect.view import ALL_VIEW_OPS, view_ops

    return DialectGeneration(view_ops, list(ALL_VIEW_OPS), None)


def _load_vector_generation() -> DialectGeneration:
    from loom.dialect.vector import ALL_VECTOR_OPS, VECTOR_OP_CATEGORY_GROUPS, vector_ops

    return DialectGeneration(vector_ops, list(ALL_VECTOR_OPS), VECTOR_OP_CATEGORY_GROUPS)


def _load_index_generation() -> DialectGeneration:
    from loom.dialect.index import ALL_INDEX_OPS, index_ops

    return DialectGeneration(index_ops, list(ALL_INDEX_OPS), None)


def _load_kernel_generation() -> DialectGeneration:
    from loom.dialect.func.defs import func_unreachable
    from loom.dialect.kernel import ALL_KERNEL_OPS, kernel_ops
    from loom.dialect.pipeline.defs import pipeline_strand

    return DialectGeneration(kernel_ops, list(ALL_KERNEL_OPS), None, referenced_ops=(func_unreachable, pipeline_strand))


def _load_target_generation() -> DialectGeneration:
    from loom.dialect.target import (
        ALL_TARGET_OPS,
        ALL_TARGET_PARAMETERIZED_ATTRS,
        target_ops,
    )

    return DialectGeneration(
        target_ops,
        list(ALL_TARGET_OPS),
        None,
        ALL_TARGET_PARAMETERIZED_ATTRS,
    )


def _load_low_generation() -> DialectGeneration:
    from loom.dialect.low import ALL_LOW_OPS, low_ops

    return DialectGeneration(low_ops, list(ALL_LOW_OPS), None)


def _load_template_generation() -> DialectGeneration:
    from loom.dialect.template import ALL_TEMPLATE_OPS, template_ops

    return DialectGeneration(template_ops, list(ALL_TEMPLATE_OPS), None)


def _load_pass_generation() -> DialectGeneration:
    from loom.dialect.pass_ import ALL_PASS_OPS, pass_ops

    return DialectGeneration(pass_ops, list(ALL_PASS_OPS), None)


def _load_config_generation() -> DialectGeneration:
    from loom.dialect.config import ALL_CONFIG_OPS, config_ops

    return DialectGeneration(config_ops, list(ALL_CONFIG_OPS), None)


def _load_type_generation() -> DialectGeneration:
    from loom.dialect.type import ALL_TYPE_OPS, type_ops

    return DialectGeneration(type_ops, list(ALL_TYPE_OPS), None)


def _load_error_generation() -> DialectGeneration:
    from loom.dialect.error import ALL_ERROR_OPS, error_ops

    return DialectGeneration(error_ops, list(ALL_ERROR_OPS), None)


def _load_ref_generation() -> DialectGeneration:
    from loom.dialect.ref import ALL_REF_OPS, ref_ops

    return DialectGeneration(ref_ops, list(ALL_REF_OPS), None)


def _load_sanitizer_generation() -> DialectGeneration:
    from loom.dialect.sanitizer import ALL_SANITIZER_OPS, sanitizer_ops

    return DialectGeneration(sanitizer_ops, list(ALL_SANITIZER_OPS), None)


def _load_amdgpu_generation() -> DialectGeneration:
    from loom.target.arch.amdgpu.dialect import ALL_AMDGPU_OPS, amdgpu_ops

    return DialectGeneration(amdgpu_ops, list(ALL_AMDGPU_OPS), None)


def _load_aie2_generation() -> DialectGeneration:
    from loom.target.arch.amd.xdna.aie2.dialect import (
        ALL_AIE2_OPS,
        ALL_AIE2_TYPES,
        aie2_ops,
    )

    return DialectGeneration(
        aie2_ops,
        list(ALL_AIE2_OPS),
        None,
        types=ALL_AIE2_TYPES,
    )


def _load_aie2p_generation() -> DialectGeneration:
    from loom.dialect.func import func_def
    from loom.target.arch.amd.xdna.aie2p.dialect import (
        ALL_AIE2P_OPS,
        ALL_AIE2P_TYPES,
        aie2p_ops,
    )

    return DialectGeneration(
        aie2p_ops,
        list(ALL_AIE2P_OPS),
        None,
        types=ALL_AIE2P_TYPES,
        referenced_ops=(func_def,),
    )


def _load_aie4_generation() -> DialectGeneration:
    from loom.target.arch.amd.xdna.aie4.dialect import ALL_AIE4_OPS, aie4_ops

    return DialectGeneration(aie4_ops, list(ALL_AIE4_OPS), None)


def _load_x86_generation() -> DialectGeneration:
    from loom.target.arch.x86.dialect import ALL_X86_OPS, x86_ops

    return DialectGeneration(x86_ops, list(ALL_X86_OPS), None)


def _load_spirv_generation() -> DialectGeneration:
    from loom.target.arch.spirv.dialect import ALL_SPIRV_OPS, ALL_SPIRV_TYPES, spirv_ops

    return DialectGeneration(spirv_ops, list(ALL_SPIRV_OPS), None, types=ALL_SPIRV_TYPES)


def _load_wasm_generation() -> DialectGeneration:
    from loom.target.arch.wasm.dialect import ALL_WASM_OPS, wasm_ops

    return DialectGeneration(wasm_ops, list(ALL_WASM_OPS), None)


def _load_vm_generation() -> DialectGeneration:
    from loom.target.arch.vm.dialect import ALL_VM_OPS, ALL_VM_TYPES, vm_ops

    return DialectGeneration(vm_ops, list(ALL_VM_OPS), None, types=ALL_VM_TYPES)


_DIALECT_GENERATION_LOADERS: tuple[tuple[str, DialectGenerationLoader], ...] = (
    ("test", _load_test_generation),
    ("scalar", _load_scalar_generation),
    ("func", _load_func_generation),
    ("encoding", _load_encoding_generation),
    ("pool", _load_pool_generation),
    ("global", _load_global_generation),
    ("scf", _load_scf_generation),
    ("cfg", _load_cfg_generation),
    ("check", _load_check_generation),
    ("command", _load_command_generation),
    ("group", _load_group_generation),
    ("tile", _load_tile_generation),
    ("tensor", _load_tensor_generation),
    ("pipeline", _load_pipeline_generation),
    ("channel", _load_channel_generation),
    ("buffer", _load_buffer_generation),
    ("view", _load_view_generation),
    ("vector", _load_vector_generation),
    ("index", _load_index_generation),
    ("kernel", _load_kernel_generation),
    ("target", _load_target_generation),
    ("low", _load_low_generation),
    ("template", _load_template_generation),
    ("pass", _load_pass_generation),
    ("config", _load_config_generation),
    ("type", _load_type_generation),
    ("ref", _load_ref_generation),
    ("error", _load_error_generation),
    ("sanitizer", _load_sanitizer_generation),
    ("amdgpu", _load_amdgpu_generation),
    ("aie2", _load_aie2_generation),
    ("aie2p", _load_aie2p_generation),
    ("aie4", _load_aie4_generation),
    ("x86", _load_x86_generation),
    ("spirv", _load_spirv_generation),
    ("wasm", _load_wasm_generation),
    ("vm", _load_vm_generation),
)


def dialect_names() -> tuple[str, ...]:
    """Returns dialect names available to declaration-model consumers."""
    return tuple(name for name, _ in _DIALECT_GENERATION_LOADERS)


def _load_core_types() -> list[Any]:
    from loom.builtin_types import ALL_BUILTIN_TYPES
    from loom.dialect.check import ALL_CHECK_TYPES
    from loom.dialect.group import ALL_GROUP_TYPES
    from loom.dialect.hal import ALL_HAL_TYPES
    from loom.dialect.kernel import ALL_KERNEL_TYPES
    from loom.dialect.pipeline import ALL_PIPELINE_TYPES

    return [
        *ALL_BUILTIN_TYPES,
        *ALL_CHECK_TYPES,
        *ALL_GROUP_TYPES,
        *ALL_HAL_TYPES,
        *ALL_KERNEL_TYPES,
        *ALL_PIPELINE_TYPES,
    ]


def load_generation_model() -> GenerationModel:
    """Loads all canonical Python DSL declarations."""
    from loom.dialect.combining import CombiningKind

    return GenerationModel(
        dialects=[loader() for _, loader in _DIALECT_GENERATION_LOADERS],
        types=_load_core_types(),
        generated_enums=(CombiningKind,),
    )


def load_dialect_generation(dialect_name: str) -> DialectGeneration:
    """Loads the Python DSL declarations for one dialect."""
    loaders = dict(_DIALECT_GENERATION_LOADERS)
    loader = loaders.get(dialect_name)
    if loader is None:
        raise ValueError(f"unknown dialect {dialect_name!r}; expected one of {', '.join(dialect_names())}")
    return loader()
