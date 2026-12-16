# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Semantic and readability contracts for Loom C++ rendering."""

import pytest

from loom.format.cxx.renderer import CxxRenderError, render_module
from loom.format.cxx.test_support import LOOP_MODULE, SOURCE_MODULE
from loom.format.source import load_module
from loom.ir import DynamicDim, Module, ShapedType


def _module_with_float_comparison(predicate: str) -> Module:
    source = SOURCE_MODULE.replace(
        "  %value = view.load %slice[0] : view<1xf32> -> f32\n",
        "  %value = view.load %slice[0] : view<1xf32> -> f32\n"
        "  %limit = scalar.constant 0.0 : f32\n"
        f"  %comparison = scalar.cmpf {predicate}, %value, %limit : f32\n",
    )
    return load_module(source.encode())


def test_projects_dynamic_subview_with_index_identity() -> None:
    result = render_module(load_module(SOURCE_MODULE.encode()))

    assert (
        result
        == """\
#include <loomcxx/kernel.h>

[[loom::kernel, loom::workgroup_count(1, 1, 1), loom::workgroup_size(1, 1, 1)]]
void copy_one(const float* input, float* output) {
  auto input_view = loom::buffer::view<4>(input, {});
  unsigned workitem = static_cast<unsigned>(loom::kernel::workitem::id.x);
  loom::type::index v43 = loom::index::cast(workitem);
  auto slice = loom::view::subview<1>(input_view, loom::type::indices{v43}, {});
  float value = loom::view::load<loom::memory_access::may_alias>(slice, 0);
  auto output_view = loom::buffer::view<4>(output, {});
  loom::view::store<loom::memory_access::may_alias>(value, output_view, v43);
}
"""
    )
    assert "v42" not in result
    assert "unsigned long long" not in result
    assert "9223372036854775807" not in result


def test_projects_multiple_kernels_in_one_translation_unit() -> None:
    result = render_module(load_module((SOURCE_MODULE + "\n" + LOOP_MODULE).encode()))

    assert result.count("#include <loomcxx/kernel.h>") == 1
    assert result.index("void copy_one(") < result.index("void accumulate()")
    assert "}\n\n[[loom::kernel" in result
    assert "output_1" not in result


def test_preserves_kernel_symbols_with_valid_unique_source_names() -> None:
    source = """\
kernel.def @library.dispatch(%groups: index) {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%groups, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  kernel.return
}

kernel.def @library_dispatch() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  kernel.return
}

command.def public @run() launch() {
  %one = index.constant 1 : index
  kernel.launch @library.dispatch[%one]() : [index]()
  kernel.launch @library_dispatch() : ()
  command.return
}
"""

    result = render_module(load_module(source.encode()))

    assert (
        "static loom::kernel::configuration "
        "library_dispatch_configuration(loom::type::index groups)" in result
    )
    assert (
        "[[loom::kernel(library_dispatch_configuration), "
        'loom::symbol("library.dispatch")]]\nvoid library_dispatch()' in result
    )
    assert (
        '[[loom::kernel, loom::symbol("library_dispatch"), '
        "loom::workgroup_count(1, 1, 1), loom::workgroup_size(1, 1, 1)]]\n"
        "void library_dispatch_2()" in result
    )
    assert (
        "loom::kernel::launch<library_dispatch>("
        "loom::kernel::workload(loom::type::index{1}));" in result
    )
    assert "loom::kernel::launch<library_dispatch_2>();" in result
    assert "void library.dispatch" not in result


def test_projects_selected_kernels_from_a_mixed_module_in_source_order() -> None:
    source = (
        "func.def @helper() {\n  func.return\n}\n\n"
        + SOURCE_MODULE
        + "\n"
        + LOOP_MODULE
    )
    module = load_module(source.encode())
    original_operations = tuple(module.body.ops)

    result = render_module(module, roots=("@accumulate", "copy_one"))

    assert result.index("void copy_one(") < result.index("void accumulate()")
    assert "helper" not in result
    assert tuple(module.body.ops) == original_operations


def test_projects_distinct_kernel_targets_in_one_translation_unit() -> None:
    source = (
        "amdgpu.target<gfx1100> @first_target\n"
        "amdgpu.target<gfx942> @second_target\n"
        + SOURCE_MODULE.replace(
            "kernel.def @copy_one()", "kernel.def target(@first_target) @copy_one()"
        )
        + "\n"
        + LOOP_MODULE.replace(
            "kernel.def @accumulate()",
            "kernel.def target(@second_target) @accumulate()",
        )
    )

    result = render_module(load_module(source.encode()))

    assert result.count("#include <loomcxx/target/amdgpu.h>") == 1
    assert (
        'constexpr loom::amdgpu::target rendered_target_first_target{.kind = "gfx1100"};'
        in result
    )
    assert (
        'constexpr loom::amdgpu::target rendered_target_second_target{.kind = "gfx942"};'
        in result
    )
    assert "loom::target(rendered_target_first_target)" in result
    assert "loom::target(rendered_target_second_target)" in result


def test_projects_only_the_target_referenced_by_a_selected_kernel() -> None:
    source = (
        "amdgpu.target<gfx1100> @first_target\n"
        "amdgpu.target<gfx942> @second_target\n"
        + SOURCE_MODULE.replace(
            "kernel.def @copy_one()", "kernel.def target(@first_target) @copy_one()"
        )
        + "\n"
        + LOOP_MODULE.replace(
            "kernel.def @accumulate()",
            "kernel.def target(@second_target) @accumulate()",
        )
    )

    result = render_module(load_module(source.encode()), roots=("@accumulate",))

    assert "void copy_one(" not in result
    assert "void accumulate()" in result
    assert 'constexpr loom::amdgpu::target rendered_target{.kind = "gfx942"};' in result
    assert "gfx1100" not in result


@pytest.mark.parametrize(
    ("roots", "message"),
    [
        (("@",), "callable root name is empty"),
        (("@missing",), "callable root '@missing' was not found"),
        (
            ("copy_one", "@copy_one"),
            "callable root '@copy_one' is repeated",
        ),
    ],
)
def test_rejects_invalid_callable_root_selections(
    roots: tuple[str, ...], message: str
) -> None:
    with pytest.raises(CxxRenderError, match=message):
        render_module(load_module(SOURCE_MODULE.encode()), roots=roots)


def test_projects_selected_function_roots_without_unrelated_kernels() -> None:
    module = load_module(
        ("func.def public @helper() {\n  func.return\n}\n\n" + SOURCE_MODULE).encode()
    )

    result = render_module(module, roots=("@helper",))

    assert '[[loom::symbol("helper")]]' in result
    assert "void helper()" in result
    assert "copy_one" not in result


def test_projects_callable_retention_policy() -> None:
    source = """\
func.decl retain @external()

func.def retain @helper() {
  func.return
}

command.def retain @schedule() launch() {
  command.return
}

pipeline.def<kernel> retain @resident() run() {
}

""" + SOURCE_MODULE.replace("kernel.def @copy_one()", "kernel.def retain @copy_one()")

    result = render_module(load_module(source.encode()))

    assert '[[loom::symbol("external"), loom::retain]]' in result
    assert '[[loom::symbol("helper"), loom::retain]]' in result
    assert '[[loom::command_program, loom::symbol("schedule"), loom::retain]]' in result
    assert (
        '[[loom::pipeline("kernel"), loom::symbol("resident"), loom::retain]]' in result
    )
    assert "loom::retain]]\nvoid copy_one" in result


def test_projects_command_program_signatures_and_schedule_regions() -> None:
    source = """\
command.decl public @decode.leaf(%tokens: i32, %tile_dim0: index, %tile_layout: encoding<layout>) launch(%parameters: buffer, %tile: view<[%tile_dim0]x4xf32, %tile_layout>)

command.def public @decode.root(%tokens: i32, %tile_dim0: index, %tile_layout: encoding<layout>) launch(%parameters: buffer, %tile: view<[%tile_dim0]x4xf32, %tile_layout>) where [ne(%tokens, 0)] {
  command.serial {
    command.concurrent {
      command.launch @decode.leaf[%tokens, %tile_dim0, %tile_layout](%parameters, %tile) : [i32, index, encoding<layout>](buffer, view<[%tile_dim0]x4xf32, %tile_layout>)
    }
  }
  command.return
}

command.def public @ignored() launch() {
  command.return
}
"""

    result = render_module(load_module(source.encode()), roots=("decode.root",))

    assert result.count("#include <loomcxx/command.h>") == 1
    assert 'loom::symbol("decode.leaf")' in result
    assert 'loom::symbol("decode.root")' in result
    assert "ignored" not in result
    assert (
        "unsigned tokens, [[loom::launch]] "
        "loom::type::buffer<unsigned char> parameters, "
        "loom::type::view<loom::type::shape<loom::type::dynamic, 4>, float, "
        "loom::type::encoding<loom::encoding::role::layout, 2>> tile"
    ) in result
    assert "[[loom::serial]] {" in result
    assert "[[loom::concurrent]] {" in result
    assert "loom::command::launch<decode_leaf>(tokens, parameters, tile);" in result


def test_projects_kernel_scoped_pipeline_contracts_and_launches() -> None:
    source = """\
pipeline.decl<kernel> @resident(%width: index) run(%input: buffer, %output: buffer) where [multiple_of(%width, 4)]

command.def public @run(%width: index) launch(%input: buffer, %output: buffer) {
  kernel.launch @resident[%width](%input, %output) : [index](buffer, buffer)
  command.return
}
"""

    result = render_module(load_module(source.encode()), roots=("run",))

    assert '[[loom::pipeline("kernel"), loom::symbol("resident")]]' in result
    assert (
        "void resident(loom::type::index width, [[loom::launch]] "
        "loom::type::buffer<unsigned char> input, "
        "loom::type::buffer<unsigned char> output) "
        "[[loom::where(loom::predicate::multiple_of(width, 4))]];" in result
    )
    assert "loom::kernel::launch<resident>(width, input, output);" in result
    assert "pipeline.decl" not in result


def test_pipeline_buffer_contract_accepts_dynamic_view_argument() -> None:
    source = """\
pipeline.decl<kernel> @consume() run(%input: buffer)

command.def public @run(%width: index) launch(%input: view<[%width]xf32>) {
  kernel.launch @consume(%input) : (view<[%width]xf32>)
  command.return
}
"""

    result = render_module(load_module(source.encode()), roots=("run",))

    assert (
        "void consume([[loom::launch]] "
        "loom::type::buffer<unsigned char> input);" in result
    )
    assert (
        "void run([[loom::launch]] loom::type::view<"
        "loom::type::shape<loom::type::dynamic>, float> input)" in result
    )
    assert "loom::kernel::launch<consume>(input);" in result


def test_projects_implicit_and_ranged_kernel_launch_contracts() -> None:
    source = """\
kernel.def @bounded() {
  %count_x = config.get @bounded.workgroup_count.x : index
  %count_y = config.get @bounded.workgroup_count.y : index
  %count_z = config.get @bounded.workgroup_count.z : index
  %size_x = config.get @bounded.workgroup_size.x : index
  %size_y = config.get @bounded.workgroup_size.y : index
  %size_z = config.get @bounded.workgroup_size.z : index
  kernel.launch.config workgroups(%count_x, %count_y, %count_z) workgroup_size(%size_x, %size_y, %size_z) : index
} launch() {
  kernel.return
}

config.decl @bounded.workgroup_count.x : index
config.decl @bounded.workgroup_count.y : index
config.decl @bounded.workgroup_count.z : index
config.decl @bounded.workgroup_size.x : %size_x: index where [range(%size_x, 32, 128)]
config.decl @bounded.workgroup_size.y : %size_y: index where [range(%size_y, 1, 1)]
config.decl @bounded.workgroup_size.z : %size_z: index where [range(%size_z, 1, 1)]
"""

    result = render_module(load_module(source.encode()), roots=("bounded",))

    assert "[[loom::kernel, loom::workgroup_size_range(32, 128, 1, 1, 1, 1)]]" in result
    assert "workgroup_count" not in result
    assert "config.decl" not in result


def test_keeps_launch_config_globals_read_by_the_kernel_body() -> None:
    source = """\
kernel.def @configured() {
  %count_x = config.get @configured.workgroup_count.x : index
  %count_y = config.get @configured.workgroup_count.y : index
  %count_z = config.get @configured.workgroup_count.z : index
  %size_x = config.get @configured.workgroup_size.x : index
  %size_y = config.get @configured.workgroup_size.y : index
  %size_z = config.get @configured.workgroup_size.z : index
  kernel.launch.config workgroups(%count_x, %count_y, %count_z) workgroup_size(%size_x, %size_y, %size_z) : index
} launch(%output: buffer) {
  %count = config.get @configured.workgroup_count.x : index
  %value = index.cast %count : index to i32
  %byte_offset = index.constant 0 : offset
  %output_view = buffer.view %output[%byte_offset] : buffer -> view<1xi32>
  view.store %value, %output_view[0] : i32, view<1xi32>
  kernel.return
}

config.decl @configured.workgroup_count.x : index
config.decl @configured.workgroup_count.y : index
config.decl @configured.workgroup_count.z : index
config.decl @configured.workgroup_size.x : index
config.decl @configured.workgroup_size.y : index
config.decl @configured.workgroup_size.z : index
"""

    result = render_module(load_module(source.encode()))

    assert "extern const loom::type::index workgroup_count_x;" in result
    assert "extern const loom::type::index workgroup_size_x;" in result
    assert "static loom::kernel::configuration configured_configuration()" in result
    assert result.count("loom::index::cast<unsigned>(workgroup_count_x)") == 2


def test_projects_ordinary_configuration_declarations() -> None:
    source = (
        "config.decl @library.option : %option: index "
        "where [range(%option, 1, 64), multiple_of(%option, 4)]\n\n"
        "func.def public @read_option() -> (index) {\n"
        "  %option = config.get @library.option : index\n"
        "  func.return %option : index\n"
        "}\n"
    )

    result = render_module(load_module(source.encode()))

    assert (
        result
        == """\
#include <loomcxx/index.h>
#include <loomcxx/predicate.h>

[[loom::config(\"library.option\"), loom::where(loom::predicate::range(1, 64) && loom::predicate::multiple_of(4))]]
extern const loom::type::index option;

[[loom::symbol(\"read_option\")]]
loom::type::index read_option();

[[loom::symbol(\"read_option\")]]
loom::type::index read_option() {
  return option;
}
"""
    )


def test_rejects_ranked_configuration_encodings_without_a_source_rank() -> None:
    source = """\
config.decl @layout : encoding<layout>

func.def public @read_layout() -> (encoding<layout>) {
  %layout = config.get @layout : encoding<layout>
  func.return %layout : encoding<layout>
}
"""

    with pytest.raises(
        CxxRenderError,
        match="ranked layout and storage configs require a source rank",
    ):
        render_module(load_module(source.encode()))


@pytest.mark.parametrize("peer", ["i32", "offset"])
def test_diagnoses_mixed_address_predicate_domains(peer: str) -> None:
    source = f"""func.decl @compare(%x: index, %y: {peer}) where [lt(%x, %y)]"""
    with pytest.raises(
        CxxRenderError, match=r"C\+\+ address predicates require one domain"
    ):
        render_module(load_module(source.encode()))


def test_rejects_command_signatures_without_a_source_order_projection() -> None:
    source = """\
command.def public @misordered(%dimension: index, %token: i32) launch(%output: view<[%dimension]xf32>) {
  command.return
}
"""

    with pytest.raises(
        CxxRenderError,
        match="staged signature dependencies do not form a C\\+\\+ source-order projection",
    ):
        render_module(load_module(source.encode()))


@pytest.mark.parametrize(
    "source",
    [
        "func.def public @shared(%size: index, %first: view<[%size]xf32>, "
        "%second: view<[%size]xf32>) { func.return }",
        "command.def public @shared(%size: index) "
        "launch(%first: view<[%size]xf32>, %second: view<[%size]xf32>) "
        "{ command.return }",
        "kernel.def @shared(%size: index, %first: view<[%size]xf32>, "
        "%second: view<[%size]xf32>) { "
        "%one = index.constant 1 : index\n"
        "kernel.launch.config workgroups(%one, %one, %one) "
        "workgroup_size(%one, %one, %one) : index\n"
        "} launch() { kernel.return }",
    ],
)
def test_rejects_shared_formal_dimensions_without_weakening_equality(
    source: str,
) -> None:
    with pytest.raises(
        CxxRenderError,
        match="dependencies do not form a C\\+\\+ source-order projection",
    ):
        render_module(load_module(source.encode()))


def test_preserves_scalar_kernel_arguments() -> None:
    source = SOURCE_MODULE.replace(
        "} launch(%input: buffer, %output: buffer) {",
        "} launch(%element_count: i32, %input: buffer, %output: buffer) {",
    )

    result = render_module(load_module(source.encode()))

    assert "unsigned element_count," in result


def test_projects_explicit_dense_layout_at_shaped_use() -> None:
    source = SOURCE_MODULE.replace(
        "  %input_view = buffer.view %input[%zero] : buffer -> view<4xf32>\n",
        "  %input_layout = encoding.layout.dense : encoding<layout>\n"
        "  %input_view = buffer.view %input[%zero] : buffer -> "
        "view<4xf32, %input_layout>\n",
    ).replace(
        "  %slice = view.subview %input_view[%43] : view<4xf32> -> view<1xf32>\n"
        "  %value = view.load %slice[0] : view<1xf32> -> f32\n",
        "  %slice = view.subview %input_view[%43] : "
        "view<4xf32, %input_layout> -> view<1xf32, %input_layout>\n"
        "  %value = view.load %slice[0] : view<1xf32, %input_layout> -> f32\n",
    )

    result = render_module(load_module(source.encode()))

    assert (
        "loom::buffer::view<4>(input, {}, loom::encoding::layout::dense<1>())" in result
    )


def test_projects_explicit_strided_layout_values() -> None:
    source = SOURCE_MODULE.replace(
        "  %input_view = buffer.view %input[%zero] : buffer -> view<4xf32>\n",
        "  %row_stride = index.constant 8 : index\n"
        "  %input_layout = encoding.layout.strided [%row_stride] : "
        "encoding<layout>\n"
        "  %input_view = buffer.view %input[%zero] : buffer -> "
        "view<4xf32, %input_layout>\n",
    ).replace(
        "  %slice = view.subview %input_view[%43] : view<4xf32> -> view<1xf32>\n"
        "  %value = view.load %slice[0] : view<1xf32> -> f32\n",
        "  %slice = view.subview %input_view[%43] : "
        "view<4xf32, %input_layout> -> view<1xf32, %input_layout>\n"
        "  %value = view.load %slice[0] : view<1xf32, %input_layout> -> f32\n",
    )

    result = render_module(load_module(source.encode()))

    assert (
        "auto input_layout = loom::encoding::layout::strided(loom::type::index{8});"
    ) in result
    assert "loom::buffer::view<4>(input, {}, input_layout)" in result


def test_projects_static_strided_layout_values() -> None:
    encoding = "#encoding.layout.strided<strides=[8]>"
    source = SOURCE_MODULE.replace(
        "  %input_view = buffer.view %input[%zero] : buffer -> view<4xf32>\n",
        "  %input_view = buffer.view %input[%zero] : buffer -> "
        f"view<4xf32, {encoding}>\n",
    ).replace(
        "  %slice = view.subview %input_view[%43] : view<4xf32> -> view<1xf32>\n"
        "  %value = view.load %slice[0] : view<1xf32> -> f32\n",
        "  %slice = view.subview %input_view[%43] : "
        f"view<4xf32, {encoding}> -> view<1xf32, {encoding}>\n"
        f"  %value = view.load %slice[0] : view<1xf32, {encoding}> -> f32\n",
    )

    result = render_module(load_module(source.encode()))

    assert (
        "loom::buffer::view<4>(input, {}, "
        "loom::encoding::layout::strided(loom::type::index{8}))"
    ) in result


def test_projects_exposed_kernel_topology_family() -> None:
    source = SOURCE_MODULE.replace(
        "  %zero = index.constant 0 : offset\n",
        "  %zero = index.constant 0 : offset\n"
        "  %workgroup_count_index = kernel.workgroup.count<x> : index\n"
        "  %workgroup_count = index.cast %workgroup_count_index : index to i32\n"
        "  %workgroup_size_index = kernel.workgroup.size<y> : index\n"
        "  %workgroup_size = index.cast %workgroup_size_index : index to i32\n"
        "  %subgroup_count_index = kernel.subgroup.count : index\n"
        "  %subgroup_count = index.cast %subgroup_count_index : index to i32\n"
        "  %subgroup_size_index = kernel.subgroup.size : index\n"
        "  %subgroup_size = index.cast %subgroup_size_index : index to i32\n"
        "  %lane_index = kernel.subgroup.lane.id : index\n"
        "  %lane = index.cast %lane_index : index to i32\n",
    )

    result = render_module(load_module(source.encode()))

    assert (
        "unsigned workgroup_count = "
        "static_cast<unsigned>(loom::kernel::workgroup::count.x);"
    ) in result
    assert (
        "unsigned workgroup_size = "
        "static_cast<unsigned>(loom::kernel::workgroup::size.y);"
    ) in result
    assert (
        "unsigned subgroup_count = "
        "static_cast<unsigned>(loom::kernel::subgroup::count());"
    ) in result
    assert (
        "unsigned subgroup_size = "
        "static_cast<unsigned>(loom::kernel::subgroup::size());"
    ) in result
    assert (
        "unsigned lane = static_cast<unsigned>(loom::kernel::subgroup::lane_id());"
    ) in result


def test_projects_loop_carried_ssa_as_mutable_cxx_state() -> None:
    result = render_module(load_module(LOOP_MODULE.encode()))

    assert "float sum = 0.0f;" in result
    assert (
        "[[loom::unroll(loom::type::index{4}), "
        "loom::pipeline(loom::type::index{2}), "
        'loom::schedule("recurrence")]]' in result
    )
    assert "for (unsigned index = 0u; index < 4u; ++index) {" in result
    assert "sum = sum + 1.0f;" in result
    assert "next" not in result


def test_preserves_index_domain_in_scheduled_counted_loops() -> None:
    source = LOOP_MODULE.replace(": offset", ": index")

    result = render_module(load_module(source.encode()))

    assert (
        "[[loom::unroll(loom::type::index{4}), "
        "loom::pipeline(loom::type::index{2}), "
        'loom::schedule("recurrence")]]' in result
    )
    assert "for (int index = 0; index < 4; ++index) {" in result


@pytest.mark.parametrize(
    ("domain", "upper", "step", "expected"),
    [
        ("index", (1 << 31) - 1, 1, "int index = 0; index < 2147483647; ++index"),
        ("index", (1 << 31) - 2, 2, "int index = 0; index < 2147483646; index += 2"),
        (
            "offset",
            (1 << 32) - 1,
            1,
            "unsigned index = 0u; index < 4294967295u; ++index",
        ),
        (
            "offset",
            (1 << 32) - 2,
            2,
            "unsigned index = 0u; index < 4294967294u; index += 2u",
        ),
    ],
)
def test_preserves_nonwrapping_counted_loop_boundaries(
    domain: str, upper: int, step: int, expected: str
) -> None:
    source = (
        LOOP_MODULE.replace(": offset", f": {domain}")
        .replace("%upper = index.constant 4", f"%upper = index.constant {upper}")
        .replace("%step = index.constant 1", f"%step = index.constant {step}")
    )

    result = render_module(load_module(source.encode()))

    assert f"for ({expected}) {{" in result


@pytest.mark.parametrize(
    ("domain", "upper"),
    [("index", (1 << 31) - 1), ("offset", (1 << 32) - 1)],
)
def test_rejects_scheduled_counted_loops_that_can_overflow(
    domain: str, upper: int
) -> None:
    source = (
        LOOP_MODULE.replace(": offset", f": {domain}")
        .replace("%upper = index.constant 4", f"%upper = index.constant {upper}")
        .replace("%step = index.constant 1", "%step = index.constant 2")
    )

    with pytest.raises(
        CxxRenderError,
        match="scheduled loop has no recoverable nonwrapping integer C\\+\\+ induction contract",
    ):
        render_module(load_module(source.encode()))


def test_stages_vector_insert_before_replacing_a_distinct_loop_carrier() -> None:
    source = """\
kernel.def @replace_lane() {
  %count = index.constant 1 : index
  kernel.launch.config workgroups(%count, %count, %count) workgroup_size(%count, %count, %count) : index
} launch() {
  %zero = scalar.constant 0 : i32
  %one = scalar.constant 1 : i32
  %initial = vector.splat %zero : vector<4xi32>
  %source = vector.splat %one : vector<4xi32>
  %lower = index.constant 0 : offset
  %upper = index.constant 4 : offset
  %step = index.constant 1 : offset
  %result = scf.for %index = [%lower to %upper step %step](%carried = %initial : vector<4xi32>) -> (vector<4xi32>) {
    %lane = vector.extract %carried[0] : vector<4xi32> -> i32
    %next = vector.insert %lane into %source[1] : i32, vector<4xi32>
    scf.yield %next : vector<4xi32>
  }
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert "unsigned lane = result[0];" in result
    assert "auto next_next = source;" in result
    assert "next_next[1] = lane;" in result
    assert "result = next_next;" in result


def test_projects_dependent_view_loop_carriers() -> None:
    source = """\
kernel.def @crop() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%input: buffer, %rows: index, %iterations: offset) {
  %zero_offset = index.constant 0 : offset
  %source = buffer.view %input[%zero_offset] : buffer -> view<[%rows]x4xi32>
  %step = index.constant 1 : offset
  %final_rows, %final = scf.for %i = [%zero_offset to %iterations step %step](%body_rows = %rows : index, %body = %source : view<[%rows]x4xi32>) -> (index, view<[%final_rows]x4xi32>) {
    %one = index.constant 1 : index
    %zero = index.constant 0 : index
    %next_rows = index.sub %body_rows, %one : index
    %next = view.subview %body[%one, %zero] : view<[%body_rows]x4xi32> -> view<[%next_rows]x4xi32>
    scf.yield %next_rows, %next : index, view<[%next_rows]x4xi32>
  }
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert (
        result
        == """\
#include <loomcxx/kernel.h>

[[loom::kernel, loom::workgroup_count(1, 1, 1), loom::workgroup_size(1, 1, 1)]]
void crop(const unsigned* input, loom::type::index rows, loom::type::offset iterations) {
  auto source = loom::buffer::view<loom::type::dynamic, 4>(input, loom::type::indices{rows});
  loom::type::index final_rows = rows;
  auto final = source;
  for (loom::type::offset i = loom::type::offset{0}; i < iterations; i = i + loom::type::offset{1}) {
    final_rows = final_rows - loom::type::index{1};
    final = loom::view::subview<loom::type::dynamic, 4>(final, loom::type::indices{loom::type::index{1}, loom::type::index{0}}, loom::type::indices{final_rows});
  }
}
"""
    )


def test_rejects_unbound_dynamic_view_dimensions() -> None:
    source = """\
kernel.def @unbound() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%input: buffer, %extent: index) {
  %zero = index.constant 0 : offset
  %view = buffer.view %input[%zero] : buffer -> view<[%extent]xi32>
  kernel.return
}
"""
    module = load_module(source.encode())
    view = next(value for value in module.values if value.name == "view")
    assert isinstance(view.type, ShapedType)
    view.type = ShapedType(
        type_kind=view.type.type_kind,
        element_type=view.type.element_type,
        dims=(DynamicDim(),),
        encoding=view.type.encoding,
        alignment=view.type.alignment,
    )

    with pytest.raises(
        CxxRenderError,
        match="unbound dynamic view dimension has no C\\+\\+ projection",
    ):
        render_module(module)


def test_projects_vector_absolute_value_as_typed_intrinsic() -> None:
    source = SOURCE_MODULE.replace(
        "  %value = view.load %slice[0] : view<1xf32> -> f32\n",
        "  %loaded = view.load %slice[0] : view<1xf32> -> f32\n"
        "  %values = vector.splat %loaded : vector<4xf32>\n"
        "  %absolute = vector.absf %values : vector<4xf32>\n"
        "  %value = vector.extract %absolute[0] : vector<4xf32> -> f32\n",
    )

    result = render_module(load_module(source.encode()))

    assert "#include <loomcxx/vector.h>" in result
    assert "Float32x4 absolute = loom::vector::absf(values);" in result


def test_projects_scalar_intrinsic_family_through_public_facade() -> None:
    source = """\
kernel.def @scalar_math() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%input: f32) {
  %exponential = scalar.expf<afn> %input : f32
  %fast_exponential = scalar.expf<fast> %input : f32
  %sine = scalar.sinf<afn|preserve> %input : f32
  %fast_preserved_sine = scalar.sinf<fast|preserve> %input : f32
  %cosine = scalar.cosf<reassoc|afn> %input : f32
  %fraction, %exponent = scalar.frexpf %input : f32, i32
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert "#include <loomcxx/scalar.h>" in result
    assert "float exponential = loom::scalar::approximate::expf(input);" in result
    assert (
        "[[loom::fastmath]] float fast_exponential = "
        "loom::scalar::approximate::expf(input);" in result
    )
    assert "float sine = loom::scalar::approximate::preserved::sinf(input);" in result
    assert (
        "[[loom::fastmath]] float fast_preserved_sine = "
        "loom::scalar::approximate::preserved::sinf(input);" in result
    )
    assert (
        '[[loom::fastmath("reassoc")]] float cosine = '
        "loom::scalar::approximate::cosf(input);" in result
    )
    assert "auto decomposition = loom::scalar::frexpf(input);" in result


def test_projects_general_vector_dot_with_its_math_contract() -> None:
    source = """\
kernel.def @dot() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%input: f32) {
  %values = vector.splat %input : vector<4xf32>
  %result = vector.dotf<reassoc|contract> %values, %values, %input : vector<4xf32>, vector<4xf32>, f32
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert "#include <loomcxx/vector.h>" in result
    assert (
        '[[loom::fastmath("reassoc", "contract")]] float result = '
        "loom::vector::dotf(values, values, input);" in result
    )


def test_preserves_signed_view_elements_required_by_a_comparison() -> None:
    source = """\
kernel.def @page_present() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%pages: buffer) {
  %zero_offset = index.constant 0 : offset
  %pages_view = buffer.view %pages[%zero_offset] : buffer -> view<1xi32>
  %page_id = view.load %pages_view[0] : view<1xi32> -> i32
  %zero = scalar.constant 0 : i32
  %present = scalar.cmpi sge, %page_id, %zero : i32
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert "void page_present(const int* pages)" in result
    assert (
        "int page_id = loom::view::load<loom::memory_access::may_alias>("
        "pages_view, 0);" in result
    )
    assert "bool present = page_id >= 0;" in result


@pytest.mark.parametrize("width", [8, 16, 32, 64])
@pytest.mark.parametrize(
    ("predicate", "token"), [("ult", "<"), ("eq", "=="), ("ne", "!=")]
)
def test_comparisons_preserve_bits_across_mixed_signed_uses(
    width: int, predicate: str, token: str
) -> None:
    source = f"""\
func.def public @compare(%lhs: i{width}, %rhs: i{width}) -> (i1) {{
  %signed_use = scalar.sitofp %lhs : i{width} to f64
  %result = scalar.cmpi {predicate}, %lhs, %rhs : i{width}
  func.return %result : i1
}}
"""
    result = render_module(load_module(source.encode()))
    interpretation = {
        8: "unsigned char",
        16: "unsigned short",
        32: "unsigned",
        64: "unsigned long long",
    }[width]
    assert f"static_cast<{interpretation}>(lhs) {token} rhs" in result


@pytest.mark.parametrize(
    ("predicate", "token"), [("slt", ">"), ("sle", ">="), ("sgt", "<"), ("sge", "<=")]
)
def test_signed_one_bit_comparisons_reverse_boolean_order(
    predicate: str, token: str
) -> None:
    source = f"""\
func.def public @compare(%lhs: i1, %rhs: i1) -> (i1) {{
  %result = scalar.cmpi {predicate}, %lhs, %rhs : i1
  func.return %result : i1
}}
"""
    result = render_module(load_module(source.encode()))
    assert f"lhs {token} rhs" in result


def test_signed_comparison_uses_the_loop_carriers_actual_type() -> None:
    source = """\
func.def public @maximum(%lhs: i64, %rhs: i64) -> (i64) {
  %result = scf.while(%value = %lhs : i64) -> (i64) {
    %less = scalar.cmpi slt, %value, %rhs : i64
    scf.condition %less, %value : i1, i64
  } do(%current: i64) {
    scf.yield %rhs : i64
  }
  func.return %result : i64
}
"""
    result = render_module(load_module(source.encode()))
    assert "static_cast<long long>(result) < rhs" in result


def test_projects_numeric_conversions_through_the_public_facade() -> None:
    source = """\
kernel.def @conversions() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%integer: i32, %floating: f32) {
  %signed_float = scalar.sitofp %integer : i32 to f32
  %unsigned_float = scalar.uitofp %integer : i32 to f32
  %signed_integer = scalar.fptosi %floating : f32 to i32
  %unsigned_integer = scalar.fptoui %floating : f32 to i32
  %values = vector.splat %integer : vector<4xi32>
  %signed_vector = vector.sitofp %values : vector<4xi32> to vector<4xf32>
  %unsigned_vector = vector.uitofp %values : vector<4xi32> to vector<4xf32>
  %signed_lanes = vector.fptosi %signed_vector : vector<4xf32> to vector<4xi32>
  %unsigned_lanes = vector.fptoui %unsigned_vector : vector<4xf32> to vector<4xi32>
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert "#include <loomcxx/numeric.h>" in result
    assert "float signed_float = loom::convert<float>(integer);" in result
    assert (
        "float unsigned_float = loom::convert<float>("
        "loom::convert<unsigned>(integer));" in result
    )
    assert "int signed_integer = loom::convert<int>(floating);" in result
    assert "unsigned unsigned_integer = loom::convert<unsigned>(floating);" in result
    assert "Float32x4 signed_vector = loom::convert<Float32x4>(values);" in result
    assert (
        "Float32x4 unsigned_vector = loom::convert<Float32x4>("
        "loom::convert<UInt32x4>(values));" in result
    )
    assert "Int32x4 signed_lanes = loom::convert<Int32x4>(signed_vector);" in result
    assert (
        "UInt32x4 unsigned_lanes = loom::convert<UInt32x4>(unsigned_vector);" in result
    )
    assert "__builtin_convertvector" not in result


def test_projects_static_encoding_through_the_public_schema_facade() -> None:
    source = SOURCE_MODULE.replace(
        "  %zero = index.constant 0 : offset\n",
        "  %schema = encoding.define #encoding.f4e2m1<"
        "affine=scale_only, payload_elements=64, "
        "payload_packing=little_endian_nibbles, payload_registers=8, "
        "scale_format=e8m0, scale_group_elements=32, scale_operands=1, "
        "scale_topology=block_1d, zero_scale_fallback=true> : "
        "encoding<schema>\n"
        "  %zero = index.constant 0 : offset\n",
    )

    result = render_module(load_module(source.encode()))

    assert "#include <loomcxx/encoding.h>" in result
    assert (
        "auto schema = loom::encoding::define<loom::encoding::f4e2m1{"
        ".payload_elements = 64}>();" in result
    )


def test_projects_named_decode_auxiliary_through_a_record() -> None:
    source = """\
kernel.def @decode() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  %zero = scalar.constant 0 : i32
  %payload = vector.splat %zero : vector<4xi32>
  %scale = vector.splat %zero : vector<1xi32>
  %schema = encoding.define #encoding.f4e2m1<affine=scale_only, payload_elements=32, payload_packing=little_endian_nibbles, payload_registers=4, scale_format=e8m0, scale_group_elements=32, scale_operands=1, scale_topology=block_1d, zero_scale_fallback=true> : encoding<schema>
  %decoded = vector.decode %payload using %schema {scale = %scale : vector<1xi32>} : vector<4xi32>, encoding<schema> -> vector<32xbf16>
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert "struct DecodeAuxiliary {\n  UInt32x1 scale;\n};" in result
    assert (
        "BFloat16x32 decoded = loom::vector::decode<BFloat16x32>("
        "payload, schema, DecodeAuxiliary{scale});" in result
    )


def test_projects_register_slices_with_address_domain_offsets() -> None:
    source = """\
kernel.def @slice() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%offset: index) {
  %zero = scalar.constant 0.0 : f32
  %source = vector.splat %zero : vector<16xf32>
  %dynamic = vector.slice %source[%offset] : vector<16xf32> -> vector<4xf32>
  %static = vector.slice %source[4] : vector<16xf32> -> vector<4xf32>
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert (
        "Float32x4 dynamic = loom::vector::slice<Float32x4>(source, loom::type::indices{offset});"
        in result
    )
    assert (
        "Float32x4 static_value = loom::vector::slice<Float32x4>("
        "source, {4});" in result
    )


def test_projects_matrix_fragment_roles_shapes_parameters_and_mma() -> None:
    source = """\
kernel.def @matrix() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%m: index, %n: index, %k: index) {
  %zero = scalar.constant 0.0 : f32
  %lhs_data = vector.splat %zero : vector<4xf32>
  %rhs_data = vector.splat %zero : vector<4xf32>
  %init_data = vector.splat %zero : vector<4xf32>
  %lhs = vector.fragment<lhs> %lhs_data shape [%m, %k] : vector<4xf32>
  %rhs = vector.fragment<rhs> %rhs_data shape [%k, %n] : vector<4xf32>
  %init = vector.fragment<init> %init_data shape [%m, %n] : vector<4xf32>
  %result = vector.mma %lhs, %rhs, %init : vector<4xf32>, vector<4xf32>, vector<4xf32>
  %zero_word = scalar.constant 0 : i32
  %payload = vector.splat %zero_word : vector<8xi32>
  %scale = vector.splat %zero_word : vector<2xi32>
  %schema = encoding.define #encoding.f4e2m1<affine=scale_only, payload_elements=64, payload_packing=target_fragment, payload_registers=8, scale_format=f8e4m3, scale_group_elements=16, scale_operands=1, scale_topology=block_1d, zero_scale_fallback=true> : encoding<schema>
  %encoded_lhs = vector.fragment<lhs> %payload shape [%m, %k] using {scale = %scale : vector<2xi32>, schema = %schema : encoding<schema>} : vector<8xi32>
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert "#include <loomcxx/fragment.h>" in result
    assert "#include <loomcxx/vector.h>" not in result
    assert (
        "struct FragmentParameters {\n"
        "  UInt32x2 scale;\n"
        "  loom::type::encoding<loom::encoding::role::schema> schema;\n"
        "};" in result
    )
    assert (
        "Float32x4 lhs = loom::vector::fragment::attach<"
        "loom::vector::fragment::role::lhs>(lhs_data, "
        "loom::vector::fragment::shape{m, k});" in result
    )
    assert "Float32x4 result = loom::vector::mma(lhs, rhs, init);" in result
    assert (
        "UInt32x8 encoded_lhs = loom::vector::fragment::attach<"
        "loom::vector::fragment::role::lhs>(payload, "
        "loom::vector::fragment::shape{m, k}, "
        "FragmentParameters{scale, schema});" in result
    )


def test_projects_fragment_memory_static_and_dynamic_origins() -> None:
    source = """\
func.def public @fragment_memory(%source: view<16x16xf16>, %output: view<16x16xf16>, %row: index, %column: index, %m: index, %n: index, %scale: vector<2xi32>) -> (vector<16xf16>) {
  %fixed = vector.fragment.load<lhs, type_disjoint> %source[0, 4] shape [%m, %n] : view<16x16xf16> -> vector<16xf16>
  %mixed = vector.fragment.load<rhs> %source[%row, 4] shape [%m, %n] using {scale = %scale : vector<2xi32>} : view<16x16xf16> -> vector<16xf16>
  %runtime = vector.fragment.load<rhs> %source[%row, %column] shape [%m, %n] : view<16x16xf16> -> vector<16xf16>
  vector.fragment.store<result, type_disjoint> %mixed, %output[0, 0] shape [%m, %n] : vector<16xf16>, view<16x16xf16>
  func.return %fixed : vector<16xf16>
}
"""

    result = render_module(load_module(source.encode()))

    assert "#include <loomcxx/fragment.h>" in result
    assert "#include <loomcxx/vector.h>" not in result
    assert (
        "Float16x16 fixed = loom::vector::fragment::load<"
        "loom::vector::fragment::role::lhs, Float16x16>("
        "source, {0, 4}, loom::vector::fragment::shape{m, n});" in result
    )
    assert (
        "Float16x16 mixed = loom::vector::fragment::load<"
        "loom::vector::fragment::role::rhs, Float16x16, "
        "loom::memory_access::may_alias>("
        "source, loom::type::indices{row, loom::type::index{4}}, "
        "loom::vector::fragment::shape{m, n}, FragmentAuxiliary{scale});" in result
    )
    assert (
        "loom::vector::fragment::store<"
        "loom::vector::fragment::role::result>("
        "mixed, output, {0, 0}, loom::vector::fragment::shape{m, n});" in result
    )
    assert (
        "Float16x16 runtime = loom::vector::fragment::load<"
        "loom::vector::fragment::role::rhs, Float16x16, "
        "loom::memory_access::may_alias>("
        "source, loom::type::indices{row, column}, "
        "loom::vector::fragment::shape{m, n});" in result
    )


def test_projects_scoped_buffer_alignment_without_strengthening_the_parameter() -> None:
    source = """\
kernel.def @scoped_alignment() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%active: i1, %input: buffer) {
  scf.if %active {
    %aligned = buffer.assume.alignment %input {minimum_alignment = 16} : buffer
  }
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert "[[loom::assume_aligned" not in result
    assert "if (active) {" in result
    assert "auto aligned = loom::buffer::assume::alignment<16>(input);" in result


def test_slice_alignment_preserves_independent_view_qualifiers() -> None:
    source = """\
kernel.def @test_slice() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%keys: buffer, %flags: buffer) {
  %offset = index.constant 8 : offset
  %slice = buffer.view %keys[%offset] : buffer -> view<4xi32>
  %output = buffer.view %flags[%offset] : buffer -> view<4xi32>
  %aligned, %destination = view.assume.alignment %slice, %output {minimum_alignment = 16} : view<4xi32>, view<4xi32>
  %head = view.subview %aligned[0] : view<4xi32> -> view<1xi32>
  %key = view.load %head[0] : view<1xi32> -> i32
  %zero = scalar.constant 0 : i32
  %present = scalar.cmpi sge, %key, %zero : i32
  %flag = scalar.extui %present : i1 to i32
  view.store %flag, %destination[0] : i32, view<4xi32>
  kernel.return
}
"""
    result = render_module(load_module(source.encode()))
    assert "[[loom::assume_aligned" not in result
    assert "const int* keys, unsigned* flags" in result
    assert "auto aligned = loom::view::assume::alignment<16>(slice);" in result
    assert "auto destination = loom::view::assume::alignment<16>(output);" in result


def test_local_buffer_alignment_stays_in_the_kernel_body() -> None:
    source = """\
kernel.def @local() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  %bytes = index.constant 32 : offset
  %local = buffer.alloca<private> align(32) %bytes : buffer
  %aligned = buffer.assume.alignment %local {minimum_alignment = 16} : buffer
  kernel.return
}
"""
    result = render_module(load_module(source.encode()))
    assert "auto aligned = loom::buffer::assume::alignment<16>(local);" in result


def test_keeps_pipeline_buffer_alignment_in_the_definition_body() -> None:
    source = """\
pipeline.def<kernel> @aligned() run(%input: buffer) {
  %aligned = buffer.assume.alignment %input {minimum_alignment = 64} : buffer
  pipeline.finish
}
"""

    result = render_module(load_module(source.encode()))

    assert (
        "void aligned([[loom::launch]] loom::type::buffer<unsigned char> input)"
        in result
    )
    assert "loom::buffer::assume::alignment<64>(input)" in result


def test_projects_buffer_alias_contracts_at_their_lexical_scope() -> None:
    source = """\
kernel.def @aliases() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%active: i1, %input: buffer, %output: buffer) {
  %input_unique, %output_unique = buffer.assume.noalias %input, %output : buffer, buffer
  %input_constant = buffer.assume.memory_space<constant> %input_unique : buffer
  scf.if %active {
    %scoped_input, %scoped_output = buffer.assume.noalias %input_unique, %output_unique : buffer, buffer
  }
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert "[[loom::noalias]] const unsigned char* input_unique" in result
    assert "[[loom::noalias]] const unsigned char* output_unique" in result
    assert "auto scoped_input = loom::buffer::assume::noalias(input_unique);" in result
    assert (
        "auto scoped_output = loom::buffer::assume::noalias(output_unique);" in result
    )
    assert (
        "auto input_constant = loom::buffer::assume::memory_space<"
        "loom::memory_space::constant>(input_unique);" in result
    )


def test_projects_atomic_memory_operations_and_fences() -> None:
    source = """\
kernel.def @atomics() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%values: buffer) {
  %zero = index.constant 0 : offset
  %values_view = buffer.view %values[%zero] : buffer -> view<2x2xi32>
  %replacement = scalar.constant 1 : i32
  buffer.fence scope(device) ordering(release)
  view.atomic.store %replacement, %values_view[0, 0] {ordering = relaxed, scope = device} : i32, view<2x2xi32>
  %observed = view.atomic.load %values_view[0, 1] {ordering = acquire, scope = device} : view<2x2xi32> -> i32
  %old = view.atomic.rmw<addi> %replacement, %values_view[1, 0] {ordering = acq_rel, scope = device} : i32, view<2x2xi32> -> i32
  view.atomic.reduce<maxui> %old, %values_view[1, 1] {ordering = relaxed, scope = device} : i32, view<2x2xi32>
  %compared = view.atomic.cmpxchg %observed, %old, %values_view[0, 0] {failure_ordering = acquire, scope = device, success_ordering = acq_rel} : i32, view<2x2xi32> -> i32
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert "#include <loomcxx/atomic.h>" in result
    assert (
        "loom::buffer::fence<loom::atomic::ordering::release, "
        "loom::atomic::scope::device>();" in result
    )
    assert (
        "loom::view::atomic::store<loom::atomic::ordering::relaxed, "
        "loom::atomic::scope::device, loom::memory_access::may_alias>("
        "1u, values_view, 0, 0);" in result
    )
    assert (
        "unsigned observed = loom::view::atomic::load<"
        "loom::atomic::ordering::acquire, loom::atomic::scope::device, "
        "loom::memory_access::may_alias>(values_view, 0, 1);" in result
    )
    assert (
        "unsigned old = loom::view::atomic::rmw<loom::atomic::kind::addi, "
        "loom::atomic::ordering::acq_rel, loom::atomic::scope::device, "
        "loom::memory_access::may_alias>(1u, values_view, 1, 0);" in result
    )
    assert (
        "loom::view::atomic::reduce<loom::atomic::kind::maxui, "
        "loom::atomic::ordering::relaxed, loom::atomic::scope::device, "
        "loom::memory_access::may_alias>(old, values_view, 1, 1);" in result
    )
    assert (
        "(void)loom::view::atomic::cmpxchg<"
        "loom::atomic::ordering::acq_rel, loom::atomic::ordering::acquire, "
        "loom::atomic::scope::device, loom::memory_access::may_alias>("
        "observed, old, values_view, 0, 0);" in result
    )


def test_projects_index_arithmetic_without_scalarizing_its_domain() -> None:
    source = SOURCE_MODULE.replace(
        "  %42 = scalar.extui %workitem : i32 to i64\n"
        "  %bounded = scalar.assume %42 [range(%42, 0, 9223372036854775807)] : i64\n"
        "  %43 = index.cast %bounded : i64 to index\n",
        "  %one = index.constant 1 : index\n"
        "  %43 = index.mul %workitem_index, %one : index\n",
    )
    result = render_module(load_module(source.encode()))

    assert (
        "loom::type::index v43 = static_cast<loom::type::index>(workitem_index) * "
        "loom::type::index{1};"
    ) in result
    assert "loom::type::indices{v43}" in result


def test_scalar_assumption_includes_its_predicate_facade() -> None:
    source = """\
func.def public @bounded(%value: i64) -> (%result: i64) {
  %result = scalar.assume %value [range(%value, 0, 9223372036854775807)] : i64
  func.return %result : i64
}
"""

    result = render_module(load_module(source.encode()))

    assert "#include <loomcxx/predicate.h>" in result
    assert (
        "loom::assume(loom::predicate::range(value, 0ull, 9223372036854775807ull));"
        in result
    )


def test_projects_topology_coordinates_without_losing_index_identity() -> None:
    source = """\
kernel.def @topology_identity() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%output: buffer) {
  %zero = index.constant 0 : offset
  %output_view = buffer.view %output[%zero] : buffer -> view<64xi32>
  %coordinate = kernel.workitem.id<x> : index
  %coordinate$1 = index.assume %coordinate [range(%coordinate, 0, 62)] : index
  %one = index.constant 1 : index
  %shifted = index.add %coordinate$1, %one : index
  %lane = index.cast %coordinate$1 : index to i32
  %wide = index.cast %coordinate$1 : index to i64
  view.store %lane, %output_view[%coordinate$1] : i32, view<64xi32>
  view.store %lane, %output_view[%shifted] : i32, view<64xi32>
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert (
        result
        == """\
#include <loomcxx/kernel.h>
#include <loomcxx/predicate.h>

[[loom::kernel, loom::workgroup_count(1, 1, 1), loom::workgroup_size(1, 1, 1)]]
void topology_identity(unsigned* output) {
  auto output_view = loom::buffer::view<64>(output, {});
  auto coordinate = loom::kernel::workitem::id.x;
  loom::assume(loom::predicate::range(coordinate, 0, 62));
  loom::type::index shifted = static_cast<loom::type::index>(coordinate) + loom::type::index{1};
  unsigned lane = static_cast<unsigned>(coordinate);
  unsigned long long wide = loom::index::cast<unsigned long long>(static_cast<loom::type::index>(coordinate));
  loom::view::store<loom::memory_access::may_alias>(lane, output_view, coordinate);
  loom::view::store<loom::memory_access::may_alias>(lane, output_view, shifted);
}
"""
    )


def test_preserves_unsigned_extension_when_folding_address_constants() -> None:
    source = SOURCE_MODULE.replace(
        "  %workitem_index = kernel.workitem.id<x> : index\n"
        "  %workitem = index.cast %workitem_index : index to i32\n"
        "  %42 = scalar.extui %workitem : i32 to i64\n"
        "  %bounded = scalar.assume %42 [range(%42, 0, 9223372036854775807)] : i64\n"
        "  %43 = index.cast %bounded : i64 to index\n",
        "  %negative = scalar.constant -1 : i32\n"
        "  %wide = scalar.extui %negative : i32 to i64\n"
        "  %43 = index.cast %wide : i64 to index\n",
    )

    result = render_module(load_module(source.encode()))

    assert "loom::type::index{4294967295}" in result
    assert "loom::type::index{-1}" not in result


@pytest.mark.parametrize("width", [8, 16])
@pytest.mark.parametrize("signed", [False, True])
def test_narrow_scalar_literals_retain_their_cpp_type(width: int, signed: bool) -> None:
    extension = "extsi" if signed else "extui"
    source = f"""func.def public @literal() -> (i32) {{
  %value = scalar.constant 7 : i{width}
  %extended = scalar.{extension} %value : i{width} to i32
  func.return %extended : i32
}}
"""
    result = render_module(load_module(source.encode()))
    element = (
        {8: "signed char", 16: "short"}[width]
        if signed
        else {8: "unsigned char", 16: "unsigned short"}[width]
    )
    assert f"static_cast<{element}>(7)" in result


def test_preserves_unsigned_extension_of_a_signed_runtime_value() -> None:
    source = SOURCE_MODULE.replace(
        "} launch(%input: buffer, %output: buffer) {",
        "} launch(%signed_input: i32, %input: buffer, %output: buffer) {",
    ).replace(
        "  %workitem_index = kernel.workitem.id<x> : index\n"
        "  %workitem = index.cast %workitem_index : index to i32\n"
        "  %42 = scalar.extui %workitem : i32 to i64\n"
        "  %bounded = scalar.assume %42 [range(%42, 0, 9223372036854775807)] : i64\n"
        "  %43 = index.cast %bounded : i64 to index\n",
        "  %signed_wide = scalar.extsi %signed_input : i32 to i64\n"
        "  %unsigned_wide = scalar.extui %signed_input : i32 to i64\n"
        "  %43 = index.cast %unsigned_wide : i64 to index\n",
    )

    result = render_module(load_module(source.encode()))

    assert "int signed_input" in result
    assert (
        "loom::convert<unsigned long long>(loom::convert<unsigned>(signed_input))"
        in result
    )


def test_projects_address_operation_forms() -> None:
    source = """\
kernel.def @address_math() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%lhs: index, %rhs: index, %amount: index, %stride: offset, %physical: offset) {
  %sum = index.add %lhs, %rhs : index
  %difference = index.sub %lhs, %rhs : index
  %product = index.mul %lhs, %rhs : index
  %quotient = index.div %lhs, %rhs : index
  %remainder = index.rem %lhs, %rhs : index
  %bit_and = index.andi %lhs, %rhs : index
  %bit_or = index.ori %lhs, %rhs : index
  %bit_xor = index.xori %lhs, %rhs : index
  %shift_left = index.shli %lhs, %amount : index
  %shift_right = index.shrsi %lhs, %amount : index
  %unsigned_shift = index.shrui %lhs, %amount : index
  %minimum = index.min %lhs, %rhs : index
  %maximum = index.max %lhs, %rhs : index
  %multiply_add = index.madd %lhs, %rhs, %amount : index
  %rotate_left = index.rotli %lhs, %amount : index
  %rotate_right = index.rotri %lhs, %amount : index
  %leading_zeros = index.ctlzi %lhs : index
  %trailing_zeros = index.cttzi %lhs : index
  %population = index.ctpopi %lhs : index
  %combined_quotient, %combined_remainder = index.divrem %lhs, %rhs : index
  %bytes = index.scale %lhs, %stride : index, offset -> offset
  %offset_sum = index.add %physical, %bytes : offset
  %offset_difference = index.sub %physical, %bytes : offset
  %logical = index.cast %physical : offset to index
  %physical_again = index.cast %lhs : index to offset
  %logical_fixed = index.cast %lhs : index to i32
  %physical_fixed = index.cast %physical : offset to i64
  %required_lhs = index.constexpr %lhs : index
  %required_physical = index.constexpr %physical : offset
  %signed_less = index.cmp slt, %lhs, %rhs : index
  %unsigned_less = index.cmp ult, %lhs, %rhs : index
  %offset_less = index.cmp ult, %physical, %bytes : offset
  %offset_signed_less = index.cmp slt, %physical, %bytes : offset
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert (
        result
        == """\
#include <loomcxx/kernel.h>

[[loom::kernel, loom::workgroup_count(1, 1, 1), loom::workgroup_size(1, 1, 1)]]
void address_math(loom::type::index lhs, loom::type::index rhs, loom::type::index amount, loom::type::offset stride, loom::type::offset physical) {
  loom::type::index sum = lhs + rhs;
  loom::type::index difference = lhs - rhs;
  loom::type::index product = lhs * rhs;
  loom::type::index quotient = lhs / rhs;
  loom::type::index remainder = lhs % rhs;
  loom::type::index bit_and = lhs & rhs;
  loom::type::index bit_or = lhs | rhs;
  loom::type::index bit_xor = lhs ^ rhs;
  loom::type::index shift_left = lhs << amount;
  loom::type::index shift_right = lhs >> amount;
  loom::type::index unsigned_shift = loom::index::shrui(lhs, amount);
  loom::type::index minimum = loom::index::min(lhs, rhs);
  loom::type::index maximum = loom::index::max(lhs, rhs);
  loom::type::index multiply_add = loom::index::madd(lhs, rhs, amount);
  loom::type::index rotate_left = loom::index::rotli(lhs, amount);
  loom::type::index rotate_right = loom::index::rotri(lhs, amount);
  loom::type::index leading_zeros = loom::index::ctlzi(lhs);
  loom::type::index trailing_zeros = loom::index::cttzi(lhs);
  loom::type::index population = loom::index::ctpopi(lhs);
  auto quotient_remainder = loom::index::divrem(lhs, rhs);
  loom::type::offset bytes = loom::index::scale(lhs, stride);
  loom::type::offset offset_sum = physical + bytes;
  loom::type::offset offset_difference = physical - bytes;
  loom::type::index logical = loom::index::cast(physical);
  loom::type::offset physical_again = loom::offset::cast(lhs);
  unsigned logical_fixed = loom::index::cast<unsigned>(lhs);
  unsigned long long physical_fixed = loom::offset::cast<unsigned long long>(physical);
  [[loom::constexpr]] const loom::type::index required_lhs = lhs;
  [[loom::constexpr]] const loom::type::offset required_physical = physical;
  bool signed_less = lhs < rhs;
  bool unsigned_less = loom::index::ult(lhs, rhs);
  bool offset_less = physical < bytes;
  bool offset_signed_less = loom::offset::slt(physical, bytes);
}
"""
    )


def test_projects_byte_and_logical_scratch_extents() -> None:
    source = """\
kernel.def @scratch() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  %bytes = index.constant 128 : offset
  %raw = buffer.alloca<workgroup> align(16) %bytes : buffer
  %count = index.constant 32 : index
  %stride = index.constant 1 : offset
  %scaled = index.scale %count, %stride : index, offset -> offset
  %logical = buffer.alloca<private> align(4) %scaled : buffer
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert (
        "auto* raw = loom::buffer::alloca<loom::memory_space::workgroup, "
        "16>(loom::type::offset{128});"
    ) in result
    assert (
        "auto* logical = loom::buffer::alloca<unsigned char, "
        "loom::memory_space::private_, 4>(loom::type::index{32});"
    ) in result


@pytest.mark.parametrize(
    ("payload", "literal"),
    [
        ('bytes("")', '""'),
        ('utf8("")', 'u8""'),
        ('bytes("00313233ff4142")', '"\\000123\\377AB"'),
        ('utf8("café 🧵\\u0000")', 'u8"café 🧵\\000"'),
        ('bytes("225c0a0d09")', '"\\"\\\\\\n\\r\\t"'),
    ],
)
def test_preserves_exact_inline_payload_spelling(payload: str, literal: str) -> None:
    source = f"""\
kernel.def @literal() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch() {{
  %payload = buffer.constant align(16) {payload} : buffer
  kernel.return
}}
"""
    assert (
        render_module(load_module(source.encode()))
        == f"""\
#include <loomcxx/kernel.h>

[[loom::kernel, loom::workgroup_count(1, 1, 1), loom::workgroup_size(1, 1, 1)]]
void literal() {{
  auto* payload = loom::buffer::constant<16>({literal});
}}
"""
    )


def test_rejects_writing_immutable_inline_storage() -> None:
    source = """\
kernel.def @readonly() {
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
} launch() {
  %payload = buffer.constant bytes("00") : buffer
  %zero = index.constant 0 : offset
  %view = buffer.view %payload[%zero] : buffer -> view<1xi8>
  %value = scalar.constant 1 : i8
  view.store %value, %view[0] : i8, view<1xi8>
  kernel.return
}
"""
    with pytest.raises(CxxRenderError, match="immutable buffer storage is written"):
        render_module(load_module(source.encode()))


@pytest.mark.parametrize(
    ("domain", "predicate", "expression"),
    [
        ("index", "eq", "lhs == rhs"),
        ("index", "ne", "lhs != rhs"),
        ("index", "slt", "lhs < rhs"),
        ("index", "sle", "lhs <= rhs"),
        ("index", "sgt", "lhs > rhs"),
        ("index", "sge", "lhs >= rhs"),
        ("index", "ult", "loom::index::ult(lhs, rhs)"),
        ("index", "ule", "loom::index::ule(lhs, rhs)"),
        ("index", "ugt", "loom::index::ugt(lhs, rhs)"),
        ("index", "uge", "loom::index::uge(lhs, rhs)"),
        ("offset", "eq", "lhs == rhs"),
        ("offset", "ne", "lhs != rhs"),
        ("offset", "ult", "lhs < rhs"),
        ("offset", "ule", "lhs <= rhs"),
        ("offset", "ugt", "lhs > rhs"),
        ("offset", "uge", "lhs >= rhs"),
        ("offset", "slt", "loom::offset::slt(lhs, rhs)"),
        ("offset", "sle", "loom::offset::sle(lhs, rhs)"),
        ("offset", "sgt", "loom::offset::sgt(lhs, rhs)"),
        ("offset", "sge", "loom::offset::sge(lhs, rhs)"),
    ],
)
def test_projects_every_address_comparison(
    domain: str, predicate: str, expression: str
) -> None:
    source = f"""\
kernel.def @compare() {{
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
}} launch(%lhs: {domain}, %rhs: {domain}) {{
  %comparison = index.cmp {predicate}, %lhs, %rhs : {domain}
  kernel.return
}}
"""

    result = render_module(load_module(source.encode()))

    assert f"bool comparison = {expression};" in result


def test_projects_address_assumptions_with_plain_constant_bounds() -> None:
    source = """\
kernel.def @bounded() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%value: index, %bytes: offset) {
  %bounded_value = index.assume %value [range(%value, 0, 15)] : index
  %bounded_bytes = index.assume %bytes [range(%bytes, 0, 255)] : offset
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert "#include <loomcxx/predicate.h>" in result
    assert "loom::assume(loom::predicate::range(value, 0, 15));" in result
    assert "loom::assume(loom::predicate::range(bytes, 0, 255));" in result


def test_preserves_signed_fixed_integer_interpretation_at_index_casts() -> None:
    source = """\
kernel.def @mixed_integer_address_uses() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%input: buffer) {
  %zero = index.constant 0 : offset
  %input_view = buffer.view %input[%zero] : buffer -> view<1xi32>
  %loaded = view.load %input_view[0] : view<1xi32> -> i32
  %limit = scalar.constant 16 : i32
  %below = scalar.cmpi ult, %loaded, %limit : i32
  %logical = index.cast %loaded : i32 to index
  %physical = index.cast %loaded : i32 to offset
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assert (
        "unsigned loaded = loom::view::load<loom::memory_access::may_alias>("
        "input_view, 0);" in result
    )
    assert "bool below = loaded < 16u;" in result
    assert (
        "loom::type::index logical = "
        "loom::index::cast(static_cast<int>(loaded));" in result
    )
    assert "loom::type::offset physical = loom::offset::cast(loaded);" in result


def test_projects_repeated_assumptions_in_each_lexical_scope() -> None:
    source = """\
kernel.def @scoped_bounds() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%first: i1, %second: i1, %coordinate: index) {
  scf.if %first {
    %bounded = index.assume %coordinate [range(%coordinate, 0, 15)] : index
    %redundant = index.assume %bounded [range(%bounded, 0, 15)] : index
  }
  scf.if %second {
    %bounded = index.assume %coordinate [range(%coordinate, 0, 15)] : index
  }
  kernel.return
}
"""

    result = render_module(load_module(source.encode()))

    assumption = "loom::assume(loom::predicate::range(coordinate, 0, 15));"
    assert result.count(assumption) == 2


def test_projects_floating_point_permissions_on_the_exact_expression() -> None:
    source = SOURCE_MODULE.replace(
        "  %value = view.load %slice[0] : view<1xf32> -> f32\n",
        "  %loaded = view.load %slice[0] : view<1xf32> -> f32\n"
        "  %value = scalar.addf<fast> %loaded, %loaded : f32\n",
    )
    result = render_module(load_module(source.encode()))

    assert "[[loom::fastmath]] float value = loaded + loaded;" in result


def test_rejects_memory_policy_instead_of_dropping_it() -> None:
    source = SOURCE_MODULE.replace(
        "%value = view.load %slice[0] : view<1xf32> -> f32",
        "%value = view.load %slice[0] {cache_scope = device, "
        "cache_temporal = non_temporal} : view<1xf32> -> f32",
    )
    module = load_module(source.encode())

    with pytest.raises(
        CxxRenderError,
        match=(
            r"cannot project view.load: attributes have no exact C\+\+ projection: "
            "cache_scope, cache_temporal"
        ),
    ):
        render_module(module)


def test_projects_clustered_subgroup_reduction_contract() -> None:
    source = SOURCE_MODULE.replace(
        "%value = view.load %slice[0] : view<1xf32> -> f32",
        "%loaded = view.load %slice[0] : view<1xf32> -> f32\n"
        "  %value = kernel.subgroup.reduce<addf> %loaded "
        "{cluster_size = 4, cluster_stride = 2} : f32",
    )

    result = render_module(load_module(source.encode()))

    assert "loom::kernel::subgroup::reduce::addf<4, 2>(loaded)" in result


def test_projects_linkable_function_libraries_without_kernel_wrappers() -> None:
    source = """\
func.def public inline @math.copy_double(%source: view<4xf32>, %destination: view<4xf32>) {
  %input = vector.load %source[0] : view<4xf32> -> vector<4xf32>
  %result = func.call pure @math.double(%input) : (vector<4xf32>) -> (vector<4xf32>)
  vector.store %result, %destination[0] : vector<4xf32>, view<4xf32>
  func.return
}

func.def inline @math.double(%input: vector<4xf32>) -> (vector<4xf32>) {
  %result = vector.addf %input, %input : vector<4xf32>
  func.return %result : vector<4xf32>
}
"""

    module = load_module(source.encode())
    result = render_module(module, roots=("math.copy_double",))

    assert '[[loom::symbol("math.double"), loom::inline]]' in result
    assert "static Float32x4 math_double(Float32x4 input)" in result
    assert '[[loom::symbol("math.copy_double"), loom::inline]]' in result
    assert (
        "void math_copy_double("
        "loom::type::view<loom::type::shape<4>, const float> source, "
        "loom::type::view<loom::type::shape<4>, float> destination)" in result
    )
    assert "Float32x4 result = math_double(input);" in result
    assert result.index("math_double(Float32x4 input);") < result.rindex(
        "math_copy_double("
    )


def test_projects_noinline_function_policy() -> None:
    source = """\
func.def public noinline @math.identity(%input: i32) -> (i32) {
  func.return %input : i32
}
"""

    result = render_module(load_module(source.encode()))

    assert '[[loom::symbol("math.identity"), loom::noinline]]' in result


def test_projects_function_temperature_hints() -> None:
    source = """\
func.def public hot inline @math.hot_identity(%input: i32) -> (i32) {
  func.return %input : i32
}

func.def public cold noinline @math.cold_identity(%input: i32) -> (i32) {
  func.return %input : i32
}
"""

    result = render_module(load_module(source.encode()))

    assert '[[loom::symbol("math.hot_identity"), loom::hot, loom::inline]]' in result
    assert (
        '[[loom::symbol("math.cold_identity"), loom::cold, loom::noinline]]' in result
    )


def test_preserves_external_import_names() -> None:
    source = r"""func.decl import("host") @host.sample(%value: i32) -> (i32)
func.decl import("host\"quoted", "lookup\\entry") @lookup(%value: i32) -> (i32)
"""

    result = render_module(load_module(source.encode()))

    assert (
        result
        == r"""
[[loom::symbol("host.sample"), loom::import("host")]]
unsigned host_sample(unsigned value);

[[loom::symbol("lookup"), loom::import("host\"quoted", "lookup\\entry")]]
unsigned lookup(unsigned value);

"""
    )


def test_projects_external_object_identity_and_borrowed_import() -> None:
    source = """\
type.decl import("hal", "buffer") @Buffer
type.decl import("hal", "buffer") @BufferAlias
type.decl import("unused", "object") @Unused

func.def public @read(%buffer: ptr<@BufferAlias>, %bias: i32) -> (i32) {
  %value = func.call @hal.buffer.length(%buffer, %bias) : (ptr<@BufferAlias>, i32) -> (i32)
  func.return %value : i32
}

func.decl import("hal", "buffer.length.v1") @hal.buffer.length(%buffer: ptr<@Buffer>, %bias: i32) -> (i32)
"""

    result = render_module(load_module(source.encode()), roots=("read",))

    assert (
        result
        == """\
#include <loomcxx/object.h>

struct [[loom::import("hal", "buffer")]] BufferAlias;

[[loom::symbol("read")]]
unsigned read(loom::ptr<BufferAlias> buffer, unsigned bias);

[[loom::symbol("hal.buffer.length"), loom::import("hal", "buffer.length.v1")]]
unsigned hal_buffer_length(loom::ptr<BufferAlias> buffer, unsigned bias);

[[loom::symbol("read")]]
unsigned read(loom::ptr<BufferAlias> buffer, unsigned bias) {
  unsigned value = hal_buffer_length(buffer, bias);
  return value;
}
"""
    )


def test_projects_external_object_aliases_as_one_cpp_payload_type() -> None:
    source = """\
type.decl import("hal", "buffer") @Buffer
type.decl import("hal", "buffer") @BufferAlias

func.decl import("hal", "consume") @consume(%buffer: ptr<@BufferAlias>)
"""

    result = render_module(load_module(source.encode()))

    assert 'struct [[loom::import("hal", "buffer")]] Buffer;' in result
    assert "using BufferAlias = Buffer;" in result
    assert "void consume(loom::ptr<BufferAlias> buffer);" in result


@pytest.mark.parametrize(
    ("access", "qualification"),
    [
        ("read", "const "),
        ("write", ""),
        ("read_write", ""),
        ("none", "const "),
    ],
)
def test_projects_reference_span_access_contracts(
    access: str, qualification: str
) -> None:
    source = f"""\
type.decl import("hal", "buffer") @Buffer
func.decl import("hal", "consume") @consume(
    %count: index,
    %values: view<[%count]xptr<@Buffer>> {{access = {access}}},
    %storage: buffer {{access = {access}}})
"""

    result = render_module(load_module(source.encode()))

    assert (
        f'[[loom::access("{access}")]] '
        "loom::type::view<loom::type::shape<loom::type::dynamic>, "
        f"{qualification}loom::ptr<Buffer>> values" in result
    )
    assert (
        f'[[loom::access("{access}")]] '
        f"loom::type::buffer<{qualification}unsigned char> storage" in result
    )


def test_read_only_import_does_not_freeze_mutable_caller_view() -> None:
    source = """\
func.def public @mutate_then_read(%values: view<4xi32> {access = read_write}) {
  %value = scalar.constant 1 : i32
  view.store %value, %values[0] : i32, view<4xi32>
  func.call @observe(%values) : (view<4xi32>)
  func.return
}

func.decl import("native", "observe") @observe(%values: view<4xi32> {access = read})
"""

    result = render_module(load_module(source.encode()))

    assert (
        'void mutate_then_read([[loom::access("read_write")]] '
        "loom::type::view<loom::type::shape<4>, unsigned> values)" in result
    )
    assert (
        'void observe([[loom::access("read")]] '
        "loom::type::view<loom::type::shape<4>, const unsigned> values);" in result
    )
    assert "observe(loom::view::as_const(values));" in result


def test_mutable_import_rejects_immutable_caller_view() -> None:
    source = """\
func.def public @invalid(%values: view<4xi32> {access = read}) {
  func.call @overwrite(%values) : (view<4xi32>)
  func.return
}

func.decl import("native", "overwrite") @overwrite(%values: view<4xi32> {access = write})
"""

    with pytest.raises(CxxRenderError) as error:
        render_module(load_module(source.encode()))

    assert "mutable access" in str(error.value)
    assert "aliases immutable" in str(error.value)


def test_projects_complete_reference_operation_family() -> None:
    source = """\
type.decl import("hal", "buffer") @Buffer
func.def public @inspect(%owner: ref<@Buffer>, %pointer: ptr<@Buffer>) -> (i1) {
  %copy = ref.duplicate %owner : ref<@Buffer>
  %saved = ref.duplicate %pointer : ptr<@Buffer>
  %borrow = ref.borrow %copy : ref<@Buffer> -> ptr<@Buffer>
  %empty_owner = ref.null : ref<@Buffer>
  %empty_pointer = ref.null : ptr<@Buffer>
  %missing = ref.compare.null %empty_owner : ref<@Buffer>
  %same = ref.compare.eq %copy, %saved : ref<@Buffer>, ptr<@Buffer>
  ref.release %borrow : ptr<@Buffer>
  ref.release %empty_owner : ref<@Buffer>
  ref.release %empty_pointer : ptr<@Buffer>
  ref.release %copy : ref<@Buffer>
  ref.release %saved : ptr<@Buffer>
  ref.release %owner : ref<@Buffer>
  ref.release %pointer : ptr<@Buffer>
  func.return %same : i1
}
"""

    result = render_module(load_module(source.encode()))

    assert (
        "loom::type::ref<Buffer> copy = "
        "loom::detail::object_duplicate(owner);" in result
    )
    assert (
        "loom::ptr<Buffer> saved = loom::detail::object_duplicate(pointer);" in result
    )
    assert "loom::ptr<Buffer> borrow = loom::detail::object_borrow(copy);" in result
    assert (
        "loom::type::ref<Buffer> empty_owner = "
        "loom::detail::object_null<Buffer>();" in result
    )
    assert "loom::ptr<Buffer> empty_pointer = loom::ptr<Buffer>{};" in result
    assert "bool missing = loom::detail::object_is_null(empty_owner);" in result
    assert "bool same = loom::detail::object_equal(copy, saved);" in result
    assert "loom::detail::object_release(borrow);" in result
    assert "loom::detail::object_release(empty_owner);" in result
    assert "loom::detail::object_release(empty_pointer);" in result
    assert "loom::detail::object_release(copy);" in result
    assert "loom::detail::object_release(saved);" in result
    assert "loom::detail::object_release(owner);" in result
    assert "loom::detail::object_release(pointer);" in result


@pytest.mark.parametrize(
    "type_name", ["hal.buffer", "hal.buffer_view", "hal.fence", "hal.file"]
)
@pytest.mark.parametrize(
    "declaration",
    [
        "func.decl @consume(%value: {type_name})",
        "func.decl @create() -> ({type_name})",
        "func.def public @identity(%value: {type_name}) -> ({type_name}) {{\n"
        "  func.return %value : {type_name}\n}}",
    ],
)
def test_rejects_opaque_types_without_a_cpp_carrier(
    type_name: str, declaration: str
) -> None:
    module = load_module(declaration.format(type_name=type_name).encode())

    with pytest.raises(CxxRenderError) as error:
        render_module(module)

    assert str(error.value) == (
        f"cannot project module: value type {type_name} has no C++ value spelling"
    )


def test_projects_multiple_function_results_through_a_record() -> None:
    source = """\
func.def public inline @math.sum_pair(%input: i32) -> (i32) {
  %left, %right = func.call pure @math.pair(%input) : (i32) -> (i32, i32)
  %sum = scalar.addi %left, %right : i32
  func.return %sum : i32
}

func.def inline @math.pair(%input: i32) -> (i32, i32) {
  %one = scalar.constant 1 : i32
  %next = scalar.addi %input, %one : i32
  func.return %input, %next : i32, i32
}
"""

    result = render_module(load_module(source.encode()))

    assert "struct math_pair_result {" in result
    assert "static math_pair_result math_pair(unsigned input);" in result
    assert "math_pair_result call_result = math_pair(input);" in result
    assert "return {input, next};" in result


@pytest.mark.parametrize(
    "source",
    [
        "func.decl @external(%value: i32) -> (%value as i32)",
        """\
func.def @update(%value: i32) -> (%value as i32) {
  %one = scalar.constant 1 : i32
  %next = scalar.addi %value, %one : i32
  func.return %next : i32
}
""",
        """\
func.def public @identity(%value: vector<4xi32>) -> (%value as vector<4xi32>) {
  func.return %value : vector<4xi32>
}
""",
    ],
)
def test_rejects_destructive_function_ties_without_source_equivalent(
    source: str,
) -> None:
    with pytest.raises(CxxRenderError) as error:
        render_module(load_module(source.encode()))
    assert "destructive function ties have no exact C++ projection" in str(error.value)


def test_projects_nonfinite_float_constants_as_exact_bit_patterns() -> None:
    source = """\
func.def public @math.nonfinite() -> (f32, f64, vector<2x2xf32>) {
  %positive_infinity = scalar.constant inf : f32
  %not_a_number = scalar.constant nan : f64
  %negative_infinity = vector.splatf -inf : vector<2x2xf32>
  func.return %positive_infinity, %not_a_number, %negative_infinity : f32, f64, vector<2x2xf32>
}
"""

    result = render_module(load_module(source.encode()))

    assert "__builtin_bit_cast(float, 0x7f800000u)" in result
    assert "__builtin_bit_cast(double, 0x7ff8000000000000ull)" in result
    assert "__builtin_bit_cast(float, 0xff800000u)" in result


def test_projects_compact_native_vector_literals() -> None:
    source = """\
func.def public @math.constants() -> (vector<2xi16>, vector<2xf16>, vector<2xf64>) {
  %integers = vector.constanti [-3, 4] : vector<2xi16>
  %halves = vector.constantf [1.5, -0.0] : vector<2xf16>
  %doubles = vector.constantf [2.25, -4.5] : vector<2xf64>
  func.return %integers, %halves, %doubles : vector<2xi16>, vector<2xf16>, vector<2xf64>
}
"""

    result = render_module(load_module(source.encode()))

    assert "using Int16x2 = short __attribute__((ext_vector_type(2)));" in result
    assert "Int16x2 integers = Int16x2{-3, 4};" in result
    assert (
        "Float16x2 halves = Float16x2{"
        "static_cast<std::float16_t>(1.5f), "
        "static_cast<std::float16_t>(-0.0f)};" in result
    )
    assert "Float64x2 doubles = Float64x2{2.25, -4.5};" in result


@pytest.mark.parametrize(
    "literal",
    [
        "vector.constanti [0, 1] : vector<2xi1>",
        "vector.constantf [1.0, 2.0, 3.0, 4.0] : vector<2x2xf32>",
    ],
)
def test_rejects_compact_literals_without_native_cxx_carriers(
    literal: str,
) -> None:
    source = f"""\
func.def public @math.constant() {{
  %value = {literal}
  func.return
}}
"""

    with pytest.raises(
        CxxRenderError,
        match=(
            "nonuniform structured or predicate vector literals have no "
            "native C\\+\\+ carrier"
        ),
    ):
        render_module(load_module(source.encode()))


@pytest.mark.parametrize(
    ("predicate", "operator"),
    [
        ("oeq", "=="),
        ("ogt", ">"),
        ("oge", ">="),
        ("olt", "<"),
        ("ole", "<="),
        ("une", "!="),
    ],
)
def test_projects_exact_native_float_comparison_semantics(
    predicate: str, operator: str
) -> None:
    result = render_module(_module_with_float_comparison(predicate))

    assert f"bool comparison = value {operator} 0.0f;" in result


@pytest.mark.parametrize(
    "predicate",
    ["one", "ord", "ueq", "ugt", "uge", "ult", "ule", "uno"],
)
def test_rejects_float_comparisons_without_native_binary_operators(
    predicate: str,
) -> None:
    with pytest.raises(
        CxxRenderError,
        match=(
            rf"cannot project scalar.cmpf: floating comparison predicate "
            rf"'{predicate}' has no native C\+\+ binary operator"
        ),
    ):
        render_module(_module_with_float_comparison(predicate))


@pytest.mark.parametrize(
    ("definition", "operation"),
    [
        ('global.rodata.def @payload = bytes("4c6f6f6d")', "global.rodata.def"),
        ('global.rodata.def @payload = utf8("Loom")', "global.rodata.def"),
    ],
)
def test_rejects_top_level_definitions_that_would_be_omitted(
    definition: str, operation: str
) -> None:
    module = load_module((definition + "\n\n" + SOURCE_MODULE).encode())

    with pytest.raises(
        CxxRenderError,
        match=(
            f"cannot project {operation}: a top-level definition would be omitted "
            r"from the C\+\+ projection"
        ),
    ):
        render_module(module)
