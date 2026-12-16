# Shared AMDGPU Build Tools

This package supplies AMDGPU build selectors and code-object compatibility
to the runtime, libhrx, and Loom.

- `target_map_data.py` is the source of truth for exact GPU architectures,
  code-object targets, target-ID feature support, and qualified device-binary
  artifacts. `target_map.py` owns family selectors and generates the consumer
  projections.
- `selectors.bzl` and `selectors.cmake` validate selectors and expand them to
  exact HSA ISA targets, compatible code-object targets, or the complete
  device-binary artifact set.
- `binary.bzl` and `binary.cmake` build C sources into AMDGPU ELF shared
  objects with clang, `llvm-link`, `lld`, and optionally `llvm-objcopy`.

## Target Vocabulary

Selectors accepted by the shared helpers fall into three groups:

| Selector kind | Example | Meaning |
| --- | --- | --- |
| Exact target | `gfx942` | HSA ISA architecture suffix reported by the runtime device. |
| Code-object target | `gfx9-4-generic` | LLVM `-march` value used to build one compatible code object. |
| Family selector | `gfx94X-all`, `dgpu-all`, `igpu-all` | TheRock-style selector that expands through exact targets. |

There are three expansion modes:

- `code-object` expands any selector to the smallest known compatible set of
  code-object targets. Runtime builtin blobs and libhrx CTS HSACOs use this
  mode so `gfx942` and `gfx94X-all` both select `gfx9-4-generic`.
- `device-binary` preserves the code-object fallback set and prepends any
  exact-target artifacts required for safe runtime selection. This is the mode
  for embedded support libraries whose codegen requirements can vary within a
  code-object family.
- `exact` expands selectors to exact HSA ISA targets. This mode is for tools or
  tests that must name precise device architectures.

Compatibility profiles assign these code objects to the registered processors.

| Processor group | Preferred code object |
| --- | --- |
| GFX9 GCN | `gfx9-generic` |
| `gfx908` and `gfx90a` | Exact target only |
| GFX9.4 and `gfx950` CDNA | `gfx9-4-generic` |
| GFX10.1 RDNA | `gfx10-1-generic` |
| GFX10.3 RDNA | `gfx10-3-generic` |
| GFX11.0 and GFX11.5 RDNA | `gfx11-generic` |
| GFX11.7 RDNA | Exact target only |
| GFX12.0 RDNA | `gfx12-generic` |
| `gfx1250` B0 and `gfx1251` wave32 CDNA | `gfx12-5-generic` |
| `gfx1250` A0 wave32 CDNA | `gfx1250-strict` only |

The [processor catalog](target_map_data.py) lists each exact key and the
minimum version of its generic code object. For physical `gfx1250`,
ASIC revision 0 selects `gfx1250-strict` and revision 1 selects `gfx1250`.
Other revisions have no established contract. A `device-binary` expansion
of `gfx1250` includes the strict image alongside the generic B0 image.

## Adding a processor

1. Assign the ELF machine number and a compatibility profile in
   [`EXACT_PROCESSORS`](target_map_data.py). The profile names the generic
   code object and version floor, ISA, selector groups, and target-ID features.
   TheRock's `cmake/therock_amdgpu_targets.cmake` describes product groups.
   LLVM's AMDGPU ELF definitions and processor tables describe machine
   numbers and binary compatibility.
2. Register compiler support in
   [Loom target info](../../loom/py/loom/target/arch/amdgpu/target_info.py)
   with the next unused target ID and a processor profile. Existing bytecode
   IDs stay fixed even if rows move. A processor can also be recognized
   without an emitting target. Instruction descriptors, wave sizes, and
   resource limits belong to the compiler profile.
3. Pin the serialized values in
   [`PreservesElfFlagsAndBytecodeTargetKinds`](../../loom/src/loom/target/arch/amdgpu/target_info_test.cc).
   The ELF `e_flags` word includes the machine, feature states, and generic
   version. The bytecode kind is the assigned target ID, or zero for a
   processor Loom only recognizes. This expectation is independent of both
   generators so a profile edit cannot silently renumber an existing target.
4. Regenerate the three checked-in inputs in order.

```bash
python3 build_tools/amdgpu/target_map.py
python3 loom/build_tools/amdgpu/target_config.py --in-place
```

The first command exports ABI facts to Loom's `processor_data.py` before
reading compiler wave sizes to write the shared `target_data.bzl`. The
second writes Loom's instruction, kernel descriptor, and matrix profiles to
its local [`target_data.bzl`](../../loom/build_tools/amdgpu/target_data.bzl).
Both commands accept `--check`.

Bazel evaluates the selectors at package load and CMake evaluates the same
declarations during configuration. Both write the native identity and ELF
machine tables into the build tree. Legacy ELF machines can be decoded
without becoming build selectors. Native table generation needs no compiler
imports, and Loom can generate its dialect and instruction tables from the
inputs in its own package.

### What a sibling inherits

For example, `gfx1152` has the catalog row `("gfx1152", 0x055, GFX115X)`
and compiler row `_target(16, gfx115x_processor_info("gfx1152"))`. Its ABI
test row is `{IREE_SV("gfx1152"), 0x055u, 16}`. The build derives these
products and test cases from the two catalogs.

| Catalog fact | Build or test consumer |
| --- | --- |
| Instruction set | Loom descriptor and encoding libraries, ISA XML inputs, and native implementations of libamdf test kernels |
| Kernel descriptor | PM4 test eligibility and an additional wave64 fixture on dual-width targets |
| Matrix operations and packed BF16 support | Applicable Loom lowering tests |
| Base processor IP | Native queue, packet, and dispatch tests |

The [libamdf conformance tests](../../libamdf/cts/gpu/kernels/BUILD.bazel)
generate a target definition for each requested wave mode. The `shader_event`
and `execution_resources` kernels also link handwritten Low code. Each
directory has one `<generator_target>.loom` file per exact instruction
representation. A sibling reuses those files. A new representation needs an
implementation in each directory.

Compiler IP and physical GC revision can differ. Check the
[hardware mappings](../../docs/reference/amd/gpu/architectures.md) for queue
and packet differences. Physical aliases, expected register values, and
revision-specific instructions still need independent evidence.

### Checking the registration

A restricted compiler build exercises selection and linking with only the
required descriptor sets available. These host tests check the serialized
ABI, kernel descriptors, embedded conformance images, and which exact and
generic code objects the HAL accepts.

```bash
python3 dev.py bazel test --//loom/config/arch/amdgpu:targets=gfx1152 \
  //loom/src/loom/target/arch/amdgpu:target_info_test \
  //loom/src/loom/target/emit/native/amdgpu:descriptor_test \
  //libamdf/cts/gpu/kernels:kernel_test \
  //runtime/src/iree/hal/driver/amd/gpu/queue/builtin:builtin_test \
  //runtime/src/iree/hal/driver/amd/gpu/target:code_object_test
```

Repeat with `loom_defaults` to exercise the full build. Live device tests
qualify discovery, queues, and execution on the physical processor.

### HAL queue programs

The HAL places small native kernels for copies, fixups, memory controls,
and indirect dispatch when it creates a queue program pool.
The [queue ISA](../../runtime/src/iree/hal/driver/amd/gpu/queue/isa.h)
selects the set by GFX IP. A new stepping in a supported family inherits
that selection. Its compiler profile automatically adds it to the
[source comparison](../../runtime/src/iree/hal/driver/amd/gpu/queue/builtin/BUILD.bazel).

Bazel and CMake generate the table as part of the GPU HAL build. Each
generic Loom processor and `gfx90a` supplies one AQL image. Each PM4 family
adds one image for its grid writer. The embedder reads the kernel symbols
and launch descriptors with the HAL image reader and stores identical
instructions once. The runtime contains only the resulting instructions
and placement data.

The build-host `loom-link` and `loom-compile` need all representative
profiles even when the product compiler has a narrower selection or
`LOOM_BUILD=OFF`. Native builds arrange these tools automatically.
CMake cross builds need both tools and `iree-amd-gpu-queue-embed` in
`IREE_HOST_BIN_DIR`.

Sharing a set requires the same instruction bytes and launch requirements
for every entry. For example, the raw queue programs agree for
`gfx1250-strict` and `gfx1250`. An A0 device still requires an A0 code
object for an application kernel. The image loader checks that contract
independently.

After a compiler or kernel change, compare the emitted code for every
processor and check its kernarg layout and launch dimensions against the
host ABI.

```bash
python3 dev.py bazel test --//loom/config/arch/amdgpu:targets=loom_defaults \
  //runtime/src/iree/hal/driver/amd/gpu/queue/builtin:builtin_test
```

A restricted compiler checks only the profiles it can emit. If a sibling
differs, inspect its lowering and descriptor. A required encoding difference
needs its own queue ISA and representative. Changes to packet formats or
application image compatibility require separate evidence.

## Bazel Integration

Packages define their own selector flags with:

```python
iree_amdgpu_target_selectors_flag(
    name = "targets",
    build_setting_default = ["gfx9-4-generic"],
)
```

Consumers then use:

- `iree_amdgpu_expand_target_selectors(...)` for Starlark-time expansion.
- `iree_amdgpu_target_selector_config_settings(...)` when a `select()` must
  ask whether a code-object target was requested.
- `iree_amdgpu_binary(...)` for a single AMDGPU binary.
- `iree_amdgpu_binary_variants(...)` for one binary per code-object target plus
  an aggregate filegroup containing the selected variants.
- `iree_amdgpu_binary_variants_embed_data(...)` when the selected binaries are
  private test/runtime assets that should be linked into the consuming
  executable or library instead of discovered through runfiles or install
  paths.

The runtime build owns the shared AMDGPU support selector:

| Bazel flag | Consumer |
| --- | --- |
| `//runtime/src/iree/hal/driver/amd/gpu:targets` | Native AMD GPU HAL device libraries and CTS, plus libhrx executable fixtures. |

Source-built binaries use the optional `@iree_amdgpu_device_toolchain`
repository. It is inert by default. A real producer is selected with:

```bash
--repo_env=IREE_HAL_AMDGPU_DEVICE_TOOLCHAIN=rocm
--repo_env=IREE_HAL_AMDGPU_DEVICE_TOOLCHAIN=llvm-tools
--repo_env=IREE_HAL_AMDGPU_DEVICE_TOOLCHAIN=auto
```

Useful path overrides include `IREE_HAL_AMDGPU_DEVICE_TOOLCHAIN_ROCM_PATH`,
`IREE_HAL_AMDGPU_DEVICE_TOOLCHAIN_LLVM_TOOLS_DIR`, `IREE_ROCM_PATH`, and
`IREE_HAL_AMDGPU_DEVICE_TOOLCHAIN_CLANG_BINARY`. `auto` retains the same search
surface and additionally checks `PATH` after configured tool and ROCm roots. If
that search does not find one complete coherent toolchain, source-built targets
remain incompatible while unrelated targets continue to configure. Explicit
`rocm` and `llvm-tools` modes reject incomplete configurations.

The selected Clang is the toolchain anchor. The repository canonicalizes it,
verifies AMDGPU target support, and asks that executable for `llvm-ar`,
`llvm-link`, `ld.lld`, `llvm-objcopy`, the Clang resource directory, and the
optional offload bundler. Compatibility paths may participate in discovery,
but only Clang-reported canonical files are exposed to Bazel; tools from
different LLVM installations are never mixed.

On ELF hosts, local tools run with their exact non-glibc dynamic-library
closure. The repository inspects only the selected executables and does not
import an LLVM or ROCm library tree. Ambient loader variables are replaced
during discovery and execution, so the closure does not depend on the shell
that configured the worktree. Windows tools retain their native `.exe` names
and execute directly from the selected installation; no POSIX launcher or ELF
inspection participates in Windows repository setup.

When the toolchain repository is inert, selected source-built binaries are
incompatible instead of referencing missing tool labels.

`iree_amdgpu_binary_variants[_embed_data]` accepts `source_format = "hip"` for
device-only HIP fixtures that need ROCm device libraries such as `ocml.bc` and
`ockl.bc`. HIP fixture generation is an optional extension of the base AMDGPU
toolchain and is enabled only when both those device libraries and the matching
Clang offload bundler are available. Missing HIP pieces do not disable base
AMDGPU device compilation. Host C and C++ compilation continues to use the
configured host compiler.

## CMake Integration

Projects add this directory to `CMAKE_MODULE_PATH` and include the small module
names:

```cmake
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/build_tools/amdgpu")
include(binary)
include(selectors)
```

Selector expansion is explicit at the consuming package:

```cmake
iree_amdgpu_expand_target_selectors(
  _TARGETS
  "${IREE_AMDGPU_TARGET_EXPANSION_CODE_OBJECT}"
  ${MY_AMDGPU_TARGETS}
)
```

The matching CMake selector variable is:

| CMake variable | Consumer |
| --- | --- |
| `IREE_HAL_AMD_GPU_TARGETS` | Native AMD GPU HAL device libraries and CTS, plus libhrx executable fixtures. |

`iree_amdgpu_binary(...)` builds a single AMDGPU ELF shared object.
`iree_amdgpu_binary_variants(...)` builds one shared object per selected
code-object target and can return both the aggregate CMake targets and generated
file names. `iree_amdgpu_binary_variants_embed_data(...)` builds the same
selected variants and immediately feeds them through `iree_c_embed_data`, giving
the consuming C/C++ code a generated table of contents. Test-owned HSACOs should
use the embed-data form so Bazel and CMake tests consume the same in-process
bytes.

These rules consume the resolved
`IREE_HAL_AMDGPU_DEVICE_TOOLCHAIN_*` capability configured by the containing
project. The device clang, llvm-ar, llvm-link, lld, llvm-objcopy, and clang
resource headers form one tool set independent of `CMAKE_C_COMPILER`. Direct
source-producing rules fail when that capability is unavailable. Variant and
CTS aggregates expose no source-built artifacts, allowing normal builds to use
checked-in device binaries without discovering LLVM or ROCm tools.

## Consumer Shape

The shared layer deliberately stops at generic AMDGPU target and binary
mechanics. Runtime, libhrx, and future Loom code should own their policy:

- default selector lists;
- whether a selector enables a test suite or only provides data;
- artifact installation and packaging layout;
- whether source-built artifacts are required or optional.

That split keeps this package usable by several products without turning it
into a runtime-specific configuration surface.
