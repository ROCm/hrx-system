# Vulkan API clients

Vulkan API clients are enabled by default independently of the Vulkan HAL.
Disable the API option with `-DIREE_ENABLE_VULKAN=OFF` in either configure
wrapper, or pass `--//build_tools/vulkan/config:enabled=false` to Bazel. Enabling
the Vulkan HAL also makes the API available; disabling all Vulkan clients
requires both the API option and HAL driver to be off.

The existing pinned Vulkan headers are exposed through
`//third_party:vulkan_headers`. API selection does not enable a HAL driver,
shader compiler, display system or physical-device requirement. Clients that
execute Vulkan operations use the loader available in their execution
environment. The Loom profile adapter only borrows query functions from its
caller and does not link or load a Vulkan loader.

For example, the raw profile test runs on the CPU with Vulkan HAL disabled:

```bash
iree-bazel-test --config=asan --config=loom-target-spirv \
  --//runtime/config/hal:drivers=task \
  //loom/binding/c/test/target/spirv:vulkan_test
```

`requirements/defs.bzl` owns `VULKAN_API` for compilation and
`VULKAN_DEVICE_RESOURCE` for tests needing a compatible device. Their semantic
IDs are `vulkan.api` and `vulkan.resource.device`. Component package policies
apply these requirements to their own callers. A CPU mock test needs the API
build requirement but no device run requirement. Physical-device serialization
is an explicit test policy separate from both requirements.

Tests establish the actual enabled features, queue capabilities and adapter
identity needed by their operations. A device resource label alone does not
establish external-memory compatibility with another API. A Vulkan test
importing a buffer allocated through D3D12 declares both APIs and both device
resources.

## HAL device requirements

The Vulkan HAL requires Vulkan 1.3, a compute queue, and the following
logical-device features.

| Feature struct | Required members |
| --- | --- |
| `VkPhysicalDeviceVulkan12Features` | `timelineSemaphore`, `scalarBlockLayout`, `bufferDeviceAddress`, `storageBuffer8BitAccess` |
| `VkPhysicalDeviceVulkan13Features` | `synchronization2`, `computeFullSubgroups` |

The driver enables these features when creating a device. An application
calling `iree_hal_vulkan_wrap_device` must enable them at `vkCreateDevice`
and report `IREE_HAL_VULKAN_FEATURE_REQUIRED_BASELINE` in
`enabled_features.general`. Byte storage permits loads and stores of individual
bytes. The `shaderInt8` and `shaderInt64` arithmetic features remain optional.

The registered driver also requests sparse buffer mappings by default. For
dense allocations on devices without sparse buffers, pass
`--vulkan_sparse_binding=false --vulkan_sparse_residency=false`.

## HAL device programs

Edit the Loom sources and image declarations in the
[driver's device package](../../runtime/src/iree/hal/driver/vulkan/device/BUILD.bazel).
Bazel and CMake run `loom_kernel_binary` on the build host and embed its SPIR-V
outputs with `iree_c_embed_data`. Changing a source or the compiler rebuilds
the affected images. There is no snapshot to refresh. The installed driver
needs neither Loom nor an external shader compiler.

| Source | Images | Use |
| --- | --- | --- |
| `timestamp_resolve.loom` | `timestamp_resolve` | Scatter query results to the published destination addresses. |
| `atomic.loom` | `atomic_32`, `atomic_64` | Wait on or update device memory. Both require the Vulkan memory model and device scope. The wide image also requires `shaderBufferInt64Atomics`. |
| `fill.loom` | `fill` | Fill strided regions and write the unaligned edges of fills and inline updates. |

Each atomic image links one root, `@atomic_32` or `@atomic_64`, and exports
it as `main`. The root fixes the types of the value and mask in the push
constants. Loom specializes the shared wait and update logic to that width.

The driver passes buffer device addresses as pairs of 32-bit push constants.
The timestamp kernel uses [`buffer.from_address`](../../loom/docs/src/guide/buffers-views-memory.md#borrow-storage-at-a-native-address)
to borrow the query results and destination table for each batch. Each active
invocation loads an address and a tick, then borrows exactly eight bytes at
that address for the store. Both values stay in word pairs throughout.

Independent transfers may access different bytes of one word. Even atomic
compare-exchange on the word would race with a native copy of a neighboring
byte. The fill shader stores whole words inside each row and individual bytes
at its edges. It never reads the destination or accesses padding. It takes
the resolved byte address at replay, so the same commands can run with
different subspan alignments. The shader uses 32-bit arithmetic and works
with or without the Vulkan memory model.

Linear fills and inline updates use native commands for the aligned
interior. Transfer-only queues use native copies for unaligned edges.
Buffer-to-buffer copies always use native byte ranges.

With the driver enabled, the CPU tests validate each SPIR-V image and check
the embedded capabilities, entry points, workgroup sizes, and push layouts.
The driver CTS exercises the programs on a device.

For validation, use a layer with the [SPIRV-Tools fix for narrow storage
pointers](https://github.com/KhronosGroup/SPIRV-Tools/pull/7035), included
in Vulkan SDK 1.4.370.0. Older validators may incorrectly require the
`Int8` arithmetic capability for a pointer to a byte.

```bash
iree-bazel-test --config=asan \
  //runtime/src/iree/hal/driver/vulkan/device/... \
  //runtime/src/iree/hal/driver/vulkan:spirv_test
iree-bazel-test --config=asan //runtime/src/iree/hal/driver/vulkan/cts/...
```

The hand-authored SPIR-V assembly in `cts/testdata` exercises the driver's
executable loader, including inputs that Loom would never emit.
