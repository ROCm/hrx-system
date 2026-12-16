# Reproducing CI Jobs

The source-tree CI command runner is
[`build_tools/devtools/ci.py`](../devtools/ci.py). Run commands from the
repository root after the [developer tool setup](../../BUILDING.md#quick-start).
Ordinary development uses the build and test commands in that guide; CI profiles
also select feature sets, test resources, and exclusions for a particular job.

## Watch and classify a Loom workflow

`github_actions_watch.py` reports the current Loom workflow for a pull request,
groups the same failure across configurations, and distinguishes exact external
infrastructure failures from repository failures and explicitly tracked flakes.
It is read-only: it does not retry, cancel, or otherwise mutate GitHub state.

```bash
python -m build_tools.ci.github_actions_watch 2198
python -m build_tools.ci.github_actions_watch 2198 --watch
python -m build_tools.ci.github_actions_watch run:39665280602 --json
```

The command authenticates with `GH_TOKEN`, `GITHUB_TOKEN`, or the current `gh`
login. A snapshot exits 3 while work remains. Terminal repository or unknown
failures exit 1, tool/API errors exit 2, and exact infrastructure or tracked
failures exit 4. Clean and proven-obsolete runs exit 0. While watching, output
appears on state changes and as a five-minute heartbeat for long runner queues.
The human view expands the four oldest active jobs and summarizes the rest;
`--json` retains every active job and failure link.

## Find the job's configuration

The workflow is the source of truth for its command, compiler environment,
device target, and assigned resources:

- [IREE source-tree jobs](../../.github/workflows/ci_iree.yml).
- [libHRX jobs](../../.github/workflows/ci_libhrx.yml).
- [Source-tree profile definitions](../devtools/ci_config.py) and
  [command planning](../devtools/ci.py).

Copy the failing job's command and relevant environment, including `CC`, `CXX`,
`AR`, SDK paths, and any coverage options. A reproduction with a different
compiler or enabled dependency set exercises a different build. Host compiler
selection and the ROCm device compiler are independent.

Inspect the planned commands before running a profile:

```bash
python build_tools/devtools/ci.py --help
python build_tools/devtools/ci.py iree-bazel-cpu-asan --dry-run
```

Profiles can regenerate `.bazelrc.configured`; save the configuration command
for the development build before running one. CMake profiles use separate trees
under `build/ci/`.

## Select a reproduction

Command names follow `iree-<build-system>-<target-group>[-<configuration>]`.
Use the configuration from the failing job; individual sanitizer commands let
one failure be reproduced without running the aggregate sanitizer profile.

```bash
python build_tools/devtools/ci.py iree-bazel-cpu-asan --target //runtime/src/iree/base/...
python build_tools/devtools/ci.py iree-bazel-vulkan --target //runtime/...
python build_tools/devtools/ci.py iree-bazel-amdgpu-tsan --amdgpu-target gfx942
python build_tools/devtools/ci.py iree-bazel-xdna-asan
python build_tools/devtools/ci.py iree-cmake-cpu-ubsan
```

`iree-bazel-cpu-msan` runs the `msan` test category on a CPU runner. The category
covers Loom's `loom-check` fixtures, native arena lifetime/origin controls, and
VM scenario execution. Test definitions own membership: `loom_check_test`
applies the tag to its fixtures, and other qualified subjects opt in beside
their test declaration. The profile builds only the selected test closures and
uses the same run-requirement admission as other CPU jobs. The CPU sanitizer
aggregate includes this profile.

MSAN instruments the host compiler and VM interpreter, including compilation
for GPU targets. GPU execution and generated native code are outside that
instrumentation. The default CPU configuration leaves optional importers
disabled, and C++ unit tests are outside the qualified category because the
runner does not provide an instrumented C++ standard library. External tools
such as `spirv-val` use the separate execution configuration. Bazel's MSAN
configuration also undefines inherited `_FORTIFY_SOURCE`: late ThinLTO lowering
of fortified memory calls can otherwise leave destination shadow poisoned.
Origin tracking and optimization remain enabled when combining MSAN with `opt`.
CMake MSAN commands retain their build-only scope.

`--target` can narrow profiles that accept Bazel target patterns. CMake profiles
select their tests through CTest names and labels. `--verbose` prints the
underlying commands. Bazel CI commands stop at the first failed test by default.
`--keep-going` continues independent build actions, tests, and phases after a
failure and reports the failed phases at the end. Linux accelerator jobs use
the default so a native failure reaches artifact and kernel-log collection
before further tests can obscure the initiating failure. CPU jobs retain
`--keep-going` to report independent failures together.

The native Windows GPU profile accepts an explicit GPU target or family selector:

```powershell
python build_tools/devtools/ci.py iree-bazel-amdgpu-native-asan --amdgpu-target gfx120X-all
```

This profile uses native libamdf GPU queues without requiring ROCr or an NPU.
The same selector controls compiled targets and native qualification. A family
admits any of its physical targets; required execution cases still fail when no
matching GPU can run them.
The `iree-bazel-amd-client[-asan]` profiles cover the GPU/NPU client configuration;
their admitted resources depend on the host platform. The Linux
`iree-bazel-amdgpu[-<sanitizer>]` and `iree-cmake-amdgpu[-<sanitizer>]` profiles
also use native libamdf GPU queues. They retain the ROCm device compiler for
HIP code-object fixtures; native execution is provided by libamdf.
The [profile definitions](../devtools/ci_config.py) specify the package scope
and resources for each.

The scheduler is responsible for GPU allocation and isolation. Linux preflight
binds the job to a physical device. A controller can pass physical identities in
`HAL_AMD_GPU_ASSIGNMENT` or render paths in `PARENT_GPU_DEVICES` and
`CHILD_GPU_DEVICES`.

Without a device assignment, a GPU job requires exactly one render node in
`/sys/class/drm` and a matching character device in `/dev/dri`. A host with
multiple render nodes needs an explicit assignment even if the container
mounts only one or only one matches the requested vendor or target.

For example, a parent can own `renderD128,renderD144` and give the child only
`renderD144`. Both libamdf and Vulkan then check `renderD144`. If the runner
also sets `ROCR_VISIBLE_DEVICES`, its selection must overlap that grant.
CI resolves these ordinals or GPU UUIDs once using KFD's compute-node order
and render minors. Partitions on the same PCI function keep separate identities.
When a kernel cgroup hides KFD topology nodes with `EPERM` and leaves exactly
one compute/render node, process-relative rank zero resolves to that physical
device. Every other hidden-node boundary remains ambiguous between the host and
container, including an incomplete render-node mount, so the controller must
supply a render path or physical identity. An empty or conflicting assignment
stops the job before device activation.

Native jobs build the checkout's `amdf-info` with their test configuration.
The tool opens and releases the first compatible assigned GPU by its exact
URI under the hardware watchdog. Vulkan jobs select the assigned PCI device
with Mesa's `DRI_PRIME`. The preflight verifies that Vulkan device zero
reports a hardware GPU with the assigned PCI vendor, product, and DRM render
major and minor. A job targeting a particular vendor can pass `--pci-vendor`
to restrict the eligible devices within its grant. Vulkan tests inherit the
verified `DRI_PRIME` selection. For an AMD GPU the HAL and standalone CTS
also receive the same physical identity.

```sh
HAL_AMD_GPU_ASSIGNMENT=linux_device:226:144
AMDF_CTS_GPU_NATIVE_IDENTITY=linux_device:226:144
```

The first constrains ordinary HAL consumers, including Loom and HIP-on-HRX;
the second selects the standalone native CTS endpoint. No per-family ordinal
translation is needed. An existing conflicting assignment is an error, and a
single-GPU job cannot admit an explicit peer outside that assignment. Native
CTS keeps its independent selection interface; libamdf core does not interpret
HAL, HIP, or test environment variables.

AMD profiles forward the assignment and `HAL_VISIBLE_XDNA_DEVICES`,
`HAL_VISIBLE_RDNA_DEVICES`, `HAL_VISIBLE_CDNA_DEVICES`, and
`HAL_VISIBLE_AMDGPU_DEVICES` into Bazel test actions and CMake test steps. The
optional scheme masks select and order devices within the physical assignment;
empty values remain empty. With no assignment they retain native scheme ordinal
semantics. Windows launchers can use
`HAL_AMD_GPU_ASSIGNMENT=windows_adapter:<hex LUID>:<decimal physical index>`.
The HAL also accepts multiple comma-separated identities for multi-GPU jobs.

ROCr/HIP/CUDA masks remain available for foreign-runtime tools. Bazel native
tests do not inherit those masks, and assigned CMake native test steps remove
them from their child environment. This prevents a foreign ordinal from being
applied a second time to the HAL-filtered device list. Tests can still explicitly
set frontend visibility when exercising HIP compatibility behavior. The
[AMD driver contract](../../runtime/src/iree/hal/driver/amd/README.md) defines
assignment, per-scheme filtering, and exact identity selection.

Compiler-only AMDGPU checks use `iree-bazel-loom-amdgpu` or
`iree-cmake-loom-amdgpu`; they need no GPU. Repository-wide compile checks use
`iree-bazel-repository-build`. Platform-incompatible targets are excluded by
their build constraints. The Linux GCC lane uses GCC Toolset 15 and its matching
GNU gold linker inside the manylinux image with `--compilation-mode opt`,
preserving the glibc compatibility floor while checking optimization-dependent
diagnostics. The mode applies to the build invocation without changing the
worktree's configured defaults:

```bash
python build_tools/devtools/ci.py iree-bazel-repository-build --compilation-mode opt
```

This build compiles every platform-compatible target but leaves finished
executable runfiles lazy. Bazel still materializes runfiles required by local
build actions; execution and runfiles coverage remain with the integration
lanes.

## Hardware and test admission

Every `iree-run-requirement=...` declared by a test must be available. A test
using multiple APIs or devices needs all of them; one matching participant is
insufficient. The runner derives exclusions from these declarations and rejects
unknown requirement IDs. Configuration makes tests eligible for selection; it
does not install drivers, provide device permissions, or reserve hardware.

Tests sharing a device declare `GPU_DEVICE_RESOURCE_GROUP` from
[`test_resources.bzl`](../bazel/test_resources.bzl). CTest uses the `gpu-device`
lock, and Bazel uses local exclusivity. Separate invocations still require
exclusive device assignment by the job or developer. A successful invocation
with every hardware case skipped does not establish hardware coverage: inspect
the test results for cases that actually executed.

## Preserve results

Bazel profiles can retain per-phase test logs and XML in a fresh directory:

```bash
python build_tools/devtools/ci.py iree-bazel-cpu-asan \
  --target //runtime/src/iree/base/... \
  --bazel-test-results-dir build/ci-results/cpu-asan
```

Each phase has its own directory so repeated runs of a test with different
filters or settings remain distinguishable. With `--bazel-failure-results-dir`
the final test phase leaves its logs in Bazel's output tree until a CI phase
fails. Earlier test phases snapshot their logs before the next one can overwrite
them. Native hardware jobs retain successful results as well as failures with
`--bazel-test-results-dir`. The independent `--bazel-profile-dir` option
captures one Bazel execution profile per phase.

Repository hygiene and commit checks are documented in the
[Lefthook guide](../lefthook/README.md).
