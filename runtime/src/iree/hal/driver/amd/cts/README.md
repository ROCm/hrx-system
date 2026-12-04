# AMD heterogeneous conformance

This suite composes CPU, GPU, and NPU execution and memory services. It owns tests
that join engines; `gpu/cts/` and `xdna/cts/` own engine-specific behavior, and
`fabric/cts/` owns shared native memory contracts independently of GPU HAL
execution.

| Target | Participants | Contract |
| --- | --- | --- |
| `cpu_xdna_test` | Task and XDNA HAL | Consumer-first CPU→NPU→CPU arithmetic through one backing, changing-input replay, default and explicit transitions, recorded direct and indirect bindings, deferred allocation, host registration, and public mapping permissions. |
| `execution_test` | Task, XDNA, and RDNA HAL | Consumer-first CPU→NPU→GPU→CPU and CPU→GPU→NPU→CPU arithmetic through shared storage, independent device semaphores, default and table-resolved transitions, reusable indirect recordings, changing-input replay, stable-address backing replacement through each queue implementation, and untouched guard ranges. |
| `virtual_buffer_test` | Task and XDNA HAL, native GPU SDMA | Stable addresses across backing replacement, independently resolved mapping groups, host aliases and device-only reservations, and native process/instance lifetimes. |
| `peer_test` | RDNA HAL on two physical GPUs | Cross-device `iree_hal_queue_copy` in both directions through pools scoped to a transfer family from both cards, the allocation-time refusal of single-device-scoped buffers, per-card REQUIRED placement with distinct physical backing, non-aggregated two-card pool capacity, and virtual-buffer support matching advertised classes. |

The virtual-buffer suite submits GPU work through libamdf. It isolates the
native memory integration contract and does not qualify RDNA HAL queue execution.
The execution suite uses the public driver registry and queue APIs for every
participant. Its NPU/GPU handoffs use asynchronous host admission for foreign
semaphores; it does not claim firmware-only cross-engine waits.

Stable-address cases use conservative queue visibility and alternate physical
backing only after the final CPU reader. They check both the selected backing and
preservation of the previously detached backing before removing all mappings.
A reservation's immutable transition table has no physical backing to qualify;
these cases do not use that table to specialize barriers.

Finite-pool cases allocate through Task, return the only block through XDNA after
the final CPU reader, and reacquire it through RDNA while that reader is still
pending. A GPU fill and CPU readback verify the reused storage; both reservations
are returned explicitly.

## Two physical GPUs

`peer_test` is this tree's cross-device GPU coverage: its producer and consumer
are different physical cards. Two queues of one device, or two device handles
for one endpoint, do not satisfy that condition. The runner reserves both cards
and pins which two this process sees with `HAL_AMD_GPU_ASSIGNMENT` or
`HAL_VISIBLE_RDNA_DEVICES` (../README.md); the suite skips when fewer than two
RDNA endpoints are visible, so single-GPU and GPU-less machines skip cleanly.
The target declares `libamdf.resource.amd_gpu_peers` alongside
`libamdf.resource.amd_gpu`, so single-GPU CI profiles do not admit it, and it
shares the GPU resource group with every other device user in an invocation.

Native GPU activation belongs to the process: reactivating a card this process
already holds fails its busy precondition. Both devices and their sealed group
are therefore opened once per binary and borrowed by every case, as the
single-device CTS caches its backend resources. A cross-device fixture cannot
extend `CtsTestBase`, whose group comes from one device.

Cross-device copying is gated at allocation, not submission: both buffers must
come from a pool whose scope names a transfer-capable queue family from every
participating device. A single-device-scoped buffer is refused with
`PERMISSION_DENIED` and there is no host-staging fallback. The peer topology
edge is not part of that gate — these cards advertise no peer capability and a
host-staged link class, and the copy still succeeds, because queue copy
admission consults the buffers' memory scope rather than the edge.
`BarePeerEdgeStillAdmitsCopy` asserts both halves together so that neither is
changed alone.

```sh
iree-bazel-test --config=asan \
  --//runtime/config/hal:drivers=amd \
  //runtime/src/iree/hal/driver/amd/cts:peer_test
```

Each target declares its required engines and hardware separately. CPU/XDNA
tests need an NPU; execution and virtual-buffer tests need both a GPU and an
NPU; peer coverage needs two physical GPUs.
Ordinary runtime capability checks identify unsupported native profiles.

```sh
iree-bazel-test --config=asan \
  --//runtime/config/hal:drivers=task,amd \
  //runtime/src/iree/hal/driver/amd/cts:cpu_xdna_test \
  //runtime/src/iree/hal/driver/amd/cts:execution_test \
  //runtime/src/iree/hal/driver/amd/cts:virtual_buffer_test
```
