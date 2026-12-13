# IREE Task system

The Task executor runs CPU work on a shared pool of workers. A **process**
supplies a `drain` function that makes bounded progress and reports whether it
did work or finished. Returning from a cooperative drain gives the worker a
chance to run other work. Queue control, tiled kernels, and service callbacks
can share the same workers.

A queue, a compute slot, and a worker have separate lifetimes.

| Resource | Lifetime |
| --- | --- |
| HAL Task queue | From creation through retirement of its operations and processes |
| Executor compute slot | While a cooperative process is active, including workers retained for a handoff |
| Worker thread | From executor startup through shutdown |

Several queues can use one executor. An idle queue keeps its processes and
returns its compute slot. One active queue can use many workers. The HAL
queue family advertises how many queues may be live on the device. The
executor's slot count bounds how many cooperative processes can be placed
on that executor at once.

## Following a command buffer

Suppose command buffer A signals semaphore S at value 1. Command buffer
B waits for 1 and signals 2. Both can be submitted to the same queue
before A finishes.

1. Each submission owns an operation with its waits, signals, and resources.
   A is ready immediately. If S has not reached 1, B registers a semaphore
   timepoint. No worker waits on B's behalf.
2. The queue's **control process** takes A from the ready list. It resolves
   bindings, takes a recording item from the queue's pool, and prepares the
   block processor context. It publishes the item to the queue's persistent
   **compute process** and schedules that process.
3. Workers claim tiles from the current region. The recording item holds
   their per-worker state across drains. The block processor can change the
   wake budget as the available parallelism changes.
4. The first worker to finish the recording closes the item and can publish
   another ready recording. The last worker to leave the item consumes the
   result, frees the processor context, and returns the item to the pool.
   Successful completion then signals S at 1.
5. The timepoint callback makes B ready and schedules queue control. B uses
   the same two processes. When B completes successfully, S reaches 2.

This ordering comes from the semaphore dependency. Ready-list order provides
no such guarantee. If an accepted operation fails, its signal semaphores
fail, which can also fail a dependent operation.

The [Task queue](../hal/driver/task/queue/queue.c) can also handle work such as
a barrier directly on the control worker. Native mapping batches run as
finite processes. File operations can finish asynchronously and return to
the ready list for their final memory operations.

## Scheduling a process

A [process](process.h) with outstanding initial dependencies starts suspended.
Each dependency calls `iree_task_process_wake` once. A true result makes that
caller responsible for scheduling the process. With no initial dependencies,
the process starts runnable and needs an explicit first scheduling call.

For a persistent process, publish the work **before** calling
`iree_task_executor_schedule_process`. A worker may consume it before the
call returns. A scheduling call during a drain asks the worker to check for
more work before going idle. Multiple notifications can coalesce, so the
work itself must remain discoverable by the drain function.

### Immediate work

With a wake budget of one and no compute-slot flag, one worker owns the
process until it completes or goes idle. Queue control uses this path.

Scheduling sets `schedule_state` to `NOTIFIED`. Only the caller that
replaced `IDLE` enqueues the process. The worker consumes the notification,
drains while there is work, and tries to change `DRAINING` to `IDLE`. A
racing notification either prevents that transition or owns the next enqueue.
Publishing `IDLE` ends that worker's access to the process.

### Cooperative work

A budget above one or `IREE_TASK_PROCESS_FLAG_COMPUTE_SLOT` selects the
cooperative path. A process whose budget can fall to one uses the flag to
stay on this path. **The budget is a wake hint.** Already active workers
can join the drain, even at a budget of one. Each gets a stable worker
index and reusable worker-local scratch space.

Workers scan slots round-robin and check immediate work between passes. A
drain that returns no work can request an active retry or retain a warm
worker for a short transition. A warm worker keeps the process alive without
calling `drain` while waiting for its retention epoch to change.

### When every slot is busy

The [executor](executor.c) has a fixed number of slots, set by
[`IREE_TASK_EXECUTOR_MAX_COMPUTE_SLOTS`](tuning.h). A set bit in the
availability mask means the slot is reset and ready to claim. A nonempty
mask guarantees the overflow list is empty.

At capacity, the scheduler takes the overflow lock and checks again before
linking the process into the list. A worker returning a slot at capacity
takes the same lock. It hands the slot directly to a waiter or marks it
available. The new placement publishes its own wake. This pairing prevents
a process from entering the list after the last worker has already returned
the last occupied slot. Waiting requires no allocation.

An occupied slot has a generation and an active drainer count. Workers
register before accessing the published process. The last drainer can
withdraw the process, reset the generation, and return the slot once no warm
workers remain. A separate process epoch identifies a newer placement if
another thread reactivates the process while the old worker is going idle.

### Sleep publication

Each [worker](worker.c) snapshots the executor's wake epoch before scanning.
After an empty scan it sets its idle bit and adds zero to the epoch before
waiting on its private notification. A producer increments the epoch after
publishing work and before selecting workers. Both updates use acquire/release
ordering on the same atomic word.

- If the producer comes first, the worker sees the changed epoch and scans
  again.
- If the worker comes first, the producer can claim its idle bit and post
  its notification. Each idle enrollment can be claimed only once.

Producers wake idle workers directly. Active workers relay any remaining
demand. The epoch protects a worker racing into sleep even when a producer
selects someone else. An executor can configure spinning before the private
wait with `worker_spin_ns`. The default is zero.

## Completion and release

`completion_fn` receives the first error or success. Completion decrements
each dependent's suspend count. The application carries any error the
dependents need to observe. Cancelling a suspended process resolves it on
the calling thread. Cancelling a runnable process requires a scheduled
worker to finish it.

A cooperative process can complete while peers are still leaving their
drains. **`release_fn` marks the executor's last access to process storage.**
It runs after every placement has relinquished that storage. The application
must also join any external callers that can still access the process.

[`iree_task_owner_t`](owner.h) serializes short external calls and worker
turns that share application state. Each external call schedules a turn when
it releases access. Once the application has detached its wake sources and
retired accepted work, it reports completion. An external thread can join
final release with `iree_task_owner_await`. The loom-serve router uses this
pattern.

## Queue and executor shutdown

Final queue release closes admission. Accepted operations and readiness
callbacks keep queue storage alive. When they finish, the control process
retires. Its release callback schedules compute shutdown, so no producer
can publish another recording while compute cleans up the recording items.
Both process releases and the call that scheduled shutdown must finish
using the queue before it can be reclaimed.

A dynamically acquired queue counts against the device's capacity through
this asynchronous retirement. Applications complete submitted work and
release dynamic queues before releasing the device. The
[Task device](../hal/driver/task/device.c) joins the remaining retirement
work and synchronously destroys its embedded provisioned queues. A pending
external dependency can delay shutdown.

All processes must quiesce before the [executor's](executor.h) final
release. An external caller joins the workers. If a worker drops the last
reference, the last exiting worker reclaims the executor.
