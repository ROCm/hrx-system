# Read compile reports

A Loom compile report joins emitted artifact facts with compiler analysis for
one compilation identity. It is the first place to answer questions about code
size, instruction mix, memory traffic, register pressure, residency, spills,
and the source-to-Low decisions that produced them.

`loom-compile-report` provides three bounded views:

- `show` presents one report without requiring knowledge of its JSON schema;
- `diff` compares one controlled change under an explicit identity contract;
- `suggest` uses source policies and target evidence to propose experiments.

Raw JSON remains available after one of those views identifies the exact
evidence that needs deeper inspection. The scenario-indexed field and `jq`
recipes live in [Query compile evidence](compile-report-queries.md).

## Capture one report

Request a structured summary beside the emitted artifact:

```shell
loom-compile kernel.loom \
  --format=amdgpu-hsaco \
  --target=amdgpu:gfx11-generic \
  --output=kernel.hsaco \
  --compile-report=summary \
  --compile-report-output=kernel.report.json
```

`summary` is the routine tuning product. `details` adds row-level provenance
for source selections, schedule bands, pressure origins, allocations, spills,
waits, target capabilities, and other focused investigations. Summary capture
retains grouped source selections and memory traffic, access, and reuse facts;
individual selection and memory-packet records require `details`. Text report
modes exist for direct terminal output, but structured JSON is the composable
input to report tools and automation.

Compile reports are version-zero compiler evidence. Analyze and compare reports
with the same Loom tool version that produced them. A schema mismatch fails
with an instruction to regenerate the report rather than guessing at an old
layout.

## Inspect a command program

A command report explains the resolved program around the kernels: dispatch
order, execution barriers, direct grids or indirect count-buffer ranges,
parameter placement, and transient storage. Native kernel reports describe the
instructions and registers inside those dispatches. A benchmark debug bundle
keeps both kinds under `compile_reports/`; file names identify the scenario,
configuration, and compilation that produced each report.

For an authored scenario benchmark in `stages.loom`, capture a detailed bundle
with a single execution sample:

```shell
loom-benchmark stages.loom \
  --benchmark=@dependent_stage_values_throughput --sample=5 \
  --device=task --input-ring-count=1 --batch-size=1 \
  --iterations=1 --warmup-iterations=0 --warmup-time-ms=0 \
  --min-time-ms=0 --max-batches=1 \
  --artifact-bundle-dir=stages.bundle --artifact-bundle-policy=debug \
  --compile-report=details

for report in stages.bundle/compile_reports/*; do
  loom-compile-report show "$report"
done
```

The benchmark symbol, sample, and device come from the program being inspected.
For a command that adds a parameter bias, scales the intermediate three times,
and copies the result, the command section shows:

```text
  commands: 5 (5 dispatch_direct); 4 barriers before commands
  resources: 1 fixed, 3 rebindable; 3 executables, 3 entries
  transient: rebindable[2] 64 B, alignment 16
  [0] dispatch_direct @add_stage_bias (3 arguments) workgroups=[1, 1, 1]
  [1] barrier(dispatch -> dispatch) dispatch_direct @scale_stage_values (1 arguments) workgroups=[1, 1, 1]
  [2] barrier(dispatch -> dispatch) dispatch_direct @scale_stage_values (1 arguments) workgroups=[1, 1, 1]
  [3] barrier(dispatch -> dispatch) dispatch_direct @scale_stage_values (1 arguments) workgroups=[1, 1, 1]
  [4] barrier(dispatch -> dispatch) dispatch_direct @copy_stage_values (2 arguments) workgroups=[1, 1, 1]
```

This makes an extra dispatch, an unexpected serialization boundary, or an
oversized scratch allocation visible without inspecting the command encoding.
`barrier(source -> target)` names the domains ordered before the
following command. A target including `indirect` publishes grids to command
processing. A source including `indirect` orders earlier grid reads before
storage reuse. A standalone barrier orders all domains. Indirect dispatches
show the count-buffer role and byte range. `remaining` means the rest of
the bound buffer, while a zero byte length or direct grid remains exactly zero.
Summary mode retains command-kind counts and storage requirements without the
ordered command and placement rows. Use `show` for this command evidence;
`diff` and `suggest` analyze the separate native kernel reports.

C API callers request the same evidence by chaining
`loomc_compile_report_options_t` onto any command-program product construction
options. The returned result owns the report bytes independently of the product
and compiler objects. Reports describe compiler decisions for inspection;
their versioned diagnostic fields are not an execution or interchange API.

## Show one report

Start with the target-neutral human view:

```shell
loom-compile-report show kernel.report.json
```

The header states artifact, target, specialization, compiled launch geometry,
configuration, and compile status. Launch fields appear only when the compiled
artifact fixes them; a missing workgroup count is the normal result for a
workload-dependent launch function, not missing benchmark evidence. Each entry
then separates two evidence classes:

- **Artifact facts** come from the emitted code or target-owned artifact
  inspection: code bytes, instruction counts, instruction families, and
  physical memory usage.
- **Compiler analysis** comes from the prepared program and target model:
  scheduled pressure, compiled execution economics, residency, allocation, and
  scheduling evidence.

Compiled execution economics never require a static dispatch size. Exact
fixed-trip multiplicities are reported per workitem and, when the artifact
fixes local workgroup size, for one workgroup. They count target-Low operation
effects and descriptor-effect widths, not native instruction issues, memory
transactions, or executed branch paths. Control flow is a statically reachable
block envelope: data-dependent alternatives may both contribute. Whole-
dispatch geometry belongs to a concrete benchmark launch unless the compiled
artifact genuinely specializes it.

For XDNA array and configuration programs, a summary report can show one
native callable across its final worker placements.

```shell
loom-compile-report show kernel.report.json --function 'reduce_rows*'
```

Each row identifies the worker, tile, loaded code group, and address. Two
names sharing all of those occupy one physical body and retain their own
call counts. Stored packets describe the footprint once. Packets per call
include empty issue slots and repetitions of admitted hardware loops, and
exclude the work inside callees. The loop offset is relative to the function
entry. If a remaining native branch needs taken-edge counts, the function
total is unknown. Its admitted loops still report their packet and trip
counts, including how many packets per trip issue only NOPs. Padding in an
otherwise occupied packet contributes zero instructions to co-issue. Caller
frequency is independent and can also be unknown. Both
quantities use `unknown` in text and `null` in JSON. Device counters supply
elapsed cycles and stalls.

Register-move analysis includes compiler-classified causes. Summary reports
preserve the aggregate packet and register-unit counts; detailed reports let
`show` enumerate causes and let `diff` distinguish added, removed, changed, and
unchanged causes. This separates a source-level repacking change from a
target-created operand-bank repair instead of treating both as generic moves.

Residency analysis in both summary and detailed reports explains each resource
constraint, not just the first limiting resource. It shows final usage, rounded
allocation, allocation granularity, pool scope, and each resource's independent
wave ceiling. A resource can use many registers without currently constraining
residency; a fixed workgroup-slot ceiling cannot be removed by reducing register
or LDS usage at the same launch shape.

When resources tie, the next-tier requirements are joint. For example, on
gfx1151 a wave64 kernel with 256 workitems per workgroup, 88 VGPRs and 15,616
LDS bytes requires **both** at most 84 VGPRs and at most 14,336 LDS bytes to
move from eight to nine modeled waves.
Reducing only one leaves the other limit in place. Missing final register counts
or an unknown workgroup size make exact residency unavailable; the report keeps
the known resource facts without inventing a complete transition. These are
target-model constraints, not a throughput prediction. Recompilation checks the
candidate and its new constraints; benchmarking establishes whether it helps.

Detailed reports also retain target-neutral native contraction and fragment-
transition facts selected for each source-to-Low row. `show` presents the
native tile and participant count, per-role register and payload placement,
logical ownership multiplicity, and any source-owner movement required by a
fragment transition. Movement counts remain unscaled structural facts: a
cross-participant result such as `256/512 (50%)` describes destination
positions in one selected native transition, not dispatch executions or a
hardware cycle estimate. The selected target recipe and descriptor are shown
separately from the coordinate evidence that explains them.

Coordinate-bearing physical positions are reported separately from payload
elements. Packed or strided carriers need not assign an independent logical
coordinate to every payload slot, so multiplying payload elements by
participants can overstate the ownership domain.

Exact transitions include readable equations over the target-neutral physical
dimensions `participant` and participant-local `position`. A relation such as
`source.participant = participant % 16 + (position % 2) * 16` states precisely
which source owner supplies each destination position without exposing a
backend instruction mnemonic or requiring the viewer to load target tables.
Metadata-dependent, parametric, and opaque placements retain their evidence
class and do not claim exact ownership.

Fragment memory reports also preserve the producer-proven address relationship
across a complete subgroup. `show` prints each authored memory source and its
packet variants with the per-lane packet width, exact lane-offset formula, and
the byte-interval union for the subgroup. Requested bytes count every lane's
request, unique bytes count their union, and span bytes cover the lowest through
highest requested address. Dense, gapped, and overlapping are exact geometry
facts; they are deliberately not presented as cache-line transaction or cycle
predictions. When the compiler cannot prove a complete subgroup, uniform
dynamic base, uniform control, or packet width, the missing proof and its reason
remain visible instead of manufacturing geometry.

Resident pipelines have a physical inventory under **Pipeline**. It separates
distinct compiled images from their loaded worker copies, and shows each
worker's placement and program-memory capacity. AIE2P configuration reports
include tile memory with no worker, such as SRAM holding retained records.
Each memory row distinguishes reserved bytes, program data, occupied bytes,
and the address extent. Occupancy counts overlapping reservations once; the
extent includes alignment gaps and unused space before the final allocation.
These facts are available when compiling source or resuming from configuration
IR. Logical channel counts are shown only when their ownership evidence is
available; an unavailable count does not mean zero channels.

Both `show` and `suggest` present planned external and routed on-array DMA
bytes per activation ahead of per-entry findings. Their JSON paths are
`.pipelines.rows[].external_dma_byte_count` and `.routed_dma_byte_count` in
the same row. Each missing total is `null`. When a detailed plan has logical
channels, `show` identifies both endpoints and gives record bytes times record
count alongside slot capacity and storage. An external binding also has its
own task size and execution count. Relate these counts to executed
activations, useful outputs, and timestamps using the
[XDNA completed-request procedure](../targets/xdna-pipelines.md#account-for-a-completed-request).

When compiling a source pipeline, `suggest` also names the largest fully
counted read and write of an external binding per phase call. For example,
two ingress workers that each read four 16,640-byte partial results request
133,120 bytes each time their phase runs. A phase inside a request-dependent
loop can run thousands of times on one input and zero times on another.
Multiply by the phase calls for each workload shape. When a later phase
restores a range that an earlier phase saved, compare keeping that state on
chip through its last use and count any inputs the new traversal rereads.

`show --format=json` lists every group under `.pipeline_phase_copies[].groups`.
Groups distinguish the phase call site, binding, direction, and record width.
A group with an unproved width or execution count carries a null byte total
unless its known width or count is zero. These bytes describe the authored
copies. The selected transport can serve repeated reads from local storage.

Explicit loop pipeline policies appear under **Source loop pipelines**. Each
policy records its compiled function, loop ordinal, applied depth, queue shape,
and ordinary read count. Detailed reports include each source operation's
producer or consumer stage and its lookahead in original iterations. A guarded
conditional partition appears at one source position with separate producer
and consumer rows. Depth one records the author's serial policy. Unannotated
loops produce no pipeline rows.
Loop ordinals distinguish applied policies within a function; they are not
source locations or stable identifiers across arbitrary source edits.

The [loop-tuning walkthrough](tune-loop-schedules.md) follows runnable row-sum
and packed-dot kernels from `pipeline(...) unroll(...)` source through these
schedule rows, `suggest`, and matched serial controls.

Loop-carried aggregate decisions appear under **Source boundary projections**.
Each row identifies the source function, loop ordinal, recurrence-column
ordinal, logical type, and one of three outcomes:

- `selected` means the compiler replaced the aggregate recurrence with
  homogeneous scalar or tail-vector components;
- `preserved` means the authored whole value remains the right representation,
  including native fragments and untouched banks; and
- `rejected` means component accesses attempted a decomposition but could not
  form one valid boundary representation.

Summary reports retain the three outcome counts. Detailed reports add the
source and component shapes plus a stable reason such as
`static_component_accesses`, `whole_value_use`,
`non_static_component_access`, or `inconsistent_component_access`:

```text
Source boundary projections
  selected=1 preserved=0 rejected=0
  update_vector_bank scf.for[0] loop_state[0]: loop-vector-bank selected vector<4x4xf32> -> 4 x vector<4xf32> reason=static_component_accesses
```

The operation and state ordinals identify the compiled source structure; they
are not source locations and may change after an arbitrary source edit. The
[vector-bank guide](../guide/vectors-and-structured-compute.md#carry-logical-vector-banks-through-loops)
shows the source form that produces this decision.

Unavailable fields are omitted instead of rendered as zero. That distinction
matters: zero instructions is a measurement; no target inspector for that
metric is an absence of evidence.

Automation can request the same bounded view as deterministic JSON:

```shell
loom-compile-report show kernel.report.json --format=json \
  >kernel.view.json
```

The view is smaller and more stable for dashboards and agents than the complete
compiler report.

## Spot expensive math and scalar fallback

`show` and `suggest` prominently flag a source operation that creates more than
five operations during math legalization, target legalization, or selection to
Low. The same check covers scalar math, vector math, conversions, and other
source operations on every target using those stages. A scalar software recipe
can be expensive without scalarizing a vector; fast-math flags do not prove
that a compact implementation was selected.

A strict math operation may expand even when the selected target has a native
form under a relaxed floating-point contract. When target policy proves that an
explicit source permission selects that form, `loom-compile-report suggest`
aggregates repeated operations, names the exact flag to try, and asks the
author to validate numerical error and measured runtime. Detailed reports carry
the proof as `native_required_fastmath_flags`; its absence does not invite the
tool to infer ISA support from a target name or operation mnemonic.
Summary reports retain the number of such operations and direct the author to
details without guessing which permissions apply.

For example, a long scalar multiply recipe appears as:

```text
WARNING: multiply scalar.mulf: up to 163 Low operations per source operation via exact_binary32
```

The five-operation threshold is an investigation heuristic, not a compilation
limit. Summary reports retain the **largest single expansion**, so many cheap
operations cannot average away one expensive occurrence. Detailed reports name
the source function, operation, selected recipe or legalizer, and evidence row.
Summary legalization alarms request details when the source identity was not
retained. Explicit **Scalar lane expansion** feedback remains separate: even a
short scalarization can replace a useful vector path. Retained source warnings
remain available if compilation subsequently fails.

On AIE2P, `suggest` estimates the share of each linked function's code
used by scalar software products from their share of its static Low
operations. Above 4 KiB, a quarter of tile program memory,
`aie2p.software_products` cites the counts and encoded size in either report
mode. Instruction packing and register moves make the byte share approximate.
The finding explains when [native F32 products](../targets/xdna.md#f32-products-on-aie2p)
are possible and how to reuse the software sequence for strict results.

[Alignment findings](compile-report-queries.md#find-transfers-limited-by-alignment)
identify the address to check when alignment ruled out an otherwise eligible
vector transfer or a target used scalar accesses below its minimum vector
alignment. Both appear in `suggest` even below the five-operation threshold.

These counts describe operations emitted at one compiler stage, not final
hardware instructions or elapsed time. A source operation can appear at several
stages; adding those rows would double-count work. They also do not reconstruct
the cumulative cost of earlier rewrites or expansion inside a target driver.
Missing per-operation evidence is unavailable, not proof of cheap code. A
warning identifies a lowering to investigate for a compact, semantics-preserving
implementation; final instruction counts, registers, spills, and workload
measurements establish its actual cost. Changing numerical requirements is a
separate author decision, not an automatic response to the warning.

## Diagnose LDS bank conflicts

For an AMDGPU kernel using workgroup memory, capture a `details` report and run
`loom-compile-report show kernel.report.json`. The **Bank service** view connects
source loads and stores to the selected LDS instruction and its lane-service
model. Here, a report "packet" is one selected load/store instruction, such as
`ds_write_b128`. Static totals count each instruction site once, regardless
of how often its enclosing loop executes. Coverage divides those instructions
into three categories:

- **Exact** instructions have proven addresses and active lanes under a named
  model.
- **Unknown** instructions have a model, but an address, alignment, or
  participation proof is missing. Each source group names the missing proof.
- **Unmodeled** instructions have no model for the selected target, access width,
  and wave size. A missing model is not evidence of conflict-free access.

Model selection respects the function's execution width. Silicon-calibrated
models cover `ds_read_u16`, `ds_write_b16`, and b32/b64/b128 reads and writes on
gfx1100/gfx1151 in wave32 and wave64, and gfx942 in wave64. The gfx1100/gfx1151
models also cover the partial-register `ds_load_u16_d16` and
`ds_load_u16_d16_hi` reads in both wave sizes. Documented CDNA3 b128 wave64
models cover gfx940/gfx941. The gfx1250 wave32 model is explicitly an
unvalidated vendor software model. Other gfx11 processors, gfx1200/gfx1201,
unsupported wave modes, and other access widths report unmodeled coverage. A
shared bank count alone does not establish shared service rules.

Reads and writes can have different lane-service groups, and repeated reads
can broadcast. AMD's [LDS bank-conflict explanation](https://rocm.blogs.amd.com/software-tools-optimization/lds-bank-conflict/README.html)
describes the CDNA3 b128 groups; the
[ROCm programming guide](https://rocm-handbook.amd.com/_/downloads/amd-rocm-programming-guide/en/docs-7.2.3/pdf/)
describes identical-address broadcast. Wide-access analysis requires proven
alignment and an exact active-lane set. Fragment accesses use their compiled
lane/register layout, including repeated lane addresses.

A branch such as `lane / 16 == 1` can select sixteen lanes of a wave64
subgroup. When every entry into the memory operation comes from that branch,
and the branch itself executes with a full subgroup, the report evaluates its
complete comparison for every lane and wave. It also accounts for the false
branch's complementary mask. A b64 access by one quarter-wave occupies one
sixteen-lane service phase on gfx1100/gfx1151; inactive phases contribute zero
rounds. Substituting a full wave would count four occupied phases instead.

The active set must be nonempty and identical across waves for this proof.
Opaque predicates, additional varying guards, and loop entries with multiple
incoming edges retain unknown participation unless a separate uniform-execution
proof applies. Knowing only that `lane < 16` follows from a larger condition
is insufficient: an additional predicate may select fewer lanes. This affects
report coverage, not the generated kernel or its supported control flow.

Source accesses can combine workitem coordinates, subgroup-lane coordinates,
and subgroup-uniform offsets. The analysis uses native X-fastest workitem order,
resets `kernel.subgroup.lane.id` for each wave, and checks every wave in the
workgroup. A lane number is distinct from X when a wave spans multiple rows.
For example, on gfx1100/gfx1151, a b128 store at
`16*x + 512*y` is conflict-free for a `32×2` wave32 workgroup. Changing the shape
to `4×8` puts two rows in each write-service phase and doubles the required
rounds. A `12×8`
shape has different profiles across waves and reports
`address-wave-profiles-differ`; no single wave's profile represents it exactly.

Constant division, remainder, shift, and mask can also describe tiled
workitem or subgroup-lane coordinates. For example, the b128 store address
`144*(x/8) + 16*(x%8)` is conflict-free across a 128-thread wave32 workgroup
on gfx1100/gfx1151. Replacing `x` with `x+1` inside both digits doubles the
required rounds. An offset inside division changes lane grouping; it is not
just a common translation of the final addresses. These proofs require
nonnegative, nonwrapping arithmetic and constant divisors. Unproved varying
terms, runtime coordinate strides, and relationships lost across control-flow
arguments remain unknown.

The b64 models use contiguous 16-lane service groups on the qualified devices.
For example, a wave32 b64 access at `8*lane` needs two uncontended rounds.
Changing the lane stride to 128 bytes maps all sixteen lanes in each group to
the same two banks, requiring 32 rounds: 30 extra rounds per instruction.
Repeated reads of the same address still need only the uncontended rounds.

Halfword and word accesses use contiguous 32-lane service groups.
Halfword reads to either half of a bank word share a request; writes to disjoint
halves also combine. Distinct words mapping to the same bank still conflict.
The model reports `packet_bytes` separately from `bank_word_bytes` so a two-byte
access retains its subword identity.

Packed fragment loads can fill a register with separate low- and high-half
reads. Each instruction gets its own model and address proof. For example,
halfword reads at `2*(lane%16)` repeat eight bank words and need only two
uncontended rounds per instruction in wave64. Filling the other register half
does not change which LDS banks serve the read.

Subword placement matters even with a fixed lane layout. For example, two
16-halfword spans separated by 96 bytes are conflict-free at a four-byte-aligned
base. Moving the base by two bytes makes the spans touch distinct words of bank
zero. The report retains static offsets and dynamic divisibility, evaluates
compatible byte-base residues, and reports `address-base-residue-unproven` when
the possible placements have different phase profiles. Full-word translations
only rotate bank indices and need no enumeration.

Required and extra **service rounds** describe proven static instructions under
the reported model. They are not measured cycles, wall-clock time, or a predicted
speedup. Dynamic totals include only instructions with proven execution counts;
unresolved loop counts remain unknown. The model's provenance is separate from
the address proof: `exact` under an unvalidated model is still experimental.

Use `loom-compile-report suggest kernel.report.json` to find proven conflicting
groups, ordered by extra static service rounds. A finding names the source
buffer and instruction, compares required and uncontended service, and gives
the current bytes per lane. This order prioritizes structural layout
experiments; a rarely executed tail can rank above a frequently executed loop.
Runtime frequency and measured time determine which experiment matters most.

Findings also identify unknown and unmodeled accesses to the same buffer,
including other load and store forms. When the compiler records an LDS growth
limit, the finding states how much padding fits before the next modeled
residency drop, holding the launch and other resource counts fixed. Missing
growth limits remain unavailable. Unvalidated-model suggestions require
`--include-experimental`.

For example, 32 wide reads might require 2,048 service rounds versus 256
uncontended: an eightfold structural service requirement, with 1,792 extra
rounds. If the report also records 27,904 bytes of LDS and a residency drop at
32,769 bytes, there are 4,864 bytes of growth before that cliff. This supports
trying a padded row pitch while preserving the 16-byte instruction width and
updating both producer and consumer views. It does not establish a particular
pitch: the physical layout, every access direction, and alignment still need
qualification. Saving space in another staging buffer can also make room for
padding, so compare the combined footprint as well as each individual change.

Compare an authored pitch, padding, or lane-mapping change with
`loom-compile-report diff baseline.report.json candidate.report.json`. The diff
reports service changes and proof loss independently. A lower conflict count
accompanied by more unknown or unmodeled instructions does not demonstrate an
improvement. Evaluate both producer stores and consumer loads, then check
register pressure, LDS footprint, residency, and native execution time before
selecting the layout. Instruction scheduling can overlap service with other
work; it cannot remove a conflict within one LDS instruction.

For example, a gfx1151 recurrent kernel staged a 16-row key panel in
transposed order. With a 24-element BF16 pitch, neighboring lanes within a
half-wave stored eight features apart. Their addresses differed by 384 bytes,
placing sixteen distinct words in the same bank. Two changes reduced that
conflict to two rounds per store. They had different effects on the matrix reads.

| Layout of the transposed key | Modeled rounds per narrow store | Wide read sites with exact bank analysis | Feedback time |
| --- | ---: | ---: | ---: |
| Pitch 24, lanes advance across features | 16 | 48/48 | 5.27 ms |
| Pitch 17, same lane assignment | 2 | 32/48 | 5.74 ms |
| Pitch 24, lanes advance across token rows | 2 | 48/48 | 5.06 ms |

The shorter pitch kept the wide read instructions but lost the alignment
proof for sixteen sites. Reassigning the writers kept every wide read aligned
and also changed which global input addresses neighboring lanes fetched. The
times are medians of twenty interleaved 8,192-token replays. All three used
the same register and LDS allocations, produced identical output and state,
and executed the same matrix instructions. The store conflict identified
where to experiment. The read evidence and timing distinguished the layouts.

## Diff one controlled change

Capture the same root, configuration, target, and workload before and after one
source or compiler change, then compare them:

```shell
loom-compile-report diff \
  baseline.report.json \
  candidate.report.json
```

The default `exact` contract requires the recorded compilation identity to
match: schema, mode, artifact kind and format, backend, module, function,
target, specialization, configuration, workload, and entry set. A mismatch is
an error rather than a misleading delta. These fields do not fingerprint source
contents or the compiler binary; a reproducible experiment records those
identities alongside the reports.

```shell
loom-compile-report diff \
  baseline.report.json \
  candidate.report.json \
  --format=json \
  >candidate.diff.json
```

An intentional configuration sweep changes that identity, as can historical or
externally produced artifacts. `--force` can compare reports containing exactly
one compiled entry each:

```shell
loom-compile-report diff \
  historical-baseline.report.json \
  historical-candidate.report.json \
  --force
```

The forced view preserves both report and entry identities, lists every field
that violates the exact comparison contract, and labels the deltas as
observational rather than causal. Reports with more than one entry remain an
error because entry order is not a semantic pairing contract. Use the strict
default when the recorded context is held fixed. A
[per-instance schedule search](search-loop-schedules.md) uses `--force` to inspect
an intentional policy change while retaining the fixed source, compiler, numeric
contract, and workload. The tool exposes the mismatch; the experiment establishes
which variable changed.

Wave memory diffs group packet and strategy variants under the stable authored
source identity. A scalar-to-wide lowering therefore appears as removed and
added variants of one source even when the number of packets changes. The tool
does not invent one-to-one matches between ambiguous variants, and it retains
the complete before and after geometry so widening, lane dispersion, and
overlap can be evaluated together.

For a forced single-entry comparison, the explicit entry pair also aligns wave
memory sources whose function was renamed. Packet variants still require exact
semantic identity; the forced pair does not authorize guessed variant matches.

Native-layout diffs use the retained function and `source_low` row index as the
source-row identity. They compare normalized placement, movement, and factor
fields directly; recipe-key spelling is reported as a separate selection
change. If an edit shifts or removes the source row, the evidence appears as
removed and added instead of being paired heuristically with another operation.

Wait-reason diffs compare counter/reason groups independently of the aggregate
entry totals. A schedule change can therefore keep the same number of wait
actions while replacing full drains with partial waits or moving a dependency
between ordinary, loop-entry, and loop-carried reasons.

## Compare target specialization

Target comparison deliberately relaxes only the selected target specialization
fields while retaining the backend and target family:

```shell
loom-compile-report diff \
  gfx11-generic.report.json \
  gfx1151.report.json \
  --comparison=target
```

This answers how the same program and configuration change when specialized
within one target family. It does not make AMDGPU and SPIR-V reports comparable,
or allow different workloads and configuration bindings to masquerade as a
target delta.

## Choose an experiment

Suggestions interpret the applied source policies and the selected target's
report evidence:

```shell
loom-compile-report suggest kernel.report.json
```

The default shows one cited example per investigation and the number of
matches in the report. For example, spill traffic on 32 workers appears once,
with one worker's spill evidence and a count of 32. Each lowering stage shows
its largest per-operation expansion. A proposed change to a numerical contract
stays separate from one requiring different fast-math flags. In JSON,
`finding_count` counts displayed findings and `match_count` counts their
underlying matches. A match from a summary report can cover several source
operations. Different rules can also match the same operation.

```shell
loom-compile-report suggest kernel.report.json --expand lowering.reduce_expansion
loom-compile-report suggest kernel.report.json --expand all --format=json
```

Both commands use the captured report. Each expanded match carries its entry,
action, and original evidence paths and values. `--include-experimental`
controls eligibility independently of expansion.

Finding order and confidence describe static compiler evidence;
they do not rank runtime cost or optimization value. `status: available` means
the relevant interpreter is available. An empty finding list cannot establish
that the current execution shape is competitive.

Two GPU kernels with the same kinds of findings can have very different
cache traffic. Compare the grid dimensions and per-wave footprints, then
trace which operand adjacent workgroup IDs read. A measured example shows a
tenfold change in kernel time with the same wave accesses.
[Grid and wave query](compile-report-queries.md#compare-grid-shape-and-wave-accesses) ·
[Worked traversal example](agent-driven-kernel-development.md#a-token-major-input-with-three-consumers-per-key)

For a port, establish the reference's native instruction mix, performance on
the intended machine, and data reuse policy before acting on these findings.
Paneling, tile and batch sizes, prefill chunks, resident
operands, buffering, sharing, and complete-request traffic determine whether
the schedule is worth tuning. Each experiment also needs an absolute target,
the measured end-to-end gap, a bound on recoverable cost, and a rejection
condition. An unexplained large oracle gap stops local tuning; repeated small
wins over an inefficient baseline cannot qualify that architecture. For a novel
kernel, use compulsory bytes, useful operations, and matched primitive
measurements on the intended partition to set the first comparison. The
[agent authoring workflow](agent-driven-kernel-development.md#establish-the-oracle-and-data-reuse-policy)
owns this evidence and admission gate.

The tool receives no external oracle measurement or reuse policy, so it cannot
admit an optimization on the author's behalf. Its `guidance` field makes this
interpretation explicit in JSON and before findings in text, including results
with no findings or an unavailable provider. Once the experiment passes the
opportunity gate, recompile, retest, and measure it.

For an explicitly pipelined loop, `scf.compare_pipeline_depth` suggests comparing
a smaller depth while holding the unroll factor and workload fixed. It cites
the applied policy and available final registers, spill count, occupancy,
private memory, and code size for the matching compiled entry. The queue size
counts SSA values, which can occupy several physical registers or share storage;
it is not a physical register count. A single report establishes pipeline use
and final resource consumption. A matched compilation and runtime comparison
establishes the change in cost and performance.

On AIE2P, `aie2p.code_headroom`, `aie2p.bank_pressure`, and
`aie2p.local_memory_pressure` identify nearly full instruction memory, data
banks, and local memory extents. The evidence names the worker or physical
memory owner. Shared storage is counted once, including SRAM with no resident
worker. These findings guide packing and lifetime experiments; they do not
predict FIFO stalls or DMA overlap from static occupancy.

`aie2p.empty_loop_packets` identifies repeated hardware loops where at least
a quarter of the issue positions are empty and one loop entry executes at
least 64 empty packets. For example, 11 empty packets in a 26-packet body
repeated 256 times account for 2,816 empty packets each time control reaches
the loop. The default example has the largest such count per entry. Use the
function name and byte offset to inspect the dependencies, then measure how
often the loop runs on a worker that determines completion. Parallel tiles,
an infrequent branch, or mandatory latency can change the opportunity.

For authored pipelines, `--include-experimental` also checks external reads
into a FIFO freshly reserved in the copy's block. `pipeline.single_slot_ingress`
reports a one-slot FIFO when a single producer repeats that reservation and
reads at least 4 KiB across those visits per phase call. Four producers each
filling one record once do not satisfy the repetition test. Time the producer's
wait for credit before spending local memory on a second slot. Other FIFOs may
already carry the next input, or the consumer may release this one early.

On AMDGPU, `amdgpu.pipeline_copy_waits` identifies full global-load waits whose
native consumers are materialized branch-payload copies. Its cited
`outstanding_before` values count packets in each scheduled block rather than
the whole hardware counter. A zero local count can still represent a required
residual counter-epoch or control-flow hazard; it does not establish that the
wait is redundant.

Rejected vector-bank projections produce source experiments only when the
reason identifies a concrete rewrite:

- `vector.compare_static_bank_access` compares a statically unrolled or
  explicitly carried form when a small bounded component is selected
  dynamically;
- `vector.compare_uniform_bank_components` compares one component shape when
  the source mixes prefix ranks; and
- `vector.compare_componentwise_bank_state` compares a componentwise consumer
  when one use still requires the whole active bank.

Each suggestion asks the author to verify that projection became selected and
then compare registers, spills, occupancy, code size, compile time, and measured
runtime with the workload and schedule held fixed. Selection enables that
experiment; it does not establish a gain. Expected whole-value fragments,
untouched banks, very large decompositions, peer rejection, and generic
transport rejection remain visible in `show` without speculative advice.

Nested `scf.if` and `scf.for` normally appear as intact operations in the
reported producer/consumer schedule. A retained guarded partition instead
reports the same `scf.if` source position twice with `partition=guarded`, once
for its read closure and once for its ordered remainder. The read count includes
static load operations inside scheduled regions; it is not a count of dynamic
memory transactions. Independently pipelined inner loops have their own policy
rows. Their transformed bodies then participate in the enclosing loop's
schedule.

This source advice works across target families. When target-specific advice is
unavailable, the result retains its reason in `target_unavailable_reason` while
still showing source findings. A source helper's schedule remains inspectable
without assigning it an entry's resource costs unless the report supplies the
matching function identity.

Residency suggestions cite every required resource reduction with its units and
allocation scope. A joint suggestion appears only when the compiler retained
all limiting requirements for that next tier. No footprint-reduction suggestion
is produced at a fixed launch ceiling or when exact transition evidence is
missing.

The experimental AMDGPU fragment-packet finding requires exact wave geometry
for every cited scalar packet row. It reports per-lane width together with
cross-lane coverage, unique bytes, span, maximum gap, and maximum adjacent-lane
delta. Packet width is not treated as a monotonic objective: wider candidates
that worsen dispersion require a hardware timing win, rather than receiving a
recommendation merely because they reduce static packet count. When the same
packets coincide with target-created operand-bank materialization, the finding
leads with allocator placement and asks the reader to verify that the repairs
belong to those loads before changing the memory hierarchy.

```shell
loom-compile-report suggest kernel.report.json --format=json \
  >kernel.suggestions.json
```

Default findings require the provider's high-confidence evidence tier.
Exploratory policies and experiments derived from structurally exact but
hardware-unvalidated models are opted into explicitly:

```shell
loom-compile-report suggest kernel.report.json \
  --include-experimental
```

The output preserves the confidence class and evidence for every finding, so
automation can distinguish established static findings from exploratory ones.
High confidence does not imply a large or even positive runtime benefit.

## Follow one finding into details

Regenerate a detailed report when `show`, `diff`, or `suggest` identifies a
specific question whose answer needs row-level provenance:

```shell
loom-compile kernel.loom \
  --format=amdgpu-hsaco \
  --target=amdgpu:gfx1151 \
  --output=kernel.hsaco \
  --compile-report=details \
  --compile-report-output=kernel.details.json
```

For example, inspect the values live at a register-pressure peak:

```shell
jq '.pressure_origin_rows.rows[]? |
    {function, register_class, peak_block, peak_operation,
     origin, semantic_tag, live_units, live_values} |
    with_entries(select(.value != null))' kernel.details.json
```

Or group materialized spill evidence by source origin and semantic tag:

```shell
jq '[.spill_rows.rows[]?] |
    group_by(.origin + ":" + (.semantic_tag // ""))[] |
    {function: .[0].function,
     origin: .[0].origin,
     semantic_tag: .[0].semantic_tag,
     spill_count: length,
     bytes: (map(.byte_size) | add),
     stores: (map(.store_count) | add),
     reloads: (map(.reload_count) | add)}' kernel.details.json
```

The focused tool supplied the question; the JSON path retrieves its provenance.
This is materially different from scanning an undifferentiated disassembly and
trying to recover which source decision produced it.

Pressure, allocation, scheduling, wait, memory, target-capability, and IR-trace
queries are collected in [Query compile evidence](compile-report-queries.md)
instead of being repeated in every tool's help.

## Relate reports to benchmark results

`loom-benchmark` can retain the same compile-report tree beside timing
evidence. Debug and full artifact bundles write per-candidate report sidecars;
JSONL compile rows identify candidates so report, correctness, profile, and
benchmark events can be joined.

Timing answers whether a candidate changed performance. A report diff answers
which emitted or modeled compiler properties changed. Neither substitutes for
the other: lower register pressure without a timing improvement is useful
compiler evidence, not a performance claim.

The productive loop is:

1. establish a passing checked case and a representative benchmark;
2. capture a baseline score and compile report;
3. change one source, configuration, provider, pass, or target variable;
4. retest correctness and collect a candidate score;
5. diff comparable reports and inspect the timing interpretation;
6. use suggestions or detailed rows to choose the next experiment.

That loop preserves the path from source fact to compiler decision to native
artifact to measured behavior without making every ordinary compile dump every
intermediate.
