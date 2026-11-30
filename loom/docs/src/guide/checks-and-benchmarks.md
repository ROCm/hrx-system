# Checks and benchmarks

**Example files:** [`loom/docs/examples/guide/checks-and-benchmarks/`](https://github.com/ROCm/hrx-system/tree/main/loom/docs/examples/guide/checks-and-benchmarks)

Loom correctness records are programs, not runner metadata. A `check.case`
constructs values, selects deterministic samples, invokes kernels or reference
oracles, and states expectations in the same linked symbol graph as the code it
tests. A `check.scenario` runs one unchanged subject through independent target
and oracle profiles over a finite, deterministic trial domain. A
`check.benchmark` names a slice of either proven workload rather than recreating
setup in a second harness.

In this chapter, you will learn:

- how one case expands into deterministic concrete samples;
- how tensors cross from host-side materialization into kernel buffer bindings;
- where expected values and comparison policy belong;
- how one scenario compares independent target and oracle realizations;
- why requirements, configuration, and case parameters are different domains;
  and
- how benchmark records preserve workload identity while tools own timing
  policy.

## A case is an isolated SSA program

[`check.case`](../reference/dialects/check/ops/case.md) owns one isolated region
terminated by [`check.return`](../reference/dialects/check/ops/return.md). Values
inside the region flow through five semantic stages:

1. **Requirements** decide whether the environment can execute the case.
2. **Parameters** expand the case into concrete samples.
3. **Value sources** materialize inputs, outputs, fixtures, and expected values.
4. **Invocations** call an oracle provider or launch one or more kernels.
5. **Expectations** compare resulting values or require structured runtime
   events.

The stages are an ownership model, not mandatory source blocks. Ordinary SSA
dependencies determine the actual order. A case may launch several kernels,
feed one output into another launch, compare several results, and write failure
artifacts without moving that schedule into host test code.

`public` makes a case visible to test discovery:

```loom
check.case public @decode_tail_case {
  // Requirements, samples, values, work, and expectations.
  check.return
}
```

Cases and benchmark records are test-only symbols. They may live beside the
code they exercise during authoring or move into a separate test module when a
library boundary benefits from that separation.

## Start with one self-contained program

Co-locating a private kernel, its reproducing case, and its benchmark record is
one of Loom's fastest authoring loops. One `.loom` file can be formatted, run,
and measured directly without creating a build graph or translating a failure
into a second harness language. A bug report can carry the exact source,
deterministic inputs, expected result, and workload identity as one portable
program. Agents can change the implementation and immediately rerun the same
evidence.

That shape remains valid as long as it remains readable. Check symbols do not
change the production kernel contract, and deployment packaging can omit them
with `loom-link --strip-check`.

## Split when the library boundary becomes clearer

The example for this chapter places a small production kernel in one
module:

**Source:** [`loom/docs/examples/guide/checks-and-benchmarks/kernel.loom`](https://github.com/ROCm/hrx-system/blob/main/loom/docs/examples/guide/checks-and-benchmarks/kernel.loom)

```loom title="kernel.loom"
--8<-- "examples/guide/checks-and-benchmarks/kernel.loom"
```

Its test module declares the exact dependency, constructs a deterministic seed
sweep, launches the kernel, and compares the mutated output tensor:

**Source:** [`loom/docs/examples/guide/checks-and-benchmarks/tests.loom`](https://github.com/ROCm/hrx-system/blob/main/loom/docs/examples/guide/checks-and-benchmarks/tests.loom)

```loom title="tests.loom"
--8<-- "examples/guide/checks-and-benchmarks/tests.loom"
```

The [`kernel.decl`](kernels-and-launch.md#declare-and-launch-the-complete-contract)
is part of the test module's source contract. Supplying the production library
can satisfy that declaration; it cannot make an undeclared launch valid. The
test module therefore owns correctness and benchmark declarations independently
while the production module remains free of check records.

This is a scalable library shape: `motif/` and `kernel/` packages publish
reusable modules, while their sibling `test/` packages own grouped test
modules, cases, and benchmark records. The public Bazel `loom_test` rule merges
its `srcs`, retains all tests and benchmarks they own, and links the definitions
they reach through `deps`. Tests and benchmarks declared by dependencies are
not part of the resulting test module. `loom-test` executes each selected
case sample once for correctness. The test then runs each benchmark through
`loom-benchmark` with one measured iteration and no warmup repetitions;
full performance measurement remains an explicit benchmark workflow.

## Parameters define the sample space

Parameter operations produce ordinary scalar SSA values and a deterministic
sample plan:

| Operation | Sample domain |
| --- | --- |
| [`check.param.choice`](../reference/dialects/check/ops/param-choice.md) | An explicit set of integer or index values. |
| [`check.param.range`](../reference/dialects/check/ops/param-range.md) | A linear or power-of-two sampling of a closed interval. |
| [`check.param.seed`](../reference/dialects/check/ops/param-seed.md) | A fixed count of deterministic random-generator seeds. |

Several parameter operations form a Cartesian sample space. The planner assigns
stable ordinals in source order, and runners may select one ordinal or apply an
explicit maximum when the full product is not the intended evidence.

The optional `name` is the stable key used by benchmark assignments and
structured reports:

```loom
%row_count = check.param.choice values([17, 64, 193]) name("row_count") : index
%seed = check.param.seed base(1000) count(4) name("seed") : i64
```

Parameter values are runtime case inputs. They do not create compiled artifact
versions. A `config.decl` instead states a value fixed for one specialization;
a command-line timing flag states measurement policy. Keeping these domains
separate allows one compiled candidate to run many case samples and lets the
same named workload be measured under several policies.

## Materialize reproducible values in source

Value-source operations make a case self-contained:

| Source | Intended use |
| --- | --- |
| [`check.literal`](../reference/dialects/check/ops/literal.md) | One typed scalar reproducer or expected value. |
| [`check.generate.fill`](../reference/dialects/check/ops/generate-fill.md) | A tensor or scalar filled with a static payload. |
| [`check.generate.iota`](../reference/dialects/check/ops/generate-iota.md) | Deterministic arithmetic sequences, optionally periodic. |
| [`check.generate.random.uniform`](../reference/dialects/check/ops/generate-random-uniform.md) | Seeded values over a static numeric interval. |
| [`check.file.read.npy`](../reference/dialects/check/ops/file-read-npy.md) | A typed external fixture whose exact bytes matter. |

Generators accept dynamic tensor dimensions from case parameters:

```loom
%input = check.generate.iota offset(1.0) step(1.0) : tensor<[%row_count]xf32>
%output = check.generate.fill value(0.0) : tensor<[%row_count]xf32>
```

A check `tensor` is a typed materialized value. Passing it to a kernel buffer
argument binds its storage for that launch; writes through an output binding are
visible to later invocations and expectations in the case. The tensor retains
shape and element type for planning and comparison while the kernel continues
to receive the opaque `buffer` ABI it declared.

[`check.tensor.view`](../reference/dialects/check/ops/tensor-view.md) creates a
typed alias over a byte subspan when several logical bindings intentionally
share one fixture. Alias that is not part of the production workload should not
be manufactured merely to reduce test allocation.

Random generation is reproducible because the seed is explicit SSA input. In
the checked copy case, `%input` and `%expected` use the same sampled seed and
therefore materialize the same values. A failed sample report carries that seed
assignment directly; no hidden process RNG state is needed to reproduce it.

## Load command parameters from an original checkpoint

A command scenario can load its weights directly from GGUF files inside its
`check.trial` body:

```loom
%weights = check.parameter.bank root(0) sources(["model.gguf"]) policy("weights.loom") : tensor<264xi8>
```

The target command supplies the reflected parameter layout. `root` selects its
parameter-root ordinal, and the byte tensor must exactly match that root's
required extent. It is not an ordinary launch-argument ordinal. Ordered shards
belong in the same `sources` array. The explicit `policy` provides the existing
`prepare_weight` function, which selects preserved checkpoint bytes or declares
preparation commands. Preparation command roots must be exported by that policy
source. Missing files, tensors, policies and incompatible extents fail setup.

The shared runtime loader places and prepares tensors in memory; it creates no
repacked checkpoint or NPY weight bank. Target and oracle values are loaded into
independent allocations. Loading, preparation and the copy into the selected
value pool finish before invocation, warmup or measurement. Alignment gaps are
initialized to zero. Setup temporarily needs one extra reflected root plus
preparation workspace; each retained input-ring realization still owns its own
bank. Function, pipeline and non-trial inputs do not supply this resolver.

## Make the oracle and comparison policy explicit

Expected values can be generated directly, read from a fixture, produced by an
earlier launch, or returned by a configured
[`check.oracle.call`](../reference/dialects/check/ops/oracle-call.md) provider.
The oracle operation names its provider, callee contract, inputs, result types,
and provider-specific attributes. The runner or embedding supplies the
provider implementation; unavailable providers are planning failures unless a
case requirement deliberately excludes that environment.

The expectation operation records what equality means:

| Expectation | Contract |
| --- | --- |
| [`check.expect.equal`](../reference/dialects/check/ops/expect-equal.md) | Typed value equality. |
| [`check.expect.bitwise`](../reference/dialects/check/ops/expect-bitwise.md) | Exact payload-bit identity. |
| [`check.expect.approximate`](../reference/dialects/check/ops/expect-approximate.md) | Independently typed floating-point comparison with explicit absolute tolerance, relative tolerance, and NaN policy. |
| [`check.expect.close.signed`](../reference/dialects/check/ops/expect-close-signed.md) | Independently typed signed integer comparison with an exact maximum distance. |
| [`check.expect.close.unsigned`](../reference/dialects/check/ops/expect-close-unsigned.md) | Independently typed unsigned integer comparison with an exact maximum distance. |
| [`check.expect.shape`](../reference/dialects/check/ops/expect-shape.md) | Exact static and dynamic dimensions. |
| [`check.expect.event`](../reference/dialects/check/ops/expect-event.md) | A provider-specific structured runtime event such as a sanitizer report. |

Tolerance belongs in source because it is part of the operation's numeric
contract. A benchmark or CI invocation may select a case, but it must not make a
failing result pass by changing comparison thresholds out of band.

Error and fatal device events fail every executed sample without an authored
event expectation. Use `check.expect.event` only when successful execution is
supposed to emit a structured event and the case must validate its payload.
Such expectations require a positive count; additional or unmatched error
events and event-capture overflow still fail the sample.

[`check.file.write.npy`](../reference/dialects/check/ops/file-write-npy.md) can
capture an actual value always or only on failure. This is an evidence output,
not the oracle: checked source still states how success is decided.

```loom
check.file.write.npy value(%output) path("nested/actual.npy") mode(always) : tensor<1024xf32>
```

`loom-test module.loom --file-output-root=artifacts` writes that value to
`artifacts/nested/actual.npy`, creating missing parent directories. The output
root is required only when a write is performed, so a passing case with only
`mode(on_failure)` writes needs no root. The test tool never chooses an implicit
output location. The benchmark tool applies the same authored-path rules while
retaining its per-run and artifact-bundle output defaults.

Each performed write publishes buffered bytes before the case completes. A
write or publication failure fails the case; publication does not promise
durability across a system crash. Authored output paths are relative, use `/`
separators, and contain no `..` components. Absolute, drive-qualified, empty,
`-`, and embedded-NUL paths are rejected. These are lexical rules rather than
a symbolic-link sandbox.

Relative `check.file.read.npy` paths resolve beside the primary source or
bytecode module. Stdin input resolves them from the working directory, and
absolute fixture paths are accepted. Reads are independent of
`--file-output-root`, so a later invocation names a previously exported file
through its own module-relative path.

## A scenario compares independent executions

[`check.scenario`](../reference/dialects/check/ops/scenario.md) describes a
finite differential campaign around one or more ordinary Loom subjects. Each
[`check.trial`](../reference/dialects/check/ops/trial.md) owns a runtime recipe
and ends in exactly one action. [`check.compare`](../reference/dialects/check/ops/compare.md)
executes the named subject through the target and oracle profiles, while
[`check.invoke`](../reference/dialects/check/ops/invoke.md) executes only the
target.

`check.compare<@subject>` compiles the same semantic subject through both
profiles. When the executable target and semantic oracle need different Loom
subjects, `check.compare<@target, @target_oracle>` names them in execution
order: the first subject produces `actual` observations and the second produces
`expected` observations. Both subjects receive independent realizations of the
same authored arguments and must satisfy their corresponding result signature.

This scenario varies a deterministic word, calls the same resultless function
in both profiles, and checks the complete mutable state. The linked production
module supplies the function definition:

```loom
func.decl @advance(%state: buffer, %word: i64)

check.scenario public @advance_sweep {
  check.trial[32](%trial: index, %entropy: check.entropy) {
    %input_entropy = check.entropy.fork %entropy name("input") : check.entropy
    %word = check.entropy.read %input_entropy[%trial] : check.entropy -> i64
    %state = check.generate.iota offset(0.0) step(0.25) : tensor<64xf32>
    check.compare<@advance>(%state, %word) : (tensor<64xf32>, i64) -> () {
      check.expect.approximate actual(%state) expected(%state) atol(1.0e-6) rtol(1.0e-5) nan(same) : tensor<64xf32>, tensor<64xf32>
      check.file.write.npy value(%state) path("state.npy") : tensor<64xf32>
    }
  }
  check.return
}
```

The write captures a failed trial's completed state from both executions.
For trial 7, `--file-output-root=artifacts` produces:

```text
artifacts/scenario-advance_sweep/configuration-0/trial-0-7/actual/state.npy
artifacts/scenario-advance_sweep/configuration-0/trial-0-7/expected/state.npy
```

`trial-0-7` identifies trial domain 0 and its ordinal 7. Configuration ordinals
distinguish `configure[...]` realizations. The scenario component percent-encodes
bytes other than lowercase ASCII letters, digits, `_`, and `-`, preserving
distinct names on case-insensitive filesystems. A fresh output root separates
campaigns; repeating a coordinate in the same root replaces its files.

Writes in the comparison region observe values after both subjects complete
and all expectations are evaluated. A captured value such as `%state` saves
both realizations. An `actual(...)` or `expected(...)` result binding saves only
its own side, including its runtime shape. Capture-enabled correctness checks
execute one trial at a time and write each selected value directly to its file,
without retaining completed trial payloads. Ordinary checks keep their normal
batching. Benchmark captures occur only in the separate correctness phase,
outside the timed repetitions.
`mode(always)` saves passing trials too. Runtime execution errors that prevent
completed observations do not produce a capture. Capturing a returned value
does not replace its required paired expectation.

Built-in `check.generate.*` operations cover compact synthetic data. An
authored [`check.generate`](../reference/dialects/check/ops/generate.md) call
can instead run an ordinary function as an ordered step in the trial recipe.
It returns scalar values directly and may initialize shaped storage passed as
an argument:

```loom
func.decl @make_advance_trial(%trial: index, %entropy_word: i64, %state: buffer) -> (i64)

check.scenario public @authored_advance_sweep {
  check.trial[32](%trial: index, %entropy: check.entropy) {
    %input_entropy = check.entropy.fork %entropy name("input") : check.entropy
    %entropy_word = check.entropy.read %input_entropy[%trial] : check.entropy -> i64
    %state = check.generate.fill value(0.0) : tensor<64xf32>
    %word = check.generate<@make_advance_trial>(%trial, %entropy_word, %state) : (index, i64, tensor<64xf32>) -> (i64)
    check.compare<@advance>(%state, %word) : (tensor<64xf32>, i64) -> () {
      check.expect.approximate actual(%state) expected(%state) atol(1.0e-6) rtol(1.0e-5) nan(same) : tensor<64xf32>, tensor<64xf32>
    }
  }
  check.return
}
```

The generator runs after product preparation, so its results cannot specialize
the subject. A comparison executes it independently for the target and oracle
value graphs. A scenario benchmark executes it once per target replica before
the product enters its timing loop.

The trial ordinal and entropy identity are stable parts of the trial. Named
[`check.entropy.fork`](../reference/dialects/check/ops/entropy-fork.md)
operations split independent generator streams, and explicit
[`check.entropy.read`](../reference/dialects/check/ops/entropy-read.md)
ordinals make every value independent of traversal and batching order. A
failure report carries the scenario, configuration ordinal, trial declaration,
trial ordinal, and root entropy needed to reconstruct the same recipe.

Target and oracle products are prepared before any trial-local value exists.
For a comparison, the trial recipe then materializes twice. Both realizations
have the same scalar values and alias topology, while every mutable allocation
is independent. When a subject returns values, the `actual` and `expected`
result groups spell its return signature beside the values used by the checks.
Captured values such as `%state` select the corresponding target or oracle
realization inside an expectation. Returned buffer references compare by
allocation-relative identity; tensors and views compare their contents
according to the chosen expectation.

An optional configuration domain sits outside the runtime trials:

```loom
kernel.decl @configured_kernel(%configuration: index) launch()

check.scenario @configured configure[4](%configuration: index, %configuration_entropy: check.entropy) {
  check.trial[16](%trial: index, %trial_entropy: check.entropy) {
    check.invoke<@configured_kernel>[%configuration]() : [index]() -> ()
  }
  check.return
}
```

Values in square brackets are compile-visible kernel workloads or
command/pipeline specialization values. Values in parentheses are runtime
arguments. Each configuration prepares its product before the nested trials
materialize, so a runtime input cannot silently specialize the target or
oracle. Functions, kernels, command programs, and pipelines share this verified
action shape. The selected execution profile determines which subject kinds it
can prepare. The standard VM profile prepares functions; the standard HAL
profile prepares kernels and resultless ordinary functions. Their differential
intersection is therefore a resultless function today, while VM-to-VM and
other profiles with result transport can compare explicit return values.

`check.invoke` keeps target-only execution first class. Its result types remain
explicit even though no result SSA values escape the terminal action. A
scenario benchmark uses this same target-only interpretation after staging its
inputs: oracle execution, comparison, and output readback stay outside the
measured path.

## Requirements explain unavailable evidence

[`check.requires`](../reference/dialects/check/ops/requires.md) names a provider
capability needed to execute the case. An unmet requirement skips the case with
a structured reason. [`check.skip_if`](../reference/dialects/check/ops/skip_if.md)
names an exceptional environment predicate that makes execution invalid or
unrepresentative.

Requirements do not specialize the program and a skip is not a pass. Target
requirements on function or kernel providers decide whether an implementation
is valid during compilation. Check requirements decide whether this environment
can produce the requested runtime evidence. Reports keep skipped, passed,
failed, and unplannable samples distinct.

Use positive requirements for the normal capability contract. `skip_if` is for
exceptional conditions such as a fixture exceeding available device memory,
not as a growing architecture allowlist.

AMDGPU cases can require a target using the same processor and target-ID
feature syntax as compiled artifacts:

```loom
check.requires<hal.amdgpu.target> {target = "gfx11-generic"}
```

The predicate accepts every device that satisfies that target, including both
RDNA3 and RDNA3.5 for `gfx11-generic`. An exact selector such as `gfx1100`
requires that processor; `gfx942:xnack-` also constrains its feature mode.
A case that accepts any of several targets can list their selectors in one
requirement:

```loom
check.requires<hal.amdgpu.target> {targets = ["gfx12-generic", "gfx1250"]}
```

Each entry uses the same selector grammar as `target`, and the list has OR
semantics. The AMDGPU requirement provider validates every selector before
device access and admits the case when the selected device satisfies any one of
them. Because the selector strings remain opaque provider data on the generic
`check.requires` operation, a compiler built without AMDGPU support can still
load and selectively link the containing library. If such a runner selects the
case, it skips it with `provider_not_registered`.
A valid incompatible target reports `target_mismatch` before case compilation.
An unknown target or malformed attribute fails the check. The
`hal.amdgpu.descriptor_set` provider remains available when a case specifically
requires one ISA descriptor set. Both correctness and benchmark runners honor
these requirements.

## A benchmark names proven work

[`check.benchmark`](../reference/dialects/check/ops/benchmark.md) requires an
explicit symbol name, references one case, and optionally binds named parameters:

```loom
check.benchmark<@copy_i32_case> @copy_i32_sweep

check.benchmark<@copy_i32_case> @copy_i32_seed_1002 {seed = 1002}
```

The symbol is the record's identity through linking, reports, and selection by
`--benchmark` or `--compare`. It is distinct from the referenced case's name.
The first record selects the case's complete seed sweep. The second names one
representative sample. Both reuse its value generation, kernel launch,
expectation, and correctness contract. Several benchmark names that resolve to
the same case assignments identify the same physical work item and can be
deduplicated by the benchmark planner.

The record does not mark a timer region or encode warmup, duration, batching,
profiling, cache reuse, or target selection. The benchmark tool chooses whether
to measure the complete case end to end or a prepared dispatch-completion
schedule, and it records that policy with the result. Correctness runs before
timing; a failed sample produces failure evidence instead of a score.

This division keeps source workload identity stable. One benchmark record can
be compared across targets, sanitizer configurations, compiler versions, and
measurement policies without cloning the program or silently changing its
inputs.

## Keep every failure in its owning domain

| Symptom | Contract to inspect |
| --- | --- |
| A case unexpectedly has thousands of samples | Parameter generators formed a larger Cartesian product than intended. |
| A benchmark assignment is ignored or rejected | The parameter lacks the matching stable `name` or the value is outside its domain. |
| A kernel symbol exists in a library but the launch is unresolved | The test module omitted the exact `kernel.decl`. |
| Expected random values cannot be reproduced | Seed state was hidden outside the check program. |
| A floating-point result passes one harness and fails another | Tolerance or NaN policy was not owned by the checked source. |
| A target-specific case appears green elsewhere | An unmet requirement was counted as a pass instead of a structured skip. |
| A benchmark has a number but correctness failed | The harness timed work without enforcing the case gate. |

[Test correctness](../workflows/test-correctness.md) gives the concise
`loom-test` commands for case and sample selection, devices, sanitizers,
and structured reports. [Benchmark checked work](../workflows/benchmark.md)
covers dry-run planning, end-to-end and dispatch-completion measurement,
interleaved comparisons, profiling, and artifact bundles.

Continue with [Command programs](command-programs.md): the same kernel launches
and typed resources can become a reusable model subgraph while checks continue
to exercise the program through its public schedule.
