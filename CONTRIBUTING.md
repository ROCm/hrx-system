# Contributing

[Set up the development tools](#development-tooling) and install the `dev.py`
`paranoid` hook before making commits. Every commit, including imported commits,
must build and pass the applicable hooks and tests in its own tree. Validate the
resulting sequence again after rebasing, reordering, or splitting it; a green PR
head does not prove usable history. See the
[commit contract](#keep-each-commit-usable).

Start with a real caller or reproducer and the [invariants that must survive a
rewrite](#make-the-design-understandable). Relevant
[commits](https://github.com/ROCm/hrx-system/commits/main/?author=benvanik) and
[PRs](https://github.com/ROCm/hrx-system/pulls?q=is%3Apr+author%3Abenvanik) by
`benvanik` are this project's working templates: match their scope, descriptions,
[commit boundaries](#scope-changes-around-contracts), and tests as appropriate
for your change. Each upstream branch is [focused, based on `main`, and free of
merge commits](#scope-changes-around-contracts). Study
[#2571](https://github.com/ROCm/hrx-system/pull/2571)
for a coherent integration and [#3692](https://github.com/ROCm/hrx-system/pull/3692)
for a prototype used as a reference across multiple integrations;
[more examples](#examples-worth-reading) explain useful commit boundaries.

Focused reports and experiments are welcome. [Maintainers own integration
decisions](#how-pull-requests-are-integrated) and may rework or replace submitted
implementations while preserving credit. Before creating or updating a PR, read
and follow the [PR template](.github/pull_request_template.md). When supplying a
body through `gh` or the API, apply the template explicitly; it is not inserted
automatically. A useful contribution need not land as submitted. Most
[models live outside HRX repositories](#where-models-belong); hrx-loom-library is
a maintained reference collection, not a general model contribution destination.

## Development Tooling

This repository uses Bazel as the source of truth for build graph structure and
uses CMake for package/install-test workflows. `dev.py` is the blessed command
router for local development. It selects a structural build lane, prepares the
tool environment, and delegates real work to Bazel, CMake, Lefthook, Git, and
project-local scripts.

### Build Lanes

Bazel/source graph lane:

```bash
python dev.py bazel setup
python dev.py bazel hook --profile paranoid
python dev.py bazel precommit
```

CMake/package lane:

```bash
python dev.py cmake setup
python dev.py cmake hook --profile paranoid
python dev.py cmake precommit --profile paranoid
```

The build lane is part of the command structure instead of a global flag. That
keeps hooks and agent runs unambiguous: a Bazel hook runs Bazel-lane checks, and
a CMake hook runs CMake-lane checks.

### Tool Modes

Standalone checkouts normally use the default repo-local tool environment:

```bash
python dev.py bazel setup --venv
```

Embedding or superproject workflows can use system tools without writing into
the submodule:

```bash
python dev.py bazel setup --system
```

Superprojects can also keep a managed tool environment outside this checkout:

```bash
python dev.py bazel setup --tool-root ../.tools/iree-x
```

The same modes work for the CMake lane. `--dry-run` prints the exact command
plan without executing it.

### Manual Build Commands

Use the lane command names when you want to run Bazel or CMake work directly:

```bash
python dev.py bazel configure
python dev.py bazel build
python dev.py bazel test
```

or:

```bash
python dev.py cmake configure
python dev.py cmake build
python dev.py cmake test
```

With no explicit targets, the Bazel build and test commands cover
`//runtime/...` and `//libhrx/...`. In the CMake lane, positional build
arguments are target names, so `python dev.py cmake build hrx` maps to
`cmake --build ... --target hrx`. The first CMake configure uses `build/cmake`
unless `--cmake-build-dir` or `IREE_CMAKE_BUILD_DIR` selects another tree, and
the selected tree is recorded for later CMake wrapper invocations. Source-build
and embedding configuration options are documented in [Building](BUILDING.md).
To reproduce a workflow failure with its compiler, features, and test resources,
see [Reproducing CI Jobs](build_tools/ci/README.md).

### Before Commit

Use `precommit` for the current local change set:

```bash
python dev.py bazel precommit
```

or:

```bash
python dev.py cmake precommit --profile paranoid
```

With no input option, `precommit` checks staged, unstaged, and untracked files.
Use `--base <git-ref>` to check the branch diff from the merge base through
`HEAD` plus local changes. Use `--staged` when you explicitly want staged files
only. `--amend` checks the exact amended candidate by comparing the index with
`HEAD^`; that mode is always non-mutating. Use `--profile default`, `--profile
paranoid`, or `--profile ci` to select the check profile for one manual run. The
Bazel lane defaults to `paranoid` for precommit. The CMake lane defaults to
`default`; select `paranoid` or `ci` to add affected project CMake/CTest checks.

Use the fix command when you want mechanical repairs:

```bash
python dev.py bazel fix
```

or:

```bash
python dev.py cmake fix
```

`fix` applies staged formatting/generated-file repairs and stages only files
owned by those fixers. `presubmit` is non-mutating and runs the full-tree
CI-shaped check.

### Git Hook

Install the hook for the lane you want Git commits to check:

```bash
python dev.py bazel hook --profile paranoid
```

or:

```bash
python dev.py cmake hook --profile paranoid
```

The hook treats the Git index as the ordinary commit boundary. Test-bearing
profiles first apply fixups to staged existing files and generated outputs
derived from selected inputs. If the index changes, the attempt stops before
tests and prints every changed staged path. Review `git diff --cached` and retry
the same commit; the repaired candidate then receives read-only hygiene, tests,
and static analysis. Lefthook's `fail_on_changes` check remains an independent
guard against committing hook mutations without review.

A candidate file that also has unstaged changes is an incoherent formatter
input: the index contains one version while whole-file tools see another. The
hook stops with the exact paths. Running `python dev.py <lane> fix` before
selecting hunks, then staging the intended hunks again, keeps the commit narrow
without letting a formatter stage the rest of the file.

Git's pre-commit event does not identify an amend operation. Explicit
`python dev.py <lane> precommit --amend` validates the index against `HEAD^`
without granting mutation authority to files inherited from `HEAD`.
Lane-specific hook policy is stored in ignored `lefthook-local.yml`. Re-run
`python dev.py <lane> hook --profile <profile>` to change the profile used by
Git commits.

### Verification

Core developer-tool tests:

```bash
bazel test --config=presubmit //build_tools/bazel:configure_test //build_tools/devtools:cli_test //build_tools/devtools:command_plan_test //build_tools/devtools:setup_test
```

Smoke test for the command router and checked-in wrappers:

```bash
python build_tools/devtools/cli_smoke_test.py
```

The smoke test runs one direct command, one checked-in wrapper per build-system
lane, and one CI command against the live repository. All commands are dry runs,
and the harness verifies that repository and ignored local configuration state
remain unchanged.

More detail on profiles and hook internals lives in
`build_tools/lefthook/README.md`.

## Development Process

### Start with the Need

A bug report explains the observed behavior, the expected behavior, and how
someone else can reproduce or investigate the difference. A small input, exact
command, relevant error, and tested revision are often more useful than a large
patch. When a small reproducer is unavailable, the original workload and a clear
account of what was observed still help. Separate observations from suspected
causes and explain the impact on the caller.

Environment details should identify the project release or commit and, where
relevant, the model repository and revision, exact CPU/GPU/NPU or other
accelerator models, machine architecture, operating system and distribution
version, kernel or OS build, device driver implementation and version, and
execution backend. Build configuration and memory capacity can also matter.
Hardware and platform reports need that specificity; documentation and other
hardware-independent reports need only the details that help explain the issue.

A feature proposal starts with a real caller or workload, the outcome it needs,
and what successful support would look like. Existing behavior, alternatives
already tried, and concrete constraints help us discuss the design before a
large implementation accumulates. Early discussion is particularly useful for
new public APIs, architecture, dependencies, tools, or supported platforms. An
experiment can help answer those questions without selecting the final design.

Each issue should have one focused problem or capability. Related reports can
link to each other while keeping their independent outcomes clear. Another
reproducer or correction concerning the same problem belongs on its existing
thread. Security vulnerabilities follow the private reporting process in
[SECURITY.md](SECURITY.md).

#### Where Models Belong

HRX and Loom are designed to run independently authored and distributed models;
bundling a model catalog is not part of the runtime. Most model development
belongs outside HRX repositories: community projects such as
[loom-fun](https://github.com/loom-fun), personal repositories and forks, and
[Hugging Face repositories](https://huggingface.co/) are all useful places to
develop and share models.

[hrx-loom-library](https://github.com/ROCm/hrx-loom-library) contains a small
maintainer-owned collection of reference models and components kept current with
`main`. It gives contributors and agents working examples of the current
interfaces and authoring approach; it does not generally accept contributions.
Compiler or runtime defects found while developing any model belong here, with
a link to the model and enough evidence to reproduce the problem independently.

### How Pull Requests Are Integrated

We treat a PR as a concrete proposal and a source of evidence. It may be amended
in place, reorganized into coherent commits, combined with other work, or
reimplemented across several PRs. Integration may address a wider family of
problems than the original example. A useful bug report remains useful even
when its proposed fix does not fit the system's ownership or performance model.

When maintainer edits are enabled, maintainers may push corrections, extend
tests, or rebase the contributor's branch. Code carried forward retains its
authorship; replacement work links the original report and credits the
discoveries, design, tests, and code it uses, including coauthor attribution
where appropriate. A rewrite is not a reason to lose that history.

External contributions enter maintainer review when marked ready for review.
Drafts can record work in progress, but are not in the external review queue.
Review readiness means the description, commit sequence, and supporting
evidence are complete enough to assess the proposal and its remaining decisions.
A passing CI run establishes tested behavior, not agreement on the design. The
author stays involved through review revisions and CI; maintainers decide when
the change is ready to integrate.

#### Experiments and Reference Implementations

A large prototype can be a valuable contribution. When its parts cannot stand
alone, one clearly identified prototype PR keeps its design intent, invariants,
and reproductions together. Describe the distinct behaviors demonstrated,
which assumptions remain untested, and which parts are experimental. This lets
us compare a sequence of smaller integrations with the original end-to-end
result instead of losing the goal while restructuring the implementation.

We use two labels for PRs retained as references rather than queued for merge:

| Label | Role of the retained PR |
| --- | --- |
| `oracle` | A defect report and proposed repair informing an independent fix or substantial rework of existing behavior. |
| `proof-of-concept` | An exploratory capability or design informing a future implementation. |

These labels describe how the contribution is being used. Neither guarantees
that the submitted code is correct or that its design will be adopted. A fix
inside an unmerged experimental feature may remain part of that proof of
concept; independent defects in supported behavior still deserve their own
accounting. Size alone determines neither label nor suitability for integration.

Keeping a reference PR open makes its evidence discoverable; it is not a request
for indefinite rebasing or additional implementation without an agreed next
step. Once the useful findings are captured in issues or replacement work, the
original PR may close with those links. We also close proposals that are deferred,
outside the project's scope, or lack an actionable next step. New evidence or a
changed need can reopen the discussion. Closure does not erase the contribution
or imply that the original report was unimportant.

### Make the Design Understandable

A reviewer should be able to understand a nontrivial change without access to
the author's chat session. The opening paragraph explains the problem, its
impact, and the resulting behavior. The rest of the description develops what
the reviewer needs to assess the change:

- **Intent and invariants.** What must remain true if the implementation is
  rewritten completely? Describe real callers, ownership, lifetime, ordering,
  failure behavior, compatibility, and performance constraints where they matter.
- **Mechanism and scope.** Explain how the change fits the existing design, why
  its boundaries belong together, and which alternatives were rejected. Name
  dependencies and remaining decisions. An exploratory proposal should be
  recognizable as such.
- **Evidence.** Give a reproduction or representative workload and the observed
  before/after result. The [evidence guide](#evidence-for-affected-behavior)
  identifies the correctness, compatibility, resource, and performance evidence
  for each affected area. Material untested cases stay explicit.
- **Review surface.** When a change spans interacting contracts or a dependency
  sequence, a separate `Reviewer Notes` section points to the highest-value
  boundaries and commit ordering. It follows the design and evidence sections,
  immediately before the final `Submission Checklist`.

Reviewer Notes and the Submission Checklist are procedural material. Omit them
when preparing the merge commit message; durable design intent and evidence
belong in the description above them. Inapplicable checklist items may be
removed; applicable but unfinished items remain unchecked. The checklist is
always the final content of the PR description.

Description depth follows the complexity of the affected contracts, the number
of interacting systems, and the impact on their callers. Public API or ABI
changes, ownership and lifetime, synchronization, failure behavior, and target
coverage need explicit treatment wherever affected. A short diff can alter a
shared contract across many callers; line count does not determine review depth.
Sections whose subject is unaffected may be omitted.

CI transcripts, local setup problems, chat logs, and lists of every edited file
obscure the design. Relevant results belong in the description; detailed
reproductions and evidence can live in linked reports or artifacts.
The description follows the final change, including scope changes during review.
For an agreed stack, the review surface names the predecessor PR and exact
comparison range, updated when the branch changes. Commit counts alone are not
a stable review boundary. A prototype's description distinguishes its current
behavior from experiments that were replaced or reverted.

Issue and PR titles use a top-level subsystem prefix and name the behavior or
contract: `[Loom]`, `[HAL]`, `[HRX]`, `[Runtime]`, `[libamdf]`, `[Infra]`, or
`[CI]`. For example, `[HRX] Preserve stream usability after allocation failure`
is more useful than a generic feature or fix category. Loom PR titles use
`[Loom]`; narrower prefixes such as `[Loom/WASM]` belong in commit subjects.

AI-assisted contributions follow the same standard. Agents must read and follow
this guide before starting implementation, including setup, hooks, and the
per-commit validation requirement below. Before opening a PR, they must also
follow the repository's [PR template](.github/pull_request_template.md).
The contributor remains responsible for understanding the mechanism, checking
generated claims, running the reported verification, and explaining the design.
Agents can use this guide, the examples below, and nearby history on `main` to
learn the repository's conventions. A generated implementation or summary is a
starting point for that work, not evidence that it is complete.

#### Evidence for Affected Behavior

Evidence covers the contracts and callers the change can affect, including
effects outside the edited files. The affected areas determine what to report:

- **Correctness.** A before/after reproducer and regression coverage through the
  production path. Exercise affected boundary conditions, error handling,
  cancellation, and cleanup; numerical changes include comparison with an
  independent reference and the accepted error bounds.
- **Public APIs and shared contracts.** Real caller or consumer flows showing
  compatibility, ownership, lifetime, and failure behavior. Changes to shared
  state or synchronization include concurrent callers and teardown behavior.
- **Compiler and generated programs.** Compile or JIT time, peak compiler memory,
  generated code and immutable-data size, and the resulting program's correctness
  and runtime performance on representative affected targets.
- **Runtime and device resources.** End-to-end latency and throughput, allocation
  counts, peak and retained memory, and synchronization or data-transfer costs
  affected by the change. Workloads cover representative input sizes and
  concurrency, including resource pressure when that is part of the contract.
- **Builds, tools, and documentation.** The affected build, package, or consumer
  workflow; changed commands and examples; and documentation links or form
  structure, as applicable. State the observed result of those checks.

Comparisons identify baseline and candidate revisions, workload and input shapes,
batch sizes or concurrency, build configuration, and exact devices and platform
versions where relevant. Use the same workload and measurement method on both
revisions and report absolute results and their differences. Cover each distinct
affected target or implementation path with representative cases. Identify
untested paths and unavailable measurements, why they are missing, and which
claims remain unverified. Passing correctness tests does not establish unchanged
performance or resource use.

### Scope Changes Around Contracts

One PR normally carries a coherent workstream or a substantial part of one.
Commit boundaries separate its invariants. A refactor that establishes an
ownership boundary can precede a behavior change that consumes it; an unrelated
feature belongs in separate work.

Upstream PR branches start from `main` and carry a focused, merge-free commit
sequence. A fork's integration branch can combine work in progress; prepare the
upstream branch separately by selecting only the commits for its change. Updates
rebase onto `main` instead of bringing in the integration branch's history. The
authoring session has the context to establish these boundaries before review.
A dependent public stack requires maintainer agreement before opening it because
each layer adds review and CI cost.

A reported failure is one example of a contract under pressure. Investigate
neighboring callers, transitions, types, and targets that share it. A repair
should strengthen the owning representation or API rather than work around only
the reported input. Missing semantic families belong in shared machinery, with
a technical reason for any deliberately partial boundary.

New abstractions and public APIs need real callers. Trace what each component
knows and owns, including allocation, synchronization, failure, and cleanup.
External boundaries validate untrusted input; internal consumers use facts
established by their producers. Tests exercise the production contract instead
of adding production machinery that exists only to satisfy a test.

For substantial architecture or optimization work, establish a representative
workload, baseline, constraints, and a falsifiable success condition before
expanding the implementation. A bounded end-to-end experiment through the
hardest ownership boundary gives us evidence for the next design decision.
Passing isolated tests alone does not establish the value or completeness of a
replacement architecture.

### Keep Each Commit Usable

Every commit must build and pass its applicable `dev.py` hooks and tests on its
own before the PR is opened. A green PR head is insufficient when intermediate
commits are broken. CI generally qualifies the proposed head; it does not
establish that each earlier commit is usable. The contributor owns that check.
This keeps history useful for bisection, review, extraction, and rebasing,
including when an experimental implementation is integrated differently.

Carried, cherry-picked, and otherwise imported commits have the same obligation
in their new sequence. Prior acceptance or a passing branch tip is not evidence
that a carried commit passes here. Each check must run against that commit's
actual tree, without source, tests, or generated files from later commits.

Each commit tells one coherent design story and includes the declarations,
implementation, production integration, tests, and generated or build metadata
needed by that step. Boundaries follow invariants and dependencies, not file
counts, directories, or the end of an agent session. Completed foundations become
commits before dependent work builds on them. A large atomic change can be
coherent; independent changes do not become coherent by being generated together.

Commit subjects carry the subsystem prefix. The body explains why the change
exists, the mechanism, and the invariant or ownership consequence a future reader
will need. Session notes, private tracking identifiers, local validation
transcripts, and machine-specific setup details are not commit history. The
commit-message hook handles prose wrapping and checks the repository's formatting
rules.

Install the [Git hook](#git-hook) before making commits. The test-bearing
`paranoid` profile selects affected tests and static analysis as well as hygiene.
Review any formatter or generator edits before retrying a stopped commit.
Bypassing hooks or reducing checks to obtain a passing result does not satisfy
the commit contract. After rebasing, reordering, or splitting commits, validate
each resulting commit again; testing only the final combined tree can hide a
broken dependency. Required checks that could not run remain an explicit
qualification gap for review and CI.

#### Examples Worth Reading

- [#1380](https://github.com/ROCm/hrx-system/pull/1380) supplied a focused
  wrong-code report and repair. [#1377](https://github.com/ROCm/hrx-system/pull/1377)
  fixed the broader allocation invariant and was checked against that reproducer.
  The report improved Loom even though its submitted patch was superseded.
- [#2571](https://github.com/ROCm/hrx-system/pull/2571) explains a coherent public
  compiler boundary, its ABI and ownership consequences, measured costs, and
  review surface. Its commits separate the public API, producer repairs,
  integration, and cleanup.
- [This geometry commit](https://github.com/ROCm/hrx-system/commit/00e883ae073ef9d89ba06d6b1ee08502cc9b731e)
  establishes distinct mapping and backing contracts while preserving behavior.
  The larger [#2583](https://github.com/ROCm/hrx-system/pull/2583) uses that
  foundation in a sequence of independently understandable storage and serving
  changes. It is an example of coherent large work, not a target PR size.
- [#3692](https://github.com/ROCm/hrx-system/pull/3692) retains a portable serving
  prototype and the compiler/runtime repairs discovered while making it work.
  Its commit history and end-to-end behavior provide a reference for extraction
  into separate integrations, including
  [#3705](https://github.com/ROCm/hrx-system/pull/3705) and
  [#3708](https://github.com/ROCm/hrx-system/pull/3708).
