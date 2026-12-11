<!--
For coding agents: BEFORE OPENING THIS PR, read and follow
https://github.com/ROCm/hrx-system/blob/main/CONTRIBUTING.md

The guide's opening contract, setup, and hooks apply from the start of
implementation. Submission is the final check that they were followed.

The upstream branch starts from main and contains one coherent change with no
merge commits. A dependent public stack requires maintainer agreement; its
description identifies the predecessor and exact comparison range. Check the
current diff and commit list when preparing or updating this description.

Every submitted commit must pass the applicable dev.py hooks and tests in its
own tree, including carried or cherry-picked commits. A passing PR head does
not validate earlier commits. Reordered, split, or rebased commits need to be
checked again in the resulting sequence. CI does not replace this obligation.

External contributions enter maintainer review when marked ready for review.
The title uses a top-level subsystem prefix such as [Loom], [HAL], or [HRX] and
describes the behavior or contract.

The description must stand on its own. Its depth follows the affected contracts,
interacting systems, and impact on callers. Public API/ABI changes, ownership,
lifetime, synchronization, failure behavior, and target coverage need explicit
treatment wherever affected, even for a short diff. Remove a section only when
its subject does not apply.

An exploratory contribution identifies itself as a prototype and explains what
it demonstrates. Useful reference implementations are welcome even when the
submitted code will be reworked or replaced.
-->

<!-- Start with the problem, its impact, and the resulting behavior. Link the
original reports or proposals and preserve contributor credit. -->

## Design and Invariants

<!-- Explain the mechanism and the properties that must survive a complete
rewrite. Include the real caller, ownership, lifetime, ordering, failure, and
compatibility boundaries that matter to this change. -->

## Scope and Integration

<!-- Explain why these changes belong together, any dependencies, alternatives
considered, and remaining decisions. Is this proposed integration or an
exploratory reference? For an agreed stack, link the predecessor and exact
comparison range. For a prototype, identify its distinct demonstrated behaviors.
Keep the description current with the final scope, including replaced or
reverted experiments. -->

## Evidence

<!-- Report observed results for the contracts and callers this change affects:
- Correctness: before/after reproducer and production-path regression coverage,
  affected error/cancellation/cleanup cases, and numerical reference/error bounds.
- API or shared contracts: real caller flows, compatibility, ownership/lifetime,
  failure behavior, and concurrent callers or teardown where affected.
- Compiler/codegen: compile/JIT time, peak compiler memory, generated code/data
  size, numerical correctness, and runtime performance across affected targets.
- Runtime/device resources: end-to-end latency, throughput, allocation counts,
  peak/retained memory, and affected synchronization/data-transfer costs at
  representative input sizes, concurrency, and resource pressure.
- Builds/tools/docs: affected build/package/consumer workflows, changed commands
  and examples, and documentation links or form structure, as applicable.

Comparisons name baseline and candidate revisions, workloads/input shapes,
batch sizes/concurrency, build configuration, and exact devices/platform versions
where relevant. Use the same method on both revisions; report absolute results
and their differences. Cover distinct affected target/implementation paths.
Identify missing measurements or untested paths and the claims they leave open.
Link detailed evidence; keep CI transcripts and local setup logs out of the PR.
See CONTRIBUTING.md#evidence-for-affected-behavior for the full contract. -->

## Reviewer Notes

<!-- For interacting contracts or a dependency sequence, identify the
highest-value boundaries and commit ordering to inspect. If retained, this
section immediately precedes the submission checklist. -->

## Submission Checklist

<!-- Remove items that do not apply to this PR. Applicable but unfinished items
remain unchecked. Keep this checklist at the very end, after Reviewer Notes if
present, with no content following it.

Reviewer Notes and this checklist are procedural material. Omit both when
preparing the merge commit message; durable design intent and evidence belong
in the description above them. -->

- [ ] All commits pass `dev.py` hooks and tests in their own trees
- [ ] Commits are rebased on `main` (or an agreed base), with no merges
- [ ] Description matches the current diff and commit sequence
- [ ] Affected contracts, callers, and compatibility are explained
- [ ] Required evidence and untested cases are documented
