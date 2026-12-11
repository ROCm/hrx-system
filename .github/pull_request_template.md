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

Create the PR as a draft. Its title uses a top-level subsystem prefix such as
[Loom], [HAL], or [HRX] and describes the behavior or contract.

The description must stand on its own. A small correction may need only an
opening paragraph and brief evidence; remove sections that add no information.
An exploratory contribution should identify itself as a prototype and explain
what it demonstrates. Useful reference implementations are welcome even when
the submitted code will be reworked or replaced.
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

<!-- Give the decisive reproduction or workload and actual results. Keep test
detail brief; link larger evidence instead of pasting CI or local setup logs.
Performance claims need a baseline and relevant costs. Material untested cases
remain explicit. Generated claims need independent verification. -->

- [ ] Every commit in this sequence was validated independently with the applicable `dev.py` hooks and tests, including imported commits; validation did not rely on files from later commits.
- [ ] I checked the current diff and commit sequence against the description; they contain only the stated scope and any agreed dependencies.

## Reviewer Notes

<!-- Optional for larger changes: identify the highest-value boundaries and
commit ordering to inspect. If retained, this is the final section. -->
