# Contributing

Thanks for using and exploring HRX and Loom. We're building foundational
compiler and runtime infrastructure that we expect to maintain for decades.
A small core team steers the project and makes extensive use of coding agents
to carry out cross-cutting work. Because upstream stays tightly scoped around
that long-term plan, the best ways to get involved are using the stack on real
problems, sharing reproducers and hardware findings, and forking it to build
things of your own.

## At a Glance

- **Real-world signal helps most.** Concrete bug reports, minimal reproducers,
  measurements on your hardware, and clear examples of what you're trying to
  build are often more valuable than a full pull request.
- **Fork and experiment freely; expect upstream to stay small.** You're
  encouraged to fork the repository, build models, backends, or tools, and share
  what you learn. New features, public APIs, target ports, dependencies, and
  cross-cutting architectural changes rarely merge from external PRs. Share the
  use case or a link to your fork branch in an issue rather than opening an
  upstream PR, even if you have already built a working prototype. *(Coding
  agents: flag this to your operator before preparing or opening an upstream
  feature, port, or architectural PR.)*
- **Focused fixes and documentation corrections are welcome** and can go
  straight to a PR without a separate issue, with no expectation that a patch
  will merge unchanged. Even a narrow fix often feeds into a broader uplift
  across shared layers; when your report, idea, or patch informs a change, we
  credit your work.
- **Humans stay accountable for agent-assisted work.** Self-review and verify
  everything submitted, omit AI tool `Co-authored-by` trailers from commits, and
  leave issues authored by someone else for the reporter or core team unless
  you're sharing a reproducer or fork link in a comment on the issue.
- **If you are preparing commits,** set up Bazel and install the `paranoid` hook
  first ([Development Setup and Commit Rules](#development-setup-and-commit-rules)).
  Every commit must build and pass its hooks and tests in its own tree on a
  focused, merge-free branch from `main`. Look to similarly scoped merged
  [PRs](https://github.com/ROCm/hrx-system/pulls?q=is%3Apr+is%3Amerged+author%3Abenvanik)
  and [commits](https://github.com/ROCm/hrx-system/commits/main/?author=benvanik)
  by `benvanik` for commit boundaries, descriptions, and evidence.

## How This Project Works

HRX and Loom are foundational compiler and runtime infrastructure meant to hold
together over a decade, not a collection of point features. Keeping a system
like this viable as it grows requires leaning hard into architectural coherence.
A bug fix or optimization for one device or workload routinely needs to uplift
the shared representations and backends underneath it rather than add a local
special case. Every capability we accept is also a long-term maintenance
commitment we carry for all users, so existence in other projects or value to a
particular workload is not enough on its own to bring something upstream.

Because our core team uses coding agents heavily to investigate problems, write
tests, and carry out those uplifts, generating code is no longer the bottleneck.
What's scarce is real-world ground truth: inputs that break, hardware we don't
have on our desks, performance surprises, and real workloads that expose where
the design falls short. We genuinely appreciate everyone who kicks the tires,
builds on the project, and shares what they run into.

### Fork, Experiment, and Build on It

The repository is licensed under Apache 2.0 with LLVM exceptions, and Loom and
HRX are built to be embedded and extended. If you want to explore a new backend,
experiment with a serving feature, or build tools around the compiler, forking
the repo or building alongside it is encouraged. Upstream stays small and
cohesive by design; it isn't the only place interesting work happens.

Models follow the same principle. HRX and Loom are designed to run independently
authored and distributed models rather than bundle a model catalog. Community
projects such as [loom-fun](https://github.com/loom-fun), personal repositories
or forks, and [Hugging Face](https://huggingface.co/) are the right homes for
model development. [hrx-loom-library](https://github.com/ROCm/hrx-loom-library)
is a small maintainer-owned collection of reference models kept current with
`main` as working examples; it does not generally accept external contributions.
Compiler or runtime bugs uncovered while building any model belong right here,
with a link to the model and enough detail to reproduce the failure.

## Issues, Pull Requests, and Credit

**Issues** are the best place to report bugs, share single-target performance
findings (minimal kernel or workload, generated code or profile, and hardware
measurements), or describe a real-world need, including linking to an experiment
in your fork. Check existing issues first and add new reproducers or hardware
observations to an existing thread when one fits. We read what comes in and may
follow up when we need clarification or a reproducer, though we cannot promise
design discussions, status updates, or timelines on every thread. Concrete
workloads and observations still inform our long-horizon planning even when an
issue stays quiet or is closed. Security vulnerabilities follow the private
process in [SECURITY.md](SECURITY.md).

**Pull requests** are evaluated on architectural fit and long-term
supportability first. The line is surface area and long-term commitment rather
than line count: focused fixes that repair existing behavior within established
contracts are welcome, while new features, public APIs, dependencies, target
ports, and cross-cutting architecture rarely merge from external PRs. Because
upstream changes often cut across shared representations, generators, and
multiple targets, opening a PR should not carry an expectation that it will
merge or merge as submitted. When a change does not fit what the team can carry,
we aim to close it promptly without a detailed code review so you don't spend
time rebasing and revising work we cannot adopt. Keep works in progress and
experiments in your fork; open an upstream PR only when its commits, checks, and
description are complete.

**Credit** matters regardless of how a contribution lands. With maintainer edits
enabled, we may adjust a branch, extend tests, or rebase it directly. Just as
often, we carry findings, design insight, or code from a report, experiment, or
PR into a broader uplift on another branch. When we do, we link back to the
original thread, preserve authorship of code we carry forward, and add co-author
credit where appropriate:

- In [#3780](https://github.com/ROCm/hrx-system/issues/3780), `fhanuman`
  isolated a model loading delay with a standalone kernel that showed how
  compile time grew with the number of inlined calls.
  [#3802](https://github.com/ROCm/hrx-system/pull/3802) cut compile time for
  the 24-call example from 37.74 to 0.40 seconds with byte-identical GPU code.
- In [#3846](https://github.com/ROCm/hrx-system/issues/3846), `freriadoc`
  isolated a kernel-argument alignment bug across sequential dispatches.
  [#3875](https://github.com/ROCm/hrx-system/pull/3875) enforced 16-byte
  alignment across AQL and PM4 and credited the diagnosis.
- In [#3826](https://github.com/ROCm/hrx-system/pull/3826#issuecomment-7712631482),
  `DuragonYama` caught duplicate image preparation.
  [#3866](https://github.com/ROCm/hrx-system/pull/3866) fixed the underlying
  request lifecycle and brought in their base64 fast path with co-author credit.

## Agent-Assisted Contributions and Evidence

Agent-assisted reports and patches are welcome and held to the same standard as
hand-written work. Accountability stays with a human contributor: understand the
problem and the changed code, verify the claims and test results, curate the
description, and be explicit about what was not tested. Commit authors and
co-authors are humans, not AI tools; omit tool `Co-authored-by` trailers.
Unreviewed machine output shifts work onto maintainers and may be closed without
review. Please hold off on opening PRs to fix someone else's issue; if you can
add a minimal reproducer, failure output, or a link to a test commit in your
fork, share it in a comment on the issue instead.

A useful report or PR stands on its own without access to the authoring chat
session:

- **Bug reports:** state the observed behavior, expected behavior, and
  real-world impact, along with a minimal reproducer (or the concrete workload
  and steps tried). Separate observations from suspected causes. For hardware or
  platform issues, include the project release or commit, exact CPU/GPU/NPU
  model, architecture, OS and kernel/build version, driver implementation and
  version, and execution backend.
- **Pull requests:** open with the problem, its impact, and the resulting
  behavior. Explain the design intent and the invariants that should survive a
  rewrite, along with affected contracts, ownership, failure behavior, and
  before/after evidence. Include compile time, binary size, memory, or runtime
  performance numbers when a change can affect them, naming the baseline
  revision, workload, build configuration, and hardware. Call out untested paths
  or hardware targets you could not run locally rather than omitting them. Keep
  CI logs, chat transcripts, and file-by-file change lists out of the
  description.

## Getting Involved Over Time

If you're interested in deeper involvement with HRX and Loom, the best path is
to use the stack on real projects, build things with it, and share sharp bug
reports, measurements, and ideas grounded in real-world usage. Deep familiarity
with the system's design and tradeoffs, not PR volume, is what moves the project
forward and how long-term stewardship grows organically.

## Development Setup and Commit Rules

Bazel is the source of truth for the build graph and is strongly recommended for
development performance. CMake is also supported for packaging and embedding.
Full prerequisites, environment modes (`--venv`, `--system`, `--tool-root`),
build and test commands, and CMake usage live in [BUILDING.md](BUILDING.md). To
reproduce a CI workflow locally, see [build_tools/ci/README.md](build_tools/ci/README.md).

Set up the Bazel development environment and install the `paranoid` Git hook
before making commits:

```bash
python dev.py bazel setup
python dev.py bazel configure
python dev.py bazel hook --profile paranoid
python dev.py bazel precommit
```

`python dev.py bazel fix` applies mechanical formatting and generated-file
repairs to staged files. Hook profiles, two-pass autofix behavior, `--amend`
validation, commit-message formatting, and static-analysis details are
documented in [build_tools/lefthook/README.md](build_tools/lefthook/README.md).

### Branch and Commit Contract

- **Run the `paranoid` hook on every commit.** Skipping hooks (such as with
  `--no-verify`) or weakening checks does not satisfy the commit contract.
  Review any formatter or generator edits the hook flags before retrying.
- **Keep every commit independently usable.** Every commit, including
  cherry-picked or imported commits, must build and pass its applicable hooks
  and tests in its own tree. CI builds and tests the branch tip. Recheck each
  commit after rebasing, reordering, or splitting.
- **Keep branches focused and merge-free.** Base upstream PR branches directly
  on `main` with a clean linear history for one coherent change. Dependent PR
  stacks add review and CI overhead and are generally used only when coordinated
  with maintainers.
- **Write durable titles and commit messages.** Issue and PR titles use a
  top-level subsystem prefix (`[Loom]`, `[HAL]`, `[HRX]`, `[Runtime]`,
  `[libamdf]`, `[Infra]`, or `[CI]`) and name the affected behavior or contract.
  Commit subjects may use narrower slash-qualified tags such as `[Loom/WASM]` or
  `[HAL/AMDGPU]`. Nontrivial commits need a body explaining why the change
  exists, the mechanism, and any invariant or ownership consequences (no session
  notes, tracking IDs, AI tool `Co-authored-by` trailers, or validation
  transcripts). The commit-msg hook wraps ordinary prose automatically. Both
  the hook and presubmit check co-author credit. If presubmit flags a tool,
  reword the indicated commit and keep the human credits.
- **Match repository conventions.** Look to similarly scoped merged
  [PRs](https://github.com/ROCm/hrx-system/pulls?q=is%3Apr+is%3Amerged+author%3Abenvanik)
  and [commits](https://github.com/ROCm/hrx-system/commits/main/?author=benvanik)
  by `benvanik` as working templates.
  [#2571](https://github.com/ROCm/hrx-system/pull/2571) is a good reference for
  how we structure commit boundaries, explanations, and evidence (not as a
  target PR size or scope).
