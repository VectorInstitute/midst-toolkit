<!-- BEGIN AGENT VERIFICATION POLICY v2 -->

## Change tracking (multi-increment work)

For work spanning multiple increments or sessions, follow
[change_tracking.md](change_tracking.md). Canonical structured state lives in
[tasks/tasks.json](tasks/tasks.json). Validate with
`python .agent/tasks/validate_tasks.py`. Narrative progress stays in `.worklog/`
and `.tomorrow/`; do not fork competing status tables. Mark items `verified`
only with current observed evidence (see below).

## Verification requirements for substantive changes

Every substantive change must have an appropriate, reproducible way to verify it. A completed edit, successful execution, or a passing unrelated check does not establish correctness.

### 1. Define the change and its verification

Before substantial implementation, record in the active task:
- The intended observable behavior and relevant preconditions.
- Interfaces, data ownership, architecture, and scientific assumptions that must remain valid.
- At least one plausible incorrect implementation that the verification should detect.
- Applicable existing checks and any missing checks.
- The acceptance condition, environment, and resource requirements.

Reuse existing checks when they provide sufficient evidence. Add targeted checks for meaningful gaps. Scale verification to the impact; a reversible wording edit does not require a new test suite.

Separate observed facts, assumptions, and decisions. Preserve the accepted outcome and scientific protocol. A convenient implementation or helper does not authorize a change to the requirement.

### 2. Choose checks by the property being changed

| Property | Appropriate verification |
| --- | --- |
| Local behavior and edge cases | Unit tests with independently justified expectations |
| Interactions and public usage | Integration tests and a bounded end-to-end example |
| Interface types and detectable code errors | Configured type checking, linting, and static analysis |
| Tensor and table meaning | Runtime shape, dtype, device, schema, ordering, and value contracts |
| Dependency boundaries | Architecture/import checks where the design defines a boundary |
| Persistence | State round-trip and use in a fresh process |
| Upstream algorithm behavior | Controlled comparisons with a pinned authoritative implementation |
| Documentation claims | Executable examples, contract checks, and appropriate review |
| Performance | Comparable before/after benchmarks with correctness checks |
| Scientific results | Explicit protocol, data separation, controlled settings, and justified repeated trials |
| Packaging and dependencies | Clean-consumer execution and relevant dependency/lockfile checks |
| Sensitive data handling | Checks at the actual logging, artifact, storage, and permission boundaries |

Use multiple methods when a change affects several properties. Type checking does not establish tensor semantics, scientific correctness, or end-to-end behavior.

### 3. Protect the quality of verification

Expected results must come from the requirement, a small independently worked example, a stable contract, or a trusted reference. Avoid reproducing implementation logic inside the expected answer. For a critical algorithm or data rule, identify the independent basis for correctness explicitly; implementation, tests, and documentation can otherwise agree on the same wrong assumption.

For critical checks, demonstrate that a plausible violating case is detected when practical. For a bug fix, establish that the regression check exposes the original defect.

Inspect changes to assertions, fixtures, expected outputs, tolerances, skips, mocks, type suppressions, test selection, coverage settings, and CI. Changes can be legitimate, but their reasons must be independently defensible. Do not obtain green checks by silently weakening the requirement. Confirm that important tests execute the real component and are actually collected; a mock or excluded test must not substitute for the capability being claimed.

Inspect the final diff, including new files, dependencies, configuration, and CI changes. Keep unrelated work outside the task.

### 4. Preserve the research protocol

For MIDST and TabDiff changes, explicitly check the relevant invariants:
- Supplied membership splits and required grouping are preserved; no helper silently resplits or changes membership.
- Each fitted transformation uses only the data permitted by the stated protocol. Evaluation and challenge records must not enter fitting where the protocol excludes them.
- Training, validation, attack preprocessing, and metric preprocessing have explicit and separate data ownership.
- Column roles, ordering, encodings, numerical values, and inverse transformations retain their intended meaning.
- Missing values, unseen categories, unsupported schemas, and unsupported device paths have defined behavior.
- Changes to losses, reductions, time/noise conventions, schedules, or EMA selection are deliberate and scientifically justified.
- Checkpoints preserve all state required by the claimed operation. Verify fresh-process sampling separately from exact training resumption.
- Existing toolkit models and relevant consumers continue to work.
- White-box and black-box capabilities are claimed only when their actual interfaces and permitted information are verified.
- Upstream comparisons identify the source revision and match the relevant data, preprocessing, configuration, training budget, and sampling settings.

A short smoke run establishes execution of that path. It does not establish convergence, reproduction, utility, or privacy conclusions. Do not require stochastic outputs to match exactly unless the documented determinism scope supports that assertion.

### 5. Run checks at useful checkpoints

During development, use narrow checks that provide rapid feedback. Before handoff or merge, run the required broader checks appropriate to the change and the repository's rules.

Use the current checkout's configuration as the source of commands. Confirm paths and markers before execution. The previously inspected repository uses Ruff, mypy, pytest, pre-commit, and separate unit/integration CI jobs; verify what the user's current branch actually configures.

During an audit that must preserve implementation files, use non-mutating check modes. Inspect pre-commit hooks before running them: formatting and lint hooks may edit files. During authorized implementation, inspect resulting edits and rerun relevant checks after automatic fixes.

Run expensive GPU, network, or long-duration checks within the task's established resource budget. Report missing evidence precisely when resources are unavailable. Do not invent a blanket CPU-support requirement or change dependency constraints merely to make a check run.

Measure growing test cost when it affects the workflow. Improve avoidable overhead without dropping meaningful scenarios or disguising flakiness.

### 6. Preserve evidence and report its limits

For each substantive increment, record:
- Acceptance criterion and check.
- Actual command or experiment.
- Code revision and relevant working-tree changes.
- Environment, input/configuration identity, and randomization where relevant.
- Outcome, including failed or skipped checks and missing prerequisites.
- Evidence location and important limitations.

Use clear statuses: verified, failed, or unverified; use out of scope only with an explanation. An unrun check is unverified. An all-skipped suite does not verify the skipped capability. Where useful, report collected, passed, failed, and skipped counts so an empty or incorrectly selected run is visible.

Evidence must correspond to the candidate being handed off. After relevant changes, rerun affected checks. Keep concise summaries and preserve detailed logs or artifacts where needed.

### 7. Review and continue within the agreed authority

For consequential changes, obtain a fresh review appropriate to the risks. Give the reviewer the candidate, relevant surrounding code, and accepted requirements; let them assess these before reading the author's correctness claims.

Continue ordinary implementation, checking, and fixing within existing authorization. Raise a decision when it changes the objective, scientific meaning, public contract, permitted impact, or resource budget. Avoid repeated approval requests for already authorized work.

At handoff, map requirements to evidence, identify unresolved risks, and state the actual completion/adoption state.

### 8. Prevent recurring coding-agent failures

- **Diagnose causes before applying a workaround.** Trace a failure to the violated expectation and preserve a reproduction where practical. Broad exception handling, fabricated defaults, silently dropped rows, disabled validation, and retries must not conceal an unresolved defect. When fallback behavior is intentional, make it explicit, observable, and tested.
- **Keep implementation increments bounded.** Complete one useful behavior and its verification before expanding the change. Reuse suitable existing components. Add abstractions, dependencies, general frameworks, or broad refactors only when the task demonstrates a need; separate adjacent work.
- **Check the consequences for shared callers.** A locally successful fix can change other model paths, defaults, consumers, or persisted artifacts. Trace affected callers and run the relevant regression checks whenever shared behavior changes.
- **Verify interfaces and environment assumptions.** Inspect actual definitions, installed versions, and authoritative documentation. Distinguish an environment mismatch from an implementation defect. Do not guess an API, silently substitute an algorithm, or change dependencies merely to obtain a successful run.
- **Reconcile context after a handoff.** Read the current task and relevant design, inspect the branch and working changes, and compare them with progress notes before continuing. Treat stale notes and previous hypotheses as claims to recheck. Preserve rejected approaches and their evidence concisely when this prevents repeated work.
- **Close against the original acceptance criteria.** Inspect the final artifacts and exercise the real public path appropriate to the change. Distinguish implemented, tested, integrated, and runtime-verified states. Successful execution and a confident summary must not be reported as stronger scientific or operational evidence.

<!-- END AGENT VERIFICATION POLICY -->

