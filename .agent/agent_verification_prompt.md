# Opus 5.5 — update agent instructions and audit the TabDiff integration

Run this prompt in a fresh repository-connected session. It is self-contained: the exact verification policy to merge is included below.

---

Work on the actual repository at:

/h/behnzaman/midst-toolkit

Target instruction file:

/h/behnzaman/midst-toolkit/.agent/AGENT.md

Existing TabDiff directory:

/h/behnzaman/midst-toolkit/src/midst_toolkit/models/tabdiff/

Official upstream reference:

https://github.com/MinkaiXu/TabDiff

The task has two authorized parts:
A. Update the existing AGENT.md by merging the supplied verification policy.
B. Independently audit those instructions and the existing TabDiff integration.

You may edit .agent/AGENT.md for part A. Keep model implementation, tests, configuration, dependencies, CI, other instruction files, and other tracked content unchanged during the audit. Bounded checks may create ordinary temporary artifacts. Do not implement audit fixes, commit, merge, or launch large experiments.

Use the current checkout, including relevant uncommitted changes, as the review target. Public main may differ from this working branch. Do not replace the user's checkout with public code.

## A. Merge the verification policy

1. Confirm the repository and instruction-file paths. Record branch, revision, and relevant working changes.
2. Read AGENT.md completely and inspect any higher-level project instructions that apply.
3. Merge the policy below into the existing document. Preserve useful project-specific instructions, domain constraints, references, and unrelated edits. Reconcile overlapping verification sections to produce one clear policy.
4. If a prior marked verification block exists, update it once. Avoid duplicate sections when the prompt is rerun.
5. Keep scientific or project decisions intact unless the requested verification policy directly requires a clarification. Flag substantive unresolved conflicts.
6. Inspect the resulting diff. Confirm the edit changed only the intended instruction file, while preserving pre-existing unrelated work.
7. Establish how the active coding tool loads .agent/AGENT.md. Inspect actual imports, references, and configuration. Do not assume this custom path loads automatically. Report a loading gap and recommend a precise fix; do not edit another file without task authorization.
8. If the target file is unavailable, state that the merge was not performed. Continue the assessment that available evidence supports.

Do not pause for approval to make the instruction update explicitly requested here.

### Verification policy to merge

~~~markdown
<!-- BEGIN AGENT VERIFICATION POLICY v1 -->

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

Expected results must come from the requirement, a small independently worked example, a stable contract, or a trusted reference. Avoid reproducing implementation logic inside the expected answer.

For critical checks, demonstrate that a plausible violating case is detected when practical. For a bug fix, establish that the regression check exposes the original defect.

Inspect changes to assertions, fixtures, expected outputs, tolerances, skips, mocks, type suppressions, test selection, coverage settings, and CI. Changes can be legitimate, but their reasons must be independently defensible. Do not obtain green checks by silently weakening the requirement.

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

Use clear statuses: verified, failed, or unverified; use out of scope only with an explanation. An unrun check is unverified. An all-skipped suite does not verify the skipped capability.

Evidence must correspond to the candidate being handed off. After relevant changes, rerun affected checks. Keep concise summaries and preserve detailed logs or artifacts where needed.

### 7. Review and continue within the agreed authority

For consequential changes, obtain a fresh review appropriate to the risks. Give the reviewer the candidate, relevant surrounding code, and accepted requirements; let them assess these before reading the author's correctness claims.

Continue ordinary implementation, checking, and fixing within existing authorization. Raise a decision when it changes the objective, scientific meaning, public contract, permitted impact, or resource budget. Avoid repeated approval requests for already authorized work.

At handoff, map requirements to evidence, identify unresolved risks, and state the actual completion/adoption state.

<!-- END AGENT VERIFICATION POLICY -->
~~~

## B. Audit the instructions and existing integration

Act as a Python engineer and ML privacy researcher. Establish your own assessment before relying on the implementation author's summary.

Treat the updated instructions as a policy to evaluate, not proof that the prescribed checks exist or pass. Challenge unnecessary ceremony, contradictions, inaccurate commands, and unsupported claims.

### 1. Establish scope and actual capabilities

Identify whether TabDiff support is partial or complete by tracing the code. Separate training, inference checkpoint loading, exact training resumption, sampling, evaluation, black-box attacks, and white-box feature extraction.

Use any supplied comparison base. If no base is supplied, assess the current tree and distinguish existing defects from defects introduced by a particular change; do not invent a change attribution.

Identify supported schemas, datasets, devices, dependencies, and documented limitations. Inspect the relevant project design and task scope. Do not require an optional, unclaimed capability merely to complete a checklist.

### 2. Inspect actual interfaces and conventions

Trace:
- src/midst_toolkit/models/tabdiff/
- Relevant existing implementations under models/tabsyn/ and models/clavaddpm/
- Configuration, data_processing, evaluation, attacks, and shared utilities
- Training, synthesis, and consumer examples
- Unit and integration tests and their fixtures
- README, CONTRIBUTING, dependency files, check scripts, pre-commit, and CI

Follow symbols and consumers beyond this starting list. Describe the real public path rather than inventing a uniform model abstraction.

Inspect official upstream construction, data conversion, loss, schedules, trainer, EMA, checkpoint state, and sampler when needed. Record the exact upstream revision and distinguish intentional adaptations from unexplained differences.

### 3. Verify the high-risk scientific contracts

Prioritize:
- Preservation of supplied membership splits and required grouping.
- Exact ownership of each fitted transform and exclusion of prohibited evaluation information.
- Column roles, ordering, tensor shapes/dtypes/devices, category mappings, and inverse transforms.
- Numerical and categorical loss components, reduction, weighting, time/noise conventions, and schedule behavior.
- Correctly paired model and schedule state, including explicit EMA selection.
- A checkpoint that a fresh process can actually load and use.
- A defined short-run checkpoint path.
- Sampling row count, schema, valid categories, numerical validity, and intended consumer compatibility.
- Explicit failure behavior for unsupported cases.
- Defined model-specific white-box outputs when white-box support is claimed.
- Continued operation of existing toolkit paths.

Distinguish implementation correctness from protocol choices requiring a domain decision. Do not silently change the scientific question to match a convenient helper.

### 4. Evaluate the verification system itself

For every substantive behavior or change under review, identify:
- The intended property.
- A plausible wrong implementation.
- The check that should detect it.
- An independent basis for the expected result.
- Existing coverage and the missing evidence.

Assess unit tests, integration tests, types, static analysis, runtime contracts, architecture rules, fresh-process tests, upstream comparisons, executable examples, and performance/scientific experiments where relevant.

Look for:
- Expected answers derived from the same implementation.
- Mocks that bypass the integration being claimed.
- In-memory reloads that hide missing state.
- Test discovery or selection that omits the changed behavior.
- New skips, weakened assertions, widened tolerances, suppressions, or disabled checks.
- Unrelated configuration/dependency changes.
- Claims based only on a smoke run.
- Reported checks that were not run on the reviewed candidate.

Use multiple checks for different properties. Do not equate type correctness with scientific correctness.

### 5. Run bounded, non-mutating checks

Inspect the current environment and configured commands first. Reuse the available environment; do not rewrite dependency constraints to make a check run.

The earlier public snapshot used commands of the following forms. Confirm them against this checkout before selecting the relevant ones:

- uv run ruff check <relevant paths>
- uv run ruff format --check <relevant paths>
- uv run sh ./run_mypy.sh
- uv run pytest -m "not integration_test" --log-cli-level=WARNING
- uv run pytest -m "integration_test" --log-cli-level=WARNING

Select appropriate existing tests and fixtures rather than automatically running every expensive suite. Do not run an auto-fixing pre-commit invocation against implementation files during this audit.

For exact training resumption, inspect optimizer, scheduler, RNG, counters, and any other state required by the claimed contract. Do not conflate this with restoring enough state to sample.

If a missing GPU, fixture, checkpoint, dependency, credential, or compute budget prevents verification, state exactly what remains unverified. Continue other useful checks. Do not claim any code has been tested merely because it was inspected.

### 6. Assess the agent workflow in this repository

Check whether AGENT.md:
- Makes each substantive change verifiable through appropriate mechanisms.
- Uses accurate paths and commands.
- Separates project rules, task state, and durable knowledge.
- Encourages sufficient exploration and explicit acceptance criteria.
- Preserves normal autonomy within agreed scope.
- Requires justified scientific and public-interface decisions.
- Defines useful checkpoints and complete handoffs.
- Distinguishes written instructions from configured enforcement.
- Provides appropriate independent review and runtime evidence.
- Keeps test cost, resource usage, and recovery proportionate.
- Adapts service-oriented lessons to this research toolkit.

Use official Anthropic sources for mechanism-specific questions when needed:
- https://code.claude.com/docs/en/best-practices
- https://code.claude.com/docs/en/memory
- https://code.claude.com/docs/en/hooks
- https://www.anthropic.com/research/demystifying-evals-for-ai-agents
- https://www.anthropic.com/research/building-c-compiler

## Required output

1. Instruction update:
   - Whether the merge happened.
   - Exact file changed and concise summary.
   - Any overlap/conflict handled.
   - Whether and how the active agent loads the file.
   - Confirmation of the source-edit scope, separate from pre-existing changes.

2. Overall assessment:
   State what exists, what works based on evidence, and what cannot yet be concluded.

3. Prioritized findings:
   For each substantive issue provide:
   - Category: instruction defect, implementation defect, design gap, or verification gap.
   - Severity and confidence.
   - File and line references.
   - Concrete trigger or scenario.
   - Consequence and relevant requirement.
   - Reproduction or available evidence.
   - Smallest appropriate remedy.

   Keep hypotheses separate from confirmed defects. Do not manufacture findings to fill a quota.

4. Requirements-to-evidence matrix:
   Requirement | Property checked | Method/command | Actual result | Status | Remaining gap

   Use verified, failed, unverified, or out of scope with an explanation. Include skipped checks explicitly.

5. Verification-integrity assessment:
   Explain whether the tests and check configuration could appear green while the important behavior is wrong. Identify the most valuable missing discriminating checks.

6. Prioritized plan:
   Give the next increments, affected components, acceptance checks, dependencies, and material domain decisions. Propose architecture or CI machinery only when it addresses a demonstrated risk.

7. Evidence appendix:
   Record candidate revision, relevant working-tree state, environment, upstream revision, actual commands, outcomes, skips, and artifacts.

Finish with the first three concrete actions. Keep implementation fixes as recommendations during this audit.

