# Step 05 of 06. Simplify tests and remove obsolete code

## Overall goal

Make Haymaker easier to change without losing confidence in execution,
reconciliation or recovery. A reader should be able to identify the behaviour
each test protects and the reason each exceptional code path exists. Prefer
fewer, clearer tests when they establish the same guarantees. Preserve the
agreed separation between desired exposure, contract selection and physical
accounting.

## Assignment and limits

Carry out only step 05. Use linked briefs as context. Implement a focused
cleanup after the
[independent review](step-04-independent-architecture-and-correctness-review.md).
Check the current branch, worktree and applicable instructions. Read the
terminology reference, recovery guidance and relevant test helpers. Use
[step 02](step-02-futures-selection-and-rolling-refactor.md) and
[step 03](step-03-execution-fixes-after-rolling-refactor.md) for the agreed
behaviour. Use the review findings supplied with this task when available.
Recheck them on the current checkout. If a report is unavailable, inspect
the current evidence yourself.

Explain the intended scope before editing. Work on the execution, rolling,
selection, stitching and recovery code and tests affected by these changes.
Keep observable behaviour, public interfaces, supported persisted data and
unrelated work intact. Leave unresolved safety failures visible. Report them
separately and avoid cleanup that depends on an undecided fix. Do not change
retry policy, redesign persistence, introduce dependencies or expand into
unrelated subsystems. Follow the repository exclusions. Stay offline. Do not
commit, push, run migrations or access live services.

## Required work

### Review tests by the behaviour they protect

Start with a focused baseline. For each overlapping group identify the
observable guarantee, the smallest realistic setup and the most useful
assertions. Classify tests as keep, combine, extend, replace or delete.
Act on the findings. Avoid adding a permanent inventory or a numerical
test-count target.

- Remove coverage of deleted features, obsolete interfaces and implementation
  details that can change without altering supported behaviour. Preserve
  a regression when the same risk still exists behind another interface.
- Replace repetitive combinations with representative cases where they
  exercise the same branch and consequence. Retain distinct paths for partial
  fills, actual outages, incomplete history and persistence boundaries when
  the differences matter.
- Test pure calculations directly. Use real Book and Controller fixtures for
  ownership, lifecycle and recovery. Prefer the existing runtime helpers and
  independent offline broker over hand-built mock state. Do not make a broker
  fixture derive its expected answer from the production code under test.
- Check assumptions against the installed `ib_insync` wrapper or relevant
  recorded observations. Read the log guidance before inspecting logs.
  Preserve the observed sequence of executions and status, including BAG
  legs that follow aggregate completion. Remove unsupported permutations
  that merely generate hypothetical failures. Absence from a short log sample
  alone is insufficient reason to remove a safety check.
- Follow consequential state transitions through the next legitimate action.
  For instance, a successful sync after optional take-profit rejection should
  be followed by a close or a roll. After reset inspect all submissions,
  including cancelled orders. After adjusting selector parameters compare
  the actual stitched dates. After withdrawal of a target check what rolls.
  Do not turn every small unit test into a full lifecycle simulation.

Preserve the distinction between an audit record and working exposure, a
rejection and a confirmed cancellation, a target and a holding, and order
completion and fee settlement. Verify that newer decisions, actual fills
and restart evidence survive simplification. Maintain independent checks
of per-contract broker positions even when series totals agree.

### Simplify production code where the evidence supports it

Look for code made redundant by the refactor before changing working paths.
Review these specific candidates against their current callers.

1. Remove remaining target transfer or obsolete scheduling machinery already
   superseded by specification targets, position discovery and selector rules.
   Preserve execution of pending rolls and the user-managed behaviour.
2. Inspect repeated calculation of execution totals, execution gaps and
   commission completeness. Reuse an existing local result when it describes
   the same evidence in the same operation. Retain checks across mutations,
   callback boundaries and broker reads. Avoid caches of mutable Trade fields.
3. Check whether `_transfer_terms()` still resolves adjusted trailing
   instructions twice, during capture and replacement. Validate any required
   conversion before cancelling protection. Check how resumed operations
   obtain their terms before removing a later call.
4. Review old `ProtectionTerms.decode()` checkpoints containing an `order`
   and `capture()` fallbacks for missing `exit_options`. Trace real writers,
   supported cutover inputs, converted orders, fixtures and restart contracts.
   An older checkpoint format and a valid current order lacking saved inputs
   are different cases. Remove a reader and its dedicated tests only if the
   evidence shows that supported data cannot require them. If uncertain,
   retain the path and say what evidence is missing.

Keep any candidate whose removal would weaken supported behaviour.
Distinguish a format used by
deployed `dev` data from a temporary format introduced on an unreleased
branch. Do not inspect production databases without separate authorization.
Prefer a direct deletion or a short local calculation over a new abstraction.
Update affected developer guidance and public examples where necessary.

## Verification and report

Run the relevant tests before and after each meaningful group of changes.
Check the applicable project-wide offline suite, type checks, formatting
and documentation checks in accordance with repository instructions.
Compare broker submissions, final positions, persisted outcomes and recovery
behaviour where relevant. Support efficiency claims with measurements.
Do not weaken assertions, change expected results or hide failures to reduce
the suite.

Report the main changes and checks. For each removed or combined group state
which guarantee survives and where, or why that guarantee is obsolete.
Explain every production deletion, compatibility decision and remaining
uncertainty. Include any unresolved policy questions and documentation gaps
for [step 06](step-06-review-documentation-and-terminology.md). Give test
counts as context only.
