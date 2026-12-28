# Step 04 of 06. Independently review architecture and correctness

## Overall goal

Determine whether Haymaker can pursue the user's desired exposure safely
through ordinary trading, early entry, rolling, rejection, disconnect and
restart. Contract selection must preserve desired exposure. Portfolio
decisions must leave the selection calendar alone. Physical positions must
remain attributable to the actual contracts traded. The result should be
simple enough for another developer to understand and maintain.

## Assignment and limits

Carry out only step 04 in a fresh thread. This is a **read-only review** of the code and tests
after [step 02](step-02-futures-selection-and-rolling-refactor.md) and
[step 03](step-03-execution-fixes-after-rolling-refactor.md). Those briefs
give the agreed requirements and concrete acceptance scenarios. Read them
in full as review criteria. Form an independent assessment from the checkout.
Verify earlier agents' claims against the implementation.

Check the current branch, revision, uncommitted changes and actual comparison
range. The original implementation baseline was `b7bae40` on
`components-model-refactor`. Verify ancestry before using it. Identify any
missing prerequisite work rather than treating a prompt as implemented.
Read the current root and relevant scoped instructions from disk, terminology
and owning architecture and user guides. Respect repository scope exclusions.

Leave source, tests, documentation, configuration, Git state and user data
unchanged. Use offline tests, in-memory probes and disposable fixtures only.
Keep generated output outside the checkout. Never connect to Gateway or TWS.
Return the review in chat. Do not repair findings in this step.

## Required review

Trace at least one decision through each execution family from the input
observation to target acceptance, submission, accounting, verification,
feedback and recovery. Trace what happens after a failure as carefully as
after a fill. Verify each acceptance case in both preceding briefs. Use
existing tests where they establish the result and focused independent
probes for gaps. Avoid an exhaustive matrix of invented broker events.

### Ownership and target identity

- Check both global rolling settings. Automatic operation addresses the
  specification. User-managed operation addresses a qualified contract.
  Never mix semantics or reinterpret persisted state after a setting change.
- In automatic contract execution check one target per specification across
  Portfolio, routing, serialization of adjustments, target supersession,
  restart, delayed verification and feedback. Confirm ownership survives
  a rejected decision, order retirement and loss of the target.
- In signal execution check independent `signal_key` and `position_id`,
  held versus requested expiry, protection, reversal and direction blocks.
  Opposing signals may share a zero broker net.
- Distinguish an absent target, an explicit flat target and a newer decision.
  Look for hidden writers that still transfer or recreate targets during
  rolling. Check the treatment of manual closes and opt-in position corrections.

### Selection, rolling and accounting

- Verify ACTIVE market data alongside NEXT entries, model overrides,
  last-available fallback, exact maturity lookup, selector refresh and
  stocks. Confirm user wrapper registration affects live and historical
  selection consistently. Compare actual dates with nondefault offsets.
- Verify increasing, reducing earliest expiry first, flattening and reversing.
  Check partial fills and a newer target during an unfinished roll. A future
  entered early must never be rolled backwards.
- Check the +2 old and +4 destination rejection scenario. After rolling, +6
  must remain without another adjustment when no newer target exists. Also
  verify the rejected close case. Inspect every submission, including orders
  subsequently cancelled.
- Trace BAG movements, leg fees, stop transfer, cancellation confirmation,
  blocked recovery and restart at a meaningful persistence boundary. Verify
  accepted executions move exposure exactly once. Check broker lifecycle
  separately from quantity and fees. Use fresh positions per account and
  concrete contract. Deliberately compare equal series totals with incorrect
  expiry quantities.
- Check for unnecessary repeated observations, broker requests, persistence
  writes or unbounded scans on unchanged reconciliation. Measure before
  calling something a performance problem. Identify duplicated authority,
  needless state, speculative checks and obsolete public options.

### Remaining defect checks

- Follow a rejected optional take-profit restoration through a subsequent
  close and, separately, through rolling. Confirm a required stop failure
  still prevents unsafe continuation.
- Run the startup reset scenario with an offline adjustment fill and a
  waiting roll. Check that no fresh BAG was submitted even transiently.
  Verify ordinary recovery still advances a legitimate roll.
- Inspect initial, restored and translated bracket prices on fractional
  ticks. Check the final order fields of a custom MIT leg. Unsupported
  translation must leave existing protection intact.
- Distinguish ordinary zero-fill cancellation from rejection. Establish
  whether a CLOSE or TARGET_ADJUSTMENT is retried while the same target
  persists. Compare that behaviour with documented policy. If the intended
  policy remains unsettled, present it as a decision with consequences.

Use the installed wrapper and, when needed, relevant recorded observations
after reading the log guidance. A synthetic scenario demonstrates Haymaker's
response. State separately what establishes a broker event's plausibility.
Do not recommend wrapper interception, synthetic statuses or speculative
event ordering to explain a failure.

## Required report

1. Lead with the verdict and the highest-impact findings. For each give
   severity, file and line references, concrete sequence, expected and actual
   result, operational impact, cause and smallest sound correction. If several
   failures share a design flaw, describe that relationship.
2. Provide an acceptance table covering the requirements of steps 02 and 03.
   Mark each passed, failed or unverified. Cite a test, probe or code path
   and identify gaps. Separate reproduced defects, policy decisions and
   simplification opportunities.
3. Give a short assessment of guidance quality. Identify any instruction
   or example that would cause a fresh agent to reintroduce a defect.
4. Report the exact scope, checks, measurements and limitations. Identify
   correctness issues to resolve before cleanup and candidates for
   [step 05](step-05-simplify-tests-and-remove-obsolete-code.md). Keep
   recommendations proportionate to demonstrated behaviour.
