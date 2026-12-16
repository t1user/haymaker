## Objectives

Prevent old brackets from reopening exposure after a signal roll. Restore
them if the BAG is rejected without fills. Submit replacements consecutively
and verify the result before releasing signals. Defer scheduled sync during
execution while accounting and recovery continue.

## Limits

Cancelling first leaves holdings temporarily unprotected. Consecutive
submissions cannot guarantee atomic execution. Transfer only existing
brackets. Preserve signal targets, the partial-fill review rule, missing
bracket policy, contract execution semantics and ordinary bracket installation.

## Acceptance checks

- Delay synthetic broker cancellations. Require unchanged holdings and every
  cancellation before the BAG. An old bracket fill prevents submission.
- Reject the BAG without fills. Verify the original brackets on the old
  expiry exactly once, with unchanged prices and no BAG retry.
- Withhold acknowledgements. Observe consecutive submissions with default
  transmission and separate OCA groups per signal. A pending reply or wrong
  quantity prevents completion.
- Restart at each broker action. Compare both expiries, targets, bracket
  quantities, spread and fees. Verify no duplicate orders or transfers.
- Fire repeated timers during overlapping executions. Observe one deferred
  sync, uninterrupted callbacks and immediate failure recovery. Repeat with
  standing brackets and verify normal scheduling.
