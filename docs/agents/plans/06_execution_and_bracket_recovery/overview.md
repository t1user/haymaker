## Objectives

A signal should restart at its remaining quantity after a partial stop-loss
or take-profit fill. Operators should understand how a timestamp discrepancy
can hide a fill during a Flex audit. Bracket restoration and futures rolls
should share price rules. Roll orders should be testable without a broker.

## Limits

Preserve superseding decisions, the direction block on flattening, protection
policy, roll checkpoints and broker sequencing. Keep same-side resizing
unsupported. Leave existing mismatches for review. Keep both timestamps
as received. Defer parser changes and live verification to the separate
`ib_async` migration. Keep the public API and storage schema stable.

## Acceptance checks

- Restart after a partial exit on each side. Book, the target and the broker
  agree. Compatible exits survive without another order. Frozen roll exits
  with partial fills still block for review.
- Replay a skewed fill twice and audit synthetic time shifts. Accounting
  moves once and the audit distinguishes a conflict from a window miss.
- Compare restored and transferred prices at different ticks. Only applicable
  absolute prices move.
- Verify roll decisions offline and replay events across restart. Orders,
  cancellations, review outcomes and final positions stay the same.
