# Notes on the step 4 review

## Finding 1. Position correction can create an unprotected short

When Haymaker corrects a position, it must also adjust the matching bracket
orders to cover the corrected quantity. If the corrected position is flat,
Haymaker must cancel those orders.

## Cancellation of a CLOSE in an OCA group

For a regular CLOSE with a target of zero, treat the cancellation as routine
only when Book has accounted for a stop-loss or take-profit fill in the same
OCA group for the same position ID and that fill closed the position. Suppress
the cancellation ERROR in this case. Report all other unexpected CLOSE
cancellations as before.

For a REVERSE, if a protective exit closes the position and IB cancels the
pending CLOSE, report the cancellation as an ERROR and abandon that reversal.
Remain flat until a new decision arrives. Do not submit the replacement OPEN.

## Section 6. Guidance quality

In step 6, label `TwoExpiries` in `docs/source/example.rst` as an initial
allocation example. Explain that when the selector advances, sending targets
for the new pair leaves the old expiry's target and holding in place. Show
how to send an explicit zero target for an expiry the Portfolio wants to close.

As part of the manual-close ownership fix, check the implementation against
`docs/source/recovery.rst`. A verified full manual close must still work
after the target has been withdrawn. Preserve that documented behaviour.
