# Stage 5. Keep order completion with ib_insync

Depends on stages 1 through 4. Apply the distinction between lifecycle
and accounting to signal OPEN and CLOSE orders and contract TARGET_ADJUSTMENT
orders. Controller decides when the model can resume. Each model owns its
next action.

## Connected operation

- Keep `Controller.onExecDetailsEvent` synchronous. Apply each execution
  immediately through Book. The holding, entry basis and unfilled quantity
  can change while the Trade still says Submitted. The final execution does
  not by itself release an adjustment, start a roll or submit protection.
- In `Controller.onOrderStatusEvent`, replace the list of terminal status
  strings with `trade.isDone()`. Use the same library decision at late
  binding. Keep reason-specific checks for a cancellation or rejection.
  Only broker confirmation establishes cancellation.
- Use the accepted order ID from stage 4 when scheduling
  `_resume_adjustment`, including when the status write can evict the order.
  Keep the existing deferred dispatch and its generation, suspension, sync
  and trading guards. Recheck `OrderInfo.unsettled` if still resident.
  Revisit deferred work after successful sync. Coalesce duplicate callbacks.
- Preserve `outstanding_adjustments` and the existing deferral of position
  comparisons while attributed orders work. Use the stage 2 calculation for
  the signed working quantity in effective exposure. Zero unfilled quantity
  cannot establish lifecycle completion. Missing execution evidence or an
  unresolved discrepancy still reserves the work. A pending commission or
  write alone does not.

## Protection and superseding targets

After confirmed completion and accounting, use the saved entry basis and
held quantity to install initial protection once. Protect the entry before
acting on a newer target or releasing a waiting roll. An evicted entry can
use saved protection inputs. Keep the existing initial rejection policy.
After a successful position comparison, Controller recovers missed initial
protection before attempting to advance a waiting roll. A terminal Trade
with known unaccounted executions keeps its adjustment reserved until
reconciliation imports them.

A confirmed cancellation with no fills releases the unused position ID.
For a cancelled partial OPEN, keep the reconciliation and durable confirmation
of the held quantity before protection. Preserve a newer target and the
direction block. A fill during PendingCancel still moves the position once.

## Verification

Trace a split entry through execution, status and deferred work. Book
changes on each execution. The model resumes once after completion, with
the correct protection even when fees arrive later. Check a superseding
target, cancellation and suspended continuation against the same rules.
Assume normal delivery while connected. Do not add a fallback lifecycle,
timers, synthetic callbacks or waits for new broker messages.

Keep `AGENTS.md` and `haymaker/components/AGENTS.md` consistent about
lifecycle, accounting and deferred work. Leave roll transfers, OCA reduction
and reset protocols unchanged.
