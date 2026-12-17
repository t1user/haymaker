# Stage 2. Supply DAY on new market orders with an empty TIF

## Scope and dependencies

Use the collection setup from stage 1. Cover both futures roll executors, reset and
emergency liquidation, missing-bracket closes and model-generated market orders.
Preserve explicit order options.

The older runtime recorded message `10349` for roll orders 81039, 81111 and 81112. IB
applied DAY and subsequently filled each order. In `ib_insync` 0.9.86, `Wrapper.error`
marks the Trade cancelled and emits status and cancellation callbacks before
`Controller.onErrEvent` runs. The signal roll has already cancelled its original exits
by then.

## Implementation

- In `haymaker/controller/controller.py`, use the shared new-order path
  `_submit_registered_trade` to set `tif="DAY"` when `orderType == "MKT"` and the TIF
  is empty, before sending through Trader. Confirm that
  `FutureRollExecutor._submit_roll`, `Reset`, `EmergencyReset` and
  `close_position_for_signal` all take this path.
- Keep configured nonempty TIFs, including GTC, unchanged. Preserve outside-hours
  settings, OCA membership and non-market orders. Leave modifications and historical
  Trades untouched.
- Keep genuine rejection and cancellation handling. An application log filter cannot
  undo a cancellation that the wrapper has already emitted. Avoid patching the
  dependency or waiting for a later acknowledgement after every cancellation.
- Document the
  [market order TIF default](https://www.interactivebrokers.com/docs/tws-api/doc/orders/objects)
  and option precedence in `docs/source/execution.rst`.

## Validation

Exercise `tests/test_roll_end_to_end.py`, `tests/test_controller.py` and
`tests/test_execution_models.py`. Capture TIF at the broker call. A fake preset should
invoke the installed wrapper's `error(..., 10349, ...)` only for blank TIF. Prove the
old failure with that control. With the fix, acknowledge and fill the BAG, verify the
destination position and exits, then complete the roll without disabling trading.
Check both execution modes, all liquidation paths, preserved explicit options and a
genuine asynchronous BAG rejection.
