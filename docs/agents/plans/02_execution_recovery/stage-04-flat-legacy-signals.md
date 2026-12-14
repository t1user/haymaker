# Stage 04. Convert settled flat signals without stale entry state

## Scope and dependencies

Apply stage 03's flat-state rules to conversion. The only source is a stopped,
settled `dev` installation. Its snapshot may retain the last active Contract,
position ID and opening parameters after the position closes. Conversion
currently makes these look like a pending entry.

## Implementation

- In `scripts/migrate_components_state.py`, build the flat case explicitly in
  `convert_latest_strategy_snapshot`. Store zero target and no holdings,
  pending or target Contract, position ID, protection inputs, entry facts or
  installed stop. Preserve signal and model identity, snapshot timestamp,
  applicable direction block and provenance.
- Keep the original Trade, order attribution, parameters and executions on
  historical orders. Continue refusing a flat snapshot with a working exit
  or incompatible in-flight work. Held signals retain their verified position
  and protection inputs.
- Keep the runtime's ability to resume a genuine pending entry. A settled
  conversion cannot contain one. Do not change `_submit_open` to work around
  a malformed conversion.
- Clarify the flat and held cases in the state conversion section of
  `docs/source/execution.rst`.

## Validation

Run `tests/test_components_migration.py` and `tests/test_bracket_execution.py`
using fakes only. Update the expectations in
`test_latest_strategy_conversion_preserves_position_and_lock`, which currently
retains the old ID and ATR on a flat signal. Convert a flat signal with the
old ID, ATR 5 and a positive direction block. Restore it, then accept a
permitted short entry on the same Contract with ATR 12. Assert a fresh ID,
ATR 12 on the order and the resulting stop, and block clearance only on the
new OPEN fill.
Check that a held signal and its valid stop still round-trip. Verify the
source is unchanged and a repeat conversion yields identical records.
