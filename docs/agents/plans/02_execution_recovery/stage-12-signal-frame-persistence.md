# Stage 12. Keep the last accepted Signal frame index monotonic

## Scope and dependencies

This is an independent storage fix. `QueuedSignalFramePersistence.save`
currently moves `_last_index` backwards when a calculation supplies an older
frame and no rows are queued. The next append can send an already accepted
row to a custom sink.

## Implementation

- In `haymaker/datastore/signal_frames.py`, set the generation and index
  after the sink accepts a full write. For the same generation, advance
  the index only after an append with newer rows is accepted. Leave the
  previous value untouched on an older frame, a repeated frame or a failed
  enqueue.
- Keep the existing generation identity, run start, ACTIVE selection and
  returned symbol. A new generation starts with its own full frame even
  when its last index is earlier. Preserve the caller's responsibility for
  ordered input, DRAIN semantics and Signal emission on persistence failure.
  No backend reads or changes to Arctic are needed.
- Check the persistence docstring and the components guide against the
  resulting append rule. Keep the supported interface unchanged.

## Validation

Run `tests/test_signal_models.py`. Record the actual frames accepted by an
injected sink. For frame endpoints 3, 2 and 4, expect a full write of
`[1, 2, 3]`, no second operation and an append of `[4]`. Repeat the last
frame, retry after an enqueue failure and switch ACTIVE to a generation
whose index starts earlier. Verify a supervised restart continues the same
generation.

Apply the root validation rules to the completed changes, including pytest,
mypy, Black on the changed Python files and strict Sphinx checks for the
updated guides. Report failures and unverified behavior separately.
Synthetic tests do not establish live broker behavior.
