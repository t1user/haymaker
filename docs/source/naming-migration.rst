Updating strategies and saved state
===================================

Use :doc:`terminology` for the supported vocabulary and :doc:`example` for
composition examples.

Updating component strategies
-----------------------------

Choose :ref:`futures-settings` for the whole application. Remove
``roll_policy`` from execution models and ``auto_roll_futures`` from
individual bracket models. Replace ``FutureRollPolicy``,
``PastToActiveRollPolicy``, ``RollDecision`` and custom occurrence
tracking with :ref:`wrapper-example` for instrument rules. To control
individual expiry moves yourself, disable automatic rolling for the process.

With automatic rolling, change custom SignalModels and Portfolios to pass
the registered ``contract_spec``. Combine contributions per specification.
Update Router predicates, target queries and feedback to use that address.
Build :func:`~haymaker.components.contract_is` during strategy composition
after runtime setup. It uses the application's target identity even if the
declaration has a ``conId``.
New exposure defaults to NEXT. Pass ``which_contract=ActiveNext.ACTIVE``
to an execution model for ACTIVE entry. For independent expiry targets
select user-managed operation and continue passing qualified contracts.

Remove target changes from roll callbacks and custom roll executors.
There is no ``target_transfers()`` hook. Review existing data under
:ref:`target-cutover` before switching.

Converting strategies from ``dev``
----------------------------------

Strategies from ``dev`` need to be adapted to the
component APIs and their execution model names before startup. Preserve each
strategy's identity as its ``signal_key`` when converting existing positions.
For converted signal positions, use the execution model name
``legacy:<signal_key>`` and recovery-compatible protection configuration.

A custom execution model declares ``mode = ExecutionMode.SIGNAL`` or
``ExecutionMode.CONTRACT`` and calls the base initializer. Custom roll
executors declare the matching mode. Import ``ExecutionMode`` from
``haymaker.components``. Query filled positions through
``book.positions.for_signal`` or ``book.positions.for_contract``; accepted
targets and protection are exposed separately through ``book.targets`` and
``book.protection``.

Follow the settled-source, dry-run and fresh-target workflow in
:ref:`state-conversion`. The standalone converter reads ``dev`` strategy
snapshots, orders and blotter records. It preserves broker identifiers, fill
and commission evidence, signal position identity and saved protection inputs.
It checks signed holdings through Book restoration and verifies the
complete target readback. It refuses component Book records as source input.
