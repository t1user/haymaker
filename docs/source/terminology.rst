Terminology
===========

Use these names in strategy APIs, framework code and operational diagnostics.
A new synonym requires an explicit terminology decision and coordinated updates
here, in the interfaces and in the terminology test.

Filled and desired exposure
---------------------------

.. list-table::
   :header-rows: 1

   * - Scope
     - Filled exposure
     - Accepted desired exposure
   * - Signal
     - ``SignalPosition``
     - ``SignalTarget``
   * - Contract execution
     - One ``Position`` per concrete contract
     - One ``ContractTarget`` per specification or per user-managed expiry

A **signal**, identified by ``signal_key``, is a stable named stream. A
``Signal`` message is one observation on that stream. ``PositionRequest``
adds direction and intent before allocation supplies an absolute
``PositionTarget``. Book exposes the accepted target using the typed records
above; those records are separate from the allocation-to-execution message.

A **position** describes filled exposure. ``filled_quantity`` is the signed
remaining quantity after fills and accepted accounting corrections; it excludes
pending orders and targets. ``target_quantity`` is accepted desired exposure.
``effective_quantity`` includes relevant working orders and is a different query.

``position_id`` identifies an independently managed signal position. Rolling
preserves it; a subsequent opening or reversal creates a new ID.
``ProtectionState`` stores that position's identity and protection inputs;
order records remain authoritative for bracket status and fills.

**Signal execution** manages independent signal positions.
**Contract execution** combines signal contributions into absolute targets.
One process uses one execution family.
``BracketExecutionModel`` and ``SerialTargetExecutionModel`` retain
those mechanism-specific names. Models declare ``ExecutionMode.SIGNAL`` or
``ExecutionMode.CONTRACT``; Controller enforces this choice at model registration.
Futures rolling uses the same mode; the corresponding roll executors are
``SignalFutureRollExecutor`` and ``ContractFutureRollExecutor``. A signal
roll groups eligible holdings moving between the same two expiries. Their
signed sum determines the spread order. Physical exposure also includes
unrelated holdings on each expiry.

A **contract specification**, ``contract_spec``, is the user's instrument
declaration, potentially unqualified. Constructing an Atom with ``contract=...``
or assigning ``atom.contract`` supplies that specification. Reading
``atom.contract`` during initialized operation returns the selected qualified
contract. Before initialization it retains the declaration behavior;
``atom.contract_spec`` returns a copy of the saved declaration. Qualification
membership and ACTIVE/NEXT selection determine resolution.

A qualified **contract** has a concrete ``conId``. The registry assigns
each qualified member to a ``contract_spec_key``. A futures **series**
uses this key as its ``series_key``. ACTIVE is the current eligible expiry.
NEXT is the expiry for early entry. It usually equals ACTIVE. Both roles
resolve to the same contract for a stock.

A **target** describes desired exposure. The process setting
``futures.auto_roll_futures`` determines what ``PositionTarget.contract``
identifies. Automatic rolling uses the registered ``contract_spec``.
User-managed expiries use an explicit qualified member. A zero target
requests flat. A missing target means there is no current decision.

Contract execution compares a target with the signed sum for its
specification in automatic operation and with the exact holding in
user-managed operation. Signal execution always compares the target with
the one position for its ``signal_key``. A **roll** moves existing holdings
between expiries and preserves the decision. Broker reconciliation counts
each concrete contract separately, including confirmed movements during
unfinished signal rolls.

Order evidence
--------------

A **bracket** is an order with the Haymaker role ``STOP_LOSS`` or
``TAKE_PROFIT``. OCA group membership does not determine the role. A
``CLOSE`` order is never a bracket, even if it shares an OCA group with one.

A **resident order** is available through ``book.orders``. It can still be
working, awaiting evidence or waiting for durable confirmation.

The **broker lifecycle** follows the Trade status interpreted by
``Trade.isDone()``. A completed order can still owe executions or fees.
**Accounted executions** are the normalized fills Book has applied to the
holding. **Required quantity** is the strongest verified expectation that
guides recovery of missing executions. A later status with omitted quantities
can leave that expectation in place.

**Reconciled positions** are Book holdings whose aggregate quantities agree
with a fresh broker snapshot by account and concrete Contract. Agreement
alone leaves any missing order history unresolved. The ``terminated`` flag
marks completion of the Book order record. After durable confirmation Book
releases it from memory. The archived record remains available for offline audit.

Target intent
-------------

``TargetIntent`` is asserted when a signal execution target is accepted:

* ``OPEN`` establishes the requested position or reaffirms an already matching
  position.
* ``CLOSE`` requests zero target quantity.
* ``REVERSE`` requests the opposite direction. Signal execution closes the held
  position before opening its replacement, possibly on another contract.

Processors and intent validation use ``Book.signal_quantity(signal_key)``.
While an adjustment, its deferred callback or a signal roll is pending,
this returns the accepted target quantity if one exists. Otherwise it
returns effective quantity.

For example, while a CLOSE works during a reversal from +2 to -2, filled
quantity is still +2 and effective quantity is zero. The accepted target
is -2. A new request for +2 therefore needs REVERSE intent.

After acceptance the numeric target determines what happens next. Recovery
computes remaining work from positions, targets and orders; it does not replay
intent. Contract execution targets omit intent.
