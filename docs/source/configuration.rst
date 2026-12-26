*************
Configuration
*************

Haymaker configuration describes framework infrastructure and operating policy:
connections, logging, persistence, controller behavior, order defaults, and
historical downloads. Strategy-specific parameters remain ordinary Python data
in the user's strategy module; Haymaker does not parse or inject them.

The command-line entrypoint loads configuration once. Each service receives
its own settings. Importing a Haymaker module does not inspect
command-line arguments or environment values.

Precedence
==========

Values are merged in this order, from lowest to highest priority:

#. Bundled profile defaults.
#. A YAML file selected by the profile's environment variable.
#. A YAML file supplied with ``--file`` or ``-f``.
#. Repeatable dotted-path ``--set-option`` or ``-s`` overrides.
#. Dedicated command-line switches such as ``--reset`` or
   ``--gap-fill-mode``.

Mappings are merged recursively. Lists and scalar values replace the lower
priority value. A typed mapping such as ``blotter.saver`` is replaced as a
whole when its ``type`` changes, which prevents options for one saver type from
leaking into another.

Default Configuration Files
===========================

The bundled profiles are defined in:

* ``haymaker/config/live_base_config.yaml`` for live execution.
* ``haymaker/config/dataloader_base_config.yaml`` for historical downloads.

Both files are complete, commented reference profiles. They enumerate the
supported settings and pin the effective defaults used by their command. User
override files only need to contain values that differ from the bundled
profile. The loader validates the configuration structure, storage settings
and live Flex settings. Other services validate their own fields and values.

Duplicate YAML keys and unknown top-level sections are rejected while loading.
Section keys and values are interpreted by the target that consumes them;
ordinary constructor errors therefore report invalid target arguments during
runtime construction.

Framework and Strategy Configuration
====================================

Keep framework overrides in YAML and strategy construction in Python. For
example:

.. code-block:: yaml
   :caption: live_config.yaml

   connection:
     port: 4002
   controller:
     sync_frequency: 60
   logging:
     directory: production_logs

.. code-block:: python
   :caption: strategy.py

   strategy = MyStrategy(fast_period=10, slow_period=30)

The strategy parameters are not part of the Haymaker configuration schema and
should not be placed in the framework YAML file.

YAML Override Files
===================

Pass a profile-specific YAML file on the command line:

.. code-block:: bash

   haymaker strategy.py --file live_config.yaml
   dataloader contracts.csv --file dataloader_config.yaml

Alternatively, select a deployment-specific file with one of two environment
variables:

.. code-block:: bash

   export HAYMAKER_HAYMAKER_CONFIG_OVERRIDES=/path/to/live_config.yaml
   export HAYMAKER_DATALOADER_CONFIG_OVERRIDES=/path/to/dataloader_config.yaml

The live and dataloader selectors are independent. Direct setting overrides
such as ``HAYMAKER_LOGGING_PATH`` are not supported; use YAML or a dotted CLI
override instead. Environment variable names are case-sensitive.

Command-Line Overrides
======================

Use ``-s`` or ``--set-option`` with a dotted setting path and a YAML value.
The option may be repeated:

.. code-block:: bash

   haymaker strategy.py \
       --set-option controller.sync_frequency 60 \
       --set-option logging.log_broker true

   dataloader contracts.csv \
       --set-option download.bar_size '1 hour' \
       --set-option download.number_of_workers 4

Values are parsed as YAML, so booleans and numbers are typed rather than stored
as strings. Quote values containing spaces or values that the shell could
interpret. Use the bundled profile comments to find supported setting paths;
unknown options fail when their target is constructed.

Dedicated live switches are ``--cold-start``, ``--reset``, ``--zero``, and
``--nuke``. The dataloader provides ``--gap-fill-mode`` and accepts the contract
source CSV as its optional positional argument. Dedicated switches have the
highest precedence.

``--reset`` requests a reset: close all open positions and cancel pending orders.
Book state is cleared only after reset completion is confirmed. See
:ref:`the reset documentation <account-reset>` for completion requirements and
failure behavior. ``--nuke`` requests a separate emergency reset: it disables
trading before any broker operation and bypasses normal submission policies,
without verifying completion or clearing Book state. Persistence checks remain
active; broker or persistence failures propagate with trading left disabled.

.. argparse::
   :module: haymaker.config.cli_options
   :func: get_parser_for_other_module
   :prog: haymaker

Run ``dataloader --help`` for the complete dataloader option list.

Live Configuration
==================

Live configuration is grouped by the service or policy it configures. Logging
and storage remain subsystem groups because their settings are composed across
closely related runtime objects.

``connection``
   IB endpoint, client ID, timeouts, connection probe, and recovery policy. See
   :doc:`supervisor`.

``logging``
   ``config_file``, output ``directory``, optional package ``level``, and raw
   broker logging. See :doc:`logging`.

``controller``
   Broker-facing one-run actions under ``controller.startup``, synchronization,
   health checks, execution verification, error filtering, unknown-trade policy,
   bracket policy, and futures-roll time.
   ``position_mismatch_policy`` defaults to ``fail``; ``correct`` explicitly
   permits inferred signal execution Book/target corrections. See
   :ref:`position-mismatch-policy` for trading safety and offline repair.

``flex``
   Optional execution reports. See :ref:`flex-execution-reports`.

``book``
   Construction-time state restoration, critical-save policy, ``orders`` and
   ``state`` Mongo collection names, and the rejected-order limit. The bundled
   live profile restores Book before the first broker connection; ``--cold-start``
   disables that restoration. An interrupted write still blocks cold start.
   Live execution requires ``book.save_async: true`` so broker callbacks can
   queue changes without waiting for storage. Synchronous writes are available
   only for isolated tests and offline conversion.

``storage``
   Base directory plus Mongo client arguments and the framework database name.
   Save frequency remains a consumer constructor option.

``market_data_store``
   ``library`` selects the dataframe library used by
   :class:`~haymaker.components.FuturesPandasAggregator` when its datastore is
   ``True`` and by :class:`~haymaker.components.HistoricalDataStreamer` when
   constructed with ``datastore=True``.

``signal_persistence``
   ``library`` selects the dataframe library used when a
   :class:`~haymaker.components.PandasSignalModel` is constructed with
   ``persistence=True``. Enablement remains model-specific; this section only
   defines the runtime default.

The boolean component options cover normal configuration. See
:ref:`advanced-storage-configuration` for custom datastore and Signal
persistence objects.

``blotter``
   Enablement and a safe built-in ``csv`` or ``mongo`` saver specification.

``orders``
   Default IB fields for open, close, stop, and take-profit orders, plus the
   default OCA type.

``timeout``
   Default :class:`~haymaker.components.MarketDataTimeout` interval in seconds
   and its ``restart`` or ``log`` action. Streamers and
   ``MarketDataTimeout.from_atom()`` use this runtime policy unless given an
   explicit interval. Haymaker validates the section as
   :class:`~haymaker.config.TimeoutPolicy`. General
   :class:`~haymaker.components.EventTimeout` instances always receive their
   interval and callback directly and do not consult this section.

``futures``
   Choose how targets identify an instrument and when the selector advances.
   See :ref:`futures-settings`.

.. _futures-settings:

Futures settings
----------------

The bundled settings apply to the entire application in either execution
mode.

.. code-block:: yaml

   futures:
     auto_roll_futures: true
     futures_roll_bdays: 3
     futures_roll_margin_bdays: 3

Keep ``auto_roll_futures: true`` to target registered specifications and
have Haymaker roll past holdings. Set it to ``false`` to target qualified
contracts and manage expiries yourself. This also disables scheduled roll
discovery. Both settings keep selectors available for data and strategy code.
Book saves this choice. Follow :ref:`target-cutover` before changing it.

``futures_roll_bdays`` counts business days back from the wrapper's
reference date to the ACTIVE roll date. ``futures_roll_margin_bdays``
advances NEXT that many weekdays earlier. The selector uses a timezone-naive
UTC date. For a Monday roll, ACTIVE retains the old expiry through Sunday.
The registry refreshes the date on lookup and rebuilds the chain on
workload startup. ``controller.future_roll_time`` sets the daily UTC
discovery time. See :ref:`execution:Futures rolling` and :ref:`wrapper-example`.

.. _flex-execution-reports:

Flex execution reports
----------------------

Flex is disabled by default. Enabling it permits Controller to recover known
execution gaps during reconciliation. See :ref:`flex-recovery`. Loading the
profile makes no request. Calling ``haymaker.flex.FlexClient`` directly returns
execution evidence for inspection.

Create an execution-level Trade Confirmation query in Client Portal. Select
the recent trading window, CSV with column headings, and the time zone used
by the report. Set ``flex.query_id`` to the numeric template ID and
``flex.report_timezone`` to the matching IANA name, such as ``Europe/Warsaw``.
Both settings are required when ``flex.enabled`` is true.

Supply the token only through the process environment variable
``IBKR_FLEX_TOKEN``. This credential is an exception to the usual use of
environment variables for profile selection. Haymaker does not read dotenv
files. Keep the token out of YAML, command lines and logs. Treat the whole
CSV as sensitive, including any local trailers.

``flex.request_timeout`` defaults to 10 seconds per request.
``flex.deadline`` defaults to 60 seconds for generation, pacing, polling and
parsing together. Both values must be positive. The client limits responses
to 8 MiB. It uses
`IB's generation protocol <https://www.interactivebrokers.com/docs/web-api/flex-web-service/using-flex-web-service/generate-the-report>`_
and polls the fixed
`GetStatement endpoint <https://www.interactivebrokers.com/docs/web-api/api-reference/get-statement>`_
only while the report is pending.

Include these
`confirmation fields <https://www.ibkrguides.com/reportingreference/reportguide/trade%20confirmation%20configuration.htm>`_
in the query.

* ``ClientAccountID``, ``ExecID``, ``OrderReference``, ``OrderID``, ``BrokerageOrderID``
* ``Conid``, ``Buy/Sell``, ``Quantity``, ``Price``, ``Commission``, ``CommissionCurrency``
* ``OrderType``, ``Code``, ``Date/Time``, ``OrderTime``, ``TradeDate``

Use ``YYYYMMDDHHMMSS`` for both timestamps and ``YYYYMMDD`` for the trade date.
Ambiguous and nonexistent local times invalidate the report. Report order IDs
identify groups within the report only. A blank reference stays blank.
Commission retains its reported sign. A blank commission remains unknown.

To fetch a report in an asynchronous caller, use the loaded live configuration
and the verified account.

.. code-block:: python

   from haymaker.flex import FlexClient

   client = FlexClient(config.flex)
   rows = await client.fetch(account)

For a local file, call ``parse_flex_csv`` without credentials or network access.
Pass the expected account and the report time zone explicitly.

.. code-block:: python

   from haymaker.flex_csv import parse_flex_csv

   rows = parse_flex_csv(
       report_path.read_bytes(), account=account, report_timezone="Europe/Warsaw"
   )

A header alone yields no executions. Check each row's ``issues`` for duplicates,
conflicts, corrections and unsupported rows before using the evidence.
The parser rejects malformed rows and account mismatches.

Timeout policy API
------------------

.. autoclass:: haymaker.config.TimeoutPolicy

Signal persistence settings API
-------------------------------

.. autoclass:: haymaker.config.SignalFramePersistenceSettings

Market-data store settings API
------------------------------

.. autoclass:: haymaker.config.MarketDataStoreSettings

Dataloader Configuration
========================

Dataloader configuration shares the ``connection`` and ``logging`` section
shapes with live execution. Its narrower ``storage`` section contains only
``base_directory`` and ``mongodb.client``. ``mongodb.database`` is live-only;
dataframe library and save-frequency settings are not dataloader configuration.
All of those unsupported paths are rejected.

``storage``
   Base directory and keyword arguments passed to ``pymongo.MongoClient``. The
   dataloader derives its Arctic library name from the requested data type and
   bar size, so no library name is configured here.

The remaining dataloader groups are:

``download``
   Source CSV, bar size, data type, lookback and gap-fill policy, RTH selection,
   save cadence, and worker count. This user-facing run group is composed into
   the dataloader manager and worker session.

``pacing``
   Optional pacing bypass and the fraction of IB request capacity assigned to
   the dataloader.

``futures``
   Contract selector, full-chain marker, and current-contract index.

Unknown dataloader ``storage`` keys fail during configuration loading; unknown
keys in ``download``, ``pacing``, or ``futures`` fail during runtime
construction. Target constructors also enforce value types and ranges,
including positive worker/save counts, an optional positive lookback, booleans
for boolean policies, a finite positive pacing allowance, and valid futures
selector values.

Safe Object Conversion
======================

YAML contains plain data only. ``ConnectionSettings.from_mapping()`` converts
the ``connection.probe_contract`` mapping to an
IB ``Contract``, while ``OrderDefaults.from_mapping()``
converts order ``algoParams`` entries to
IB ``TagValue`` instances and verifies that each mapping can
construct an IB order. Arbitrary Python object constructors and executable YAML
tags are rejected.
