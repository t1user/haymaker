# Step 06 of 06. Review documentation and terminology as a strategy author

## Overall goal

A new user should be able to write, extend and troubleshoot a Haymaker
strategy using the published documentation and public API. A developer
or coding agent should use that same description of supported behaviour,
with additional guidance for implementation and verification. Every reader
should encounter the same names for the same concepts.

## Assignment and limits

Carry out only step 06 in a fresh thread. Use linked briefs as review
criteria. This is a **read-only final review**. Report findings
in chat. Do not edit files, commit changes, alter configuration, contact a
broker or run a live strategy. Check the current revision, working tree and
applicable instructions. Observe repository scope exclusions. Keep any
generated documentation and offline check output outside the checkout.

Start at the public documentation index. For the first pass, use the
published material as a strategy author would. Record where you get stuck
before looking up the answer in implementation code, tests or developer
guidance. Follow the repository's safety instructions throughout.

Then verify the documents against the actual public API, implementation,
offline tests and agreed design. Use [step 01](step-01-reorganize-documentation-and-agentic-guidance.md)
for documentation ownership, [step 02](step-02-futures-selection-and-rolling-refactor.md)
for target behaviour and [step 03](step-03-execution-fixes-after-rolling-refactor.md)
for recovery scenarios. The prompts describe intended results. Verify what
actually shipped in the checkout, including any later cleanup.

## Required review

### Can a strategy author complete the task?

Follow links and examples for each of the following tasks. Determine what
the user must supply, which defaults apply, what the framework owns and how
the user knows the operation succeeded. Verify example imports, signatures
and outputs with synthetic data or supported offline fixtures where possible.
Do not treat a successful documentation build as proof that an example runs.

1. Compose a working pipeline from a Streamer through aggregation, signal
   processing, allocation and bracket execution. Identify the data consumed
   and emitted at each connection and how feedback reaches the strategy.
2. Subclass `Atom`, `SignalModel` and `PandasSignalModel`. Find a usable
   example of each supported extension pattern, including what to override,
   how to initialize the class and what to return or emit.
3. Implement an allocator and a shared `Portfolio`. Combine signals into
   an absolute target, route it and distinguish a newer decision, a request
   to flatten and no current decision. Find the supported ways to customize
   a bracket leg and execution model.
4. Observe ACTIVE data while opening in NEXT. Change `which_contract` on
   one execution model, inspect contract details and market hours, and
   understand what happens to existing holdings, stops and reversals.
5. Use automatic rolling, then locate the documented alternative for managing
   exact expiries. Check both execution families, stock behaviour, early
   entry, partial rolls, earliest-expiry reductions and restart limitations.
   Verify that the docs distinguish specification totals from reconciliation
   by concrete contract.
6. Override a futures wrapper such as `GoldComex` and register it at the
   correct point. Use the same selection rules with standalone historical
   stitching. Find examples of nondefault offsets and actual roll dates.
7. Diagnose rejected adjustments, missing protection, a rejected optional
   take-profit, interrupted rolling, reset and recovery. Check what happens
   automatically, what requires operator action, what evidence is retained
   and how to resume safely. Review the documented cutover for existing data.

### Does the API reference teach the public components?

Inventory the current public Atom subclasses, including indirect subclasses,
using package exports. Include `Atom` and `Pipe` separately. Compare the
inventory with the actual class docstrings and the rendered Sphinx reference.
Inspect relevant public properties, methods, constructors and extension
hooks. Identify missing entries, duplicate descriptions that disagree,
inherited text that conceals different behaviour and examples that use
private internals.

Check whether a developer can tell what each component does, when to use it,
how to configure it, what it accepts and emits, and how to customize it.
Require examples for supported extension patterns. For components intended
for direct use, a clear composition example is sufficient. Distinguish shared
examples that cover several APIs from missing guidance.

### Is there one consistent vocabulary and a reliable reading path?

Use the maintained terminology reference. Compare the exact words used in
public guides, docstrings, examples, module and object names, properties,
parameters, configuration, diagnostics, tests, architecture documentation
and agent instructions. Check especially `contract_spec`, concrete contract,
`conId`, series, ACTIVE, NEXT, `which_contract`, signal and contract execution,
target, position, order roles and filled, effective and target quantities.
Look for one word with conflicting meanings as well as competing names for
the same concept. Preserve externally defined names and exact broker messages.
Flag any public rename as a separate compatibility decision.

Check for stale claims about concrete-only targets, automatic target
transfers, per-signal roll policies and superseded configuration. Check old
examples and cross-references as well as current API pages. Distinguish
valid migration instructions from claims about the current interface.

Review the agent reading path from the repository root and pertinent
subdirectories. Check combined instruction sizes and follow the links.
Identify user instructions hidden in agent files, copied rules liable to
drift, missing safety constraints and implementation detail that obscures
public usage. Verify that a fresh agent can locate the relevant guide,
responsible module and meaningful tests without the prior chat or scratch
files.

## Required report

- Lead with the most consequential incorrect or missing guidance and a
  verdict on whether a user can build a strategy independently.
- Give a task-by-task table of successful, blocked and unverified journeys.
  Link the exact page, source location or example. For each gap give the
  smallest correction and its owning document. Distinguish inaccurate docs,
  missing examples, implementation defects and decisions requiring approval.
- Report public Atom coverage in source and rendered output, extension
  examples actually checked, terminology conflicts and any remaining
  duplication. Include a short proposed wording or corrected snippet for
  high-impact cases.
- Run the applicable strict Sphinx, terminology, docstring and example
  checks under repository instructions. Record commands, revision, failures
  and limitations. If the build is blocked, report what source inspection
  established and what you could not verify in the rendered output.
