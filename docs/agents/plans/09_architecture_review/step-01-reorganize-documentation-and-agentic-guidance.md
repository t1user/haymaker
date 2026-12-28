# Step 01 of 06. Reorganize documentation and agentic guidance

## Overall goal

Give strategy authors, framework developers and coding agents one consistent
description of Haymaker. A user should be able to compose a strategy, extend
an Atom and understand recovery from the published documentation alone.
Developers need a clear account of implementation responsibilities and safety
constraints. Agents need short, actionable instructions that lead them to
those same sources. Keep the vocabulary consistent with Python and configuration.

This step prepares the repository for a change in futures selection, target
ownership and rolling. The central design constraint for the subsequent work
is that rolling preserves desired exposure and Portfolio decisions do not
redefine the selection calendar.

## Assignment and limits

Implement the documentation reorganization in the current Haymaker checkout.
Check the branch and working tree. Read the root and applicable scoped
`AGENTS.md` files in full from disk, even if an excerpt appeared at startup.
Read `docs/source/terminology.rst`, the Sphinx navigation and configuration,
the relevant user guides, `docs/codebase-map.md` and recovery guidance.
Follow repository scope exclusions throughout.

Carry out only step 01. Read [step 02](step-02-futures-selection-and-rolling-refactor.md)
for context.
Describe **current supported behaviour** in maintained documentation. Step 02
owns the cutover of contracts, examples, tests and instructions to the new
behaviour. Avoid spending this step rewriting APIs about to disappear. Keep
private handoff files and future design proposals out of published docs.

Explain the proposed structure briefly, then carry it out. You may edit
documentation, docstrings, examples and focused documentation checks. Preserve
runtime behaviour, public interfaces, configuration defaults and unrelated
work. Do not commit, push, install dependencies, change production settings
or access live services.

## Required work

### Give each subject an owner

Inventory what the current guides repeat, contradict or leave implicit.
Trace material claims to code and tests. Apply this division consistently.

| Location | Required contents |
|---|---|
| Public docstrings | How to construct, use and extend one class, method or property. Publish them through Sphinx. |
| Sphinx guides and examples | Concepts, composition, configuration, supported behaviour, operational consequences, troubleshooting and complete strategy examples. |
| Developer documentation | Responsibilities, event ordering, persistence boundaries, recovery invariants, reasons for unusual constraints and where to verify them. |
| Root and scoped agent instructions | Workflow, scope, safety limits, task-specific reading and checks, with links to the owning documents. |
| Codebase map | A short route from a task to the relevant modules and authoritative explanations. |

Move user-relevant material that exists only in agent files into the published
guides. Move lengthy implementation explanations into the appropriate
developer documents. Replace duplicates with precise links. Keep essential
safety instructions visible at the point of action. Preserve every operative
restriction when relocating guidance. Do not solve duplication by copying the
same paragraph into a new document.

For example, the user guide should explain when a missing bracket is restored
and what the operator will observe. The developer guide should explain which
evidence permits restoration and why registration and persistence are ordered.
The agent guide should tell a contributor where to read those rules and how
to verify changes.

### Make instructions reliably available

The root guide previously exceeded Codex's default 32 KiB combined project
instruction budget and was truncated mid-rule. Aim for roughly 8 to 12 KiB
at the root. Measure the combined root and scoped files along relevant
directory paths. Leave headroom. Give agents starting at the repository root
explicit directions to read the right scoped guide before touching a subsystem.
Do not assume that every nested file is loaded automatically.

Retain shared workflow, authorization, scope exclusions, broker safety,
evidence standards, terminology and a concise validation map at the root.
Move specialized procedures, including detailed plan-authoring instructions
if useful, behind task-specific links. Preserve the access rules at the root.
Use existing guides where practical. Create a new guide only for a distinct
responsibility. Check instructions for someone working on Book, Controller,
components and an external strategy.

Correct known drift. Compare the codebase map's descriptions of active-order
position mismatches and initial protection versus roll recovery with
`haymaker/controller/sync_coordinator.py`. Preserve the distinction between
a scheduled deferral and the bounded comparison during explicit sync.

### Establish the public documentation standard

Use the existing Sphinx autodoc and Napoleon setup. Inventory public
Atom-derived components through the public exports, including indirect
subclasses, and check `Atom` and `Pipe` separately. Inspect
`tests/test_component_docstrings.py` before adding checks. Existing coverage
of a nonempty docstring alone cannot establish that the API is usable.

Ensure every public Atom component has its own useful class docstring and
appears in the published reference. Cover purpose, construction, inputs,
outputs, relevant state and lifecycle, restrictions, a minimal use or example
link, and supported customization where applicable. Include the relevant
public methods, properties and override hooks. Document inherited behaviour
once and explain subclass differences. Avoid rigid boilerplate.

Audit existing examples before adding new ones. Provide a discoverable path
for building and subclassing components, including a custom Atom,
`SignalModel`, `PandasSignalModel`, an allocator, `Portfolio`, a bracket leg
and an execution model. Explain which hooks users supply, what they return
and which responsibilities stay with the framework. Use composition or a
protocol where that is the supported extension mechanism. Reuse tested
example source in Sphinx where practical. Step 02 owns examples specific to
the new rolling settings and wrapper registration.

Use the terminology reference across modules, classes, methods, properties,
arguments, diagnostics, configuration, examples, tests and guidance. Correct
documentation drift. Report proposed API renames separately. Preserve
literal broker messages and externally defined identifiers.

### Establish testing guidance

Require realistic offline evidence. Explain what a recorded broker observation,
the installed wrapper and a simulation can each establish. For a state
transition that affects later operations, exercise the next meaningful action.
For example, after a failed optional exit restoration, verify that a protected
position can still close. Check submitted orders and resulting holdings.
Use restart tests for durable effects. Prefer extending a realistic scenario
over multiplying flag checks. Encourage deletion of redundant coverage while
preserving each distinct guarantee.

## Verification and report

Check links and navigation, instruction byte counts and public component
coverage. Run the relevant terminology and documentation checks and the
repository's strict Sphinx build with output outside the checkout. Verify
representative rendered class pages and extension examples. Report any
external inventory or tool failure without suppressing warnings. Keep tests
offline and respect the repository's exclusions.

Return a concise map of where each category now lives, before and after
instruction sizes, contradictions corrected, public APIs and examples
verified, checks run and remaining gaps. Identify the exact maintained pages
and examples step 02 must update. Leave the repository usable by a fresh agent
without access to the conversation that produced these prompts.
