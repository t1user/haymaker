# Implementation plans

Apply the [root access and commit rules](../../AGENTS.md#implementation-plans) before opening a plan.

- Give each multi-stage implementation plan its own directory directly
  under `docs/agents/plans/`. Routine task planning does not require a saved plan.
- Split each plan into ordered stages. Save each stage in a separate numbered
  Markdown file, such as `stage-01-order-identity.md`. Apart from `overview.md`,
  each file in the directory represents one stage. Each stage represents
  one logical commit.
- Plans record design decisions and implementation work. Keep authoritative
  project documentation and applicable `AGENTS.md` files current separately.
- Start each directory name with the next consecutive number.

## Plan overview

- When creating a plan, write `overview.md` for an independent reviewer.
  Aim for 200 words or fewer. Use three short sections and leave stage
  summaries and implementation steps in the stage files.
  - **Objectives** describe the problem and what should change for users
    or the system.
  - **Limits** identify what must stay unchanged, which constraints apply
    and what the plan excludes.
  - **Acceptance checks** give an observable result for each objective and
    a way to verify it. Include checks for behavior that must be preserved.
- After plan approval, revise the overview only if the user explicitly
  approves a change to the objectives, limits or acceptance checks.
  Keep implementation progress and actual results out of the overview.

## Creating and maintaining plans

- In each stage file, document the agreed design, scope, dependencies,
  implementation requirements and validation criteria. Give the stage
  enough context for execution in a separate session.
- Revise drafts as the user makes decisions. Distinguish agreed decisions
  from proposals and open questions.
- A request to implement a plan or one of its stages authorizes an initial
  commit if the plan has uncommitted changes. Before making implementation
  edits, commit only the plan files. Follow the commit rules in the [root guide](../../AGENTS.md#workflow-and-scope).
- During implementation, follow the approved design. Discuss material
  deviations with the user and obtain agreement before implementing them.
- As you implement agreed changes, update all affected stage files, including
  earlier and later stages, to reflect the revised design and actual code.
  Record significant changes and their rationale. Leave unrelated stages
  untouched.
- End each stage with one commit after the required checks pass and before
  starting the next stage. Follow the commit rules under Workflow and scope.
  Explicit authorization to commit each stage covers all requested stages.
  Without commit authorization, leave the stage uncommitted for review.

## Reviewing plan implementation

- When the user asks you to review the implementation of a plan, read
  `overview.md` first if present, then read all stages.
- Check the code and tests against the plan's objectives, limits and stage
  requirements. Flag any objective the staged work left unmet.
- For each acceptance check, report whether it passed, failed or remains
  unverified. Cite the evidence or explain what is missing.
