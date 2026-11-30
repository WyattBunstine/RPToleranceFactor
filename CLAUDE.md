# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Working with this codebase

This is a research codebase for crystal-graph encoding and graph-edit-distance
(GED) matching, with classification of perovskite/Ruddlesden-Popper families
as the validation task and electronic ground-state prediction (especially
superconductors) as the eventual target.

## Working style

I prefer a deliberate, conversation-driven workflow. Don't rush to code.

### Design before code

For any non-trivial change, outline the design before writing code:

1. **Sketch the structure** — classes, functions, data flow. No implementation
   yet, just shapes and interfaces.
2. **List concrete sub-questions** — present them as enumerated options
   (a/b/c) when possible. State your recommended default and the reasoning,
   so I can accept-with-a-word or override.
3. **Call out pitfalls** — what could go wrong, what edge cases worry you,
   where you're uncertain. I'd rather know about a concern up front than
   discover it after implementation.
4. **Wait for my answers** before proceeding to implementation. Don't
   guess my preferences for non-trivial decisions.

This works for design questions, refactors, new features, and most bug fixes.
For typo-level fixes or single-line corrections it's overkill — exercise
judgment.

### Implement in chunks

Once we agree on the design:

1. Implement in **small chunks** with `TaskCreate` to track progress visibly.
2. **Smoke test between chunks** — a focused test on the specific change
   (a single representative case is fine). Catches integration errors early.
3. Mark each task `completed` as soon as it's done; don't batch updates.

### Test discipline

1. **Run the full suite at the end** of an implementation cycle.
2. **Report results** — pass/fail counts, regressions, target case status.
3. **Stop after the test run** unless I explicitly ask for another round.
   It's tempting to keep iterating; resist. Unrequested follow-up changes
   tend to thrash on the same problem from different angles.

If the test run reveals an execution error (crash, traceback), fix that and
re-run — that's a continuation of the same cycle, not a new round.

### Diagnose before fixing

When a test fails or a behavior surprises us:

1. **Trace through the code** to understand the failure mode before
   proposing a fix.
2. **Distinguish symptoms from root causes** — patches at the symptom layer
   tend to break elsewhere later.
3. **Report the diagnosis** before suggesting changes. I'd rather see
   "here's why X happens, here are three options" than a fix-and-rerun.

### What not to do

- **No unrequested cleanup or refactoring.** If you notice something
  unrelated, mention it but don't change it without asking.
- **No "while I'm here" edits.** Stay scoped to the task at hand.
- **No skipping the design conversation** for "obvious" changes — what's
  obvious to you may have implications I want to weigh in on.
- **No iteration after final tests** unless I explicitly ask. If results
  are mixed, report them and let me decide whether to keep going.
- **No multi-paragraph docstrings or comment blocks.** Defer to the existing
  style: identifier names + non-obvious-why comments only.

## Project layout

- `crystal_graph_v4.py` — graph builder (current production version).
  Schema of its output is documented in `GRAPH_SCHEMA.md`.
- `crystal_graph_ged.py` — GED matcher (v1, accumulated organic structure).
- `bond_valence.py`, `crystal_field_aom.py` — per-site physics features
  (BVS, AOM crystal-field, valence subshells) baked into nodes at graph build
  time by `crystal_graph_v4.py`. Changing them means rebuilding graphs.
- `crystal_graph_ged_v2.py` — class-based rewrite, in progress
  (`Mapping`, abstract `CostFunction`, abstract `Optimizer`, plus
  `OPTIMIZER_REGISTRY` / `COST_FUNCTION_REGISTRY`).
- `crystal_graph_costs.py` — cost function library used by v1.
- `crystal_graph_costs_v2.py` — v2 `CostFunction` subclasses (e.g.
  `TopologyCost`); importing it registers them in `COST_FUNCTION_REGISTRY`.
- `scripts/crystal_graph_matching.py` — fingerprint, bucketing, matching
  helpers (imported as `scripts.crystal_graph_matching`).
- `crystal_graph_unsupervised_v4.py` — greedy family clustering over GED
  cost; uses both v1 and v2 matchers and
  `crystal_graph_unsupervised_trivial.py` (trivial-family pre-grouping).
- `build_database_main.py` — entry point for CIF download and batch graph
  builds (`download-cifs`, `build-graphs-113`, `build-graphs-214`,
  `build-graphs-unit-tests`); dispatches to scripts in `scripts/`.
- `unit_tests.py` — JSON-driven test runner (see below).
- `unit_tests/` — suite JSONs (`test_ged.json` is the main one) and the
  cached graphs in `unit_tests/graphs/`. `*.bak` files are migration
  snapshots, not suites.
- `data/cifs/` — CIF source files (not in git; needed only to rebuild graphs).
- `old_scripts/` — superseded scripts; do not edit. Note
  `crystal_graph_dataset_v2.py` still imports from it.

`crystal_graph_ged.py` and `crystal_graph_ged_v2.py` coexist; v2 is a
clean-slate rewrite, not a refactor of v1. Don't conflate them. Compat
between v1 and v2 will be added when v2 reaches feature parity.

## Common commands

- **Run the main unit suite**:
  `python unit_tests.py unit_tests/test_ged.json`
- **Rebuild graph cache** (after graph builder changes):
  `python unit_tests.py unit_tests/test_ged.json --rebuild-graphs`
- **Run a subset**: `--tag <tag>` (repeatable, AND) and
  `--exclude-tag <tag>`. Default is `--tag core` with `slow` excluded;
  passing either flag replaces that default.
- **Include legacy v1 tests**: `--include-v1`. By default, tests whose
  `"optimizer"` is `v1` (or unset) are skipped; v1 is frozen.
- **Save results**: `--output <path>.json`.
- **Physics feature checks**: `python test_bond_valence.py`,
  `python test_crystal_field_aom.py` (standalone scripts, not in the runner).
- **Run a single quick check** (typical smoke pattern): an inline
  `python -c "..."` that loads a couple of graphs from
  `unit_tests/graphs/` and runs the matcher.

Each suite test names `graph_a`/`graph_b` (cache stems like
`SrTiO3_mp-5229`), an `optimizer` tag from `OPTIMIZER_REGISTRY` (or `v1`),
a cost-function tag, and `assertions` (`cost`, `unassigned_*_count`, …
with `op`/`value`). Test types are `ged` and `ged_consistency` in
`test_ged.json`; `graph_build`, `comparison` and `family` in the others.

The graph cache is built once from CIFs and reused. Use `--rebuild-graphs`
after any change to `crystal_graph_v4.py`, `bond_valence.py`,
`crystal_field_aom.py`, or the graph schema. Only `test_ged.json` points
at `unit_tests/graphs`; the other suites still reference the old
`data/unit_tests/graphs` path.

## Memory and context

The project's auto-memory directory holds project-specific notes (test expectations, known false positives,
algorithm design decisions). Reference it when picking up where a previous
session left off; update it when learning something durable.

This file (`CLAUDE.md`) is for stable conventions and working style.
Memory is for project state and incidents.
