# LiteratureLab — Repository Agent Instructions

These instructions govern automated and assisted engineering work in this repository. They sit alongside [SPEC.md](SPEC.md) and [CONSTRAINTS.md](CONSTRAINTS.md), which define the controlling project contract and quality bar.

## 1. Controlling Documents & Discovery

- Read `SPEC.md`, `CONSTRAINTS.md`, `pyproject.toml`, `requirements.txt`, `tests/conftest.py`, and the relevant source and test files before planning or editing.
- Follow the repository's actual files rather than assuming external paths, skills, or tooling exist.
- Treat `evals/AGENT_BEHAVIOUR.md` and `evals/*.yaml` as a frozen specification and evaluation contract for future contextual work, never as production prompt material or permission to hardcode answers.

## 2. Scope, Stage Control & Minimal Change

- Work only within the explicitly approved stage and scope. Do not silently advance to a later stage.
- Prefer the smallest correct change: reuse existing modules, SQLite schemas, tests, and dependencies rather than adding new frameworks, abstractions, or sweeping rewrites.
- Preserve existing one-shot API behaviour (`/api/search`, `/api/ask`), saved research notes, and historical evaluation reports under `reports/` (never overwrite historical artefacts).

## 3. Verification, Test-First Evidence & Credential Isolation

- Capture test-first evidence where relevant: run baseline tests before changes, or demonstrate a failing regression on unchanged code before fixing it. Never weaken, skip, or delete tests to achieve a green run.
- Keep offline tests strictly isolated: never read `.env`, embed credentials, or make live provider calls in automated tests. `tests/conftest.py` blocks `literaturelab.providers.subprocess.run`; also clear provider environment variables in isolated test runs.
- Do not run `Setup.ps1`, `scripts/evaluate.py --live`, `scripts/reindex.py`, or live browser checks against personal runtime data without explicit authorisation.
- Run `python -m pytest -q` and `python scripts/check_loc.py` before declaring local work ready.

## 4. Physical & AST LOC Limits

Run `python scripts/check_loc.py` from the repository root. Limits (including blank lines, comments, and docstrings; excluding trailing newline):

- Production Python (`literaturelab/**/*.py`): <= 300 lines per file; <= 2,320 lines total.
- Production JavaScript (`web/**/*.js`): <= 300 lines per file.
- Production HTML/CSS (`web/**/*.html`, `web/**/*.css`): <= 400 lines per file after readable formatting.
- Tests and scripts (`tests/**/*.py`, `scripts/**/*.py`): <= 400 lines per file.
- Python functions and methods: <= 80 AST lines (including decorators).

Existing baseline overages (`literaturelab/core.py`, `literaturelab/synthesis.py`, and five existing functions) and packed `web/` files are grandfathered in `scripts/check_loc.py` with zero-growth caps. Do not add new exceptions or use artificial line packing/semicolon chains to evade limits.

## 5. Publication, Review & Audit

- Do not push, open or merge PRs, or publish to GitHub without explicit owner authorisation.
- Before requesting human review, complete an independent review (separate session/context where required) and a requirement-by-requirement backwards audit distinguishing verified current results from historical reports.
- Use plain English and British spelling in repository documentation.
