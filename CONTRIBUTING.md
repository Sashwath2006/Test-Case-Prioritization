# Contributing to TCP

Thanks for your interest! TCP is an open-source, community-first project.
Contributions of all kinds are welcome: bug reports, new language adapters,
CI integrations, documentation improvements, and performance work.

---

## Table of Contents

- [Getting started](#getting-started)
- [Project layout](#project-layout)
- [Making a change](#making-a-change)
- [Tests](#tests)
- [Adding a new ingest adapter](#adding-a-new-ingest-adapter)
- [Code style](#code-style)
- [Submitting a PR](#submitting-a-pr)

---

## Getting started

```bash
git clone https://github.com/Sashwath2006/Test-Case-Prioritization.git
cd Test-Case-Prioritization
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test          # run the full test suite (should be green)
make lint          # ruff checks
```

Python ≥ 3.11 required.

---

## Project layout

```
src/tcp/
  core/            ← pure algorithmic core (no I/O)
    fusion/        ← FusionRanker: score = α·log P + β·log(ε+R) − γ·log C
    models/        ← FailureModel (XGBoost + expanding window)
    signals/       ← TestChange (R), TestCost (C), TestHistory
    eval/          ← temporal harness, metrics (APFD, APFDc, TTFF)
    explain/       ← one-line explanations per ranked test
    schema.py      ← common DataFrame schema (validate_pair)

  ingest/          ← I/O adapters → common schema
    junit_xml.py   ← JUnit XML (Maven, Gradle, pytest --junit-xml, Jest)
    pytest_json.py ← pytest --report-log JSONL
    generic_csv.py ← bring-your-own CSV
    rtptorrent.py  ← RTPTorrent dataset (research)
    change_context.py ← git diff + test blob tokens

  integrations/    ← CLI, pytest plugin, GitHub Action
    cli.py         ← tcp rank / observe / init / status
    oss_state.py   ← OSSState: persistent history + rank()
    runners/
      pytest_plugin.py ← pytest --tcp

experiments/       ← research experiments (E1–E7)
tests/             ← pytest test suite
docs/              ← documentation
```

---

## Making a change

1. Fork the repo and create a branch: `git checkout -b feat/my-feature`
2. Make your change — keep commits focused
3. Add or update tests (see [Tests](#tests))
4. Run `make lint test` — both must be green
5. Open a pull request

---

## Tests

```bash
make test                # full suite
pytest tests/test_your_new_file.py -v    # single file
```

All tests use synthetic data — no dataset download required. If you add a new
ingest adapter, write tests in `tests/test_<adapter>.py` using `tmp_path`.

---

## Adding a new ingest adapter

1. Create `src/tcp/ingest/<format>.py`
2. Implement a function `parse_<format>(path, *, level="class") -> list[dict]`
   — each dict must have: `test_id`, `failed`, `skipped`, `duration_s`, `methods_run`
3. Wire it into `cli.py` `_load_records()` under a new `--format` choice
4. Write `tests/test_<format>.py` with at least:
   - A synthetic file with known pass/fail cases
   - Verify `test_id`, `failed`, `duration_s` are correct
   - Verify class-level aggregation works (if applicable)
5. Update `docs/getting-started.md` with a usage example

---

## Code style

- Formatter: `ruff format` (line length 110)
- Linter: `ruff check` (E, F, W, I, UP, B, SIM rules)
- Type hints on all public functions
- Docstrings on all public classes and functions (NumPy style)
- No magic constants — name them

---

## Submitting a PR

- Title: `feat:`, `fix:`, `docs:`, `refactor:`, or `test:` prefix
- Description: what changes and why (not how — the code shows that)
- Link any related issues
- If you changed the schema or CLI flags, update `docs/getting-started.md`

For larger changes (new signal, new ranker variant, new language support),
open an issue first to discuss the approach before writing code.

---

## Questions?

Open a GitHub Discussion or file an issue with the `question` label.
