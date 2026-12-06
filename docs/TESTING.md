# Testing

## Quick Start

```bash
pip install -r requirements-dev.txt
pytest -q
```

Or via Make:

```bash
make test
```

## What the Suite Covers

The tests focus on the **offline, pure helpers** so they run anywhere without
credentials or network access:

- `tests/test_core_logic.py` — domain insights, regression metrics,
  explainability, statistical tests, preprocessing pipeline, monitor and crypto
  helpers.
- `tests/test_auth.py` — admin bootstrap, session-token lifecycle and
  subscription-plan changes against a temporary SQLite database.
- `tests/test_api_helpers.py` — `/api/forecast`, `/api/ab_test` and
  `/api/hf_status` using Flask's test client.
- `tests/test_config.py` — secret-key, admin-password and guest-mode handling.
- `tests/test_ml.py` — ML inference fallbacks and time-series forecasting.
- `tests/test_utils.py` — email, PDF generation and logging helpers.
- `tests/test_agent.py` — offline agent flows: data loading, column matching,
  charts/dashboards, exports, natural-language commands, Python execution and
  trend/segment/outlier helpers.

The suite currently contains **117 tests** and covers **77%** of `core/` +
`utils/` (the legacy `app.py` is excluded while it is modularised).

## Hermetic by Design

`tests/conftest.py`:

- creates a fresh temporary SQLite database and points `DATABASE_URL` at it
  **before** project modules are imported;
- clears LLM/mail/Hugging Face credentials from the environment;
- creates the schema once per session and drops it afterwards.

No test should make a real network call. If you add one, mock it. Generated
charts and exports use `core.paths.get_temp_dir()` (honours `DS_TMP_DIR`), so
tests work on Android/Termux where `/tmp` does not exist.

## Coverage

```bash
pytest --cov=core --cov=utils --cov-report=term-missing
```

Coverage is reported for `core/` and `utils/`. `app.py` is excluded while it is
being modularised.

## Adding Tests

1. Put new tests in `tests/test_*.py`.
2. Import only the module under test; avoid importing `app.py` (it starts the
   full Flask app and creates an engine).
3. Use `tmp_path` or the existing fixtures for filesystem work.
4. Prefer small, deterministic inputs.
5. Keep assertions behaviour-focused, not implementation-coupled.

## Continuous Integration

`.github/workflows/ci.yml` runs `pytest` on Python 3.11 on every push and pull
request, and runs an advisory `ruff` baseline check.
