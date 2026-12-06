# Contributing

Thanks for taking the time to improve Data-Scientist!

## Development Setup

```bash
git clone https://github.com/R786P/Data-Scientist.git
cd Data-Scientist
python -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env   # fill in local values
```

## Running the App

```bash
python app.py
```

The app listens on `http://127.0.0.1:5000` by default.

## Tests

```bash
pytest -q
pytest --cov=core --cov=utils --cov-report=term-missing
```

The suite is offline by design (temporary SQLite DB, no LLM/mail calls). Add a
test with every behaviour change and keep new tests hermetic.

## Lint

```bash
ruff check core utils tests scripts
```

The baseline rule set is intentionally conservative while `app.py` is being
modularised. Please do not reformat unrelated code in the same pull request.

## Pull Request Checklist

- [ ] Tests added/updated and `pytest` passes locally.
- [ ] No secrets, API keys or `.env` files committed.
- [ ] Changes are focused; avoid mixing refactors with features.
- [ ] New environment variables are documented in `.env.example` and the README.
- [ ] `ruff check` is clean for the files you touched.

## Commit Messages

Use short, imperative subjects (e.g. `Add forecast API tests`). If a change is
large, explain the "why" in the body.
