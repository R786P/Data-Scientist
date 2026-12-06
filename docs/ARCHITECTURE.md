# Architecture

## Overview

Data-Scientist is a Flask web application that exposes a natural-language data
science agent plus a set of offline analytics helpers.

```text
Browser
   │
   ▼
app.py (Flask routes, templates, session/guest handling)
   │
   ├── core/agent.py        LangChain + Groq pandas agent
   ├── core/ml.py           Pre-trained model inference (models/*.pkl)
   ├── core/database.py     SQLAlchemy engine + shared models
   ├── core/auth.py         Users, sessions, subscriptions
   ├── core/api_helpers.py  Standalone /api/* blueprint
   └── utils/               Email, PDF, crypto, logging
```

## Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `app.py` | Application entry point, HTTP routes, upload handling, guest sessions. Currently a large monolith (~18k LOC). |
| `core/agent.py` | Builds and runs the LangChain pandas agent; degrades gracefully when the LLM is unavailable. |
| `core/ml.py` | Loads `.pkl` models from `models/` and exposes forecasting/classification helpers. |
| `core/database.py` | Creates the SQLAlchemy engine, session factory and shared models. Creates tables at import time. |
| `core/auth.py` | User model, single-session tokens, admin bootstrap, subscription plans. |
| `core/api_helpers.py` | JSON API blueprint for forecasting, A/B tests and backend status. |
| `core/config.py` | Centralised secret/env handling; production fails closed on missing secrets and disables guest mode by default. |
| `core/paths.py` | Writable runtime paths (charts, exports) that work on Android/Termux where `/tmp` is absent. |
| `core/domain.py` | Retail/finance domain insights. |
| `core/stats.py` | t-tests, confidence intervals, correlation tests. |
| `core/evaluation.py` | Regression metrics and cross-validation. |
| `core/explain.py` | Simple explainability helpers. |
| `core/pipeline.py` | Auto-cleaning and scaling pipelines. |
| `core/monitor.py` | In-memory event log and health report. |
| `utils/security.py` | Fernet encrypt/decrypt helpers. |
| `utils/email.py` | Gmail SMTP report delivery. |
| `utils/pdf_generator.py` | ReportLab PDF report generation. |
| `utils/logging_config.py` | Logging bootstrap. |

## Request Flow

1. Flask receives a request in `app.py`.
2. Guest sessions are resolved from the signed Flask session; logged-in users
   come from Flask-Login.
3. Uploaded CSV/Excel data is stored in the database (`UserDataset`) or held in
   memory for the active agent.
4. The agent (`core/agent.py`) may call the Groq-backed LLM. If no key is
   configured, deterministic offline helpers are used where possible.
5. Results are persisted (`UserChart`, `UserQuery`) and rendered by
   `templates/`.

## Data Layer

`core/database.py` reads `DATABASE_URL` at import time and supports SQLite
(default, local) and PostgreSQL (production). `Base.metadata.create_all()` runs
on import. Models cover users, datasets, charts, sessions, subscriptions, OTPs,
scheduled posts, push subscriptions and payment screenshots.

## Configuration

All configuration is via environment variables. See `.env.example`. `.env` is
git-ignored. There is no secrets-manager integration yet.

## Known Design Debt

- `app.py` is a ~18k-line god file. Splitting it into blueprints/service modules
  is the highest-value refactor, but it is intentionally left untouched by the
  test/tooling additions so existing behaviour is preserved.
- Exception handling remains broad in places inside `app.py`.
- Some dependency pins target Python 3.11; the Termux/Python 3.14 environment
  may need `requirements.lock` adjusted.
- Guest mode still bypasses `login_required` when enabled. It is off by default
  in production, but enabling it removes the authentication boundary.
