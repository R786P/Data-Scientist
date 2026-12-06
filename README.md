# 🤖 Data Science AI Agent

An autonomous AI agent that performs real data scientist tasks — just give it a query in natural language and let it handle analysis, visualization, and insights generation.

> **🔴 Live demo:** <https://data-scientist-1ly9.onrender.com>  
> **Try without login:** <https://data-scientist-1ly9.onrender.com/use>  
> Free Render instance — first load can take 30–60 seconds while it wakes up.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-Agents-green)
![Google%20Colab](https://img.shields.io/badge/Google_Colab-Free-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## ✨ Features

- ✅ Load CSV/Excel files automatically
- ✅ Exploratory Data Analysis (shape, dtypes, missing values)
- ✅ Generate visualizations (histograms, bar charts)
- ✅ Execute pandas operations via natural language (`groupby`, `filter`, `sort`)
- ✅ Business insights in English/Hindi
- ✅ Zero-setup: Runs directly in Google Colab (mobile-friendly)
- ✅ Production-ready modular code

## 🚀 Quick Start

### Local Setup

```bash
# 1. Clone repository
git clone https://github.com/R786P/Data-Scientist.git
cd Data-Scientist

# 2. Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and set at least SECRET_KEY and GROQ_API_KEY

# 5. Run the app
python app.py
# open http://127.0.0.1:5000
```

### Deploy

`render.yaml` contains a Render blueprint (Python 3.11, Gunicorn, one worker).
Set `SECRET_KEY`, `DATABASE_URL` and `GROQ_API_KEY` in the hosting dashboard;
never commit them to the repository.

## 🧱 Project Structure

| Path | Purpose |
| --- | --- |
| `app.py` | Flask app, routes and request handlers (large legacy monolith) |
| `core/` | Agent, ML, auth, database models and offline analysis helpers |
| `utils/` | Email, PDF, logging and crypto helpers |
| `templates/`, `static/` | Server-rendered UI and browser assets |
| `models/` | Pre-trained `.pkl` models used for inference |
| `tests/` | Pytest suite for the offline helpers and API blueprint |
| `scripts/` | One-off operational scripts (e.g. admin bootstrap) |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the request flow and
module responsibilities.

## ⚙️ Environment Variables

A complete, safe template lives in [`.env.example`](.env.example). The most
important variables are:

| Variable | Required | Description |
| --- | --- | --- |
| `SECRET_KEY` | yes | Flask session signing key. Use a long random value. |
| `DATABASE_URL` | yes | SQLAlchemy URL. Falls back to SQLite for local development. |
| `GROQ_API_KEY` | yes | Groq key used by the LangChain agent. |
| `ADMIN_PASSWORD` | recommended | Password for the bootstrap admin user. |
| `ALLOW_GUEST_MODE` | optional | `true` allows unauthenticated guests. Defaults to on in development and off in production. |
| `GMAIL_EMAIL`, `GMAIL_APP_PASSWORD` | optional | SMTP credentials for email reports. |
| `HF_SPACE_URL`, `HF_API_TOKEN` | optional | Optional Hugging Face backend. |

`.env` is git-ignored. Copy `.env.example` and fill in your own values.

## 🧪 Tests

The test suite is fully offline: it uses a throwaway SQLite database and never
calls an LLM, mail provider or external API.

```bash
pip install -r requirements-dev.txt
pytest -q
```

For a pinned local environment, use `pip install -r requirements.lock` instead
of `requirements.txt`.

With coverage:

```bash
pytest --cov=core --cov=utils --cov-report=term-missing
```

See [`docs/TESTING.md`](docs/TESTING.md) for details.

## 🏗️ Architecture

- **Web layer** — `app.py` exposes the Flask routes and renders templates.
- **Agent layer** — `core/agent.py` wraps a LangChain/Groq pandas agent.
- **ML layer** — `core/ml.py` loads pre-trained models from `models/`.
- **Analysis helpers** — `core/domain.py`, `core/stats.py`, `core/evaluation.py`,
  `core/explain.py`, `core/pipeline.py`, `core/monitor.py`.
- **Data layer** — `core/database.py` defines SQLAlchemy models and the engine.
- **Auth** — `core/auth.py` implements users, sessions and subscription plans.

## 🔒 Security

Please read [`SECURITY.md`](SECURITY.md) before deploying. Secrets fail closed
in production, and guest access is disabled by default there (opt in with
`ALLOW_GUEST_MODE=true`). The large `app.py` monolith and a few integrations
still need review before any public, multi-tenant deployment.

## 🤝 Contributing

Contributions are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the
development workflow, test requirements and pull-request checklist.

## 📄 License

MIT — see [`LICENSE`](LICENSE).
