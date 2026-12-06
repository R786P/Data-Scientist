# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Offline pytest suite covering the core analysis helpers, ML fallbacks,
  auth/session flows, the `/api/*` blueprint, config, utilities and the full
  offline agent workflow (charts, exports, natural-language commands). **117
  tests, 77% coverage of `core/` + `utils/`.**
- GitHub Actions CI (tests + coverage, advisory lint and dependency audit) and
  Dependabot configuration.
- `.env.example`, `SECURITY.md`, `CONTRIBUTING.md`, `docs/ARCHITECTURE.md`,
  `docs/TESTING.md`, `docs/THREAT_MODEL.md` and `docs/REFACTOR_PLAN.md`.
- `pyproject.toml` with pytest/ruff/coverage configuration, a `Makefile` and a
  pre-commit config.
- Pinned `requirements.lock` and `requirements-dev.txt`.
- `core/paths.py` for writable runtime paths; charts and exports now work on
  Android/Termux where `/tmp` does not exist.

### Changed

- Centralised secret handling in `core/config.py`; the hardcoded `SECRET_KEY`
  and `admin123` fallbacks were removed. Production now fails closed when the
  variables are missing.
- Guest mode is now gated by `ALLOW_GUEST_MODE`: enabled in development,
  disabled by default in production, and explicitly overridable either way.
- Replaced print-only error handling with structured logging and typed
  exceptions in `core/auth.py`, `core/agent.py`, `core/ml.py` and
  `utils/pdf_generator.py`.
- Fixed `forecast_time_series` for newer statsmodels by passing
  `initialization_method`.
- Expanded the README with setup, structure, configuration, testing and
  security sections.

### Fixed

- Removed a stray `if __name__ == '__main__'` block in the middle of `app.py`
  that stopped all later routes from being registered when running
  `python app.py`.
- Replaced hardcoded `/tmp` paths so plotting, Excel/CSV/HTML exports, uploads
  and generated videos work on Android/Termux.
- Fixed categorical bar charts under pandas 3 (string dtype) and dashboard
  box plots under matplotlib 3.9+ (`tick_labels` replacement).

### Security

- Removed hardcoded secret/password fallbacks and added a deployment hardening
  checklist plus a lightweight threat model.
- Guest mode no longer bypasses authentication in production by default.
