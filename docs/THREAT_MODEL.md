# Threat Model

This document records the current security assumptions for Data-Scientist. It
is intentionally lightweight and should be revisited whenever a new public
route, integration or background job is added.

## Scope

- Flask web application (`app.py`) and the standalone `/api/*` blueprint.
- Authentication, guest sessions and subscription checks.
- File uploads and generated artifacts (CSV/Excel, charts, PDFs).
- LLM integration (`core/agent.py`) and pre-trained model inference
  (`core/ml.py`).
- Outbound integrations: Gmail SMTP, Resend, Hugging Face, web push.

Out of scope: the security of third-party providers, browser extensions and the
hosting platform itself.

## Assets

| Asset | Why it matters |
| --- | --- |
| Uploaded datasets | May contain personal or business-sensitive data. |
| User accounts and sessions | Control access to dashboards and stored queries. |
| API keys (`GROQ_API_KEY`, SMTP, Hugging Face) | Abuse leads to cost and data exposure. |
| Pre-trained models (`models/*.pkl`) | Tampering changes inference results. |
| Generated reports | May embed sensitive data. |

## Actors

- **Guest user** — unauthenticated visitor using the guest-friendly mode.
- **Registered user** — authenticated account with a subscription plan.
- **Admin** — manages users, payments and content.
- **Buyer/licensee** — evaluates or reuses the code.
- **External attacker** — targets public routes, uploads and integrations.

## Trust Boundaries

1. Browser → Flask (`app.py`): all request data is untrusted.
2. Flask → database: SQLAlchemy parameterises queries, but raw SQL must be
   reviewed.
3. Flask → LLM provider: prompts may contain user data; responses are untrusted.
4. Flask → filesystem: uploads and generated files must stay inside the upload
   or static directory.
5. Flask → outbound HTTP (real-time feeds, Hugging Face): URLs can be attacker
   controlled (SSRF risk).

## Key Threats and Status

| Threat | Example | Current status |
| --- | --- | --- |
| Auth bypass | Guest override of `login_required` | **Mitigated by default** — guest mode is disabled in production; setting `ALLOW_GUEST_MODE=true` reopens it by design. |
| Hardcoded secrets | Default `SECRET_KEY` / `admin123` | **Mitigated** — centralised in `core/config.py`; production fails closed, dev generates random values. |
| Credential leakage | Committing `.env` | **Mitigated** — `.env` is git-ignored; `.env.example` has placeholders only. |
| Prompt injection | Malicious CSV text drives the LLM | **Partially mitigated** — agent has a limited tool surface; review before enabling `allow_dangerous_code` in untrusted contexts. |
| Unsafe code execution | `execute_python_code` uses `eval` | **Open** — restricted builtins, but not a hardened sandbox. |
| File upload abuse | Huge or malicious uploads | **Partially mitigated** — 510 MB request cap and extension checks; add malware scanning for public deployments. |
| SSRF | `/api/realtime/fetch` accepts arbitrary URLs | **Open** — validate/allow-list outbound hosts before exposing publicly. |
| Dependency compromise | Outdated packages | **Partially mitigated** — lockfile + Dependabot + advisory `pip-audit` job. |
| Session fixation | Reused session tokens | **Partially mitigated** — single active token per user; rotate on login. |
| Information leakage in logs | Generated admin password logged in dev | **Accepted for local dev** — never enable dev logging in production. |

## Residual Risks

- The application is a large monolith; a route-by-route review is still needed.
- Guest mode intentionally removes an access-control boundary.
- Some integrations (email, push, LLM) require live credentials and are not
  exercised by the offline test suite.

## Review Triggers

Update this document when:

- a new public route or blueprint is added,
- a new outbound integration is introduced,
- authentication/authorisation logic changes,
- file upload or code execution behaviour changes.
