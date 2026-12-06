# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `main` | ✅ |

## Reporting a Vulnerability

Please **do not** open a public issue for security problems. Use GitHub's
private vulnerability reporting flow (repository → **Security** →
**Advisories** → **Report a vulnerability**) and include:

- a description of the issue and its impact,
- steps to reproduce,
- the affected file(s) and commit/version,
- any suggested fix.

You should receive an acknowledgement within a few days.

## Known Security Limitations (read before deploying)

This repository supports an optional guest-friendly mode, but it is **not** a
hardened multi-tenant product. Known limitations:

1. **Guest mode bypasses authentication when enabled.** `app.py` swaps
   Flask-Login's `login_required` for a pass-through decorator only while guest
   mode is on. It is **off by default in production** and must be explicitly
   enabled with `ALLOW_GUEST_MODE=true`. When enabled, it is not an
   access-control boundary.
2. **Broad exception handling in the legacy monolith.** `app.py` still contains
   broad `try/except` blocks. The shared modules (`core/`, `utils/`) now use
   structured logging instead of print-only handling.
3. **No formal threat model for every route.** CSRF, rate limiting and tenant
   isolation have not been audited route-by-route. See
   [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) for the current model.
4. **Legacy session/auth design.** Sessions are tracked in the database with a
   single active token per user; review before exposing to untrusted users.

## Secret Handling

Secrets are read through `core/config.py`:

- `SECRET_KEY` is **required** in production. The app fails closed
  (`RuntimeError`) when a hosting platform is detected and the value is missing.
  In local development a random per-process key is generated instead of using a
  hardcoded fallback.
- `ADMIN_PASSWORD` is **required** in production. In local development a random
  first-login password is generated and logged once.
- `.env.example` documents every supported variable. `.env` is git-ignored.

## Deployment Hardening Checklist

- [ ] Set a unique, random `SECRET_KEY`
      (`python -c "import secrets; print(secrets.token_hex(32))"`).
- [ ] Set a strong `ADMIN_PASSWORD` and rotate the default admin password.
- [ ] Use PostgreSQL (`DATABASE_URL`) with SSL for production.
- [ ] Serve behind HTTPS and enable secure cookie flags.
- [ ] Leave `ALLOW_GUEST_MODE` unset (or `false`) in production so login is
      required; only enable it for demos where open access is intended.
- [ ] Run `pip-audit -r requirements.txt` and review the advisory CI job.
- [ ] Add rate limiting and CSRF protection to state-changing routes.
- [ ] Keep `.env` out of version control (it is git-ignored by default).
