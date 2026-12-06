# Refactor Plan: Splitting `app.py`

`app.py` is currently ~20.9k lines, ~18.1k source LOC and contains roughly 318
routes and 340 top-level functions. That is the single biggest maintainability
and reviewability problem in the repository. This plan keeps behaviour stable by
moving code in small, test-backed steps.

## Guardrails

- **No behaviour changes in refactor PRs.** Move code, keep responses identical.
- **One section per pull request.** Never mix a feature with a move.
- **Characterisation tests first.** Add an endpoint test before moving a route.
- **Keep the app runnable at every commit.** `python app.py` must still boot.
- **Use blueprints with explicit dependencies.** Avoid importing `app.py` from
  new modules (circular imports).

## Target Layout

```text
app.py                     # create_app(), extension setup, blueprint registration
core/
  config.py                # secret/env handling (done)
  runtime.py               # shared state: agent instance, upload dir, extensions
  blueprints/
    auth.py                # /login, /register, /logout, OTP
    admin.py               # /admin/*
    uploads.py             # /upload, /chat, downloads
    charts.py              # /charts*, /plot.png
    content.py             # screen posts, music, video
    analytics.py           # stats, analytics, scheduled posts
    ml.py                  # ML/MLOps routes
    learning.py            # learning/cloud/productivity routes
    seo.py                 # sitemap, robots, public pages
  services/
    agent_service.py       # thin wrappers around DataScienceAgent
    report_service.py      # CSV/Excel/HTML/PDF generation
    payment_service.py     # UPI / screenshot review
```

## Phases

### Phase 0 — Baseline (done)

- Add an offline pytest suite, CI and lint config.
- Centralise secret handling in `core/config.py`.
- Replace print-only error handling in shared modules.

### Phase 1 — Shared runtime

- Extract the globally mutated objects (`agent`, `df`, upload directory,
  login manager, scheduler) into `core/runtime.py`.
- Keep `app.py` importing them so existing references keep working.

### Phase 2 — Auth and admin

- Move auth/session/OTP routes into `core/blueprints/auth.py`.
- Move admin routes into `core/blueprints/admin.py`.
- Add Flask test-client tests for every moved route.

### Phase 3 — Upload, chat and exports

- Move `/upload`, `/chat`, `/download/*` and chart routes.
- Move report generation into `core/services/report_service.py`.

### Phase 4 — Feature sections

- Move the remaining section-comment blocks (screen/music/video, analytics,
  ML/MLOps, learning, cloud, productivity, SEO) one at a time.
- Each PR should remove at least ~1,000 lines from `app.py`.

### Phase 5 — Enforcement

- Once `app.py` is below 1,000 lines, enable the full ruff rule set for the
  extracted modules and tighten the baseline for `app.py`.
- Add a CI check that fails if any Python file exceeds 1,000 LOC.

## Success Criteria

- `app.py` under 1,000 lines and contains only application assembly.
- Every blueprint has tests that run without external credentials.
- No circular imports between blueprints and `app.py`.
- `pytest` and `ruff` remain green throughout.
