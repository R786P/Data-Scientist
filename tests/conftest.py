"""Shared pytest configuration for the Data-Scientist test suite.

This harness is additive only: it does not modify any production module.
Tests run fully offline against a throwaway SQLite database, so they never
touch a real Postgres/Neon database or call an external API.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

# Make sure the repository root is importable when pytest is run from anywhere.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# IMPORTANT: set the environment *before* any project module is imported.
# core.database reads DATABASE_URL at import time and creates tables eagerly.
_TMP_DIR = tempfile.mkdtemp(prefix="ds_agent_tests_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP_DIR) / 'test.db'}"
os.environ["SECRET_KEY"] = "test-secret-key-not-for-production"
os.environ.pop("ADMIN_PASSWORD", None)

# Keep the suite hermetic: never reach out to an LLM, mail or push provider.
for _offline_var in (
    "GROQ_API_KEY",
    "GOOGLE_API_KEY",
    "RESEND_API_KEY",
    "GMAIL_APP_PASSWORD",
    "HF_SPACE_URL",
    "HF_API_URL",
    "HF_API_TOKEN",
):
    os.environ.pop(_offline_var, None)

import pytest  # noqa: E402  (import after environment is configured)


@pytest.fixture(scope="session", autouse=True)
def _test_database():
    """Create the schema in the throwaway DB, then tear it down."""
    from core.database import Base, engine
    import core.auth  # noqa: F401  registers the auth ``users`` table

    # core.database create_all() runs before core.auth defines User, so run it
    # again once the auth models are registered.
    Base.metadata.create_all(bind=engine)
    yield
    try:
        Base.metadata.drop_all(bind=engine)
    except Exception:
        pass
    finally:
        shutil.rmtree(_TMP_DIR, ignore_errors=True)
