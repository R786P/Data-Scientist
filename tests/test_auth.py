"""Tests for the auth/session helpers in ``core.auth``.

They run against the throwaway SQLite database configured in ``conftest.py``.
"""

import pytest

from core import auth
from core.database import SessionLocal


@pytest.fixture()
def admin_id():
    auth.create_default_admin()
    db = SessionLocal()
    try:
        user = db.query(auth.User).filter_by(username="admin").first()
        assert user is not None
        return user.id
    finally:
        db.close()


def test_default_admin_is_created_with_pro_plan(admin_id):
    assert auth.get_user_plan(admin_id) == "pro"


def test_session_token_lifecycle(admin_id):
    token = auth.create_session_token(admin_id)
    assert len(token) == 64

    assert auth.validate_session_token(admin_id, token) is True
    auth.invalidate_session(admin_id)
    assert auth.validate_session_token(admin_id, token) is False


def test_unknown_token_is_rejected(admin_id):
    assert auth.validate_session_token(admin_id, "not-a-real-token") is False


def test_set_user_plan_updates_plan(admin_id):
    auth.set_user_plan(admin_id, "free")
    assert auth.get_user_plan(admin_id) == "free"

    auth.set_user_plan(admin_id, "pro")
    assert auth.get_user_plan(admin_id) == "pro"


def test_unknown_user_gets_free_plan():
    assert auth.get_user_plan(999_999) == "free"
