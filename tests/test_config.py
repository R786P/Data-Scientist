"""Tests for centralised secret handling in ``core.config``."""

import pytest

from core import config


@pytest.fixture(autouse=True)
def _clear_production_flags(monkeypatch):
    monkeypatch.delenv("FLASK_ENV", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    for flag in config._PRODUCTION_FLAGS:
        monkeypatch.delenv(flag, raising=False)


def test_explicit_secret_key_is_used(monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "unit-test-secret")
    assert config.get_secret_key() == "unit-test-secret"


def test_development_secret_key_is_random(monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    first = config.get_secret_key()
    second = config.get_secret_key()
    assert len(first) == 64
    assert first != second


def test_production_requires_secret_key(monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.setenv("FLASK_ENV", "production")
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        config.get_secret_key()


def test_admin_password_from_env(monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "s3cret")
    assert config.get_admin_password() == "s3cret"


def test_admin_password_generated_in_development(monkeypatch):
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    password = config.get_admin_password()
    assert password
    assert len(password) >= 16


def test_admin_password_required_in_production(monkeypatch):
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    monkeypatch.setenv("FLASK_ENV", "production")
    with pytest.raises(RuntimeError, match="ADMIN_PASSWORD"):
        config.get_admin_password()


def test_guest_mode_allowed_in_development_by_default(monkeypatch):
    monkeypatch.delenv("ALLOW_GUEST_MODE", raising=False)
    assert config.allow_guest_mode() is True


def test_guest_mode_disabled_in_production_by_default(monkeypatch):
    monkeypatch.delenv("ALLOW_GUEST_MODE", raising=False)
    monkeypatch.setenv("FLASK_ENV", "production")
    assert config.allow_guest_mode() is False


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
def test_guest_mode_explicitly_enabled(monkeypatch, value):
    monkeypatch.setenv("FLASK_ENV", "production")
    monkeypatch.setenv("ALLOW_GUEST_MODE", value)
    assert config.allow_guest_mode() is True


@pytest.mark.parametrize("value", ["0", "false", "FALSE", "no", "off"])
def test_guest_mode_explicitly_disabled(monkeypatch, value):
    monkeypatch.delenv("FLASK_ENV", raising=False)
    monkeypatch.setenv("ALLOW_GUEST_MODE", value)
    assert config.allow_guest_mode() is False
