"""Centralised secret/configuration helpers.

Keeping secret handling in one place means no module needs a hardcoded
fallback value that is public in the repository.
"""

import logging
import os
import secrets

logger = logging.getLogger(__name__)

# Environment variables set by common hosting platforms when they run in
# production. We fail closed when one of these is present but SECRET_KEY is
# missing.
_PRODUCTION_FLAGS = ("RENDER", "FLY_APP_NAME", "DYNO", "K_SERVICE")


def _is_production() -> bool:
    env = (os.getenv("FLASK_ENV") or os.getenv("ENV") or "").strip().lower()
    if env in {"production", "prod"}:
        return True
    return any(os.getenv(flag) for flag in _PRODUCTION_FLAGS)


def get_secret_key() -> str:
    """Return ``SECRET_KEY``, failing closed in production.

    In development a random per-process key is generated so sessions are never
    signed with a hardcoded value that is public in the repository.
    """
    key = (os.getenv("SECRET_KEY") or "").strip()
    if key:
        return key

    if _is_production():
        raise RuntimeError(
            "SECRET_KEY is not set. Set it in the environment before starting "
            "the app in production."
        )

    logger.warning(
        "SECRET_KEY is not set; generating a random development key. "
        "Sessions will reset when the process restarts."
    )
    return secrets.token_hex(32)


def allow_guest_mode() -> bool:
    """Return whether unauthenticated guests may use protected routes.

    Guest mode is a product feature for local/demo use. In production it is
    disabled by default, so a deployment must opt in explicitly with
    ``ALLOW_GUEST_MODE=true``. This keeps the secure path the default one.
    """
    value = (os.getenv("ALLOW_GUEST_MODE") or "").strip().lower()
    if value:
        return value in {"1", "true", "yes", "on"}
    return not _is_production()


def get_admin_password() -> str:
    """Return ``ADMIN_PASSWORD`` or generate a random one for local dev.

    Production must provide the variable explicitly; we never fall back to a
    default password there.
    """
    password = (os.getenv("ADMIN_PASSWORD") or "").strip()
    if password:
        return password

    if _is_production():
        raise RuntimeError(
            "ADMIN_PASSWORD is not set. Set it in the environment before "
            "starting the app in production."
        )

    password = secrets.token_urlsafe(18)
    logger.warning(
        "ADMIN_PASSWORD is not set; generated a random first-login admin "
        "password: %s",
        password,
    )
    return password
