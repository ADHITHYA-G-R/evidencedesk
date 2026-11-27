"""Password hashing, user management and bearer sessions.

* Passwords: scrypt (standard library ``hashlib.scrypt``), per-user random salt,
  stored as ``scrypt$<n>$<r>$<p>$<salt b64>$<hash b64>``; constant-time compare.
* Sessions: 256-bit random bearer tokens returned once to the client; only the
  SHA-256 of a token is persisted, so a database leak does not yield usable
  tokens. Sessions expire after ``auth_session_hours`` and can be revoked.
* Throttling: after ``auth_max_failed_logins`` consecutive failures an account
  is locked for ``auth_lockout_seconds``. Unknown usernames take the same code
  path (a dummy hash is verified) to limit username probing.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models.user import USER_ROLES, AuthSession, User
from app.services.access import Principal

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
MIN_PASSWORD_LENGTH = 10
MAX_PASSWORD_LENGTH = 256
_USERNAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")


class AuthError(Exception):
    """Base class for authentication/authorization failures."""


class InvalidCredentialsError(AuthError):
    pass


class AccountLockedError(AuthError):
    pass


class UserValidationError(AuthError):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=SCRYPT_DKLEN
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def normalize_username(username: str) -> str:
    return username.strip().lower()


def validate_password(password: str) -> None:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise UserValidationError(f"Passwords must be at least {MIN_PASSWORD_LENGTH} characters.")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise UserValidationError(f"Passwords must be at most {MAX_PASSWORD_LENGTH} characters.")


def create_user(
    session: Session,
    *,
    username: str,
    password: str,
    role: str,
    department: str | None = None,
    display_name: str | None = None,
) -> User:
    normalized = normalize_username(username)
    if not _USERNAME_PATTERN.match(normalized):
        raise UserValidationError(
            "Usernames must be 2-64 characters: lowercase letters, digits, '.', '_' or '-'."
        )
    if role not in USER_ROLES:
        raise UserValidationError(f"Role must be one of: {', '.join(USER_ROLES)}.")
    validate_password(password)
    existing = session.scalar(select(User).where(func.lower(User.username) == normalized))
    if existing is not None:
        raise UserValidationError("A user with this username already exists.")
    user = User(
        id=str(uuid.uuid4()),
        username=normalized,
        display_name=(display_name or "").strip() or None,
        password_hash=hash_password(password),
        role=role,
        department=(department or "").strip() or None,
        is_active=True,
        failed_login_count=0,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


def principal_for(user: User) -> Principal:
    return Principal(
        user_id=user.id,
        username=user.username,
        role=user.role,
        department=user.department,
        display_name=user.display_name,
    )


@dataclass(frozen=True, slots=True)
class IssuedSession:
    token: str
    expires_at: datetime
    user: User


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def authenticate(session: Session, *, username: str, password: str) -> IssuedSession:
    normalized = normalize_username(username or "")
    user = session.scalar(select(User).where(func.lower(User.username) == normalized))
    now = _utcnow()
    if user is None or not user.is_active:
        verify_password(password or "", _DUMMY_HASH)
        raise InvalidCredentialsError("Invalid username or password.")
    locked_until = _as_aware(user.locked_until)
    if locked_until is not None and locked_until > now:
        raise AccountLockedError(
            "Too many failed sign-in attempts. Try again later or contact an administrator."
        )
    if not verify_password(password or "", user.password_hash):
        user.failed_login_count = (user.failed_login_count or 0) + 1
        if user.failed_login_count >= settings.auth_max_failed_logins:
            user.locked_until = now + timedelta(seconds=settings.auth_lockout_seconds)
            user.failed_login_count = 0
        session.commit()
        raise InvalidCredentialsError("Invalid username or password.")

    token = secrets.token_urlsafe(32)
    expires_at = now + timedelta(hours=settings.auth_session_hours)
    user.failed_login_count = 0
    user.locked_until = None
    user.last_login_at = now
    session.add(
        AuthSession(
            id=str(uuid.uuid4()),
            user_id=user.id,
            token_sha256=_token_digest(token),
            expires_at=expires_at,
        )
    )
    session.commit()
    session.refresh(user)
    return IssuedSession(token=token, expires_at=expires_at, user=user)


def resolve_session_user(session: Session, token: str) -> User | None:
    if not token:
        return None
    record = session.scalar(
        select(AuthSession).where(AuthSession.token_sha256 == _token_digest(token))
    )
    if record is None or record.revoked_at is not None:
        return None
    expires_at = _as_aware(record.expires_at)
    if expires_at is None or expires_at <= _utcnow():
        return None
    user = session.get(User, record.user_id)
    if user is None or not user.is_active:
        return None
    return user


def revoke_session(session: Session, token: str) -> None:
    record = session.scalar(
        select(AuthSession).where(AuthSession.token_sha256 == _token_digest(token))
    )
    if record is not None and record.revoked_at is None:
        record.revoked_at = _utcnow()
        session.commit()


def revoke_user_sessions(session: Session, user_id: str) -> None:
    now = _utcnow()
    for record in session.scalars(
        select(AuthSession).where(AuthSession.user_id == user_id, AuthSession.revoked_at.is_(None))
    ):
        record.revoked_at = now
    session.commit()
