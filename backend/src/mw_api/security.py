"""Argon2id password hashing, username/password policy, and HS256 JWT helpers."""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerifyMismatchError

# OWASP Password Storage Cheat Sheet minimum recommendation for Argon2id:
# memory_cost = 19456 KiB (19 MiB), time_cost = 2 iterations, parallelism = 1.
ARGON2_MEMORY_COST_KIB = 19456
ARGON2_TIME_COST = 2
ARGON2_PARALLELISM = 1

MIN_PASSWORD_LENGTH = 10
MAX_PASSWORD_LENGTH = 128
USERNAME_REGEX = re.compile(r"^[a-z0-9_.-]{3,32}$")

PASSWORD_HASHER = PasswordHasher(
    time_cost=ARGON2_TIME_COST,
    memory_cost=ARGON2_MEMORY_COST_KIB,
    parallelism=ARGON2_PARALLELISM,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)

# Valid Argon2id hash evaluated on unknown usernames to equalize login timing.
_DUMMY_ARGON2_HASH = PASSWORD_HASHER.hash("machinewatch-dummy-timing-guard-00")

# Static curated blocklist (~100 well-known weak passwords). This is NOT a breach check.
WEAK_PASSWORDS: frozenset[str] = frozenset(
    {
        "0000000000",
        "0123456789",
        "1111111111",
        "1231231231",
        "1234512345",
        "1234567890",
        "123456789a",
        "12345678910",
        "1q2w3e4r5t",
        "1qaz2wsx3edc",
        "2222222222",
        "3333333333",
        "4444444444",
        "5555555555",
        "6666666666",
        "7777777777",
        "8888888888",
        "9876543210",
        "9999999999",
        "aaaaaaaaaa",
        "abc1234567",
        "abcdefghij",
        "admin12345",
        "adminadmin",
        "administrator",
        "asdfghjkl;",
        "asdfghjkl1",
        "baseball12",
        "basketball",
        "batman1234",
        "changeme12",
        "chocolate1",
        "computer12",
        "correcthorse",
        "default123",
        "dragon1234",
        "football12",
        "freedom123",
        "hello12345",
        "helloworld",
        "iloveyou12",
        "industrial",
        "internet12",
        "jennifer12",
        "letmein123",
        "letmeinnow",
        "liverpool1",
        "machine123",
        "machinewatch",
        "maintenance",
        "master1234",
        "michael123",
        "monkey1234",
        "mustang123",
        "ninja12345",
        "pass123456",
        "passw0rd12",
        "password01",
        "password1!",
        "password12",
        "password123",
        "password1234",
        "password99",
        "pepperoni1",
        "pokemon123",
        "predictive",
        "princess12",
        "qwerty1234",
        "qwerty12345",
        "qwertyuiop",
        "qazwsxedc1",
        "root123456",
        "secret1234",
        "shadow1234",
        "soccer1234",
        "something1",
        "starwars12",
        "summer2024",
        "summer2025",
        "summer2026",
        "sunshine12",
        "superman12",
        "telemetry1",
        "test123456",
        "testing123",
        "thomas1234",
        "tiger12345",
        "trustno123",
        "trustnoone",
        "welcome123",
        "welcome1234",
        "whatever12",
        "winter2024",
        "winter2025",
        "winter2026",
        "zaq12wsx3e",
        "zxcvbnm123",
        "correcthorsebatterystaple",
        "passphrase",
        "demo123456",
    }
)


class AuthenticationError(Exception):
    """Raised when credentials or JWT authentication fail."""


def normalize_username(raw: str) -> str:
    """Normalize a username to lowercase and validate ^[a-z0-9_.-]{3,32}$."""
    normalized = raw.strip().lower()
    if not USERNAME_REGEX.fullmatch(normalized):
        raise ValueError(
            "Username must be 3–32 characters using lowercase letters, digits, '_', '.', or '-'."
        )
    return normalized


def validate_password_policy(password: str, normalized_username: str) -> None:
    """Validate password length (10-128), non-equality with username, and static blocklist."""
    if len(password) < MIN_PASSWORD_LENGTH or len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must be between {MIN_PASSWORD_LENGTH} and {MAX_PASSWORD_LENGTH} characters."
        )
    lowered = password.lower()
    if lowered == normalized_username or password.strip().lower() == normalized_username:
        raise ValueError("Password cannot be the same as the username.")
    if lowered in WEAK_PASSWORDS:
        raise ValueError("Password is too common; choose a less predictable passphrase.")


def hash_password(password: str) -> str:
    """Hash a plaintext password using OWASP-minimum Argon2id parameters."""
    return PASSWORD_HASHER.hash(password)


def verify_password(password: str, stored_hash: str) -> tuple[bool, bool]:
    """Verify password against stored hash (using embedded params) and check rehash need."""
    try:
        PASSWORD_HASHER.verify(stored_hash, password)
    except (VerifyMismatchError, InvalidHashError):
        return False, False
    return True, PASSWORD_HASHER.check_needs_rehash(stored_hash)


def run_dummy_verify(password: str) -> None:
    """Execute an Argon2id verify pass against a dummy hash for unknown accounts."""
    verify_password(password, _DUMMY_ARGON2_HASH)


def create_access_token(
    user_id: uuid.UUID,
    secret: str,
    expires_minutes: int,
    *,
    now: datetime | None = None,
) -> tuple[str, int]:
    """Create an HS256 JWT access token with sub, iat, exp, and jti claims."""
    issued_at = now or datetime.now(UTC)
    expires_delta = timedelta(minutes=expires_minutes)
    expires_at = issued_at + expires_delta
    payload = {
        "sub": str(user_id),
        "iat": int(issued_at.timestamp()),
        "exp": int(expires_at.timestamp()),
        "jti": uuid.uuid4().hex,
    }
    token = jwt.encode(payload, secret, algorithm="HS256")
    return token, int(expires_delta.total_seconds())


def decode_access_token(token: str, secret: str) -> uuid.UUID:
    """Decode and validate an HS256 JWT token, returning the subject user UUID."""
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            options={"require": ["exp", "sub"]},
        )
        return uuid.UUID(str(payload["sub"]))
    except (jwt.InvalidTokenError, KeyError, TypeError, ValueError) as exc:
        raise AuthenticationError("Invalid or expired authentication token.") from exc
