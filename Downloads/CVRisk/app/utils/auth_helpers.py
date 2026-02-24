# app/utils/auth_helpers.py

import bcrypt
import secrets
import hashlib
from datetime import datetime, timedelta

# -------------------------------------------------
# PASSWORD HASHING
# -------------------------------------------------
def hash_password(password: str) -> str:
    """
    Hashes a plaintext password using bcrypt.
    """
    if not password or not isinstance(password, str):
        raise ValueError("Password must be a non-empty string")

    hashed = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt(rounds=12)  # secure & performant
    )
    return hashed.decode("utf-8")


def verify_password(password: str, hashed_password: str) -> bool:
    """
    Verifies a plaintext password against a stored bcrypt hash.
    """
    try:
        return bcrypt.checkpw(
            password.encode("utf-8"),
            hashed_password.encode("utf-8")
        )
    except Exception:
        # Never leak auth errors
        return False


# -------------------------------------------------
# PASSWORD RESET TOKEN (OPTIONAL, REVIEW-SAFE)
# -------------------------------------------------
def generate_reset_token() -> str:
    """
    Generates a secure random token for password reset.
    """
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    """
    Hashes reset tokens before storing (same principle as passwords).
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def token_expiry(hours: int = 1) -> datetime:
    """
    Returns expiry time for reset tokens.
    """
    return datetime.utcnow() + timedelta(hours=hours)