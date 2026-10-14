import hashlib
import hmac
import secrets

from app.config import settings

# Letters and numbers that are hard to confuse (no 0/O or 1/I)
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def new_enrollment_code() -> str:
    """A random code like K7QM-3XPA, printed on the discharge sheet."""
    raw = "".join(secrets.choice(CODE_ALPHABET) for _ in range(8))
    return f"{raw[:4]}-{raw[4:]}"


def normalize_code(code: str) -> str:
    """Treat 'k7qm 3xpa' and 'K7QM-3XPA' as the same code."""
    return code.replace("-", "").replace(" ", "").upper()


def hash_secret(value: str) -> str:
    """Scramble a code with the secret key before saving or comparing it."""
    return hmac.new(settings.secret_key.encode(), value.encode(), hashlib.sha256).hexdigest()
