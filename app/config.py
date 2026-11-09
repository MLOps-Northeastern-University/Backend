from urllib.parse import urlsplit

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All settings for the API.

    On a laptop they come from the .env file. On Cloud Run they come from the
    service's environment variables and Secret Manager, so no code changes.
    """

    database_url: str
    secret_key: str

    # Path to the Firebase key file. Laptop only. Leave unset on Cloud Run,
    # where the service's own Google identity is used instead.
    firebase_credentials: str | None = None

    # Only used by scripts/get_firebase_token.py for testing.
    firebase_web_api_key: str | None = None

    # How long the one-time code on the discharge sheet stays valid.
    code_valid_hours: int = 72

    # Require email/password patient accounts to verify their email before linking.
    require_verified_email: bool = False

    # Staff must sign in with one of these methods ("password" = email and password).
    # A hospital single sign-on would add its own name here, like "microsoft.com".
    staff_sign_in_providers: list[str] = ["password"]

    # Staff email addresses must end with one of these hospital domains.
    # In .env, write it as a list: STAFF_EMAIL_DOMAINS=["mednova-hospital.org"]
    staff_email_domains: list[str] = ["mednova-hospital.org"]

    # Web addresses whose pages may call the API from a browser: the care portal.
    # Empty means no browser page can, which is right for a phone-only setup.
    # Each is a scheme and host, with a port if needed, and no path or trailing
    # slash: the browser sends exactly that and it must match exactly.
    # In .env, write it as a list: CORS_ORIGINS=["http://localhost:5173"]
    cors_origins: list[str] = []

    # The watch counts as off the wrist after this many minutes of near-total
    # stillness (every second under 0.01 g of movement). Long, so sleep still
    # counts as worn. scripts/compute_wrist_hours.py applies a change to stored hours.
    wrist_nonwear_minutes: int = 60

    # Laptop only, never on Cloud Run. Accept bearer tokens starting with "dev-"
    # as anonymous patients without asking Firebase, so a phone can test against
    # a local API before the team's Firebase project is set up.
    dev_auth: bool = False

    # Laptop only, never on Cloud Run. Serve the /dev page, which shows what the
    # phone sent and can send things back. It has no sign-in.
    dev_tools: bool = False

    model_config = SettingsConfigDict(env_file=".env")

    @field_validator("cors_origins")
    @classmethod
    def check_cors_origins(cls, origins: list[str]) -> list[str]:
        """Stop the API from starting with an address the browser would never
        match, or with "*", which would let any website call it."""
        for origin in origins:
            if origin == "*":
                raise ValueError('CORS_ORIGINS can\'t be "*". List the care portal\'s addresses.')
            parts = urlsplit(origin)
            if (
                parts.scheme not in ("http", "https")
                or not parts.hostname
                or parts.path
                or parts.query
                or parts.fragment
                or parts.username
            ):
                raise ValueError(
                    f"CORS_ORIGINS entry {origin!r} must be a scheme and host only, "
                    'like "https://portal.example.org" or "http://localhost:5173".'
                )
        return origins


settings = Settings()
