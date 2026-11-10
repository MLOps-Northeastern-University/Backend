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

    # Web pages allowed to call the API from a browser: the care portal. The
    # portal's dev server by default; on Cloud Run, the portal's real address.
    # In .env, write it as a list: CORS_ORIGINS=["https://portal.example.org"]
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    model_config = SettingsConfigDict(env_file=".env")


settings = Settings()
