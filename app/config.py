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

    # Require email/password accounts to verify their email before linking.
    require_verified_email: bool = False

    model_config = SettingsConfigDict(env_file=".env")


settings = Settings()
