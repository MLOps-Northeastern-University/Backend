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

    # The Firebase project that signs patients and staff in and sends the pushes. Needed on
    # Cloud Run, where Firebase would otherwise take the service's own project (team17-mlops-neu,
    # which has no Firebase) and refuse every sign-in. A key file names its project already.
    firebase_project_id: str | None = None

    # The Firebase web app's API key (not secret: Careportal's page has it too). Emails a new staff
    # member the link to choose a password (app/staff_directory.py); the test scripts sign in with it.
    firebase_web_api_key: str | None = None

    # The clinic the app's Get help and Care tab show: its name, the number to call, and when
    # someone answers. Set once for the deployment; a patient's own care team entry wins.
    # In .env: CLINIC_NAME="MedNova Movement Disorders Clinic", CLINIC_PHONE="+1 617 555 0142",
    # CLINIC_HOURS="Mon to Fri, 9 am to 5 pm"
    clinic_name: str | None = None
    clinic_phone: str | None = None
    clinic_hours: str | None = None
    # When appointments can be booked, in the clinic's time zone (staff_live.PATIENT_TIMEZONE): weekdays
    # from opens to closes, in slots of this many minutes. The Appointments tab offers the free ones.
    clinic_opens: str = "09:00"
    clinic_closes: str = "17:00"
    booking_slot_minutes: int = 30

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

    # Where a copy of each watch chunk goes for the inference engine (app/chunk_copies.py): a
    # folder, or gs://<project>-watch/chunks on Cloud Run. Unset: no copy, as on a laptop
    # without the engine. The chunks themselves stay in the database either way.
    watch_chunks: str | None = None

    # ---- scoring with the released model (app/scoring/) ----
    # The inference engine's address (Cloud Run service engine, MLModel infra/engine.tf): the
    # hours are scored there (app/engine.py, app/scoring/engine_scores.py). Unset, score-hours
    # scores in its own process with the settings below, as before the engine.
    engine_url: str | None = None
    # How often each patient's hours are scored through the engine, in minutes: 1, 5, 10, 15, 30
    # or 60 (app/scoring/pace.py). A patient's own pace (Live mode sets 1) wins over this.
    scoring_pace_minutes: int = 60
    # The Cloud Tasks queue the once-a-minute dispatch puts each patient due in, as
    # projects/<p>/locations/<region>/queues/<name>. Unset: the dispatch scores them itself.
    scoring_queue: str | None = None
    # The /internal/ calls (app/internal_auth.py): this API's own address, which their Google ID
    # tokens are made for, and the one account they may come from (backend-scheduler). Unset:
    # every internal call is refused.
    internal_url: str | None = None
    internal_caller: str | None = None
    # The MLModel repo's checkout: the Backend scores with its pipelines' own code (model_pipeline
    # and data_pipeline), so a model scores exactly as it was trained. /opt/mlmodel in the Docker
    # image; on a laptop, the checkout next to this one.
    mlmodel_dir: str = "../MLModel"
    # The model registry (a folder, or gs://bucket: the model pipeline's MODEL_REGISTRY) and the
    # model family. The Backend scores with the version its active.json names.
    model_registry: str = "gs://team17-mlops-neu-models"
    model_family: str = "parkinsons-risk"
    # harnet10's weights (a folder or gs:// path): never in git or the image, under its licence.
    harnet_dir: str = "gs://team17-mlops-neu-training-data/harnet10"
    # Where this machine keeps the bundle, harnet10 and harnet10's feature cache.
    scoring_cache_dir: str = ".scoring-cache"
    # Days of history before each scored hour: the patient baseline compares the patient with
    # their own last 7 days.
    scoring_history_days: int = 7
    # How far back to look for hours not scored yet, and how long after an hour ends to wait for
    # its last chunks before scoring it.
    scoring_lookback_hours: int = 48
    scoring_grace_minutes: int = 15
    # Where the nightly drift check writes a report when a retrain is due (a folder or gs:// path).
    # MLModel's drift workflow turns each into a GitHub issue (24 h to reject, then it retrains).
    drift_reports: str = "gs://team17-mlops-neu-training-data/drift"

    # ---- care portal and patient app ----
    # Send push notifications (Firebase Cloud Messaging) to the patient app: a type only, never
    # health data (app/push.py). Off on a laptop and in tests; on in the deployed API.
    push_enabled: bool = False
    # Where staff accounts live (app/staff_directory.py): "firebase" creates and changes real
    # Firebase accounts; "local" keeps them in the database only, for a laptop with DEV_AUTH and
    # for tests.
    staff_directory: str = "firebase"
    # Days a patient's monitoring data is kept after monitoring ends, then deleted by
    # scripts/end_and_purge.py. Visits and signed notes are clinical records and are kept.
    data_retention_days: int = 30

    # Laptop only, never on Cloud Run. Accept bearer tokens starting with "dev-"
    # as anonymous patients without asking Firebase, so a phone can test against
    # a local API before the team's Firebase project is set up.
    dev_auth: bool = False

    # Laptop only, never on Cloud Run. Serve the /dev page, which shows what the
    # phone sent and can send things back. It has no sign-in.
    dev_tools: bool = False

    model_config = SettingsConfigDict(env_file=".env")

    @field_validator("scoring_pace_minutes")
    @classmethod
    def check_scoring_pace(cls, value: int) -> int:
        if value not in (1, 5, 10, 15, 30, 60):
            raise ValueError("SCORING_PACE_MINUTES must divide the hour: 1, 5, 10, 15, 30 or 60.")
        return value

    @field_validator("staff_directory")
    @classmethod
    def check_staff_directory(cls, value: str) -> str:
        if value not in ("firebase", "local"):
            raise ValueError('STAFF_DIRECTORY must be "firebase" or "local".')
        return value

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
