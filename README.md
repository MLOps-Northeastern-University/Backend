# MedNova Backend

The MedNova API. It is one FastAPI service used by both the patient app and
the nurse dashboard, with a PostgreSQL database and Firebase sign-in.

## Endpoints

| Endpoint                      | Used by   | What it does                   |
| ----------------------------- | --------- | ------------------------------ |
| `GET /healthz`                | Cloud Run | Checks the API is running      |
| `POST /v1/enroll`             | App       | Links an account with the code |
| `POST /v1/me/push-token`      | App       | Saves the phone's push token   |
| `GET /v1/me/care-plan`        | App       | The patient's condition packs  |
| `POST /v1/staff/patients`     | Dashboard | Creates a patient and a code   |
| `GET /v1/staff/patients`      | Dashboard | Lists patients                 |
| `GET /v1/staff/patients/{id}` | Dashboard | Shows one patient              |

Patients sign in with Google or email, then enter the one-time code from
their discharge sheet. Staff sign in with a hospital email and need a
`nurse` or `doctor` role.

## Run locally

You need Python 3.12 or newer, Docker Desktop, and access to the team's
Firebase project.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
Copy-Item .env.example .env
```

Fill in `.env`, and put the Firebase key file in this folder as
`firebase-service-account.json`. Then start the database and the API:

```powershell
docker compose up -d db
python -m scripts.create_tables
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000/docs> to see and try every endpoint.

## Tests

```powershell
docker compose exec db createdb -U mednova mednova_test
$db = "postgresql+psycopg://mednova:mednova_dev@localhost:5432"
$env:TEST_DATABASE_URL = "$db/mednova_test"
ruff check .
pytest
```

## CI/CD

**CI is set up.** On every push, GitHub Actions lists what changed, runs
ruff and the tests, and builds the Docker container. Results are on the
**Actions** tab.

**CD is planned.** Once the Google Cloud project is ready, a new step will
deploy the API to Cloud Run automatically after each merge to `main`. It
needs Cloud SQL, Secret Manager, Artifact Registry, and a secure link
between GitHub and Google Cloud.
