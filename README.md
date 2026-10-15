# Backend

The server side of MedNova. It receives data from the patient app, stores it per patient, and serves it to Careportal. Later it will also run the model from MLModel on incoming data.

> **Status:** in development. Sign-in, enrollment, and the first patient app and Careportal endpoints are built. Data uploads and the model come next.

## What this repo does

- Signs in patients and staff with Firebase Authentication
- Links each patient's account to their record using a one-time code from the discharge sheet
- Lets Careportal create patients and view their details
- Gives the patient app its care plan: the patient's conditions and condition packs
- Will accept watch data, medication logs, and check-ins from the patient app, and run the model on them

## Related repos

| Repo | Role |
|---|---|
| [AndroidApp](https://github.com/MLOps-Northeastern-University/AndroidApp) | Patient app (native Android, Java), sends data here |
| [Careportal](https://github.com/MLOps-Northeastern-University/Careportal) | Clinician web portal, reads from here |
| [MLModel](https://github.com/MLOps-Northeastern-University/MLModel) | Data and model pipelines; produces the model this service runs |
| **Backend** | This repo |

## Architecture

The options we considered for each technical choice and why we picked the one we did: [ARCHITECTURE.md](ARCHITECTURE.md).

**Stack:** Python with FastAPI, PostgreSQL through SQLAlchemy, Firebase Authentication, and Docker. Tests use pytest.

## Getting started

You need Python 3.12 or newer, Docker Desktop, and access to the team's Firebase project.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
Copy-Item .env.example .env
```

Fill in `.env` (see **Configuration**), then start the database and the API:

```powershell
docker compose up -d db
python -m scripts.create_tables
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000/docs> to see and try every endpoint.

## Running tests

Tests use their own database, wiped before every test, so they never touch your local data. Firebase isn't called; each test sets who is signed in.

```powershell
docker compose exec db createdb -U mednova mednova_test
$db = "postgresql+psycopg://mednova:mednova_dev@localhost:5432"
$env:TEST_DATABASE_URL = "$db/mednova_test"
pytest
```

## Configuration

Copy `.env.example` to `.env` and fill in local values. Never commit real secrets. They live in GitHub and cloud secret stores.

For local development you also need the Firebase service account key, saved in this folder as `firebase-service-account.json`. It is gitignored. On Cloud Run no key file is used.

## API

The API spec is generated from the code and is the contract the app and portal are built against. Change it only through a reviewed PR. While the API runs, the full spec is at `/docs`.

Every request except `/healthz` sends `Authorization: Bearer <Firebase ID token>`. Patients sign in with Google or email. Staff sign in with a hospital email and need a `nurse` or `doctor` role.

| Endpoint | Used by | What it does |
|---|---|---|
| `GET /healthz` | Cloud Run | Checks the API is running |
| `POST /v1/enroll` | Patient app | Links the signed-in account to a patient with the one-time code |
| `POST /v1/me/push-token` | Patient app | Saves the phone's push notification token |
| `GET /v1/me/care-plan` | Patient app | The patient's conditions and condition packs |
| `POST /v1/staff/patients` | Careportal | Creates a patient and their one-time code |
| `GET /v1/staff/patients` | Careportal | Lists patients, with search and status filter |
| `GET /v1/staff/patients/{id}` | Careportal | Shows one patient |

## Checks

Every PR and every push to `dev` or `main` runs [.github/workflows/checks.yml](.github/workflows/checks.yml). Once branch protection requires them, a PR can't merge until they pass.

| Check | What it does |
|---|---|
| Secret scan | Fails if a key, token or password is committed (gitleaks) |
| Data file guard | Fails on data or model files (`.csv`, `.h5`, `.pt` and similar) or any file over 5 MB. Small synthetic test data may go in `tests/fixtures/`. |
| Markdown lint | Fails on broken Markdown. Rules are relaxed; see `.markdownlint-cli2.yaml`. |

The Python checks run in [.github/workflows/backend-ci.yml](.github/workflows/backend-ci.yml):

| Check | What it does |
|---|---|
| Change summary | Lists the commits and files in the run's summary page |
| Tests | Runs all tests against a fresh PostgreSQL (pytest) |
| Container build | Fails if the Docker image can't be built |

Dependabot opens PRs to keep the workflows' actions up to date.

To run the Markdown check locally: `npx markdownlint-cli2 "**/*.md"`

**CD is planned:** once the Google Cloud project is ready, merges to `main` will deploy the API to Cloud Run automatically.

## Contributing


