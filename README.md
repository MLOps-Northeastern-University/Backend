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
| `POST /v1/me/recordings` | Patient app | Saves one watch movement task (accelerometer samples) |
| `POST /v1/me/responses` | Patient app | Saves answers to a condition's daily questions |
| `POST /v1/me/doses` | Patient app | Saves when the patient took each medicine |
| `POST /v1/staff/patients` | Careportal | Creates a patient and their one-time code |
| `GET /v1/staff/patients` | Careportal | Lists patients, with search and status filter |
| `GET /v1/staff/patients/{id}` | Careportal | Shows one patient, with their current medicines |
| `PUT /v1/staff/patients/{id}/prescription` | Careportal | Replaces the patient's medicines (old ones kept as history) |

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

## Contributions

`main` holds the stable version we demo and submit. `dev` is where work comes together. Nobody pushes directly to either.

1. Each person works on their own long-lived branch, created from `dev` and named after them, e.g. `dhruv`. Before starting new work, merge the latest `dev` into it.
2. Add a row to **Progress** below in the same PR.
3. Open a PR into `dev`. CI must pass and one teammate must approve.
4. Merge into `dev` with **Create a merge commit**, not squash, and keep the branch for your next piece of work.

**Releases:** when `dev` is stable (end of a sprint, or before a graded submission), open a PR from `dev` into `main`. Merge it with **Create a merge commit**, not squash. Squashing here makes the two branches' histories diverge and causes false conflicts on every later release.

## Progress

Newest first. One row per merged PR.

| Date | Who | What changed | PR |
|---|---|---|---|
| 2026-10-20 | Dhruv Puri | Added test scripts: `sign_up_test_user` (create a Firebase test account) and `enroll_test_patient` (nurse creates a patient and prescription, patient enrolls, through the API) | — |
| 2026-10-20 | Dhruv Puri | Added medication: prescriptions set by staff (`PUT /v1/staff/patients/{id}/prescription`, old versions kept), medicines in the care plan and patient page, and dose times from the patient (`POST /v1/me/doses`) | — |
| 2026-10-20 | Dhruv Puri | Added daily question answers (`POST /v1/me/responses`), checked against the patient's condition pack | — |
| 2026-10-19 | Dhruv Puri | Added watch movement recordings for Parkinson's patients (`POST /v1/me/recordings`, accelerometer samples) | — |
| 2026-10-19 | Dhruv Puri | Added the Parkinson's condition pack, and age and sex at enrollment | — |
| 2026-10-19 | Dhruv Puri | Tests use the local test database by default, so `TEST_DATABASE_URL` is only needed in CI | — |
| 2026-10-16 | Dhruv Puri | Restored the Contributing and Progress sections, and changed the branch flow to long-lived personal branches with merge commits | — |
| 2026-10-14 | Tejaswini Sarikonda | Removed Dependabot, the PR template and the Markdown lint config | #5 |
| 2026-10-14 | Tejaswini Sarikonda | Updated the README for the API: getting started, tests, configuration, endpoints and checks | #4 |
| 2026-10-14 | Tejaswini Sarikonda | Added Backend CI (change summary, pytest against PostgreSQL, Docker build), Careportal staff endpoints, condition packs and tests | #4 |
| 2026-10-13 | Tejaswini Sarikonda | Added the FastAPI app: Firebase sign-in, patient and enrollment tables, one-time code enrollment, patient app endpoints, Docker setup and dev scripts | #4 |
| 2026-10-12 | Sam Selvaraj | Updated docs: AndroidApp is native Android (Java), and the wording no longer assumes the repos are public | — |
| 2026-10-12 | Sam Selvaraj | Updated CI actions: actions/checkout v7, actions/setup-node v7 | — |
| 2026-10-12 | Sam Selvaraj | Added a tests line to the PR template | — |
| 2026-10-12 | Sam Selvaraj | Added `dev` branch flow: PRs go to `dev`, release PRs move `dev` into `main` | — |
| 2026-10-12 | Sam Selvaraj | Added CI checks (secret scan, data file guard, Markdown lint), .gitignore, PR template and Dependabot | — |
| 2026-10-12 | Sam Selvaraj | Added README and ARCHITECTURE.md | — |


