# Backend

The server side of MedNova. It receives data from the patient app, stores it per patient, has MLModel's inference engine score it, and serves it to Careportal.

> **Status:** in development. Sign-in, enrollment, every call the patient app makes, every endpoint Careportal proposed (patients and flags, monitoring, messages, care plan, visits and notes, the admin area, and a stub of the assistant), server scoring through MLModel's inference engine, nightly model monitoring and drift checks, system alerts, pushes, archiving and data deletion, migrations and a Cloud Run deploy workflow are built, and it runs on Cloud Run (see [Deployment](#deployment)). A local `/dev` page shows what a phone sends and can send things back. Watch chunks and lab PDFs are kept in the database; each chunk is also copied to the watch bucket for the engine.

## What this repo does

- Signs in patients and staff with Firebase Authentication
- Links each patient's account to their record using a one-time code from the discharge sheet
- Lets Careportal create patients and view their details
- Gives the patient app its care plan: the patient's conditions and condition packs
- Accepts health readings, watch data, doses, check-ins, requests, and model results from the patient app
- Sends the app its care team, appointments, messages, lab results, and which model to run, with a push (a type only, never health data) when one changes
- Flags patients who need review for the care portal's list, from the same numbers as their monitoring page
- Keeps visits and clinician notes, signed by a doctor
- Lets admins manage staff accounts, read the audit log, roll phone models out and back, and set the clinic's defaults
- Ends monitoring when its days run out, and deletes the patient's monitoring data `DATA_RETENTION_DAYS` later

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
alembic upgrade head
uvicorn app.main:app --reload
```

## Database migrations

The tables are described in `app/models.py`, and Alembic (`migrations/`) changes a database to match. A deployed database is only ever changed this way; the deploy workflow runs `alembic upgrade head` before each new version.

**First time only (one person, then commit the file):** there's no migration yet. Against an empty database, generate the first one from the models:

```powershell
docker compose exec db createdb -U mednova mednova_migrations
$env:DATABASE_URL = "postgresql+psycopg://mednova:mednova_dev@localhost:5432/mednova_migrations"
alembic revision --autogenerate -m "initial tables"
alembic upgrade head
```

**After changing a model:** `alembic revision --autogenerate -m "what changed"`, read the file it writes in `migrations/versions/` (autogenerate misses renames, and new required columns on tables with rows need a default), then `alembic upgrade head`. Commit the migration with the model change.

On a laptop, `python -m scripts.reset_db` (drop everything and recreate from the models) still works for throwaway data. Tests build their tables straight from the models.

Open <http://127.0.0.1:8000/docs> to see and try every endpoint.

`create_tables` makes the tables that are missing but doesn't change existing ones. A database made before these changes needs them added by hand (`docker compose exec db psql -U mednova -d mednova`), once:

```sql
-- The patient's more affected side and DBS (2026-11-18)
ALTER TABLE patients ADD COLUMN IF NOT EXISTS affected_side VARCHAR(5), ADD COLUMN IF NOT EXISTS dbs BOOLEAN;
-- Doses: skipped as well as taken, the time they were due, and no time for a skipped one (2026-11-20)
ALTER TABLE dose_events ADD COLUMN IF NOT EXISTS status VARCHAR(10) NOT NULL DEFAULT 'taken',
  ADD COLUMN IF NOT EXISTS scheduled_for TIMESTAMPTZ, ALTER COLUMN taken_at DROP NOT NULL;
-- Messages: the patient can write back, and a message says who wrote it (2026-11-20)
ALTER TABLE messages ADD COLUMN IF NOT EXISTS sender VARCHAR(10) NOT NULL DEFAULT 'care_team',
  ADD COLUMN IF NOT EXISTS client_id VARCHAR(128);
CREATE INDEX IF NOT EXISTS ix_messages_client_id ON messages (client_id);
```

## Running tests

Tests use their own database, wiped before every test, so they never touch your local data. Firebase isn't called; each test sets who is signed in.

```powershell
docker compose exec db createdb -U mednova mednova_test
$db = "postgresql+psycopg://mednova:mednova_dev@localhost:5432"
$env:TEST_DATABASE_URL = "$db/mednova_test"
pytest
```

## Testing with a phone, without Firebase

Two switches let the real app talk to the API on your laptop before the team's Firebase project is set up. Both are laptop only: never set them on Cloud Run.

| Setting | What it does |
|---|---|
| `DEV_AUTH=true` | A bearer token that starts with `dev-` signs in as an anonymous patient without asking Firebase. Every other token still goes to Firebase. |
| `DEV_TOOLS=true` | Serves the `/dev` page. It has no sign-in. |

```bash
docker compose up -d db
cp .env.example .env            # then set DEV_AUTH=true and DEV_TOOLS=true
python -m scripts.reset_db      # after every model change: there are no migrations
python -m scripts.seed_models   # after reset_db: registers the demo phone models
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
adb reverse tcp:8000 tcp:8000   # the phone's 127.0.0.1:8000 is now the laptop's
```

Build the app (AndroidApp) against it:

```bash
./gradlew :app:installDebug -PcareloopApiMode=http -PcareloopApiBaseUrl=http://127.0.0.1:8000 -PcareloopDevAuth=true
```

If another PostgreSQL already uses port 5432 on your laptop, map the container to another port (for example `5433:5432`) and change `DATABASE_URL` in `.env` to match.

**The `/dev` page** (<http://127.0.0.1:8000/dev>) refreshes every 3 seconds, and pauses while you type in a form.

- **Patients:** each patient's conditions, status, one-time code (for patients made on this page, while the API runs), whether a push token is saved, and the newest thing their phone sent.
- **To the phone:** create a patient, set the care team, add or cancel an appointment, send a message, add a lab result with a PDF, change the prescription, answer a request, set the watch settings, choose the phone model, and end monitoring.
- **From the phone:** the newest 20 readings, check-ins, alerts, doses, predictions, watch chunks, wrist hours, requests, profile changes, model statuses, and whether the patient stopped sharing.
- **The model, every patient:** the newest night of model metrics.

The phone picks up changes at its next sync: when the app opens, on **Sync now** on Today, and every hour. With `PUSH_ENABLED=true` (and the Firebase key), a change also reaches the phone at once as a push; without it, tap Sync now.

**What it looks like** (a Pixel 8 on USB, 2026-10-25):

| Saving the care team on `/dev` | The phone before Sync now | The phone after Sync now |
|---|---|---|
| ![The To the phone forms on the dev page](docs/screenshots/dev-to-the-phone.jpg) | ![Care tab with no care team](docs/screenshots/phone-before-care-team.png) | ![Care tab with the care team](docs/screenshots/phone-after-care-team.png) |

What the phone sent, on `/dev` (Health Connect steps, and the phone model it downloaded and turned on):

![The From the phone tables on the dev page](docs/screenshots/dev-from-the-phone.jpg)

Each call in the API's terminal: enroll, the care plan, readings, messages, requests, and the model file:

![The API's terminal while the phone syncs](docs/screenshots/backend-terminal.jpg)

**Phone models:** `.tflite` files are kept out of git. To serve the demo model, copy `AndroidApp/app/src/main/assets/demo/models/parkinsons-risk-demo-v*.tflite` into a `models/` folder here, then run `python -m scripts.seed_models`. That adds them to the model registry (the `model_versions` table) with v1 `active` for every patient and v2 a `candidate`. Without them the app is told there is no model.

A canary gives a new version to a share of the patients whose pack names its family (`"model": "parkinsons-risk"`); the rest keep the `active` one, and can still download it to go back. For now, start or stop one in the database:

```sql
UPDATE model_versions SET status = 'canary', rollout_percent = 10 WHERE model_id = 'parkinsons-risk-demo-v2';
UPDATE model_versions SET rollout_percent = 0 WHERE model_id = 'parkinsons-risk-demo-v2';  -- roll back
```

A model set for one patient on `/dev` overrides the rollout for that patient.

**Wrist hours:** each new watch chunk updates the clock hours (UTC) it covers in the `wrist_hours` table. Each hour gets the phone model's 7 inputs, worked out from all of that hour's chunks with a copy of MLModel's feature maths (`app/wrist_features.py`), so a partial hour fills in as the rest arrives. Only 100 Hz chunks are used, the rate the model was trained on. There is no temperature on the watch, so an hour counts as worn unless more than half of it is in a still stretch of at least `WRIST_NONWEAR_MINUTES` (60 by default, so sleep still counts as worn). The phone gets finished hours from `GET /v1/me/wrist-hours`. To work out the hours again from every stored chunk (chunks sent before this, or after changing the setting):

```bash
python -m scripts.compute_wrist_hours
```

`tests/test_wrist_features.py` checks the copy against MLModel's own code. If MLModel's features change, change `app/wrist_features.py` to match and make the saved results again with `scripts/make_wrist_features_golden.py`.

**Model metrics:** `python -m scripts.compute_model_metrics [2026-10-28]` works out one night (a UTC day, yesterday by default) into `model_metrics`, replacing that night's rows, so it is safe to run again. Nothing runs it on a timer yet. For each model:

| Metric | What it says |
|---|---|
| `predictions`, `off_risk_mean`, `nudge_rate`, `latency_ms_p95` | What the phones scored. `nudge_rate` uses the model's own `nudge_above` |
| `checkin_pairs`, `off_recall`, `off_precision`, `accuracy`, `brier` | Each scored hour against the patient's newest check-in for the same hour that answered kinesia (`hour_start` = `period_start`). Off is kinesia -1 to -3, as in MLModel; Asleep is left out. An `off_risk` of 0.5 or more counts as off |
| `psi_<input>` | How far each input has drifted from the model's training data (under 0.1 is the same, over 0.25 a big shift), from the inputs of the night and the 6 before it. With fewer than 200 the row has its count but no value, since a handful of hours look like a big shift by chance |
| `status_<status>` | What the phones did with the model: active, failed, rolled_back, ... |

`wrist_hours`, `worn_hour_share`, `usable_hour_share` and `chunk_delay_minutes_p95` are about the data, so their model is empty. The check-in numbers are also worked out by sex and by age group, but only when every group of that kind has at least 5 patients: fewer mean nothing and could point to who they are, and a group held back on its own could be worked out as `all` minus the others.

Drift needs the model's training statistics in `model_versions.training_stats`, read from `models/<model_id>.stats.json` next to the model file (kept out of git with it, since it comes from the dataset). The demo models have no training data, so make a stand-in from an MLModel training table, with both wrists pooled, then run `seed_models` again:

```bash
python -m scripts.make_training_stats ../MLModel/Data_Pipeline/data/processed/hourly_features.csv parkinsons-risk-demo-v1 parkinsons-risk-demo-v2
```

## Live: phone, Backend, and care portal together

The care portal (Careportal) reads the same API as the phone, so what the phone sends shows on the portal, and what the care team sends reaches the phone. Laptop only, with `DEV_AUTH=true`:

- **Care team sign-in:** a bearer token `dev-staff:<email>` signs in as a care team member with that hospital email. The role comes from the email: `nurse.*` is a nurse, `admin.*` an admin, anyone else a doctor.
- **Portal endpoints** (`app/routers/staff_live.py`), built from what the phone sends:

| Endpoint | What the portal shows |
|---|---|
| `GET /v1/staff/inbox` | Every patient's conversation, newest first, with unread counts |
| `GET`, `POST /v1/staff/patients/{id}/messages`, `POST .../messages/read` | The thread. A care team message reaches the phone as a message; the patient's messages and call back requests show as theirs |
| `POST /v1/staff/patients/{id}/check-in-requests` | Asks for a check-in now. The phone opens the check-in; the next one answers it |
| `GET /v1/staff/patients/{id}/monitoring/summary` | 14-day averages: OFF hours a day, dose adherence, wear time, and when the phone last synced |
| `GET /v1/staff/patients/{id}/monitoring/days/{day}` | One day: the model's hourly tremor estimate (OFF risk x 4, so 2 is the OFF line), doses, and check-ins |
| `GET /v1/staff/patients/{id}/monitoring/trend?days=28` | OFF hours, dose adherence, and wear time per day |
| `GET /v1/staff/patients/{id}/monitoring/raw?minutes=30` | The raw wrist movement of the chunks that ended in the last 1 to 10,080 minutes (a week), each point an average: 25 a second up to an hour, thinned beyond that |
| `GET /v1/staff/check-ins` | The check-ins patients answered, newest first, in words with the model's estimate for their hour: every patient's (the portal's notifications) or one patient's, `since` a time |

- **Appointments** (`app/routers/staff_appointments.py`): the patient asks in the app, the care team books it, and the phone shows it on Care (care plan `appointments`) and the request as scheduled (`GET /v1/me/requests`). Appointment requests aren't in the Messages thread.

| Endpoint | What it does |
|---|---|
| `GET /v1/staff/appointment-requests?status=open` | Every patient's appointment requests waiting for a booking, urgent first, then oldest |
| `GET /v1/staff/patients/{id}/requests` | One patient's requests (appointments and call backs), open first |
| `POST /v1/staff/patients/{id}/requests/{req}/answer` | `scheduled` with an `appointment` books it; `called_back` (call backs) or `closed`; an optional `note` for the patient |
| `GET /v1/staff/appointments?start=&end=` | The clinic's schedule, two weeks from today by default; `include_cancelled` |
| `GET`, `POST /v1/staff/patients/{id}/appointments` | One patient's appointments; book one without a request (a follow-up) |
| `PATCH /v1/staff/patients/{id}/appointments/{apt}`, `POST .../cancel` | Move it or change how or where (a video needs its link); cancel it |
| `GET /v1/staff/availability?day=&with_whom=&minutes=` | That day's slots in clinic hours (`CLINIC_OPENS` to `CLINIC_CLOSES`, weekdays), each free or taken and by whom |
| `GET /v1/staff/doctors` | Who appointments can be with: the patients' doctors and everyone booked with |

A doctor is never booked twice at once: a booking or a move that overlaps another confirmed appointment with the same person is refused with 409, naming the one in the way.

- **CORS:** `CORS_ORIGINS` lists the pages that may call the API from a browser: none by default, the portal's dev server (`http://localhost:5173`) in `.env.example`.

```bash
# Backend (this repo): API on :8000, with DEV_AUTH=true in .env
python -m scripts.seed_models        # without it phones are told there is no model, so no tremor line
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Careportal: dev sign-in against this API, refreshing every 5 s
VITE_USE_FAKE_API=false VITE_DEV_AUTH=true VITE_LIVE_REFRESH_MS=5000 npm run dev
# open http://localhost:5173, sign in as dr.rivera@mednova-hospital.org (any password)

# AndroidApp, on the emulator (10.0.2.2 is the laptop)
./gradlew :app:installDebug -PcareloopApiMode=http -PcareloopApiBaseUrl=http://10.0.2.2:8000 -PcareloopDevAuth=true
```

Register a patient on the portal (or `POST /v1/staff/patients`) and enter its code in the app. The portal picks up what the phone sends within its refresh time. The phone picks up a care team message within 10 seconds while its Messages screen is open; otherwise at its next sync (app open, Sync now, or the background sync), since the Backend sends no push yet.

**No phone? Stream as one.** `scripts/simulate_stream.py` (standard library only) plays a phone and a care team against the API:

```bash
python scripts/simulate_stream.py setup                 # a patient, an enrolled phone, a prescription
python scripts/simulate_stream.py phone --interval 2    # stream: watch chunks, model output, heart rate and steps, check-ins, doses, call back requests
python scripts/simulate_stream.py phone --code ABCD-1234   # or enroll with a code from the portal first
python scripts/simulate_stream.py staff-watch           # prints what the portal would show as it changes
python scripts/simulate_stream.py say "How are the mornings?"   # care team to phone
python scripts/simulate_stream.py checkin               # care team asks for a check-in; the phone answers it
python scripts/simulate_stream.py demo                  # all of the above, taking turns
```

The model output starts 12 hours back and moves one hour per send, so the portal's day timeline fills in while you watch. Heart rate reaches the API, but the portal has no heart rate view yet.

**What it looks like** (Android emulator, API 36, 2026-11-09):

| Portal: messages sent to the phone | Phone: they arrive with no pull | Phone: a check-in, sent to the portal |
|---|---|---|
| ![Care portal message thread with Emulator Patient](docs/screenshots/live-portal-messages.jpg) | ![The app's Messages screen showing the portal's messages](docs/screenshots/live-phone-messages-auto.jpg) | ![The app's check-in form](docs/screenshots/live-phone-checkin.jpg) |

The day timeline while `simulate_stream.py phone` runs: the model's tremor estimate each hour, doses (orange), and check-ins (circles):

![Care portal symptom timeline filled by the stream](docs/screenshots/live-portal-day-timeline.jpg)

The emulator's own watch data (Demo tools, "Make 2 hours of watch data") on the portal: wear time and when it last synced:

![Care portal overview of the emulator patient](docs/screenshots/live-portal-overview-emulator.jpg)

## Configuration

Copy `.env.example` to `.env` and fill in local values. Never commit real secrets. They live in GitHub and cloud secret stores.

For local development you also need the Firebase service account key, saved in this folder as `firebase-service-account.json`. It is gitignored. On Cloud Run no key file is used.

`CORS_ORIGINS` lists the web addresses whose pages may call the API from a browser, which is the care portal. Locally that's `["http://localhost:5173"]`, Careportal's development server. On Cloud Run, set it to the deployed portal's address. Write each address as a scheme and host, with a port if it has one, and no path or trailing slash, because the browser sends exactly that. The API won't start with `"*"` or a malformed address. Left empty, no web page can call the API, and the phone works either way since it isn't a browser.

Three more settings, with their laptop values in `.env.example`:

| Setting | Default | What |
|---|---|---|
| `PUSH_ENABLED` | `false` | Send pushes to the patient app. On in the deployed API only |
| `STAFF_DIRECTORY` | `firebase` | `firebase` creates and changes real Firebase accounts from the admin area; `local` keeps staff in the database only, for a laptop with `DEV_AUTH` |
| `DATA_RETENTION_DAYS` | `30` | Days monitoring data is kept after monitoring ends |

An invite emails a password link through Firebase, which needs `FIREBASE_WEB_API_KEY`.

## Scoring with the released model

The server scores each Parkinson's patient's hours with the model the MLModel pipeline released, so the care portal's OFF hours are the real model's. The model runs in the **inference engine**, MLModel's own private Cloud Run service (`Model_Pipeline/serving/`), which loads whatever version the registry's `active.json` names: a new release needs no change here. The Backend decides which hours to score and when, asks the engine (`app/engine.py`), and stores what it says (`app/scoring/`).

```text
phone ──chunk──▶ API ──copy──▶ gs://…-watch/chunks/ ◀──reads── engine
                  │                                              ▲
Cloud Scheduler ──┤ each minute: /internal/scoring/dispatch      │ ID token (backend-api's
                  ▼                                              │ or backend-scoring's)
            Cloud Tasks ──one per patient due──▶ API ──/v1/score─┘
```

**The chunks.** Each chunk the phone sends is kept in the database as before, and a copy goes to the watch bucket for the engine (`app/chunk_copies.py`), written first: if the copy fails, the upload answers 503 and the phone sends it again. The nightly `end-and-purge` copies any chunk missing from the bucket, so older chunks get there too.

**The pace.** Each patient's hours are scored every 1, 5, 10, 15, 30 or 60 minutes (`app/scoring/pace.py`), at slots from minute :16 of each hour, once the hour before has had its 15 minutes for late chunks. Each time, the engine scores the hours without a final score and the hour so far. An hour that hasn't ended is stored as provisional (`predictions.final` false) and replaced in place until its final score; a chunk that arrives after an hour's final score sends it back to provisional, to be scored again. The nightly metrics and the drift check count final scores only. **Live mode** (`PUT /v1/staff/patients/{id}/live`) sets a patient's watch to a chunk a minute and their pace to a minute, for showing the streaming.

Once a minute Cloud Scheduler calls `POST /internal/scoring/dispatch`, which queues a Cloud Task per patient due; each calls `POST /internal/scoring/patients/{id}`. Both need a Google ID token for `backend-scheduler` made for the API's address (`app/internal_auth.py`); anything else gets a 401 or 403. `score-hours`, hourly at :20, is the backstop: it scores any ended hour still without a final score.

Each hour is stored as a prediction with `source` `server`: P(OFF) if awake, P(asleep), P(any tremor) and every class's probability, and, for a model that scores windows, every worn 10-s window's P(OFF) if awake and P(asleep). The portal's OFF risk for an hour is P(OFF and awake), the server's where the hour has one, else the phone's.

**Doses, check-ins and DBS.** A model that reads them (the engine's `GET /v1/model` lists `events` in its `needs`, as the transformer does) gets them with each call (`score_context` in `app/scoring/engine_scores.py`): the doses the patient logged as taken from 3 hours before the call's first hour, with the prescription's name and amount as the doctor typed them; the check-ins' answers as scores (kinesia −3 to 3, tremor 0 to 2); and the patient's DBS (not set is scored as no). The engine turns each dose into LEDD with the table the model was trained with (shipped in its bundle); a drug the table doesn't know is left out with a warning, and the hour is still scored. For a model that reads only the watch, nothing extra is sent, so an older engine still takes the request.

**Agreement with check-ins** (nightly, `app/model_metrics.py`): each scored hour against the patient's check-in for it. OFF or not at the 0.5 cut-off (accuracy, OFF recall and precision, Brier); and, for the server's model, its likeliest state (OFF, ON, dyskinetic) and tremor level (none, slight, severe) against the answers, as balanced accuracy with the 3 × 3 table, dyskinesia recall and tremor recall. For all patients and by sex, age group and DBS, a dimension only when every group has 5+ patients.

**What the portal gets.** The day view (`GET /v1/staff/patients/{id}/monitoring/days/{day}`) sends each scored hour, with `provisional` true while it's the hour so far, and `windows`: every worn 10-s window the engine judged that day, as seconds from the day's start and P(OFF and awake) on the same 0 to 4 scale as the hours. The portal's timeline groups them by how far it's zoomed in (10-minute steps for the day, down to single windows). Hours only the phone scored have no windows and keep their hourly point.

```bash
python -m scripts.score_hours        # the hourly backstop (needs ENGINE_URL)
python -m scripts.check_drift        # nightly: prediction drift, and a retrain request when due
```

To score on a laptop, run the engine's image there (MLModel `Model_Pipeline/serving/`, with `ENGINE_CHUNKS` the same folder as `WATCH_CHUNKS`) and set `ENGINE_URL=http://localhost:8080`: an engine on localhost is called without a token.

**Drift.** Each night, the P(OFF), P(dyskinetic) and P(any tremor) the server gave every worn hour are each compared with how often the model gave each band in training (the release's `stats.json` `prediction_references`; a release from before them has only P(OFF)'s, `prediction_reference`), as a PSI, stored as the night's `psi_p_off`, `psi_p_dyskinetic` and `psi_p_any_tremor`. Any of them over 0.25 for 3 nights in a row, each with 5+ patients and 200+ hours, a report goes to `DRIFT_REPORTS`; MLModel's drift workflow opens a GitHub issue from it, and retrains if nobody closes it within 24 hours. The Backend holds no GitHub credential.

The 7 wrist features are checked too, shown and never acted on: `check_drift` stores `shift_<feature>` for the released model, how many training standard deviations the mean of the night's worn hours (5+ patients, 200+ hours) has moved from the release's `stats.json` `features`, and prints any over 0.5. A shift hints that the watch data changed (a new watch, a firmware update); the models don't read these 7 numbers, so it never starts a retrain.

| Setting | Default | What |
|---|---|---|
| `ENGINE_URL` | unset | the inference engine's address; unset, nothing is scored on the server |
| `WATCH_CHUNKS` | unset | where the chunks' copy goes (a folder, or `gs://team17-mlops-neu-watch/chunks`); unset, none |
| `ENGINE_STORE` | unset | the engine's kept hours (`gs://team17-mlops-neu-watch/engine-store`), deleted with a purged patient's data |
| `SCORING_PACE_MINUTES` | `60` | the pace, unless a patient's own says otherwise |
| `SCORING_QUEUE` | unset | the Cloud Tasks queue; unset, the dispatch scores the patients due itself |
| `INTERNAL_URL`, `INTERNAL_CALLER` | unset | the API's address, and the one account its internal calls may come from; unset, all refused |
| `MODEL_REGISTRY`, `MODEL_FAMILY` | `gs://team17-mlops-neu-models`, `parkinsons-risk` | where the releases are |
| `DRIFT_REPORTS` | `gs://team17-mlops-neu-training-data/drift` | where a drift report goes |

## Deployment

The Backend runs on Google Cloud, in project `team17-mlops-neu`, region `us-central1`. Everything there is Terraform in MLModel's [infra/](https://github.com/MLOps-Northeastern-University/MLModel/tree/dev/infra); this repo's [deploy workflow](.github/workflows/deploy.yml) only swaps the image. The details, Firebase and the secrets are in [docs/DEPLOY.md](docs/DEPLOY.md).

| What | Where |
|---|---|
| The API | Cloud Run service `api`, as `backend-api`; it scales to zero |
| Scoring | MLModel's inference engine (Cloud Run service `engine`), asked by the API at each patient's pace: Cloud Scheduler's `scoring-dispatch` each minute, then a task per patient due in the Cloud Tasks queue `scoring` |
| The jobs | Cloud Run jobs from the same image, as `backend-scoring`: `score-hours` (the scoring backstop) every hour at :20, then `model-metrics`, `check-drift` and `end-and-purge` each night, started by Cloud Scheduler; `migrate` before each deploy |
| The database | Cloud SQL `mednova-db`, database `mednova` |
| The model | MLModel's registry, `gs://team17-mlops-neu-models`, whose `active.json` names the version the engine serves |
| Watch data | Cloud SQL, and a copy of each chunk in `gs://team17-mlops-neu-watch/chunks` for the engine |
| Images | Artifact Registry `ml/api:<commit>` |
| Monitoring | The "MedNOVA Backend" dashboard, an uptime check on `/health`, and alerts that email the team (MLModel `infra/monitoring.tf`) |
| Sign-in and pushes | Firebase, in its own project `mednova-dhruv` |

**Set up**, on a new machine or in a new project. Clone MLModel and this repo side by side, then from MLModel:

```bash
infra/bootstrap.sh --check   # changes nothing: what's set up, and what's left
infra/bootstrap.sh           # sets up whatever's missing
```

It makes Terraform's state bucket, the first image, both Terraform folders and the tables, then marks each step done by hand (harnet10's weights, the alert and Firebase secrets, the GitHub settings in both repos) `ok` or `TODO`. On the team's project, `--check` shows `No changes` for both Terraform folders and an answer from `/health`. For another project: `PROJECT_ID=<project> COMPUTE_PROJECT=<project> infra/bootstrap.sh`.

**Deploy** by merging into `main`. The deploy workflow builds `ml/api:<commit>`, runs `migrate`, moves the API and the jobs to the new image, checks `/health`, and emails the team "Deployed" or "Deploy failed". Settings (environment variables, sizes, schedules) are changed in MLModel's `infra/` and applied with `terraform apply`.

**Check it works:**

- `curl "$(terraform -chdir=infra output -raw BACKEND_API_URL)/health"` from MLModel answers `{"status":"ok"}`. Not `/healthz`: on Cloud Run, Google's front end answers that path itself, with a 404.
- Scoring: the API's log has `POST /internal/scoring/dispatch` once a minute, and `score-hours`' log ends with `Done with <model>: <n> hours for <m> patients.`

**Logs**, in Logs Explorer for `team17-mlops-neu`:

| What | Query |
|---|---|
| The API's errors | `resource.type="cloud_run_revision" resource.labels.service_name="api" severity>=ERROR` |
| A job's runs | `resource.type="cloud_run_job" resource.labels.job_name="score-hours"`, or another job's name |
| A drift report | `resource.type="cloud_run_job" resource.labels.job_name="check-drift" textPayload:"Drift"` |

**Roll back:**

- **The scoring model:** from MLModel's `Model_Pipeline/`, `MODEL_REGISTRY=gs://team17-mlops-neu-models python -m model_pipeline.steps.register rollback`. The version before the active one becomes active, and the engine serves it within a minute. With the five alert settings in the environment, the team gets a "Rolled back" email.
- **The API, the jobs or a migration:** [docs/DEPLOY.md, "Rolling back"](docs/DEPLOY.md#rolling-back).

## API

The API spec is generated from the code and is the contract the app and portal are built against. Change it only through a reviewed PR. While the API runs, the full spec is at `/docs`.

Every upload item carries a `client_id`. Sending the same one again is safe: the item counts as accepted and is stored once.

Every request except `/health` and `/healthz` sends `Authorization: Bearer <Firebase ID token>`. Patients sign in with Google or email. Staff sign in with a hospital email and need a `nurse` or `doctor` role.

| Endpoint | Used by | What it does |
|---|---|---|
| `GET /health` | The deploy workflow, uptime checks | Checks the API is running. Use this one on Cloud Run: Google's front end answers `/healthz` itself, with a 404 |
| `GET /healthz` | Laptops, the tests | The same check |
| `POST /v1/enroll` | Patient app | Links the signed-in account to a patient with the one-time code |
| `POST /v1/me/push-token` | Patient app | Saves the phone's push notification token |
| `GET /v1/me/care-plan` | Patient app | The patient's conditions, condition packs, medicines, care team, appointments, and settings |
| `POST /v1/me/recordings` | Patient app | Saves one watch movement task (accelerometer samples) |
| `POST /v1/me/responses` | Patient app | Saves one condition's check-in answers, with the hour they describe (`period_start`) |
| `POST /v1/me/doses` | Patient app | Saves each dose the patient logged: taken (at the time they say) or skipped. The same `client_id` again corrects it; `status: "undone"` removes it. Only taken doses reach the model, the timeline and adherence |
| `POST /v1/me/readings` | Patient app | Saves health readings (steps, heart rate, sleep, glucose, blood pressure, weight, ...), up to 500 per call, and lists the ones it rejected |
| `POST /v1/me/predictions` | Patient app | Saves results of the model on the phone, up to 500 per call |
| `POST /v1/me/watch-chunks` | Patient app | Saves about ten minutes of continuous wrist movement (Parkinson's only), checked against its sha256, and updates the hours it covers |
| `GET /v1/me/wrist-hours?since=` | Patient app | Finished hours of wrist movement with the model's 7 inputs: the last one, or up to 24 from `since` |
| `GET /v1/me/messages?after=` | Patient app | The patient's thread newer than the given id, 50 at a time: the care team's messages and the patient's own (`sender`) |
| `POST /v1/me/messages` | Patient app | The patient writes to the care team (`client_id`, `body` up to 1000 characters); the same `client_id` again returns the first copy |
| `GET /v1/me/labs` | Patient app | Lab results |
| `GET /v1/me/labs/{id}/file` | Patient app | A lab report as a PDF |
| `POST /v1/me/requests` | Patient app | Asks for an appointment, an urgent appointment, or a call back |
| `GET /v1/me/requests` | Patient app | The patient's requests and what the care team did |
| `PATCH /v1/me/profile` | Patient app | Changes the patient's phone, preferred name, or email |
| `POST /v1/me/stop-sharing` | Patient app | Ends monitoring; every later call answers 403 |
| `GET /v1/me/models` | Patient app | The model the phone should run, with its sha256 and test cases |
| `GET /v1/me/models/{id}/file` | Patient app | The model file, with an `X-Model-SHA256` header |
| `POST /v1/me/models/status` | Patient app | What the phone did with a model (active, rejected, rolled back) |
| `POST /v1/staff/patients` | Careportal | Creates a patient and their one-time code |
| `GET /v1/staff/patients` | Careportal | Lists patients, with search and status filter |
| `GET /v1/staff/patients/{id}` | Careportal | Shows one patient, with their current medicines |
| `PATCH /v1/staff/patients/{id}` | Careportal | Corrects the name or phone, changes the monitoring length (not once ended, not to before today), sets the more affected side and DBS. Only the fields sent change; an unknown field is a 422 |
| `PUT /v1/staff/patients/{id}/prescription` | Careportal | Replaces the patient's medicines (old ones kept as history) |
| `GET /v1/staff/patients` | Careportal | Also: each row's `age`, `sex` and `flag`, most urgent first, filtered with `flag_group`; `archived=true` lists the archived ones instead |
| `POST /v1/staff/patients/{id}/archive`, `POST .../restore` | Careportal | Archives a patient, every record kept (out of the patient list, the notifications, the inbox and the appointment queue; an unused code stops working; not while monitoring is active), or brings them back. Also automatic, a day after monitoring ends |
| `POST /v1/staff/patients/{id}/delete` | Careportal | Deletes an archived patient and every record for good, doctors only, with the full name typed to confirm. The audit log keeps one entry, IDs only |
| `POST /v1/staff/patients/search` | Careportal | The same list, with the search in the body so names stay out of URLs and logs |
| `PATCH /v1/staff/patients/{id}` | Careportal | Corrects the name or phone, changes the monitoring days, or sets the affected side and DBS |
| `GET`, `PUT /v1/staff/patients/{id}/care-plan` | Careportal | The watch wrist and alert thresholds (the clinic's defaults until set) |
| `POST /v1/staff/patients/{id}/end-monitoring` | Careportal | Ends monitoring now, with a reason; the phone gets a push |
| `GET /v1/staff/patients/{id}/monitoring/dose-response` | Careportal | The tremor estimate from an hour before a dose of the main medicine to five hours after |
| `GET`, `PUT /v1/staff/patients/{id}/care-team` | Careportal (no screen yet) | The contacts on the app's Care tab |
| `GET`, `POST /v1/staff/patients/{id}/appointments`, `POST .../appointments/{apt_id}/cancel` | Careportal (Appointments) | Appointments on the app's Care tab |
| `GET`, `POST /v1/staff/patients/{id}/labs` | Careportal (no screen yet) | Lab results, with a PDF as base64 |
| `GET /v1/staff/patients/{id}/requests`, `POST .../requests/{req_id}/answer` | Careportal (Appointments) | The patient's appointment and call back requests, and the answer |
| `GET`, `POST /v1/staff/patients/{id}/visits`, `PATCH`, `DELETE .../visits/{visit_id}`, `POST .../sign` | Careportal | Visits: started by anyone, signed by a doctor, then locked |
| `GET /v1/staff/visits/due?on=` | Careportal | Patients whose last visit booked that day |
| `GET`, `POST /v1/staff/patients/{id}/notes`, `PATCH`, `DELETE .../notes/{note_id}`, `POST .../addenda` | Careportal | Phone and general notes: drafts, signing, addenda |
| `POST /v1/staff/patients/{id}/assistant/questions` | Careportal | A stub: answers by topic from the patient's data, with sources, until a language model is chosen |
| `GET`, `POST /v1/admin/staff`, `PATCH /v1/admin/staff/{uid}` | Careportal admin | Staff accounts: invite, role, turn off |
| `GET /v1/admin/audit` | Careportal admin | Who did what: IDs only |
| `GET /v1/admin/models`, `POST .../{id}/rollout`, `POST .../{id}/rollback` | Careportal admin | Phone model families: live version, canary, health, drift |
| `GET`, `PUT /v1/admin/settings` | Careportal admin | Clinic name, default monitoring days and alert thresholds |
| `GET /v1/admin/monitoring/status`, `.../metrics`, `.../scoring`, `.../releases`, `.../drift-reports` | Careportal admin (Monitoring) | The scoring model: engine status, nightly `model_metrics`, hours scored, every registry version with its test results and bias checks, drift reports |
| `GET /v1/admin/monitoring/alerts`, `POST .../alerts/{id}/acknowledge` | Careportal admin (Monitoring) | System alerts: Cloud Monitoring incidents, CI alerts and drift, one row each |
| `POST /internal/alerts` | Pub/Sub push (the ops-alerts topic) | A Cloud Monitoring incident or a CI alert, kept as a system alert (Google ID token, as the other `/internal/` calls) |

Staff endpoints need a `nurse` or `doctor` role; `/v1/admin` needs `admin`, and admins see no patient data. A staff member's row in the `staff` table is made at their first sign-in; once an admin has changed it, its role and "turned off" win over the Firebase token at once.

**Pushes** (`app/push.py`, on with `PUSH_ENABLED=true`): `new_message` (a message, an answered request), `checkin_requested`, `care_plan_changed` (prescription, monitoring days, watch wrist, care team, appointments), `lab_added`, `model_available` (a rollout or rollback) and `enrollment_ended`. A push carries only its type. A push that fails is logged and dropped; the app's hourly sync covers it.

**Data deletion** (`app/retention.py`, nightly `scripts/end_and_purge.py`): ends monitoring whose days have run out, archives patients `ARCHIVE_AFTER_DAYS` (1 by default) after their monitoring ended (out of the portal's lists and notifications, restorable; staff can also archive by hand, and doctors can then delete a patient for good), and `DATA_RETENTION_DAYS` (30 by default; 0 deletes at the next run) after monitoring ends, deletes everything the phone sent and everything sent to it. The care team's clinical record stays: the patient as registered, prescriptions, visits and signed notes. `--dry-run` says what it would do.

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

**CD:** [.github/workflows/deploy.yml](.github/workflows/deploy.yml) deploys every merge to `main` to Cloud Run: image, migrations, the API, and its four scheduled jobs. It is skipped until the repository variables are set; setup is in [docs/DEPLOY.md](docs/DEPLOY.md).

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
| 2026-12-06 | Shaikh Basim | README brought up to date: the status, the raw movement, answered check-ins, archive, restore and delete endpoints, which endpoints the portal's Appointments tab uses, and these Progress rows | (this PR) |
| 2026-12-04 | Sam Selvaraj | The engine gets doses, check-ins and DBS when the model reads events. Nightly monitoring adds dyskinetic and tremor metrics, 3x3 tables and a DBS slice, by per-patient names (v1's `_within` names as a fallback) with the rank score; drift on P(dyskinetic) and P(any tremor) next to P(OFF), any of the three starting a retrain. Patients archived and restored by clinicians, archived a day after monitoring ends, and deleted for good by doctors. `GET /v1/staff/check-ins` for the portal's notifications. The timeline gets each output on its own scale, the patient's answers at each check-in, and skipped doses | #28 |
| 2026-12-01 | Ayush Varma | `GET /v1/staff/patients/{id}/monitoring/raw`: the raw wrist movement from the stored chunks for the care portal's Raw movement panel, up to a week, as averaged points | #27 |
| 2026-12-01 | Sam Selvaraj | The admin area's Monitoring page: `/v1/admin/monitoring/*` gives the engine's status, the released model's nightly `model_metrics`, hours scored, every registry version with its test results and bias checks, and drift reports. System alerts (`system_alerts`) from Cloud Monitoring incidents and CI alerts (`POST /internal/alerts`, a Pub/Sub push) and from the nightly drift check, which also says when a release can't be checked; admins acknowledge them, audited | — |
| 2026-11-29 | Sam Selvaraj | The portal's day view sends every 10-s window the engine judged (`windows`: offsets from the day's start and the tremor-scale value), so the timeline zooms from hours down to single windows; each hour also says whether its score is `provisional` (the hour so far). The windows are stored with each hour's prediction | — |
| 2026-11-29 | Sam Selvaraj | Scoring through MLModel's inference engine: a copy of each chunk in the watch bucket; each patient's hours scored at their pace (1 to 60 minutes) by a once-a-minute dispatch and Cloud Tasks, through `/internal/` calls that need a Google ID token; provisional scores of the hour so far (`predictions.final`), scored again when a late chunk arrives; Live mode in the care plan; the model, PyTorch and the MLModel copy out of the image | — |
| 2026-11-26 | Shaikh Basim | `check_drift` no longer crashes on a night with wrist hours: it read the feature shifts after its database session had closed (`DetachedInstanceError`), which failed the first scheduled `check-drift` run. A test runs the script as the job does | — |
| 2026-11-25 | Shaikh Basim | A **Deployment** section in this README: what runs where on Google Cloud, setting it up with MLModel's `infra/bootstrap.sh`, deploying, checking it works, the log queries, and rolling back | (this PR) |
| 2026-11-23 | Shaikh Basim | `GET /health` next to `/healthz`, and the deploy workflow checks it: on Cloud Run, Google's front end answers `/healthz` itself with a 404, so every deploy would have been reported as failed. Comments and docstrings through the app, scripts, tests and the deploy workflow on why things are as they are | (this PR) |
| 2026-11-23 | Shaikh Basim | The deploy workflow on the Terraform setup: it signs in as `backend-deploy` through the repository's variables, builds the image with a pinned MLModel commit, then only swaps the image of the `api` service, the `migrate` job and the four scheduled jobs (their settings are Terraform in MLModel's `infra/`), and emails the result. `docs/DEPLOY.md` rewritten to match | (this PR) |
| 2026-11-23 | Sam Selvaraj | Appointments for Careportal's Appointments tab: the requests queue, booking with a day's free slots and no double booking, moving and cancelling, the list of doctors. Messages both ways (`POST /v1/me/messages`); doses taken or skipped, correctable, only taken ones counted; the clinic's name, phone and hours and the registering doctor in the care plan; PATCH also corrects the name, phone and monitoring days. `dev` merged in: Tejaswini's pushes, PATCH and care routes kept, with migration `eea5896e7642` for the new columns | (this PR) |
| 2026-11-21 | Tejaswini Sarikonda | Every endpoint Careportal proposed: patient list flags, urgency sort and POST search; one PATCH for corrections, monitoring days, side and DBS; care plan; end monitoring; dose response; visits and notes; the admin area (staff, audit log, phone model rollout and rollback, clinic settings); an assistant stub. Staff versions of the /dev forms (care team, appointments, labs, request answers). Pushes for every change the app listens for. Nightly end of monitoring windows and deletion of monitoring data. `staff` table and audit log on every staff action. Alembic migrations, a Cloud Run deploy workflow and docs/DEPLOY.md | — |
| 2026-11-21 | Shaikh Basim | The deploy target recorded as decided (`ARCHITECTURE.md` §6): Cloud Run, with the API as a service and the scoring as jobs from the same image, set up as Terraform in MLModel's `infra/` | (this PR) |
| 2026-11-18 | Sam Selvaraj | Scoring with the released model on the server (`app/scoring/`): any model family, its inputs built with the MLModel pipelines' own code, each ended hour scored once per version and used by the portal's OFF hours; the nightly prediction-drift check and its retrain report; the patient's affected side and DBS (`PATCH /v1/staff/patients/{id}`); one CORS setting, empty by default | (this PR) |
| 2026-11-09 | Ayush Varma | Added the care portal's live view of the phone (`app/routers/staff_live.py`): inbox, messages both ways, check-in requests, and monitoring summary, day and trend; dev care team sign-in (`dev-staff:`), CORS for the portal, `scripts/simulate_stream.py`, and screenshots of a live run | - |
| 2026-11-09 | Sam Selvaraj | Added browser access for the care portal (`CORS_ORIGINS`): only the listed addresses, checked at startup, no cookies | — |
| 2026-10-25 | Ayush Varma | Added screenshots of a real phone run (`docs/screenshots/`) and README steps for testing the app against a local API | - |
| 2026-10-25 | Ayush Varma | Added tests for every new patient app call (own data only, repeated `client_id`) and for the `/dev` forms | - |
| 2026-10-25 | Ayush Varma | Added the local `/dev` page (`DEV_TOOLS`): every patient with their code and status, what each phone sent, and forms to send care team, appointments, messages, labs, prescriptions, request answers, watch settings, and the phone model | - |
| 2026-10-25 | Ayush Varma | Added the rest of the patient app's calls: readings, predictions, watch chunks, messages, labs, requests, profile, stop sharing, and the phone model; care team, appointments, prescriber and watch settings in the care plan; `client_id` repeat protection on every upload | - |
| 2026-10-25 | Ayush Varma | Added dev sign-in (`DEV_AUTH`): `dev-` tokens sign in without Firebase, laptop only | - |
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
