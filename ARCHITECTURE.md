# Backend Architecture

How the Backend is built: the options we considered for each choice and why we picked the one we did. When a decision is made, fill in **Decision**, **Why**, the owner and the date. To change a decision later, add a new dated entry under it instead of rewriting it.

## Where it fits

```text
Watch ──movement data──▶ AndroidApp ──upload──▶ Backend ──API──▶ Careportal
                                                   ▲
                                  MLModel's inference engine
```

The Backend receives data from the app, runs the model, stores results, and serves the app and the portal. The decisions about the deploy target and where the model runs affect every repo, so they are recorded here.

---

## 1. Language and framework

_Owner: TBD · Decide by: TBD_

| Option | Good | Bad |
|---|---|---|
| FastAPI (Python) | Same language as the ML code. Generates the API spec automatically. Async. | Fewer built-in features (admin, auth) than Django |
| Django + Django REST Framework | Admin panel, ORM and auth built in | Heavier. API spec needs an add-on. |
| Node.js (NestJS or Express) | Large ecosystem. Same language as a JS portal. | Different language from the ML code, so calling the model is harder |

**Decision:** _TBD_
**Why:** —

_Recorded 2026-11-21 from what is built · Owner: (fill in)_

**Decision:** FastAPI (Python), with Pydantic for the API's shapes and SQLAlchemy 2 for the database.
**Why:** Same language as MLModel, so the server scores with the pipelines' own code (decision 4). The OpenAPI spec it generates is the contract Careportal's types are generated from.

## 2. Database

_Owner: TBD · Decide by: TBD_

| Option | Good | Bad |
|---|---|---|
| PostgreSQL | Reliable, relational, managed on GCP (Cloud SQL) | Large time-series tables need careful indexing |
| PostgreSQL + TimescaleDB | Same SQL, plus fast time-series queries | Not offered on Cloud SQL, so we'd self-host or use Timescale's cloud |
| Firestore | Serverless, with ready-made SDKs for Android and web | NoSQL. Poor fit for time-range queries and aggregation. |
| PostgreSQL for app data + BigQuery for sensor data | Each store fits its data | Two databases to run |

**Decision:** _TBD_
**Why:** —

_Recorded 2026-11-21 from what is built · Owner: (fill in)_

**Decision:** PostgreSQL 16 (Cloud SQL when deployed), one database for app data and the watch's chunks and hourly features. Schema changes through Alembic migrations (`migrations/`).
**Why:** The data is relational (patients, enrollments, prescriptions, visits) and the time-series is small per patient: about 6 chunks and one wrist hour per patient-hour, indexed by patient and hour. Moving chunk bytes to Cloud Storage later changes only where they're kept.

## 3. How watch data comes in

_Owner: TBD · Decide by: TBD_

| Option | Good | Bad |
|---|---|---|
| App uploads straight to the API | Simplest | The API has to absorb bursts of uploads |
| Upload → queue (Pub/Sub) → worker | Absorbs bursts. Retries failed work. | More moving parts |
| Upload raw files to Cloud Storage, process later | Cheap for large batches | Results arrive later |

**Decision:** _TBD_
**Why:** —

_Recorded 2026-11-21 from what is built · Owner: (fill in)_

**Decision:** The app uploads straight to the API: one ten-minute chunk per call (`POST /v1/me/watch-chunks`), checked against its sha256, and each upload updates the hours it covers.
**Why:** Uploads are small and spread out (one chunk per patient every ten minutes), so no queue is needed. The app keeps an outbox and retries, and every upload carries a `client_id`, so a repeated send is stored once.

## 4. Model serving

_Owner: TBD · Decide by: TBD_

| Option | Good | Bad |
|---|---|---|
| Model runs inside the API | One service to deploy | Model and API can't be updated or rolled back separately |
| Separate model service | Model deploys and rolls back on its own. Easier to show in the MLOps grading. | One more service |
| Vertex AI endpoint | Managed, with built-in monitoring | Cost. Tied to GCP. |

**Decision:** _TBD_
**Why:** —

_Decided · Owner: Sam Selvaraj · Date: 2026-11-18_

**Decision:** The model runs inside the Backend, as scoring jobs from the API's own image (`app/scoring/`; `scripts/score_hours.py` hourly, `scripts/check_drift.py` nightly), not in the request path. It scores with the version the MLModel registry's `active.json` names, fetched and checked against its manifest, with the MLModel pipelines' own code from the MLModel checkout in the image.
**Why:** One service to deploy. Releases and rollbacks are the registry's: switching `active.json` changes the model the next run uses, with no Backend deploy. Running the pipelines' own code means live data is cut and scored exactly as in training, and any model family fits. Scoring is cheap on CPU (about 1.5 s for an hour of one patient's watch data).

_Changed · Owner: Sam Selvaraj · Date: 2026-11-29_

**Decision:** The model moves out of the Backend into MLModel's inference engine, a private Cloud Run service (`Model_Pipeline/serving/`) that only the Backend's accounts may call. The API keeps a copy of each watch chunk in a bucket the engine reads, and asks it to score each patient's hours at a pace set per patient (1 to 60 minutes): Cloud Scheduler calls the API each minute, which queues a Cloud Task per patient due. The hour so far is stored as a provisional score until its final one. The Backend image drops the model, PyTorch and the MLModel copy.
**Why:** Scoring every hour from a job couldn't show the watch streaming, and loading the model in every job (4 GB, a minute to start) made a faster pace costly. The engine keeps the model loaded and each finished hour's summary, so scoring the hour so far takes about a second, and a new model needs no Backend change at all. It reads chunks from the bucket rather than the database, so it holds no database access; the database stays where chunks are kept, with the copy written before each upload is accepted.

## 5. Authentication

_Owner: TBD · Decide by: TBD_

| Option | Good | Bad |
|---|---|---|
| Firebase Auth | Easy to add to Android and web apps. Free tier. | Google-specific |
| Auth0 | Full-featured, works with any frontend | Another vendor to set up |
| Our own JWT login | Full control | Security risk if we build it ourselves |

**Decision:** _TBD_
**Why:** —

_Recorded 2026-11-21 from what is built · Owner: (fill in)_

**Decision:** Firebase Authentication for patients (Google or email) and staff (hospital email and password). Roles (nurse, doctor, admin) are Firebase custom claims, and the `staff` table, once an admin has changed an account, wins over the token.
**Why:** Ready-made sign-in for Android and the web, a free tier, and the same project sends the pushes. The `staff` table makes a role change or turning an account off take effect at once instead of when the token runs out.

## 6. Deploy target on GCP (all repos)

_Decided · Owner: Shaikh Basim · Date: 2026-11-21_

| Option | Good | Bad |
|---|---|---|
| Cloud Run | Simple. Scales to zero. Cheap. | Not Kubernetes, which the syllabus lists |
| GKE Autopilot | Kubernetes, matching the syllabus | More setup and upkeep |

**Decision:** Cloud Run, in `team17-mlops-neu` (`us-central1`). The API is a Cloud Run service (`api`); the scoring (§4) runs as Cloud Run jobs from the same image (`score-hours` hourly, `check-drift` nightly), started by Cloud Scheduler; the database is Cloud SQL `mednova-db`. All of it is Terraform in MLModel's `infra/`, next to the hosted MLflow, which already runs on Cloud Run.
**Why:** The TA confirmed Cloud Run counts for the Deployment grade. It runs the same container we test locally, scales to zero so idle time is free, and has jobs for work that runs on a schedule rather than per request, which is how scoring runs. MLflow already runs there, so the setup (Cloud SQL, Secret Manager, Workload Identity Federation) is one the team has built before. GKE would add a cluster to set up and keep running, for no gain at our size.

_Recorded 2026-11-21 from what is built · Owner: (fill in)_

**Decision:** Cloud Run: the API as a service, and the scoring, metrics, drift and data deletion jobs as Cloud Run jobs started by Cloud Scheduler (`.github/workflows/deploy.yml`, `docs/DEPLOY.md`). **Still to confirm with the TA** that Cloud Run counts for the Deployment grade.
**Why:** Simple, scales to zero, and jobs run from the same image as the API. If the TA requires Kubernetes, the same image runs on GKE Autopilot; only the deploy workflow changes.

## 7. CI checks

_Decided · Owner: Sam Selvaraj · Date: 2026-10-12_

**Decision:** GitHub Actions runs a secret scan, a data file guard and Markdown lint on every PR and every push to `dev` or `main`. Language checks get added once the stack is chosen.
**Why:** Everyone with access to a repo sees everything in it, and the project handles licensed health data, so a leaked key or committed data is the most costly mistake we could make. These checks don't depend on the undecided stack. GitHub Actions is built into GitHub and covered in the course.
