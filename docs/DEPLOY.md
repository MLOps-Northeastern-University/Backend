# Deploying the Backend to Cloud Run

[.github/workflows/deploy.yml](../.github/workflows/deploy.yml) deploys every merge to `main`: it builds the image, runs the database migrations as a Cloud Run job, points the API and the four scheduled jobs at the new image, checks `/health`, and emails the team the result. (Not `/healthz`: on Cloud Run, Google's front end answers that path itself, with a 404, before it reaches the API.) It is skipped until the repository variables below exist, so it doesn't fail before the Google Cloud project is ready.

The workflow only changes the image. The service, the jobs, their settings (accounts, env vars, secrets, memory), the schedules and who may call the API are Terraform in MLModel's [infra/](https://github.com/MLOps-Northeastern-University/MLModel/tree/dev/infra), next to the hosted MLflow, in project `team17-mlops-neu`, region `us-central1`. Nothing in Google Cloud is set up by hand.

**Status (2026-11-23):** the database, the secrets, the accounts and GitHub's sign-in are applied. The service, the jobs and the schedules come next; until they exist, a merge to `main` fails at the migrate step.

## 1. What runs where

| Name | Kind | Runs as | Runs | Command |
|---|---|---|---|---|
| `api` | Cloud Run service | `backend-api` | always (scales to zero) | `uvicorn app.main:app` |
| `migrate` | Cloud Run job | `backend-scoring` | before each deploy | `alembic upgrade head` |
| `score-hours` | Cloud Run job | `backend-scoring` | hourly, at :20 | `python -m scripts.score_hours` (the scoring backstop) |
| `scoring-dispatch` | Cloud Scheduler | `backend-scheduler` | every minute | `POST /internal/scoring/dispatch` on `api` |
| `scoring` | Cloud Tasks queue | `backend-scheduler` | per patient due | `POST /internal/scoring/patients/{id}` on `api` |
| `model-metrics` | Cloud Run job | `backend-scoring` | nightly, 02:00 UTC | `python -m scripts.compute_model_metrics` |
| `check-drift` | Cloud Run job | `backend-scoring` | nightly, 02:30 UTC | `python -m scripts.check_drift` |
| `end-and-purge` | Cloud Run job | `backend-scoring` | nightly, 03:00 UTC | `python -m scripts.end_and_purge` |

All of them use the same image, `us-central1-docker.pkg.dev/team17-mlops-neu/ml/api:<commit>`, and the `mednova` database on Cloud SQL `mednova-db`. `model-metrics` runs before `check-drift` because it rewrites the night's metrics, which the drift check reads.

## 2. Google Cloud setup

Once, by someone with Owner on the project, from MLModel's `infra/`:

```bash
gcloud auth application-default login
terraform init
terraform apply
```

| File | What it makes |
|---|---|
| `apis.tf` | The APIs, Cloud Scheduler, Logging and Monitoring among them |
| `backend.tf` | The `mednova` database and user, the two secrets, and the two accounts the Backend runs as. `backend-api` connects to the database and reads the secrets. `backend-scoring` also reads the model registry and harnet10's weights, and writes the drift reports, but can't reach the licensed data in the training-data bucket |
| `ci_access.tf` | GitHub's sign-in for this repository, and the `backend-deploy` account the workflow runs as (below) |

Still to come: the service and the jobs with their settings, public access to the API, the schedules, and the API's Firebase roles (below).

### Firebase is in its own project

Sign-in and pushes are in the Firebase project `mednova-dhruv`, not in `team17-mlops-neu`. On Cloud Run there's no key file, so Firebase would take the service's own project and refuse every sign-in. Two things fix that:

1. The `api` service's environment names the project, and the web app's key, which emails new staff their password link. Neither is secret:

   | Variable | Value |
   |---|---|
   | `FIREBASE_PROJECT_ID` | `mednova-dhruv` |
   | `FIREBASE_WEB_API_KEY` | the web app's key (Firebase console, Project settings, Your apps), as in Careportal's `VITE_FIREBASE_API_KEY` |

2. Three roles in `mednova-dhruv`, once, by an owner of that project (Terraform here signs in to `team17-mlops-neu` only):

   | Account | Role | Why |
   |---|---|---|
   | `backend-api` | `roles/firebaseauth.admin` | makes and changes staff accounts |
   | `backend-api` | `roles/firebasecloudmessaging.admin` | sends the pushes |
   | `backend-scoring` | `roles/firebasecloudmessaging.admin` | `end-and-purge` tells the phone monitoring ended |

   ```bash
   SA=iam.gserviceaccount.com
   gcloud projects add-iam-policy-binding mednova-dhruv --member="serviceAccount:backend-api@team17-mlops-neu.$SA" --role=roles/firebaseauth.admin
   gcloud projects add-iam-policy-binding mednova-dhruv --member="serviceAccount:backend-api@team17-mlops-neu.$SA" --role=roles/firebasecloudmessaging.admin
   gcloud projects add-iam-policy-binding mednova-dhruv --member="serviceAccount:backend-scoring@team17-mlops-neu.$SA" --role=roles/firebasecloudmessaging.admin
   ```

   Checking a sign-in needs no role, only the right project. The `end-and-purge` job also needs `FIREBASE_PROJECT_ID` and `PUSH_ENABLED=true` in its environment, like `api`.

## 3. Secrets

Terraform generates both and keeps them in Secret Manager. Neither is ever in code, config or GitHub.

| Secret | Read as | What it is |
|---|---|---|
| `backend-database-url` | `DATABASE_URL` | The database URL, through the Cloud SQL socket |
| `backend-secret-key` | `SECRET_KEY` | Scrambles the one-time codes. Changing it makes codes already printed stop working, so it is never replaced |

`FIREBASE_PROJECT_ID` and `FIREBASE_WEB_API_KEY` are plain environment variables, not secrets (section 2).

## 4. GitHub signs in without a key

GitHub Actions in this repository sign in as `backend-deploy` through Workload Identity Federation (the `backend` provider in the `github` pool), with a short-lived token instead of a key file. `backend-deploy` can only:

- push images to the `ml` repository;
- update the Cloud Run service and jobs (`roles/run.developer`);
- run them as `backend-api` or `backend-scoring`, and no other account.

It can't read the database, the secrets or the buckets.

## 5. Repository variables and secrets

In GitHub: **Settings → Secrets and variables → Actions**. The variables are set; none of them is secret.

| Variable | Value |
|---|---|
| `GCP_PROJECT_ID` | `team17-mlops-neu` |
| `GCP_WIF_PROVIDER` | `projects/818790524724/locations/global/workloadIdentityPools/github/providers/backend` |
| `GCP_SERVICE_ACCOUNT` | `backend-deploy@team17-mlops-neu.iam.gserviceaccount.com` |

The email after each deploy uses the same five secrets as MLModel's alerts, with the same Gmail app password: `ALERT_EMAIL`, `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER` and `SMTP_PASSWORD`. Without them the email is skipped, and a failed email never fails the deploy.

## 6. The inference engine

The image has no model and no MLModel code: MLModel's inference engine (Cloud Run service `engine`, MLModel `infra/engine.tf`) loads and runs the released model, and the API and `score-hours` call it with a Google ID token for their own accounts, the only ones allowed to (`run.invoker`). Its address reaches the Backend as `ENGINE_URL` (MLModel `infra/scoring.tf`), with the watch bucket's folders, the queue and the internal callers' account. The engine has to be running before this Backend is deployed, or nothing is scored.

## 7. The first admin

Staff accounts are managed in the care portal's admin area, which needs one admin to start:

```bash
python -m scripts.set_staff_role <you>@mednova-hospital.org admin
```

## Rolling back

Images are tagged with the commit they were built from. To list them: `gcloud artifacts docker images list us-central1-docker.pkg.dev/team17-mlops-neu/ml/api --include-tags`.

- **The API:** in the Cloud Run console, send 100% of traffic to the previous revision, or run `gcloud run services update-traffic api --to-revisions <revision>=100 --region us-central1`. Later deploys then get no traffic until `gcloud run services update-traffic api --to-latest --region us-central1`.
- **The jobs:** `gcloud run jobs update <job> --image <older image> --region us-central1`.
- **A phone model:** Rollback in the care portal's admin area (`POST /v1/admin/models/{id}/rollback`).
- **The server's scoring model:** point the MLModel registry's `active.json` back at the previous version; the engine serves it within a minute.
- **A migration:** `alembic downgrade -1` from a laptop connected to the database (Cloud SQL Auth Proxy). Check the migration's `downgrade()` first.
