# Deploying the Backend to Cloud Run

[.github/workflows/deploy.yml](../.github/workflows/deploy.yml) deploys every merge to `main`: it builds the image, runs the database migrations as a Cloud Run job, deploys the API, updates the four scheduled jobs, and checks `/healthz`. It is skipped until the repository variables below exist, so it doesn't fail before the Google Cloud project is ready.

Everything below is done once, by someone with Owner on the project. Replace the values in `<...>`.

## 1. What runs where

| Name | Kind | Runs | Command |
|---|---|---|---|
| `mednova-api` | Cloud Run service | always (scales to zero) | `uvicorn app.main:app` |
| `mednova-migrate` | Cloud Run job | before each deploy | `alembic upgrade head` |
| `mednova-score-hours` | Cloud Run job | hourly, at :20 | `python -m scripts.score_hours` |
| `mednova-model-metrics` | Cloud Run job | nightly, 02:00 UTC | `python -m scripts.compute_model_metrics` |
| `mednova-check-drift` | Cloud Run job | nightly, 02:30 UTC | `python -m scripts.check_drift` |
| `mednova-end-and-purge` | Cloud Run job | nightly, 03:00 UTC | `python -m scripts.end_and_purge` |

All of them use the same image and the same Cloud SQL database.

## 2. Google Cloud setup

```bash
PROJECT=<project-id>; REGION=us-east1
gcloud config set project $PROJECT
gcloud services enable run.googleapis.com sqladmin.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com cloudscheduler.googleapis.com iamcredentials.googleapis.com fcm.googleapis.com

# Images
gcloud artifacts repositories create mednova --repository-format docker --location $REGION

# Database: PostgreSQL 16
gcloud sql instances create mednova-db --database-version POSTGRES_16 --region $REGION --tier db-f1-micro
gcloud sql databases create mednova --instance mednova-db
gcloud sql users create mednova --instance mednova-db --password <a-long-password>

# The identity the API and jobs run as
gcloud iam service-accounts create mednova-runtime
RUNTIME=mednova-runtime@$PROJECT.iam.gserviceaccount.com
for role in roles/cloudsql.client roles/secretmanager.secretAccessor roles/firebase.sdkAdminServiceAgent; do
  gcloud projects add-iam-policy-binding $PROJECT --member serviceAccount:$RUNTIME --role $role
done
# Reading the model registry and harnet10, writing drift reports
gcloud storage buckets add-iam-policy-binding gs://team17-mlops-neu-models --member serviceAccount:$RUNTIME --role roles/storage.objectViewer
gcloud storage buckets add-iam-policy-binding gs://team17-mlops-neu-training-data --member serviceAccount:$RUNTIME --role roles/storage.objectAdmin
```

If the Firebase project is a different Google Cloud project, give `$RUNTIME` the **Firebase Authentication Admin** and **Firebase Cloud Messaging Admin** roles there instead.

## 3. Secrets

```bash
printf '%s' "postgresql+psycopg://mednova:<password>@/mednova?host=/cloudsql/$PROJECT:$REGION:mednova-db" \
  | gcloud secrets create database-url --data-file=-
python -c "import secrets; print(secrets.token_urlsafe(48), end='')" | gcloud secrets create secret-key --data-file=-
printf '%s' "<firebase web api key>" | gcloud secrets create firebase-web-api-key --data-file=-
```

`SECRET_KEY` scrambles the one-time codes. Changing it makes codes already printed stop working, so set it once.

## 4. GitHub signs in without a key

```bash
gcloud iam service-accounts create github-deploy
DEPLOY=github-deploy@$PROJECT.iam.gserviceaccount.com
for role in roles/run.admin roles/artifactregistry.writer roles/iam.serviceAccountUser; do
  gcloud projects add-iam-policy-binding $PROJECT --member serviceAccount:$DEPLOY --role $role
done
gcloud iam workload-identity-pools create github --location global
gcloud iam workload-identity-pools providers create-oidc backend --location global --workload-identity-pool github \
  --issuer-uri https://token.actions.githubusercontent.com \
  --attribute-mapping google.subject=assertion.sub,attribute.repository=assertion.repository \
  --attribute-condition "assertion.repository == 'MLOps-Northeastern-University/Backend'"
POOL=$(gcloud iam workload-identity-pools describe github --location global --format 'value(name)')
gcloud iam service-accounts add-iam-policy-binding $DEPLOY --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/$POOL/attribute.repository/MLOps-Northeastern-University/Backend"
```

## 5. Repository variables

In GitHub: **Settings → Secrets and variables → Actions → Variables**. None of these are secret.

| Variable | Example |
|---|---|
| `GCP_PROJECT_ID` | `team17-mlops-neu` |
| `GCP_REGION` | `us-east1` |
| `ARTIFACT_REPO` | `mednova` |
| `CLOUD_SQL_INSTANCE` | `team17-mlops-neu:us-east1:mednova-db` |
| `GCP_RUNTIME_SERVICE_ACCOUNT` | `mednova-runtime@team17-mlops-neu.iam.gserviceaccount.com` |
| `GCP_DEPLOY_SERVICE_ACCOUNT` | `github-deploy@team17-mlops-neu.iam.gserviceaccount.com` |
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | `projects/<number>/locations/global/workloadIdentityPools/github/providers/backend` |
| `CORS_ORIGINS` | `["https://<portal>.web.app"]` |

Once `GCP_PROJECT_ID` is set, the next merge to `main` deploys.

## 6. Schedules

After the first deploy has created the jobs:

```bash
schedule() {
  gcloud scheduler jobs create http "$1" --location $REGION --schedule "$2" --time-zone UTC \
    --uri "https://run.googleapis.com/v2/projects/$PROJECT/locations/$REGION/jobs/$1:run" \
    --http-method POST --oauth-service-account-email $RUNTIME
}
gcloud projects add-iam-policy-binding $PROJECT --member serviceAccount:$RUNTIME --role roles/run.invoker
schedule mednova-score-hours   "20 * * * *"
schedule mednova-model-metrics "0 2 * * *"
schedule mednova-check-drift   "30 2 * * *"
schedule mednova-end-and-purge "0 3 * * *"
```

## 7. The first admin

Staff accounts are managed in the care portal's admin area, which needs one admin to start:

```bash
python -m scripts.set_staff_role <you>@mednova-hospital.org admin
```

## Rolling back

- **The API:** in the Cloud Run console, send 100% of traffic to the previous revision, or run `gcloud run services update-traffic mednova-api --to-revisions <revision>=100 --region $REGION`.
- **A phone model:** Rollback in the care portal's admin area (`POST /v1/admin/models/{id}/rollback`).
- **The server's scoring model:** point the MLModel registry's `active.json` back at the previous version; the next hourly run uses it.
- **A migration:** `alembic downgrade -1` from a laptop connected to the database (Cloud SQL Auth Proxy). Check the migration's `downgrade()` first.
