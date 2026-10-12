# Backend

The server side of our Parkinson's monitoring system. It receives smartwatch data from the patient app, runs the ML model on it, stores the results, and serves them to Careportal.

> **Status:** setting up. The tech stack isn't decided yet. Sections marked _TBD_ get filled in once it is.

## What this repo does

- Accepts uploads of watch sensor data, medication logs and check-ins from the patient app
- Runs the symptom model (from [MLModel](https://github.com/MLOps-Northeastern-University/MLModel)) on incoming data
- Stores raw summaries and model outputs per patient
- Serves the API that the patient app and Careportal use

## Related repos

| Repo | Role |
|---|---|
| [AndroidApp](https://github.com/MLOps-Northeastern-University/AndroidApp) | Patient app (native Android, Java), sends data here |
| [Careportal](https://github.com/MLOps-Northeastern-University/Careportal) | Clinician web portal, reads from here |
| [MLModel](https://github.com/MLOps-Northeastern-University/MLModel) | Data and model pipelines; produces the model this service runs |
| **Backend** | This repo |

## Architecture

The options we considered for each technical choice and why we picked the one we did: [ARCHITECTURE.md](ARCHITECTURE.md).

## Getting started

_TBD once the stack is chosen._ The goal is a single command that runs the service and its database locally.

## Running tests

_TBD._

## Configuration

Copy `.env.example` to `.env` and fill in local values. Never commit real secrets. They live in GitHub and cloud secret stores.

## API

_TBD._ The API spec will be generated from the code and is the contract the app and portal are built against. Change it only through a reviewed PR.

## Data rules

- Never commit patient data, dataset files (PADS, MJFF Levodopa, Parkinson@Home) or model weights.
- Don't log health values or patient identifiers.

## Checks

Every PR and every push to `dev` or `main` runs [.github/workflows/checks.yml](.github/workflows/checks.yml). Once branch protection requires them, a PR can't merge until they pass.

| Check | What it does |
|---|---|
| Secret scan | Fails if a key, token or password is committed (gitleaks) |
| Data file guard | Fails on data or model files (`.csv`, `.h5`, `.pt` and similar) or any file over 5 MB. Small synthetic test data may go in `tests/fixtures/`. |
| Markdown lint | Fails on broken Markdown. Rules are relaxed; see `.markdownlint-cli2.yaml`. |

Dependabot opens PRs to keep the workflow's actions up to date. Language checks get added here once the stack is chosen.

To run the Markdown check locally: `npx markdownlint-cli2 "**/*.md"`

## Contributing

`main` holds the stable version we demo and submit. `dev` is where work comes together. Nobody pushes directly to either.

1. Branch from `dev` as `<your-name>/<issue>-short-name`, e.g. `sam/12-upload-endpoint`.
2. Add a row to **Progress** below in the same PR.
3. Open a PR into `dev`. CI must pass and one teammate must approve.
4. Squash-merge into `dev` and delete the branch.

**Releases:** when `dev` is stable (end of a sprint, or before a graded submission), open a PR from `dev` into `main`. Merge it with **Create a merge commit**, not squash. Squashing here makes the two branches' histories diverge and causes false conflicts on every later release.

## Progress

Newest first. One row per merged PR.

| Date | Who | What changed | PR |
|---|---|---|---|
| 2026-10-12 | Sam Selvaraj | Updated docs: AndroidApp is native Android (Java), and the wording no longer assumes the repos are public | — |
| 2026-10-12 | Sam Selvaraj | Updated CI actions: actions/checkout v7, actions/setup-node v7 | — |
| 2026-10-12 | Sam Selvaraj | Added a tests line to the PR template | — |
| 2026-10-12 | Sam Selvaraj | Added `dev` branch flow: PRs go to `dev`, release PRs move `dev` into `main` | — |
| 2026-10-12 | Sam Selvaraj | Added CI checks (secret scan, data file guard, Markdown lint), .gitignore, PR template and Dependabot | — |
| 2026-10-12 | Sam Selvaraj | Added README and ARCHITECTURE.md | — |
