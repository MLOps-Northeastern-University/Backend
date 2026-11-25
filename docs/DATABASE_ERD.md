# MedNova database diagram

Entity-relationship diagrams for the tables in the MedNova tables document (DATABASE_TABLES.md): the target design, with the COPS changes applied.

- **Types for the 18 built tables** come from the Backend (`app/models.py`, branch `basim`), as PostgreSQL types. Types for the tables still to build (`patient_conditions`, `care_teams`, `staff`, `clinical_exams` and `outcomes`) are proposals.
- **Columns marked `new`** are changes the tables document asks for that aren't built yet.
- **`recordings` is left out,** since it should be removed.
- **There's no `scores` table.** A patient's risk score, tier and its parts are worked out when the portal asks for them, from `predictions`, `responses`, `dose_events`, `alerts` and `wrist_hours`, so nothing has to keep them up to date. A table can come later if the team needs the scores' history.

The first diagram shows every table and how they link. The next four show each group's columns.

## How to read the lines

Each end of a line says how many rows can be on that side.

| End of the line | Means |
|---|---|
| `\|\|` | Exactly one |
| `\|o` or `o\|` | Zero or one |
| `\|{` or `}\|` | One or many |
| `o{` or `}o` | Zero or many |

For example, `patients ||--o{ watch_chunks` means one patient has zero or many watch chunks, and each chunk belongs to exactly one patient.

- **Solid line:** a foreign key. The label is the column that holds it. In the overview, unlabelled lines from `patients` are `patient_id`.
- **Dashed line:** the tables match on a value, with no foreign key, so the row on the "one" side may be missing (`|o`). Examples are model IDs, staff Firebase IDs, and the hour of `wrist_hours`.
- **Keys:** `PK` is the primary key, `FK` a foreign key, `UK` unique on its own. "Unique per patient" means unique together with `patient_id`.

There's no direct many-to-many link. Patients and model versions are many-to-many, but through `predictions` and `model_statuses`. `wrist_hours` and `watch_chunks` are many-to-many by value: an hour is built from its chunks (usually 6, more when a recording gap splits one), and a chunk feeds the hour it falls in, or two hours when it crosses the hour.

## 1. Overview

```mermaid
erDiagram
    patients ||--|| enrollments : ""
    patients ||--o{ patient_conditions : ""
    patients ||--o{ profile_changes : ""
    patients ||--o{ watch_chunks : ""
    patients ||--o{ responses : ""
    patients ||--o{ dose_events : ""
    patients ||--o{ readings : ""
    patients ||--o{ patient_requests : ""
    patients ||--o{ messages : ""
    patients ||--o{ prescriptions : ""
    patients ||--o{ appointments : ""
    patients ||--o{ labs : ""
    patients ||--o{ clinical_exams : ""
    patients ||--o{ wrist_hours : ""
    patients ||--o{ predictions : ""
    patients ||--o{ model_statuses : ""
    patients ||--o{ alerts : ""
    prescriptions ||--o{ dose_events : medicine_id
    appointments |o--o{ patient_requests : appointment_id
    care_teams |o--o{ staff : care_team_id

    model_versions |o..o{ enrollments : model_id
    model_versions |o..o{ predictions : model_id
    model_versions |o..o{ model_statuses : model_id
    model_versions |o..o{ model_metrics : model_id
    wrist_hours }o..|{ watch_chunks : "patient, hour"
    wrist_hours }o..o{ predictions : "patient, hour"
    wrist_hours }o..o{ responses : "patient, hour"
    staff |o..o{ patients : created_by
    staff |o..o{ prescriptions : prescribed_by
    staff |o..o{ clinical_exams : entered_by
    staff |o..o{ alerts : reviewed_by
    staff |o..o{ model_versions : rolled_out_by

    outcomes {
        uuid id PK "no links: anonymous, kept after deletion"
    }
```

## 2. People and access

```mermaid
erDiagram
    patients ||--|| enrollments : patient_id
    patients ||--o{ patient_conditions : patient_id
    patients ||--o{ profile_changes : patient_id
    care_teams |o--o{ staff : care_team_id
    staff |o..o{ patients : created_by
    model_versions |o..o{ enrollments : "model_id, previous_model_id"

    patients {
        uuid id PK
        varchar(200) full_name
        varchar(120) preferred_name
        varchar(30) phone
        varchar(200) email
        integer profile_version
        integer age
        varchar(10) sex
        varchar(10) handedness "new"
        json conditions "e.g. parkinsons"
        varchar(20) source "new: clinic or cops_replay"
        varchar(128) created_by "staff Firebase ID"
        timestamptz created_at
    }
    enrollments {
        uuid id PK
        uuid patient_id FK, UK
        varchar(20) status "pending, active, ended"
        varchar(64) code_hash UK
        timestamptz code_expires_at
        varchar(128) firebase_uid UK
        timestamptz enrolled_at
        varchar(4096) push_token
        timestamptz push_token_updated_at
        integer monitoring_days
        timestamptz ended_at
        varchar(40) end_reason
        json care_team
        json watch_settings "rate_hz, chunk_minutes, from, to, wrist"
        varchar(100) model_id "manual override"
        varchar(100) previous_model_id
    }
    patient_conditions {
        uuid id PK
        uuid patient_id FK
        varchar(40) condition
        integer pack_version
        json details "pd_subtype, dominant_side, hoehn_yahr, years_since_diagnosis, dbs"
        timestamptz started_at
        timestamptz ended_at
    }
    profile_changes {
        uuid id PK
        uuid patient_id FK
        json changes
        integer version
        timestamptz received_at
    }
    care_teams {
        uuid id PK
        varchar(200) clinic_name
        varchar(200) doctor_name
        varchar(30) phone
        varchar(200) hours
    }
    staff {
        varchar(128) firebase_uid PK
        varchar(200) full_name
        varchar(30) role
        uuid care_team_id FK
    }
```

`care_teams` and `staff` are optional tables.

## 3. From the patient

```mermaid
erDiagram
    patients ||--o{ watch_chunks : patient_id
    patients ||--o{ responses : patient_id
    patients ||--o{ dose_events : patient_id
    patients ||--o{ readings : patient_id
    patients ||--o{ patient_requests : patient_id
    prescriptions ||--o{ dose_events : medicine_id
    appointments |o--o{ patient_requests : appointment_id

    watch_chunks {
        uuid id PK
        uuid patient_id FK
        varchar(128) client_id "unique per patient"
        timestamptz start
        timestamptz end
        bigint start_ms
        integer rate_hz
        varchar(10) units
        integer counts_per_g
        integer samples
        varchar(20) wrist
        integer worn_minutes
        varchar(20) format "CLA1"
        varchar(64) sha256
        varchar(500) file_path "new: replaces data bytea, file in Cloud Storage"
        float mean_magnitude_g
        timestamptz received_at
    }
    responses {
        uuid id PK
        uuid patient_id FK
        varchar(128) client_id "unique per patient"
        varchar(40) condition
        integer pack_version
        json answers "kinesia, tremor, freezing, fall"
        varchar(30) trigger "daily, care_team_request or patient"
        timestamptz period_start "the UTC hour answered about"
        timestamptz period_end
        timestamptz answered_at
        timestamptz received_at
    }
    dose_events {
        uuid id PK
        uuid patient_id FK
        varchar(128) client_id "unique per patient"
        uuid medicine_id FK
        varchar(10) status "new: taken or missed"
        timestamptz scheduled_for "new"
        timestamptz taken_at "empty when missed"
        timestamptz received_at
    }
    readings {
        uuid id PK
        uuid patient_id FK
        varchar(128) client_id "unique per patient"
        varchar(40) metric
        timestamptz time
        timestamptz start
        timestamptz end
        json payload
        timestamptz received_at
    }
    patient_requests {
        serial id PK
        uuid patient_id FK
        varchar(128) client_id "unique per patient"
        varchar(30) type "appointment, urgent_appointment, call_back"
        varchar(500) reason
        json preferred_times
        varchar(20) status "open, scheduled, called_back, closed"
        varchar(500) note
        integer appointment_id FK
        timestamptz created_at
        timestamptz updated_at
    }
```

## 4. Care

```mermaid
erDiagram
    patients ||--o{ messages : patient_id
    patients ||--o{ prescriptions : patient_id
    patients ||--o{ appointments : patient_id
    patients ||--o{ labs : patient_id
    patients ||--o{ clinical_exams : patient_id
    staff |o..o{ prescriptions : prescribed_by
    staff |o..o{ clinical_exams : entered_by

    messages {
        serial id PK
        uuid patient_id FK
        varchar(30) type
        varchar(200) title
        varchar(2000) body
        json action
        timestamptz created_at
    }
    prescriptions {
        uuid id PK
        uuid patient_id FK
        varchar(200) name
        varchar(100) dose
        json times "local time, e.g. 08:00"
        varchar(128) prescribed_by "staff Firebase ID"
        timestamptz started_at
        timestamptz ended_at
    }
    appointments {
        serial id PK
        uuid patient_id FK
        timestamptz start
        timestamptz end
        varchar(20) type "in_person or video"
        varchar(200) with_whom
        varchar(300) location
        varchar(500) video_url
        varchar(20) status "confirmed or cancelled"
    }
    labs {
        serial id PK
        uuid patient_id FK
        varchar(200) test_name
        float value
        varchar(40) unit
        varchar(100) reference_range
        varchar(10) flag "low, normal, high"
        date collected_on
        varchar(1000) note
        varchar(500) file_path "new: replaces file bytea"
        timestamptz created_at
    }
    clinical_exams {
        uuid id PK
        uuid patient_id FK
        varchar(40) scale "UPDRS Part III"
        varchar(10) medication_state "off or on"
        float medication_dose_mg
        varchar(10) dbs_state "off or on, empty if no DBS"
        integer total_score
        json items "27 item scores"
        date examined_on
        varchar(128) entered_by "staff Firebase ID"
        timestamptz created_at
    }
```

## 5. Model and monitoring

```mermaid
erDiagram
    patients ||--o{ wrist_hours : patient_id
    patients ||--o{ predictions : patient_id
    patients ||--o{ model_statuses : patient_id
    patients ||--o{ alerts : patient_id
    wrist_hours }o..|{ watch_chunks : "patient, hour"
    wrist_hours }o..o{ predictions : "patient, hour"
    wrist_hours }o..o{ responses : "patient, hour"
    model_versions |o..o{ predictions : model_id
    model_versions |o..o{ model_statuses : "model_id, previous_model_id"
    model_versions |o..o{ model_metrics : model_id
    staff |o..o{ alerts : reviewed_by
    staff |o..o{ model_versions : rolled_out_by

    wrist_hours {
        uuid id PK
        uuid patient_id FK "unique with hour_start"
        timestamptz hour_start "UTC clock hour"
        varchar(20) wrist "e.g. most_affected"
        integer chunk_count
        integer valid_seconds "100 Hz samples"
        integer worn_seconds "not in a long still stretch"
        boolean worn "half of valid_seconds worn"
        integer n_gaps
        integer n_clipped
        varchar(20) status "ok, insufficient_data, unsupported_rate"
        float move_mean
        float move_std
        float move_p95
        float still_fraction
        float tremor_mean
        float tremor_p95
        float tremor_ratio
        integer feature_spec_version
        timestamptz computed_at
    }
    predictions {
        uuid id PK
        uuid patient_id FK
        varchar(128) client_id "unique per patient"
        varchar(100) model_id
        varchar(40) pack_id
        timestamptz made_at
        timestamptz hour_start
        varchar(10) source "phone or server"
        json output "off_risk"
        json payload
        timestamptz received_at
    }
    model_statuses {
        uuid id PK
        uuid patient_id FK
        varchar(100) model_id
        varchar(30) status
        varchar(500) reason
        varchar(100) previous_model_id
        varchar(30) app_version
        timestamptz at
        timestamptz received_at
    }
    model_versions {
        varchar(100) model_id PK
        varchar(60) family
        integer version
        varchar(40) pack_id
        integer feature_spec_version
        varchar(30) min_app_version
        json inputs "the 7 feature names"
        json output "off_risk, nudge_above"
        json test_cases
        json training_stats "for drift checks"
        varchar(500) tflite_path
        varchar(64) sha256
        bigint size_bytes
        varchar(20) status "candidate, canary, active, retired"
        integer rollout_percent
        varchar(20) mlflow_model_version
        timestamptz created_at
        varchar(128) rolled_out_by
        timestamptz rolled_out_at
    }
    model_metrics {
        uuid id PK
        date night "a UTC day"
        varchar(100) model_id "empty for numbers about the data"
        varchar(60) name "e.g. off_recall, psi_move_mean"
        varchar(100) slice "all, or e.g. sex=female with 5+ patients"
        float value
        integer count
        json details "e.g. confusion matrix, cutoff"
        timestamptz computed_at
    }
    alerts {
        uuid id PK
        uuid patient_id FK
        varchar(30) kind
        varchar(60) rule_id "e.g. FALL_REPORTED"
        varchar(500) reason
        timestamptz created_at
        varchar(20) status "open or reviewed"
        varchar(128) reviewed_by
        timestamptz reviewed_at
    }
    outcomes {
        uuid id PK "random, not the patient ID"
        varchar(40) condition
        integer monitoring_days
        varchar(40) ended_reason
        json summary
        timestamptz created_at
    }
```

`model_id` has no foreign key on purpose: a phone can report a model the registry doesn't list, like the demo model built into the app.
