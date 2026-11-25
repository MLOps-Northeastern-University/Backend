"""One patient's model inputs, built from this database the way the data pipeline built them for training.

A saved model lists the inputs it needs (its `needs`); dataset_for builds exactly those, so any
model family scores as long as it needs only these:

    windows    the watch's chunks, cut into 10-s windows by the data pipeline's own code
               (data_pipeline.sensor): resampled to 30 Hz on the same grid, the mean removed, worn
               or not, oriented per wear bout, and read as a left wrist
    events     doses, with their LEDD from the data pipeline's table, and check-ins, scored as the
               diary is (kinesia -3 to 3, tremor 0 to 2)
    patients   the watch on the more affected side (the plan puts it there), and DBS
    features   the 7 hourly features wrist_hours.py computes as each chunk arrives

Where live data differs from training, and what stands in for it:

    - No temperature: the watch's own wear signal (each chunk's worn_minutes) stands in for the
      diary's worn flag. The sensor's test (cold and still) needs temperature, so it never marks a
      window off here; the watch's signal does.
    - No diary: a wear bout's orientation is judged on all its worn windows (training used the
      waking ones).
    - Doses: the ones the patient logged, as on time, as training's diary doses all were. Drugs the
      LEDD table doesn't name for MedNOVA (its names: mednova section), a dose that can't be read
      (dose_mg), and the levodopa boosters (entacapone, opicapone, istradefylline: training raised
      the levodopa doses they cover; not done here yet) are left out, with a warning.

The clock: seconds since the first hour built (the model never uses the time of day), so hour i of
the dataset is span.start plus i hours.
"""

import copy
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.model_metrics import answer_score
from app.models import DoseEvent, Patient, Prescription, QuestionnaireResponse, WatchChunk, WristHour, as_utc
from app.scoring.pipelines import data_config, use_pipelines
from app.watch import read_chunk
from app.wrist_features import FEATURE_NAMES

logger = logging.getLogger("mednova.scoring")

HOUR_S = 3600
# The LEDD table's names for how MedNOVA's prescriptions write a drug (Data_Pipeline/config/ledd.yaml).
LEDD_NAMES = "mednova"
# A chunk counts as worn when the watch said it was worn for at least half of it.
WORN_SHARE = 0.5


class InputsMissing(ValueError):
    """The patient's record lacks what the model needs (the affected side, DBS)."""


@dataclass(frozen=True)
class Span:
    """The hours one dataset covers: `hours` whole hours from `start`, an hour boundary in UTC."""

    start: datetime
    hours: int

    @property
    def end(self) -> datetime:
        return self.start + timedelta(hours=self.hours)

    def seconds(self, when: datetime) -> float:
        return (as_utc(when) - self.start).total_seconds()

    def hour_start(self, index: int) -> datetime:
        return self.start + timedelta(hours=index)


# ---- windows ---------------------------------------------------------------------------------

def _chunk_samples(chunk: WatchChunk, span: Span):
    """(seconds on the span's clock, xyz in g, rate) of one stored chunk."""
    header, counts = read_chunk(chunk.data)
    rate = header["rate_hz"]
    t = span.seconds(datetime.fromtimestamp(header["start_ms"] / 1000, tz=span.start.tzinfo))
    return t + np.arange(len(counts)) / rate, counts.astype(float) / header["counts_per_g"], rate


def _chunk_worn(chunk: WatchChunk) -> bool:
    minutes = (as_utc(chunk.end) - as_utc(chunk.start)).total_seconds() / 60
    return minutes > 0 and chunk.worn_minutes >= WORN_SHARE * minutes


def windows_for(db: Session, patient: Patient, span: Span, spec):
    """The patient's 10-s windows over the span, cut and oriented as the data pipeline does."""
    use_pipelines()
    from data_pipeline import sensor
    from model_pipeline.core.data import Windows

    if patient.affected_side not in ("left", "right"):
        raise InputsMissing("the patient's affected side isn't set (PATCH /v1/staff/patients/{id})")
    cfg = data_config()
    chunks = db.scalars(
        select(WatchChunk)
        .where(WatchChunk.patient_id == patient.id, WatchChunk.end > span.start, WatchChunk.start < span.end)
        .order_by(WatchChunk.start)
    ).all()
    decoded = [(chunk, *_chunk_samples(chunk, span)) for chunk in chunks]

    parts = []
    for hour in range(span.hours):
        lo, hi = hour * HOUR_S, (hour + 1) * HOUR_S
        # One recording's samples in this hour, at one rate (the chunks of a recording share it).
        pieces = [(t[(t >= lo) & (t < hi)], xyz[(t >= lo) & (t < hi)], rate, chunk)
                  for chunk, t, xyz, rate in decoded if ((t >= lo) & (t < hi)).any()]
        if not pieces:
            continue
        rate = pieces[0][2]
        pieces = [p for p in pieces if p[2] == rate]
        t = np.concatenate([p[0] for p in pieces])
        xyz = np.concatenate([p[1] for p in pieces])
        samples = pd.DataFrame({"Time": t, "X": xyz[:, 0], "Y": xyz[:, 1], "Z": xyz[:, 2]})
        hour_cfg = copy.deepcopy(cfg)
        hour_cfg["sensor"]["sampling_rate_hz"] = rate
        win = sensor.hour_windows(samples, 0, hour_cfg)
        if not len(win["time_s"]):
            continue
        # The watch's wear signal for each window: that of the chunk its middle falls in.
        middle = win["time_s"] + spec.seconds / 2
        worn = np.zeros(len(middle), bool)
        for piece_t, _, _, chunk in pieces:
            inside = (middle >= piece_t[0]) & (middle <= piece_t[-1])
            worn[inside] = _chunk_worn(chunk)
        parts.append({**win, "watch_worn": worn})

    if not parts:
        empty = sensor.empty_windows(cfg)
        return Windows(time_s=empty["time_s"], worn=np.zeros(0, bool), signal=empty["signal"])
    win = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    worn = sensor.wear_flags(win["time_s"], win["signal"], np.full(len(win["time_s"]), np.nan), win["watch_worn"], cfg)
    bouts = sensor.wear_bouts(win["time_s"], worn, cfg["orientation"]["rewear_gap_minutes"] * 60)
    turned = sensor.turned_by_bout(win["mean"], worn, worn, bouts, cfg)
    sensor.orient(win["signal"], turned, patient.affected_side, cfg)
    return Windows(time_s=win["time_s"], worn=worn, signal=win["signal"])


# ---- events: doses and check-ins ---------------------------------------------------------------

@lru_cache
def _ledd_table():
    use_pipelines()
    from data_pipeline.ledd import LeddTable

    return LeddTable.load(data_config())


def dose_mg(name: str, dose: str) -> float | None:
    """The milligrams a prescription's dose gives the LEDD: the levodopa's, for a combination.

    A combination's dose lists each drug's amount in its name's order, so the levodopa is the number
    in levodopa's place: "carbidopa/levodopa" "25/100 mg" -> 100, "levodopa/carbidopa" "100/25 mg"
    -> 100. A single drug's dose is its one number: "pramipexole" "0.25 mg" -> 0.25. Anything else
    (no number, or numbers that don't line up with the name) is None: the dose is left out, never
    guessed.
    """
    numbers = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", dose or "")]
    # Each drug's first word, so a form after it still counts: "carbidopa/levodopa cr".
    drugs = [(part.split() or [""])[0] for part in name.lower().split("/")]
    if len(numbers) == 1:
        return numbers[0]
    if "levodopa" in drugs and len(numbers) == len(drugs):
        return numbers[drugs.index("levodopa")]
    return None


def events_for(db: Session, patient: Patient, span: Span) -> pd.DataFrame:
    """The patient's doses (with LEDD) and check-ins over the span, in the model's events columns."""
    pid, table, rows, unknown = str(patient.id), _ledd_table(), [], set()
    doses = db.execute(
        select(DoseEvent, Prescription)
        .join(Prescription, DoseEvent.medicine_id == Prescription.id)
        .where(DoseEvent.patient_id == patient.id, DoseEvent.status == "taken",
               DoseEvent.taken_at >= span.start, DoseEvent.taken_at < span.end)
    ).all()
    fixed_days = set()
    for dose, medicine in doses:
        drug = table.drug(medicine.name, LEDD_NAMES)
        mg = dose_mg(medicine.name, medicine.dose)
        if drug is None or drug.rule in ("none", "levodopa_boost") or (drug.rule == "dose" and mg is None):
            unknown.add(medicine.name)
            continue
        day = as_utc(dose.taken_at).date()
        if drug.rule == "fixed":
            if (drug.id, day) in fixed_days:
                continue
            fixed_days.add((drug.id, day))
        ledd = mg * drug.factor if drug.rule == "dose" else drug.factor
        rows.append({"participant_id": pid, "time_s": span.seconds(dose.taken_at), "kind": "dose", "ledd": ledd,
                     "source": "on_time", "kinesia_score": np.nan, "tremor_score": np.nan})
    if unknown:
        logger.warning("doses left out: no LEDD for %s (add them under names: mednova in ledd.yaml)", sorted(unknown))

    checkins = db.scalars(
        select(QuestionnaireResponse)
        .where(QuestionnaireResponse.patient_id == patient.id,
               QuestionnaireResponse.answered_at >= span.start, QuestionnaireResponse.answered_at < span.end)
    ).all()
    for response in checkins:
        kinesia, tremor = answer_score(response, "kinesia"), answer_score(response, "tremor")
        if kinesia is None and tremor is None:
            continue
        rows.append({"participant_id": pid, "time_s": span.seconds(response.answered_at), "kind": "check_in",
                     "ledd": np.nan, "source": None, "kinesia_score": kinesia, "tremor_score": tremor})
    columns = ["participant_id", "time_s", "kind", "ledd", "source", "kinesia_score", "tremor_score"]
    return pd.DataFrame(rows, columns=columns).sort_values("time_s", ignore_index=True)


# ---- the patient, and the hourly features --------------------------------------------------------

def patients_for(patient: Patient) -> pd.DataFrame:
    if patient.dbs is None:
        raise InputsMissing("the patient's DBS isn't set (PATCH /v1/staff/patients/{id})")
    # The care plan puts the watch on the more affected side.
    return pd.DataFrame({"participant_id": [str(patient.id)], "more_affected_side": [True], "dbs": [bool(patient.dbs)]})


def features_for(db: Session, patient: Patient, span: Span, hours: pd.DataFrame) -> pd.DataFrame:
    stored = {as_utc(h.hour_start): h for h in db.scalars(
        select(WristHour).where(WristHour.patient_id == patient.id, WristHour.hour_start >= span.start,
                                WristHour.hour_start < span.end))}
    values = [[getattr(stored.get(span.hour_start(i)), name, np.nan) if stored.get(span.hour_start(i)) else np.nan
               for name in FEATURE_NAMES] for i in hours["hour_index"]]
    return pd.DataFrame(values, columns=FEATURE_NAMES, index=hours.index, dtype=float)


# ---- all of them -------------------------------------------------------------------------------

def dataset_for(released, db: Session, patient: Patient, span: Span):
    """A model_pipeline Dataset of the patient's span, with the inputs the released model needs."""
    use_pipelines()
    from model_pipeline.core.data import Dataset

    pid = str(patient.id)
    hours = pd.DataFrame({"participant_id": [pid] * span.hours, "hour_index": np.arange(span.hours)})
    needs = set(released.needs)
    return Dataset(
        spec=released.model.spec,
        hours=hours,
        labels=pd.DataFrame(index=hours.index),
        windows={pid: windows_for(db, patient, span, released.model.spec)} if "windows" in needs else None,
        events=events_for(db, patient, span) if "events" in needs else None,
        patients=patients_for(patient) if "patients" in needs else None,
        features=features_for(db, patient, span, hours) if "features" in needs else None,
    )
