"""wrist_hours: one clock hour (UTC) of one patient's watch data, worked out
on the server when its chunks arrive. There is no job: each new chunk does it.

A new chunk updates every hour it covers, from all the chunks stored for that
hour so far, so a partial hour fills in as the rest arrives. It also updates
the hours with data up to wrist_nonwear_minutes either side: a still stretch
long enough to mean the watch was off can run across hours, and the new chunk
can be what makes it long enough.
"""
import math
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.config import settings
from app.models import WatchChunk, WristHour, as_utc, utc_now
from app.schemas import WristHourOut
from app.watch import read_chunk
from app.wrist_features import (
    EPOCH_SECONDS,
    FEATURE_NAMES,
    FEATURE_SPEC_VERSION,
    MAX_SAMPLE_GAP_SECONDS,
    RATE_HZ,
    clipped_samples,
    hour_features,
    still_epochs,
)

HOUR_MS = 3_600_000
EPOCH_MS = EPOCH_SECONDS * 1000
# Chunks closer together than this are one recording (the app ends a chunk at a gap over 1 s)
JOIN_GAP_MS = 1000


@dataclass
class Stretch:
    """The samples of one stored chunk, less any an earlier chunk already has."""

    start_ms: float
    rate_hz: int
    counts_per_g: int
    counts: np.ndarray  # (n, 3) int16
    wrist: str

    @property
    def end_ms(self) -> float:
        return self.start_ms + len(self.counts) * 1000 / self.rate_hz

    def time_of(self, i: int) -> float:
        return self.start_ms + i * 1000 / self.rate_hz

    def index_at(self, ms: float) -> int:
        """The first sample at or after ms, from 0 to the number of samples."""
        # The tiny nudge keeps a time that lands on a sample, give or take float
        # error, on that sample instead of rounding up to the next one
        i = math.ceil((ms - self.start_ms) * self.rate_hz / 1000 - 1e-9)
        return min(max(i, 0), len(self.counts))

    def g(self, i0: int = 0, i1: int | None = None) -> np.ndarray:
        return self.counts[i0:i1] / self.counts_per_g


def load_stretches(db: Session, patient_id, start_ms: float, end_ms: float) -> list[Stretch]:
    """The patient's chunks with samples between start_ms and end_ms, oldest first."""
    chunk_end = WatchChunk.start_ms + WatchChunk.samples * 1000 / WatchChunk.rate_hz
    # By start, then by arrival: where chunks overlap, the one that starts first
    # keeps its samples (the first received, for two with the same start) and
    # the later one is trimmed below
    rows = db.scalars(
        select(WatchChunk)
        .where(WatchChunk.patient_id == patient_id, WatchChunk.start_ms < end_ms, chunk_end > start_ms)
        .order_by(WatchChunk.start_ms, WatchChunk.received_at)
    ).all()

    stretches = []
    covered_to = None
    for row in rows:
        header, counts = read_chunk(row.data)
        stretch = Stretch(header["start_ms"], header["rate_hz"], header["counts_per_g"], counts, row.wrist)
        # The same samples sent again in another chunk count once
        if covered_to is not None and covered_to > stretch.start_ms:
            skip = stretch.index_at(covered_to)
            if skip == len(counts):
                continue
            stretch.start_ms, stretch.counts = stretch.time_of(skip), counts[skip:]
        covered_to = stretch.end_ms if covered_to is None else max(covered_to, stretch.end_ms)
        stretches.append(stretch)
    return stretches


def still_spans(stretches: list[Stretch]) -> list[tuple[float, float]]:
    """Each unbroken run of still seconds as (start_ms, end_ms), joined across
    chunks that follow on with no gap. A gap ends a run: no data isn't stillness."""
    spans = []
    joins_at = None  # where the stretch before ended, if it ended still
    for stretch in stretches:
        if stretch.rate_hz != RATE_HZ:
            joins_at = None
            continue
        still = still_epochs(stretch.g())
        edges = np.flatnonzero(np.diff(np.concatenate(([0], still.astype(np.int8), [0]))))
        for a, b in zip(edges[::2], edges[1::2]):
            begin, end = stretch.start_ms + a * EPOCH_MS, stretch.start_ms + b * EPOCH_MS
            if a == 0 and joins_at is not None and begin - joins_at <= JOIN_GAP_MS:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((begin, end))
        joins_at = stretch.end_ms if len(still) and still[-1] else None
    return spans


def overlap_ms(spans: list[tuple[float, float]], start_ms: float, end_ms: float) -> float:
    return sum(max(0.0, min(end, end_ms) - max(begin, start_ms)) for begin, end in spans)


def hour_row(patient_id, hour_ms: int, stretches: list[Stretch], off_wrist: list[tuple[float, float]]) -> dict | None:
    """The wrist_hours values of one hour, or None if no chunk has samples in it."""
    end_ms = hour_ms + HOUR_MS
    covering = [s for s in stretches if s.start_ms < end_ms and s.end_ms > hour_ms]
    if not covering:
        return None

    # Only 100 Hz chunks feed the features: the filters and epochs assume RATE_HZ,
    # the rate MLModel trained on. A chunk at another rate still counts in
    # chunk_count, and an hour with only such chunks gets status unsupported_rate.
    # (first sample's time, last sample's time, samples in g) of each 100 Hz chunk
    parts = []
    for stretch in covering:
        i0, i1 = stretch.index_at(hour_ms), stretch.index_at(end_ms)
        if stretch.rate_hz == RATE_HZ and i1 > i0:
            parts.append((stretch.time_of(i0), stretch.time_of(i1 - 1), stretch.g(i0, i1)))
    xyz = np.concatenate([p[2] for p in parts]) if parts else np.zeros((0, 3))
    features = hour_features(xyz)

    valid_seconds = round(len(xyz) / RATE_HZ)
    worn_seconds = max(0, valid_seconds - round(overlap_ms(off_wrist, hour_ms, end_ms) / 1000))
    # The hour's last chunk (by start time) names its wrist, in case the watch
    # settings moved the watch to the other wrist part way through
    return {
        "patient_id": patient_id,
        "hour_start": datetime.fromtimestamp(hour_ms / 1000, UTC),
        "wrist": covering[-1].wrist,
        "chunk_count": len(covering),
        "valid_seconds": valid_seconds,
        "worn_seconds": worn_seconds,
        "worn": worn_seconds * 2 >= valid_seconds if valid_seconds else None,
        "n_gaps": sum(after[0] - before[1] > MAX_SAMPLE_GAP_SECONDS * 1000 for before, after in zip(parts, parts[1:])),
        "n_clipped": clipped_samples(xyz),
        "status": "ok" if features else "insufficient_data" if parts else "unsupported_rate",
        **{name: features[name] if features else None for name in FEATURE_NAMES},
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "computed_at": utc_now(),
    }


def update_hours(db: Session, patient_id, start_ms: float, end_ms: float) -> int:
    """Work out again each clock hour from start_ms to end_ms that has chunks,
    and return how many hours were written. The caller commits."""
    first = math.floor(start_ms / HOUR_MS) * HOUR_MS
    last = math.ceil(end_ms / HOUR_MS) * HOUR_MS
    margin = settings.wrist_nonwear_minutes * 60_000
    # Chunks up to margin either side, so a still stretch running into the hours is seen whole
    stretches = load_stretches(db, patient_id, first - margin, last + margin)
    off_wrist = [(begin, end) for begin, end in still_spans(stretches) if end - begin >= margin]

    written = 0
    for hour_ms in range(first, last, HOUR_MS):
        row = hour_row(patient_id, hour_ms, stretches, off_wrist)
        if row is None:
            continue
        # One row per patient and hour (the table's unique constraint): a new hour
        # is inserted, a known one has every value replaced but keeps its id. Two
        # uploads for the same hour at once can't make two rows this way.
        statement = insert(WristHour).values(id=uuid.uuid4(), **row)
        db.execute(statement.on_conflict_do_update(
            index_elements=["patient_id", "hour_start"],
            set_={name: statement.excluded[name] for name in row if name not in ("patient_id", "hour_start")},
        ))
        written += 1
    return written


def update_hours_near(db: Session, patient_id, start_ms: float, end_ms: float) -> int:
    """After a new chunk from start_ms to end_ms: the hours it covers, and the
    hours around it whose not-worn time it can change."""
    # POST /v1/me/watch-chunks calls this in the upload's own request, right after
    # the chunk is stored, so the hour is ready for the phone, the portal and the
    # hourly score-hours job with no queue in between.
    margin = settings.wrist_nonwear_minutes * 60_000
    return update_hours(db, patient_id, start_ms - margin, end_ms + margin)


def wrist_hour_view(hour: WristHour) -> WristHourOut:
    """The hour as GET /v1/me/wrist-hours gives it to the phone, with the model's
    inputs gathered into one features dict, which is empty unless status is ok."""
    return WristHourOut(
        hour_start=as_utc(hour.hour_start),
        wrist=hour.wrist,
        status=hour.status,
        worn=hour.worn,
        valid_seconds=hour.valid_seconds,
        worn_seconds=hour.worn_seconds,
        chunk_count=hour.chunk_count,
        feature_spec_version=hour.feature_spec_version,
        features={name: getattr(hour, name) for name in FEATURE_NAMES} if hour.status == "ok" else None,
        computed_at=as_utc(hour.computed_at),
    )
