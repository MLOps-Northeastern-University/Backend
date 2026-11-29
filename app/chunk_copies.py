"""A copy of each watch chunk for the inference engine, in a folder or a gs:// bucket.

The database stays where chunks are kept (watch_chunks.data): the wrist hours, the /dev page and
everything else read them there. The engine (MLModel Model_Pipeline/serving/) has no database
access; it reads chunks from this copy, laid out the way it lists them (serving/chunks.py):

    <root>/<patient id>/<YYYYMMDDTHH>/<start_ms>-<rate_hz>-<samples>-w<worn_minutes>.cla1

The hour folder is the UTC hour the chunk starts in, and the file is the bytes exactly as the phone
sent them. A chunk never changes once stored, so the two only meet at three moments:

    upload   the copy is written first, then the row (POST /v1/me/watch-chunks). If the copy fails,
             nothing is stored and the phone sends the chunk again later. A resend has the same
             name and bytes, so writing it again is harmless.
    nightly  sync() copies any row whose copy is missing (scripts/end_and_purge.py), so an old
             chunk, or one stored while the copy was off, gets there by the morning.
    purge    the patient's folder is deleted with their rows (scripts/end_and_purge.py).

WATCH_CHUNKS names the root; unset, there is no copy (a laptop without the engine).
"""
import shutil
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.models import WatchChunk
from app.watch import read_chunk

HOUR_FOLDER = "%Y%m%dT%H"


def chunk_path(patient_id, start_ms: int, rate_hz: int, samples: int, worn_minutes: int) -> str:
    """The chunk's path under the root: <patient>/<hour it starts in>/<start>-<rate>-<samples>-w<worn>.cla1."""
    hour = datetime.fromtimestamp(start_ms / 1000, tz=UTC).strftime(HOUR_FOLDER)
    return f"{patient_id}/{hour}/{start_ms}-{rate_hz}-{samples}-w{int(worn_minutes)}.cla1"


@lru_cache
def _bucket(name: str):
    from google.cloud import storage

    return storage.Client().bucket(name)


class ChunkCopies:
    """The copies under one root: a local folder, or gs://bucket/prefix."""

    def __init__(self, root: str):
        self.root = root.rstrip("/")
        self.gcs = self.root.startswith("gs://")
        if self.gcs:
            self.bucket_name, _, prefix = self.root.removeprefix("gs://").partition("/")
            self.prefix = f"{prefix}/" if prefix else ""

    def put(self, patient_id, data: bytes, worn_minutes: int) -> str:
        """Write one chunk, named from its own header. Returns its path under the root."""
        header, _ = read_chunk(data)
        path = chunk_path(patient_id, header["start_ms"], header["rate_hz"], header["samples"], worn_minutes)
        if self.gcs:
            from google.api_core.retry import Retry

            # Retried, though an upload isn't by default: the same name always holds the same bytes.
            _bucket(self.bucket_name).blob(self.prefix + path).upload_from_string(
                data, content_type="application/octet-stream", retry=Retry(), timeout=30)
        else:
            target = Path(self.root) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(target)
        return path

    def paths(self, patient_id) -> set[str]:
        """Every copy of the patient's, as paths under the root."""
        if self.gcs:
            blobs = _bucket(self.bucket_name).client.list_blobs(self.bucket_name, prefix=f"{self.prefix}{patient_id}/")
            return {blob.name[len(self.prefix):] for blob in blobs}
        folder = Path(self.root) / str(patient_id)
        return {p.relative_to(self.root).as_posix() for p in folder.rglob("*.cla1")} if folder.is_dir() else set()

    def delete_patient(self, patient_id) -> int:
        """Delete every copy of the patient's. Returns how many there were."""
        if self.gcs:
            bucket = _bucket(self.bucket_name)
            blobs = list(bucket.client.list_blobs(self.bucket_name, prefix=f"{self.prefix}{patient_id}/"))
            for start in range(0, len(blobs), 100):          # a batch holds at most 100 calls
                with bucket.client.batch():
                    for blob in blobs[start:start + 100]:
                        blob.delete()
            return len(blobs)
        folder = Path(self.root) / str(patient_id)
        if not folder.is_dir():
            return 0
        count = sum(1 for _ in folder.rglob("*.cla1"))
        shutil.rmtree(folder)
        return count


def chunk_copies() -> ChunkCopies | None:
    """The copies WATCH_CHUNKS names, or None when it's unset."""
    return ChunkCopies(settings.watch_chunks) if settings.watch_chunks else None


def sync(db: Session, copies: ChunkCopies, dry_run: bool = False) -> int:
    """Copy every stored chunk whose copy is missing. Returns how many were (or, dry, would be).

    Rows are compared by name, without reading their bytes; only a missing one is read and written.
    An hour the engine scored without the chunk (it wasn't in the bucket yet, as at the switch to the
    engine) goes back to provisional, to be scored again with it. The caller commits.
    """
    from app.scoring.engine_scores import reopen_hours

    rows = db.execute(
        select(WatchChunk.id, WatchChunk.patient_id, WatchChunk.start_ms, WatchChunk.rate_hz,
               WatchChunk.samples, WatchChunk.worn_minutes)
        .order_by(WatchChunk.patient_id, WatchChunk.start_ms)
    ).all()
    copied, have, current = 0, set(), None
    for row in rows:
        if row.patient_id != current:
            current, have = row.patient_id, copies.paths(row.patient_id)
        if chunk_path(row.patient_id, row.start_ms, row.rate_hz, row.samples, row.worn_minutes) in have:
            continue
        data = db.scalar(select(WatchChunk.data).where(WatchChunk.id == row.id))
        # The name comes from the chunk's own header, which a row's fields should match; check it too.
        header, _ = read_chunk(data)
        if chunk_path(row.patient_id, header["start_ms"], header["rate_hz"], header["samples"],
                      row.worn_minutes) in have:
            continue
        if not dry_run:
            copies.put(row.patient_id, data, row.worn_minutes)
            reopen_hours(db, row.patient_id, header["start_ms"],
                         header["start_ms"] + header["samples"] * 1000 / header["rate_hz"])
        copied += 1
    return copied
