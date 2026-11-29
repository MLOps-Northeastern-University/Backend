"""The engine's copy of the watch chunks (app/chunk_copies.py): written on upload before the row,
kept whole by the nightly sync, deleted with the patient's data."""
import base64
from pathlib import Path

import pytest
from sqlalchemy import func, select

from app import chunk_copies as cc
from app.chunk_copies import ChunkCopies, chunk_path, sync
from app.config import settings
from app.models import WatchChunk
from tests.test_patient_app import enrolled, watch_chunk

START_MS = 1761379200000          # 2025-10-25 08:00:00 UTC


@pytest.fixture
def copies(tmp_path, monkeypatch):
    root = tmp_path / "chunks"
    monkeypatch.setattr(settings, "watch_chunks", str(root))
    return ChunkCopies(str(root))


def test_the_name_is_the_one_the_engine_lists():
    # MLModel serving/chunks.py: <patient>/<YYYYMMDDTHH>/<start_ms>-<rate>-<samples>-w<worn>.cla1
    assert chunk_path("p-1", START_MS + 59 * 60_000, 100, 60000, 9) == \
        f"p-1/20251025T08/{START_MS + 59 * 60_000}-100-60000-w9.cla1"


def test_an_upload_writes_the_copy_exactly_as_sent(client, db, sign_in, patient_user, copies):
    patient = enrolled(client, db, sign_in, patient_user)
    chunk = watch_chunk(start_ms=START_MS)

    assert client.post("/v1/me/watch-chunks", json=chunk).status_code == 201

    path = f"{patient.id}/20251025T08/{START_MS}-100-600-w0.cla1"
    assert copies.paths(patient.id) == {path}
    assert (Path(copies.root) / path).read_bytes() == base64.b64decode(chunk["data"])


def test_a_resend_leaves_one_copy(client, db, sign_in, patient_user, copies):
    patient = enrolled(client, db, sign_in, patient_user)
    chunk = watch_chunk(start_ms=START_MS)

    client.post("/v1/me/watch-chunks", json=chunk)
    client.post("/v1/me/watch-chunks", json=chunk)

    assert len(copies.paths(patient.id)) == 1


def test_no_copy_no_row(client, db, sign_in, patient_user, copies, monkeypatch):
    """The copy fails: the phone is told to send it again, and the database has nothing."""
    enrolled(client, db, sign_in, patient_user)

    def broken(*args, **kwargs):
        raise OSError("bucket unreachable")

    monkeypatch.setattr(ChunkCopies, "put", broken)
    response = client.post("/v1/me/watch-chunks", json=watch_chunk(start_ms=START_MS))

    assert response.status_code == 503
    assert db.scalar(select(func.count(WatchChunk.id))) == 0


def test_without_watch_chunks_there_is_no_copy(client, db, sign_in, patient_user, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "watch_chunks", None)
    enrolled(client, db, sign_in, patient_user)

    assert client.post("/v1/me/watch-chunks", json=watch_chunk(start_ms=START_MS)).status_code == 201
    assert cc.chunk_copies() is None


def test_sync_copies_only_the_missing_ones(client, db, sign_in, patient_user, tmp_path, monkeypatch):
    # Three chunks stored while there was no copy (as every chunk before this change)
    monkeypatch.setattr(settings, "watch_chunks", None)
    patient = enrolled(client, db, sign_in, patient_user)
    for k in range(3):
        client.post("/v1/me/watch-chunks", json=watch_chunk(start_ms=START_MS + k * 3_600_000))
    copies = ChunkCopies(str(tmp_path / "chunks"))
    copies.put(patient.id, base64.b64decode(watch_chunk(start_ms=START_MS)["data"]), 0)   # one is there already

    assert sync(db, copies, dry_run=True) == 2
    assert len(copies.paths(patient.id)) == 1                       # a dry run writes nothing
    assert sync(db, copies) == 2
    assert len(copies.paths(patient.id)) == 3
    assert sync(db, copies) == 0                                    # nothing left to copy


def test_a_patients_copies_are_deleted_together(tmp_path):
    copies = ChunkCopies(str(tmp_path / "chunks"))
    for k in range(3):
        copies.put("p-1", base64.b64decode(watch_chunk(start_ms=START_MS + k * 3_600_000)["data"]), 0)
    copies.put("p-2", base64.b64decode(watch_chunk(start_ms=START_MS)["data"]), 0)

    assert copies.delete_patient("p-1") == 3
    assert copies.paths("p-1") == set() and len(copies.paths("p-2")) == 1
    assert copies.delete_patient("p-1") == 0


# ---- the same in a bucket, with a stand-in for google.cloud.storage --------------------------------

class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket, self.name = bucket, name

    def upload_from_string(self, data, **kwargs):
        self.bucket.objects[self.name] = data

    def delete(self):
        del self.bucket.objects[self.name]


class FakeBucket:
    def __init__(self):
        self.objects = {}
        self.client = self

    def blob(self, name):
        return FakeBlob(self, name)

    def list_blobs(self, bucket_name, prefix=""):
        return [FakeBlob(self, name) for name in sorted(self.objects) if name.startswith(prefix)]

    def batch(self):
        from contextlib import nullcontext

        return nullcontext()


def test_in_a_bucket_the_copies_go_under_its_prefix(monkeypatch):
    bucket = FakeBucket()
    monkeypatch.setattr(cc, "_bucket", lambda name: bucket)
    copies = ChunkCopies("gs://team-watch/chunks/")
    data = base64.b64decode(watch_chunk(start_ms=START_MS)["data"])

    path = copies.put("p-1", data, 4)

    assert bucket.objects == {f"chunks/{path}": data}
    assert copies.paths("p-1") == {path}
    assert copies.paths("p-10") == set()                            # not p-1's prefix with more after it
    assert copies.delete_patient("p-1") == 1 and bucket.objects == {}
