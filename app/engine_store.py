"""Deleting what the inference engine keeps of a patient, when their data is purged.

The engine keeps a summary of each scored hour (its windows' wear and orientation, and the
features' sums the patient baseline reads), so the next call doesn't cut and featurise it again
(MLModel serving/store.py), at

    <ENGINE_STORE>/<key>/<patient id>/<YYYYMMDDTHH>.npz

one key per harnet10, window spec and data config. It's derived from the patient's watch data, so
it goes with it (scripts/end_and_purge.py). The bucket also deletes anything there after 30 days.
"""
import shutil
from pathlib import Path

from app.chunk_copies import _bucket


def delete_patient(root: str, patient_id) -> int:
    """Delete the patient's hours under every key. Returns how many files there were."""
    root = root.rstrip("/")
    if root.startswith("gs://"):
        name, _, prefix = root.removeprefix("gs://").partition("/")
        prefix = f"{prefix}/" if prefix else ""
        bucket = _bucket(name)
        keys = bucket.client.list_blobs(name, prefix=prefix, delimiter="/")
        list(keys)                                       # the listing fills .prefixes as it's read
        blobs = [blob for key in keys.prefixes
                 for blob in bucket.client.list_blobs(name, prefix=f"{key}{patient_id}/")]
        for start in range(0, len(blobs), 100):          # a batch holds at most 100 calls
            with bucket.client.batch():
                for blob in blobs[start:start + 100]:
                    blob.delete()
        return len(blobs)
    count = 0
    for folder in Path(root).glob(f"*/{patient_id}"):
        count += sum(1 for f in folder.rglob("*") if f.is_file())
        shutil.rmtree(folder)
    return count
