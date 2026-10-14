import json
from functools import lru_cache
from pathlib import Path

# The packs folder sits next to the app folder
PACKS_DIR = Path(__file__).resolve().parent.parent / "packs"


@lru_cache
def load_pack(condition: str) -> dict:
    """Read one condition pack, for example packs/heart_failure.json.

    Cached, so each file is read only once while the API runs.
    """
    path = PACKS_DIR / f"{condition}.json"
    return json.loads(path.read_text(encoding="utf-8"))
