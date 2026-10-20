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


def check_answers(pack: dict, answers: dict) -> str | None:
    """Say what's wrong with a patient's answers to a pack's questions,
    or return None if they are all fine. Skipped questions are allowed."""
    question_types = {q["id"]: q["type"] for q in pack["questionnaire"]["questions"]}

    for question_id, value in answers.items():
        question_type = question_types.get(question_id)
        if question_type is None:
            return f"Unknown question: {question_id}"
        if question_type == "yes_no" and not isinstance(value, bool):
            return f"{question_id} needs true or false"
        # True and False count as numbers in Python, so rule them out first
        if question_type == "scale_0_3" and (isinstance(value, bool) or value not in (0, 1, 2, 3)):
            return f"{question_id} needs a number from 0 to 3"

    return None
