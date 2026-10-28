import json
import operator
import re
from functools import lru_cache
from pathlib import Path

# The packs folder sits next to the app folder
PACKS_DIR = Path(__file__).resolve().parent.parent / "packs"

# One comparison, like "fall == yes" or "glucose_mg_dl > 300": every pack rule so
# far. The phone's SafetyRuleEvaluator also reads "and", "or" and "not".
RULE = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*(==|!=|>=|<=|>|<)\s*(\S+)\s*$")
COMPARE = {"==": operator.eq, "!=": operator.ne, ">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
# yes and no are true and false, as the packs write them
WORDS = {"yes": True, "no": False, "true": True, "false": False}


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


def rule_value(text: str):
    """The value on the right of a rule: true or false, a quoted text, or a number. None otherwise."""
    if text.lower() in WORDS:
        return WORDS[text.lower()]
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    try:
        return float(text)
    except ValueError:
        return None


def fired_rules(pack: dict, answers: dict) -> list[dict]:
    """The pack's safety rules these check-in answers set off, like FALL_REPORTED.

    As on the phone, a rule about something that isn't answered (a reading such
    as glucose, or a skipped question) never fires, nor does one that doesn't parse.
    """
    fired = []
    for rule in pack.get("safety_rules", []):
        match = RULE.match(rule.get("when") or "")
        if not match:
            continue
        name, op, text = match.groups()
        answer = answers.get(name.removeprefix("answers."))
        value = rule_value(text)
        # True and False count as numbers in Python, so only compare like with like
        if answer is None or value is None or isinstance(answer, bool) != isinstance(value, bool):
            continue
        try:
            if COMPARE[op](answer, value):
                fired.append(rule)
        except TypeError:  # text against a number
            continue
    return fired
