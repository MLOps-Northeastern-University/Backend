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


# The packs are files copied into the image and don't change while the API runs,
# so one read per condition is enough. An edited pack is seen after a restart.
# Callers share the cached dict, so they read it and never change it.
@lru_cache
def load_pack(condition: str) -> dict:
    """Read one condition pack, for example packs/heart_failure.json.

    Cached, so each file is read only once while the API runs.
    """
    path = PACKS_DIR / f"{condition}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def check_answers(pack: dict, answers: dict) -> str | None:
    """Say what's wrong with a patient's answers to a pack's questions,
    or return None if they are all fine. Skipped questions are allowed.

    The types are the app's (core/pack/Question.java): a choice answer is one
    of the options, a multi answer a list of them, a number answer a number
    between min and max, a text answer at most 500 characters."""
    # The app builds its check-in from the same pack, but the API checks again:
    # stored answers are scored later (the model metrics, the scoring job's check-in
    # events) and can open alerts, so one that doesn't fit the pack must not get in.
    questions = {q["id"]: q for q in pack["questionnaire"]["questions"]}

    for question_id, value in answers.items():
        question = questions.get(question_id)
        if question is None:
            return f"Unknown question: {question_id}"
        kind, options = question["type"], question.get("options", [])
        if kind == "choice" and value not in options:
            return f"{question_id} needs one of {options}"
        if kind == "multi" and (not isinstance(value, list) or not value or any(v not in options for v in value)):
            return f"{question_id} needs a list from {options}"
        if kind == "number":
            # True and False count as numbers in Python, so rule them out first
            if isinstance(value, bool) or not isinstance(value, int | float):
                return f"{question_id} needs a number"
            low, high = question.get("min"), question.get("max")
            if (low is not None and value < low) or (high is not None and value > high):
                return f"{question_id} needs a number from {low} to {high}"
        if kind == "text" and (not isinstance(value, str) or not value.strip() or len(value) > 500):
            return f"{question_id} needs a text of at most 500 characters"

    return None


def rule_value(text: str):
    """The value on the right of a rule: true or false, a quoted text, or a number. None otherwise."""
    # Unquoted yes and no are booleans, so they only match a true or false answer.
    # A choice answer such as "Yes" needs the quoted form, as FALL_REPORTED in
    # packs/parkinsons.json writes it (answers.fall == "Yes").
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
    # POST /v1/me/responses calls this for a new check-in only, and opens one
    # alert per rule returned, so a check-in sent again never opens a second.
    fired = []
    for rule in pack.get("safety_rules", []):
        match = RULE.match(rule.get("when") or "")
        if not match:
            continue
        name, op, text = match.groups()
        # A rule may name the question as answers.fall or just fall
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
