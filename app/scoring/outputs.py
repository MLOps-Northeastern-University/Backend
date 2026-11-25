"""What a stored prediction says, whichever wrote it: the phone's (one OFF risk) or the server's.

The server stores each scored hour's output as

    {"worn": true, "p_off": 0.31, "p_asleep": 0.04, "p_any_tremor": 0.12,
     "probs": {"state_now": [7 numbers], "sleep_now": [2], "tremor_now": [3], ...}}

p_off is the model's P(OFF) if awake (the state's scores -3 to -1), as training scored it;
p_asleep its P(asleep). An hour with no worn window is stored with "worn": false and no values,
so it isn't scored again and never counts as OFF or ON.
"""

from app.models import Prediction

# The state classes that are OFF, as the model pipeline's core/targets.STATE_GROUPS has them.
OFF_CLASSES = (0, 1, 2)


def server_output(probs: dict[str, list[float]] | None) -> dict:
    """The output stored for one hour, from that hour's class probabilities per label (None: not worn)."""
    if probs is None:
        return {"worn": False}
    out = {"worn": True, "probs": probs}
    if "state_now" in probs:
        out["p_off"] = sum(probs["state_now"][i] for i in OFF_CLASSES)
    if "sleep_now" in probs:
        out["p_asleep"] = probs["sleep_now"][1]
    if "tremor_now" in probs:
        out["p_any_tremor"] = 1 - probs["tremor_now"][0]
    return out


def p_off(prediction: Prediction) -> float | None:
    """The hour's OFF risk: the server's P(OFF), or the phone's single output. None if it has none."""
    output = prediction.output
    if prediction.source == "server":
        return output.get("p_off") if isinstance(output, dict) else None
    return output[0] if output else None


def p_asleep(prediction: Prediction) -> float | None:
    """P(asleep), from the server's predictions only (the phone's model gives just OFF)."""
    output = prediction.output
    return output.get("p_asleep") if prediction.source == "server" and isinstance(output, dict) else None
